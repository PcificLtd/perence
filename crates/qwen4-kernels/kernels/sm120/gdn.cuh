// Gated DeltaNet (GDN) linear attention conv1d, 4-way in_proj, prefill WY/chunk16/chunk32, decode, and verify/replay kernels.
#pragma once

// Causal depthwise Conv1d (kernel_size=4, groups=8192) + SiLU in-place for GatedDeltaNet.
// Grid: (32, 1, 1), Block: (256, 1, 1) — 1 thread per channel (ch = 0..8191).
extern "C" __global__ void gdn_conv1d_silu_8192(
    float* __restrict__ qkv,                  // [B, 8192] f32, updated IN-PLACE with silu(conv1d(qkv))
    const __nv_bfloat16* __restrict__ conv_w, // [8192, 4] bf16 (weight[ch*4 + 0..3], causal: 0=oldest, 3=current)
    float* __restrict__ conv_state,           // [8192, 3] f32 rolling last 3 raw qkv values per channel
    int B
) {
    const int ch = blockIdx.x * 256 + threadIdx.x;
    if (ch >= 8192 || B <= 0) return;

    const uint2 cw_raw = *reinterpret_cast<const uint2*>(conv_w + (size_t)ch * 4);
    const __nv_bfloat162* cw2 = reinterpret_cast<const __nv_bfloat162*>(&cw_raw);
    const float2 w01 = __bfloat1622float2(cw2[0]);
    const float2 w23 = __bfloat1622float2(cw2[1]);
    const float w0 = w01.x, w1 = w01.y, w2 = w23.x, w3 = w23.y;

    const size_t st_off = (size_t)ch * 3;
    float s0 = conv_state[st_off];
    float s1 = conv_state[st_off + 1];
    float s2 = conv_state[st_off + 2];

    for (int t = 0; t < B; ++t) {
        const size_t idx = (size_t)t * 8192 + ch;
        const float cur = qkv[idx];
        const float y = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, cur * w3)));
        s0 = s1;
        s1 = s2;
        s2 = cur;
        qkv[idx] = silu_f(y);
    }

    conv_state[st_off]     = s0;
    conv_state[st_off + 1] = s1;
    conv_state[st_off + 2] = s2;
}

// 170-SM multi-token state-resident prefill Gated DeltaNet (ZERO VRAM state traffic per token!).
// Follow with `gdn_rmsnorm_silu_gate_d128` across all `B * 32` heads in parallel.
// Grid: (32, 8, 1) = 256 blocks, Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 8) void fused_linear_attn_prefill_sm120_d128(
    const float* __restrict__ qkv,
    const float* __restrict__ a_proj,
    const float* __restrict__ b_proj,
    const __nv_bfloat16* __restrict__ A_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    __nv_bfloat16* __restrict__ ssm_state,
    float* __restrict__ raw_out,
    int B
) {
    fused_linear_attn_sm120_d128_impl<0>(qkv, a_proj, b_proj, A_log, dt_bias, ssm_state, raw_out, B);
}

// Companion 1-warp-per-head GDN output RMSNorm (non-shifted norm_w) + gate finalize (~1.2 us for B=1!).
// Matches fused_linear_attn_smem_d128 line 673 in qwen4_sm121.cu 100% bit-for-bit:
//   out = raw * rsqrtf(mean(raw^2) + 1e-6f) * norm_w * sigmoid_f(z)
// Note: despite historical `silu_gate` symbol name, computes `sigmoid_f(z)` (not SiLU(z)).
// Supports in-place execution (`raw_out == out`).
// Grid: (32, B, 1), Block: (32, 1, 1).
extern "C" __global__ __launch_bounds__(32, 16) void gdn_rmsnorm_silu_gate_d128(
    const float* raw_out,                     // [B, 32, 128] (may alias out)
    const float* __restrict__ z,              // [B, 32, 128]
    const __nv_bfloat16* __restrict__ norm_w, // [128] bf16 (non-shifted)
    float* out,                               // [B, 32, 128] (may alias raw_out)
    int B
) {
    const int vh = blockIdx.x;
    const int t = blockIdx.y;
    if (vh >= 32 || t >= B) return;

    const int lane = threadIdx.x; // 0..31 (4 contiguous floats per lane via float4!)
    const size_t base = (size_t)t * 4096 + (size_t)vh * 128 + (lane << 2);

    pdl_wait_primary();

    const float4 y = *reinterpret_cast<const float4*>(raw_out + base);
    const float4 zv = *reinterpret_cast<const float4*>(z + base);
    const uint2 nw_raw = *reinterpret_cast<const uint2*>(norm_w + (lane << 2));
    const __nv_bfloat162* nw2 = reinterpret_cast<const __nv_bfloat162*>(&nw_raw);
    const float2 nw01 = __bfloat1622float2(nw2[0]);
    const float2 nw23 = __bfloat1622float2(nw2[1]);

    float sq = fmaf(y.x, y.x, fmaf(y.y, y.y, fmaf(y.z, y.z, y.w * y.w)));
    sq = warp_reduce_sum(sq);
    const float inv_rms = __shfl_sync(0xffffffffu, rsqrtf(sq * (1.0f / 128.0f) + 1e-6f), 0);

    float4 res;
    res.x = y.x * inv_rms * nw01.x * sigmoid_f(zv.x);
    res.y = y.y * inv_rms * nw01.y * sigmoid_f(zv.y);
    res.z = y.z * inv_rms * nw23.x * sigmoid_f(zv.z);
    res.w = y.w * inv_rms * nw23.y * sigmoid_f(zv.w);
    *reinterpret_cast<float4*>(out + base) = res;

    pdl_launch_dependents();
}

// Dual-output GDN RMSNorm (non-shifted norm_w) + sigmoid(z) finalize writing both F32 `out`
// and optional FP16 `out_fp16` (eliminates 30 standalone `f32_to_fp16_vec` launches/token!).
// Supports in-place F32 execution (`raw_out == out`).
// Grid: (32, B, 1), Block: (32, 1, 1).
extern "C" __global__ __launch_bounds__(32, 16) void gdn_rmsnorm_silu_gate_fp16_d128(
    const float* raw_out,                     // [B, 32, 128] (may alias out)
    const float* __restrict__ z,              // [B, 32, 128]
    const __nv_bfloat16* __restrict__ norm_w, // [128] bf16 (non-shifted)
    float* out,                               // [B, 32, 128] (may alias raw_out)
    __half* __restrict__ out_fp16,            // [B, 32, 128] fp16 (nullable)
    int B
) {
    const int vh = blockIdx.x;
    const int t = blockIdx.y;
    if (vh >= 32 || t >= B) return;

    const int lane = threadIdx.x; // 0..31 (4 contiguous floats per lane via float4!)
    const size_t base = (size_t)t * 4096 + (size_t)vh * 128 + (lane << 2);

    pdl_wait_primary();

    const float4 y = *reinterpret_cast<const float4*>(raw_out + base);
    const float4 zv = *reinterpret_cast<const float4*>(z + base);
    const uint2 nw_raw = *reinterpret_cast<const uint2*>(norm_w + (lane << 2));
    const __nv_bfloat162* nw2 = reinterpret_cast<const __nv_bfloat162*>(&nw_raw);
    const float2 nw01 = __bfloat1622float2(nw2[0]);
    const float2 nw23 = __bfloat1622float2(nw2[1]);

    float sq = fmaf(y.x, y.x, fmaf(y.y, y.y, fmaf(y.z, y.z, y.w * y.w)));
    sq = warp_reduce_sum(sq);
    const float inv_rms = __shfl_sync(0xffffffffu, rsqrtf(sq * (1.0f / 128.0f) + 1e-6f), 0);

    float4 res;
    res.x = y.x * inv_rms * nw01.x * sigmoid_f(zv.x);
    res.y = y.y * inv_rms * nw01.y * sigmoid_f(zv.y);
    res.z = y.z * inv_rms * nw23.x * sigmoid_f(zv.z);
    res.w = y.w * inv_rms * nw23.y * sigmoid_f(zv.w);
    *reinterpret_cast<float4*>(out + base) = res;
    if (out_fp16 != nullptr) {
        __half2 h[2];
        h[0] = __floats2half2_rn(res.x, res.y);
        h[1] = __floats2half2_rn(res.z, res.w);
        *reinterpret_cast<uint2*>(out_fp16 + base) = *reinterpret_cast<const uint2*>(h);
    }

    pdl_launch_dependents();
}

// 4-way fused GDN input projection (qkv NVFP4 + z NVFP4 + a BF16 + b BF16) in ONE kernel launch!
//   - Eliminates 3 launches/layer x 30 linear layers = 90 kernel launches/token!
//   - Blocks [0 .. qkv_blocks): 4 rows/block of qkv via gemv_nvfp4_fp16x_constb_impl
//   - Blocks [qkv_blocks .. qkv_blocks + z_blocks): 4 rows/block of z via gemv_nvfp4_fp16x_constb_impl
//   - Blocks [a_start .. a_start + N_a): 1 row/block of a (exact F32 precision matching gemv_bf16!)
//   - Blocks [b_start .. b_start + N_b): 1 row/block of b (exact F32 precision matching gemv_bf16!)
// Grid: ((N_qkv + 3) / 4 + (N_z + 3) / 4 + N_a + N_b, 1, 1) [= (3136, 1, 1)], Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 4) void fused_gdn_in_proj_4way_sm120(
    const uint8_t* __restrict__ W_qkv_u8,
    const uint8_t* __restrict__ W_qkv_scale,
    float qkv_tensor_scale,
    const uint8_t* __restrict__ W_z_u8,
    const uint8_t* __restrict__ W_z_scale,
    float z_tensor_scale,
    const __nv_bfloat16* __restrict__ W_a_bf16,
    const __nv_bfloat16* __restrict__ W_b_bf16,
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
    const int qkv_blocks = (N_qkv + 3) >> 2;
    const int z_blocks = (N_z + 3) >> 2;
    const int a_start = qkv_blocks + z_blocks;
    const int b_start = a_start + N_a;
    const int total_blocks = b_start + N_b;
    if (blk >= total_blocks || B <= 0) return;

    __shared__ __align__(16) uint4 s_x[4][256];
    __shared__ float s_red[4][4];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    pdl_wait_primary();

    if (blk < qkv_blocks) {
        const int row = blk * 4 + warp_id;
        gemv_nvfp4_fp16x_dispatch_b_sm120<4>(
            W_qkv_u8, W_qkv_scale, qkv_tensor_scale, X_fp16, Y_qkv, N_qkv, K, B, row, tid, lane, s_x
        );
    } else if (blk < a_start) {
        const int row = (blk - qkv_blocks) * 4 + warp_id;
        gemv_nvfp4_fp16x_dispatch_b_sm120<4>(
            W_z_u8, W_z_scale, z_tensor_scale, X_fp16, Y_z, N_z, K, B, row, tid, lane, s_x
        );
    } else if (blk < b_start) {
        const int row = blk - a_start;
        gemv_bf16_1row_block128_dispatch(W_a_bf16, X_f32, Y_a, N_a, K, B, row, tid, s_red);
    } else {
        const int row = blk - b_start;
        gemv_bf16_1row_block128_dispatch(W_b_bf16, X_f32, Y_b, N_b, K, B, row, tid, s_red);
    }

    pdl_launch_dependents();
}

// V11-P1: Exact B=1 4 KiB SMEM-staged fused 4-way GDN input projection + conv1d + SiLU with PDL weight prefetch!
//   - All 4 warps share ONE coalesced X_fp16 load into swizzled `s_x[1][256]` (8 blocks/SM, 0 spills!).
// Grid: ((N_qkv + 3) / 4 + (N_z + 3) / 4 + N_a + N_b, 1, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 8) void fused_gdn_in_proj_4way_conv_b1_sm120(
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
    const int qkv_blocks = (N_qkv + 3) >> 2;
    const int z_blocks = (N_z + 3) >> 2;
    const int a_start = qkv_blocks + z_blocks;
    const int b_start = a_start + N_a;
    if (blk >= b_start + N_b || B <= 0) return;

    __shared__ __align__(16) uint4 s_x[1][256];
    __shared__ float s_red[1][4];
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    // Hoist initial k0=0..2047 read-only weight prefetch ABOVE pdl_wait_primary()!
    // qkv/z blocks fill `pre`; a/b blocks reuse `pre.w.lo` for their BF16 row (one live prefetch).
    Nvfp4K0PrefetchSm120 pre{};
    if (blk < a_start) {
        const uint8_t* W_u8 = (blk < qkv_blocks) ? W_qkv_u8 : W_z_u8;
        const uint8_t* W_sc = (blk < qkv_blocks) ? W_qkv_scale : W_z_scale;
        const int N_out = (blk < qkv_blocks) ? N_qkv : N_z;
        const int row = ((blk < qkv_blocks) ? blk : (blk - qkv_blocks)) * 4 + warp_id;
        pre = prefetch_nvfp4_k0_sm120(W_u8, W_sc, N_out, K, row, lane);
    } else if (tid < (K >> 3)) {
        const __nv_bfloat16* W_bf = (blk < b_start) ? W_a_bf16 : W_b_bf16;
        const int row = (blk < b_start) ? (blk - a_start) : (blk - b_start);
        pre.w.lo = ld_cs_u4_sm120(reinterpret_cast<const uint4*>(W_bf + (size_t)row * K) + tid);
    }

    pdl_wait_primary();
    // V13: early PDL trigger: weight loads are already issued; dependents only prefetch their own
    // weights before their own pdl_wait_primary(), so firing here overlaps their prologue with our tail.
    pdl_launch_dependents();

    if (blk < a_start) {
        const uint8_t* W_u8 = (blk < qkv_blocks) ? W_qkv_u8 : W_z_u8;
        const uint8_t* W_sc = (blk < qkv_blocks) ? W_qkv_scale : W_z_scale;
        const int N_out = (blk < qkv_blocks) ? N_qkv : N_z;
        const int row = ((blk < qkv_blocks) ? blk : (blk - qkv_blocks)) * 4 + warp_id;

        float vals[1];
        gemv_nvfp4_fp16x_constb_impl_smem_vals_prefetched<1, 1>(
            W_u8, W_sc, 1.0f, X_fp16, N_out, K, row, tid, lane, s_x, pre, vals
        );
        const float ts = (blk < qkv_blocks) ? qkv_tensor_scale : z_tensor_scale;
        vals[0] *= ts;
        if (blk < qkv_blocks) {
            gdn_apply_conv1d_silu_lane0_sm120<1>(
                vals, conv_w, conv_state, conv_ckpt_base, conv_ckpt_slot_stride_elems, Y_qkv, N_qkv, row, lane
            );
        } else if (row < N_z && lane == 0) {
            Y_z[row] = vals[0];
        }
    } else {
        const bool is_a = (blk < b_start);
        const __nv_bfloat16* W_bf = is_a ? W_a_bf16 : W_b_bf16;
        float* Y_out = is_a ? Y_a : Y_b;
        const int N_out = is_a ? N_a : N_b;
        const int row = is_a ? (blk - a_start) : (blk - b_start);
        gemv_bf16_1row_block128_constb_smem_prefetched<1, 1>(
            W_bf, X_f32, Y_out, N_out, K, row, tid, s_red, pre.w.lo
        );
    }
}

// V11-P1: Exact B=2 8 KiB SMEM-staged fused 4-way GDN input projection + conv1d + SiLU with PDL weight prefetch!
//   - Eliminates V10 B=2 uncoalesced X_fp16 L1/L2 replays across 4 warps (8 blocks/SM, 0 spills!).
// Grid: ((N_qkv + 3) / 4 + (N_z + 3) / 4 + N_a + N_b, 1, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 8) void fused_gdn_in_proj_4way_conv_b2_sm120(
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
    const int qkv_blocks = (N_qkv + 3) >> 2;
    const int z_blocks = (N_z + 3) >> 2;
    const int a_start = qkv_blocks + z_blocks;
    const int b_start = a_start + N_a;
    if (blk >= b_start + N_b || B < 2) return;

    __shared__ __align__(16) uint4 s_x[2][256];
    __shared__ float s_red[2][4];
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    // Hoist initial k0=0..2047 read-only weight prefetch ABOVE pdl_wait_primary()!
    // qkv/z blocks fill `pre`; a/b blocks reuse `pre.w.lo` for their BF16 row (one live prefetch).
    Nvfp4K0PrefetchSm120 pre{};
    if (blk < a_start) {
        const uint8_t* W_u8 = (blk < qkv_blocks) ? W_qkv_u8 : W_z_u8;
        const uint8_t* W_sc = (blk < qkv_blocks) ? W_qkv_scale : W_z_scale;
        const int N_out = (blk < qkv_blocks) ? N_qkv : N_z;
        const int row = ((blk < qkv_blocks) ? blk : (blk - qkv_blocks)) * 4 + warp_id;
        pre = prefetch_nvfp4_k0_sm120(W_u8, W_sc, N_out, K, row, lane);
    } else if (tid < (K >> 3)) {
        const __nv_bfloat16* W_bf = (blk < b_start) ? W_a_bf16 : W_b_bf16;
        const int row = (blk < b_start) ? (blk - a_start) : (blk - b_start);
        pre.w.lo = ld_cs_u4_sm120(reinterpret_cast<const uint4*>(W_bf + (size_t)row * K) + tid);
    }

    pdl_wait_primary();
    // V13: early PDL trigger: weight loads are already issued; dependents only prefetch their own
    // weights before their own pdl_wait_primary(), so firing here overlaps their prologue with our tail.
    pdl_launch_dependents();

    if (blk < a_start) {
        const uint8_t* W_u8 = (blk < qkv_blocks) ? W_qkv_u8 : W_z_u8;
        const uint8_t* W_sc = (blk < qkv_blocks) ? W_qkv_scale : W_z_scale;
        const int N_out = (blk < qkv_blocks) ? N_qkv : N_z;
        const int row = ((blk < qkv_blocks) ? blk : (blk - qkv_blocks)) * 4 + warp_id;

        float vals[2];
        gemv_nvfp4_fp16x_constb_impl_smem_vals_prefetched<2, 2>(
            W_u8, W_sc, 1.0f, X_fp16, N_out, K, row, tid, lane, s_x, pre, vals
        );
        const float ts = (blk < qkv_blocks) ? qkv_tensor_scale : z_tensor_scale;
        vals[0] *= ts;
        vals[1] *= ts;
        if (blk < qkv_blocks) {
            gdn_apply_conv1d_silu_lane0_sm120<2>(
                vals, conv_w, conv_state, conv_ckpt_base, conv_ckpt_slot_stride_elems, Y_qkv, N_qkv, row, lane
            );
        } else if (row < N_z && lane == 0) {
            Y_z[row] = vals[0];
            Y_z[(size_t)N_z + row] = vals[1];
        }
    } else {
        const bool is_a = (blk < b_start);
        const __nv_bfloat16* W_bf = is_a ? W_a_bf16 : W_b_bf16;
        float* Y_out = is_a ? Y_a : Y_b;
        const int N_out = is_a ? N_a : N_b;
        const int row = is_a ? (blk - a_start) : (blk - b_start);
        gemv_bf16_1row_block128_constb_smem_prefetched<2, 2>(
            W_bf, X_f32, Y_out, N_out, K, row, tid, s_red, pre.w.lo
        );
    }
}

// V10-P4: Specialized B=3..4 16 KiB SMEM fused 4-way GDN input projection + conv1d + SiLU with PDL weight prefetch!
// Grid: ((N_qkv + 3) / 4 + (N_z + 3) / 4 + N_a + N_b, 1, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 6) void fused_gdn_in_proj_4way_conv_b4_sm120(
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
    const int qkv_blocks = (N_qkv + 3) >> 2;
    const int z_blocks = (N_z + 3) >> 2;
    const int a_start = qkv_blocks + z_blocks;
    const int b_start = a_start + N_a;
    if (blk >= b_start + N_b || B < 3 || B > 4) return;

    __shared__ __align__(16) uint4 s_x[4][256];
    __shared__ float s_red[4][4];
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    // V10-P4: Hoist initial k0=0..2047 read-only weight prefetch ABOVE pdl_wait_primary()!
    Nvfp4K0PrefetchSm120 pre{};
    if (blk < qkv_blocks) {
        pre = prefetch_nvfp4_k0_sm120(W_qkv_u8, W_qkv_scale, N_qkv, K, blk * 4 + warp_id, lane);
    } else if (blk < a_start) {
        pre = prefetch_nvfp4_k0_sm120(W_z_u8, W_z_scale, N_z, K, (blk - qkv_blocks) * 4 + warp_id, lane);
    } else if (tid < (K >> 3)) {
        const __nv_bfloat16* w_bf = (blk < b_start)
            ? (W_a_bf16 + (size_t)(blk - a_start) * K)
            : (W_b_bf16 + (size_t)(blk - b_start) * K);
        pre.w.lo = ld_cs_u4_sm120(reinterpret_cast<const uint4*>(w_bf) + tid);
    }

    pdl_wait_primary();
    // V13: early PDL trigger: weight loads are already issued; dependents only prefetch their own
    // weights before their own pdl_wait_primary(), so firing here overlaps their prologue with our tail.
    pdl_launch_dependents();

    if (blk < qkv_blocks) {
        const int row = blk * 4 + warp_id;
        if (B == 3) {
            float vals[3];
            gemv_nvfp4_fp16x_constb_impl_smem_vals_prefetched<3, 4>(
                W_qkv_u8, W_qkv_scale, qkv_tensor_scale, X_fp16, N_qkv, K, row, tid, lane, s_x, pre, vals
            );
            gdn_apply_conv1d_silu_lane0_sm120<3>(
                vals, conv_w, conv_state, conv_ckpt_base, conv_ckpt_slot_stride_elems, Y_qkv, N_qkv, row, lane
            );
        } else {
            float vals[4];
            gemv_nvfp4_fp16x_constb_impl_smem_vals_prefetched<4, 4>(
                W_qkv_u8, W_qkv_scale, qkv_tensor_scale, X_fp16, N_qkv, K, row, tid, lane, s_x, pre, vals
            );
            gdn_apply_conv1d_silu_lane0_sm120<4>(
                vals, conv_w, conv_state, conv_ckpt_base, conv_ckpt_slot_stride_elems, Y_qkv, N_qkv, row, lane
            );
        }
    } else if (blk < a_start) {
        const int row = (blk - qkv_blocks) * 4 + warp_id;
        if (B == 3) {
            gemv_nvfp4_fp16x_constb_impl_smem_prefetched<3, 4>(
                W_z_u8, W_z_scale, z_tensor_scale, X_fp16, Y_z, N_z, K, row, tid, lane, s_x, pre
            );
        } else {
            gemv_nvfp4_fp16x_constb_impl_smem_prefetched<4, 4>(
                W_z_u8, W_z_scale, z_tensor_scale, X_fp16, Y_z, N_z, K, row, tid, lane, s_x, pre
            );
        }
    } else if (blk < b_start) {
        if (B == 3) {
            gemv_bf16_1row_block128_constb_smem_prefetched<3, 4>(
                W_a_bf16, X_f32, Y_a, N_a, K, blk - a_start, tid, s_red, pre.w.lo
            );
        } else {
            gemv_bf16_1row_block128_constb_smem_prefetched<4, 4>(
                W_a_bf16, X_f32, Y_a, N_a, K, blk - a_start, tid, s_red, pre.w.lo
            );
        }
    } else {
        if (B == 3) {
            gemv_bf16_1row_block128_constb_smem_prefetched<3, 4>(
                W_b_bf16, X_f32, Y_b, N_b, K, blk - b_start, tid, s_red, pre.w.lo
            );
        } else {
            gemv_bf16_1row_block128_constb_smem_prefetched<4, 4>(
                W_b_bf16, X_f32, Y_b, N_b, K, blk - b_start, tid, s_red, pre.w.lo
            );
        }
    }
;
}

// SSM checkpoint writes!). Reads `ssm_in` (`S_live`, untouched!), writes ONLY the final post-(B-1)
// state into `ssm_out` (`S_alt`), and logs compact normalized `(k_norm [16,128], v [32,128])` BF16
// + `(g [32], beta [32])` F32 for `t = 0..B-2` (~1.47 MB total across 30 layers at B=4!).
// Grid: (32, 16, 1) = 512 blocks (3.01 waves on 170 SMs!), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 8) void fused_linear_attn_verify_pingpong_sm120_d128(
    const float* __restrict__ qkv,             // [B, 8192] (2048 Q | 2048 K | 4096 V)
    const float* __restrict__ a_proj,          // [B, 32]
    const float* __restrict__ b_proj,          // [B, 32]
    const __nv_bfloat16* __restrict__ A_log,   // [32] bf16
    const __nv_bfloat16* __restrict__ dt_bias, // [32] bf16
    const __nv_bfloat16* __restrict__ ssm_in,  // [32, 128, 128] bf16 (S_live, read-only!)
    __nv_bfloat16* __restrict__ ssm_out,       // [32, 128, 128] bf16 (S_alt, final post-(B-1) state!)
    float* __restrict__ raw_out,               // [B, 32, 128] f32
    __nv_bfloat16* __restrict__ replay_kv_log, // [B-1, 48, 128] bf16 (nullable)
    float* __restrict__ replay_gb_log,         // [B-1, 64] f32 (nullable)
    int B
) {
    const int vh = blockIdx.x;       // 0..31
    const int col_tile = blockIdx.y; // 0..15
    if (vh >= 32 || col_tile >= 16 || B <= 0) return;

    const int dv_base = col_tile << 3; // 8 contiguous dv columns
    const int kh = vh >> 1;            // 16 key heads -> 32 value heads
    const int tid = threadIdx.x;       // 0..127
    const int warp_id = tid >> 5;      // 0..3
    const int lane = tid & 31;         // 0..31
    const int k_grp = tid >> 3;        // 0..15
    const int col = tid & 7;           // 0..7

    __shared__ __align__(16) __nv_bfloat16 s_state[128][8]; // 2 KiB BF16 state tile
    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_q_wsq[4];
    __shared__ float s_k_wsq[4];
    __shared__ float s_red_v[4][8];
    __shared__ float s_red_y[4][8];

    const __nv_bfloat16* in_head_ptr = ssm_in + (size_t)vh * 128 * 128;
    __nv_bfloat16* out_head_ptr = ssm_out + (size_t)vh * 128 * 128;
    const float a_exp = -__expf(__bfloat162float(A_log[vh]));
    const float dt_b = __bfloat162float(dt_bias[vh]);
    const float q_scale = rsqrtf(128.0f);

    pdl_wait_primary();
    // V13: early PDL trigger: weight loads are already issued; dependents only prefetch their own
    // weights before their own pdl_wait_primary(), so firing here overlaps their prologue with our tail.
    pdl_launch_dependents();

    // Load [128, 8] BF16 state tile ONCE from untouched S_live: 1 coalesced 128-bit load/thread!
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

        // Log compact normalized (k_norm, v, g, beta) for early-reject ReplaySSM when t < B - 1.
        if (t < B - 1) {
            if (replay_kv_log != nullptr) {
                const size_t kv_t_base = (size_t)t * (48 * 128);
                if (((vh & 1) == 0) && col_tile == 0) {
                    replay_kv_log[kv_t_base + (size_t)kh * 128 + tid] =
                        __float2bfloat16(k_raw * inv_k);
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

        const float full_pred_v =
            s_red_v[0][col] + s_red_v[1][col] + s_red_v[2][col] + s_red_v[3][col];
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
            const float full_y =
                s_red_y[0][tid] + s_red_y[1][tid] + s_red_y[2][tid] + s_red_y[3][tid];
            raw_out[(size_t)t * 4096 + vh * 128 + dv_base + tid] = full_y;
        }
        if (t + 1 < B) {
            __syncthreads();
        }
    }

    // Write ONLY the final post-(B-1) state into S_alt (`ssm_out`)!
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        s_state[k_grp + (r << 4)][col] = __float2bfloat16(s_reg[r]);
    }
    __syncthreads();
    *reinterpret_cast<uint4*>(out_head_ptr + (size_t)tid * 128 + dv_base) =
        *reinterpret_cast<const uint4*>(&s_state[tid][0]);
;
}

// V9-5B: Single-launch ReplaySSM across ALL 30 GDN linear layers on early draft rejection!
// Reads L2-pinned `ssm_in_pool` (`S_live`) + L2-resident 1.5 MB compact `(k_norm, v, g, beta)` log,
// replays `t = 0..adv-1` in registers `s_reg[8]` (0 spills!), and writes `ssm_out_pool` in ~15 us!
// Grid: (32, 16, 30) [supports arbitrary gridDim.z = num_layers], Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 8) void gdn_replay_all30_sm120(
    const __nv_bfloat16* __restrict__ ssm_in_pool,   // [num_layers, 32, 128, 128] bf16
    __nv_bfloat16* __restrict__ ssm_out_pool,        // [num_layers, 32, 128, 128] bf16 (may alias ssm_in_pool)
    const __nv_bfloat16* __restrict__ replay_kv_pool,// [num_layers, max_log_steps, 48, 128] bf16
    const float* __restrict__ replay_gb_pool,        // [num_layers, max_log_steps, 64] f32
    int max_log_steps,
    int adv
) {
    const int vh = blockIdx.x;       // 0..31
    const int col_tile = blockIdx.y; // 0..7 (32B full-sector) or 0..15 (legacy 16B)
    const int layer = blockIdx.z;    // 0..29 (num_layers-1)
    if (vh >= 32 || col_tile >= 16) return;

    const bool full_sector = (gridDim.y == 8u);
    const int n_passes = full_sector ? 2 : 1;
    const int dv_tile_base = full_sector ? (col_tile << 4) : (col_tile << 3);
    const int kh = vh >> 1;
    const int tid = threadIdx.x;  // 0..127
    const int warp_id = tid >> 5; // 0..3
    const int lane = tid & 31;    // 0..31
    const int k_grp = tid >> 3;   // 0..15
    const int col = tid & 7;      // 0..7

    __shared__ __align__(16) __nv_bfloat16 s_state[128][16]; // 4 KiB full-sector (32B/row) tile
    __shared__ float s_k[128];
    __shared__ float s_red_v[4][8];

    const size_t ssm_layer_stride = (size_t)32 * 128 * 128;
    const size_t kv_layer_stride = (size_t)max_log_steps * 48 * 128;
    const size_t gb_layer_stride = (size_t)max_log_steps * 64;

    const __nv_bfloat16* in_head =
        ssm_in_pool + (size_t)layer * ssm_layer_stride + (size_t)vh * 128 * 128;
    __nv_bfloat16* out_head =
        ssm_out_pool + (size_t)layer * ssm_layer_stride + (size_t)vh * 128 * 128;
    const __nv_bfloat16* kv_layer = replay_kv_pool + (size_t)layer * kv_layer_stride;
    const float* gb_layer = replay_gb_pool + (size_t)layer * gb_layer_stride;

    pdl_wait_primary();

    // 32B full-sector coalesced load when gridDim.y == 8 (eliminates 50% partial-sector waste).
    if (full_sector) {
        const int r0 = tid >> 1;
        const int h0 = (tid & 1) << 3;
        *reinterpret_cast<uint4*>(&s_state[r0][h0]) =
            *reinterpret_cast<const uint4*>(in_head + (size_t)r0 * 128 + dv_tile_base + h0);
        *reinterpret_cast<uint4*>(&s_state[r0 + 64][h0]) =
            *reinterpret_cast<const uint4*>(in_head + (size_t)(r0 + 64) * 128 + dv_tile_base + h0);
    } else {
        *reinterpret_cast<uint4*>(&s_state[tid][0]) =
            *reinterpret_cast<const uint4*>(in_head + (size_t)tid * 128 + dv_tile_base);
    }
    __syncthreads();

    const int steps = (adv > max_log_steps) ? max_log_steps : adv;
    for (int sub = 0; sub < n_passes; ++sub) {
        const int dv_base = dv_tile_base + (sub << 3);
        const int s_col = (sub << 3) + col;
        float s_reg[8];
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            s_reg[r] = __bfloat162float(s_state[k_grp + (r << 4)][s_col]);
        }

        for (int t = 0; t < steps; ++t) {
            const size_t kv_t_base = (size_t)t * (48 * 128);
            const size_t gb_t_base = (size_t)t * 64;
            s_k[tid] = __bfloat162float(kv_layer[kv_t_base + (size_t)kh * 128 + tid]);
            const float decay = gb_layer[gb_t_base + vh];
            const float beta = gb_layer[gb_t_base + 32 + vh];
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

            const float full_pred_v =
                s_red_v[0][col] + s_red_v[1][col] + s_red_v[2][col] + s_red_v[3][col];
            const float v_val = __bfloat162float(
                kv_layer[kv_t_base + (size_t)(16 + vh) * 128 + dv_base + col]
            );
            const float delta = beta * (v_val - full_pred_v);

            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int ki = k_grp + (r << 4);
                s_reg[r] = fmaf(s_k[ki], delta, s_reg[r]);
            }
            if (t + 1 < steps) {
                __syncthreads();
            }
        }

        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            s_state[k_grp + (r << 4)][s_col] = __float2bfloat16(s_reg[r]);
        }
        __syncthreads();
    }

    if (full_sector) {
        const int r0 = tid >> 1;
        const int h0 = (tid & 1) << 3;
        *reinterpret_cast<uint4*>(out_head + (size_t)r0 * 128 + dv_tile_base + h0) =
            *reinterpret_cast<const uint4*>(&s_state[r0][h0]);
        *reinterpret_cast<uint4*>(out_head + (size_t)(r0 + 64) * 128 + dv_tile_base + h0) =
            *reinterpret_cast<const uint4*>(&s_state[r0 + 64][h0]);
    } else {
        *reinterpret_cast<uint4*>(out_head + (size_t)tid * 128 + dv_tile_base) =
            *reinterpret_cast<const uint4*>(&s_state[tid][0]);
    }

    pdl_launch_dependents();
}

// V13-8b: 16-slot continuous-batching Gated DeltaNet decode: C independent sequences each advance
// their own `[8192, 3]` conv shift register + BF16 recurrent state (`conv_state_ptrs[c]`,
// `ssm_state_ptrs[c]`) in ONE launch. Per slot the math equals one token of the single-stream
// conv + `fused_linear_attn_sm120_d128`, and the conv layout is identical, so a prefilled slot's
// state moves in with a plain copy.
//   - v channels have exactly one reader (their owning block), which shifts them in place.
//   - q/k channels of key head `kh` are read by 16 blocks (2 value heads x 8 column tiles). Each
//     block takes a ticket (`conv_tickets[c * 16 + kh]`) after its reads are consumed; the 16th
//     block shifts the register and resets the ticket to 0 for the next launch.
// Grid: (32, 8, C), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 8) void gdn_decode_multi_slot_v13_sm120(
    const float* __restrict__ qkv_raw,                 // [C, 8192] raw (pre-conv)
    const __nv_bfloat16* __restrict__ conv_w,          // [8192, 4] bf16 (0 = oldest, 3 = current)
    const float* __restrict__ a_proj,                  // [C, 32]
    const float* __restrict__ b_proj,                  // [C, 32]
    const __nv_bfloat16* __restrict__ A_log,           // [32]
    const __nv_bfloat16* __restrict__ dt_bias,         // [32]
    __nv_bfloat16* const* __restrict__ ssm_state_ptrs, // [C] -> [32, 128, 128] bf16
    float* const* __restrict__ conv_state_ptrs,        // [C] -> [8192, 3] f32 shift register
    unsigned int* __restrict__ conv_tickets,           // [MAX_CONCURRENT_SLOTS, 16] zero-initialized, self-resetting
    float* __restrict__ raw_out,                       // [C, 32, 128] f32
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
    const float* x_t = qkv_raw + (size_t)c * 8192;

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
    const float xq = x_t[ch_q];
    const float xk = x_t[ch_k];
    float q_s1, q_s2, k_s1, k_s2;
    const float q_raw = gdn_shift_conv_silu_v13_sm120(st, conv_w, ch_q, xq, q_s1, q_s2);
    const float k_raw = gdn_shift_conv_silu_v13_sm120(st, conv_w, ch_k, xk, k_s1, k_s2);
    if (tid < 16) {
        const int ch_v = 4096 + vh * 128 + dv_base + tid;
        const float xv = x_t[ch_v];
        float v_s1, v_s2;
        s_v[tid] = gdn_shift_conv_silu_v13_sm120(st, conv_w, ch_v, xv, v_s1, v_s2);
        // Sole reader of this v channel: shift it in place.
        st[(size_t)ch_v * 3] = v_s1;
        st[(size_t)ch_v * 3 + 1] = v_s2;
        st[(size_t)ch_v * 3 + 2] = xv;
    }
    // V13/V33: early PDL trigger + parallel 4-warp norm reduction merged into barrier #1.
    pdl_launch_dependents();
    const float q_wsq = warp_reduce_sum(q_raw * q_raw);
    const float k_wsq = warp_reduce_sum(k_raw * k_raw);
    if (lane == 0) {
        s_q_wsq[warp_id] = q_wsq;
        s_k_wsq[warp_id] = k_wsq;
    }
    // Barrier before taking the conv-state ticket: guarantees all 4 warps have finished
    // reading `st[ch_q*3..]` / `st[ch_k*3..]` before `tid == 0` signals another block to overwrite.
    __syncthreads();
    if (tid == 0) {
        uint32_t old_ticket = 0u;
        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                     : "=r"(old_ticket)
                     : "l"(conv_tickets + c * 16 + kh)
                     : "memory");
        s_last_reader = (old_ticket == 15u) ? 1 : 0;
    }
    __syncthreads();

    if (s_last_reader) {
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
        raw_out[(size_t)c * 4096 + vh * 128 + dv_base + tid] =
            s_red_y[0][tid] + s_red_y[1][tid] + s_red_y[2][tid] + s_red_y[3][tid];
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

// 2.1: 2D parallel causal 4-tap depthwise conv1d + SiLU across all (channel, token).
// Reads from `conv_state [8192, 3]` (for t - tap < 0) and `qkv_in [B, 8192]` -> writes `qkv_out`.
// Grid: (32, B, 1), Block: (256, 1, 1). Static SMEM: 0 B.
extern "C" __global__ __launch_bounds__(256, 4) void gdn_conv1d_silu_prefill_2d_sm120(
    const float* __restrict__ qkv_in,         // [B, 8192] f32 (raw before conv)
    const __nv_bfloat16* __restrict__ conv_w, // [8192, 4] bf16 (0=oldest, 3=current)
    const float* __restrict__ conv_state,     // [8192, 3] f32 (pre-prefill rolling state)
    float* __restrict__ qkv_out,              // [B, 8192] f32 (non-aliasing output)
    int B
) {
    v9p_pdl_wait_primary();

    const int ch = blockIdx.x * 256 + threadIdx.x;
    const int t = blockIdx.y;
    if (ch >= 8192 || t >= B) return;

    const uint2 cw_raw = *reinterpret_cast<const uint2*>(conv_w + (size_t)ch * 4);
    const __nv_bfloat162* cw2 = reinterpret_cast<const __nv_bfloat162*>(&cw_raw);
    const float2 w01 = __bfloat1622float2(cw2[0]);
    const float2 w23 = __bfloat1622float2(cw2[1]);

    const size_t st_off = (size_t)ch * 3;
    const float x_m3 = (t >= 3) ? qkv_in[(size_t)(t - 3) * 8192 + ch] : conv_state[st_off + t];
    const float x_m2 = (t >= 2) ? qkv_in[(size_t)(t - 2) * 8192 + ch] : conv_state[st_off + t + 1];
    const float x_m1 = (t >= 1) ? qkv_in[(size_t)(t - 1) * 8192 + ch] : conv_state[st_off + 2];
    const float x_0  = qkv_in[(size_t)t * 8192 + ch];

    const float y = fmaf(x_m3, w01.x, fmaf(x_m2, w01.y, fmaf(x_m1, w23.x, x_0 * w23.y)));
    qkv_out[(size_t)t * 8192 + ch] = v9p_silu_f(y);

    v9p_pdl_launch_dependents();
}

// 2.2: Updates `conv_state [8192, 3]` with final 3 raw frames from `qkv_in [B, 8192]` (handles B < 3!).
// Grid: (32, 1, 1), Block: (256, 1, 1). Static SMEM: 0 B.
extern "C" __global__ __launch_bounds__(256, 4) void gdn_conv1d_update_state_sm120(
    const float* __restrict__ qkv_in, // [B, 8192] f32 (raw before conv)
    float* __restrict__ conv_state,   // [8192, 3] f32 (updated in-place)
    int B
) {
    v9p_pdl_wait_primary();

    const int ch = blockIdx.x * 256 + threadIdx.x;
    if (ch >= 8192 || B <= 0) return;

    const size_t st_off = (size_t)ch * 3;
    const float old1 = conv_state[st_off + 1];
    const float old2 = conv_state[st_off + 2];

    const float new0 = (B >= 3) ? qkv_in[(size_t)(B - 3) * 8192 + ch]
                                : ((B == 1) ? old1 : old2);
    const float new1 = (B >= 2) ? qkv_in[(size_t)(B - 2) * 8192 + ch]
                                : old2;
    const float new2 = qkv_in[(size_t)(B - 1) * 8192 + ch];

    conv_state[st_off]     = new0;
    conv_state[st_off + 1] = new1;
    conv_state[st_off + 2] = new2;

    v9p_pdl_launch_dependents();
}

// 2.3: Chunkwise Parallel WY Gated DeltaNet Stage 1 (`prep`, C = 64):
//   - Parallel over ALL (chunk, vh) pairs!
//   - L2-normalizes Q & K (eps = 1e-6), computes g_cum & beta, builds A = strictly-lower(beta*exp(g_i-g_j)*(K@K^T))
//     via BF16 mma.m16n8k16, inverts T = (I + A)^{-1} in FP32, and computes W and U via BF16 mma.m16n8k16.
// Grid: (num_chunks, 32, 1), Block: (128, 1, 1). Static SMEM: ~41.7 KiB (2 blocks/SM!).
extern "C" __global__ __launch_bounds__(128, 2) void gdn_prefill_wy_chunk64_prep_sm120(
    const float* __restrict__ qkv,            // [B, 8192] (2048 Q | 2048 K | 4096 V)
    const float* __restrict__ a_proj,         // [B, 32]
    const float* __restrict__ b_proj,         // [B, 32]
    const __nv_bfloat16* __restrict__ A_log,  // [32] bf16
    const __nv_bfloat16* __restrict__ dt_bias,// [32] bf16
    __nv_bfloat16* __restrict__ ws_w,         // [num_chunks, 32, 64, 128] bf16
    __nv_bfloat16* __restrict__ ws_u,         // [num_chunks, 32, 64, 128] bf16
    __nv_bfloat16* __restrict__ ws_k,         // [num_chunks, 16, 64, 128] bf16
    __nv_bfloat16* __restrict__ ws_q,         // [num_chunks, 16, 64, 128] bf16
    float* __restrict__ ws_g,                 // [num_chunks, 32, 64] f32
    int B,
    int num_chunks
) {
    v9p_pdl_wait_primary();

    const int chunk = blockIdx.x;
    const int vh = blockIdx.y;
    if (chunk >= num_chunks || vh >= 32) return;

    const int kh = vh >> 1;
    const int t_start = chunk * 64;
    const int c_len = min(64, max(0, B - t_start));
    if (c_len <= 0) return;

    const int tid = threadIdx.x;      // 0..127
    const int warp_id = tid >> 5;     // 0..3
    const int lane = tid & 31;        // 0..31
    const int group_id = lane >> 2;   // 0..7
    const int tid_in_grp = lane & 3;  // 0..3

    // Total static SMEM: 16384 + 16384 + 8192 + 256*3 = 41,728 B (~40.75 KiB).
    __shared__ __align__(16) __nv_bfloat16 s_kv[64][128];
    __shared__ __align__(16) float s_M[64][64];
    __shared__ __align__(16) __nv_bfloat16 s_T_bf[64][64];
    __shared__ float s_g_cum[64];
    __shared__ float s_beta[64];
    __shared__ float s_row[64];

    const float a_exp = -__expf(__bfloat162float(A_log[vh]));
    const float dt_b = __bfloat162float(dt_bias[vh]);

    const size_t w_base = ((size_t)chunk * 32 + vh) * (64 * 128);
    const size_t kq_base = ((size_t)chunk * 16 + kh) * (64 * 128);
    const size_t g_base = ((size_t)chunk * 32 + vh) * 64;

    // 1. Compute g_log, prefix-sum -> g_cum, and beta in warp 0 (64 tokens = 2 per lane).
    if (warp_id == 0) {
        if (lane < 32) {
            const int i0 = lane;
            const int i1 = lane + 32;
            float g0 = 0.0f, g1 = 0.0f;
            float b0 = 0.0f, b1 = 0.0f;
            if (i0 < c_len) {
                const float xa = a_proj[(size_t)(t_start + i0) * 32 + vh] + dt_b;
                const float sp = (xa > 20.0f) ? xa : log1pf(__expf(xa));
                g0 = a_exp * sp;
                b0 = v9p_sigmoid_f(b_proj[(size_t)(t_start + i0) * 32 + vh]);
            }
            if (i1 < c_len) {
                const float xa = a_proj[(size_t)(t_start + i1) * 32 + vh] + dt_b;
                const float sp = (xa > 20.0f) ? xa : log1pf(__expf(xa));
                g1 = a_exp * sp;
                b1 = v9p_sigmoid_f(b_proj[(size_t)(t_start + i1) * 32 + vh]);
            }
            // Inclusive warp scan for 0..31 and 32..63.
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const float p0 = __shfl_up_sync(0xffffffffu, g0, off);
                const float p1 = __shfl_up_sync(0xffffffffu, g1, off);
                if (lane >= off) {
                    g0 += p0;
                    g1 += p1;
                }
            }
            const float sum31 = __shfl_sync(0xffffffffu, g0, 31);
            g1 += sum31;
            s_g_cum[i0] = g0;
            s_g_cum[i1] = g1;
            s_beta[i0] = b0;
            s_beta[i1] = b1;
            ws_g[g_base + i0] = g0;
            ws_g[g_base + i1] = g1;
        }
    }

    // 2. Normalize K (and Q when vh is even) across all 64 rows (4 warps x 16 rows/warp, 4 dims/lane).
    const bool write_kq = ((vh & 1) == 0);
    for (int i = warp_id; i < 64; i += 4) {
        if (i < c_len) {
            const float* qkv_t = qkv + (size_t)(t_start + i) * 8192;
            const float4 kr = *reinterpret_cast<const float4*>(qkv_t + 2048 + kh * 128 + (lane << 2));
            const float k_sq = v9p_warp_reduce_sum_all(
                fmaf(kr.x, kr.x, fmaf(kr.y, kr.y, fmaf(kr.z, kr.z, kr.w * kr.w)))
            );
            const float inv_k = rsqrtf(k_sq + 1e-6f);
            __nv_bfloat162 kb[2];
            kb[0] = __floats2bfloat162_rn(kr.x * inv_k, kr.y * inv_k);
            kb[1] = __floats2bfloat162_rn(kr.z * inv_k, kr.w * inv_k);
            *reinterpret_cast<uint2*>(&s_kv[i][v9p_swz_bf16(i, lane << 2)]) = *reinterpret_cast<const uint2*>(kb);
            if (write_kq) {
                *reinterpret_cast<uint2*>(ws_k + kq_base + (size_t)i * 128 + (lane << 2)) =
                    *reinterpret_cast<const uint2*>(kb);
                const float4 qr = *reinterpret_cast<const float4*>(qkv_t + kh * 128 + (lane << 2));
                const float q_sq = v9p_warp_reduce_sum_all(
                    fmaf(qr.x, qr.x, fmaf(qr.y, qr.y, fmaf(qr.z, qr.z, qr.w * qr.w)))
                );
                const float inv_q = rsqrtf(q_sq + 1e-6f);
                __nv_bfloat162 qb[2];
                qb[0] = __floats2bfloat162_rn(qr.x * inv_q, qr.y * inv_q);
                qb[1] = __floats2bfloat162_rn(qr.z * inv_q, qr.w * inv_q);
                *reinterpret_cast<uint2*>(ws_q + kq_base + (size_t)i * 128 + (lane << 2)) =
                    *reinterpret_cast<const uint2*>(qb);
            }
        } else {
            *reinterpret_cast<uint2*>(&s_kv[i][v9p_swz_bf16(i, lane << 2)]) = make_uint2(0u, 0u);
            if (write_kq) {
                *reinterpret_cast<uint2*>(ws_k + kq_base + (size_t)i * 128 + (lane << 2)) =
                    make_uint2(0u, 0u);
                *reinterpret_cast<uint2*>(ws_q + kq_base + (size_t)i * 128 + (lane << 2)) =
                    make_uint2(0u, 0u);
            }
        }
    }
    __syncthreads();

    // 3. Compute strictly lower-triangular A = beta[i] * exp(g_cum[i] - g_cum[j]) * (K @ K^T)
    //    via BF16 mma.m16n8k16 (each warp owns 16 rows x 64 cols in 2 passes of 4 N-tiles).
    const int m_base = warp_id * 16;
    const int r_lo = m_base + group_id;
    const int r_hi = r_lo + 8;
    const float g_lo = s_g_cum[r_lo];
    const float g_hi = s_g_cum[r_hi];
    const float b_lo = s_beta[r_lo];
    const float b_hi = s_beta[r_hi];

    for (int n_half = 0; n_half < 2; ++n_half) {
        float acc[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
        }
        const int n_col_base = n_half * 32;
        if (n_col_base < m_base + 15) {
            #pragma unroll
            for (int k0 = 0; k0 < 128; k0 += 16) {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_kv[r_lo][v9p_swz_bf16(r_lo, k0 + tid_in_grp * 2)]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_kv[r_hi][v9p_swz_bf16(r_hi, k0 + tid_in_grp * 2)]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_kv[r_lo][v9p_swz_bf16(r_lo, k0 + 8 + tid_in_grp * 2)]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_kv[r_hi][v9p_swz_bf16(r_hi, k0 + 8 + tid_in_grp * 2)]);
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int nr = n_col_base + nt * 8 + group_id;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_kv[nr][v9p_swz_bf16(nr, k0 + tid_in_grp * 2)]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_kv[nr][v9p_swz_bf16(nr, k0 + 8 + tid_in_grp * 2)]);
                    v9p_mma_m16n8k16_bf16(
                        a0, a1, a2, a3, b0, b1,
                        acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3]
                    );
                }
            }
        }
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int c0 = n_col_base + nt * 8 + tid_in_grp * 2;
            const int c1 = c0 + 1;
            const float gc0 = s_g_cum[c0];
            const float gc1 = s_g_cum[c1];
            s_M[r_lo][v9p_swz_f32_m(r_lo, c0)] = (r_lo < c_len && r_lo > c0) ? (b_lo * __expf(g_lo - gc0) * acc[nt][0]) : 0.0f;
            s_M[r_lo][v9p_swz_f32_m(r_lo, c1)] = (r_lo < c_len && r_lo > c1) ? (b_lo * __expf(g_lo - gc1) * acc[nt][1]) : 0.0f;
            s_M[r_hi][v9p_swz_f32_m(r_hi, c0)] = (r_hi < c_len && r_hi > c0) ? (b_hi * __expf(g_hi - gc0) * acc[nt][2]) : 0.0f;
            s_M[r_hi][v9p_swz_f32_m(r_hi, c1)] = (r_hi < c_len && r_hi > c1) ? (b_hi * __expf(g_hi - gc1) * acc[nt][3]) : 0.0f;
        }
    }
    __syncthreads();

    // 4. In-place FP32 forward substitution: T = (I + A)^{-1} across 64 parallel threads/row.
    for (int i = 0; i < 64; ++i) {
        if (tid < 64) {
            s_row[tid] = s_M[i][v9p_swz_f32_m(i, tid)];
        }
        __syncthreads();
        if (tid < 64) {
            if (tid == i) {
                s_M[i][v9p_swz_f32_m(i, i)] = (i < c_len) ? 1.0f : 0.0f;
            } else if (tid < i && i < c_len) {
                float sum = s_row[tid];
                for (int m = tid + 1; m < i; ++m) {
                    sum = fmaf(s_row[m], s_M[m][v9p_swz_f32_m(m, tid)], sum);
                }
                s_M[i][v9p_swz_f32_m(i, tid)] = -sum;
            }
        }
        __syncthreads();
    }

    // Convert T [64, 64] FP32 -> BF16 in s_T_bf[64][64] (each thread converts 32 elements).
    for (int idx = tid; idx < 4096; idx += 128) {
        const int r = idx >> 6;
        const int c = idx & 63;
        s_T_bf[r][v9p_swz_bf16(r, c)] = __float2bfloat16(s_M[r][v9p_swz_f32_m(r, c)]);
    }

    // 5. Scale s_kv in-place by beta[i] * exp(g_cum[i]) -> compute W = T @ (diag(beta*exp(g_cum)) @ K).
    for (int idx = tid; idx < 4096; idx += 128) {
        const int r = idx >> 6;          // 0..63
        const int d2 = (idx & 63) << 1;  // 0, 2, ..., 126
        const int d2s = v9p_swz_bf16(r, d2);
        const float sc = (r < c_len) ? (s_beta[r] * __expf(s_g_cum[r])) : 0.0f;
        const float2 kv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&s_kv[r][d2s]));
        *reinterpret_cast<__nv_bfloat162*>(&s_kv[r][d2s]) = __floats2bfloat162_rn(kv.x * sc, kv.y * sc);
    }
    __syncthreads();

    // W [64, 128] = s_T_bf [64, 64] @ s_kv [64, 128] via BF16 mma.m16n8k16
    // (each warp computes 16 rows x 128 cols in 4 passes of 4 N-tiles = 32 cols/pass).
    for (int d_tile = 0; d_tile < 4; ++d_tile) {
        const int d_base = d_tile * 32;
        float acc[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
        }
        #pragma unroll
        for (int k0 = 0; k0 < 64; k0 += 16) {
            if (k0 < m_base + 16) {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_T_bf[r_lo][v9p_swz_bf16(r_lo, k0 + tid_in_grp * 2)]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_T_bf[r_hi][v9p_swz_bf16(r_hi, k0 + tid_in_grp * 2)]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_T_bf[r_lo][v9p_swz_bf16(r_lo, k0 + 8 + tid_in_grp * 2)]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_T_bf[r_hi][v9p_swz_bf16(r_hi, k0 + 8 + tid_in_grp * 2)]);
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int dc = d_base + nt * 8 + group_id;
                    const int k_a = k0 + tid_in_grp * 2;
                    const int k_b = k0 + 8 + tid_in_grp * 2;
                    const uint32_t b0 = v9p_pack_2bf_u32(
                        s_kv[k_a][v9p_swz_bf16(k_a, dc)], s_kv[k_a + 1][v9p_swz_bf16(k_a + 1, dc)]
                    );
                    const uint32_t b1 = v9p_pack_2bf_u32(
                        s_kv[k_b][v9p_swz_bf16(k_b, dc)], s_kv[k_b + 1][v9p_swz_bf16(k_b + 1, dc)]
                    );
                    v9p_mma_m16n8k16_bf16(
                        a0, a1, a2, a3, b0, b1,
                        acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3]
                    );
                }
            }
        }
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int c0 = d_base + nt * 8 + tid_in_grp * 2;
            *reinterpret_cast<__nv_bfloat162*>(ws_w + w_base + (size_t)r_lo * 128 + c0) =
                __floats2bfloat162_rn(acc[nt][0], acc[nt][1]);
            *reinterpret_cast<__nv_bfloat162*>(ws_w + w_base + (size_t)r_hi * 128 + c0) =
                __floats2bfloat162_rn(acc[nt][2], acc[nt][3]);
        }
    }
    __syncthreads();

    // 6. Load diag(beta) @ V into s_kv[64][128] -> compute U = T @ (diag(beta) @ V).
    for (int i = warp_id; i < 64; i += 4) {
        if (i < c_len) {
            const float bv = s_beta[i];
            const float4 vr = *reinterpret_cast<const float4*>(
                qkv + (size_t)(t_start + i) * 8192 + 4096 + vh * 128 + (lane << 2)
            );
            __nv_bfloat162 vb[2];
            vb[0] = __floats2bfloat162_rn(vr.x * bv, vr.y * bv);
            vb[1] = __floats2bfloat162_rn(vr.z * bv, vr.w * bv);
            *reinterpret_cast<uint2*>(&s_kv[i][v9p_swz_bf16(i, lane << 2)]) = *reinterpret_cast<const uint2*>(vb);
        } else {
            *reinterpret_cast<uint2*>(&s_kv[i][v9p_swz_bf16(i, lane << 2)]) = make_uint2(0u, 0u);
        }
    }
    __syncthreads();

    for (int d_tile = 0; d_tile < 4; ++d_tile) {
        const int d_base = d_tile * 32;
        float acc[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
        }
        #pragma unroll
        for (int k0 = 0; k0 < 64; k0 += 16) {
            if (k0 < m_base + 16) {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_T_bf[r_lo][v9p_swz_bf16(r_lo, k0 + tid_in_grp * 2)]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_T_bf[r_hi][v9p_swz_bf16(r_hi, k0 + tid_in_grp * 2)]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_T_bf[r_lo][v9p_swz_bf16(r_lo, k0 + 8 + tid_in_grp * 2)]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_T_bf[r_hi][v9p_swz_bf16(r_hi, k0 + 8 + tid_in_grp * 2)]);
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int dc = d_base + nt * 8 + group_id;
                    const int k_a = k0 + tid_in_grp * 2;
                    const int k_b = k0 + 8 + tid_in_grp * 2;
                    const uint32_t b0 = v9p_pack_2bf_u32(
                        s_kv[k_a][v9p_swz_bf16(k_a, dc)], s_kv[k_a + 1][v9p_swz_bf16(k_a + 1, dc)]
                    );
                    const uint32_t b1 = v9p_pack_2bf_u32(
                        s_kv[k_b][v9p_swz_bf16(k_b, dc)], s_kv[k_b + 1][v9p_swz_bf16(k_b + 1, dc)]
                    );
                    v9p_mma_m16n8k16_bf16(
                        a0, a1, a2, a3, b0, b1,
                        acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3]
                    );
                }
            }
        }
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int c0 = d_base + nt * 8 + tid_in_grp * 2;
            *reinterpret_cast<__nv_bfloat162*>(ws_u + w_base + (size_t)r_lo * 128 + c0) =
                __floats2bfloat162_rn(acc[nt][0], acc[nt][1]);
            *reinterpret_cast<__nv_bfloat162*>(ws_u + w_base + (size_t)r_hi * 128 + c0) =
                __floats2bfloat162_rn(acc[nt][2], acc[nt][3]);
        }
    }

    v9p_pdl_launch_dependents();
}

// 2.4: Chunkwise Parallel WY Gated DeltaNet Stage 2 (`recur_out`, C = 64):
//   - Iterates ONLY `num_chunks` times (4 for B=231, 15 for B=900 instead of 900!).
//   - Keeps S_tile [128, 32] in FP32 SMEM across chunks (zero inter-chunk BF16 drift).
//   - Keeps O_inter [16, 32] per warp in registers (zero SMEM roundtrip -> 44.25 KiB SMEM = 2 blocks/SM!).
//   - Uses BF16 mma.m16n8k16 for U_corr, O_inter, Q@K^T, O_intra, and S_next update!
// Grid: (32, 4, 1) = 128 blocks (32 heads x 4 dv-tiles of 32 cols), Block: (128, 1, 1).
// Static SMEM: 45,312 B (~44.25 KiB <= 48 KiB!).
extern "C" __global__ __launch_bounds__(128, 2) void gdn_prefill_wy_chunk64_recur_out_sm120(
    const __nv_bfloat16* __restrict__ ws_w, // [num_chunks, 32, 64, 128] bf16
    const __nv_bfloat16* __restrict__ ws_u, // [num_chunks, 32, 64, 128] bf16
    const __nv_bfloat16* __restrict__ ws_k, // [num_chunks, 16, 64, 128] bf16
    const __nv_bfloat16* __restrict__ ws_q, // [num_chunks, 16, 64, 128] bf16
    const float* __restrict__ ws_g,         // [num_chunks, 32, 64] f32
    __nv_bfloat16* __restrict__ ssm_state,  // [32, 128, 128] bf16 (in/out)
    float* __restrict__ raw_out,            // [B, 32, 128] f32
    int B,
    int num_chunks
) {
    v9p_pdl_wait_primary();

    const int vh = blockIdx.x;
    const int dv_tile = blockIdx.y; // 0..3 (32 contiguous dv cols per block)
    if (vh >= 32 || dv_tile >= 4 || B <= 0 || num_chunks <= 0) return;

    const int kh = vh >> 1;
    const int dv_base = dv_tile * 32;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int tid_in_grp = lane & 3;
    const float q_scale = rsqrtf(128.0f);

    // Total static SMEM: 16384 + 16384 + 8192 + 4096 + 256 = 45,312 B (~44.25 KiB <= 48 KiB!).
    __shared__ __align__(16) float s_S_f32[128][32];
    __shared__ __align__(16) union {
        __nv_bfloat16 a64x128[64][128];
        __nv_bfloat16 at128x64[128][64];
    } s_A;
    __shared__ __align__(16) union {
        __nv_bfloat16 s_bf[32][128];
        __nv_bfloat16 k_half[64][64];
        __nv_bfloat16 m_bf[64][64];
    } s_aux;
    __shared__ __align__(16) __nv_bfloat16 s_Ucorr_T[32][64];
    __shared__ float s_g[64];

    __nv_bfloat16* head_state = ssm_state + (size_t)vh * (128 * 128);

    // Load initial S_tile [128, 32] BF16 -> FP32 ONCE via coalesced uint4 loads!
    for (int idx = tid; idx < 512; idx += 128) {
        const int ki = idx >> 2;          // 0..127
        const int c8 = (idx & 3) << 3;    // 0, 8, 16, 24
        const uint4 raw = *reinterpret_cast<const uint4*>(
            head_state + (size_t)ki * 128 + dv_base + c8
        );
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 f = __bfloat1622float2(b2[p]);
            const int d0 = v9p_swz_f32_s(ki, c8 + p * 2);
            s_S_f32[ki][d0]     = f.x;
            s_S_f32[ki][d0 + 1] = f.y;
        }
    }
    __syncthreads();

    const int m_base = warp_id * 16;
    const int r_lo = m_base + group_id;
    const int r_hi = r_lo + 8;

    for (int c = 0; c < num_chunks; ++c) {
        const int t_start = c * 64;
        const int c_len = min(64, max(0, B - t_start));
        if (c_len <= 0) break;

        const size_t wu_base = ((size_t)c * 32 + vh) * (64 * 128);
        const size_t kq_base = ((size_t)c * 16 + kh) * (64 * 128);
        const size_t g_base  = ((size_t)c * 32 + vh) * 64;

        if (tid < 64) {
            s_g[tid] = ws_g[g_base + tid];
        }

        // Convert s_S_f32 [128, 32] -> transposed BF16 s_aux.s_bf [32, 128] for MMA B-fragments.
        for (int idx = tid; idx < 4096; idx += 128) {
            const int ki = idx >> 5;  // 0..127
            const int dv = idx & 31;  // 0..31
            s_aux.s_bf[dv][v9p_swz_bf16(dv, ki)] = __float2bfloat16(s_S_f32[ki][v9p_swz_f32_s(ki, dv)]);
        }

        // Load ws_w [64, 128] -> s_A.a64x128 [64, 128] via uint4.
        for (int idx = tid; idx < 1024; idx += 128) {
            const int r = idx >> 4;
            const int c8 = (idx & 15) << 3;
            *reinterpret_cast<uint4*>(&s_A.a64x128[r][v9p_swz_bf16(r, c8)]) =
                *reinterpret_cast<const uint4*>(ws_w + wu_base + (size_t)r * 128 + c8);
        }
        __syncthreads();

        // Step 1: U_corr = U - W @ S_prev -> store transposed in s_Ucorr_T[32][64].
        {
            float acc[4][4];
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
            }
            #pragma unroll
            for (int k0 = 0; k0 < 128; k0 += 16) {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_A.a64x128[r_lo][v9p_swz_bf16(r_lo, k0 + tid_in_grp * 2)]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_A.a64x128[r_hi][v9p_swz_bf16(r_hi, k0 + tid_in_grp * 2)]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_A.a64x128[r_lo][v9p_swz_bf16(r_lo, k0 + 8 + tid_in_grp * 2)]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_A.a64x128[r_hi][v9p_swz_bf16(r_hi, k0 + 8 + tid_in_grp * 2)]);
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int dv = nt * 8 + group_id;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_aux.s_bf[dv][v9p_swz_bf16(dv, k0 + tid_in_grp * 2)]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_aux.s_bf[dv][v9p_swz_bf16(dv, k0 + 8 + tid_in_grp * 2)]);
                    v9p_mma_m16n8k16_bf16(
                        a0, a1, a2, a3, b0, b1,
                        acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3]
                    );
                }
            }
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int dc0 = nt * 8 + tid_in_grp * 2;
                const int dc1 = dc0 + 1;
                const float2 ulo = __bfloat1622float2(
                    *reinterpret_cast<const __nv_bfloat162*>(ws_u + wu_base + (size_t)r_lo * 128 + dv_base + dc0)
                );
                const float2 uhi = __bfloat1622float2(
                    *reinterpret_cast<const __nv_bfloat162*>(ws_u + wu_base + (size_t)r_hi * 128 + dv_base + dc0)
                );
                s_Ucorr_T[dc0][v9p_swz_bf16(dc0, r_lo)] = (r_lo < c_len) ? __float2bfloat16(ulo.x - acc[nt][0]) : __float2bfloat16(0.0f);
                s_Ucorr_T[dc1][v9p_swz_bf16(dc1, r_lo)] = (r_lo < c_len) ? __float2bfloat16(ulo.y - acc[nt][1]) : __float2bfloat16(0.0f);
                s_Ucorr_T[dc0][v9p_swz_bf16(dc0, r_hi)] = (r_hi < c_len) ? __float2bfloat16(uhi.x - acc[nt][2]) : __float2bfloat16(0.0f);
                s_Ucorr_T[dc1][v9p_swz_bf16(dc1, r_hi)] = (r_hi < c_len) ? __float2bfloat16(uhi.y - acc[nt][3]) : __float2bfloat16(0.0f);
            }
        }
        __syncthreads();

        // Step 2: Load ws_q [64, 128] -> s_A.a64x128, compute O_inter = (Q * exp(g_cum)) @ S_prev in registers!
        for (int idx = tid; idx < 1024; idx += 128) {
            const int r = idx >> 4;
            const int c8 = (idx & 15) << 3;
            *reinterpret_cast<uint4*>(&s_A.a64x128[r][v9p_swz_bf16(r, c8)]) =
                *reinterpret_cast<const uint4*>(ws_q + kq_base + (size_t)r * 128 + c8);
        }
        __syncthreads();

        float o_inter[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            o_inter[nt][0] = 0.0f; o_inter[nt][1] = 0.0f; o_inter[nt][2] = 0.0f; o_inter[nt][3] = 0.0f;
        }
        #pragma unroll
        for (int k0 = 0; k0 < 128; k0 += 16) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_A.a64x128[r_lo][v9p_swz_bf16(r_lo, k0 + tid_in_grp * 2)]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_A.a64x128[r_hi][v9p_swz_bf16(r_hi, k0 + tid_in_grp * 2)]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_A.a64x128[r_lo][v9p_swz_bf16(r_lo, k0 + 8 + tid_in_grp * 2)]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_A.a64x128[r_hi][v9p_swz_bf16(r_hi, k0 + 8 + tid_in_grp * 2)]);
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int dv = nt * 8 + group_id;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_aux.s_bf[dv][v9p_swz_bf16(dv, k0 + tid_in_grp * 2)]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_aux.s_bf[dv][v9p_swz_bf16(dv, k0 + 8 + tid_in_grp * 2)]);
                v9p_mma_m16n8k16_bf16(
                    a0, a1, a2, a3, b0, b1,
                    o_inter[nt][0], o_inter[nt][1], o_inter[nt][2], o_inter[nt][3]
                );
            }
        }
        {
            const float eg_lo = __expf(s_g[r_lo]);
            const float eg_hi = __expf(s_g[r_hi]);
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                o_inter[nt][0] *= eg_lo;
                o_inter[nt][1] *= eg_lo;
                o_inter[nt][2] *= eg_hi;
                o_inter[nt][3] *= eg_hi;
            }
        }
        __syncthreads();

        // Step 3: M = causal(exp(g_i - g_j) * (Q @ K^T)) [64, 64] -> O_intra = M @ U_corr!
        // Compute Q @ K^T in two 64-dim K halves using s_aux.k_half[64][64], keeping acc_m[8][4] in regs.
        {
            float acc_m[8][4];
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                acc_m[nt][0] = 0.0f; acc_m[nt][1] = 0.0f; acc_m[nt][2] = 0.0f; acc_m[nt][3] = 0.0f;
            }
            #pragma unroll
            for (int khalf = 0; khalf < 2; ++khalf) {
                const int d_off = khalf * 64;
                for (int idx = tid; idx < 512; idx += 128) {
                    const int r = idx >> 3;
                    const int c8 = (idx & 7) << 3;
                    *reinterpret_cast<uint4*>(&s_aux.k_half[r][v9p_swz_bf16(r, c8)]) =
                        *reinterpret_cast<const uint4*>(ws_k + kq_base + (size_t)r * 128 + d_off + c8);
                }
                __syncthreads();
                #pragma unroll
                for (int k0 = 0; k0 < 64; k0 += 16) {
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_A.a64x128[r_lo][v9p_swz_bf16(r_lo, d_off + k0 + tid_in_grp * 2)]);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_A.a64x128[r_hi][v9p_swz_bf16(r_hi, d_off + k0 + tid_in_grp * 2)]);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_A.a64x128[r_lo][v9p_swz_bf16(r_lo, d_off + k0 + 8 + tid_in_grp * 2)]);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_A.a64x128[r_hi][v9p_swz_bf16(r_hi, d_off + k0 + 8 + tid_in_grp * 2)]);
                    #pragma unroll
                    for (int nt = 0; nt < 8; ++nt) {
                        if (nt * 8 <= m_base + 15) {
                            const int nr = nt * 8 + group_id;
                            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_aux.k_half[nr][v9p_swz_bf16(nr, k0 + tid_in_grp * 2)]);
                            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_aux.k_half[nr][v9p_swz_bf16(nr, k0 + 8 + tid_in_grp * 2)]);
                            v9p_mma_m16n8k16_bf16(
                                a0, a1, a2, a3, b0, b1,
                                acc_m[nt][0], acc_m[nt][1], acc_m[nt][2], acc_m[nt][3]
                            );
                        }
                    }
                }
                __syncthreads();
            }

            // Store causal decay-scaled M [64, 64] as BF16 in s_aux.m_bf[64][64].
            const float g_lo = s_g[r_lo];
            const float g_hi = s_g[r_hi];
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int c0 = nt * 8 + tid_in_grp * 2;
                const int c1 = c0 + 1;
                const float gc0 = s_g[c0];
                const float gc1 = s_g[c1];
                const float m0 = (r_lo >= c0) ? (acc_m[nt][0] * __expf(g_lo - gc0)) : 0.0f;
                const float m1 = (r_lo >= c1) ? (acc_m[nt][1] * __expf(g_lo - gc1)) : 0.0f;
                const float m2 = (r_hi >= c0) ? (acc_m[nt][2] * __expf(g_hi - gc0)) : 0.0f;
                const float m3 = (r_hi >= c1) ? (acc_m[nt][3] * __expf(g_hi - gc1)) : 0.0f;
                *reinterpret_cast<__nv_bfloat162*>(&s_aux.m_bf[r_lo][v9p_swz_bf16(r_lo, c0)]) = __floats2bfloat162_rn(m0, m1);
                *reinterpret_cast<__nv_bfloat162*>(&s_aux.m_bf[r_hi][v9p_swz_bf16(r_hi, c0)]) = __floats2bfloat162_rn(m2, m3);
            }
            __syncthreads();

            // Accumulate O_intra = M [64, 64] @ U_corr [64, 32] directly ON TOP of o_inter in registers!
            #pragma unroll
            for (int k0 = 0; k0 < 64; k0 += 16) {
                if (k0 < m_base + 16) {
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_aux.m_bf[r_lo][v9p_swz_bf16(r_lo, k0 + tid_in_grp * 2)]);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_aux.m_bf[r_hi][v9p_swz_bf16(r_hi, k0 + tid_in_grp * 2)]);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_aux.m_bf[r_lo][v9p_swz_bf16(r_lo, k0 + 8 + tid_in_grp * 2)]);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_aux.m_bf[r_hi][v9p_swz_bf16(r_hi, k0 + 8 + tid_in_grp * 2)]);
                    #pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const int dv = nt * 8 + group_id;
                        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_Ucorr_T[dv][v9p_swz_bf16(dv, k0 + tid_in_grp * 2)]);
                        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_Ucorr_T[dv][v9p_swz_bf16(dv, k0 + 8 + tid_in_grp * 2)]);
                        v9p_mma_m16n8k16_bf16(
                            a0, a1, a2, a3, b0, b1,
                            o_inter[nt][0], o_inter[nt][1], o_inter[nt][2], o_inter[nt][3]
                        );
                    }
                }
            }
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int dc0 = nt * 8 + tid_in_grp * 2;
                if (r_lo < c_len) {
                    const size_t out_off = (size_t)(t_start + r_lo) * 4096 + vh * 128 + dv_base + dc0;
                    raw_out[out_off]     = o_inter[nt][0] * q_scale;
                    raw_out[out_off + 1] = o_inter[nt][1] * q_scale;
                }
                if (r_hi < c_len) {
                    const size_t out_off = (size_t)(t_start + r_hi) * 4096 + vh * 128 + dv_base + dc0;
                    raw_out[out_off]     = o_inter[nt][2] * q_scale;
                    raw_out[out_off + 1] = o_inter[nt][3] * q_scale;
                }
            }
        }
        __syncthreads();

        // Step 4: S_next = exp(g_last) * S_prev + (K * exp(g_last - g))^T @ U_corr.
        // Transpose decayed K into s_A.at128x64 [128, 64] BF16!
        const float g_last = s_g[c_len - 1];
        const float dec_last = __expf(g_last);
        for (int idx = tid; idx < 4096; idx += 128) {
            const int t_l = idx >> 6;         // 0..63
            const int d2  = (idx & 63) << 1;  // 0, 2, ..., 126
            if (t_l < c_len) {
                const float fac = __expf(g_last - s_g[t_l]);
                const float2 kv = __bfloat1622float2(
                    *reinterpret_cast<const __nv_bfloat162*>(ws_k + kq_base + (size_t)t_l * 128 + d2)
                );
                s_A.at128x64[d2][v9p_swz_bf16(d2, t_l)]         = __float2bfloat16(kv.x * fac);
                s_A.at128x64[d2 + 1][v9p_swz_bf16(d2 + 1, t_l)] = __float2bfloat16(kv.y * fac);
            } else {
                s_A.at128x64[d2][v9p_swz_bf16(d2, t_l)]         = __float2bfloat16(0.0f);
                s_A.at128x64[d2 + 1][v9p_swz_bf16(d2 + 1, t_l)] = __float2bfloat16(0.0f);
            }
        }
        __syncthreads();

        // Each warp updates 32 ki-rows (2 M-tiles of 16 x 4 N-tiles of 8 = 32 dv cols).
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int ki_lo = warp_id * 32 + mt * 16 + group_id;
            const int ki_hi = ki_lo + 8;
            float acc_s[4][4];
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                acc_s[nt][0] = 0.0f; acc_s[nt][1] = 0.0f; acc_s[nt][2] = 0.0f; acc_s[nt][3] = 0.0f;
            }
            #pragma unroll
            for (int k0 = 0; k0 < 64; k0 += 16) {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_A.at128x64[ki_lo][v9p_swz_bf16(ki_lo, k0 + tid_in_grp * 2)]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_A.at128x64[ki_hi][v9p_swz_bf16(ki_hi, k0 + tid_in_grp * 2)]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_A.at128x64[ki_lo][v9p_swz_bf16(ki_lo, k0 + 8 + tid_in_grp * 2)]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_A.at128x64[ki_hi][v9p_swz_bf16(ki_hi, k0 + 8 + tid_in_grp * 2)]);
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int dv = nt * 8 + group_id;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_Ucorr_T[dv][v9p_swz_bf16(dv, k0 + tid_in_grp * 2)]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_Ucorr_T[dv][v9p_swz_bf16(dv, k0 + 8 + tid_in_grp * 2)]);
                    v9p_mma_m16n8k16_bf16(
                        a0, a1, a2, a3, b0, b1,
                        acc_s[nt][0], acc_s[nt][1], acc_s[nt][2], acc_s[nt][3]
                    );
                }
            }
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int dc0 = nt * 8 + tid_in_grp * 2;
                const int s_lo = v9p_swz_f32_s(ki_lo, dc0);
                const int s_hi = v9p_swz_f32_s(ki_hi, dc0);
                s_S_f32[ki_lo][s_lo]     = fmaf(s_S_f32[ki_lo][s_lo],     dec_last, acc_s[nt][0]);
                s_S_f32[ki_lo][s_lo + 1] = fmaf(s_S_f32[ki_lo][s_lo + 1], dec_last, acc_s[nt][1]);
                s_S_f32[ki_hi][s_hi]     = fmaf(s_S_f32[ki_hi][s_hi],     dec_last, acc_s[nt][2]);
                s_S_f32[ki_hi][s_hi + 1] = fmaf(s_S_f32[ki_hi][s_hi + 1], dec_last, acc_s[nt][3]);
            }
        }
        __syncthreads();
    }

    // Store final updated S_tile [128, 32] FP32 -> BF16 ONCE via coalesced uint4 stores!
    for (int idx = tid; idx < 512; idx += 128) {
        const int ki = idx >> 2;
        const int c8 = (idx & 3) << 3;
        __nv_bfloat162 b2[4];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int d0 = v9p_swz_f32_s(ki, c8 + p * 2);
            b2[p] = __floats2bfloat162_rn(s_S_f32[ki][d0], s_S_f32[ki][d0 + 1]);
        }
        *reinterpret_cast<uint4*>(head_state + (size_t)ki * 128 + dv_base + c8) =
            *reinterpret_cast<const uint4*>(b2);
    }

    v9p_pdl_launch_dependents();
}

// 2. Fused GDN 4-way input projection + 4-tap causal conv1d + SiLU for B = 1..8 (same ABI and
//    semantics as `fused_gdn_in_proj_4way_conv_b8_sm120`): qkv / z rows through the m16n8k16
//    NVFP4 helper (16 rows per block), a / b as BF16 F32 dot products (1 row per block).
//    qkv tile: threads 0..15 each run one channel's conv over tokens 0..B-1 in order, rolling
//    conv_state and writing the conv_ckpt slot after every token t < B - 1.
// Grid: ((N_qkv + 15) / 16 + (N_z + 15) / 16 + N_a + N_b, 1, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 4) void fused_gdn_in_proj_4way_conv_tc_b8_v17_sm120(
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
    const int b_start = a_start + N_a;
    if (blk >= b_start + N_b || B < 1 || B > 8) return;

    __shared__ __align__(16) float s_red[4][32][4];
    __shared__ float s_red_ab[8][4];
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    if (blk >= a_start) {
        const bool is_a = blk < b_start;
        pdl_wait_primary();
        gemv_bf16_1row_b8_v17_sm120(
            is_a ? W_a_bf16 : W_b_bf16, X_f32, is_a ? Y_a : Y_b, is_a ? N_a : N_b, K,
            is_a ? blk - a_start : blk - b_start, tid, B, s_red_ab
        );
        pdl_launch_dependents();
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

    if (!is_qkv || conv_state == nullptr) {
        tc_tile_store_f32_v17_sm120(
            s_red,
            acc,
            is_qkv ? Y_qkv : Y_z,
            is_qkv ? qkv_tensor_scale : z_tensor_scale,
            n_rows,
            B,
            row_base,
            tid
        );
        return;
    }

    tc_tile_stash_v17_sm120(s_red, acc, tid);
    __shared__ float s_conv[48];
    const int valid_ch = min(16, max(0, N_qkv - row_base));
    const int valid_elems = valid_ch * 3;
    const size_t base_st_off = (size_t)row_base * 3;
    if (tid < valid_elems) {
        s_conv[tid] = conv_state[base_st_off + tid];
    }
    __syncthreads();

    const int row = row_base + tid;
    const bool active_row = (tid < 16) && (row < N_qkv);
    float2 w01 = make_float2(0.0f, 0.0f);
    float2 w23 = make_float2(0.0f, 0.0f);
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
    if (active_row) {
        const uint2 cw_raw = *reinterpret_cast<const uint2*>(conv_w + (size_t)row * 4);
        const __nv_bfloat162* cw2 = reinterpret_cast<const __nv_bfloat162*>(&cw_raw);
        w01 = __bfloat1622float2(cw2[0]);
        w23 = __bfloat1622float2(cw2[1]);
        s0 = s_conv[tid * 3];
        s1 = s_conv[tid * 3 + 1];
        s2 = s_conv[tid * 3 + 2];
    }
    const int l_row = (tid & 7) << 2;
    const int j_row = (tid >> 3) << 1;

    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        if (t < B) {
            if (active_row) {
                const float cur = tc_tile_sum_v17_sm120(s_red, l_row | (t >> 1), j_row | (t & 1)) * qkv_tensor_scale;
                const float y = fmaf(s0, w01.x, fmaf(s1, w01.y, fmaf(s2, w23.x, cur * w23.y)));
                s0 = s1;
                s1 = s2;
                s2 = cur;
                if (conv_ckpt_base != nullptr && t < B - 1) {
                    s_conv[tid * 3]     = s0;
                    s_conv[tid * 3 + 1] = s1;
                    s_conv[tid * 3 + 2] = s2;
                }
                Y_qkv[(size_t)t * N_qkv + row] = silu_f(y);
            }
            if (conv_ckpt_base != nullptr && t < B - 1) {
                __syncthreads();
                if (tid < valid_elems) {
                    conv_ckpt_base[(size_t)t * conv_ckpt_slot_stride_elems + base_st_off + tid] = s_conv[tid];
                }
                __syncthreads();
            }
        }
    }

    if (active_row) {
        s_conv[tid * 3]     = s0;
        s_conv[tid * 3 + 1] = s1;
        s_conv[tid * 3 + 2] = s2;
    }
    __syncthreads();
    if (tid < valid_elems) {
        conv_state[base_st_off + tid] = s_conv[tid];
    }
}

// ============================================================================
// V25-1: multi-slot K-token GDN causal conv1d + SiLU with read-only pre-step state + history.
// ============================================================================
// st = conv_state_ptrs[c] ([8192, 3] f32, [x(t-3), x(t-2), x(t-1)]) is only read, so it stays the
// clean pre-verify snapshot. History row i of slot c is conv_history_out[(c * (K + 3) + i) * 8192 + ch]
// = [s0, s1, s2, x0, ..., x_{K-1}][i]; the committed state after adv rows is history rows
// adv .. adv + 2 (see V25-2). Same FMA order as `gdn_shift_conv_silu_v13_sm120`.
// Grid: (32, C, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void gdn_conv1d_silu_multi_slot_verify_v25_sm120(
    const float* __restrict__ qkv_raw,           // [C * K, 8192] raw (pre-conv)
    const __nv_bfloat16* __restrict__ conv_w,    // [8192, 4] bf16 (0 = oldest, 3 = current)
    float* const* __restrict__ conv_state_ptrs,  // [C] -> [8192, 3] f32 (read-only here)
    float* __restrict__ qkv_out,                 // [C * K, 8192] f32 post conv + SiLU
    float* __restrict__ conv_history_out,        // [C, K + 3, 8192] f32 (nullable)
    int C,
    int K
) {
    const int ch = blockIdx.x * 256 + threadIdx.x;
    const int c = blockIdx.y;
    if (ch >= 8192 || c >= C || c >= V25_MAX_SLOTS || K < 1 || K > V25_MAX_K) return;

    const uint2 cw_raw = *reinterpret_cast<const uint2*>(conv_w + (size_t)ch * 4);
    const __nv_bfloat162* cw2 = reinterpret_cast<const __nv_bfloat162*>(&cw_raw);
    const float2 w01 = __bfloat1622float2(cw2[0]);
    const float2 w23 = __bfloat1622float2(cw2[1]);

    pdl_wait_primary();

    const float* r = conv_state_ptrs[c] + (size_t)ch * 3;
    float s0 = r[0];
    float s1 = r[1];
    float s2 = r[2];
    float* hist = (conv_history_out != nullptr)
        ? conv_history_out + (size_t)c * (K + 3) * 8192 + ch
        : nullptr;
    if (hist != nullptr) {
        hist[0] = s0;
        hist[8192] = s1;
        hist[2 * 8192] = s2;
    }

    const float* x_row = qkv_raw + (size_t)c * K * 8192 + ch;
    float* y_row = qkv_out + (size_t)c * K * 8192 + ch;
    for (int k = 0; k < K; ++k) {
        const float x0 = x_row[(size_t)k * 8192];
        y_row[(size_t)k * 8192] = silu_f(fmaf(s0, w01.x, fmaf(s1, w01.y, fmaf(s2, w23.x, x0 * w23.y))));
        if (hist != nullptr) hist[(size_t)(k + 3) * 8192] = x0;
        s0 = s1;
        s1 = s2;
        s2 = x0;
    }
    pdl_launch_dependents();
}

// ============================================================================
// V25-2: commit the post-num_accepted[c] GDN conv state for ALL layers and ALL slots in one launch.
// ============================================================================
// conv_history_pool: [num_layers, C, K + 3, 8192] f32 (layer l's slice is V25-1's conv_history_out).
// state[ch * 3 + j] = hist[adv + j], adv = num_accepted[c] clamped to 0..K.
// Grid: (32, C, num_layers), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void gdn_conv_rollback_all30_multi_slot_v25_sm120(
    const float* __restrict__ conv_history_pool,     // [num_layers, C, K + 3, 8192] f32
    float* const* __restrict__ conv_state_ptrs_all30,// [num_layers * max_slots_stride] -> [8192, 3] f32
    const int32_t* __restrict__ num_accepted,        // [C] in 1..=K
    int max_slots_stride,
    int num_layers,
    int C,
    int K
) {
    const int ch = blockIdx.x * 256 + threadIdx.x;
    const int c = blockIdx.y;
    const int layer = blockIdx.z;
    if (ch >= 8192 || c >= C || c >= V25_MAX_SLOTS || layer >= num_layers || K < 1 || K > V25_MAX_K) {
        return;
    }

    pdl_wait_primary();

    const int adv = min(max(num_accepted[c], 0), K);
    const float* hist =
        conv_history_pool + ((size_t)(layer * C + c) * (K + 3) + adv) * 8192 + ch;
    float* st = conv_state_ptrs_all30[(size_t)layer * max_slots_stride + c] + (size_t)ch * 3;
    const float h0 = hist[0];
    const float h1 = hist[8192];
    const float h2 = hist[2 * 8192];
    st[0] = h0;
    st[1] = h1;
    st[2] = h2;
    pdl_launch_dependents();
}

// ============================================================================
// V27-2: chunk-16 GDN prefill prep (parallel over every (chunk, v_head)).
// ============================================================================
// Warp 0: g, beta and the inclusive cumsum G of the chunk (tail rows: g = beta = 0).
// All warps: L2-normalized FP32 q / k rows (even v_heads also store them to ws_q / ws_k, which
// are indexed by k_head). Each thread then forms 2 entries of K K^T and Q K^T in FP32, builds
// L and mqk, and lane j of warp 0 solves column j of T = (I + L)^-1 by forward substitution in
// a fully unrolled register column (T[i][j] = -sum_{m < i} L[i][m] T[m][j]).
// Static SMEM: 17,600 B.
// Grid: (num_chunks, 32, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 4) void gdn_prefill_tc_chunk16_prep_v27_sm120(
    const float* __restrict__ qkv,             // [B, 8192] post conv1d + SiLU (2048 Q | 2048 K | 4096 V)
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
            const float* row = qkv + (size_t)(t0 + i) * 8192;
            const float4 qr = *reinterpret_cast<const float4*>(row + kh * 128 + (lane << 2));
            const float4 kr = *reinterpret_cast<const float4*>(row + 2048 + kh * 128 + (lane << 2));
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
        const float* v_head = qkv + 4096 + vh * 128 + vc;
        float* out_head = out + (size_t)vh * 128 + vc;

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
                if (g < c_len) v_lo = *reinterpret_cast<const float2*>(v_head + (size_t)(t0 + g) * 8192);
                if (g + 8 < c_len) v_hi = *reinterpret_cast<const float2*>(v_head + (size_t)(t0 + g + 8) * 8192);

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
    float* out,                                                     // [C * K, 4096] (written by 8 CTAs, read via __ldcg by last CTA)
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
    }
    __syncthreads();
    if (s_last) {
        __threadfence();
        if (tid == 0) head_done[c * 32 + vh] = 0u;
        const float nw = __bfloat162float(norm_w[tid]);
        for (int k_step = 0; k_step < K; ++k_step) {
            const size_t idx = ((size_t)c * K + k_step) * 4096 + (size_t)vh * 128 + tid;
            const float yv = __ldcg(out + idx);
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

// ============================================================================
// V34-47 (V15 Batch 4B / Batch 7C): L2-Resident BF16-WS 2-Warp GDN Recurrence, Grid (8, 32, 1)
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
        uint32_t bh0, bh1;

        // P = K S0 and QS = Q S0 (single BF16 MMA: A is BF16, S accumulates in full FP32).
        float pacc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float qacc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            acc_to_bfrag_bf16_v34(s_acc[ks], bh0, bh1);
            lds_afrag_bf16_v34(&s_kh[0][0], V27_GDN_LD, 0, ks * 16, g, tq, ah);
            mma_m16n8k16_bf16_f32_sm120(ah[0], ah[1], ah[2], ah[3], bh0, bh1, pacc);
            lds_afrag_bf16_v34(&s_qh[0][0], V27_GDN_LD, 0, ks * 16, g, tq, ah);
            mma_m16n8k16_bf16_f32_sm120(ah[0], ah[1], ah[2], ah[3], bh0, bh1, qacc);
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
        acc_to_bfrag_bf16_v34(pacc, bh0, bh1);
        lds_afrag_bf16_v34(&s_solh[0][0], 16, 0, 0, g, tq, ah);
        float dacc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        mma_m16n8k16_bf16_f32_sm120(ah[0], ah[1], ah[2], ah[3], bh0, bh1, dacc);

        // Y = diag(exp(G)) QS + mqk Delta, scaled by 1 / sqrt(128).
        acc_to_bfrag_bf16_v34(dacc, bh0, bh1);
        lds_afrag_bf16_v34(&s_mqkh[0][0], 16, 0, 0, g, tq, ah);
        qacc[0] *= pre_lo;
        qacc[1] *= pre_lo;
        qacc[2] *= pre_hi;
        qacc[3] *= pre_hi;
        mma_m16n8k16_bf16_f32_sm120(ah[0], ah[1], ah[2], ah[3], bh0, bh1, qacc);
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
        acc_to_bfrag_bf16_v34(dacc, bh0, bh1);
        const float dec_last = __expf(g_last);
        #pragma unroll
        for (int mt = 0; mt < 8; ++mt) {
            lds_afrag_bf16_v34<true>(&s_kth[0][0], 16, mt * 16, 0, g, tq, ah);
            #pragma unroll
            for (int e = 0; e < 4; ++e) s_acc[mt][e] *= dec_last;
            mma_m16n8k16_bf16_f32_sm120(ah[0], ah[1], ah[2], ah[3], bh0, bh1, s_acc[mt]);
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
