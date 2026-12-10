// Qwen4-VL Blackwell Vision Encoder (ViT) kernels and Layer-1 PLE / Engram n-gram gather/conv kernels.
#pragma once

// Exact Layer-1 PLE Engram kernel matching SGLang qwen4_exp.py lines 1575-1662 verbatim:
//   - GemmaRMSNorm on Q & K -> dot / sqrt(2048) -> signed-sqrt gate -> sigmoid
//   - gated_v = gate * ple_v -> GemmaRMSNorm BEFORE causal depthwise conv1d (k=4, dilation=3, state_len=9)
//   - residual output: hc_streams[t, s] = q + gated_v + silu(conv_raw)
// Grid: (4, 1, 1) (1 block per stream s=0..3, sequential over t=0..B-1), Block: (256, 1, 1).
extern "C" __global__ void fused_ple_engram_layer1_exact_4x2048(
    float* __restrict__ hc_streams,               // [B, 8192] f32 (in-place residual add)
    const float* __restrict__ ple_k,              // [B, 8192] f32
    const float* __restrict__ ple_v,              // [B, 2048] f32
    const __nv_bfloat16* __restrict__ norm_q_w,   // [8192] bf16 (Gemma 1 + w)
    const __nv_bfloat16* __restrict__ norm_k_w,   // [8192] bf16 (Gemma 1 + w)
    const __nv_bfloat16* __restrict__ norm_conv_w,// [8192] bf16 (Gemma 1 + w)
    const __nv_bfloat16* __restrict__ conv1d_w,   // [8192, 4] bf16 (causal depthwise k=4, dilation=3)
    float* __restrict__ conv_state,               // [8192, 9] f32 (rolling last 9 normed gated_v tokens)
    float eps,
    int B
) {
    if (B <= 0) return;

    const int s = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int s_base = s * 2048;

    __shared__ float s_red[2][8];
    __shared__ float s_scalar[2];

    const float inv_sqrt_2048 = rsqrtf(2048.0f);

    for (int t = 0; t < B; ++t) {
        const size_t t_stream_base = (size_t)t * 8192 + s_base;
        const size_t t_v_base = (size_t)t * 2048;

        // 1-2. Compute GemmaRMSNorm denominators for q and k in one pair of reductions.
        float q[8], k[8];
        float q_sq = 0.0f;
        float k_sq = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int col = tid + j * 256;
            const float qv = hc_streams[t_stream_base + col];
            const float kv = ple_k[t_stream_base + col];
            q[j] = qv;
            k[j] = kv;
            q_sq = fmaf(qv, qv, q_sq);
            k_sq = fmaf(kv, kv, k_sq);
        }

        const float q_ws = warp_reduce_sum(q_sq);
        const float k_ws = warp_reduce_sum(k_sq);
        if (lane == 0) {
            s_red[0][warp_id] = q_ws;
            s_red[1][warp_id] = k_ws;
        }
        __syncthreads();
        if (tid < 32) {
            const float tq = warp_reduce_sum((tid < 8) ? s_red[0][tid] : 0.0f);
            const float tk = warp_reduce_sum((tid < 8) ? s_red[1][tid] : 0.0f);
            if (tid == 0) {
                s_scalar[0] = rsqrtf(tq / 2048.0f + eps);
                s_scalar[1] = rsqrtf(tk / 2048.0f + eps);
            }
        }
        __syncthreads();
        const float inv_q = s_scalar[0];
        const float inv_k = s_scalar[1];

        // 3-4. Dot(q_norm, k_norm) / sqrt(2048) -> signed-sqrt gate -> sigmoid.
        float local_dot = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int ch = s_base + tid + j * 256;
            const float qn = q[j] * inv_q * (1.0f + __bfloat162float(norm_q_w[ch]));
            const float kn = k[j] * inv_k * (1.0f + __bfloat162float(norm_k_w[ch]));
            local_dot = fmaf(qn, kn, local_dot);
        }

        const float dot_ws = warp_reduce_sum(local_dot);
        if (lane == 0) s_red[0][warp_id] = dot_ws;
        __syncthreads();
        if (tid < 32) {
            const float td = warp_reduce_sum((tid < 8) ? s_red[0][tid] : 0.0f);
            if (tid == 0) {
                const float g = td * inv_sqrt_2048;
                const float g_sign = (g > 0.0f) ? 1.0f : ((g < 0.0f) ? -1.0f : 0.0f);
                s_scalar[0] = sigmoid_f(sqrtf(fmaxf(fabsf(g), 1e-6f)) * g_sign);
            }
        }
        __syncthreads();
        const float gate = s_scalar[0];

        // 5-6. Compute gated_v = gate * ple_v and its GemmaRMSNorm denominator (BEFORE conv1d!).
        float gv_sq = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int col = tid + j * 256;
            const float gv = gate * ple_v[t_v_base + col];
            k[j] = gv; // reuse k[] registers for gated_v
            gv_sq = fmaf(gv, gv, gv_sq);
        }

        const float gv_ws = warp_reduce_sum(gv_sq);
        if (lane == 0) s_red[0][warp_id] = gv_ws;
        __syncthreads();
        if (tid < 32) {
            const float tgv = warp_reduce_sum((tid < 8) ? s_red[0][tid] : 0.0f);
            if (tid == 0) s_scalar[0] = rsqrtf(tgv / 2048.0f + eps);
        }
        __syncthreads();
        const float inv_gv = s_scalar[0];

        // 7-8. Apply norm_conv, causal depthwise conv1d (k=4, dilation=3) on rolling 9-token state,
        //      and write hc_streams = q + gated_v + silu(conv_raw).
        #pragma unroll 1
        for (int j = 0; j < 8; ++j) {
            const int col = tid + j * 256;
            const int ch = s_base + col;
            const float gv_val = k[j];
            const float gv_norm = gv_val * inv_gv * (1.0f + __bfloat162float(norm_conv_w[ch]));

            const uint2 cw_raw = *reinterpret_cast<const uint2*>(conv1d_w + (size_t)ch * 4);
            const __nv_bfloat162* cw2 = reinterpret_cast<const __nv_bfloat162*>(&cw_raw);
            const float2 w01 = __bfloat1622float2(cw2[0]);
            const float2 w23 = __bfloat1622float2(cw2[1]);

            float* st_ptr = conv_state + (size_t)ch * 9;
            const float s0 = st_ptr[0];
            const float s1 = st_ptr[1];
            const float s2 = st_ptr[2];
            const float s3 = st_ptr[3];
            const float s4 = st_ptr[4];
            const float s5 = st_ptr[5];
            const float s6 = st_ptr[6];
            const float s7 = st_ptr[7];
            const float s8 = st_ptr[8];

            const float conv_raw = fmaf(s0, w01.x, fmaf(s3, w01.y, fmaf(s6, w23.x, gv_norm * w23.y)));

            st_ptr[0] = s1;
            st_ptr[1] = s2;
            st_ptr[2] = s3;
            st_ptr[3] = s4;
            st_ptr[4] = s5;
            st_ptr[5] = s6;
            st_ptr[6] = s7;
            st_ptr[7] = s8;
            st_ptr[8] = gv_norm;

            hc_streams[t_stream_base + col] = q[j] + gv_val + silu_f(conv_raw);
        }
    }
}

// dst[m, n] = src[m, n] + bf16(bias[n]) + (residual ? residual[m, n] : 0).
// Safe for dst aliasing src or residual.
// Grid: ((M * N_out + 255) / 256, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void vit_add_bias_residual_f32(
    const float* __restrict__ src,          // [M, N_out] f32
    const __nv_bfloat16* __restrict__ bias, // [N_out] bf16
    const float* __restrict__ residual,     // [M, N_out] f32 or nullptr
    float* __restrict__ dst,                // [M, N_out] f32
    int M,
    int N_out
) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t)M * N_out;
    if (idx >= total) return;
    const int col = (int)(idx % (size_t)N_out);
    float v = src[idx] + __bfloat162float(bias[col]);
    if (residual != nullptr) {
        v += residual[idx];
    }
    dst[idx] = v;
}

// Accepts raw FP8 E4M3 n-gram rows ([B, 2048] -> 4x smaller PCIe 5.0 H2D transfer) and
// dequantizes to F32 on GPU using native Blackwell __nv_cvt_fp8x2_to_halfraw2 right before Layer 1 PLE.
// Grid: ((total / 16 + 255) / 256, 1, 1) (grid-stride safe for any launch size), Block: (256, 1, 1).
extern "C" __global__ void dequant_fp8_engram_to_f32(
    const uint8_t* __restrict__ src_fp8,
    float* __restrict__ dst_f32,
    float weight_scale,
    int total
) {
    if (total <= 0) return;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    const int vec_count = total >> 4;
    const uint4* src_v = reinterpret_cast<const uint4*>(src_fp8);
    float4* dst_v = reinterpret_cast<float4*>(dst_f32);

    for (int i = tid; i < vec_count; i += stride) {
        const uint4 raw = ld_cs_u4(src_v + i);
        const uint16_t* pairs = reinterpret_cast<const uint16_t*>(&raw);
        const float2 f0 = fp8x2_to_f2(pairs[0]);
        const float2 f1 = fp8x2_to_f2(pairs[1]);
        const float2 f2 = fp8x2_to_f2(pairs[2]);
        const float2 f3 = fp8x2_to_f2(pairs[3]);
        const float2 f4 = fp8x2_to_f2(pairs[4]);
        const float2 f5 = fp8x2_to_f2(pairs[5]);
        const float2 f6 = fp8x2_to_f2(pairs[6]);
        const float2 f7 = fp8x2_to_f2(pairs[7]);
        const size_t base = (size_t)i << 2;
        dst_v[base]     = make_float4(f0.x * weight_scale, f0.y * weight_scale, f1.x * weight_scale, f1.y * weight_scale);
        dst_v[base + 1] = make_float4(f2.x * weight_scale, f2.y * weight_scale, f3.x * weight_scale, f3.y * weight_scale);
        dst_v[base + 2] = make_float4(f4.x * weight_scale, f4.y * weight_scale, f5.x * weight_scale, f5.y * weight_scale);
        dst_v[base + 3] = make_float4(f6.x * weight_scale, f6.y * weight_scale, f7.x * weight_scale, f7.y * weight_scale);
    }

    const int tail_start = vec_count << 4;
    for (int idx = tail_start + tid; idx < total; idx += stride) {
        const uint16_t pair = (uint16_t)src_fp8[idx];
        dst_f32[idx] = fp8x2_to_f2(pair).x * weight_scale;
    }
}

// Item E: Fast BF16 -> per-tensor FP8 E4M3 quantization for ViT weights & activations (enables
// full-rate 214 TFLOPS FP8 Tensor Core ViT GEMMs on Blackwell GB10).
// Step 1: reduce per-tensor absmax into `*d_scale = max(absmax / 448.0f, 1e-12f)`.
extern "C" __global__ void vit_bf16_absmax_scale_f32(
    const __nv_bfloat16* __restrict__ src,
    float* __restrict__ d_scale,
    int total
) {
    __shared__ float s_max[256];
    const int tid = threadIdx.x;
    const int gid = blockIdx.x * blockDim.x + tid;
    const int stride = gridDim.x * blockDim.x;
    float local_max = 0.0f;
    // Vectorized 16-byte (8x BF16) loads saturate LPDDR5X bandwidth on GB10.
    const int vec_n = total >> 3;
    const uint4* __restrict__ src_v = reinterpret_cast<const uint4*>(src);
    for (int vi = gid; vi < vec_n; vi += stride) {
        const uint4 pack = src_v[vi];
        const __nv_bfloat16* elems = reinterpret_cast<const __nv_bfloat16*>(&pack);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float v = fabsf(__bfloat162float(elems[j]));
            if (v > local_max) local_max = v;
        }
    }
    const int tail_start = vec_n << 3;
    for (int i = tail_start + gid; i < total; i += stride) {
        const float v = fabsf(__bfloat162float(src[i]));
        if (v > local_max) local_max = v;
    }
    s_max[tid] = local_max;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off && s_max[tid + off] > s_max[tid]) {
            s_max[tid] = s_max[tid + off];
        }
        __syncthreads();
    }
    if (tid == 0) {
        const float scale = fmaxf(s_max[0] / 448.0f, 1e-12f);
        // Atomic float max for non-negative floats via int bitcast.
        atomicMax(reinterpret_cast<int*>(d_scale), __float_as_int(scale));
    }
}

// Step 2: vectorized BF16 -> FP8 E4M3 quantization (`q = clamp(x / scale, -448, 448)`).
extern "C" __global__ void vit_bf16_to_fp8_e4m3_tensor(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst_fp8,
    const float* __restrict__ d_scale,
    int total
) {
    const float inv_scale = 1.0f / fmaxf(*d_scale, 1e-12f);
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    const int vec_n = total >> 3;
    const uint4* __restrict__ src_v = reinterpret_cast<const uint4*>(src);
    uint2* __restrict__ dst_v = reinterpret_cast<uint2*>(dst_fp8);
    for (int vi = gid; vi < vec_n; vi += stride) {
        const uint4 pack = src_v[vi];
        const __nv_bfloat16* elems = reinterpret_cast<const __nv_bfloat16*>(&pack);
        uint8_t q[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float v = __bfloat162float(elems[j]) * inv_scale;
            const float clamped = fminf(fmaxf(v, -448.0f), 448.0f);
            q[j] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(clamped, __NV_SATFINITE, __NV_E4M3));
        }
        uint2 out_pack;
        out_pack.x = static_cast<uint32_t>(q[0]) | (static_cast<uint32_t>(q[1]) << 8)
            | (static_cast<uint32_t>(q[2]) << 16) | (static_cast<uint32_t>(q[3]) << 24);
        out_pack.y = static_cast<uint32_t>(q[4]) | (static_cast<uint32_t>(q[5]) << 8)
            | (static_cast<uint32_t>(q[6]) << 16) | (static_cast<uint32_t>(q[7]) << 24);
        dst_v[vi] = out_pack;
    }
    const int tail_start = vec_n << 3;
    for (int i = tail_start + gid; i < total; i += stride) {
        const float v = __bfloat162float(src[i]) * inv_scale;
        const float clamped = fminf(fmaxf(v, -448.0f), 448.0f);
        dst_fp8[i] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(clamped, __NV_SATFINITE, __NV_E4M3));
    }
}

// V8-P1: GPU-side zero-rollback PLE 9-tap conv-state splice after MTP reject.
//   - Splices `ple_conv_live[c, 0..8] = pre[c, adv..8] ++ post[c, 9 - verify_b .. 9 - verify_b + adv - 1]`
//   - Buffers all 9 output taps in registers BEFORE storing so `ple_conv_live` MAY alias `ple_conv_post`!
// Grid: (32, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void splice_ple_conv_state_after_reject_gpu(
    const float* __restrict__ ple_conv_pre, // [8192, 9]
    const float* ple_conv_post,             // [8192, 9] (may alias ple_conv_live!)
    float* ple_conv_live,                   // [8192, 9] (may alias ple_conv_post!)
    int verify_b,                           // 2..=8
    int adv                                 // 1..verify_b
) {
    pdl_wait_primary();

    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < 8192 && verify_b >= 2 && verify_b <= 8 && adv >= 1 && adv < verify_b) {
        const size_t base = (size_t)c * 9;
        const int keep_pre = 9 - adv;
        const int post_g0_off = 9 - verify_b;
        float out[9];
        #pragma unroll
        for (int k = 0; k < 9; ++k) {
            if (k < keep_pre) {
                out[k] = ple_conv_pre[base + adv + k];
            } else {
                out[k] = ple_conv_post[base + post_g0_off + (k - keep_pre)];
            }
        }
        #pragma unroll
        for (int k = 0; k < 9; ++k) {
            ple_conv_live[base + k] = out[k];
        }
    }

    pdl_launch_dependents();
}

// 3.2: BF16 Tensor Core varlen FlashAttention-2 for 27-block ViT (D = 72 padded to 80, H = 16):
//   - Br = 64, Bc = 64, 4 warps = 128 threads (16 query rows/warp), fused 2D RoPE on Q/K load!
//   - Accepts BF16 `qkv [N, 3456]` and writes BF16 `attn_out [N, 1152]` directly (100% pure BF16 ViT!).
//   - Exact cu_seqlens per-image bidirectional isolation, zero cross-image leakage.
// Grid: (16, (N + 63) / 64, 1), Block: (128, 1, 1). Static SMEM: ~30.5 KiB (<= 40 KiB, 3 blocks/SM!).
extern "C" __global__ __launch_bounds__(128, 2) void vit_2d_rope_attn_tc_bf16_sm120(
    const __nv_bfloat16* __restrict__ qkv,  // [N, 3456] bf16 (bias already applied)
    const float* __restrict__ cos_tbl,      // [N, 36] f32
    const float* __restrict__ sin_tbl,      // [N, 36] f32
    const int32_t* __restrict__ cu_seqlens, // [num_imgs + 1] int32
    __nv_bfloat16* __restrict__ attn_out,   // [N, 1152] bf16
    int num_imgs,
    int N
) {
    v9p_pdl_wait_primary();

    const int h = blockIdx.x;
    const int q_start = blockIdx.y * 64;
    if (h >= 16 || num_imgs <= 0 || q_start >= N) return;

    const int q_len = min(64, N - q_start);
    const int tid = threadIdx.x;       // 0..127
    const int warp_id = tid >> 5;      // 0..3
    const int lane = tid & 31;         // 0..31
    const int group_id = lane >> 2;    // 0..7
    const int tid_in_grp = lane & 3;   // 0..3
    const float scale = rsqrtf(72.0f);

    // Total static SMEM: 10240 + 10240 + 9504 + 256 + 256 + 8 = 30,504 B (~29.8 KiB <= 40 KiB!).
    __shared__ __align__(16) __nv_bfloat16 s_q[64][80];
    __shared__ __align__(16) __nv_bfloat16 s_k[64][80];
    __shared__ __align__(16) __nv_bfloat16 s_v_T[72][66]; // stride 66 BF16 = 132 B = 33 banks (0 conflicts!)
    __shared__ int32_t s_seg_start[64];
    __shared__ int32_t s_seg_end[64];
    __shared__ int32_t s_tile_range[2];

    // 1. Binary search cu_seqlens for all 64 query tokens in parallel.
    if (tid < 64) {
        const int qt = q_start + tid;
        if (qt < N) {
            int lo = 0;
            int hi = num_imgs;
            while (lo + 1 < hi) {
                const int mid = (lo + hi) >> 1;
                if (cu_seqlens[mid] <= qt) lo = mid;
                else hi = mid;
            }
            s_seg_start[tid] = cu_seqlens[lo];
            s_seg_end[tid]   = cu_seqlens[lo + 1];
        } else {
            s_seg_start[tid] = N;
            s_seg_end[tid]   = 0;
        }
    }
    __syncthreads();

    if (warp_id == 0 && v9p_elect_one()) {
        int ts = N;
        int te = 0;
        #pragma unroll
        for (int i = 0; i < 64; ++i) {
            if (s_seg_start[i] < ts) ts = s_seg_start[i];
            if (s_seg_end[i] > te) te = s_seg_end[i];
        }
        s_tile_range[0] = ts;
        s_tile_range[1] = te;
    }

    // 2. Cooperatively load + 2D-RoPE rotate Q [64, 72] -> s_q[64][80] (zero-pad dims 72..79).
    for (int idx = tid; idx < 64 * 40; idx += 128) {
        const int ql = idx / 40;
        const int p  = idx - ql * 40; // 0..39
        if (p < 36) {
            if (ql < q_len) {
                const int qt = q_start + ql;
                const __nv_bfloat16* qp = qkv + (size_t)qt * 3456 + h * 72;
                const float q0 = __bfloat162float(qp[p]);
                const float q1 = __bfloat162float(qp[p + 36]);
                const float c  = cos_tbl[(size_t)qt * 36 + p];
                const float s  = sin_tbl[(size_t)qt * 36 + p];
                s_q[ql][p]      = __float2bfloat16((q0 * c - q1 * s) * scale);
                s_q[ql][p + 36] = __float2bfloat16((q1 * c + q0 * s) * scale);
            } else {
                s_q[ql][p]      = __float2bfloat16(0.0f);
                s_q[ql][p + 36] = __float2bfloat16(0.0f);
            }
        } else {
            const int pad_d = 72 + (p - 36) * 2;
            s_q[ql][pad_d]     = __float2bfloat16(0.0f);
            s_q[ql][pad_d + 1] = __float2bfloat16(0.0f);
        }
    }
    __syncthreads();

    const int tile_start = s_tile_range[0];
    const int tile_end   = s_tile_range[1];
    const int r_lo_local = warp_id * 16 + group_id;
    const int r_hi_local = r_lo_local + 8;
    const int seg_s_lo = s_seg_start[r_lo_local];
    const int seg_e_lo = s_seg_end[r_lo_local];
    const int seg_s_hi = s_seg_start[r_hi_local];
    const int seg_e_hi = s_seg_end[r_hi_local];

    float m_lo = -3.402823466e+38f;
    float m_hi = -3.402823466e+38f;
    float l_lo = 0.0f;
    float l_hi = 0.0f;
    float o_acc[9][4]; // 9 * 8 = 72 exact ViT head_dim!
    #pragma unroll
    for (int dt = 0; dt < 9; ++dt) {
        o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f; o_acc[dt][2] = 0.0f; o_acc[dt][3] = 0.0f;
    }

    for (int kb = tile_start; kb < tile_end; kb += 64) {
        const int tile_len = min(64, tile_end - kb);

        // Cooperatively load + 2D-RoPE rotate K [64, 72] -> s_k[64][80] and V -> s_v_T[72][66]!
        for (int idx = tid; idx < 64 * 40; idx += 128) {
            const int kl = idx / 40;
            const int p  = idx - kl * 40;
            if (p < 36) {
                if (kl < tile_len) {
                    const int kt = kb + kl;
                    const __nv_bfloat16* kp = qkv + (size_t)kt * 3456 + 1152 + h * 72;
                    const __nv_bfloat16* vp = qkv + (size_t)kt * 3456 + 2304 + h * 72;
                    const float k0 = __bfloat162float(kp[p]);
                    const float k1 = __bfloat162float(kp[p + 36]);
                    const float c  = cos_tbl[(size_t)kt * 36 + p];
                    const float s  = sin_tbl[(size_t)kt * 36 + p];
                    s_k[kl][p]      = __float2bfloat16(k0 * c - k1 * s);
                    s_k[kl][p + 36] = __float2bfloat16(k1 * c + k0 * s);
                    s_v_T[p][kl]      = vp[p];
                    s_v_T[p + 36][kl] = vp[p + 36];
                } else {
                    s_k[kl][p]      = __float2bfloat16(0.0f);
                    s_k[kl][p + 36] = __float2bfloat16(0.0f);
                    s_v_T[p][kl]      = __float2bfloat16(0.0f);
                    s_v_T[p + 36][kl] = __float2bfloat16(0.0f);
                }
            } else {
                const int pad_d = 72 + (p - 36) * 2;
                s_k[kl][pad_d]     = __float2bfloat16(0.0f);
                s_k[kl][pad_d + 1] = __float2bfloat16(0.0f);
            }
        }
        __syncthreads();

        // S [16, 64] = Q [16, 80] @ K [64, 80]^T (5 k=16 MMA steps x 8 N-tiles).
        float s_sc[8][4];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            s_sc[nt][0] = 0.0f; s_sc[nt][1] = 0.0f; s_sc[nt][2] = 0.0f; s_sc[nt][3] = 0.0f;
        }
        #pragma unroll
        for (int k0 = 0; k0 < 80; k0 += 16) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_q[r_lo_local][k0 + tid_in_grp * 2]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_q[r_hi_local][k0 + tid_in_grp * 2]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_q[r_lo_local][k0 + 8 + tid_in_grp * 2]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_q[r_hi_local][k0 + 8 + tid_in_grp * 2]);
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int kl = nt * 8 + group_id;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_k[kl][k0 + tid_in_grp * 2]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_k[kl][k0 + 8 + tid_in_grp * 2]);
                v9p_mma_m16n8k16_bf16(
                    a0, a1, a2, a3, b0, b1,
                    s_sc[nt][0], s_sc[nt][1], s_sc[nt][2], s_sc[nt][3]
                );
            }
        }

        // Mask keys outside [seg_start, seg_end) and run online softmax across Bc = 64 keys.
        float t_max_lo = -3.402823466e+38f;
        float t_max_hi = -3.402823466e+38f;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int c0 = nt * 8 + tid_in_grp * 2;
            const int c1 = c0 + 1;
            const int kt0 = kb + c0;
            const int kt1 = kb + c1;
            if (c0 >= tile_len || kt0 < seg_s_lo || kt0 >= seg_e_lo) s_sc[nt][0] = -3.402823466e+38f;
            if (c1 >= tile_len || kt1 < seg_s_lo || kt1 >= seg_e_lo) s_sc[nt][1] = -3.402823466e+38f;
            if (c0 >= tile_len || kt0 < seg_s_hi || kt0 >= seg_e_hi) s_sc[nt][2] = -3.402823466e+38f;
            if (c1 >= tile_len || kt1 < seg_s_hi || kt1 >= seg_e_hi) s_sc[nt][3] = -3.402823466e+38f;
            t_max_lo = fmaxf(t_max_lo, fmaxf(s_sc[nt][0], s_sc[nt][1]));
            t_max_hi = fmaxf(t_max_hi, fmaxf(s_sc[nt][2], s_sc[nt][3]));
        }
        t_max_lo = fmaxf(t_max_lo, __shfl_xor_sync(0xffffffffu, t_max_lo, 1));
        t_max_lo = fmaxf(t_max_lo, __shfl_xor_sync(0xffffffffu, t_max_lo, 2));
        t_max_hi = fmaxf(t_max_hi, __shfl_xor_sync(0xffffffffu, t_max_hi, 1));
        t_max_hi = fmaxf(t_max_hi, __shfl_xor_sync(0xffffffffu, t_max_hi, 2));

        const float new_m_lo = (t_max_lo > -1e37f) ? fmaxf(m_lo, t_max_lo) : m_lo;
        const float new_m_hi = (t_max_hi > -1e37f) ? fmaxf(m_hi, t_max_hi) : m_hi;
        const float exp_old_lo = (l_lo > 0.0f && t_max_lo > -1e37f) ? __expf(m_lo - new_m_lo) : 1.0f;
        const float exp_old_hi = (l_hi > 0.0f && t_max_hi > -1e37f) ? __expf(m_hi - new_m_hi) : 1.0f;

        if (l_lo > 0.0f && t_max_lo > -1e37f) {
            #pragma unroll
            for (int dt = 0; dt < 9; ++dt) {
                o_acc[dt][0] *= exp_old_lo;
                o_acc[dt][1] *= exp_old_lo;
            }
            l_lo *= exp_old_lo;
        }
        if (l_hi > 0.0f && t_max_hi > -1e37f) {
            #pragma unroll
            for (int dt = 0; dt < 9; ++dt) {
                o_acc[dt][2] *= exp_old_hi;
                o_acc[dt][3] *= exp_old_hi;
            }
            l_hi *= exp_old_hi;
        }

        float t_l_lo = 0.0f;
        float t_l_hi = 0.0f;
        uint32_t p_lo[8];
        uint32_t p_hi[8];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const float e0 = (s_sc[nt][0] > -1e37f) ? __expf(s_sc[nt][0] - new_m_lo) : 0.0f;
            const float e1 = (s_sc[nt][1] > -1e37f) ? __expf(s_sc[nt][1] - new_m_lo) : 0.0f;
            const float e2 = (s_sc[nt][2] > -1e37f) ? __expf(s_sc[nt][2] - new_m_hi) : 0.0f;
            const float e3 = (s_sc[nt][3] > -1e37f) ? __expf(s_sc[nt][3] - new_m_hi) : 0.0f;
            t_l_lo += e0 + e1;
            t_l_hi += e2 + e3;
            p_lo[nt] = v9p_pack_bf2_u32(__floats2bfloat162_rn(e0, e1));
            p_hi[nt] = v9p_pack_bf2_u32(__floats2bfloat162_rn(e2, e3));
        }
        t_l_lo += __shfl_xor_sync(0xffffffffu, t_l_lo, 1);
        t_l_lo += __shfl_xor_sync(0xffffffffu, t_l_lo, 2);
        t_l_hi += __shfl_xor_sync(0xffffffffu, t_l_hi, 1);
        t_l_hi += __shfl_xor_sync(0xffffffffu, t_l_hi, 2);
        l_lo += t_l_lo;
        l_hi += t_l_hi;
        m_lo = new_m_lo;
        m_hi = new_m_hi;

        // O [16, 72] += P [16, 64] @ V [64, 72] (4 k=16 MMA steps x 9 N-tiles).
        #pragma unroll
        for (int kp = 0; kp < 4; ++kp) {
            const int kl_base = kp * 16;
            const uint32_t a0 = p_lo[kp * 2];
            const uint32_t a1 = p_hi[kp * 2];
            const uint32_t a2 = p_lo[kp * 2 + 1];
            const uint32_t a3 = p_hi[kp * 2 + 1];
            #pragma unroll
            for (int dt = 0; dt < 9; ++dt) {
                const int dc = dt * 8 + group_id;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_v_T[dc][kl_base + tid_in_grp * 2]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_v_T[dc][kl_base + 8 + tid_in_grp * 2]);
                v9p_mma_m16n8k16_bf16(
                    a0, a1, a2, a3, b0, b1,
                    o_acc[dt][0], o_acc[dt][1], o_acc[dt][2], o_acc[dt][3]
                );
            }
        }
        __syncthreads();
    }

    // Write BF16 attn_out [N, 1152] directly!
    const float inv_l_lo = 1.0f / fmaxf(l_lo, 1e-6f);
    const float inv_l_hi = 1.0f / fmaxf(l_hi, 1e-6f);
    const int q_lo = q_start + r_lo_local;
    const int q_hi = q_start + r_hi_local;

    #pragma unroll
    for (int dt = 0; dt < 9; ++dt) {
        const int c0 = dt * 8 + tid_in_grp * 2;
        if (q_lo < N) {
            *reinterpret_cast<__nv_bfloat162*>(
                attn_out + (size_t)q_lo * 1152 + h * 72 + c0
            ) = __floats2bfloat162_rn(o_acc[dt][0] * inv_l_lo, o_acc[dt][1] * inv_l_lo);
        }
        if (q_hi < N) {
            *reinterpret_cast<__nv_bfloat162*>(
                attn_out + (size_t)q_hi * 1152 + h * 72 + c0
            ) = __floats2bfloat162_rn(o_acc[dt][2] * inv_l_hi, o_acc[dt][3] * inv_l_hi);
        }
    }

    v9p_pdl_launch_dependents();
}

// 4.1a: Stage 1 of parallel Layer-1 PLE Engram prefill (replaces 4-block serial loop!).
// Computes exact GemmaRMSNorm gate & inv_gv for every (stream s=0..3, token t=0..B-1) in parallel!
// Writes compact `gate_inv [B, 4, 2]` (32 B/token -> 28.8 KiB at B=900, ZERO 29.5 MB workspace!).
// Grid: (4, B, 1), Block: (256, 1, 1). Static SMEM: 72 B.
extern "C" __global__ __launch_bounds__(256, 4) void ple_engram_layer1_prep_gate_prefill_sm120(
    const float* __restrict__ hc_streams,       // [B, 8192] f32
    const float* __restrict__ ple_k,            // [B, 8192] f32
    const float* __restrict__ ple_v,            // [B, 2048] f32
    const __nv_bfloat16* __restrict__ norm_q_w, // [8192] bf16 (Gemma 1 + w)
    const __nv_bfloat16* __restrict__ norm_k_w, // [8192] bf16 (Gemma 1 + w)
    float* __restrict__ gate_inv_out,           // [B, 4, 2] f32: [gate, inv_gv]
    float eps,
    int B,
    int unused_flags
) {
    v9p_pdl_wait_primary();
    (void)unused_flags;

    const int s = blockIdx.x;
    const int t = blockIdx.y;
    if (s >= 4 || t >= B) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int s_base = s * 2048;
    const size_t t_s_base = (size_t)t * 8192 + s_base;
    const size_t t_v_base = (size_t)t * 2048;

    __shared__ float s_red[2][8];
    __shared__ float s_scalar[2];

    float q[8], k[8];
    float q_sq = 0.0f;
    float k_sq = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int col = tid + j * 256;
        const float qv = hc_streams[t_s_base + col];
        const float kv = ple_k[t_s_base + col];
        q[j] = qv;
        k[j] = kv;
        q_sq = fmaf(qv, qv, q_sq);
        k_sq = fmaf(kv, kv, k_sq);
    }

    const float q_ws = v9p_warp_reduce_sum(q_sq);
    const float k_ws = v9p_warp_reduce_sum(k_sq);
    if (lane == 0) {
        s_red[0][warp_id] = q_ws;
        s_red[1][warp_id] = k_ws;
    }
    __syncthreads();
    if (tid < 32) {
        const float tq = v9p_warp_reduce_sum((tid < 8) ? s_red[0][tid] : 0.0f);
        const float tk = v9p_warp_reduce_sum((tid < 8) ? s_red[1][tid] : 0.0f);
        if (tid == 0) {
            s_scalar[0] = rsqrtf(tq / 2048.0f + eps);
            s_scalar[1] = rsqrtf(tk / 2048.0f + eps);
        }
    }
    __syncthreads();
    const float inv_q = s_scalar[0];
    const float inv_k = s_scalar[1];

    float local_dot = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int ch = s_base + tid + j * 256;
        const float qn = q[j] * inv_q * (1.0f + __bfloat162float(norm_q_w[ch]));
        const float kn = k[j] * inv_k * (1.0f + __bfloat162float(norm_k_w[ch]));
        local_dot = fmaf(qn, kn, local_dot);
    }
    const float dot_ws = v9p_warp_reduce_sum(local_dot);
    if (lane == 0) s_red[0][warp_id] = dot_ws;
    __syncthreads();
    if (tid < 32) {
        const float td = v9p_warp_reduce_sum((tid < 8) ? s_red[0][tid] : 0.0f);
        if (tid == 0) {
            const float g = td * rsqrtf(2048.0f);
            const float g_sign = (g > 0.0f) ? 1.0f : ((g < 0.0f) ? -1.0f : 0.0f);
            s_scalar[0] = v9p_sigmoid_f(sqrtf(fmaxf(fabsf(g), 1e-6f)) * g_sign);
        }
    }
    __syncthreads();
    const float gate = s_scalar[0];

    float gv_sq = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int col = tid + j * 256;
        const float gv = gate * ple_v[t_v_base + col];
        gv_sq = fmaf(gv, gv, gv_sq);
    }
    const float gv_ws = v9p_warp_reduce_sum(gv_sq);
    if (lane == 0) s_red[0][warp_id] = gv_ws;
    __syncthreads();
    if (tid < 32) {
        const float tgv = v9p_warp_reduce_sum((tid < 8) ? s_red[0][tid] : 0.0f);
        if (tid == 0) {
            const size_t out_off = ((size_t)t * 4 + s) * 2;
            gate_inv_out[out_off]     = gate;
            gate_inv_out[out_off + 1] = rsqrtf(tgv / 2048.0f + eps);
        }
    }

    v9p_pdl_launch_dependents();
}

// 4.1b: Stage 2 of parallel Layer-1 PLE Engram prefill (exact causal k=4 dilation=3 conv1d + SiLU + residual).
// Matches `fused_ple_engram_layer1_exact_4x2048` 100% bit-for-bit across all 32 * B blocks in parallel!
// Grid: (32, B, 1), Block: (256, 1, 1). Static SMEM: 0 B.
extern "C" __global__ __launch_bounds__(256, 4) void ple_engram_layer1_prefill_2d_sm120(
    float* __restrict__ hc_streams,               // [B, 8192] f32 (in-place residual add)
    const float* __restrict__ ple_v,              // [B, 2048] f32
    const float* __restrict__ gate_inv,           // [B, 4, 2] f32 from prep_gate_prefill
    const __nv_bfloat16* __restrict__ norm_conv_w,// [8192] bf16 (Gemma 1 + w)
    const __nv_bfloat16* __restrict__ conv1d_w,   // [8192, 4] bf16 (causal k=4, dilation=3)
    const float* __restrict__ conv_state,         // [8192, 9] f32 (pre-prefill rolling state)
    int B
) {
    v9p_pdl_wait_primary();

    const int ch = blockIdx.x * 256 + threadIdx.x;
    const int t = blockIdx.y;
    if (ch >= 8192 || t >= B) return;

    const int s = ch >> 11;    // 0..3
    const int col = ch & 2047; // 0..2047
    const float nw = 1.0f + __bfloat162float(norm_conv_w[ch]);

    const uint2 cw_raw = *reinterpret_cast<const uint2*>(conv1d_w + (size_t)ch * 4);
    const __nv_bfloat162* cw2 = reinterpret_cast<const __nv_bfloat162*>(&cw_raw);
    const float2 w01 = __bfloat1622float2(cw2[0]);
    const float2 w23 = __bfloat1622float2(cw2[1]);

    const size_t st_off = (size_t)ch * 9;

    const float tap_m9 = (t >= 9)
        ? ((gate_inv[((size_t)(t - 9) * 4 + s) * 2] * ple_v[(size_t)(t - 9) * 2048 + col])
            * gate_inv[((size_t)(t - 9) * 4 + s) * 2 + 1] * nw)
        : conv_state[st_off + t];
    const float tap_m6 = (t >= 6)
        ? ((gate_inv[((size_t)(t - 6) * 4 + s) * 2] * ple_v[(size_t)(t - 6) * 2048 + col])
            * gate_inv[((size_t)(t - 6) * 4 + s) * 2 + 1] * nw)
        : conv_state[st_off + t + 3];
    const float tap_m3 = (t >= 3)
        ? ((gate_inv[((size_t)(t - 3) * 4 + s) * 2] * ple_v[(size_t)(t - 3) * 2048 + col])
            * gate_inv[((size_t)(t - 3) * 4 + s) * 2 + 1] * nw)
        : conv_state[st_off + t + 6];

    const size_t cur_gi = ((size_t)t * 4 + s) * 2;
    const float gv_val = gate_inv[cur_gi] * ple_v[(size_t)t * 2048 + col];
    const float gv_norm = gv_val * gate_inv[cur_gi + 1] * nw;

    const float conv_raw = fmaf(tap_m9, w01.x, fmaf(tap_m6, w01.y, fmaf(tap_m3, w23.x, gv_norm * w23.y)));
    hc_streams[(size_t)t * 8192 + ch] += gv_val + v9p_silu_f(conv_raw);

    v9p_pdl_launch_dependents();
}

// 4.1c: Stage 3 of parallel Layer-1 PLE Engram prefill: shifts & populates rolling `conv_state [8192, 9]`.
// Handles ANY B >= 1 (including B < 9!) bit-exact vs `fused_ple_engram_layer1_exact_4x2048`.
// Grid: (32, 1, 1), Block: (256, 1, 1). Static SMEM: 0 B.
extern "C" __global__ __launch_bounds__(256, 4) void ple_engram_layer1_update_conv_sm120(
    const float* __restrict__ ple_v,              // [B, 2048] f32
    const float* __restrict__ gate_inv,           // [B, 4, 2] f32
    const __nv_bfloat16* __restrict__ norm_conv_w,// [8192] bf16 (Gemma 1 + w)
    float* __restrict__ conv_state,               // [8192, 9] f32 (updated in-place)
    int B
) {
    v9p_pdl_wait_primary();

    const int ch = blockIdx.x * 256 + threadIdx.x;
    if (ch >= 8192 || B <= 0) return;

    const int s = ch >> 11;
    const int col = ch & 2047;
    const float nw = 1.0f + __bfloat162float(norm_conv_w[ch]);

    float* st_ptr = conv_state + (size_t)ch * 9;
    float old_st[9];
    #pragma unroll
    for (int r = 0; r < 9; ++r) {
        old_st[r] = st_ptr[r];
    }

    #pragma unroll
    for (int r = 0; r < 9; ++r) {
        const int tau = B - 9 + r;
        if (tau >= 0) {
            const size_t gi = ((size_t)tau * 4 + s) * 2;
            st_ptr[r] = (gate_inv[gi] * ple_v[(size_t)tau * 2048 + col]) * gate_inv[gi + 1] * nw;
        } else {
            st_ptr[r] = old_st[r + B];
        }
    }

    v9p_pdl_launch_dependents();
}

// 4.2: GPU bilinear interpolation of `pos_embed_bf16 [2304, 1152]` directly into `hidden_bf16 [N, 1152]`.
// Replaces 14 MB CPU bilinear interp + 14 MB pageable H2D! Supports multi-image, multi-frame (t >= 1),
// optional `patch_bias_bf16`, and in-place addition (`add_inplace != 0`).
// Grid: (N, 1, 1), Block: (128, 1, 1). Static SMEM: 0 B.
extern "C" __global__ __launch_bounds__(128, 8) void vit_pos_embed_interp_bf16_sm120(
    const __nv_bfloat16* __restrict__ pos_embed_bf16, // [2304, 1152] bf16 (48x48 grid)
    const int32_t* __restrict__ grid_thw,             // [num_imgs, 3] int32 (t, h, w)
    const int32_t* __restrict__ img_patch_offsets,    // [num_imgs + 1] int32
    const __nv_bfloat16* __restrict__ patch_bias_bf16,// [1152] bf16 (nullable)
    __nv_bfloat16* __restrict__ hidden_bf16,          // [N, 1152] bf16 (in/out)
    int num_imgs,
    int N,
    int add_inplace
) {
    v9p_pdl_wait_primary();

    const int patch_idx = blockIdx.x;
    if (patch_idx >= N || num_imgs <= 0) return;

    // Binary search image index.
    int lo = 0;
    int hi = num_imgs;
    while (lo + 1 < hi) {
        const int mid = (lo + hi) >> 1;
        if (img_patch_offsets[mid] <= patch_idx) lo = mid;
        else hi = mid;
    }
    const int h = grid_thw[lo * 3 + 1];
    const int w = grid_thw[lo * 3 + 2];
    const int local_idx = patch_idx - img_patch_offsets[lo];
    const int sp_idx = local_idx % (h * w);

    const int blocks_w = w >> 1;
    const int block_idx = sp_idx >> 2;
    const int in_block = sp_idx & 3;
    const int bh = block_idx / blocks_w;
    const int bw = block_idx - bh * blocks_w;
    const int iy = (bh << 1) + (in_block >> 1);
    const int ix = (bw << 1) + (in_block & 1);

    const float pos_h = (h > 1) ? ((float)iy * 47.0f / (float)(h - 1)) : 0.0f;
    const int hf = min((int)floorf(pos_h), 47);
    const int hc = min(hf + 1, 47);
    const float dh = pos_h - (float)hf;

    const float pos_w = (w > 1) ? ((float)ix * 47.0f / (float)(w - 1)) : 0.0f;
    const int wf = min((int)floorf(pos_w), 47);
    const int wc = min(wf + 1, 47);
    const float dw = pos_w - (float)wf;

    const float w00 = (1.0f - dh) * (1.0f - dw);
    const float w01 = (1.0f - dh) * dw;
    const float w10 = dh * (1.0f - dw);
    const float w11 = dh * dw;

    const size_t off00 = (size_t)(hf * 48 + wf) * 1152;
    const size_t off01 = (size_t)(hf * 48 + wc) * 1152;
    const size_t off10 = (size_t)(hc * 48 + wf) * 1152;
    const size_t off11 = (size_t)(hc * 48 + wc) * 1152;
    __nv_bfloat16* dst_row = hidden_bf16 + (size_t)patch_idx * 1152;

    // 1152 BF16 = 144 uint4 vectors (8 BF16s per vector).
    for (int v = threadIdx.x; v < 144; v += 128) {
        const int d = v << 3;
        const uint4 r00 = *reinterpret_cast<const uint4*>(pos_embed_bf16 + off00 + d);
        const uint4 r01 = *reinterpret_cast<const uint4*>(pos_embed_bf16 + off01 + d);
        const uint4 r10 = *reinterpret_cast<const uint4*>(pos_embed_bf16 + off10 + d);
        const uint4 r11 = *reinterpret_cast<const uint4*>(pos_embed_bf16 + off11 + d);
        const __nv_bfloat162* b00 = reinterpret_cast<const __nv_bfloat162*>(&r00);
        const __nv_bfloat162* b01 = reinterpret_cast<const __nv_bfloat162*>(&r01);
        const __nv_bfloat162* b10 = reinterpret_cast<const __nv_bfloat162*>(&r10);
        const __nv_bfloat162* b11 = reinterpret_cast<const __nv_bfloat162*>(&r11);

        uint4 bias_r = make_uint4(0u, 0u, 0u, 0u);
        uint4 prev_r = make_uint4(0u, 0u, 0u, 0u);
        if (patch_bias_bf16 != nullptr) {
            bias_r = *reinterpret_cast<const uint4*>(patch_bias_bf16 + d);
        }
        if (add_inplace != 0) {
            prev_r = *reinterpret_cast<const uint4*>(dst_row + d);
        }
        const __nv_bfloat162* bb = reinterpret_cast<const __nv_bfloat162*>(&bias_r);
        const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&prev_r);

        __nv_bfloat162 out2[4];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 f00 = __bfloat1622float2(b00[p]);
            const float2 f01 = __bfloat1622float2(b01[p]);
            const float2 f10 = __bfloat1622float2(b10[p]);
            const float2 f11 = __bfloat1622float2(b11[p]);
            float vx = fmaf(w00, f00.x, fmaf(w01, f01.x, fmaf(w10, f10.x, w11 * f11.x)));
            float vy = fmaf(w00, f00.y, fmaf(w01, f01.y, fmaf(w10, f10.y, w11 * f11.y)));
            if (patch_bias_bf16 != nullptr) {
                const float2 fb = __bfloat1622float2(bb[p]);
                vx += fb.x;
                vy += fb.y;
            }
            if (add_inplace != 0) {
                const float2 fp = __bfloat1622float2(bp[p]);
                vx += fp.x;
                vy += fp.y;
            }
            out2[p] = __floats2bfloat162_rn(vx, vy);
        }
        *reinterpret_cast<uint4*>(dst_row + d) = *reinterpret_cast<const uint4*>(out2);
    }

    v9p_pdl_launch_dependents();
}

// 4.3: Pure-BF16 vectorized fused (optional +bias +residual + residual_out write) + LayerNorm -> BF16.
// Replaces `vit_add_bias_residual_f32` + `vit_layernorm_f32` + `f32_to_bf16_vec` in ONE kernel!
// Fast single-read register-resident path for D <= 2048 (covers D = 1152!) + vectorized uint4 path for D = 4608.
// Grid: (N, 1, 1), Block: (256, 1, 1). Static SMEM: 40 B.
extern "C" __global__ __launch_bounds__(256, 4) void vit_residual_add_ln_bf16_sm120(
    const __nv_bfloat16* __restrict__ src,      // [N, D] bf16
    const __nv_bfloat16* __restrict__ bias,     // [D] bf16 (nullable)
    const __nv_bfloat16* __restrict__ residual, // [N, D] bf16 (nullable)
    __nv_bfloat16* __restrict__ residual_out,   // [N, D] bf16 (nullable, may alias residual/src)
    const __nv_bfloat16* __restrict__ ln_w,     // [D] bf16
    const __nv_bfloat16* __restrict__ ln_b,     // [D] bf16
    __nv_bfloat16* __restrict__ ln_out,         // [N, D] bf16
    int N,
    int D,
    float eps
) {
    v9p_pdl_wait_primary();

    const int row = blockIdx.x;
    if (row >= N || D <= 0) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_red[8];
    __shared__ float s_stat[2]; // [mean, inv_std]

    const size_t row_off = (size_t)row * D;
    const __nv_bfloat16* src_row = src + row_off;
    const __nv_bfloat16* res_row = (residual != nullptr) ? (residual + row_off) : nullptr;
    __nv_bfloat16* res_out_row = (residual_out != nullptr) ? (residual_out + row_off) : nullptr;
    __nv_bfloat16* out_row = ln_out + row_off;

    if ((D & 7) == 0 && D <= 2048) {
        // Fast single-pass register-resident uint4 path (D = 1152 -> 144 uint4s, 0 second reads!).
        const int num_vec = D >> 3;
        float vals[8];
        float local_sum = 0.0f;
        const bool active = (tid < num_vec);
        const int d = tid << 3;

        if (active) {
            const uint4 sr = *reinterpret_cast<const uint4*>(src_row + d);
            const __nv_bfloat162* sb = reinterpret_cast<const __nv_bfloat162*>(&sr);
            uint4 br = (bias != nullptr) ? *reinterpret_cast<const uint4*>(bias + d) : make_uint4(0u, 0u, 0u, 0u);
            uint4 rr = (res_row != nullptr) ? *reinterpret_cast<const uint4*>(res_row + d) : make_uint4(0u, 0u, 0u, 0u);
            const __nv_bfloat162* bb = reinterpret_cast<const __nv_bfloat162*>(&br);
            const __nv_bfloat162* rb = reinterpret_cast<const __nv_bfloat162*>(&rr);
            __nv_bfloat162 rout[4];
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float2 fv = __bfloat1622float2(sb[p]);
                if (bias != nullptr) {
                    const float2 fb = __bfloat1622float2(bb[p]);
                    fv.x += fb.x; fv.y += fb.y;
                }
                if (res_row != nullptr) {
                    const float2 fr = __bfloat1622float2(rb[p]);
                    fv.x += fr.x; fv.y += fr.y;
                }
                vals[p * 2]     = fv.x;
                vals[p * 2 + 1] = fv.y;
                local_sum += fv.x + fv.y;
                if (res_out_row != nullptr) {
                    rout[p] = __floats2bfloat162_rn(fv.x, fv.y);
                }
            }
            if (res_out_row != nullptr) {
                *reinterpret_cast<uint4*>(res_out_row + d) = *reinterpret_cast<const uint4*>(rout);
            }
        }

        const float ws = v9p_warp_reduce_sum(local_sum);
        if (lane == 0) s_red[warp_id] = ws;
        __syncthreads();
        if (tid < 32) {
            const float tot = v9p_warp_reduce_sum((tid < 8) ? s_red[tid] : 0.0f);
            if (tid == 0) s_stat[0] = tot / (float)D;
        }
        __syncthreads();
        const float mean = s_stat[0];

        float local_var = 0.0f;
        if (active) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float diff = vals[i] - mean;
                local_var = fmaf(diff, diff, local_var);
            }
        }
        const float wv = v9p_warp_reduce_sum(local_var);
        if (lane == 0) s_red[warp_id] = wv;
        __syncthreads();
        if (tid < 32) {
            const float tot = v9p_warp_reduce_sum((tid < 8) ? s_red[tid] : 0.0f);
            if (tid == 0) s_stat[1] = rsqrtf(tot / (float)D + eps);
        }
        __syncthreads();
        const float inv = s_stat[1];

        if (active) {
            const uint4 wr = *reinterpret_cast<const uint4*>(ln_w + d);
            const uint4 lbr = *reinterpret_cast<const uint4*>(ln_b + d);
            const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wr);
            const __nv_bfloat162* lbb = reinterpret_cast<const __nv_bfloat162*>(&lbr);
            __nv_bfloat162 out2[4];
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 fw = __bfloat1622float2(wb[p]);
                const float2 flb = __bfloat1622float2(lbb[p]);
                const float y0 = fmaf((vals[p * 2] - mean) * inv, fw.x, flb.x);
                const float y1 = fmaf((vals[p * 2 + 1] - mean) * inv, fw.y, flb.y);
                out2[p] = __floats2bfloat162_rn(y0, y1);
            }
            *reinterpret_cast<uint4*>(out_row + d) = *reinterpret_cast<const uint4*>(out2);
        }
    } else {
        // General path (handles D > 2048 such as merger D = 4608, or non-multiple-of-8 D).
        float local_sum = 0.0f;
        for (int i = tid; i < D; i += 256) {
            float v = __bfloat162float(src_row[i]);
            if (bias != nullptr) v += __bfloat162float(bias[i]);
            if (res_row != nullptr) v += __bfloat162float(res_row[i]);
            if (res_out_row != nullptr) res_out_row[i] = __float2bfloat16(v);
            local_sum += v;
        }
        const float ws = v9p_warp_reduce_sum(local_sum);
        if (lane == 0) s_red[warp_id] = ws;
        __syncthreads();
        if (tid < 32) {
            const float tot = v9p_warp_reduce_sum((tid < 8) ? s_red[tid] : 0.0f);
            if (tid == 0) s_stat[0] = tot / (float)D;
        }
        __syncthreads();
        const float mean = s_stat[0];

        float local_var = 0.0f;
        for (int i = tid; i < D; i += 256) {
            float v;
            if (res_out_row != nullptr) {
                v = __bfloat162float(res_out_row[i]);
            } else {
                v = __bfloat162float(src_row[i]);
                if (bias != nullptr) v += __bfloat162float(bias[i]);
                if (res_row != nullptr) v += __bfloat162float(res_row[i]);
            }
            const float diff = v - mean;
            local_var = fmaf(diff, diff, local_var);
        }
        const float wv = v9p_warp_reduce_sum(local_var);
        if (lane == 0) s_red[warp_id] = wv;
        __syncthreads();
        if (tid < 32) {
            const float tot = v9p_warp_reduce_sum((tid < 8) ? s_red[tid] : 0.0f);
            if (tid == 0) s_stat[1] = rsqrtf(tot / (float)D + eps);
        }
        __syncthreads();
        const float inv = s_stat[1];

        for (int i = tid; i < D; i += 256) {
            float v;
            if (res_out_row != nullptr) {
                v = __bfloat162float(res_out_row[i]);
            } else {
                v = __bfloat162float(src_row[i]);
                if (bias != nullptr) v += __bfloat162float(bias[i]);
                if (res_row != nullptr) v += __bfloat162float(res_row[i]);
            }
            const float y = fmaf((v - mean) * inv, __bfloat162float(ln_w[i]), __bfloat162float(ln_b[i]));
            out_row[i] = __float2bfloat16(y);
        }
    }

    v9p_pdl_launch_dependents();
}

// 4.4: Pure-BF16 vectorized fused +bias + tanh/exact GELU -> BF16 (supports in-place src == dst!).
// Replaces `vit_add_bias_gelu_{tanh,exact}_f32` + `f32_to_bf16_vec` in ONE vectorized uint4 kernel!
// Grid: ((M * N_out / 8 + 255) / 256, 1, 1) (grid-stride safe for any launch), Block: (256, 1, 1).
// Static SMEM: 0 B.
extern "C" __global__ __launch_bounds__(256, 4) void vit_bias_gelu_bf16_sm120(
    const __nv_bfloat16* __restrict__ src,  // [M, N_out] bf16 (may alias dst)
    const __nv_bfloat16* __restrict__ bias, // [N_out] bf16
    __nv_bfloat16* __restrict__ dst,        // [M, N_out] bf16
    int M,
    int N_out,
    int use_tanh                            // 1 = gelu_pytorch_tanh (MLP), 0 = exact erff GELU (merger)
) {
    v9p_pdl_wait_primary();

    if (M <= 0 || N_out <= 0) return;

    const size_t stride = (size_t)gridDim.x * blockDim.x;
    const size_t start = (size_t)blockIdx.x * blockDim.x + threadIdx.x;

    if ((N_out & 7) == 0) {
        const size_t n_vec = (size_t)(N_out >> 3);
        const size_t total_vec = (size_t)M * n_vec;
        for (size_t v = start; v < total_vec; v += stride) {
            const int col8 = (int)(v % n_vec) << 3;
            const uint4 sr = *reinterpret_cast<const uint4*>(src + (v << 3));
            const uint4 br = *reinterpret_cast<const uint4*>(bias + col8);
            const __nv_bfloat162* sb = reinterpret_cast<const __nv_bfloat162*>(&sr);
            const __nv_bfloat162* bb = reinterpret_cast<const __nv_bfloat162*>(&br);
            __nv_bfloat162 out2[4];
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 fs = __bfloat1622float2(sb[p]);
                const float2 fb = __bfloat1622float2(bb[p]);
                const float x0 = fs.x + fb.x;
                const float x1 = fs.y + fb.y;
                float y0, y1;
                if (use_tanh != 0) {
                    const float i0 = 0.7978845608028654f * fmaf(0.044715f, x0 * x0 * x0, x0);
                    const float i1 = 0.7978845608028654f * fmaf(0.044715f, x1 * x1 * x1, x1);
                    y0 = 0.5f * x0 * (1.0f + tanhf(i0));
                    y1 = 0.5f * x1 * (1.0f + tanhf(i1));
                } else {
                    y0 = 0.5f * x0 * (1.0f + erff(x0 * 0.7071067811865475f));
                    y1 = 0.5f * x1 * (1.0f + erff(x1 * 0.7071067811865475f));
                }
                out2[p] = __floats2bfloat162_rn(y0, y1);
            }
            *reinterpret_cast<uint4*>(dst + (v << 3)) = *reinterpret_cast<const uint4*>(out2);
        }
    } else {
        const size_t total = (size_t)M * (size_t)N_out;
        for (size_t idx = start; idx < total; idx += stride) {
            const int col = (int)(idx % (size_t)N_out);
            const float x = __bfloat162float(src[idx]) + __bfloat162float(bias[col]);
            float y;
            if (use_tanh != 0) {
                const float inner = 0.7978845608028654f * fmaf(0.044715f, x * x * x, x);
                y = 0.5f * x * (1.0f + tanhf(inner));
            } else {
                y = 0.5f * x * (1.0f + erff(x * 0.7071067811865475f));
            }
            dst[idx] = __float2bfloat16(y);
        }
    }

    v9p_pdl_launch_dependents();
}

// V14.1-3: multi-slot Layer-1 PLE Engram for a continuous batch of C rows in ONE launch. Row r of
// the [C, 4, 2048] / [C, 2048] buffers runs the exact single-token body of
// `fused_ple_engram_layer1_exact_4x2048` on its own slot conv state `conv_state_ptrs[r]` ([8192, 9]
// f32). The pointer table lives in device memory, so slot rotations only rewrite the table and the
// launch parameters stay fixed (CUDA Graph stable).
// Grid: (4, C, 1) (block per stream s and row), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void fused_ple_engram_layer1_multi_slot_v14_sm120(
    float* __restrict__ hc_streams,         // [C, 4, 2048] f32 (in-place)
    const float* __restrict__ k_proj,       // [C, 4, 2048] f32
    const float* __restrict__ v_proj,       // [C, 2048] f32
    const __nv_bfloat16* __restrict__ norm_query, // [8192] bf16 (Gemma 1 + w)
    const __nv_bfloat16* __restrict__ norm_key,   // [8192] bf16 (Gemma 1 + w)
    const __nv_bfloat16* __restrict__ norm_conv,  // [8192] bf16 (Gemma 1 + w)
    const __nv_bfloat16* __restrict__ conv_w,     // [8192, 4] bf16 (causal depthwise k=4, dilation=3)
    const uint64_t* __restrict__ conv_state_ptrs, // [C] device pointers to per-slot conv_state buffers
    float eps,
    int C
) {
    const int row = blockIdx.y;
    if (row >= C) return;

    const int s = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int s_base = s * 2048;

    __shared__ float s_red[2][8];
    __shared__ float s_scalar[2];

    const float inv_sqrt_2048 = rsqrtf(2048.0f);

    pdl_wait_primary();

    float* hc = hc_streams + (size_t)row * 8192 + s_base;
    const float* kp = k_proj + (size_t)row * 8192 + s_base;
    const float* vp = v_proj + (size_t)row * 2048;
    float* conv_state = reinterpret_cast<float*>(conv_state_ptrs[row]);

    // 1-2. GemmaRMSNorm denominators for q and k in one pair of reductions.
    float q[8], k[8];
    float q_sq = 0.0f;
    float k_sq = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int col = tid + j * 256;
        const float qv = hc[col];
        const float kv = kp[col];
        q[j] = qv;
        k[j] = kv;
        q_sq = fmaf(qv, qv, q_sq);
        k_sq = fmaf(kv, kv, k_sq);
    }

    const float q_ws = warp_reduce_sum(q_sq);
    const float k_ws = warp_reduce_sum(k_sq);
    if (lane == 0) {
        s_red[0][warp_id] = q_ws;
        s_red[1][warp_id] = k_ws;
    }
    __syncthreads();
    if (tid < 32) {
        const float tq = warp_reduce_sum((tid < 8) ? s_red[0][tid] : 0.0f);
        const float tk = warp_reduce_sum((tid < 8) ? s_red[1][tid] : 0.0f);
        if (tid == 0) {
            s_scalar[0] = rsqrtf(tq / 2048.0f + eps);
            s_scalar[1] = rsqrtf(tk / 2048.0f + eps);
        }
    }
    __syncthreads();
    const float inv_q = s_scalar[0];
    const float inv_k = s_scalar[1];

    // 3-4. Dot(q_norm, k_norm) / sqrt(2048) -> signed-sqrt gate -> sigmoid.
    float local_dot = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int ch = s_base + tid + j * 256;
        const float qn = q[j] * inv_q * (1.0f + __bfloat162float(norm_query[ch]));
        const float kn = k[j] * inv_k * (1.0f + __bfloat162float(norm_key[ch]));
        local_dot = fmaf(qn, kn, local_dot);
    }

    const float dot_ws = warp_reduce_sum(local_dot);
    if (lane == 0) s_red[0][warp_id] = dot_ws;
    __syncthreads();
    if (tid < 32) {
        const float td = warp_reduce_sum((tid < 8) ? s_red[0][tid] : 0.0f);
        if (tid == 0) {
            const float g = td * inv_sqrt_2048;
            const float g_sign = (g > 0.0f) ? 1.0f : ((g < 0.0f) ? -1.0f : 0.0f);
            s_scalar[0] = sigmoid_f(sqrtf(fmaxf(fabsf(g), 1e-6f)) * g_sign);
        }
    }
    __syncthreads();
    const float gate = s_scalar[0];

    // 5-6. gated_v = gate * v and its GemmaRMSNorm denominator (BEFORE conv1d).
    float gv_sq = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int col = tid + j * 256;
        const float gv = gate * vp[col];
        k[j] = gv; // reuse k[] registers for gated_v
        gv_sq = fmaf(gv, gv, gv_sq);
    }

    const float gv_ws = warp_reduce_sum(gv_sq);
    if (lane == 0) s_red[0][warp_id] = gv_ws;
    __syncthreads();
    if (tid < 32) {
        const float tgv = warp_reduce_sum((tid < 8) ? s_red[0][tid] : 0.0f);
        if (tid == 0) s_scalar[0] = rsqrtf(tgv / 2048.0f + eps);
    }
    __syncthreads();
    const float inv_gv = s_scalar[0];

    // 7-8. norm_conv, causal depthwise conv1d (k=4, dilation=3) on the rolling 9-entry state,
    //      and hc = q + gated_v + silu(conv_raw).
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int col = tid + j * 256;
        const int ch = s_base + col;
        const float gv_val = k[j];
        const float gv_norm = gv_val * inv_gv * (1.0f + __bfloat162float(norm_conv[ch]));

        const uint2 cw_raw = *reinterpret_cast<const uint2*>(conv_w + (size_t)ch * 4);
        const __nv_bfloat162* cw2 = reinterpret_cast<const __nv_bfloat162*>(&cw_raw);
        const float2 w01 = __bfloat1622float2(cw2[0]);
        const float2 w23 = __bfloat1622float2(cw2[1]);

        float* st_ptr = conv_state + (size_t)ch * 9;
        const float s0 = st_ptr[0];
        const float s1 = st_ptr[1];
        const float s2 = st_ptr[2];
        const float s3 = st_ptr[3];
        const float s4 = st_ptr[4];
        const float s5 = st_ptr[5];
        const float s6 = st_ptr[6];
        const float s7 = st_ptr[7];
        const float s8 = st_ptr[8];

        const float conv_raw = fmaf(s0, w01.x, fmaf(s3, w01.y, fmaf(s6, w23.x, gv_norm * w23.y)));

        st_ptr[0] = s1;
        st_ptr[1] = s2;
        st_ptr[2] = s3;
        st_ptr[3] = s4;
        st_ptr[4] = s5;
        st_ptr[5] = s6;
        st_ptr[6] = s7;
        st_ptr[7] = s8;
        st_ptr[8] = gv_norm;

        hc[col] = q[j] + gv_val + silu_f(conv_raw);
    }

    pdl_launch_dependents();
}

// ============================================================================
// V25-7a: multi-slot K-token Layer-1 PLE Engram with conv history (no in-place state clobber).
// ============================================================================
// Block (s, c) runs `fused_ple_engram_layer1_multi_slot_v14_sm120` for rows c * K + k, k = 0..K-1.
// History row i of slot c is conv_history_out[(c * (K + 9) + i) * 8192 + ch]:
// [conv_state[ch * 9 + 0..8], gv_norm_0, ..., gv_norm_{K-1}][i], so token k's 9-entry window is
// history rows k .. k + 8 (read back by the same thread that wrote them, no registers held across
// tokens). conv_state_ptrs[c] is only read; V25-7b commits the post-adv window.
// Grid: (4, C, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void ple_engram_layer1_verify_multi_slot_v25_sm120(
    float* __restrict__ hc_streams,               // [C * K, 4, 2048] f32 (in-place)
    const float* __restrict__ k_proj,             // [C * K, 4, 2048] f32
    const float* __restrict__ v_proj,             // [C * K, 2048] f32
    const __nv_bfloat16* __restrict__ norm_query, // [8192] bf16 (Gemma 1 + w)
    const __nv_bfloat16* __restrict__ norm_key,   // [8192] bf16 (Gemma 1 + w)
    const __nv_bfloat16* __restrict__ norm_conv,  // [8192] bf16 (Gemma 1 + w)
    const __nv_bfloat16* __restrict__ conv_w,     // [8192, 4] bf16 (k = 4, dilation = 3)
    const uint64_t* __restrict__ conv_state_ptrs, // [C] -> [8192, 9] f32 (read-only here)
    float* __restrict__ conv_history_out,         // [C, K + 9, 8192] f32
    float eps,
    int C,
    int K
) {
    const int s = blockIdx.x;
    const int c = blockIdx.y;
    if (s >= 4 || c >= C || c >= V25_MAX_SLOTS || K < 1 || K > V25_MAX_K) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int s_base = s * 2048;

    __shared__ float s_red[2][8];
    __shared__ float s_scalar[2];

    const float inv_sqrt_2048 = rsqrtf(2048.0f);

    pdl_wait_primary();

    const float* conv_state = reinterpret_cast<const float*>(conv_state_ptrs[c]);
    float* hist = conv_history_out + (size_t)c * (K + 9) * 8192 + s_base;

    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int col = tid + j * 256;
        const float* st_ptr = conv_state + (size_t)(s_base + col) * 9;
        #pragma unroll
        for (int i = 0; i < 9; ++i) {
            hist[(size_t)i * 8192 + col] = st_ptr[i];
        }
    }

    for (int k = 0; k < K; ++k) {
        const size_t row = (size_t)c * K + k;
        float* hc = hc_streams + (size_t)row * 8192 + s_base;
        const float* kp = k_proj + (size_t)row * 8192 + s_base;
        const float* vp = v_proj + (size_t)row * 2048;

        float q[8], kv[8];
        float q_sq = 0.0f;
        float k_sq = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int col = tid + j * 256;
            const float qv = hc[col];
            const float kvv = kp[col];
            q[j] = qv;
            kv[j] = kvv;
            q_sq = fmaf(qv, qv, q_sq);
            k_sq = fmaf(kvv, kvv, k_sq);
        }

        const float q_ws = warp_reduce_sum(q_sq);
        const float k_ws = warp_reduce_sum(k_sq);
        if (lane == 0) {
            s_red[0][warp_id] = q_ws;
            s_red[1][warp_id] = k_ws;
        }
        __syncthreads();
        if (tid < 32) {
            const float tq = warp_reduce_sum((tid < 8) ? s_red[0][tid] : 0.0f);
            const float tk = warp_reduce_sum((tid < 8) ? s_red[1][tid] : 0.0f);
            if (tid == 0) {
                s_scalar[0] = rsqrtf(tq / 2048.0f + eps);
                s_scalar[1] = rsqrtf(tk / 2048.0f + eps);
            }
        }
        __syncthreads();
        const float inv_q = s_scalar[0];
        const float inv_k = s_scalar[1];

        float local_dot = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int ch = s_base + tid + j * 256;
            const float qn = q[j] * inv_q * (1.0f + __bfloat162float(norm_query[ch]));
            const float kn = kv[j] * inv_k * (1.0f + __bfloat162float(norm_key[ch]));
            local_dot = fmaf(qn, kn, local_dot);
        }

        const float dot_ws = warp_reduce_sum(local_dot);
        if (lane == 0) s_red[0][warp_id] = dot_ws;
        __syncthreads();
        if (tid < 32) {
            const float td = warp_reduce_sum((tid < 8) ? s_red[0][tid] : 0.0f);
            if (tid == 0) {
                const float g = td * inv_sqrt_2048;
                const float g_sign = (g > 0.0f) ? 1.0f : ((g < 0.0f) ? -1.0f : 0.0f);
                s_scalar[0] = sigmoid_f(sqrtf(fmaxf(fabsf(g), 1e-6f)) * g_sign);
            }
        }
        __syncthreads();
        const float gate = s_scalar[0];

        float gv_sq = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int col = tid + j * 256;
            const float gv = gate * vp[col];
            kv[j] = gv;
            gv_sq = fmaf(gv, gv, gv_sq);
        }

        const float gv_ws = warp_reduce_sum(gv_sq);
        if (lane == 0) s_red[0][warp_id] = gv_ws;
        __syncthreads();
        if (tid < 32) {
            const float tgv = warp_reduce_sum((tid < 8) ? s_red[0][tid] : 0.0f);
            if (tid == 0) s_scalar[0] = rsqrtf(tgv / 2048.0f + eps);
        }
        __syncthreads();
        const float inv_gv = s_scalar[0];

        const float* win = hist + (size_t)k * 8192;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int col = tid + j * 256;
            const int ch = s_base + col;
            const float gv_val = kv[j];
            const float gv_norm = gv_val * inv_gv * (1.0f + __bfloat162float(norm_conv[ch]));

            const uint2 cw_raw = *reinterpret_cast<const uint2*>(conv_w + (size_t)ch * 4);
            const __nv_bfloat162* cw2 = reinterpret_cast<const __nv_bfloat162*>(&cw_raw);
            const float2 w01 = __bfloat1622float2(cw2[0]);
            const float2 w23 = __bfloat1622float2(cw2[1]);

            const float s0 = win[col];
            const float s3 = win[(size_t)3 * 8192 + col];
            const float s6 = win[(size_t)6 * 8192 + col];
            const float conv_raw = fmaf(s0, w01.x, fmaf(s3, w01.y, fmaf(s6, w23.x, gv_norm * w23.y)));
            hist[(size_t)(k + 9) * 8192 + col] = gv_norm;

            hc[col] = q[j] + gv_val + silu_f(conv_raw);
        }
    }

    pdl_launch_dependents();
}

// ============================================================================
// V25-7b: commit the post-num_accepted[c] PLE conv window for ALL slots in one launch.
// ============================================================================
// conv_state_ptrs[c][ch * 9 + i] = history row adv + i (adv = num_accepted[c] clamped to 0..K).
// Grid: (num_channels / 256, C, 1), Block: (256, 1, 1); num_channels = 8192.
extern "C" __global__ __launch_bounds__(256, 4) void ple_conv_rollback_multi_slot_v25_sm120(
    const float* __restrict__ conv_history,       // [C, K + 9, num_channels] f32
    const uint64_t* __restrict__ conv_state_ptrs, // [C] -> [num_channels, 9] f32
    const int32_t* __restrict__ num_accepted,     // [C] in 1..=K
    int num_channels,
    int C,
    int K
) {
    const int ch = blockIdx.x * 256 + threadIdx.x;
    const int c = blockIdx.y;
    if (ch >= num_channels || c >= C || c >= V25_MAX_SLOTS || K < 1 || K > V25_MAX_K) return;

    pdl_wait_primary();

    const int adv = min(max(num_accepted[c], 0), K);
    const float* h = conv_history + ((size_t)c * (K + 9) + adv) * num_channels + ch;
    float* st = reinterpret_cast<float*>(conv_state_ptrs[c]) + (size_t)ch * 9;
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        st[i] = h[(size_t)i * num_channels];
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
