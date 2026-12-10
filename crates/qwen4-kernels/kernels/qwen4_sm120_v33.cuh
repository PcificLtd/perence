// ============================================================================
// Wave V11 (V33): GB10 Roofline Bandwidth Closure Kernels
// ============================================================================
// Included at the bottom of `qwen4_sm120.cu` (after `qwen4_sm120_v32.cuh`).
//
// Driven directly by `ncu` GB10 sysmem sector counters (`lts__d_sectors_fill_sysmem.sum`):
//   1. `gdn_verify_pingpong_multi_slot_v33_sm120`:
//      16-BF16 (32 B = 1 full LPDDR5X sector) state tiles (Grid `32 x 8 x C`), eliminating the
//      50% partial-sector waste (`Sec/Ld = 3.15`, `124 GB/s`) of V25's 8-BF16 (16 B) tiles.
//   2. `moe_nvfp4_down_atomic_v32_sm120` (retained in v33.cuh to preserve v32.cuh's frozen ABI):
//      16-lane half-warp `ld_cs_u4_sm120` + SMEM `s_mid[8][64]` + `s_w[4][256]` + `atomicAdd`
//      into `block_out` (same 10-arg ABI as V19, Grid `32 x min(8*B, 128)`), replacing V19's
//      scalar 32-bit loads (`119.6 GB/s`, `15.7%` of C=1 GPU time).
//   3. `nvfp4_quantize_rows_fp16_v33_sm120` + `dflash2_shortlist_lmhead_w4a4_v33_sm120`:
//      64-row-slab Blackwell W4A4 Tensor-Core dynamic-length shortlist `lm_head`, replacing the
//      `34.4 GB/s` SIMT `dflash2_shortlist_lmhead_dynlen_v29_sm120` (`3.13-3.82 ms` at C=16/32)
//      and cutting shortlist weight re-reads by ~7x.

// ============================================================================
// V33-1: Full-sector (32 B) multi-slot GDN verify + RMSNorm gate.
// Grid: (32, 8, C), Block: (128, 1, 1). Exact 18-arg ABI of V25.
// ============================================================================
extern "C" __global__ __launch_bounds__(128, 6) void gdn_verify_pingpong_multi_slot_v33_sm120(
    const float* __restrict__ qkv,                        // [C * K, 8192] post conv
    const float* __restrict__ a_proj,                     // [C * K, 32]
    const float* __restrict__ b_proj,                     // [C * K, 32]
    const __nv_bfloat16* __restrict__ A_log,              // [32]
    const __nv_bfloat16* __restrict__ dt_bias,            // [32]
    const __nv_bfloat16* const* __restrict__ ssm_in_ptrs, // [C] -> [32, 128, 128] bf16
    __nv_bfloat16* const* __restrict__ ssm_out_ptrs,      // [C] -> [32, 128, 128] bf16
    float* raw_out,                                       // [C * K, 32, 128] f32
    __nv_bfloat16* __restrict__ replay_kv_log,            // [C, max_log_steps, 48, 128] bf16 (nullable)
    float* __restrict__ replay_gb_log,                    // [C, max_log_steps, 64] f32 (nullable)
    const float* __restrict__ z,                          // [C * K, 32, 128] f32
    const __nv_bfloat16* __restrict__ norm_w,             // [128] bf16 (non-shifted)
    float* out,                                           // [C * K, 32, 128] f32
    __half* __restrict__ out_fp16,                        // [C * K, 32, 128] fp16 (nullable)
    unsigned int* __restrict__ head_done,                 // [V25_MAX_SLOTS * 32] zero-initialized once
    int C,
    int K,
    int max_log_steps
) {
    const int vh = blockIdx.x;
    const int col_tile = blockIdx.y;
    const int c = blockIdx.z;
    if (vh >= 32 || col_tile >= 8 || c >= C || c >= V25_MAX_SLOTS || K < 1 || K > V25_MAX_K) return;

    const int dv_base = col_tile << 4; // 16 BF16 = 32 B = 1 exact full LPDDR5X sector
    const int kh = vh >> 1;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int k_grp = tid >> 4; // 0..7
    const int col = tid & 15;   // 0..15

    __shared__ __align__(16) __nv_bfloat16 s_state[128][16];
    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_q_wsq[4];
    __shared__ float s_k_wsq[4];
    __shared__ float s_red_v[4][16];
    __shared__ float s_red_y[4][16];
    __shared__ unsigned int s_is_last;

    const float a_exp = -__expf(__bfloat162float(A_log[vh]));
    const float dt_b = __bfloat162float(dt_bias[vh]);
    const float q_scale = rsqrtf(128.0f);
    const size_t row0 = (size_t)c * K;

    pdl_wait_primary();

    const __nv_bfloat16* in_head_ptr = ssm_in_ptrs[c] + (size_t)vh * 128 * 128;
    __nv_bfloat16* out_head_ptr = ssm_out_ptrs[c] + (size_t)vh * 128 * 128;
    __nv_bfloat16* kv_log = (replay_kv_log != nullptr)
        ? replay_kv_log + (size_t)c * max_log_steps * (48 * 128)
        : nullptr;
    float* gb_log = (replay_gb_log != nullptr)
        ? replay_gb_log + (size_t)c * max_log_steps * 64
        : nullptr;

    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int idx = tid + pass * 128;
        const int ki = idx >> 1;
        const int half_col = (idx & 1) << 3;
        *reinterpret_cast<uint4*>(&s_state[ki][half_col]) =
            *reinterpret_cast<const uint4*>(in_head_ptr + (size_t)ki * 128 + dv_base + half_col);
    }
    __syncthreads();

    float s_reg[16];
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        s_reg[r] = __bfloat162float(s_state[k_grp + (r << 3)][col]);
    }

    for (int t = 0; t < K; ++t) {
        const size_t row = row0 + t;
        const float* qkv_t = qkv + (size_t)row * 8192;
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

        const float x_a = a_proj[row * 32 + vh] + dt_b;
        const float sp = (x_a > 20.0f) ? x_a : log1pf(__expf(x_a));
        const float decay = __expf(a_exp * sp);
        const float beta = sigmoid_f(b_proj[row * 32 + vh]);

        if (t < K - 1 && t < max_log_steps) {
            if (kv_log != nullptr) {
                const size_t kv_t_base = (size_t)t * (48 * 128);
                if (((vh & 1) == 0) && col_tile == 0) {
                    kv_log[kv_t_base + (size_t)kh * 128 + tid] = __float2bfloat16(k_raw * inv_k);
                }
                if (tid < 16) {
                    kv_log[kv_t_base + (size_t)(16 + vh) * 128 + dv_base + tid] =
                        __float2bfloat16(qkv_t[4096 + vh * 128 + dv_base + tid]);
                }
            }
            if (gb_log != nullptr && col_tile == 0 && tid == 0) {
                gb_log[(size_t)t * 64 + vh] = decay;
                gb_log[(size_t)t * 64 + 32 + vh] = beta;
            }
        }

        float pred_v = 0.0f;
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            const int ki = k_grp + (r << 3);
            s_reg[r] *= decay;
            pred_v = fmaf(s_reg[r], s_k[ki] * inv_k, pred_v);
        }
        pred_v += __shfl_xor_sync(0xffffffffu, pred_v, 16);
        if (lane < 16) s_red_v[warp_id][col] = pred_v;
        __syncthreads();

        const float full_pred_v = s_red_v[0][col] + s_red_v[1][col] + s_red_v[2][col] + s_red_v[3][col];
        const float v_val = qkv_t[4096 + vh * 128 + dv_base + col];
        const float delta = beta * (v_val - full_pred_v);

        float y = 0.0f;
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            const int ki = k_grp + (r << 3);
            s_reg[r] = fmaf(s_k[ki] * inv_k, delta, s_reg[r]);
            y = fmaf(s_reg[r], s_q[ki] * inv_q, y);
        }
        y += __shfl_xor_sync(0xffffffffu, y, 16);
        if (lane < 16) s_red_y[warp_id][col] = y;
        __syncthreads();

        if (tid < 16) {
            raw_out[(size_t)row * 4096 + vh * 128 + dv_base + tid] =
                s_red_y[0][tid] + s_red_y[1][tid] + s_red_y[2][tid] + s_red_y[3][tid];
        }
        if (t + 1 < K) {
            __syncthreads();
        }
    }

    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        s_state[k_grp + (r << 3)][col] = __float2bfloat16(s_reg[r]);
    }
    __syncthreads();
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int idx = tid + pass * 128;
        const int ki = idx >> 1;
        const int half_col = (idx & 1) << 3;
        *reinterpret_cast<uint4*>(out_head_ptr + (size_t)ki * 128 + dv_base + half_col) =
            *reinterpret_cast<const uint4*>(&s_state[ki][half_col]);
    }

    __threadfence();
    __syncthreads();
    unsigned int* done = head_done + c * 32 + vh;
    if (tid == 0) {
        s_is_last = (atomicAdd(done, 1u) == 7u) ? 1u : 0u;
    }
    __syncthreads();
    if (s_is_last == 0u) return;
    __threadfence();
    if (tid == 0) *done = 0u;

    pdl_launch_dependents();

    const float nw = __bfloat162float(norm_w[tid]);
    for (int t = 0; t < K; ++t) {
        const size_t idx = (row0 + t) * 4096 + (size_t)vh * 128 + tid;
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

// ============================================================================
// V33-2: Half-warp `uint4` SMEM-cached atomic MoE down_proj (replaces V19 at C=1).
// Grid: (32, min(8 * B, 128), 1), Block: (256, 1, 1). Exact 10-arg ABI of V19.
// ============================================================================
extern "C" __global__ __launch_bounds__(256, 4) void moe_nvfp4_down_atomic_v32_sm120(
    const uint8_t* __restrict__ down_u8,
    const uint8_t* __restrict__ down_sc,
    const float* __restrict__ down_ts,
    const int32_t* __restrict__ num_active,
    const int32_t* __restrict__ active_experts,
    const int32_t* __restrict__ group_offsets,
    const int32_t* __restrict__ group_entries,
    const float* __restrict__ topk_weights,      // [B, 8]
    const __nv_bfloat16* __restrict__ mid_in_bf, // [B, 8, 512]
    float* __restrict__ block_out                // [B, 2048] f32 (pre-seeded with shared_out)
) {
    const int g = blockIdx.y;
    const int tid = threadIdx.x;
    const int hw = tid >> 4;
    const int hl = tid & 15;
    const int row_base = blockIdx.x * 64 + hw * 4;

    pdl_wait_primary();
    if (g >= num_active[0] || blockIdx.x >= 32) return;

    const int e = active_experts[g];
    const int beg = group_offsets[g];
    const int end = group_offsets[g + 1];
    if (beg >= end) {
        pdl_launch_dependents();
        return;
    }

    __shared__ __align__(16) uint4 s_w[4][256];
    const size_t base_row_off = (size_t)e * 2048 + row_base;
#ifdef QWEN4_WIDE_L2_SM120A
    const uint4 w0_raw = ld_l2_256b_u4_sm120(reinterpret_cast<const uint4*>(down_u8 + (base_row_off + 0) * 256) + hl);
    const uint4 w1_raw = ld_l2_256b_u4_sm120(reinterpret_cast<const uint4*>(down_u8 + (base_row_off + 1) * 256) + hl);
    const uint4 w2_raw = ld_l2_256b_u4_sm120(reinterpret_cast<const uint4*>(down_u8 + (base_row_off + 2) * 256) + hl);
    const uint4 w3_raw = ld_l2_256b_u4_sm120(reinterpret_cast<const uint4*>(down_u8 + (base_row_off + 3) * 256) + hl);
    const uint32_t sc01 = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(down_sc + (base_row_off + 0) * 32) + hl))
        | (static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(down_sc + (base_row_off + 1) * 32) + hl)) << 16);
    const uint32_t sc23 = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(down_sc + (base_row_off + 2) * 32) + hl))
        | (static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(down_sc + (base_row_off + 3) * 32) + hl)) << 16);
#else
    const uint4 w0_raw = ld_cs_u4_sm120(reinterpret_cast<const uint4*>(down_u8 + (base_row_off + 0) * 256) + hl);
    const uint4 w1_raw = ld_cs_u4_sm120(reinterpret_cast<const uint4*>(down_u8 + (base_row_off + 1) * 256) + hl);
    const uint4 w2_raw = ld_cs_u4_sm120(reinterpret_cast<const uint4*>(down_u8 + (base_row_off + 2) * 256) + hl);
    const uint4 w3_raw = ld_cs_u4_sm120(reinterpret_cast<const uint4*>(down_u8 + (base_row_off + 3) * 256) + hl);
    const uint32_t sc01 = static_cast<uint32_t>(ld_cs_u16_sm120(reinterpret_cast<const uint16_t*>(down_sc + (base_row_off + 0) * 32) + hl))
        | (static_cast<uint32_t>(ld_cs_u16_sm120(reinterpret_cast<const uint16_t*>(down_sc + (base_row_off + 1) * 32) + hl)) << 16);
    const uint32_t sc23 = static_cast<uint32_t>(ld_cs_u16_sm120(reinterpret_cast<const uint16_t*>(down_sc + (base_row_off + 2) * 32) + hl))
        | (static_cast<uint32_t>(ld_cs_u16_sm120(reinterpret_cast<const uint16_t*>(down_sc + (base_row_off + 3) * 32) + hl)) << 16);
#endif
    s_w[0][tid] = w0_raw;
    s_w[1][tid] = w1_raw;
    s_w[2][tid] = w2_raw;
    s_w[3][tid] = w3_raw;
    const float dts = down_ts[e];
    pdl_launch_dependents();

    __shared__ __align__(16) uint4 s_mid[4][64];
    __shared__ int32_t s_ent[4];
    __shared__ float s_wscale[4];

    const int m_r = tid >> 6;
    const int m_c = tid & 63;
    const int m_j = m_c & 3;
    const int m_hl = m_c >> 2;
    const int sm_idx = (m_j << 4) | (m_hl ^ (m_j << 1)); // zero-conflict XOR swizzle

    for (int base = beg; base < end; base += 4) {
        const int chunk_n = min(4, end - base);
        if (tid < chunk_n) {
            const int ent = group_entries[base + tid];
            s_ent[tid] = ent;
            s_wscale[tid] = topk_weights[ent] * dts;
        }
        if (m_r < chunk_n) {
            const int ent = group_entries[base + m_r];
            s_mid[m_r][sm_idx] = reinterpret_cast<const uint4*>(mid_in_bf + (size_t)ent * 512)[m_c];
        }
        __syncthreads();

        #pragma unroll 1
        for (int r = 0; r < 4; ++r) {
            const uint4 wr = lds_u4_volatile_v15_sm120(&s_w[r][tid]);
            const uint32_t w0 = wr.x;
            const uint32_t w1 = wr.y;
            const uint32_t w2 = wr.z;
            const uint32_t w3 = wr.w;
            const uint16_t sc_u16 = (r == 0) ? static_cast<uint16_t>(sc01)
                : (r == 1) ? static_cast<uint16_t>(sc01 >> 16)
                : (r == 2) ? static_cast<uint16_t>(sc23)
                : static_cast<uint16_t>(sc23 >> 16);
            const float2 scf = fp8x2_to_f2(sc_u16);
            const int row = row_base + r;

            for (int k = 0; k < chunk_n; ++k) {
                const uint4 mr0 = s_mid[k][hl ^ (0 << 1)];
                const uint4 mr1 = s_mid[k][16 + (hl ^ (1 << 1))];
                const __nv_bfloat162* m0 = reinterpret_cast<const __nv_bfloat162*>(&mr0);
                const __nv_bfloat162* m1 = reinterpret_cast<const __nv_bfloat162*>(&mr1);
                __nv_bfloat162 a0 = __hmul2(decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(w0)), m0[0]);
                a0 = __hfma2(decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(w0 >> 8)), m0[1], a0);
                a0 = __hfma2(decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(w0 >> 16)), m0[2], a0);
                a0 = __hfma2(decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(w0 >> 24)), m0[3], a0);
                a0 = __hfma2(decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(w1)), m1[0], a0);
                a0 = __hfma2(decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(w1 >> 8)), m1[1], a0);
                a0 = __hfma2(decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(w1 >> 16)), m1[2], a0);
                a0 = __hfma2(decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(w1 >> 24)), m1[3], a0);
                const float2 f0 = __bfloat1622float2(a0);

                const uint4 mr2 = s_mid[k][32 + (hl ^ (2 << 1))];
                const uint4 mr3 = s_mid[k][48 + (hl ^ (3 << 1))];
                const __nv_bfloat162* m2 = reinterpret_cast<const __nv_bfloat162*>(&mr2);
                const __nv_bfloat162* m3 = reinterpret_cast<const __nv_bfloat162*>(&mr3);
                __nv_bfloat162 a1 = __hmul2(decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(w2)), m2[0]);
                a1 = __hfma2(decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(w2 >> 8)), m2[1], a1);
                a1 = __hfma2(decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(w2 >> 16)), m2[2], a1);
                a1 = __hfma2(decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(w2 >> 24)), m2[3], a1);
                a1 = __hfma2(decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(w3)), m3[0], a1);
                a1 = __hfma2(decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(w3 >> 8)), m3[1], a1);
                a1 = __hfma2(decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(w3 >> 16)), m3[2], a1);
                a1 = __hfma2(decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(w3 >> 24)), m3[3], a1);
                const float2 f1 = __bfloat1622float2(a1);

                float sum = fmaf(f0.x + f0.y, scf.x, (f1.x + f1.y) * scf.y);
                sum += __shfl_xor_sync(0xffffffffu, sum, 8);
                sum += __shfl_xor_sync(0xffffffffu, sum, 4);
                sum += __shfl_xor_sync(0xffffffffu, sum, 2);
                sum += __shfl_xor_sync(0xffffffffu, sum, 1);
                if (hl == 0) {
                    const int tok = s_ent[k] >> 3;
                    atomicAdd(&block_out[(size_t)tok * 2048 + row], sum * s_wscale[k]);
                }
            }
        }
        if (base + 8 < end) {
            __syncthreads();
        }
    }
}

// ============================================================================
// V33-4: FP16 -> NVFP4 block-16 row quantizer (for DFlash2 W4A4 shortlist lm_head).
// Grid: (ceil(num_rows / 4), 1, 1), Block: (128, 1, 1).
// ============================================================================
extern "C" __global__ __launch_bounds__(128, 4) void nvfp4_quantize_rows_fp16_v33_sm120(
    const __half* __restrict__ src_fp16, // [num_rows, K]
    uint8_t* __restrict__ dst_packed,    // [num_rows, K / 2] e2m1
    uint8_t* __restrict__ dst_scales,    // [num_rows, K / 16] ue4m3
    float* __restrict__ row_gs,          // [num_rows] f32
    int num_rows,
    int K
) {
    pdl_wait_primary();

    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row < num_rows && K >= 16 && (K & 15) == 0) {
        const int nblk = K >> 4;
        const size_t row_off = (size_t)row * K;

        float amax = 0.0f;
        #pragma unroll 1
        for (int blk = lane; blk < nblk; blk += 32) {
            const uint4 raw0 = *reinterpret_cast<const uint4*>(src_fp16 + row_off + ((size_t)blk << 4));
            const uint4 raw1 = *reinterpret_cast<const uint4*>(src_fp16 + row_off + ((size_t)blk << 4) + 8);
            const __half2* h0 = reinterpret_cast<const __half2*>(&raw0);
            const __half2* h1 = reinterpret_cast<const __half2*>(&raw1);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 f0 = __half22float2(h0[i]);
                const float2 f1 = __half22float2(h1[i]);
                amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
            }
        }
        amax = __shfl_sync(0xffffffffu, warp_reduce_max_sm120(amax), 0);

        const float g = __fmul_rn(amax, V26_NVFP4_INV_GS);
        const float inv_g = (g > 0.0f) ? __frcp_rn(g) : 0.0f;

        #pragma unroll 1
        for (int blk = lane; blk < nblk; blk += 32) {
            const uint4 raw0 = *reinterpret_cast<const uint4*>(src_fp16 + row_off + ((size_t)blk << 4));
            const uint4 raw1 = *reinterpret_cast<const uint4*>(src_fp16 + row_off + ((size_t)blk << 4) + 8);
            const __half2* h0 = reinterpret_cast<const __half2*>(&raw0);
            const __half2* h1 = reinterpret_cast<const __half2*>(&raw1);
            float v[16];
            float bmax = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 f0 = __half22float2(h0[i]);
                const float2 f1 = __half22float2(h1[i]);
                v[2 * i] = f0.x;
                v[2 * i + 1] = f0.y;
                v[8 + 2 * i] = f1.x;
                v[8 + 2 * i + 1] = f1.y;
                bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
            }
            const uint8_t sc = f32_to_fp8_e4m3_sm120(__fmul_rn(__fmul_rn(bmax, V26_INV_6), inv_g));
            const float eff = __fmul_rn(fp8x2_to_f2((uint16_t)sc).x, g);
            const float inv_eff = (eff > 1e-30f) ? __frcp_rn(eff) : 0.0f;
            uint32_t lo = 0u;
            uint32_t hi = 0u;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t b_lo = static_cast<uint32_t>(
                    encode_e2m1x2_hw_sm120(__fmul_rn(v[2 * i], inv_eff), __fmul_rn(v[2 * i + 1], inv_eff))
                );
                const uint32_t b_hi = static_cast<uint32_t>(
                    encode_e2m1x2_hw_sm120(__fmul_rn(v[8 + 2 * i], inv_eff), __fmul_rn(v[8 + 2 * i + 1], inv_eff))
                );
                lo |= b_lo << (8 * i);
                hi |= b_hi << (8 * i);
            }
            *reinterpret_cast<uint2*>(dst_packed + (size_t)row * (K >> 1) + ((size_t)blk << 3)) = make_uint2(lo, hi);
            dst_scales[(size_t)row * nblk + blk] = sc;
        }
        if (lane == 0) row_gs[row] = g;
    }

    pdl_launch_dependents();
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

// ============================================================================
// V33-5: Coalesced 16-token-tile HC up + sigmoid mix (replaces V29 uncoalesced mix).
// Eliminates 87-94% partial-sector waste on `normed` / `out` / `out_fp16` (`Sec/Ld = 4.45`,
// `40.9 GB/s` in V29) via a 2-phase barrier-free sigmoid buffer (`s_sig[16][4][8]`) and
// all-8-warps coalesced 32-byte sector Phase 2 (~12.3 KiB SMEM -> 6 CTAs/SM).
// Grid: (256, (B + 15) / 16, 1), Block: (256, 1, 1). Exact 8-arg ABI of V29.
// ============================================================================
#define V33_HC_BM 16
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

// ============================================================================
// V33-6: SMEM-cached X_fp16 + register-streamed MoE gate_up + SwiGLU (replaces V15 at C=1..8).
// Eliminates V15's 64-byte-strided global X_fp16 reads (`Sec/Ld = 19.46`, `130.8 GB/s`) and
// `s_w[4][256]` SMEM bounce by caching up to 4 tokens of X_fp16 in conflict-free SMEM
// (`sm_idx = ((c & 3) << 6) | (c >> 2)`) and overlapping Phase-1 `ld_cs_u4` weight loads with
// Phase-0 compute. Bit-for-bit identical arithmetic to V15.
// Grid: (64, min(8 * B, 128), 1), Block: (256, 1, 1). Exact 12-arg ABI of V15.
// ============================================================================
template <int CHUNK>
__device__ __forceinline__ void moe_gate_up_group_chunk_smem_v33_sm120(
    uint32_t g_lo, uint32_t g_hi, float gs,
    uint32_t u_lo, uint32_t u_hi, float us,
    const uint4 (&s_x)[CHUNK][256],
    int n, int sm_base, int sm_col,
    float (&g_acc)[CHUNK], float (&u_acc)[CHUNK]
) {
    const Fp4GroupH2V15 gw = decode_fp4_group_h2_v15_sm120(g_lo, g_hi);
    const Fp4GroupH2V15 uw = decode_fp4_group_h2_v15_sm120(u_lo, u_hi);
    #pragma unroll 1
    for (int t = 0; t < n; ++t) {
        const uint4 x0 = s_x[t][sm_base + sm_col];
        const uint4 x1 = s_x[t][sm_base + 64 + sm_col];
        const float gd = dot16_pre_h2_v15_sm120(gw, x0, x1);
        const float ud = dot16_pre_h2_v15_sm120(uw, x0, x1);
        #pragma unroll
        for (int i = 0; i < CHUNK; ++i) {
            if (i == t) {
                g_acc[i] = fmaf(gd, gs, g_acc[i]);
                u_acc[i] = fmaf(ud, us, u_acc[i]);
            }
        }
    }
}

// Wave 4.8C: Unified 16 KiB `s_x[4][256]` (5 CTAs/SM instead of 33.8 KiB 2 CTAs/SM -> 2.5x
// occupancy on Single-Stream B=5/8, C=4, C=8!) with 256B L2 sector prefetch under QWEN4_WIDE_L2_SM120A.
extern "C" __global__ __launch_bounds__(256, 4) void moe_nvfp4_gate_up_swiglu_v33_sm120(
    const uint8_t* __restrict__ gate_u8,
    const uint8_t* __restrict__ gate_sc,
    const float* __restrict__ gate_ts,
    const uint8_t* __restrict__ up_u8,
    const uint8_t* __restrict__ up_sc,
    const float* __restrict__ up_ts,
    const int32_t* __restrict__ num_active,
    const int32_t* __restrict__ active_experts,
    const int32_t* __restrict__ group_offsets,
    const int32_t* __restrict__ group_entries,
    const __half* __restrict__ X_fp16,          // [B, 2048]
    __nv_bfloat16* __restrict__ mid_out_bf      // [B, 8, 512]
) {
    __shared__ __align__(16) uint4 s_x[4][256]; // 16 KiB SMEM -> 4-5 CTAs/SM on Blackwell!
    __shared__ int32_t s_ent[4];

    const int g = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * 8 + warp_id;

    pdl_wait_primary();
    if (g >= num_active[0] || row >= 512) return;

    const int e = active_experts[g];
    const int beg = group_offsets[g];
    const int end = group_offsets[g + 1];
    if (beg >= end) {
        pdl_launch_dependents();
        return;
    }

    const size_t row_off_u8 = ((size_t)e * 512 + row) * 1024;
    const size_t row_off_sc = ((size_t)e * 512 + row) * 128;
    const uint4* g_ptr = reinterpret_cast<const uint4*>(gate_u8 + row_off_u8);
    const uint4* u_ptr = reinterpret_cast<const uint4*>(up_u8 + row_off_u8);
    const uint16_t* gs_ptr = reinterpret_cast<const uint16_t*>(gate_sc + row_off_sc);
    const uint16_t* us_ptr = reinterpret_cast<const uint16_t*>(up_sc + row_off_sc);
    const float gts = gate_ts[e];
    const float uts = up_ts[e];
    const int sm_store_idx = ((tid & 3) << 6) | (tid >> 2);

    pdl_launch_dependents();

    for (int base = beg; base < end; base += 4) {
        const int n = min(4, end - base);
        if (tid < n) {
            s_ent[tid] = group_entries[base + tid];
        }
        // Coalesced 128-byte-aligned X_fp16 staging into bank-conflict-free SMEM.
        for (int t = 0; t < n; ++t) {
            const int ent_t = group_entries[base + t];
            s_x[t][sm_store_idx] = reinterpret_cast<const uint4*>(X_fp16 + (size_t)(ent_t >> 3) * 2048)[tid];
        }
        __syncthreads();

#ifdef QWEN4_WIDE_L2_SM120A
        const uint4 gw0 = ld_l2_256b_u4_sm120(g_ptr + lane);
        const uint4 uw0 = ld_l2_256b_u4_sm120(u_ptr + lane);
        const uint16_t gs0_u16 = __ldg(gs_ptr + lane);
        const uint16_t us0_u16 = __ldg(us_ptr + lane);
        const uint4 gw1 = ld_l2_256b_u4_sm120(g_ptr + lane + 32);
        const uint4 uw1 = ld_l2_256b_u4_sm120(u_ptr + lane + 32);
        const uint16_t gs1_u16 = __ldg(gs_ptr + lane + 32);
        const uint16_t us1_u16 = __ldg(us_ptr + lane + 32);
#else
        const bool more_chunks = (base + 4 < end);
        const uint4 gw0 = more_chunks ? ld_l2_normal_u4_sm120(g_ptr + lane) : ld_cs_u4_sm120(g_ptr + lane);
        const uint4 uw0 = more_chunks ? ld_l2_normal_u4_sm120(u_ptr + lane) : ld_cs_u4_sm120(u_ptr + lane);
        const uint16_t gs0_u16 = more_chunks ? ld_l2_normal_u16_sm120(gs_ptr + lane) : ld_cs_u16_sm120(gs_ptr + lane);
        const uint16_t us0_u16 = more_chunks ? ld_l2_normal_u16_sm120(us_ptr + lane) : ld_cs_u16_sm120(us_ptr + lane);
        const uint4 gw1 = more_chunks ? ld_l2_normal_u4_sm120(g_ptr + lane + 32) : ld_cs_u4_sm120(g_ptr + lane + 32);
        const uint4 uw1 = more_chunks ? ld_l2_normal_u4_sm120(u_ptr + lane + 32) : ld_cs_u4_sm120(u_ptr + lane + 32);
        const uint16_t gs1_u16 = more_chunks ? ld_l2_normal_u16_sm120(gs_ptr + lane + 32) : ld_cs_u16_sm120(gs_ptr + lane + 32);
        const uint16_t us1_u16 = more_chunks ? ld_l2_normal_u16_sm120(us_ptr + lane + 32) : ld_cs_u16_sm120(us_ptr + lane + 32);
#endif

        float g_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float u_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        {
            const float2 gs = fp8x2_to_f2(gs0_u16);
            const float2 us = fp8x2_to_f2(us0_u16);
            moe_gate_up_group_chunk_smem_v33_sm120<4>(gw0.x, gw0.y, gs.x, uw0.x, uw0.y, us.x, s_x, n, 0, lane, g_acc, u_acc);
            moe_gate_up_group_chunk_smem_v33_sm120<4>(gw0.z, gw0.w, gs.y, uw0.z, uw0.w, us.y, s_x, n, 128, lane, g_acc, u_acc);
        }
        {
            const float2 gs = fp8x2_to_f2(gs1_u16);
            const float2 us = fp8x2_to_f2(us1_u16);
            moe_gate_up_group_chunk_smem_v33_sm120<4>(gw1.x, gw1.y, gs.x, uw1.x, uw1.y, us.x, s_x, n, 0, 32 + lane, g_acc, u_acc);
            moe_gate_up_group_chunk_smem_v33_sm120<4>(gw1.z, gw1.w, gs.y, uw1.z, uw1.w, us.y, s_x, n, 128, 32 + lane, g_acc, u_acc);
        }

        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            if (t < n) {
                const float g_sum = warp_reduce_sum(g_acc[t]) * gts;
                const float u_sum = warp_reduce_sum(u_acc[t]) * uts;
                if (lane == 0) {
                    mid_out_bf[(size_t)s_ent[t] * 512 + row] = __float2bfloat16(silu_f(g_sum) * u_sum);
                }
            }
        }
        if (base + 4 < end) {
            __syncthreads();
        }
    }
}
