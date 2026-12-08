// V25 (Wave 1A-2, RTX PRO 6000 Blackwell sm_120a, 188 SMs, 128 MiB L2): batched multi-slot
// multi-token target verify for C = 1..=64 slots x K = 1..=16 tokens (up to 1024 verify rows) in one
// unbroken 40-layer pass, plus exact rollback to num_accepted[c] and the batched lm_head Top-32 +
// lossless stochastic verify.
//
// Included at the bottom of `qwen4_sm120.cu`, so it reuses that file's device helpers
// (pdl_wait_primary / pdl_launch_dependents, silu_f, sigmoid_f, warp_reduce_sum,
// warp_reduce_max_sm120, warp_reduce_sum_all_sm120, fp8x2 / mma V20 helpers, philox_u01_sm120,
// warp_topk_insert_sm120, block_merge_warps_topk_sm120, stoch_head_v13_sm120, stoch_pick_v13_sm120,
// mrope_sincos_d64, f32_to_fp8_e4m3_sm120) and defines no duplicate symbols.
//
// Row convention: verify row r = c * K + k is token k of slot c. Rows fed for slot c are
// [last committed token, draft_0, ..., draft_{K-2}], so num_accepted[c] = adv in 1..=K means the
// committed recurrent / conv state is the state after the first adv rows.
//
// CPU references: `crates/qwen4-kernels/tests/pro6000_verify_tdd.rs`.

#define V25_MAX_SLOTS 64
#define V25_MAX_K 16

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
// V25-3: multi-slot K-token GDN ping-pong verify + fused per-head RMSNorm + SiLU(z) gate.
// ============================================================================
// Block (vh, col_tile, c) runs `fused_gdn_verify_pingpong_rmsnorm_gate_v14_sm120` for slot c over
// rows c * K + t: reads ssm_in_ptrs[c] (S_live, untouched), writes only the post-(K-1) state to
// ssm_out_ptrs[c] (S_alt), and logs (k_norm, v) bf16 / (decay, beta) f32 for t = 0..K-2 into
// replay_kv_log [C, max_log_steps, 48, 128] / replay_gb_log [C, max_log_steps, 64].
// head_done[c * 32 + vh] is a self-resetting arrival counter: the 16th column block of the head
// applies the RMSNorm gate to all K rows.
// Grid: (32, 16, C), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 8) void gdn_verify_pingpong_multi_slot_v25_sm120(
    const float* __restrict__ qkv,                     // [C * K, 8192] post conv
    const float* __restrict__ a_proj,                  // [C * K, 32]
    const float* __restrict__ b_proj,                  // [C * K, 32]
    const __nv_bfloat16* __restrict__ A_log,           // [32]
    const __nv_bfloat16* __restrict__ dt_bias,         // [32]
    const __nv_bfloat16* const* __restrict__ ssm_in_ptrs, // [C] -> [32, 128, 128] bf16
    __nv_bfloat16* const* __restrict__ ssm_out_ptrs,   // [C] -> [32, 128, 128] bf16
    float* raw_out,                                    // [C * K, 32, 128] f32 (may alias out)
    __nv_bfloat16* __restrict__ replay_kv_log,         // [C, max_log_steps, 48, 128] bf16 (nullable)
    float* __restrict__ replay_gb_log,                 // [C, max_log_steps, 64] f32 (nullable)
    const float* __restrict__ z,                       // [C * K, 32, 128] f32
    const __nv_bfloat16* __restrict__ norm_w,          // [128] bf16 (non-shifted)
    float* out,                                        // [C * K, 32, 128] f32 (may alias raw_out)
    __half* __restrict__ out_fp16,                     // [C * K, 32, 128] fp16 (nullable)
    unsigned int* __restrict__ head_done,              // [V25_MAX_SLOTS * 32] zero-initialized once
    int C,
    int K,
    int max_log_steps
) {
    const int vh = blockIdx.x;
    const int col_tile = blockIdx.y;
    const int c = blockIdx.z;
    if (vh >= 32 || col_tile >= 16 || c >= C || c >= V25_MAX_SLOTS || K < 1 || K > V25_MAX_K) return;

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

    *reinterpret_cast<uint4*>(&s_state[tid][0]) =
        *reinterpret_cast<const uint4*>(in_head_ptr + (size_t)tid * 128 + dv_base);
    __syncthreads();

    float s_reg[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        s_reg[r] = __bfloat162float(s_state[k_grp + (r << 4)][col]);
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
                if (tid < 8) {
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
            raw_out[(size_t)row * 4096 + vh * 128 + dv_base + tid] =
                s_red_y[0][tid] + s_red_y[1][tid] + s_red_y[2][tid] + s_red_y[3][tid];
        }
        if (t + 1 < K) {
            __syncthreads();
        }
    }

    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        s_state[k_grp + (r << 4)][col] = __float2bfloat16(s_reg[r]);
    }
    __syncthreads();
    *reinterpret_cast<uint4*>(out_head_ptr + (size_t)tid * 128 + dv_base) =
        *reinterpret_cast<const uint4*>(&s_state[tid][0]);

    __threadfence();
    __syncthreads();
    unsigned int* done = head_done + c * 32 + vh;
    if (tid == 0) {
        s_is_last = (atomicAdd(done, 1u) == 15u) ? 1u : 0u;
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
// V25-4: ReplaySSM for ALL layers x ALL slots in one launch.
// ============================================================================
// Invariant after this kernel: ssm_out_ptrs_all30[layer * max_slots_stride + c] holds the exact
// committed post-adv state of EVERY slot, so the host flips bank[c] ^= 1 for every slot with no
// per-slot branching:
//   - adv >= K: V25-3 already wrote the post-K state into ssm_out -> return immediately.
//   - adv <  K: replay t = 0..adv-1 from ssm_in with the logged (k_norm, v, decay, beta).
// replay_kv_pool: [num_layers, C, max_log_steps, 48, 128] bf16; replay_gb_pool: [num_layers, C,
// max_log_steps, 64] f32 (layer l's slices are V25-3's logs).
// Grid: (32, 16, num_layers * C), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 8) void gdn_replay_all30_multi_slot_v25_sm120(
    const __nv_bfloat16* const* __restrict__ ssm_in_ptrs_all30, // [num_layers * max_slots_stride]
    __nv_bfloat16* const* __restrict__ ssm_out_ptrs_all30,      // [num_layers * max_slots_stride]
    const __nv_bfloat16* __restrict__ replay_kv_pool,
    const float* __restrict__ replay_gb_pool,
    const int32_t* __restrict__ num_accepted,                   // [C] in 1..=K
    int max_slots_stride,
    int max_log_steps,
    int num_layers,
    int C,
    int K
) {
    const int vh = blockIdx.x;
    const int col_tile = blockIdx.y;
    if (vh >= 32 || col_tile >= 16 || C < 1 || C > V25_MAX_SLOTS || K < 1 || K > V25_MAX_K) return;
    const int layer = blockIdx.z / C;
    const int c = blockIdx.z - layer * C;
    if (layer >= num_layers) return;

    const bool full_sector = (gridDim.y == 8u);
    const int n_passes = full_sector ? 2 : 1;
    const int dv_tile_base = full_sector ? (col_tile << 4) : (col_tile << 3);
    const int kh = vh >> 1;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int k_grp = tid >> 3;
    const int col = tid & 7;

    __shared__ __align__(16) __nv_bfloat16 s_state[128][16];
    __shared__ float s_k[128];
    __shared__ float s_red_v[4][8];

    pdl_wait_primary();

    const int adv = num_accepted[c];
    if (adv >= K) {
        pdl_launch_dependents();
        return;
    }

    const size_t ptr_idx = (size_t)layer * max_slots_stride + c;
    const __nv_bfloat16* in_head = ssm_in_ptrs_all30[ptr_idx] + (size_t)vh * 128 * 128;
    __nv_bfloat16* out_head = ssm_out_ptrs_all30[ptr_idx] + (size_t)vh * 128 * 128;
    const size_t lc = (size_t)layer * C + c;
    const __nv_bfloat16* kv_log = replay_kv_pool + lc * max_log_steps * (48 * 128);
    const float* gb_log = replay_gb_pool + lc * max_log_steps * 64;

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

    const int steps = min(max(adv, 0), max_log_steps);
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
            s_k[tid] = __bfloat162float(kv_log[kv_t_base + (size_t)kh * 128 + tid]);
            const float decay = gb_log[(size_t)t * 64 + vh];
            const float beta = gb_log[(size_t)t * 64 + 32 + vh];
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
            const float v_val = __bfloat162float(kv_log[kv_t_base + (size_t)(16 + vh) * 128 + dv_base + col]);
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

// ============================================================================
// V25-5: multi-slot K-token Q/K GemmaRMSNorm + interleaved 3D mRoPE + paged FP8 KV scatter.
// ============================================================================
// Row r = blockIdx.y = c * K + k. seq_lens[c] is the length BEFORE these K tokens, so token k
// writes KV position p = seq_lens[c] + k into page row
// (page_table[c, p >> page_shift] << page_shift) + (p & page_mask). pos_t / pos_h / pos_w hold one
// mRoPE position per verify row (row r rotates at pos_axis[r], the layout of every other attention
// prep kernel); nullable -> p. Math is
// `full_attn_prep_mrope_kv_paged_multi_slot_v13_sm120` per row.
// Grid: (16, C * K, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void full_attn_prep_mrope_kv_paged_verify_v25_sm120(
    const float* __restrict__ q_and_gate,       // [C * K, 16, 512]
    const float* __restrict__ k_in,             // [C * K, 2, 256]
    const float* __restrict__ v_in,             // [C * K, 2, 256]
    const __nv_bfloat16* __restrict__ q_norm_w, // [256] bf16
    const __nv_bfloat16* __restrict__ k_norm_w, // [256] bf16
    const int32_t* __restrict__ pos_t,          // [C * K] per row (nullable)
    const int32_t* __restrict__ pos_h,          // [C * K] per row (nullable)
    const int32_t* __restrict__ pos_w,          // [C * K] per row (nullable)
    const int32_t* __restrict__ page_table,     // [C, max_pages_per_seq]
    const int32_t* __restrict__ seq_lens,       // [C] tokens BEFORE these K
    float* __restrict__ q_rot_out,              // [C * K, 16, 256] f32
    float* __restrict__ gate_out,               // [C * K, 16, 256] f32
    uint8_t* __restrict__ k_pages,              // [num_pages, page_size, 2, 256] fp8 e4m3
    float* __restrict__ k_scales,               // [num_pages, page_size, 2] f32
    uint8_t* __restrict__ v_pages,              // [num_pages, page_size, 2, 256] fp8 e4m3
    float* __restrict__ v_scales,               // [num_pages, page_size, 2] f32
    int max_pages_per_seq,
    int page_shift,
    int C,
    int K
) {
    const int qh = blockIdx.x;
    const int row_idx = blockIdx.y;
    if (qh >= 16 || K < 1 || K > V25_MAX_K || row_idx >= C * K) return;
    const int c = row_idx / K;
    const int k = row_idx - c * K;
    if (c >= V25_MAX_SLOTS) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int kvh = qh >> 3;
    const size_t rr = (size_t)row_idx;

    __shared__ float s_q[256];
    __shared__ float s_k[256];
    __shared__ float s_red[8];
    __shared__ float s_red_v[8];
    __shared__ float s_inv_sc[2];

    pdl_wait_primary();

    const int p = seq_lens[c] + k;

    const float qr = q_and_gate[rr * 8192 + qh * 512 + tid];
    gate_out[rr * 4096 + qh * 256 + tid] = q_and_gate[rr * 8192 + qh * 512 + 256 + tid];

    const float qsq_w = warp_reduce_sum(qr * qr);
    if (lane == 0) s_red[warp_id] = qsq_w;
    __syncthreads();
    if (tid < 32) {
        const float tot = warp_reduce_sum((tid < 8) ? s_red[tid] : 0.0f);
        if (tid == 0) s_red[0] = rsqrtf(tot / 256.0f + 1e-6f) * rsqrtf(256.0f);
    }
    __syncthreads();
    s_q[tid] = qr * s_red[0] * (1.0f + __bfloat162float(q_norm_w[tid]));
    __syncthreads();

    float rot_c = 1.0f;
    float rot_s = 0.0f;
    if (tid < 32) {
        const int rem3 = tid % 3;
        const int32_t rp = (rem3 == 1)
            ? ((pos_h != nullptr) ? pos_h[row_idx] : p)
            : ((rem3 == 2 && tid < 30)
                ? ((pos_w != nullptr) ? pos_w[row_idx] : p)
                : ((pos_t != nullptr) ? pos_t[row_idx] : p));
        mrope_sincos_d64(rp, tid, rot_c, rot_s);
        const float q0 = s_q[tid];
        const float q1 = s_q[tid + 32];
        s_q[tid]      = q0 * rot_c - q1 * rot_s;
        s_q[tid + 32] = q0 * rot_s + q1 * rot_c;
    }
    __syncthreads();
    q_rot_out[rr * 4096 + qh * 256 + tid] = s_q[tid];

    if ((qh & 7) == 0) {
        const float kr = k_in[rr * 512 + kvh * 256 + tid];
        const float ksq_w = warp_reduce_sum(kr * kr);
        if (lane == 0) s_red[warp_id] = ksq_w;
        __syncthreads();
        if (tid < 32) {
            const float tot = warp_reduce_sum((tid < 8) ? s_red[tid] : 0.0f);
            if (tid == 0) s_red[0] = rsqrtf(tot / 256.0f + 1e-6f);
        }
        __syncthreads();
        s_k[tid] = kr * s_red[0] * (1.0f + __bfloat162float(k_norm_w[tid]));
        __syncthreads();
        if (tid < 32) {
            const float k0 = s_k[tid];
            const float k1 = s_k[tid + 32];
            s_k[tid]      = k0 * rot_c - k1 * rot_s;
            s_k[tid + 32] = k0 * rot_s + k1 * rot_c;
        }
        __syncthreads();

        const float k_val = s_k[tid];
        const float v_val = v_in[rr * 512 + kvh * 256 + tid];
        const float k_wmax = warp_reduce_max_sm120(fabsf(k_val));
        const float v_wmax = warp_reduce_max_sm120(fabsf(v_val));
        if (lane == 0) {
            s_red[warp_id] = k_wmax;
            s_red_v[warp_id] = v_wmax;
        }
        __syncthreads();

        const size_t row =
            ((size_t)page_table[(size_t)c * max_pages_per_seq + (p >> page_shift)] << page_shift) +
            (size_t)(p & ((1 << page_shift) - 1));
        if (tid < 32) {
            const float k_max = warp_reduce_max_sm120((tid < 8) ? s_red[tid] : 0.0f);
            const float v_max = warp_reduce_max_sm120((tid < 8) ? s_red_v[tid] : 0.0f);
            if (tid == 0) {
                k_scales[row * 2 + kvh] = (k_max > 1e-30f) ? (k_max * (1.0f / 448.0f)) : 1.0f;
                v_scales[row * 2 + kvh] = (v_max > 1e-30f) ? (v_max * (1.0f / 448.0f)) : 1.0f;
                s_inv_sc[0] = (k_max > 1e-30f) ? (448.0f / k_max) : 0.0f;
                s_inv_sc[1] = (v_max > 1e-30f) ? (448.0f / v_max) : 0.0f;
            }
        }
        __syncthreads();

        const size_t kv_off = row * 512 + kvh * 256 + tid;
        k_pages[kv_off] = f32_to_fp8_e4m3_sm120(k_val * s_inv_sc[0]);
        v_pages[kv_off] = f32_to_fp8_e4m3_sm120(v_val * s_inv_sc[1]);
    }
    pdl_launch_dependents();
}

// ============================================================================
// V25-6: multi-slot causal paged FP8 Tensor Core (m16n8k16) GQA verify attention.
// ============================================================================
// `full_attn_decode_fp8_tc_b8_v20_sm120` (16 MMA rows = 8 Q heads of kvh x 2 tokens) with each
// K / V tile row gathered through the slot's page table. Token tok of slot c attends to KV
// positions 0 .. seq_lens[c] + tok (row_len = seq_lens[c] + 1 + tok). gridDim.y == 1 writes the
// gated output; gridDim.y > 1 writes split partials at global row c * K + tok in the
// `fused_full_attn_splitkv_reduce_fp8_d256` layout [C * K, 16, num_splits(, 256)].
// Grid: (2, num_splits, C * ((K + 1) / 2)), Block: (128, 1, 1).

// Physical page row of logical KV position kp (kp < kp_end), or -1.
__device__ __forceinline__ int64_t paged_row_v25_sm120(
    const int32_t* __restrict__ pt_row, int kp, int kp_end, int page_shift
) {
    if (kp >= kp_end) return -1;
    return ((int64_t)pt_row[kp >> page_shift] << page_shift) + (int64_t)(kp & ((1 << page_shift) - 1));
}

// Raw FP8 K and V bytes of tile row (tid >> 3), bytes (tid & 7) * 32 .. +31 (zero past kp_end).
__device__ __forceinline__ void kv_tile_ld_paged_v25_sm120(
    const uint8_t* __restrict__ k_pages, const uint8_t* __restrict__ v_pages,
    const int32_t* __restrict__ pt_row, int kp, int kp_end, int page_shift, int kvh, int tid,
    uint4& kr0, uint4& kr1, uint4& vr0, uint4& vr1
) {
    const int64_t row = paged_row_v25_sm120(pt_row, kp, kp_end, page_shift);
    if (row >= 0) {
        const size_t off = ((size_t)row * 2 + kvh) * 256 + ((tid & 7) << 5);
        const uint4* ks = reinterpret_cast<const uint4*>(k_pages + off);
        const uint4* vs = reinterpret_cast<const uint4*>(v_pages + off);
        kr0 = __ldg(ks);
        kr1 = __ldg(ks + 1);
        vr0 = __ldg(vs);
        vr1 = __ldg(vs + 1);
    } else {
        kr0 = make_uint4(0u, 0u, 0u, 0u);
        kr1 = kr0;
        vr0 = kr0;
        vr1 = kr0;
    }
}

// Threads 0..15 load the K scale, 16..31 the V scale of tile position kp_base + (tid & 15).
__device__ __forceinline__ float kv_tile_scale_ld_paged_v25_sm120(
    const float* __restrict__ k_scales, const float* __restrict__ v_scales,
    const int32_t* __restrict__ pt_row, int kp_base, int kp_end, int page_shift, int kvh, int tid
) {
    if (tid >= 32) return 0.0f;
    const int64_t row = paged_row_v25_sm120(pt_row, kp_base + (tid & 15), kp_end, page_shift);
    if (row < 0) return 0.0f;
    return (tid < 16) ? k_scales[(size_t)row * 2 + kvh] : v_scales[(size_t)row * 2 + kvh];
}

extern "C" __global__ __launch_bounds__(128, 4) void full_attn_paged_fp8_verify_tc_v25_sm120(
    const float* __restrict__ q_rot,        // [C * K, 16, 256] f32 (1/sqrt(256)-scaled)
    const float* __restrict__ gate_in,      // [C * K, 16, 256] f32
    const uint8_t* __restrict__ k_pages,    // [num_pages, page_size, 2, 256] fp8 e4m3
    const float* __restrict__ k_scales,     // [num_pages, page_size, 2] f32
    const uint8_t* __restrict__ v_pages,    // [num_pages, page_size, 2, 256] fp8 e4m3
    const float* __restrict__ v_scales,     // [num_pages, page_size, 2] f32
    const int32_t* __restrict__ page_table, // [C, max_pages_per_seq]
    const int32_t* __restrict__ seq_lens,   // [C] tokens BEFORE these K
    float* __restrict__ out,                // [C * K, 16, 256] f32 (gridDim.y == 1)
    __half* __restrict__ out_fp16,          // [C * K, 16, 256] fp16 (nullable, gridDim.y == 1)
    float* __restrict__ partial_out,        // [C * K, 16, num_splits, 256] f32 (gridDim.y > 1)
    float* __restrict__ partial_m,          // [C * K, 16, num_splits] f32
    float* __restrict__ partial_l,          // [C * K, 16, num_splits] f32
    int max_pages_per_seq,
    int page_shift,
    int C,
    int K
) {
    const int kvh = blockIdx.x;
    const int split_id = blockIdx.y;
    const int num_splits = gridDim.y;
    if (kvh >= 2 || K < 1 || K > V25_MAX_K) return;
    const int pairs_per_slot = (K + 1) >> 1;
    const int c = blockIdx.z / pairs_per_slot;
    const int tok_pair = blockIdx.z - c * pairs_per_slot;
    if (c >= C || c >= V25_MAX_SLOTS) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    __shared__ __align__(16) __half s_kv[16 * V20_KV_STRIDE];
    __shared__ __align__(16) __half s_p[16 * V20_P_STRIDE];
    __shared__ __align__(16) float s_sc[4][16][24];
    __shared__ float s_qsc[16];
    __shared__ float s_ksc[16];
    __shared__ float s_vsc[16];
    __shared__ float s_alpha[16];
    __shared__ float s_pvs[16];
    __shared__ float s_lsum[16];
    __shared__ float s_mmax[16];

    pdl_wait_primary();

    const int32_t* pt_row = page_table + (size_t)c * max_pages_per_seq;
    const int base_len = seq_lens[c];
    const size_t row0 = (size_t)c * K;
    const int max_kv_len = base_len + 1 + min(tok_pair * 2 + 1, K - 1);
    const int kp_start = (int)(((int64_t)max_kv_len * split_id) / num_splits);
    const int kp_end = (int)(((int64_t)max_kv_len * (split_id + 1)) / num_splits);

    #pragma unroll 1
    for (int r = 0; r < 4; ++r) {
        const int m = (warp_id << 2) + r;
        const int tok = tok_pair * 2 + (m >> 3);
        const int qh = kvh * 8 + (m & 7);
        float4 qa = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 qb = qa;
        if (tok < K) {
            const float4* src =
                reinterpret_cast<const float4*>(q_rot + ((row0 + tok) * 16 + qh) * 256 + (lane << 3));
            qa = src[0];
            qb = src[1];
        }
        float qmax = fmaxf(fmaxf(fmaxf(fabsf(qa.x), fabsf(qa.y)), fmaxf(fabsf(qa.z), fabsf(qa.w))),
                           fmaxf(fmaxf(fabsf(qb.x), fabsf(qb.y)), fmaxf(fabsf(qb.z), fabsf(qb.w))));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) qmax = fmaxf(qmax, __shfl_xor_sync(0xffffffffu, qmax, off));
        const float inv = (qmax > 16384.0f) ? (16384.0f / qmax) : 1.0f;
        if (lane == 0) s_qsc[m] = (qmax > 16384.0f) ? (qmax / 16384.0f) : 1.0f;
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

    uint32_t qf[4][4];
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        const int kb = (warp_id << 6) + (ks << 4);
        qf[ks][0] = lds_u32_v20_sm120(&s_kv[g * V20_KV_STRIDE + kb + 2 * t]);
        qf[ks][1] = lds_u32_v20_sm120(&s_kv[(g + 8) * V20_KV_STRIDE + kb + 2 * t]);
        qf[ks][2] = lds_u32_v20_sm120(&s_kv[g * V20_KV_STRIDE + kb + 2 * t + 8]);
        qf[ks][3] = lds_u32_v20_sm120(&s_kv[(g + 8) * V20_KV_STRIDE + kb + 2 * t + 8]);
    }

    const int sm_row = (warp_id << 2) + (lane >> 3);
    const int j0 = (lane & 7) << 1;
    const int sm_tok = tok_pair * 2 + (sm_row >> 3);
    const int row_len = (sm_tok < K) ? (base_len + 1 + sm_tok) : 0;
    const float row_qsc = s_qsc[sm_row];
    float m_max = -3.402823466e+38f;
    float l_sum = 0.0f;

    float o_acc[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        o_acc[nt][0] = 0.0f;
        o_acc[nt][1] = 0.0f;
        o_acc[nt][2] = 0.0f;
        o_acc[nt][3] = 0.0f;
    }

    const int ld_j = tid >> 3;
    uint4 kr0, kr1, vr0, vr1;
    kv_tile_ld_paged_v25_sm120(k_pages, v_pages, pt_row, kp_start + ld_j, kp_end, page_shift, kvh, tid,
                               kr0, kr1, vr0, vr1);
    float sc_pref = kv_tile_scale_ld_paged_v25_sm120(k_scales, v_scales, pt_row, kp_start, kp_end,
                                                     page_shift, kvh, tid);
    // Early PDL trigger: all of this block's activation inputs are read; dependents only
    // prefetch their own weights before their own pdl_wait_primary().
    pdl_launch_dependents();
    __syncthreads();

    #pragma unroll 1
    for (int kp_base = kp_start; kp_base < kp_end; kp_base += 16) {
        kv_tile_st_v20_sm120(s_kv, tid, kr0, kr1);
        if (tid < 16) s_ksc[tid] = sc_pref;
        else if (tid < 32) s_vsc[tid - 16] = sc_pref;
        __syncthreads();

        float sc[2][4];
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            sc[nt][0] = 0.0f;
            sc[nt][1] = 0.0f;
            sc[nt][2] = 0.0f;
            sc[nt][3] = 0.0f;
        }
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int kb = (warp_id << 6) + (ks << 4);
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const uint32_t b0 = lds_u32_v20_sm120(&s_kv[(nt * 8 + g) * V20_KV_STRIDE + kb + 2 * t]);
                const uint32_t b1 = lds_u32_v20_sm120(&s_kv[(nt * 8 + g) * V20_KV_STRIDE + kb + 2 * t + 8]);
                mma_m16n8k16_f16_acc_v20_sm120(qf[ks][0], qf[ks][1], qf[ks][2], qf[ks][3], b0, b1, sc[nt]);
            }
        }
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            *reinterpret_cast<float2*>(&s_sc[warp_id][g][nt * 8 + 2 * t]) = make_float2(sc[nt][0], sc[nt][1]);
            *reinterpret_cast<float2*>(&s_sc[warp_id][g + 8][nt * 8 + 2 * t]) = make_float2(sc[nt][2], sc[nt][3]);
        }
        __syncthreads();

        kv_tile_st_v20_sm120(s_kv, tid, vr0, vr1);
        const int next_base = kp_base + 16;
        kv_tile_ld_paged_v25_sm120(k_pages, v_pages, pt_row, next_base + ld_j, kp_end, page_shift, kvh, tid,
                                   kr0, kr1, vr0, vr1);
        sc_pref = kv_tile_scale_ld_paged_v25_sm120(k_scales, v_scales, pt_row, next_base, kp_end,
                                                   page_shift, kvh, tid);

        const float2 w0 = *reinterpret_cast<const float2*>(&s_sc[0][sm_row][j0]);
        const float2 w1 = *reinterpret_cast<const float2*>(&s_sc[1][sm_row][j0]);
        const float2 w2 = *reinterpret_cast<const float2*>(&s_sc[2][sm_row][j0]);
        const float2 w3 = *reinterpret_cast<const float2*>(&s_sc[3][sm_row][j0]);
        const float s0 = (((w0.x + w1.x) + w2.x) + w3.x) * row_qsc * s_ksc[j0];
        const float s1 = (((w0.y + w1.y) + w2.y) + w3.y) * row_qsc * s_ksc[j0 + 1];
        const int kp0 = kp_base + j0;
        const bool ok0 = (kp0 < row_len) && (kp0 < kp_end);
        const bool ok1 = (kp0 + 1 < row_len) && (kp0 + 1 < kp_end);
        int any = (ok0 || ok1) ? 1 : 0;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) any |= __shfl_xor_sync(0xffffffffu, any, off);
        const float row_max = shfl_xor8_max_v20_sm120(fmaxf(ok0 ? s0 : -3.402823466e+38f, ok1 ? s1 : -3.402823466e+38f));
        const float new_m = (l_sum > 0.0f) ? fmaxf(m_max, row_max) : row_max;
        const float alpha_raw = (l_sum > 0.0f) ? __expf(m_max - new_m) : 0.0f;
        const float p0 = ok0 ? __expf(s0 - new_m) : 0.0f;
        const float p1 = ok1 ? __expf(s1 - new_m) : 0.0f;
        float tile_l = p0 + p1;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) tile_l += __shfl_xor_sync(0xffffffffu, tile_l, off);
        const float pv0 = p0 * s_vsc[j0];
        const float pv1 = p1 * s_vsc[j0 + 1];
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
            l_sum = l_sum * alpha_raw + tile_l;
            m_max = new_m;
            ph = __floats2half2_rn(pv0 * inv_pv, pv1 * inv_pv);
        }
        *reinterpret_cast<uint32_t*>(&s_p[sm_row * V20_P_STRIDE + j0]) =
            static_cast<uint32_t>(ph.x) | (static_cast<uint32_t>(ph.y) << 16);
        if ((lane & 7) == 0) {
            s_alpha[sm_row] = alpha;
            s_pvs[sm_row] = pvs;
        }
        __syncthreads();

        const float al_lo = s_alpha[g];
        const float al_hi = s_alpha[g + 8];
        const float pv_lo = s_pvs[g];
        const float pv_hi = s_pvs[g + 8];
        const uint32_t pa0 = lds_u32_v20_sm120(&s_p[g * V20_P_STRIDE + 2 * t]);
        const uint32_t pa1 = lds_u32_v20_sm120(&s_p[(g + 8) * V20_P_STRIDE + 2 * t]);
        const uint32_t pa2 = lds_u32_v20_sm120(&s_p[g * V20_P_STRIDE + 2 * t + 8]);
        const uint32_t pa3 = lds_u32_v20_sm120(&s_p[(g + 8) * V20_P_STRIDE + 2 * t + 8]);
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int n = (warp_id << 6) + (nt << 3) + g;
            const uint32_t b0 = pack_h2_v20_sm120(s_kv[(2 * t) * V20_KV_STRIDE + n], s_kv[(2 * t + 1) * V20_KV_STRIDE + n]);
            const uint32_t b1 = pack_h2_v20_sm120(s_kv[(2 * t + 8) * V20_KV_STRIDE + n], s_kv[(2 * t + 9) * V20_KV_STRIDE + n]);
            float d0, d1, d2, d3;
            mma_m16n8k16_f16_v17_sm120(pa0, pa1, pa2, pa3, b0, b1, d0, d1, d2, d3);
            o_acc[nt][0] = fmaf(d0, pv_lo, o_acc[nt][0] * al_lo);
            o_acc[nt][1] = fmaf(d1, pv_lo, o_acc[nt][1] * al_lo);
            o_acc[nt][2] = fmaf(d2, pv_hi, o_acc[nt][2] * al_hi);
            o_acc[nt][3] = fmaf(d3, pv_hi, o_acc[nt][3] * al_hi);
        }
        __syncthreads();
    }

    if ((lane & 7) == 0) {
        s_lsum[sm_row] = l_sum;
        s_mmax[sm_row] = m_max;
    }
    __syncthreads();

    #pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
        const int row = g + (hr << 3);
        const int tok = tok_pair * 2 + hr;
        if (tok < K) {
            const int qh = kvh * 8 + g;
            const size_t grow = row0 + tok;
            const float l = s_lsum[row];
            if (num_splits == 1) {
                const float l_den = fmaxf(l, 1e-6f);
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    const int d = (warp_id << 6) + (nt << 3) + 2 * t;
                    const size_t out_idx = (grow * 16 + qh) * 256 + d;
                    const float v0 = (o_acc[nt][hr * 2] / l_den) * sigmoid_f(gate_in[out_idx]);
                    const float v1 = (o_acc[nt][hr * 2 + 1] / l_den) * sigmoid_f(gate_in[out_idx + 1]);
                    *reinterpret_cast<float2*>(&out[out_idx]) = make_float2(v0, v1);
                    if (out_fp16 != nullptr) {
                        *reinterpret_cast<__half2*>(&out_fp16[out_idx]) = __floats2half2_rn(v0, v1);
                    }
                }
            } else {
                const size_t head_slot = (grow * 16 + qh) * num_splits + split_id;
                const bool live = l > 0.0f;
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    const int d = (warp_id << 6) + (nt << 3) + 2 * t;
                    *reinterpret_cast<float2*>(&partial_out[head_slot * 256 + d]) = live
                        ? make_float2(o_acc[nt][hr * 2], o_acc[nt][hr * 2 + 1])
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

// ============================================================================
// V25-8: Stage-1 Top-K (top_k <= 32) over dense FP32 logits [B, N] (cuBLASLt NVFP4 lm_head GEMM).
// ============================================================================
// Block (x, b) scans slice x of row b (num_blocks_per_row equal 4-aligned slices) with float4
// loads when N % 4 == 0. Each lane builds a 4-bit candidate mask (value not NaN and, once the
// warp list is full, strictly above the warp's current minimum); the warp walks candidate lanes
// in ascending id order and inserts them with `warp_topk_insert_sm120`, so in steady state a
// 128-element step costs one ballot. `block_merge_warps_topk_sm120` merges the 8 warps into one
// descending list (ties: lower id wins) written to
// partial_vals / partial_ids[(b * num_blocks_per_row + x) * top_k + r] (padding: -inf / -1), the
// [B, num_partials, top_k] layout of `gpu_topk_softmax_filter_reduce` and V25-9.
// Grid: (num_blocks_per_row, B, 1), Block: (256, 1, 1).
__device__ __forceinline__ void topk_warp_offer4_v25_sm120(
    float4 v, int32_t id0, unsigned cm, int eff_k, int lane,
    float& tk_v, int32_t& tk_i, float& cur_min, int& fill_cnt
) {
    unsigned lanes = __ballot_sync(0xffffffffu, cm != 0u);
    while (lanes != 0u) {
        const int src = __ffs(lanes) - 1;
        lanes &= lanes - 1u;
        const unsigned scm = __shfl_sync(0xffffffffu, cm, src);
        const int32_t sid = __shfl_sync(0xffffffffu, id0, src);
        const float e0 = __shfl_sync(0xffffffffu, v.x, src);
        const float e1 = __shfl_sync(0xffffffffu, v.y, src);
        const float e2 = __shfl_sync(0xffffffffu, v.z, src);
        const float e3 = __shfl_sync(0xffffffffu, v.w, src);
        if (scm & 1u) warp_topk_insert_sm120(e0, sid, eff_k, lane, tk_v, tk_i, cur_min, fill_cnt);
        if (scm & 2u) warp_topk_insert_sm120(e1, sid + 1, eff_k, lane, tk_v, tk_i, cur_min, fill_cnt);
        if (scm & 4u) warp_topk_insert_sm120(e2, sid + 2, eff_k, lane, tk_v, tk_i, cur_min, fill_cnt);
        if (scm & 8u) warp_topk_insert_sm120(e3, sid + 3, eff_k, lane, tk_v, tk_i, cur_min, fill_cnt);
    }
}

__device__ __forceinline__ unsigned topk_cand_bit_v25_sm120(
    float val, bool in_range, int fill_cnt, int eff_k, float cur_min, float best1, int32_t id, int32_t best1_i
) {
    if (!in_range || val != val) return 0u;
    if (eff_k == 1) {
        return (val > best1 || (val == best1 && id < best1_i)) ? 1u : 0u;
    }
    return (fill_cnt < eff_k || val > cur_min) ? 1u : 0u;
}

extern "C" __global__ __launch_bounds__(256, 4) void gpu_logits_topk32_stage1_v25_sm120(
    const float* __restrict__ logits,      // [B, N] f32
    int N,
    int B,
    int top_k,                             // 1..=32
    float* __restrict__ partial_vals,      // [B, num_blocks_per_row, top_k]
    int32_t* __restrict__ partial_ids,     // [B, num_blocks_per_row, top_k]
    int num_blocks_per_row
) {
    const int blk = blockIdx.x;
    const int b = blockIdx.y;
    if (blk >= num_blocks_per_row || b >= B || top_k < 1 || top_k > 32 || N <= 0) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int eff_k = top_k;

    __shared__ float s_sorted_v[8][32];
    __shared__ int32_t s_sorted_i[8][32];

    const int n4 = (N + 3) >> 2;
    const int chunk4 = (n4 + num_blocks_per_row - 1) / num_blocks_per_row;
    const int beg = min(blk * chunk4, n4) << 2;
    const int end = min(min(blk * chunk4 + chunk4, n4) << 2, N);
    const bool vec_ok = (N & 3) == 0;

    float tk_v = -__int_as_float(0x7f800000);
    int32_t tk_i = 0x7fffffff;
    float cur_min = -__int_as_float(0x7f800000);
    int fill_cnt = 0;

    pdl_wait_primary();

    const float* row = logits + (size_t)b * N;
    for (int base = beg; base < end; base += 1024) {
        const int i0 = base + (tid << 2);
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (vec_ok && i0 < end) {
            v = __ldg(reinterpret_cast<const float4*>(row + i0));
        } else {
            if (i0 < end) v.x = row[i0];
            if (i0 + 1 < end) v.y = row[i0 + 1];
            if (i0 + 2 < end) v.z = row[i0 + 2];
            if (i0 + 3 < end) v.w = row[i0 + 3];
        }
        // Warp-uniform list state (tk_v / tk_i live on lane 0 when eff_k == 1).
        const float best1 = __shfl_sync(0xffffffffu, tk_v, 0);
        const int32_t best1_i = __shfl_sync(0xffffffffu, tk_i, 0);
        unsigned cm = topk_cand_bit_v25_sm120(v.x, i0 < end, fill_cnt, eff_k, cur_min, best1, i0, best1_i);
        cm |= topk_cand_bit_v25_sm120(v.y, i0 + 1 < end, fill_cnt, eff_k, cur_min, best1, i0 + 1, best1_i) << 1;
        cm |= topk_cand_bit_v25_sm120(v.z, i0 + 2 < end, fill_cnt, eff_k, cur_min, best1, i0 + 2, best1_i) << 2;
        cm |= topk_cand_bit_v25_sm120(v.w, i0 + 3 < end, fill_cnt, eff_k, cur_min, best1, i0 + 3, best1_i) << 3;
        topk_warp_offer4_v25_sm120(v, i0, cm, eff_k, lane, tk_v, tk_i, cur_min, fill_cnt);
    }

    float* out_v = partial_vals + ((size_t)b * num_blocks_per_row + blk) * top_k;
    int32_t* out_i = partial_ids + ((size_t)b * num_blocks_per_row + blk) * top_k;
    block_merge_warps_topk_sm120(tk_v, tk_i, eff_k, top_k, tid, warp_id, lane, 8, 0, false,
                                 s_sorted_v, s_sorted_i, out_v, out_i);
    pdl_launch_dependents();
}

// ============================================================================
// V25-9: C-slot fused partial Top-32 reduce + T softmax / min_p / top_p filter + lossless
//        stochastic speculative verify (one block per slot).
// ============================================================================
// Block c runs `lmhead_topk_stoch_reduce_verify_v13_sm120` over slot c's K = k_drafts_per_slot + 1
// rows (partial_vals + c * K * num_partials * partial_top_k) with slot c's own sampling params
// (d_sample_f32 + c * 3 = [inv_temp, top_p, min_p]), Philox key / step / top_k_eff
// (d_rng_u32 + c * 4) and drafts (draft_tokens + c * draft_stride_k, draft_ids / draft_probs +
// c * draft_stride_k * 32, draft_lens + c * draft_stride_k). Accept: u * q(d) < p(d) with
// u = Philox(seed, step, j); reject: sample (p - q)_+ with Philox substream j + 16; full accept:
// bonus from p_K with substream 31; inv_temp <= 0: greedy argmax chain.
// Writes out_accepted_ids[c * accept_stride_k + 0..adv-1] and out_num_accepted[c] = adv (1..=K).
// Grid: (C, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 2) void lmhead_stoch_verify_multi_slot_v25_sm120(
    const float* __restrict__ partial_vals,   // [C * K, num_partials, partial_top_k]
    const int32_t* __restrict__ partial_ids,  // [C * K, num_partials, partial_top_k]
    int num_partials,                         // <= 1024
    int partial_top_k,
    const float* __restrict__ d_sample_f32,   // [C, 3]
    const uint32_t* __restrict__ d_rng_u32,   // [C, 4]
    const int32_t* __restrict__ draft_tokens, // [C, draft_stride_k]
    const int32_t* __restrict__ draft_ids,    // [C, draft_stride_k, 32] (nullable -> point mass)
    const float* __restrict__ draft_probs,    // [C, draft_stride_k, 32] (nullable)
    const int32_t* __restrict__ draft_lens,   // [C, draft_stride_k]     (nullable)
    int32_t* __restrict__ out_accepted_ids,   // [C, accept_stride_k]
    int32_t* __restrict__ out_num_accepted,   // [C]
    int C,
    int K,
    int k_drafts_per_slot,
    int draft_stride_k,
    int accept_stride_k
) {
    const int c = blockIdx.x;
    const int k_drafts = k_drafts_per_slot;
    if (c >= C || c >= V25_MAX_SLOTS || K < 1 || K > V25_MAX_K || K != k_drafts + 1 ||
        num_partials <= 0 || num_partials > 1024 || partial_top_k <= 0 ||
        draft_stride_k < k_drafts || accept_stride_k < K) {
        return;
    }

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const float neg_inf = -__int_as_float(0x7f800000);

    __shared__ int32_t s_t_ids[V25_MAX_K][32];
    __shared__ float s_t_probs[V25_MAX_K][32];
    __shared__ int s_t_lens[V25_MAX_K];
    __shared__ float s_top_v[32];
    __shared__ int32_t s_top_i[32];
    __shared__ float s_wv[8];
    __shared__ int32_t s_wi[8];
    __shared__ int s_wt[8];
    __shared__ int s_win;
    __shared__ int s_valid_k;

    pdl_wait_primary();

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

    for (int b = 0; b < K; ++b) {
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
                for (int j = 0; j < k_drafts; ++j) {
                    const int32_t tgt = s_t_ids[j][0];
                    acc_out[accepted++] = tgt;
                    if (d_tokens[j] != tgt) {
                        diverged = true;
                        break;
                    }
                }
                if (!diverged) {
                    acc_out[accepted++] = s_t_ids[k_drafts][0];
                }
                out_num_accepted[c] = accepted;
            }
        } else {
            bool rejected = false;
            for (int j = 0; j < k_drafts; ++j) {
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
                const int t_len = min(max(s_t_lens[k_drafts], 1), 32);
                const int32_t t_id = (lane < t_len) ? s_t_ids[k_drafts][lane] : -1;
                const float t_p = (lane < t_len) ? s_t_probs[k_drafts][lane] : 0.0f;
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
                    acc_out[k_drafts] = bonus;
                    out_num_accepted[c] = k_drafts + 1;
                }
            }
        }
    }
    pdl_launch_dependents();
}
