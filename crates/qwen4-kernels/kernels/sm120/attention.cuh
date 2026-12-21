#pragma once

extern "C" __global__ void full_attn_prep_mrope_kv_d256(
    const float* __restrict__ q_and_gate,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const int32_t* __restrict__ pos_t,
    const int32_t* __restrict__ pos_h,
    const int32_t* __restrict__ pos_w,
    float* __restrict__ q_rot_out,
    float* __restrict__ gate_out,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    int start_pos,
    int B
) {
    const int qh = blockIdx.x;
    const int t = blockIdx.y;
    if (t >= B) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int kvh = qh >> 3;
    const int pos = start_pos + t;

    __shared__ float s_q[256];
    __shared__ float s_k[256];
    __shared__ float s_red[8];

    const float qr = q_and_gate[(size_t)t * 8192 + qh * 512 + tid];
    gate_out[(size_t)t * 4096 + qh * 256 + tid] = q_and_gate[(size_t)t * 8192 + qh * 512 + 256 + tid];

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
        const int32_t p = (rem3 == 1)
            ? pos_h[t]
            : ((rem3 == 2 && tid < 30) ? pos_w[t] : pos_t[t]);
        mrope_sincos_d64(p, tid, rot_c, rot_s);
        const float q0 = s_q[tid];
        const float q1 = s_q[tid + 32];
        s_q[tid]      = q0 * rot_c - q1 * rot_s;
        s_q[tid + 32] = q0 * rot_s + q1 * rot_c;
    }
    __syncthreads();
    q_rot_out[(size_t)t * 4096 + qh * 256 + tid] = s_q[tid];

    if ((qh & 7) == 0) {
        const float kr = k_in[(size_t)t * 512 + kvh * 256 + tid];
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
        k_cache[(size_t)pos * 512 + kvh * 256 + tid] = __float2bfloat16(s_k[tid]);
        v_cache[(size_t)pos * 512 + kvh * 256 + tid] = __float2bfloat16(v_in[(size_t)t * 512 + kvh * 256 + tid]);
    }
}

extern "C" __global__ void full_attn_flash_d256(
    const float* __restrict__ q_rot,
    const float* __restrict__ gate_in,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    float* __restrict__ out,
    int start_pos,
    int B
) {
    const int qh = blockIdx.x;
    const int t = blockIdx.y;
    if (t >= B) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int kvh = qh >> 3;
    const int pos = start_pos + t;

    __shared__ float s_wm[8];
    __shared__ float s_wl[8];
    __shared__ float s_wo[8][264];

    const int d_base = lane << 3;
    const float* q_head = q_rot + (size_t)t * 4096 + qh * 256 + d_base;
    const float4 q0 = *reinterpret_cast<const float4*>(q_head);
    const float4 q1 = *reinterpret_cast<const float4*>(q_head + 4);

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;

    for (int kp = warp_id; kp <= pos; kp += 8) {
        const uint4 kraw = *reinterpret_cast<const uint4*>(k_cache + (size_t)kp * 512 + kvh * 256 + d_base);
        const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&kraw);
        const float2 k0 = __bfloat1622float2(kb[0]);
        const float2 k1 = __bfloat1622float2(kb[1]);
        const float2 k2 = __bfloat1622float2(kb[2]);
        const float2 k3 = __bfloat1622float2(kb[3]);

        float dot = fmaf(q0.x, k0.x, fmaf(q0.y, k0.y, fmaf(q0.z, k1.x, q0.w * k1.y)));
        dot = fmaf(q1.x, k2.x, fmaf(q1.y, k2.y, fmaf(q1.z, k3.x, fmaf(q1.w, k3.y, dot))));
        const float score = __shfl_sync(0xffffffffu, warp_reduce_sum(dot), 0);

        const float new_max = fmaxf(m_max, score);
        const float exp_old = __expf(m_max - new_max);
        const float exp_cur = __expf(score - new_max);

        const uint4 vraw = *reinterpret_cast<const uint4*>(v_cache + (size_t)kp * 512 + kvh * 256 + d_base);
        const __nv_bfloat162* vb = reinterpret_cast<const __nv_bfloat162*>(&vraw);
        const float2 v0 = __bfloat1622float2(vb[0]);
        const float2 v1 = __bfloat1622float2(vb[1]);
        const float2 v2 = __bfloat1622float2(vb[2]);
        const float2 v3 = __bfloat1622float2(vb[3]);

        o0 = fmaf(exp_cur, v0.x, o0 * exp_old);
        o1 = fmaf(exp_cur, v0.y, o1 * exp_old);
        o2 = fmaf(exp_cur, v1.x, o2 * exp_old);
        o3 = fmaf(exp_cur, v1.y, o3 * exp_old);
        o4 = fmaf(exp_cur, v2.x, o4 * exp_old);
        o5 = fmaf(exp_cur, v2.y, o5 * exp_old);
        o6 = fmaf(exp_cur, v3.x, o6 * exp_old);
        o7 = fmaf(exp_cur, v3.y, o7 * exp_old);

        l_sum = l_sum * exp_old + exp_cur;
        m_max = new_max;
    }

    if (lane == 0) {
        s_wm[warp_id] = m_max;
        s_wl[warp_id] = l_sum;
    }
    const int wo_base = d_base + (d_base >> 5);
    s_wo[warp_id][wo_base]     = o0;
    s_wo[warp_id][wo_base + 1] = o1;
    s_wo[warp_id][wo_base + 2] = o2;
    s_wo[warp_id][wo_base + 3] = o3;
    s_wo[warp_id][wo_base + 4] = o4;
    s_wo[warp_id][wo_base + 5] = o5;
    s_wo[warp_id][wo_base + 6] = o6;
    s_wo[warp_id][wo_base + 7] = o7;
    __syncthreads();

    float g_max = -1e30f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) g_max = fmaxf(g_max, s_wm[w]);
    float g_l = 0.0f;
    float g_o = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        const float scale_w = (s_wl[w] > 0.0f) ? __expf(s_wm[w] - g_max) : 0.0f;
        g_l = fmaf(s_wl[w], scale_w, g_l);
        g_o = fmaf(s_wo[w][tid + (tid >> 5)], scale_w, g_o);
    }
    const size_t out_idx = (size_t)t * 4096 + qh * 256 + tid;
    out[out_idx] = (g_o / fmaxf(g_l, 1e-6f)) * sigmoid_f(gate_in[out_idx]);
}

extern "C" __global__ void full_attn_prep_mrope_kv_fp8_d256(
    const float* __restrict__ q_and_gate,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const int32_t* __restrict__ pos_t,
    const int32_t* __restrict__ pos_h,
    const int32_t* __restrict__ pos_w,
    float* __restrict__ q_rot_out,
    float* __restrict__ gate_out,
    uint8_t* __restrict__ k_cache_fp8,
    float* __restrict__ k_scales,
    uint8_t* __restrict__ v_cache_fp8,
    float* __restrict__ v_scales,
    int start_pos,
    int B
) {
    full_attn_prep_mrope_kv_fp8_d256_impl(
        q_and_gate, k_in, v_in, q_norm_w, k_norm_w, pos_t, pos_h, pos_w,
        q_rot_out, gate_out, k_cache_fp8, k_scales, v_cache_fp8, v_scales,
        start_pos, B
    );
}

extern "C" __global__ void full_attn_prep_mrope_kv_fp8_d256_devpos(
    const float* __restrict__ q_and_gate,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const int32_t* __restrict__ pos_t,
    const int32_t* __restrict__ pos_h,
    const int32_t* __restrict__ pos_w,
    float* __restrict__ q_rot_out,
    float* __restrict__ gate_out,
    uint8_t* __restrict__ k_cache_fp8,
    float* __restrict__ k_scales,
    uint8_t* __restrict__ v_cache_fp8,
    float* __restrict__ v_scales,
    const int32_t* __restrict__ d_seq_pos,
    int B
) {
    pdl_wait_primary();
    const int start_pos = d_seq_pos[0];
    full_attn_prep_mrope_kv_fp8_d256_impl<false>(
        q_and_gate, k_in, v_in, q_norm_w, k_norm_w, pos_t, pos_h, pos_w,
        q_rot_out, gate_out, k_cache_fp8, k_scales, v_cache_fp8, v_scales,
        start_pos, B
    );
}

extern "C" __global__ void fused_full_attn_decode_fp8_d256(
    const float* __restrict__ q_rot,
    const float* __restrict__ gate_in,
    const uint8_t* __restrict__ k_cache_fp8,
    const float* __restrict__ k_scales,
    const uint8_t* __restrict__ v_cache_fp8,
    const float* __restrict__ v_scales,
    float* __restrict__ out,
    float* __restrict__ partial_out,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    int start_pos,
    int B
) {
    fused_full_attn_decode_fp8_d256_impl(
        q_rot, gate_in, k_cache_fp8, k_scales, v_cache_fp8, v_scales,
        out, partial_out, partial_m, partial_l, start_pos, B
    );
}

extern "C" __global__ void full_attn_splitkv_reduce_d256(
    const float* __restrict__ partial_out,
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    const float* __restrict__ gate_in,
    float* __restrict__ out,
    int num_splits,
    int B
) {
    const int qh = blockIdx.x;
    const int t = blockIdx.y;
    if (t >= B) return;

    const int tid = threadIdx.x;
    const size_t head_base = ((size_t)t * 16 + qh) * num_splits;

    pdl_wait_primary();

    float g_max = -3.402823466e+38f;
    for (int s = 0; s < num_splits; ++s) {
        if (partial_l[head_base + s] > 0.0f) {
            g_max = fmaxf(g_max, partial_m[head_base + s]);
        }
    }

    float g_l = 0.0f;
    float g_o = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        const float ls = partial_l[head_base + s];
        if (ls > 0.0f) {
            const float scale_s = __expf(partial_m[head_base + s] - g_max);
            g_l = fmaf(ls, scale_s, g_l);
            g_o = fmaf(partial_out[(head_base + s) * 256 + tid], scale_s, g_o);
        }
    }

    const size_t out_idx = (size_t)t * 4096 + qh * 256 + tid;
    out[out_idx] = (g_o / fmaxf(g_l, 1e-6f)) * sigmoid_f(gate_in[out_idx]);
    pdl_launch_dependents();
}

extern "C" __global__ __launch_bounds__(256, 4) void fused_full_attn_decode_fp8_d256_batched_devpos(
    const float* __restrict__ q_rot,
    const float* __restrict__ gate_in,
    const uint8_t* __restrict__ k_cache_fp8,
    const float* __restrict__ k_scales,
    const uint8_t* __restrict__ v_cache_fp8,
    const float* __restrict__ v_scales,
    float* __restrict__ out,
    __half* __restrict__ out_fp16,
    float* __restrict__ partial_out,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    const int32_t* __restrict__ d_seq_pos,
    int B
) {
    const int qh = blockIdx.x;
    const int split_id = blockIdx.y;
    const int num_splits = gridDim.y;
    const int tok = blockIdx.z;
    if (qh >= 16 || tok >= B) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int kvh = qh >> 3;

    __shared__ float s_wm[8];
    __shared__ float s_wl[8];
    __shared__ float s_wo[8][264];

    pdl_wait_primary();

    const int tok_kv_len = (*d_seq_pos) + 1 + tok;
    const int kp_start = (int)(((int64_t)tok_kv_len * split_id) / num_splits);
    const int kp_end   = (int)(((int64_t)tok_kv_len * (split_id + 1)) / num_splits);

    const int d_base = lane << 3;
    const float* q_head = q_rot + (size_t)tok * 4096 + qh * 256 + d_base;
    const float4 q0 = *reinterpret_cast<const float4*>(q_head);
    const float4 q1 = *reinterpret_cast<const float4*>(q_head + 4);

    float m_max = -3.402823466e+38f;
    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;

    for (int kp = kp_start + warp_id; kp < kp_end; kp += 8) {
        const size_t kv_base = (size_t)kp * 512 + kvh * 256 + d_base;
        const uint2 kraw = *reinterpret_cast<const uint2*>(k_cache_fp8 + kv_base);
        const uint16_t* kp2 = reinterpret_cast<const uint16_t*>(&kraw);
        const float2 k0 = fp8x2_to_f2(kp2[0]);
        const float2 k1 = fp8x2_to_f2(kp2[1]);
        const float2 k2 = fp8x2_to_f2(kp2[2]);
        const float2 k3 = fp8x2_to_f2(kp2[3]);

        float dot = fmaf(q0.x, k0.x, fmaf(q0.y, k0.y, fmaf(q0.z, k1.x, q0.w * k1.y)));
        dot = fmaf(q1.x, k2.x, fmaf(q1.y, k2.y, fmaf(q1.z, k3.x, fmaf(q1.w, k3.y, dot))));
        const float k_sc = k_scales[(size_t)kp * 2 + kvh];
        const float score = __shfl_sync(0xffffffffu, warp_reduce_sum(dot), 0) * k_sc;

        const float new_max = (l_sum > 0.0f) ? fmaxf(m_max, score) : score;
        const float exp_old = (l_sum > 0.0f) ? __expf(m_max - new_max) : 0.0f;
        const float exp_cur = __expf(score - new_max);
        const float ev = exp_cur * v_scales[(size_t)kp * 2 + kvh];

        const uint2 vraw = *reinterpret_cast<const uint2*>(v_cache_fp8 + kv_base);
        const uint16_t* vp2 = reinterpret_cast<const uint16_t*>(&vraw);
        const float2 v0 = fp8x2_to_f2(vp2[0]);
        const float2 v1 = fp8x2_to_f2(vp2[1]);
        const float2 v2 = fp8x2_to_f2(vp2[2]);
        const float2 v3 = fp8x2_to_f2(vp2[3]);

        o0 = fmaf(ev, v0.x, o0 * exp_old);
        o1 = fmaf(ev, v0.y, o1 * exp_old);
        o2 = fmaf(ev, v1.x, o2 * exp_old);
        o3 = fmaf(ev, v1.y, o3 * exp_old);
        o4 = fmaf(ev, v2.x, o4 * exp_old);
        o5 = fmaf(ev, v2.y, o5 * exp_old);
        o6 = fmaf(ev, v3.x, o6 * exp_old);
        o7 = fmaf(ev, v3.y, o7 * exp_old);

        l_sum = l_sum * exp_old + exp_cur;
        m_max = new_max;
    }

    if (lane == 0) {
        s_wm[warp_id] = m_max;
        s_wl[warp_id] = l_sum;
    }
    const int wo_base = s_wo_idx_sm120(d_base);
    s_wo[warp_id][wo_base]     = o0;
    s_wo[warp_id][wo_base + 1] = o1;
    s_wo[warp_id][wo_base + 2] = o2;
    s_wo[warp_id][wo_base + 3] = o3;
    s_wo[warp_id][wo_base + 4] = o4;
    s_wo[warp_id][wo_base + 5] = o5;
    s_wo[warp_id][wo_base + 6] = o6;
    s_wo[warp_id][wo_base + 7] = o7;
    __syncthreads();

    float g_max = -3.402823466e+38f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (s_wl[w] > 0.0f) g_max = fmaxf(g_max, s_wm[w]);
    }
    float g_l = 0.0f;
    float g_o = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        const float scale_w = (s_wl[w] > 0.0f) ? __expf(s_wm[w] - g_max) : 0.0f;
        g_l = fmaf(s_wl[w], scale_w, g_l);
        g_o = fmaf(s_wo[w][s_wo_idx_sm120(tid)], scale_w, g_o);
    }

    if (num_splits == 1) {
        const size_t out_idx = (size_t)tok * 4096 + qh * 256 + tid;
        const float val = (g_o / fmaxf(g_l, 1e-6f)) * sigmoid_f(gate_in[out_idx]);
        out[out_idx] = val;
        if (out_fp16 != nullptr) {
            out_fp16[out_idx] = __float2half_rn(val);
        }
    } else {
        const size_t head_slot = ((size_t)tok * 16 + qh) * num_splits + split_id;
        partial_out[head_slot * 256 + tid] = g_o;
        if (tid == 0) {
            partial_m[head_slot] = g_max;
            partial_l[head_slot] = g_l;
        }
    }
    pdl_launch_dependents();
}

extern "C" __global__ __launch_bounds__(256, 4) void full_attn_splitkv_reduce_fp16_d256(
    const float* __restrict__ partial_out,
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    const float* __restrict__ gate_in,
    float* __restrict__ out,
    __half* __restrict__ out_fp16,
    int num_splits,
    int B
) {
    const int qh = blockIdx.x;
    const int t = blockIdx.y;
    if (qh >= 16 || t >= B) return;

    const int tid = threadIdx.x;
    const size_t head_base = ((size_t)t * 16 + qh) * num_splits;

    pdl_wait_primary();

    float g_max = -3.402823466e+38f;
    for (int s = 0; s < num_splits; ++s) {
        if (partial_l[head_base + s] > 0.0f) {
            g_max = fmaxf(g_max, partial_m[head_base + s]);
        }
    }

    float g_l = 0.0f;
    float g_o = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        const float ls = partial_l[head_base + s];
        if (ls > 0.0f) {
            const float scale_s = __expf(partial_m[head_base + s] - g_max);
            g_l = fmaf(ls, scale_s, g_l);
            g_o = fmaf(partial_out[(head_base + s) * 256 + tid], scale_s, g_o);
        }
    }

    const size_t out_idx = (size_t)t * 4096 + qh * 256 + tid;
    const float val = (g_o / fmaxf(g_l, 1e-6f)) * sigmoid_f(gate_in[out_idx]);
    if (out != nullptr) {
        out[out_idx] = val;
    }
    if (out_fp16 != nullptr) {
        out_fp16[out_idx] = __float2half_rn(val);
    }
    pdl_launch_dependents();
}

extern "C" __global__ __launch_bounds__(128, 8) void fused_qkv_proj_3way_b1_sm120(
    const uint8_t* __restrict__ W_q_u8,
    const uint8_t* __restrict__ W_q_scale,
    float q_tensor_scale,
    const uint8_t* __restrict__ W_k_u8,
    const uint8_t* __restrict__ W_k_scale,
    float k_tensor_scale,
    const uint8_t* __restrict__ W_v_u8,
    const uint8_t* __restrict__ W_v_scale,
    float v_tensor_scale,
    const __half* __restrict__ X_fp16,
    float* __restrict__ Y_q,
    float* __restrict__ Y_k,
    float* __restrict__ Y_v,
    int N_q,
    int N_k,
    int N_v,
    int K,
    int B
) {
    const int blk = blockIdx.x;
    const int q_blocks = (N_q + 3) >> 2;
    const int k_blocks = (N_k + 3) >> 2;
    const int v_blocks = (N_v + 3) >> 2;
    const int k_end = q_blocks + k_blocks;
    if (blk >= k_end + v_blocks || B <= 0) return;

    __shared__ __align__(16) uint4 s_x[1][256];
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const uint8_t* W_u8;
    const uint8_t* W_sc;
    float ts;
    float* Y_out;
    int N_out;
    int row;
    if (blk < q_blocks) {
        W_u8 = W_q_u8; W_sc = W_q_scale; ts = q_tensor_scale; Y_out = Y_q; N_out = N_q;
        row = blk * 4 + warp_id;
    } else if (blk < k_end) {
        W_u8 = W_k_u8; W_sc = W_k_scale; ts = k_tensor_scale; Y_out = Y_k; N_out = N_k;
        row = (blk - q_blocks) * 4 + warp_id;
    } else {
        W_u8 = W_v_u8; W_sc = W_v_scale; ts = v_tensor_scale; Y_out = Y_v; N_out = N_v;
        row = (blk - k_end) * 4 + warp_id;
    }

    const Nvfp4K0PrefetchSm120 pre = prefetch_nvfp4_k0_sm120(W_u8, W_sc, N_out, K, row, lane);
    pdl_wait_primary();
    pdl_launch_dependents();
    gemv_nvfp4_fp16x_constb_impl_smem_prefetched<1, 1>(W_u8, W_sc, ts, X_fp16, Y_out, N_out, K, row, tid, lane, s_x, pre);;
}

extern "C" __global__ __launch_bounds__(128, 8) void fused_qkv_proj_3way_b2_sm120(
    const uint8_t* __restrict__ W_q_u8,
    const uint8_t* __restrict__ W_q_scale,
    float q_tensor_scale,
    const uint8_t* __restrict__ W_k_u8,
    const uint8_t* __restrict__ W_k_scale,
    float k_tensor_scale,
    const uint8_t* __restrict__ W_v_u8,
    const uint8_t* __restrict__ W_v_scale,
    float v_tensor_scale,
    const __half* __restrict__ X_fp16,
    float* __restrict__ Y_q,
    float* __restrict__ Y_k,
    float* __restrict__ Y_v,
    int N_q,
    int N_k,
    int N_v,
    int K,
    int B
) {
    const int blk = blockIdx.x;
    const int q_blocks = (N_q + 3) >> 2;
    const int k_blocks = (N_k + 3) >> 2;
    const int v_blocks = (N_v + 3) >> 2;
    const int k_end = q_blocks + k_blocks;
    if (blk >= k_end + v_blocks || B < 2) return;

    __shared__ __align__(16) uint4 s_x[2][256];
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const uint8_t* W_u8;
    const uint8_t* W_sc;
    float ts;
    float* Y_out;
    int N_out;
    int row;
    if (blk < q_blocks) {
        W_u8 = W_q_u8; W_sc = W_q_scale; ts = q_tensor_scale; Y_out = Y_q; N_out = N_q;
        row = blk * 4 + warp_id;
    } else if (blk < k_end) {
        W_u8 = W_k_u8; W_sc = W_k_scale; ts = k_tensor_scale; Y_out = Y_k; N_out = N_k;
        row = (blk - q_blocks) * 4 + warp_id;
    } else {
        W_u8 = W_v_u8; W_sc = W_v_scale; ts = v_tensor_scale; Y_out = Y_v; N_out = N_v;
        row = (blk - k_end) * 4 + warp_id;
    }

    const Nvfp4K0PrefetchSm120 pre = prefetch_nvfp4_k0_sm120(W_u8, W_sc, N_out, K, row, lane);
    pdl_wait_primary();
    pdl_launch_dependents();
    gemv_nvfp4_fp16x_constb_impl_smem_prefetched<2, 2>(W_u8, W_sc, ts, X_fp16, Y_out, N_out, K, row, tid, lane, s_x, pre);;
}

extern "C" __global__ __launch_bounds__(128, 6) void fused_qkv_proj_3way_b4_sm120(
    const uint8_t* __restrict__ W_q_u8,
    const uint8_t* __restrict__ W_q_scale,
    float q_tensor_scale,
    const uint8_t* __restrict__ W_k_u8,
    const uint8_t* __restrict__ W_k_scale,
    float k_tensor_scale,
    const uint8_t* __restrict__ W_v_u8,
    const uint8_t* __restrict__ W_v_scale,
    float v_tensor_scale,
    const __half* __restrict__ X_fp16,
    float* __restrict__ Y_q,
    float* __restrict__ Y_k,
    float* __restrict__ Y_v,
    int N_q,
    int N_k,
    int N_v,
    int K,
    int B
) {
    const int blk = blockIdx.x;
    const int q_blocks = (N_q + 3) >> 2;
    const int k_blocks = (N_k + 3) >> 2;
    const int v_blocks = (N_v + 3) >> 2;
    const int k_end = q_blocks + k_blocks;
    if (blk >= k_end + v_blocks || B < 3 || B > 4) return;

    __shared__ __align__(16) uint4 s_x[4][256];
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const uint8_t* W_u8;
    const uint8_t* W_sc;
    float ts;
    float* Y_out;
    int N_out;
    int row;
    if (blk < q_blocks) {
        W_u8 = W_q_u8; W_sc = W_q_scale; ts = q_tensor_scale; Y_out = Y_q; N_out = N_q;
        row = blk * 4 + warp_id;
    } else if (blk < k_end) {
        W_u8 = W_k_u8; W_sc = W_k_scale; ts = k_tensor_scale; Y_out = Y_k; N_out = N_k;
        row = (blk - q_blocks) * 4 + warp_id;
    } else {
        W_u8 = W_v_u8; W_sc = W_v_scale; ts = v_tensor_scale; Y_out = Y_v; N_out = N_v;
        row = (blk - k_end) * 4 + warp_id;
    }

    const Nvfp4K0PrefetchSm120 pre = prefetch_nvfp4_k0_sm120(W_u8, W_sc, N_out, K, row, lane);
    pdl_wait_primary();
    pdl_launch_dependents();

    if (B == 3) {
        gemv_nvfp4_fp16x_constb_impl_smem_prefetched<3, 4>(W_u8, W_sc, ts, X_fp16, Y_out, N_out, K, row, tid, lane, s_x, pre);
    } else {
        gemv_nvfp4_fp16x_constb_impl_smem_prefetched<4, 4>(W_u8, W_sc, ts, X_fp16, Y_out, N_out, K, row, tid, lane, s_x, pre);
    }
;
}

extern "C" __global__ __launch_bounds__(256, 4) void full_attn_paged_fp8_decode_multi_slot_v13_sm120(
    const float* __restrict__ q_rot,
    const float* __restrict__ gate_in,
    const uint8_t* __restrict__ k_pages,
    const float* __restrict__ k_scales,
    const uint8_t* __restrict__ v_pages,
    const float* __restrict__ v_scales,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ seq_lens,
    float* __restrict__ out,
    int max_pages_per_seq,
    int page_shift,
    float scale,
    int C
) {
    const int qh = blockIdx.x;
    const int c = blockIdx.y;
    if (qh >= 16 || c >= C || c >= 64) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int kvh = qh >> 3;
    const int page_mask = (1 << page_shift) - 1;

    __shared__ float s_wm[8];
    __shared__ float s_wl[8];
    __shared__ float s_wo[8][264];

    pdl_wait_primary();

    const int len = seq_lens[c];
    const int d_base = lane << 3;
    const float* q_head = q_rot + ((size_t)c * 16 + qh) * 256 + d_base;
    const float4 q0 = *reinterpret_cast<const float4*>(q_head);
    const float4 q1 = *reinterpret_cast<const float4*>(q_head + 4);
    pdl_launch_dependents();

    float m_max = -3.402823466e+38f;
    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;

    for (int kp = warp_id; kp < len; kp += 8) {
        const size_t tok =
            ((size_t)page_table[(size_t)c * max_pages_per_seq + (kp >> page_shift)] << page_shift) +
            (size_t)(kp & page_mask);
        const size_t kv_base = (tok * 2 + kvh) * 256 + d_base;
        const uint2 kraw = *reinterpret_cast<const uint2*>(k_pages + kv_base);
        const uint16_t* kp2 = reinterpret_cast<const uint16_t*>(&kraw);
        const float2 k0 = fp8x2_to_f2(kp2[0]);
        const float2 k1 = fp8x2_to_f2(kp2[1]);
        const float2 k2 = fp8x2_to_f2(kp2[2]);
        const float2 k3 = fp8x2_to_f2(kp2[3]);

        float dot = fmaf(q0.x, k0.x, fmaf(q0.y, k0.y, fmaf(q0.z, k1.x, q0.w * k1.y)));
        dot = fmaf(q1.x, k2.x, fmaf(q1.y, k2.y, fmaf(q1.z, k3.x, fmaf(q1.w, k3.y, dot))));
        const float score =
            __shfl_sync(0xffffffffu, warp_reduce_sum(dot), 0) * (k_scales[tok * 2 + kvh] * scale);

        const float new_max = (l_sum > 0.0f) ? fmaxf(m_max, score) : score;
        const float exp_old = (l_sum > 0.0f) ? __expf(m_max - new_max) : 0.0f;
        const float exp_cur = __expf(score - new_max);
        const float ev = exp_cur * v_scales[tok * 2 + kvh];

        const uint2 vraw = *reinterpret_cast<const uint2*>(v_pages + kv_base);
        const uint16_t* vp2 = reinterpret_cast<const uint16_t*>(&vraw);
        const float2 v0 = fp8x2_to_f2(vp2[0]);
        const float2 v1 = fp8x2_to_f2(vp2[1]);
        const float2 v2 = fp8x2_to_f2(vp2[2]);
        const float2 v3 = fp8x2_to_f2(vp2[3]);

        o0 = fmaf(ev, v0.x, o0 * exp_old);
        o1 = fmaf(ev, v0.y, o1 * exp_old);
        o2 = fmaf(ev, v1.x, o2 * exp_old);
        o3 = fmaf(ev, v1.y, o3 * exp_old);
        o4 = fmaf(ev, v2.x, o4 * exp_old);
        o5 = fmaf(ev, v2.y, o5 * exp_old);
        o6 = fmaf(ev, v3.x, o6 * exp_old);
        o7 = fmaf(ev, v3.y, o7 * exp_old);

        l_sum = l_sum * exp_old + exp_cur;
        m_max = new_max;
    }

    if (lane == 0) {
        s_wm[warp_id] = m_max;
        s_wl[warp_id] = l_sum;
    }
    const int wo_base = s_wo_idx_sm120(d_base);
    s_wo[warp_id][wo_base] = o0;
    s_wo[warp_id][wo_base + 1] = o1;
    s_wo[warp_id][wo_base + 2] = o2;
    s_wo[warp_id][wo_base + 3] = o3;
    s_wo[warp_id][wo_base + 4] = o4;
    s_wo[warp_id][wo_base + 5] = o5;
    s_wo[warp_id][wo_base + 6] = o6;
    s_wo[warp_id][wo_base + 7] = o7;
    __syncthreads();

    float g_max = -3.402823466e+38f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (s_wl[w] > 0.0f) g_max = fmaxf(g_max, s_wm[w]);
    }
    float g_l = 0.0f;
    float g_o = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        const float scale_w = (s_wl[w] > 0.0f) ? __expf(s_wm[w] - g_max) : 0.0f;
        g_l = fmaf(s_wl[w], scale_w, g_l);
        g_o = fmaf(s_wo[w][s_wo_idx_sm120(tid)], scale_w, g_o);
    }
    const size_t out_idx = ((size_t)c * 16 + qh) * 256 + tid;
    out[out_idx] = (g_o / fmaxf(g_l, 1e-6f)) * sigmoid_f(gate_in[out_idx]);
}

extern "C" __global__ __launch_bounds__(256, 4) void full_attn_prep_mrope_kv_paged_multi_slot_v13_sm120(
    const float* __restrict__ q_and_gate,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const int32_t* __restrict__ pos_t,
    const int32_t* __restrict__ pos_h,
    const int32_t* __restrict__ pos_w,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ seq_lens,
    float* __restrict__ q_rot_out,
    float* __restrict__ gate_out,
    uint8_t* __restrict__ k_pages,
    float* __restrict__ k_scales,
    uint8_t* __restrict__ v_pages,
    float* __restrict__ v_scales,
    int max_pages_per_seq,
    int page_shift,
    int C
) {
    const int qh = blockIdx.x;
    const int c = blockIdx.y;
    if (qh >= 16 || c >= C || c >= 64) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int kvh = qh >> 3;

    __shared__ float s_q[256];
    __shared__ float s_k[256];
    __shared__ float s_red[8];
    __shared__ float s_red_v[8];
    __shared__ float s_inv_sc[2];

    pdl_wait_primary();

    const int p = seq_lens[c] - 1;
    if (p < 0) {
        pdl_launch_dependents();
        return;
    }

    const float qr = q_and_gate[(size_t)c * 8192 + qh * 512 + tid];
    gate_out[(size_t)c * 4096 + qh * 256 + tid] = q_and_gate[(size_t)c * 8192 + qh * 512 + 256 + tid];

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
            ? ((pos_h != nullptr) ? pos_h[c] : p)
            : ((rem3 == 2 && tid < 30)
                ? ((pos_w != nullptr) ? pos_w[c] : p)
                : ((pos_t != nullptr) ? pos_t[c] : p));
        mrope_sincos_d64(rp, tid, rot_c, rot_s);
        const float q0 = s_q[tid];
        const float q1 = s_q[tid + 32];
        s_q[tid]      = q0 * rot_c - q1 * rot_s;
        s_q[tid + 32] = q0 * rot_s + q1 * rot_c;
    }
    __syncthreads();
    q_rot_out[(size_t)c * 4096 + qh * 256 + tid] = s_q[tid];

    if ((qh & 7) == 0) {
        const float kr = k_in[(size_t)c * 512 + kvh * 256 + tid];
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
        const float v_val = v_in[(size_t)c * 512 + kvh * 256 + tid];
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

extern "C" __global__ __launch_bounds__(128, 2) void full_attn_flash_fp8_tc_prefill_d256_sm120(
    const float* __restrict__ q_rot,
    const float* __restrict__ gate_in,
    const uint8_t* __restrict__ k_cache_fp8,
    const float* __restrict__ k_scales,
    const uint8_t* __restrict__ v_cache_fp8,
    const float* __restrict__ v_scales,
    float* __restrict__ out,
    int start_pos,
    int B
) {
    v9p_pdl_wait_primary();

    const int qh = blockIdx.x;
    const int q_start = blockIdx.y * 32;
    if (qh >= 16 || q_start >= B) return;

    const int kvh = qh >> 3;
    const int q_len = min(32, B - q_start);
    const int max_kv_pos = start_pos + q_start + q_len - 1;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int tid_in_grp = lane & 3;
    const int m_grp = warp_id >> 1;
    const int d_half = warp_id & 1;

    __shared__ __align__(16) __nv_bfloat16 s_q[32][264];
    __shared__ __align__(16) union {
        __nv_bfloat16 k[32][264];
        __nv_bfloat16 v_T[256][32];
    } s_kv;

    for (int idx = tid; idx < 2048; idx += 128) {
        const int ql = idx >> 6;
        const int d4 = (idx & 63) << 2;
        __nv_bfloat162 b2[2];
        if (ql < q_len) {
            const float4 qv = *reinterpret_cast<const float4*>(
                q_rot + (size_t)(q_start + ql) * 4096 + qh * 256 + d4
            );
            b2[0] = __floats2bfloat162_rn(qv.x, qv.y);
            b2[1] = __floats2bfloat162_rn(qv.z, qv.w);
        } else {
            b2[0] = __floats2bfloat162_rn(0.0f, 0.0f);
            b2[1] = __floats2bfloat162_rn(0.0f, 0.0f);
        }
        *reinterpret_cast<uint2*>(&s_q[ql][d4]) = *reinterpret_cast<const uint2*>(b2);
    }
    __syncthreads();

    const int r_lo_local = m_grp * 16 + group_id;
    const int r_hi_local = r_lo_local + 8;
    const int pos_lo = start_pos + q_start + r_lo_local;
    const int pos_hi = start_pos + q_start + r_hi_local;

    float m_lo = -3.402823466e+38f;
    float m_hi = -3.402823466e+38f;
    float l_lo = 0.0f;
    float l_hi = 0.0f;
    float o_acc[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f; o_acc[dt][2] = 0.0f; o_acc[dt][3] = 0.0f;
    }

    for (int kb = 0; kb <= max_kv_pos; kb += 32) {
        const int tile_len = min(32, max_kv_pos + 1 - kb);

        for (int idx = tid; idx < 1024; idx += 128) {
            const int kl = idx >> 5;
            const int d8 = (idx & 31) << 3;
            __nv_bfloat162 b2[4];
            if (kl < tile_len) {
                const int kp = kb + kl;
                const float k_sc = k_scales[(size_t)kp * 2 + kvh];
                const uint2 kraw = *reinterpret_cast<const uint2*>(
                    k_cache_fp8 + (size_t)kp * 512 + kvh * 256 + d8
                );
                const uint16_t* kp2 = reinterpret_cast<const uint16_t*>(&kraw);
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const float2 kf = v9p_fp8x2_to_f2(kp2[p]);
                    b2[p] = __floats2bfloat162_rn(kf.x * k_sc, kf.y * k_sc);
                }
            } else {
                #pragma unroll
                for (int p = 0; p < 4; ++p) b2[p] = __floats2bfloat162_rn(0.0f, 0.0f);
            }
            *reinterpret_cast<uint4*>(&s_kv.k[kl][d8]) = *reinterpret_cast<const uint4*>(b2);
        }
        __syncthreads();

        float s_sc[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            s_sc[nt][0] = 0.0f; s_sc[nt][1] = 0.0f; s_sc[nt][2] = 0.0f; s_sc[nt][3] = 0.0f;
        }
        #pragma unroll
        for (int k0 = 0; k0 < 256; k0 += 16) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_q[r_lo_local][k0 + tid_in_grp * 2]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_q[r_hi_local][k0 + tid_in_grp * 2]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_q[r_lo_local][k0 + 8 + tid_in_grp * 2]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_q[r_hi_local][k0 + 8 + tid_in_grp * 2]);
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int kl = nt * 8 + group_id;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_kv.k[kl][k0 + tid_in_grp * 2]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_kv.k[kl][k0 + 8 + tid_in_grp * 2]);
                v9p_mma_m16n8k16_bf16(
                    a0, a1, a2, a3, b0, b1,
                    s_sc[nt][0], s_sc[nt][1], s_sc[nt][2], s_sc[nt][3]
                );
            }
        }
        __syncthreads();

        for (int idx = tid; idx < 1024; idx += 128) {
            const int kl = idx >> 5;
            const int d8 = (idx & 31) << 3;
            if (kl < tile_len) {
                const int kp = kb + kl;
                const float v_sc = v_scales[(size_t)kp * 2 + kvh];
                const uint2 vraw = *reinterpret_cast<const uint2*>(
                    v_cache_fp8 + (size_t)kp * 512 + kvh * 256 + d8
                );
                const uint16_t* vp2 = reinterpret_cast<const uint16_t*>(&vraw);
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const float2 vf = v9p_fp8x2_to_f2(vp2[p]);
                    const int d0 = d8 + p * 2;
                    const int d1 = d0 + 1;
                    s_kv.v_T[d0][kl ^ ((d0 & 7) << 2)] = __float2bfloat16(vf.x * v_sc);
                    s_kv.v_T[d1][kl ^ ((d1 & 7) << 2)] = __float2bfloat16(vf.y * v_sc);
                }
            } else {
                #pragma unroll
                for (int d = 0; d < 8; ++d) {
                    const int dd = d8 + d;
                    s_kv.v_T[dd][kl ^ ((dd & 7) << 2)] = __float2bfloat16(0.0f);
                }
            }
        }

        float t_max_lo = -3.402823466e+38f;
        float t_max_hi = -3.402823466e+38f;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int c0 = nt * 8 + tid_in_grp * 2;
            const int c1 = c0 + 1;
            if (c0 >= tile_len || (kb + c0) > pos_lo) s_sc[nt][0] = -3.402823466e+38f;
            if (c1 >= tile_len || (kb + c1) > pos_lo) s_sc[nt][1] = -3.402823466e+38f;
            if (c0 >= tile_len || (kb + c0) > pos_hi) s_sc[nt][2] = -3.402823466e+38f;
            if (c1 >= tile_len || (kb + c1) > pos_hi) s_sc[nt][3] = -3.402823466e+38f;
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
            for (int dt = 0; dt < 16; ++dt) {
                o_acc[dt][0] *= exp_old_lo;
                o_acc[dt][1] *= exp_old_lo;
            }
            l_lo *= exp_old_lo;
        }
        if (l_hi > 0.0f && t_max_hi > -1e37f) {
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                o_acc[dt][2] *= exp_old_hi;
                o_acc[dt][3] *= exp_old_hi;
            }
            l_hi *= exp_old_hi;
        }

        float t_l_lo = 0.0f;
        float t_l_hi = 0.0f;
        uint32_t p_lo[4];
        uint32_t p_hi[4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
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

        __syncthreads();

        #pragma unroll
        for (int kp = 0; kp < 2; ++kp) {
            const int kl_base = kp * 16;
            const uint32_t a0 = p_lo[kp * 2];
            const uint32_t a1 = p_hi[kp * 2];
            const uint32_t a2 = p_lo[kp * 2 + 1];
            const uint32_t a3 = p_hi[kp * 2 + 1];
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                const int dc = d_half * 128 + dt * 8 + group_id;
                const int sw = (dc & 7) << 2;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_kv.v_T[dc][(kl_base + tid_in_grp * 2) ^ sw]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_kv.v_T[dc][(kl_base + 8 + tid_in_grp * 2) ^ sw]);
                v9p_mma_m16n8k16_bf16(
                    a0, a1, a2, a3, b0, b1,
                    o_acc[dt][0], o_acc[dt][1], o_acc[dt][2], o_acc[dt][3]
                );
            }
        }
        __syncthreads();
    }

    const float inv_l_lo = 1.0f / fmaxf(l_lo, 1e-6f);
    const float inv_l_hi = 1.0f / fmaxf(l_hi, 1e-6f);
    const int q_lo = q_start + r_lo_local;
    const int q_hi = q_start + r_hi_local;

    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        const int c0 = d_half * 128 + dt * 8 + tid_in_grp * 2;
        if (q_lo < B) {
            const size_t idx0 = (size_t)q_lo * 4096 + qh * 256 + c0;
            out[idx0]     = (o_acc[dt][0] * inv_l_lo) * v9p_sigmoid_f(gate_in[idx0]);
            out[idx0 + 1] = (o_acc[dt][1] * inv_l_lo) * v9p_sigmoid_f(gate_in[idx0 + 1]);
        }
        if (q_hi < B) {
            const size_t idx0 = (size_t)q_hi * 4096 + qh * 256 + c0;
            out[idx0]     = (o_acc[dt][2] * inv_l_hi) * v9p_sigmoid_f(gate_in[idx0]);
            out[idx0 + 1] = (o_acc[dt][3] * inv_l_hi) * v9p_sigmoid_f(gate_in[idx0 + 1]);
        }
    }

    v9p_pdl_launch_dependents();
}

extern "C" __global__ __launch_bounds__(128, 4) void fused_qkv_proj_3way_tc_b8_v17_sm120(
    const uint8_t* __restrict__ W_q_u8,
    const uint8_t* __restrict__ W_q_scale,
    float q_tensor_scale,
    const uint8_t* __restrict__ W_k_u8,
    const uint8_t* __restrict__ W_k_scale,
    float k_tensor_scale,
    const uint8_t* __restrict__ W_v_u8,
    const uint8_t* __restrict__ W_v_scale,
    float v_tensor_scale,
    const __half* __restrict__ X_fp16,
    float* __restrict__ Y_q,
    float* __restrict__ Y_k,
    float* __restrict__ Y_v,
    int N_q,
    int N_k,
    int N_v,
    int K,
    int B
) {
    const int blk = blockIdx.x;
    const int q_blocks = (N_q + 15) >> 4;
    const int k_end = q_blocks + ((N_k + 15) >> 4);
    if (blk >= k_end + ((N_v + 15) >> 4) || B < 1 || B > 8) return;

    __shared__ __align__(16) float s_red[4][32][4];
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const uint8_t* W_u8;
    const uint8_t* W_scale;
    float ts;
    float* Y;
    int n_rows;
    int row_base;
    if (blk < q_blocks) {
        W_u8 = W_q_u8; W_scale = W_q_scale; ts = q_tensor_scale; Y = Y_q; n_rows = N_q; row_base = blk * 16;
    } else if (blk < k_end) {
        W_u8 = W_k_u8; W_scale = W_k_scale; ts = k_tensor_scale; Y = Y_k; n_rows = N_k; row_base = (blk - q_blocks) * 16;
    } else {
        W_u8 = W_v_u8; W_scale = W_v_scale; ts = v_tensor_scale; Y = Y_v; n_rows = N_v; row_base = (blk - k_end) * 16;
    }

    Nvfp4TcStreamV17Sm120 st = nvfp4_tc_begin_v17_sm120(W_u8, W_scale, n_rows, K, row_base, warp_id, lane);
    pdl_wait_primary();
    float acc[4];
    nvfp4_tc_accum_v17_sm120(st, X_fp16, K, K, B, warp_id, lane, acc);
    pdl_launch_dependents();
    tc_tile_store_f32_v17_sm120(s_red, acc, Y, ts, n_rows, B, row_base, tid);
}

extern "C" __global__ __launch_bounds__(128, 4) void full_attn_decode_fp8_tc_b8_v20_sm120(
    const float* __restrict__ q_rot,
    const float* __restrict__ gate_in,
    const uint8_t* __restrict__ k_cache_fp8,
    const float* __restrict__ k_scales,
    const uint8_t* __restrict__ v_cache_fp8,
    const float* __restrict__ v_scales,
    float* __restrict__ out,
    __half* __restrict__ out_fp16,
    float* __restrict__ partial_out,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    const int32_t* __restrict__ d_seq_pos,
    int B
) {
    const int kvh = blockIdx.x;
    const int split_id = blockIdx.y;
    const int num_splits = gridDim.y;
    const int tok_pair = blockIdx.z;
    if (kvh >= 2 || B < 1 || B > 8 || tok_pair * 2 >= B) return;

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

    const int seq_pos = *d_seq_pos;
    const int max_kv_len = seq_pos + 1 + min(tok_pair * 2 + 1, B - 1);
    const int kp_start = (int)(((int64_t)max_kv_len * split_id) / num_splits);
    const int kp_end = (int)(((int64_t)max_kv_len * (split_id + 1)) / num_splits);

    #pragma unroll 1
    for (int r = 0; r < 4; ++r) {
        const int m = (warp_id << 2) + r;
        const int tok = tok_pair * 2 + (m >> 3);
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
    const int row_len = (sm_tok < B) ? (seq_pos + 1 + sm_tok) : 0;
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
    kv_tile_ld_v20_sm120(k_cache_fp8, kp_start + ld_j, kp_end, kvh, tid, kr0, kr1);
    kv_tile_ld_v20_sm120(v_cache_fp8, kp_start + ld_j, kp_end, kvh, tid, vr0, vr1);
    float sc_pref = kv_tile_scale_ld_v20_sm120(k_scales, v_scales, kp_start, kp_end, kvh, tid);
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
        kv_tile_ld_v20_sm120(k_cache_fp8, next_base + ld_j, kp_end, kvh, tid, kr0, kr1);
        kv_tile_ld_v20_sm120(v_cache_fp8, next_base + ld_j, kp_end, kvh, tid, vr0, vr1);
        sc_pref = kv_tile_scale_ld_v20_sm120(k_scales, v_scales, next_base, kp_end, kvh, tid);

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
        if (tok < B) {
            const int qh = kvh * 8 + g;
            const float l = s_lsum[row];
            if (num_splits == 1) {
                const float l_den = fmaxf(l, 1e-6f);
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    const int d = (warp_id << 6) + (nt << 3) + 2 * t;
                    const size_t out_idx = ((size_t)tok * 16 + qh) * 256 + d;
                    const float v0 = (o_acc[nt][hr * 2] / l_den) * sigmoid_f(gate_in[out_idx]);
                    const float v1 = (o_acc[nt][hr * 2 + 1] / l_den) * sigmoid_f(gate_in[out_idx + 1]);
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
    pdl_launch_dependents();
}

extern "C" __global__ __launch_bounds__(256, 4) void full_attn_prep_mrope_kv_paged_verify_v25_sm120(
    const float* __restrict__ q_and_gate,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const int32_t* __restrict__ pos_t,
    const int32_t* __restrict__ pos_h,
    const int32_t* __restrict__ pos_w,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ seq_lens,
    float* __restrict__ q_rot_out,
    float* __restrict__ gate_out,
    uint8_t* __restrict__ k_pages,
    float* __restrict__ k_scales,
    uint8_t* __restrict__ v_pages,
    float* __restrict__ v_scales,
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

extern "C" __global__ __launch_bounds__(128, 4) void full_attn_paged_fp8_verify_tc_v25_sm120(
    const float* __restrict__ q_rot,
    const float* __restrict__ gate_in,
    const uint8_t* __restrict__ k_pages,
    const float* __restrict__ k_scales,
    const uint8_t* __restrict__ v_pages,
    const float* __restrict__ v_scales,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ seq_lens,
    float* __restrict__ out,
    __half* __restrict__ out_fp16,
    float* __restrict__ partial_out,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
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

    __shared__ __align__(128) uint8_t s_kv[16][256];
    __shared__ __align__(16) uint8_t s_p[16][16];
    __shared__ __align__(16) float s_sc_swz[4][16][16];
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
        const float sc = (qmax > 1e-30f) ? (qmax * (1.0f / 448.0f)) : 1.0f;
        const float inv = (qmax > 1e-30f) ? (448.0f / qmax) : 0.0f;
        if (lane == 0) s_qsc[m] = sc;
        const int q_sw = (m & 7) << 4;
        const int col0 = (lane << 3);
        *reinterpret_cast<uint32_t*>(&s_kv[m][col0 ^ q_sw]) =
            (uint32_t)f32_to_fp8_e4m3_sm120(qa.x * inv)
            | ((uint32_t)f32_to_fp8_e4m3_sm120(qa.y * inv) << 8)
            | ((uint32_t)f32_to_fp8_e4m3_sm120(qa.z * inv) << 16)
            | ((uint32_t)f32_to_fp8_e4m3_sm120(qa.w * inv) << 24);
        *reinterpret_cast<uint32_t*>(&s_kv[m][(col0 + 4) ^ q_sw]) =
            (uint32_t)f32_to_fp8_e4m3_sm120(qb.x * inv)
            | ((uint32_t)f32_to_fp8_e4m3_sm120(qb.y * inv) << 8)
            | ((uint32_t)f32_to_fp8_e4m3_sm120(qb.z * inv) << 16)
            | ((uint32_t)f32_to_fp8_e4m3_sm120(qb.w * inv) << 24);
    }
    __syncthreads();

    const int sw_g = (g & 7) << 4;
    uint32_t qf[2][4];
    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
        const int doff = (warp_id << 6) + (ks << 5) + (t << 2);
        const int d0s = doff ^ sw_g;
        const int d1s = (doff + 16) ^ sw_g;
        qf[ks][0] = *reinterpret_cast<const uint32_t*>(&s_kv[g][d0s]);
        qf[ks][1] = *reinterpret_cast<const uint32_t*>(&s_kv[g + 8][d0s]);
        qf[ks][2] = *reinterpret_cast<const uint32_t*>(&s_kv[g][d1s]);
        qf[ks][3] = *reinterpret_cast<const uint32_t*>(&s_kv[g + 8][d1s]);
    }
    __syncthreads();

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

    const int sub = g & 3;
    const int po = t << 2;
    const int vr0 = po + sub;
    const int sw0 = (vr0 & 7) << 4;
    pdl_launch_dependents();

    #pragma unroll 1
    for (int kp_base = kp_start; kp_base < kp_end; kp_base += 16) {
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int idx = pass * 128 + tid;
            const int r = idx >> 4;
            const int col = (idx & 15) << 4;
            const int64_t phys = paged_row_v25_sm120(pt_row, kp_base + r, kp_end, page_shift);
            const bool ok = (phys >= 0);
            const size_t kv_off = ok ? (((size_t)phys * 2 + kvh) * 256 + col) : 0u;
            cp_async_cg_16b_l2_256b_zero_sm120a(&s_kv[r][col ^ ((r & 7) << 4)], k_pages + kv_off, ok);
        }
        v9p_cp_async_commit();
        if (tid < 32) {
            const float sc_val = kv_tile_scale_ld_paged_v25_sm120(
                k_scales, v_scales, pt_row, kp_base, kp_end, page_shift, kvh, tid
            );
            if (tid < 16) s_ksc[tid] = sc_val;
            else s_vsc[tid - 16] = sc_val;
        }
        v9p_cp_async_wait<0>();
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
        for (int ks = 0; ks < 2; ++ks) {
            const int doff = (warp_id << 6) + (ks << 5) + (t << 2);
            const int d0s = doff ^ sw_g;
            const int d1s = (doff + 16) ^ sw_g;
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int kr = (nt << 3) + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_kv[kr][d0s]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_kv[kr][d1s]);
                mma_m16n8k32_e4m3_f32_v34(qf[ks][0], qf[ks][1], qf[ks][2], qf[ks][3], b0, b1, sc[nt]);
            }
        }
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int col = (nt << 3) + (t << 1);
            s_sc_swz[warp_id][g][attn_sc16_swz_sm120a(g, col)]             = sc[nt][0];
            s_sc_swz[warp_id][g][attn_sc16_swz_sm120a(g, col + 1)]         = sc[nt][1];
            s_sc_swz[warp_id][g + 8][attn_sc16_swz_sm120a(g + 8, col)]     = sc[nt][2];
            s_sc_swz[warp_id][g + 8][attn_sc16_swz_sm120a(g + 8, col + 1)] = sc[nt][3];
        }
        __syncthreads();

        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int idx = pass * 128 + tid;
            const int r = idx >> 4;
            const int col = (idx & 15) << 4;
            const int64_t phys = paged_row_v25_sm120(pt_row, kp_base + r, kp_end, page_shift);
            const bool ok = (phys >= 0);
            const size_t kv_off = ok ? (((size_t)phys * 2 + kvh) * 256 + col) : 0u;
            cp_async_cg_16b_l2_256b_zero_sm120a(&s_kv[r][col ^ ((r & 7) << 4)], v_pages + kv_off, ok);
        }
        v9p_cp_async_commit();

        const int sw_c0 = attn_sc16_swz_sm120a(sm_row, j0);
        const int sw_c1 = attn_sc16_swz_sm120a(sm_row, j0 + 1);
        const float s0 = (((s_sc_swz[0][sm_row][sw_c0] + s_sc_swz[1][sm_row][sw_c0]) + s_sc_swz[2][sm_row][sw_c0]) + s_sc_swz[3][sm_row][sw_c0]) * row_qsc * s_ksc[j0];
        const float s1 = (((s_sc_swz[0][sm_row][sw_c1] + s_sc_swz[1][sm_row][sw_c1]) + s_sc_swz[2][sm_row][sw_c1]) + s_sc_swz[3][sm_row][sw_c1]) * row_qsc * s_ksc[j0 + 1];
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
        const float psc = (pv_max > 1e-30f) ? (pv_max * (1.0f / 448.0f)) : 1.0f;
        const float pinv = (pv_max > 1e-30f) ? (448.0f / pv_max) : 0.0f;
        float alpha = 1.0f;
        float pvs = 0.0f;
        uint16_t ph = 0u;
        if (any != 0) {
            alpha = alpha_raw;
            pvs = psc;
            l_sum = l_sum * alpha_raw + tile_l;
            m_max = new_m;
            ph = (uint16_t)f32_to_fp8_e4m3_sm120(pv0 * pinv)
                | ((uint16_t)f32_to_fp8_e4m3_sm120(pv1 * pinv) << 8);
        }
        *reinterpret_cast<uint16_t*>(&s_p[sm_row][j0]) = ph;
        if ((lane & 7) == 0) {
            s_alpha[sm_row] = alpha;
            s_pvs[sm_row] = pvs;
        }
        v9p_cp_async_wait<0>();
        __syncthreads();

        const float al_lo = s_alpha[g];
        const float al_hi = s_alpha[g + 8];
        const float pv_lo = s_pvs[g];
        const float pv_hi = s_pvs[g + 8];
        const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&s_p[g][po]);
        const uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&s_p[g + 8][po]);
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            o_acc[nt][0] *= al_lo;
            o_acc[nt][1] *= al_lo;
            o_acc[nt][2] *= al_hi;
            o_acc[nt][3] *= al_hi;
            const int d0 = (warp_id << 6) + (nt << 3) + (g & ~3);
            const uint32_t w0_in = *reinterpret_cast<const uint32_t*>(&s_kv[vr0][d0 ^ sw0]);
            const uint32_t vb0 = transpose_4x4_bytes_v36(w0_in, sub);
            float d[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            mma_m16n8k32_e4m3_f32_v34(pa0, pa1, 0u, 0u, vb0, 0u, d);
            o_acc[nt][0] = fmaf(d[0], pv_lo, o_acc[nt][0]);
            o_acc[nt][1] = fmaf(d[1], pv_lo, o_acc[nt][1]);
            o_acc[nt][2] = fmaf(d[2], pv_hi, o_acc[nt][2]);
            o_acc[nt][3] = fmaf(d[3], pv_hi, o_acc[nt][3]);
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

extern "C" __global__ __launch_bounds__(128, 2) void full_attn_decode_fp8_batched4_v30_sm120(
    const float* __restrict__ q_rot,
    const float* __restrict__ gate_in,
    const uint8_t* __restrict__ k_cache_fp8,
    const float* __restrict__ k_scales,
    const uint8_t* __restrict__ v_cache_fp8,
    const float* __restrict__ v_scales,
    float* __restrict__ out,
    __half* __restrict__ out_fp16,
    float* __restrict__ partial_out,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    const int32_t* __restrict__ d_seq_pos,
    int B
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

    __shared__ __align__(128) uint8_t s_kv[16][256];
    __shared__ __align__(16) uint8_t s_p[32][16];
    __shared__ __align__(16) float s_sc_swz[4][32][16];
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

    const int sw_g = (g & 7) << 4;
    uint32_t qf[2][2][4];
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
            const float sc = (qmax > 1e-30f) ? (qmax * (1.0f / 448.0f)) : 1.0f;
            const float inv = (qmax > 1e-30f) ? (448.0f / qmax) : 0.0f;
            if (lane == 0) s_qsc[mt * 16 + m] = sc;
            const int q_sw = (m & 7) << 4;
            const int col0 = lane << 3;
            *reinterpret_cast<uint32_t*>(&s_kv[m][col0 ^ q_sw]) =
                (uint32_t)f32_to_fp8_e4m3_sm120(qa.x * inv)
                | ((uint32_t)f32_to_fp8_e4m3_sm120(qa.y * inv) << 8)
                | ((uint32_t)f32_to_fp8_e4m3_sm120(qa.z * inv) << 16)
                | ((uint32_t)f32_to_fp8_e4m3_sm120(qa.w * inv) << 24);
            *reinterpret_cast<uint32_t*>(&s_kv[m][(col0 + 4) ^ q_sw]) =
                (uint32_t)f32_to_fp8_e4m3_sm120(qb.x * inv)
                | ((uint32_t)f32_to_fp8_e4m3_sm120(qb.y * inv) << 8)
                | ((uint32_t)f32_to_fp8_e4m3_sm120(qb.z * inv) << 16)
                | ((uint32_t)f32_to_fp8_e4m3_sm120(qb.w * inv) << 24);
        }
        __syncthreads();
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int doff = (warp_id << 6) + (ks << 5) + (t << 2);
            const int d0s = doff ^ sw_g;
            const int d1s = (doff + 16) ^ sw_g;
            qf[mt][ks][0] = *reinterpret_cast<const uint32_t*>(&s_kv[g][d0s]);
            qf[mt][ks][1] = *reinterpret_cast<const uint32_t*>(&s_kv[g + 8][d0s]);
            qf[mt][ks][2] = *reinterpret_cast<const uint32_t*>(&s_kv[g][d1s]);
            qf[mt][ks][3] = *reinterpret_cast<const uint32_t*>(&s_kv[g + 8][d1s]);
        }
        __syncthreads();
    }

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

    const int sub = g & 3;
    const int po = t << 2;
    const int vr0 = po + sub;
    const int sw0 = (vr0 & 7) << 4;

    #pragma unroll 1
    for (int kp_base = kp_start; kp_base < kp_end; kp_base += 16) {
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int idx = pass * 128 + tid;
            const int r = idx >> 4;
            const int col = (idx & 15) << 4;
            const bool ok = (kp_base + r < kp_end);
            const size_t kv_off = ok ? (((size_t)(kp_base + r) * 2 + kvh) * 256 + col) : 0u;
            cp_async_cg_16b_l2_256b_zero_sm120a(&s_kv[r][col ^ ((r & 7) << 4)], k_cache_fp8 + kv_off, ok);
        }
        v9p_cp_async_commit();
        if (tid < 32) {
            const float sc_val = kv_tile_scale_ld_v20_sm120(k_scales, v_scales, kp_base, kp_end, kvh, tid);
            if (tid < 16) s_ksc[tid] = sc_val;
            else s_vsc[tid - 16] = sc_val;
        }
        v9p_cp_async_wait<0>();
        __syncthreads();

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
            for (int ks = 0; ks < 2; ++ks) {
                const int doff = (warp_id << 6) + (ks << 5) + (t << 2);
                const int d0s = doff ^ sw_g;
                const int d1s = (doff + 16) ^ sw_g;
                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int kr = (nt << 3) + g;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_kv[kr][d0s]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_kv[kr][d1s]);
                    #pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        mma_m16n8k32_e4m3_f32_v34(qf[mt][ks][0], qf[mt][ks][1], qf[mt][ks][2], qf[mt][ks][3], b0, b1, sc[mt][nt]);
                    }
                }
            }
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int r0 = mt * 16 + g;
                const int r1 = r0 + 8;
                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int col = (nt << 3) + (t << 1);
                    s_sc_swz[warp_id][r0][attn_sc16_swz_sm120a(g, col)]         = sc[mt][nt][0];
                    s_sc_swz[warp_id][r0][attn_sc16_swz_sm120a(g, col + 1)]     = sc[mt][nt][1];
                    s_sc_swz[warp_id][r1][attn_sc16_swz_sm120a(g + 8, col)]     = sc[mt][nt][2];
                    s_sc_swz[warp_id][r1][attn_sc16_swz_sm120a(g + 8, col + 1)] = sc[mt][nt][3];
                }
            }
        }
        __syncthreads();

        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int idx = pass * 128 + tid;
            const int r = idx >> 4;
            const int col = (idx & 15) << 4;
            const bool ok = (kp_base + r < kp_end);
            const size_t kv_off = ok ? (((size_t)(kp_base + r) * 2 + kvh) * 256 + col) : 0u;
            cp_async_cg_16b_l2_256b_zero_sm120a(&s_kv[r][col ^ ((r & 7) << 4)], v_cache_fp8 + kv_off, ok);
        }
        v9p_cp_async_commit();

        const float ks0 = s_ksc[j0];
        const float ks1 = s_ksc[j0 + 1];
        const float vs0 = s_vsc[j0];
        const float vs1 = s_vsc[j0 + 1];
        const int kp0 = kp_base + j0;
        const int sw_c0 = attn_sc16_swz_sm120a(sm_row, j0);
        const int sw_c1 = attn_sc16_swz_sm120a(sm_row, j0 + 1);
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int row = h * 16 + sm_row;
            const float s0 = (((s_sc_swz[0][row][sw_c0] + s_sc_swz[1][row][sw_c0]) + s_sc_swz[2][row][sw_c0]) + s_sc_swz[3][row][sw_c0]) * row_qsc[h] * ks0;
            const float s1 = (((s_sc_swz[0][row][sw_c1] + s_sc_swz[1][row][sw_c1]) + s_sc_swz[2][row][sw_c1]) + s_sc_swz[3][row][sw_c1]) * row_qsc[h] * ks1;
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
            const float psc = (pv_max > 1e-30f) ? (pv_max * (1.0f / 448.0f)) : 1.0f;
            const float pinv = (pv_max > 1e-30f) ? (448.0f / pv_max) : 0.0f;
            float alpha = 1.0f;
            float pvs = 0.0f;
            uint16_t ph = 0u;
            if (any != 0) {
                alpha = alpha_raw;
                pvs = psc;
                l_sum[h] = l_sum[h] * alpha_raw + tile_l;
                m_max[h] = new_m;
                ph = (uint16_t)f32_to_fp8_e4m3_sm120(pv0 * pinv)
                    | ((uint16_t)f32_to_fp8_e4m3_sm120(pv1 * pinv) << 8);
            }
            *reinterpret_cast<uint16_t*>(&s_p[row][j0]) = ph;
            if ((lane & 7) == 0) {
                s_alpha[row] = alpha;
                s_pvs[row] = pvs;
            }
        }
        v9p_cp_async_wait<0>();
        __syncthreads();

        uint32_t pa[2][2];
        float al[2][2];
        float pv[2][2];
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int rl = mt * 16 + g;
            pa[mt][0] = *reinterpret_cast<const uint32_t*>(&s_p[rl][po]);
            pa[mt][1] = *reinterpret_cast<const uint32_t*>(&s_p[rl + 8][po]);
            al[mt][0] = s_alpha[rl];
            al[mt][1] = s_alpha[rl + 8];
            pv[mt][0] = s_pvs[rl];
            pv[mt][1] = s_pvs[rl + 8];
        }
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int d0 = (warp_id << 6) + (nt << 3) + (g & ~3);
            const uint32_t w0_in = *reinterpret_cast<const uint32_t*>(&s_kv[vr0][d0 ^ sw0]);
            const uint32_t vb0 = transpose_4x4_bytes_v36(w0_in, sub);
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                o_acc[mt][nt][0] *= al[mt][0];
                o_acc[mt][nt][1] *= al[mt][0];
                o_acc[mt][nt][2] *= al[mt][1];
                o_acc[mt][nt][3] *= al[mt][1];
                float d[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
                mma_m16n8k32_e4m3_f32_v34(pa[mt][0], pa[mt][1], 0u, 0u, vb0, 0u, d);
                o_acc[mt][nt][0] = fmaf(d[0], pv[mt][0], o_acc[mt][nt][0]);
                o_acc[mt][nt][1] = fmaf(d[1], pv[mt][0], o_acc[mt][nt][1]);
                o_acc[mt][nt][2] = fmaf(d[2], pv[mt][1], o_acc[mt][nt][2]);
                o_acc[mt][nt][3] = fmaf(d[3], pv[mt][1], o_acc[mt][nt][3]);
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

extern "C" __global__ __launch_bounds__(128, 3) void full_attn_paged_fp8_verify_tc_pack4_v34_sm120(
    const float* __restrict__ q_rot,
    const float* __restrict__ gate_in,
    const uint8_t* __restrict__ k_pages,
    const float* __restrict__ k_scales,
    const uint8_t* __restrict__ v_pages,
    const float* __restrict__ v_scales,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ seq_lens,
    float* __restrict__ out,
    __half* __restrict__ out_fp16,
    float* __restrict__ partial_out,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    int max_pages_per_seq,
    int page_shift,
    int C,
    int K
) {
    __shared__ __align__(128) uint8_t s_q[32][256];
    __shared__ __align__(128) uint8_t s_kv[16][256];
    __shared__ int64_t s_phys[16];
    __shared__ float s_qsc[32];
    __shared__ float s_ksc[16];
    __shared__ float s_vsc[16];
    __shared__ __align__(16) float s_sc_swz[4][16][16];
    __shared__ __align__(16) uint8_t s_p[2][16][16];
    __shared__ float s_psc[2][16];
    __shared__ float s_alpha[2][16];
    __shared__ float s_lsum[2][16];
    __shared__ float s_mcur[2][16];

    pdl_wait_primary();

    const int c_init = (int)blockIdx.z / ((K + 3) >> 2);
    const int k_base_init = ((int)blockIdx.z - c_init * ((K + 3) >> 2)) << 2;
    if (blockIdx.x >= 2u || c_init >= C || K < 1 || C < 1) {
        pdl_launch_dependents();
        return;
    }

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int base_len = seq_lens[c_init];
    const int max_kv = base_len + min(K, k_base_init + 4);
    const int total_tiles = (max_kv + 15) >> 4;
    const int tiles_per_split = (total_tiles + (int)gridDim.y - 1) / (int)gridDim.y;
    const int t_beg = (int)blockIdx.y * tiles_per_split;
    const int t_end = min(total_tiles, t_beg + tiles_per_split);
    const int active_toks = min(4, K - k_base_init);

    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int qr = (pass << 4) + (tid >> 3);
        const int seg = tid & 7;
        const int kt = qr >> 3;
        const bool live = (kt < active_toks);
        const size_t row_q = (size_t)c_init * K + (k_base_init + (live ? kt : 0));
        const int qh = (int)blockIdx.x * 8 + (qr & 7);
        const float* src = q_rot + (row_q * 16 + qh) * 256 + (seg << 5);
        float amax = 0.0f;
        float vals[32];
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            const float v = live ? src[i] : 0.0f;
            vals[i] = v;
            amax = fmaxf(amax, fabsf(v));
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
        const float sc = (amax > 1e-30f) ? (amax * (1.0f / 448.0f)) : 1.0f;
        const float inv = (amax > 1e-30f) ? (448.0f / amax) : 0.0f;
        if (seg == 0) s_qsc[qr] = sc;
        const int q_sw = (qr & 7) << 4;
        const int seg_base = seg << 5;
        #pragma unroll
        for (int i = 0; i < 32; i += 4) {
            *reinterpret_cast<uint32_t*>(&s_q[qr][(seg_base + i) ^ q_sw]) =
                (uint32_t)f32_to_fp8_e4m3_sm120(vals[i] * inv)
                | ((uint32_t)f32_to_fp8_e4m3_sm120(vals[i + 1] * inv) << 8)
                | ((uint32_t)f32_to_fp8_e4m3_sm120(vals[i + 2] * inv) << 16)
                | ((uint32_t)f32_to_fp8_e4m3_sm120(vals[i + 3] * inv) << 24);
        }
    }
    if (tid < 32) {
        s_mcur[tid >> 4][tid & 15] = -1e30f;
        s_lsum[tid >> 4][tid & 15] = 0.0f;
    }
    __syncthreads();

    float o_acc[2][8][4];
    #pragma unroll
    for (int sl = 0; sl < 2; ++sl) {
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            o_acc[sl][nt][0] = 0.0f; o_acc[sl][nt][1] = 0.0f;
            o_acc[sl][nt][2] = 0.0f; o_acc[sl][nt][3] = 0.0f;
        }
    }

    const int q_pos_base = base_len + k_base_init;

    auto qk_sm_slab = [&](int sl) {
        const int q_base = sl << 4;
        const int sw_g = (g & 7) << 4;
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            float s_tile[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            const int kr = (nt << 3) + g;
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int doff = (warp_id << 6) + (ks << 5) + (t << 2);
                const int d0s = doff ^ sw_g;
                const int d1s = (doff + 16) ^ sw_g;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_q[q_base + g][d0s]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_q[q_base + g + 8][d0s]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_q[q_base + g][d1s]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_q[q_base + g + 8][d1s]);
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_kv[kr][d0s]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_kv[kr][d1s]);
                mma_m16n8k32_e4m3_f32_v34(a0, a1, a2, a3, b0, b1, s_tile);
            }
            const int col = (nt << 3) + (t << 1);
            s_sc_swz[warp_id][g][attn_sc16_swz_sm120a(g, col)]             = s_tile[0];
            s_sc_swz[warp_id][g][attn_sc16_swz_sm120a(g, col + 1)]         = s_tile[1];
            s_sc_swz[warp_id][g + 8][attn_sc16_swz_sm120a(g + 8, col)]     = s_tile[2];
            s_sc_swz[warp_id][g + 8][attn_sc16_swz_sm120a(g + 8, col + 1)] = s_tile[3];
        }
        __syncthreads();
    };

    auto sm_slab = [&](int sl, int kv_t_base) {
        const int sm_row = (warp_id << 2) + (lane >> 3);
        const int kt_row = (sl << 1) + (sm_row >> 3);
        const int q_pos_row = q_pos_base + kt_row;
        const int c0 = (lane & 7) << 1;
        const int c1 = c0 + 1;
        const float qsc_r = s_qsc[(sl << 4) + sm_row];
        const bool ok0 = (kt_row < active_toks) && (kv_t_base + c0 <= q_pos_row);
        float v0 = -1e30f;
        if (ok0) {
            const int sw_c0 = attn_sc16_swz_sm120a(sm_row, c0);
            float acc = s_sc_swz[0][sm_row][sw_c0];
            acc += s_sc_swz[1][sm_row][sw_c0];
            acc += s_sc_swz[2][sm_row][sw_c0];
            acc += s_sc_swz[3][sm_row][sw_c0];
            v0 = acc * qsc_r * s_ksc[c0];
        }
        const bool ok1 = (kt_row < active_toks) && (kv_t_base + c1 <= q_pos_row);
        float v1 = -1e30f;
        if (ok1) {
            const int sw_c1 = attn_sc16_swz_sm120a(sm_row, c1);
            float acc = s_sc_swz[0][sm_row][sw_c1];
            acc += s_sc_swz[1][sm_row][sw_c1];
            acc += s_sc_swz[2][sm_row][sw_c1];
            acc += s_sc_swz[3][sm_row][sw_c1];
            v1 = acc * qsc_r * s_ksc[c1];
        }
        float rmax = fmaxf(v0, v1);
        rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));
        rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
        rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 4));
        const float m_old = s_mcur[sl][sm_row];
        const float m_new = fmaxf(m_old, rmax);
        const float alpha = (m_old > -1e29f) ? __expf(m_old - m_new) : 0.0f;
        const float p0 = ok0 ? __expf(v0 - m_new) : 0.0f;
        const float p1 = ok1 ? __expf(v1 - m_new) : 0.0f;
        float psum = p0 + p1;
        psum += __shfl_xor_sync(0xffffffffu, psum, 1);
        psum += __shfl_xor_sync(0xffffffffu, psum, 2);
        psum += __shfl_xor_sync(0xffffffffu, psum, 4);
        const float pv0 = p0 * s_vsc[c0];
        const float pv1 = p1 * s_vsc[c1];
        float pvmax = fmaxf(pv0, pv1);
        pvmax = fmaxf(pvmax, __shfl_xor_sync(0xffffffffu, pvmax, 1));
        pvmax = fmaxf(pvmax, __shfl_xor_sync(0xffffffffu, pvmax, 2));
        pvmax = fmaxf(pvmax, __shfl_xor_sync(0xffffffffu, pvmax, 4));
        const float psc = (pvmax > 1e-30f) ? (pvmax * (1.0f / 448.0f)) : 1.0f;
        const float pinv = (pvmax > 1e-30f) ? (448.0f / pvmax) : 0.0f;
        *reinterpret_cast<uint16_t*>(&s_p[sl][sm_row][c0]) =
            (uint16_t)f32_to_fp8_e4m3_sm120(pv0 * pinv)
            | ((uint16_t)f32_to_fp8_e4m3_sm120(pv1 * pinv) << 8);
        if ((lane & 7) == 0) {
            s_alpha[sl][sm_row] = alpha;
            s_psc[sl][sm_row] = psc;
            s_mcur[sl][sm_row] = m_new;
            s_lsum[sl][sm_row] = s_lsum[sl][sm_row] * alpha + psum;
        }
        __syncthreads();
    };

    auto pv_slab = [&](int sl, float (&acc)[8][4]) {
        const float a_lo = s_alpha[sl][g];
        const float a_hi = s_alpha[sl][g + 8];
        const float psc_lo = s_psc[sl][g];
        const float psc_hi = s_psc[sl][g + 8];
        const int sub = g & 3;
        const int po = t << 2;
        const int vr0 = po + sub;
        const int sw0 = (vr0 & 7) << 4;
        const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&s_p[sl][g][po]);
        const uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&s_p[sl][g + 8][po]);
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            acc[nt][0] *= a_lo;
            acc[nt][1] *= a_lo;
            acc[nt][2] *= a_hi;
            acc[nt][3] *= a_hi;
            const int d0 = (warp_id << 6) + (nt << 3) + (g & ~3);
            const uint32_t w0_in = *reinterpret_cast<const uint32_t*>(&s_kv[vr0][d0 ^ sw0]);
            const uint32_t vb0 = transpose_4x4_bytes_v36(w0_in, sub);
            float d[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            mma_m16n8k32_e4m3_f32_v34(pa0, pa1, 0u, 0u, vb0, 0u, d);
            acc[nt][0] = fmaf(d[0], psc_lo, acc[nt][0]);
            acc[nt][1] = fmaf(d[1], psc_lo, acc[nt][1]);
            acc[nt][2] = fmaf(d[2], psc_hi, acc[nt][2]);
            acc[nt][3] = fmaf(d[3], psc_hi, acc[nt][3]);
        }
    };

    #pragma unroll 1
    for (int tile = t_beg; tile < t_end; ++tile) {
        const int kv_t_base = tile << 4;
        const int page_mask = (1 << page_shift) - 1;
        const int kvh_l = (int)blockIdx.x;
        if (tid < 16) {
            const int32_t* pt_row = page_table + (size_t)c_init * max_pages_per_seq;
            const int kp = kv_t_base + tid;
            const bool valid_k = (kp < max_kv);
            const int64_t phys = valid_k
                ? (((int64_t)pt_row[kp >> page_shift] << page_shift) + (int64_t)(kp & page_mask))
                : -1;
            s_phys[tid] = phys;
            s_ksc[tid] = (phys >= 0) ? k_scales[phys * 2 + kvh_l] : 0.0f;
            s_vsc[tid] = (phys >= 0) ? v_scales[phys * 2 + kvh_l] : 0.0f;
        }
        __syncthreads();
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int idx = pass * 128 + tid;
            const int r = idx >> 4;
            const int col = (idx & 15) << 4;
            const int64_t phys = s_phys[r];
            const bool ok = (phys >= 0);
            const size_t kv_off = ok ? (((size_t)phys * 2 + kvh_l) * 256 + col) : 0u;
            cp_async_cg_16b_l2_256b_zero_sm120a(&s_kv[r][col ^ ((r & 7) << 4)], k_pages + kv_off, ok);
        }
        v9p_cp_async_commit();
        v9p_cp_async_wait<0>();
        __syncthreads();

        qk_sm_slab(0);
        sm_slab(0, kv_t_base);
        if (active_toks > 2) {
            qk_sm_slab(1);
            sm_slab(1, kv_t_base);
        }

        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int idx = pass * 128 + tid;
            const int r = idx >> 4;
            const int col = (idx & 15) << 4;
            const int64_t phys = s_phys[r];
            const bool ok = (phys >= 0);
            const size_t kv_off = ok ? (((size_t)phys * 2 + kvh_l) * 256 + col) : 0u;
            cp_async_cg_16b_l2_256b_zero_sm120a(&s_kv[r][col ^ ((r & 7) << 4)], v_pages + kv_off, ok);
        }
        v9p_cp_async_commit();
        v9p_cp_async_wait<0>();
        __syncthreads();

        pv_slab(0, o_acc[0]);
        if (active_toks > 2) {
            pv_slab(1, o_acc[1]);
        }
        __syncthreads();
    }

    const int q_quads = (K + 3) >> 2;
    const int q_c = (int)blockIdx.z / q_quads;
    const int q_kb = ((int)blockIdx.z - q_c * q_quads) << 2;
    const int q_kvh = (int)blockIdx.x;
    const int q_split = (int)blockIdx.y;
    const int q_num_splits = (int)gridDim.y;
    auto epilogue_slab = [&](int sl, const float (&acc)[8][4]) {
        const int qh = q_kvh * 8 + g;
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int kt = (sl << 1) + half;
            if (kt >= active_toks) continue;
            const size_t row_cur = (size_t)q_c * K + (q_kb + kt);
            const int r_idx = (half << 3) + g;
            const float l_val = s_lsum[sl][r_idx];
            const float m_val = s_mcur[sl][r_idx];
            if (q_num_splits == 1) {
                const float l_den = fmaxf(l_val, 1e-6f);
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    const int d = (warp_id << 6) + (nt << 3) + 2 * t;
                    const size_t out_idx = (row_cur * 16 + qh) * 256 + d;
                    const float a0 = (half == 0) ? acc[nt][0] : acc[nt][2];
                    const float a1 = (half == 0) ? acc[nt][1] : acc[nt][3];
                    const float v0 = (a0 / l_den) * sigmoid_f(gate_in[out_idx]);
                    const float v1 = (a1 / l_den) * sigmoid_f(gate_in[out_idx + 1]);
                    *reinterpret_cast<float2*>(&out[out_idx]) = make_float2(v0, v1);
                    if (out_fp16 != nullptr) {
                        *reinterpret_cast<__half2*>(&out_fp16[out_idx]) = __floats2half2_rn(v0, v1);
                    }
                }
            } else {
                const size_t ml_idx = (row_cur * 16 + qh) * q_num_splits + q_split;
                if (warp_id == 0 && t == 0) {
                    partial_m[ml_idx] = m_val;
                    partial_l[ml_idx] = l_val;
                }
                const bool live = (l_val > 0.0f);
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    const int d = (warp_id << 6) + (nt << 3) + 2 * t;
                    const size_t po_idx = ml_idx * 256 + d;
                    const float a0 = (half == 0) ? acc[nt][0] : acc[nt][2];
                    const float a1 = (half == 0) ? acc[nt][1] : acc[nt][3];
                    *reinterpret_cast<float2*>(&partial_out[po_idx]) =
                        live ? make_float2(a0, a1) : make_float2(0.0f, 0.0f);
                }
            }
        }
    };

    epilogue_slab(0, o_acc[0]);
    if (active_toks > 2) {
        epilogue_slab(1, o_acc[1]);
    }

    pdl_launch_dependents();
}

extern "C" __global__ __launch_bounds__(128, 2) void full_attn_flash_fp8_m16n8k32_gqa8_prefill_v34_sm120(
    const float* __restrict__ q_rot,
    const float* __restrict__ gate_in,
    const uint8_t* __restrict__ k_cache_fp8,
    const float* __restrict__ k_scales,
    const uint8_t* __restrict__ v_cache_fp8,
    const float* __restrict__ v_scales,
    float* __restrict__ out,
    int start_pos,
    int B
) {
    __shared__ __align__(128) uint8_t s_q[16][256];
    __shared__ __align__(128) uint8_t s_kv[2][32][256];
    __shared__ __align__(16) uint8_t s_p[16][32];
    __shared__ float s_qsc[16];
    __shared__ float s_ksc[32];
    __shared__ float s_vsc[32];
    __shared__ __align__(16) float s_sc[4][16][32];
    __shared__ float s_alpha[16];
    __shared__ float s_psc[16];
    __shared__ float s_mcur[16];
    __shared__ float s_lsum[16];

    pdl_wait_primary();

    const int kvh = blockIdx.x;
    const int b0 = blockIdx.y * 2;
    if (kvh >= 2 || b0 >= B) {
        pdl_launch_dependents();
        return;
    }

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int sm_row = (warp << 2) + (lane >> 3);

    const int b1 = b0 + 1;
    const bool has_b1 = (b1 < B);
    const int qpos0 = start_pos + b0;
    const int qpos1 = has_b1 ? (start_pos + b1) : -1;
    const int pair_kv_tiles = ((has_b1 ? qpos1 : qpos0) + 32) >> 5;

    {
        const int qr = tid >> 3;
        const int seg = (tid & 7) << 5;
        const bool live = (qr < 8) || has_b1;
        const int b_cur = (qr < 8) ? b0 : b1;
        const int qh = kvh * 8 + (qr & 7);
        const float* src = q_rot + ((size_t)b_cur * 16 + qh) * 256 + seg;
        float vals[32];
        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            const float v = live ? src[i] : 0.0f;
            vals[i] = v;
            amax = fmaxf(amax, fabsf(v));
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
        const float sc = (amax > 1e-30f) ? (amax * (1.0f / 448.0f)) : 1.0f;
        const float inv = (amax > 1e-30f) ? (448.0f / amax) : 0.0f;
        if ((tid & 7) == 0) s_qsc[qr] = sc;
        const int q_sw = (qr & 7) << 4;
        #pragma unroll
        for (int i = 0; i < 32; i += 4) {
            *reinterpret_cast<uint32_t*>(&s_q[qr][(seg + i) ^ q_sw]) =
                (uint32_t)f32_to_fp8_e4m3_sm120(vals[i] * inv)
                | ((uint32_t)f32_to_fp8_e4m3_sm120(vals[i + 1] * inv) << 8)
                | ((uint32_t)f32_to_fp8_e4m3_sm120(vals[i + 2] * inv) << 16)
                | ((uint32_t)f32_to_fp8_e4m3_sm120(vals[i + 3] * inv) << 24);
        }
    }
    if (tid < 16) {
        s_mcur[tid] = -1e30f;
        s_lsum[tid] = 0.0f;
    }
    const int max_qpos = has_b1 ? qpos1 : qpos0;
    if (pair_kv_tiles > 0) {
        const int valid_kv0 = min(32, max_qpos + 1);
        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int u = pass * 128 + tid;
            const int r = u >> 4;
            const int col = (u & 15) << 4;
            const bool ok = (r < valid_kv0);
            const size_t kv_off = ok ? ((((size_t)r * 2 + kvh) * 256) + col) : 0u;
            cp_async_cg_16b_l2_256b_zero_sm120a(
                &s_kv[0][r][col ^ ((r & 7) << 4)],
                reinterpret_cast<const uint4*>(k_cache_fp8 + kv_off),
                ok
            );
        }
        v9p_cp_async_commit();
        if (tid < 32) {
            const bool ok = (tid < valid_kv0);
            s_ksc[tid] = ok ? k_scales[(size_t)tid * 2 + kvh] : 0.0f;
            s_vsc[tid] = ok ? v_scales[(size_t)tid * 2 + kvh] : 0.0f;
        }
        v9p_cp_async_wait<0>();
    }
    __syncthreads();

    float o_acc[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        o_acc[nt][0] = 0.0f; o_acc[nt][1] = 0.0f;
        o_acc[nt][2] = 0.0f; o_acc[nt][3] = 0.0f;
    }

    const int sw_g = (g & 7) << 4;
    #pragma unroll 1
    for (int kt = 0; kt < pair_kv_tiles; ++kt) {
        const int kv0 = kt << 5;
        const int valid_kv = min(32, max_qpos + 1 - kv0);
        const bool full_tile = (kv0 + 31 <= qpos0);
        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int u = pass * 128 + tid;
            const int r = u >> 4;
            const int col = (u & 15) << 4;
            const bool ok = full_tile || (r < valid_kv);
            const size_t kv_off = ok ? ((((size_t)(kv0 + r) * 2 + kvh) * 256) + col) : 0u;
            cp_async_cg_16b_l2_256b_zero_sm120a(
                &s_kv[1][r][col ^ ((r & 7) << 4)],
                reinterpret_cast<const uint4*>(v_cache_fp8 + kv_off),
                ok
            );
        }
        v9p_cp_async_commit();

        float s_tile[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            s_tile[nt][0] = 0.0f; s_tile[nt][1] = 0.0f;
            s_tile[nt][2] = 0.0f; s_tile[nt][3] = 0.0f;
        }
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int doff = (warp << 6) + (ks << 5) + (t << 2);
            const int d0s = doff ^ sw_g;
            const int d1s = (doff + 16) ^ sw_g;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_q[g][d0s]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_q[g + 8][d0s]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_q[g][d1s]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_q[g + 8][d1s]);
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int kr = (nt << 3) + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_kv[0][kr][d0s]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_kv[0][kr][d1s]);
                mma_m16n8k32_e4m3_f32_v34(a0, a1, a2, a3, b0, b1, s_tile[nt]);
            }
        }
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int col = (nt << 3) + (t << 1);
            s_sc[warp][g][attn_sc32_swz_sm120a(g, col)]             = s_tile[nt][0];
            s_sc[warp][g][attn_sc32_swz_sm120a(g, col + 1)]         = s_tile[nt][1];
            s_sc[warp][g + 8][attn_sc32_swz_sm120a(g + 8, col)]     = s_tile[nt][2];
            s_sc[warp][g + 8][attn_sc32_swz_sm120a(g + 8, col + 1)] = s_tile[nt][3];
        }
        __syncthreads();

        {
            const int c_base = (lane & 7) << 2;
            const int q_pos_r = (sm_row < 8) ? qpos0 : qpos1;
            const float qsc_r = s_qsc[sm_row];
            float sv[4];
            float rmax = -1e30f;
            if (full_tile) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int col = c_base + j;
                    const int swc = attn_sc32_swz_sm120a(sm_row, col);
                    const float sc = (s_sc[0][sm_row][swc] + s_sc[1][sm_row][swc] + s_sc[2][sm_row][swc] + s_sc[3][sm_row][swc]) * qsc_r * s_ksc[col];
                    sv[j] = sc;
                    rmax = fmaxf(rmax, sc);
                }
            } else {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int col = c_base + j;
                    const int swc = attn_sc32_swz_sm120a(sm_row, col);
                    const int kp = kv0 + col;
                    const bool ok = (kp <= q_pos_r) && (col < valid_kv);
                    const float sc = ok
                        ? (s_sc[0][sm_row][swc] + s_sc[1][sm_row][swc] + s_sc[2][sm_row][swc] + s_sc[3][sm_row][swc]) * qsc_r * s_ksc[col]
                        : -1e30f;
                    sv[j] = sc;
                    rmax = fmaxf(rmax, sc);
                }
            }
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 4));
            const float m_old = s_mcur[sm_row];
            const float m_new = fmaxf(m_old, rmax);
            const float alpha = (m_old > -1e29f) ? __expf(m_old - m_new) : 0.0f;
            float psum = 0.0f;
            float pv[4];
            float pvmax = 0.0f;
            if (full_tile) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int col = c_base + j;
                    const float p = __expf(sv[j] - m_new);
                    psum += p;
                    pv[j] = p * s_vsc[col];
                    pvmax = fmaxf(pvmax, pv[j]);
                }
            } else {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int col = c_base + j;
                    const int kp = kv0 + col;
                    const bool ok = (kp <= q_pos_r) && (col < valid_kv);
                    const float p = ok ? __expf(sv[j] - m_new) : 0.0f;
                    psum += p;
                    pv[j] = p * s_vsc[col];
                    pvmax = fmaxf(pvmax, pv[j]);
                }
            }
            psum += __shfl_xor_sync(0xffffffffu, psum, 1);
            psum += __shfl_xor_sync(0xffffffffu, psum, 2);
            psum += __shfl_xor_sync(0xffffffffu, psum, 4);
            pvmax = fmaxf(pvmax, __shfl_xor_sync(0xffffffffu, pvmax, 1));
            pvmax = fmaxf(pvmax, __shfl_xor_sync(0xffffffffu, pvmax, 2));
            pvmax = fmaxf(pvmax, __shfl_xor_sync(0xffffffffu, pvmax, 4));
            const float psc = (pvmax > 1e-30f) ? (pvmax * (1.0f / 448.0f)) : 1.0f;
            const float pinv = (pvmax > 1e-30f) ? (448.0f / pvmax) : 0.0f;
            *reinterpret_cast<uint32_t*>(&s_p[sm_row][c_base]) =
                (uint32_t)f32_to_fp8_e4m3_sm120(pv[0] * pinv)
                | ((uint32_t)f32_to_fp8_e4m3_sm120(pv[1] * pinv) << 8)
                | ((uint32_t)f32_to_fp8_e4m3_sm120(pv[2] * pinv) << 16)
                | ((uint32_t)f32_to_fp8_e4m3_sm120(pv[3] * pinv) << 24);
            if ((lane & 7) == 0) {
                s_alpha[sm_row] = alpha;
                s_psc[sm_row] = psc;
                s_mcur[sm_row] = m_new;
                s_lsum[sm_row] = s_lsum[sm_row] * alpha + psum;
            }
        }
        v9p_cp_async_wait<0>();
        __syncthreads();

        const bool has_next = (kt + 1 < pair_kv_tiles);
        if (has_next) {
            const int nkv0 = (kt + 1) << 5;
            const int nvalid_kv = min(32, max_qpos + 1 - nkv0);
            #pragma unroll
            for (int pass = 0; pass < 4; ++pass) {
                const int u = pass * 128 + tid;
                const int r = u >> 4;
                const int col = (u & 15) << 4;
                const bool ok = (r < nvalid_kv);
                const size_t kv_off = ok ? ((((size_t)(nkv0 + r) * 2 + kvh) * 256) + col) : 0u;
                cp_async_cg_16b_l2_256b_zero_sm120a(
                    &s_kv[0][r][col ^ ((r & 7) << 4)],
                    reinterpret_cast<const uint4*>(k_cache_fp8 + kv_off),
                    ok
                );
            }
            v9p_cp_async_commit();
            if (tid < 32) {
                const bool ok = (tid < nvalid_kv);
                s_ksc[tid] = ok ? k_scales[(size_t)(nkv0 + tid) * 2 + kvh] : 0.0f;
                s_vsc[tid] = ok ? v_scales[(size_t)(nkv0 + tid) * 2 + kvh] : 0.0f;
            }
        }

        const float a_lo = s_alpha[g];
        const float a_hi = s_alpha[g + 8];
        const float psc_lo = s_psc[g];
        const float psc_hi = s_psc[g + 8];
        const bool need_rescale = __any_sync(0xffffffffu, (a_lo != 1.0f) || (a_hi != 1.0f));
        const int po = t << 2;
        const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&s_p[g][po]);
        const uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&s_p[g + 8][po]);
        const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&s_p[g][po + 16]);
        const uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&s_p[g + 8][po + 16]);
        const int sub = g & 3;
        const int vr0 = po + sub;
        const int vr1 = po + 16 + sub;
        const int sw0 = (vr0 & 7) << 4;
        const int sw1 = (vr1 & 7) << 4;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            if (need_rescale) {
                o_acc[nt][0] *= a_lo;
                o_acc[nt][1] *= a_lo;
                o_acc[nt][2] *= a_hi;
                o_acc[nt][3] *= a_hi;
            }
            const int d0 = (warp << 6) + (nt << 3) + (g & ~3);
            const uint32_t w0_in = *reinterpret_cast<const uint32_t*>(&s_kv[1][vr0][d0 ^ sw0]);
            const uint32_t w1_in = *reinterpret_cast<const uint32_t*>(&s_kv[1][vr1][d0 ^ sw1]);
            const uint32_t vb0 = transpose_4x4_bytes_v36(w0_in, sub);
            const uint32_t vb1 = transpose_4x4_bytes_v36(w1_in, sub);
            float d[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            mma_m16n8k32_e4m3_f32_v34(pa0, pa1, pa2, pa3, vb0, vb1, d);
            o_acc[nt][0] = fmaf(d[0], psc_lo, o_acc[nt][0]);
            o_acc[nt][1] = fmaf(d[1], psc_lo, o_acc[nt][1]);
            o_acc[nt][2] = fmaf(d[2], psc_hi, o_acc[nt][2]);
            o_acc[nt][3] = fmaf(d[3], psc_hi, o_acc[nt][3]);
        }
        if (has_next) {
            v9p_cp_async_wait<0>();
        }
        __syncthreads();
    }

        const int qh = kvh * 8 + g;
        const float l_lo = fmaxf(s_lsum[g], 1e-6f);
        const float l_hi = fmaxf(s_lsum[g + 8], 1e-6f);
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int d = (warp << 6) + (nt << 3) + (t << 1);
            const size_t idx0 = ((size_t)b0 * 16 + qh) * 256 + d;
            *reinterpret_cast<float2*>(&out[idx0]) = make_float2(
                (o_acc[nt][0] / l_lo) * sigmoid_f(gate_in[idx0]),
                (o_acc[nt][1] / l_lo) * sigmoid_f(gate_in[idx0 + 1])
            );
        if (has_b1) {
            const size_t idx1 = ((size_t)b1 * 16 + qh) * 256 + d;
            *reinterpret_cast<float2*>(&out[idx1]) = make_float2(
                (o_acc[nt][2] / l_hi) * sigmoid_f(gate_in[idx1]),
                (o_acc[nt][3] / l_hi) * sigmoid_f(gate_in[idx1 + 1])
            );
        }
    }

    pdl_launch_dependents();
}

extern "C" __global__ __launch_bounds__(256, 4) void full_attn_prep_mrope_kv_fp8_bf16in_v34_sm120(
    const __nv_bfloat16* __restrict__ q_and_gate,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const int32_t* __restrict__ pos_t,
    const int32_t* __restrict__ pos_h,
    const int32_t* __restrict__ pos_w,
    uint8_t* __restrict__ q_rot_fp8_out,
    float* __restrict__ q_scales_out,
    uint8_t* __restrict__ k_cache_fp8,
    float* __restrict__ k_scales,
    uint8_t* __restrict__ v_cache_fp8,
    float* __restrict__ v_scales,
    int start_pos,
    int B
) {
    const int qh = blockIdx.x;
    const int t = blockIdx.y;
    if (t >= B) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int kvh = qh >> 3;
    const int pos = start_pos + t;

    __shared__ float s_q[256];
    __shared__ float s_k[256];
    __shared__ float s_red[8];
    __shared__ float s_red_v[8];
    __shared__ float s_inv_sc[2];

    pdl_wait_primary();

    const float qr = __bfloat162float(q_and_gate[(size_t)t * 8192 + qh * 512 + tid]);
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
        const int32_t default_p = (int32_t)pos;
        const int32_t p = (rem3 == 1)
            ? ((pos_h != nullptr) ? pos_h[t] : default_p)
            : ((rem3 == 2 && tid < 30)
                ? ((pos_w != nullptr) ? pos_w[t] : default_p)
                : ((pos_t != nullptr) ? pos_t[t] : default_p));
        mrope_sincos_d64(p, tid, rot_c, rot_s);
        const float q0 = s_q[tid];
        const float q1 = s_q[tid + 32];
        s_q[tid]      = q0 * rot_c - q1 * rot_s;
        s_q[tid + 32] = q0 * rot_s + q1 * rot_c;
    }
    __syncthreads();

    const float q_val = s_q[tid];
    const float q_wmax = warp_reduce_max_sm120(fabsf(q_val));
    if (lane == 0) s_red[warp_id] = q_wmax;
    __syncthreads();
    if (tid < 32) {
        const float q_max = warp_reduce_max_sm120((tid < 8) ? s_red[tid] : 0.0f);
        if (tid == 0) {
            const float q_sc = (q_max > 1e-30f) ? (q_max * (1.0f / 448.0f)) : 1.0f;
            q_scales_out[(size_t)t * 16 + qh] = q_sc;
            s_inv_sc[0] = (q_max > 1e-30f) ? (448.0f / q_max) : 0.0f;
        }
    }
    __syncthreads();
    q_rot_fp8_out[(size_t)t * 4096 + qh * 256 + tid] = f32_to_fp8_e4m3_sm120(q_val * s_inv_sc[0]);

    if ((qh & 7) == 0) {
        const float kr = __bfloat162float(k_in[(size_t)t * 512 + kvh * 256 + tid]);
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
        const float v_val = __bfloat162float(v_in[(size_t)t * 512 + kvh * 256 + tid]);
        const float k_wmax = warp_reduce_max_sm120(fabsf(k_val));
        const float v_wmax = warp_reduce_max_sm120(fabsf(v_val));
        if (lane == 0) {
            s_red[warp_id] = k_wmax;
            s_red_v[warp_id] = v_wmax;
        }
        __syncthreads();
        if (tid < 32) {
            const float k_max = warp_reduce_max_sm120((tid < 8) ? s_red[tid] : 0.0f);
            const float v_max = warp_reduce_max_sm120((tid < 8) ? s_red_v[tid] : 0.0f);
            if (tid == 0) {
                const float k_sc = (k_max > 1e-30f) ? (k_max * (1.0f / 448.0f)) : 1.0f;
                const float v_sc = (v_max > 1e-30f) ? (v_max * (1.0f / 448.0f)) : 1.0f;
                k_scales[(size_t)pos * 2 + kvh] = k_sc;
                v_scales[(size_t)pos * 2 + kvh] = v_sc;
                s_inv_sc[0] = (k_max > 1e-30f) ? (448.0f / k_max) : 0.0f;
                s_inv_sc[1] = (v_max > 1e-30f) ? (448.0f / v_max) : 0.0f;
            }
        }
        __syncthreads();

        const size_t kv_off = (size_t)pos * 512 + kvh * 256 + tid;
        k_cache_fp8[kv_off] = f32_to_fp8_e4m3_sm120(k_val * s_inv_sc[0]);
        v_cache_fp8[kv_off] = f32_to_fp8_e4m3_sm120(v_val * s_inv_sc[1]);
    }
    pdl_launch_dependents();
}

extern "C" __global__ __launch_bounds__(128, 3) void full_attn_flash_fp8_m16n8k32_gqa8_bf16g_quant_v34_sm120(
    const uint8_t* __restrict__ q_rot_fp8,
    const float* __restrict__ q_scales,
    const __nv_bfloat16* __restrict__ q_and_gate,
    const uint8_t* __restrict__ k_cache_fp8,
    const float* __restrict__ k_scales,
    const uint8_t* __restrict__ v_cache_fp8,
    const float* __restrict__ v_scales,
    uint8_t* __restrict__ dst_packed,
    uint8_t* __restrict__ dst_swz,
    float act_ts,
    int start_pos,
    int B,
    int M_padded,
    int dst_row_offset
) {
    __shared__ __align__(128) uint8_t s_q[16][256];
    __shared__ __align__(128) uint8_t s_kv[32][256];
    __shared__ __align__(16) uint8_t s_p[16][32];
    __shared__ float s_qsc[16];
    __shared__ float s_ksc[32];
    __shared__ float s_vsc[32];
    __shared__ __align__(16) float s_sc[4][16][32];
    __shared__ float s_alpha[16];
    __shared__ float s_psc[16];
    __shared__ float s_mcur[16];
    __shared__ float s_lsum[16];

    pdl_wait_primary();

    const int b0 = blockIdx.x * 2;
    const int kvh = blockIdx.y;
    const int total_end = dst_row_offset + B;
    const int rows_padded = ((M_padded > total_end ? M_padded : total_end) + 127) & ~127;
    const int ob0 = b0 + dst_row_offset;
    const int ob1 = ob0 + 1;
    if (kvh >= 2 || ob0 >= rows_padded) {
        pdl_launch_dependents();
        return;
    }

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int sm_row = (warp << 2) + (lane >> 3);
    const int b1 = b0 + 1;

    if (b0 >= B) {
        const int qh = kvh * 8 + g;
        #pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            const int k_block = (qh << 4) + (warp << 2) + pair;
            const int d0 = (warp << 6) + (pair << 4) + (t << 1);
            const int d1 = d0 + 8;
            if (t == 0) {
                const size_t tile_k = (size_t)(k_block >> 2);
                const size_t k_inner = (size_t)(k_block & 3);
                const size_t sw0 = ((size_t)(ob0 >> 7) * 64 + tile_k) * 512 + (size_t)(ob0 & 31) * 16 + (size_t)((ob0 & 127) >> 5) * 4 + k_inner;
                dst_swz[sw0] = 0u;
                if (ob1 < rows_padded) {
                    const size_t sw1 = ((size_t)(ob1 >> 7) * 64 + tile_k) * 512 + (size_t)(ob1 & 31) * 16 + (size_t)((ob1 & 127) >> 5) * 4 + k_inner;
                    dst_swz[sw1] = 0u;
                }
            }
            if (ob0 < M_padded) {
                const size_t base0 = (size_t)ob0 * 2048 + (size_t)qh * 128;
                dst_packed[base0 + (d0 >> 1)] = 0u;
                dst_packed[base0 + (d1 >> 1)] = 0u;
            }
            if (ob1 < M_padded) {
                const size_t base1 = (size_t)ob1 * 2048 + (size_t)qh * 128;
                dst_packed[base1 + (d0 >> 1)] = 0u;
                dst_packed[base1 + (d1 >> 1)] = 0u;
            }
        }
        pdl_launch_dependents();
        return;
    }

    const bool has_b1 = (b1 < B);
    const int qpos0 = start_pos + b0;
    const int qpos1 = has_b1 ? (start_pos + b1) : -1;
    const int pair_kv_tiles = ((has_b1 ? qpos1 : qpos0) + 32) >> 5;

    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int u = pass * 128 + tid;
        const int qr = u >> 4;
        const int col16 = (u & 15) << 4;
        const bool live = (qr < 8) || has_b1;
        const int b_cur = (qr < 8) ? b0 : b1;
        const int qh = kvh * 8 + (qr & 7);
        *reinterpret_cast<uint4*>(&s_q[qr][col16 ^ ((qr & 7) << 4)]) = live
            ? *reinterpret_cast<const uint4*>(q_rot_fp8 + ((size_t)b_cur * 16 + qh) * 256 + col16)
            : make_uint4(0u, 0u, 0u, 0u);
    }
    if (tid < 16) {
        const bool live = (tid < 8) || has_b1;
        const int b_cur = (tid < 8) ? b0 : b1;
        const int qh = kvh * 8 + (tid & 7);
        s_qsc[tid] = live ? q_scales[(size_t)b_cur * 16 + qh] : 1.0f;
    }
    if (tid < 16) {
        s_mcur[tid] = -1e30f;
        s_lsum[tid] = 0.0f;
    }
    __syncthreads();

    float o_acc[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        o_acc[nt][0] = 0.0f; o_acc[nt][1] = 0.0f;
        o_acc[nt][2] = 0.0f; o_acc[nt][3] = 0.0f;
    }

    for (int kt = 0; kt < pair_kv_tiles; ++kt) {
        const int kv0 = kt << 5;
        const int valid_kv = min(32, (has_b1 ? qpos1 : qpos0) + 1 - kv0);
        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int u = pass * 128 + tid;
            const int r = u >> 4;
            const int col = (u & 15) << 4;
            const bool ok = (r < valid_kv);
            const size_t kv_off = ok ? ((((size_t)(kv0 + r) * 2 + kvh) * 256) + col) : 0u;
            cp_async_cg_16b_l2_256b_zero_sm120a(&s_kv[r][col ^ ((r & 7) << 4)], k_cache_fp8 + kv_off, ok);
        }
        v9p_cp_async_commit();
        if (tid < 32) {
            const bool ok = (tid < valid_kv);
            s_ksc[tid] = ok ? k_scales[(size_t)(kv0 + tid) * 2 + kvh] : 0.0f;
            s_vsc[tid] = ok ? v_scales[(size_t)(kv0 + tid) * 2 + kvh] : 0.0f;
        }
        v9p_cp_async_wait<0>();
        __syncthreads();

        float s_tile[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            s_tile[nt][0] = 0.0f; s_tile[nt][1] = 0.0f;
            s_tile[nt][2] = 0.0f; s_tile[nt][3] = 0.0f;
        }
        const int sw_g = (g & 7) << 4;
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int doff = (warp << 6) + (ks << 5) + (t << 2);
            const int d0s = doff ^ sw_g;
            const int d1s = (doff + 16) ^ sw_g;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_q[g][d0s]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_q[g + 8][d0s]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_q[g][d1s]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_q[g + 8][d1s]);
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int kr = (nt << 3) + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_kv[kr][d0s]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_kv[kr][d1s]);
                mma_m16n8k32_e4m3_f32_v34(a0, a1, a2, a3, b0, b1, s_tile[nt]);
            }
        }
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int col = (nt << 3) + (t << 1);
            s_sc[warp][g][attn_sc32_swz_sm120a(g, col)]             = s_tile[nt][0];
            s_sc[warp][g][attn_sc32_swz_sm120a(g, col + 1)]         = s_tile[nt][1];
            s_sc[warp][g + 8][attn_sc32_swz_sm120a(g + 8, col)]     = s_tile[nt][2];
            s_sc[warp][g + 8][attn_sc32_swz_sm120a(g + 8, col + 1)] = s_tile[nt][3];
        }
        __syncthreads();

        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int idx = pass * 128 + tid;
            const int r = idx >> 4;
            const int col = (idx & 15) << 4;
            const bool ok = (r < valid_kv);
            const size_t kv_off = ok ? ((((size_t)(kv0 + r) * 2 + kvh) * 256) + col) : 0u;
            cp_async_cg_16b_l2_256b_zero_sm120a(&s_kv[r][col ^ ((r & 7) << 4)], v_cache_fp8 + kv_off, ok);
        }
        v9p_cp_async_commit();

        {
            const int c_base = (lane & 7) << 2;
            const int q_pos_r = (sm_row < 8) ? qpos0 : qpos1;
            const float qsc_r = s_qsc[sm_row];
            float sv[4];
            float rmax = -1e30f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int col = c_base + j;
                const int swc = attn_sc32_swz_sm120a(sm_row, col);
                const int kp = kv0 + col;
                const bool ok = (kp <= q_pos_r) && (col < valid_kv);
                const float sc = ok
                    ? (s_sc[0][sm_row][swc] + s_sc[1][sm_row][swc] + s_sc[2][sm_row][swc] + s_sc[3][sm_row][swc]) * qsc_r * s_ksc[col]
                    : -1e30f;
                sv[j] = sc;
                rmax = fmaxf(rmax, sc);
            }
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 4));
            const float m_old = s_mcur[sm_row];
            const float m_new = fmaxf(m_old, rmax);
            const float alpha = (m_old > -1e29f) ? __expf(m_old - m_new) : 0.0f;
            float psum = 0.0f;
            float pv[4];
            float pvmax = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int col = c_base + j;
                const int kp = kv0 + col;
                const bool ok = (kp <= q_pos_r) && (col < valid_kv);
                const float p = ok ? __expf(sv[j] - m_new) : 0.0f;
                psum += p;
                pv[j] = p * s_vsc[col];
                pvmax = fmaxf(pvmax, pv[j]);
            }
            psum += __shfl_xor_sync(0xffffffffu, psum, 1);
            psum += __shfl_xor_sync(0xffffffffu, psum, 2);
            psum += __shfl_xor_sync(0xffffffffu, psum, 4);
            pvmax = fmaxf(pvmax, __shfl_xor_sync(0xffffffffu, pvmax, 1));
            pvmax = fmaxf(pvmax, __shfl_xor_sync(0xffffffffu, pvmax, 2));
            pvmax = fmaxf(pvmax, __shfl_xor_sync(0xffffffffu, pvmax, 4));
            const float psc = (pvmax > 1e-30f) ? (pvmax * (1.0f / 448.0f)) : 1.0f;
            const float pinv = (pvmax > 1e-30f) ? (448.0f / pvmax) : 0.0f;
            *reinterpret_cast<uint32_t*>(&s_p[sm_row][c_base]) =
                (uint32_t)f32_to_fp8_e4m3_sm120(pv[0] * pinv)
                | ((uint32_t)f32_to_fp8_e4m3_sm120(pv[1] * pinv) << 8)
                | ((uint32_t)f32_to_fp8_e4m3_sm120(pv[2] * pinv) << 16)
                | ((uint32_t)f32_to_fp8_e4m3_sm120(pv[3] * pinv) << 24);
            if ((lane & 7) == 0) {
                s_alpha[sm_row] = alpha;
                s_psc[sm_row] = psc;
                s_mcur[sm_row] = m_new;
                s_lsum[sm_row] = s_lsum[sm_row] * alpha + psum;
            }
        }
        v9p_cp_async_wait<0>();
        __syncthreads();

        const float a_lo = s_alpha[g];
        const float a_hi = s_alpha[g + 8];
        const float psc_lo = s_psc[g];
        const float psc_hi = s_psc[g + 8];
        const int po = t << 2;
        const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&s_p[g][po]);
        const uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&s_p[g + 8][po]);
        const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&s_p[g][po + 16]);
        const uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&s_p[g + 8][po + 16]);
        const int sub = g & 3;
        const int vr0 = po + sub;
        const int vr1 = po + 16 + sub;
        const int sw0 = (vr0 & 7) << 4;
        const int sw1 = (vr1 & 7) << 4;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            o_acc[nt][0] *= a_lo;
            o_acc[nt][1] *= a_lo;
            o_acc[nt][2] *= a_hi;
            o_acc[nt][3] *= a_hi;
            const int d0 = (warp << 6) + (nt << 3) + (g & ~3);
            const uint32_t w0_in = *reinterpret_cast<const uint32_t*>(&s_kv[vr0][d0 ^ sw0]);
            const uint32_t w1_in = *reinterpret_cast<const uint32_t*>(&s_kv[vr1][d0 ^ sw1]);
            const uint32_t vb0 = transpose_4x4_bytes_v36(w0_in, sub);
            const uint32_t vb1 = transpose_4x4_bytes_v36(w1_in, sub);
            float d[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            mma_m16n8k32_e4m3_f32_v34(pa0, pa1, pa2, pa3, vb0, vb1, d);
            o_acc[nt][0] = fmaf(d[0], psc_lo, o_acc[nt][0]);
            o_acc[nt][1] = fmaf(d[1], psc_lo, o_acc[nt][1]);
            o_acc[nt][2] = fmaf(d[2], psc_hi, o_acc[nt][2]);
            o_acc[nt][3] = fmaf(d[3], psc_hi, o_acc[nt][3]);
        }
            __syncthreads();
        }

    const int qh = kvh * 8 + g;
    const float inv_l_lo = 1.0f / fmaxf(s_lsum[g], 1e-6f);
    const float inv_l_hi = 1.0f / fmaxf(s_lsum[g + 8], 1e-6f);
    const __nv_bfloat16* gate0_base = q_and_gate + ((size_t)b0 * 16 + qh) * 512 + 256;
    const __nv_bfloat16* gate1_base = q_and_gate + ((size_t)b1 * 16 + qh) * 512 + 256;
    const size_t pk0_base = (size_t)ob0 * 2048 + (size_t)qh * 128;
    const size_t pk1_base = (size_t)ob1 * 2048 + (size_t)qh * 128;
    #pragma unroll
    for (int pair = 0; pair < 4; ++pair) {
        const int nt0 = pair << 1;
        const int nt1 = nt0 + 1;
        const int d0 = (warp << 6) + (pair << 4) + (t << 1);
        const int d1 = d0 + 8;
        const int k_block = (qh << 4) + (warp << 2) + pair;
        const size_t tile_k = (size_t)(k_block >> 2);
        const size_t k_inner = (size_t)(k_block & 3);

        const float2 g0a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gate0_base + d0));
        const float2 g0b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gate0_base + d1));
        const float r0 = (o_acc[nt0][0] * inv_l_lo) * sigmoid_f(g0a.x);
        const float r1 = (o_acc[nt0][1] * inv_l_lo) * sigmoid_f(g0a.y);
        const float r2 = (o_acc[nt1][0] * inv_l_lo) * sigmoid_f(g0b.x);
        const float r3 = (o_acc[nt1][1] * inv_l_lo) * sigmoid_f(g0b.y);
        float amax0 = fmaxf(fmaxf(fabsf(r0), fabsf(r1)), fmaxf(fabsf(r2), fabsf(r3)));
        amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffffu, amax0, 1));
        amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffffu, amax0, 2));
        const uint8_t sc0 = f32_to_fp8_e4m3_sm120((act_ts > 0.0f) ? ((amax0 * (1.0f / 6.0f)) / act_ts) : 0.0f);
        if (t == 0 && ob0 < rows_padded) {
            const size_t sw0 = ((size_t)(ob0 >> 7) * 64 + tile_k) * 512
                + (size_t)(ob0 & 31) * 16 + (size_t)((ob0 & 127) >> 5) * 4 + k_inner;
            dst_swz[sw0] = sc0;
        }
        if (ob0 < M_padded) {
            const float eff0 = fp8x2_to_f2((uint16_t)sc0).x * act_ts;
            const float inv0 = (eff0 > 1e-30f) ? (1.0f / eff0) : 0.0f;
            dst_packed[pk0_base + (d0 >> 1)] = encode_e2m1x2_hw_sm120(r0 * inv0, r1 * inv0);
            dst_packed[pk0_base + (d1 >> 1)] = encode_e2m1x2_hw_sm120(r2 * inv0, r3 * inv0);
        }

        if (has_b1 || dst_row_offset == 0) {
            float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
            if (has_b1) {
                const float2 g1a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gate1_base + d0));
                const float2 g1b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gate1_base + d1));
                q0 = (o_acc[nt0][2] * inv_l_hi) * sigmoid_f(g1a.x);
                q1 = (o_acc[nt0][3] * inv_l_hi) * sigmoid_f(g1a.y);
                q2 = (o_acc[nt1][2] * inv_l_hi) * sigmoid_f(g1b.x);
                q3 = (o_acc[nt1][3] * inv_l_hi) * sigmoid_f(g1b.y);
            }
            float amax1 = has_b1 ? fmaxf(fmaxf(fabsf(q0), fabsf(q1)), fmaxf(fabsf(q2), fabsf(q3))) : 0.0f;
            amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffffu, amax1, 1));
            amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffffu, amax1, 2));
            const uint8_t sc1 = has_b1
                ? f32_to_fp8_e4m3_sm120((act_ts > 0.0f) ? ((amax1 * (1.0f / 6.0f)) / act_ts) : 0.0f)
                : 0u;
            if (t == 0 && ob1 < rows_padded) {
                const size_t sw1 = ((size_t)(ob1 >> 7) * 64 + tile_k) * 512
                    + (size_t)(ob1 & 31) * 16 + (size_t)((ob1 & 127) >> 5) * 4 + k_inner;
                dst_swz[sw1] = sc1;
            }
            if (ob1 < M_padded) {
                const float eff1 = fp8x2_to_f2((uint16_t)sc1).x * act_ts;
                const float inv1 = (has_b1 && eff1 > 1e-30f) ? (1.0f / eff1) : 0.0f;
                dst_packed[pk1_base + (d0 >> 1)] = has_b1 ? encode_e2m1x2_hw_sm120(q0 * inv1, q1 * inv1) : 0u;
                dst_packed[pk1_base + (d1 >> 1)] = has_b1 ? encode_e2m1x2_hw_sm120(q2 * inv1, q3 * inv1) : 0u;
            }
        }
    }

    pdl_launch_dependents();
}

extern "C" __global__ __launch_bounds__(128, 4) void full_attn_decode_fp8_tc_b8_tree_v34_sm120(
    const float* __restrict__ q_rot,
    const float* __restrict__ gate_in,
    const uint8_t* __restrict__ k_cache_fp8,
    const float* __restrict__ k_scales,
    const uint8_t* __restrict__ v_cache_fp8,
    const float* __restrict__ v_scales,
    float* __restrict__ out,
    __half* __restrict__ out_fp16,
    float* __restrict__ partial_out,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    const int32_t* __restrict__ d_seq_pos,
    int B
) {
    const int kvh = blockIdx.x;
    const int split_id = blockIdx.y;
    const int num_splits = gridDim.y;
    const int tok_pair = blockIdx.z;
    if (kvh >= 2 || B < 1 || B > 8 || tok_pair * 2 >= B) return;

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

    const int seq_pos = *d_seq_pos;
    const int max_kv_len = seq_pos + 1 + min(tok_pair * 2 + 1, B - 1);
    const int kp_start = (int)(((int64_t)max_kv_len * split_id) / num_splits);
    const int kp_end = (int)(((int64_t)max_kv_len * (split_id + 1)) / num_splits);

    #pragma unroll 1
    for (int r = 0; r < 4; ++r) {
        const int m = (warp_id << 2) + r;
        const int tok = tok_pair * 2 + (m >> 3);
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
    const int row_len = (sm_tok < B) ? (seq_pos + 1 + sm_tok) : 0;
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
    kv_tile_ld_v20_sm120(k_cache_fp8, kp_start + ld_j, kp_end, kvh, tid, kr0, kr1);
    kv_tile_ld_v20_sm120(v_cache_fp8, kp_start + ld_j, kp_end, kvh, tid, vr0, vr1);
    float sc_pref = kv_tile_scale_ld_v20_sm120(k_scales, v_scales, kp_start, kp_end, kvh, tid);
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
        kv_tile_ld_v20_sm120(k_cache_fp8, next_base + ld_j, kp_end, kvh, tid, kr0, kr1);
        kv_tile_ld_v20_sm120(v_cache_fp8, next_base + ld_j, kp_end, kvh, tid, vr0, vr1);
        sc_pref = kv_tile_scale_ld_v20_sm120(k_scales, v_scales, next_base, kp_end, kvh, tid);

        const float2 w0 = *reinterpret_cast<const float2*>(&s_sc[0][sm_row][j0]);
        const float2 w1 = *reinterpret_cast<const float2*>(&s_sc[1][sm_row][j0]);
        const float2 w2 = *reinterpret_cast<const float2*>(&s_sc[2][sm_row][j0]);
        const float2 w3 = *reinterpret_cast<const float2*>(&s_sc[3][sm_row][j0]);
        const float s0 = (((w0.x + w1.x) + w2.x) + w3.x) * row_qsc * s_ksc[j0];
        const float s1 = (((w0.y + w1.y) + w2.y) + w3.y) * row_qsc * s_ksc[j0 + 1];
        const int kp0 = kp_base + j0;
        const bool ok0 = (kp0 < kp_end) && ((sm_tok == 7 && B == 8)
            ? (kp0 <= seq_pos || kp0 == seq_pos + 7)
            : (kp0 < row_len));
        const bool ok1 = (kp0 + 1 < kp_end) && ((sm_tok == 7 && B == 8)
            ? (kp0 + 1 <= seq_pos || kp0 + 1 == seq_pos + 7)
            : (kp0 + 1 < row_len));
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
        if (tok < B) {
            const int qh = kvh * 8 + g;
            const float l = s_lsum[row];
            if (num_splits == 1) {
                const float l_den = fmaxf(l, 1e-6f);
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    const int d = (warp_id << 6) + (nt << 3) + 2 * t;
                    const size_t out_idx = ((size_t)tok * 16 + qh) * 256 + d;
                    const float v0 = (o_acc[nt][hr * 2] / l_den) * sigmoid_f(gate_in[out_idx]);
                    const float v1 = (o_acc[nt][hr * 2 + 1] / l_den) * sigmoid_f(gate_in[out_idx + 1]);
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
    pdl_launch_dependents();
}

extern "C" __global__ __launch_bounds__(256, 4) void full_attn_prep_mrope_kv_paged_multi_slot_bf16in_v34_sm120(
    const __nv_bfloat16* __restrict__ q_and_gate,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const int32_t* __restrict__ pos_t,
    const int32_t* __restrict__ pos_h,
    const int32_t* __restrict__ pos_w,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ seq_lens,
    float* __restrict__ q_rot_out,
    float* __restrict__ gate_out,
    uint8_t* __restrict__ k_pages,
    float* __restrict__ k_scales,
    uint8_t* __restrict__ v_pages,
    float* __restrict__ v_scales,
    int max_pages_per_seq,
    int page_shift,
    int C
) {
    const int qh = blockIdx.x;
    const int c = blockIdx.y;
    if (qh >= 16 || c >= C || c >= 64) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int kvh = qh >> 3;

    __shared__ float s_q[256];
    __shared__ float s_k[256];
    __shared__ float s_red[8];
    __shared__ float s_red_v[8];
    __shared__ float s_inv_sc[2];

    pdl_wait_primary();

    const int p = seq_lens[c] - 1;
    if (p < 0) {
        pdl_launch_dependents();
        return;
    }

    const float qr = __bfloat162float(q_and_gate[(size_t)c * 8192 + qh * 512 + tid]);
    gate_out[(size_t)c * 4096 + qh * 256 + tid] =
        __bfloat162float(q_and_gate[(size_t)c * 8192 + qh * 512 + 256 + tid]);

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
            ? ((pos_h != nullptr) ? pos_h[c] : p)
            : ((rem3 == 2 && tid < 30)
                ? ((pos_w != nullptr) ? pos_w[c] : p)
                : ((pos_t != nullptr) ? pos_t[c] : p));
        mrope_sincos_d64(rp, tid, rot_c, rot_s);
        const float q0 = s_q[tid];
        const float q1 = s_q[tid + 32];
        s_q[tid]      = q0 * rot_c - q1 * rot_s;
        s_q[tid + 32] = q0 * rot_s + q1 * rot_c;
    }
    __syncthreads();
    q_rot_out[(size_t)c * 4096 + qh * 256 + tid] = s_q[tid];

    if ((qh & 7) == 0) {
        const float kr = __bfloat162float(k_in[(size_t)c * 512 + kvh * 256 + tid]);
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
        const float v_val = __bfloat162float(v_in[(size_t)c * 512 + kvh * 256 + tid]);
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
