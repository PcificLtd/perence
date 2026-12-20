#pragma once

#include "common_sm121a.cuh"

extern "C" __global__ __launch_bounds__(256) void nc_gdp_conv1d_silu(
    const __nv_bfloat16* __restrict__ qkv_gate,
    const float* __restrict__ conv_w,
    __nv_bfloat16* __restrict__ conv_slab,
    __nv_bfloat16* __restrict__ conv_snaps,
    __nv_bfloat16* __restrict__ conv_out,
    const int32_t* __restrict__ seq_starts,
    const int32_t* __restrict__ slot_ids,
    int gdp_layer,
    int num_seqs,
    int snap_stride,
    int write_back_state
) {
    const int ch = blockIdx.x * 256 + threadIdx.x;
    const int s = blockIdx.y;
    if (ch >= NC_GDP_CONV_DIM || s >= num_seqs) return;

    const int slot = slot_ids[s];
    const int t0 = seq_starts[s];
    const int t1 = seq_starts[s + 1];
    if (slot < 0 || t0 >= t1) return;

    const float w0 = conv_w[0 * NC_GDP_CONV_DIM + ch];
    const float w1 = conv_w[1 * NC_GDP_CONV_DIM + ch];
    const float w2 = conv_w[2 * NC_GDP_CONV_DIM + ch];
    const float w3 = conv_w[3 * NC_GDP_CONV_DIM + ch];

    __nv_bfloat16* st = conv_slab + ((size_t)slot * 32 + gdp_layer) * 3 * NC_GDP_CONV_DIM;
    float h0 = bf16_to_f32(st[0 * NC_GDP_CONV_DIM + ch]);
    float h1 = bf16_to_f32(st[1 * NC_GDP_CONV_DIM + ch]);
    float h2 = bf16_to_f32(st[2 * NC_GDP_CONV_DIM + ch]);

    for (int t = t0; t < t1; ++t) {
        float x = bf16_to_f32(qkv_gate[(size_t)t * NC_GDP_QKV_GATE + ch]);
        float y = fmaf(h0, w0, fmaf(h1, w1, fmaf(h2, w2, x * w3)));
        conv_out[(size_t)t * NC_GDP_CONV_DIM + ch] = f32_to_bf16(silu_f(y));
        h0 = h1;
        h1 = h2;
        h2 = x;
        if (conv_snaps != nullptr && s == 0 && (t - t0) < snap_stride) {
            __nv_bfloat16* sn = conv_snaps
                + ((size_t)gdp_layer * snap_stride + (t - t0)) * 3 * NC_GDP_CONV_DIM;
            sn[0 * NC_GDP_CONV_DIM + ch] = f32_to_bf16(h0);
            sn[1 * NC_GDP_CONV_DIM + ch] = f32_to_bf16(h1);
            sn[2 * NC_GDP_CONV_DIM + ch] = f32_to_bf16(h2);
        }
    }

    if (write_back_state) {
        st[0 * NC_GDP_CONV_DIM + ch] = f32_to_bf16(h0);
        st[1 * NC_GDP_CONV_DIM + ch] = f32_to_bf16(h1);
        st[2 * NC_GDP_CONV_DIM + ch] = f32_to_bf16(h2);
    }
}

extern "C" __global__ __launch_bounds__(128) void nc_gdp_recurrence(
    const __nv_bfloat16* __restrict__ conv_out,
    const __nv_bfloat16* __restrict__ decay_beta,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ ssm_slab,
    float* __restrict__ state_snaps,
    __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ seq_starts,
    const int32_t* __restrict__ slot_ids,
    int gdp_layer,
    int num_seqs,
    int snap_stride,
    int write_back_state
) {
    const int head = blockIdx.x >> 1;
    const int v_half = blockIdx.x & 1;
    const int s = blockIdx.y;
    if (s >= num_seqs) return;

    const int slot = slot_ids[s];
    const int t0 = seq_starts[s];
    const int t1 = seq_starts[s + 1];
    if (slot < 0 || t0 >= t1) return;

    const int tid = threadIdx.x;
    const int v_local = tid >> 2;
    const int k_group = tid & 3;
    const int v_idx = v_half * 32 + v_local;
    const int k_base = k_group * 32;

    const float exp_a = expf(a_log[head]);
    const float bias_h = dt_bias[head];
    const float q_scale = rsqrtf((float)NC_GDP_HDK);

    float* s_base = ssm_slab
        + ((((size_t)slot * 32 + gdp_layer) * NC_GDP_NH + head) * NC_GDP_HDV + v_idx) * NC_GDP_HDK;
    float S[32];
    const float4* s_in4 = reinterpret_cast<const float4*>(s_base + k_base);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float4 v4 = s_in4[i];
        S[4 * i + 0] = v4.x;
        S[4 * i + 1] = v4.y;
        S[4 * i + 2] = v4.z;
        S[4 * i + 3] = v4.w;
    }

    __shared__ float s_k[3][128];
    __shared__ float s_v[3][32];
    __shared__ float s_q[128];
    __shared__ float s_red[4][4];

    const int warp = tid >> 5;
    const int lane = tid & 31;

    for (int t = t0; t < t1; ++t) {
        const __nv_bfloat16* c_row = conv_out + (size_t)t * NC_GDP_CONV_DIM;
        const __nv_bfloat16* db_row = decay_beta + (size_t)t * (NC_GDP_NH * (1 + NC_GDP_HH));

        const float k0v = bf16_to_f32(c_row[NC_GDP_QDIM + (head * 3 + 0) * NC_GDP_HDK + tid]);
        const float k1v = bf16_to_f32(c_row[NC_GDP_QDIM + (head * 3 + 1) * NC_GDP_HDK + tid]);
        const float k2v = bf16_to_f32(c_row[NC_GDP_QDIM + (head * 3 + 2) * NC_GDP_HDK + tid]);
        const float qv  = bf16_to_f32(c_row[head * NC_GDP_HDK + tid]);

        const float ss0 = warp_reduce_sum_all(k0v * k0v);
        const float ss1 = warp_reduce_sum_all(k1v * k1v);
        const float ss2 = warp_reduce_sum_all(k2v * k2v);
        const float ssq = warp_reduce_sum_all(qv * qv);
        if (lane == 0) {
            s_red[0][warp] = ss0;
            s_red[1][warp] = ss1;
            s_red[2][warp] = ss2;
            s_red[3][warp] = ssq;
        }
        if (tid < 96) {
            const int r_id = tid >> 5;
            const int vl = tid & 31;
            const int v_off = NC_GDP_QDIM + NC_GDP_KDIM
                            + (head * NC_GDP_HH + r_id) * NC_GDP_HDV
                            + v_half * 32 + vl;
            s_v[r_id][vl] = bf16_to_f32(c_row[v_off]);
        }
        __syncthreads();

        const float n0 = rsqrtf(s_red[0][0] + s_red[0][1] + s_red[0][2] + s_red[0][3] + 1e-6f);
        const float n1 = rsqrtf(s_red[1][0] + s_red[1][1] + s_red[1][2] + s_red[1][3] + 1e-6f);
        const float n2 = rsqrtf(s_red[2][0] + s_red[2][1] + s_red[2][2] + s_red[2][3] + 1e-6f);
        const float nq = rsqrtf(s_red[3][0] + s_red[3][1] + s_red[3][2] + s_red[3][3] + 1e-6f) * q_scale;
        s_k[0][tid] = k0v * n0;
        s_k[1][tid] = k1v * n1;
        s_k[2][tid] = k2v * n2;
        s_q[tid]    = qv * nq;
        __syncthreads();

        const float d_in = bf16_to_f32(db_row[head]) + bias_h;
        const float sp = (d_in <= 20.0f) ? log1pf(expf(d_in)) : d_in;
        const float g = expf(-exp_a * sp);
        #pragma unroll
        for (int i = 0; i < 32; ++i) S[i] *= g;

        #pragma unroll
        for (int r = 0; r < NC_GDP_HH; ++r) {
            float dot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 32; ++i) {
                dot = fmaf(S[i], s_k[r][k_base + i], dot);
            }
            dot += __shfl_xor_sync(0xffffffffu, dot, 1);
            dot += __shfl_xor_sync(0xffffffffu, dot, 2);

            const float beta_r = sigmoid_f(bf16_to_f32(db_row[NC_GDP_NH + head * NC_GDP_HH + r]));
            const float delta = beta_r * (s_v[r][v_local] - dot);
            #pragma unroll
            for (int i = 0; i < 32; ++i) {
                S[i] = fmaf(delta, s_k[r][k_base + i], S[i]);
            }
        }

        float o_val = 0.0f;
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            o_val = fmaf(S[i], s_q[k_base + i], o_val);
        }
        o_val += __shfl_xor_sync(0xffffffffu, o_val, 1);
        o_val += __shfl_xor_sync(0xffffffffu, o_val, 2);
        if (k_group == 0) {
            out[(size_t)t * NC_GDP_OUT_DIM + head * NC_GDP_HDV + v_idx] = f32_to_bf16(o_val);
        }

        if (state_snaps != nullptr && s == 0 && (t - t0) < snap_stride) {
            float* snap = state_snaps
                + ((((size_t)gdp_layer * snap_stride + (t - t0)) * NC_GDP_NH + head) * NC_GDP_HDV + v_idx)
                * NC_GDP_HDK;
            float4* sn4 = reinterpret_cast<float4*>(snap + k_base);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                sn4[i] = make_float4(S[4 * i], S[4 * i + 1], S[4 * i + 2], S[4 * i + 3]);
            }
        }
    }

    if (write_back_state) {
        float4* s_out4 = reinterpret_cast<float4*>(s_base + k_base);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            s_out4[i] = make_float4(S[4 * i], S[4 * i + 1], S[4 * i + 2], S[4 * i + 3]);
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void nc_gdp_ssm_commit_all32(
    const float* __restrict__ state_snaps,
    float* __restrict__ ssm_slab,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ accepted_counts,
    int snap_stride
) {
    const int head = blockIdx.x;
    const int gdp_layer = blockIdx.y;
    const int slot = slot_ids[0];
    const int acc = accepted_counts[0];
    if (slot < 0 || acc <= 0 || acc >= snap_stride) return;

    const int head_elems = NC_GDP_HDV * NC_GDP_HDK;
    const float* src = state_snaps
        + (((size_t)gdp_layer * snap_stride + (acc - 1)) * NC_GDP_NH + head) * head_elems;
    float* dst = ssm_slab
        + (((size_t)slot * 32 + gdp_layer) * NC_GDP_NH + head) * head_elems;
    const uint4* src4 = reinterpret_cast<const uint4*>(src);
    uint4* dst4 = reinterpret_cast<uint4*>(dst);
    for (int i = threadIdx.x; i < (head_elems >> 2); i += 256) {
        dst4[i] = src4[i];
    }
}

extern "C" __global__ __launch_bounds__(256) void nc_gdp_conv_commit_all32(
    const __nv_bfloat16* __restrict__ conv_snaps,
    __nv_bfloat16* __restrict__ conv_slab,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ accepted_counts,
    int snap_stride
) {
    const int gdp_layer = blockIdx.y;
    const int slot = slot_ids[0];
    const int acc = accepted_counts[0];
    if (slot < 0 || acc <= 0 || acc >= snap_stride) return;

    const int total_u4 = (3 * NC_GDP_CONV_DIM) >> 3;
    const int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= total_u4) return;

    const uint4* src = reinterpret_cast<const uint4*>(
        conv_snaps + ((size_t)gdp_layer * snap_stride + (acc - 1)) * 3 * NC_GDP_CONV_DIM);
    uint4* dst = reinterpret_cast<uint4*>(
        conv_slab + ((size_t)slot * 32 + gdp_layer) * 3 * NC_GDP_CONV_DIM);
    dst[idx] = src[idx];
}

extern "C" __global__ __launch_bounds__(64) void nc_gdp_o_norm_gated(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ qkv_gate,
    const float* __restrict__ o_norm,
    __nv_bfloat16* __restrict__ out,
    int M
) {
    const int tok = blockIdx.x;
    const int head = blockIdx.y;
    const int d = threadIdx.x;
    if (tok >= M || head >= NC_GDP_NH) return;

    const int col = head * NC_GDP_HDV + d;
    float xv = bf16_to_f32(x[(size_t)tok * NC_GDP_OUT_DIM + col]);
    float gv = bf16_to_f32(qkv_gate[(size_t)tok * NC_GDP_QKV_GATE + NC_GDP_CONV_DIM + col]);
    float prod = xv * silu_f(gv);

    float wsum = warp_reduce_sum_all(prod * prod);
    __shared__ float s_w[2];
    if ((d & 31) == 0) s_w[d >> 5] = wsum;
    __syncthreads();
    float inv = rsqrtf((s_w[0] + s_w[1]) * (1.0f / (float)NC_GDP_HDV) + NC_NORM_EPS);
    out[(size_t)tok * NC_GDP_OUT_DIM + col] = f32_to_bf16(prod * inv * o_norm[col]);
}
