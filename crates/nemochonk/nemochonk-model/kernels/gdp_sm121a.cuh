#pragma once

#include "common_sm121a.cuh"

__device__ __forceinline__ uint64_t nc_gdp_l2_evict_last_pol() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    uint64_t pol;
    asm("createpolicy.fractional.L2::evict_last.b64 %0;" : "=l"(pol));
    return pol;
#else
    return 0ull;
#endif
}

__device__ __forceinline__ float4 nc_gdp_ld_f4_hint(const float4* ptr, uint64_t pol, bool persist) {
    float4 v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    if (persist) {
        asm volatile(
            "ld.global.L2::cache_hint.v4.f32 {%0, %1, %2, %3}, [%4], %5;"
            : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
            : "l"(ptr), "l"(pol));
        return v;
    }
#endif
    (void)pol;
    (void)persist;
    v = *ptr;
    return v;
}

__device__ __forceinline__ void nc_gdp_st_f4_hint(float4* ptr, float4 v, uint64_t pol, bool persist) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    if (persist) {
        asm volatile(
            "st.global.L2::cache_hint.v4.f32 [%0], {%1, %2, %3, %4}, %5;"
            :
            : "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "l"(pol));
        return;
    }
#endif
    (void)pol;
    (void)persist;
    *ptr = v;
}

__device__ __forceinline__ void nc_gdp_st_cs_f4(float4* ptr, float4 v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};"
        :
        : "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w));
#else
    *ptr = v;
#endif
}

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
        if (conv_snaps != nullptr && s == 0 && (t - t0) < (snap_stride - 1)) {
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

extern "C" __global__ __launch_bounds__(256) void nc_gdp_recurrence(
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
    const int v_local = tid >> 3;
    const int k_group = tid & 7;
    const int v_idx = v_half * 32 + v_local;

    const float exp_a = expf(a_log[head]);
    const float bias_h = dt_bias[head];
    const float q_scale = rsqrtf((float)NC_GDP_HDK);
    const bool persist_l2 = (num_seqs <= 4);
    const uint64_t l2_pol = nc_gdp_l2_evict_last_pol();

    float* s_base = ssm_slab
        + ((((size_t)slot * 32 + gdp_layer) * NC_GDP_NH + head) * NC_GDP_HDV + v_idx) * NC_GDP_HDK;
    float S[16];
    const float4* s_in4 = reinterpret_cast<const float4*>(s_base);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float4 v4 = nc_gdp_ld_f4_hint(s_in4 + i * 8 + k_group, l2_pol, persist_l2);
        S[4 * i + 0] = v4.x;
        S[4 * i + 1] = v4.y;
        S[4 * i + 2] = v4.z;
        S[4 * i + 3] = v4.w;
    }

    __shared__ __align__(16) float s_k[3][128];
    __shared__ float s_v[2][3][32];
    __shared__ __align__(16) float s_q[128];
    __shared__ float s_red[4][4];

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int snap_lim = snap_stride - 1;

    for (int t = t0; t < t1; ++t) {
        const int buf = t & 1;
        const __nv_bfloat16* c_row = conv_out + (size_t)t * NC_GDP_CONV_DIM;
        const __nv_bfloat16* db_row = decay_beta + (size_t)t * (NC_GDP_NH * (1 + NC_GDP_HH));

        float k0v = 0.0f, k1v = 0.0f, k2v = 0.0f, qv = 0.0f;
        if (tid < 128) {
            k0v = bf16_to_f32(c_row[NC_GDP_QDIM + (head * 3 + 0) * NC_GDP_HDK + tid]);
            k1v = bf16_to_f32(c_row[NC_GDP_QDIM + (head * 3 + 1) * NC_GDP_HDK + tid]);
            k2v = bf16_to_f32(c_row[NC_GDP_QDIM + (head * 3 + 2) * NC_GDP_HDK + tid]);
            qv  = bf16_to_f32(c_row[head * NC_GDP_HDK + tid]);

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
        } else if (tid < 224) {
            const int tv = tid - 128;
            const int r_id = tv >> 5;
            const int vl = tv & 31;
            const int v_off = NC_GDP_QDIM + NC_GDP_KDIM
                            + (head * NC_GDP_HH + r_id) * NC_GDP_HDV
                            + v_half * 32 + vl;
            s_v[buf][r_id][vl] = bf16_to_f32(c_row[v_off]);
        }
        __syncthreads();

        if (tid < 128) {
            const float n0 = rsqrtf(s_red[0][0] + s_red[0][1] + s_red[0][2] + s_red[0][3] + 1e-6f);
            const float n1 = rsqrtf(s_red[1][0] + s_red[1][1] + s_red[1][2] + s_red[1][3] + 1e-6f);
            const float n2 = rsqrtf(s_red[2][0] + s_red[2][1] + s_red[2][2] + s_red[2][3] + 1e-6f);
            const float nq = rsqrtf(s_red[3][0] + s_red[3][1] + s_red[3][2] + s_red[3][3] + 1e-6f) * q_scale;
            s_k[0][tid] = k0v * n0;
            s_k[1][tid] = k1v * n1;
            s_k[2][tid] = k2v * n2;
            s_q[tid]    = qv * nq;
        }
        __syncthreads();

        const float d_in = bf16_to_f32(db_row[head]) + bias_h;
        const float sp = (d_in <= 20.0f) ? log1pf(expf(d_in)) : d_in;
        const float g = expf(-exp_a * sp);
        #pragma unroll
        for (int i = 0; i < 16; ++i) S[i] *= g;

        #pragma unroll
        for (int r = 0; r < NC_GDP_HH; ++r) {
            const float4 kv0 = *reinterpret_cast<const float4*>(&s_k[r][(0 * 8 + k_group) * 4]);
            const float4 kv1 = *reinterpret_cast<const float4*>(&s_k[r][(1 * 8 + k_group) * 4]);
            const float4 kv2 = *reinterpret_cast<const float4*>(&s_k[r][(2 * 8 + k_group) * 4]);
            const float4 kv3 = *reinterpret_cast<const float4*>(&s_k[r][(3 * 8 + k_group) * 4]);

            float dot = fmaf(S[0], kv0.x, fmaf(S[1], kv0.y, fmaf(S[2], kv0.z, S[3] * kv0.w)));
            dot = fmaf(S[4], kv1.x, fmaf(S[5], kv1.y, fmaf(S[6], kv1.z, fmaf(S[7], kv1.w, dot))));
            dot = fmaf(S[8], kv2.x, fmaf(S[9], kv2.y, fmaf(S[10], kv2.z, fmaf(S[11], kv2.w, dot))));
            dot = fmaf(S[12], kv3.x, fmaf(S[13], kv3.y, fmaf(S[14], kv3.z, fmaf(S[15], kv3.w, dot))));
            dot += __shfl_xor_sync(0xffffffffu, dot, 1);
            dot += __shfl_xor_sync(0xffffffffu, dot, 2);
            dot += __shfl_xor_sync(0xffffffffu, dot, 4);

            const float beta_r = sigmoid_f(bf16_to_f32(db_row[NC_GDP_NH + head * NC_GDP_HH + r]));
            const float delta = beta_r * (s_v[buf][r][v_local] - dot);
            S[0] = fmaf(delta, kv0.x, S[0]); S[1] = fmaf(delta, kv0.y, S[1]);
            S[2] = fmaf(delta, kv0.z, S[2]); S[3] = fmaf(delta, kv0.w, S[3]);
            S[4] = fmaf(delta, kv1.x, S[4]); S[5] = fmaf(delta, kv1.y, S[5]);
            S[6] = fmaf(delta, kv1.z, S[6]); S[7] = fmaf(delta, kv1.w, S[7]);
            S[8] = fmaf(delta, kv2.x, S[8]); S[9] = fmaf(delta, kv2.y, S[9]);
            S[10] = fmaf(delta, kv2.z, S[10]); S[11] = fmaf(delta, kv2.w, S[11]);
            S[12] = fmaf(delta, kv3.x, S[12]); S[13] = fmaf(delta, kv3.y, S[13]);
            S[14] = fmaf(delta, kv3.z, S[14]); S[15] = fmaf(delta, kv3.w, S[15]);
        }

        const float4 qv0 = *reinterpret_cast<const float4*>(&s_q[(0 * 8 + k_group) * 4]);
        const float4 qv1 = *reinterpret_cast<const float4*>(&s_q[(1 * 8 + k_group) * 4]);
        const float4 qv2 = *reinterpret_cast<const float4*>(&s_q[(2 * 8 + k_group) * 4]);
        const float4 qv3 = *reinterpret_cast<const float4*>(&s_q[(3 * 8 + k_group) * 4]);
        float o_val = fmaf(S[0], qv0.x, fmaf(S[1], qv0.y, fmaf(S[2], qv0.z, S[3] * qv0.w)));
        o_val = fmaf(S[4], qv1.x, fmaf(S[5], qv1.y, fmaf(S[6], qv1.z, fmaf(S[7], qv1.w, o_val))));
        o_val = fmaf(S[8], qv2.x, fmaf(S[9], qv2.y, fmaf(S[10], qv2.z, fmaf(S[11], qv2.w, o_val))));
        o_val = fmaf(S[12], qv3.x, fmaf(S[13], qv3.y, fmaf(S[14], qv3.z, fmaf(S[15], qv3.w, o_val))));
        o_val += __shfl_xor_sync(0xffffffffu, o_val, 1);
        o_val += __shfl_xor_sync(0xffffffffu, o_val, 2);
        o_val += __shfl_xor_sync(0xffffffffu, o_val, 4);
        if (k_group == 0) {
            out[(size_t)t * NC_GDP_OUT_DIM + head * NC_GDP_HDV + v_idx] = f32_to_bf16(o_val);
        }

        if (state_snaps != nullptr && s == 0 && (t - t0) < snap_lim) {
            float* snap = state_snaps
                + ((((size_t)gdp_layer * snap_stride + (t - t0)) * NC_GDP_NH + head) * NC_GDP_HDV + v_idx)
                * NC_GDP_HDK;
            float4* sn4 = reinterpret_cast<float4*>(snap);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                nc_gdp_st_cs_f4(
                    sn4 + i * 8 + k_group,
                    make_float4(S[4 * i], S[4 * i + 1], S[4 * i + 2], S[4 * i + 3]));
            }
        }
    }

    if (write_back_state) {
        float4* s_out4 = reinterpret_cast<float4*>(s_base);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            nc_gdp_st_f4_hint(
                s_out4 + i * 8 + k_group,
                make_float4(S[4 * i], S[4 * i + 1], S[4 * i + 2], S[4 * i + 3]),
                l2_pol,
                persist_l2);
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

extern "C" __global__ __launch_bounds__(256) void nc_gdp_conv1d_silu_batch(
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
    const int snap_lim = snap_stride - 1;

    for (int t = t0; t < t1; ++t) {
        const float x = bf16_to_f32(qkv_gate[(size_t)t * NC_GDP_QKV_GATE + ch]);
        const float y = fmaf(h0, w0, fmaf(h1, w1, fmaf(h2, w2, x * w3)));
        conv_out[(size_t)t * NC_GDP_CONV_DIM + ch] = f32_to_bf16(silu_f(y));
        h0 = h1;
        h1 = h2;
        h2 = x;
        if (conv_snaps != nullptr && (t - t0) < snap_lim) {
            __nv_bfloat16* sn = conv_snaps
                + (((size_t)s * 32 + gdp_layer) * snap_stride + (t - t0)) * 3 * NC_GDP_CONV_DIM;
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

extern "C" __global__ __launch_bounds__(256) void nc_gdp_recurrence_batch(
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
    const int v_local = tid >> 3;
    const int k_group = tid & 7;
    const int v_idx = v_half * 32 + v_local;

    const float exp_a = expf(a_log[head]);
    const float bias_h = dt_bias[head];
    const float q_scale = rsqrtf((float)NC_GDP_HDK);
    const bool persist_l2 = (num_seqs <= 4);
    const uint64_t l2_pol = nc_gdp_l2_evict_last_pol();

    float* s_base = ssm_slab
        + ((((size_t)slot * 32 + gdp_layer) * NC_GDP_NH + head) * NC_GDP_HDV + v_idx) * NC_GDP_HDK;
    float S[16];
    const float4* s_in4 = reinterpret_cast<const float4*>(s_base);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float4 v4 = nc_gdp_ld_f4_hint(s_in4 + i * 8 + k_group, l2_pol, persist_l2);
        S[4 * i + 0] = v4.x; S[4 * i + 1] = v4.y; S[4 * i + 2] = v4.z; S[4 * i + 3] = v4.w;
    }

    __shared__ __align__(16) float s_k[3][128];
    __shared__ float s_v[2][3][32];
    __shared__ __align__(16) float s_q[128];
    __shared__ float s_red[4][4];

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int snap_lim = snap_stride - 1;

    for (int t = t0; t < t1; ++t) {
        const int buf = t & 1;
        const __nv_bfloat16* c_row = conv_out + (size_t)t * NC_GDP_CONV_DIM;
        const __nv_bfloat16* db_row = decay_beta + (size_t)t * (NC_GDP_NH * (1 + NC_GDP_HH));

        float k0v = 0.0f, k1v = 0.0f, k2v = 0.0f, qv = 0.0f;
        if (tid < 128) {
            k0v = bf16_to_f32(c_row[NC_GDP_QDIM + (head * 3 + 0) * NC_GDP_HDK + tid]);
            k1v = bf16_to_f32(c_row[NC_GDP_QDIM + (head * 3 + 1) * NC_GDP_HDK + tid]);
            k2v = bf16_to_f32(c_row[NC_GDP_QDIM + (head * 3 + 2) * NC_GDP_HDK + tid]);
            qv  = bf16_to_f32(c_row[head * NC_GDP_HDK + tid]);

            const float ss0 = warp_reduce_sum_all(k0v * k0v);
            const float ss1 = warp_reduce_sum_all(k1v * k1v);
            const float ss2 = warp_reduce_sum_all(k2v * k2v);
            const float ssq = warp_reduce_sum_all(qv * qv);
            if (lane == 0) {
                s_red[0][warp] = ss0; s_red[1][warp] = ss1;
                s_red[2][warp] = ss2; s_red[3][warp] = ssq;
            }
        } else if (tid < 224) {
            const int tv = tid - 128;
            const int r_id = tv >> 5;
            const int vl = tv & 31;
            const int v_off = NC_GDP_QDIM + NC_GDP_KDIM
                            + (head * NC_GDP_HH + r_id) * NC_GDP_HDV
                            + v_half * 32 + vl;
            s_v[buf][r_id][vl] = bf16_to_f32(c_row[v_off]);
        }
        __syncthreads();

        if (tid < 128) {
            const float n0 = rsqrtf(s_red[0][0] + s_red[0][1] + s_red[0][2] + s_red[0][3] + 1e-6f);
            const float n1 = rsqrtf(s_red[1][0] + s_red[1][1] + s_red[1][2] + s_red[1][3] + 1e-6f);
            const float n2 = rsqrtf(s_red[2][0] + s_red[2][1] + s_red[2][2] + s_red[2][3] + 1e-6f);
            const float nq = rsqrtf(s_red[3][0] + s_red[3][1] + s_red[3][2] + s_red[3][3] + 1e-6f) * q_scale;
            s_k[0][tid] = k0v * n0; s_k[1][tid] = k1v * n1;
            s_k[2][tid] = k2v * n2; s_q[tid]    = qv * nq;
        }
        __syncthreads();

        const float d_in = bf16_to_f32(db_row[head]) + bias_h;
        const float sp = (d_in <= 20.0f) ? log1pf(expf(d_in)) : d_in;
        const float g = expf(-exp_a * sp);
        #pragma unroll
        for (int i = 0; i < 16; ++i) S[i] *= g;

        #pragma unroll
        for (int r = 0; r < NC_GDP_HH; ++r) {
            const float4 kv0 = *reinterpret_cast<const float4*>(&s_k[r][(0 * 8 + k_group) * 4]);
            const float4 kv1 = *reinterpret_cast<const float4*>(&s_k[r][(1 * 8 + k_group) * 4]);
            const float4 kv2 = *reinterpret_cast<const float4*>(&s_k[r][(2 * 8 + k_group) * 4]);
            const float4 kv3 = *reinterpret_cast<const float4*>(&s_k[r][(3 * 8 + k_group) * 4]);

            float dot = fmaf(S[0], kv0.x, fmaf(S[1], kv0.y, fmaf(S[2], kv0.z, S[3] * kv0.w)));
            dot = fmaf(S[4], kv1.x, fmaf(S[5], kv1.y, fmaf(S[6], kv1.z, fmaf(S[7], kv1.w, dot))));
            dot = fmaf(S[8], kv2.x, fmaf(S[9], kv2.y, fmaf(S[10], kv2.z, fmaf(S[11], kv2.w, dot))));
            dot = fmaf(S[12], kv3.x, fmaf(S[13], kv3.y, fmaf(S[14], kv3.z, fmaf(S[15], kv3.w, dot))));
            dot += __shfl_xor_sync(0xffffffffu, dot, 1);
            dot += __shfl_xor_sync(0xffffffffu, dot, 2);
            dot += __shfl_xor_sync(0xffffffffu, dot, 4);

            const float beta_r = sigmoid_f(bf16_to_f32(db_row[NC_GDP_NH + head * NC_GDP_HH + r]));
            const float delta = beta_r * (s_v[buf][r][v_local] - dot);
            S[0] = fmaf(delta, kv0.x, S[0]); S[1] = fmaf(delta, kv0.y, S[1]);
            S[2] = fmaf(delta, kv0.z, S[2]); S[3] = fmaf(delta, kv0.w, S[3]);
            S[4] = fmaf(delta, kv1.x, S[4]); S[5] = fmaf(delta, kv1.y, S[5]);
            S[6] = fmaf(delta, kv1.z, S[6]); S[7] = fmaf(delta, kv1.w, S[7]);
            S[8] = fmaf(delta, kv2.x, S[8]); S[9] = fmaf(delta, kv2.y, S[9]);
            S[10] = fmaf(delta, kv2.z, S[10]); S[11] = fmaf(delta, kv2.w, S[11]);
            S[12] = fmaf(delta, kv3.x, S[12]); S[13] = fmaf(delta, kv3.y, S[13]);
            S[14] = fmaf(delta, kv3.z, S[14]); S[15] = fmaf(delta, kv3.w, S[15]);
        }

        const float4 qv0 = *reinterpret_cast<const float4*>(&s_q[(0 * 8 + k_group) * 4]);
        const float4 qv1 = *reinterpret_cast<const float4*>(&s_q[(1 * 8 + k_group) * 4]);
        const float4 qv2 = *reinterpret_cast<const float4*>(&s_q[(2 * 8 + k_group) * 4]);
        const float4 qv3 = *reinterpret_cast<const float4*>(&s_q[(3 * 8 + k_group) * 4]);
        float o_val = fmaf(S[0], qv0.x, fmaf(S[1], qv0.y, fmaf(S[2], qv0.z, S[3] * qv0.w)));
        o_val = fmaf(S[4], qv1.x, fmaf(S[5], qv1.y, fmaf(S[6], qv1.z, fmaf(S[7], qv1.w, o_val))));
        o_val = fmaf(S[8], qv2.x, fmaf(S[9], qv2.y, fmaf(S[10], qv2.z, fmaf(S[11], qv2.w, o_val))));
        o_val = fmaf(S[12], qv3.x, fmaf(S[13], qv3.y, fmaf(S[14], qv3.z, fmaf(S[15], qv3.w, o_val))));
        o_val += __shfl_xor_sync(0xffffffffu, o_val, 1);
        o_val += __shfl_xor_sync(0xffffffffu, o_val, 2);
        o_val += __shfl_xor_sync(0xffffffffu, o_val, 4);
        if (k_group == 0) {
            out[(size_t)t * NC_GDP_OUT_DIM + head * NC_GDP_HDV + v_idx] = f32_to_bf16(o_val);
        }

        if (state_snaps != nullptr && (t - t0) < snap_lim) {
            float* snap = state_snaps
                + (((((size_t)s * 32 + gdp_layer) * snap_stride + (t - t0)) * NC_GDP_NH + head) * NC_GDP_HDV + v_idx)
                * NC_GDP_HDK;
            float4* sn4 = reinterpret_cast<float4*>(snap);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                nc_gdp_st_cs_f4(
                    sn4 + i * 8 + k_group,
                    make_float4(S[4 * i], S[4 * i + 1], S[4 * i + 2], S[4 * i + 3]));
            }
        }
    }

    if (write_back_state) {
        float4* s_out4 = reinterpret_cast<float4*>(s_base);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            nc_gdp_st_f4_hint(
                s_out4 + i * 8 + k_group,
                make_float4(S[4 * i], S[4 * i + 1], S[4 * i + 2], S[4 * i + 3]),
                l2_pol,
                persist_l2);
        }
    }
}


extern "C" __global__ __launch_bounds__(256) void nc_gdp_ssm_commit_batch_all32(
    const float* __restrict__ state_snaps,
    float* __restrict__ ssm_slab,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ accepted_counts,
    int num_seqs,
    int snap_stride
) {
    const int head = blockIdx.x;
    const int gdp_layer = blockIdx.y;
    const int s = blockIdx.z;
    if (s >= num_seqs) return;
    const int slot = slot_ids[s];
    const int acc = accepted_counts[s];
    if (slot < 0 || acc <= 0 || acc >= snap_stride) return;

    const int head_elems = NC_GDP_HDV * NC_GDP_HDK;
    const float* src = state_snaps
        + ((((size_t)s * 32 + gdp_layer) * snap_stride + (acc - 1)) * NC_GDP_NH + head) * head_elems;
    float* dst = ssm_slab
        + (((size_t)slot * 32 + gdp_layer) * NC_GDP_NH + head) * head_elems;
    const uint4* src4 = reinterpret_cast<const uint4*>(src);
    uint4* dst4 = reinterpret_cast<uint4*>(dst);
    for (int i = threadIdx.x; i < (head_elems >> 2); i += 256) {
        dst4[i] = src4[i];
    }
}

extern "C" __global__ __launch_bounds__(256) void nc_gdp_conv_commit_batch_all32(
    const __nv_bfloat16* __restrict__ conv_snaps,
    __nv_bfloat16* __restrict__ conv_slab,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ accepted_counts,
    int num_seqs,
    int snap_stride
) {
    const int gdp_layer = blockIdx.y;
    const int s = blockIdx.z;
    if (s >= num_seqs) return;
    const int slot = slot_ids[s];
    const int acc = accepted_counts[s];
    if (slot < 0 || acc <= 0 || acc >= snap_stride) return;

    const int total_u4 = (3 * NC_GDP_CONV_DIM) >> 3;
    const int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= total_u4) return;

    const uint4* src = reinterpret_cast<const uint4*>(
        conv_snaps + (((size_t)s * 32 + gdp_layer) * snap_stride + (acc - 1)) * 3 * NC_GDP_CONV_DIM);
    uint4* dst = reinterpret_cast<uint4*>(
        conv_slab + ((size_t)slot * 32 + gdp_layer) * 3 * NC_GDP_CONV_DIM);
    dst[idx] = src[idx];
}

static constexpr int NC_GDP_DB_DIM = NC_GDP_NH * (1 + NC_GDP_HH);
static constexpr int NC_GDP_REPLAY_ROW = NC_GDP_CONV_DIM * 2 + NC_GDP_DB_DIM;

__device__ __forceinline__ uint32_t nc_gdp_pack_bf16(float lo, float hi) {
    const __nv_bfloat162 b2 = f2_to_bf162(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&b2);
}

extern "C" __global__ __launch_bounds__(256) void nc_gdp_conv_recurrence_fused(
    const __nv_bfloat16* __restrict__ qkv_gate,
    const float* __restrict__ conv_w,
    const __nv_bfloat16* __restrict__ decay_beta,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    __nv_bfloat16* __restrict__ conv_slab,
    float* __restrict__ ssm_slab,
    __nv_bfloat16* __restrict__ saved_conv_db,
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
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int v_local = tid >> 3;
    const int k_group = tid & 7;
    const int v_idx = v_half * 32 + v_local;

    const float exp_a = expf(a_log[head]);
    const float bias_h = dt_bias[head];
    const float q_scale = rsqrtf((float)NC_GDP_HDK);
    const bool persist_l2 = (num_seqs <= 4);
    const uint64_t l2_pol = nc_gdp_l2_evict_last_pol();

    __nv_bfloat16* c_st = conv_slab + ((size_t)slot * 32 + gdp_layer) * 3 * NC_GDP_CONV_DIM;

    float h0_0 = 0.0f, h0_1 = 0.0f, h0_2 = 0.0f, h0_3 = 0.0f;
    float h1_0 = 0.0f, h1_1 = 0.0f, h1_2 = 0.0f, h1_3 = 0.0f;
    float h2_0 = 0.0f, h2_1 = 0.0f, h2_2 = 0.0f, h2_3 = 0.0f;
    float4 w0_f4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 w1_f4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 w2_f4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 w3_f4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    int ch_vec = 0, ch_v = 0;

    if (tid < 128) {
        ch_vec = (warp == 3)
            ? (head * NC_GDP_HDK + (lane << 2))
            : (NC_GDP_QDIM + (head * NC_GDP_HH + warp) * NC_GDP_HDK + (lane << 2));
        w0_f4 = *reinterpret_cast<const float4*>(conv_w + 0 * NC_GDP_CONV_DIM + ch_vec);
        w1_f4 = *reinterpret_cast<const float4*>(conv_w + 1 * NC_GDP_CONV_DIM + ch_vec);
        w2_f4 = *reinterpret_cast<const float4*>(conv_w + 2 * NC_GDP_CONV_DIM + ch_vec);
        w3_f4 = *reinterpret_cast<const float4*>(conv_w + 3 * NC_GDP_CONV_DIM + ch_vec);
        const uint2 u0 = *reinterpret_cast<const uint2*>(c_st + 0 * NC_GDP_CONV_DIM + ch_vec);
        const uint2 u1 = *reinterpret_cast<const uint2*>(c_st + 1 * NC_GDP_CONV_DIM + ch_vec);
        const uint2 u2 = *reinterpret_cast<const uint2*>(c_st + 2 * NC_GDP_CONV_DIM + ch_vec);
        const float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0.x));
        const float2 b0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0.y));
        const float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1.x));
        const float2 b1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1.y));
        const float2 a2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u2.x));
        const float2 b2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u2.y));
        h0_0 = a0.x; h0_1 = a0.y; h0_2 = b0.x; h0_3 = b0.y;
        h1_0 = a1.x; h1_1 = a1.y; h1_2 = b1.x; h1_3 = b1.y;
        h2_0 = a2.x; h2_1 = a2.y; h2_2 = b2.x; h2_3 = b2.y;
    } else if (tid < 224) {
        const int tv = tid - 128;
        const int r_id = tv >> 5;
        const int vl = tv & 31;
        ch_v = NC_GDP_QDIM + NC_GDP_KDIM + (head * NC_GDP_HH + r_id) * NC_GDP_HDV + v_half * 32 + vl;
        w0_f4.x = conv_w[0 * NC_GDP_CONV_DIM + ch_v]; w1_f4.x = conv_w[1 * NC_GDP_CONV_DIM + ch_v];
        w2_f4.x = conv_w[2 * NC_GDP_CONV_DIM + ch_v]; w3_f4.x = conv_w[3 * NC_GDP_CONV_DIM + ch_v];
        h0_0 = bf16_to_f32(c_st[0 * NC_GDP_CONV_DIM + ch_v]);
        h1_0 = bf16_to_f32(c_st[1 * NC_GDP_CONV_DIM + ch_v]);
        h2_0 = bf16_to_f32(c_st[2 * NC_GDP_CONV_DIM + ch_v]);
    }

    float* s_base = ssm_slab
        + ((((size_t)slot * 32 + gdp_layer) * NC_GDP_NH + head) * NC_GDP_HDV + v_idx) * NC_GDP_HDK;
    float S[16];
    const float4* s_in4 = reinterpret_cast<const float4*>(s_base);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float4 v4 = nc_gdp_ld_f4_hint(s_in4 + i * 8 + k_group, l2_pol, persist_l2);
        S[4 * i + 0] = v4.x; S[4 * i + 1] = v4.y; S[4 * i + 2] = v4.z; S[4 * i + 3] = v4.w;
    }

    __shared__ __align__(16) float s_kq[2][4][128];
    __shared__ float s_v[2][3][32];
    __shared__ float s_gb[2][4];

    uint2 xvec_c = make_uint2(0u, 0u);
    __nv_bfloat16 xv_c = __float2bfloat16(0.0f), db_c = __float2bfloat16(0.0f);
    {
        const __nv_bfloat16* x_row0 = qkv_gate + (size_t)t0 * NC_GDP_QKV_GATE;
        const __nv_bfloat16* db_row0 = decay_beta + (size_t)t0 * NC_GDP_DB_DIM;
        if (tid < 128) {
            xvec_c = *reinterpret_cast<const uint2*>(x_row0 + ch_vec);
        } else if (tid < 224) {
            xv_c = x_row0[ch_v];
        } else if (tid == 224) {
            db_c = db_row0[head];
        } else if (tid < 228) {
            db_c = db_row0[NC_GDP_NH + head * NC_GDP_HH + (tid - 225)];
        }
    }

    for (int t = t0; t < t1; ++t) {
        const int buf = t & 1;
        const bool has_next = (t + 1 < t1);
        uint2 xvec_n = make_uint2(0u, 0u);
        __nv_bfloat16 xv_n = __float2bfloat16(0.0f), db_n = __float2bfloat16(0.0f);
        if (has_next) {
            const __nv_bfloat16* x_row_n = qkv_gate + (size_t)(t + 1) * NC_GDP_QKV_GATE;
            const __nv_bfloat16* db_row_n = decay_beta + (size_t)(t + 1) * NC_GDP_DB_DIM;
            if (tid < 128) {
                xvec_n = *reinterpret_cast<const uint2*>(x_row_n + ch_vec);
            } else if (tid < 224) {
                xv_n = x_row_n[ch_v];
            } else if (tid == 224) {
                db_n = db_row_n[head];
            } else if (tid < 228) {
                db_n = db_row_n[NC_GDP_NH + head * NC_GDP_HH + (tid - 225)];
            }
        }
        const __nv_bfloat16* db_row = decay_beta + (size_t)t * NC_GDP_DB_DIM;
        const bool save_tok = (saved_conv_db != nullptr && (t - t0) < snap_stride);
        __nv_bfloat16* sv_row = save_tok
            ? (saved_conv_db + (((size_t)s * 32 + gdp_layer) * snap_stride + (t - t0)) * NC_GDP_REPLAY_ROW)
            : nullptr;

        if (tid < 128) {
            const float2 xa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xvec_c.x));
            const float2 xb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xvec_c.y));
            const __nv_bfloat16 c0 = f32_to_bf16(silu_f(fmaf(h0_0, w0_f4.x, fmaf(h1_0, w1_f4.x, fmaf(h2_0, w2_f4.x, xa.x * w3_f4.x)))));
            const __nv_bfloat16 c1 = f32_to_bf16(silu_f(fmaf(h0_1, w0_f4.y, fmaf(h1_1, w1_f4.y, fmaf(h2_1, w2_f4.y, xa.y * w3_f4.y)))));
            const __nv_bfloat16 c2 = f32_to_bf16(silu_f(fmaf(h0_2, w0_f4.z, fmaf(h1_2, w1_f4.z, fmaf(h2_2, w2_f4.z, xb.x * w3_f4.z)))));
            const __nv_bfloat16 c3 = f32_to_bf16(silu_f(fmaf(h0_3, w0_f4.w, fmaf(h1_3, w1_f4.w, fmaf(h2_3, w2_f4.w, xb.y * w3_f4.w)))));
            h0_0 = h1_0; h1_0 = h2_0; h2_0 = xa.x;
            h0_1 = h1_1; h1_1 = h2_1; h2_1 = xa.y;
            h0_2 = h1_2; h1_2 = h2_2; h2_2 = xb.x;
            h0_3 = h1_3; h1_3 = h2_3; h2_3 = xb.y;
            if (save_tok && v_half == 0) {
                const __nv_bfloat162 o0 = __halves2bfloat162(c0, c1);
                const __nv_bfloat162 o1 = __halves2bfloat162(c2, c3);
                *reinterpret_cast<uint2*>(sv_row + ch_vec) = make_uint2(
                    *reinterpret_cast<const uint32_t*>(&o0),
                    *reinterpret_cast<const uint32_t*>(&o1));
                *reinterpret_cast<uint2*>(sv_row + NC_GDP_CONV_DIM + ch_vec) = xvec_c;
            }
            const float f0 = bf16_to_f32(c0), f1 = bf16_to_f32(c1);
            const float f2 = bf16_to_f32(c2), f3 = bf16_to_f32(c3);
            const float ss = warp_reduce_sum_all(fmaf(f0, f0, fmaf(f1, f1, fmaf(f2, f2, f3 * f3))));
            const float nm = rsqrtf(ss + 1e-6f) * ((warp == 3) ? q_scale : 1.0f);
            *reinterpret_cast<float4*>(&s_kq[buf][warp][lane << 2]) =
                make_float4(f0 * nm, f1 * nm, f2 * nm, f3 * nm);
        } else if (tid < 224) {
            const int tv = tid - 128;
            const int r_id = tv >> 5;
            const int vl = tv & 31;
            const float xv = bf16_to_f32(xv_c);
            const __nv_bfloat16 v_bf = f32_to_bf16(silu_f(fmaf(h0_0, w0_f4.x, fmaf(h1_0, w1_f4.x, fmaf(h2_0, w2_f4.x, xv * w3_f4.x)))));
            h0_0 = h1_0; h1_0 = h2_0; h2_0 = xv;
            if (save_tok) {
                sv_row[ch_v] = v_bf;
                sv_row[NC_GDP_CONV_DIM + ch_v] = xv_c;
            }
            s_v[buf][r_id][vl] = bf16_to_f32(v_bf);
        } else {
            if (tid == 224) {
                const float d_in = bf16_to_f32(db_c) + bias_h;
                const float sp = (d_in <= 20.0f) ? log1pf(expf(d_in)) : d_in;
                s_gb[buf][0] = expf(-exp_a * sp);
            } else if (tid < 228) {
                s_gb[buf][tid - 224] = sigmoid_f(bf16_to_f32(db_c));
            }
            if (save_tok && v_half == 0 && head == 0) {
                const int db_i = tid - 224;
                for (int j = db_i; j < NC_GDP_DB_DIM; j += 32) {
                    sv_row[NC_GDP_CONV_DIM * 2 + j] = db_row[j];
                }
            }
        }
        __syncthreads();

        const float g = s_gb[buf][0];
        #pragma unroll
        for (int i = 0; i < 16; ++i) S[i] *= g;

        #pragma unroll
        for (int r = 0; r < NC_GDP_HH; ++r) {
            const float4 kv0 = *reinterpret_cast<const float4*>(&s_kq[buf][r][(0 * 8 + k_group) * 4]);
            const float4 kv1 = *reinterpret_cast<const float4*>(&s_kq[buf][r][(1 * 8 + k_group) * 4]);
            const float4 kv2 = *reinterpret_cast<const float4*>(&s_kq[buf][r][(2 * 8 + k_group) * 4]);
            const float4 kv3 = *reinterpret_cast<const float4*>(&s_kq[buf][r][(3 * 8 + k_group) * 4]);

            float dot = fmaf(S[0], kv0.x, fmaf(S[1], kv0.y, fmaf(S[2], kv0.z, S[3] * kv0.w)));
            dot = fmaf(S[4], kv1.x, fmaf(S[5], kv1.y, fmaf(S[6], kv1.z, fmaf(S[7], kv1.w, dot))));
            dot = fmaf(S[8], kv2.x, fmaf(S[9], kv2.y, fmaf(S[10], kv2.z, fmaf(S[11], kv2.w, dot))));
            dot = fmaf(S[12], kv3.x, fmaf(S[13], kv3.y, fmaf(S[14], kv3.z, fmaf(S[15], kv3.w, dot))));
            dot += __shfl_xor_sync(0xffffffffu, dot, 1);
            dot += __shfl_xor_sync(0xffffffffu, dot, 2);
            dot += __shfl_xor_sync(0xffffffffu, dot, 4);

            const float beta_r = s_gb[buf][1 + r];
            const float delta = beta_r * (s_v[buf][r][v_local] - dot);
            S[0] = fmaf(delta, kv0.x, S[0]); S[1] = fmaf(delta, kv0.y, S[1]);
            S[2] = fmaf(delta, kv0.z, S[2]); S[3] = fmaf(delta, kv0.w, S[3]);
            S[4] = fmaf(delta, kv1.x, S[4]); S[5] = fmaf(delta, kv1.y, S[5]);
            S[6] = fmaf(delta, kv1.z, S[6]); S[7] = fmaf(delta, kv1.w, S[7]);
            S[8] = fmaf(delta, kv2.x, S[8]); S[9] = fmaf(delta, kv2.y, S[9]);
            S[10] = fmaf(delta, kv2.z, S[10]); S[11] = fmaf(delta, kv2.w, S[11]);
            S[12] = fmaf(delta, kv3.x, S[12]); S[13] = fmaf(delta, kv3.y, S[13]);
            S[14] = fmaf(delta, kv3.z, S[14]); S[15] = fmaf(delta, kv3.w, S[15]);
        }

        const float4 qv0 = *reinterpret_cast<const float4*>(&s_kq[buf][3][(0 * 8 + k_group) * 4]);
        const float4 qv1 = *reinterpret_cast<const float4*>(&s_kq[buf][3][(1 * 8 + k_group) * 4]);
        const float4 qv2 = *reinterpret_cast<const float4*>(&s_kq[buf][3][(2 * 8 + k_group) * 4]);
        const float4 qv3 = *reinterpret_cast<const float4*>(&s_kq[buf][3][(3 * 8 + k_group) * 4]);
        float o_val = fmaf(S[0], qv0.x, fmaf(S[1], qv0.y, fmaf(S[2], qv0.z, S[3] * qv0.w)));
        o_val = fmaf(S[4], qv1.x, fmaf(S[5], qv1.y, fmaf(S[6], qv1.z, fmaf(S[7], qv1.w, o_val))));
        o_val = fmaf(S[8], qv2.x, fmaf(S[9], qv2.y, fmaf(S[10], qv2.z, fmaf(S[11], qv2.w, o_val))));
        o_val = fmaf(S[12], qv3.x, fmaf(S[13], qv3.y, fmaf(S[14], qv3.z, fmaf(S[15], qv3.w, o_val))));
        o_val += __shfl_xor_sync(0xffffffffu, o_val, 1);
        o_val += __shfl_xor_sync(0xffffffffu, o_val, 2);
        o_val += __shfl_xor_sync(0xffffffffu, o_val, 4);
        if (k_group == 0) {
            out[(size_t)t * NC_GDP_OUT_DIM + head * NC_GDP_HDV + v_idx] = f32_to_bf16(o_val);
        }
        xvec_c = xvec_n; xv_c = xv_n; db_c = db_n;
    }

    if (write_back_state) {
        if (tid < 128 && v_half == 0) {
            *reinterpret_cast<uint2*>(c_st + 0 * NC_GDP_CONV_DIM + ch_vec) =
                make_uint2(nc_gdp_pack_bf16(h0_0, h0_1), nc_gdp_pack_bf16(h0_2, h0_3));
            *reinterpret_cast<uint2*>(c_st + 1 * NC_GDP_CONV_DIM + ch_vec) =
                make_uint2(nc_gdp_pack_bf16(h1_0, h1_1), nc_gdp_pack_bf16(h1_2, h1_3));
            *reinterpret_cast<uint2*>(c_st + 2 * NC_GDP_CONV_DIM + ch_vec) =
                make_uint2(nc_gdp_pack_bf16(h2_0, h2_1), nc_gdp_pack_bf16(h2_2, h2_3));
        } else if (tid >= 128 && tid < 224) {
            c_st[0 * NC_GDP_CONV_DIM + ch_v] = f32_to_bf16(h0_0);
            c_st[1 * NC_GDP_CONV_DIM + ch_v] = f32_to_bf16(h1_0);
            c_st[2 * NC_GDP_CONV_DIM + ch_v] = f32_to_bf16(h2_0);
        }
        float4* s_out4 = reinterpret_cast<float4*>(s_base);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            nc_gdp_st_f4_hint(
                s_out4 + i * 8 + k_group,
                make_float4(S[4 * i], S[4 * i + 1], S[4 * i + 2], S[4 * i + 3]),
                l2_pol,
                persist_l2);
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void nc_gdp_conv_recurrence_fused_v4(
    const __nv_bfloat16* __restrict__ qkv_gate,
    const float* __restrict__ conv_w,
    const __nv_bfloat16* __restrict__ decay_beta,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    __nv_bfloat16* __restrict__ conv_slab,
    float* __restrict__ ssm_slab,
    __nv_bfloat16* __restrict__ saved_conv_db,
    __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ seq_starts,
    const int32_t* __restrict__ slot_ids,
    int gdp_layer,
    int num_seqs,
    int snap_stride,
    int write_back_state
) {
    const int head = blockIdx.x >> 2;
    const int v_q = blockIdx.x & 3;
    const int s = blockIdx.y;
    if (s >= num_seqs || head >= NC_GDP_NH) return;

    const int slot = slot_ids[s];
    const int t0 = seq_starts[s];
    const int t1 = seq_starts[s + 1];
    if (slot < 0 || t0 >= t1) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int v_local = tid >> 3;
    const int k_group = tid & 7;
    const int v_idx = v_q * 16 + v_local;

    const float exp_a = expf(a_log[head]);
    const float bias_h = dt_bias[head];
    const float q_scale = rsqrtf((float)NC_GDP_HDK);
    const bool persist_l2 = (num_seqs <= 4);
    const uint64_t l2_pol = nc_gdp_l2_evict_last_pol();

    __nv_bfloat16* c_st = conv_slab + ((size_t)slot * 32 + gdp_layer) * 3 * NC_GDP_CONV_DIM;

    __shared__ __align__(16) float s_kq[2][4][128];
    __shared__ float s_v[2][3][16];
    __shared__ float s_gb[2][4];
    __shared__ __align__(16) float4 s_cw[4][128];
    __shared__ float s_cw_v[4][48];

    float h0_0 = 0.0f, h0_1 = 0.0f, h0_2 = 0.0f, h0_3 = 0.0f;
    float h1_0 = 0.0f, h1_1 = 0.0f, h1_2 = 0.0f, h1_3 = 0.0f;
    float h2_0 = 0.0f, h2_1 = 0.0f, h2_2 = 0.0f, h2_3 = 0.0f;
    int ch_vec = 0, ch_v = 0;

    if (tid < 128) {
        ch_vec = (warp == 3)
            ? (head * NC_GDP_HDK + (lane << 2))
            : (NC_GDP_QDIM + (head * NC_GDP_HH + warp) * NC_GDP_HDK + (lane << 2));
        s_cw[0][tid] = *reinterpret_cast<const float4*>(conv_w + 0 * NC_GDP_CONV_DIM + ch_vec);
        s_cw[1][tid] = *reinterpret_cast<const float4*>(conv_w + 1 * NC_GDP_CONV_DIM + ch_vec);
        s_cw[2][tid] = *reinterpret_cast<const float4*>(conv_w + 2 * NC_GDP_CONV_DIM + ch_vec);
        s_cw[3][tid] = *reinterpret_cast<const float4*>(conv_w + 3 * NC_GDP_CONV_DIM + ch_vec);
        const uint2 u0 = *reinterpret_cast<const uint2*>(c_st + 0 * NC_GDP_CONV_DIM + ch_vec);
        const uint2 u1 = *reinterpret_cast<const uint2*>(c_st + 1 * NC_GDP_CONV_DIM + ch_vec);
        const uint2 u2 = *reinterpret_cast<const uint2*>(c_st + 2 * NC_GDP_CONV_DIM + ch_vec);
        const float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0.x));
        const float2 b0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0.y));
        const float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1.x));
        const float2 b1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1.y));
        const float2 a2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u2.x));
        const float2 b2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u2.y));
        h0_0 = a0.x; h0_1 = a0.y; h0_2 = b0.x; h0_3 = b0.y;
        h1_0 = a1.x; h1_1 = a1.y; h1_2 = b1.x; h1_3 = b1.y;
        h2_0 = a2.x; h2_1 = a2.y; h2_2 = b2.x; h2_3 = b2.y;
    } else if (tid < 176) {
        const int tv = tid - 128;
        const int r_id = tv >> 4;
        const int vl = tv & 15;
        ch_v = NC_GDP_QDIM + NC_GDP_KDIM + (head * NC_GDP_HH + r_id) * NC_GDP_HDV + v_q * 16 + vl;
        s_cw_v[0][tv] = conv_w[0 * NC_GDP_CONV_DIM + ch_v];
        s_cw_v[1][tv] = conv_w[1 * NC_GDP_CONV_DIM + ch_v];
        s_cw_v[2][tv] = conv_w[2 * NC_GDP_CONV_DIM + ch_v];
        s_cw_v[3][tv] = conv_w[3 * NC_GDP_CONV_DIM + ch_v];
        h0_0 = bf16_to_f32(c_st[0 * NC_GDP_CONV_DIM + ch_v]);
        h1_0 = bf16_to_f32(c_st[1 * NC_GDP_CONV_DIM + ch_v]);
        h2_0 = bf16_to_f32(c_st[2 * NC_GDP_CONV_DIM + ch_v]);
    }

    float* s_base = (tid < 128)
        ? (ssm_slab + ((((size_t)slot * 32 + gdp_layer) * NC_GDP_NH + head) * NC_GDP_HDV + v_idx) * NC_GDP_HDK)
        : nullptr;
    float S[16];
    if (tid < 128) {
        const float4* s_in4 = reinterpret_cast<const float4*>(s_base);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 v4 = nc_gdp_ld_f4_hint(s_in4 + i * 8 + k_group, l2_pol, persist_l2);
            S[4 * i + 0] = v4.x; S[4 * i + 1] = v4.y; S[4 * i + 2] = v4.z; S[4 * i + 3] = v4.w;
        }
    }

    uint2 xvec_c = make_uint2(0u, 0u);
    __nv_bfloat16 xv_c = __float2bfloat16(0.0f), db_c = __float2bfloat16(0.0f);
    {
        const __nv_bfloat16* x_row0 = qkv_gate + (size_t)t0 * NC_GDP_QKV_GATE;
        const __nv_bfloat16* db_row0 = decay_beta + (size_t)t0 * NC_GDP_DB_DIM;
        if (tid < 128) {
            xvec_c = *reinterpret_cast<const uint2*>(x_row0 + ch_vec);
        } else if (tid < 176) {
            xv_c = x_row0[ch_v];
        } else if (tid == 224) {
            db_c = db_row0[head];
        } else if (tid > 224 && tid < 228) {
            db_c = db_row0[NC_GDP_NH + head * NC_GDP_HH + (tid - 225)];
        }
    }

    for (int t = t0; t < t1; ++t) {
        const int buf = t & 1;
        const bool has_next = (t + 1 < t1);
        uint2 xvec_n = make_uint2(0u, 0u);
        __nv_bfloat16 xv_n = __float2bfloat16(0.0f), db_n = __float2bfloat16(0.0f);
        if (has_next) {
            const __nv_bfloat16* x_row_n = qkv_gate + (size_t)(t + 1) * NC_GDP_QKV_GATE;
            const __nv_bfloat16* db_row_n = decay_beta + (size_t)(t + 1) * NC_GDP_DB_DIM;
            if (tid < 128) {
                xvec_n = *reinterpret_cast<const uint2*>(x_row_n + ch_vec);
            } else if (tid < 176) {
                xv_n = x_row_n[ch_v];
            } else if (tid == 224) {
                db_n = db_row_n[head];
            } else if (tid > 224 && tid < 228) {
                db_n = db_row_n[NC_GDP_NH + head * NC_GDP_HH + (tid - 225)];
            }
        }
        const __nv_bfloat16* db_row = decay_beta + (size_t)t * NC_GDP_DB_DIM;
        const bool save_tok = (saved_conv_db != nullptr && (t - t0) < snap_stride);
        __nv_bfloat16* sv_row = save_tok
            ? (saved_conv_db + (((size_t)s * 32 + gdp_layer) * snap_stride + (t - t0)) * NC_GDP_REPLAY_ROW)
            : nullptr;

        if (tid < 128) {
            const float2 xa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xvec_c.x));
            const float2 xb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xvec_c.y));
            const float4 w0_f4 = s_cw[0][tid];
            const float4 w1_f4 = s_cw[1][tid];
            const float4 w2_f4 = s_cw[2][tid];
            const float4 w3_f4 = s_cw[3][tid];
            const __nv_bfloat16 c0 = f32_to_bf16(silu_f(fmaf(h0_0, w0_f4.x, fmaf(h1_0, w1_f4.x, fmaf(h2_0, w2_f4.x, xa.x * w3_f4.x)))));
            const __nv_bfloat16 c1 = f32_to_bf16(silu_f(fmaf(h0_1, w0_f4.y, fmaf(h1_1, w1_f4.y, fmaf(h2_1, w2_f4.y, xa.y * w3_f4.y)))));
            const __nv_bfloat16 c2 = f32_to_bf16(silu_f(fmaf(h0_2, w0_f4.z, fmaf(h1_2, w1_f4.z, fmaf(h2_2, w2_f4.z, xb.x * w3_f4.z)))));
            const __nv_bfloat16 c3 = f32_to_bf16(silu_f(fmaf(h0_3, w0_f4.w, fmaf(h1_3, w1_f4.w, fmaf(h2_3, w2_f4.w, xb.y * w3_f4.w)))));
            h0_0 = h1_0; h1_0 = h2_0; h2_0 = xa.x;
            h0_1 = h1_1; h1_1 = h2_1; h2_1 = xa.y;
            h0_2 = h1_2; h1_2 = h2_2; h2_2 = xb.x;
            h0_3 = h1_3; h1_3 = h2_3; h2_3 = xb.y;
            if (save_tok && v_q == 0) {
                const __nv_bfloat162 o0 = __halves2bfloat162(c0, c1);
                const __nv_bfloat162 o1 = __halves2bfloat162(c2, c3);
                *reinterpret_cast<uint2*>(sv_row + ch_vec) = make_uint2(
                    *reinterpret_cast<const uint32_t*>(&o0),
                    *reinterpret_cast<const uint32_t*>(&o1));
                *reinterpret_cast<uint2*>(sv_row + NC_GDP_CONV_DIM + ch_vec) = xvec_c;
            }
            const float f0 = bf16_to_f32(c0), f1 = bf16_to_f32(c1);
            const float f2 = bf16_to_f32(c2), f3 = bf16_to_f32(c3);
            const float ss = warp_reduce_sum_all(fmaf(f0, f0, fmaf(f1, f1, fmaf(f2, f2, f3 * f3))));
            const float nm = rsqrtf(ss + 1e-6f) * ((warp == 3) ? q_scale : 1.0f);
            *reinterpret_cast<float4*>(&s_kq[buf][warp][lane << 2]) =
                make_float4(f0 * nm, f1 * nm, f2 * nm, f3 * nm);
        } else if (tid < 176) {
            const int tv = tid - 128;
            const int r_id = tv >> 4;
            const int vl = tv & 15;
            const float xv = bf16_to_f32(xv_c);
            const __nv_bfloat16 v_bf = f32_to_bf16(silu_f(fmaf(
                h0_0, s_cw_v[0][tv], fmaf(h1_0, s_cw_v[1][tv], fmaf(h2_0, s_cw_v[2][tv], xv * s_cw_v[3][tv])))));
            h0_0 = h1_0; h1_0 = h2_0; h2_0 = xv;
            if (save_tok) {
                sv_row[ch_v] = v_bf;
                sv_row[NC_GDP_CONV_DIM + ch_v] = xv_c;
            }
            s_v[buf][r_id][vl] = bf16_to_f32(v_bf);
        } else if (tid >= 224) {
            if (tid == 224) {
                const float d_in = bf16_to_f32(db_c) + bias_h;
                const float sp = (d_in <= 20.0f) ? log1pf(expf(d_in)) : d_in;
                s_gb[buf][0] = expf(-exp_a * sp);
            } else if (tid < 228) {
                s_gb[buf][tid - 224] = sigmoid_f(bf16_to_f32(db_c));
            }
            if (save_tok && v_q == 0 && head == 0) {
                const int db_i = tid - 224;
                for (int j = db_i; j < NC_GDP_DB_DIM; j += 32) {
                    sv_row[NC_GDP_CONV_DIM * 2 + j] = db_row[j];
                }
            }
        }
        __syncthreads();

        if (tid < 128) {
            const float g = s_gb[buf][0];
            #pragma unroll
            for (int i = 0; i < 16; ++i) S[i] *= g;

            #pragma unroll
            for (int r = 0; r < NC_GDP_HH; ++r) {
                const float4 kv0 = *reinterpret_cast<const float4*>(&s_kq[buf][r][(0 * 8 + k_group) * 4]);
                const float4 kv1 = *reinterpret_cast<const float4*>(&s_kq[buf][r][(1 * 8 + k_group) * 4]);
                const float4 kv2 = *reinterpret_cast<const float4*>(&s_kq[buf][r][(2 * 8 + k_group) * 4]);
                const float4 kv3 = *reinterpret_cast<const float4*>(&s_kq[buf][r][(3 * 8 + k_group) * 4]);

                float dot = fmaf(S[0], kv0.x, fmaf(S[1], kv0.y, fmaf(S[2], kv0.z, S[3] * kv0.w)));
                dot = fmaf(S[4], kv1.x, fmaf(S[5], kv1.y, fmaf(S[6], kv1.z, fmaf(S[7], kv1.w, dot))));
                dot = fmaf(S[8], kv2.x, fmaf(S[9], kv2.y, fmaf(S[10], kv2.z, fmaf(S[11], kv2.w, dot))));
                dot = fmaf(S[12], kv3.x, fmaf(S[13], kv3.y, fmaf(S[14], kv3.z, fmaf(S[15], kv3.w, dot))));
                dot += __shfl_xor_sync(0xffffffffu, dot, 1);
                dot += __shfl_xor_sync(0xffffffffu, dot, 2);
                dot += __shfl_xor_sync(0xffffffffu, dot, 4);

                const float delta = s_gb[buf][1 + r] * (s_v[buf][r][v_local] - dot);
                S[0] = fmaf(delta, kv0.x, S[0]); S[1] = fmaf(delta, kv0.y, S[1]);
                S[2] = fmaf(delta, kv0.z, S[2]); S[3] = fmaf(delta, kv0.w, S[3]);
                S[4] = fmaf(delta, kv1.x, S[4]); S[5] = fmaf(delta, kv1.y, S[5]);
                S[6] = fmaf(delta, kv1.z, S[6]); S[7] = fmaf(delta, kv1.w, S[7]);
                S[8] = fmaf(delta, kv2.x, S[8]); S[9] = fmaf(delta, kv2.y, S[9]);
                S[10] = fmaf(delta, kv2.z, S[10]); S[11] = fmaf(delta, kv2.w, S[11]);
                S[12] = fmaf(delta, kv3.x, S[12]); S[13] = fmaf(delta, kv3.y, S[13]);
                S[14] = fmaf(delta, kv3.z, S[14]); S[15] = fmaf(delta, kv3.w, S[15]);
            }

            const float4 qv0 = *reinterpret_cast<const float4*>(&s_kq[buf][3][(0 * 8 + k_group) * 4]);
            const float4 qv1 = *reinterpret_cast<const float4*>(&s_kq[buf][3][(1 * 8 + k_group) * 4]);
            const float4 qv2 = *reinterpret_cast<const float4*>(&s_kq[buf][3][(2 * 8 + k_group) * 4]);
            const float4 qv3 = *reinterpret_cast<const float4*>(&s_kq[buf][3][(3 * 8 + k_group) * 4]);
            float o_val = fmaf(S[0], qv0.x, fmaf(S[1], qv0.y, fmaf(S[2], qv0.z, S[3] * qv0.w)));
            o_val = fmaf(S[4], qv1.x, fmaf(S[5], qv1.y, fmaf(S[6], qv1.z, fmaf(S[7], qv1.w, o_val))));
            o_val = fmaf(S[8], qv2.x, fmaf(S[9], qv2.y, fmaf(S[10], qv2.z, fmaf(S[11], qv2.w, o_val))));
            o_val = fmaf(S[12], qv3.x, fmaf(S[13], qv3.y, fmaf(S[14], qv3.z, fmaf(S[15], qv3.w, o_val))));
            o_val += __shfl_xor_sync(0xffffffffu, o_val, 1);
            o_val += __shfl_xor_sync(0xffffffffu, o_val, 2);
            o_val += __shfl_xor_sync(0xffffffffu, o_val, 4);
            if (k_group == 0) {
                out[(size_t)t * NC_GDP_OUT_DIM + head * NC_GDP_HDV + v_idx] = f32_to_bf16(o_val);
            }
        }
        xvec_c = xvec_n; xv_c = xv_n; db_c = db_n;
    }

    if (write_back_state) {
        if (tid < 128) {
            if (v_q == 0) {
                *reinterpret_cast<uint2*>(c_st + 0 * NC_GDP_CONV_DIM + ch_vec) =
                    make_uint2(nc_gdp_pack_bf16(h0_0, h0_1), nc_gdp_pack_bf16(h0_2, h0_3));
                *reinterpret_cast<uint2*>(c_st + 1 * NC_GDP_CONV_DIM + ch_vec) =
                    make_uint2(nc_gdp_pack_bf16(h1_0, h1_1), nc_gdp_pack_bf16(h1_2, h1_3));
                *reinterpret_cast<uint2*>(c_st + 2 * NC_GDP_CONV_DIM + ch_vec) =
                    make_uint2(nc_gdp_pack_bf16(h2_0, h2_1), nc_gdp_pack_bf16(h2_2, h2_3));
            }
            float4* s_out4 = reinterpret_cast<float4*>(s_base);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                nc_gdp_st_f4_hint(
                    s_out4 + i * 8 + k_group,
                    make_float4(S[4 * i], S[4 * i + 1], S[4 * i + 2], S[4 * i + 3]),
                    l2_pol,
                    persist_l2);
            }
        } else if (tid < 176) {
            c_st[0 * NC_GDP_CONV_DIM + ch_v] = f32_to_bf16(h0_0);
            c_st[1 * NC_GDP_CONV_DIM + ch_v] = f32_to_bf16(h1_0);
            c_st[2 * NC_GDP_CONV_DIM + ch_v] = f32_to_bf16(h2_0);
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void nc_gdp_conv_recurrence_fused_v4_bf16state(
    const __nv_bfloat16* __restrict__ qkv_gate,
    const float* __restrict__ conv_w,
    const __nv_bfloat16* __restrict__ decay_beta,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    __nv_bfloat16* __restrict__ conv_slab,
    __nv_bfloat16* __restrict__ ssm_slab_bf16,
    __nv_bfloat16* __restrict__ saved_conv_db,
    __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ seq_starts,
    const int32_t* __restrict__ slot_ids,
    int gdp_layer,
    int num_seqs,
    int snap_stride,
    int write_back_state
) {
    const int head = blockIdx.x >> 2;
    const int v_q = blockIdx.x & 3;
    const int s = blockIdx.y;
    if (s >= num_seqs || head >= NC_GDP_NH) return;

    const int slot = slot_ids[s];
    const int t0 = seq_starts[s];
    const int t1 = seq_starts[s + 1];
    if (slot < 0 || t0 >= t1) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int v_local = tid >> 3;
    const int k_group = tid & 7;
    const int v_idx = v_q * 16 + v_local;

    const float exp_a = expf(a_log[head]);
    const float bias_h = dt_bias[head];
    const float q_scale = rsqrtf((float)NC_GDP_HDK);
    const bool persist_l2 = (num_seqs <= 4);
    const uint64_t l2_pol = nc_gdp_l2_evict_last_pol();

    __nv_bfloat16* c_st = conv_slab + ((size_t)slot * 32 + gdp_layer) * 3 * NC_GDP_CONV_DIM;

    __shared__ __align__(16) float s_kq[2][4][128];
    __shared__ float s_v[2][3][16];
    __shared__ float s_gb[2][4];
    __shared__ __align__(16) float4 s_cw[4][128];
    __shared__ float s_cw_v[4][48];

    float h0_0 = 0.0f, h0_1 = 0.0f, h0_2 = 0.0f, h0_3 = 0.0f;
    float h1_0 = 0.0f, h1_1 = 0.0f, h1_2 = 0.0f, h1_3 = 0.0f;
    float h2_0 = 0.0f, h2_1 = 0.0f, h2_2 = 0.0f, h2_3 = 0.0f;
    int ch_vec = 0, ch_v = 0;

    if (tid < 128) {
        ch_vec = (warp == 3)
            ? (head * NC_GDP_HDK + (lane << 2))
            : (NC_GDP_QDIM + (head * NC_GDP_HH + warp) * NC_GDP_HDK + (lane << 2));
        s_cw[0][tid] = *reinterpret_cast<const float4*>(conv_w + 0 * NC_GDP_CONV_DIM + ch_vec);
        s_cw[1][tid] = *reinterpret_cast<const float4*>(conv_w + 1 * NC_GDP_CONV_DIM + ch_vec);
        s_cw[2][tid] = *reinterpret_cast<const float4*>(conv_w + 2 * NC_GDP_CONV_DIM + ch_vec);
        s_cw[3][tid] = *reinterpret_cast<const float4*>(conv_w + 3 * NC_GDP_CONV_DIM + ch_vec);
        const uint2 u0 = *reinterpret_cast<const uint2*>(c_st + 0 * NC_GDP_CONV_DIM + ch_vec);
        const uint2 u1 = *reinterpret_cast<const uint2*>(c_st + 1 * NC_GDP_CONV_DIM + ch_vec);
        const uint2 u2 = *reinterpret_cast<const uint2*>(c_st + 2 * NC_GDP_CONV_DIM + ch_vec);
        const float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0.x));
        const float2 b0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0.y));
        const float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1.x));
        const float2 b1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1.y));
        const float2 a2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u2.x));
        const float2 b2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u2.y));
        h0_0 = a0.x; h0_1 = a0.y; h0_2 = b0.x; h0_3 = b0.y;
        h1_0 = a1.x; h1_1 = a1.y; h1_2 = b1.x; h1_3 = b1.y;
        h2_0 = a2.x; h2_1 = a2.y; h2_2 = b2.x; h2_3 = b2.y;
    } else if (tid < 176) {
        const int tv = tid - 128;
        const int r_id = tv >> 4;
        const int vl = tv & 15;
        ch_v = NC_GDP_QDIM + NC_GDP_KDIM + (head * NC_GDP_HH + r_id) * NC_GDP_HDV + v_q * 16 + vl;
        s_cw_v[0][tv] = conv_w[0 * NC_GDP_CONV_DIM + ch_v];
        s_cw_v[1][tv] = conv_w[1 * NC_GDP_CONV_DIM + ch_v];
        s_cw_v[2][tv] = conv_w[2 * NC_GDP_CONV_DIM + ch_v];
        s_cw_v[3][tv] = conv_w[3 * NC_GDP_CONV_DIM + ch_v];
        h0_0 = bf16_to_f32(c_st[0 * NC_GDP_CONV_DIM + ch_v]);
        h1_0 = bf16_to_f32(c_st[1 * NC_GDP_CONV_DIM + ch_v]);
        h2_0 = bf16_to_f32(c_st[2 * NC_GDP_CONV_DIM + ch_v]);
    }

    __nv_bfloat16* s_base = (tid < 128)
        ? (ssm_slab_bf16 + ((((size_t)slot * 32 + gdp_layer) * NC_GDP_NH + head) * NC_GDP_HDV + v_idx) * NC_GDP_HDK)
        : nullptr;
    float S[16];
    if (tid < 128) {
        const uint4* s_in4 = reinterpret_cast<const uint4*>(s_base);
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            uint4 v4;
            const uint4* ptr = s_in4 + i * 8 + k_group;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
            if (persist_l2) {
                asm volatile("ld.global.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                             : "=r"(v4.x), "=r"(v4.y), "=r"(v4.z), "=r"(v4.w)
                             : "l"(ptr), "l"(l2_pol));
            } else {
                v4 = *ptr;
            }
#else
            v4 = *ptr;
#endif
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v4);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f = bf162_to_f2(b2[j]);
                S[8 * i + 2 * j + 0] = f.x;
                S[8 * i + 2 * j + 1] = f.y;
            }
        }
    }

    uint2 xvec_c = make_uint2(0u, 0u);
    __nv_bfloat16 xv_c = __float2bfloat16(0.0f), db_c = __float2bfloat16(0.0f);
    {
        const __nv_bfloat16* x_row0 = qkv_gate + (size_t)t0 * NC_GDP_QKV_GATE;
        const __nv_bfloat16* db_row0 = decay_beta + (size_t)t0 * NC_GDP_DB_DIM;
        if (tid < 128) {
            xvec_c = *reinterpret_cast<const uint2*>(x_row0 + ch_vec);
        } else if (tid < 176) {
            xv_c = x_row0[ch_v];
        } else if (tid == 224) {
            db_c = db_row0[head];
        } else if (tid > 224 && tid < 228) {
            db_c = db_row0[NC_GDP_NH + head * NC_GDP_HH + (tid - 225)];
        }
    }

    for (int t = t0; t < t1; ++t) {
        const int buf = t & 1;
        const bool has_next = (t + 1 < t1);
        uint2 xvec_n = make_uint2(0u, 0u);
        __nv_bfloat16 xv_n = __float2bfloat16(0.0f), db_n = __float2bfloat16(0.0f);
        if (has_next) {
            const __nv_bfloat16* x_row_n = qkv_gate + (size_t)(t + 1) * NC_GDP_QKV_GATE;
            const __nv_bfloat16* db_row_n = decay_beta + (size_t)(t + 1) * NC_GDP_DB_DIM;
            if (tid < 128) {
                xvec_n = *reinterpret_cast<const uint2*>(x_row_n + ch_vec);
            } else if (tid < 176) {
                xv_n = x_row_n[ch_v];
            } else if (tid == 224) {
                db_n = db_row_n[head];
            } else if (tid > 224 && tid < 228) {
                db_n = db_row_n[NC_GDP_NH + head * NC_GDP_HH + (tid - 225)];
            }
        }
        const __nv_bfloat16* db_row = decay_beta + (size_t)t * NC_GDP_DB_DIM;
        const bool save_tok = (saved_conv_db != nullptr && (t - t0) < snap_stride);
        __nv_bfloat16* sv_row = save_tok
            ? (saved_conv_db + (((size_t)s * 32 + gdp_layer) * snap_stride + (t - t0)) * NC_GDP_REPLAY_ROW)
            : nullptr;

        if (tid < 128) {
            const float2 xa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xvec_c.x));
            const float2 xb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xvec_c.y));
            const float4 w0_f4 = s_cw[0][tid];
            const float4 w1_f4 = s_cw[1][tid];
            const float4 w2_f4 = s_cw[2][tid];
            const float4 w3_f4 = s_cw[3][tid];
            const __nv_bfloat16 c0 = f32_to_bf16(silu_f(fmaf(h0_0, w0_f4.x, fmaf(h1_0, w1_f4.x, fmaf(h2_0, w2_f4.x, xa.x * w3_f4.x)))));
            const __nv_bfloat16 c1 = f32_to_bf16(silu_f(fmaf(h0_1, w0_f4.y, fmaf(h1_1, w1_f4.y, fmaf(h2_1, w2_f4.y, xa.y * w3_f4.y)))));
            const __nv_bfloat16 c2 = f32_to_bf16(silu_f(fmaf(h0_2, w0_f4.z, fmaf(h1_2, w1_f4.z, fmaf(h2_2, w2_f4.z, xb.x * w3_f4.z)))));
            const __nv_bfloat16 c3 = f32_to_bf16(silu_f(fmaf(h0_3, w0_f4.w, fmaf(h1_3, w1_f4.w, fmaf(h2_3, w2_f4.w, xb.y * w3_f4.w)))));
            h0_0 = h1_0; h1_0 = h2_0; h2_0 = xa.x;
            h0_1 = h1_1; h1_1 = h2_1; h2_1 = xa.y;
            h0_2 = h1_2; h1_2 = h2_2; h2_2 = xb.x;
            h0_3 = h1_3; h1_3 = h2_3; h2_3 = xb.y;
            if (save_tok && v_q == 0) {
                const __nv_bfloat162 o0 = __halves2bfloat162(c0, c1);
                const __nv_bfloat162 o1 = __halves2bfloat162(c2, c3);
                *reinterpret_cast<uint2*>(sv_row + ch_vec) = make_uint2(
                    *reinterpret_cast<const uint32_t*>(&o0),
                    *reinterpret_cast<const uint32_t*>(&o1));
                *reinterpret_cast<uint2*>(sv_row + NC_GDP_CONV_DIM + ch_vec) = xvec_c;
            }
            const float f0 = bf16_to_f32(c0), f1 = bf16_to_f32(c1);
            const float f2 = bf16_to_f32(c2), f3 = bf16_to_f32(c3);
            const float ss = warp_reduce_sum_all(fmaf(f0, f0, fmaf(f1, f1, fmaf(f2, f2, f3 * f3))));
            const float nm = rsqrtf(ss + 1e-6f) * ((warp == 3) ? q_scale : 1.0f);
            *reinterpret_cast<float4*>(&s_kq[buf][warp][lane << 2]) =
                make_float4(f0 * nm, f1 * nm, f2 * nm, f3 * nm);
        } else if (tid < 176) {
            const int tv = tid - 128;
            const int r_id = tv >> 4;
            const int vl = tv & 15;
            const float xv = bf16_to_f32(xv_c);
            const __nv_bfloat16 v_bf = f32_to_bf16(silu_f(fmaf(
                h0_0, s_cw_v[0][tv], fmaf(h1_0, s_cw_v[1][tv], fmaf(h2_0, s_cw_v[2][tv], xv * s_cw_v[3][tv])))));
            h0_0 = h1_0; h1_0 = h2_0; h2_0 = xv;
            if (save_tok) {
                sv_row[ch_v] = v_bf;
                sv_row[NC_GDP_CONV_DIM + ch_v] = xv_c;
            }
            s_v[buf][r_id][vl] = bf16_to_f32(v_bf);
        } else if (tid >= 224) {
            if (tid == 224) {
                const float d_in = bf16_to_f32(db_c) + bias_h;
                const float sp = (d_in <= 20.0f) ? log1pf(expf(d_in)) : d_in;
                s_gb[buf][0] = expf(-exp_a * sp);
            } else if (tid < 228) {
                s_gb[buf][tid - 224] = sigmoid_f(bf16_to_f32(db_c));
            }
            if (save_tok && v_q == 0 && head == 0) {
                const int db_i = tid - 224;
                for (int j = db_i; j < NC_GDP_DB_DIM; j += 32) {
                    sv_row[NC_GDP_CONV_DIM * 2 + j] = db_row[j];
                }
            }
        }
        __syncthreads();

        if (tid < 128) {
            const float g = s_gb[buf][0];
            #pragma unroll
            for (int i = 0; i < 16; ++i) S[i] *= g;

            #pragma unroll
            for (int r = 0; r < NC_GDP_HH; ++r) {
                const float4 kv0 = *reinterpret_cast<const float4*>(&s_kq[buf][r][(0 * 8 + k_group) * 4]);
                const float4 kv1 = *reinterpret_cast<const float4*>(&s_kq[buf][r][(1 * 8 + k_group) * 4]);
                const float4 kv2 = *reinterpret_cast<const float4*>(&s_kq[buf][r][(2 * 8 + k_group) * 4]);
                const float4 kv3 = *reinterpret_cast<const float4*>(&s_kq[buf][r][(3 * 8 + k_group) * 4]);

                float dot = fmaf(S[0], kv0.x, fmaf(S[1], kv0.y, fmaf(S[2], kv0.z, S[3] * kv0.w)));
                dot = fmaf(S[4], kv1.x, fmaf(S[5], kv1.y, fmaf(S[6], kv1.z, fmaf(S[7], kv1.w, dot))));
                dot = fmaf(S[8], kv2.x, fmaf(S[9], kv2.y, fmaf(S[10], kv2.z, fmaf(S[11], kv2.w, dot))));
                dot = fmaf(S[12], kv3.x, fmaf(S[13], kv3.y, fmaf(S[14], kv3.z, fmaf(S[15], kv3.w, dot))));
                dot += __shfl_xor_sync(0xffffffffu, dot, 1);
                dot += __shfl_xor_sync(0xffffffffu, dot, 2);
                dot += __shfl_xor_sync(0xffffffffu, dot, 4);

                const float delta = s_gb[buf][1 + r] * (s_v[buf][r][v_local] - dot);
                S[0] = fmaf(delta, kv0.x, S[0]); S[1] = fmaf(delta, kv0.y, S[1]);
                S[2] = fmaf(delta, kv0.z, S[2]); S[3] = fmaf(delta, kv0.w, S[3]);
                S[4] = fmaf(delta, kv1.x, S[4]); S[5] = fmaf(delta, kv1.y, S[5]);
                S[6] = fmaf(delta, kv1.z, S[6]); S[7] = fmaf(delta, kv1.w, S[7]);
                S[8] = fmaf(delta, kv2.x, S[8]); S[9] = fmaf(delta, kv2.y, S[9]);
                S[10] = fmaf(delta, kv2.z, S[10]); S[11] = fmaf(delta, kv2.w, S[11]);
                S[12] = fmaf(delta, kv3.x, S[12]); S[13] = fmaf(delta, kv3.y, S[13]);
                S[14] = fmaf(delta, kv3.z, S[14]); S[15] = fmaf(delta, kv3.w, S[15]);
            }

            const float4 qv0 = *reinterpret_cast<const float4*>(&s_kq[buf][3][(0 * 8 + k_group) * 4]);
            const float4 qv1 = *reinterpret_cast<const float4*>(&s_kq[buf][3][(1 * 8 + k_group) * 4]);
            const float4 qv2 = *reinterpret_cast<const float4*>(&s_kq[buf][3][(2 * 8 + k_group) * 4]);
            const float4 qv3 = *reinterpret_cast<const float4*>(&s_kq[buf][3][(3 * 8 + k_group) * 4]);
            float o_val = fmaf(S[0], qv0.x, fmaf(S[1], qv0.y, fmaf(S[2], qv0.z, S[3] * qv0.w)));
            o_val = fmaf(S[4], qv1.x, fmaf(S[5], qv1.y, fmaf(S[6], qv1.z, fmaf(S[7], qv1.w, o_val))));
            o_val = fmaf(S[8], qv2.x, fmaf(S[9], qv2.y, fmaf(S[10], qv2.z, fmaf(S[11], qv2.w, o_val))));
            o_val = fmaf(S[12], qv3.x, fmaf(S[13], qv3.y, fmaf(S[14], qv3.z, fmaf(S[15], qv3.w, o_val))));
            o_val += __shfl_xor_sync(0xffffffffu, o_val, 1);
            o_val += __shfl_xor_sync(0xffffffffu, o_val, 2);
            o_val += __shfl_xor_sync(0xffffffffu, o_val, 4);
            if (k_group == 0) {
                out[(size_t)t * NC_GDP_OUT_DIM + head * NC_GDP_HDV + v_idx] = f32_to_bf16(o_val);
            }
        }
        xvec_c = xvec_n; xv_c = xv_n; db_c = db_n;
    }

    if (write_back_state) {
        if (tid < 128) {
            if (v_q == 0) {
                *reinterpret_cast<uint2*>(c_st + 0 * NC_GDP_CONV_DIM + ch_vec) =
                    make_uint2(nc_gdp_pack_bf16(h0_0, h0_1), nc_gdp_pack_bf16(h0_2, h0_3));
                *reinterpret_cast<uint2*>(c_st + 1 * NC_GDP_CONV_DIM + ch_vec) =
                    make_uint2(nc_gdp_pack_bf16(h1_0, h1_1), nc_gdp_pack_bf16(h1_2, h1_3));
                *reinterpret_cast<uint2*>(c_st + 2 * NC_GDP_CONV_DIM + ch_vec) =
                    make_uint2(nc_gdp_pack_bf16(h2_0, h2_1), nc_gdp_pack_bf16(h2_2, h2_3));
            }
            uint4* s_out4 = reinterpret_cast<uint4*>(s_base);
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                uint4 pk;
                pk.x = nc_gdp_pack_bf16(S[8 * i + 0], S[8 * i + 1]);
                pk.y = nc_gdp_pack_bf16(S[8 * i + 2], S[8 * i + 3]);
                pk.z = nc_gdp_pack_bf16(S[8 * i + 4], S[8 * i + 5]);
                pk.w = nc_gdp_pack_bf16(S[8 * i + 6], S[8 * i + 7]);
                uint4* ptr = s_out4 + i * 8 + k_group;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
                if (persist_l2) {
                    asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;"
                                 :: "l"(ptr), "r"(pk.x), "r"(pk.y), "r"(pk.z), "r"(pk.w), "l"(l2_pol));
                } else {
                    *ptr = pk;
                }
#else
                *ptr = pk;
#endif
            }
        } else if (tid < 176) {
            c_st[0 * NC_GDP_CONV_DIM + ch_v] = f32_to_bf16(h0_0);
            c_st[1 * NC_GDP_CONV_DIM + ch_v] = f32_to_bf16(h1_0);
            c_st[2 * NC_GDP_CONV_DIM + ch_v] = f32_to_bf16(h2_0);
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void nc_gdp_replay_commit_all32(
    const __nv_bfloat16* __restrict__ saved_conv_db,
    __nv_bfloat16* __restrict__ conv_slab,
    const float* __restrict__ a_logs,
    const float* __restrict__ dt_biases,
    float* __restrict__ ssm_slab,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ accepted_counts,
    int num_seqs,
    int snap_stride
) {
    const int head = blockIdx.x >> 1;
    const int v_half = blockIdx.x & 1;
    const int gdp_layer = blockIdx.y;
    const int s = blockIdx.z;
    if (s >= num_seqs) return;
    const int slot = slot_ids[s];
    const int acc = accepted_counts[s];
    if (slot < 0 || acc <= 0) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int v_local = tid >> 3;
    const int k_group = tid & 7;
    const int v_idx = v_half * 32 + v_local;
    const float exp_a = expf(a_logs[(size_t)gdp_layer * NC_GDP_NH + head]);
    const float bias_h = dt_biases[(size_t)gdp_layer * NC_GDP_NH + head];
    const bool persist_l2 = (num_seqs <= 4);
    const uint64_t l2_pol = nc_gdp_l2_evict_last_pol();

    __nv_bfloat16* c_st = conv_slab + ((size_t)slot * 32 + gdp_layer) * 3 * NC_GDP_CONV_DIM;
    float* s_base = ssm_slab
        + ((((size_t)slot * 32 + gdp_layer) * NC_GDP_NH + head) * NC_GDP_HDV + v_idx) * NC_GDP_HDK;
    float S[16];
    const float4* s_in4 = reinterpret_cast<const float4*>(s_base);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float4 v4 = nc_gdp_ld_f4_hint(s_in4 + i * 8 + k_group, l2_pol, persist_l2);
        S[4 * i + 0] = v4.x; S[4 * i + 1] = v4.y; S[4 * i + 2] = v4.z; S[4 * i + 3] = v4.w;
    }

    __shared__ __align__(16) float s_k[2][3][128];
    __shared__ float s_v[2][3][32];
    __shared__ float s_gb[2][4];
    const int steps = min(acc, snap_stride);

    uint2 h0_u2 = make_uint2(0u, 0u), h1_u2 = make_uint2(0u, 0u), h2_u2 = make_uint2(0u, 0u);
    __nv_bfloat16 v_h0 = __float2bfloat16(0.0f), v_h1 = __float2bfloat16(0.0f), v_h2 = __float2bfloat16(0.0f);
    int ch_vec = 0, ch_v = 0;
    if (tid < 128) {
        ch_vec = (warp == 3)
            ? (head * NC_GDP_HDK + (lane << 2))
            : (NC_GDP_QDIM + (head * NC_GDP_HH + warp) * NC_GDP_HDK + (lane << 2));
        if (v_half == 0) {
            h0_u2 = *reinterpret_cast<const uint2*>(c_st + 0 * NC_GDP_CONV_DIM + ch_vec);
            h1_u2 = *reinterpret_cast<const uint2*>(c_st + 1 * NC_GDP_CONV_DIM + ch_vec);
            h2_u2 = *reinterpret_cast<const uint2*>(c_st + 2 * NC_GDP_CONV_DIM + ch_vec);
        }
    } else if (tid < 224) {
        const int tv = tid - 128;
        const int r_id = tv >> 5;
        const int vl = tv & 31;
        ch_v = NC_GDP_QDIM + NC_GDP_KDIM + (head * NC_GDP_HH + r_id) * NC_GDP_HDV + v_half * 32 + vl;
        v_h0 = c_st[0 * NC_GDP_CONV_DIM + ch_v];
        v_h1 = c_st[1 * NC_GDP_CONV_DIM + ch_v];
        v_h2 = c_st[2 * NC_GDP_CONV_DIM + ch_v];
    }

    for (int k = 0; k < steps; ++k) {
        const int buf = k & 1;
        const __nv_bfloat16* sv_row = saved_conv_db
            + (((size_t)s * 32 + gdp_layer) * snap_stride + k) * NC_GDP_REPLAY_ROW;
        const __nv_bfloat16* db_row = sv_row + NC_GDP_CONV_DIM * 2;

        if (tid < 128) {
            if (v_half == 0) {
                h0_u2 = h1_u2;
                h1_u2 = h2_u2;
                h2_u2 = *reinterpret_cast<const uint2*>(sv_row + NC_GDP_CONV_DIM + ch_vec);
            }
            if (warp < 3) {
                const uint2 cv_u2 = *reinterpret_cast<const uint2*>(sv_row + ch_vec);
                const float2 fa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cv_u2.x));
                const float2 fb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cv_u2.y));
                const float ss = warp_reduce_sum_all(fmaf(fa.x, fa.x, fmaf(fa.y, fa.y, fmaf(fb.x, fb.x, fb.y * fb.y))));
                const float nm = rsqrtf(ss + 1e-6f);
                *reinterpret_cast<float4*>(&s_k[buf][warp][lane << 2]) =
                    make_float4(fa.x * nm, fa.y * nm, fb.x * nm, fb.y * nm);
            }
        } else if (tid < 224) {
            const int tv = tid - 128;
            const int r_id = tv >> 5;
            const int vl = tv & 31;
            s_v[buf][r_id][vl] = bf16_to_f32(sv_row[ch_v]);
            v_h0 = v_h1;
            v_h1 = v_h2;
            v_h2 = sv_row[NC_GDP_CONV_DIM + ch_v];
        } else if (tid == 224) {
            const float d_in = bf16_to_f32(db_row[head]) + bias_h;
            const float sp = (d_in <= 20.0f) ? log1pf(expf(d_in)) : d_in;
            s_gb[buf][0] = expf(-exp_a * sp);
        } else if (tid < 228) {
            s_gb[buf][tid - 224] = sigmoid_f(bf16_to_f32(db_row[NC_GDP_NH + head * NC_GDP_HH + (tid - 225)]));
        }
        __syncthreads();

        const float g = s_gb[buf][0];
        #pragma unroll
        for (int i = 0; i < 16; ++i) S[i] *= g;

        #pragma unroll
        for (int r = 0; r < NC_GDP_HH; ++r) {
            const float4 kv0 = *reinterpret_cast<const float4*>(&s_k[buf][r][(0 * 8 + k_group) * 4]);
            const float4 kv1 = *reinterpret_cast<const float4*>(&s_k[buf][r][(1 * 8 + k_group) * 4]);
            const float4 kv2 = *reinterpret_cast<const float4*>(&s_k[buf][r][(2 * 8 + k_group) * 4]);
            const float4 kv3 = *reinterpret_cast<const float4*>(&s_k[buf][r][(3 * 8 + k_group) * 4]);

            float dot = fmaf(S[0], kv0.x, fmaf(S[1], kv0.y, fmaf(S[2], kv0.z, S[3] * kv0.w)));
            dot = fmaf(S[4], kv1.x, fmaf(S[5], kv1.y, fmaf(S[6], kv1.z, fmaf(S[7], kv1.w, dot))));
            dot = fmaf(S[8], kv2.x, fmaf(S[9], kv2.y, fmaf(S[10], kv2.z, fmaf(S[11], kv2.w, dot))));
            dot = fmaf(S[12], kv3.x, fmaf(S[13], kv3.y, fmaf(S[14], kv3.z, fmaf(S[15], kv3.w, dot))));
            dot += __shfl_xor_sync(0xffffffffu, dot, 1);
            dot += __shfl_xor_sync(0xffffffffu, dot, 2);
            dot += __shfl_xor_sync(0xffffffffu, dot, 4);

            const float beta_r = s_gb[buf][1 + r];
            const float delta = beta_r * (s_v[buf][r][v_local] - dot);
            S[0] = fmaf(delta, kv0.x, S[0]); S[1] = fmaf(delta, kv0.y, S[1]);
            S[2] = fmaf(delta, kv0.z, S[2]); S[3] = fmaf(delta, kv0.w, S[3]);
            S[4] = fmaf(delta, kv1.x, S[4]); S[5] = fmaf(delta, kv1.y, S[5]);
            S[6] = fmaf(delta, kv1.z, S[6]); S[7] = fmaf(delta, kv1.w, S[7]);
            S[8] = fmaf(delta, kv2.x, S[8]); S[9] = fmaf(delta, kv2.y, S[9]);
            S[10] = fmaf(delta, kv2.z, S[10]); S[11] = fmaf(delta, kv2.w, S[11]);
            S[12] = fmaf(delta, kv3.x, S[12]); S[13] = fmaf(delta, kv3.y, S[13]);
            S[14] = fmaf(delta, kv3.z, S[14]); S[15] = fmaf(delta, kv3.w, S[15]);
        }
    }

    if (tid < 128 && v_half == 0) {
        *reinterpret_cast<uint2*>(c_st + 0 * NC_GDP_CONV_DIM + ch_vec) = h0_u2;
        *reinterpret_cast<uint2*>(c_st + 1 * NC_GDP_CONV_DIM + ch_vec) = h1_u2;
        *reinterpret_cast<uint2*>(c_st + 2 * NC_GDP_CONV_DIM + ch_vec) = h2_u2;
    } else if (tid >= 128 && tid < 224) {
        c_st[0 * NC_GDP_CONV_DIM + ch_v] = v_h0; c_st[1 * NC_GDP_CONV_DIM + ch_v] = v_h1; c_st[2 * NC_GDP_CONV_DIM + ch_v] = v_h2;
    }
    float4* s_out4 = reinterpret_cast<float4*>(s_base);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        nc_gdp_st_f4_hint(
            s_out4 + i * 8 + k_group,
            make_float4(S[4 * i], S[4 * i + 1], S[4 * i + 2], S[4 * i + 3]),
            l2_pol,
            persist_l2);
    }
}

__device__ __forceinline__ void nc_gdp_mma_m16n8k16_bf16(
    float (&d)[4],
    const uint32_t (&a)[4],
    const uint32_t (&b)[2],
    const float (&c)[4]
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

extern "C" __global__ __launch_bounds__(256) void nc_gdp_recurrence_bf16state(
    const __nv_bfloat16* __restrict__ conv_out,
    const __nv_bfloat16* __restrict__ decay_beta,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    __nv_bfloat16* __restrict__ ssm_slab_bf16,
    __nv_bfloat16* __restrict__ state_snaps_bf16,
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
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int v_local = tid >> 3;
    const int k_group = tid & 7;
    const int v_idx = v_half * 32 + v_local;

    const float exp_a = expf(a_log[head]);
    const float bias_h = dt_bias[head];
    const float q_scale = rsqrtf((float)NC_GDP_HDK);
    const bool persist_l2 = (num_seqs <= 4);
    const uint64_t l2_pol = nc_gdp_l2_evict_last_pol();

    __nv_bfloat16* s_base = ssm_slab_bf16
        + ((((size_t)slot * 32 + gdp_layer) * NC_GDP_NH + head) * NC_GDP_HDV + v_idx) * NC_GDP_HDK;
    float S[16];
    const uint4* s_in4 = reinterpret_cast<const uint4*>(s_base);
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        uint4 v4;
        const uint4* ptr = s_in4 + i * 8 + k_group;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
        if (persist_l2) {
            asm volatile("ld.global.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                         : "=r"(v4.x), "=r"(v4.y), "=r"(v4.z), "=r"(v4.w)
                         : "l"(ptr), "l"(l2_pol));
        } else {
            v4 = *ptr;
        }
#else
        v4 = *ptr;
#endif
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v4);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = bf162_to_f2(b2[j]);
            S[8 * i + 2 * j + 0] = f.x;
            S[8 * i + 2 * j + 1] = f.y;
        }
    }

    __shared__ __align__(16) float s_k[3][128];
    __shared__ float s_v[2][3][32];
    __shared__ __align__(16) float s_q[128];
    __shared__ float s_red[4][4];
    const int snap_lim = snap_stride - 1;

    for (int t = t0; t < t1; ++t) {
        const int buf = t & 1;
        const __nv_bfloat16* c_row = conv_out + (size_t)t * NC_GDP_CONV_DIM;
        const __nv_bfloat16* db_row = decay_beta + (size_t)t * NC_GDP_DB_DIM;

        float k0v = 0.0f, k1v = 0.0f, k2v = 0.0f, qv = 0.0f;
        if (tid < 128) {
            k0v = bf16_to_f32(c_row[NC_GDP_QDIM + (head * 3 + 0) * NC_GDP_HDK + tid]);
            k1v = bf16_to_f32(c_row[NC_GDP_QDIM + (head * 3 + 1) * NC_GDP_HDK + tid]);
            k2v = bf16_to_f32(c_row[NC_GDP_QDIM + (head * 3 + 2) * NC_GDP_HDK + tid]);
            qv  = bf16_to_f32(c_row[head * NC_GDP_HDK + tid]);
            const float ss0 = warp_reduce_sum_all(k0v * k0v);
            const float ss1 = warp_reduce_sum_all(k1v * k1v);
            const float ss2 = warp_reduce_sum_all(k2v * k2v);
            const float ssq = warp_reduce_sum_all(qv * qv);
            if (lane == 0) {
                s_red[0][warp] = ss0; s_red[1][warp] = ss1;
                s_red[2][warp] = ss2; s_red[3][warp] = ssq;
            }
        } else if (tid < 224) {
            const int tv = tid - 128;
            const int r_id = tv >> 5;
            const int vl = tv & 31;
            const int v_off = NC_GDP_QDIM + NC_GDP_KDIM
                            + (head * NC_GDP_HH + r_id) * NC_GDP_HDV + v_half * 32 + vl;
            s_v[buf][r_id][vl] = bf16_to_f32(c_row[v_off]);
        }
        __syncthreads();

        if (tid < 128) {
            const float n0 = rsqrtf(s_red[0][0] + s_red[0][1] + s_red[0][2] + s_red[0][3] + 1e-6f);
            const float n1 = rsqrtf(s_red[1][0] + s_red[1][1] + s_red[1][2] + s_red[1][3] + 1e-6f);
            const float n2 = rsqrtf(s_red[2][0] + s_red[2][1] + s_red[2][2] + s_red[2][3] + 1e-6f);
            const float nq = rsqrtf(s_red[3][0] + s_red[3][1] + s_red[3][2] + s_red[3][3] + 1e-6f) * q_scale;
            s_k[0][tid] = k0v * n0; s_k[1][tid] = k1v * n1;
            s_k[2][tid] = k2v * n2; s_q[tid]    = qv * nq;
        }
        __syncthreads();

        const float d_in = bf16_to_f32(db_row[head]) + bias_h;
        const float sp = (d_in <= 20.0f) ? log1pf(expf(d_in)) : d_in;
        const float g = expf(-exp_a * sp);
        #pragma unroll
        for (int i = 0; i < 16; ++i) S[i] *= g;

        #pragma unroll
        for (int r = 0; r < NC_GDP_HH; ++r) {
            const float4 kv0 = *reinterpret_cast<const float4*>(&s_k[r][(0 * 8 + k_group) * 4]);
            const float4 kv1 = *reinterpret_cast<const float4*>(&s_k[r][(1 * 8 + k_group) * 4]);
            const float4 kv2 = *reinterpret_cast<const float4*>(&s_k[r][(2 * 8 + k_group) * 4]);
            const float4 kv3 = *reinterpret_cast<const float4*>(&s_k[r][(3 * 8 + k_group) * 4]);
            float dot = fmaf(S[0], kv0.x, fmaf(S[1], kv0.y, fmaf(S[2], kv0.z, S[3] * kv0.w)));
            dot = fmaf(S[4], kv1.x, fmaf(S[5], kv1.y, fmaf(S[6], kv1.z, fmaf(S[7], kv1.w, dot))));
            dot = fmaf(S[8], kv2.x, fmaf(S[9], kv2.y, fmaf(S[10], kv2.z, fmaf(S[11], kv2.w, dot))));
            dot = fmaf(S[12], kv3.x, fmaf(S[13], kv3.y, fmaf(S[14], kv3.z, fmaf(S[15], kv3.w, dot))));
            dot += __shfl_xor_sync(0xffffffffu, dot, 1);
            dot += __shfl_xor_sync(0xffffffffu, dot, 2);
            dot += __shfl_xor_sync(0xffffffffu, dot, 4);
            const float beta_r = sigmoid_f(bf16_to_f32(db_row[NC_GDP_NH + head * NC_GDP_HH + r]));
            const float delta = beta_r * (s_v[buf][r][v_local] - dot);
            S[0] = fmaf(delta, kv0.x, S[0]); S[1] = fmaf(delta, kv0.y, S[1]);
            S[2] = fmaf(delta, kv0.z, S[2]); S[3] = fmaf(delta, kv0.w, S[3]);
            S[4] = fmaf(delta, kv1.x, S[4]); S[5] = fmaf(delta, kv1.y, S[5]);
            S[6] = fmaf(delta, kv1.z, S[6]); S[7] = fmaf(delta, kv1.w, S[7]);
            S[8] = fmaf(delta, kv2.x, S[8]); S[9] = fmaf(delta, kv2.y, S[9]);
            S[10] = fmaf(delta, kv2.z, S[10]); S[11] = fmaf(delta, kv2.w, S[11]);
            S[12] = fmaf(delta, kv3.x, S[12]); S[13] = fmaf(delta, kv3.y, S[13]);
            S[14] = fmaf(delta, kv3.z, S[14]); S[15] = fmaf(delta, kv3.w, S[15]);
        }

        const float4 qv0 = *reinterpret_cast<const float4*>(&s_q[(0 * 8 + k_group) * 4]);
        const float4 qv1 = *reinterpret_cast<const float4*>(&s_q[(1 * 8 + k_group) * 4]);
        const float4 qv2 = *reinterpret_cast<const float4*>(&s_q[(2 * 8 + k_group) * 4]);
        const float4 qv3 = *reinterpret_cast<const float4*>(&s_q[(3 * 8 + k_group) * 4]);
        float o_val = fmaf(S[0], qv0.x, fmaf(S[1], qv0.y, fmaf(S[2], qv0.z, S[3] * qv0.w)));
        o_val = fmaf(S[4], qv1.x, fmaf(S[5], qv1.y, fmaf(S[6], qv1.z, fmaf(S[7], qv1.w, o_val))));
        o_val = fmaf(S[8], qv2.x, fmaf(S[9], qv2.y, fmaf(S[10], qv2.z, fmaf(S[11], qv2.w, o_val))));
        o_val = fmaf(S[12], qv3.x, fmaf(S[13], qv3.y, fmaf(S[14], qv3.z, fmaf(S[15], qv3.w, o_val))));
        o_val += __shfl_xor_sync(0xffffffffu, o_val, 1);
        o_val += __shfl_xor_sync(0xffffffffu, o_val, 2);
        o_val += __shfl_xor_sync(0xffffffffu, o_val, 4);
        if (k_group == 0) {
            out[(size_t)t * NC_GDP_OUT_DIM + head * NC_GDP_HDV + v_idx] = f32_to_bf16(o_val);
        }

        if (state_snaps_bf16 != nullptr && (t - t0) < snap_lim) {
            __nv_bfloat16* snap = state_snaps_bf16
                + (((((size_t)s * 32 + gdp_layer) * snap_stride + (t - t0)) * NC_GDP_NH + head) * NC_GDP_HDV + v_idx)
                * NC_GDP_HDK;
            uint4* sn4 = reinterpret_cast<uint4*>(snap);
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                uint4 pk;
                pk.x = nc_gdp_pack_bf16(S[8 * i + 0], S[8 * i + 1]);
                pk.y = nc_gdp_pack_bf16(S[8 * i + 2], S[8 * i + 3]);
                pk.z = nc_gdp_pack_bf16(S[8 * i + 4], S[8 * i + 5]);
                pk.w = nc_gdp_pack_bf16(S[8 * i + 6], S[8 * i + 7]);
                sn4[i * 8 + k_group] = pk;
            }
        }
    }

    if (write_back_state) {
        uint4* s_out4 = reinterpret_cast<uint4*>(s_base);
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            uint4 pk;
            pk.x = nc_gdp_pack_bf16(S[8 * i + 0], S[8 * i + 1]);
            pk.y = nc_gdp_pack_bf16(S[8 * i + 2], S[8 * i + 3]);
            pk.z = nc_gdp_pack_bf16(S[8 * i + 4], S[8 * i + 5]);
            pk.w = nc_gdp_pack_bf16(S[8 * i + 6], S[8 * i + 7]);
            uint4* ptr = s_out4 + i * 8 + k_group;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
            if (persist_l2) {
                asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;"
                             :: "l"(ptr), "r"(pk.x), "r"(pk.y), "r"(pk.z), "r"(pk.w), "l"(l2_pol));
            } else {
                *ptr = pk;
            }
#else
            *ptr = pk;
#endif
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 1) void nc_gdp_prefill_chunkwy_tc(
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
    (void)state_snaps;
    (void)snap_stride;
    const int head = blockIdx.x >> 1;
    const int v_half = blockIdx.x & 1;
    const int s = blockIdx.y;
    if (s >= num_seqs) return;
    const int slot = slot_ids[s];
    const int t0 = seq_starts[s];
    const int t1 = seq_starts[s + 1];
    if (slot < 0 || t0 >= t1) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int t4 = lane & 3;
    const int v_local = tid >> 3;
    const int k_group = tid & 7;
    const int v_idx = v_half * 32 + v_local;

    const float exp_a = expf(a_log[head]);
    const float bias_h = dt_bias[head];
    const float q_scale = rsqrtf((float)NC_GDP_HDK);

    float* s_base = ssm_slab
        + ((((size_t)slot * 32 + gdp_layer) * NC_GDP_NH + head) * NC_GDP_HDV + v_idx) * NC_GDP_HDK;
    float S[16];
    const float4* s_in4 = reinterpret_cast<const float4*>(s_base);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float4 v4 = s_in4[i * 8 + k_group];
        S[4 * i + 0] = v4.x; S[4 * i + 1] = v4.y; S[4 * i + 2] = v4.z; S[4 * i + 3] = v4.w;
    }

    extern __shared__ __align__(16) uint8_t s_dyn[];
    __nv_bfloat16 (*s_k)[128] = reinterpret_cast<__nv_bfloat16 (*)[128]>(s_dyn);
    __nv_bfloat16 (*s_q)[128] = reinterpret_cast<__nv_bfloat16 (*)[128]>(s_dyn + 12288);
    __nv_bfloat16 (*s_v)[32]  = reinterpret_cast<__nv_bfloat16 (*)[32]>(s_dyn + 16384);
    float (*s_a)[48]          = reinterpret_cast<float (*)[48]>(s_dyn + 19456);
    __nv_bfloat16 (*s_w)[128] = reinterpret_cast<__nv_bfloat16 (*)[128]>(s_dyn + 28672);
    __nv_bfloat16 (*s_u)[32]  = reinterpret_cast<__nv_bfloat16 (*)[32]>(s_dyn + 40960);
    __nv_bfloat16 (*s_sbf)[128] = reinterpret_cast<__nv_bfloat16 (*)[128]>(s_dyn + 44032);
    __nv_bfloat16 (*s_p)[48]  = reinterpret_cast<__nv_bfloat16 (*)[48]>(s_dyn + 52224);
    __nv_bfloat16 (*s_tbf)[48] = reinterpret_cast<__nv_bfloat16 (*)[48]>(s_dyn + 53760);
    float* s_G                = reinterpret_cast<float*>(s_dyn + 58368);
    float* s_beta             = reinterpret_cast<float*>(s_dyn + 58560);
    float* s_expG             = reinterpret_cast<float*>(s_dyn + 58752);
    float* s_logg             = reinterpret_cast<float*>(s_dyn + 58944);
    __nv_bfloat16 (*s_dt)[48] = reinterpret_cast<__nv_bfloat16 (*)[48]>(s_dyn + 59136);

    for (int c0 = t0; c0 < t1; c0 += 16) {
        const int L = min(16, t1 - c0);
        const int M = L * 3;

        if (tid < 16) {
            if (tid < L) {
                const __nv_bfloat16* db_row = decay_beta + (size_t)(c0 + tid) * NC_GDP_DB_DIM;
                const float d_in = bf16_to_f32(db_row[head]) + bias_h;
                const float sp = (d_in <= 20.0f) ? log1pf(expf(d_in)) : d_in;
                s_logg[tid] = -exp_a * sp;
                s_beta[tid * 3 + 0] = sigmoid_f(bf16_to_f32(db_row[NC_GDP_NH + head * 3 + 0]));
                s_beta[tid * 3 + 1] = sigmoid_f(bf16_to_f32(db_row[NC_GDP_NH + head * 3 + 1]));
                s_beta[tid * 3 + 2] = sigmoid_f(bf16_to_f32(db_row[NC_GDP_NH + head * 3 + 2]));
            } else {
                s_logg[tid] = 0.0f;
                s_beta[tid * 3 + 0] = 0.0f;
                s_beta[tid * 3 + 1] = 0.0f;
                s_beta[tid * 3 + 2] = 0.0f;
            }
        }
        for (int i = 0; i < 4; ++i) {
            const int kc = (i * 8 + k_group) * 4;
            s_sbf[v_local][kc + 0] = f32_to_bf16(S[4 * i + 0]);
            s_sbf[v_local][kc + 1] = f32_to_bf16(S[4 * i + 1]);
            s_sbf[v_local][kc + 2] = f32_to_bf16(S[4 * i + 2]);
            s_sbf[v_local][kc + 3] = f32_to_bf16(S[4 * i + 3]);
        }
        __syncthreads();

        if (tid == 0) {
            float gsum = 0.0f;
            for (int u = 0; u < 16; ++u) {
                gsum += s_logg[u];
                s_G[u * 3 + 0] = gsum;
                s_G[u * 3 + 1] = gsum;
                s_G[u * 3 + 2] = gsum;
                const float eg = expf(gsum);
                s_expG[u * 3 + 0] = eg;
                s_expG[u * 3 + 1] = eg;
                s_expG[u * 3 + 2] = eg;
            }
        }
        __syncthreads();

        for (int row_i = warp; row_i < 64; row_i += 8) {
            const bool is_q = (row_i >= 48);
            const int idx_l = is_q ? (row_i - 48) : row_i;
            const int tok_rel = is_q ? idx_l : (idx_l / 3);
            const int r_id = is_q ? 0 : (idx_l - tok_rel * 3);
            float x0 = 0.0f, x1 = 0.0f, x2 = 0.0f, x3 = 0.0f;
            if (tok_rel < L) {
                const __nv_bfloat16* c_row = conv_out + (size_t)(c0 + tok_rel) * NC_GDP_CONV_DIM;
                const int off = is_q
                    ? (head * NC_GDP_HDK + lane * 4)
                    : (NC_GDP_QDIM + (head * 3 + r_id) * NC_GDP_HDK + lane * 4);
                x0 = bf16_to_f32(c_row[off + 0]); x1 = bf16_to_f32(c_row[off + 1]);
                x2 = bf16_to_f32(c_row[off + 2]); x3 = bf16_to_f32(c_row[off + 3]);
            }
            const float ss = warp_reduce_sum_all(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3);
            const float nm = (tok_rel < L) ? (rsqrtf(ss + 1e-6f) * (is_q ? q_scale : 1.0f)) : 0.0f;
            __nv_bfloat16* dst = is_q ? s_q[idx_l] : s_k[idx_l];
            dst[lane * 4 + 0] = f32_to_bf16(x0 * nm);
            dst[lane * 4 + 1] = f32_to_bf16(x1 * nm);
            dst[lane * 4 + 2] = f32_to_bf16(x2 * nm);
            dst[lane * 4 + 3] = f32_to_bf16(x3 * nm);
        }
        for (int vi = tid; vi < 48 * 32; vi += 256) {
            const int row_k = vi >> 5;
            const int vl = vi & 31;
            const int tok_rel = row_k / 3;
            const int r_id = row_k - tok_rel * 3;
            if (tok_rel < L) {
                const __nv_bfloat16* c_row = conv_out + (size_t)(c0 + tok_rel) * NC_GDP_CONV_DIM;
                s_v[row_k][vl] = c_row[NC_GDP_QDIM + NC_GDP_KDIM + (head * 3 + r_id) * NC_GDP_HDV + v_half * 32 + vl];
            } else {
                s_v[row_k][vl] = f32_to_bf16(0.0f);
            }
        }
        __syncthreads();

        for (int tile_id = warp; tile_id < 9; tile_id += 8) {
            const int bi = tile_id / 3;
            const int bj = tile_id - bi * 3;
            if (bi >= bj) {
                float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float d1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                const int r0 = bi * 16;
                const int col0 = bj * 16;
                #pragma unroll
                for (int kk = 0; kk < 128; kk += 16) {
                    uint32_t a[4], b0[2], b1[2];
                    a[0] = *reinterpret_cast<const uint32_t*>(&s_k[r0 + grp][kk + t4 * 2]);
                    a[1] = *reinterpret_cast<const uint32_t*>(&s_k[r0 + grp + 8][kk + t4 * 2]);
                    a[2] = *reinterpret_cast<const uint32_t*>(&s_k[r0 + grp][kk + t4 * 2 + 8]);
                    a[3] = *reinterpret_cast<const uint32_t*>(&s_k[r0 + grp + 8][kk + t4 * 2 + 8]);
                    b0[0] = *reinterpret_cast<const uint32_t*>(&s_k[col0 + grp][kk + t4 * 2]);
                    b0[1] = *reinterpret_cast<const uint32_t*>(&s_k[col0 + grp][kk + t4 * 2 + 8]);
                    b1[0] = *reinterpret_cast<const uint32_t*>(&s_k[col0 + 8 + grp][kk + t4 * 2]);
                    b1[1] = *reinterpret_cast<const uint32_t*>(&s_k[col0 + 8 + grp][kk + t4 * 2 + 8]);
                    nc_gdp_mma_m16n8k16_bf16(d0, a, b0, d0);
                    nc_gdp_mma_m16n8k16_bf16(d1, a, b1, d1);
                }
                const int mr0 = r0 + grp, mr1 = mr0 + 8;
                const int mc0 = col0 + t4 * 2, mc1 = mc0 + 1;
                const int mc2 = mc0 + 8, mc3 = mc1 + 8;
                s_a[mr0][mc0] = (mr0 > mc0 && mr0 < M && mc0 < M) ? (s_beta[mr0] * expf(s_G[mr0] - s_G[mc0]) * d0[0]) : 0.0f;
                s_a[mr0][mc1] = (mr0 > mc1 && mr0 < M && mc1 < M) ? (s_beta[mr0] * expf(s_G[mr0] - s_G[mc1]) * d0[1]) : 0.0f;
                s_a[mr1][mc0] = (mr1 > mc0 && mr1 < M && mc0 < M) ? (s_beta[mr1] * expf(s_G[mr1] - s_G[mc0]) * d0[2]) : 0.0f;
                s_a[mr1][mc1] = (mr1 > mc1 && mr1 < M && mc1 < M) ? (s_beta[mr1] * expf(s_G[mr1] - s_G[mc1]) * d0[3]) : 0.0f;
                s_a[mr0][mc2] = (mr0 > mc2 && mr0 < M && mc2 < M) ? (s_beta[mr0] * expf(s_G[mr0] - s_G[mc2]) * d1[0]) : 0.0f;
                s_a[mr0][mc3] = (mr0 > mc3 && mr0 < M && mc3 < M) ? (s_beta[mr0] * expf(s_G[mr0] - s_G[mc3]) * d1[1]) : 0.0f;
                s_a[mr1][mc2] = (mr1 > mc2 && mr1 < M && mc2 < M) ? (s_beta[mr1] * expf(s_G[mr1] - s_G[mc2]) * d1[2]) : 0.0f;
                s_a[mr1][mc3] = (mr1 > mc3 && mr1 < M && mc3 < M) ? (s_beta[mr1] * expf(s_G[mr1] - s_G[mc3]) * d1[3]) : 0.0f;
            }
        }
        if (warp < 6) {
            const int bj = warp;
            const int col0 = bj * 8;
            float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int kk = 0; kk < 128; kk += 16) {
                uint32_t a[4], b[2];
                a[0] = *reinterpret_cast<const uint32_t*>(&s_q[grp][kk + t4 * 2]);
                a[1] = *reinterpret_cast<const uint32_t*>(&s_q[grp + 8][kk + t4 * 2]);
                a[2] = *reinterpret_cast<const uint32_t*>(&s_q[grp][kk + t4 * 2 + 8]);
                a[3] = *reinterpret_cast<const uint32_t*>(&s_q[grp + 8][kk + t4 * 2 + 8]);
                b[0] = *reinterpret_cast<const uint32_t*>(&s_k[col0 + grp][kk + t4 * 2]);
                b[1] = *reinterpret_cast<const uint32_t*>(&s_k[col0 + grp][kk + t4 * 2 + 8]);
                nc_gdp_mma_m16n8k16_bf16(d, a, b, d);
            }
            const int t_a = grp, t_b = grp + 8;
            const int ci0 = col0 + t4 * 2, ci1 = ci0 + 1;
            const int ia = t_a * 3 + 2, ib = t_b * 3 + 2;
            s_p[t_a][ci0] = f32_to_bf16((t_a < L && ci0 <= ia && ci0 < M) ? (expf(s_G[ia] - s_G[ci0]) * d[0]) : 0.0f);
            s_p[t_a][ci1] = f32_to_bf16((t_a < L && ci1 <= ia && ci1 < M) ? (expf(s_G[ia] - s_G[ci1]) * d[1]) : 0.0f);
            s_p[t_b][ci0] = f32_to_bf16((t_b < L && ci0 <= ib && ci0 < M) ? (expf(s_G[ib] - s_G[ci0]) * d[2]) : 0.0f);
            s_p[t_b][ci1] = f32_to_bf16((t_b < L && ci1 <= ib && ci1 < M) ? (expf(s_G[ib] - s_G[ci1]) * d[3]) : 0.0f);
        }
        __syncthreads();

        for (int i = tid; i < 48 * 48; i += 256) {
            const int r = i / 48, c = i - r * 48;
            if (r < c) s_a[r][c] = 0.0f;
            s_tbf[r][c] = f32_to_bf16((r == c) ? 1.0f : 0.0f);
        }
        __syncthreads();

        if (warp < 3) {
            const int b = warp;
            const int off = b * 16;
            const int row_i = lane & 15;
            if (lane < 16) {
                for (int r = 1; r < 16; ++r) {
                    if (row_i < r) {
                        float sum = -s_a[off + r][off + row_i];
                        for (int k = row_i + 1; k < r; ++k) {
                            sum = fmaf(-s_a[off + r][off + k], bf16_to_f32(s_tbf[off + k][off + row_i]), sum);
                        }
                        s_tbf[off + r][off + row_i] = f32_to_bf16(sum);
                    }
                    __syncwarp(0x0000FFFFu);
                }
            }
        }
        __syncthreads();

        __nv_bfloat16 (*s_abf)[48] = reinterpret_cast<__nv_bfloat16 (*)[48]>(s_dyn + 28672);
        __nv_bfloat16 (*s_tcol)[16][16] = reinterpret_cast<__nv_bfloat16 (*)[16][16]>(s_dyn + 33280);
        __nv_bfloat16 (*s_tmpbf)[16][16] = reinterpret_cast<__nv_bfloat16 (*)[16][16]>(s_dyn + 34816);
        __nv_bfloat16 (*s_tcol10)[16] = reinterpret_cast<__nv_bfloat16 (*)[16]>(s_dyn + 36352);

        for (int i = tid; i < 48 * 48; i += 256) {
            const int r = i / 48, c = i - r * 48;
            s_abf[r][c] = f32_to_bf16((r >= 16 && c < ((r >= 32) ? 32 : 16)) ? s_a[r][c] : 0.0f);
        }
        for (int i = tid; i < 3 * 256; i += 256) {
            const int bi = i >> 8, rc = i & 255;
            const int r = rc >> 4, c = rc & 15;
            s_tcol[bi][c][r] = s_tbf[bi * 16 + r][bi * 16 + c];
        }
        __syncthreads();

        if (warp < 3) {
            const int ar0 = (warp == 0) ? 16 : 32;
            const int ac0 = (warp == 1) ? 16 : 0;
            const int tb = (warp == 1) ? 1 : 0;
            #pragma unroll
            for (int nj = 0; nj < 2; ++nj) {
                const int c0_n = nj * 8;
                float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                uint32_t a[4], b[2];
                a[0] = *reinterpret_cast<const uint32_t*>(&s_abf[ar0 + grp][ac0 + t4 * 2]);
                a[1] = *reinterpret_cast<const uint32_t*>(&s_abf[ar0 + grp + 8][ac0 + t4 * 2]);
                a[2] = *reinterpret_cast<const uint32_t*>(&s_abf[ar0 + grp][ac0 + t4 * 2 + 8]);
                a[3] = *reinterpret_cast<const uint32_t*>(&s_abf[ar0 + grp + 8][ac0 + t4 * 2 + 8]);
                b[0] = *reinterpret_cast<const uint32_t*>(&s_tcol[tb][c0_n + grp][t4 * 2]);
                b[1] = *reinterpret_cast<const uint32_t*>(&s_tcol[tb][c0_n + grp][t4 * 2 + 8]);
                nc_gdp_mma_m16n8k16_bf16(d, a, b, d);
                const int mc0 = c0_n + t4 * 2, mc1 = mc0 + 1;
                s_tmpbf[warp][mc0][grp]     = f32_to_bf16(d[0]);
                s_tmpbf[warp][mc1][grp]     = f32_to_bf16(d[1]);
                s_tmpbf[warp][mc0][grp + 8] = f32_to_bf16(d[2]);
                s_tmpbf[warp][mc1][grp + 8] = f32_to_bf16(d[3]);
            }
        }
        __syncthreads();

        if (warp < 2) {
            const int tr0 = (warp + 1) * 16;
            const int tc0 = warp * 16;
            #pragma unroll
            for (int nj = 0; nj < 2; ++nj) {
                const int c0_n = nj * 8;
                float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                uint32_t a[4], b[2];
                a[0] = *reinterpret_cast<const uint32_t*>(&s_tbf[tr0 + grp][tr0 + t4 * 2]);
                a[1] = *reinterpret_cast<const uint32_t*>(&s_tbf[tr0 + grp + 8][tr0 + t4 * 2]);
                a[2] = *reinterpret_cast<const uint32_t*>(&s_tbf[tr0 + grp][tr0 + t4 * 2 + 8]);
                a[3] = *reinterpret_cast<const uint32_t*>(&s_tbf[tr0 + grp + 8][tr0 + t4 * 2 + 8]);
                b[0] = *reinterpret_cast<const uint32_t*>(&s_tmpbf[warp][c0_n + grp][t4 * 2]);
                b[1] = *reinterpret_cast<const uint32_t*>(&s_tmpbf[warp][c0_n + grp][t4 * 2 + 8]);
                nc_gdp_mma_m16n8k16_bf16(d, a, b, d);
                const int mc0 = c0_n + t4 * 2, mc1 = mc0 + 1;
                const __nv_bfloat16 v0 = f32_to_bf16(-d[0]), v1 = f32_to_bf16(-d[1]);
                const __nv_bfloat16 v2 = f32_to_bf16(-d[2]), v3 = f32_to_bf16(-d[3]);
                s_tbf[tr0 + grp][tc0 + mc0]     = v0;
                s_tbf[tr0 + grp][tc0 + mc1]     = v1;
                s_tbf[tr0 + grp + 8][tc0 + mc0] = v2;
                s_tbf[tr0 + grp + 8][tc0 + mc1] = v3;
                if (warp == 0) {
                    s_tcol10[mc0][grp]     = v0;
                    s_tcol10[mc1][grp]     = v1;
                    s_tcol10[mc0][grp + 8] = v2;
                    s_tcol10[mc1][grp + 8] = v3;
                }
            }
        }
        __syncthreads();

        if (warp == 0) {
            #pragma unroll
            for (int nj = 0; nj < 2; ++nj) {
                const int c0_n = nj * 8;
                float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                uint32_t a[4], b[2];
                a[0] = *reinterpret_cast<const uint32_t*>(&s_abf[32 + grp][16 + t4 * 2]);
                a[1] = *reinterpret_cast<const uint32_t*>(&s_abf[32 + grp + 8][16 + t4 * 2]);
                a[2] = *reinterpret_cast<const uint32_t*>(&s_abf[32 + grp][16 + t4 * 2 + 8]);
                a[3] = *reinterpret_cast<const uint32_t*>(&s_abf[32 + grp + 8][16 + t4 * 2 + 8]);
                b[0] = *reinterpret_cast<const uint32_t*>(&s_tcol10[c0_n + grp][t4 * 2]);
                b[1] = *reinterpret_cast<const uint32_t*>(&s_tcol10[c0_n + grp][t4 * 2 + 8]);
                nc_gdp_mma_m16n8k16_bf16(d, a, b, d);
                const int mc0 = c0_n + t4 * 2, mc1 = mc0 + 1;
                s_tmpbf[2][mc0][grp]     = f32_to_bf16(bf16_to_f32(s_tmpbf[2][mc0][grp]) + d[0]);
                s_tmpbf[2][mc1][grp]     = f32_to_bf16(bf16_to_f32(s_tmpbf[2][mc1][grp]) + d[1]);
                s_tmpbf[2][mc0][grp + 8] = f32_to_bf16(bf16_to_f32(s_tmpbf[2][mc0][grp + 8]) + d[2]);
                s_tmpbf[2][mc1][grp + 8] = f32_to_bf16(bf16_to_f32(s_tmpbf[2][mc1][grp + 8]) + d[3]);
            }
        }
        __syncthreads();

        if (warp == 0) {
            #pragma unroll
            for (int nj = 0; nj < 2; ++nj) {
                const int c0_n = nj * 8;
                float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                uint32_t a[4], b[2];
                a[0] = *reinterpret_cast<const uint32_t*>(&s_tbf[32 + grp][32 + t4 * 2]);
                a[1] = *reinterpret_cast<const uint32_t*>(&s_tbf[32 + grp + 8][32 + t4 * 2]);
                a[2] = *reinterpret_cast<const uint32_t*>(&s_tbf[32 + grp][32 + t4 * 2 + 8]);
                a[3] = *reinterpret_cast<const uint32_t*>(&s_tbf[32 + grp + 8][32 + t4 * 2 + 8]);
                b[0] = *reinterpret_cast<const uint32_t*>(&s_tmpbf[2][c0_n + grp][t4 * 2]);
                b[1] = *reinterpret_cast<const uint32_t*>(&s_tmpbf[2][c0_n + grp][t4 * 2 + 8]);
                nc_gdp_mma_m16n8k16_bf16(d, a, b, d);
                const int mc0 = c0_n + t4 * 2, mc1 = mc0 + 1;
                s_tbf[32 + grp][mc0]     = f32_to_bf16(-d[0]);
                s_tbf[32 + grp][mc1]     = f32_to_bf16(-d[1]);
                s_tbf[32 + grp + 8][mc0] = f32_to_bf16(-d[2]);
                s_tbf[32 + grp + 8][mc1] = f32_to_bf16(-d[3]);
            }
        }
        __syncthreads();

        __nv_bfloat16 (*s_ut)[48] = reinterpret_cast<__nv_bfloat16 (*)[48]>(s_u);
        for (int i = tid; i < 48 * 32; i += 256) {
            const int r = i >> 5, v = i & 31;
            const float wt = (r < M) ? s_beta[r] : 0.0f;
            s_ut[v][r] = f32_to_bf16(bf16_to_f32(s_v[r][v]) * wt);
        }
        __syncthreads();

        __nv_bfloat16 (*s_wt)[48] = reinterpret_cast<__nv_bfloat16 (*)[48]>(s_dyn + 16384);
        for (int i = tid; i < 48 * 128; i += 256) {
            const int r = i >> 7, d = i & 127;
            const float wt = (r < M) ? (s_beta[r] * s_expG[r]) : 0.0f;
            s_wt[d][r] = f32_to_bf16(bf16_to_f32(s_k[r][d]) * wt);
        }
        __syncthreads();

        for (int tile_id = warp; tile_id < 60; tile_id += 8) {
            const bool is_u = (tile_id >= 48);
            const int sub = is_u ? (tile_id - 48) : tile_id;
            const int bi = is_u ? (sub >> 2) : (sub >> 4);
            const int nj = is_u ? (sub & 3) : (sub & 15);
            const int r0 = bi * 16;
            const int n0 = nj * 8;
            float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            __nv_bfloat16 (*src_b)[48] = is_u ? s_ut : s_wt;
            for (int kk = 0; kk <= r0; kk += 16) {
                uint32_t a[4], b[2];
                a[0] = *reinterpret_cast<const uint32_t*>(&s_tbf[r0 + grp][kk + t4 * 2]);
                a[1] = *reinterpret_cast<const uint32_t*>(&s_tbf[r0 + grp + 8][kk + t4 * 2]);
                a[2] = *reinterpret_cast<const uint32_t*>(&s_tbf[r0 + grp][kk + t4 * 2 + 8]);
                a[3] = *reinterpret_cast<const uint32_t*>(&s_tbf[r0 + grp + 8][kk + t4 * 2 + 8]);
                b[0] = *reinterpret_cast<const uint32_t*>(&src_b[n0 + grp][kk + t4 * 2]);
                b[1] = *reinterpret_cast<const uint32_t*>(&src_b[n0 + grp][kk + t4 * 2 + 8]);
                nc_gdp_mma_m16n8k16_bf16(d, a, b, d);
            }
            const int mr0 = r0 + grp, mr1 = mr0 + 8;
            const int c0_n = n0 + t4 * 2, c1_n = c0_n + 1;
            if (is_u) {
                s_dt[c0_n][mr0] = f32_to_bf16(d[0]);
                s_dt[c1_n][mr0] = f32_to_bf16(d[1]);
                s_dt[c0_n][mr1] = f32_to_bf16(d[2]);
                s_dt[c1_n][mr1] = f32_to_bf16(d[3]);
            } else {
                s_w[mr0][c0_n] = f32_to_bf16(d[0]);
                s_w[mr0][c1_n] = f32_to_bf16(d[1]);
                s_w[mr1][c0_n] = f32_to_bf16(d[2]);
                s_w[mr1][c1_n] = f32_to_bf16(d[3]);
            }
        }
        __syncthreads();

        {
            const int tile_v = warp & 3;
            const int v0 = tile_v * 8;
            #pragma unroll
            for (int tile_m = warp >> 2; tile_m < 3; tile_m += 2) {
                const int r0 = tile_m * 16;
                if (r0 < M) {
                    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    #pragma unroll
                    for (int kk = 0; kk < 128; kk += 16) {
                        uint32_t a[4], b[2];
                        a[0] = *reinterpret_cast<const uint32_t*>(&s_w[r0 + grp][kk + t4 * 2]);
                        a[1] = *reinterpret_cast<const uint32_t*>(&s_w[r0 + grp + 8][kk + t4 * 2]);
                        a[2] = *reinterpret_cast<const uint32_t*>(&s_w[r0 + grp][kk + t4 * 2 + 8]);
                        a[3] = *reinterpret_cast<const uint32_t*>(&s_w[r0 + grp + 8][kk + t4 * 2 + 8]);
                        b[0] = *reinterpret_cast<const uint32_t*>(&s_sbf[v0 + grp][kk + t4 * 2]);
                        b[1] = *reinterpret_cast<const uint32_t*>(&s_sbf[v0 + grp][kk + t4 * 2 + 8]);
                        nc_gdp_mma_m16n8k16_bf16(d, a, b, d);
                    }
                    const int mr0 = r0 + grp, mr1 = mr0 + 8;
                    const int vc0 = v0 + t4 * 2, vc1 = vc0 + 1;
                    const float del00 = (mr0 < M) ? (bf16_to_f32(s_dt[vc0][mr0]) - d[0]) : 0.0f;
                    const float del01 = (mr0 < M) ? (bf16_to_f32(s_dt[vc1][mr0]) - d[1]) : 0.0f;
                    const float del10 = (mr1 < M) ? (bf16_to_f32(s_dt[vc0][mr1]) - d[2]) : 0.0f;
                    const float del11 = (mr1 < M) ? (bf16_to_f32(s_dt[vc1][mr1]) - d[3]) : 0.0f;
                    s_dt[vc0][mr0] = f32_to_bf16(del00);
                    s_dt[vc1][mr0] = f32_to_bf16(del01);
                    s_dt[vc0][mr1] = f32_to_bf16(del10);
                    s_dt[vc1][mr1] = f32_to_bf16(del11);
                }
            }
        }
        __syncthreads();

        if (warp < 4) {
            const int v0 = warp * 8;
            float d_inter[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int kk = 0; kk < 128; kk += 16) {
                uint32_t a[4], b[2];
                a[0] = *reinterpret_cast<const uint32_t*>(&s_q[grp][kk + t4 * 2]);
                a[1] = *reinterpret_cast<const uint32_t*>(&s_q[grp + 8][kk + t4 * 2]);
                a[2] = *reinterpret_cast<const uint32_t*>(&s_q[grp][kk + t4 * 2 + 8]);
                a[3] = *reinterpret_cast<const uint32_t*>(&s_q[grp + 8][kk + t4 * 2 + 8]);
                b[0] = *reinterpret_cast<const uint32_t*>(&s_sbf[v0 + grp][kk + t4 * 2]);
                b[1] = *reinterpret_cast<const uint32_t*>(&s_sbf[v0 + grp][kk + t4 * 2 + 8]);
                nc_gdp_mma_m16n8k16_bf16(d_inter, a, b, d_inter);
            }
            float d_intra[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int kk = 0; kk < 48; kk += 16) {
                uint32_t a[4], b[2];
                a[0] = *reinterpret_cast<const uint32_t*>(&s_p[grp][kk + t4 * 2]);
                a[1] = *reinterpret_cast<const uint32_t*>(&s_p[grp + 8][kk + t4 * 2]);
                a[2] = *reinterpret_cast<const uint32_t*>(&s_p[grp][kk + t4 * 2 + 8]);
                a[3] = *reinterpret_cast<const uint32_t*>(&s_p[grp + 8][kk + t4 * 2 + 8]);
                b[0] = *reinterpret_cast<const uint32_t*>(&s_dt[v0 + grp][kk + t4 * 2]);
                b[1] = *reinterpret_cast<const uint32_t*>(&s_dt[v0 + grp][kk + t4 * 2 + 8]);
                nc_gdp_mma_m16n8k16_bf16(d_intra, a, b, d_intra);
            }
            const int tr0 = grp, tr1 = grp + 8;
            const int vc0 = v0 + t4 * 2, vc1 = vc0 + 1;
            if (tr0 < L) {
                const float g0 = s_expG[tr0 * 3 + 2];
                __nv_bfloat16* row = out + (size_t)(c0 + tr0) * NC_GDP_OUT_DIM + head * NC_GDP_HDV + v_half * 32;
                row[vc0] = f32_to_bf16(fmaf(g0, d_inter[0], d_intra[0]));
                row[vc1] = f32_to_bf16(fmaf(g0, d_inter[1], d_intra[1]));
            }
            if (tr1 < L) {
                const float g1 = s_expG[tr1 * 3 + 2];
                __nv_bfloat16* row = out + (size_t)(c0 + tr1) * NC_GDP_OUT_DIM + head * NC_GDP_HDV + v_half * 32;
                row[vc0] = f32_to_bf16(fmaf(g1, d_inter[2], d_intra[2]));
                row[vc1] = f32_to_bf16(fmaf(g1, d_inter[3], d_intra[3]));
            }
        }

        const float g_end = s_G[M - 1];
        const float eg_end = expf(g_end);
        for (int idx = tid; idx < 48 * 128; idx += 256) {
            const int r = idx >> 7, d = idx & 127;
            const float wt = (r < M) ? expf(g_end - s_G[r]) : 0.0f;
            s_w[r][d] = f32_to_bf16(bf16_to_f32(s_k[r][d]) * wt);
        }
        __syncthreads();
        __nv_bfloat16 (*s_kt)[48] = reinterpret_cast<__nv_bfloat16 (*)[48]>(s_k);
        for (int idx = tid; idx < 48 * 128; idx += 256) {
            const int r = idx >> 7, d = idx & 127;
            s_kt[d][r] = s_w[r][d];
        }
        __syncthreads();

        float (*s_upd)[128] = reinterpret_cast<float (*)[128]>(s_dyn + 28672);
        const int v_tile = warp >> 2;
        const int d_tile = warp & 3;
        #pragma unroll
        for (int ds = 0; ds < 4; ++ds) {
            const int v0 = v_tile * 16;
            const int d0 = (d_tile * 4 + ds) * 8;
            float d_upd[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int kk = 0; kk < 48; kk += 16) {
                uint32_t a[4], b[2];
                a[0] = *reinterpret_cast<const uint32_t*>(&s_dt[v0 + grp][kk + t4 * 2]);
                a[1] = *reinterpret_cast<const uint32_t*>(&s_dt[v0 + grp + 8][kk + t4 * 2]);
                a[2] = *reinterpret_cast<const uint32_t*>(&s_dt[v0 + grp][kk + t4 * 2 + 8]);
                a[3] = *reinterpret_cast<const uint32_t*>(&s_dt[v0 + grp + 8][kk + t4 * 2 + 8]);
                b[0] = *reinterpret_cast<const uint32_t*>(&s_kt[d0 + grp][kk + t4 * 2]);
                b[1] = *reinterpret_cast<const uint32_t*>(&s_kt[d0 + grp][kk + t4 * 2 + 8]);
                nc_gdp_mma_m16n8k16_bf16(d_upd, a, b, d_upd);
            }
            const int vr0 = v0 + grp, vr1 = vr0 + 8;
            const int dc0 = d0 + t4 * 2, dc1 = dc0 + 1;
            s_upd[vr0][dc0] = d_upd[0];
            s_upd[vr0][dc1] = d_upd[1];
            s_upd[vr1][dc0] = d_upd[2];
            s_upd[vr1][dc1] = d_upd[3];
        }
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int kc = (i * 8 + k_group) * 4;
            S[4 * i + 0] = fmaf(eg_end, S[4 * i + 0], s_upd[v_local][kc + 0]);
            S[4 * i + 1] = fmaf(eg_end, S[4 * i + 1], s_upd[v_local][kc + 1]);
            S[4 * i + 2] = fmaf(eg_end, S[4 * i + 2], s_upd[v_local][kc + 2]);
            S[4 * i + 3] = fmaf(eg_end, S[4 * i + 3], s_upd[v_local][kc + 3]);
        }
        __syncthreads();
    }

    if (write_back_state) {
        float4* s_out4 = reinterpret_cast<float4*>(s_base);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            s_out4[i * 8 + k_group] = make_float4(S[4 * i], S[4 * i + 1], S[4 * i + 2], S[4 * i + 3]);
        }
    }
}

__device__ __forceinline__ uint2 nc_gdp_ld_conv_u2(
    const __nv_bfloat16* __restrict__ qkv_gate,
    const __nv_bfloat16* __restrict__ c_st,
    int t_abs,
    int seq_rel,
    int tap_j,
    int ch_vec
) {
    const int need = 3 - tap_j;
    const __nv_bfloat16* ptr = (seq_rel >= need)
        ? (qkv_gate + (size_t)(t_abs - need) * NC_GDP_QKV_GATE + ch_vec)
        : (c_st + (size_t)(seq_rel + tap_j) * NC_GDP_CONV_DIM + ch_vec);
    return *reinterpret_cast<const uint2*>(ptr);
}

__device__ __forceinline__ __nv_bfloat16 nc_gdp_ld_conv_bf16(
    const __nv_bfloat16* __restrict__ qkv_gate,
    const __nv_bfloat16* __restrict__ c_st,
    int t_abs,
    int seq_rel,
    int tap_j,
    int ch
) {
    const int need = 3 - tap_j;
    return (seq_rel >= need)
        ? qkv_gate[(size_t)(t_abs - need) * NC_GDP_QKV_GATE + ch]
        : c_st[(size_t)(seq_rel + tap_j) * NC_GDP_CONV_DIM + ch];
}

__device__ __forceinline__ __nv_bfloat16 nc_gdp_conv1_eval(
    const __nv_bfloat16* __restrict__ qkv_gate,
    const __nv_bfloat16* __restrict__ c_st,
    const float* __restrict__ conv_w,
    int t_abs,
    int seq_rel,
    int ch
) {
    const float h0 = bf16_to_f32(nc_gdp_ld_conv_bf16(qkv_gate, c_st, t_abs, seq_rel, 0, ch));
    const float h1 = bf16_to_f32(nc_gdp_ld_conv_bf16(qkv_gate, c_st, t_abs, seq_rel, 1, ch));
    const float h2 = bf16_to_f32(nc_gdp_ld_conv_bf16(qkv_gate, c_st, t_abs, seq_rel, 2, ch));
    const float x  = bf16_to_f32(qkv_gate[(size_t)t_abs * NC_GDP_QKV_GATE + ch]);
    const float w0 = conv_w[0 * NC_GDP_CONV_DIM + ch];
    const float w1 = conv_w[1 * NC_GDP_CONV_DIM + ch];
    const float w2 = conv_w[2 * NC_GDP_CONV_DIM + ch];
    const float w3 = conv_w[3 * NC_GDP_CONV_DIM + ch];
    return f32_to_bf16(silu_f(fmaf(h0, w0, fmaf(h1, w1, fmaf(h2, w2, x * w3)))));
}

template <bool SMEM_AB>
__device__ __forceinline__ void nc_gdp_pchunk_wy_ab_impl(
    const __nv_bfloat16* __restrict__ qkv_gate,
    const float* __restrict__ conv_w,
    const __nv_bfloat16* __restrict__ decay_beta,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    const __nv_bfloat16* __restrict__ conv_slab,
    __nv_bfloat16* __restrict__ buf_A,
    __nv_bfloat16* __restrict__ buf_B,
    __nv_bfloat16* __restrict__ buf_Qeff,
    __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ seq_starts,
    const int32_t* __restrict__ slot_ids,
    int gdp_layer,
    int seq_idx,
    int win_off,
    int win_len,
    int num_chunks,
    uint8_t* s_arena,
    __nv_bfloat16 (*s_A)[128],
    __nv_bfloat16 (*s_B)[128]
) {
    if constexpr (!SMEM_AB) {
        (void)s_A;
        (void)s_B;
    }
    const int head = blockIdx.x;
    const int chunk = blockIdx.y;
    if (head >= NC_GDP_NH || chunk >= num_chunks) return;
    const int slot = slot_ids[seq_idx];
    const int t0 = seq_starts[seq_idx];
    const int t1 = seq_starts[seq_idx + 1];
    if (slot < 0 || t0 >= t1 || win_len <= 0) return;

    const int win_start = t0 + win_off;
    const int c_off = chunk * 128;
    if (c_off >= win_len) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int t4 = lane & 3;
    const float exp_a = expf(a_log[head]);
    const float bias_h = dt_bias[head];
    const float q_scale = rsqrtf((float)NC_GDP_HDK);

    const __nv_bfloat16* c_st = conv_slab + ((size_t)slot * 32 + gdp_layer) * 3 * NC_GDP_CONV_DIM;
    const size_t ab_off = (size_t)chunk * NC_GDP_NH + head;
    __nv_bfloat16* A_g = buf_A + ab_off * (128 * 128);
    __nv_bfloat16* B_g = buf_B + ab_off * (64 * 128);

    __nv_bfloat16 (*s_k)[128]   = reinterpret_cast<__nv_bfloat16 (*)[128]>(s_arena + 0);
    __nv_bfloat16 (*s_abf)[48]  = reinterpret_cast<__nv_bfloat16 (*)[48]>(s_arena + 0);
    __nv_bfloat16 (*s_u)[64]    = reinterpret_cast<__nv_bfloat16 (*)[64]>(s_arena + 0);
    __nv_bfloat16 (*s_dbt)[48]  = reinterpret_cast<__nv_bfloat16 (*)[48]>(s_arena + 0);
    __nv_bfloat16 (*s_tcol)[16][16]  = reinterpret_cast<__nv_bfloat16 (*)[16][16]>(s_arena + 4608);
    __nv_bfloat16 (*s_tmpbf)[16][16] = reinterpret_cast<__nv_bfloat16 (*)[16][16]>(s_arena + 6144);
    __nv_bfloat16 (*s_tcol10)[16]    = reinterpret_cast<__nv_bfloat16 (*)[16]>(s_arena + 7680);
    __nv_bfloat16 (*s_ut)[48]   = reinterpret_cast<__nv_bfloat16 (*)[48]>(s_arena + 6144);
    __nv_bfloat16 (*s_wt)[48]   = reinterpret_cast<__nv_bfloat16 (*)[48]>(s_arena + 6144);
    __nv_bfloat16 (*s_tile)[128] = reinterpret_cast<__nv_bfloat16 (*)[128]>(s_arena + 10240);
    float (*s_a)[48]            = reinterpret_cast<float (*)[48]>(s_arena + 18432);
    __nv_bfloat16 (*s_w)[128]   = reinterpret_cast<__nv_bfloat16 (*)[128]>(s_arena + 18432);
    __nv_bfloat16 (*s_kt)[48]   = reinterpret_cast<__nv_bfloat16 (*)[48]>(s_arena + 18432);
    __nv_bfloat16 (*s_qhat)[128]   = reinterpret_cast<__nv_bfloat16 (*)[128]>(s_arena + 30720);
    __nv_bfloat16 (*s_ointra)[64]  = reinterpret_cast<__nv_bfloat16 (*)[64]>(s_arena + 34816);
    __nv_bfloat16 (*s_dat)[48]     = reinterpret_cast<__nv_bfloat16 (*)[48]>(s_arena + 34816);
    __nv_bfloat16 (*s_q)[128]      = reinterpret_cast<__nv_bfloat16 (*)[128]>(s_arena + 36864);
    __nv_bfloat16 (*s_dbt_stage)[48] = reinterpret_cast<__nv_bfloat16 (*)[48]>(s_arena + 36864);
    __nv_bfloat16 (*s_p)[48]    = reinterpret_cast<__nv_bfloat16 (*)[48]>(s_arena + 40960);
    __nv_bfloat16 (*s_tbf)[48]  = reinterpret_cast<__nv_bfloat16 (*)[48]>(s_arena + 42496);
    float* s_G                  = reinterpret_cast<float*>(s_arena + 47104);
    float* s_beta               = reinterpret_cast<float*>(s_arena + 47296);
    float* s_expG               = reinterpret_cast<float*>(s_arena + 47488);
    float* s_logg               = reinterpret_cast<float*>(s_arena + 47680);

    __nv_bfloat16 (*s_v_tmp)[64] = reinterpret_cast<__nv_bfloat16 (*)[64]>(s_arena + 12288);
    const int n_subs = min(8, (win_len - c_off + 15) >> 4);
    for (int sub = 0; sub < n_subs; ++sub) {
        const int t_rel = c_off + (sub << 4);
        const int L = min(16, win_len - t_rel);
        const int M = L * 3;
        const bool has_prev = (sub > 0);
        const int s_seq_rel = win_off + t_rel;
        const int s_t_abs = t0 + s_seq_rel;

        if (tid < 128) {
            const int ch_cv = (warp == 3)
                ? (head * NC_GDP_HDK + (lane << 2))
                : (NC_GDP_QDIM + (head * 3 + warp) * NC_GDP_HDK + (lane << 2));
            uint2 h0 = nc_gdp_ld_conv_u2(qkv_gate, c_st, s_t_abs, s_seq_rel, 0, ch_cv);
            uint2 h1 = nc_gdp_ld_conv_u2(qkv_gate, c_st, s_t_abs, s_seq_rel, 1, ch_cv);
            uint2 h2 = nc_gdp_ld_conv_u2(qkv_gate, c_st, s_t_abs, s_seq_rel, 2, ch_cv);
            const float4 w0 = *reinterpret_cast<const float4*>(conv_w + 0 * NC_GDP_CONV_DIM + ch_cv);
            const float4 w1 = *reinterpret_cast<const float4*>(conv_w + 1 * NC_GDP_CONV_DIM + ch_cv);
            const float4 w2 = *reinterpret_cast<const float4*>(conv_w + 2 * NC_GDP_CONV_DIM + ch_cv);
            const float4 w3 = *reinterpret_cast<const float4*>(conv_w + 3 * NC_GDP_CONV_DIM + ch_cv);
            const bool is_q = (warp == 3);
            for (int tok_rel = 0; tok_rel < 16; ++tok_rel) {
                __nv_bfloat16* dst = is_q ? s_q[tok_rel] : s_k[tok_rel * 3 + warp];
                if (tok_rel < L) {
                    const uint2 u3 = *reinterpret_cast<const uint2*>(
                        qkv_gate + (size_t)(s_t_abs + tok_rel) * NC_GDP_QKV_GATE + ch_cv);
                    const float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&h0.x));
                    const float2 b0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&h0.y));
                    const float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&h1.x));
                    const float2 b1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&h1.y));
                    const float2 a2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&h2.x));
                    const float2 b2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&h2.y));
                    const float2 a3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u3.x));
                    const float2 b3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u3.y));
                    h0 = h1; h1 = h2; h2 = u3;
                    const float f0 = bf16_to_f32(f32_to_bf16(silu_f(fmaf(a0.x, w0.x, fmaf(a1.x, w1.x, fmaf(a2.x, w2.x, a3.x * w3.x))))));
                    const float f1 = bf16_to_f32(f32_to_bf16(silu_f(fmaf(a0.y, w0.y, fmaf(a1.y, w1.y, fmaf(a2.y, w2.y, a3.y * w3.y))))));
                    const float f2 = bf16_to_f32(f32_to_bf16(silu_f(fmaf(b0.x, w0.z, fmaf(b1.x, w1.z, fmaf(b2.x, w2.z, b3.x * w3.z))))));
                    const float f3 = bf16_to_f32(f32_to_bf16(silu_f(fmaf(b0.y, w0.w, fmaf(b1.y, w1.w, fmaf(b2.y, w2.w, b3.y * w3.w))))));
                    const float ss = warp_reduce_sum_all(fmaf(f0, f0, fmaf(f1, f1, fmaf(f2, f2, f3 * f3))));
                    const float nm = rsqrtf(ss + 1e-6f) * (is_q ? q_scale : 1.0f);
                    *reinterpret_cast<uint2*>(dst + (lane << 2)) =
                        make_uint2(nc_gdp_pack_bf16(f0 * nm, f1 * nm), nc_gdp_pack_bf16(f2 * nm, f3 * nm));
                } else {
                    *reinterpret_cast<uint2*>(dst + (lane << 2)) = make_uint2(0u, 0u);
                }
            }
        } else if (tid < 176) {
            const int tv = tid - 128;
            const int r_id = tv >> 4;
            const int col4 = tv & 15;
            const int ch_v = NC_GDP_QDIM + NC_GDP_KDIM + (head * 3 + r_id) * NC_GDP_HDV + (col4 << 2);
            uint2 h0 = nc_gdp_ld_conv_u2(qkv_gate, c_st, s_t_abs, s_seq_rel, 0, ch_v);
            uint2 h1 = nc_gdp_ld_conv_u2(qkv_gate, c_st, s_t_abs, s_seq_rel, 1, ch_v);
            uint2 h2 = nc_gdp_ld_conv_u2(qkv_gate, c_st, s_t_abs, s_seq_rel, 2, ch_v);
            const float4 w0 = *reinterpret_cast<const float4*>(conv_w + 0 * NC_GDP_CONV_DIM + ch_v);
            const float4 w1 = *reinterpret_cast<const float4*>(conv_w + 1 * NC_GDP_CONV_DIM + ch_v);
            const float4 w2 = *reinterpret_cast<const float4*>(conv_w + 2 * NC_GDP_CONV_DIM + ch_v);
            const float4 w3 = *reinterpret_cast<const float4*>(conv_w + 3 * NC_GDP_CONV_DIM + ch_v);
            for (int tok_rel = 0; tok_rel < 16; ++tok_rel) {
                uint2* dst = reinterpret_cast<uint2*>(&s_v_tmp[tok_rel * 3 + r_id][col4 << 2]);
                if (tok_rel < L) {
                    const uint2 u3 = *reinterpret_cast<const uint2*>(
                        qkv_gate + (size_t)(s_t_abs + tok_rel) * NC_GDP_QKV_GATE + ch_v);
                    const float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&h0.x));
                    const float2 b0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&h0.y));
                    const float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&h1.x));
                    const float2 b1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&h1.y));
                    const float2 a2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&h2.x));
                    const float2 b2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&h2.y));
                    const float2 a3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u3.x));
                    const float2 b3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u3.y));
                    h0 = h1; h1 = h2; h2 = u3;
                    const float f0 = silu_f(fmaf(a0.x, w0.x, fmaf(a1.x, w1.x, fmaf(a2.x, w2.x, a3.x * w3.x))));
                    const float f1 = silu_f(fmaf(a0.y, w0.y, fmaf(a1.y, w1.y, fmaf(a2.y, w2.y, a3.y * w3.y))));
                    const float f2 = silu_f(fmaf(b0.x, w0.z, fmaf(b1.x, w1.z, fmaf(b2.x, w2.z, b3.x * w3.z))));
                    const float f3 = silu_f(fmaf(b0.y, w0.w, fmaf(b1.y, w1.w, fmaf(b2.y, w2.w, b3.y * w3.w))));
                    *dst = make_uint2(nc_gdp_pack_bf16(f0, f1), nc_gdp_pack_bf16(f2, f3));
                } else {
                    *dst = make_uint2(0u, 0u);
                }
            }
        } else if (tid >= 192 && tid < 208) {
            const int u = tid - 192;
            if (u < L) {
                const __nv_bfloat16* db_row = decay_beta + (size_t)(win_start + t_rel + u) * NC_GDP_DB_DIM;
                const float d_in = bf16_to_f32(db_row[head]) + bias_h;
                const float sp = (d_in <= 20.0f) ? log1pf(expf(d_in)) : d_in;
                s_logg[u] = -exp_a * sp;
                s_beta[u * 3 + 0] = sigmoid_f(bf16_to_f32(db_row[NC_GDP_NH + head * 3 + 0]));
                s_beta[u * 3 + 1] = sigmoid_f(bf16_to_f32(db_row[NC_GDP_NH + head * 3 + 1]));
                s_beta[u * 3 + 2] = sigmoid_f(bf16_to_f32(db_row[NC_GDP_NH + head * 3 + 2]));
            } else {
                s_logg[u] = 0.0f;
                s_beta[u * 3 + 0] = 0.0f;
                s_beta[u * 3 + 1] = 0.0f;
                s_beta[u * 3 + 2] = 0.0f;
            }
        }
        __syncthreads();

        if (tid == 0) {
            float gsum = 0.0f;
            for (int u = 0; u < 16; ++u) {
                gsum += s_logg[u];
                s_G[u * 3 + 0] = gsum;
                s_G[u * 3 + 1] = gsum;
                s_G[u * 3 + 2] = gsum;
                const float eg = expf(gsum);
                s_expG[u * 3 + 0] = eg;
                s_expG[u * 3 + 1] = eg;
                s_expG[u * 3 + 2] = eg;
            }
        }
        uint32_t v_reg[6];
        #pragma unroll
        for (int i = 0; i < 6; ++i) {
            const int vi = i * 256 + tid;
            const int vr = vi >> 5;
            const int vc = (vi & 31) << 1;
            v_reg[i] = *reinterpret_cast<const uint32_t*>(&s_v_tmp[vr][vc]);
        }
        uint32_t k_reg[12];
        #pragma unroll
        for (int i = 0; i < 12; ++i) {
            const int ki = i * 256 + tid;
            const int kr = ki >> 6;
            const int kc = (ki & 63) << 1;
            k_reg[i] = *reinterpret_cast<const uint32_t*>(&s_k[kr][kc]);
        }
        __syncthreads();

        for (int tile_id = warp; tile_id < 9; tile_id += 8) {
            const int bi = tile_id / 3;
            const int bj = tile_id - bi * 3;
            if (bi >= bj) {
                float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float d1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                const int r0 = bi * 16;
                const int col0 = bj * 16;
                #pragma unroll
                for (int kk = 0; kk < 128; kk += 16) {
                    uint32_t a[4], b0[2], b1[2];
                    a[0] = *reinterpret_cast<const uint32_t*>(&s_k[r0 + grp][kk + t4 * 2]);
                    a[1] = *reinterpret_cast<const uint32_t*>(&s_k[r0 + grp + 8][kk + t4 * 2]);
                    a[2] = *reinterpret_cast<const uint32_t*>(&s_k[r0 + grp][kk + t4 * 2 + 8]);
                    a[3] = *reinterpret_cast<const uint32_t*>(&s_k[r0 + grp + 8][kk + t4 * 2 + 8]);
                    b0[0] = *reinterpret_cast<const uint32_t*>(&s_k[col0 + grp][kk + t4 * 2]);
                    b0[1] = *reinterpret_cast<const uint32_t*>(&s_k[col0 + grp][kk + t4 * 2 + 8]);
                    b1[0] = *reinterpret_cast<const uint32_t*>(&s_k[col0 + 8 + grp][kk + t4 * 2]);
                    b1[1] = *reinterpret_cast<const uint32_t*>(&s_k[col0 + 8 + grp][kk + t4 * 2 + 8]);
                    nc_gdp_mma_m16n8k16_bf16(d0, a, b0, d0);
                    nc_gdp_mma_m16n8k16_bf16(d1, a, b1, d1);
                }
                const int mr0 = r0 + grp, mr1 = mr0 + 8;
                const int mc0 = col0 + t4 * 2, mc1 = mc0 + 1;
                const int mc2 = mc0 + 8, mc3 = mc1 + 8;
                s_a[mr0][mc0] = (mr0 > mc0 && mr0 < M && mc0 < M) ? (s_beta[mr0] * expf(s_G[mr0] - s_G[mc0]) * d0[0]) : 0.0f;
                s_a[mr0][mc1] = (mr0 > mc1 && mr0 < M && mc1 < M) ? (s_beta[mr0] * expf(s_G[mr0] - s_G[mc1]) * d0[1]) : 0.0f;
                s_a[mr1][mc0] = (mr1 > mc0 && mr1 < M && mc0 < M) ? (s_beta[mr1] * expf(s_G[mr1] - s_G[mc0]) * d0[2]) : 0.0f;
                s_a[mr1][mc1] = (mr1 > mc1 && mr1 < M && mc1 < M) ? (s_beta[mr1] * expf(s_G[mr1] - s_G[mc1]) * d0[3]) : 0.0f;
                s_a[mr0][mc2] = (mr0 > mc2 && mr0 < M && mc2 < M) ? (s_beta[mr0] * expf(s_G[mr0] - s_G[mc2]) * d1[0]) : 0.0f;
                s_a[mr0][mc3] = (mr0 > mc3 && mr0 < M && mc3 < M) ? (s_beta[mr0] * expf(s_G[mr0] - s_G[mc3]) * d1[1]) : 0.0f;
                s_a[mr1][mc2] = (mr1 > mc2 && mr1 < M && mc2 < M) ? (s_beta[mr1] * expf(s_G[mr1] - s_G[mc2]) * d1[2]) : 0.0f;
                s_a[mr1][mc3] = (mr1 > mc3 && mr1 < M && mc3 < M) ? (s_beta[mr1] * expf(s_G[mr1] - s_G[mc3]) * d1[3]) : 0.0f;
            }
        }
        if (warp < 6) {
            const int col0 = warp * 8;
            float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int kk = 0; kk < 128; kk += 16) {
                uint32_t a[4], b[2];
                a[0] = *reinterpret_cast<const uint32_t*>(&s_q[grp][kk + t4 * 2]);
                a[1] = *reinterpret_cast<const uint32_t*>(&s_q[grp + 8][kk + t4 * 2]);
                a[2] = *reinterpret_cast<const uint32_t*>(&s_q[grp][kk + t4 * 2 + 8]);
                a[3] = *reinterpret_cast<const uint32_t*>(&s_q[grp + 8][kk + t4 * 2 + 8]);
                b[0] = *reinterpret_cast<const uint32_t*>(&s_k[col0 + grp][kk + t4 * 2]);
                b[1] = *reinterpret_cast<const uint32_t*>(&s_k[col0 + grp][kk + t4 * 2 + 8]);
                nc_gdp_mma_m16n8k16_bf16(d, a, b, d);
            }
            const int t_a = grp, t_b = grp + 8;
            const int ci0 = col0 + t4 * 2, ci1 = ci0 + 1;
            const int ia = t_a * 3 + 2, ib = t_b * 3 + 2;
            s_p[t_a][ci0] = f32_to_bf16((t_a < L && ci0 <= ia && ci0 < M) ? (expf(s_G[ia] - s_G[ci0]) * d[0]) : 0.0f);
            s_p[t_a][ci1] = f32_to_bf16((t_a < L && ci1 <= ia && ci1 < M) ? (expf(s_G[ia] - s_G[ci1]) * d[1]) : 0.0f);
            s_p[t_b][ci0] = f32_to_bf16((t_b < L && ci0 <= ib && ci0 < M) ? (expf(s_G[ib] - s_G[ci0]) * d[2]) : 0.0f);
            s_p[t_b][ci1] = f32_to_bf16((t_b < L && ci1 <= ib && ci1 < M) ? (expf(s_G[ib] - s_G[ci1]) * d[3]) : 0.0f);
        }
        __syncthreads();

        for (int r = warp; r < 48; r += 8) {
            for (int c = lane; c < 48; c += 32) {
                if (r < c) s_a[r][c] = 0.0f;
                s_tbf[r][c] = f32_to_bf16((r == c) ? 1.0f : 0.0f);
            }
        }
        __syncthreads();

        if (warp < 3) {
            const int off = warp * 16;
            const int row_i = lane & 15;
            if (lane < 16) {
                for (int r = 1; r < 16; ++r) {
                    if (row_i < r) {
                        float sum = -s_a[off + r][off + row_i];
                        for (int k = row_i + 1; k < r; ++k) {
                            sum = fmaf(-s_a[off + r][off + k], bf16_to_f32(s_tbf[off + k][off + row_i]), sum);
                        }
                        s_tbf[off + r][off + row_i] = f32_to_bf16(sum);
                    }
                    __syncwarp(0x0000FFFFu);
                }
            }
        }
        __syncthreads();

        for (int r = warp; r < 48; r += 8) {
            const int clim = (r >= 32) ? 32 : 16;
            for (int c = lane; c < 48; c += 32) {
                s_abf[r][c] = f32_to_bf16((r >= 16 && c < clim) ? s_a[r][c] : 0.0f);
            }
        }
        for (int i = tid; i < 3 * 256; i += 256) {
            const int bi = i >> 8, rc = i & 255;
            const int r = rc >> 4, c = rc & 15;
            s_tcol[bi][c][r] = s_tbf[bi * 16 + r][bi * 16 + c];
        }
        __syncthreads();

        if (warp < 3) {
            const int ar0 = (warp == 0) ? 16 : 32;
            const int ac0 = (warp == 1) ? 16 : 0;
            const int tb = (warp == 1) ? 1 : 0;
            #pragma unroll
            for (int nj = 0; nj < 2; ++nj) {
                const int c0_n = nj * 8;
                float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                uint32_t a[4], b[2];
                a[0] = *reinterpret_cast<const uint32_t*>(&s_abf[ar0 + grp][ac0 + t4 * 2]);
                a[1] = *reinterpret_cast<const uint32_t*>(&s_abf[ar0 + grp + 8][ac0 + t4 * 2]);
                a[2] = *reinterpret_cast<const uint32_t*>(&s_abf[ar0 + grp][ac0 + t4 * 2 + 8]);
                a[3] = *reinterpret_cast<const uint32_t*>(&s_abf[ar0 + grp + 8][ac0 + t4 * 2 + 8]);
                b[0] = *reinterpret_cast<const uint32_t*>(&s_tcol[tb][c0_n + grp][t4 * 2]);
                b[1] = *reinterpret_cast<const uint32_t*>(&s_tcol[tb][c0_n + grp][t4 * 2 + 8]);
                nc_gdp_mma_m16n8k16_bf16(d, a, b, d);
                const int mc0 = c0_n + t4 * 2, mc1 = mc0 + 1;
                s_tmpbf[warp][mc0][grp]     = f32_to_bf16(d[0]);
                s_tmpbf[warp][mc1][grp]     = f32_to_bf16(d[1]);
                s_tmpbf[warp][mc0][grp + 8] = f32_to_bf16(d[2]);
                s_tmpbf[warp][mc1][grp + 8] = f32_to_bf16(d[3]);
            }
        }
        __syncthreads();

        if (warp < 2) {
            const int tr0 = (warp + 1) * 16;
            const int tc0 = warp * 16;
            #pragma unroll
            for (int nj = 0; nj < 2; ++nj) {
                const int c0_n = nj * 8;
                float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                uint32_t a[4], b[2];
                a[0] = *reinterpret_cast<const uint32_t*>(&s_tbf[tr0 + grp][tr0 + t4 * 2]);
                a[1] = *reinterpret_cast<const uint32_t*>(&s_tbf[tr0 + grp + 8][tr0 + t4 * 2]);
                a[2] = *reinterpret_cast<const uint32_t*>(&s_tbf[tr0 + grp][tr0 + t4 * 2 + 8]);
                a[3] = *reinterpret_cast<const uint32_t*>(&s_tbf[tr0 + grp + 8][tr0 + t4 * 2 + 8]);
                b[0] = *reinterpret_cast<const uint32_t*>(&s_tmpbf[warp][c0_n + grp][t4 * 2]);
                b[1] = *reinterpret_cast<const uint32_t*>(&s_tmpbf[warp][c0_n + grp][t4 * 2 + 8]);
                nc_gdp_mma_m16n8k16_bf16(d, a, b, d);
                const int mc0 = c0_n + t4 * 2, mc1 = mc0 + 1;
                const __nv_bfloat16 v0 = f32_to_bf16(-d[0]), v1 = f32_to_bf16(-d[1]);
                const __nv_bfloat16 v2 = f32_to_bf16(-d[2]), v3 = f32_to_bf16(-d[3]);
                s_tbf[tr0 + grp][tc0 + mc0]     = v0;
                s_tbf[tr0 + grp][tc0 + mc1]     = v1;
                s_tbf[tr0 + grp + 8][tc0 + mc0] = v2;
                s_tbf[tr0 + grp + 8][tc0 + mc1] = v3;
                if (warp == 0) {
                    s_tcol10[mc0][grp]     = v0;
                    s_tcol10[mc1][grp]     = v1;
                    s_tcol10[mc0][grp + 8] = v2;
                    s_tcol10[mc1][grp + 8] = v3;
                }
            }
        }
        __syncthreads();

        if (warp == 0) {
            #pragma unroll
            for (int nj = 0; nj < 2; ++nj) {
                const int c0_n = nj * 8;
                float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                uint32_t a[4], b[2];
                a[0] = *reinterpret_cast<const uint32_t*>(&s_abf[32 + grp][16 + t4 * 2]);
                a[1] = *reinterpret_cast<const uint32_t*>(&s_abf[32 + grp + 8][16 + t4 * 2]);
                a[2] = *reinterpret_cast<const uint32_t*>(&s_abf[32 + grp][16 + t4 * 2 + 8]);
                a[3] = *reinterpret_cast<const uint32_t*>(&s_abf[32 + grp + 8][16 + t4 * 2 + 8]);
                b[0] = *reinterpret_cast<const uint32_t*>(&s_tcol10[c0_n + grp][t4 * 2]);
                b[1] = *reinterpret_cast<const uint32_t*>(&s_tcol10[c0_n + grp][t4 * 2 + 8]);
                nc_gdp_mma_m16n8k16_bf16(d, a, b, d);
                const int mc0 = c0_n + t4 * 2, mc1 = mc0 + 1;
                s_tmpbf[2][mc0][grp]     = f32_to_bf16(bf16_to_f32(s_tmpbf[2][mc0][grp]) + d[0]);
                s_tmpbf[2][mc1][grp]     = f32_to_bf16(bf16_to_f32(s_tmpbf[2][mc1][grp]) + d[1]);
                s_tmpbf[2][mc0][grp + 8] = f32_to_bf16(bf16_to_f32(s_tmpbf[2][mc0][grp + 8]) + d[2]);
                s_tmpbf[2][mc1][grp + 8] = f32_to_bf16(bf16_to_f32(s_tmpbf[2][mc1][grp + 8]) + d[3]);
            }
        }
        __syncthreads();

        if (warp == 0) {
            #pragma unroll
            for (int nj = 0; nj < 2; ++nj) {
                const int c0_n = nj * 8;
                float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                uint32_t a[4], b[2];
                a[0] = *reinterpret_cast<const uint32_t*>(&s_tbf[32 + grp][32 + t4 * 2]);
                a[1] = *reinterpret_cast<const uint32_t*>(&s_tbf[32 + grp + 8][32 + t4 * 2]);
                a[2] = *reinterpret_cast<const uint32_t*>(&s_tbf[32 + grp][32 + t4 * 2 + 8]);
                a[3] = *reinterpret_cast<const uint32_t*>(&s_tbf[32 + grp + 8][32 + t4 * 2 + 8]);
                b[0] = *reinterpret_cast<const uint32_t*>(&s_tmpbf[2][c0_n + grp][t4 * 2]);
                b[1] = *reinterpret_cast<const uint32_t*>(&s_tmpbf[2][c0_n + grp][t4 * 2 + 8]);
                nc_gdp_mma_m16n8k16_bf16(d, a, b, d);
                const int mc0 = c0_n + t4 * 2, mc1 = mc0 + 1;
                s_tbf[32 + grp][mc0]     = f32_to_bf16(-d[0]);
                s_tbf[32 + grp][mc1]     = f32_to_bf16(-d[1]);
                s_tbf[32 + grp + 8][mc0] = f32_to_bf16(-d[2]);
                s_tbf[32 + grp + 8][mc1] = f32_to_bf16(-d[3]);
            }
        }
        __syncthreads();

        #pragma unroll
        for (int i = 0; i < 6; ++i) {
            const int vi = i * 256 + tid;
            const int r = vi >> 5;
            const int v0_col = (vi & 31) << 1;
            const float wt = (r < M) ? s_beta[r] : 0.0f;
            const float2 vf = bf162_to_f2(*reinterpret_cast<const __nv_bfloat162*>(&v_reg[i]));
            s_ut[v0_col + 0][r] = f32_to_bf16(vf.x * wt);
            s_ut[v0_col + 1][r] = f32_to_bf16(vf.y * wt);
        }
        __syncthreads();

        for (int tile_id = warp; tile_id < 24; tile_id += 8) {
            const int bi = tile_id >> 3;
            const int nj = tile_id & 7;
            const int r0 = bi * 16;
            const int n0 = nj * 8;
            float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int kk = 0; kk <= r0; kk += 16) {
                uint32_t a[4], b[2];
                a[0] = *reinterpret_cast<const uint32_t*>(&s_tbf[r0 + grp][kk + t4 * 2]);
                a[1] = *reinterpret_cast<const uint32_t*>(&s_tbf[r0 + grp + 8][kk + t4 * 2]);
                a[2] = *reinterpret_cast<const uint32_t*>(&s_tbf[r0 + grp][kk + t4 * 2 + 8]);
                a[3] = *reinterpret_cast<const uint32_t*>(&s_tbf[r0 + grp + 8][kk + t4 * 2 + 8]);
                b[0] = *reinterpret_cast<const uint32_t*>(&s_ut[n0 + grp][kk + t4 * 2]);
                b[1] = *reinterpret_cast<const uint32_t*>(&s_ut[n0 + grp][kk + t4 * 2 + 8]);
                nc_gdp_mma_m16n8k16_bf16(d, a, b, d);
            }
            const int mr0 = r0 + grp, mr1 = mr0 + 8;
            const int vc0 = n0 + t4 * 2, vc1 = vc0 + 1;
            s_u[mr0][vc0] = f32_to_bf16(d[0]);
            s_u[mr0][vc1] = f32_to_bf16(d[1]);
            s_u[mr1][vc0] = f32_to_bf16(d[2]);
            s_u[mr1][vc1] = f32_to_bf16(d[3]);
        }
        __syncthreads();

        #pragma unroll
        for (int i = 0; i < 12; ++i) {
            const int ki = i * 256 + tid;
            const int r = ki >> 6;
            const int d0 = (ki & 63) << 1;
            const float wt = (r < M) ? (s_beta[r] * s_expG[r]) : 0.0f;
            const float2 kf = bf162_to_f2(*reinterpret_cast<const __nv_bfloat162*>(&k_reg[i]));
            s_wt[d0 + 0][r] = f32_to_bf16(kf.x * wt);
            s_wt[d0 + 1][r] = f32_to_bf16(kf.y * wt);
        }
        __syncthreads();

        for (int tile_id = warp; tile_id < 48; tile_id += 8) {
            const int bi = tile_id >> 4;
            const int nj = tile_id & 15;
            const int r0 = bi * 16;
            const int n0 = nj * 8;
            float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int kk = 0; kk <= r0; kk += 16) {
                uint32_t a[4], b[2];
                a[0] = *reinterpret_cast<const uint32_t*>(&s_tbf[r0 + grp][kk + t4 * 2]);
                a[1] = *reinterpret_cast<const uint32_t*>(&s_tbf[r0 + grp + 8][kk + t4 * 2]);
                a[2] = *reinterpret_cast<const uint32_t*>(&s_tbf[r0 + grp][kk + t4 * 2 + 8]);
                a[3] = *reinterpret_cast<const uint32_t*>(&s_tbf[r0 + grp + 8][kk + t4 * 2 + 8]);
                b[0] = *reinterpret_cast<const uint32_t*>(&s_wt[n0 + grp][kk + t4 * 2]);
                b[1] = *reinterpret_cast<const uint32_t*>(&s_wt[n0 + grp][kk + t4 * 2 + 8]);
                nc_gdp_mma_m16n8k16_bf16(d, a, b, d);
            }
            const int mr0 = r0 + grp, mr1 = mr0 + 8;
            const int dc0 = n0 + t4 * 2, dc1 = dc0 + 1;
            s_w[mr0][dc0] = f32_to_bf16(d[0]);
            s_w[mr0][dc1] = f32_to_bf16(d[1]);
            s_w[mr1][dc0] = f32_to_bf16(d[2]);
            s_w[mr1][dc1] = f32_to_bf16(d[3]);
        }
        __syncthreads();

        for (int tile_id = warp; tile_id < 16; tile_id += 8) {
            const int d0 = tile_id * 8;
            float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int kk = 0; kk < 48; kk += 16) {
                uint32_t a[4], b[2];
                a[0] = *reinterpret_cast<const uint32_t*>(&s_p[grp][kk + t4 * 2]);
                a[1] = *reinterpret_cast<const uint32_t*>(&s_p[grp + 8][kk + t4 * 2]);
                a[2] = *reinterpret_cast<const uint32_t*>(&s_p[grp][kk + t4 * 2 + 8]);
                a[3] = *reinterpret_cast<const uint32_t*>(&s_p[grp + 8][kk + t4 * 2 + 8]);
                const uint32_t b0_lo = (uint32_t)__bfloat16_as_ushort(s_w[kk + t4 * 2 + 0][d0 + grp]);
                const uint32_t b0_hi = (uint32_t)__bfloat16_as_ushort(s_w[kk + t4 * 2 + 1][d0 + grp]);
                const uint32_t b1_lo = (uint32_t)__bfloat16_as_ushort(s_w[kk + t4 * 2 + 8][d0 + grp]);
                const uint32_t b1_hi = (uint32_t)__bfloat16_as_ushort(s_w[kk + t4 * 2 + 9][d0 + grp]);
                b[0] = b0_lo | (b0_hi << 16);
                b[1] = b1_lo | (b1_hi << 16);
                nc_gdp_mma_m16n8k16_bf16(d, a, b, d);
            }
            const int tr0 = grp, tr1 = grp + 8;
            const int dc0 = d0 + t4 * 2, dc1 = dc0 + 1;
            const float g0 = (tr0 < L) ? s_expG[tr0 * 3 + 2] : 0.0f;
            const float g1 = (tr1 < L) ? s_expG[tr1 * 3 + 2] : 0.0f;
            s_qhat[tr0][dc0] = f32_to_bf16(fmaf(g0, bf16_to_f32(s_q[tr0][dc0]), -d[0]));
            s_qhat[tr0][dc1] = f32_to_bf16(fmaf(g0, bf16_to_f32(s_q[tr0][dc1]), -d[1]));
            s_qhat[tr1][dc0] = f32_to_bf16(fmaf(g1, bf16_to_f32(s_q[tr1][dc0]), -d[2]));
            s_qhat[tr1][dc1] = f32_to_bf16(fmaf(g1, bf16_to_f32(s_q[tr1][dc1]), -d[3]));
        }
        {
            const int v0 = warp * 8;
            float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int kk = 0; kk < 48; kk += 16) {
                uint32_t a[4], b[2];
                a[0] = *reinterpret_cast<const uint32_t*>(&s_p[grp][kk + t4 * 2]);
                a[1] = *reinterpret_cast<const uint32_t*>(&s_p[grp + 8][kk + t4 * 2]);
                a[2] = *reinterpret_cast<const uint32_t*>(&s_p[grp][kk + t4 * 2 + 8]);
                a[3] = *reinterpret_cast<const uint32_t*>(&s_p[grp + 8][kk + t4 * 2 + 8]);
                const uint32_t b0_lo = (uint32_t)__bfloat16_as_ushort(s_u[kk + t4 * 2 + 0][v0 + grp]);
                const uint32_t b0_hi = (uint32_t)__bfloat16_as_ushort(s_u[kk + t4 * 2 + 1][v0 + grp]);
                const uint32_t b1_lo = (uint32_t)__bfloat16_as_ushort(s_u[kk + t4 * 2 + 8][v0 + grp]);
                const uint32_t b1_hi = (uint32_t)__bfloat16_as_ushort(s_u[kk + t4 * 2 + 9][v0 + grp]);
                b[0] = b0_lo | (b0_hi << 16);
                b[1] = b1_lo | (b1_hi << 16);
                nc_gdp_mma_m16n8k16_bf16(d, a, b, d);
            }
            const int tr0 = grp, tr1 = grp + 8;
            const int vc0 = v0 + t4 * 2, vc1 = vc0 + 1;
            if (!has_prev) {
                if (tr0 < L) {
                    __nv_bfloat16* row = out + (size_t)(win_start + t_rel + tr0) * NC_GDP_OUT_DIM + head * NC_GDP_HDV;
                    row[vc0] = f32_to_bf16(d[0]);
                    row[vc1] = f32_to_bf16(d[1]);
                }
                if (tr1 < L) {
                    __nv_bfloat16* row = out + (size_t)(win_start + t_rel + tr1) * NC_GDP_OUT_DIM + head * NC_GDP_HDV;
                    row[vc0] = f32_to_bf16(d[2]);
                    row[vc1] = f32_to_bf16(d[3]);
                }
            } else {
                s_ointra[tr0][vc0] = f32_to_bf16(d[0]);
                s_ointra[tr0][vc1] = f32_to_bf16(d[1]);
                s_ointra[tr1][vc0] = f32_to_bf16(d[2]);
                s_ointra[tr1][vc1] = f32_to_bf16(d[3]);
            }
        }
        __syncthreads();

        if (!has_prev) {
            for (int i = tid; i < 48 * 64; i += 256) {
                const int m = i >> 6, v = i & 63;
                s_dbt_stage[v][m] = (m < M) ? s_u[m][v] : f32_to_bf16(0.0f);
            }
        } else {
            for (int vb = 0; vb < 2; ++vb) {
                const int v_base = vb << 5;
                __nv_bfloat16 (*b_src)[128] = SMEM_AB ? (s_B + v_base) : s_tile;
                if constexpr (!SMEM_AB) {
                    uint4* st4 = reinterpret_cast<uint4*>(s_tile);
                    const uint4* bg4 = reinterpret_cast<const uint4*>(B_g + v_base * 128);
                    #pragma unroll
                    for (int i = 0; i < 2; ++i) st4[i * 256 + tid] = bg4[i * 256 + tid];
                    __syncthreads();
                }

                if (warp < 4) {
                    const int n0 = warp * 8;
                    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    #pragma unroll
                    for (int kk = 0; kk < 128; kk += 16) {
                        uint32_t a[4], b[2];
                        a[0] = *reinterpret_cast<const uint32_t*>(&s_qhat[grp][kk + t4 * 2]);
                        a[1] = *reinterpret_cast<const uint32_t*>(&s_qhat[grp + 8][kk + t4 * 2]);
                        a[2] = *reinterpret_cast<const uint32_t*>(&s_qhat[grp][kk + t4 * 2 + 8]);
                        a[3] = *reinterpret_cast<const uint32_t*>(&s_qhat[grp + 8][kk + t4 * 2 + 8]);
                        b[0] = *reinterpret_cast<const uint32_t*>(&b_src[n0 + grp][kk + t4 * 2]);
                        b[1] = *reinterpret_cast<const uint32_t*>(&b_src[n0 + grp][kk + t4 * 2 + 8]);
                        nc_gdp_mma_m16n8k16_bf16(d, a, b, d);
                    }
                    const int tr0 = grp, tr1 = grp + 8;
                    const int vc0 = v_base + n0 + t4 * 2, vc1 = vc0 + 1;
                    if (tr0 < L) {
                        __nv_bfloat16* row = out + (size_t)(win_start + t_rel + tr0) * NC_GDP_OUT_DIM + head * NC_GDP_HDV;
                        row[vc0] = f32_to_bf16(bf16_to_f32(s_ointra[tr0][vc0]) + d[0]);
                        row[vc1] = f32_to_bf16(bf16_to_f32(s_ointra[tr0][vc1]) + d[1]);
                    }
                    if (tr1 < L) {
                        __nv_bfloat16* row = out + (size_t)(win_start + t_rel + tr1) * NC_GDP_OUT_DIM + head * NC_GDP_HDV;
                        row[vc0] = f32_to_bf16(bf16_to_f32(s_ointra[tr1][vc0]) + d[2]);
                        row[vc1] = f32_to_bf16(bf16_to_f32(s_ointra[tr1][vc1]) + d[3]);
                    }
                }
                for (int tile_id = warp; tile_id < 12; tile_id += 8) {
                    const int bi = tile_id >> 2;
                    const int nj = tile_id & 3;
                    const int r0 = bi * 16;
                    const int n0 = nj * 8;
                    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    #pragma unroll
                    for (int kk = 0; kk < 128; kk += 16) {
                        uint32_t a[4], b[2];
                        a[0] = *reinterpret_cast<const uint32_t*>(&s_w[r0 + grp][kk + t4 * 2]);
                        a[1] = *reinterpret_cast<const uint32_t*>(&s_w[r0 + grp + 8][kk + t4 * 2]);
                        a[2] = *reinterpret_cast<const uint32_t*>(&s_w[r0 + grp][kk + t4 * 2 + 8]);
                        a[3] = *reinterpret_cast<const uint32_t*>(&s_w[r0 + grp + 8][kk + t4 * 2 + 8]);
                        b[0] = *reinterpret_cast<const uint32_t*>(&b_src[n0 + grp][kk + t4 * 2]);
                        b[1] = *reinterpret_cast<const uint32_t*>(&b_src[n0 + grp][kk + t4 * 2 + 8]);
                        nc_gdp_mma_m16n8k16_bf16(d, a, b, d);
                    }
                    const int mr0 = r0 + grp, mr1 = mr0 + 8;
                    const int vc0 = v_base + n0 + t4 * 2, vc1 = vc0 + 1;
                    s_dbt_stage[vc0][mr0] = f32_to_bf16((mr0 < M) ? (bf16_to_f32(s_u[mr0][vc0]) - d[0]) : 0.0f);
                    s_dbt_stage[vc1][mr0] = f32_to_bf16((mr0 < M) ? (bf16_to_f32(s_u[mr0][vc1]) - d[1]) : 0.0f);
                    s_dbt_stage[vc0][mr1] = f32_to_bf16((mr1 < M) ? (bf16_to_f32(s_u[mr1][vc0]) - d[2]) : 0.0f);
                    s_dbt_stage[vc1][mr1] = f32_to_bf16((mr1 < M) ? (bf16_to_f32(s_u[mr1][vc1]) - d[3]) : 0.0f);
                }
                if constexpr (!SMEM_AB) {
                    __syncthreads();
                }
            }
        }
        __syncthreads();

        for (int i = tid; i < 64 * 48 / 2; i += 256) {
            reinterpret_cast<uint32_t*>(s_dbt)[i] = reinterpret_cast<const uint32_t*>(s_dbt_stage)[i];
        }
        __syncthreads();

        if (!has_prev) {
            for (int r = warp; r < L; r += 8) {
                uint4* dst = reinterpret_cast<uint4*>(buf_Qeff + ((size_t)(t_rel + r) * NC_GDP_NH + head) * 128);
                if (lane < 16) dst[lane] = reinterpret_cast<const uint4*>(s_qhat[r])[lane];
            }
            for (int i = tid; i < 48 * 128; i += 256) {
                const int m = i >> 7, d_i = i & 127;
                s_dat[d_i][m] = (m < M) ? f32_to_bf16(-bf16_to_f32(s_w[m][d_i])) : f32_to_bf16(0.0f);
            }
        } else {
            for (int ab = 0; ab < 4; ++ab) {
                const int a_base = ab << 5;
                __nv_bfloat16 (*a_src)[128] = SMEM_AB ? (s_A + a_base) : s_tile;
                if constexpr (!SMEM_AB) {
                    uint4* st4 = reinterpret_cast<uint4*>(s_tile);
                    const uint4* ag4 = reinterpret_cast<const uint4*>(A_g + a_base * 128);
                    #pragma unroll
                    for (int i = 0; i < 2; ++i) st4[i * 256 + tid] = ag4[i * 256 + tid];
                    __syncthreads();
                }

                if (warp < 4) {
                    const int n0 = warp * 8;
                    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    #pragma unroll
                    for (int kk = 0; kk < 128; kk += 16) {
                        uint32_t a[4], b[2];
                        a[0] = *reinterpret_cast<const uint32_t*>(&s_qhat[grp][kk + t4 * 2]);
                        a[1] = *reinterpret_cast<const uint32_t*>(&s_qhat[grp + 8][kk + t4 * 2]);
                        a[2] = *reinterpret_cast<const uint32_t*>(&s_qhat[grp][kk + t4 * 2 + 8]);
                        a[3] = *reinterpret_cast<const uint32_t*>(&s_qhat[grp + 8][kk + t4 * 2 + 8]);
                        b[0] = *reinterpret_cast<const uint32_t*>(&a_src[n0 + grp][kk + t4 * 2]);
                        b[1] = *reinterpret_cast<const uint32_t*>(&a_src[n0 + grp][kk + t4 * 2 + 8]);
                        nc_gdp_mma_m16n8k16_bf16(d, a, b, d);
                    }
                    const int tr0 = grp, tr1 = grp + 8;
                    const int ic0 = a_base + n0 + t4 * 2, ic1 = ic0 + 1;
                    if (tr0 < L) {
                        __nv_bfloat16* row = buf_Qeff + ((size_t)(t_rel + tr0) * NC_GDP_NH + head) * 128;
                        row[ic0] = f32_to_bf16(bf16_to_f32(s_qhat[tr0][ic0]) + d[0]);
                        row[ic1] = f32_to_bf16(bf16_to_f32(s_qhat[tr0][ic1]) + d[1]);
                    }
                    if (tr1 < L) {
                        __nv_bfloat16* row = buf_Qeff + ((size_t)(t_rel + tr1) * NC_GDP_NH + head) * 128;
                        row[ic0] = f32_to_bf16(bf16_to_f32(s_qhat[tr1][ic0]) + d[2]);
                        row[ic1] = f32_to_bf16(bf16_to_f32(s_qhat[tr1][ic1]) + d[3]);
                    }
                }
                for (int tile_id = warp; tile_id < 12; tile_id += 8) {
                    const int bi = tile_id >> 2;
                    const int nj = tile_id & 3;
                    const int r0 = bi * 16;
                    const int n0 = nj * 8;
                    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    #pragma unroll
                    for (int kk = 0; kk < 128; kk += 16) {
                        uint32_t a[4], b[2];
                        a[0] = *reinterpret_cast<const uint32_t*>(&s_w[r0 + grp][kk + t4 * 2]);
                        a[1] = *reinterpret_cast<const uint32_t*>(&s_w[r0 + grp + 8][kk + t4 * 2]);
                        a[2] = *reinterpret_cast<const uint32_t*>(&s_w[r0 + grp][kk + t4 * 2 + 8]);
                        a[3] = *reinterpret_cast<const uint32_t*>(&s_w[r0 + grp + 8][kk + t4 * 2 + 8]);
                        b[0] = *reinterpret_cast<const uint32_t*>(&a_src[n0 + grp][kk + t4 * 2]);
                        b[1] = *reinterpret_cast<const uint32_t*>(&a_src[n0 + grp][kk + t4 * 2 + 8]);
                        nc_gdp_mma_m16n8k16_bf16(d, a, b, d);
                    }
                    const int mr0 = r0 + grp, mr1 = mr0 + 8;
                    const int ic0 = a_base + n0 + t4 * 2, ic1 = ic0 + 1;
                    s_dat[ic0][mr0] = f32_to_bf16((mr0 < M) ? -(bf16_to_f32(s_w[mr0][ic0]) + d[0]) : 0.0f);
                    s_dat[ic1][mr0] = f32_to_bf16((mr0 < M) ? -(bf16_to_f32(s_w[mr0][ic1]) + d[1]) : 0.0f);
                    s_dat[ic0][mr1] = f32_to_bf16((mr1 < M) ? -(bf16_to_f32(s_w[mr1][ic0]) + d[2]) : 0.0f);
                    s_dat[ic1][mr1] = f32_to_bf16((mr1 < M) ? -(bf16_to_f32(s_w[mr1][ic1]) + d[3]) : 0.0f);
                }
                if constexpr (!SMEM_AB) {
                    __syncthreads();
                }
            }
        }
        __syncthreads();

        const float g_end = s_G[M - 1];
        const float eg_end = expf(g_end);
        const float em1_end = expm1f(g_end);
        #pragma unroll
        for (int i = 0; i < 12; ++i) {
            const int ki = i * 256 + tid;
            const int r = ki >> 6;
            const int d0 = (ki & 63) << 1;
            const float wt = (r < M) ? expf(g_end - s_G[r]) : 0.0f;
            const float2 kf = bf162_to_f2(*reinterpret_cast<const __nv_bfloat162*>(&k_reg[i]));
            s_kt[d0 + 0][r] = f32_to_bf16(kf.x * wt);
            s_kt[d0 + 1][r] = f32_to_bf16(kf.y * wt);
        }
        __syncthreads();

        for (int vb = 0; vb < 2; ++vb) {
            const int v_base = vb << 5;
            __nv_bfloat16 (*b_dst)[128] = SMEM_AB ? (s_B + v_base) : s_tile;
            if constexpr (!SMEM_AB) {
                uint4* bg4 = reinterpret_cast<uint4*>(B_g + v_base * 128);
                uint4* st4 = reinterpret_cast<uint4*>(s_tile);
                if (has_prev) {
                    #pragma unroll
                    for (int i = 0; i < 2; ++i) st4[i * 256 + tid] = bg4[i * 256 + tid];
                }
                __syncthreads();
            }
            for (int tile_id = warp; tile_id < 32; tile_id += 8) {
                const int lv0 = (tile_id >> 4) * 16;
                const int v0 = v_base + lv0;
                const int d0 = (tile_id & 15) * 8;
                float d_upd[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                #pragma unroll
                for (int kk = 0; kk < 48; kk += 16) {
                    uint32_t a[4], b[2];
                    a[0] = *reinterpret_cast<const uint32_t*>(&s_dbt[v0 + grp][kk + t4 * 2]);
                    a[1] = *reinterpret_cast<const uint32_t*>(&s_dbt[v0 + grp + 8][kk + t4 * 2]);
                    a[2] = *reinterpret_cast<const uint32_t*>(&s_dbt[v0 + grp][kk + t4 * 2 + 8]);
                    a[3] = *reinterpret_cast<const uint32_t*>(&s_dbt[v0 + grp + 8][kk + t4 * 2 + 8]);
                    b[0] = *reinterpret_cast<const uint32_t*>(&s_kt[d0 + grp][kk + t4 * 2]);
                    b[1] = *reinterpret_cast<const uint32_t*>(&s_kt[d0 + grp][kk + t4 * 2 + 8]);
                    nc_gdp_mma_m16n8k16_bf16(d_upd, a, b, d_upd);
                }
                const int lvr0 = lv0 + grp, lvr1 = lvr0 + 8;
                const int dc0 = d0 + t4 * 2;
                if (has_prev) {
                    const float2 old0 = bf162_to_f2(*reinterpret_cast<const __nv_bfloat162*>(&b_dst[lvr0][dc0]));
                    const float2 old1 = bf162_to_f2(*reinterpret_cast<const __nv_bfloat162*>(&b_dst[lvr1][dc0]));
                    d_upd[0] = fmaf(eg_end, old0.x, d_upd[0]);
                    d_upd[1] = fmaf(eg_end, old0.y, d_upd[1]);
                    d_upd[2] = fmaf(eg_end, old1.x, d_upd[2]);
                    d_upd[3] = fmaf(eg_end, old1.y, d_upd[3]);
                }
                *reinterpret_cast<uint32_t*>(&b_dst[lvr0][dc0]) = nc_gdp_pack_bf16(d_upd[0], d_upd[1]);
                *reinterpret_cast<uint32_t*>(&b_dst[lvr1][dc0]) = nc_gdp_pack_bf16(d_upd[2], d_upd[3]);
            }
            if constexpr (!SMEM_AB) {
                uint4* bg4 = reinterpret_cast<uint4*>(B_g + v_base * 128);
                uint4* st4 = reinterpret_cast<uint4*>(s_tile);
                __syncthreads();
                #pragma unroll
                for (int i = 0; i < 2; ++i) bg4[i * 256 + tid] = st4[i * 256 + tid];
                __syncthreads();
            }
        }

        for (int ab = 0; ab < 4; ++ab) {
            const int a_base = ab << 5;
            __nv_bfloat16 (*a_dst)[128] = SMEM_AB ? (s_A + a_base) : s_tile;
            if constexpr (!SMEM_AB) {
                uint4* ag4 = reinterpret_cast<uint4*>(A_g + a_base * 128);
                uint4* st4 = reinterpret_cast<uint4*>(s_tile);
                if (has_prev) {
                    #pragma unroll
                    for (int i = 0; i < 2; ++i) st4[i * 256 + tid] = ag4[i * 256 + tid];
                }
                __syncthreads();
            }
            for (int tile_id = warp; tile_id < 32; tile_id += 8) {
                const int li0 = (tile_id >> 4) * 16;
                const int i0 = a_base + li0;
                const int d0 = (tile_id & 15) * 8;
                float d_upd[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                #pragma unroll
                for (int kk = 0; kk < 48; kk += 16) {
                    uint32_t a[4], b[2];
                    a[0] = *reinterpret_cast<const uint32_t*>(&s_dat[i0 + grp][kk + t4 * 2]);
                    a[1] = *reinterpret_cast<const uint32_t*>(&s_dat[i0 + grp + 8][kk + t4 * 2]);
                    a[2] = *reinterpret_cast<const uint32_t*>(&s_dat[i0 + grp][kk + t4 * 2 + 8]);
                    a[3] = *reinterpret_cast<const uint32_t*>(&s_dat[i0 + grp + 8][kk + t4 * 2 + 8]);
                    b[0] = *reinterpret_cast<const uint32_t*>(&s_kt[d0 + grp][kk + t4 * 2]);
                    b[1] = *reinterpret_cast<const uint32_t*>(&s_kt[d0 + grp][kk + t4 * 2 + 8]);
                    nc_gdp_mma_m16n8k16_bf16(d_upd, a, b, d_upd);
                }
                const int lir0 = li0 + grp, lir1 = lir0 + 8;
                const int dc0 = d0 + t4 * 2, dc1 = dc0 + 1;
                const int ir0 = a_base + lir0, ir1 = a_base + lir1;
                if (has_prev) {
                    const float2 old0 = bf162_to_f2(*reinterpret_cast<const __nv_bfloat162*>(&a_dst[lir0][dc0]));
                    const float2 old1 = bf162_to_f2(*reinterpret_cast<const __nv_bfloat162*>(&a_dst[lir1][dc0]));
                    d_upd[0] = fmaf(eg_end, old0.x, d_upd[0]);
                    d_upd[1] = fmaf(eg_end, old0.y, d_upd[1]);
                    d_upd[2] = fmaf(eg_end, old1.x, d_upd[2]);
                    d_upd[3] = fmaf(eg_end, old1.y, d_upd[3]);
                }
                if (ir0 == dc0) d_upd[0] += em1_end;
                if (ir0 == dc1) d_upd[1] += em1_end;
                if (ir1 == dc0) d_upd[2] += em1_end;
                if (ir1 == dc1) d_upd[3] += em1_end;
                *reinterpret_cast<uint32_t*>(&a_dst[lir0][dc0]) = nc_gdp_pack_bf16(d_upd[0], d_upd[1]);
                *reinterpret_cast<uint32_t*>(&a_dst[lir1][dc0]) = nc_gdp_pack_bf16(d_upd[2], d_upd[3]);
            }
            if constexpr (!SMEM_AB) {
                uint4* ag4 = reinterpret_cast<uint4*>(A_g + a_base * 128);
                uint4* st4 = reinterpret_cast<uint4*>(s_tile);
                __syncthreads();
                #pragma unroll
                for (int i = 0; i < 2; ++i) ag4[i * 256 + tid] = st4[i * 256 + tid];
                __syncthreads();
            }
        }
        if constexpr (SMEM_AB) {
            __syncthreads();
        }
    }
    if constexpr (SMEM_AB) {
        uint4* ag4 = reinterpret_cast<uint4*>(A_g);
        const uint4* sa4 = reinterpret_cast<const uint4*>(s_A);
        #pragma unroll
        for (int i = 0; i < 8; ++i) ag4[i * 256 + tid] = sa4[i * 256 + tid];
        uint4* bg4 = reinterpret_cast<uint4*>(B_g);
        const uint4* sb4 = reinterpret_cast<const uint4*>(s_B);
        #pragma unroll
        for (int i = 0; i < 4; ++i) bg4[i * 256 + tid] = sb4[i * 256 + tid];
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void nc_gdp_pchunk_wy_ab(
    const __nv_bfloat16* __restrict__ qkv_gate,
    const float* __restrict__ conv_w,
    const __nv_bfloat16* __restrict__ decay_beta,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    const __nv_bfloat16* __restrict__ conv_slab,
    __nv_bfloat16* __restrict__ buf_A,
    __nv_bfloat16* __restrict__ buf_B,
    __nv_bfloat16* __restrict__ buf_Qeff,
    __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ seq_starts,
    const int32_t* __restrict__ slot_ids,
    int gdp_layer,
    int seq_idx,
    int win_off,
    int win_len,
    int num_chunks
) {
    __shared__ __align__(16) uint8_t s_arena[47744];
    nc_gdp_pchunk_wy_ab_impl<false>(
        qkv_gate, conv_w, decay_beta, a_log, dt_bias, conv_slab,
        buf_A, buf_B, buf_Qeff, out, seq_starts, slot_ids,
        gdp_layer, seq_idx, win_off, win_len, num_chunks,
        s_arena, nullptr, nullptr);
}

// Requires CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 96896 and shared_mem_bytes = 96896.
extern "C" __global__ __launch_bounds__(256, 1) void nc_gdp_pchunk_wy_ab_smem(
    const __nv_bfloat16* __restrict__ qkv_gate,
    const float* __restrict__ conv_w,
    const __nv_bfloat16* __restrict__ decay_beta,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    const __nv_bfloat16* __restrict__ conv_slab,
    __nv_bfloat16* __restrict__ buf_A,
    __nv_bfloat16* __restrict__ buf_B,
    __nv_bfloat16* __restrict__ buf_Qeff,
    __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ seq_starts,
    const int32_t* __restrict__ slot_ids,
    int gdp_layer,
    int seq_idx,
    int win_off,
    int win_len,
    int num_chunks
) {
    extern __shared__ __align__(16) uint8_t s_dyn[];
    __nv_bfloat16 (*s_A)[128] = reinterpret_cast<__nv_bfloat16 (*)[128]>(s_dyn + 47744);
    __nv_bfloat16 (*s_B)[128] = reinterpret_cast<__nv_bfloat16 (*)[128]>(s_dyn + 80512);
    nc_gdp_pchunk_wy_ab_impl<true>(
        qkv_gate, conv_w, decay_beta, a_log, dt_bias, conv_slab,
        buf_A, buf_B, buf_Qeff, out, seq_starts, slot_ids,
        gdp_layer, seq_idx, win_off, win_len, num_chunks,
        s_dyn, s_A, s_B);
}

extern "C" __global__ __launch_bounds__(256, 2) void nc_gdp_pchunk_scan_state(
    const __nv_bfloat16* __restrict__ buf_A,
    const __nv_bfloat16* __restrict__ buf_B,
    float* __restrict__ buf_S,
    float* __restrict__ ssm_slab,
    const __nv_bfloat16* __restrict__ qkv_gate,
    __nv_bfloat16* __restrict__ conv_slab,
    const int32_t* __restrict__ seq_starts,
    const int32_t* __restrict__ slot_ids,
    int gdp_layer,
    int seq_idx,
    int win_off,
    int win_len,
    int num_chunks,
    int write_back_state
) {
    const int head = blockIdx.x >> 1;
    const int v_half = blockIdx.x & 1;
    if (head >= NC_GDP_NH) return;
    const int slot = slot_ids[seq_idx];
    const int t0 = seq_starts[seq_idx];
    const int t1 = seq_starts[seq_idx + 1];
    if (slot < 0 || t0 >= t1 || win_len <= 0 || num_chunks <= 0) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int t4 = lane & 3;
    const int v_off = v_half * 32;

    __shared__ __align__(16) __nv_bfloat16 s_sbf[32][128];
    __shared__ __align__(16) __nv_bfloat16 s_at[128][36];

    float* s_slab = ssm_slab
        + ((((size_t)slot * 32 + gdp_layer) * NC_GDP_NH + head) * NC_GDP_HDV + v_off) * 128;

    float s_acc[4][4];
    float s_cur[4][4];
    const int vm = warp >> 2;
    const int nt_base = (warp & 3) << 2;
    {
        const int r0 = vm * 16;
        float* s0_dst = buf_S + ((size_t)head * NC_GDP_HDV + v_off) * 128;
        #pragma unroll
        for (int t_i = 0; t_i < 4; ++t_i) {
            const int n0 = (nt_base + t_i) * 8;
            const int vr0 = r0 + grp, vr1 = vr0 + 8;
            const int dc0 = n0 + t4 * 2;
            const float2 f0 = *reinterpret_cast<const float2*>(&s_slab[vr0 * 128 + dc0]);
            const float2 f1 = *reinterpret_cast<const float2*>(&s_slab[vr1 * 128 + dc0]);
            s_acc[t_i][0] = f0.x; s_acc[t_i][1] = f0.y;
            s_acc[t_i][2] = f1.x; s_acc[t_i][3] = f1.y;
            *reinterpret_cast<uint32_t*>(&s_sbf[vr0][dc0]) = nc_gdp_pack_bf16(f0.x, f0.y);
            *reinterpret_cast<uint32_t*>(&s_sbf[vr1][dc0]) = nc_gdp_pack_bf16(f1.x, f1.y);
            *reinterpret_cast<float2*>(&s0_dst[vr0 * 128 + dc0]) = f0;
            *reinterpret_cast<float2*>(&s0_dst[vr1 * 128 + dc0]) = f1;
        }
    }
    __syncthreads();

    for (int c = 0; c < num_chunks; ++c) {
        const size_t ab_off = (size_t)c * NC_GDP_NH + head;
        const __nv_bfloat16* A_g = buf_A + ab_off * (128 * 128);
        const __nv_bfloat16* B_g = buf_B + ab_off * (64 * 128) + v_off * 128;

        #pragma unroll
        for (int t_i = 0; t_i < 4; ++t_i) {
            s_cur[t_i][0] = 0.0f; s_cur[t_i][1] = 0.0f;
            s_cur[t_i][2] = 0.0f; s_cur[t_i][3] = 0.0f;
        }
        for (int k_blk = 0; k_blk < 128; k_blk += 32) {
            for (int i = tid; i < 32 * 128 / 2; i += 256) {
                const int r = i >> 6;
                const int d0 = (i & 63) << 1;
                const float2 f = bf162_to_f2(*reinterpret_cast<const __nv_bfloat162*>(&A_g[(k_blk + r) * 128 + d0]));
                s_at[d0 + 0][r] = f32_to_bf16(f.x);
                s_at[d0 + 1][r] = f32_to_bf16(f.y);
            }
            __syncthreads();

            const int r0 = vm * 16;
            #pragma unroll
            for (int t_i = 0; t_i < 4; ++t_i) {
                const int n0 = (nt_base + t_i) * 8;
                #pragma unroll
                for (int ks = 0; ks < 32; ks += 16) {
                    uint32_t a[4], b[2];
                    a[0] = *reinterpret_cast<const uint32_t*>(&s_sbf[r0 + grp][k_blk + ks + t4 * 2]);
                    a[1] = *reinterpret_cast<const uint32_t*>(&s_sbf[r0 + grp + 8][k_blk + ks + t4 * 2]);
                    a[2] = *reinterpret_cast<const uint32_t*>(&s_sbf[r0 + grp][k_blk + ks + t4 * 2 + 8]);
                    a[3] = *reinterpret_cast<const uint32_t*>(&s_sbf[r0 + grp + 8][k_blk + ks + t4 * 2 + 8]);
                    b[0] = *reinterpret_cast<const uint32_t*>(&s_at[n0 + grp][ks + t4 * 2]);
                    b[1] = *reinterpret_cast<const uint32_t*>(&s_at[n0 + grp][ks + t4 * 2 + 8]);
                    nc_gdp_mma_m16n8k16_bf16(s_cur[t_i], a, b, s_cur[t_i]);
                }
            }
            __syncthreads();
        }

        const bool is_last = (c + 1 == num_chunks);
        float* s_next_dst = is_last
            ? (write_back_state ? s_slab : nullptr)
            : (buf_S + (((size_t)(c + 1) * NC_GDP_NH + head) * NC_GDP_HDV + v_off) * 128);
        const int r0 = vm * 16;
        #pragma unroll
        for (int t_i = 0; t_i < 4; ++t_i) {
            const int n0 = (nt_base + t_i) * 8;
            const int vr0 = r0 + grp, vr1 = vr0 + 8;
            const int dc0 = n0 + t4 * 2;
            const float2 b0 = bf162_to_f2(*reinterpret_cast<const __nv_bfloat162*>(&B_g[vr0 * 128 + dc0]));
            const float2 b1 = bf162_to_f2(*reinterpret_cast<const __nv_bfloat162*>(&B_g[vr1 * 128 + dc0]));
            const float v00 = (s_acc[t_i][0] + s_cur[t_i][0]) + b0.x;
            const float v01 = (s_acc[t_i][1] + s_cur[t_i][1]) + b0.y;
            const float v10 = (s_acc[t_i][2] + s_cur[t_i][2]) + b1.x;
            const float v11 = (s_acc[t_i][3] + s_cur[t_i][3]) + b1.y;
            s_acc[t_i][0] = v00;
            s_acc[t_i][1] = v01;
            s_acc[t_i][2] = v10;
            s_acc[t_i][3] = v11;
            *reinterpret_cast<uint32_t*>(&s_sbf[vr0][dc0]) = nc_gdp_pack_bf16(v00, v01);
            *reinterpret_cast<uint32_t*>(&s_sbf[vr1][dc0]) = nc_gdp_pack_bf16(v10, v11);
            if (s_next_dst != nullptr) {
                *reinterpret_cast<float2*>(&s_next_dst[vr0 * 128 + dc0]) = make_float2(v00, v01);
                *reinterpret_cast<float2*>(&s_next_dst[vr1 * 128 + dc0]) = make_float2(v10, v11);
            }
        }
        __syncthreads();
    }

    if (write_back_state && (win_off + win_len) == (t1 - t0)) {
        __nv_bfloat16* c_st = conv_slab + ((size_t)slot * 32 + gdp_layer) * 3 * NC_GDP_CONV_DIM;
        const int seq_len = t1 - t0;
        if (tid < 128 && v_half == 0) {
            const int ch_vec = (warp == 3)
                ? (head * NC_GDP_HDK + (lane << 2))
                : (NC_GDP_QDIM + (head * NC_GDP_HH + warp) * NC_GDP_HDK + (lane << 2));
            const uint2 u0 = nc_gdp_ld_conv_u2(qkv_gate, c_st, t1 - 1, seq_len - 1, 1, ch_vec);
            const uint2 u1 = nc_gdp_ld_conv_u2(qkv_gate, c_st, t1 - 1, seq_len - 1, 2, ch_vec);
            const uint2 u2 = *reinterpret_cast<const uint2*>(qkv_gate + (size_t)(t1 - 1) * NC_GDP_QKV_GATE + ch_vec);
            *reinterpret_cast<uint2*>(c_st + 0 * NC_GDP_CONV_DIM + ch_vec) = u0;
            *reinterpret_cast<uint2*>(c_st + 1 * NC_GDP_CONV_DIM + ch_vec) = u1;
            *reinterpret_cast<uint2*>(c_st + 2 * NC_GDP_CONV_DIM + ch_vec) = u2;
        } else if (tid >= 128 && tid < 224) {
            const int tv = tid - 128;
            const int r_id = tv >> 5;
            const int vl = tv & 31;
            const int ch_v = NC_GDP_QDIM + NC_GDP_KDIM + (head * NC_GDP_HH + r_id) * NC_GDP_HDV + v_off + vl;
            const __nv_bfloat16 b0 = nc_gdp_ld_conv_bf16(qkv_gate, c_st, t1 - 1, seq_len - 1, 1, ch_v);
            const __nv_bfloat16 b1 = nc_gdp_ld_conv_bf16(qkv_gate, c_st, t1 - 1, seq_len - 1, 2, ch_v);
            const __nv_bfloat16 b2 = qkv_gate[(size_t)(t1 - 1) * NC_GDP_QKV_GATE + ch_v];
            c_st[0 * NC_GDP_CONV_DIM + ch_v] = b0;
            c_st[1 * NC_GDP_CONV_DIM + ch_v] = b1;
            c_st[2 * NC_GDP_CONV_DIM + ch_v] = b2;
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void nc_gdp_pchunk_add_inter(
    const float* __restrict__ buf_S,
    const __nv_bfloat16* __restrict__ buf_Qeff,
    __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ seq_starts,
    const int32_t* __restrict__ slot_ids,
    int seq_idx,
    int win_off,
    int win_len,
    int num_chunks
) {
    const int head = blockIdx.x;
    const int chunk = blockIdx.y;
    if (head >= NC_GDP_NH || chunk >= num_chunks) return;
    if (slot_ids[seq_idx] < 0) return;
    const int t0 = seq_starts[seq_idx];
    const int win_start = t0 + win_off;
    const int c_off = chunk * 128;
    if (c_off >= win_len) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int t4 = lane & 3;

    __shared__ __align__(16) __nv_bfloat16 s_sbf[64][128];
    __shared__ __align__(16) __nv_bfloat16 s_q[16][128];

    const float4* s_in4 = reinterpret_cast<const float4*>(
        buf_S + ((size_t)chunk * NC_GDP_NH + head) * (64 * 128));
    for (int i = tid; i < (64 * 128 / 4); i += 256) {
        const int r = i >> 5;
        const int c4 = i & 31;
        const float4 v4 = s_in4[i];
        *reinterpret_cast<uint2*>(&s_sbf[r][c4 << 2]) =
            make_uint2(nc_gdp_pack_bf16(v4.x, v4.y), nc_gdp_pack_bf16(v4.z, v4.w));
    }
    __syncthreads();

    const int n_subs = min(8, (win_len - c_off + 15) >> 4);
    const int v0 = warp * 8;
    for (int sub = 0; sub < n_subs; ++sub) {
        const int t_rel = c_off + (sub << 4);
        const int L = min(16, win_len - t_rel);
        {
            const int r = tid >> 4;
            const int c8 = tid & 15;
            uint4* dst = reinterpret_cast<uint4*>(s_q[r]) + c8;
            if (r < L) {
                const uint4* src = reinterpret_cast<const uint4*>(
                    buf_Qeff + ((size_t)(t_rel + r) * NC_GDP_NH + head) * 128) + c8;
                *dst = *src;
            } else {
                *dst = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int kk = 0; kk < 128; kk += 16) {
            uint32_t a[4], b[2];
            a[0] = *reinterpret_cast<const uint32_t*>(&s_q[grp][kk + t4 * 2]);
            a[1] = *reinterpret_cast<const uint32_t*>(&s_q[grp + 8][kk + t4 * 2]);
            a[2] = *reinterpret_cast<const uint32_t*>(&s_q[grp][kk + t4 * 2 + 8]);
            a[3] = *reinterpret_cast<const uint32_t*>(&s_q[grp + 8][kk + t4 * 2 + 8]);
            b[0] = *reinterpret_cast<const uint32_t*>(&s_sbf[v0 + grp][kk + t4 * 2]);
            b[1] = *reinterpret_cast<const uint32_t*>(&s_sbf[v0 + grp][kk + t4 * 2 + 8]);
            nc_gdp_mma_m16n8k16_bf16(d, a, b, d);
        }
        const int tr0 = grp, tr1 = grp + 8;
        const int vc0 = v0 + t4 * 2;
        if (tr0 < L) {
            __nv_bfloat16* row = out + (size_t)(win_start + t_rel + tr0) * NC_GDP_OUT_DIM + head * NC_GDP_HDV + vc0;
            const float2 o0 = bf162_to_f2(*reinterpret_cast<const __nv_bfloat162*>(row));
            *reinterpret_cast<uint32_t*>(row) = nc_gdp_pack_bf16(o0.x + d[0], o0.y + d[1]);
        }
        if (tr1 < L) {
            __nv_bfloat16* row = out + (size_t)(win_start + t_rel + tr1) * NC_GDP_OUT_DIM + head * NC_GDP_HDV + vc0;
            const float2 o1 = bf162_to_f2(*reinterpret_cast<const __nv_bfloat162*>(row));
            *reinterpret_cast<uint32_t*>(row) = nc_gdp_pack_bf16(o1.x + d[2], o1.y + d[3]);
        }
        __syncthreads();
    }
}
