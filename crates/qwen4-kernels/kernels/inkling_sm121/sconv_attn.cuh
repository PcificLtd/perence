#pragma once

#include "common_sm121.cuh"

static constexpr int INK_KV_SWA_FP8   = 0;
static constexpr int INK_KV_SWA_BF16  = 1;
static constexpr int INK_KV_PAGE_FP8  = 2;
static constexpr int INK_KV_PAGE_BF16 = 3;

template <bool FUSED_RESID>
__device__ __forceinline__ void sconv4_static_decode_impl(
    const float* __restrict__ x, const float* __restrict__ w4,
    float* __restrict__ state, float* __restrict__ out,
    const float* __restrict__ partial, int C
) {
    const int b = blockIdx.y;
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= C) return;
    float* st = state + (size_t)b * 3 * C + c;
    float s0 = st[0], s1 = st[1], s2 = st[2];
    float xv = x[(size_t)b * C + c];
    float y = (w4[c] * s0 + w4[C + c] * s1 + w4[2 * C + c] * s2 + w4[3 * C + c] * xv + xv)
              * 0.4472135955f;
    if (FUSED_RESID) y += partial[(size_t)b * C + c];
    out[(size_t)b * C + c] = y;
    st[0] = s1; st[1] = s2; st[2] = xv;
}

template <bool FUSED_RESID>
__device__ __forceinline__ void sconv4_static_prefill_impl(
    const float* __restrict__ x, const float* __restrict__ w4,
    float* __restrict__ state, float* __restrict__ out,
    const float* __restrict__ partial, int C, int T
) {
    const int b = blockIdx.y;
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= C) return;
    float* st = state + (size_t)b * 3 * C + c;
    float s0 = st[0], s1 = st[1], s2 = st[2];
    const float w0 = w4[c], w1 = w4[C + c], w2 = w4[2 * C + c], w3 = w4[3 * C + c];
    const float* xb = x + (size_t)b * T * C + c;
    float* ob = out + (size_t)b * T * C + c;
    const float* pb = FUSED_RESID ? (partial + (size_t)b * T * C + c) : nullptr;
    for (int t = 0; t < T; ++t) {
        float xv = xb[(size_t)t * C];
        float y = (w0 * s0 + w1 * s1 + w2 * s2 + w3 * xv + xv) * 0.4472135955f;
        if (FUSED_RESID) y += pb[(size_t)t * C];
        ob[(size_t)t * C] = y;
        s0 = s1; s1 = s2; s2 = xv;
    }
    st[0] = s0; st[1] = s1; st[2] = s2;
}

extern "C" __global__ __launch_bounds__(256) void inkling_sconv4_static_decode(
    const float* __restrict__ x, const float* __restrict__ w4,
    float* __restrict__ state, float* __restrict__ out, int C, int B
) {
    (void)B;
    sconv4_static_decode_impl<false>(x, w4, state, out, nullptr, C);
}
extern "C" __global__ __launch_bounds__(256) void inkling_sconv4_static_decode_resid(
    const float* __restrict__ x, const float* __restrict__ w4,
    float* __restrict__ state, float* __restrict__ out,
    const float* __restrict__ partial, int C, int B
) {
    (void)B;
    sconv4_static_decode_impl<true>(x, w4, state, out, partial, C);
}
extern "C" __global__ __launch_bounds__(256) void inkling_sconv4_static_prefill(
    const float* __restrict__ x, const float* __restrict__ w4,
    float* __restrict__ state, float* __restrict__ out, int C, int T, int B
) {
    (void)B;
    sconv4_static_prefill_impl<false>(x, w4, state, out, nullptr, C, T);
}
extern "C" __global__ __launch_bounds__(256) void inkling_sconv4_static_prefill_resid(
    const float* __restrict__ x, const float* __restrict__ w4,
    float* __restrict__ state, float* __restrict__ out,
    const float* __restrict__ partial, int C, int T, int B
) {
    (void)B;
    sconv4_static_prefill_impl<true>(x, w4, state, out, partial, C, T);
}

template <bool PREFILL>
__device__ __forceinline__ void sconv4_dynamic_impl(
    const float* __restrict__ x, const float* __restrict__ static_w,
    const float* __restrict__ dyn, float* __restrict__ state,
    float* __restrict__ out, int T
) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ float s_dyn[8][4];
    if (tid < 32) {
        int h = tid >> 2, l = tid & 3;
        s_dyn[h][l] = dyn[((size_t)b * (PREFILL ? T : 1) + (PREFILL ? 0 : 0)) * 32 + h * 4 + l];
    }
    __syncthreads();
    float* st = state + (size_t)b * 3 * 1024;
    float sreg[4][3];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int c = tid * 4 + i;
        sreg[i][0] = st[c];
        sreg[i][1] = st[1024 + c];
        sreg[i][2] = st[2048 + c];
    }
    const int tlim = PREFILL ? T : 1;
    for (int t = 0; t < tlim; ++t) {
        if (PREFILL && tid < 32) {
            int h = tid >> 2, l = tid & 3;
            s_dyn[h][l] = dyn[((size_t)b * T + t) * 32 + h * 4 + l];
        }
        if (PREFILL) __syncthreads();
        const float* xt = x + ((size_t)b * (PREFILL ? T : 1) + t) * 1024;
        float* ot = out + ((size_t)b * (PREFILL ? T : 1) + t) * 1024;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int c = tid * 4 + i;
            int h = c >> 7;
            float xv = xt[c];
            float y = (static_w[c] + s_dyn[h][0]) * xv
                    + (static_w[1024 + c] + s_dyn[h][1]) * sreg[i][2]
                    + (static_w[2048 + c] + s_dyn[h][2]) * sreg[i][1]
                    + (static_w[3072 + c] + s_dyn[h][3]) * sreg[i][0] + xv;
            ot[c] = y * (1.0f / 3.0f);
            sreg[i][0] = sreg[i][1];
            sreg[i][1] = sreg[i][2];
            sreg[i][2] = xv;
        }
        if (PREFILL) __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int c = tid * 4 + i;
        st[c] = sreg[i][0];
        st[1024 + c] = sreg[i][1];
        st[2048 + c] = sreg[i][2];
    }
}

extern "C" __global__ __launch_bounds__(256) void inkling_sconv4_dynamic_decode(
    const float* __restrict__ x, const float* __restrict__ static_w,
    const float* __restrict__ dyn, float* __restrict__ state,
    float* __restrict__ out
) {
    sconv4_dynamic_impl<false>(x, static_w, dyn, state, out, 1);
}
extern "C" __global__ __launch_bounds__(256) void inkling_sconv4_dynamic_prefill(
    const float* __restrict__ x, const float* __restrict__ static_w,
    const float* __restrict__ dyn, float* __restrict__ state,
    float* __restrict__ out, int T
) {
    sconv4_dynamic_impl<true>(x, static_w, dyn, state, out, T);
}

extern "C" __global__ __launch_bounds__(128) void inkling_qk_clip_vnorm_logscale(
    const float* __restrict__ q_in,
    const float* __restrict__ rel_in,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    float* __restrict__ q_out,
    float* __restrict__ rel_out,
    uint8_t* __restrict__ k_cache_fp8,
    uint8_t* __restrict__ v_cache_fp8,
    __nv_bfloat16* __restrict__ k_cache_bf16,
    __nv_bfloat16* __restrict__ v_cache_bf16,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ pos_arr,
    const __nv_bfloat16* __restrict__ q_scale,
    const __nv_bfloat16* __restrict__ rel_scale,
    int is_global,
    int kv_mode,
    int max_pages,
    int B,
    int T
) {
    const int bh = blockIdx.x;
    const int t = blockIdx.y;
    if (t >= T || bh >= B * 24) return;
    const int b = bh / 24;
    const int h = bh % 24;
    const int kh = h / 3;
    const int d = threadIdx.x;
    const int pos = pos_arr[t];
    const float tau = is_global ? ink_tau((float)pos) : 1.0f;

    __shared__ float s_red[8];
    __shared__ float s_scale;

    {
        float qv = q_in[(((size_t)b * T + t) * 24 + h) * 128 + d]
                 * bf16_to_f32(q_scale[(size_t)h * 128 + d]);
        float ss = block_reduce_sum_256(qv * qv, s_red);
        if (d == 0) {
            float nrm = sqrtf(ss);
            s_scale = (nrm > INK_QCLIP_T) ? (INK_QCLIP_T / nrm) : 1.0f;
        }
        __syncthreads();
        qv *= s_scale * tau;
        q_out[(((size_t)b * T + t) * 24 + h) * 128 + d] = qv;
    }
    {
        float rv = (d < 16)
            ? rel_in[(((size_t)b * T + t) * 24 + h) * 16 + d]
              * bf16_to_f32(rel_scale[(size_t)h * 16 + d]) : 0.0f;
        float ss = block_reduce_sum_256(rv * rv, s_red);
        if (d == 0) {
            float nrm = sqrtf(ss);
            s_scale = (nrm > 8.0f) ? (8.0f / nrm) : 1.0f;
        }
        __syncthreads();
        if (d < 16) {
            rv *= s_scale * tau;
            rel_out[(((size_t)b * T + t) * 24 + h) * 16 + d] = rv;
        }
    }
    __syncthreads();
    const size_t kv_in = ((size_t)b * T + t) * 1024 + kh * 128 + d;
    float kv = k_in[kv_in];
    {
        float ss = block_reduce_sum_256(kv * kv, s_red);
        if (d == 0) {
            float nrm = sqrtf(ss);
            s_scale = (nrm > INK_QCLIP_T) ? (INK_QCLIP_T / nrm) : 1.0f;
        }
        __syncthreads();
        kv *= s_scale;
    }
    float vv = v_in[kv_in];
    {
        float ss = block_reduce_sum_256(vv * vv, s_red);
        float inv = rsqrtf(ss * (1.0f / 128.0f) + 1e-6f);
        vv *= inv;
    }

    size_t cache_base = 0;
    bool use_fp8 = (kv_mode == INK_KV_SWA_FP8 || kv_mode == INK_KV_PAGE_FP8);
    if (kv_mode == INK_KV_SWA_FP8 || kv_mode == INK_KV_SWA_BF16) {
        cache_base = (((size_t)b * INK_SWA) + (pos & (INK_SWA - 1))) * INK_KVDIM + kh * 128 + d;
    } else {
        int page = page_table[(size_t)b * max_pages + (pos >> 4)];
        size_t phys = (size_t)page * INK_PAGE + (pos & 15);
        cache_base = phys * INK_KVDIM + kh * 128 + d;
    }
    if (use_fp8) {
        k_cache_fp8[cache_base] = f32_to_e4m3(kv);
        v_cache_fp8[cache_base] = f32_to_e4m3(vv);
    } else {
        k_cache_bf16[cache_base] = f32_to_bf16(kv);
        v_cache_bf16[cache_base] = f32_to_bf16(vv);
    }
}

extern "C" __global__ __launch_bounds__(128) void inkling_rel_bias_proj(
    const float* __restrict__ rel,
    const float* __restrict__ proj,
    float* __restrict__ out,
    int M
) {
    const int mh = blockIdx.x;
    if (mh >= M * 24) return;
    const int d0 = threadIdx.x * 8;
    float relv[16];
    #pragma unroll
    for (int r = 0; r < 16; ++r) relv[r] = rel[(size_t)mh * 16 + r];
    float acc[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = 0.0f;
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        const float* prow = proj + (size_t)r * 1024 + d0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = fmaf(relv[r], prow[i], acc[i]);
    }
    float* o = out + (size_t)mh * 1024 + d0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) o[i] = acc[i];
}

template <bool IS_FP8, bool IS_PAGED, bool SPLITK, int BIAS_MODE>
__device__ __forceinline__ void flash_core_impl(
    const float* __restrict__ q_head,
    const uint8_t* __restrict__ k_fp8, const uint8_t* __restrict__ v_fp8,
    const __nv_bfloat16* __restrict__ k_bf, const __nv_bfloat16* __restrict__ v_bf,
    const int32_t* __restrict__ page_table,
    const float* __restrict__ bias_ptr,
    const float* __restrict__ s_bias_row,
    int b, int h, int cur_pos, int lo, int hi, int max_pages,
    float sink_val, bool include_sink,
    float* __restrict__ part_o,
    float* __restrict__ part_m, float* __restrict__ part_l,
    __nv_bfloat16* __restrict__ out_bf,
    const float* __restrict__ gate_head
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int dbase = lane * 4;

    __shared__ float s_wm[8];
    __shared__ float s_wl[8];
    __shared__ float s_wo[8][132];

    float q0 = q_head[dbase], q1 = q_head[dbase + 1];
    float q2 = q_head[dbase + 2], q3 = q_head[dbase + 3];

    float m = -3.402823466e+38f, l = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    const float scale = 0.08838834764831845f;

    for (int p = lo + warp; p < hi; p += 8) {
        size_t base;
        if (IS_PAGED) {
            int page = page_table[(size_t)b * max_pages + (p >> 4)];
            size_t phys = (size_t)page * INK_PAGE + (p & 15);
            base = phys * INK_KVDIM + (h / 3) * 128 + dbase;
        } else {
            base = (((size_t)b * INK_SWA) + (p & (INK_SWA - 1))) * INK_KVDIM + (h / 3) * 128 + dbase;
        }
        float k0, k1, k2, k3, v0, v1, v2, v3;
        if (IS_FP8) {
            uint32_t kr = *reinterpret_cast<const uint32_t*>(k_fp8 + base);
            uint32_t vr = *reinterpret_cast<const uint32_t*>(v_fp8 + base);
            float2 a = fp8x2_to_f2((uint16_t)(kr & 0xFFFFu));
            float2 c = fp8x2_to_f2((uint16_t)(kr >> 16));
            k0 = a.x; k1 = a.y; k2 = c.x; k3 = c.y;
            float2 e = fp8x2_to_f2((uint16_t)(vr & 0xFFFFu));
            float2 g = fp8x2_to_f2((uint16_t)(vr >> 16));
            v0 = e.x; v1 = e.y; v2 = g.x; v3 = g.y;
        } else {
            uint2 kr = *reinterpret_cast<const uint2*>(k_bf + base);
            uint2 vr = *reinterpret_cast<const uint2*>(v_bf + base);
            float2 a = bf162_to_f2(reinterpret_cast<__nv_bfloat162&>(kr.x));
            float2 c = bf162_to_f2(reinterpret_cast<__nv_bfloat162&>(kr.y));
            k0 = a.x; k1 = a.y; k2 = c.x; k3 = c.y;
            float2 e = bf162_to_f2(reinterpret_cast<__nv_bfloat162&>(vr.x));
            float2 f = bf162_to_f2(reinterpret_cast<__nv_bfloat162&>(vr.y));
            v0 = e.x; v1 = e.y; v2 = f.x; v3 = f.y;
        }
        float dot = fmaf(q0, k0, fmaf(q3, k3, fmaf(q2, k2, q1 * k1)));
        float score = warp_reduce_sum_all(dot) * scale;
        int dist = cur_pos - p;
        if (BIAS_MODE == 1) {
            if (dist < INK_SWA) score += bias_ptr[dist];
        } else if (BIAS_MODE == 2) {
            if (dist < INK_SWA) score += s_bias_row[dist];
        }
        float sc, pp;
        online_softmax_step(score, m, l, sc, pp);
        o0 = fmaf(pp, v0, o0 * sc);
        o1 = fmaf(pp, v1, o1 * sc);
        o2 = fmaf(pp, v2, o2 * sc);
        o3 = fmaf(pp, v3, o3 * sc);
    }

    if (lane == 0) { s_wm[warp] = m; s_wl[warp] = l; }
    const int wo_idx = dbase + (dbase >> 5);
    s_wo[warp][wo_idx] = o0;
    s_wo[warp][wo_idx + 1] = o1;
    s_wo[warp][wo_idx + 2] = o2;
    s_wo[warp][wo_idx + 3] = o3;
    __syncthreads();

    if (threadIdx.x < 128) {
        const int d = threadIdx.x;
        const int idx = d + (d >> 5);
        float gmax = -3.402823466e+38f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) if (s_wl[w] > 0.0f) gmax = fmaxf(gmax, s_wm[w]);
        if (include_sink) gmax = fmaxf(gmax, sink_val);
        float gl = 0.0f, go = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (s_wl[w] > 0.0f) {
                float sw = __expf(s_wm[w] - gmax);
                gl = fmaf(s_wl[w], sw, gl);
                go = fmaf(s_wo[w][idx], sw, go);
            }
        }
        if (include_sink) gl += __expf(sink_val - gmax);
        if (SPLITK) {
            part_o[d] = go;
            if (d == 0) { *part_m = gmax; *part_l = gl; }
        } else {
            float v = (gl > 0.0f) ? (go / gl) : 0.0f;
            if (gate_head != nullptr) v *= sigmoid_f(gate_head[d]);
            out_bf[d] = f32_to_bf16(v);
        }
    }
    __syncthreads();
}

extern "C" __global__ __launch_bounds__(256) void inkling_flash_decode_swa_sink_rel(
    const float* __restrict__ q,
    const uint8_t* __restrict__ k_fp8, const uint8_t* __restrict__ v_fp8,
    const __nv_bfloat16* __restrict__ k_bf, const __nv_bfloat16* __restrict__ v_bf,
    const float* __restrict__ bias,
    const float* __restrict__ sink,
    const int32_t* __restrict__ seq_len,
    const float* __restrict__ gate,
    __nv_bfloat16* __restrict__ out,
    int kv_is_fp8,
    int B
) {
    const int bh = blockIdx.x;
    if (bh >= B * 24) return;
    const int b = bh / 24, h = bh % 24;
    const int cur = seq_len[b] - 1;
    const float* qh = q + ((size_t)b * 24 + h) * 128;
    const float* bh_ptr = (bias != nullptr) ? (bias + ((size_t)b * 24 + h) * 1024) : nullptr;
    float sink_val = (sink != nullptr) ? sink[(size_t)b * 24 + h] : -3.402823466e+38f;
    __nv_bfloat16* oh = out + ((size_t)b * 24 + h) * 128;
    const float* gh = (gate != nullptr) ? (gate + ((size_t)b * 24 + h) * 128) : nullptr;
    int lo = cur - (INK_SWA - 1);
    if (lo < 0) lo = 0;
    int hi = cur + 1;
    if (hi < lo) hi = lo;
    if (kv_is_fp8) {
        if (bh_ptr != nullptr)
            flash_core_impl<true, false, false, 1>(qh, k_fp8, v_fp8, nullptr, nullptr, nullptr,
                bh_ptr, nullptr, b, h, cur, lo, hi, 0, sink_val, sink != nullptr,
                nullptr, nullptr, nullptr, oh, gh);
        else
            flash_core_impl<true, false, false, 0>(qh, k_fp8, v_fp8, nullptr, nullptr, nullptr,
                nullptr, nullptr, b, h, cur, lo, hi, 0, sink_val, sink != nullptr,
                nullptr, nullptr, nullptr, oh, gh);
    } else {
        if (bh_ptr != nullptr)
            flash_core_impl<false, false, false, 1>(qh, nullptr, nullptr, k_bf, v_bf, nullptr,
                bh_ptr, nullptr, b, h, cur, lo, hi, 0, sink_val, sink != nullptr,
                nullptr, nullptr, nullptr, oh, gh);
        else
            flash_core_impl<false, false, false, 0>(qh, nullptr, nullptr, k_bf, v_bf, nullptr,
                nullptr, nullptr, b, h, cur, lo, hi, 0, sink_val, sink != nullptr,
                nullptr, nullptr, nullptr, oh, gh);
    }
}

extern "C" __global__ __launch_bounds__(256) void inkling_flash_decode_global_sink_rel_splitk(
    const float* __restrict__ q,
    const uint8_t* __restrict__ k_fp8, const uint8_t* __restrict__ v_fp8,
    const __nv_bfloat16* __restrict__ k_bf, const __nv_bfloat16* __restrict__ v_bf,
    const int32_t* __restrict__ page_table,
    const float* __restrict__ bias,
    const int32_t* __restrict__ seq_len,
    float* __restrict__ part_o,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    int kv_is_fp8,
    int max_pages,
    int B
) {
    const int bh = blockIdx.x;
    const int s = blockIdx.y;
    const int S = gridDim.y;
    if (bh >= B * 24) return;
    const int b = bh / 24, h = bh % 24;
    const int total = seq_len[b];
    const int cur = total - 1;
    int lo = (int)(((int64_t)total * s) / S);
    int hi = (int)(((int64_t)total * (s + 1)) / S);
    if (hi < lo) hi = lo;
    const float* qh = q + ((size_t)b * 24 + h) * 128;
    const float* bh_ptr = (bias != nullptr) ? (bias + ((size_t)b * 24 + h) * 1024) : nullptr;
    const size_t pbase = (((size_t)b * 24 + h) * S + s);
    float* poh = part_o + pbase * 128;
    float* pmh = part_m + pbase;
    float* plh = part_l + pbase;
    const int bias_mode_dummy = 0;
    (void)bias_mode_dummy;
    if (kv_is_fp8) {
        if (bh_ptr != nullptr)
            flash_core_impl<true, true, true, 1>(qh, k_fp8, v_fp8, nullptr, nullptr, page_table,
                bh_ptr, nullptr, b, h, cur, lo, hi, max_pages, 0.0f, false,
                poh, pmh, plh, nullptr, nullptr);
        else
            flash_core_impl<true, true, true, 0>(qh, k_fp8, v_fp8, nullptr, nullptr, page_table,
                nullptr, nullptr, b, h, cur, lo, hi, max_pages, 0.0f, false,
                poh, pmh, plh, nullptr, nullptr);
    } else {
        if (bh_ptr != nullptr)
            flash_core_impl<false, true, true, 1>(qh, nullptr, nullptr, k_bf, v_bf, page_table,
                bh_ptr, nullptr, b, h, cur, lo, hi, max_pages, 0.0f, false,
                poh, pmh, plh, nullptr, nullptr);
        else
            flash_core_impl<false, true, true, 0>(qh, nullptr, nullptr, k_bf, v_bf, page_table,
                nullptr, nullptr, b, h, cur, lo, hi, max_pages, 0.0f, false,
                poh, pmh, plh, nullptr, nullptr);
    }
}

extern "C" __global__ __launch_bounds__(128) void inkling_flash_decode_splitk_reduce(
    const float* __restrict__ part_o,
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    const float* __restrict__ sink,
    const float* __restrict__ gate,
    __nv_bfloat16* __restrict__ out,
    int num_splits,
    int B
) {
    const int bh = blockIdx.x;
    if (bh >= B * 24) return;
    const int b = bh / 24, h = bh % 24;
    const int d = threadIdx.x;
    const size_t base = ((size_t)b * 24 + h) * num_splits;
    float sink_val = (sink != nullptr) ? sink[(size_t)b * 24 + h] : -3.402823466e+38f;
    float gmax = sink_val;
    for (int s = 0; s < num_splits; ++s)
        if (part_l[base + s] > 0.0f) gmax = fmaxf(gmax, part_m[base + s]);
    float gl = (sink != nullptr) ? __expf(sink_val - gmax) : 0.0f;
    float go = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        if (part_l[base + s] > 0.0f) {
            float w = __expf(part_m[base + s] - gmax);
            gl = fmaf(part_l[base + s], w, gl);
            go = fmaf(part_o[(base + s) * 128 + d], w, go);
        }
    }
    float v = (gl > 0.0f) ? (go / gl) : 0.0f;
    if (gate != nullptr) v *= sigmoid_f(gate[(((size_t)b * 24 + h) * 128) + d]);
    out[(((size_t)b * 24 + h) * 128) + d] = f32_to_bf16(v);
}

extern "C" __global__ __launch_bounds__(256) void inkling_flash_prefill_sink_rel(
    const float* __restrict__ q,
    const float* __restrict__ rel,
    const float* __restrict__ proj16,
    const uint8_t* __restrict__ k_fp8, const uint8_t* __restrict__ v_fp8,
    const __nv_bfloat16* __restrict__ k_bf, const __nv_bfloat16* __restrict__ v_bf,
    const int32_t* __restrict__ page_table,
    const float* __restrict__ sink,
    const float* __restrict__ gate,
    const int32_t* __restrict__ pos_arr,
    __nv_bfloat16* __restrict__ out,
    int kv_is_fp8,
    int is_swa,
    int max_pages,
    int B,
    int T
) {
    const int bt_h = blockIdx.x;
    const int total_blocks = B * T * 24;
    if (bt_h >= total_blocks) return;
    const int h = bt_h % 24;
    const int bt = bt_h / 24;
    const int t = bt % T;
    const int b = bt / T;
    const int tid = threadIdx.x;
    const int qpos = pos_arr[t];

    __shared__ float s_bias[1024];
    {
        const float* relh = rel + (((size_t)b * T + t) * 24 + h) * 16;
        float rv[16];
        #pragma unroll
        for (int r = 0; r < 16; ++r) rv[r] = relh[r];
        for (int d = tid; d < 1024; d += 256) {
            float a = 0.0f;
            #pragma unroll
            for (int r = 0; r < 16; ++r) a = fmaf(rv[r], proj16[(size_t)r * 1024 + d], a);
            s_bias[d] = a;
        }
    }
    __syncthreads();

    const float* qh = q + (((size_t)b * T + t) * 24 + h) * 128;
    float sink_val = (sink != nullptr) ? sink[(((size_t)b * T + t) * 24) + h] : -3.402823466e+38f;
    __nv_bfloat16* oh = out + (((size_t)b * T + t) * 24 + h) * 128;
    const float* gh = (gate != nullptr) ? (gate + (((size_t)b * T + t) * 24 + h) * 128) : nullptr;
    int lo = is_swa ? (qpos - (INK_SWA - 1)) : 0;
    if (lo < 0) lo = 0;
    int hi = qpos + 1;
    if (hi < lo) hi = lo;
    if (is_swa) {
        if (kv_is_fp8)
            flash_core_impl<true, false, false, 2>(qh, k_fp8, v_fp8, nullptr, nullptr, nullptr,
                nullptr, s_bias, b, h, qpos, lo, hi, 0, sink_val, sink != nullptr,
                nullptr, nullptr, nullptr, oh, gh);
        else
            flash_core_impl<false, false, false, 2>(qh, nullptr, nullptr, k_bf, v_bf, nullptr,
                nullptr, s_bias, b, h, qpos, lo, hi, 0, sink_val, sink != nullptr,
                nullptr, nullptr, nullptr, oh, gh);
    } else {
        if (kv_is_fp8)
            flash_core_impl<true, true, false, 2>(qh, k_fp8, v_fp8, nullptr, nullptr, page_table,
                nullptr, s_bias, b, h, qpos, lo, hi, max_pages, sink_val, sink != nullptr,
                nullptr, nullptr, nullptr, oh, gh);
        else
            flash_core_impl<false, true, false, 2>(qh, nullptr, nullptr, k_bf, v_bf, page_table,
                nullptr, s_bias, b, h, qpos, lo, hi, max_pages, sink_val, sink != nullptr,
                nullptr, nullptr, nullptr, oh, gh);
    }
}

extern "C" __global__ void inkling_apply_attn_gate_bf16(
    const __nv_bfloat16* __restrict__ in,
    const float* __restrict__ gate,
    __nv_bfloat16* __restrict__ out,
    int N
) {
    int npairs = N / 2;
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    int pstride = gridDim.x * blockDim.x;
    for (; p < npairs; p += pstride) {
        int i = 2 * p;
        float2 a = bf162_to_f2(*reinterpret_cast<const __nv_bfloat162*>(in + i));
        __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(out + i);
        op[0] = f2_to_bf162(a.x * sigmoid_f(gate[i]), a.y * sigmoid_f(gate[i + 1]));
    }
    if (N % 2 == 1 && blockIdx.x == 0 && threadIdx.x == 0) {
        int i = N - 1;
        out[i] = f32_to_bf16(bf16_to_f32(in[i]) * sigmoid_f(gate[i]));
    }
}
