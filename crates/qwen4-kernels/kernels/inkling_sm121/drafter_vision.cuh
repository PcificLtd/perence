#pragma once

#include "common_sm121.cuh"

extern "C" __global__ __launch_bounds__(256) void dflash2_grouped_conv2_fused(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ side0,
    const float* __restrict__ side1,
    const __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out,
    int C,
    int group_size,
    int T
) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    __shared__ float s_y[4096];
    __shared__ float s_red[8];
    const int G = C / group_size;
    const __nv_bfloat16* xrow = x + (size_t)t * C;
    const __nv_bfloat16* xprev = (t > 0) ? (x + (size_t)(t - 1) * C) : nullptr;
    const __nv_bfloat16* rrow = (residual != nullptr) ? (residual + (size_t)t * C) : nullptr;
    const float* s0row = side0 + (size_t)t * G;
    const float* s1row = side1 + (size_t)t * G;
    for (int c = tid; c < C; c += 256) {
        int g = c / group_size;
        float y = s0row[g] * bf16_to_f32(xrow[c]);
        if (xprev != nullptr) y = fmaf(s1row[g], bf16_to_f32(xprev[c]), y);
        if (rrow != nullptr) y += bf16_to_f32(rrow[c]);
        s_y[c] = y;
    }
    __syncthreads();
    float ss = 0.0f;
    for (int c = tid; c < C; c += 256) ss = fmaf(s_y[c], s_y[c], ss);
    float inv = rsqrtf(block_reduce_sum_256(ss, s_red) * (1.0f / (float)C) + 1e-6f);
    __nv_bfloat16* orow = out + (size_t)t * C;
    for (int c = tid; c < C; c += 256) {
        float v = s_y[c] * inv;
        if (norm_w != nullptr) v *= bf16_to_f32(norm_w[c]);
        orow[c] = f32_to_bf16(v);
    }
    __syncthreads();
}

__device__ __forceinline__ void rope_qk_norm_impl(
    __nv_bfloat16* __restrict__ q, __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ qw, const __nv_bfloat16* __restrict__ kw,
    const int32_t* __restrict__ pos_arr,
    int nq, int nkv, int D, float theta
) {
    const int gh = blockIdx.x;
    const int ntot = nq + nkv;
    const int t = gh / ntot;
    const int h = gh % ntot;
    const int tid = threadIdx.x;
    const bool is_q = h < nq;
    const int hh = is_q ? h : h - nq;
    __nv_bfloat16* base = is_q ? (q + (((size_t)t * nq) + hh) * D)
                               : (k + (((size_t)t * nkv) + hh) * D);
    const __nv_bfloat16* w = is_q ? qw : kw;
    const int half = D >> 1;
    const int pos = pos_arr[t];

    __shared__ float s_red[8];
    __shared__ float s_inv;
    __shared__ float s_v[512];
    float ss = 0.0f;
    for (int d = tid; d < D; d += 128) {
        float v = bf16_to_f32(base[d]);
        s_v[d] = v;
        ss = fmaf(v, v, ss);
    }
    {
        float tot = block_reduce_sum_256(ss, s_red);
        if (tid == 0) s_inv = rsqrtf(tot * (1.0f / (float)D) + 1e-6f);
    }
    __syncthreads();
    for (int d = tid; d < D; d += 128) {
        int pair = (d < half) ? d : (d - half);
        int partner = (d < half) ? (d + half) : (d - half);
        float freq = powf(theta, -2.0f * (float)pair / (float)D);
        float ang = (float)pos * freq;
        float cs, sn;
        __sincosf(ang, &sn, &cs);
        float v = s_v[d] * s_inv;
        float vp = s_v[partner] * s_inv;
        float outv = (d < half) ? (v * cs - vp * sn) : (v * cs + vp * sn);
        if (w != nullptr) outv *= bf16_to_f32(w[d]);
        base[d] = f32_to_bf16(outv);
    }
    __syncthreads();
}

extern "C" __global__ __launch_bounds__(128) void dflash2_rope_qk_norm(
    __nv_bfloat16* __restrict__ q, __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ qw, const __nv_bfloat16* __restrict__ kw,
    const int32_t* __restrict__ pos_arr,
    int nq, int nkv, int D, int T
) {
    if (blockIdx.x >= (unsigned)(T * (nq + nkv))) return;
    rope_qk_norm_impl(q, k, qw, kw, pos_arr, nq, nkv, D, 10000.0f);
}

extern "C" __global__ __launch_bounds__(128) void dspark_rope_qk_norm(
    __nv_bfloat16* __restrict__ q, __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ qw, const __nv_bfloat16* __restrict__ kw,
    const int32_t* __restrict__ pos_arr,
    int nq, int nkv, int D, int T
) {
    if (blockIdx.x >= (unsigned)(T * (nq + nkv))) return;
    rope_qk_norm_impl(q, k, qw, kw, pos_arr, nq, nkv, D, 1000000.0f);
}

extern "C" __global__ __launch_bounds__(128) void dflash2_block_attn_swa2048(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_all,
    const __nv_bfloat16* __restrict__ v_all,
    __nv_bfloat16* __restrict__ out,
    int T, int capacity, int nq, int nkv, int D
) {
    const int th = blockIdx.x;
    if (th >= T * nq) return;
    const int t = th / nq;
    const int qh = th % nq;
    const int kvh = (nkv > 0) ? (qh * nkv / nq) : 0;
    const int d = threadIdx.x;
    __shared__ float s_red[8];
    const __nv_bfloat16* qrow = q + (((size_t)t * nq) + qh) * D;
    float qv = (d < D) ? bf16_to_f32(qrow[d]) : 0.0f;

    const int block_start = t & ~7;
    int lo = block_start - 2048;
    if (lo < 0) lo = 0;
    int hi = block_start + 7;
    if (hi > capacity - 1) hi = capacity - 1;
    float scale = rsqrtf((float)D);
    float m = -3.402823466e+38f, l = 0.0f, o = 0.0f;
    for (int p = lo; p <= hi; ++p) {
        if (p < 0 || p >= capacity) continue;
        float kv = (d < D) ? bf16_to_f32(k_all[(((size_t)p * nkv) + kvh) * D + d]) : 0.0f;
        float score = block_reduce_sum_256(qv * kv, s_red) * scale;
        float sc2, pp;
        online_softmax_step(score, m, l, sc2, pp);
        float vv = (d < D) ? bf16_to_f32(v_all[(((size_t)p * nkv) + kvh) * D + d]) : 0.0f;
        o = fmaf(pp, vv, o * sc2);
    }
    if (d < D) {
        float v = (l > 0.0f) ? (o / l) : 0.0f;
        out[(((size_t)t * nq) + qh) * D + d] = f32_to_bf16(v);
    }
}

extern "C" __global__ __launch_bounds__(256) void dflash2_selector_score_top16(
    const __nv_bfloat16* __restrict__ feat,
    const int* __restrict__ cand_ids,
    const __nv_bfloat16* __restrict__ code_pred,
    const __nv_bfloat16* __restrict__ code_succ,
    int32_t* __restrict__ out_idx,
    float* __restrict__ out_val,
    float* __restrict__ scores_out,
    int prev_token_id,
    int num_cands,
    int T
) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nc = (num_cands > 1024) ? 1024 : num_cands;
    __shared__ float s_total[1024];
    __shared__ float s_pred_term;

    const __nv_bfloat16* frow = feat + (size_t)t * 256;
    {
        const int safe_prev = (prev_token_id >= 0 && prev_token_id < 201024) ? prev_token_id : 0;
        const __nv_bfloat16* prow = code_pred + (size_t)safe_prev * 256;
        float ap = bf16_to_f32(frow[tid]) * bf16_to_f32(prow[tid]);
        __shared__ float s_red[8];
        float tot = block_reduce_sum_256(ap, s_red);
        if (tid == 0) s_pred_term = softcap(tot, 30.0f);
    }
    __syncthreads();
    for (int c = warp; c < nc; c += 8) {
        const int tok = cand_ids[c];
        if (tok < 0 || tok >= 201024) {
            if (lane == 0) s_total[c] = -3.402823466e+38f;
            continue;
        }
        float as = 0.0f;
        const uint4* srow = reinterpret_cast<const uint4*>(code_succ + (size_t)tok * 256);
        const uint4* f4 = reinterpret_cast<const uint4*>(frow);
        for (int i = lane; i < 32; i += 32) {
            uint4 sr = srow[i];
            uint4 fr = f4[i];
            const __nv_bfloat162* sb = reinterpret_cast<const __nv_bfloat162*>(&sr);
            const __nv_bfloat162* fb = reinterpret_cast<const __nv_bfloat162*>(&fr);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 sv = bf162_to_f2(sb[j]);
                float2 fv = bf162_to_f2(fb[j]);
                as = fmaf(sv.x, fv.x, fmaf(sv.y, fv.y, as));
            }
        }
        float ts = warp_reduce_sum(as);
        if (lane == 0) s_total[c] = s_pred_term + softcap(ts, 30.0f);
    }
    __syncthreads();
    if (scores_out != nullptr) {
        for (int c = tid; c < nc; c += 256) scores_out[(size_t)t * num_cands + c] = s_total[c];
    }
    if (tid == 0) {
        float used[16];
        int32_t uidx[16];
        for (int k = 0; k < 16; ++k) {
            float best = -3.402823466e+38f;
            int bi = 0;
            for (int i = 0; i < nc; ++i) {
                bool taken = false;
                for (int u = 0; u < k; ++u) if (uidx[u] == i) { taken = true; break; }
                if (taken) continue;
                if (s_total[i] > best) { best = s_total[i]; bi = i; }
            }
            uidx[k] = bi;
            used[k] = best;
        }
        for (int k = 0; k < 16; ++k) {
            out_idx[(size_t)t * 16 + k] = (nc > 0) ? cand_ids[uidx[k]] : 0;
            out_val[(size_t)t * 16 + k] = used[k];
        }
    }
    __syncthreads();
}

extern "C" __global__ __launch_bounds__(256) void dspark_dflare_mix(
    const __nv_bfloat16* __restrict__ taps,
    const __nv_bfloat16* __restrict__ query,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out,
    int C,
    int T
) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    __shared__ float s_red[8];
    __shared__ float s_w[4];
    const __nv_bfloat16* qrow = query + (size_t)t * C;
    float inv = rsqrtf((float)C);
    float dotp[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) dotp[i] = 0.0f;
    float invs[4];
    #pragma unroll
    for (int tap = 0; tap < 4; ++tap) {
        const __nv_bfloat16* trow = taps + (((size_t)tap * T) + t) * C;
        float ss = 0.0f;
        for (int c = tid; c < C; c += 256) {
            float v = bf16_to_f32(trow[c]);
            ss = fmaf(v, v, ss);
        }
        float tot = block_reduce_sum_256(ss, s_red);
        invs[tap] = rsqrtf(tot * (1.0f / (float)C) + 1e-6f);
        float dp = 0.0f;
        for (int c = tid; c < C; c += 256) {
            float v = bf16_to_f32(trow[c]) * invs[tap];
            dp = fmaf(bf16_to_f32(qrow[c]), v, dp);
        }
        dotp[tap] = block_reduce_sum_256(dp, s_red) * inv;
    }
    if (tid == 0) {
        float mx = dotp[0];
        #pragma unroll
        for (int i = 1; i < 4; ++i) mx = fmaxf(mx, dotp[i]);
        float sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) { s_w[i] = __expf(dotp[i] - mx); sum += s_w[i]; }
        float iv = 1.0f / fmaxf(sum, 1e-20f);
        #pragma unroll
        for (int i = 0; i < 4; ++i) s_w[i] *= iv;
    }
    __syncthreads();
    __shared__ float s_mix_ss;
    float my_ss = 0.0f;
    for (int c = tid; c < C; c += 256) {
        float a = 0.0f;
        #pragma unroll
        for (int tap = 0; tap < 4; ++tap) {
            const __nv_bfloat16* trow = taps + (((size_t)tap * T) + t) * C;
            a = fmaf(s_w[tap], bf16_to_f32(trow[c]) * invs[tap], a);
        }
        my_ss = fmaf(a, a, my_ss);
    }
    {
        float tot = block_reduce_sum_256(my_ss, s_red);
        if (tid == 0) s_mix_ss = rsqrtf(tot * (1.0f / (float)C) + 1e-6f);
    }
    __syncthreads();
    __nv_bfloat16* orow = out + (size_t)t * C;
    for (int c = tid; c < C; c += 256) {
        float a = 0.0f;
        #pragma unroll
        for (int tap = 0; tap < 4; ++tap) {
            const __nv_bfloat16* trow = taps + (((size_t)tap * T) + t) * C;
            a = fmaf(s_w[tap], bf16_to_f32(trow[c]) * invs[tap], a);
        }
        float v = a * s_mix_ss;
        if (norm_w != nullptr) v *= bf16_to_f32(norm_w[c]);
        orow[c] = f32_to_bf16(v);
    }
    __syncthreads();
}

extern "C" __global__ __launch_bounds__(256) void dspark_markov_step(
    const float* __restrict__ precomputed_raw,
    float* __restrict__ state,
    const __nv_bfloat16* __restrict__ rnn_proj,
    const __nv_bfloat16* __restrict__ markov_w1,
    const __nv_bfloat16* __restrict__ hidden_out,
    const __nv_bfloat16* __restrict__ hidden_out_bias,
    __nv_bfloat16* __restrict__ delta_h,
    int prev_token_id,
    int B
) {
    const int b = blockIdx.x;
    if (b >= B) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_u[512];
    __shared__ float s_raw[768];
    __shared__ float s_lat[256];
    float* srow = state + (size_t)b * 256;
    if (tid < 256) s_u[tid] = srow[tid];
    {
        const int safe_prev = (prev_token_id >= 0 && prev_token_id < 201024) ? prev_token_id : 0;
        const __nv_bfloat16* mrow = markov_w1 + (size_t)safe_prev * 256;
        if (tid < 256) s_u[256 + tid] = bf16_to_f32(mrow[tid]);
    }
    __syncthreads();

    const float* praw = precomputed_raw + (size_t)b * 768;
    for (int i = warp; i < 768; i += 8) {
        const __nv_bfloat16* wrow = rnn_proj + (size_t)i * 5120;
        float acc = 0.0f;
        for (int k = lane; k < 512; k += 32) {
            acc = fmaf(bf16_to_f32(wrow[k]), s_u[k], acc);
        }
        float tot = warp_reduce_sum(acc);
        if (lane == 0) s_raw[i] = praw[i] + tot;
    }
    __syncthreads();

    if (tid < 256) {
        const float gate_sig = sigmoid_f(s_raw[tid]);
        const float cand_t = tanhf(s_raw[256 + tid]);
        const float s_new = fmaf(gate_sig, srow[tid],
                                 (1.0f - gate_sig) * cand_t);
        srow[tid] = s_new;
        s_lat[tid] = tanhf(s_raw[512 + tid]);
    }
    __syncthreads();

    __nv_bfloat16* orow = delta_h + (size_t)b * 2304;
    for (int j = warp; j < 2304; j += 8) {
        const uint4* w4 = reinterpret_cast<const uint4*>(hidden_out + (size_t)j * 256);
        uint4 wr = w4[lane];
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wr);
        float acc = 0.0f;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            float2 wv = bf162_to_f2(wb[q]);
            int base = lane * 8 + q * 2;
            acc = fmaf(wv.x, s_lat[base], fmaf(wv.y, s_lat[base + 1], acc));
        }
        float tot = warp_reduce_sum(acc);
        if (lane == 0) {
            float v = tot + ((hidden_out_bias != nullptr) ? bf16_to_f32(hidden_out_bias[j]) : 0.0f);
            orow[j] = f32_to_bf16(v);
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void vit_layernorm_f32_bf16(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    __nv_bfloat16* __restrict__ out,
    float eps,
    int D,
    int T
) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    __shared__ float s_x[4096];
    __shared__ float s_red[8];
    const float* xrow = x + (size_t)t * D;
    for (int c = tid; c < D; c += 256) s_x[c] = xrow[c];
    __syncthreads();
    float ss = 0.0f, s1 = 0.0f;
    for (int c = tid; c < D; c += 256) { ss = fmaf(s_x[c], s_x[c], ss); s1 += s_x[c]; }
    float sum = block_reduce_sum_256(s1, s_red);
    float sumsq = block_reduce_sum_256(ss, s_red);
    float inv_n = 1.0f / (float)D;
    float mean = sum * inv_n;
    float var = fmaxf(sumsq * inv_n - mean * mean, 0.0f);
    float invstd = rsqrtf(var + eps);
    __nv_bfloat16* orow = out + (size_t)t * D;
    for (int c = tid; c < D; c += 256) {
        float v = (s_x[c] - mean) * invstd;
        if (w != nullptr) v *= w[c];
        if (b != nullptr) v += b[c];
        orow[c] = f32_to_bf16(v);
    }
    __syncthreads();
}

extern "C" __global__ __launch_bounds__(128) void vit_axial_rope_2d(
    __nv_bfloat16* __restrict__ q,
    __nv_bfloat16* __restrict__ k,
    const int32_t* __restrict__ pos_y,
    const int32_t* __restrict__ pos_x,
    float theta,
    int H,
    int D,
    int T
) {
    const int th = blockIdx.x;
    if (th >= T * H) return;
    const int t = th / H;
    const int h = th % H;
    const int tid = threadIdx.x;
    __nv_bfloat16* base = (blockIdx.z == 0)
        ? (q + (((size_t)t * H) + h) * D)
        : (k + (((size_t)t * H) + h) * D);
    const int half = D >> 1;
    __shared__ float s_v[256];
    for (int d = tid; d < D; d += 128) s_v[d] = bf16_to_f32(base[d]);
    __syncthreads();
    for (int d = tid; d < D; d += 128) {
        const int pair = d >> 1;
        const int pos = (d < half) ? pos_x[t] : pos_y[t];
        const int j = pair % (half >> 1);
        const int partner = d ^ 1;
        float freq = powf(theta, -2.0f * (float)j / (float)half);
        float ang = (float)pos * freq;
        float cs, sn;
        __sincosf(ang, &sn, &cs);
        float v = s_v[d];
        float vp = s_v[partner];
        float outv = ((d & 1) == 0) ? (v * cs - vp * sn) : (v * cs + vp * sn);
        base[d] = f32_to_bf16(outv);
    }
    __syncthreads();
}

extern "C" __global__ __launch_bounds__(128) void vit_flash_attn_bf16(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    __nv_bfloat16* __restrict__ out,
    int T, int H, int D
) {
    const int th = blockIdx.x;
    if (th >= T * H) return;
    const int t = th / H;
    const int h = th % H;
    const int d = threadIdx.x;
    __shared__ float s_red[8];
    float qv = (d < D) ? bf16_to_f32(q[(((size_t)t * H) + h) * D + d]) : 0.0f;
    float scale = rsqrtf((float)D);
    float m = -3.402823466e+38f, l = 0.0f, o = 0.0f;
    for (int p = 0; p < T; ++p) {
        float kv = (d < D) ? bf16_to_f32(k[(((size_t)p * H) + h) * D + d]) : 0.0f;
        float score = block_reduce_sum_256(qv * kv, s_red) * scale;
        float sc2, pp;
        online_softmax_step(score, m, l, sc2, pp);
        float vv = (d < D) ? bf16_to_f32(v[(((size_t)p * H) + h) * D + d]) : 0.0f;
        o = fmaf(pp, vv, o * sc2);
    }
    if (d < D) {
        float val = (l > 0.0f) ? (o / l) : 0.0f;
        out[(((size_t)t * H) + h) * D + d] = f32_to_bf16(val);
    }
}

extern "C" __global__ void vit_layerscale_residual(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ y,
    const float* __restrict__ ls,
    __nv_bfloat16* __restrict__ out,
    int N,
    int D
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (; i < N; i += stride) {
        float v = bf16_to_f32(x[i]) + ls[i % D] * bf16_to_f32(y[i]);
        out[i] = f32_to_bf16(v);
    }
}

extern "C" __global__ void vit_gelu_bias(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ bias,
    __nv_bfloat16* __restrict__ out,
    int N,
    int D
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    const float inv_sqrt2 = 0.7071067811865476f;
    for (; i < N; i += stride) {
        float v = bf16_to_f32(x[i]) + bias[i % D];
        float g = 0.5f * v * (1.0f + erff(v * inv_sqrt2));
        out[i] = f32_to_bf16(g);
    }
}

extern "C" __global__ void vit_2x2_merge(
    const __nv_bfloat16* __restrict__ in,
    __nv_bfloat16* __restrict__ out,
    int H, int W, int C
) {
    const int Ho = H >> 1, Wo = W >> 1;
    const int total = Ho * Wo * 4 * C;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (; idx < total; idx += stride) {
        int c = idx % C;
        int rest = idx / C;
        int quad = rest % 4;
        int cell = rest / 4;
        int oy = cell / Wo;
        int ox = cell % Wo;
        int dy = quad >> 1;
        int dx = quad & 1;
        int sy = oy * 2 + dy;
        int sx = ox * 2 + dx;
        out[idx] = in[((size_t)(sy * W + sx)) * C + c];
    }
}
