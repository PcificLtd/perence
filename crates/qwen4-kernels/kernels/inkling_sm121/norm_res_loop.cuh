#pragma once

#include "common_sm121.cuh"

extern "C" __global__ __launch_bounds__(256) void inkling_embed_norm_bf16(
    const __nv_bfloat16* __restrict__ embed,
    const int32_t* __restrict__ token_ids,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int M
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    __shared__ float s_red[8];
    const __nv_bfloat16* row = embed + (size_t)token_ids[m] * INK_D;
    float vals[9];
    float ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        int d = tid + i * 256;
        float v = bf16_to_f32(row[d]);
        vals[i] = v;
        ss = fmaf(v, v, ss);
    }
    float inv = rsqrtf(block_reduce_sum_256(ss, s_red) * (1.0f / 2304.0f) + 1e-6f);
    __nv_bfloat16* orow = out + (size_t)m * INK_D;
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        int d = tid + i * 256;
        float v = vals[i] * inv;
        if (w != nullptr) v *= bf16_to_f32(w[d]);
        orow[d] = f32_to_bf16(v);
    }
}

extern "C" __global__ __launch_bounds__(256) void inkling_rmsnorm_bf16(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int M
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    __shared__ float s_red[8];
    const __nv_bfloat16* row = x + (size_t)m * INK_D;
    float vals[9];
    float ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        int d = tid + i * 256;
        float v = bf16_to_f32(row[d]);
        vals[i] = v;
        ss = fmaf(v, v, ss);
    }
    float inv = rsqrtf(block_reduce_sum_256(ss, s_red) * (1.0f / 2304.0f) + 1e-6f);
    __nv_bfloat16* orow = out + (size_t)m * INK_D;
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        int d = tid + i * 256;
        float v = vals[i] * inv;
        if (w != nullptr) v *= bf16_to_f32(w[d]);
        orow[d] = f32_to_bf16(v);
    }
}

__device__ __forceinline__ float attnres_inv_rms(float ss_total) {
    return rsqrtf(ss_total * (1.0f / 2304.0f) + 1e-6f);
}

extern "C" __global__ __launch_bounds__(256) void inkling_attn_res_mix_1(
    const __nv_bfloat16* __restrict__ saved,
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ query,
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ norm_w,
    int m_saved,
    int B
) {
    const int b = blockIdx.x;
    if (b >= B) return;
    const int tid = threadIdx.x;
    const int n = m_saved + 1;

    __shared__ __align__(16) __nv_bfloat16 s_sn[5 * 2304];
    __shared__ float s_red[8];
    __shared__ float s_inv[5];
    __shared__ float s_w[5];

    const __nv_bfloat16* xrow = x + (size_t)b * INK_D;
    const __nv_bfloat16* srow0 = (m_saved > 0) ? (saved + (size_t)b * 4 * INK_D) : nullptr;

    float ss[5];
    #pragma unroll
    for (int s = 0; s < 5; ++s) ss[s] = 0.0f;
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        int d = tid + i * 256;
        if (m_saved > 0) {
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                if (s < m_saved) {
                    float v = bf16_to_f32(srow0[(size_t)s * INK_D + d]);
                    ss[s] = fmaf(v, v, ss[s]);
                }
            }
        }
        float vx = bf16_to_f32(xrow[d]);
        ss[m_saved] = fmaf(vx, vx, ss[m_saved]);
    }
    #pragma unroll
    for (int s = 0; s < 5; ++s) {
        if (s < n) {
            float tot = block_reduce_sum_256(ss[s], s_red);
            if (tid == 0) s_inv[s] = attnres_inv_rms(tot);
        }
    }
    __syncthreads();

    float dotp[5];
    #pragma unroll
    for (int s = 0; s < 5; ++s) dotp[s] = 0.0f;
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        int d = tid + i * 256;
        float qq = __ldg(query + d);
        if (m_saved > 0) {
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                if (s < m_saved) {
                    float v = bf16_to_f32(srow0[(size_t)s * INK_D + d]) * s_inv[s];
                    s_sn[s * 2304 + d] = f32_to_bf16(v);
                    dotp[s] = fmaf(qq, v, dotp[s]);
                }
            }
        }
        {
            float v = bf16_to_f32(xrow[d]) * s_inv[m_saved];
            s_sn[m_saved * 2304 + d] = f32_to_bf16(v);
            dotp[m_saved] = fmaf(qq, v, dotp[m_saved]);
        }
    }
    __shared__ float s_dot[5];
    #pragma unroll
    for (int s = 0; s < 5; ++s) {
        if (s < n) {
            float tot = block_reduce_sum_256(dotp[s], s_red);
            if (tid == 0) s_dot[s] = tot * 0.020833333f;
        }
    }
    __syncthreads();
    if (tid == 0) {
        float mx = -3.402823466e+38f;
        for (int s = 0; s < n; ++s) mx = fmaxf(mx, s_dot[s]);
        float sum = 0.0f;
        for (int s = 0; s < n; ++s) {
            s_w[s] = __expf(s_dot[s] - mx);
            sum += s_w[s];
        }
        float inv_sum = 1.0f / fmaxf(sum, 1e-20f);
        for (int s = 0; s < n; ++s) s_w[s] *= inv_sum;
    }
    __syncthreads();

    float acc[9];
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        float a = 0.0f;
        #pragma unroll
        for (int s = 0; s < 5; ++s) {
            if (s < n) a = fmaf(s_w[s], bf16_to_f32(s_sn[s * 2304 + tid + i * 256]), a);
        }
        acc[i] = a;
    }
    float inv_out = 1.0f;
    if (norm_w != nullptr) {
        float ss2 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 9; ++i) ss2 = fmaf(acc[i], acc[i], ss2);
        inv_out = attnres_inv_rms(block_reduce_sum_256(ss2, s_red));
    }
    __nv_bfloat16* orow = out + (size_t)b * INK_D;
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        int d = tid + i * 256;
        float v = acc[i] * inv_out;
        if (norm_w != nullptr) v *= bf16_to_f32(norm_w[d]);
        orow[d] = f32_to_bf16(v);
    }
}

extern "C" __global__ __launch_bounds__(256) void inkling_attn_res_mix_3(
    const __nv_bfloat16* __restrict__ saved,
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ queries,
    __nv_bfloat16* __restrict__ out_q,
    __nv_bfloat16* __restrict__ out_k,
    __nv_bfloat16* __restrict__ out_v,
    const __nv_bfloat16* __restrict__ norm_q,
    const __nv_bfloat16* __restrict__ norm_k,
    const __nv_bfloat16* __restrict__ norm_v,
    int m_saved,
    int B
) {
    const int b = blockIdx.x;
    if (b >= B) return;
    const int tid = threadIdx.x;
    const int n = m_saved + 1;

    __shared__ __align__(16) __nv_bfloat16 s_sn[5 * 2304];
    __shared__ float s_red[8];
    __shared__ float s_inv[5];
    __shared__ float s_w[3][5];

    const __nv_bfloat16* xrow = x + (size_t)b * INK_D;
    const __nv_bfloat16* srow0 = (m_saved > 0) ? (saved + (size_t)b * 4 * INK_D) : nullptr;

    float ss[5];
    #pragma unroll
    for (int s = 0; s < 5; ++s) ss[s] = 0.0f;
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        int d = tid + i * 256;
        if (m_saved > 0) {
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                if (s < m_saved) {
                    float v = bf16_to_f32(srow0[(size_t)s * INK_D + d]);
                    ss[s] = fmaf(v, v, ss[s]);
                }
            }
        }
        float vx = bf16_to_f32(xrow[d]);
        ss[m_saved] = fmaf(vx, vx, ss[m_saved]);
    }
    #pragma unroll
    for (int s = 0; s < 5; ++s) {
        if (s < n) {
            float tot = block_reduce_sum_256(ss[s], s_red);
            if (tid == 0) s_inv[s] = attnres_inv_rms(tot);
        }
    }
    __syncthreads();

    float dotp[3][5];
    #pragma unroll
    for (int j = 0; j < 3; ++j)
        #pragma unroll
        for (int s = 0; s < 5; ++s) dotp[j][s] = 0.0f;
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        int d = tid + i * 256;
        float qq[3];
        #pragma unroll
        for (int j = 0; j < 3; ++j) qq[j] = __ldg(queries + j * INK_D + d);
        if (m_saved > 0) {
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                if (s < m_saved) {
                    float v = bf16_to_f32(srow0[(size_t)s * INK_D + d]) * s_inv[s];
                    s_sn[s * 2304 + d] = f32_to_bf16(v);
                    #pragma unroll
                    for (int j = 0; j < 3; ++j) dotp[j][s] = fmaf(qq[j], v, dotp[j][s]);
                }
            }
        }
        {
            float v = bf16_to_f32(xrow[d]) * s_inv[m_saved];
            s_sn[m_saved * 2304 + d] = f32_to_bf16(v);
            #pragma unroll
            for (int j = 0; j < 3; ++j) dotp[j][m_saved] = fmaf(qq[j], v, dotp[j][m_saved]);
        }
    }
    __shared__ float s_dot[3][5];
    #pragma unroll
    for (int j = 0; j < 3; ++j) {
        #pragma unroll
        for (int s = 0; s < 5; ++s) {
            if (s < n) {
                float tot = block_reduce_sum_256(dotp[j][s], s_red);
                if (tid == 0) s_dot[j][s] = tot * 0.020833333f;
            }
        }
    }
    __syncthreads();
    if (tid == 0) {
        for (int j = 0; j < 3; ++j) {
            float mx = -3.402823466e+38f;
            for (int s = 0; s < n; ++s) mx = fmaxf(mx, s_dot[j][s]);
            float sum = 0.0f;
            for (int s = 0; s < n; ++s) { s_w[j][s] = __expf(s_dot[j][s] - mx); sum += s_w[j][s]; }
            float inv_sum = 1.0f / fmaxf(sum, 1e-20f);
            for (int s = 0; s < n; ++s) s_w[j][s] *= inv_sum;
        }
    }
    __syncthreads();

    __nv_bfloat16* ows[3] = {out_q, out_k, out_v};
    const __nv_bfloat16* nws[3] = {norm_q, norm_k, norm_v};
    #pragma unroll
    for (int j = 0; j < 3; ++j) {
        float accj[9];
        #pragma unroll
        for (int i = 0; i < 9; ++i) {
            float a = 0.0f;
            #pragma unroll
            for (int s = 0; s < 5; ++s) {
                if (s < n) a = fmaf(s_w[j][s], bf16_to_f32(s_sn[s * 2304 + tid + i * 256]), a);
            }
            accj[i] = a;
        }
        const __nv_bfloat16* nw = nws[j];
        float inv_out = 1.0f;
        if (nw != nullptr) {
            float ss2 = 0.0f;
            #pragma unroll
            for (int i = 0; i < 9; ++i) ss2 = fmaf(accj[i], accj[i], ss2);
            inv_out = attnres_inv_rms(block_reduce_sum_256(ss2, s_red));
        }
        __nv_bfloat16* orow = ows[j] + (size_t)b * INK_D;
        #pragma unroll
        for (int i = 0; i < 9; ++i) {
            int d = tid + i * 256;
            float v = accj[i] * inv_out;
            if (nw != nullptr) v *= bf16_to_f32(nw[d]);
            orow[d] = f32_to_bf16(v);
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void inkling_cross_pass_msg_mix(
    const __nv_bfloat16* __restrict__ bank,
    const float* __restrict__ queries,
    __nv_bfloat16* __restrict__ out,
    int B
) {
    const int b = blockIdx.x;
    if (b >= B) return;
    const int tid = threadIdx.x;
    __shared__ __align__(16) __nv_bfloat16 s_sn[2 * 2304];
    __shared__ float s_red[8];
    __shared__ float s_inv[2];
    __shared__ float s_w[4][2];

    const __nv_bfloat16* brow = bank + (size_t)b * 2 * INK_D;

    float ss0 = 0.0f, ss1 = 0.0f;
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        int d = tid + i * 256;
        float v0 = bf16_to_f32(brow[d]);
        float v1 = bf16_to_f32(brow[INK_D + d]);
        ss0 = fmaf(v0, v0, ss0);
        ss1 = fmaf(v1, v1, ss1);
    }
    {
        float t0 = block_reduce_sum_256(ss0, s_red);
        if (tid == 0) s_inv[0] = attnres_inv_rms(t0);
    }
    {
        float t1 = block_reduce_sum_256(ss1, s_red);
        if (tid == 0) s_inv[1] = attnres_inv_rms(t1);
    }
    __syncthreads();
    float dotp[4][2];
    #pragma unroll
    for (int j = 0; j < 4; ++j) { dotp[j][0] = 0.0f; dotp[j][1] = 0.0f; }
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        int d = tid + i * 256;
        float v0 = bf16_to_f32(brow[d]) * s_inv[0];
        float v1 = bf16_to_f32(brow[INK_D + d]) * s_inv[1];
        s_sn[d] = f32_to_bf16(v0);
        s_sn[INK_D + d] = f32_to_bf16(v1);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float qq = __ldg(queries + j * INK_D + d);
            dotp[j][0] = fmaf(qq, v0, dotp[j][0]);
            dotp[j][1] = fmaf(qq, v1, dotp[j][1]);
        }
    }
    __shared__ float s_dot[4][2];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float t0 = block_reduce_sum_256(dotp[j][0], s_red);
        if (tid == 0) s_dot[j][0] = t0 * 0.020833333f;
        float t1 = block_reduce_sum_256(dotp[j][1], s_red);
        if (tid == 0) s_dot[j][1] = t1 * 0.020833333f;
    }
    __syncthreads();
    if (tid == 0) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float mx = fmaxf(s_dot[j][0], s_dot[j][1]);
            float e0 = __expf(s_dot[j][0] - mx);
            float e1 = __expf(s_dot[j][1] - mx);
            float inv = 1.0f / fmaxf(e0 + e1, 1e-20f);
            s_w[j][0] = e0 * inv;
            s_w[j][1] = e1 * inv;
        }
    }
    __syncthreads();
    __nv_bfloat16* orow = out + (size_t)b * 4 * INK_D;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        #pragma unroll
        for (int i = 0; i < 9; ++i) {
            int d = tid + i * 256;
            float v = fmaf(s_w[j][0], bf16_to_f32(s_sn[d]),
                           s_w[j][1] * bf16_to_f32(s_sn[INK_D + d]));
            orow[j * INK_D + d] = f32_to_bf16(v);
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void inkling_controller_gate_fused(
    const __nv_bfloat16* __restrict__ d_in,
    const __nv_bfloat16* __restrict__ m_in,
    const __nv_bfloat16* __restrict__ down_w,
    const __nv_bfloat16* __restrict__ forget_w,
    const __nv_bfloat16* __restrict__ gain_w,
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ norm_w,
    int M
) {
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_red[8];
    __shared__ __align__(16) __nv_bfloat16 s_pair[4608];
    __shared__ float s_h[64];

    const __nv_bfloat16* drow = d_in + (size_t)row * INK_D;
    const __nv_bfloat16* mrow = m_in + (size_t)row * INK_D;

    float dv[9], mv[9];
    float ssd = 0.0f, ssm = 0.0f;
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        int dd = tid + i * 256;
        float a = bf16_to_f32(drow[dd]);
        float b = bf16_to_f32(mrow[dd]);
        dv[i] = a; mv[i] = b;
        ssd = fmaf(a, a, ssd);
        ssm = fmaf(b, b, ssm);
    }
    float invd = rsqrtf(block_reduce_sum_256(ssd, s_red) * (1.0f / 2304.0f) + 1e-6f);
    float invm = rsqrtf(block_reduce_sum_256(ssm, s_red) * (1.0f / 2304.0f) + 1e-6f);
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        int dd = tid + i * 256;
        s_pair[dd] = f32_to_bf16(dv[i] * invd);
        s_pair[INK_D + dd] = f32_to_bf16(mv[i] * invm);
    }
    __syncthreads();

    for (int oi = warp; oi < 64; oi += 8) {
        float acc = 0.0f;
        const __nv_bfloat16* wrow = down_w + (size_t)oi * 4608;
        for (int k = lane; k < 4608; k += 32) {
            acc = fmaf(bf16_to_f32(s_pair[k]), bf16_to_f32(__ldg(wrow + k)), acc);
        }
        float tot = warp_reduce_sum(acc);
        if (lane == 0) s_h[oi] = tot;
    }
    __syncthreads();

    float ov[9];
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        int dd = tid + i * 256;
        const __nv_bfloat16* fw = forget_w + (size_t)dd * 64;
        const __nv_bfloat16* gw = gain_w + (size_t)dd * 64;
        float fa = 0.0f, ga = 0.0f;
        #pragma unroll 8
        for (int j = 0; j < 64; ++j) {
            float hj = s_h[j];
            fa = fmaf(hj, bf16_to_f32(__ldg(fw + j)), fa);
            ga = fmaf(hj, bf16_to_f32(__ldg(gw + j)), ga);
        }
        ov[i] = fmaf(tanhf(ga), mv[i], (1.0f - tanhf(fa)) * dv[i]);
    }
    float inv_out = 1.0f;
    if (norm_w != nullptr) {
        float ss2 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 9; ++i) ss2 = fmaf(ov[i], ov[i], ss2);
        inv_out = rsqrtf(block_reduce_sum_256(ss2, s_red) * (1.0f / 2304.0f) + 1e-6f);
    }
    __nv_bfloat16* orow = out + (size_t)row * INK_D;
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        int dd = tid + i * 256;
        float v = ov[i] * inv_out;
        if (norm_w != nullptr) v *= bf16_to_f32(norm_w[dd]);
        orow[dd] = f32_to_bf16(v);
    }
}
