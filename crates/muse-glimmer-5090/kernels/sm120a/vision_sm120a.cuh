#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cublasLt.h>
#include <math.h>
#include <stdint.h>

static constexpr int kVisLayers = 50;
static constexpr int kVisDim = 1536;
static constexpr int kVisMlpDim = 8960;
static constexpr int kVisHeads = 16;
static constexpr int kVisHeadDim = 96;
static constexpr int kVisQkvDim = 4608;
static constexpr int kVisPatchDim = 1176;
static constexpr int kVisMergeDim = 6144;
static constexpr int kVisAdapterDim = 4096;
static constexpr int kVisPosTable = 1024;
static constexpr float kVisEps = 1e-5f;
static constexpr float kVisRopeTheta = 10000.0f;
static constexpr float kVisAttnScaleLog2e = (1.0f / 9.79795897f) * 1.4426950408889634f;

__device__ __forceinline__ float vis_gelu_exact(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.7071067811865475244f));
}

__device__ __forceinline__ uint8_t f32_to_ue8m0_ceil(float amax) {
    float q = amax / 448.0f;
    if (!(q > 0.0f)) return 127u;
    int exp_v = 0;
    float mant = frexpf(q, &exp_v);
    if (mant > 0.5f) exp_v += 1;
    int biased = (exp_v - 1) + 127;
    return (uint8_t)max(0, min(254, biased));
}

#ifndef MG5090_PDL_INLINE
#define MG5090_PDL_INLINE
__device__ __forceinline__ void vis_pdl_wait() {
    asm volatile("griddepcontrol.wait;" ::: "memory");
}
__device__ __forceinline__ void vis_pdl_launch() {
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
#endif

__global__ void mg5090_vis_add_pos_embed_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ pos_table,
    const int32_t* __restrict__ interp_idx,
    const float* __restrict__ interp_w,
    int n_tok) {
    vis_pdl_wait();
    int t = blockIdx.x;
    if (t >= n_tok) { vis_pdl_launch(); return; }
    int i0 = interp_idx[t * 4 + 0];
    int i1 = interp_idx[t * 4 + 1];
    int i2 = interp_idx[t * 4 + 2];
    int i3 = interp_idx[t * 4 + 3];
    float w0 = interp_w[t * 4 + 0];
    float w1 = interp_w[t * 4 + 1];
    float w2 = interp_w[t * 4 + 2];
    float w3 = interp_w[t * 4 + 3];
    __nv_bfloat16* row = x + (size_t)t * kVisDim;
    for (int d = threadIdx.x; d < kVisDim; d += blockDim.x) {
        float v = __bfloat162float(row[d]);
        v += w0 * __bfloat162float(pos_table[(size_t)i0 * kVisDim + d]);
        v += w1 * __bfloat162float(pos_table[(size_t)i1 * kVisDim + d]);
        v += w2 * __bfloat162float(pos_table[(size_t)i2 * kVisDim + d]);
        v += w3 * __bfloat162float(pos_table[(size_t)i3 * kVisDim + d]);
        row[d] = __float2bfloat16_rn(v);
    }
    vis_pdl_launch();
}

__global__ void mg5090_vis_gather_bf16_kernel(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    const int32_t* __restrict__ indices,
    int n_tok,
    int dim) {
    vis_pdl_wait();
    int t = blockIdx.x;
    if (t >= n_tok) { vis_pdl_launch(); return; }
    int si = indices[t];
    const __nv_bfloat16* srow = src + (size_t)si * dim;
    __nv_bfloat16* drow = dst + (size_t)t * dim;
    for (int d = threadIdx.x * 2; d < dim; d += blockDim.x * 2) {
        *reinterpret_cast<__nv_bfloat162*>(drow + d) = *reinterpret_cast<const __nv_bfloat162*>(srow + d);
    }
    vis_pdl_launch();
}

__global__ void mg5090_vis_layernorm_mxfp8_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ b,
    __nv_bfloat16* __restrict__ out_bf16,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_swz,
    int n_tok,
    int dim,
    float eps) {
    vis_pdl_wait();
    int t = blockIdx.x;
    if (t >= n_tok) { vis_pdl_launch(); return; }
    const __nv_bfloat16* row = x + (size_t)t * dim;
    __shared__ float ssum[8];
    __shared__ float ssq[8];
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    float sum = 0.0f, sq = 0.0f;
    for (int d = tid; d < dim; d += blockDim.x) {
        float v = __bfloat162float(row[d]);
        sum += v;
        sq += v * v;
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        sum += __shfl_xor_sync(0xffffffffu, sum, o);
        sq += __shfl_xor_sync(0xffffffffu, sq, o);
    }
    if (lane == 0) { ssum[wid] = sum; ssq[wid] = sq; }
    __syncthreads();
    if (tid == 0) {
        float ts = 0.0f, tq = 0.0f;
        for (int i = 0; i < 8; ++i) { ts += ssum[i]; tq += ssq[i]; }
        float mean = ts / (float)dim;
        float var = fmaxf(0.0f, tq / (float)dim - mean * mean);
        ssum[0] = mean;
        ssq[0] = rsqrtf(var + eps);
    }
    __syncthreads();
    float mean = ssum[0];
    float rstd = ssq[0];
    if (out_bf16) {
        __nv_bfloat16* dst = out_bf16 + (size_t)t * dim;
        for (int d = tid; d < dim; d += blockDim.x) {
            float v = (__bfloat162float(row[d]) - mean) * rstd;
            v = v * __bfloat162float(w[d]) + __bfloat162float(b[d]);
            dst[d] = __float2bfloat16_rn(v);
        }
    }
    if (out_fp8 && out_swz) {
        int k32 = dim >> 5;
        int kp4 = ((k32 + 3) / 4);
        uint8_t* frow = out_fp8 + (size_t)t * dim;
        for (int g = wid; g < k32; g += 8) {
            int d = g * 32 + lane;
            float v = (__bfloat162float(row[d]) - mean) * rstd;
            v = v * __bfloat162float(w[d]) + __bfloat162float(b[d]);
            float am = fabsf(v);
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
            uint8_t e8 = f32_to_ue8m0_ceil(am);
            float inv_s = ldexpf(1.0f, 127 - (int)e8);
            frow[d] = __nv_fp8_e4m3(v * inv_s).__x;
            if (lane == 0) {
                int nt = t >> 7;
                int tm = t & 127;
                int r = tm & 31;
                int q = tm >> 5;
                int kt = g >> 2;
                int c = g & 3;
                size_t di = ((((size_t)nt * kp4 + kt) * 32 + r) * 4 + q) * 4 + c;
                out_swz[di] = e8;
            }
        }
    }
    vis_pdl_launch();
}

__global__ void mg5090_vis_quant_mxfp8_swz_kernel(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_swz,
    int n_tok,
    int dim) {
    vis_pdl_wait();
    int t = blockIdx.x;
    int k32 = dim >> 5;
    int kp4 = (k32 + 3) / 4;
    if (t >= n_tok) { vis_pdl_launch(); return; }
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    const __nv_bfloat16* srow = src + (size_t)t * dim;
    uint8_t* frow = out_fp8 + (size_t)t * dim;
    for (int g = wid; g < k32; g += (blockDim.x >> 5)) {
        int d = g * 32 + lane;
        float v = __bfloat162float(srow[d]);
        float am = fabsf(v);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
        uint8_t e8 = f32_to_ue8m0_ceil(am);
        float inv_s = ldexpf(1.0f, 127 - (int)e8);
        frow[d] = __nv_fp8_e4m3(v * inv_s).__x;
        if (lane == 0) {
            int nt = t >> 7;
            int tm = t & 127;
            size_t di = ((((size_t)nt * kp4 + (g >> 2)) * 32 + (tm & 31)) * 4 + (tm >> 5)) * 4 + (g & 3);
            out_swz[di] = e8;
        }
    }
    vis_pdl_launch();
}

__global__ void mg5090_vis_bias_add_res_kernel(
    __nv_bfloat16* __restrict__ dst,
    const __nv_bfloat16* __restrict__ src,
    const __nv_bfloat16* __restrict__ bias,
    int n_tok,
    int dim) {
    vis_pdl_wait();
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)n_tok * dim;
    if (idx >= tot) { vis_pdl_launch(); return; }
    int d = (int)(idx % (size_t)dim);
    float v = __bfloat162float(dst[idx]) + __bfloat162float(src[idx]) + __bfloat162float(bias[d]);
    dst[idx] = __float2bfloat16_rn(v);
    vis_pdl_launch();
}

__global__ void mg5090_vis_bias_gelu_bf16_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ bias,
    int n_tok,
    int dim) {
    vis_pdl_wait();
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)n_tok * dim;
    if (idx >= tot) { vis_pdl_launch(); return; }
    float v = __bfloat162float(x[idx]) + (bias ? __bfloat162float(bias[idx % (size_t)dim]) : 0.0f);
    x[idx] = __float2bfloat16_rn(vis_gelu_exact(v));
    vis_pdl_launch();
}

__global__ void mg5090_vis_bias_gelu_mxfp8_kernel(
    const __nv_bfloat16* __restrict__ src,
    const __nv_bfloat16* __restrict__ bias,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_swz,
    int n_tok,
    int dim) {
    vis_pdl_wait();
    int t = blockIdx.x;
    if (t >= n_tok) { vis_pdl_launch(); return; }
    int k32 = dim >> 5;
    int kp4 = (k32 + 3) / 4;
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    const __nv_bfloat16* srow = src + (size_t)t * dim;
    uint8_t* frow = out_fp8 + (size_t)t * dim;
    for (int g = wid; g < k32; g += (blockDim.x >> 5)) {
        int d = g * 32 + lane;
        float v = vis_gelu_exact(__bfloat162float(srow[d]) + __bfloat162float(bias[d]));
        float am = fabsf(v);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
        uint8_t e8 = f32_to_ue8m0_ceil(am);
        float inv_s = ldexpf(1.0f, 127 - (int)e8);
        frow[d] = __nv_fp8_e4m3(v * inv_s).__x;
        if (lane == 0) {
            int nt = t >> 7;
            int tm = t & 127;
            size_t di = ((((size_t)nt * kp4 + (g >> 2)) * 32 + (tm & 31)) * 4 + (tm >> 5)) * 4 + (g & 3);
            out_swz[di] = e8;
        }
    }
    vis_pdl_launch();
}

__global__ void mg5090_vis_qkv_bias_rope_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ bias,
    const int32_t* __restrict__ pos_hw,
    __half* __restrict__ q_out,
    __half* __restrict__ k_out,
    __half* __restrict__ v_out,
    int n_tok) {
    vis_pdl_wait();
    int t = blockIdx.x;
    int h = blockIdx.y;
    if (t >= n_tok || h >= kVisHeads) { vis_pdl_launch(); return; }
    int d = threadIdx.x;
    if (d >= kVisHeadDim) { vis_pdl_launch(); return; }
    const __nv_bfloat16* row = qkv + (size_t)t * kVisQkvDim;
    int q_idx = h * kVisHeadDim + d;
    int k_idx = kVisDim + q_idx;
    int v_idx = 2 * kVisDim + q_idx;
    float qv = __bfloat162float(row[q_idx]) + __bfloat162float(bias[q_idx]);
    float kv = __bfloat162float(row[k_idx]) + __bfloat162float(bias[k_idx]);
    float vv = __bfloat162float(row[v_idx]) + __bfloat162float(bias[v_idx]);
    int half_d = d % 48;
    int axis = (half_d >= 24) ? 1 : 0;
    int fi = half_d % 24;
    float inv_f = powf(kVisRopeTheta, -(float)(2 * fi) / 48.0f);
    float pos = (float)pos_hw[t * 2 + axis];
    float ang = pos * inv_f;
    float cs = cosf(ang), sn = sinf(ang);
    int pair_d = (d < 48) ? (d + 48) : (d - 48);
    int pq_idx = h * kVisHeadDim + pair_d;
    int pk_idx = kVisDim + pq_idx;
    float qp = __bfloat162float(row[pq_idx]) + __bfloat162float(bias[pq_idx]);
    float kp = __bfloat162float(row[pk_idx]) + __bfloat162float(bias[pk_idx]);
    float sgn = (d < 48) ? -1.0f : 1.0f;
    float qr = qv * cs + sgn * qp * sn;
    float kr = kv * cs + sgn * kp * sn;
    size_t dst_off = ((size_t)t * kVisHeads + h) * kVisHeadDim + d;
    q_out[dst_off] = __float2half_rn(qr);
    k_out[dst_off] = __float2half_rn(kr);
    v_out[dst_off] = __float2half_rn(vv);
    vis_pdl_launch();
}

__global__ __launch_bounds__(128, 3) void mg5090_vis_flash_attn_kernel(
    const __half* __restrict__ q,
    const __half* __restrict__ k,
    const __half* __restrict__ v,
    const int32_t* __restrict__ cu_seqlens,
    int n_segs,
    __nv_bfloat16* __restrict__ out) {
    vis_pdl_wait();
    int seg = blockIdx.z;
    int h = blockIdx.y;
    if (seg >= n_segs || h >= kVisHeads) { vis_pdl_launch(); return; }
    int s0 = cu_seqlens[seg];
    int s1 = cu_seqlens[seg + 1];
    int len = s1 - s0;
    int t_local = blockIdx.x * 4 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    int d0 = lane * 3;
    if (t_local >= len) { vis_pdl_launch(); return; }
    int tq = s0 + t_local;
    const __half* qp = q + ((size_t)tq * kVisHeads + h) * kVisHeadDim + d0;
    float q0 = __half2float(qp[0]), q1 = __half2float(qp[1]), q2 = __half2float(qp[2]);
    float m_acc = -1e30f, l_acc = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f;
    for (int p = s0; p < s1; ++p) {
        size_t off = ((size_t)p * kVisHeads + h) * kVisHeadDim + d0;
        float dot = fmaf(q0, __half2float(k[off + 0]), fmaf(q1, __half2float(k[off + 1]), q2 * __half2float(k[off + 2])));
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
        float sc = dot * kVisAttnScaleLog2e;
        float mn = fmaxf(m_acc, sc);
        float a = exp2f(m_acc - mn);
        float b = exp2f(sc - mn);
        l_acc = l_acc * a + b;
        o0 = fmaf(o0, a, b * __half2float(v[off + 0]));
        o1 = fmaf(o1, a, b * __half2float(v[off + 1]));
        o2 = fmaf(o2, a, b * __half2float(v[off + 2]));
        m_acc = mn;
    }
    float inv_l = (l_acc > 0.0f) ? (1.0f / l_acc) : 0.0f;
    __nv_bfloat16* op = out + (size_t)tq * kVisDim + h * kVisHeadDim + d0;
    op[0] = __float2bfloat16_rn(o0 * inv_l);
    op[1] = __float2bfloat16_rn(o1 * inv_l);
    op[2] = __float2bfloat16_rn(o2 * inv_l);
    vis_pdl_launch();
}

__global__ void mg5090_vis_pixel_shuffle_kernel(
    const __nv_bfloat16* __restrict__ src,
    const int32_t* __restrict__ shuf_idx,
    __nv_bfloat16* __restrict__ dst,
    int n_merged) {
    vis_pdl_wait();
    int m = blockIdx.x;
    if (m >= n_merged) { vis_pdl_launch(); return; }
    int i0 = shuf_idx[m * 4 + 0];
    int i1 = shuf_idx[m * 4 + 1];
    int i2 = shuf_idx[m * 4 + 2];
    int i3 = shuf_idx[m * 4 + 3];
    __nv_bfloat16* drow = dst + (size_t)m * kVisMergeDim;
    for (int c = threadIdx.x; c < kVisDim; c += blockDim.x) {
        drow[c * 4 + 0] = src[(size_t)i0 * kVisDim + c];
        drow[c * 4 + 1] = src[(size_t)i1 * kVisDim + c];
        drow[c * 4 + 2] = src[(size_t)i2 * kVisDim + c];
        drow[c * 4 + 3] = src[(size_t)i3 * kVisDim + c];
    }
    vis_pdl_launch();
}

__global__ void mg5090_vis_rmsnorm_noscale_kernel(
    __nv_bfloat16* __restrict__ x,
    int n_tok,
    int dim,
    float eps) {
    vis_pdl_wait();
    int t = blockIdx.x;
    if (t >= n_tok) { vis_pdl_launch(); return; }
    __nv_bfloat16* row = x + (size_t)t * dim;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    float sq = 0.0f;
    for (int d = tid; d < dim; d += blockDim.x) {
        float v = __bfloat162float(row[d]);
        sq += v * v;
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
    __shared__ float ws[8];
    if (lane == 0) ws[wid] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += ws[i];
        ws[0] = rsqrtf(tot / (float)dim + eps);
    }
    __syncthreads();
    float rstd = ws[0];
    for (int d = tid; d < dim; d += blockDim.x) {
        row[d] = __float2bfloat16_rn(__bfloat162float(row[d]) * rstd);
    }
    vis_pdl_launch();
}

__global__ void mg5090_vis_splice_embeds_kernel(
    __nv_bfloat16* __restrict__ dst_x,
    const int32_t* __restrict__ tok_ids,
    const __nv_bfloat16* __restrict__ vis_embeds,
    const int32_t* __restrict__ mm_pos_map,
    int n_tok,
    int dim,
    int img_tok_id,
    int vid_tok_id) {
    vis_pdl_wait();
    int t = blockIdx.x;
    if (t >= n_tok) { vis_pdl_launch(); return; }
    int tid = tok_ids[t];
    if (tid != img_tok_id && tid != vid_tok_id) { vis_pdl_launch(); return; }
    int vi = mm_pos_map[t];
    if (vi < 0) { vis_pdl_launch(); return; }
    const __nv_bfloat16* srow = vis_embeds + (size_t)vi * dim;
    __nv_bfloat16* drow = dst_x + (size_t)t * dim;
    for (int d = threadIdx.x * 2; d < dim; d += blockDim.x * 2) {
        *reinterpret_cast<__nv_bfloat162*>(drow + d) = *reinterpret_cast<const __nv_bfloat162*>(srow + d);
    }
    vis_pdl_launch();
}
