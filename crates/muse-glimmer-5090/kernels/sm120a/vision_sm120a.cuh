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
    uint32_t bits = __float_as_uint(q);
    uint32_t exp_b = (bits >> 23) & 0xffu;
    if (exp_b == 0u) return 0u;
    uint32_t mant = bits & 0x7fffffu;
    int biased = (int)exp_b + (mant != 0u ? 1 : 0);
    return (uint8_t)max(0, min(254, biased));
}

__device__ __forceinline__ float vis_inv_ue8m0(uint8_t e8) {
    return (e8 < 254u) ? __uint_as_float((uint32_t)(254u - (uint32_t)e8) << 23) : __uint_as_float(0x00400000u);
}

__device__ __forceinline__ uint16_t vis_pack_fp8x2_e4m3_rn(float a, float b) {
    uint16_t res;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(res) : "f"(a), "f"(b));
    return res;
}

__device__ __forceinline__ uint32_t vis_pack_h2_f32(float a, float b) {
    __half2 h = __float22half2_rn(make_float2(a, b));
    return *reinterpret_cast<uint32_t*>(&h);
}

__device__ __forceinline__ void vis_mma_m16n8k16_f32_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

#ifndef MG5090_PDL_INLINE
#define MG5090_PDL_INLINE
__device__ __forceinline__ void vis_pdl_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && (__CUDA_ARCH__ != 1210)
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
__device__ __forceinline__ void vis_pdl_launch() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && (__CUDA_ARCH__ != 1210)
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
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
    __shared__ __align__(16) __nv_bfloat16 s_row[kVisDim];
    __shared__ float ssum[8];
    __shared__ float ssq[8];
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    const bool fast_1536 = (dim == kVisDim && blockDim.x == 256);
    float sum = 0.0f, sq = 0.0f;
    if (fast_1536) {
        const uint2* row2 = reinterpret_cast<const uint2*>(row);
        uint2* srow2 = reinterpret_cast<uint2*>(s_row);
        for (int i = tid; i < (kVisDim >> 2); i += 256) {
            uint2 v = __ldg(row2 + i);
            srow2[i] = v;
            float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
            float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
            sum += f0.x + f0.y + f1.x + f1.y;
            sq = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, fmaf(f1.x, f1.x, fmaf(f1.y, f1.y, sq))));
        }
    } else {
        for (int d = tid; d < dim; d += blockDim.x) {
            float v = __bfloat162float(row[d]);
            sum += v;
            sq += v * v;
        }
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
        if (fast_1536) {
            const uint2* srow2 = reinterpret_cast<const uint2*>(s_row);
            const uint2* w2 = reinterpret_cast<const uint2*>(w);
            const uint2* b2 = reinterpret_cast<const uint2*>(b);
            uint2* d2 = reinterpret_cast<uint2*>(out_bf16 + (size_t)t * kVisDim);
            for (int i = tid; i < (kVisDim >> 2); i += 256) {
                uint2 xv = srow2[i];
                uint2 wv = __ldg(w2 + i);
                uint2 bv = __ldg(b2 + i);
                float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
                float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
                float2 wg0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
                float2 wg1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
                float2 bg0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.x));
                float2 bg1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.y));
                __nv_bfloat162 r0 = __floats2bfloat162_rn(fmaf((x0.x - mean) * rstd, wg0.x, bg0.x), fmaf((x0.y - mean) * rstd, wg0.y, bg0.y));
                __nv_bfloat162 r1 = __floats2bfloat162_rn(fmaf((x1.x - mean) * rstd, wg1.x, bg1.x), fmaf((x1.y - mean) * rstd, wg1.y, bg1.y));
                d2[i] = make_uint2(*reinterpret_cast<uint32_t*>(&r0), *reinterpret_cast<uint32_t*>(&r1));
            }
        } else {
            __nv_bfloat16* dst = out_bf16 + (size_t)t * dim;
            for (int d = tid; d < dim; d += blockDim.x) {
                float v = (__bfloat162float(row[d]) - mean) * rstd;
                v = v * __bfloat162float(w[d]) + __bfloat162float(b[d]);
                dst[d] = __float2bfloat16_rn(v);
            }
        }
    }
    if (out_fp8 && out_swz) {
        int k32 = dim >> 5;
        int kp4 = (k32 + 3) / 4;
        uint8_t* frow = out_fp8 + (size_t)t * dim;
        if (fast_1536) {
            const int sub_g = lane >> 3;
            const int sub_l = lane & 7;
            const int nt = t >> 7;
            const int tm = t & 127;
            const size_t swz_row = (((size_t)nt * kp4) * 32 + (tm & 31)) * 16 + (tm >> 5) * 4;
            for (int g4 = wid; g4 < (kVisDim >> 7); g4 += 8) {
                int g = g4 * 4 + sub_g;
                int d = g * 32 + sub_l * 4;
                uint2 xv = *reinterpret_cast<const uint2*>(s_row + d);
                uint2 wv = __ldg(reinterpret_cast<const uint2*>(w + d));
                uint2 bv = __ldg(reinterpret_cast<const uint2*>(b + d));
                float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
                float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
                float2 wg0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
                float2 wg1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
                float2 bg0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.x));
                float2 bg1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.y));
                float f0 = fmaf((x0.x - mean) * rstd, wg0.x, bg0.x);
                float f1 = fmaf((x0.y - mean) * rstd, wg0.y, bg0.y);
                float f2 = fmaf((x1.x - mean) * rstd, wg1.x, bg1.x);
                float f3 = fmaf((x1.y - mean) * rstd, wg1.y, bg1.y);
                float am = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
                uint8_t e8 = f32_to_ue8m0_ceil(am);
                float inv_s = vis_inv_ue8m0(e8);
                uint32_t pk = static_cast<uint32_t>(vis_pack_fp8x2_e4m3_rn(f0 * inv_s, f1 * inv_s))
                            | (static_cast<uint32_t>(vis_pack_fp8x2_e4m3_rn(f2 * inv_s, f3 * inv_s)) << 16);
                *reinterpret_cast<uint32_t*>(frow + d) = pk;
                if (sub_l == 0) {
                    out_swz[swz_row + (size_t)g4 * 512 + sub_g] = e8;
                }
            }
        } else {
            for (int g = wid; g < k32; g += 8) {
                int d = g * 32 + lane;
                float v = (__bfloat162float(row[d]) - mean) * rstd;
                v = v * __bfloat162float(w[d]) + __bfloat162float(b[d]);
                float am = fabsf(v);
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
                uint8_t e8 = f32_to_ue8m0_ceil(am);
                float inv_s = vis_inv_ue8m0(e8);
                frow[d] = __nv_fp8_e4m3(v * inv_s).__x;
                if (lane == 0) {
                    int nt = t >> 7;
                    int tm = t & 127;
                    size_t di = ((((size_t)nt * kp4 + (g >> 2)) * 32 + (tm & 31)) * 4 + (tm >> 5)) * 4 + (g & 3);
                    out_swz[di] = e8;
                }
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
    if (t >= n_tok) { vis_pdl_launch(); return; }
    int k32 = dim >> 5;
    int kp4 = (k32 + 3) / 4;
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int n_warps = blockDim.x >> 5;
    const __nv_bfloat16* srow = src + (size_t)t * dim;
    uint8_t* frow = out_fp8 + (size_t)t * dim;
    if ((dim & 127) == 0) {
        const int sub_g = lane >> 3;
        const int sub_l = lane & 7;
        const int nt = t >> 7;
        const int tm = t & 127;
        const size_t swz_row = (((size_t)nt * kp4) * 32 + (tm & 31)) * 16 + (tm >> 5) * 4;
        for (int g4 = wid; g4 < (dim >> 7); g4 += n_warps) {
            int g = g4 * 4 + sub_g;
            int d = g * 32 + sub_l * 4;
            uint2 xv = __ldg(reinterpret_cast<const uint2*>(srow + d));
            float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
            float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
            float am = fmaxf(fmaxf(fabsf(x0.x), fabsf(x0.y)), fmaxf(fabsf(x1.x), fabsf(x1.y)));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
            uint8_t e8 = f32_to_ue8m0_ceil(am);
            float inv_s = vis_inv_ue8m0(e8);
            uint32_t pk = static_cast<uint32_t>(vis_pack_fp8x2_e4m3_rn(x0.x * inv_s, x0.y * inv_s))
                        | (static_cast<uint32_t>(vis_pack_fp8x2_e4m3_rn(x1.x * inv_s, x1.y * inv_s)) << 16);
            *reinterpret_cast<uint32_t*>(frow + d) = pk;
            if (sub_l == 0) {
                out_swz[swz_row + (size_t)g4 * 512 + sub_g] = e8;
            }
        }
    } else {
        for (int g = wid; g < k32; g += n_warps) {
            int d = g * 32 + lane;
            float v = __bfloat162float(srow[d]);
            float am = fabsf(v);
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
            uint8_t e8 = f32_to_ue8m0_ceil(am);
            float inv_s = vis_inv_ue8m0(e8);
            frow[d] = __nv_fp8_e4m3(v * inv_s).__x;
            if (lane == 0) {
                int nt = t >> 7;
                int tm = t & 127;
                size_t di = ((((size_t)nt * kp4 + (g >> 2)) * 32 + (tm & 31)) * 4 + (tm >> 5)) * 4 + (g & 3);
                out_swz[di] = e8;
            }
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
    int t = blockIdx.x;
    int d2 = (blockIdx.y * blockDim.x + threadIdx.x) << 1;
    if (t >= n_tok || d2 >= dim) { vis_pdl_launch(); return; }
    size_t off = (size_t)t * dim + d2;
    float2 dv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(dst + off));
    float2 sv = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(src + off)));
    float2 bv = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(bias + d2)));
    *reinterpret_cast<__nv_bfloat162*>(dst + off) = __floats2bfloat162_rn(dv.x + sv.x + bv.x, dv.y + sv.y + bv.y);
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
    int n_warps = blockDim.x >> 5;
    const __nv_bfloat16* srow = src + (size_t)t * dim;
    uint8_t* frow = out_fp8 + (size_t)t * dim;
    if ((dim & 127) == 0) {
        const int sub_g = lane >> 3;
        const int sub_l = lane & 7;
        const int nt = t >> 7;
        const int tm = t & 127;
        const size_t swz_row = (((size_t)nt * kp4) * 32 + (tm & 31)) * 16 + (tm >> 5) * 4;
        for (int g4 = wid; g4 < (dim >> 7); g4 += n_warps) {
            int g = g4 * 4 + sub_g;
            int d = g * 32 + sub_l * 4;
            uint2 xv = __ldg(reinterpret_cast<const uint2*>(srow + d));
            uint2 bv = __ldg(reinterpret_cast<const uint2*>(bias + d));
            float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
            float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
            float2 b0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.x));
            float2 b1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bv.y));
            float f0 = vis_gelu_exact(x0.x + b0.x);
            float f1 = vis_gelu_exact(x0.y + b0.y);
            float f2 = vis_gelu_exact(x1.x + b1.x);
            float f3 = vis_gelu_exact(x1.y + b1.y);
            float am = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
            uint8_t e8 = f32_to_ue8m0_ceil(am);
            float inv_s = vis_inv_ue8m0(e8);
            uint32_t pk = static_cast<uint32_t>(vis_pack_fp8x2_e4m3_rn(f0 * inv_s, f1 * inv_s))
                        | (static_cast<uint32_t>(vis_pack_fp8x2_e4m3_rn(f2 * inv_s, f3 * inv_s)) << 16);
            *reinterpret_cast<uint32_t*>(frow + d) = pk;
            if (sub_l == 0) {
                out_swz[swz_row + (size_t)g4 * 512 + sub_g] = e8;
            }
        }
    } else {
        for (int g = wid; g < k32; g += n_warps) {
            int d = g * 32 + lane;
            float v = vis_gelu_exact(__bfloat162float(srow[d]) + __bfloat162float(bias[d]));
            float am = fabsf(v);
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
            uint8_t e8 = f32_to_ue8m0_ceil(am);
            float inv_s = vis_inv_ue8m0(e8);
            frow[d] = __nv_fp8_e4m3(v * inv_s).__x;
            if (lane == 0) {
                int nt = t >> 7;
                int tm = t & 127;
                size_t di = ((((size_t)nt * kp4 + (g >> 2)) * 32 + (tm & 31)) * 4 + (tm >> 5)) * 4 + (g & 3);
                out_swz[di] = e8;
            }
        }
    }
    vis_pdl_launch();
}

static __device__ __constant__ float kVisRopeInvFreq[24] = {
    1.0f,
    0.681292069f,
    0.464158883f,
    0.316227766f,
    0.215443469f,
    0.146779927f,
    0.1f,
    0.0681292069f,
    0.0464158883f,
    0.0316227766f,
    0.0215443469f,
    0.0146779927f,
    0.01f,
    0.00681292069f,
    0.00464158883f,
    0.00316227766f,
    0.00215443469f,
    0.00146779927f,
    0.001f,
    0.000681292069f,
    0.000464158883f,
    0.000316227766f,
    0.000215443469f,
    0.000146779927f
};

__device__ __forceinline__ void vis_cp_async_16b(void* smem_dst, const void* gmem_src) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && (__CUDA_ARCH__ != 1210)
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n" :: "r"(addr), "l"(gmem_src) : "memory");
#else
    *reinterpret_cast<uint4*>(smem_dst) = *reinterpret_cast<const uint4*>(gmem_src);
#endif
}

__device__ __forceinline__ void vis_cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && (__CUDA_ARCH__ != 1210)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void vis_cp_async_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && (__CUDA_ARCH__ != 1210)
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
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
    __shared__ float s_q[kVisHeadDim];
    __shared__ float s_k[kVisHeadDim];
    float qv = 0.0f, kv = 0.0f, vv = 0.0f;
    if (d < kVisHeadDim) {
        const __nv_bfloat16* row = qkv + (size_t)t * kVisQkvDim;
        int q_idx = h * kVisHeadDim + d;
        int k_idx = kVisDim + q_idx;
        int v_idx = 2 * kVisDim + q_idx;
        qv = __bfloat162float(row[q_idx]) + __bfloat162float(bias[q_idx]);
        kv = __bfloat162float(row[k_idx]) + __bfloat162float(bias[k_idx]);
        vv = __bfloat162float(row[v_idx]) + __bfloat162float(bias[v_idx]);
        s_q[d] = qv;
        s_k[d] = kv;
    }
    __syncthreads();
    if (d < kVisHeadDim) {
        int half_d = (d < 48) ? d : (d - 48);
        int axis = (half_d >= 24) ? 1 : 0;
        int fi = axis ? (half_d - 24) : half_d;
        float inv_f = kVisRopeInvFreq[fi];
        float pos = (float)pos_hw[t * 2 + axis];
        float sn, cs;
        __sincosf(pos * inv_f, &sn, &cs);
        int pair_d = (d < 48) ? (d + 48) : (d - 48);
        float qp = s_q[pair_d];
        float kp = s_k[pair_d];
        float sgn = (d < 48) ? -1.0f : 1.0f;
        float qr = qv * cs + sgn * qp * sn;
        float kr = kv * cs + sgn * kp * sn;
        size_t dst_off = ((size_t)t * kVisHeads + h) * kVisHeadDim + d;
        q_out[dst_off] = __float2half_rn(qr);
        k_out[dst_off] = __float2half_rn(kr);
        v_out[dst_off] = __float2half_rn(vv);
    }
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
    constexpr int NWARPS = 4;
    constexpr int TILE_Q = NWARPS * 16;
    constexpr int BLOCK_THR = NWARPS * 32;
    constexpr int TILE_KV = 32;
    constexpr int STR = 104;
    constexpr int U4_PER_TOK = kVisHeadDim / 8;
    const int seg = blockIdx.z;
    const int h = blockIdx.y;
    if (seg >= n_segs || h >= kVisHeads) { vis_pdl_launch(); return; }
    const int s0 = cu_seqlens[seg];
    const int s1 = cu_seqlens[seg + 1];
    const int len = s1 - s0;
    if (blockIdx.x * TILE_Q >= len) { vis_pdl_launch(); return; }

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;
    const int tid = lane & 3;
    const int t_base = blockIdx.x * TILE_Q + wid * 16;
    const int t0 = t_base + gid;
    const int t1 = t0 + 8;
    const bool valid_r0 = (t0 < len);
    const bool valid_r1 = (t1 < len);
    const bool active_w = (t_base < len);

    uint32_t q_frag[6][4];
    #pragma unroll
    for (int ks = 0; ks < 6; ++ks) {
        q_frag[ks][0] = 0u; q_frag[ks][1] = 0u; q_frag[ks][2] = 0u; q_frag[ks][3] = 0u;
    }
    if (active_w) {
        const __half* qp0 = valid_r0 ? (q + ((size_t)(s0 + t0) * kVisHeads + h) * kVisHeadDim) : nullptr;
        const __half* qp1 = valid_r1 ? (q + ((size_t)(s0 + t1) * kVisHeads + h) * kVisHeadDim) : nullptr;
        #pragma unroll
        for (int ks = 0; ks < 6; ++ks) {
            int c0 = ks * 16 + tid * 2;
            int c1 = c0 + 8;
            if (qp0) {
                q_frag[ks][0] = *reinterpret_cast<const uint32_t*>(qp0 + c0);
                q_frag[ks][2] = *reinterpret_cast<const uint32_t*>(qp0 + c1);
            }
            if (qp1) {
                q_frag[ks][1] = *reinterpret_cast<const uint32_t*>(qp1 + c0);
                q_frag[ks][3] = *reinterpret_cast<const uint32_t*>(qp1 + c1);
            }
        }
    }

    float o_acc[12][4];
    #pragma unroll
    for (int dt = 0; dt < 12; ++dt) { o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f; o_acc[dt][2] = 0.0f; o_acc[dt][3] = 0.0f; }
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.0f, l1 = 0.0f;

    __shared__ __align__(16) __half s_k[2][TILE_KV][STR];
    __shared__ __align__(16) __half s_v[2][TILE_KV][STR];

    auto issue_kv = [&](int pb_t, int cnt_t, int buf) {
        #pragma unroll
        for (int idx = threadIdx.x; idx < TILE_KV * U4_PER_TOK; idx += BLOCK_THR) {
            int j = idx / U4_PER_TOK;
            int g = idx % U4_PER_TOK;
            if (j < cnt_t) {
                int p = pb_t + j;
                size_t off = ((size_t)p * kVisHeads + h) * kVisHeadDim + g * 8;
                vis_cp_async_16b(&s_k[buf][j][g * 8], k + off);
                vis_cp_async_16b(&s_v[buf][j][g * 8], v + off);
            }
        }
    };

    const int n_tiles = (len + TILE_KV - 1) / TILE_KV;
    if (n_tiles > 0) {
        issue_kv(s0, min(TILE_KV, len), 0);
        vis_cp_async_commit();
    }

    for (int it = 0; it < n_tiles; ++it) {
        const int cur = it & 1;
        const int pb = s0 + it * TILE_KV;
        const int tile_cnt = min(TILE_KV, s1 - pb);
        if (it + 1 < n_tiles) {
            const int pb_n = pb + TILE_KV;
            issue_kv(pb_n, min(TILE_KV, s1 - pb_n), cur ^ 1);
            vis_cp_async_commit();
            vis_cp_async_wait<1>();
        } else {
            vis_cp_async_wait<0>();
        }
        __syncthreads();
        if (active_w) {
            const bool full_tile = (tile_cnt == TILE_KV);
            float sc[4][4];
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) { sc[nt][0] = 0.0f; sc[nt][1] = 0.0f; sc[nt][2] = 0.0f; sc[nt][3] = 0.0f; }
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                int n_col = full_tile ? (nt * 8 + gid) : min(nt * 8 + gid, tile_cnt - 1);
                #pragma unroll
                for (int ks = 0; ks < 6; ++ks) {
                    int c0 = ks * 16 + tid * 2;
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_k[cur][n_col][c0]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_k[cur][n_col][c0 + 8]);
                    vis_mma_m16n8k16_f32_f16(
                        sc[nt][0], sc[nt][1], sc[nt][2], sc[nt][3],
                        q_frag[ks][0], q_frag[ks][1], q_frag[ks][2], q_frag[ks][3],
                        b0, b1,
                        sc[nt][0], sc[nt][1], sc[nt][2], sc[nt][3]);
                }
            }
            float rm0 = -1e30f, rm1 = -1e30f;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                if (full_tile) {
                    sc[nt][0] *= kVisAttnScaleLog2e;
                    sc[nt][1] *= kVisAttnScaleLog2e;
                    sc[nt][2] *= kVisAttnScaleLog2e;
                    sc[nt][3] *= kVisAttnScaleLog2e;
                } else {
                    int col0 = nt * 8 + tid * 2;
                    bool ok0 = (col0 < tile_cnt);
                    bool ok1 = (col0 + 1 < tile_cnt);
                    sc[nt][0] = ok0 ? (sc[nt][0] * kVisAttnScaleLog2e) : -1e30f;
                    sc[nt][1] = ok1 ? (sc[nt][1] * kVisAttnScaleLog2e) : -1e30f;
                    sc[nt][2] = ok0 ? (sc[nt][2] * kVisAttnScaleLog2e) : -1e30f;
                    sc[nt][3] = ok1 ? (sc[nt][3] * kVisAttnScaleLog2e) : -1e30f;
                }
                rm0 = fmaxf(rm0, fmaxf(sc[nt][0], sc[nt][1]));
                rm1 = fmaxf(rm1, fmaxf(sc[nt][2], sc[nt][3]));
            }
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));
            const bool chg_m0 = (rm0 > m0);
            const bool chg_m1 = (rm1 > m1);
            const float mn0 = chg_m0 ? rm0 : m0;
            const float mn1 = chg_m1 ? rm1 : m1;
            const float a0 = chg_m0 ? exp2f(m0 - mn0) : 1.0f;
            const float a1 = chg_m1 ? exp2f(m1 - mn1) : 1.0f;
            float rl0 = 0.0f, rl1 = 0.0f;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                sc[nt][0] = full_tile ? exp2f(sc[nt][0] - mn0) : ((sc[nt][0] > -1e29f) ? exp2f(sc[nt][0] - mn0) : 0.0f);
                sc[nt][1] = full_tile ? exp2f(sc[nt][1] - mn0) : ((sc[nt][1] > -1e29f) ? exp2f(sc[nt][1] - mn0) : 0.0f);
                sc[nt][2] = full_tile ? exp2f(sc[nt][2] - mn1) : ((sc[nt][2] > -1e29f) ? exp2f(sc[nt][2] - mn1) : 0.0f);
                sc[nt][3] = full_tile ? exp2f(sc[nt][3] - mn1) : ((sc[nt][3] > -1e29f) ? exp2f(sc[nt][3] - mn1) : 0.0f);
                rl0 += sc[nt][0] + sc[nt][1];
                rl1 += sc[nt][2] + sc[nt][3];
            }
            rl0 += __shfl_xor_sync(0xffffffffu, rl0, 1); rl0 += __shfl_xor_sync(0xffffffffu, rl0, 2);
            rl1 += __shfl_xor_sync(0xffffffffu, rl1, 1); rl1 += __shfl_xor_sync(0xffffffffu, rl1, 2);
            l0 = chg_m0 ? (l0 * a0 + rl0) : (l0 + rl0);
            l1 = chg_m1 ? (l1 * a1 + rl1) : (l1 + rl1);
            m0 = mn0; m1 = mn1;
            if (__any_sync(0xffffffffu, chg_m0 || chg_m1)) {
                #pragma unroll
                for (int dt = 0; dt < 12; ++dt) {
                    o_acc[dt][0] *= a0; o_acc[dt][1] *= a0;
                    o_acc[dt][2] *= a1; o_acc[dt][3] *= a1;
                }
            }
            const __half hz = __float2half(0.0f);
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                uint32_t pf0 = vis_pack_h2_f32(sc[ks * 2][0], sc[ks * 2][1]);
                uint32_t pf1 = vis_pack_h2_f32(sc[ks * 2][2], sc[ks * 2][3]);
                uint32_t pf2 = vis_pack_h2_f32(sc[ks * 2 + 1][0], sc[ks * 2 + 1][1]);
                uint32_t pf3 = vis_pack_h2_f32(sc[ks * 2 + 1][2], sc[ks * 2 + 1][3]);
                int r0 = ks * 16 + tid * 2;
                int r1 = r0 + 8;
                bool r0_ok = full_tile || (r0 < tile_cnt);
                bool r0p_ok = full_tile || (r0 + 1 < tile_cnt);
                bool r1_ok = full_tile || (r1 < tile_cnt);
                bool r1p_ok = full_tile || (r1 + 1 < tile_cnt);
                #pragma unroll
                for (int dt = 0; dt < 12; ++dt) {
                    int d_col = dt * 8 + gid;
                    __half2 hv0 = __halves2half2(r0_ok ? s_v[cur][r0][d_col] : hz, r0p_ok ? s_v[cur][r0 + 1][d_col] : hz);
                    __half2 hv1 = __halves2half2(r1_ok ? s_v[cur][r1][d_col] : hz, r1p_ok ? s_v[cur][r1 + 1][d_col] : hz);
                    vis_mma_m16n8k16_f32_f16(
                        o_acc[dt][0], o_acc[dt][1], o_acc[dt][2], o_acc[dt][3],
                        pf0, pf1, pf2, pf3,
                        *reinterpret_cast<uint32_t*>(&hv0), *reinterpret_cast<uint32_t*>(&hv1),
                        o_acc[dt][0], o_acc[dt][1], o_acc[dt][2], o_acc[dt][3]);
                }
            }
        }
        __syncthreads();
    }
    if (valid_r0) {
        const float il0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        __nv_bfloat16* op0 = out + (size_t)(s0 + t0) * kVisDim + h * kVisHeadDim;
        #pragma unroll
        for (int dt = 0; dt < 12; ++dt) {
            *reinterpret_cast<__nv_bfloat162*>(op0 + dt * 8 + tid * 2) = __floats2bfloat162_rn(o_acc[dt][0] * il0, o_acc[dt][1] * il0);
        }
    }
    if (valid_r1) {
        const float il1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        __nv_bfloat16* op1 = out + (size_t)(s0 + t1) * kVisDim + h * kVisHeadDim;
        #pragma unroll
        for (int dt = 0; dt < 12; ++dt) {
            *reinterpret_cast<__nv_bfloat162*>(op1 + dt * 8 + tid * 2) = __floats2bfloat162_rn(o_acc[dt][2] * il1, o_acc[dt][3] * il1);
        }
    }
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
