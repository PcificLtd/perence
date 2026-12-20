#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <math.h>
#include <stdint.h>

static constexpr int INK_D       = 2304;
static constexpr int INK_HEADS   = 24;
static constexpr int INK_HD      = 128;
static constexpr int INK_REL     = 16;
static constexpr int INK_SWA     = 1024;
static constexpr int INK_INTER   = 1152;
static constexpr int INK_EXPERTS = 128;
static constexpr int INK_TOPK    = 8;
static constexpr int INK_VOCAB   = 200058;
static constexpr int INK_PAGE    = 16;
static constexpr int INK_KVDIM   = 1024;
static constexpr float INK_QCLIP_T = 22.627416997969522f;

__device__ __forceinline__ uint4 ld_cs_u4(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ float bf16_to_f32(__nv_bfloat16 v) {
    return __bfloat162float(v);
}
__device__ __forceinline__ __nv_bfloat16 f32_to_bf16(float v) {
    return __float2bfloat16(v);
}
__device__ __forceinline__ float2 bf162_to_f2(__nv_bfloat162 v) {
    return __bfloat1622float2(v);
}
__device__ __forceinline__ __nv_bfloat162 f2_to_bf162(float a, float b) {
    return __floats2bfloat162_rn(a, b);
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}
__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));
    return v;
}
__device__ __forceinline__ float warp_reduce_sum_all(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}
__device__ __forceinline__ float warp_reduce_max_all(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}
__device__ __forceinline__ float block_reduce_sum_256(float v, float* s_red) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nwarp = (int)blockDim.x >> 5;
    v = warp_reduce_sum_all(v);
    if (lane == 0) s_red[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < nwarp) ? s_red[lane] : 0.0f;
        t = warp_reduce_sum_all(t);
        if (lane == 0) s_red[0] = t;
    }
    __syncthreads();
    return s_red[0];
}
__device__ __forceinline__ float block_reduce_max_256(float v, float* s_red) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nwarp = (int)blockDim.x >> 5;
    v = warp_reduce_max_all(v);
    if (lane == 0) s_red[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < nwarp) ? s_red[lane] : -3.402823466e+38f;
        t = warp_reduce_max_all(t);
        if (lane == 0) s_red[0] = t;
    }
    __syncthreads();
    return s_red[0];
}

__device__ __forceinline__ float sigmoid_f(float x) {
    return 1.0f / (1.0f + __expf(-x));
}
__device__ __forceinline__ float silu_f(float x) {
    return x * sigmoid_f(x);
}
__device__ __forceinline__ float softcap(float x, float c) {
    return c * tanhf(x / c);
}

__device__ __forceinline__ float e2m1_to_f32(uint32_t nib) {
    uint32_t sign = (nib & 8u) << 28;
    uint32_t mag = nib & 7u;
    uint32_t f_bits = (mag >= 2u)
        ? (((126u + (mag >> 1)) << 23) | ((mag & 1u) << 22))
        : (mag * 0x3F000000u);
    return __uint_as_float(sign | f_bits);
}
__device__ __forceinline__ float2 e2m1x2_to_f2(uint8_t byte) {
    return make_float2(e2m1_to_f32(byte & 0xFu), e2m1_to_f32(byte >> 4));
}
__device__ __forceinline__ float nvfp4_dequant(uint32_t nib, float blk_scale, float scale_2) {
    return e2m1_to_f32(nib) * blk_scale * scale_2;
}

__device__ __forceinline__ float2 fp8x2_to_f2(uint16_t pair) {
    __half2 h = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)pair, __NV_E4M3));
    return __half22float2(h);
}
__device__ __forceinline__ float e4m3_to_f32(uint8_t b) {
    uint32_t sign = (uint32_t)(b & 0x80u) << 24;
    uint32_t exp = (uint32_t)((b >> 3) & 0xFu);
    uint32_t man = (uint32_t)(b & 0x7u);
    if (exp == 15u && man == 7u) return __uint_as_float(sign | 0x7fc00000u);
    if (exp == 0u) {
        float v = (float)man * 0.001953125f;
        return (b & 0x80u) ? -v : v;
    }
    uint32_t bits = sign | ((exp - 7u + 127u) << 23) | (man << 20);
    return __uint_as_float(bits);
}
__device__ __forceinline__ uint8_t f32_to_e4m3(float v) {
    float clamped = fminf(fmaxf(v, -448.0f), 448.0f);
    return (uint8_t)__nv_cvt_float_to_fp8(clamped, __NV_SATFINITE, __NV_E4M3);
}
__device__ __forceinline__ float ue8m0_to_f32(uint8_t e) {
    if (e == 255u) return exp2f(127.0f);
    return ldexpf(1.0f, (int)e - 127);
}
__device__ __forceinline__ float mxfp8_dequant(uint8_t val, uint8_t scale_e) {
    return e4m3_to_f32(val) * ue8m0_to_f32(scale_e);
}

__device__ __forceinline__ float ink_tau(float pos) {
    return 1.0f + 0.1f * logf(fmaxf((pos + 1.0f) / 8192.0f, 1.0f));
}

__device__ __forceinline__ void online_softmax_step(float score, float& m, float& l,
                                                    float& o_scale, float& p) {
    float nm = (l > 0.0f) ? fmaxf(m, score) : score;
    o_scale = (l > 0.0f) ? __expf(m - nm) : 0.0f;
    p = __expf(score - nm);
    l = l * o_scale + p;
    m = nm;
}
