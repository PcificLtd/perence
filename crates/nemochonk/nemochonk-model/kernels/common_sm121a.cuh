#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <math.h>
#include <stdint.h>

static constexpr int NC_D             = 3072;
static constexpr int NC_STREAMS       = 3;
#ifndef NC_TP
#define NC_TP 1
#endif
static_assert(NC_TP == 1 || NC_TP == 2, "NC_TP must be 1 or 2");
static constexpr int NC_DENSE_INTER   = 12288 / NC_TP;
static constexpr int NC_VOCAB         = 262144;
static constexpr float NC_NORM_EPS    = 1e-5f;
static constexpr float NC_IDX_EPS     = 1e-6f;
static constexpr float NC_MAX_FORGET  = 0.1f;
static constexpr float NC_CLAMP_SCALE = 16.0f;

static constexpr int NC_GDP_NH        = 24 / NC_TP;
static constexpr int NC_GDP_HDK       = 128;
static constexpr int NC_GDP_HDV       = 64;
static constexpr int NC_GDP_HH        = 3;
static constexpr int NC_GDP_CONV_K    = 4;
static constexpr int NC_GDP_QDIM      = NC_GDP_NH * NC_GDP_HDK;
static constexpr int NC_GDP_KDIM      = NC_GDP_NH * NC_GDP_HH * NC_GDP_HDK;
static constexpr int NC_GDP_VDIM      = NC_GDP_NH * NC_GDP_HH * NC_GDP_HDV;
static constexpr int NC_GDP_CONV_DIM  = NC_GDP_QDIM + NC_GDP_KDIM + NC_GDP_VDIM;
static constexpr int NC_GDP_OUT_DIM   = NC_GDP_NH * NC_GDP_HDV;
static constexpr int NC_GDP_QKV_GATE  = NC_GDP_CONV_DIM + NC_GDP_OUT_DIM;

static constexpr int NC_DSA_NH        = 16 / NC_TP;
static constexpr int NC_DSA_HD        = 256;
static constexpr int NC_DSA_QDIM      = NC_DSA_NH * NC_DSA_HD;
static constexpr int NC_DSA_QKVDIM    = NC_DSA_QDIM + 2 * NC_DSA_HD;
static constexpr int NC_IDX_NH        = 4;
static constexpr int NC_IDX_HD        = 128;
static constexpr int NC_TOPK          = 2048;
static constexpr int NC_PAGE          = 64;
static constexpr int NC_KV_FP8_ROW    = 528;
static constexpr int NC_IDX_FP8_ROW   = 132;

static constexpr int NC_MOE_E         = 512;
static constexpr int NC_MOE_K         = 10;
static constexpr int NC_MOE_LAT       = 768;
static constexpr int NC_MOE_INTER     = 4096 / NC_TP;
static constexpr float NC_MOE_SCALE   = 3.16f;

__device__ __forceinline__ uint64_t createpolicy_l2_evict_first() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    uint64_t pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0;" : "=l"(pol));
    return pol;
#else
    return 0ull;
#endif
}

__device__ __forceinline__ uint64_t createpolicy_l2_evict_last() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    uint64_t pol;
    asm("createpolicy.fractional.L2::evict_last.b64 %0;" : "=l"(pol));
    return pol;
#else
    return 0ull;
#endif
}

__device__ __forceinline__ uint4 ld_hot_u4(const uint4* ptr) {
    uint4 v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    const uint64_t pol = createpolicy_l2_evict_last();
    asm volatile(
        "ld.global.nc.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr), "l"(pol));
#else
    v = __ldg(ptr);
#endif
    return v;
}

struct __align__(32) uint4x2_nc {
    uint4 lo;
    uint4 hi;
};

__device__ __forceinline__ uint4 ld_cs_u4(const uint4* ptr) {
    uint4 v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    const uint64_t pol = createpolicy_l2_evict_first();
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr), "l"(pol));
#else
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
#endif
    return v;
}

__device__ __forceinline__ uint4 ld_rw_ef_u4(const uint4* ptr, uint64_t pol) {
    uint4 v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    asm volatile(
        "ld.global.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr), "l"(pol));
#else
    (void)pol;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
#endif
    return v;
}

__device__ __forceinline__ void st_ef_u4(uint4* ptr, uint4 v, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    asm volatile(
        "st.global.L2::cache_hint.v4.u32 [%0], {%1, %2, %3, %4}, %5;"
        :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(pol));
#else
    (void)pol;
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
#endif
}

__device__ __forceinline__ uint4x2_nc ld_cs_u8_v8(const void* ptr) {
    uint4x2_nc v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && \
    (defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 9)))
    const uint64_t pol = createpolicy_l2_evict_first();
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.v8.b32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, [%8], %9;"
        : "=r"(v.lo.x), "=r"(v.lo.y), "=r"(v.lo.z), "=r"(v.lo.w),
          "=r"(v.hi.x), "=r"(v.hi.y), "=r"(v.hi.z), "=r"(v.hi.w)
        : "l"(ptr), "l"(pol));
#else
    const uint4* p4 = reinterpret_cast<const uint4*>(ptr);
    v.lo = ld_cs_u4(p4);
    v.hi = ld_cs_u4(p4 + 1);
#endif
    return v;
}

__device__ __forceinline__ uint4x2_nc ld_ca_u8_v8(const void* ptr) {
    uint4x2_nc v;
    const uint4* p4 = reinterpret_cast<const uint4*>(ptr);
    v.lo = __ldg(p4);
    v.hi = __ldg(p4 + 1);
    return v;
}

__device__ __forceinline__ uint2 ld_cs_u2(const uint2* ptr) {
    uint2 v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    const uint64_t pol = createpolicy_l2_evict_first();
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.v2.u32 {%0, %1}, [%2], %3;"
        : "=r"(v.x), "=r"(v.y)
        : "l"(ptr), "l"(pol));
#else
    asm volatile("ld.global.cs.v2.u32 {%0, %1}, [%2];"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(ptr));
#endif
    return v;
}

__device__ __forceinline__ float ld_cs_f32(const float* ptr) {
    float v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    const uint64_t pol = createpolicy_l2_evict_first();
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.f32 %0, [%1], %2;"
                 : "=f"(v) : "l"(ptr), "l"(pol));
#else
    asm volatile("ld.global.cs.f32 %0, [%1];" : "=f"(v) : "l"(ptr));
#endif
    return v;
}

__device__ __forceinline__ uint32_t h2_to_u32(__half2 h) {
    const __half2_raw hr = h;
    return (uint32_t)hr.x | ((uint32_t)hr.y << 16);
}

__device__ __forceinline__ uint32_t bf16x2_u32_to_fp16x2_scale_u32(uint32_t p, float sc) {
    const __nv_bfloat162_raw br = { (unsigned short)(p & 0xFFFFu), (unsigned short)(p >> 16) };
    const float2 f = __bfloat1622float2(__nv_bfloat162(br));
    const __half2_raw hr = __floats2half2_rn(f.x * sc, f.y * sc);
    return (uint32_t)hr.x | ((uint32_t)hr.y << 16);
}

__device__ __forceinline__ void mma_m16n8k32_e4m3_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    asm volatile(
        "mma.sync.aligned.kind::f8f6f4.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
#else
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
    d0 = c0; d1 = c1; d2 = c2; d3 = c3;
#endif
}

__device__ __forceinline__ void mma_m16n8k16_f16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
#else
    d0 = c0; d1 = c1; d2 = c2; d3 = c3;
#endif
}

__device__ __forceinline__ uint32_t ld_cs_u32(const uint32_t* ptr) {
    uint32_t v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    const uint64_t pol = createpolicy_l2_evict_first();
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;"
                 : "=r"(v) : "l"(ptr), "l"(pol));
#else
    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
#endif
    return v;
}

__device__ __forceinline__ uint16_t ld_cs_u16(const uint16_t* ptr) {
    uint16_t v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    const uint64_t pol = createpolicy_l2_evict_first();
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.u16 %0, [%1], %2;"
                 : "=h"(v) : "l"(ptr), "l"(pol));
#else
    asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(v) : "l"(ptr));
#endif
    return v;
}

__device__ __forceinline__ int smem_pad_u4(int u) {
    return u + (u >> 3);
}

__device__ __forceinline__ int smem_x_swiz_u4(int chunk, int sub) {
    return smem_pad_u4((chunk << 2) + sub);
}

__device__ __forceinline__ uint4 bf16x8_to_fp16x8(uint4 in_bf16) {
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&in_bf16);
    uint4 out_fp16;
    __half2* h2 = reinterpret_cast<__half2*>(&out_fp16);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 f = __bfloat1622float2(b2[j]);
        h2[j] = __floats2half2_rn(f.x, f.y);
    }
    return out_fp16;
}

__device__ __forceinline__ __half2 decode_fp4x2_to_h2(uint8_t byte) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    return __half2(__nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)byte, __NV_E2M1));
#else
    static constexpr float MAG[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    float lo = ((byte & 8u) ? -1.0f : 1.0f) * MAG[byte & 7u];
    float hi = ((byte & 128u) ? -1.0f : 1.0f) * MAG[(byte >> 4) & 7u];
    return __floats2half2_rn(lo, hi);
#endif
}

__device__ __forceinline__ __half2 decode_fp8x2_to_h2(uint16_t pair) {
    return __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)pair, __NV_E4M3));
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
    const float res = s_red[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ void block_reduce_sum2_256(
    float v1, float v2, float* s_red16, float& out1, float& out2
) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nwarp = (int)blockDim.x >> 5;
    v1 = warp_reduce_sum_all(v1);
    v2 = warp_reduce_sum_all(v2);
    if (lane == 0) {
        s_red16[warp] = v1;
        s_red16[8 + warp] = v2;
    }
    __syncthreads();
    if (warp == 0) {
        float t1 = (lane < nwarp) ? s_red16[lane] : 0.0f;
        float t2 = (lane < nwarp) ? s_red16[8 + lane] : 0.0f;
        t1 = warp_reduce_sum_all(t1);
        t2 = warp_reduce_sum_all(t2);
        if (lane == 0) {
            s_red16[0] = t1;
            s_red16[8] = t2;
        }
    }
    __syncthreads();
    out1 = s_red16[0];
    out2 = s_red16[8];
}

__device__ __forceinline__ float sigmoid_f(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float silu_f(float x) {
    return x * sigmoid_f(x);
}

__device__ __forceinline__ float clamped_relu2_f(float x) {
    if (!(x > 0.0f)) return 0.0f;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    float t;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(x * (1.0f / NC_CLAMP_SCALE)));
    float c = NC_CLAMP_SCALE * t;
#else
    float c = NC_CLAMP_SCALE * tanhf(x * (1.0f / NC_CLAMP_SCALE));
#endif
    float cb = __bfloat162float(__float2bfloat16(c));
    float r = fmaxf(0.0f, cb);
    return r * r;
}

__device__ __forceinline__ float e2m1_to_f32(uint32_t nib) {
    static constexpr float MAG[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    float m = MAG[nib & 7u];
    return (nib & 8u) ? -m : m;
}

__device__ __forceinline__ float2 e2m1x2_to_f2(uint8_t byte) {
    return make_float2(e2m1_to_f32(byte & 0xFu), e2m1_to_f32(byte >> 4));
}

__device__ __forceinline__ float2 fp8x2_to_f2(uint16_t packed) {
    __nv_fp8x2_storage_t st = packed;
    __half2 h2 = __nv_cvt_fp8x2_to_halfraw2(st, __NV_E4M3);
    return __half22float2(h2);
}

__device__ __forceinline__ float fp8_to_f32(uint8_t b) {
    __half h = __nv_cvt_fp8_to_halfraw(b, __NV_E4M3);
    return __half2float(h);
}

__device__ __forceinline__ uint8_t f32_to_fp8_e4m3(float x) {
    float c = fminf(fmaxf(x, -448.0f), 448.0f);
    return (uint8_t)__nv_cvt_float_to_fp8(c, __NV_SATFINITE, __NV_E4M3);
}

__device__ __forceinline__ uint8_t f32_to_e2m1_nibble(float v) {
    uint8_t sign = (v < 0.0f) ? 8u : 0u;
    float a = fabsf(v);
    uint8_t code = (a <= 0.25f) ? 0u :
                   (a <  0.75f) ? 1u :
                   (a <= 1.25f) ? 2u :
                   (a <  1.75f) ? 3u :
                   (a <= 2.50f) ? 4u :
                   (a <  3.50f) ? 5u :
                   (a <= 5.00f) ? 6u : 7u;
    return (code == 0u) ? 0u : (sign | code);
}

__device__ __forceinline__ float pow2_ceil_scale_from_amax(float amax, float floor_val) {
    float a = fmaxf(amax, floor_val);
    float s = a * (1.0f / 448.0f);
    uint32_t bits = __float_as_uint(s);
    bits = (bits + 0x007FFFFFu) & 0x7F800000u;
    return __uint_as_float(bits);
}
