#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <stdint.h>

__device__ __forceinline__ uint4 ld_cs_u4(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float silu_f(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float sigmoid_f(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float decode_e2m1_reg(uint32_t nib) {
    uint32_t sign = (nib & 8u) << 28;
    uint32_t mag = nib & 7u;
    uint32_t f_bits = (mag >= 2u)
        ? (((126u + (mag >> 1)) << 23) | ((mag & 1u) << 22))
        : (mag * 0x3F000000u);
    return __uint_as_float(sign | f_bits);
}

__device__ __forceinline__ float2 fp8x2_to_f2(uint16_t pair) {
    __half2 h = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)pair, __NV_E4M3));
    return __half22float2(h);
}

template <int MAX_B>
__device__ __forceinline__ void gemv_bf16_impl(
    const __nv_bfloat16* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int N, int K, int B
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp_id;
    if (row >= N) return;

    const int k_vec = K >> 3;
    const uint4* w_row = reinterpret_cast<const uint4*>(W + (size_t)row * K);

    float acc[MAX_B];
    #pragma unroll
    for (int b = 0; b < MAX_B; ++b) acc[b] = 0.0f;

    for (int i = lane; i < k_vec; i += 32) {
        uint4 raw = ld_cs_u4(w_row + i);
        const __nv_bfloat162* bf2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        float2 w0 = __bfloat1622float2(bf2[0]);
        float2 w1 = __bfloat1622float2(bf2[1]);
        float2 w2 = __bfloat1622float2(bf2[2]);
        float2 w3 = __bfloat1622float2(bf2[3]);
        const int k_base = i << 3;

        #pragma unroll
        for (int b = 0; b < MAX_B; ++b) {
            if (b < B) {
                const float* xb = X + (size_t)b * K + k_base;
                const float4 x0 = *reinterpret_cast<const float4*>(xb);
                const float4 x1 = *reinterpret_cast<const float4*>(xb + 4);
                acc[b] = fmaf(w0.x, x0.x, acc[b]);
                acc[b] = fmaf(w0.y, x0.y, acc[b]);
                acc[b] = fmaf(w1.x, x0.z, acc[b]);
                acc[b] = fmaf(w1.y, x0.w, acc[b]);
                acc[b] = fmaf(w2.x, x1.x, acc[b]);
                acc[b] = fmaf(w2.y, x1.y, acc[b]);
                acc[b] = fmaf(w3.x, x1.z, acc[b]);
                acc[b] = fmaf(w3.y, x1.w, acc[b]);
            }
        }
    }

    #pragma unroll
    for (int b = 0; b < MAX_B; ++b) {
        if (b < B) {
            float sum = warp_reduce_sum(acc[b]);
            if (lane == 0) Y[(size_t)b * N + row] = sum;
        }
    }
}

template <int MAX_B>
__device__ __forceinline__ void gemv_fp8_impl(
    const uint8_t* __restrict__ W_fp8,
    const float* __restrict__ row_scale,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int N, int K, int B
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp_id;
    if (row >= N) return;

    const int k_vec = K >> 4;
    const uint4* w_row = reinterpret_cast<const uint4*>(W_fp8 + (size_t)row * K);

    float acc[MAX_B];
    #pragma unroll
    for (int b = 0; b < MAX_B; ++b) acc[b] = 0.0f;

    for (int i = lane; i < k_vec; i += 32) {
        uint4 raw = ld_cs_u4(w_row + i);
        const uint16_t* pairs = reinterpret_cast<const uint16_t*>(&raw);
        float2 w0 = fp8x2_to_f2(pairs[0]);
        float2 w1 = fp8x2_to_f2(pairs[1]);
        float2 w2 = fp8x2_to_f2(pairs[2]);
        float2 w3 = fp8x2_to_f2(pairs[3]);
        float2 w4 = fp8x2_to_f2(pairs[4]);
        float2 w5 = fp8x2_to_f2(pairs[5]);
        float2 w6 = fp8x2_to_f2(pairs[6]);
        float2 w7 = fp8x2_to_f2(pairs[7]);
        const int k_base = i << 4;

        #pragma unroll
        for (int b = 0; b < MAX_B; ++b) {
            if (b < B) {
                const float* xb = X + (size_t)b * K + k_base;
                const float4 x0 = *reinterpret_cast<const float4*>(xb);
                const float4 x1 = *reinterpret_cast<const float4*>(xb + 4);
                const float4 x2 = *reinterpret_cast<const float4*>(xb + 8);
                const float4 x3 = *reinterpret_cast<const float4*>(xb + 12);
                acc[b] = fmaf(w0.x, x0.x, acc[b]);
                acc[b] = fmaf(w0.y, x0.y, acc[b]);
                acc[b] = fmaf(w1.x, x0.z, acc[b]);
                acc[b] = fmaf(w1.y, x0.w, acc[b]);
                acc[b] = fmaf(w2.x, x1.x, acc[b]);
                acc[b] = fmaf(w2.y, x1.y, acc[b]);
                acc[b] = fmaf(w3.x, x1.z, acc[b]);
                acc[b] = fmaf(w3.y, x1.w, acc[b]);
                acc[b] = fmaf(w4.x, x2.x, acc[b]);
                acc[b] = fmaf(w4.y, x2.y, acc[b]);
                acc[b] = fmaf(w5.x, x2.z, acc[b]);
                acc[b] = fmaf(w5.y, x2.w, acc[b]);
                acc[b] = fmaf(w6.x, x3.x, acc[b]);
                acc[b] = fmaf(w6.y, x3.y, acc[b]);
                acc[b] = fmaf(w7.x, x3.z, acc[b]);
                acc[b] = fmaf(w7.y, x3.w, acc[b]);
            }
        }
    }

    const float sc = row_scale[row];
    #pragma unroll
    for (int b = 0; b < MAX_B; ++b) {
        if (b < B) {
            float sum = warp_reduce_sum(acc[b]) * sc;
            if (lane == 0) Y[(size_t)b * N + row] = sum;
        }
    }
}

template <int MAX_B>
__device__ __forceinline__ void gemv_nvfp4_impl(
    const uint8_t* __restrict__ W_u8,
    const uint8_t* __restrict__ W_scale,
    float tensor_scale,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int N, int K, int B
) {
    __shared__ float2 s_lut[256];
    s_lut[threadIdx.x] = make_float2(
        decode_e2m1_reg(threadIdx.x & 0xFu),
        decode_e2m1_reg(threadIdx.x >> 4)
    );
    __syncthreads();

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp_id;
    if (row >= N) return;

    const int k_vec = K >> 5;
    const int scales_per_row = K >> 4;
    const uint4* w_row = reinterpret_cast<const uint4*>(W_u8 + (size_t)row * (K >> 1));
    const uint16_t* s_row = reinterpret_cast<const uint16_t*>(W_scale + (size_t)row * scales_per_row);

    float acc[MAX_B];
    #pragma unroll
    for (int b = 0; b < MAX_B; ++b) acc[b] = 0.0f;

    for (int i = lane; i < k_vec; i += 32) {
        uint4 raw = ld_cs_u4(w_row + i);
        const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
        float2 sc = fp8x2_to_f2(s_row[i]);
        const int k_base = i << 5;

        float2 w0 = s_lut[bytes[0]],  w1 = s_lut[bytes[1]];
        float2 w2 = s_lut[bytes[2]],  w3 = s_lut[bytes[3]];
        float2 w4 = s_lut[bytes[4]],  w5 = s_lut[bytes[5]];
        float2 w6 = s_lut[bytes[6]],  w7 = s_lut[bytes[7]];
        float2 w8 = s_lut[bytes[8]],  w9 = s_lut[bytes[9]];
        float2 w10 = s_lut[bytes[10]], w11 = s_lut[bytes[11]];
        float2 w12 = s_lut[bytes[12]], w13 = s_lut[bytes[13]];
        float2 w14 = s_lut[bytes[14]], w15 = s_lut[bytes[15]];

        #pragma unroll
        for (int b = 0; b < MAX_B; ++b) {
            if (b < B) {
                const float* xb = X + (size_t)b * K + k_base;
                const float4 x0 = *reinterpret_cast<const float4*>(xb);
                const float4 x1 = *reinterpret_cast<const float4*>(xb + 4);
                const float4 x2 = *reinterpret_cast<const float4*>(xb + 8);
                const float4 x3 = *reinterpret_cast<const float4*>(xb + 12);
                const float4 x4 = *reinterpret_cast<const float4*>(xb + 16);
                const float4 x5 = *reinterpret_cast<const float4*>(xb + 20);
                const float4 x6 = *reinterpret_cast<const float4*>(xb + 24);
                const float4 x7 = *reinterpret_cast<const float4*>(xb + 28);
                float g0 = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x0.z, w1.y * x0.w)));
                g0 = fmaf(w2.x, x1.x, fmaf(w2.y, x1.y, fmaf(w3.x, x1.z, fmaf(w3.y, x1.w, g0))));
                g0 = fmaf(w4.x, x2.x, fmaf(w4.y, x2.y, fmaf(w5.x, x2.z, fmaf(w5.y, x2.w, g0))));
                g0 = fmaf(w6.x, x3.x, fmaf(w6.y, x3.y, fmaf(w7.x, x3.z, fmaf(w7.y, x3.w, g0))));
                float g1 = fmaf(w8.x, x4.x, fmaf(w8.y, x4.y, fmaf(w9.x, x4.z, w9.y * x4.w)));
                g1 = fmaf(w10.x, x5.x, fmaf(w10.y, x5.y, fmaf(w11.x, x5.z, fmaf(w11.y, x5.w, g1))));
                g1 = fmaf(w12.x, x6.x, fmaf(w12.y, x6.y, fmaf(w13.x, x6.z, fmaf(w13.y, x6.w, g1))));
                g1 = fmaf(w14.x, x7.x, fmaf(w14.y, x7.y, fmaf(w15.x, x7.z, fmaf(w15.y, x7.w, g1))));
                acc[b] = fmaf(g0, sc.x, fmaf(g1, sc.y, acc[b]));
            }
        }
    }

    #pragma unroll
    for (int b = 0; b < MAX_B; ++b) {
        if (b < B) {
            float sum = warp_reduce_sum(acc[b]) * tensor_scale;
            if (lane == 0) Y[(size_t)b * N + row] = sum;
        }
    }
}

static __constant__ double kMropeInvFreq64[32] = {
    1.00000000000000000e+00, 6.04296390238132863e-01,
    3.65174127254837722e-01, 2.20673406908458991e-01,
    1.33352143216332403e-01, 8.05842187761481865e-02,
    4.86967525165863113e-02, 2.94272717620928173e-02,
    1.77827941003892293e-02, 1.07460782832131743e-02,
    6.49381631576211298e-03, 3.92418975848453627e-03,
    2.37137370566165538e-03, 1.43301257023696268e-03,
    8.65964323360065387e-04, 5.23299114681494734e-04,
    3.16227766016837939e-04, 1.91095297497044048e-04,
    1.15478198468945822e-04, 6.97830584859866353e-05,
    4.21696503428582224e-05, 2.54829674797934641e-05,
    1.53992652605949185e-05, 9.30572040929699043e-06,
    5.62341325190349121e-06, 3.39820832894255927e-06,
    2.05352502645714607e-06, 1.24093776075171953e-06,
    7.49894209332455848e-07, 4.53158363760081793e-07,
    2.73841963426436139e-07, 1.65481709994318135e-07
};

__device__ __forceinline__ void mrope_sincos_d64(int32_t pos, int pair_idx, float& c_out, float& s_out) {
    constexpr double TWO_PI = 6.28318530717958647693;
    constexpr double INV_TWO_PI = 0.15915494309189533577;
    const double angle = (double)pos * kMropeInvFreq64[pair_idx];
    const double reduced = angle - floor(angle * INV_TWO_PI) * TWO_PI;
    __sincosf((float)reduced, &s_out, &c_out);
}

__device__ __forceinline__ void pdl_wait_primary() {
#if defined(QWEN4_ENABLE_PDL) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900) && (__CUDA_ARCH__ != 1210)
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_launch_dependents() {
#if defined(QWEN4_ENABLE_PDL) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900) && (__CUDA_ARCH__ != 1210)
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

__device__ __forceinline__ int mid_swz_v13_sm120(int chunk) {
    return chunk ^ ((chunk >> 3) & 7);
}

struct __align__(16) PerenceRoundStamp {
    unsigned long long tvb, tve, tdb, tde;
    float p1, margin, ent;
    unsigned round;
};

__device__ PerenceRoundStamp* g_perence_trace_ring = nullptr;
__device__ unsigned int g_perence_trace_mask = 0;
__device__ unsigned int g_perence_trace_round = 0;

#define PERENCE_TRACE_VERIFY_BEGIN 0u
#define PERENCE_TRACE_VERIFY_END 1u
#define PERENCE_TRACE_DRAFT_BEGIN 2u
#define PERENCE_TRACE_DRAFT_END 3u

__device__ __forceinline__ unsigned long long globaltimer_ns_v13_sm120() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

__device__ __forceinline__ void trace_stamp_slot_v13_sm120(
    unsigned int phase,
    float p1 = 0.0f,
    float margin = 0.0f,
    float ent = 0.0f
) {
    if (g_perence_trace_ring == nullptr) return;
    if ((threadIdx.x | threadIdx.y | threadIdx.z | blockIdx.x | blockIdx.y | blockIdx.z) != 0u) return;
    const unsigned int round = g_perence_trace_round;
    PerenceRoundStamp* slot = g_perence_trace_ring + (round & g_perence_trace_mask);
    const unsigned long long t = globaltimer_ns_v13_sm120();
    if (phase == PERENCE_TRACE_VERIFY_BEGIN) {
        slot->tvb = t;
    } else if (phase == PERENCE_TRACE_VERIFY_END) {
        slot->tve = t;
        slot->p1 = p1;
        slot->margin = margin;
        slot->ent = ent;
        slot->round = round;
        g_perence_trace_round = round + 1u;
    } else if (phase == PERENCE_TRACE_DRAFT_BEGIN) {
        slot->tdb = t;
    } else {
        slot->tde = t;
    }
}

__device__ __forceinline__ uint64_t createpolicy_l2_evict_first_sm120() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    uint64_t pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0;" : "=l"(pol));
    return pol;
#else
    return 0ull;
#endif
}

__device__ __forceinline__ uint64_t createpolicy_l2_evict_last_sm120() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    uint64_t pol;
    asm("createpolicy.fractional.L2::evict_last.b64 %0;" : "=l"(pol));
    return pol;
#else
    return 0ull;
#endif
}

__device__ __forceinline__ uint64_t createpolicy_l2_evict_normal_sm120() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    uint64_t pol;
    asm("createpolicy.fractional.L2::evict_normal.b64 %0;" : "=l"(pol));
    return pol;
#else
    return 0ull;
#endif
}

__device__ __forceinline__ uint4 ld_cs_u4_sm120(const uint4* ptr) {
    uint4 v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    const uint64_t pol = createpolicy_l2_evict_first_sm120();
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr), "l"(pol)
    );
#else
    asm volatile(
        "ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr)
    );
#endif
    return v;
}

__device__ __forceinline__ uint2 ld_cs_u2_sm120(const uint2* ptr) {
    uint2 v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    const uint64_t pol = createpolicy_l2_evict_first_sm120();
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.v2.u32 {%0, %1}, [%2], %3;"
        : "=r"(v.x), "=r"(v.y)
        : "l"(ptr), "l"(pol)
    );
#else
    asm volatile(
        "ld.global.cs.v2.u32 {%0, %1}, [%2];"
        : "=r"(v.x), "=r"(v.y)
        : "l"(ptr)
    );
#endif
    return v;
}

__device__ __forceinline__ uint4 ld_evict_last_u4_sm120(const uint4* ptr) {
    uint4 v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    const uint64_t pol = createpolicy_l2_evict_last_sm120();
    asm volatile(
        "ld.global.nc.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr), "l"(pol)
    );
#else
    v = *ptr;
#endif
    return v;
}

struct __align__(32) uint4x2_sm120 {
    uint4 lo;
    uint4 hi;
};

__device__ __forceinline__ uint4x2_sm120 ld_cs_u8_v8_sm120(const void* ptr) {
    uint4x2_sm120 v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && \
    (defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 9)))
    const uint64_t pol = createpolicy_l2_evict_first_sm120();
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.v8.b32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, [%8], %9;"
        : "=r"(v.lo.x), "=r"(v.lo.y), "=r"(v.lo.z), "=r"(v.lo.w),
          "=r"(v.hi.x), "=r"(v.hi.y), "=r"(v.hi.z), "=r"(v.hi.w)
        : "l"(ptr), "l"(pol)
    );
#else
    const uint4* p4 = reinterpret_cast<const uint4*>(ptr);
    v.lo = ld_cs_u4_sm120(p4);
    v.hi = ld_cs_u4_sm120(p4 + 1);
#endif
    return v;
}

__device__ __forceinline__ void cp_async_bulk_prefetch_l2_sm120(const void* ptr, uint32_t bytes) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        "elect.sync _|p, 0xffffffff;\n\t"
        "@p cp.async.bulk.prefetch.L2.global [%0], %1;\n\t"
        "}"
        :: "l"(ptr), "r"(bytes)
    );
#else
    (void)ptr;
    (void)bytes;
#endif
}

__device__ __forceinline__ uint16_t ld_cs_u16_sm120(const uint16_t* ptr) {
    uint16_t v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    const uint64_t pol = createpolicy_l2_evict_first_sm120();
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.u16 %0, [%1], %2;"
        : "=h"(v)
        : "l"(ptr), "l"(pol)
    );
#else
    asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(v) : "l"(ptr));
#endif
    return v;
}

__device__ __forceinline__ uint32_t ld_cs_u32_sm120(const uint32_t* ptr) {
    uint32_t v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    const uint64_t pol = createpolicy_l2_evict_first_sm120();
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;"
        : "=r"(v)
        : "l"(ptr), "l"(pol)
    );
#else
    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
#endif
    return v;
}

__device__ __forceinline__ int s_wo_idx_sm120(int d) {
    return d + (d >> 5);
}

__device__ __forceinline__ uint4 ld_l2_normal_u4_sm120(const uint4* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    uint4 v;
    const uint64_t pol = createpolicy_l2_evict_normal_sm120();
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr), "l"(pol)
    );
    return v;
#else
    return __ldg(ptr);
#endif
}

__device__ __forceinline__ uint4x2_sm120 ld_l2_normal_u8_v8_sm120(const void* ptr) {
    uint4x2_sm120 v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && \
    (defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 9)))
    const uint64_t pol = createpolicy_l2_evict_normal_sm120();
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.v8.b32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, [%8], %9;"
        : "=r"(v.lo.x), "=r"(v.lo.y), "=r"(v.lo.z), "=r"(v.lo.w),
          "=r"(v.hi.x), "=r"(v.hi.y), "=r"(v.hi.z), "=r"(v.hi.w)
        : "l"(ptr), "l"(pol)
    );
#else
    const uint4* p4 = reinterpret_cast<const uint4*>(ptr);
    v.lo = ld_l2_normal_u4_sm120(p4);
    v.hi = ld_l2_normal_u4_sm120(p4 + 1);
#endif
    return v;
}

__device__ __forceinline__ uint32_t ld_l2_normal_u32_sm120(const uint32_t* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    uint32_t v;
    const uint64_t pol = createpolicy_l2_evict_normal_sm120();
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;"
        : "=r"(v)
        : "l"(ptr), "l"(pol)
    );
    return v;
#else
    return __ldg(ptr);
#endif
}

__device__ __forceinline__ uint16_t ld_l2_normal_u16_sm120(const uint16_t* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    uint16_t v;
    const uint64_t pol = createpolicy_l2_evict_normal_sm120();
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.u16 %0, [%1], %2;"
        : "=h"(v)
        : "l"(ptr), "l"(pol)
    );
    return v;
#else
    return __ldg(ptr);
#endif
}

__device__ __forceinline__ float warp_reduce_sum_all_sm120(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max_sm120(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, offset));
    }
    return v;
}

__device__ __forceinline__ __half2 decode_fp4x2_to_h2_sm120(uint8_t byte) {
#if !defined(QWEN4_FP4_USE_REG_DECODE) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    return __half2(__nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)byte, __NV_E2M1));
#else
    return __floats2half2_rn(decode_e2m1_reg(byte & 0xFu), decode_e2m1_reg(byte >> 4));
#endif
}

__device__ __forceinline__ __nv_bfloat162 decode_fp4x2_to_bf16x2_sm120(uint8_t byte) {
    const float2 f = __half22float2(decode_fp4x2_to_h2_sm120(byte));
    return __floats2bfloat162_rn(f.x, f.y);
}

__device__ __forceinline__ uint8_t f32_to_fp8_e4m3_sm120(float v) {
    float clamped = fminf(fmaxf(v, -448.0f), 448.0f);
    return (uint8_t)__nv_cvt_float_to_fp8(clamped, __NV_SATFINITE, __NV_E4M3);
}

__device__ __forceinline__ uint32_t encode_e2m1_reg_sm120(float v) {
    uint32_t sign = (__float_as_uint(v) >> 28) & 8u;
    float a = fabsf(v);
    uint32_t mag = (a <= 0.25f) ? 0u
                 : (a <  0.75f) ? 1u
                 : (a <= 1.25f) ? 2u
                 : (a <  1.75f) ? 3u
                 : (a <= 2.50f) ? 4u
                 : (a <  3.50f) ? 5u
                 : (a <= 5.00f) ? 6u
                 : 7u;
    return sign | mag;
}

__device__ __forceinline__ uint8_t encode_e2m1x2_hw_sm120(float lo, float hi) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    uint16_t packed;
    asm(
        "{\n\t"
        ".reg .b8 __fp4x2_b;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 __fp4x2_b, %1, %2;\n\t"
        "mov.b16 %0, {__fp4x2_b, 0};\n\t"
        "}"
        : "=h"(packed)
        : "f"(hi), "f"(lo)
    );
    return static_cast<uint8_t>(packed & 0xFFu);
#else
    return static_cast<uint8_t>((encode_e2m1_reg_sm120(lo) & 0xFu) | ((encode_e2m1_reg_sm120(hi) & 0xFu) << 4));
#endif
}

template <bool DO_PDL_WAIT = true>
__device__ __forceinline__ void full_attn_prep_mrope_kv_fp8_d256_impl(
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

    if constexpr (DO_PDL_WAIT) {
        pdl_wait_primary();
    }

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

        const float k_val = s_k[tid];
        const float v_val = v_in[(size_t)t * 512 + kvh * 256 + tid];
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

template <bool DO_PDL_WAIT = true>
__device__ __forceinline__ void fused_full_attn_decode_fp8_d256_impl(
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
    const int qh = blockIdx.x;
    const int split_id = blockIdx.y;
    const int num_splits = gridDim.y;
    const int t = blockIdx.z;
    if (t >= B) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int kvh = qh >> 3;
    const int pos = start_pos + t;
    const int total_kv = pos + 1;

    const int kp_start = (int)(((int64_t)total_kv * split_id) / num_splits);
    const int kp_end   = (int)(((int64_t)total_kv * (split_id + 1)) / num_splits);

    __shared__ float s_wm[8];
    __shared__ float s_wl[8];
    __shared__ float s_wo[8][264];

    if constexpr (DO_PDL_WAIT) {
        pdl_wait_primary();
    }

    const int d_base = lane << 3;
    const float* q_head = q_rot + (size_t)t * 4096 + qh * 256 + d_base;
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
        const size_t out_idx = (size_t)t * 4096 + qh * 256 + tid;
        out[out_idx] = (g_o / fmaxf(g_l, 1e-6f)) * sigmoid_f(gate_in[out_idx]);
    } else {
        const size_t head_slot = ((size_t)t * 16 + qh) * num_splits + split_id;
        partial_out[head_slot * 256 + tid] = g_o;
        if (tid == 0) {
            partial_m[head_slot] = g_max;
            partial_l[head_slot] = g_l;
        }
    }
    pdl_launch_dependents();
}

__device__ __forceinline__ void argmax_update_sm120(
    float& best_v,
    int32_t& best_i,
    float cand_v,
    int32_t cand_i
) {
    if (cand_v > best_v || (cand_v == best_v && cand_i < best_i)) {
        best_v = cand_v;
        best_i = cand_i;
    }
}

template <int FIXED_B>
__device__ __forceinline__ void fused_linear_attn_sm120_d128_impl(
    const float* __restrict__ qkv,
    const float* __restrict__ a_proj,
    const float* __restrict__ b_proj,
    const __nv_bfloat16* __restrict__ A_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    __nv_bfloat16* __restrict__ ssm_state,
    float* __restrict__ raw_out,
    int runtime_B
) {
    const int vh = blockIdx.x;
    const int col_tile = blockIdx.y;
    if (vh >= 32 || col_tile >= 8) return;

    const int B = (FIXED_B > 0) ? FIXED_B : runtime_B;
    if (B <= 0) return;

    const int dv_base = col_tile << 4;
    const int kh = vh >> 1;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int k_grp = tid >> 4;
    const int col = tid & 15;

    __shared__ __align__(16) __nv_bfloat16 s_state[128][16];
    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_red_v[4][16];
    __shared__ float s_norm[2];

    __nv_bfloat16* head_ptr = ssm_state + (size_t)vh * 128 * 128;
    const float a_exp = -__expf(__bfloat162float(A_log[vh]));
    const float dt_b = __bfloat162float(dt_bias[vh]);
    const float q_scale = rsqrtf(128.0f);

    pdl_wait_primary();

    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int idx = tid + pass * 128;
        const int ki = idx >> 1;
        const int half_col = (idx & 1) << 3;
        *reinterpret_cast<uint4*>(&s_state[ki][half_col]) =
            *reinterpret_cast<const uint4*>(head_ptr + (size_t)ki * 128 + dv_base + half_col);
    }
    __syncthreads();

    float s_reg[16];
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        s_reg[r] = __bfloat162float(s_state[k_grp + (r << 3)][col]);
    }

    for (int t = 0; t < B; ++t) {
        const float* qkv_t = qkv + (size_t)t * 8192;
        const float q_raw = qkv_t[kh * 128 + tid];
        const float k_raw = qkv_t[2048 + kh * 128 + tid];
        s_q[tid] = q_raw;
        s_k[tid] = k_raw;
        __syncthreads();

        if (tid < 32) {
            float q_sq = 0.0f;
            float k_sq = 0.0f;
            #pragma unroll
            for (int j = tid; j < 128; j += 32) {
                q_sq = fmaf(s_q[j], s_q[j], q_sq);
                k_sq = fmaf(s_k[j], s_k[j], k_sq);
            }
            q_sq = warp_reduce_sum(q_sq);
            k_sq = warp_reduce_sum(k_sq);
            if (tid == 0) {
                s_norm[0] = rsqrtf(q_sq + 1e-6f) * q_scale;
                s_norm[1] = rsqrtf(k_sq + 1e-6f);
            }
        }
        __syncthreads();
        s_q[tid] = q_raw * s_norm[0];
        s_k[tid] = k_raw * s_norm[1];
        __syncthreads();

        const float x_a = a_proj[(size_t)t * 32 + vh] + dt_b;
        const float sp = (x_a > 20.0f) ? x_a : log1pf(__expf(x_a));
        const float decay = __expf(a_exp * sp);
        const float beta = sigmoid_f(b_proj[(size_t)t * 32 + vh]);

        float pred_v = 0.0f;
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            const int ki = k_grp + (r << 3);
            s_reg[r] *= decay;
            pred_v = fmaf(s_reg[r], s_k[ki], pred_v);
        }

        pred_v += __shfl_xor_sync(0xffffffffu, pred_v, 16);
        if (lane < 16) s_red_v[warp_id][col] = pred_v;
        __syncthreads();
        const float full_pred_v =
            s_red_v[0][col] + s_red_v[1][col] + s_red_v[2][col] + s_red_v[3][col];
        const float v_val = qkv_t[4096 + vh * 128 + dv_base + col];
        const float delta = beta * (v_val - full_pred_v);

        float y = 0.0f;
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            const int ki = k_grp + (r << 3);
            s_reg[r] = fmaf(s_k[ki], delta, s_reg[r]);
            y = fmaf(s_reg[r], s_q[ki], y);
        }

        y += __shfl_xor_sync(0xffffffffu, y, 16);
        __syncthreads();
        if (lane < 16) s_red_v[warp_id][col] = y;
        __syncthreads();
        if (tid < 16) {
            const float full_y =
                s_red_v[0][tid] + s_red_v[1][tid] + s_red_v[2][tid] + s_red_v[3][tid];
            raw_out[(size_t)t * 4096 + vh * 128 + dv_base + tid] = full_y;
        }
    }

    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        s_state[k_grp + (r << 3)][col] = __float2bfloat16(s_reg[r]);
    }
    __syncthreads();
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int idx = tid + pass * 128;
        const int ki = idx >> 1;
        const int half_col = (idx & 1) << 3;
        *reinterpret_cast<uint4*>(head_ptr + (size_t)ki * 128 + dv_base + half_col) =
            *reinterpret_cast<const uint4*>(&s_state[ki][half_col]);
    }
    pdl_launch_dependents();
}

__device__ __forceinline__ float dot16_fp4_fp16x_h2_sm120(
    const uint8_t* bytes,
    const __half* xh
) {
    const uint4 xr0 = *reinterpret_cast<const uint4*>(xh);
    const uint4 xr1 = *reinterpret_cast<const uint4*>(xh + 8);
    const __half2* x0 = reinterpret_cast<const __half2*>(&xr0);
    const __half2* x1 = reinterpret_cast<const __half2*>(&xr1);

    __half2 acc = __hmul2(decode_fp4x2_to_h2_sm120(bytes[0]), x0[0]);
    acc = __hfma2(decode_fp4x2_to_h2_sm120(bytes[1]), x0[1], acc);
    acc = __hfma2(decode_fp4x2_to_h2_sm120(bytes[2]), x0[2], acc);
    acc = __hfma2(decode_fp4x2_to_h2_sm120(bytes[3]), x0[3], acc);
    acc = __hfma2(decode_fp4x2_to_h2_sm120(bytes[4]), x1[0], acc);
    acc = __hfma2(decode_fp4x2_to_h2_sm120(bytes[5]), x1[1], acc);
    acc = __hfma2(decode_fp4x2_to_h2_sm120(bytes[6]), x1[2], acc);
    acc = __hfma2(decode_fp4x2_to_h2_sm120(bytes[7]), x1[3], acc);

    const float2 f = __half22float2(acc);
    return f.x + f.y;
}

struct Nvfp4K0PrefetchSm120 {
    uint4x2_sm120 w;
    uint32_t sc;
    bool aligned_32;
};

__device__ __forceinline__ Nvfp4K0PrefetchSm120 prefetch_nvfp4_k0_sm120(
    const uint8_t* __restrict__ W_u8,
    const uint8_t* __restrict__ W_scale,
    int N,
    int K,
    int row,
    int lane
) {
    Nvfp4K0PrefetchSm120 pre{};
    pre.aligned_32 = ((reinterpret_cast<uintptr_t>(W_u8) & 31u) == 0u) && ((K & 63) == 0);
    if (row >= N) return pre;

    const int k_vec = K >> 5;
    const int scales_per_row = K >> 4;
    const uint4* w_row = reinterpret_cast<const uint4*>(W_u8 + (size_t)row * (K >> 1));
    const uint16_t* s_row = reinterpret_cast<const uint16_t*>(W_scale + (size_t)row * scales_per_row);
    if (K > 2048 && (K & 255) == 0 &&
        ((reinterpret_cast<uintptr_t>(W_u8) | reinterpret_cast<uintptr_t>(W_scale)) & 15u) == 0u) {
        cp_async_bulk_prefetch_l2_sm120(
            W_u8 + (size_t)row * (K >> 1) + 1024, static_cast<uint32_t>((K - 2048) >> 1));
        cp_async_bulk_prefetch_l2_sm120(
            W_scale + (size_t)row * scales_per_row + 128, static_cast<uint32_t>((K - 2048) >> 4));
    }
    if (pre.aligned_32) {
        if (lane < (K >> 6)) {
            pre.w = ld_cs_u8_v8_sm120(w_row + (lane << 1));
            pre.sc = ld_cs_u32_sm120(reinterpret_cast<const uint32_t*>(s_row) + lane);
        }
    } else if (lane < k_vec) {
        pre.w.lo = ld_cs_u4_sm120(w_row + lane);
        pre.sc = static_cast<uint32_t>(ld_cs_u16_sm120(s_row + lane));
        if (lane + 32 < k_vec) {
            pre.w.hi = ld_cs_u4_sm120(w_row + lane + 32);
            pre.sc |= (static_cast<uint32_t>(ld_cs_u16_sm120(s_row + lane + 32)) << 16);
        }
    }
    return pre;
}

template <int B_CONST>
__device__ __forceinline__ void gemv_nvfp4_fp16x_accum32_constb(
    const uint4& raw,
    uint16_t sc_raw,
    const __half* __restrict__ X_fp16,
    int K,
    int k_base,
    float (&acc)[B_CONST]
) {
    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
    const float2 sc = fp8x2_to_f2(sc_raw);

    {
        const __half2 w0 = decode_fp4x2_to_h2_sm120(bytes[0]);
        const __half2 w1 = decode_fp4x2_to_h2_sm120(bytes[1]);
        const __half2 w2 = decode_fp4x2_to_h2_sm120(bytes[2]);
        const __half2 w3 = decode_fp4x2_to_h2_sm120(bytes[3]);
        const __half2 w4 = decode_fp4x2_to_h2_sm120(bytes[4]);
        const __half2 w5 = decode_fp4x2_to_h2_sm120(bytes[5]);
        const __half2 w6 = decode_fp4x2_to_h2_sm120(bytes[6]);
        const __half2 w7 = decode_fp4x2_to_h2_sm120(bytes[7]);

        #pragma unroll
        for (int bi = 0; bi < B_CONST; ++bi) {
            const __half* xh = X_fp16 + (size_t)bi * K + k_base;
            const uint4 xr0 = *reinterpret_cast<const uint4*>(xh);
            const uint4 xr1 = *reinterpret_cast<const uint4*>(xh + 8);
            const __half2* x0 = reinterpret_cast<const __half2*>(&xr0);
            const __half2* x1 = reinterpret_cast<const __half2*>(&xr1);
            __half2 a0 = __hmul2(w0, x0[0]);
            a0 = __hfma2(w1, x0[1], a0);
            a0 = __hfma2(w2, x0[2], a0);
            a0 = __hfma2(w3, x0[3], a0);
            a0 = __hfma2(w4, x1[0], a0);
            a0 = __hfma2(w5, x1[1], a0);
            a0 = __hfma2(w6, x1[2], a0);
            a0 = __hfma2(w7, x1[3], a0);
            const float2 f0 = __half22float2(a0);
            acc[bi] = fmaf(f0.x + f0.y, sc.x, acc[bi]);
        }
    }

    {
        const __half2 w0 = decode_fp4x2_to_h2_sm120(bytes[8]);
        const __half2 w1 = decode_fp4x2_to_h2_sm120(bytes[9]);
        const __half2 w2 = decode_fp4x2_to_h2_sm120(bytes[10]);
        const __half2 w3 = decode_fp4x2_to_h2_sm120(bytes[11]);
        const __half2 w4 = decode_fp4x2_to_h2_sm120(bytes[12]);
        const __half2 w5 = decode_fp4x2_to_h2_sm120(bytes[13]);
        const __half2 w6 = decode_fp4x2_to_h2_sm120(bytes[14]);
        const __half2 w7 = decode_fp4x2_to_h2_sm120(bytes[15]);

        #pragma unroll
        for (int bi = 0; bi < B_CONST; ++bi) {
            const __half* xh = X_fp16 + (size_t)bi * K + k_base + 16;
            const uint4 xr2 = *reinterpret_cast<const uint4*>(xh);
            const uint4 xr3 = *reinterpret_cast<const uint4*>(xh + 8);
            const __half2* x2 = reinterpret_cast<const __half2*>(&xr2);
            const __half2* x3 = reinterpret_cast<const __half2*>(&xr3);
            __half2 a1 = __hmul2(w0, x2[0]);
            a1 = __hfma2(w1, x2[1], a1);
            a1 = __hfma2(w2, x2[2], a1);
            a1 = __hfma2(w3, x2[3], a1);
            a1 = __hfma2(w4, x3[0], a1);
            a1 = __hfma2(w5, x3[1], a1);
            a1 = __hfma2(w6, x3[2], a1);
            a1 = __hfma2(w7, x3[3], a1);
            const float2 f1 = __half22float2(a1);
            acc[bi] = fmaf(f1.x + f1.y, sc.y, acc[bi]);
        }
    }
}

template <int B_CONST>
__device__ __forceinline__ void gemv_nvfp4_fp16x_constb_impl(
    const uint8_t* __restrict__ W_u8,
    const uint8_t* __restrict__ W_scale,
    float tensor_scale,
    const __half* __restrict__ X_fp16,
    float* __restrict__ Y,
    int N,
    int K,
    int row,
    int lane
) {
    if (row >= N) return;

    const int scales_per_row = K >> 4;
    const uint4* w_row = reinterpret_cast<const uint4*>(W_u8 + (size_t)row * (K >> 1));
    const uint16_t* s_row = reinterpret_cast<const uint16_t*>(W_scale + (size_t)row * scales_per_row);

    float acc[B_CONST];
    #pragma unroll
    for (int bi = 0; bi < B_CONST; ++bi) acc[bi] = 0.0f;

    const bool aligned_32 = ((reinterpret_cast<uintptr_t>(W_u8) & 31u) == 0u) && ((K & 63) == 0);
    if (aligned_32) {
        const int k_vec2 = K >> 6;
        const uint32_t* s_row_u32 = reinterpret_cast<const uint32_t*>(s_row);
        #pragma unroll 1
        for (int i = lane; i < k_vec2; i += 32) {
            const uint4x2_sm120 raw2 = ld_cs_u8_v8_sm120(w_row + (i << 1));
            const uint32_t sc_u32 = ld_cs_u32_sm120(s_row_u32 + i);
            gemv_nvfp4_fp16x_accum32_constb<B_CONST>(
                raw2.lo, static_cast<uint16_t>(sc_u32 & 0xFFFFu), X_fp16, K, i << 6, acc
            );
            gemv_nvfp4_fp16x_accum32_constb<B_CONST>(
                raw2.hi, static_cast<uint16_t>(sc_u32 >> 16), X_fp16, K, (i << 6) + 32, acc
            );
        }
    } else {
        const int k_vec = K >> 5;
        #pragma unroll 1
        for (int i = lane; i < k_vec; i += 32) {
            const uint4 raw = ld_cs_u4_sm120(w_row + i);
            const uint16_t sc_raw = ld_cs_u16_sm120(s_row + i);
            gemv_nvfp4_fp16x_accum32_constb<B_CONST>(raw, sc_raw, X_fp16, K, i << 5, acc);
        }
    }

    #pragma unroll
    for (int bi = 0; bi < B_CONST; ++bi) {
        const float sum = warp_reduce_sum(acc[bi]) * tensor_scale;
        if (lane == 0) Y[(size_t)bi * N + row] = sum;
    }
}

__device__ __forceinline__ int smem_x_swiz_u4_sm120(int i, int c) {
    return ((i & ~7) << 2) | (c << 3) | ((i & 7) ^ (c << 1) ^ ((i >> 3) & 1));
}

template <int B_CONST, int S_B>
__device__ __forceinline__ void gemv_nvfp4_fp16x_accum32_smem_constb(
    const uint4& raw,
    uint16_t sc_raw,
    const uint4 (&s_x)[S_B][256],
    int chunk_in_tile,
    float (&acc)[B_CONST]
) {
    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
    const float2 sc = fp8x2_to_f2(sc_raw);
    const int idx0 = smem_x_swiz_u4_sm120(chunk_in_tile, 0);
    const int idx1 = smem_x_swiz_u4_sm120(chunk_in_tile, 1);
    const int idx2 = smem_x_swiz_u4_sm120(chunk_in_tile, 2);
    const int idx3 = smem_x_swiz_u4_sm120(chunk_in_tile, 3);

    {
        const __half2 w0 = decode_fp4x2_to_h2_sm120(bytes[0]);
        const __half2 w1 = decode_fp4x2_to_h2_sm120(bytes[1]);
        const __half2 w2 = decode_fp4x2_to_h2_sm120(bytes[2]);
        const __half2 w3 = decode_fp4x2_to_h2_sm120(bytes[3]);
        const __half2 w4 = decode_fp4x2_to_h2_sm120(bytes[4]);
        const __half2 w5 = decode_fp4x2_to_h2_sm120(bytes[5]);
        const __half2 w6 = decode_fp4x2_to_h2_sm120(bytes[6]);
        const __half2 w7 = decode_fp4x2_to_h2_sm120(bytes[7]);

        #pragma unroll
        for (int bi = 0; bi < B_CONST; ++bi) {
            const uint4 xr0 = s_x[bi][idx0];
            const uint4 xr1 = s_x[bi][idx1];
            const __half2* x0 = reinterpret_cast<const __half2*>(&xr0);
            const __half2* x1 = reinterpret_cast<const __half2*>(&xr1);
            __half2 a0 = __hmul2(w0, x0[0]);
            a0 = __hfma2(w1, x0[1], a0);
            a0 = __hfma2(w2, x0[2], a0);
            a0 = __hfma2(w3, x0[3], a0);
            a0 = __hfma2(w4, x1[0], a0);
            a0 = __hfma2(w5, x1[1], a0);
            a0 = __hfma2(w6, x1[2], a0);
            a0 = __hfma2(w7, x1[3], a0);
            const float2 f0 = __half22float2(a0);
            acc[bi] = fmaf(f0.x + f0.y, sc.x, acc[bi]);
        }
    }

    {
        const __half2 w0 = decode_fp4x2_to_h2_sm120(bytes[8]);
        const __half2 w1 = decode_fp4x2_to_h2_sm120(bytes[9]);
        const __half2 w2 = decode_fp4x2_to_h2_sm120(bytes[10]);
        const __half2 w3 = decode_fp4x2_to_h2_sm120(bytes[11]);
        const __half2 w4 = decode_fp4x2_to_h2_sm120(bytes[12]);
        const __half2 w5 = decode_fp4x2_to_h2_sm120(bytes[13]);
        const __half2 w6 = decode_fp4x2_to_h2_sm120(bytes[14]);
        const __half2 w7 = decode_fp4x2_to_h2_sm120(bytes[15]);

        #pragma unroll
        for (int bi = 0; bi < B_CONST; ++bi) {
            const uint4 xr2 = s_x[bi][idx2];
            const uint4 xr3 = s_x[bi][idx3];
            const __half2* x2 = reinterpret_cast<const __half2*>(&xr2);
            const __half2* x3 = reinterpret_cast<const __half2*>(&xr3);
            __half2 a1 = __hmul2(w0, x2[0]);
            a1 = __hfma2(w1, x2[1], a1);
            a1 = __hfma2(w2, x2[2], a1);
            a1 = __hfma2(w3, x2[3], a1);
            a1 = __hfma2(w4, x3[0], a1);
            a1 = __hfma2(w5, x3[1], a1);
            a1 = __hfma2(w6, x3[2], a1);
            a1 = __hfma2(w7, x3[3], a1);
            const float2 f1 = __half22float2(a1);
            acc[bi] = fmaf(f1.x + f1.y, sc.y, acc[bi]);
        }
    }
}

template <int B_CONST, int S_B>
__device__ __forceinline__ void gemv_nvfp4_fp16x_constb_impl_smem_vals(
    const uint8_t* __restrict__ W_u8,
    const uint8_t* __restrict__ W_scale,
    float tensor_scale,
    const __half* __restrict__ X_fp16,
    int N,
    int K,
    int row,
    int tid,
    int lane,
    uint4 (&s_x)[S_B][256],
    float (&out_vals)[B_CONST]
) {
    const int scales_per_row = K >> 4;
    const uint4* w_row = (row < N) ? reinterpret_cast<const uint4*>(W_u8 + (size_t)row * (K >> 1)) : nullptr;
    const uint16_t* s_row = (row < N) ? reinterpret_cast<const uint16_t*>(W_scale + (size_t)row * scales_per_row) : nullptr;

    float acc[B_CONST];
    #pragma unroll
    for (int bi = 0; bi < B_CONST; ++bi) acc[bi] = 0.0f;

    if (K == 2048) {
        const int u0 = tid;
        const int u1 = tid + 128;
        const int s0 = smem_x_swiz_u4_sm120(u0 >> 2, u0 & 3);
        const int s1 = smem_x_swiz_u4_sm120(u1 >> 2, u1 & 3);
        #pragma unroll
        for (int bi = 0; bi < B_CONST; ++bi) {
            const uint4* x_u4 = reinterpret_cast<const uint4*>(X_fp16 + (size_t)bi * 2048);
            s_x[bi][s0] = x_u4[u0];
            s_x[bi][s1] = x_u4[u1];
        }
        __syncthreads();

        if (row < N) {
            const bool aligned_32 = ((reinterpret_cast<uintptr_t>(W_u8) & 31u) == 0u);
            if (aligned_32) {
                const uint4x2_sm120 raw2 = ld_cs_u8_v8_sm120(w_row + (lane << 1));
                const uint32_t sc_u32 = ld_cs_u32_sm120(reinterpret_cast<const uint32_t*>(s_row) + lane);
                gemv_nvfp4_fp16x_accum32_smem_constb<B_CONST, S_B>(
                    raw2.lo, static_cast<uint16_t>(sc_u32 & 0xFFFFu), s_x, lane << 1, acc
                );
                gemv_nvfp4_fp16x_accum32_smem_constb<B_CONST, S_B>(
                    raw2.hi, static_cast<uint16_t>(sc_u32 >> 16), s_x, (lane << 1) + 1, acc
                );
            } else {
                const uint4 raw0 = ld_cs_u4_sm120(w_row + lane);
                const uint4 raw1 = ld_cs_u4_sm120(w_row + lane + 32);
                const uint16_t sc_raw0 = ld_cs_u16_sm120(s_row + lane);
                const uint16_t sc_raw1 = ld_cs_u16_sm120(s_row + lane + 32);

                gemv_nvfp4_fp16x_accum32_smem_constb<B_CONST, S_B>(raw0, sc_raw0, s_x, lane, acc);
                gemv_nvfp4_fp16x_accum32_smem_constb<B_CONST, S_B>(raw1, sc_raw1, s_x, lane + 32, acc);
            }
        }
        __syncthreads();
    } else {
        const bool aligned_32 = ((reinterpret_cast<uintptr_t>(W_u8) & 31u) == 0u) && ((K & 63) == 0);
        for (int k0 = 0; k0 < K; k0 += 2048) {
            const int tile_k = min(2048, K - k0);
            const int tile_u4 = tile_k >> 3;
            const int tile_vec = tile_k >> 5;
            const int vec_base = k0 >> 5;

            #pragma unroll
            for (int bi = 0; bi < B_CONST; ++bi) {
                const uint4* x_u4 = reinterpret_cast<const uint4*>(X_fp16 + (size_t)bi * K + k0);
                for (int u = tid; u < tile_u4; u += 128) {
                    s_x[bi][smem_x_swiz_u4_sm120(u >> 2, u & 3)] = x_u4[u];
                }
            }
            __syncthreads();

            if (row < N) {
                if (aligned_32 && ((tile_vec & 1) == 0)) {
                    const int tile_vec2 = tile_vec >> 1;
                    const uint32_t* s_tile_u32 =
                        reinterpret_cast<const uint32_t*>(s_row + vec_base);
                    #pragma unroll 1
                    for (int c2 = lane; c2 < tile_vec2; c2 += 32) {
                        const uint4x2_sm120 raw2 = ld_cs_u8_v8_sm120(w_row + vec_base + (c2 << 1));
                        const uint32_t sc_u32 = ld_cs_u32_sm120(s_tile_u32 + c2);
                        gemv_nvfp4_fp16x_accum32_smem_constb<B_CONST, S_B>(
                            raw2.lo, static_cast<uint16_t>(sc_u32 & 0xFFFFu), s_x, c2 << 1, acc
                        );
                        gemv_nvfp4_fp16x_accum32_smem_constb<B_CONST, S_B>(
                            raw2.hi, static_cast<uint16_t>(sc_u32 >> 16), s_x, (c2 << 1) + 1, acc
                        );
                    }
                } else {
                    #pragma unroll 1
                    for (int c = lane; c < tile_vec; c += 32) {
                        const uint4 raw = ld_cs_u4_sm120(w_row + vec_base + c);
                        const uint16_t sc_raw = ld_cs_u16_sm120(s_row + vec_base + c);
                        gemv_nvfp4_fp16x_accum32_smem_constb<B_CONST, S_B>(raw, sc_raw, s_x, c, acc);
                    }
                }
            }
            __syncthreads();
        }
    }

    if (row < N) {
        #pragma unroll
        for (int bi = 0; bi < B_CONST; ++bi) {
            out_vals[bi] = warp_reduce_sum(acc[bi]) * tensor_scale;
        }
    }
}

template <int B_CONST, int S_B>
__device__ __forceinline__ void gemv_nvfp4_fp16x_constb_impl_smem(
    const uint8_t* __restrict__ W_u8,
    const uint8_t* __restrict__ W_scale,
    float tensor_scale,
    const __half* __restrict__ X_fp16,
    float* __restrict__ Y,
    int N,
    int K,
    int row,
    int tid,
    int lane,
    uint4 (&s_x)[S_B][256]
) {
    float vals[B_CONST];
    gemv_nvfp4_fp16x_constb_impl_smem_vals<B_CONST, S_B>(
        W_u8, W_scale, tensor_scale, X_fp16, N, K, row, tid, lane, s_x, vals
    );
    if (row < N && lane == 0) {
        #pragma unroll
        for (int bi = 0; bi < B_CONST; ++bi) {
            Y[(size_t)bi * N + row] = vals[bi];
        }
    }
}

template <int B_CONST, int S_B>
__device__ __forceinline__ void gemv_nvfp4_fp16x_constb_impl_smem_vals_prefetched(
    const uint8_t* __restrict__ W_u8,
    const uint8_t* __restrict__ W_scale,
    float tensor_scale,
    const __half* __restrict__ X_fp16,
    int N,
    int K,
    int row,
    int tid,
    int lane,
    uint4 (&s_x)[S_B][256],
    const Nvfp4K0PrefetchSm120& pre,
    float (&out_vals)[B_CONST]
) {
    const int scales_per_row = K >> 4;
    const uint4* w_row = (row < N) ? reinterpret_cast<const uint4*>(W_u8 + (size_t)row * (K >> 1)) : nullptr;
    const uint16_t* s_row = (row < N) ? reinterpret_cast<const uint16_t*>(W_scale + (size_t)row * scales_per_row) : nullptr;

    float acc[B_CONST];
    #pragma unroll
    for (int bi = 0; bi < B_CONST; ++bi) acc[bi] = 0.0f;

    {
        const int tile_k = min(2048, K);
        const int tile_u4 = tile_k >> 3;
        const int tile_vec = tile_k >> 5;
        if (tile_k == 2048) {
            const int u0 = tid;
            const int u1 = tid + 128;
            const int s0 = smem_x_swiz_u4_sm120(u0 >> 2, u0 & 3);
            const int s1 = smem_x_swiz_u4_sm120(u1 >> 2, u1 & 3);
            #pragma unroll
            for (int bi = 0; bi < B_CONST; ++bi) {
                const uint4* x_u4 = reinterpret_cast<const uint4*>(X_fp16 + (size_t)bi * K);
                s_x[bi][s0] = x_u4[u0];
                s_x[bi][s1] = x_u4[u1];
            }
        } else {
            #pragma unroll
            for (int bi = 0; bi < B_CONST; ++bi) {
                const uint4* x_u4 = reinterpret_cast<const uint4*>(X_fp16 + (size_t)bi * K);
                for (int u = tid; u < tile_u4; u += 128) {
                    s_x[bi][smem_x_swiz_u4_sm120(u >> 2, u & 3)] = x_u4[u];
                }
            }
        }
        __syncthreads();

        if (row < N) {
            if (pre.aligned_32) {
                const int tile_vec2 = tile_vec >> 1;
                if (lane < tile_vec2) {
                    gemv_nvfp4_fp16x_accum32_smem_constb<B_CONST, S_B>(
                        pre.w.lo, static_cast<uint16_t>(pre.sc & 0xFFFFu), s_x, lane << 1, acc
                    );
                    gemv_nvfp4_fp16x_accum32_smem_constb<B_CONST, S_B>(
                        pre.w.hi, static_cast<uint16_t>(pre.sc >> 16), s_x, (lane << 1) + 1, acc
                    );
                }
            } else {
                if (lane < tile_vec) {
                    gemv_nvfp4_fp16x_accum32_smem_constb<B_CONST, S_B>(
                        pre.w.lo, static_cast<uint16_t>(pre.sc & 0xFFFFu), s_x, lane, acc
                    );
                    if (lane + 32 < tile_vec) {
                        gemv_nvfp4_fp16x_accum32_smem_constb<B_CONST, S_B>(
                            pre.w.hi, static_cast<uint16_t>(pre.sc >> 16), s_x, lane + 32, acc
                        );
                    }
                }
            }
        }
    }

    if (K > 2048) {
        __syncthreads();
        for (int k0 = 2048; k0 < K; k0 += 2048) {
            const int tile_k = min(2048, K - k0);
            const int tile_u4 = tile_k >> 3;
            const int tile_vec = tile_k >> 5;
            const int vec_base = k0 >> 5;

            #pragma unroll
            for (int bi = 0; bi < B_CONST; ++bi) {
                const uint4* x_u4 = reinterpret_cast<const uint4*>(X_fp16 + (size_t)bi * K + k0);
                for (int u = tid; u < tile_u4; u += 128) {
                    s_x[bi][smem_x_swiz_u4_sm120(u >> 2, u & 3)] = x_u4[u];
                }
            }
            __syncthreads();

            if (row < N) {
                if (pre.aligned_32 && ((tile_vec & 1) == 0)) {
                    const int tile_vec2 = tile_vec >> 1;
                    const uint32_t* s_tile_u32 =
                        reinterpret_cast<const uint32_t*>(s_row + vec_base);
                    #pragma unroll 1
                    for (int c2 = lane; c2 < tile_vec2; c2 += 32) {
                        const uint4x2_sm120 raw2 = ld_cs_u8_v8_sm120(w_row + vec_base + (c2 << 1));
                        const uint32_t sc_u32 = ld_cs_u32_sm120(s_tile_u32 + c2);
                        gemv_nvfp4_fp16x_accum32_smem_constb<B_CONST, S_B>(
                            raw2.lo, static_cast<uint16_t>(sc_u32 & 0xFFFFu), s_x, c2 << 1, acc
                        );
                        gemv_nvfp4_fp16x_accum32_smem_constb<B_CONST, S_B>(
                            raw2.hi, static_cast<uint16_t>(sc_u32 >> 16), s_x, (c2 << 1) + 1, acc
                        );
                    }
                } else {
                    #pragma unroll 1
                    for (int c = lane; c < tile_vec; c += 32) {
                        const uint4 raw = ld_cs_u4_sm120(w_row + vec_base + c);
                        const uint16_t sc_raw = ld_cs_u16_sm120(s_row + vec_base + c);
                        gemv_nvfp4_fp16x_accum32_smem_constb<B_CONST, S_B>(raw, sc_raw, s_x, c, acc);
                    }
                }
            }
            if (k0 + 2048 < K) {
                __syncthreads();
            }
        }
    }

    if (row < N) {
        #pragma unroll
        for (int bi = 0; bi < B_CONST; ++bi) {
            out_vals[bi] = warp_reduce_sum(acc[bi]) * tensor_scale;
        }
    }
}

template <int B_CONST, int S_B>
__device__ __forceinline__ void gemv_nvfp4_fp16x_constb_impl_smem_prefetched(
    const uint8_t* __restrict__ W_u8,
    const uint8_t* __restrict__ W_scale,
    float tensor_scale,
    const __half* __restrict__ X_fp16,
    float* __restrict__ Y,
    int N,
    int K,
    int row,
    int tid,
    int lane,
    uint4 (&s_x)[S_B][256],
    const Nvfp4K0PrefetchSm120& pre
) {
    float vals[B_CONST];
    gemv_nvfp4_fp16x_constb_impl_smem_vals_prefetched<B_CONST, S_B>(
        W_u8, W_scale, tensor_scale, X_fp16, N, K, row, tid, lane, s_x, pre, vals
    );
    if (row < N && lane == 0) {
        #pragma unroll
        for (int bi = 0; bi < B_CONST; ++bi) {
            Y[(size_t)bi * N + row] = vals[bi];
        }
    }
}

template <int S_B>
__device__ __forceinline__ void gemv_nvfp4_fp16x_dispatch_b_sm120(
    const uint8_t* __restrict__ W_u8,
    const uint8_t* __restrict__ W_scale,
    float tensor_scale,
    const __half* __restrict__ X_fp16,
    float* __restrict__ Y,
    int N,
    int K,
    int B,
    int row,
    int tid,
    int lane,
    uint4 (&s_x)[S_B][256]
) {
    for (int b0 = 0; b0 < B; b0 += 4) {
        const int tile = min(4, B - b0);
        const __half* x_tile = X_fp16 + (size_t)b0 * K;
        float* y_tile = Y + (size_t)b0 * N;
        if (tile == 1) {
            gemv_nvfp4_fp16x_constb_impl<1>(W_u8, W_scale, tensor_scale, x_tile, y_tile, N, K, row, lane);
        } else if (tile == 2) {
            gemv_nvfp4_fp16x_constb_impl<2>(W_u8, W_scale, tensor_scale, x_tile, y_tile, N, K, row, lane);
        } else if (tile == 3) {
            gemv_nvfp4_fp16x_constb_impl_smem<3, S_B>(W_u8, W_scale, tensor_scale, x_tile, y_tile, N, K, row, tid, lane, s_x);
        } else {
            gemv_nvfp4_fp16x_constb_impl_smem<4, S_B>(W_u8, W_scale, tensor_scale, x_tile, y_tile, N, K, row, tid, lane, s_x);
        }
    }
}

template <int B_CONST>
__device__ __forceinline__ void gemv_bf16_1row_block128_constb(
    const __nv_bfloat16* __restrict__ W,
    const float* __restrict__ X_f32,
    float* __restrict__ Y,
    int N,
    int K,
    int row,
    int tid,
    float (&s_red)[4][4]
) {
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int k_vec = K >> 3;
    const uint4* w_row = reinterpret_cast<const uint4*>(W + (size_t)row * K);

    float acc[B_CONST];
    #pragma unroll
    for (int bi = 0; bi < B_CONST; ++bi) acc[bi] = 0.0f;

    for (int i = tid; i < k_vec; i += 128) {
        const uint4 raw = ld_cs_u4(w_row + i);
        const __nv_bfloat162* bf2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        const float2 w0 = __bfloat1622float2(bf2[0]);
        const float2 w1 = __bfloat1622float2(bf2[1]);
        const float2 w2 = __bfloat1622float2(bf2[2]);
        const float2 w3 = __bfloat1622float2(bf2[3]);
        const int k_base = i << 3;

        #pragma unroll
        for (int bi = 0; bi < B_CONST; ++bi) {
            const float* xb = X_f32 + (size_t)bi * K + k_base;
            const float4 x0 = *reinterpret_cast<const float4*>(xb);
            const float4 x1 = *reinterpret_cast<const float4*>(xb + 4);
            acc[bi] = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x0.z, fmaf(w1.y, x0.w, acc[bi]))));
            acc[bi] = fmaf(w2.x, x1.x, fmaf(w2.y, x1.y, fmaf(w3.x, x1.z, fmaf(w3.y, x1.w, acc[bi]))));
        }
    }

    #pragma unroll
    for (int bi = 0; bi < B_CONST; ++bi) {
        const float ws = warp_reduce_sum(acc[bi]);
        if (lane == 0) s_red[bi][warp_id] = ws;
    }
    __syncthreads();

    if (tid < B_CONST) {
        Y[(size_t)tid * N + row] = s_red[tid][0] + s_red[tid][1] + s_red[tid][2] + s_red[tid][3];
    }
    __syncthreads();
}

__device__ __forceinline__ void gemv_bf16_1row_block128_dispatch(
    const __nv_bfloat16* __restrict__ W,
    const float* __restrict__ X_f32,
    float* __restrict__ Y,
    int N,
    int K,
    int B,
    int row,
    int tid,
    float (&s_red)[4][4]
) {
    for (int b0 = 0; b0 < B; b0 += 4) {
        const int tile = min(4, B - b0);
        const float* x_tile = X_f32 + (size_t)b0 * K;
        float* y_tile = Y + (size_t)b0 * N;
        if (tile == 1) {
            gemv_bf16_1row_block128_constb<1>(W, x_tile, y_tile, N, K, row, tid, s_red);
        } else if (tile == 2) {
            gemv_bf16_1row_block128_constb<2>(W, x_tile, y_tile, N, K, row, tid, s_red);
        } else if (tile == 3) {
            gemv_bf16_1row_block128_constb<3>(W, x_tile, y_tile, N, K, row, tid, s_red);
        } else {
            gemv_bf16_1row_block128_constb<4>(W, x_tile, y_tile, N, K, row, tid, s_red);
        }
    }
}

template <int B_CONST>
__device__ __forceinline__ void gdn_apply_conv1d_silu_lane0_sm120(
    const float (&qkv_vals)[B_CONST],
    const __nv_bfloat16* __restrict__ conv_w,
    float* __restrict__ conv_state,
    float* __restrict__ conv_ckpt_base,
    size_t conv_ckpt_slot_stride_elems,
    float* __restrict__ Y_qkv,
    int N_qkv,
    int row,
    int lane
) {
    if (lane != 0 || row >= N_qkv) return;
    const size_t st_off = (size_t)row * 3;
    const uint2 cw_raw = *reinterpret_cast<const uint2*>(conv_w + (size_t)row * 4);
    const __nv_bfloat162* cw2 = reinterpret_cast<const __nv_bfloat162*>(&cw_raw);
    const float2 w01 = __bfloat1622float2(cw2[0]);
    const float2 w23 = __bfloat1622float2(cw2[1]);
    float s0 = conv_state[st_off];
    float s1 = conv_state[st_off + 1];
    float s2 = conv_state[st_off + 2];

    #pragma unroll
    for (int t = 0; t < B_CONST; ++t) {
        const float cur = qkv_vals[t];
        const float y = fmaf(s0, w01.x, fmaf(s1, w01.y, fmaf(s2, w23.x, cur * w23.y)));
        s0 = s1;
        s1 = s2;
        s2 = cur;
        if (conv_ckpt_base != nullptr && t < B_CONST - 1) {
            float* ckpt = conv_ckpt_base + (size_t)t * conv_ckpt_slot_stride_elems + st_off;
            ckpt[0] = s0;
            ckpt[1] = s1;
            ckpt[2] = s2;
        }
        Y_qkv[(size_t)t * N_qkv + row] = silu_f(y);
    }

    conv_state[st_off]     = s0;
    conv_state[st_off + 1] = s1;
    conv_state[st_off + 2] = s2;
}

template <int B_CONST, int S_B>
__device__ __forceinline__ void gemv_bf16_1row_block128_constb_smem_prefetched(
    const __nv_bfloat16* __restrict__ W,
    const float* __restrict__ X_f32,
    float* __restrict__ Y,
    int N,
    int K,
    int row,
    int tid,
    float (&s_red)[S_B][4],
    const uint4& pre_bf16
) {
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int k_vec = K >> 3;
    const uint4* w_row = reinterpret_cast<const uint4*>(W + (size_t)row * K);

    float acc[B_CONST];
    #pragma unroll
    for (int bi = 0; bi < B_CONST; ++bi) acc[bi] = 0.0f;

    for (int i = tid; i < k_vec; i += 128) {
        const uint4 raw = (i == tid) ? pre_bf16 : ld_cs_u4_sm120(w_row + i);
        const __nv_bfloat162* bf2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        const float2 w0 = __bfloat1622float2(bf2[0]);
        const float2 w1 = __bfloat1622float2(bf2[1]);
        const float2 w2 = __bfloat1622float2(bf2[2]);
        const float2 w3 = __bfloat1622float2(bf2[3]);
        const int k_base = i << 3;

        #pragma unroll
        for (int bi = 0; bi < B_CONST; ++bi) {
            const float* xb = X_f32 + (size_t)bi * K + k_base;
            const float4 x0 = *reinterpret_cast<const float4*>(xb);
            const float4 x1 = *reinterpret_cast<const float4*>(xb + 4);
            acc[bi] = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x0.z, fmaf(w1.y, x0.w, acc[bi]))));
            acc[bi] = fmaf(w2.x, x1.x, fmaf(w2.y, x1.y, fmaf(w3.x, x1.z, fmaf(w3.y, x1.w, acc[bi]))));
        }
    }

    #pragma unroll
    for (int bi = 0; bi < B_CONST; ++bi) {
        const float ws = warp_reduce_sum(acc[bi]);
        if (lane == 0) s_red[bi][warp_id] = ws;
    }
    __syncthreads();

    if (tid < B_CONST) {
        Y[(size_t)tid * N + row] = s_red[tid][0] + s_red[tid][1] + s_red[tid][2] + s_red[tid][3];
    }
}

__device__ __forceinline__ float philox_u01_sm120(
    uint32_t seed_lo,
    uint32_t seed_hi,
    uint32_t step,
    uint32_t substream
) {
    uint32_t c0 = step;
    uint32_t c1 = substream;
    uint32_t c2 = 0u;
    uint32_t c3 = 0u;
    uint32_t k0 = seed_lo;
    uint32_t k1 = seed_hi;
    constexpr uint32_t M0 = 0xD2511F53u;
    constexpr uint32_t M1 = 0xCD9E8D57u;
    constexpr uint32_t W0 = 0x9E3779B9u;
    constexpr uint32_t W1 = 0xBB67AE85u;

    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        const uint32_t hi0 = __umulhi(M0, c0);
        const uint32_t lo0 = M0 * c0;
        const uint32_t hi1 = __umulhi(M1, c2);
        const uint32_t lo1 = M1 * c2;
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += W0;
        k1 += W1;
    }
    return static_cast<float>(c0 >> 8) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ void warp_topk_insert_sm120(
    float val,
    int32_t row,
    int eff_k,
    int lane,
    float& tk_v,
    int32_t& tk_i,
    float& cur_min,
    int& fill_cnt
) {
    if (isnan(val)) return;

    if (eff_k == 1) {
        if (lane == 0) {
            argmax_update_sm120(tk_v, tk_i, val, row);
        }
        return;
    }

    const float pos_inf = __int_as_float(0x7f800000);
    if (fill_cnt < eff_k) {
        if (lane == fill_cnt) {
            tk_v = val;
            tk_i = row;
        }
        ++fill_cnt;
        if (fill_cnt == eff_k) {
            float nm = (lane < eff_k) ? tk_v : pos_inf;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                nm = fminf(nm, __shfl_xor_sync(0xffffffffu, nm, off));
            }
            cur_min = nm;
        }
        return;
    }

    if (!(val >= cur_min)) return;

    float wv = (lane < eff_k) ? tk_v : pos_inf;
    int32_t wi = (lane < eff_k) ? tk_i : -1;
    int wl = lane;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, wv, off);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, wi, off);
        const int ol = __shfl_xor_sync(0xffffffffu, wl, off);
        if ((ov < wv) || (ov == wv && (oi > wi || (oi == wi && ol > wl)))) {
            wv = ov;
            wi = oi;
            wl = ol;
        }
    }
    if (val > wv || (val == wv && row < wi)) {
        if (lane == wl) {
            tk_v = val;
            tk_i = row;
        }
    }
    float nm = (lane < eff_k) ? tk_v : pos_inf;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        nm = fminf(nm, __shfl_xor_sync(0xffffffffu, nm, off));
    }
    cur_min = nm;
}

__device__ __forceinline__ void block_merge_warps_topk_sm120(
    float tk_v,
    int32_t tk_i,
    int eff_k,
    int top_k,
    int tid,
    int warp_id,
    int lane,
    int num_warps,
    int col_slot,
    bool need_trailing_sync,
    float (&s_sorted_v)[8][32],
    int32_t (&s_sorted_i)[8][32],
    float* out_vals,
    int32_t* out_ids
) {
    const float neg_inf = -__int_as_float(0x7f800000);
    float my_v = (lane < eff_k) ? tk_v : neg_inf;
    int32_t my_i = (lane < eff_k) ? tk_i : 0x7fffffff;

    if (eff_k == 1) {
        if (lane == 0) {
            s_sorted_v[warp_id][col_slot] = my_v;
            s_sorted_i[warp_id][col_slot] = my_i;
        }
        __syncthreads();
        if (tid < 32) {
            float bv = (tid < num_warps) ? s_sorted_v[tid][col_slot] : neg_inf;
            int32_t bi = (tid < num_warps) ? s_sorted_i[tid][col_slot] : 0x7fffffff;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, bv, off);
                const int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
                argmax_update_sm120(bv, bi, ov, oi);
            }
            if (tid == 0) {
                out_vals[0] = bv;
                out_ids[0] = (bi == 0x7fffffff) ? -1 : bi;
                for (int r = 1; r < top_k; ++r) {
                    out_vals[r] = neg_inf;
                    out_ids[r] = -1;
                }
            }
        }
        return;
    }

    #pragma unroll
    for (int k = 2; k <= 32; k <<= 1) {
        const bool dir_asc = ((lane & k) != 0);
        #pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, my_v, j);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, my_i, j);
            const bool lane_is_lo = ((lane & j) == 0);
            const bool other_better = (ov > my_v) || (ov == my_v && oi < my_i);
            const bool want_better = (lane_is_lo != dir_asc);
            if (want_better ? other_better : (!other_better && (ov != my_v || oi != my_i))) {
                my_v = ov;
                my_i = oi;
            }
        }
    }

    if (lane < eff_k) {
        s_sorted_v[warp_id][lane] = my_v;
        s_sorted_i[warp_id][lane] = my_i;
    }
    __syncthreads();

    if (tid < 32) {
        int cur = 0;
        float wv = (tid < num_warps) ? s_sorted_v[tid][0] : neg_inf;
        int32_t wi = (tid < num_warps) ? s_sorted_i[tid][0] : 0x7fffffff;
        for (int r = 0; r < eff_k; ++r) {
            float bv = wv;
            int32_t bi = wi;
            int bw = tid;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, bv, off);
                const int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
                const int ow = __shfl_down_sync(0xffffffffu, bw, off);
                if ((ov > bv) || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                    bw = ow;
                }
            }
            const int win_w = __shfl_sync(0xffffffffu, bw, 0);
            if (tid == 0) {
                out_vals[r] = bv;
                out_ids[r] = (bi == 0x7fffffff) ? -1 : bi;
            }
            if (tid == win_w) {
                ++cur;
                if (cur < eff_k) {
                    wv = s_sorted_v[tid][cur];
                    wi = s_sorted_i[tid][cur];
                } else {
                    wv = neg_inf;
                    wi = 0x7fffffff;
                }
            }
        }
        if (tid == 0) {
            for (int r = eff_k; r < top_k; ++r) {
                out_vals[r] = neg_inf;
                out_ids[r] = -1;
            }
        }
    }
    if (need_trailing_sync) {
        __syncthreads();
    }
}

__device__ __forceinline__ float dot16_h2_smem_sm120(
    __half2 w0, __half2 w1, __half2 w2, __half2 w3,
    __half2 w4, __half2 w5, __half2 w6, __half2 w7,
    const uint4* __restrict__ s_x_row,
    int s_lo,
    int s_hi,
    float sc,
    float acc
) {
    const uint4 xr0 = s_x_row[s_lo];
    const uint4 xr1 = s_x_row[s_hi];
    const __half2* x0 = reinterpret_cast<const __half2*>(&xr0);
    const __half2* x1 = reinterpret_cast<const __half2*>(&xr1);
    __half2 a = __hmul2(w0, x0[0]);
    a = __hfma2(w1, x0[1], a); a = __hfma2(w2, x0[2], a); a = __hfma2(w3, x0[3], a);
    a = __hfma2(w4, x1[0], a); a = __hfma2(w5, x1[1], a); a = __hfma2(w6, x1[2], a);
    a = __hfma2(w7, x1[3], a);
    const float2 f = __half22float2(a);
    return fmaf(f.x + f.y, sc, acc);
}

__device__ __forceinline__ void stoch_head_v13_sm120(
    const float* __restrict__ p_vals, const int32_t* __restrict__ p_ids,
    int p, int cur, int num_partials, int partial_top_k, float& v, int32_t& id
) {
    v = -__int_as_float(0x7f800000);
    id = 0x7fffffff;
    if (p < num_partials && cur < partial_top_k) {
        const size_t off = (size_t)p * partial_top_k + cur;
        const int32_t cid = p_ids[off];
        const float cv = p_vals[off];
        if (cid >= 0 && cid != 0x7fffffff && isfinite(cv)) {
            v = cv;
            id = cid;
        }
    }
}

__device__ __forceinline__ void stoch_pick_v13_sm120(
    float& bv, int32_t& bi, int& bq, float v, int32_t id, int q
) {
    if ((v > bv) || (v == bv && id < bi)) {
        bv = v;
        bi = id;
        bq = q;
    }
}

__device__ __forceinline__ float gdn_shift_conv_silu_v13_sm120(
    const float* st, const __nv_bfloat16* __restrict__ conv_w,
    int ch, float x0, float& s1, float& s2
) {
    const float* r = st + (size_t)ch * 3;
    const float s0 = r[0];
    s1 = r[1];
    s2 = r[2];
    const uint2 cw_raw = *reinterpret_cast<const uint2*>(conv_w + (size_t)ch * 4);
    const __nv_bfloat162* cw2 = reinterpret_cast<const __nv_bfloat162*>(&cw_raw);
    const float2 w01 = __bfloat1622float2(cw2[0]);
    const float2 w23 = __bfloat1622float2(cw2[1]);
    return silu_f(fmaf(s0, w01.x, fmaf(s1, w01.y, fmaf(s2, w23.x, x0 * w23.y))));
}

__device__ __forceinline__ void v9p_pdl_wait_primary() {
#if defined(QWEN4_ENABLE_PDL) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900) && (__CUDA_ARCH__ != 1210)
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void v9p_pdl_launch_dependents() {
#if defined(QWEN4_ENABLE_PDL) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900) && (__CUDA_ARCH__ != 1210)
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

__device__ __forceinline__ bool v9p_elect_one() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint32_t pred = 0;
    asm volatile(
        "{\n"
        "  .reg .pred p;\n"
        "  elect.sync _|p, 0xffffffff;\n"
        "  selp.u32 %0, 1, 0, p;\n"
        "}\n"
        : "=r"(pred)
    );
    return pred != 0;
#else
    return (threadIdx.x & 31) == 0;
#endif
}

__device__ __forceinline__ float v9p_silu_f(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float v9p_sigmoid_f(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float v9p_warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float v9p_warp_reduce_sum_all(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float v9p_decode_e2m1_reg(uint32_t nib) {
    uint32_t sign = (nib & 8u) << 28;
    uint32_t mag = nib & 7u;
    uint32_t f_bits = (mag >= 2u)
        ? (((126u + (mag >> 1)) << 23) | ((mag & 1u) << 22))
        : (mag * 0x3F000000u);
    return __uint_as_float(sign | f_bits);
}

__device__ __forceinline__ __half2 v9p_decode_fp4x2_to_h2(uint8_t byte) {
#if !defined(QWEN4_FP4_USE_REG_DECODE) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    return __half2(__nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)byte, __NV_E2M1));
#else
    return __floats2half2_rn(v9p_decode_e2m1_reg(byte & 0xFu), v9p_decode_e2m1_reg(byte >> 4));
#endif
}

__device__ __forceinline__ float2 v9p_fp8x2_to_f2(uint16_t pair) {
    __half2 h = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)pair, __NV_E4M3));
    return __half22float2(h);
}

__device__ __forceinline__ __half v9p_fp8_to_half(uint8_t b) {
    return __half(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)b, __NV_E4M3));
}

__device__ __forceinline__ uint32_t v9p_pack_h2_u32(__half2 h) {
    uint32_t u;
    asm("mov.b32 %0, %1;" : "=r"(u) : "r"(*reinterpret_cast<const uint32_t*>(&h)));
    return u;
}

__device__ __forceinline__ uint32_t v9p_pack_bf2_u32(__nv_bfloat162 b) {
    uint32_t u;
    asm("mov.b32 %0, %1;" : "=r"(u) : "r"(*reinterpret_cast<const uint32_t*>(&b)));
    return u;
}

__device__ __forceinline__ uint32_t v9p_pack_2bf_u32(__nv_bfloat16 lo, __nv_bfloat16 hi) {
    __nv_bfloat162 p(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&p);
}

__device__ __forceinline__ void v9p_mma_m16n8k16_f16(
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float& d0, float& d1, float& d2, float& d3
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ void v9p_mma_m16n8k16_bf16(
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float& d0, float& d1, float& d2, float& d3
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ void v9p_cp_async_ca_16(void* smem_dst, const void* gmem_src, uint32_t src_bytes) {
    const uint32_t dst = (uint32_t)__cvta_generic_to_shared(smem_dst);
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 16, %2;"
        :: "r"(dst), "l"(gmem_src), "r"(src_bytes) : "memory"
    );
}

__device__ __forceinline__ uint64_t v9p_make_evict_first_policy() {
    uint64_t policy;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
    return policy;
}

__device__ __forceinline__ void v9p_cp_async_cg_16_evict_first(void* smem_dst, const void* gmem_src, uint64_t policy) {
    const uint32_t dst = (uint32_t)__cvta_generic_to_shared(smem_dst);
    asm volatile(
        "cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;"
        :: "r"(dst), "l"(gmem_src), "l"(policy) : "memory"
    );
}

__device__ __forceinline__ void v9p_cp_async_ca_16_evict_first(void* smem_dst, const void* gmem_src, uint64_t policy) {
    const uint32_t dst = (uint32_t)__cvta_generic_to_shared(smem_dst);
    asm volatile(
        "cp.async.ca.shared.global.L2::cache_hint [%0], [%1], 16, %2;"
        :: "r"(dst), "l"(gmem_src), "l"(policy) : "memory"
    );
}

__device__ __forceinline__ void v9p_tma_mbarrier_init_sm120(uint64_t* mbar, uint32_t count) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(addr), "r"(count) : "memory");
#else
    (void)mbar;
    (void)count;
#endif
}

__device__ __forceinline__ void v9p_tma_mbarrier_expect_tx_sm120(uint64_t* mbar, uint32_t bytes) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(addr), "r"(bytes) : "memory");
#else
    (void)mbar;
    (void)bytes;
#endif
}

__device__ __forceinline__ void v9p_tma_cp_async_bulk_1d_sm120(
    void* smem_dst, const void* gmem_src, uint32_t bytes, uint64_t* mbar
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    const uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile(
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
        :: "r"(dst), "l"(gmem_src), "r"(bytes), "r"(mb) : "memory"
    );
#else
    (void)smem_dst;
    (void)gmem_src;
    (void)bytes;
    (void)mbar;
#endif
}

__device__ __forceinline__ void v9p_tma_mbarrier_wait_parity_sm120(uint64_t* mbar, uint32_t phase) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    const uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        "L_TMA_WAIT_%=:\n\t"
        "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n\t"
        "@!p bra L_TMA_WAIT_%=;\n\t"
        "}\n\t"
        :: "r"(mb), "r"(phase) : "memory"
    );
#else
    (void)mbar;
    (void)phase;
    __syncthreads();
#endif
}

__device__ __forceinline__ void v9p_cp_async_cg_16_zfill_evict_first(
    void* smem_dst, const void* gmem_src, uint32_t src_bytes, uint64_t policy
) {
    const uint32_t dst = (uint32_t)__cvta_generic_to_shared(smem_dst);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    asm volatile(
        "cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;"
        :: "r"(dst), "l"(gmem_src), "r"(src_bytes), "l"(policy) : "memory"
    );
#else
    asm volatile(
        "cp.async.ca.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;"
        :: "r"(dst), "l"(gmem_src), "r"(src_bytes), "l"(policy) : "memory"
    );
#endif
}

__device__ __forceinline__ int v9p_swz_bf16(int row, int col) {
    return col ^ ((row & 7) << 3);
}
__device__ __forceinline__ int v9p_swz_f32_m(int row, int col) {
    return col ^ ((row & 7) << 2);
}
__device__ __forceinline__ int v9p_swz_f32_s(int ki, int dv) {
    return dv ^ ((ki & 15) << 1);
}

__device__ __forceinline__ void v9p_cp_async_ca_4_evict_first(void* smem_dst, const void* gmem_src, uint64_t policy) {
    const uint32_t dst = (uint32_t)__cvta_generic_to_shared(smem_dst);
    asm volatile(
        "cp.async.ca.shared.global.L2::cache_hint [%0], [%1], 4, %2;"
        :: "r"(dst), "l"(gmem_src), "l"(policy) : "memory"
    );
}

__device__ __forceinline__ void v9p_cp_async_commit() {
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template <int N>
__device__ __forceinline__ void v9p_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
}

__device__ __forceinline__ float2 bf16x2_bits_to_f2_v15_sm120(uint32_t u) {
    return make_float2(__uint_as_float(u << 16), __uint_as_float(u & 0xffff0000u));
}

static __constant__ double kDflash2InvFreq64[64] = {
    1.00000000000000000e+00, 7.77365030238775789e-01, 6.04296390238132752e-01, 4.69758881670649220e-01,
    3.65174127254837666e-01, 2.83873596475875456e-01, 2.20673406908458991e-01, 1.71543789634287902e-01,
    1.33352143216332403e-01, 1.03663292843769808e-01, 8.05842187761481588e-02, 6.26433536656885587e-02,
    4.86967525165863183e-02, 3.78551524925862942e-02, 2.94272717620928173e-02, 2.28757320031839489e-02,
    1.77827941003892258e-02, 1.38237222735789964e-02, 1.07460782832131761e-02, 8.35362546957825643e-03,
    6.49381631576211038e-03, 5.04806571666746931e-03, 3.92418975848453540e-03, 3.05052789026702582e-03,
    2.37137370566165582e-03, 1.84342299240910948e-03, 1.43301257023696225e-03, 1.11397385999480224e-03,
    8.65964323360065278e-04, 6.73170382414498350e-04, 5.23299114681494409e-04, 4.06794432108304523e-04,
    3.16227766016837831e-04, 2.45824406892019491e-04, 1.91095297497044048e-04, 1.48550801717277397e-04,
    1.15478198468945849e-04, 8.97687132447313817e-05, 6.97830584859865540e-05, 5.42469093701132573e-05,
    4.21696503428581885e-05, 3.27812115139345918e-05, 2.54829674797934506e-05, 1.98095677855033633e-05,
    1.53992652605949151e-05, 1.19708503049572880e-05, 9.30572040929699043e-06, 7.23394162736674305e-06,
    5.62341325190349290e-06, 4.37144481261108823e-06, 3.39820832894255588e-06, 2.64164832038609264e-06,
    2.05352502645714437e-06, 1.59633854428794284e-06, 1.24093776075171910e-06, 9.64661619911198082e-07,
    7.49894209332455742e-07, 5.82941534713606898e-07, 4.53158363760081899e-07, 3.52269465147309970e-07,
    2.73841963426435769e-07, 2.12875166179637211e-07, 1.65481709994317977e-07, 1.28639694493697462e-07,
};

__device__ __forceinline__ uint4 lds_u4_volatile_v15_sm120(const uint4* p) {
    uint4 v;
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("ld.volatile.shared.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "r"(addr));
    return v;
}

struct Fp4GroupH2V15 {
    __half2 w[8];
};

__device__ __forceinline__ Fp4GroupH2V15 decode_fp4_group_h2_v15_sm120(uint32_t w_lo, uint32_t w_hi) {
    Fp4GroupH2V15 g;
    g.w[0] = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(w_lo));
    g.w[1] = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(w_lo >> 8));
    g.w[2] = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(w_lo >> 16));
    g.w[3] = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(w_lo >> 24));
    g.w[4] = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(w_hi));
    g.w[5] = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(w_hi >> 8));
    g.w[6] = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(w_hi >> 16));
    g.w[7] = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(w_hi >> 24));
    return g;
}

__device__ __forceinline__ float dot16_pre_h2_v15_sm120(const Fp4GroupH2V15& g, const uint4& xr0, const uint4& xr1) {
    const __half2* x0 = reinterpret_cast<const __half2*>(&xr0);
    const __half2* x1 = reinterpret_cast<const __half2*>(&xr1);
    __half2 a = __hmul2(g.w[0], x0[0]);
    a = __hfma2(g.w[1], x0[1], a);
    a = __hfma2(g.w[2], x0[2], a);
    a = __hfma2(g.w[3], x0[3], a);
    a = __hfma2(g.w[4], x1[0], a);
    a = __hfma2(g.w[5], x1[1], a);
    a = __hfma2(g.w[6], x1[2], a);
    a = __hfma2(g.w[7], x1[3], a);
    const float2 f = __half22float2(a);
    return f.x + f.y;
}

__device__ __forceinline__ void mma_m16n8k16_f16_v17_sm120(
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1,
    float& d0, float& d1, float& d2, float& d3
) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %10, %10, %10};"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(0.0f));
}

__device__ __forceinline__ void mma_m16n8k16_bf16_v17_sm120(
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1, float (&acc)[4]
) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t fp4x2_to_h2_bits_v17_sm120(uint32_t byte) {
    const __half2_raw r = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(byte & 0xFFu));
    return static_cast<uint32_t>(r.x) | (static_cast<uint32_t>(r.y) << 16);
}

__device__ __forceinline__ uint32_t fp8x2_to_bf16x2_bits_v17_sm120(uint32_t pair) {
    const float2 f = fp8x2_to_f2(static_cast<uint16_t>(pair & 0xFFFFu));
    const __nv_bfloat162_raw r = __floats2bfloat162_rn(f.x, f.y);
    return static_cast<uint32_t>(r.x) | (static_cast<uint32_t>(r.y) << 16);
}

struct Nvfp4TcStreamV17Sm120 {
    const uint4* w_ptr;
    const uint32_t* s_ptr;
    uint4 wv;
    uint32_t sv;
};

__device__ __forceinline__ uint32_t ld_evict_last_u32_v18_sm120(const uint32_t* ptr) {
    uint32_t v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    const uint64_t pol = createpolicy_l2_evict_last_sm120();
    asm volatile("ld.global.nc.L2::cache_hint.u32 %0, [%1], %2;" : "=r"(v) : "l"(ptr), "l"(pol));
#else
    v = *ptr;
#endif
    return v;
}

__device__ __forceinline__ uint4 ld_evict_last_u4_v18_sm120(const uint4* ptr) {
    uint4 v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    const uint64_t pol = createpolicy_l2_evict_last_sm120();
    asm volatile(
        "ld.global.nc.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr), "l"(pol)
    );
#else
    v = *ptr;
#endif
    return v;
}

#ifndef QWEN4_LD_L2_256B_DEFINED
#define QWEN4_LD_L2_256B_DEFINED 1
__device__ __forceinline__ uint4 ld_l2_256b_u4_sm120(const uint4* ptr) {
    uint4 v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr)
    );
#else
    v = __ldg(ptr);
#endif
    return v;
}
#endif

template <bool kEvictLast = false>
__device__ __forceinline__ void nvfp4_tc_load_chunk_v17_sm120(Nvfp4TcStreamV17Sm120& s, int c) {
    if (kEvictLast) {
        s.wv = ld_evict_last_u4_v18_sm120(s.w_ptr + (c << 1));
        s.sv = (s.s_ptr != nullptr) ? ld_evict_last_u32_v18_sm120(s.s_ptr + c) : 0u;
    } else {
#ifdef QWEN4_WIDE_L2_SM120A
        s.wv = ld_l2_256b_u4_sm120(s.w_ptr + (c << 1));
        s.sv = (s.s_ptr != nullptr) ? __ldg(s.s_ptr + c) : 0u;
#else
        s.wv = ld_cs_u4_sm120(s.w_ptr + (c << 1));
        s.sv = (s.s_ptr != nullptr) ? ld_cs_u32_sm120(s.s_ptr + c) : 0u;
#endif
    }
}

__device__ __forceinline__ void nvfp4_tc_unpack_chunk_v17_sm120(
    uint4 wv, uint32_t sv, int lane,
    uint32_t& wl0, uint32_t& wl1, uint32_t& wh0, uint32_t& wh1,
    uint32_t& slo, uint32_t& shi
) {
    const int t = lane & 3;
    const int g0 = lane & ~3;
    const uint32_t m0 = __byte_perm(wv.x, wv.z, 0x5410u);
    const uint32_t m1 = __byte_perm(wv.y, wv.w, 0x5410u);
    const uint32_t m2 = __byte_perm(wv.x, wv.z, 0x7632u);
    const uint32_t m3 = __byte_perm(wv.y, wv.w, 0x7632u);
    const uint32_t s0 = __shfl_xor_sync(0xffffffffu, (t & 1) ? m0 : m1, 1);
    const uint32_t s1 = __shfl_xor_sync(0xffffffffu, (t & 1) ? m2 : m3, 1);
    const uint32_t a0 = (t & 1) ? s0 : m0;
    const uint32_t a1 = (t & 1) ? m1 : s0;
    const uint32_t a2 = (t & 1) ? s1 : m2;
    const uint32_t a3 = (t & 1) ? m3 : s1;
    const uint32_t q0 = __shfl_xor_sync(0xffffffffu, (t & 2) ? a0 : a2, 2);
    const uint32_t q1 = __shfl_xor_sync(0xffffffffu, (t & 2) ? a1 : a3, 2);
    wl0 = (t & 2) ? q0 : a0;
    wl1 = (t & 2) ? q1 : a1;
    wh0 = (t & 2) ? a2 : q0;
    wh1 = (t & 2) ? a3 : q1;
    slo = __shfl_sync(0xffffffffu, sv, g0);
    shi = __shfl_sync(0xffffffffu, sv, g0 | 1);
}

__device__ __forceinline__ Nvfp4TcStreamV17Sm120 nvfp4_tc_begin_v17_sm120(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_scale,
    int N, int K, int row_base, int warp_id, int lane
) {
    const int g = lane >> 2;
    const int t = lane & 3;
    const int r_lo = min(row_base + g, N - 1);
    const int r_hi = min(row_base + g + 8, N - 1);
    const int r_w = (t & 2) ? r_hi : r_lo;
    Nvfp4TcStreamV17Sm120 s;
    s.w_ptr = reinterpret_cast<const uint4*>(W_u8 + (size_t)r_w * (size_t)(K >> 1)) + (t & 1);
    s.s_ptr = (t < 2)
        ? reinterpret_cast<const uint32_t*>(W_scale + (size_t)((t == 0) ? r_lo : r_hi) * (size_t)(K >> 4))
        : nullptr;
    if (warp_id < (K >> 6)) {
        nvfp4_tc_load_chunk_v17_sm120(s, warp_id);
    } else {
        s.wv = make_uint4(0u, 0u, 0u, 0u);
        s.sv = 0u;
    }
    return s;
}

template <bool kEvictLast = false, int kUnroll = 1>
__device__ __forceinline__ void nvfp4_tc_accum_v17_sm120(
    Nvfp4TcStreamV17Sm120& s, const __half* __restrict__ X, int x_stride, int K, int B,
    int warp_id, int lane, float (&acc)[4]
) {
    const int g = lane >> 2;
    const int t = lane & 3;
    const int o2 = ((t & 1) << 3) | ((t & 2) << 1);
    const bool tok = g < B;
    const __half* xg = X + (size_t)(tok ? g : 0) * (size_t)x_stride + o2;
    const int n_chunks = K >> 6;
    acc[0] = acc[1] = acc[2] = acc[3] = 0.0f;

    #pragma unroll kUnroll
    for (int c = warp_id; c < n_chunks; c += 4) {
        const uint4 wv = s.wv;
        const uint32_t sv = s.sv;
        if (c + 4 < n_chunks) nvfp4_tc_load_chunk_v17_sm120<kEvictLast>(s, c + 4);

        uint2 xv[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            xv[j] = tok ? *reinterpret_cast<const uint2*>(xg + (c << 6) + (j << 4)) : make_uint2(0u, 0u);
        }

        uint32_t wl0, wl1, wh0, wh1, slo, shi;
        nvfp4_tc_unpack_chunk_v17_sm120(wv, sv, lane, wl0, wl1, wh0, wh1, slo, shi);
        const float2 sl01 = fp8x2_to_f2(static_cast<uint16_t>(slo & 0xFFFFu));
        const float2 sl23 = fp8x2_to_f2(static_cast<uint16_t>(slo >> 16));
        const float2 sh01 = fp8x2_to_f2(static_cast<uint16_t>(shi & 0xFFFFu));
        const float2 sh23 = fp8x2_to_f2(static_cast<uint16_t>(shi >> 16));

        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t wl = ((j & 2) ? wl1 : wl0) >> ((j & 1) << 4);
            const uint32_t wh = ((j & 2) ? wh1 : wh0) >> ((j & 1) << 4);
            float d0, d1, d2, d3;
            mma_m16n8k16_f16_v17_sm120(
                fp4x2_to_h2_bits_v17_sm120(wl), fp4x2_to_h2_bits_v17_sm120(wh),
                fp4x2_to_h2_bits_v17_sm120(wl >> 8), fp4x2_to_h2_bits_v17_sm120(wh >> 8),
                xv[j].x, xv[j].y, d0, d1, d2, d3
            );
            const float sc_lo = (j == 0) ? sl01.x : (j == 1) ? sl01.y : (j == 2) ? sl23.x : sl23.y;
            const float sc_hi = (j == 0) ? sh01.x : (j == 1) ? sh01.y : (j == 2) ? sh23.x : sh23.y;
            acc[0] = fmaf(d0, sc_lo, acc[0]);
            acc[1] = fmaf(d1, sc_lo, acc[1]);
            acc[2] = fmaf(d2, sc_hi, acc[2]);
            acc[3] = fmaf(d3, sc_hi, acc[3]);
        }
    }
}

__device__ __forceinline__ void tc_tile_stash_v17_sm120(float (&s_red)[4][32][4], const float (&acc)[4], int tid) {
    *reinterpret_cast<float4*>(&s_red[tid >> 5][tid & 31][0]) = make_float4(acc[0], acc[1], acc[2], acc[3]);
}

__device__ __forceinline__ float tc_tile_sum_v17_sm120(const float (&s_red)[4][32][4], int l, int j) {
    return ((s_red[0][l][j] + s_red[1][l][j]) + s_red[2][l][j]) + s_red[3][l][j];
}

__device__ __forceinline__ void tc_tile_store_f32_v17_sm120(
    float (&s_red)[4][32][4], const float (&acc)[4], float* __restrict__ Y, float scale,
    int N, int B, int row_base, int tid
) {
    tc_tile_stash_v17_sm120(s_red, acc, tid);
    __syncthreads();
    const int l = tid >> 2;
    const int j = tid & 3;
    const int r = (l >> 2) + ((j >> 1) << 3);
    const int col = ((l & 3) << 1) | (j & 1);
    const int row = row_base + r;
    if (col < B && row < N) {
        Y[(size_t)col * N + row] = tc_tile_sum_v17_sm120(s_red, l, j) * scale;
    }
}

__device__ __forceinline__ void gemv_bf16_1row_b8_v17_sm120(
    const __nv_bfloat16* __restrict__ W,
    const float* __restrict__ X_f32,
    float* __restrict__ Y,
    int N,
    int K,
    int row,
    int tid,
    int B,
    float (&s_red)[8][4]
) {
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int k_vec = K >> 3;
    const uint4* w_row = reinterpret_cast<const uint4*>(W + (size_t)row * K);

    float acc[8];
    #pragma unroll
    for (int bi = 0; bi < 8; ++bi) acc[bi] = 0.0f;

    #pragma unroll 1
    for (int i = tid; i < k_vec; i += 128) {
        const uint4 raw = ld_cs_u4_sm120(w_row + i);
        const __nv_bfloat162* bf2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        const float2 w0 = __bfloat1622float2(bf2[0]);
        const float2 w1 = __bfloat1622float2(bf2[1]);
        const float2 w2 = __bfloat1622float2(bf2[2]);
        const float2 w3 = __bfloat1622float2(bf2[3]);
        const int k_base = i << 3;

        #pragma unroll
        for (int bi = 0; bi < 8; ++bi) {
            if (bi < B) {
                const float* xb = X_f32 + (size_t)bi * K + k_base;
                const float4 x0 = *reinterpret_cast<const float4*>(xb);
                const float4 x1 = *reinterpret_cast<const float4*>(xb + 4);
                acc[bi] = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x0.z, fmaf(w1.y, x0.w, acc[bi]))));
                acc[bi] = fmaf(w2.x, x1.x, fmaf(w2.y, x1.y, fmaf(w3.x, x1.z, fmaf(w3.y, x1.w, acc[bi]))));
            }
        }
    }

    #pragma unroll
    for (int bi = 0; bi < 8; ++bi) {
        if (bi < B) {
            const float ws = warp_reduce_sum(acc[bi]);
            if (lane == 0) s_red[bi][warp_id] = ws;
        }
    }
    __syncthreads();

    if (tid < B) {
        Y[(size_t)tid * N + row] = s_red[tid][0] + s_red[tid][1] + s_red[tid][2] + s_red[tid][3];
    }
}

__device__ __forceinline__ void bf16_hi_lo_bits_v18_sm120(float x0, float x1, uint32_t& hi, uint32_t& lo) {
    const __nv_bfloat162_raw h = __floats2bfloat162_rn(x0, x1);
    const float h0 = __uint_as_float(static_cast<uint32_t>(h.x) << 16);
    const float h1 = __uint_as_float(static_cast<uint32_t>(h.y) << 16);
    const __nv_bfloat162_raw r = __floats2bfloat162_rn(x0 - h0, x1 - h1);
    hi = static_cast<uint32_t>(h.x) | (static_cast<uint32_t>(h.y) << 16);
    lo = static_cast<uint32_t>(r.x) | (static_cast<uint32_t>(r.y) << 16);
}

__device__ __forceinline__ float tc_tile_at_v18_sm120(const float (&s_red)[4][32][4], int r, int tok) {
    return tc_tile_sum_v17_sm120(s_red, ((r & 7) << 2) | (tok >> 1), ((r >> 3) << 1) | (tok & 1));
}

__device__ __forceinline__ void lmhead_tile_topk_v18_sm120(
    float val, int32_t id, bool valid, int eff_k, int lane,
    float& tk_v, int32_t& tk_i, float& cur_min, int& fill_cnt
) {
    if (eff_k == 1) {
        float bv = valid ? val : -__int_as_float(0x7f800000);
        int32_t bi = valid ? id : 0x7fffffff;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, off);
            const int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
            argmax_update_sm120(bv, bi, ov, oi);
        }
        if (lane == 0) argmax_update_sm120(tk_v, tk_i, bv, bi);
        return;
    }
    uint32_t mask = __ballot_sync(0xffffffffu, valid && (fill_cnt < eff_k || val > cur_min));
    while (mask != 0u) {
        const int src = __ffs(mask) - 1;
        mask &= mask - 1u;
        const float cv = __shfl_sync(0xffffffffu, val, src);
        const int32_t ci = __shfl_sync(0xffffffffu, id, src);
        warp_topk_insert_sm120(cv, ci, eff_k, lane, tk_v, tk_i, cur_min, fill_cnt);
        if (fill_cnt == eff_k) mask &= __ballot_sync(0xffffffffu, val > cur_min);
    }
}

__device__ __forceinline__ void lmhead_write_topk_v18_sm120(
    float tk_v, int32_t tk_i, int eff_k, int top_k, int lane, int b,
    float* __restrict__ partial_vals, int32_t* __restrict__ partial_ids
) {
    const float neg_inf = -__int_as_float(0x7f800000);
    float my_v = (lane < eff_k) ? tk_v : neg_inf;
    int32_t my_i = (lane < eff_k) ? tk_i : 0x7fffffff;
    #pragma unroll
    for (int k = 2; k <= 32; k <<= 1) {
        const bool dir_asc = ((lane & k) != 0);
        #pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, my_v, j);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, my_i, j);
            const bool lane_is_lo = ((lane & j) == 0);
            const bool other_better = (ov > my_v) || (ov == my_v && oi < my_i);
            const bool want_better = (lane_is_lo != dir_asc);
            if (want_better ? other_better : (!other_better && (ov != my_v || oi != my_i))) {
                my_v = ov;
                my_i = oi;
            }
        }
    }
    const size_t base = ((size_t)b * gridDim.x + blockIdx.x) * (size_t)top_k;
    for (int r = lane; r < top_k; r += 32) {
        const bool live = r < eff_k;
        partial_vals[base + r] = live ? my_v : neg_inf;
        partial_ids[base + r] = (!live || my_i == 0x7fffffff) ? -1 : my_i;
    }
}

__device__ __forceinline__ void bf16_tc_hilo_rows_v19_sm120(
    const __nv_bfloat16* __restrict__ W,
    const float* __restrict__ X_f32,
    float* __restrict__ Y,
    int N,
    int K,
    int B,
    int row_base,
    int tid,
    float (&s_red)[4][32][4]
) {
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const __nv_bfloat16* w_lo = W + (size_t)min(row_base + g, N - 1) * K + (t << 4);
    const __nv_bfloat16* w_hi = W + (size_t)min(row_base + g + 8, N - 1) * K + (t << 4);
    const bool tok = g < B;
    const float* xg = X_f32 + (size_t)(tok ? g : 0) * K + (t << 4);
    const int n_chunks = K >> 6;
    pdl_wait_primary();

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll 1
    for (int c = warp_id; c < n_chunks; c += 4) {
        const uint4 wl0 = ld_cs_u4_sm120(reinterpret_cast<const uint4*>(w_lo + (c << 6)));
        const uint4 wl1 = ld_cs_u4_sm120(reinterpret_cast<const uint4*>(w_lo + (c << 6)) + 1);
        const uint4 wh0 = ld_cs_u4_sm120(reinterpret_cast<const uint4*>(w_hi + (c << 6)));
        const uint4 wh1 = ld_cs_u4_sm120(reinterpret_cast<const uint4*>(w_hi + (c << 6)) + 1);
        const uint32_t lq[8] = {wl0.x, wl0.y, wl0.z, wl0.w, wl1.x, wl1.y, wl1.z, wl1.w};
        const uint32_t hq[8] = {wh0.x, wh0.y, wh0.z, wh0.w, wh1.x, wh1.y, wh1.z, wh1.w};
        #pragma unroll
        for (int jj = 0; jj < 4; ++jj) {
            const float4 xv = tok ? reinterpret_cast<const float4*>(xg + (c << 6))[jj] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            uint32_t b0_hi, b0_lo, b1_hi, b1_lo;
            bf16_hi_lo_bits_v18_sm120(xv.x, xv.y, b0_hi, b0_lo);
            bf16_hi_lo_bits_v18_sm120(xv.z, xv.w, b1_hi, b1_lo);
            mma_m16n8k16_bf16_v17_sm120(lq[2 * jj], hq[2 * jj], lq[2 * jj + 1], hq[2 * jj + 1], b0_hi, b1_hi, acc);
            mma_m16n8k16_bf16_v17_sm120(lq[2 * jj], hq[2 * jj], lq[2 * jj + 1], hq[2 * jj + 1], b0_lo, b1_lo, acc);
        }
    }
    pdl_launch_dependents();
    tc_tile_store_f32_v17_sm120(s_red, acc, Y, 1.0f, N, B, row_base, tid);
}

__device__ __forceinline__ void lmhead_stash_v19_sm120(
    float tk_v, int32_t tk_i, int eff_k, int lane, float (&s_v)[32], int32_t (&s_i)[32]
) {
    s_v[lane] = (lane < eff_k) ? tk_v : -__int_as_float(0x7f800000);
    s_i[lane] = (lane < eff_k) ? tk_i : 0x7fffffff;
}

__device__ __forceinline__ void lmhead_sort_list_v19_sm120(float (&s_v)[32], int32_t (&s_i)[32], int lane) {
    float my_v = s_v[lane];
    int32_t my_i = s_i[lane];
    #pragma unroll
    for (int k = 2; k <= 32; k <<= 1) {
        const bool dir_asc = ((lane & k) != 0);
        #pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, my_v, j);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, my_i, j);
            const bool lane_is_lo = ((lane & j) == 0);
            const bool other_better = (ov > my_v) || (ov == my_v && oi < my_i);
            const bool want_better = (lane_is_lo != dir_asc);
            if (want_better ? other_better : (!other_better && (ov != my_v || oi != my_i))) {
                my_v = ov;
                my_i = oi;
            }
        }
    }
    s_v[lane] = my_v;
    s_i[lane] = my_i;
}

__device__ __forceinline__ void lmhead_warp_merge_v19_sm120(
    float (&s_v)[8][32], int32_t (&s_i)[8][32], int eff_k, int top_k, int lane, int num_warps,
    float* __restrict__ out_vals, int32_t* __restrict__ out_ids, bool sorted = false
) {
    const float neg_inf = -__int_as_float(0x7f800000);
    if (eff_k > 1 && !sorted) {
        #pragma unroll 1
        for (int w = 0; w < num_warps; ++w) lmhead_sort_list_v19_sm120(s_v[w], s_i[w], lane);
        __syncwarp();
    }
    int cur = 0;
    float wv = (lane < num_warps) ? s_v[lane][0] : neg_inf;
    int32_t wi = (lane < num_warps) ? s_i[lane][0] : 0x7fffffff;
    for (int r = 0; r < eff_k; ++r) {
        float bv = wv;
        int32_t bi = wi;
        int bw = lane;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, off);
            const int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
            const int ow = __shfl_down_sync(0xffffffffu, bw, off);
            if ((ov > bv) || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
                bw = ow;
            }
        }
        const int win_w = __shfl_sync(0xffffffffu, bw, 0);
        if (lane == 0) {
            out_vals[r] = bv;
            out_ids[r] = (bi == 0x7fffffff) ? -1 : bi;
        }
        if (lane == win_w && lane < num_warps) {
            ++cur;
            wv = (cur < eff_k) ? s_v[lane][cur] : neg_inf;
            wi = (cur < eff_k) ? s_i[lane][cur] : 0x7fffffff;
        }
    }
    for (int r = eff_k + lane; r < top_k; r += 32) {
        out_vals[r] = neg_inf;
        out_ids[r] = -1;
    }
}

#define V20_KV_STRIDE 264
#define V20_P_STRIDE 24

__device__ __forceinline__ void mma_m16n8k16_f16_acc_v20_sm120(
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1, float (&acc)[4]
) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t fp8x2_to_h2_bits_v20_sm120(uint32_t pair) {
    const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(pair & 0xffffu), __NV_E4M3);
    return static_cast<uint32_t>(h.x) | (static_cast<uint32_t>(h.y) << 16);
}

__device__ __forceinline__ uint32_t lds_u32_v20_sm120(const __half* p) {
    return *reinterpret_cast<const uint32_t*>(p);
}

__device__ __forceinline__ uint32_t pack_h2_v20_sm120(__half lo, __half hi) {
    return static_cast<uint32_t>(__half_as_ushort(lo)) | (static_cast<uint32_t>(__half_as_ushort(hi)) << 16);
}

__device__ __forceinline__ void kv_tile_ld_v20_sm120(
    const uint8_t* __restrict__ cache, int kp, int kp_end, int kvh, int tid, uint4& r0, uint4& r1
) {
    if (kp < kp_end) {
        const uint4* src = reinterpret_cast<const uint4*>(cache + ((size_t)kp * 2 + kvh) * 256 + ((tid & 7) << 5));
        r0 = __ldg(src);
        r1 = __ldg(src + 1);
    } else {
        r0 = make_uint4(0u, 0u, 0u, 0u);
        r1 = r0;
    }
}

__device__ __forceinline__ uint4 fp8x8_to_h8_v20_sm120(uint32_t lo, uint32_t hi) {
    return make_uint4(
        fp8x2_to_h2_bits_v20_sm120(lo), fp8x2_to_h2_bits_v20_sm120(lo >> 16),
        fp8x2_to_h2_bits_v20_sm120(hi), fp8x2_to_h2_bits_v20_sm120(hi >> 16)
    );
}

__device__ __forceinline__ void kv_tile_st_v20_sm120(__half* s_kv, int tid, const uint4& r0, const uint4& r1) {
    uint4* dst = reinterpret_cast<uint4*>(s_kv + (tid >> 3) * V20_KV_STRIDE + ((tid & 7) << 5));
    dst[0] = fp8x8_to_h8_v20_sm120(r0.x, r0.y);
    dst[1] = fp8x8_to_h8_v20_sm120(r0.z, r0.w);
    dst[2] = fp8x8_to_h8_v20_sm120(r1.x, r1.y);
    dst[3] = fp8x8_to_h8_v20_sm120(r1.z, r1.w);
}

__device__ __forceinline__ float kv_tile_scale_ld_v20_sm120(
    const float* __restrict__ k_scales, const float* __restrict__ v_scales, int kp_base, int kp_end, int kvh, int tid
) {
    const int kp = kp_base + (tid & 15);
    if (tid >= 32 || kp >= kp_end) return 0.0f;
    return (tid < 16) ? k_scales[(size_t)kp * 2 + kvh] : v_scales[(size_t)kp * 2 + kvh];
}

__device__ __forceinline__ float shfl_xor8_max_v20_sm120(float v) {
    #pragma unroll
    for (int off = 1; off < 8; off <<= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

__device__ __forceinline__ void cluster_sync_sm120() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("barrier.cluster.arrive.aligned;\n\tbarrier.cluster.wait.aligned;" ::: "memory");
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ float ld_dsmem_f32_sm120(const float* smem_ptr, uint32_t peer_rank) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    uint32_t peer_addr;
    float val;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(peer_addr) : "r"(addr), "r"(peer_rank));
    asm volatile("ld.shared::cluster.f32 %0, [%1];" : "=f"(val) : "r"(peer_addr));
    return val;
#else
    (void)peer_rank;
    return *smem_ptr;
#endif
}

#define V21_ATTN_STRIDE 136

__device__ __forceinline__ uint32_t lds_u32_bf16_v21_sm120(const __nv_bfloat16* p) {
    return *reinterpret_cast<const uint32_t*>(p);
}

__device__ __forceinline__ uint32_t pack_bf16x2_v21_sm120(__nv_bfloat16 lo, __nv_bfloat16 hi) {
    return static_cast<uint32_t>(__bfloat16_as_ushort(lo)) | (static_cast<uint32_t>(__bfloat16_as_ushort(hi)) << 16);
}

__device__ __forceinline__ uint32_t f2_to_bf16x2_v21_sm120(float lo, float hi, float& rsum) {
    const __nv_bfloat162_raw r = __floats2bfloat162_rn(lo, hi);
    rsum += __uint_as_float(static_cast<uint32_t>(r.x) << 16) + __uint_as_float(static_cast<uint32_t>(r.y) << 16);
    return static_cast<uint32_t>(r.x) | (static_cast<uint32_t>(r.y) << 16);
}

__device__ __forceinline__ void attn_kv_ld_v21_sm120(
    const __nv_bfloat16* __restrict__ qkv_blk, const __nv_bfloat16* __restrict__ k_ring,
    const __nv_bfloat16* __restrict__ v_ring, int idx, int n_ctx, int total, int k_beg, int kvh, int c,
    uint4 (&kr)[2], uint4 (&vr)[2]
) {
    const uint4* kp;
    const uint4* vp;
    if (idx < n_ctx) {
        const size_t off = ((size_t)((k_beg + idx) & 2047) * 2 + kvh) * 128 + c * 16;
        kp = reinterpret_cast<const uint4*>(k_ring + off);
        vp = reinterpret_cast<const uint4*>(v_ring + off);
    } else if (idx < total) {
        const size_t off = (size_t)(idx - n_ctx) * 2560 + kvh * 128 + c * 16;
        kp = reinterpret_cast<const uint4*>(qkv_blk + off + 2048);
        vp = reinterpret_cast<const uint4*>(qkv_blk + off + 2304);
    } else {
        kr[0] = kr[1] = vr[0] = vr[1] = make_uint4(0u, 0u, 0u, 0u);
        return;
    }
#ifdef QWEN4_WIDE_L2_SM120A
    kr[0] = ld_l2_256b_u4_sm120(kp);
    kr[1] = ld_l2_256b_u4_sm120(kp + 1);
    vr[0] = ld_l2_256b_u4_sm120(vp);
    vr[1] = ld_l2_256b_u4_sm120(vp + 1);
#else
    kr[0] = ld_cs_u4_sm120(kp);
    kr[1] = ld_cs_u4_sm120(kp + 1);
    vr[0] = ld_cs_u4_sm120(vp);
    vr[1] = ld_cs_u4_sm120(vp + 1);
#endif
}

__device__ __forceinline__ uint16_t ld_evict_last_u16_v21_sm120(const uint16_t* ptr) {
    uint16_t v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    const uint64_t pol = createpolicy_l2_evict_last_sm120();
    asm volatile("ld.global.nc.L2::cache_hint.u16 %0, [%1], %2;" : "=h"(v) : "l"(ptr), "l"(pol));
#else
    v = *ptr;
#endif
    return v;
}

__device__ __forceinline__ __half2 fp4x2_of_u4_v21_sm120(const uint4& raw, int i) {
    const uint32_t w = (i < 4) ? raw.x : (i < 8) ? raw.y : (i < 12) ? raw.z : raw.w;
    return decode_fp4x2_to_h2_sm120(static_cast<uint8_t>((w >> ((i & 3) << 3)) & 0xFFu));
}

__device__ __forceinline__ void shortlist_chunk_v21_sm120(
    const uint4& raw, uint16_t sc_pair, int c, const uint4 (&s_x)[8][256], int B, float (&acc)[8]
) {
    const float2 sc = fp8x2_to_f2(sc_pair);
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const __half2 w0 = fp4x2_of_u4_v21_sm120(raw, 8 * h + 0);
        const __half2 w1 = fp4x2_of_u4_v21_sm120(raw, 8 * h + 1);
        const __half2 w2 = fp4x2_of_u4_v21_sm120(raw, 8 * h + 2);
        const __half2 w3 = fp4x2_of_u4_v21_sm120(raw, 8 * h + 3);
        const __half2 w4 = fp4x2_of_u4_v21_sm120(raw, 8 * h + 4);
        const __half2 w5 = fp4x2_of_u4_v21_sm120(raw, 8 * h + 5);
        const __half2 w6 = fp4x2_of_u4_v21_sm120(raw, 8 * h + 6);
        const __half2 w7 = fp4x2_of_u4_v21_sm120(raw, 8 * h + 7);
        const int s_lo = smem_x_swiz_u4_sm120(c, 2 * h);
        const int s_hi = smem_x_swiz_u4_sm120(c, 2 * h + 1);
        const float s = h ? sc.y : sc.x;
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            if (b < B) acc[b] = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, s_x[b], s_lo, s_hi, s, acc[b]);
        }
    }
}

#define V25_MAX_SLOTS 64
#define V25_MAX_K 16

__device__ __forceinline__ int64_t paged_row_v25_sm120(
    const int32_t* __restrict__ pt_row, int kp, int kp_end, int page_shift
) {
    if (kp >= kp_end) return -1;
    return ((int64_t)pt_row[kp >> page_shift] << page_shift) + (int64_t)(kp & ((1 << page_shift) - 1));
}

__device__ __forceinline__ void kv_tile_ld_paged_v25_sm120(
    const uint8_t* __restrict__ k_pages, const uint8_t* __restrict__ v_pages,
    const int32_t* __restrict__ pt_row, int kp, int kp_end, int page_shift, int kvh, int tid,
    uint4& kr0, uint4& kr1, uint4& vr0, uint4& vr1
) {
    const int64_t row = paged_row_v25_sm120(pt_row, kp, kp_end, page_shift);
    if (row >= 0) {
        const size_t off = ((size_t)row * 2 + kvh) * 256 + ((tid & 7) << 5);
        const uint4* ks = reinterpret_cast<const uint4*>(k_pages + off);
        const uint4* vs = reinterpret_cast<const uint4*>(v_pages + off);
        kr0 = __ldg(ks);
        kr1 = __ldg(ks + 1);
        vr0 = __ldg(vs);
        vr1 = __ldg(vs + 1);
    } else {
        kr0 = make_uint4(0u, 0u, 0u, 0u);
        kr1 = kr0;
        vr0 = kr0;
        vr1 = kr0;
    }
}

__device__ __forceinline__ float kv_tile_scale_ld_paged_v25_sm120(
    const float* __restrict__ k_scales, const float* __restrict__ v_scales,
    const int32_t* __restrict__ pt_row, int kp_base, int kp_end, int page_shift, int kvh, int tid
) {
    if (tid >= 32) return 0.0f;
    const int64_t row = paged_row_v25_sm120(pt_row, kp_base + (tid & 15), kp_end, page_shift);
    if (row < 0) return 0.0f;
    return (tid < 16) ? k_scales[(size_t)row * 2 + kvh] : v_scales[(size_t)row * 2 + kvh];
}

#define V26_MOE_BM 32
#define V26_SMEM_ROW 80
#define V26_MOE_SMEM_ROW 64
#define V26_QSA_SEL 512
#define V26_QSA_DENSE_LEN 2048
#define V26_NVFP4_INV_GS (1.0f / 2688.0f)
#define V26_INV_6 (1.0f / 6.0f)

__device__ __forceinline__ void cp_async_8_zfill_v26(void* smem_dst, const void* gmem_src, uint32_t src_bytes) {
    const uint32_t dst = (uint32_t)__cvta_generic_to_shared(smem_dst);
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 8, %2;"
        :: "r"(dst), "l"(gmem_src), "r"(src_bytes) : "memory"
    );
}

__device__ __forceinline__ int v26_swz64(int row, int col) {
    return col ^ (((row >> 1) & 3) << 4);
}

__device__ __forceinline__ uint32_t lds_b32_v26(const uint8_t* p) {
    return *reinterpret_cast<const uint32_t*>(p);
}

__device__ __forceinline__ void mma_nvfp4_m16n8k64_v26(
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb, float (&acc)[4]
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    const uint16_t sel = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
        "{%10}, {%11, %12}, {%13}, {%14, %15};"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(sfa), "h"(sel), "h"(sel), "r"(sfb), "h"(sel), "h"(sel)
    );
#elif defined(__CUDA_ARCH__)
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1; (void)sfa; (void)sfb; (void)acc;
    __trap();
#else
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1; (void)sfa; (void)sfb; (void)acc;
#endif
}

__device__ __forceinline__ void load16_v26(
    const float* __restrict__ src_f32, const __nv_bfloat16* __restrict__ src_bf16, size_t off, float (&v)[16]
) {
    if (src_bf16 != nullptr) {
        const uint4* p = reinterpret_cast<const uint4*>(src_bf16 + off);
        const uint4 r0 = p[0];
        const uint4 r1 = p[1];
        const uint32_t w[8] = {r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w};
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            v[2 * i] = __uint_as_float(w[i] << 16);
            v[2 * i + 1] = __uint_as_float(w[i] & 0xFFFF0000u);
        }
    } else {
        const float4* p = reinterpret_cast<const float4*>(src_f32 + off);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 f = p[i];
            v[4 * i] = f.x;
            v[4 * i + 1] = f.y;
            v[4 * i + 2] = f.z;
            v[4 * i + 3] = f.w;
        }
    }
}

__device__ __forceinline__ int moe_tile_expert_v26(const int32_t* __restrict__ tile_offsets, int t) {
    int lo = 0;
    int hi = 257;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (__ldg(tile_offsets + mid) <= t) lo = mid + 1;
        else hi = mid;
    }
    return lo - 1;
}

__device__ __forceinline__ void idx_head_norm_rope_v26(
    const float* __restrict__ src, const __nv_bfloat16* __restrict__ w,
    int pos_t, int pos_h, int pos_w, float eps, int lane,
    float& x0, float& x1, float& x2, float& x3
) {
    x0 = src[lane];
    x1 = src[lane + 32];
    x2 = src[lane + 64];
    x3 = src[lane + 96];
    const float ss = warp_reduce_sum_all_sm120(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3);
    const float inv = rsqrtf(ss * (1.0f / 128.0f) + eps);
    x0 = x0 * inv * (1.0f + __bfloat162float(w[lane]));
    x1 = x1 * inv * (1.0f + __bfloat162float(w[lane + 32]));
    x2 = x2 * inv * (1.0f + __bfloat162float(w[lane + 64]));
    x3 = x3 * inv * (1.0f + __bfloat162float(w[lane + 96]));
    const int pair = lane & 15;
    const int rem3 = pair % 3;
    const int rp = (rem3 == 1) ? pos_h : ((rem3 == 2 && pair < 15) ? pos_w : pos_t);
    float c;
    float s;
    mrope_sincos_d64(rp, pair << 1, c, s);
    const float partner = __shfl_xor_sync(0xffffffffu, x0, 16);
    x0 = (lane < 16) ? (x0 * c - partner * s) : (partner * s + x0 * c);
}

__device__ __forceinline__ int qsa_tile_kp_v26(
    const int32_t* __restrict__ sel_row, int num_sel, int tile, int j, int q_pos
) {
    const int si = (tile << 2) + (j >> 2);
    if (si >= num_sel) return -1;
    const int blk = __ldg(sel_row + si);
    if (blk < 0) return -1;
    const int kp = (blk << 2) + (j & 3);
    return (kp <= q_pos) ? kp : -1;
}

__device__ __forceinline__ int64_t qsa_kv_row_v26(const int32_t* __restrict__ pt_row, int kp, int page_shift) {
    if (kp < 0) return -1;
    if (pt_row == nullptr) return (int64_t)kp;
    return ((int64_t)pt_row[kp >> page_shift] << page_shift) + (int64_t)(kp & ((1 << page_shift) - 1));
}

__device__ __forceinline__ void qsa_kv_tile_ld_v26(
    const uint8_t* __restrict__ k_cache, const uint8_t* __restrict__ v_cache, int64_t row, int kvh, int tid,
    uint4& kr0, uint4& kr1, uint4& vr0, uint4& vr1
) {
    if (row >= 0) {
        const size_t off = ((size_t)row * 2 + kvh) * 256 + ((tid & 7) << 5);
        const uint4* ks = reinterpret_cast<const uint4*>(k_cache + off);
        const uint4* vs = reinterpret_cast<const uint4*>(v_cache + off);
        kr0 = __ldg(ks);
        kr1 = __ldg(ks + 1);
        vr0 = __ldg(vs);
        vr1 = __ldg(vs + 1);
    } else {
        kr0 = make_uint4(0u, 0u, 0u, 0u);
        kr1 = kr0;
        vr0 = kr0;
        vr1 = kr0;
    }
}

__device__ __forceinline__ float qsa_kv_scale_ld_v26(
    const float* __restrict__ k_scales, const float* __restrict__ v_scales, const int32_t* __restrict__ pt_row,
    int page_shift, int kp, int kvh, int tid
) {
    if (tid >= 32) return 0.0f;
    const int64_t row = qsa_kv_row_v26(pt_row, kp, page_shift);
    if (row < 0) return 0.0f;
    return (tid < 16) ? k_scales[(size_t)row * 2 + kvh] : v_scales[(size_t)row * 2 + kvh];
}

__device__ __forceinline__ void qsa_sparse_attn_core_v26(
    const float* __restrict__ q_rot, const float* __restrict__ gate_in,
    const uint8_t* __restrict__ k_cache, const float* __restrict__ k_scales,
    const uint8_t* __restrict__ v_cache, const float* __restrict__ v_scales,
    const int32_t* __restrict__ pt_row, int page_shift,
    const int32_t* __restrict__ sel_row, int num_sel, int q_pos, size_t row, int kvh,
    float* __restrict__ out, __half* __restrict__ out_fp16,
    int split = 0, int num_splits = 1,
    float* __restrict__ partial_out = nullptr,
    float* __restrict__ partial_m = nullptr,
    float* __restrict__ partial_l = nullptr
) {
    __shared__ __align__(16) __half s_kv[16 * V20_KV_STRIDE];
    __shared__ __align__(16) __half s_p[16 * V20_P_STRIDE];
    __shared__ __align__(16) float s_sc[4][16][24];
    __shared__ float s_qsc[16];
    __shared__ float s_ksc[16];
    __shared__ float s_vsc[16];
    __shared__ int32_t s_kpos[16];
    __shared__ float s_alpha[16];
    __shared__ float s_pvs[16];
    __shared__ float s_lsum[16];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    #pragma unroll 1
    for (int r = 0; r < 4; ++r) {
        const int m = (warp_id << 2) + r;
        float4 qa = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 qb = qa;
        if (m < 8) {
            const float4* src =
                reinterpret_cast<const float4*>(q_rot + (row * 16 + kvh * 8 + m) * 256 + (lane << 3));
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
    const bool row_live = sm_row < 8;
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

    const int num_tiles = (num_sel + 3) >> 2;
    const int tile_start = (num_splits > 1) ? ((num_tiles * split) / num_splits) : 0;
    const int tile_end = (num_splits > 1) ? ((num_tiles * (split + 1)) / num_splits) : num_tiles;
    if (num_splits > 1 && tile_start >= tile_end) {
        if (warp_id == 0 && t == 0) {
            const int qh = kvh * 8 + g;
            const size_t head_split = (row * 16 + qh) * (size_t)num_splits + (size_t)split;
            partial_m[head_split] = -3.402823466e+38f;
            partial_l[head_split] = 0.0f;
        }
        return;
    }
    const int ld_j = tid >> 3;
    uint4 kr0, kr1, vr0, vr1;
    qsa_kv_tile_ld_v26(k_cache, v_cache,
                       qsa_kv_row_v26(pt_row, qsa_tile_kp_v26(sel_row, num_sel, tile_start, ld_j, q_pos), page_shift),
                       kvh, tid, kr0, kr1, vr0, vr1);
    int kp_pref = qsa_tile_kp_v26(sel_row, num_sel, tile_start, tid & 15, q_pos);
    float sc_pref = qsa_kv_scale_ld_v26(k_scales, v_scales, pt_row, page_shift, kp_pref, kvh, tid);
    __syncthreads();

    #pragma unroll 1
    for (int tile = tile_start; tile < tile_end; ++tile) {
        kv_tile_st_v20_sm120(s_kv, tid, kr0, kr1);
        if (tid < 16) {
            s_ksc[tid] = sc_pref;
            s_kpos[tid] = kp_pref;
        } else if (tid < 32) {
            s_vsc[tid - 16] = sc_pref;
        }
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
        if (tile + 1 < tile_end) {
            qsa_kv_tile_ld_v26(k_cache, v_cache,
                               qsa_kv_row_v26(pt_row, qsa_tile_kp_v26(sel_row, num_sel, tile + 1, ld_j, q_pos), page_shift),
                               kvh, tid, kr0, kr1, vr0, vr1);
            const int kp_next = qsa_tile_kp_v26(sel_row, num_sel, tile + 1, tid & 15, q_pos);
            sc_pref = qsa_kv_scale_ld_v26(k_scales, v_scales, pt_row, page_shift, kp_next, kvh, tid);
            kp_pref = kp_next;
        }

        const float2 w0 = *reinterpret_cast<const float2*>(&s_sc[0][sm_row][j0]);
        const float2 w1 = *reinterpret_cast<const float2*>(&s_sc[1][sm_row][j0]);
        const float2 w2 = *reinterpret_cast<const float2*>(&s_sc[2][sm_row][j0]);
        const float2 w3 = *reinterpret_cast<const float2*>(&s_sc[3][sm_row][j0]);
        const float s0 = (((w0.x + w1.x) + w2.x) + w3.x) * row_qsc * s_ksc[j0];
        const float s1 = (((w0.y + w1.y) + w2.y) + w3.y) * row_qsc * s_ksc[j0 + 1];
        const bool ok0 = row_live && s_kpos[j0] >= 0;
        const bool ok1 = row_live && s_kpos[j0 + 1] >= 0;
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
        s_alpha[sm_row] = m_max;
    }
    __syncthreads();

    const int qh = kvh * 8 + g;
    if (num_splits > 1) {
        const size_t head_split = (row * 16 + qh) * (size_t)num_splits + (size_t)split;
        if (warp_id == 0 && t == 0) {
            partial_m[head_split] = s_alpha[g];
            partial_l[head_split] = s_lsum[g];
        }
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int d = (warp_id << 6) + (nt << 3) + 2 * t;
            *reinterpret_cast<float2*>(&partial_out[head_split * 256u + (size_t)d]) =
                make_float2(o_acc[nt][0], o_acc[nt][1]);
        }
        return;
    }
    const float l_den = fmaxf(s_lsum[g], 1e-6f);
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const int d = (warp_id << 6) + (nt << 3) + 2 * t;
        const size_t out_idx = (row * 16 + qh) * 256 + d;
        const float v0 = (o_acc[nt][0] / l_den) * sigmoid_f(gate_in[out_idx]);
        const float v1 = (o_acc[nt][1] / l_den) * sigmoid_f(gate_in[out_idx + 1]);
        *reinterpret_cast<float2*>(&out[out_idx]) = make_float2(v0, v1);
        if (out_fp16 != nullptr) {
            *reinterpret_cast<__half2*>(&out_fp16[out_idx]) = __floats2half2_rn(v0, v1);
        }
    }
}

#define V27_TOPK 32
#define V27_LM_BM 32
#define V27_LM_BN 128
#define V27_LM_TILE_LD 136
#define V27_CK 16
#define V27_GDN_LD 136
#define V27_GDN_TLD 24

__device__ __forceinline__ int kt_swz_v27(int d, int t) {
    return t ^ (((d >> 3) & 7) << 1);
}
#define V27_GDN_YLD 132

__device__ __forceinline__ uint32_t ld_bf16x2_v27(const __nv_bfloat16* p) {
    return *reinterpret_cast<const uint32_t*>(p);
}

__device__ __forceinline__ void split_bf16_v27(float x, __nv_bfloat16& hi, __nv_bfloat16& lo) {
    hi = __float2bfloat16_rn(x);
    lo = __float2bfloat16_rn(x - __bfloat162float(hi));
}

__device__ __forceinline__ void split_pack_bf16x2_v27(float x0, float x1, uint32_t& hi, uint32_t& lo) {
    const __nv_bfloat162 h = __floats2bfloat162_rn(x0, x1);
    const float2 hf = __bfloat1622float2(h);
    const __nv_bfloat162 l = __floats2bfloat162_rn(x0 - hf.x, x1 - hf.y);
    hi = *reinterpret_cast<const uint32_t*>(&h);
    lo = *reinterpret_cast<const uint32_t*>(&l);
}

__device__ __forceinline__ void mma_bf16x3_v27(
    const uint32_t (&ah)[4], const uint32_t (&al)[4],
    uint32_t bh0, uint32_t bh1, uint32_t bl0, uint32_t bl1, float (&acc)[4]
) {
    v9p_mma_m16n8k16_bf16(al[0], al[1], al[2], al[3], bh0, bh1, acc[0], acc[1], acc[2], acc[3]);
    v9p_mma_m16n8k16_bf16(ah[0], ah[1], ah[2], ah[3], bl0, bl1, acc[0], acc[1], acc[2], acc[3]);
    v9p_mma_m16n8k16_bf16(ah[0], ah[1], ah[2], ah[3], bh0, bh1, acc[0], acc[1], acc[2], acc[3]);
}

__device__ __forceinline__ void warp_topk32_merge_chunk_v36(
    float cv,
    int32_t ci,
    bool valid,
    int lane,
    float& rv,
    int32_t& ri,
    float& rmin
) {
    const float neg_inf = -__int_as_float(0x7f800000);
    const bool ok = valid && (cv == cv);
    if (!__any_sync(0xffffffffu, ok && (cv >= rmin))) {
        return;
    }
    if (!ok) {
        cv = neg_inf;
        ci = 0x7fffffff;
    }
    #pragma unroll
    for (int k = 2; k <= 32; k <<= 1) {
        const bool dir_asc = ((lane & k) == 0);
        #pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, cv, j);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, ci, j);
            const bool lane_is_lo = ((lane & j) == 0);
            const bool other_better = (ov > cv) || (ov == cv && oi < ci);
            const bool want_better = (lane_is_lo != dir_asc);
            if (want_better ? other_better : (!other_better && (ov != cv || oi != ci))) {
                cv = ov;
                ci = oi;
            }
        }
    }
    if ((cv > rv) || (cv == rv && ci < ri)) {
        rv = cv;
        ri = ci;
    }
    #pragma unroll
    for (int j = 16; j > 0; j >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, rv, j);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, ri, j);
        const bool lane_is_lo = ((lane & j) == 0);
        const bool other_better = (ov > rv) || (ov == rv && oi < ri);
        if (lane_is_lo ? other_better : (!other_better && (ov != rv || oi != ri))) {
            rv = ov;
            ri = oi;
        }
    }
    rmin = __shfl_sync(0xffffffffu, rv, 31);
}

#define V28_X_LD 72
#define V28_W_LD 48
#define V28_MOE_BM 16

__device__ __forceinline__ __nv_bfloat162 ue4m3_to_bf16x2_v28(uint8_t sc) {
    const float f = __half2float(v9p_fp8_to_half(sc));
    return __floats2bfloat162_rn(f, f);
}

__device__ __forceinline__ uint32_t fp4x2_scaled_bf16x2_v28(uint8_t byte, __nv_bfloat162 sc) {
    return v9p_pack_bf2_u32(__hmul2(decode_fp4x2_to_bf16x2_sm120(byte), sc));
}

__device__ __forceinline__ uint32_t fp4x2_scaled_h2_v28(uint8_t byte, __half2 sc) {
    return v9p_pack_h2_u32(__hmul2(v9p_decode_fp4x2_to_h2(byte), sc));
}

#define V28_GDN_DV_TILE 32

__device__ __forceinline__ uint32_t movmatrix_trans_b16_v28(uint32_t x) {
    uint32_t y;
    asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(y) : "r"(x));
    return y;
}

__device__ __forceinline__ void acc_to_bfrag_bf16x3_v28(
    const float (&c)[4], uint32_t& bh0, uint32_t& bh1, uint32_t& bl0, uint32_t& bl1
) {
    uint32_t h;
    uint32_t l;
    split_pack_bf16x2_v27(c[0], c[1], h, l);
    bh0 = movmatrix_trans_b16_v28(h);
    bl0 = movmatrix_trans_b16_v28(l);
    split_pack_bf16x2_v27(c[2], c[3], h, l);
    bh1 = movmatrix_trans_b16_v28(h);
    bl1 = movmatrix_trans_b16_v28(l);
}

template <bool SWZ_KT = false>
__device__ __forceinline__ void lds_afrag_bf16x3_v28(
    const __nv_bfloat16* hi, const __nv_bfloat16* lo, int ld, int r0, int c0, int g, int tq,
    uint32_t (&ah)[4], uint32_t (&al)[4]
) {
    const int row0 = r0 + g;
    const int row1 = row0 + 8;
    const int col0 = c0 + (tq << 1);
    const int col1 = col0 + 8;
    const int o00 = row0 * ld + (SWZ_KT ? kt_swz_v27(row0, col0) : col0);
    const int o10 = row1 * ld + (SWZ_KT ? kt_swz_v27(row1, col0) : col0);
    const int o01 = row0 * ld + (SWZ_KT ? kt_swz_v27(row0, col1) : col1);
    const int o11 = row1 * ld + (SWZ_KT ? kt_swz_v27(row1, col1) : col1);
    ah[0] = ld_bf16x2_v27(hi + o00);
    ah[1] = ld_bf16x2_v27(hi + o10);
    ah[2] = ld_bf16x2_v27(hi + o01);
    ah[3] = ld_bf16x2_v27(hi + o11);
    al[0] = ld_bf16x2_v27(lo + o00);
    al[1] = ld_bf16x2_v27(lo + o10);
    al[2] = ld_bf16x2_v27(lo + o01);
    al[3] = ld_bf16x2_v27(lo + o11);
}

#define V29_MAX_K 16
#define V29_MAX_SPLITS 32
#define V29_LM_VBLOCKS 32
#define V29_HC_BM 16

__device__ __forceinline__ float bf16_round_v29(float v) {
    return __bfloat162float(__float2bfloat16_rn(v));
}

#define V30_MAX_B 16
#define V30_GDN_DV_TILE 16
#define V30_MOE_BM 16
#define V30_LM_BM 64

__device__ __forceinline__ void nvfp4_tc_accum_b16_v30_sm120(
    Nvfp4TcStreamV17Sm120& s, const __half* __restrict__ X, int x_stride, int K, int B,
    int warp_id, int lane, float (&acc0)[4], float (&acc1)[4]
) {
    const int g = lane >> 2;
    const int t = lane & 3;
    const int o2 = ((t & 1) << 3) | ((t & 2) << 1);
    const bool two = B > 8;
    const bool tok0 = g < B;
    const bool tok1 = g + 8 < B;
    const __half* xg0 = X + (size_t)(tok0 ? g : 0) * (size_t)x_stride + o2;
    const __half* xg1 = X + (size_t)(tok1 ? g + 8 : 0) * (size_t)x_stride + o2;
    const int n_chunks = K >> 6;
    acc0[0] = acc0[1] = acc0[2] = acc0[3] = 0.0f;
    acc1[0] = acc1[1] = acc1[2] = acc1[3] = 0.0f;

    #pragma unroll 1
    for (int c = warp_id; c < n_chunks; c += 4) {
        const uint4 wv = s.wv;
        const uint32_t sv = s.sv;
        if (c + 4 < n_chunks) nvfp4_tc_load_chunk_v17_sm120(s, c + 4);

        uint2 xv0[4];
        uint2 xv1[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            xv0[j] = tok0 ? *reinterpret_cast<const uint2*>(xg0 + (c << 6) + (j << 4)) : make_uint2(0u, 0u);
            if (two) {
                xv1[j] = tok1 ? *reinterpret_cast<const uint2*>(xg1 + (c << 6) + (j << 4)) : make_uint2(0u, 0u);
            }
        }

        uint32_t wl0, wl1, wh0, wh1, slo, shi;
        nvfp4_tc_unpack_chunk_v17_sm120(wv, sv, lane, wl0, wl1, wh0, wh1, slo, shi);
        const float2 sl01 = fp8x2_to_f2(static_cast<uint16_t>(slo & 0xFFFFu));
        const float2 sl23 = fp8x2_to_f2(static_cast<uint16_t>(slo >> 16));
        const float2 sh01 = fp8x2_to_f2(static_cast<uint16_t>(shi & 0xFFFFu));
        const float2 sh23 = fp8x2_to_f2(static_cast<uint16_t>(shi >> 16));

        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t wl = ((j & 2) ? wl1 : wl0) >> ((j & 1) << 4);
            const uint32_t wh = ((j & 2) ? wh1 : wh0) >> ((j & 1) << 4);
            const uint32_t a0 = fp4x2_to_h2_bits_v17_sm120(wl);
            const uint32_t a1 = fp4x2_to_h2_bits_v17_sm120(wh);
            const uint32_t a2 = fp4x2_to_h2_bits_v17_sm120(wl >> 8);
            const uint32_t a3 = fp4x2_to_h2_bits_v17_sm120(wh >> 8);
            const float sc_lo = (j == 0) ? sl01.x : (j == 1) ? sl01.y : (j == 2) ? sl23.x : sl23.y;
            const float sc_hi = (j == 0) ? sh01.x : (j == 1) ? sh01.y : (j == 2) ? sh23.x : sh23.y;
            float d0, d1, d2, d3;
            mma_m16n8k16_f16_v17_sm120(a0, a1, a2, a3, xv0[j].x, xv0[j].y, d0, d1, d2, d3);
            acc0[0] = fmaf(d0, sc_lo, acc0[0]);
            acc0[1] = fmaf(d1, sc_lo, acc0[1]);
            acc0[2] = fmaf(d2, sc_hi, acc0[2]);
            acc0[3] = fmaf(d3, sc_hi, acc0[3]);
            if (two) {
                mma_m16n8k16_f16_v17_sm120(a0, a1, a2, a3, xv1[j].x, xv1[j].y, d0, d1, d2, d3);
                acc1[0] = fmaf(d0, sc_lo, acc1[0]);
                acc1[1] = fmaf(d1, sc_lo, acc1[1]);
                acc1[2] = fmaf(d2, sc_hi, acc1[2]);
                acc1[3] = fmaf(d3, sc_hi, acc1[3]);
            }
        }
    }
}

__device__ __forceinline__ void tc_tile_stash2_v30_sm120(
    float (&s_red)[2][4][32][4], const float (&acc0)[4], const float (&acc1)[4], int tid
) {
    *reinterpret_cast<float4*>(&s_red[0][tid >> 5][tid & 31][0]) = make_float4(acc0[0], acc0[1], acc0[2], acc0[3]);
    *reinterpret_cast<float4*>(&s_red[1][tid >> 5][tid & 31][0]) = make_float4(acc1[0], acc1[1], acc1[2], acc1[3]);
}

#define V30_LM_MAX_SPLITS 340
#define V30_LM_MAX_SPLITS_RUNTIME 564

#define V31_MOE_BM 64

__device__ __forceinline__ uint2 ld_u2_v31(const uint8_t* ptr, bool reuse_in_l2) {
    const uint2* p = reinterpret_cast<const uint2*>(ptr);
    return reuse_in_l2 ? __ldg(p) : __ldcs(p);
}

__device__ __forceinline__ uint32_t ld_u32_v31(const uint8_t* ptr, bool reuse_in_l2) {
    const uint32_t* p = reinterpret_cast<const uint32_t*>(ptr);
    return reuse_in_l2 ? __ldg(p) : __ldcs(p);
}

#define V33_HC_BM 16

template <int CHUNK>
__device__ __forceinline__ void moe_gate_up_group_chunk_smem_v33_sm120(
    uint32_t g_lo, uint32_t g_hi, float gs,
    uint32_t u_lo, uint32_t u_hi, float us,
    const uint4 (&s_x)[CHUNK][256],
    int n, int sm_base, int sm_col,
    float (&g_acc)[CHUNK], float (&u_acc)[CHUNK]
) {
    const Fp4GroupH2V15 gw = decode_fp4_group_h2_v15_sm120(g_lo, g_hi);
    const Fp4GroupH2V15 uw = decode_fp4_group_h2_v15_sm120(u_lo, u_hi);
    #pragma unroll
    for (int t = 0; t < CHUNK; ++t) {
#if defined(QWEN4_PRO6000_SM120A)
        if (t == 0 || t < n)
#else
        if (t < n)
#endif
        {
            const uint4 x0 = s_x[t][sm_base + sm_col];
            const uint4 x1 = s_x[t][sm_base + 64 + sm_col];
            const float gd = dot16_pre_h2_v15_sm120(gw, x0, x1);
            const float ud = dot16_pre_h2_v15_sm120(uw, x0, x1);
            g_acc[t] = fmaf(gd, gs, g_acc[t]);
            u_acc[t] = fmaf(ud, us, u_acc[t]);
        }
    }
}

__device__ __forceinline__ uint32_t fp8x2_to_fp16x2_sm120(uint32_t pair) {
    const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(pair & 0xffffu), __NV_E4M3);
    return static_cast<uint32_t>(h.x) | (static_cast<uint32_t>(h.y) << 16);
}

__device__ __forceinline__ void mma_m16n8k16_f16_f32_sm120(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3
) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

__device__ __forceinline__ int v34_bsearch_expert(const int32_t* __restrict__ tile_offsets, int tile_id) {
#if defined(QWEN4_PRO6000_SM120A)
    const int lane = threadIdx.x & 31;
    const int coarse = tile_offsets[(lane & 7) << 5];
    const unsigned groups = __ballot_sync(0xffffffffu, coarse <= tile_id) & 255u;
    const int base = (31 - __clz(groups)) << 5;
    const unsigned experts = __ballot_sync(0xffffffffu, tile_offsets[base + lane] <= tile_id);
    return base + 31 - __clz(experts);
#else
    int lo = 0;
    int hi = 255;
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (tile_offsets[mid] <= tile_id) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    return lo;
#endif
}

__device__ __forceinline__ void mma_m16n8k16_bf16_f32_sm120(
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float (&acc)[4]
) {
    mma_m16n8k16_bf16_v17_sm120(a0, a1, a2, a3, b0, b1, acc);
}

__device__ __forceinline__ void mma_m16n8k32_e4m3_f32_v34(
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float (&acc)[4]
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    asm volatile(
        "mma.sync.aligned.kind::f8f6f4.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
#else
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1; (void)acc;
#endif
}

__device__ __forceinline__ int attn_sc32_swz_sm120a(int r, int c) {
    return c ^ ((r & 3) | ((r & 4) << 1) | ((r & 2) << 3));
}

__device__ __forceinline__ int attn_sc16_swz_sm120a(int r, int c) {
    return c ^ (((r & 3) << 2) | ((r >> 2) & 1));
}

__device__ __forceinline__ float dot16_fp4_smem_v19_sm120(
    uint32_t w_lo,
    uint32_t w_hi,
    const uint4* __restrict__ s_x_row,
    int s_lo,
    int s_hi,
    float sc,
    float acc
) {
    const uint2* p0 = reinterpret_cast<const uint2*>(s_x_row + s_lo);
    __half2 a;
    {
        const uint2 v = p0[0];
        const __half2* x = reinterpret_cast<const __half2*>(&v);
        a = __hmul2(decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(w_lo)), x[0]);
        a = __hfma2(decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(w_lo >> 8)), x[1], a);
    }
    {
        const uint2 v = p0[1];
        const __half2* x = reinterpret_cast<const __half2*>(&v);
        a = __hfma2(decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(w_lo >> 16)), x[0], a);
        a = __hfma2(decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(w_lo >> 24)), x[1], a);
    }
    const uint2* p1 = reinterpret_cast<const uint2*>(s_x_row + s_hi);
    {
        const uint2 v = p1[0];
        const __half2* x = reinterpret_cast<const __half2*>(&v);
        a = __hfma2(decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(w_hi)), x[0], a);
        a = __hfma2(decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(w_hi >> 8)), x[1], a);
    }
    {
        const uint2 v = p1[1];
        const __half2* x = reinterpret_cast<const __half2*>(&v);
        a = __hfma2(decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(w_hi >> 16)), x[0], a);
        a = __hfma2(decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(w_hi >> 24)), x[1], a);
    }
    const float2 f = __half22float2(a);
    return fmaf(f.x + f.y, sc, acc);
}

__device__ __forceinline__ float dot16_fp4_gmem_v19_sm120(
    uint32_t w_lo,
    uint32_t w_hi,
    const __half* __restrict__ xh,
    float sc,
    float acc
) {
    __half2 a;
    {
        const uint4 xr0 = *reinterpret_cast<const uint4*>(xh);
        const __half2* x0 = reinterpret_cast<const __half2*>(&xr0);
        a = __hmul2(decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(w_lo)), x0[0]);
        a = __hfma2(decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(w_lo >> 8)), x0[1], a);
        a = __hfma2(decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(w_lo >> 16)), x0[2], a);
        a = __hfma2(decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(w_lo >> 24)), x0[3], a);
    }
    {
        const uint4 xr1 = *reinterpret_cast<const uint4*>(xh + 8);
        const __half2* x1 = reinterpret_cast<const __half2*>(&xr1);
        a = __hfma2(decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(w_hi)), x1[0], a);
        a = __hfma2(decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(w_hi >> 8)), x1[1], a);
        a = __hfma2(decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(w_hi >> 16)), x1[2], a);
        a = __hfma2(decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(w_hi >> 24)), x1[3], a);
    }
    const float2 f = __half22float2(a);
    return fmaf(f.x + f.y, sc, acc);
}

__device__ __forceinline__ void gdn_rmsnorm_sigmoid_gate_epilogue_sm120(
    float y0, float y1, float y2, float y3,
    float z0, float z1, float z2, float z3,
    float nw0, float nw1, float nw2, float nw3,
    float& r0, float& r1, float& r2, float& r3
) {
    float sq = fmaf(y0, y0, fmaf(y1, y1, fmaf(y2, y2, y3 * y3)));
    sq = warp_reduce_sum(sq);
    const float inv_rms = __shfl_sync(0xffffffffu, rsqrtf(sq * (1.0f / 128.0f) + 1e-6f), 0);
    r0 = y0 * inv_rms * nw0 * sigmoid_f(z0);
    r1 = y1 * inv_rms * nw1 * sigmoid_f(z1);
    r2 = y2 * inv_rms * nw2 * sigmoid_f(z2);
    r3 = y3 * inv_rms * nw3 * sigmoid_f(z3);
}

__device__ __forceinline__ void emit_nvfp4_block16_from_8f_v34(
    float y0, float y1, float y2, float y3,
    float y4, float y5, float y6, float y7,
    float act_ts,
    uint8_t* __restrict__ dst_packed,
    uint8_t* __restrict__ dst_swz,
    int row,
    int B,
    int M_padded,
    int K,
    int k_block,
    int byte_col_offset
) {
    const bool active = (row < B);
    float amax = 0.0f;
    if (active) {
        amax = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(y4), fabsf(y5)), fmaxf(fabsf(y6), fabsf(y7))));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    const float raw_sc = (active && act_ts > 0.0f) ? ((amax * (1.0f / 6.0f)) / act_ts) : 0.0f;
    const uint8_t fp8_sc = active ? f32_to_fp8_e4m3_sm120(raw_sc) : 0u;

    if ((threadIdx.x & 1) == 0) {
        const size_t num_k_tiles = (size_t)((K >> 4) >> 2);
        const size_t tile_m = (size_t)(row >> 7);
        const size_t tile_k = (size_t)(k_block >> 2);
        const size_t m_sub = (size_t)((row & 127) >> 5);
        const size_t m_inner = (size_t)(row & 31);
        const size_t k_inner = (size_t)(k_block & 3);
        const size_t swizzle_off =
            (tile_m * num_k_tiles + tile_k) * 512 + m_inner * 16 + m_sub * 4 + k_inner;
        dst_swz[swizzle_off] = fp8_sc;
    }

    if (row < M_padded) {
        uint32_t packed4 = 0u;
        if (active) {
            const float eff_scale = fp8x2_to_f2((uint16_t)fp8_sc).x * act_ts;
            const float inv_scale = (eff_scale > 1e-30f) ? (1.0f / eff_scale) : 0.0f;
            const uint32_t p0 = (uint32_t)encode_e2m1x2_hw_sm120(y0 * inv_scale, y1 * inv_scale);
            const uint32_t p1 = (uint32_t)encode_e2m1x2_hw_sm120(y2 * inv_scale, y3 * inv_scale);
            const uint32_t p2 = (uint32_t)encode_e2m1x2_hw_sm120(y4 * inv_scale, y5 * inv_scale);
            const uint32_t p3 = (uint32_t)encode_e2m1x2_hw_sm120(y6 * inv_scale, y7 * inv_scale);
            packed4 = p0 | (p1 << 8) | (p2 << 16) | (p3 << 24);
        }
        *reinterpret_cast<uint32_t*>(dst_packed + (size_t)row * (size_t)(K >> 1) + (size_t)byte_col_offset) = packed4;
    }
}

template <bool SWZ_KT = false>
__device__ __forceinline__ void lds_afrag_bf16_v34(
    const __nv_bfloat16* hi, int ld, int r0, int c0, int g, int tq,
    uint32_t (&ah)[4]
) {
    const int row0 = r0 + g;
    const int row1 = row0 + 8;
    const int col0 = c0 + (tq << 1);
    const int col1 = col0 + 8;
    ah[0] = ld_bf16x2_v27(hi + row0 * ld + (SWZ_KT ? kt_swz_v27(row0, col0) : col0));
    ah[1] = ld_bf16x2_v27(hi + row1 * ld + (SWZ_KT ? kt_swz_v27(row1, col0) : col0));
    ah[2] = ld_bf16x2_v27(hi + row0 * ld + (SWZ_KT ? kt_swz_v27(row0, col1) : col1));
    ah[3] = ld_bf16x2_v27(hi + row1 * ld + (SWZ_KT ? kt_swz_v27(row1, col1) : col1));
}

__device__ __forceinline__ void acc_to_bfrag_bf16_v34(
    const float (&c)[4], uint32_t& b0, uint32_t& b1
) {
    const uint32_t h0 = v9p_pack_bf2_u32(__floats2bfloat162_rn(c[0], c[1]));
    const uint32_t h1 = v9p_pack_bf2_u32(__floats2bfloat162_rn(c[2], c[3]));
    b0 = movmatrix_trans_b16_v28(h0);
    b1 = movmatrix_trans_b16_v28(h1);
}

__device__ __forceinline__ float catmull_rom_w_v35(float x) {
    const float a = fabsf(x);
    if (a < 1.0f) {
        return (1.5f * a - 2.5f) * a * a + 1.0f;
    } else if (a < 2.0f) {
        return ((-0.5f * a + 2.5f) * a - 4.0f) * a + 2.0f;
    }
    return 0.0f;
}

__device__ __forceinline__ uint32_t fp8x2_to_bf16x2_u32_v35(uint16_t pair) {
    const float2 f = fp8x2_to_f2(pair);
    const __nv_bfloat162 b2 = __float22bfloat162_rn(f);
    return *reinterpret_cast<const uint32_t*>(&b2);
}

__device__ __forceinline__ void cp_async_cg_16b_l2_256b_zero_sm120a(
    void* smem_ptr, const void* gmem_ptr, bool ok
) {
    const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    const int src_bytes = ok ? 16 : 0;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && (__CUDA_ARCH__ != 1210)
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16, %2;\n"
                 : : "r"(saddr), "l"(gmem_ptr), "r"(src_bytes) : "memory");
#else
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                 : : "r"(saddr), "l"(gmem_ptr), "r"(src_bytes) : "memory");
#endif
}

__device__ __forceinline__ void cp_async_ca_16b_zero_v36(void* smem_ptr, const void* gmem_ptr, bool ok) {
    const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    const int src_bytes = ok ? 16 : 0;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1210)
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                 : : "r"(saddr), "l"(gmem_ptr), "r"(src_bytes) : "memory");
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && (__CUDA_ARCH__ != 1210)
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16, %2;\n"
                 : : "r"(saddr), "l"(gmem_ptr), "r"(src_bytes) : "memory");
#else
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 : : "r"(saddr), "l"(gmem_ptr), "r"(src_bytes) : "memory");
#endif
}

__device__ __forceinline__ uint32_t transpose_4x4_bytes_v36(uint32_t w, int sub) {
    const uint32_t p = __shfl_xor_sync(0xffffffffu, w, 8);
    const uint32_t t = (sub < 2) ? __byte_perm(w, p, 0x5140u) : __byte_perm(p, w, 0x7362u);
    const uint32_t q = __shfl_xor_sync(0xffffffffu, t, 4);
    return ((sub & 1) == 0) ? __byte_perm(t, q, 0x5140u) : __byte_perm(q, t, 0x7362u);
}

static constexpr int V36_GDN_CK = 32;
static constexpr int V36_GDN_LD = 136;

__device__ __forceinline__ void ldmatrix_m8n8_x4_bf16_v36(
    const void* smem_ptr, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3
) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
        : "r"(addr)
    );
}

__device__ __forceinline__ void ldmatrix_m8n8_x4_trans_bf16_v36(
    const void* smem_ptr, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3
) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
        : "r"(addr)
    );
}

extern "C" __global__ __launch_bounds__(32, 1) void calibrate_globaltimer_v13_sm120(
    unsigned long long* __restrict__ out
) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    const unsigned long long t0 = globaltimer_ns_v13_sm120();
    unsigned long long prev = t0;
    unsigned long long min_delta = ~0ull;
    for (int i = 0; i < 10000; ++i) {
        const unsigned long long t = globaltimer_ns_v13_sm120();
        const unsigned long long d = t - prev;
        if (d != 0ull && d < min_delta) min_delta = d;
        prev = t;
    }
    out[0] = (min_delta == ~0ull) ? 0ull : min_delta;
    out[1] = prev - t0;
}

extern "C" __global__ __launch_bounds__(32, 1) void trace_stamp_v13_sm120(unsigned int phase) {
    trace_stamp_slot_v13_sm120(phase);
}

extern "C" __global__ void kv_fp8_scatter_gather_all_layers_sm120(
    const uint64_t* __restrict__ contig_k_ptrs,
    const uint64_t* __restrict__ contig_v_ptrs,
    const uint64_t* __restrict__ contig_ks_ptrs,
    const uint64_t* __restrict__ contig_vs_ptrs,
    const uint64_t* __restrict__ paged_k_ptrs,
    const uint64_t* __restrict__ paged_v_ptrs,
    const uint64_t* __restrict__ paged_ks_ptrs,
    const uint64_t* __restrict__ paged_vs_ptrs,
    const uint32_t* __restrict__ copy_descs,
    int num_descs,
    int direction
) {
    const int desc_idx = (int)blockIdx.x;
    const int layer = (int)blockIdx.y;
    if (desc_idx >= num_descs) return;

    const uint32_t src_row_base = copy_descs[desc_idx * 4 + 0];
    const uint32_t dst_row_base = copy_descs[desc_idx * 4 + 1];
    const uint32_t rows = copy_descs[desc_idx * 4 + 2];

    uint8_t* ck = (uint8_t*)contig_k_ptrs[layer];
    uint8_t* cv = (uint8_t*)contig_v_ptrs[layer];
    uint8_t* cks = (uint8_t*)contig_ks_ptrs[layer];
    uint8_t* cvs = (uint8_t*)contig_vs_ptrs[layer];

    uint8_t* pk = (uint8_t*)paged_k_ptrs[layer];
    uint8_t* pv = (uint8_t*)paged_v_ptrs[layer];
    uint8_t* pks = (uint8_t*)paged_ks_ptrs[layer];
    uint8_t* pvs = (uint8_t*)paged_vs_ptrs[layer];

    const uint32_t row_in_tile = threadIdx.x >> 4;
    const uint32_t lane = threadIdx.x & 15u;

    for (uint32_t r_base = 0; r_base < rows; r_base += 16u) {
        const uint32_t r = r_base + row_in_tile;
        if (r >= rows) continue;

        const uint64_t crow = (uint64_t)(src_row_base + r);
        const uint64_t prow = (uint64_t)(dst_row_base + r);

        const uint4* src_k = (const uint4*)((direction == 0 ? ck : pk) + (direction == 0 ? crow : prow) * 512ull);
        uint4* dst_k = (uint4*)((direction == 0 ? pk : ck) + (direction == 0 ? prow : crow) * 512ull);
        const uint4* src_v = (const uint4*)((direction == 0 ? cv : pv) + (direction == 0 ? crow : prow) * 512ull);
        uint4* dst_v = (uint4*)((direction == 0 ? pv : cv) + (direction == 0 ? prow : crow) * 512ull);

        dst_k[lane] = src_k[lane];
        dst_k[lane + 16u] = src_k[lane + 16u];
        dst_v[lane] = src_v[lane];
        dst_v[lane + 16u] = src_v[lane + 16u];

        if (lane == 0u) {
            const uint2* src_ks = (const uint2*)((direction == 0 ? cks : pks) + (direction == 0 ? crow : prow) * 8ull);
            uint2* dst_ks = (uint2*)((direction == 0 ? pks : cks) + (direction == 0 ? prow : crow) * 8ull);
            const uint2* src_vs = (const uint2*)((direction == 0 ? cvs : pvs) + (direction == 0 ? crow : prow) * 8ull);
            uint2* dst_vs = (uint2*)((direction == 0 ? pvs : cvs) + (direction == 0 ? prow : crow) * 8ull);
            *dst_ks = *src_ks;
            *dst_vs = *src_vs;
        }
    }
}

extern "C" __global__ void ssm_conv_copy_all_layers_sm120(
    const uint64_t* __restrict__ src_ptrs,
    const uint64_t* __restrict__ dst_ptrs,
    const uint32_t* __restrict__ byte_lens,
    int num_regions,
    int blocks_per_region
) {
    const int region = (int)blockIdx.x / blocks_per_region;
    const int sub = (int)blockIdx.x % blocks_per_region;
    if (region >= num_regions) return;

    const uint32_t nbytes = byte_lens[region];
    const uint32_t nvec = nbytes >> 4;
    const uint4* src = (const uint4*)src_ptrs[region];
    uint4* dst = (uint4*)dst_ptrs[region];

    const uint32_t stride = (uint32_t)(blocks_per_region * blockDim.x);
    for (uint32_t i = (uint32_t)(sub * blockDim.x + threadIdx.x); i < nvec; i += stride) {
        dst[i] = src[i];
    }
}

extern "C" __global__ void copy_mapped_slices_sm120(
    const uint8_t* __restrict__ mapped_base,
    const uint64_t* __restrict__ dst_ptrs,
    const uint32_t* __restrict__ src_offs,
    const uint32_t* __restrict__ byte_lens,
    int num_slices
) {
    const int slice_idx = (int)blockIdx.x;
    if (slice_idx >= num_slices) return;

    const uint8_t* src = mapped_base + (uint64_t)src_offs[slice_idx];
    uint8_t* dst = (uint8_t*)dst_ptrs[slice_idx];
    const uint32_t len = byte_lens[slice_idx];

    const uint32_t n4 = len >> 2;
    const uint32_t* src4 = (const uint32_t*)src;
    uint32_t* dst4 = (uint32_t*)dst;
    for (uint32_t i = threadIdx.x; i < n4; i += blockDim.x) {
        dst4[i] = src4[i];
    }
    const uint32_t tail_base = n4 << 2;
    for (uint32_t i = tail_base + threadIdx.x; i < len; i += blockDim.x) {
        dst[i] = src[i];
    }
}
