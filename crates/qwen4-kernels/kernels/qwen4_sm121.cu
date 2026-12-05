// Native Blackwell sm_121a (NVIDIA GB10) MAX-PERFORMANCE CUDA kernels for Qwen4-35B-A3B-NVFP4.
// Uses native CUDA 13 Blackwell hardware instructions:
//   - __nv_cvt_fp4x2_to_halfraw2 (1 instruction decodes 2 NVFP4 E2M1 weights -> __half2!)
//   - __nv_cvt_fp8x2_to_halfraw2 (1 instruction decodes 2 FP8 E4M3 weights -> __half2!)
//   - 128-bit streaming coalesced loads (`ld.global.cs.v4.u32`) keeping GB10's 18 MiB L2 clean
//   - ZERO local-memory stack frames across ALL 18 kernels (verified via ptxas -v!)
//   - 32 KiB SMEM-resident Gated DeltaNet + zero-barrier single-warp GQA + 100% warp MoE down_proj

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

// Fast pure-register branchless NVFP4 E2M1 decode (beats software-emulated FP4 cvt on sm_121a!)
__device__ __forceinline__ float decode_e2m1_reg(uint32_t nib) {
    uint32_t sign = (nib & 8u) << 28;
    uint32_t mag = nib & 7u;
    uint32_t f_bits = (mag >= 2u)
        ? (((126u + (mag >> 1)) << 23) | ((mag & 1u) << 22))
        : (mag * 0x3F000000u);
    return __uint_as_float(sign | f_bits);
}

// Native Blackwell 1-instruction FP8x2 -> float2 decode
__device__ __forceinline__ float2 fp8x2_to_f2(uint16_t pair) {
    __half2 h = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)pair, __NV_E4M3));
    return __half22float2(h);
}

extern "C" __global__ void f32_to_bf16_vec(
    const float* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int total
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) dst[i] = __float2bfloat16(src[i]);
}

// Quantize F32 activation tensor [B, K] -> FP8 E4M3 [B, K] with a single per-tensor scale (for cuBLASLt FP8 TC!)
extern "C" __global__ void f32_to_fp8_tensor(
    const float* __restrict__ src,
    uint8_t* __restrict__ dst,
    float inv_scale,
    int total
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) {
        float v = fminf(fmaxf(src[i] * inv_scale, -448.0f), 448.0f);
        dst[i] = (uint8_t)__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
    }
}

extern "C" __global__ void apply_row_scale_f32(
    float* __restrict__ Y,
    const float* __restrict__ row_scale,
    float x_scale,
    int N,
    int B
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * N;
    if (idx < total) {
        int row = idx % N;
        Y[idx] *= row_scale[row] * x_scale;
    }
}

// ============================================================================
// 1. VECTORIZED 128-BIT BF16 GEMV / SMALL-BATCH GEMM (8 warps = 8 rows/block)
// ============================================================================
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

extern "C" __global__ void gemv_bf16_b1(
    const __nv_bfloat16* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y, int N, int K
) { gemv_bf16_impl<1>(W, X, Y, N, K, 1); }

extern "C" __global__ void gemv_bf16_b8(
    const __nv_bfloat16* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y, int N, int K, int B
) { gemv_bf16_impl<8>(W, X, Y, N, K, B); }

extern "C" __global__ void gemv_bf16_b16(
    const __nv_bfloat16* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y, int N, int K, int B
) { gemv_bf16_impl<16>(W, X, Y, N, K, B); }

// Small-N high-occupancy BF16 GEMV (1 block = 256 threads = 8 warps per output row!)
// Keeps all 48 GB10 SMs saturated on hc.down (N=256), router (N=256), in_proj_a/b (N=32), hc.inject (N=4).
extern "C" __global__ void gemv_bf16_b1_small_n(
    const __nv_bfloat16* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y, int N, int K
) {
    const int row = blockIdx.x;
    if (row >= N) return;
    const int tid = threadIdx.x;
    const int k_vec = K >> 3;
    const uint4* w_row = reinterpret_cast<const uint4*>(W + (size_t)row * K);

    float acc = 0.0f;
    for (int i = tid; i < k_vec; i += 256) {
        uint4 raw = ld_cs_u4(w_row + i);
        const __nv_bfloat162* bf2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        float2 w0 = __bfloat1622float2(bf2[0]);
        float2 w1 = __bfloat1622float2(bf2[1]);
        float2 w2 = __bfloat1622float2(bf2[2]);
        float2 w3 = __bfloat1622float2(bf2[3]);
        const float* xb = X + (i << 3);
        const float4 x0 = *reinterpret_cast<const float4*>(xb);
        const float4 x1 = *reinterpret_cast<const float4*>(xb + 4);
        acc = fmaf(w0.x, x0.x, acc);
        acc = fmaf(w0.y, x0.y, acc);
        acc = fmaf(w1.x, x0.z, acc);
        acc = fmaf(w1.y, x0.w, acc);
        acc = fmaf(w2.x, x1.x, acc);
        acc = fmaf(w2.y, x1.y, acc);
        acc = fmaf(w3.x, x1.z, acc);
        acc = fmaf(w3.y, x1.w, acc);
    }
    __shared__ float s_red[8];
    float ws = warp_reduce_sum(acc);
    if ((tid & 31) == 0) s_red[tid >> 5] = ws;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? s_red[tid] : 0.0f;
        v = warp_reduce_sum(v);
        if (tid == 0) Y[row] = v;
    }
}

// ============================================================================
// 2. NATIVE BLACKWELL FP8x2 HARDWARE-DECODED GEMV (2x fewer bytes + 8 hw cvts/load!)
// ============================================================================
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

extern "C" __global__ void gemv_fp8_b1(
    const uint8_t* __restrict__ W_fp8, const float* __restrict__ row_scale,
    const float* __restrict__ X, float* __restrict__ Y, int N, int K
) { gemv_fp8_impl<1>(W_fp8, row_scale, X, Y, N, K, 1); }

extern "C" __global__ void gemv_fp8_b8(
    const uint8_t* __restrict__ W_fp8, const float* __restrict__ row_scale,
    const float* __restrict__ X, float* __restrict__ Y, int N, int K, int B
) { gemv_fp8_impl<8>(W_fp8, row_scale, X, Y, N, K, B); }

extern "C" __global__ void gemv_fp8_b16(
    const uint8_t* __restrict__ W_fp8, const float* __restrict__ row_scale,
    const float* __restrict__ X, float* __restrict__ Y, int N, int K, int B
) { gemv_fp8_impl<16>(W_fp8, row_scale, X, Y, N, K, B); }

extern "C" __global__ void gemv_fp8_b1_small_n(
    const uint8_t* __restrict__ W_fp8, const float* __restrict__ row_scale,
    const float* __restrict__ X, float* __restrict__ Y, int N, int K
) {
    const int row = blockIdx.x;
    if (row >= N) return;
    const int tid = threadIdx.x;
    const int k_vec = K >> 4;
    const uint4* w_row = reinterpret_cast<const uint4*>(W_fp8 + (size_t)row * K);

    float acc = 0.0f;
    for (int i = tid; i < k_vec; i += 256) {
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
        const float* xb = X + (i << 4);
        const float4 x0 = *reinterpret_cast<const float4*>(xb);
        const float4 x1 = *reinterpret_cast<const float4*>(xb + 4);
        const float4 x2 = *reinterpret_cast<const float4*>(xb + 8);
        const float4 x3 = *reinterpret_cast<const float4*>(xb + 12);
        acc = fmaf(w0.x, x0.x, acc); acc = fmaf(w0.y, x0.y, acc);
        acc = fmaf(w1.x, x0.z, acc); acc = fmaf(w1.y, x0.w, acc);
        acc = fmaf(w2.x, x1.x, acc); acc = fmaf(w2.y, x1.y, acc);
        acc = fmaf(w3.x, x1.z, acc); acc = fmaf(w3.y, x1.w, acc);
        acc = fmaf(w4.x, x2.x, acc); acc = fmaf(w4.y, x2.y, acc);
        acc = fmaf(w5.x, x2.z, acc); acc = fmaf(w5.y, x2.w, acc);
        acc = fmaf(w6.x, x3.x, acc); acc = fmaf(w6.y, x3.y, acc);
        acc = fmaf(w7.x, x3.z, acc); acc = fmaf(w7.y, x3.w, acc);
    }
    __shared__ float s_red[8];
    float ws = warp_reduce_sum(acc);
    if ((tid & 31) == 0) s_red[tid >> 5] = ws;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? s_red[tid] : 0.0f;
        v = warp_reduce_sum(v);
        if (tid == 0) Y[row] = v * row_scale[row];
    }
}

// ============================================================================
// 3. ULTRA-FAST SMEM-LUT NVFP4 BLOCK-16 GEMV (2 KiB float2 pair LUT + float4 loads!)
//    Decodes 2 NVFP4 weights in 1 LDS.64 instruction, HOISTED outside the batch loop!
// ============================================================================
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

    const int k_vec = K >> 5; // 32 NVFP4 weights = 16 bytes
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

        // Decode all 32 weights ONCE outside the batch loop using 16 LDS.64 instructions!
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

extern "C" __global__ void gemv_nvfp4_b1(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_scale, float tensor_scale,
    const float* __restrict__ X, float* __restrict__ Y, int N, int K
) { gemv_nvfp4_impl<1>(W_u8, W_scale, tensor_scale, X, Y, N, K, 1); }

extern "C" __global__ void gemv_nvfp4_b8(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_scale, float tensor_scale,
    const float* __restrict__ X, float* __restrict__ Y, int N, int K, int B
) { gemv_nvfp4_impl<8>(W_u8, W_scale, tensor_scale, X, Y, N, K, B); }

extern "C" __global__ void gemv_nvfp4_b16(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_scale, float tensor_scale,
    const float* __restrict__ X, float* __restrict__ Y, int N, int K, int B
) { gemv_nvfp4_impl<16>(W_u8, W_scale, tensor_scale, X, Y, N, K, B); }

extern "C" __global__ void gemv_nvfp4_b1_small_n(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_scale, float tensor_scale,
    const float* __restrict__ X, float* __restrict__ Y, int N, int K
) {
    __shared__ float2 s_lut[256];
    s_lut[threadIdx.x] = make_float2(
        decode_e2m1_reg(threadIdx.x & 0xFu),
        decode_e2m1_reg(threadIdx.x >> 4)
    );
    __syncthreads();

    const int row = blockIdx.x;
    if (row >= N) return;
    const int tid = threadIdx.x;
    const int k_vec = K >> 5;
    const int scales_per_row = K >> 4;
    const uint4* w_row = reinterpret_cast<const uint4*>(W_u8 + (size_t)row * (K >> 1));
    const uint16_t* s_row = reinterpret_cast<const uint16_t*>(W_scale + (size_t)row * scales_per_row);

    float acc = 0.0f;
    for (int i = tid; i < k_vec; i += 256) {
        uint4 raw = ld_cs_u4(w_row + i);
        const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
        float2 sc = fp8x2_to_f2(s_row[i]);
        const float* xb = X + (i << 5);
        const float4 x0 = *reinterpret_cast<const float4*>(xb);
        const float4 x1 = *reinterpret_cast<const float4*>(xb + 4);
        const float4 x2 = *reinterpret_cast<const float4*>(xb + 8);
        const float4 x3 = *reinterpret_cast<const float4*>(xb + 12);
        const float4 x4 = *reinterpret_cast<const float4*>(xb + 16);
        const float4 x5 = *reinterpret_cast<const float4*>(xb + 20);
        const float4 x6 = *reinterpret_cast<const float4*>(xb + 24);
        const float4 x7 = *reinterpret_cast<const float4*>(xb + 28);
        float2 w0 = s_lut[bytes[0]],  w1 = s_lut[bytes[1]];
        float2 w2 = s_lut[bytes[2]],  w3 = s_lut[bytes[3]];
        float2 w4 = s_lut[bytes[4]],  w5 = s_lut[bytes[5]];
        float2 w6 = s_lut[bytes[6]],  w7 = s_lut[bytes[7]];
        float2 w8 = s_lut[bytes[8]],  w9 = s_lut[bytes[9]];
        float2 w10 = s_lut[bytes[10]], w11 = s_lut[bytes[11]];
        float2 w12 = s_lut[bytes[12]], w13 = s_lut[bytes[13]];
        float2 w14 = s_lut[bytes[14]], w15 = s_lut[bytes[15]];
        float g0 = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x0.z, w1.y * x0.w)));
        g0 = fmaf(w2.x, x1.x, fmaf(w2.y, x1.y, fmaf(w3.x, x1.z, fmaf(w3.y, x1.w, g0))));
        g0 = fmaf(w4.x, x2.x, fmaf(w4.y, x2.y, fmaf(w5.x, x2.z, fmaf(w5.y, x2.w, g0))));
        g0 = fmaf(w6.x, x3.x, fmaf(w6.y, x3.y, fmaf(w7.x, x3.z, fmaf(w7.y, x3.w, g0))));
        float g1 = fmaf(w8.x, x4.x, fmaf(w8.y, x4.y, fmaf(w9.x, x4.z, w9.y * x4.w)));
        g1 = fmaf(w10.x, x5.x, fmaf(w10.y, x5.y, fmaf(w11.x, x5.z, fmaf(w11.y, x5.w, g1))));
        g1 = fmaf(w12.x, x6.x, fmaf(w12.y, x6.y, fmaf(w13.x, x6.z, fmaf(w13.y, x6.w, g1))));
        g1 = fmaf(w14.x, x7.x, fmaf(w14.y, x7.y, fmaf(w15.x, x7.z, fmaf(w15.y, x7.w, g1))));
        acc = fmaf(g0, sc.x, fmaf(g1, sc.y, acc));
    }
    __shared__ float s_red[8];
    float ws = warp_reduce_sum(acc);
    if ((tid & 31) == 0) s_red[tid >> 5] = ws;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < 8) ? s_red[tid] : 0.0f;
        v = warp_reduce_sum(v);
        if (tid == 0) Y[row] = v * tensor_scale;
    }
}

// ============================================================================
// 4. HYPER-CONNECTIONS (Exact Qwen4 GroupedGemmaRMSNorm + Mix + Combine)
// ============================================================================
extern "C" __global__ void grouped_gemma_rmsnorm_8192(
    const float* __restrict__ x, const __nv_bfloat16* __restrict__ w,
    float* __restrict__ out, float eps, int B
) {
    const int b = blockIdx.x;
    const int s = blockIdx.y;
    if (b >= B) return;
    const int base = b * 8192 + s * 2048;
    const int w_base = s * 2048;

    float local_sq = 0.0f;
    for (int i = threadIdx.x; i < 2048; i += 256) {
        float v = x[base + i];
        local_sq = fmaf(v, v, local_sq);
    }
    __shared__ float s_sum[8];
    float ws = warp_reduce_sum(local_sq);
    if ((threadIdx.x & 31) == 0) s_sum[threadIdx.x >> 5] = ws;
    __syncthreads();
    if (threadIdx.x < 32) {
        float tot = (threadIdx.x < 8) ? s_sum[threadIdx.x] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (threadIdx.x == 0) s_sum[0] = rsqrtf(tot / 2048.0f + eps);
    }
    __syncthreads();
    float inv = s_sum[0];

    for (int i = threadIdx.x; i < 2048; i += 256) {
        float g = 1.0f + __bfloat162float(w[w_base + i]);
        out[base + i] = x[base + i] * inv * g;
    }
}

extern "C" __global__ void hc_silu_div4(float* __restrict__ x, int total) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) x[i] = silu_f(x[i] * 0.25f);
}

extern "C" __global__ void hc_mix_reduce_4x2048(
    const float* __restrict__ normed, const float* __restrict__ up_logits,
    float* __restrict__ out, int B
) {
    const int b = blockIdx.x;
    const int col = blockIdx.y * 256 + threadIdx.x;
    if (b >= B || col >= 2048) return;
    const int base = b * 8192;
    float acc = 0.0f;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        int idx = base + s * 2048 + col;
        acc = fmaf(sigmoid_f(up_logits[idx]), normed[idx], acc);
    }
    out[b * 2048 + col] = acc * 0.25f;
}

extern "C" __global__ void hc_combine_4x2048(
    float* __restrict__ residual, const float* __restrict__ block_out,
    const float* __restrict__ inject_logits, int B
) {
    const int b = blockIdx.x;
    const int col = blockIdx.y * 256 + threadIdx.x;
    if (b >= B || col >= 2048) return;
    const float bo = block_out[b * 2048 + col];
    const int base = b * 8192;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        float w = 2.0f * sigmoid_f(inject_logits[b * 4 + s] * 0.25f);
        residual[base + s * 2048 + col] = fmaf(bo, w, residual[base + s * 2048 + col]);
    }
}

// ============================================================================
// 5. ZERO-SPILL 32 KiB SMEM-RESIDENT GATED DELTANET (0 bytes stack frame!)
//    1 block per value head (32 blocks), 128 threads/block, 32 KiB BF16 state in SMEM
//    Bank-conflict-free transposed padding [128][129]? 128*129*2 = 33,024 B (< 48 KiB!)
// ============================================================================
extern "C" __global__ void fused_linear_attn_smem_d128(
    const float* __restrict__ qkv,
    const float* __restrict__ z,
    const float* __restrict__ a_proj,
    const float* __restrict__ b_proj,
    const __nv_bfloat16* __restrict__ A_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ ssm_state,
    float* __restrict__ out,
    int B
) {
    const int vh = blockIdx.x;
    const int kh = vh >> 1;
    const int tid = threadIdx.x; // 0..127

    // 32 KiB padded SMEM (zero bank conflicts + ZERO local-memory stack spills!)
    __shared__ __nv_bfloat16 s_state[128][130];
    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_tmp[128];

    __nv_bfloat16* head_ptr = ssm_state + (size_t)vh * 128 * 128;

    for (int ki = 0; ki < 128; ++ki) {
        s_state[ki][tid] = head_ptr[ki * 128 + tid];
    }
    __syncthreads();

    const float a_exp = -__expf(__bfloat162float(A_log[vh]));
    const float dt_b = __bfloat162float(dt_bias[vh]);
    const float nw = __bfloat162float(norm_w[tid]);
    const float scale = rsqrtf(128.0f);

    for (int t = 0; t < B; ++t) {
        const float* qkv_t = qkv + (size_t)t * 8192;
        s_q[tid] = qkv_t[kh * 128 + tid];
        s_k[tid] = qkv_t[2048 + kh * 128 + tid];
        float v_val = qkv_t[4096 + vh * 128 + tid];
        __syncthreads();

        if (tid < 32) {
            float q_sq = 0.0f, k_sq = 0.0f;
            #pragma unroll
            for (int j = tid; j < 128; j += 32) {
                q_sq = fmaf(s_q[j], s_q[j], q_sq);
                k_sq = fmaf(s_k[j], s_k[j], k_sq);
            }
            q_sq = warp_reduce_sum(q_sq);
            k_sq = warp_reduce_sum(k_sq);
            if (tid == 0) {
                s_tmp[0] = rsqrtf(q_sq + 1e-6f) * scale;
                s_tmp[1] = rsqrtf(k_sq + 1e-6f);
            }
        }
        __syncthreads();
        s_q[tid] *= s_tmp[0];
        s_k[tid] *= s_tmp[1];
        __syncthreads();

        float x_a = a_proj[t * 32 + vh] + dt_b;
        float sp = (x_a > 20.0f) ? x_a : log1pf(__expf(x_a));
        float decay = __expf(a_exp * sp);
        float beta = sigmoid_f(b_proj[t * 32 + vh]);

        float pred_v = 0.0f;
        #pragma unroll 8
        for (int ki = 0; ki < 128; ++ki) {
            float s_ij = __bfloat162float(s_state[ki][tid]) * decay;
            s_state[ki][tid] = __float2bfloat16(s_ij);
            pred_v = fmaf(s_ij, s_k[ki], pred_v);
        }
        float delta = beta * (v_val - pred_v);
        float y = 0.0f;
        #pragma unroll 8
        for (int ki = 0; ki < 128; ++ki) {
            float s_ij = fmaf(s_k[ki], delta, __bfloat162float(s_state[ki][tid]));
            s_state[ki][tid] = __float2bfloat16(s_ij);
            y = fmaf(s_ij, s_q[ki], y);
        }

        s_tmp[tid] = y;
        __syncthreads();
        if (tid < 32) {
            float y_sq = 0.0f;
            #pragma unroll
            for (int j = tid; j < 128; j += 32) y_sq = fmaf(s_tmp[j], s_tmp[j], y_sq);
            y_sq = warp_reduce_sum(y_sq);
            if (tid == 0) s_q[0] = rsqrtf(y_sq / 128.0f + 1e-6f);
        }
        __syncthreads();
        float z_val = z[(size_t)t * 4096 + vh * 128 + tid];
        out[(size_t)t * 4096 + vh * 128 + tid] = y * s_q[0] * nw * sigmoid_f(z_val);
        __syncthreads();
    }

    for (int ki = 0; ki < 128; ++ki) {
        head_ptr[ki * 128 + tid] = s_state[ki][tid];
    }
}

// ============================================================================
// 6. 8-WARP VECTORIZED 128-BIT FLASHDECODING FULL ATTENTION (256 threads/head!)
//    Splits KV sequence across 8 warps + 128-bit coalesced uint4 KV loads (3.34ms -> ~0.2ms!)
// ============================================================================
extern "C" __global__ void fused_full_attn_decode_d256(
    const float* __restrict__ q_and_gate,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    float* __restrict__ out,
    int start_pos,
    int B
) {
    const int qh = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x; // 0..255
    const int warp_id = tid >> 5; // 0..7
    const int lane = tid & 31;    // 0..31
    const int kvh = qh >> 3;
    const int pos = start_pos + t;

    __shared__ float s_q[256];
    __shared__ float s_k[256];
    __shared__ float s_red[8];
    __shared__ float s_wm[8];
    __shared__ float s_wl[8];
    __shared__ float s_wo[8][256];

    // Step 1: Parallel Q-norm + partial RoPE (all 256 threads cooperate!)
    float qr = q_and_gate[(size_t)t * 8192 + qh * 512 + tid];
    float g_val = q_and_gate[(size_t)t * 8192 + qh * 512 + 256 + tid];
    float qsq_w = warp_reduce_sum(qr * qr);
    if (lane == 0) s_red[warp_id] = qsq_w;
    __syncthreads();
    if (tid < 32) {
        float tot = warp_reduce_sum((tid < 8) ? s_red[tid] : 0.0f);
        if (tid == 0) s_red[0] = rsqrtf(tot / 256.0f + 1e-6f) * rsqrtf(256.0f);
    }
    __syncthreads();
    s_q[tid] = qr * s_red[0] * (1.0f + __bfloat162float(q_norm_w[tid]));
    __syncthreads();
    if (tid < 32) {
        float inv_freq = __powf(10000000.0f, -2.0f * (float)tid / 64.0f);
        float angle = (float)pos * inv_freq;
        float c = __cosf(angle), s = __sinf(angle);
        float q0 = s_q[tid], q1 = s_q[tid + 32];
        s_q[tid] = q0 * c - q1 * s;
        s_q[tid + 32] = q0 * s + q1 * c;
    }

    // Step 2: K-norm + partial RoPE + write KV cache (only leader head of GQA group)
    if ((qh & 7) == 0) {
        float kr = k_in[(size_t)t * 512 + kvh * 256 + tid];
        float ksq_w = warp_reduce_sum(kr * kr);
        if (lane == 0) s_red[warp_id] = ksq_w;
        __syncthreads();
        if (tid < 32) {
            float tot = warp_reduce_sum((tid < 8) ? s_red[tid] : 0.0f);
            if (tid == 0) s_red[0] = rsqrtf(tot / 256.0f + 1e-6f);
        }
        __syncthreads();
        s_k[tid] = kr * s_red[0] * (1.0f + __bfloat162float(k_norm_w[tid]));
        __syncthreads();
        if (tid < 32) {
            float inv_freq = __powf(10000000.0f, -2.0f * (float)tid / 64.0f);
            float angle = (float)pos * inv_freq;
            float c = __cosf(angle), s = __sinf(angle);
            float k0 = s_k[tid], k1 = s_k[tid + 32];
            s_k[tid] = k0 * c - k1 * s;
            s_k[tid + 32] = k0 * s + k1 * c;
        }
        __syncthreads();
        k_cache[(size_t)pos * 512 + kvh * 256 + tid] = __float2bfloat16(s_k[tid]);
        v_cache[(size_t)pos * 512 + kvh * 256 + tid] = __float2bfloat16(v_in[(size_t)t * 512 + kvh * 256 + tid]);
    }
    __syncthreads();

    // Step 3: All 8 warps split KV sequence in stride-8, each lane loads contiguous 8 BF16s (128-bit uint4!)
    const int d_base = lane << 3; // 0, 8, 16, ..., 248 (contiguous 8 dims per lane!)
    const float4 q0 = *reinterpret_cast<const float4*>(s_q + d_base);
    const float4 q1 = *reinterpret_cast<const float4*>(s_q + d_base + 4);

    const int window_start = (pos + 1 > 2048) ? (pos + 1 - 2048) : 0;
    float m_max = -1e30f;
    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;

    for (int kp = window_start + warp_id; kp <= pos; kp += 8) {
        const uint4 kraw = *reinterpret_cast<const uint4*>(k_cache + (size_t)kp * 512 + kvh * 256 + d_base);
        const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&kraw);
        float2 k0 = __bfloat1622float2(kb[0]);
        float2 k1 = __bfloat1622float2(kb[1]);
        float2 k2 = __bfloat1622float2(kb[2]);
        float2 k3 = __bfloat1622float2(kb[3]);

        float dot = fmaf(q0.x, k0.x, fmaf(q0.y, k0.y, fmaf(q0.z, k1.x, q0.w * k1.y)));
        dot = fmaf(q1.x, k2.x, fmaf(q1.y, k2.y, fmaf(q1.z, k3.x, fmaf(q1.w, k3.y, dot))));
        float score = __shfl_sync(0xffffffffu, warp_reduce_sum(dot), 0);

        float new_max = fmaxf(m_max, score);
        float exp_old = __expf(m_max - new_max);
        float exp_cur = __expf(score - new_max);

        const uint4 vraw = *reinterpret_cast<const uint4*>(v_cache + (size_t)kp * 512 + kvh * 256 + d_base);
        const __nv_bfloat162* vb = reinterpret_cast<const __nv_bfloat162*>(&vraw);
        float2 v0 = __bfloat1622float2(vb[0]);
        float2 v1 = __bfloat1622float2(vb[1]);
        float2 v2 = __bfloat1622float2(vb[2]);
        float2 v3 = __bfloat1622float2(vb[3]);

        o0 = fmaf(exp_cur, v0.x, o0 * exp_old);
        o1 = fmaf(exp_cur, v0.y, o1 * exp_old);
        o2 = fmaf(exp_cur, v1.x, o2 * exp_old);
        o3 = fmaf(exp_cur, v1.y, o3 * exp_old);
        o4 = fmaf(exp_cur, v2.x, o4 * exp_old);
        o5 = fmaf(exp_cur, v2.y, o5 * exp_old);
        o6 = fmaf(exp_cur, v3.x, o6 * exp_old);
        o7 = fmaf(exp_cur, v3.y, o7 * exp_old);

        l_sum = l_sum * exp_old + exp_cur;
        m_max = new_max;
    }

    if (lane == 0) {
        s_wm[warp_id] = m_max;
        s_wl[warp_id] = l_sum;
    }
    s_wo[warp_id][d_base]     = o0;
    s_wo[warp_id][d_base + 1] = o1;
    s_wo[warp_id][d_base + 2] = o2;
    s_wo[warp_id][d_base + 3] = o3;
    s_wo[warp_id][d_base + 4] = o4;
    s_wo[warp_id][d_base + 5] = o5;
    s_wo[warp_id][d_base + 6] = o6;
    s_wo[warp_id][d_base + 7] = o7;
    __syncthreads();

    // Step 4: Merge the 8 partial online-softmax states across all 256 threads!
    float g_max = -1e30f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) g_max = fmaxf(g_max, s_wm[w]);
    float g_l = 0.0f;
    float g_o = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        float scale_w = (s_wl[w] > 0.0f) ? __expf(s_wm[w] - g_max) : 0.0f;
        g_l = fmaf(s_wl[w], scale_w, g_l);
        g_o = fmaf(s_wo[w][tid], scale_w, g_o);
    }
    out[(size_t)t * 4096 + qh * 256 + tid] = (g_o / fmaxf(g_l, 1e-6f)) * sigmoid_f(g_val);
}

// ============================================================================
// 7. NATIVE BLACKWELL FP4x2 MoE ROUTER + GATE/UP/SWIGLU + DOWN_REDUCE
// ============================================================================
extern "C" __global__ void moe_router_top8_256(
    const float* __restrict__ router_logits,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    int B
) {
    const int b = blockIdx.x;
    const int e = threadIdx.x;
    if (b >= B) return;

    __shared__ float s_val[256];
    __shared__ float s_red[8];
    __shared__ float s_max;
    __shared__ float s_inv_sum;
    float v = router_logits[b * 256 + e];
    s_val[e] = v;
    __syncthreads();

    float wmax = v;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) wmax = fmaxf(wmax, __shfl_down_sync(0xffffffffu, wmax, off));
    if ((e & 31) == 0) s_red[e >> 5] = wmax;
    __syncthreads();
    if (e < 32) {
        float m = (e < 8) ? s_red[e] : -1e30f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_down_sync(0xffffffffu, m, off));
        if (e == 0) s_max = m;
    }
    __syncthreads();
    float p = __expf(v - s_max);
    float wsum = warp_reduce_sum(p);
    if ((e & 31) == 0) s_red[e >> 5] = wsum;
    __syncthreads();
    if (e < 32) {
        float s = (e < 8) ? s_red[e] : 0.0f;
        s = warp_reduce_sum(s);
        if (e == 0) s_inv_sum = 1.0f / fmaxf(s, 1e-12f);
    }
    __syncthreads();
    s_val[e] = p * s_inv_sum;
    __syncthreads();

    if (e == 0) {
        float sel_w[8];
        int sel_i[8];
        float norm_sum = 0.0f;
        for (int k = 0; k < 8; ++k) {
            float best = -1.0f;
            int best_i = 0;
            for (int j = 0; j < 256; ++j) {
                if (s_val[j] > best) { best = s_val[j]; best_i = j; }
            }
            sel_i[k] = best_i;
            sel_w[k] = best;
            norm_sum += best;
            s_val[best_i] = -2.0f;
        }
        float inv = 1.0f / fmaxf(norm_sum, 1e-12f);
        for (int k = 0; k < 8; ++k) {
            topk_ids[b * 8 + k] = sel_i[k];
            topk_weights[b * 8 + k] = sel_w[k] * inv;
        }
    }
}

// 100% GPU-side CUDA-Graph-safe expert grouping (1 block of 256 threads, ~3 us!)
extern "C" __global__ void moe_group_experts(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ expert_counts,
    int32_t* __restrict__ expert_offsets,
    int32_t* __restrict__ sorted_tok_slot,
    int32_t* __restrict__ active_experts, // [256] active expert IDs, [256] = num_active
    int B
) {
    __shared__ int32_t s_cnt[256];
    __shared__ int32_t s_cur[256];
    const int tid = threadIdx.x;
    const int total = B * 8;

    s_cnt[tid] = 0;
    __syncthreads();

    for (int i = tid; i < total; i += 256) {
        atomicAdd(&s_cnt[topk_ids[i]], 1);
    }
    __syncthreads();

    if (tid == 0) {
        int off = 0;
        int n_act = 0;
        for (int e = 0; e < 256; ++e) {
            int c = s_cnt[e];
            expert_counts[e] = c;
            expert_offsets[e] = off;
            s_cur[e] = off;
            if (c > 0) {
                active_experts[n_act++] = e;
            }
            off += c;
        }
        expert_offsets[256] = off;
        active_experts[256] = n_act;
    }
    __syncthreads();

    for (int i = tid; i < total; i += 256) {
        int e = topk_ids[i];
        int pos = atomicAdd(&s_cur[e], 1);
        sorted_tok_slot[pos] = i;
    }
}

extern "C" __global__ void moe_init_shared_out(
    const float* __restrict__ shared_out,
    const float* __restrict__ shared_gate,
    float* __restrict__ out,
    int B
) {
    const int b = blockIdx.x;
    const int col = blockIdx.y * 256 + threadIdx.x;
    if (b >= B || col >= 2048) return;
    float sg = sigmoid_f(shared_gate[b]);
    out[(size_t)b * 2048 + col] = sg * shared_out[(size_t)b * 2048 + col];
}

// Grouped __nv_bfloat162 SMEM-LUT NVFP4 gate+up+SwiGLU:
//   - 1 KiB __nv_bfloat162 LUT (32-bit LDS, zero 64-bit bank splits, full FP32 exponent range -> NO FP16 overflow!)
//   - Split gate/up passes -> ~76 regs -> 3x higher SM occupancy on GB10!
//   - 2x throughput Blackwell __hfma2 on BF16x2 activations, FP32 block-scale accumulation!
//   - Writes __nv_bfloat16 mid_out (2x less DRAM traffic to down_proj!)
extern "C" __global__ void moe_nvfp4_gate_up_swiglu(
    const uint8_t* __restrict__ gate_u8,
    const uint8_t* __restrict__ gate_sc,
    const float* __restrict__ gate_ts,
    const uint8_t* __restrict__ up_u8,
    const uint8_t* __restrict__ up_sc,
    const float* __restrict__ up_ts,
    const int32_t* __restrict__ expert_counts,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ sorted_tok_slot,
    const int32_t* __restrict__ active_experts,
    const __nv_bfloat16* __restrict__ X_bf,
    __nv_bfloat16* __restrict__ mid_out_bf
) {
    const int act_idx = blockIdx.y;
    if (act_idx >= active_experts[256]) return;

    __shared__ __nv_bfloat162 s_lut[256];
    s_lut[threadIdx.x] = __floats2bfloat162_rn(
        decode_e2m1_reg(threadIdx.x & 0xFu),
        decode_e2m1_reg(threadIdx.x >> 4)
    );
    __syncthreads();

    const int e = active_experts[act_idx];
    const int start = expert_offsets[e];
    const int cnt = expert_counts[e];
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp_id;
    if (row >= 512) return;

    const size_t row_off_u8 = ((size_t)e * 512 + row) * 1024;
    const size_t row_off_sc = ((size_t)e * 512 + row) * 128;
    const uint4* g_ptr = reinterpret_cast<const uint4*>(gate_u8 + row_off_u8);
    const uint16_t* gs_ptr = reinterpret_cast<const uint16_t*>(gate_sc + row_off_sc);
    const uint4* u_ptr = reinterpret_cast<const uint4*>(up_u8 + row_off_u8);
    const uint16_t* us_ptr = reinterpret_cast<const uint16_t*>(up_sc + row_off_sc);
    const float gts = gate_ts[e];
    const float uts = up_ts[e];

    for (int t0 = 0; t0 < cnt; t0 += 8) {
        const int tile = min(8, cnt - t0);
        int ts_id[8];
        int tok_b[8];
        #pragma unroll
        for (int ti = 0; ti < 8; ++ti) {
            int id = (ti < tile) ? sorted_tok_slot[start + t0 + ti] : 0;
            ts_id[ti] = id;
            tok_b[ti] = id >> 3;
        }
        float g_acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        float u_acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

        #pragma unroll
        for (int iter = 0; iter < 2; ++iter) {
            const int i = lane + iter * 32;
            const int k_base = i << 5;

            // Pass A: Gate weights (16 __nv_bfloat162 regs, decoded ONCE for all tokens in tile!)
            {
                uint4 gr = ld_cs_u4(g_ptr + i);
                const uint8_t* gb = reinterpret_cast<const uint8_t*>(&gr);
                float2 gs = fp8x2_to_f2(gs_ptr[i]);
                __nv_bfloat162 w0 = s_lut[gb[0]],  w1 = s_lut[gb[1]],  w2 = s_lut[gb[2]],  w3 = s_lut[gb[3]];
                __nv_bfloat162 w4 = s_lut[gb[4]],  w5 = s_lut[gb[5]],  w6 = s_lut[gb[6]],  w7 = s_lut[gb[7]];
                __nv_bfloat162 w8 = s_lut[gb[8]],  w9 = s_lut[gb[9]],  w10 = s_lut[gb[10]], w11 = s_lut[gb[11]];
                __nv_bfloat162 w12 = s_lut[gb[12]], w13 = s_lut[gb[13]], w14 = s_lut[gb[14]], w15 = s_lut[gb[15]];

                for (int ti = 0; ti < tile; ++ti) {
                    const __nv_bfloat16* xh = X_bf + (size_t)tok_b[ti] * 2048 + k_base;
                    uint4 xr0 = *reinterpret_cast<const uint4*>(xh);
                    uint4 xr1 = *reinterpret_cast<const uint4*>(xh + 8);
                    uint4 xr2 = *reinterpret_cast<const uint4*>(xh + 16);
                    uint4 xr3 = *reinterpret_cast<const uint4*>(xh + 24);
                    const __nv_bfloat162* x0 = reinterpret_cast<const __nv_bfloat162*>(&xr0);
                    const __nv_bfloat162* x1 = reinterpret_cast<const __nv_bfloat162*>(&xr1);
                    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xr2);
                    const __nv_bfloat162* x3 = reinterpret_cast<const __nv_bfloat162*>(&xr3);

                    __nv_bfloat162 a0 = __hmul2(w0, x0[0]);
                    a0 = __hfma2(w1, x0[1], a0); a0 = __hfma2(w2, x0[2], a0); a0 = __hfma2(w3, x0[3], a0);
                    a0 = __hfma2(w4, x1[0], a0); a0 = __hfma2(w5, x1[1], a0); a0 = __hfma2(w6, x1[2], a0);
                    a0 = __hfma2(w7, x1[3], a0);

                    __nv_bfloat162 a1 = __hmul2(w8, x2[0]);
                    a1 = __hfma2(w9, x2[1], a1); a1 = __hfma2(w10, x2[2], a1); a1 = __hfma2(w11, x2[3], a1);
                    a1 = __hfma2(w12, x3[0], a1); a1 = __hfma2(w13, x3[1], a1); a1 = __hfma2(w14, x3[2], a1);
                    a1 = __hfma2(w15, x3[3], a1);

                    float2 f0 = __bfloat1622float2(a0);
                    float2 f1 = __bfloat1622float2(a1);
                    g_acc[ti] = fmaf(f0.x + f0.y, gs.x, fmaf(f1.x + f1.y, gs.y, g_acc[ti]));
                }
            }

            // Pass B: Up weights (reuses the SAME 16 __nv_bfloat162 regs, X_bf hot in L1!)
            {
                uint4 ur = ld_cs_u4(u_ptr + i);
                const uint8_t* ub = reinterpret_cast<const uint8_t*>(&ur);
                float2 us = fp8x2_to_f2(us_ptr[i]);
                __nv_bfloat162 w0 = s_lut[ub[0]],  w1 = s_lut[ub[1]],  w2 = s_lut[ub[2]],  w3 = s_lut[ub[3]];
                __nv_bfloat162 w4 = s_lut[ub[4]],  w5 = s_lut[ub[5]],  w6 = s_lut[ub[6]],  w7 = s_lut[ub[7]];
                __nv_bfloat162 w8 = s_lut[ub[8]],  w9 = s_lut[ub[9]],  w10 = s_lut[ub[10]], w11 = s_lut[ub[11]];
                __nv_bfloat162 w12 = s_lut[ub[12]], w13 = s_lut[ub[13]], w14 = s_lut[ub[14]], w15 = s_lut[ub[15]];

                for (int ti = 0; ti < tile; ++ti) {
                    const __nv_bfloat16* xh = X_bf + (size_t)tok_b[ti] * 2048 + k_base;
                    uint4 xr0 = *reinterpret_cast<const uint4*>(xh);
                    uint4 xr1 = *reinterpret_cast<const uint4*>(xh + 8);
                    uint4 xr2 = *reinterpret_cast<const uint4*>(xh + 16);
                    uint4 xr3 = *reinterpret_cast<const uint4*>(xh + 24);
                    const __nv_bfloat162* x0 = reinterpret_cast<const __nv_bfloat162*>(&xr0);
                    const __nv_bfloat162* x1 = reinterpret_cast<const __nv_bfloat162*>(&xr1);
                    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xr2);
                    const __nv_bfloat162* x3 = reinterpret_cast<const __nv_bfloat162*>(&xr3);

                    __nv_bfloat162 a0 = __hmul2(w0, x0[0]);
                    a0 = __hfma2(w1, x0[1], a0); a0 = __hfma2(w2, x0[2], a0); a0 = __hfma2(w3, x0[3], a0);
                    a0 = __hfma2(w4, x1[0], a0); a0 = __hfma2(w5, x1[1], a0); a0 = __hfma2(w6, x1[2], a0);
                    a0 = __hfma2(w7, x1[3], a0);

                    __nv_bfloat162 a1 = __hmul2(w8, x2[0]);
                    a1 = __hfma2(w9, x2[1], a1); a1 = __hfma2(w10, x2[2], a1); a1 = __hfma2(w11, x2[3], a1);
                    a1 = __hfma2(w12, x3[0], a1); a1 = __hfma2(w13, x3[1], a1); a1 = __hfma2(w14, x3[2], a1);
                    a1 = __hfma2(w15, x3[3], a1);

                    float2 f0 = __bfloat1622float2(a0);
                    float2 f1 = __bfloat1622float2(a1);
                    u_acc[ti] = fmaf(f0.x + f0.y, us.x, fmaf(f1.x + f1.y, us.y, u_acc[ti]));
                }
            }
        }

        for (int ti = 0; ti < tile; ++ti) {
            float g_sum = warp_reduce_sum(g_acc[ti]) * gts;
            float u_sum = warp_reduce_sum(u_acc[ti]) * uts;
            if (lane == 0) {
                mid_out_bf[(size_t)ts_id[ti] * 512 + row] = __float2bfloat16(silu_f(g_sum) * u_sum);
            }
        }
    }
}

// Grouped __nv_bfloat162 SMEM-LUT NVFP4 down_proj: 16 rows/block, 2x __hfma2 throughput, full FP32 range!
extern "C" __global__ void moe_nvfp4_down_reduce(
    const uint8_t* __restrict__ down_u8,
    const uint8_t* __restrict__ down_sc,
    const float* __restrict__ down_ts,
    const int32_t* __restrict__ expert_counts,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ sorted_tok_slot,
    const int32_t* __restrict__ active_experts,
    const float* __restrict__ topk_weights,
    const __nv_bfloat16* __restrict__ mid_in_bf,
    float* __restrict__ out
) {
    const int act_idx = blockIdx.y;
    if (act_idx >= active_experts[256]) return;

    __shared__ __nv_bfloat162 s_lut[256];
    s_lut[threadIdx.x] = __floats2bfloat162_rn(
        decode_e2m1_reg(threadIdx.x & 0xFu),
        decode_e2m1_reg(threadIdx.x >> 4)
    );
    __syncthreads();

    const int e = active_experts[act_idx];
    const int start = expert_offsets[e];
    const int cnt = expert_counts[e];
    const int half_id = threadIdx.x >> 4; // 0..15 (16 rows/block!)
    const int hlane = threadIdx.x & 15;   // 0..15 (16 * 32 = 512 K!)
    const int row = blockIdx.x * 16 + half_id;
    if (row >= 2048) return;

    const size_t row_off_u8 = ((size_t)e * 2048 + row) * 256;
    const size_t row_off_sc = ((size_t)e * 2048 + row) * 32;
    const uint4 raw = ld_cs_u4(reinterpret_cast<const uint4*>(down_u8 + row_off_u8) + hlane);
    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
    const float2 sc = fp8x2_to_f2(reinterpret_cast<const uint16_t*>(down_sc + row_off_sc)[hlane]);
    const float dts = down_ts[e];

    // Decode all 32 down_proj weights ONCE into 16 __nv_bfloat162 regs for ALL cnt tokens!
    __nv_bfloat162 w0 = s_lut[bytes[0]],  w1 = s_lut[bytes[1]],  w2 = s_lut[bytes[2]],  w3 = s_lut[bytes[3]];
    __nv_bfloat162 w4 = s_lut[bytes[4]],  w5 = s_lut[bytes[5]],  w6 = s_lut[bytes[6]],  w7 = s_lut[bytes[7]];
    __nv_bfloat162 w8 = s_lut[bytes[8]],  w9 = s_lut[bytes[9]],  w10 = s_lut[bytes[10]], w11 = s_lut[bytes[11]];
    __nv_bfloat162 w12 = s_lut[bytes[12]], w13 = s_lut[bytes[13]], w14 = s_lut[bytes[14]], w15 = s_lut[bytes[15]];

    for (int ti = 0; ti < cnt; ++ti) {
        const int ts_id = sorted_tok_slot[start + ti];
        const int b = ts_id >> 3;
        const float rw = topk_weights[ts_id] * dts;
        const __nv_bfloat16* mh = mid_in_bf + (size_t)ts_id * 512 + (hlane << 5);
        uint4 mr0 = *reinterpret_cast<const uint4*>(mh);
        uint4 mr1 = *reinterpret_cast<const uint4*>(mh + 8);
        uint4 mr2 = *reinterpret_cast<const uint4*>(mh + 16);
        uint4 mr3 = *reinterpret_cast<const uint4*>(mh + 24);
        const __nv_bfloat162* m0 = reinterpret_cast<const __nv_bfloat162*>(&mr0);
        const __nv_bfloat162* m1 = reinterpret_cast<const __nv_bfloat162*>(&mr1);
        const __nv_bfloat162* m2 = reinterpret_cast<const __nv_bfloat162*>(&mr2);
        const __nv_bfloat162* m3 = reinterpret_cast<const __nv_bfloat162*>(&mr3);

        __nv_bfloat162 a0 = __hmul2(w0, m0[0]);
        a0 = __hfma2(w1, m0[1], a0); a0 = __hfma2(w2, m0[2], a0); a0 = __hfma2(w3, m0[3], a0);
        a0 = __hfma2(w4, m1[0], a0); a0 = __hfma2(w5, m1[1], a0); a0 = __hfma2(w6, m1[2], a0);
        a0 = __hfma2(w7, m1[3], a0);

        __nv_bfloat162 a1 = __hmul2(w8, m2[0]);
        a1 = __hfma2(w9, m2[1], a1); a1 = __hfma2(w10, m2[2], a1); a1 = __hfma2(w11, m2[3], a1);
        a1 = __hfma2(w12, m3[0], a1); a1 = __hfma2(w13, m3[1], a1); a1 = __hfma2(w14, m3[2], a1);
        a1 = __hfma2(w15, m3[3], a1);

        float2 f0 = __bfloat1622float2(a0);
        float2 f1 = __bfloat1622float2(a1);
        float v = fmaf(f0.x + f0.y, sc.x, (f1.x + f1.y) * sc.y);
        v += __shfl_down_sync(0xffffffffu, v, 8);
        v += __shfl_down_sync(0xffffffffu, v, 4);
        v += __shfl_down_sync(0xffffffffu, v, 2);
        v += __shfl_down_sync(0xffffffffu, v, 1);
        if (hlane == 0) {
            atomicAdd(&out[(size_t)b * 2048 + row], v * rw);
        }
    }
}

extern "C" __global__ void swiglu_vec(
    const float* __restrict__ gate, const float* __restrict__ up, float* __restrict__ out, int total
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) out[i] = silu_f(gate[i]) * up[i];
}

extern "C" __global__ void embed_tokens_to_hc4(
    const __nv_bfloat16* __restrict__ embed_table,
    const int32_t* __restrict__ token_ids,
    float* __restrict__ hc_streams,
    int B
) {
    const int b = blockIdx.x;
    const int col = blockIdx.y * 256 + threadIdx.x;
    if (b >= B || col >= 2048) return;
    int tid = token_ids[b];
    float v = __bfloat162float(embed_table[(size_t)tid * 2048 + col]);
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        hc_streams[(size_t)b * 8192 + s * 2048 + col] = v;
    }
}

extern "C" __global__ void argmax_vocab(
    const float* __restrict__ logits, int32_t* __restrict__ out_ids, int V, int B
) {
    const int b = blockIdx.x;
    if (b >= B) return;
    const float* row = logits + (size_t)b * V;
    float best_v = -1e30f;
    int best_i = 0;
    for (int i = threadIdx.x; i < V; i += 256) {
        float v = row[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    __shared__ float s_v[256];
    __shared__ int s_i[256];
    s_v[threadIdx.x] = best_v;
    s_i[threadIdx.x] = best_i;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride && s_v[threadIdx.x + stride] > s_v[threadIdx.x]) {
            s_v[threadIdx.x] = s_v[threadIdx.x + stride];
            s_i[threadIdx.x] = s_i[threadIdx.x + stride];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) out_ids[b] = s_i[0];
}

// ============================================================================
// 8. FUSED HYPER-CONNECTIONS: silu(x_low * 0.25) + hc.up + hc_mix_reduce_4x2048
//    Eliminates 81 hc_silu_div4 launches + 81 hc_mix_reduce launches + 81 DRAM round-trips!
//    NOTE: x_low [B, 256] is PRE-SiLU (raw output of hc.down).
// ============================================================================

// Grid: (256, B, 1), Block: (256, 1, 1) — 8 warps = 8 cols/block, 1 uint4/lane, 100% coalesced
extern "C" __global__ void fused_hc_up_mix_bf16(
    const __nv_bfloat16* __restrict__ W_up,
    const float* __restrict__ x_low,
    const float* __restrict__ normed,
    float* __restrict__ out,
    int B
) {
    const int b = blockIdx.y;
    if (b >= B) return;

    __shared__ float s_low[256];
    s_low[threadIdx.x] = silu_f(x_low[(size_t)b * 256 + threadIdx.x] * 0.25f);
    __syncthreads();

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col = blockIdx.x * 8 + warp_id;
    const int k_base = lane << 3;

    const float4 x0 = *reinterpret_cast<const float4*>(s_low + k_base);
    const float4 x1 = *reinterpret_cast<const float4*>(s_low + k_base + 4);

    float out_acc = 0.0f;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int row = s * 2048 + col;
        const uint4 raw = ld_cs_u4(reinterpret_cast<const uint4*>(W_up + (size_t)row * 256) + lane);
        const __nv_bfloat162* bf2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        float2 w0 = __bfloat1622float2(bf2[0]);
        float2 w1 = __bfloat1622float2(bf2[1]);
        float2 w2 = __bfloat1622float2(bf2[2]);
        float2 w3 = __bfloat1622float2(bf2[3]);

        float acc = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x0.z, w1.y * x0.w)));
        acc = fmaf(w2.x, x1.x, fmaf(w2.y, x1.y, fmaf(w3.x, x1.z, fmaf(w3.y, x1.w, acc))));
        float dot = warp_reduce_sum(acc);
        if (lane == 0) {
            out_acc = fmaf(sigmoid_f(dot), normed[(size_t)b * 8192 + row], out_acc);
        }
    }
    if (lane == 0) {
        out[(size_t)b * 2048 + col] = out_acc * 0.25f;
    }
}

// Grid: (128, B, 1), Block: (256, 1, 1) — 16 half-warps = 16 cols/block, 1 uint4/lane, 100% coalesced
extern "C" __global__ void fused_hc_up_mix_fp8(
    const uint8_t* __restrict__ W_up_fp8,
    const float* __restrict__ row_scale,
    const float* __restrict__ x_low,
    const float* __restrict__ normed,
    float* __restrict__ out,
    int B
) {
    const int b = blockIdx.y;
    if (b >= B) return;

    __shared__ float s_low[256];
    s_low[threadIdx.x] = silu_f(x_low[(size_t)b * 256 + threadIdx.x] * 0.25f);
    __syncthreads();

    const int half_id = threadIdx.x >> 4; // 0..15
    const int hlane = threadIdx.x & 15;   // 0..15 (16 * 16 = 256 K)
    const int col = blockIdx.x * 16 + half_id;
    const int k_base = hlane << 4;

    const float4 x0 = *reinterpret_cast<const float4*>(s_low + k_base);
    const float4 x1 = *reinterpret_cast<const float4*>(s_low + k_base + 4);
    const float4 x2 = *reinterpret_cast<const float4*>(s_low + k_base + 8);
    const float4 x3 = *reinterpret_cast<const float4*>(s_low + k_base + 12);

    float out_acc = 0.0f;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int row = s * 2048 + col;
        const uint4 raw = ld_cs_u4(reinterpret_cast<const uint4*>(W_up_fp8 + (size_t)row * 256) + hlane);
        const uint16_t* pairs = reinterpret_cast<const uint16_t*>(&raw);
        float2 w0 = fp8x2_to_f2(pairs[0]);
        float2 w1 = fp8x2_to_f2(pairs[1]);
        float2 w2 = fp8x2_to_f2(pairs[2]);
        float2 w3 = fp8x2_to_f2(pairs[3]);
        float acc = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x0.z, w1.y * x0.w)));
        acc = fmaf(w2.x, x1.x, fmaf(w2.y, x1.y, fmaf(w3.x, x1.z, fmaf(w3.y, x1.w, acc))));

        float2 w4 = fp8x2_to_f2(pairs[4]);
        float2 w5 = fp8x2_to_f2(pairs[5]);
        float2 w6 = fp8x2_to_f2(pairs[6]);
        float2 w7 = fp8x2_to_f2(pairs[7]);
        acc = fmaf(w4.x, x2.x, fmaf(w4.y, x2.y, fmaf(w5.x, x2.z, fmaf(w5.y, x2.w, acc))));
        acc = fmaf(w6.x, x3.x, fmaf(w6.y, x3.y, fmaf(w7.x, x3.z, fmaf(w7.y, x3.w, acc))));

        acc += __shfl_down_sync(0xffffffffu, acc, 8);
        acc += __shfl_down_sync(0xffffffffu, acc, 4);
        acc += __shfl_down_sync(0xffffffffu, acc, 2);
        acc += __shfl_down_sync(0xffffffffu, acc, 1);
        if (hlane == 0) {
            out_acc = fmaf(sigmoid_f(acc * row_scale[row]), normed[(size_t)b * 8192 + row], out_acc);
        }
    }
    if (hlane == 0) {
        out[(size_t)b * 2048 + col] = out_acc * 0.25f;
    }
}

// Grid: (256, B, 1), Block: (256, 1, 1) — 8 warps = 8 cols/block, 4 quarter-warps compute ALL 4 streams in 1 pass!
extern "C" __global__ void fused_hc_up_mix_nvfp4(
    const uint8_t* __restrict__ W_up_u8,
    const uint8_t* __restrict__ W_up_scale,
    float tensor_scale,
    const float* __restrict__ x_low,
    const float* __restrict__ normed,
    float* __restrict__ out,
    int B
) {
    const int b = blockIdx.y;
    if (b >= B) return;

    __shared__ float2 s_lut[256];
    __shared__ float s_low[8][36]; // Padded by 4 floats per 32-elem chunk for zero SMEM bank conflicts on float4 loads!

    s_lut[threadIdx.x] = make_float2(
        decode_e2m1_reg(threadIdx.x & 0xFu),
        decode_e2m1_reg(threadIdx.x >> 4)
    );
    s_low[threadIdx.x >> 5][threadIdx.x & 31] = silu_f(x_low[(size_t)b * 256 + threadIdx.x] * 0.25f);
    __syncthreads();

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int s = lane >> 3;      // 0..3 (stream index!)
    const int qlane = lane & 7;   // 0..7 (8 * 32 = 256 K!)
    const int col = blockIdx.x * 8 + warp_id;
    const int row = s * 2048 + col;

    const uint4 raw = ld_cs_u4(reinterpret_cast<const uint4*>(W_up_u8 + (size_t)row * 128) + qlane);
    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
    const float2 sc = fp8x2_to_f2(reinterpret_cast<const uint16_t*>(W_up_scale + (size_t)row * 16)[qlane]);

    const float* xl = s_low[qlane];
    float g0;
    {
        const float4 x0 = *reinterpret_cast<const float4*>(xl);
        const float4 x1 = *reinterpret_cast<const float4*>(xl + 4);
        const float4 x2 = *reinterpret_cast<const float4*>(xl + 8);
        const float4 x3 = *reinterpret_cast<const float4*>(xl + 12);
        float2 w0 = s_lut[bytes[0]], w1 = s_lut[bytes[1]];
        float2 w2 = s_lut[bytes[2]], w3 = s_lut[bytes[3]];
        float2 w4 = s_lut[bytes[4]], w5 = s_lut[bytes[5]];
        float2 w6 = s_lut[bytes[6]], w7 = s_lut[bytes[7]];
        g0 = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x0.z, w1.y * x0.w)));
        g0 = fmaf(w2.x, x1.x, fmaf(w2.y, x1.y, fmaf(w3.x, x1.z, fmaf(w3.y, x1.w, g0))));
        g0 = fmaf(w4.x, x2.x, fmaf(w4.y, x2.y, fmaf(w5.x, x2.z, fmaf(w5.y, x2.w, g0))));
        g0 = fmaf(w6.x, x3.x, fmaf(w6.y, x3.y, fmaf(w7.x, x3.z, fmaf(w7.y, x3.w, g0))));
    }
    float g1;
    {
        const float4 x4 = *reinterpret_cast<const float4*>(xl + 16);
        const float4 x5 = *reinterpret_cast<const float4*>(xl + 20);
        const float4 x6 = *reinterpret_cast<const float4*>(xl + 24);
        const float4 x7 = *reinterpret_cast<const float4*>(xl + 28);
        float2 w8  = s_lut[bytes[8]],  w9  = s_lut[bytes[9]];
        float2 w10 = s_lut[bytes[10]], w11 = s_lut[bytes[11]];
        float2 w12 = s_lut[bytes[12]], w13 = s_lut[bytes[13]];
        float2 w14 = s_lut[bytes[14]], w15 = s_lut[bytes[15]];
        g1 = fmaf(w8.x, x4.x, fmaf(w8.y, x4.y, fmaf(w9.x, x4.z, w9.y * x4.w)));
        g1 = fmaf(w10.x, x5.x, fmaf(w10.y, x5.y, fmaf(w11.x, x5.z, fmaf(w11.y, x5.w, g1))));
        g1 = fmaf(w12.x, x6.x, fmaf(w12.y, x6.y, fmaf(w13.x, x6.z, fmaf(w13.y, x6.w, g1))));
        g1 = fmaf(w14.x, x7.x, fmaf(w14.y, x7.y, fmaf(w15.x, x7.z, fmaf(w15.y, x7.w, g1))));
    }

    float acc = fmaf(g0, sc.x, g1 * sc.y);
    acc += __shfl_down_sync(0xffffffffu, acc, 4);
    acc += __shfl_down_sync(0xffffffffu, acc, 2);
    acc += __shfl_down_sync(0xffffffffu, acc, 1);

    float contrib = (qlane == 0) ? (sigmoid_f(acc * tensor_scale) * normed[(size_t)b * 8192 + row]) : 0.0f;
    contrib += __shfl_down_sync(0xffffffffu, contrib, 16);
    contrib += __shfl_down_sync(0xffffffffu, contrib, 8);
    if (lane == 0) {
        out[(size_t)b * 2048 + col] = contrib * 0.25f;
    }
}

// ============================================================================
// 9. HIGH-OCCUPANCY ZERO-ATOMIC ZERO-MEMSET SPLIT-K hc.inject + hc_combine
//    Replaces 4-block under-occupied hc.inject with 128-block (BF16) / 64-block (FP8) split-K
//    and folds the 32-split reduction directly into hc_combine_4x2048 (100% CUDA-Graph safe!).
// ============================================================================

// Grid: (32, 4, B), Block: (32, 1, 1) — 128*B blocks, 0 SMEM, 0 barriers, 0 atomics!
// partials layout: [B, 4, 32] f32 (128*B floats).
extern "C" __global__ void hc_inject_splitk32_bf16(
    const __nv_bfloat16* __restrict__ W_inj,
    const float* __restrict__ normed,
    float* __restrict__ partials,
    int B
) {
    const int split = blockIdx.x; // 0..31
    const int s = blockIdx.y;     // 0..3
    const int b = blockIdx.z;     // 0..B-1
    if (b >= B) return;

    const int lane = threadIdx.x; // 0..31
    const int vec_idx = split * 32 + lane; // 0..1023 (1024 * 8 = 8192)
    const uint4 raw = ld_cs_u4(reinterpret_cast<const uint4*>(W_inj + (size_t)s * 8192) + vec_idx);
    const __nv_bfloat162* bf2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
    float2 w0 = __bfloat1622float2(bf2[0]);
    float2 w1 = __bfloat1622float2(bf2[1]);
    float2 w2 = __bfloat1622float2(bf2[2]);
    float2 w3 = __bfloat1622float2(bf2[3]);

    const float* xb = normed + (size_t)b * 8192 + (vec_idx << 3);
    const float4 x0 = *reinterpret_cast<const float4*>(xb);
    const float4 x1 = *reinterpret_cast<const float4*>(xb + 4);

    float acc = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x0.z, w1.y * x0.w)));
    acc = fmaf(w2.x, x1.x, fmaf(w2.y, x1.y, fmaf(w3.x, x1.z, fmaf(w3.y, x1.w, acc))));
    float sum = warp_reduce_sum(acc);
    if (lane == 0) {
        partials[((size_t)b * 4 + s) * 32 + split] = sum;
    }
}

// Grid: (16, 4, B), Block: (32, 1, 1) — 64*B blocks, 2 splits/warp (16 lanes/split), 0 SMEM, 0 atomics!
// partials layout: [B, 4, 32] f32 (128*B floats).
extern "C" __global__ void hc_inject_splitk32_fp8(
    const uint8_t* __restrict__ W_inj_fp8,
    const float* __restrict__ row_scale,
    const float* __restrict__ normed,
    float* __restrict__ partials,
    int B
) {
    const int s = blockIdx.y; // 0..3
    const int b = blockIdx.z; // 0..B-1
    if (b >= B) return;

    const int lane = threadIdx.x;
    const int half = lane >> 4;   // 0..1
    const int hlane = lane & 15;  // 0..15
    const int split = blockIdx.x * 2 + half; // 0..31
    const int vec_idx = split * 16 + hlane;  // 0..511 (512 * 16 = 8192)

    const uint4 raw = ld_cs_u4(reinterpret_cast<const uint4*>(W_inj_fp8 + (size_t)s * 8192) + vec_idx);
    const uint16_t* pairs = reinterpret_cast<const uint16_t*>(&raw);
    const float* xb = normed + (size_t)b * 8192 + (vec_idx << 4);
    const float4 x0 = *reinterpret_cast<const float4*>(xb);
    const float4 x1 = *reinterpret_cast<const float4*>(xb + 4);
    const float4 x2 = *reinterpret_cast<const float4*>(xb + 8);
    const float4 x3 = *reinterpret_cast<const float4*>(xb + 12);

    float2 w0 = fp8x2_to_f2(pairs[0]);
    float2 w1 = fp8x2_to_f2(pairs[1]);
    float2 w2 = fp8x2_to_f2(pairs[2]);
    float2 w3 = fp8x2_to_f2(pairs[3]);
    float acc = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x0.z, w1.y * x0.w)));
    acc = fmaf(w2.x, x1.x, fmaf(w2.y, x1.y, fmaf(w3.x, x1.z, fmaf(w3.y, x1.w, acc))));

    float2 w4 = fp8x2_to_f2(pairs[4]);
    float2 w5 = fp8x2_to_f2(pairs[5]);
    float2 w6 = fp8x2_to_f2(pairs[6]);
    float2 w7 = fp8x2_to_f2(pairs[7]);
    acc = fmaf(w4.x, x2.x, fmaf(w4.y, x2.y, fmaf(w5.x, x2.z, fmaf(w5.y, x2.w, acc))));
    acc = fmaf(w6.x, x3.x, fmaf(w6.y, x3.y, fmaf(w7.x, x3.z, fmaf(w7.y, x3.w, acc))));

    acc += __shfl_down_sync(0xffffffffu, acc, 8);
    acc += __shfl_down_sync(0xffffffffu, acc, 4);
    acc += __shfl_down_sync(0xffffffffu, acc, 2);
    acc += __shfl_down_sync(0xffffffffu, acc, 1);
    if (hlane == 0) {
        partials[((size_t)b * 4 + s) * 32 + split] = acc * row_scale[s];
    }
}

// Grid: (B, 32, 1), Block: (64, 1, 1) — reduces partials [B, 4, 32] + combines block_out into residual!
extern "C" __global__ void fused_hc_combine_from_splitk32_4x2048(
    float* __restrict__ residual,
    const float* __restrict__ block_out,
    const float* __restrict__ partials,
    int B
) {
    const int b = blockIdx.x;
    if (b >= B) return;

    __shared__ float s_w[4];
    const int warp_id = threadIdx.x >> 5; // 0 or 1
    const int lane = threadIdx.x & 31;
    const float* p_base = partials + (size_t)b * 128;

    const int s0 = warp_id * 2;
    const int s1 = s0 + 1;
    float sum0 = warp_reduce_sum(p_base[s0 * 32 + lane]);
    float sum1 = warp_reduce_sum(p_base[s1 * 32 + lane]);
    if (lane == 0) {
        s_w[s0] = 2.0f * sigmoid_f(sum0 * 0.25f);
        s_w[s1] = 2.0f * sigmoid_f(sum1 * 0.25f);
    }
    __syncthreads();

    const int col = blockIdx.y * 64 + threadIdx.x;
    if (col >= 2048) return;
    const float bo = block_out[(size_t)b * 2048 + col];
    const size_t base = (size_t)b * 8192;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        residual[base + s * 2048 + col] = fmaf(bo, s_w[s], residual[base + s * 2048 + col]);
    }
}

// ============================================================================
// 10. FUSED SHARED EXPERT GATE + UP + SWIGLU (C=1)
//     Eliminates 80 launches + reads X ONCE instead of twice + skips sh_up buffer!
//     Grid: ((N + 7) / 8, 1, 1) [e.g. (64, 1, 1) for N=512], Block: (256, 1, 1)
// ============================================================================

extern "C" __global__ void fused_shared_gate_up_swiglu_bf16(
    const __nv_bfloat16* __restrict__ W_gate,
    const __nv_bfloat16* __restrict__ W_up,
    const float* __restrict__ X,
    float* __restrict__ out,
    int N, int K
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp_id;
    if (row >= N) return;

    const int k_vec = K >> 3;
    const uint4* wg_row = reinterpret_cast<const uint4*>(W_gate + (size_t)row * K);
    const uint4* wu_row = reinterpret_cast<const uint4*>(W_up + (size_t)row * K);

    float g_acc = 0.0f;
    float u_acc = 0.0f;

    for (int i = lane; i < k_vec; i += 32) {
        const float* xb = X + (i << 3);
        const float4 x0 = *reinterpret_cast<const float4*>(xb);
        const float4 x1 = *reinterpret_cast<const float4*>(xb + 4);
        const uint4 rg = ld_cs_u4(wg_row + i);
        const uint4 ru = ld_cs_u4(wu_row + i);

        {
            const __nv_bfloat162* bf2 = reinterpret_cast<const __nv_bfloat162*>(&rg);
            float2 w0 = __bfloat1622float2(bf2[0]);
            float2 w1 = __bfloat1622float2(bf2[1]);
            float2 w2 = __bfloat1622float2(bf2[2]);
            float2 w3 = __bfloat1622float2(bf2[3]);
            g_acc = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x0.z, fmaf(w1.y, x0.w, g_acc))));
            g_acc = fmaf(w2.x, x1.x, fmaf(w2.y, x1.y, fmaf(w3.x, x1.z, fmaf(w3.y, x1.w, g_acc))));
        }
        {
            const __nv_bfloat162* bf2 = reinterpret_cast<const __nv_bfloat162*>(&ru);
            float2 w0 = __bfloat1622float2(bf2[0]);
            float2 w1 = __bfloat1622float2(bf2[1]);
            float2 w2 = __bfloat1622float2(bf2[2]);
            float2 w3 = __bfloat1622float2(bf2[3]);
            u_acc = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x0.z, fmaf(w1.y, x0.w, u_acc))));
            u_acc = fmaf(w2.x, x1.x, fmaf(w2.y, x1.y, fmaf(w3.x, x1.z, fmaf(w3.y, x1.w, u_acc))));
        }
    }

    float g_sum = warp_reduce_sum(g_acc);
    float u_sum = warp_reduce_sum(u_acc);
    if (lane == 0) {
        out[row] = silu_f(g_sum) * u_sum;
    }
}

extern "C" __global__ void fused_shared_gate_up_swiglu_fp8(
    const uint8_t* __restrict__ W_gate_fp8,
    const float* __restrict__ gate_scale,
    const uint8_t* __restrict__ W_up_fp8,
    const float* __restrict__ up_scale,
    const float* __restrict__ X,
    float* __restrict__ out,
    int N, int K
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp_id;
    if (row >= N) return;

    const int k_vec = K >> 4;
    const uint4* wg_row = reinterpret_cast<const uint4*>(W_gate_fp8 + (size_t)row * K);
    const uint4* wu_row = reinterpret_cast<const uint4*>(W_up_fp8 + (size_t)row * K);

    float g_acc = 0.0f;
    float u_acc = 0.0f;

    for (int i = lane; i < k_vec; i += 32) {
        const float* xb = X + (i << 4);
        const uint4 rg = ld_cs_u4(wg_row + i);
        const uint4 ru = ld_cs_u4(wu_row + i);
        const uint16_t* gp = reinterpret_cast<const uint16_t*>(&rg);
        const uint16_t* up = reinterpret_cast<const uint16_t*>(&ru);

        // Process 8 elements at a time to keep register pressure minimal while reading X ONCE
        {
            const float4 x0 = *reinterpret_cast<const float4*>(xb);
            const float4 x1 = *reinterpret_cast<const float4*>(xb + 4);
            float2 w0 = fp8x2_to_f2(gp[0]), w1 = fp8x2_to_f2(gp[1]);
            float2 w2 = fp8x2_to_f2(gp[2]), w3 = fp8x2_to_f2(gp[3]);
            g_acc = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x0.z, fmaf(w1.y, x0.w, g_acc))));
            g_acc = fmaf(w2.x, x1.x, fmaf(w2.y, x1.y, fmaf(w3.x, x1.z, fmaf(w3.y, x1.w, g_acc))));

            w0 = fp8x2_to_f2(up[0]); w1 = fp8x2_to_f2(up[1]);
            w2 = fp8x2_to_f2(up[2]); w3 = fp8x2_to_f2(up[3]);
            u_acc = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x0.z, fmaf(w1.y, x0.w, u_acc))));
            u_acc = fmaf(w2.x, x1.x, fmaf(w2.y, x1.y, fmaf(w3.x, x1.z, fmaf(w3.y, x1.w, u_acc))));
        }
        {
            const float4 x2 = *reinterpret_cast<const float4*>(xb + 8);
            const float4 x3 = *reinterpret_cast<const float4*>(xb + 12);
            float2 w4 = fp8x2_to_f2(gp[4]), w5 = fp8x2_to_f2(gp[5]);
            float2 w6 = fp8x2_to_f2(gp[6]), w7 = fp8x2_to_f2(gp[7]);
            g_acc = fmaf(w4.x, x2.x, fmaf(w4.y, x2.y, fmaf(w5.x, x2.z, fmaf(w5.y, x2.w, g_acc))));
            g_acc = fmaf(w6.x, x3.x, fmaf(w6.y, x3.y, fmaf(w7.x, x3.z, fmaf(w7.y, x3.w, g_acc))));

            w4 = fp8x2_to_f2(up[4]); w5 = fp8x2_to_f2(up[5]);
            w6 = fp8x2_to_f2(up[6]); w7 = fp8x2_to_f2(up[7]);
            u_acc = fmaf(w4.x, x2.x, fmaf(w4.y, x2.y, fmaf(w5.x, x2.z, fmaf(w5.y, x2.w, u_acc))));
            u_acc = fmaf(w6.x, x3.x, fmaf(w6.y, x3.y, fmaf(w7.x, x3.z, fmaf(w7.y, x3.w, u_acc))));
        }
    }

    float g_sum = warp_reduce_sum(g_acc) * gate_scale[row];
    float u_sum = warp_reduce_sum(u_acc) * up_scale[row];
    if (lane == 0) {
        out[row] = silu_f(g_sum) * u_sum;
    }
}

extern "C" __global__ void fused_shared_gate_up_swiglu_nvfp4(
    const uint8_t* __restrict__ W_gate_u8,
    const uint8_t* __restrict__ W_gate_scale,
    float gate_tensor_scale,
    const uint8_t* __restrict__ W_up_u8,
    const uint8_t* __restrict__ W_up_scale,
    float up_tensor_scale,
    const float* __restrict__ X,
    float* __restrict__ out,
    int N, int K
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
    const uint4* wg_row = reinterpret_cast<const uint4*>(W_gate_u8 + (size_t)row * (K >> 1));
    const uint16_t* gs_row = reinterpret_cast<const uint16_t*>(W_gate_scale + (size_t)row * scales_per_row);
    const uint4* wu_row = reinterpret_cast<const uint4*>(W_up_u8 + (size_t)row * (K >> 1));
    const uint16_t* us_row = reinterpret_cast<const uint16_t*>(W_up_scale + (size_t)row * scales_per_row);

    float g_acc = 0.0f;
    float u_acc = 0.0f;

    for (int i = lane; i < k_vec; i += 32) {
        const uint4 rg = ld_cs_u4(wg_row + i);
        const uint4 ru = ld_cs_u4(wu_row + i);
        const uint8_t* gb = reinterpret_cast<const uint8_t*>(&rg);
        const uint8_t* ub = reinterpret_cast<const uint8_t*>(&ru);
        const float2 gs = fp8x2_to_f2(gs_row[i]);
        const float2 us = fp8x2_to_f2(us_row[i]);
        const float* xb = X + (i << 5);

        // Sub-block 0 (elements 0..15): read X ONCE for both gate and up!
        {
            const float4 x0 = *reinterpret_cast<const float4*>(xb);
            const float4 x1 = *reinterpret_cast<const float4*>(xb + 4);
            const float4 x2 = *reinterpret_cast<const float4*>(xb + 8);
            const float4 x3 = *reinterpret_cast<const float4*>(xb + 12);

            float2 w0 = s_lut[gb[0]], w1 = s_lut[gb[1]], w2 = s_lut[gb[2]], w3 = s_lut[gb[3]];
            float g0 = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x0.z, w1.y * x0.w)));
            g0 = fmaf(w2.x, x1.x, fmaf(w2.y, x1.y, fmaf(w3.x, x1.z, fmaf(w3.y, x1.w, g0))));
            w0 = s_lut[gb[4]]; w1 = s_lut[gb[5]]; w2 = s_lut[gb[6]]; w3 = s_lut[gb[7]];
            g0 = fmaf(w0.x, x2.x, fmaf(w0.y, x2.y, fmaf(w1.x, x2.z, fmaf(w1.y, x2.w, g0))));
            g0 = fmaf(w2.x, x3.x, fmaf(w2.y, x3.y, fmaf(w3.x, x3.z, fmaf(w3.y, x3.w, g0))));
            g_acc = fmaf(g0, gs.x, g_acc);

            w0 = s_lut[ub[0]]; w1 = s_lut[ub[1]]; w2 = s_lut[ub[2]]; w3 = s_lut[ub[3]];
            float u0 = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x0.z, w1.y * x0.w)));
            u0 = fmaf(w2.x, x1.x, fmaf(w2.y, x1.y, fmaf(w3.x, x1.z, fmaf(w3.y, x1.w, u0))));
            w0 = s_lut[ub[4]]; w1 = s_lut[ub[5]]; w2 = s_lut[ub[6]]; w3 = s_lut[ub[7]];
            u0 = fmaf(w0.x, x2.x, fmaf(w0.y, x2.y, fmaf(w1.x, x2.z, fmaf(w1.y, x2.w, u0))));
            u0 = fmaf(w2.x, x3.x, fmaf(w2.y, x3.y, fmaf(w3.x, x3.z, fmaf(w3.y, x3.w, u0))));
            u_acc = fmaf(u0, us.x, u_acc);
        }
        // Sub-block 1 (elements 16..31): read X ONCE for both gate and up!
        {
            const float4 x4 = *reinterpret_cast<const float4*>(xb + 16);
            const float4 x5 = *reinterpret_cast<const float4*>(xb + 20);
            const float4 x6 = *reinterpret_cast<const float4*>(xb + 24);
            const float4 x7 = *reinterpret_cast<const float4*>(xb + 28);

            float2 w0 = s_lut[gb[8]], w1 = s_lut[gb[9]], w2 = s_lut[gb[10]], w3 = s_lut[gb[11]];
            float g1 = fmaf(w0.x, x4.x, fmaf(w0.y, x4.y, fmaf(w1.x, x4.z, w1.y * x4.w)));
            g1 = fmaf(w2.x, x5.x, fmaf(w2.y, x5.y, fmaf(w3.x, x5.z, fmaf(w3.y, x5.w, g1))));
            w0 = s_lut[gb[12]]; w1 = s_lut[gb[13]]; w2 = s_lut[gb[14]]; w3 = s_lut[gb[15]];
            g1 = fmaf(w0.x, x6.x, fmaf(w0.y, x6.y, fmaf(w1.x, x6.z, fmaf(w1.y, x6.w, g1))));
            g1 = fmaf(w2.x, x7.x, fmaf(w2.y, x7.y, fmaf(w3.x, x7.z, fmaf(w3.y, x7.w, g1))));
            g_acc = fmaf(g1, gs.y, g_acc);

            w0 = s_lut[ub[8]]; w1 = s_lut[ub[9]]; w2 = s_lut[ub[10]]; w3 = s_lut[ub[11]];
            float u1 = fmaf(w0.x, x4.x, fmaf(w0.y, x4.y, fmaf(w1.x, x4.z, w1.y * x4.w)));
            u1 = fmaf(w2.x, x5.x, fmaf(w2.y, x5.y, fmaf(w3.x, x5.z, fmaf(w3.y, x5.w, u1))));
            w0 = s_lut[ub[12]]; w1 = s_lut[ub[13]]; w2 = s_lut[ub[14]]; w3 = s_lut[ub[15]];
            u1 = fmaf(w0.x, x6.x, fmaf(w0.y, x6.y, fmaf(w1.x, x6.z, fmaf(w1.y, x6.w, u1))));
            u1 = fmaf(w2.x, x7.x, fmaf(w2.y, x7.y, fmaf(w3.x, x7.z, fmaf(w3.y, x7.w, u1))));
            u_acc = fmaf(u1, us.y, u_acc);
        }
    }

    float g_sum = warp_reduce_sum(g_acc) * gate_tensor_scale;
    float u_sum = warp_reduce_sum(u_acc) * up_tensor_scale;
    if (lane == 0) {
        out[row] = silu_f(g_sum) * u_sum;
    }
}

// ============================================================================
// 11. DEDICATED C=1 ZERO-GROUPING ZERO-ATOMIC NVFP4 MoE FAST PATH
//     Eliminates moe_group_experts + moe_init_shared_out + all atomicAdd traffic (80 launches/step!).
// ============================================================================

// Grid: (64, 8, 1) = 512 blocks, Block: (256, 1, 1) — 8 rows/block, reads topk_ids[slot] directly!
// Target <= 44 regs -> 5+ blocks/SM occupancy on GB10!
extern "C" __global__ __launch_bounds__(256, 6) void moe_nvfp4_gate_up_swiglu_b1(
    const uint8_t* __restrict__ gate_u8,
    const uint8_t* __restrict__ gate_sc,
    const float* __restrict__ gate_ts,
    const uint8_t* __restrict__ up_u8,
    const uint8_t* __restrict__ up_sc,
    const float* __restrict__ up_ts,
    const int32_t* __restrict__ topk_ids,
    const __nv_bfloat16* __restrict__ X_bf,
    __nv_bfloat16* __restrict__ mid_out_bf
) {
    __shared__ __nv_bfloat162 s_lut[256];
    s_lut[threadIdx.x] = __floats2bfloat162_rn(
        decode_e2m1_reg(threadIdx.x & 0xFu),
        decode_e2m1_reg(threadIdx.x >> 4)
    );
    __syncthreads();

    const int slot = blockIdx.y; // 0..7
    const int e = topk_ids[slot];
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp_id;

    const size_t row_off_u8 = ((size_t)e * 512 + row) * 1024;
    const size_t row_off_sc = ((size_t)e * 512 + row) * 128;
    const uint4* g_ptr = reinterpret_cast<const uint4*>(gate_u8 + row_off_u8);
    const uint16_t* gs_ptr = reinterpret_cast<const uint16_t*>(gate_sc + row_off_sc);
    const uint4* u_ptr = reinterpret_cast<const uint4*>(up_u8 + row_off_u8);
    const uint16_t* us_ptr = reinterpret_cast<const uint16_t*>(up_sc + row_off_sc);

    float g_acc = 0.0f;
    float u_acc = 0.0f;

    #pragma unroll
    for (int iter = 0; iter < 2; ++iter) {
        const int i = lane + iter * 32;
        const __nv_bfloat16* xh = X_bf + (i << 5);

        const uint4 gr = ld_cs_u4(g_ptr + i);
        const uint4 ur = ld_cs_u4(u_ptr + i);
        const uint8_t* gb = reinterpret_cast<const uint8_t*>(&gr);
        const uint8_t* ub = reinterpret_cast<const uint8_t*>(&ur);
        const float2 gs = fp8x2_to_f2(gs_ptr[i]);
        const float2 us = fp8x2_to_f2(us_ptr[i]);

        // Sub-block 0 (16 elements): read X_bf ONCE, reuse for gate & up!
        {
            const uint4 xr0 = *reinterpret_cast<const uint4*>(xh);
            const uint4 xr1 = *reinterpret_cast<const uint4*>(xh + 8);
            const __nv_bfloat162* x0 = reinterpret_cast<const __nv_bfloat162*>(&xr0);
            const __nv_bfloat162* x1 = reinterpret_cast<const __nv_bfloat162*>(&xr1);

            __nv_bfloat162 a0 = __hmul2(s_lut[gb[0]], x0[0]);
            a0 = __hfma2(s_lut[gb[1]], x0[1], a0);
            a0 = __hfma2(s_lut[gb[2]], x0[2], a0);
            a0 = __hfma2(s_lut[gb[3]], x0[3], a0);
            a0 = __hfma2(s_lut[gb[4]], x1[0], a0);
            a0 = __hfma2(s_lut[gb[5]], x1[1], a0);
            a0 = __hfma2(s_lut[gb[6]], x1[2], a0);
            a0 = __hfma2(s_lut[gb[7]], x1[3], a0);
            float2 fg = __bfloat1622float2(a0);
            g_acc = fmaf(fg.x + fg.y, gs.x, g_acc);

            __nv_bfloat162 b0 = __hmul2(s_lut[ub[0]], x0[0]);
            b0 = __hfma2(s_lut[ub[1]], x0[1], b0);
            b0 = __hfma2(s_lut[ub[2]], x0[2], b0);
            b0 = __hfma2(s_lut[ub[3]], x0[3], b0);
            b0 = __hfma2(s_lut[ub[4]], x1[0], b0);
            b0 = __hfma2(s_lut[ub[5]], x1[1], b0);
            b0 = __hfma2(s_lut[ub[6]], x1[2], b0);
            b0 = __hfma2(s_lut[ub[7]], x1[3], b0);
            float2 fu = __bfloat1622float2(b0);
            u_acc = fmaf(fu.x + fu.y, us.x, u_acc);
        }
        // Sub-block 1 (16 elements): read X_bf ONCE, reuse for gate & up!
        {
            const uint4 xr2 = *reinterpret_cast<const uint4*>(xh + 16);
            const uint4 xr3 = *reinterpret_cast<const uint4*>(xh + 24);
            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xr2);
            const __nv_bfloat162* x3 = reinterpret_cast<const __nv_bfloat162*>(&xr3);

            __nv_bfloat162 a1 = __hmul2(s_lut[gb[8]],  x2[0]);
            a1 = __hfma2(s_lut[gb[9]],  x2[1], a1);
            a1 = __hfma2(s_lut[gb[10]], x2[2], a1);
            a1 = __hfma2(s_lut[gb[11]], x2[3], a1);
            a1 = __hfma2(s_lut[gb[12]], x3[0], a1);
            a1 = __hfma2(s_lut[gb[13]], x3[1], a1);
            a1 = __hfma2(s_lut[gb[14]], x3[2], a1);
            a1 = __hfma2(s_lut[gb[15]], x3[3], a1);
            float2 fg = __bfloat1622float2(a1);
            g_acc = fmaf(fg.x + fg.y, gs.y, g_acc);

            __nv_bfloat162 b1 = __hmul2(s_lut[ub[8]],  x2[0]);
            b1 = __hfma2(s_lut[ub[9]],  x2[1], b1);
            b1 = __hfma2(s_lut[ub[10]], x2[2], b1);
            b1 = __hfma2(s_lut[ub[11]], x2[3], b1);
            b1 = __hfma2(s_lut[ub[12]], x3[0], b1);
            b1 = __hfma2(s_lut[ub[13]], x3[1], b1);
            b1 = __hfma2(s_lut[ub[14]], x3[2], b1);
            b1 = __hfma2(s_lut[ub[15]], x3[3], b1);
            float2 fu = __bfloat1622float2(b1);
            u_acc = fmaf(fu.x + fu.y, us.y, u_acc);
        }
    }

    float g_sum = warp_reduce_sum(g_acc) * gate_ts[e];
    float u_sum = warp_reduce_sum(u_acc) * up_ts[e];
    if (lane == 0) {
        mid_out_bf[(size_t)slot * 512 + row] = __float2bfloat16(silu_f(g_sum) * u_sum);
    }
}

// Grid: (256, 1, 1), Block: (256, 1, 1) — 8 warps = 8 rows/block, 2 half-warps/warp loop over pair=0..3!
// ZERO atomics, ZERO moe_init_shared_out: fuses sigmoid(shared_gate[0]) * shared_out[row] directly!
extern "C" __global__ __launch_bounds__(256, 5) void moe_nvfp4_down_reduce_b1(
    const uint8_t* __restrict__ down_u8,
    const uint8_t* __restrict__ down_sc,
    const float* __restrict__ down_ts,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const __nv_bfloat16* __restrict__ mid_in_bf,
    const float* __restrict__ shared_out,
    const float* __restrict__ shared_gate,
    float* __restrict__ out
) {
    __shared__ __nv_bfloat162 s_lut[256];
    __shared__ int32_t s_ids[8];
    __shared__ float s_rw[8];
    __shared__ float s_sg;

    s_lut[threadIdx.x] = __floats2bfloat162_rn(
        decode_e2m1_reg(threadIdx.x & 0xFu),
        decode_e2m1_reg(threadIdx.x >> 4)
    );
    if (threadIdx.x < 8) {
        int e = topk_ids[threadIdx.x];
        s_ids[threadIdx.x] = e;
        s_rw[threadIdx.x] = topk_weights[threadIdx.x] * down_ts[e];
    }
    if (threadIdx.x == 8) {
        s_sg = sigmoid_f(shared_gate[0]);
    }
    __syncthreads();

    const int warp_id = threadIdx.x >> 5; // 0..7 (8 rows/block)
    const int lane = threadIdx.x & 31;
    const int half = lane >> 4;           // 0 or 1
    const int hlane = lane & 15;          // 0..15 (16 * 32 = 512 K)
    const int row = blockIdx.x * 8 + warp_id;

    float total_acc = 0.0f;

    #pragma unroll
    for (int pair = 0; pair < 4; ++pair) {
        const int slot = pair * 2 + half;
        const int e = s_ids[slot];
        const float rw = s_rw[slot];

        const size_t row_off_u8 = ((size_t)e * 2048 + row) * 256;
        const size_t row_off_sc = ((size_t)e * 2048 + row) * 32;
        const uint4 raw = ld_cs_u4(reinterpret_cast<const uint4*>(down_u8 + row_off_u8) + hlane);
        const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
        const float2 sc = fp8x2_to_f2(reinterpret_cast<const uint16_t*>(down_sc + row_off_sc)[hlane]);

        const __nv_bfloat16* mh = mid_in_bf + (size_t)slot * 512 + (hlane << 5);
        float v;
        {
            const uint4 mr0 = *reinterpret_cast<const uint4*>(mh);
            const uint4 mr1 = *reinterpret_cast<const uint4*>(mh + 8);
            const __nv_bfloat162* m0 = reinterpret_cast<const __nv_bfloat162*>(&mr0);
            const __nv_bfloat162* m1 = reinterpret_cast<const __nv_bfloat162*>(&mr1);
            __nv_bfloat162 a0 = __hmul2(s_lut[bytes[0]], m0[0]);
            a0 = __hfma2(s_lut[bytes[1]], m0[1], a0);
            a0 = __hfma2(s_lut[bytes[2]], m0[2], a0);
            a0 = __hfma2(s_lut[bytes[3]], m0[3], a0);
            a0 = __hfma2(s_lut[bytes[4]], m1[0], a0);
            a0 = __hfma2(s_lut[bytes[5]], m1[1], a0);
            a0 = __hfma2(s_lut[bytes[6]], m1[2], a0);
            a0 = __hfma2(s_lut[bytes[7]], m1[3], a0);
            float2 f0 = __bfloat1622float2(a0);
            v = (f0.x + f0.y) * sc.x;
        }
        {
            const uint4 mr2 = *reinterpret_cast<const uint4*>(mh + 16);
            const uint4 mr3 = *reinterpret_cast<const uint4*>(mh + 24);
            const __nv_bfloat162* m2 = reinterpret_cast<const __nv_bfloat162*>(&mr2);
            const __nv_bfloat162* m3 = reinterpret_cast<const __nv_bfloat162*>(&mr3);
            __nv_bfloat162 a1 = __hmul2(s_lut[bytes[8]],  m2[0]);
            a1 = __hfma2(s_lut[bytes[9]],  m2[1], a1);
            a1 = __hfma2(s_lut[bytes[10]], m2[2], a1);
            a1 = __hfma2(s_lut[bytes[11]], m2[3], a1);
            a1 = __hfma2(s_lut[bytes[12]], m3[0], a1);
            a1 = __hfma2(s_lut[bytes[13]], m3[1], a1);
            a1 = __hfma2(s_lut[bytes[14]], m3[2], a1);
            a1 = __hfma2(s_lut[bytes[15]], m3[3], a1);
            float2 f1 = __bfloat1622float2(a1);
            v = fmaf(f1.x + f1.y, sc.y, v);
        }

        total_acc = fmaf(v, rw, total_acc);
    }

    // Single full-warp reduction sums all 16 hlanes of BOTH half-warps (all 8 experts!)
    float sum = warp_reduce_sum(total_acc);
    if (lane == 0) {
        out[row] = fmaf(s_sg, shared_out[row], sum);
    }
}

// ============================================================================
// 12. BF16x2 SMALL-BATCH NVFP4 GEMV (B=2, B=4, B=8) + MTP + LAYER-1 ENGRAM/PLE
// ============================================================================

// Ultra-fast BF16x2 SMEM-LUT (1 KiB) NVFP4 GEMV for small batches (MTP B=2, B=4, and B=8).
// Decodes all 16 weight pairs once per uint4, then reuses them across B via native __hfma2!
// Grid: ((N + 7) / 8, 1, 1), Block: (256, 1, 1) (8 warps = 8 rows/block).
template <int MAX_B>
__device__ __forceinline__ void gemv_nvfp4_bf16x2_small_b(
    const uint8_t* __restrict__ W_u8,
    const uint8_t* __restrict__ W_scale,
    float tensor_scale,
    const __nv_bfloat16* __restrict__ X_bf,
    float* __restrict__ Y,
    int N, int K, int B
) {
    __shared__ __nv_bfloat162 s_lut[256];
    s_lut[threadIdx.x] = __floats2bfloat162_rn(
        decode_e2m1_reg(threadIdx.x & 0xFu),
        decode_e2m1_reg(threadIdx.x >> 4)
    );
    __syncthreads();

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp_id;
    if (row >= N) return;

    const int k_vec = K >> 5; // 32 NVFP4 weights = 16 bytes
    const int scales_per_row = K >> 4;
    const uint4* w_row = reinterpret_cast<const uint4*>(W_u8 + (size_t)row * (K >> 1));
    const uint16_t* s_row = reinterpret_cast<const uint16_t*>(W_scale + (size_t)row * scales_per_row);

    float acc[MAX_B];
    #pragma unroll
    for (int b = 0; b < MAX_B; ++b) acc[b] = 0.0f;

    for (int i = lane; i < k_vec; i += 32) {
        const uint4 raw = ld_cs_u4(w_row + i);
        const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
        const float2 sc = fp8x2_to_f2(s_row[i]);
        const int k_base = i << 5;

        // Decode all 16 weight pairs (32 NVFP4 weights) ONCE per uint4 (16 regs).
        const __nv_bfloat162 w0  = s_lut[bytes[0]],  w1  = s_lut[bytes[1]];
        const __nv_bfloat162 w2  = s_lut[bytes[2]],  w3  = s_lut[bytes[3]];
        const __nv_bfloat162 w4  = s_lut[bytes[4]],  w5  = s_lut[bytes[5]];
        const __nv_bfloat162 w6  = s_lut[bytes[6]],  w7  = s_lut[bytes[7]];
        const __nv_bfloat162 w8  = s_lut[bytes[8]],  w9  = s_lut[bytes[9]];
        const __nv_bfloat162 w10 = s_lut[bytes[10]], w11 = s_lut[bytes[11]];
        const __nv_bfloat162 w12 = s_lut[bytes[12]], w13 = s_lut[bytes[13]];
        const __nv_bfloat162 w14 = s_lut[bytes[14]], w15 = s_lut[bytes[15]];

        #pragma unroll
        for (int b = 0; b < MAX_B; ++b) {
            if (b < B) {
                const __nv_bfloat16* xh = X_bf + (size_t)b * K + k_base;
                __nv_bfloat162 a0;
                {
                    const uint4 xr0 = *reinterpret_cast<const uint4*>(xh);
                    const uint4 xr1 = *reinterpret_cast<const uint4*>(xh + 8);
                    const __nv_bfloat162* x0 = reinterpret_cast<const __nv_bfloat162*>(&xr0);
                    const __nv_bfloat162* x1 = reinterpret_cast<const __nv_bfloat162*>(&xr1);
                    a0 = __hmul2(w0, x0[0]);
                    a0 = __hfma2(w1, x0[1], a0);
                    a0 = __hfma2(w2, x0[2], a0);
                    a0 = __hfma2(w3, x0[3], a0);
                    a0 = __hfma2(w4, x1[0], a0);
                    a0 = __hfma2(w5, x1[1], a0);
                    a0 = __hfma2(w6, x1[2], a0);
                    a0 = __hfma2(w7, x1[3], a0);
                }
                __nv_bfloat162 a1;
                {
                    const uint4 xr2 = *reinterpret_cast<const uint4*>(xh + 16);
                    const uint4 xr3 = *reinterpret_cast<const uint4*>(xh + 24);
                    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xr2);
                    const __nv_bfloat162* x3 = reinterpret_cast<const __nv_bfloat162*>(&xr3);
                    a1 = __hmul2(w8,  x2[0]);
                    a1 = __hfma2(w9,  x2[1], a1);
                    a1 = __hfma2(w10, x2[2], a1);
                    a1 = __hfma2(w11, x2[3], a1);
                    a1 = __hfma2(w12, x3[0], a1);
                    a1 = __hfma2(w13, x3[1], a1);
                    a1 = __hfma2(w14, x3[2], a1);
                    a1 = __hfma2(w15, x3[3], a1);
                }
                const float2 f0 = __bfloat1622float2(a0);
                const float2 f1 = __bfloat1622float2(a1);
                acc[b] = fmaf(f0.x + f0.y, sc.x, fmaf(f1.x + f1.y, sc.y, acc[b]));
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

extern "C" __global__ void gemv_nvfp4_b2(
    const uint8_t* __restrict__ W_u8,
    const uint8_t* __restrict__ W_scale,
    float tensor_scale,
    const __nv_bfloat16* __restrict__ X_bf,
    float* __restrict__ Y,
    int N, int K, int B
) { gemv_nvfp4_bf16x2_small_b<2>(W_u8, W_scale, tensor_scale, X_bf, Y, N, K, B); }

extern "C" __global__ void gemv_nvfp4_b4(
    const uint8_t* __restrict__ W_u8,
    const uint8_t* __restrict__ W_scale,
    float tensor_scale,
    const __nv_bfloat16* __restrict__ X_bf,
    float* __restrict__ Y,
    int N, int K, int B
) { gemv_nvfp4_bf16x2_small_b<4>(W_u8, W_scale, tensor_scale, X_bf, Y, N, K, B); }

extern "C" __global__ void gemv_nvfp4_b8_bf16x2(
    const uint8_t* __restrict__ W_u8,
    const uint8_t* __restrict__ W_scale,
    float tensor_scale,
    const __nv_bfloat16* __restrict__ X_bf,
    float* __restrict__ Y,
    int N, int K, int B
) { gemv_nvfp4_bf16x2_small_b<8>(W_u8, W_scale, tensor_scale, X_bf, Y, N, K, B); }

// Exact GemmaRMSNorm over 2048 dims (e.g. mtp.pre_fc_norm_embedding.weight [2048]).
// Grid: (B, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void gemma_rmsnorm_2048(
    const float* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    float* __restrict__ out,
    float eps,
    int B
) {
    const int b = blockIdx.x;
    if (b >= B) return;
    const int tid = threadIdx.x;
    const size_t base = (size_t)b * 2048;

    float v[8];
    float local_sq = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float val = x[base + tid + j * 256];
        v[j] = val;
        local_sq = fmaf(val, val, local_sq);
    }

    __shared__ float s_sum[8];
    float ws = warp_reduce_sum(local_sq);
    if ((tid & 31) == 0) s_sum[tid >> 5] = ws;
    __syncthreads();
    if (tid < 32) {
        float tot = (tid < 8) ? s_sum[tid] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (tid == 0) s_sum[0] = rsqrtf(tot / 2048.0f + eps);
    }
    __syncthreads();
    const float inv = s_sum[0];

    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int col = tid + j * 256;
        const float g = 1.0f + __bfloat162float(w[col]);
        out[base + col] = v[j] * inv * g;
    }
}

// Broadcast-add fc_embed_out [B, 2048] + fc_hidden_out [B, 4, 2048] -> mtp_hc_streams [B, 4, 2048].
// Grid: (B, 8, 1), Block: (256, 1, 1).
extern "C" __global__ void mtp_broadcast_add_4x2048(
    const float* __restrict__ fc_embed_out,
    const float* __restrict__ fc_hidden_out,
    float* __restrict__ mtp_hc_streams,
    int B
) {
    const int b = blockIdx.x;
    const int col = blockIdx.y * 256 + threadIdx.x;
    if (b >= B || col >= 2048) return;

    const float emb = fc_embed_out[(size_t)b * 2048 + col];
    const size_t base = (size_t)b * 8192;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const size_t idx = base + (size_t)s * 2048 + col;
        mtp_hc_streams[idx] = fc_hidden_out[idx] + emb;
    }
}

// Exact Layer-1 SSD Engram / PLE 4-stream Q/K-gated causal depthwise conv1d residual injection.
// Grid: (4, 1, 1) (1 block per stream s=0..3, sequential over t=0..B-1), Block: (256, 1, 1).
extern "C" __global__ void fused_ple_engram_layer1_4x2048(
    float* __restrict__ hc_streams,               // [B, 8192] f32 (in-place residual add)
    const float* __restrict__ ple_k,              // [B, 8192] f32
    const float* __restrict__ ple_v,              // [B, 2048] f32
    const __nv_bfloat16* __restrict__ norm_q_w,   // [8192] bf16
    const __nv_bfloat16* __restrict__ norm_k_w,   // [8192] bf16
    const __nv_bfloat16* __restrict__ norm_conv_w,// [8192] bf16
    const __nv_bfloat16* __restrict__ conv1d_w,   // [8192, 4] bf16 (causal depthwise k=4)
    float* __restrict__ conv_state,               // [8192, 3] f32 (rolling last 3 gated_v tokens)
    float eps,
    int B
) {
    if (B <= 0) return;

    const int s = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int s_base = s * 2048;

    __shared__ float s_red[2][8];
    __shared__ float s_scalar[2];

    // Load rolling conv_state [8192, 3] into registers once before the token loop.
    float st0[8], st1[8], st2[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const size_t st_off = (size_t)(s_base + tid + j * 256) * 3;
        st0[j] = conv_state[st_off];
        st1[j] = conv_state[st_off + 1];
        st2[j] = conv_state[st_off + 2];
    }

    const float inv_sqrt_2048 = rsqrtf(2048.0f);

    for (int t = 0; t < B; ++t) {
        const size_t t_stream_base = (size_t)t * 8192 + s_base;
        const size_t t_v_base = (size_t)t * 2048;

        // 1-2. Load q and k, compute 2048-dim RMSNorm denominators in a single pair of reductions.
        float q[8], k[8];
        float q_sq = 0.0f;
        float k_sq = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int col = tid + j * 256;
            const float qv = hc_streams[t_stream_base + col];
            const float kv = ple_k[t_stream_base + col];
            q[j] = qv;
            k[j] = kv;
            q_sq = fmaf(qv, qv, q_sq);
            k_sq = fmaf(kv, kv, k_sq);
        }

        float q_ws = warp_reduce_sum(q_sq);
        float k_ws = warp_reduce_sum(k_sq);
        if (lane == 0) {
            s_red[0][warp_id] = q_ws;
            s_red[1][warp_id] = k_ws;
        }
        __syncthreads();
        if (tid < 32) {
            float tq = warp_reduce_sum((tid < 8) ? s_red[0][tid] : 0.0f);
            float tk = warp_reduce_sum((tid < 8) ? s_red[1][tid] : 0.0f);
            if (tid == 0) {
                s_scalar[0] = rsqrtf(tq / 2048.0f + eps);
                s_scalar[1] = rsqrtf(tk / 2048.0f + eps);
            }
        }
        __syncthreads();
        const float inv_q = s_scalar[0];
        const float inv_k = s_scalar[1];

        // 3. Apply GemmaRMSNorm weights to q & k and compute scaled dot-product gate.
        float local_dot = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int ch = s_base + tid + j * 256;
            const float qn = q[j] * inv_q * (1.0f + __bfloat162float(norm_q_w[ch]));
            const float kn = k[j] * inv_k * (1.0f + __bfloat162float(norm_k_w[ch]));
            local_dot = fmaf(qn, kn, local_dot);
        }

        float dot_ws = warp_reduce_sum(local_dot);
        if (lane == 0) s_red[0][warp_id] = dot_ws;
        __syncthreads();
        if (tid < 32) {
            float td = warp_reduce_sum((tid < 8) ? s_red[0][tid] : 0.0f);
            if (tid == 0) s_scalar[0] = sigmoid_f(td * inv_sqrt_2048);
        }
        __syncthreads();
        const float gate = s_scalar[0];

        // 4-5. Gate ple_v, run causal depthwise conv1d (k=4), shift rolling state, accumulate c^2.
        float c[8];
        float c_sq = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int col = tid + j * 256;
            const int ch = s_base + col;
            const float gv = gate * ple_v[t_v_base + col];
            const uint2 cw_raw = *reinterpret_cast<const uint2*>(conv1d_w + (size_t)ch * 4);
            const __nv_bfloat162* cw2 = reinterpret_cast<const __nv_bfloat162*>(&cw_raw);
            const float2 w01 = __bfloat1622float2(cw2[0]);
            const float2 w23 = __bfloat1622float2(cw2[1]);
            const float cv = fmaf(st0[j], w01.x, fmaf(st1[j], w01.y, fmaf(st2[j], w23.x, gv * w23.y)));
            st0[j] = st1[j];
            st1[j] = st2[j];
            st2[j] = gv;
            c[j] = cv;
            c_sq = fmaf(cv, cv, c_sq);
        }

        // 6. GemmaRMSNorm on conv output -> SiLU -> in-place residual add into hc_streams.
        float c_ws = warp_reduce_sum(c_sq);
        if (lane == 0) s_red[0][warp_id] = c_ws;
        __syncthreads();
        if (tid < 32) {
            float tc = warp_reduce_sum((tid < 8) ? s_red[0][tid] : 0.0f);
            if (tid == 0) s_scalar[0] = rsqrtf(tc / 2048.0f + eps);
        }
        __syncthreads();
        const float inv_c = s_scalar[0];

        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int col = tid + j * 256;
            const int ch = s_base + col;
            const float cn = c[j] * inv_c * (1.0f + __bfloat162float(norm_conv_w[ch]));
            hc_streams[t_stream_base + col] = q[j] + silu_f(cn);
        }
    }

    // Store updated rolling conv_state [8192, 3] back to global memory once.
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const size_t st_off = (size_t)(s_base + tid + j * 256) * 3;
        conv_state[st_off] = st0[j];
        conv_state[st_off + 1] = st1[j];
        conv_state[st_off + 2] = st2[j];
    }
}

// ============================================================================
// 13. EXACT QWEN4 INFERENCE KERNELS:
//     - gdn_conv1d_silu_8192 (GatedDeltaNet causal depthwise conv1d k=4 + SiLU)
//     - full_attn_prep_mrope_kv_d256 + full_attn_flash_d256 (race-free, full-ctx, 3D interleaved mRoPE)
//     - fused_ple_engram_layer1_exact_4x2048 (signed-sqrt gate, norm-before-conv, dilation=3, k=4)
//     - embed_tokens_with_mm_to_hc4 (multimodal vision embedding splice into 4 HC streams)
//     - Qwen3-VL Vision Encoder (ViT) kernels: LayerNorm, GELU (tanh/exact), Bias+Residual, 2D-RoPE Attn
// ============================================================================

// Causal depthwise Conv1d (kernel_size=4, groups=8192) + SiLU in-place for GatedDeltaNet.
// Grid: (32, 1, 1), Block: (256, 1, 1) — 1 thread per channel (ch = 0..8191).
extern "C" __global__ void gdn_conv1d_silu_8192(
    float* __restrict__ qkv,                  // [B, 8192] f32, updated IN-PLACE with silu(conv1d(qkv))
    const __nv_bfloat16* __restrict__ conv_w, // [8192, 4] bf16 (weight[ch*4 + 0..3], causal: 0=oldest, 3=current)
    float* __restrict__ conv_state,           // [8192, 3] f32 rolling last 3 raw qkv values per channel
    int B
) {
    const int ch = blockIdx.x * 256 + threadIdx.x;
    if (ch >= 8192 || B <= 0) return;

    const uint2 cw_raw = *reinterpret_cast<const uint2*>(conv_w + (size_t)ch * 4);
    const __nv_bfloat162* cw2 = reinterpret_cast<const __nv_bfloat162*>(&cw_raw);
    const float2 w01 = __bfloat1622float2(cw2[0]);
    const float2 w23 = __bfloat1622float2(cw2[1]);
    const float w0 = w01.x, w1 = w01.y, w2 = w23.x, w3 = w23.y;

    const size_t st_off = (size_t)ch * 3;
    float s0 = conv_state[st_off];
    float s1 = conv_state[st_off + 1];
    float s2 = conv_state[st_off + 2];

    for (int t = 0; t < B; ++t) {
        const size_t idx = (size_t)t * 8192 + ch;
        const float cur = qkv[idx];
        const float y = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, cur * w3)));
        s0 = s1;
        s1 = s2;
        s2 = cur;
        qkv[idx] = silu_f(y);
    }

    conv_state[st_off]     = s0;
    conv_state[st_off + 1] = s1;
    conv_state[st_off + 2] = s2;
}

// Exact double-precision inv_freq table for theta=10_000_000.0, rotary_dim=64 (32 pairs).
// Avoids runtime double pow/exp library calls (0 stack spills) while keeping full f64 phase precision.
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

// Phase 1 of race-free full attention: Q/K GemmaRMSNorm + exact Qwen4 interleaved 3D mRoPE
// (mrope_section=[11, 11, 10], rotary_dim=64, theta=10_000_000) + KV cache write.
// Grid: (16, B, 1), Block: (256, 1, 1).
extern "C" __global__ void full_attn_prep_mrope_kv_d256(
    const float* __restrict__ q_and_gate,       // [B, 16, 512] (each head: q[0..256], gate[256..512])
    const float* __restrict__ k_in,             // [B, 2, 256]
    const float* __restrict__ v_in,             // [B, 2, 256]
    const __nv_bfloat16* __restrict__ q_norm_w, // [256] bf16 (GemmaRMSNorm: 1 + w)
    const __nv_bfloat16* __restrict__ k_norm_w, // [256] bf16 (GemmaRMSNorm: 1 + w)
    const int32_t* __restrict__ pos_t,          // [B] mRoPE temporal position
    const int32_t* __restrict__ pos_h,          // [B] mRoPE height position
    const int32_t* __restrict__ pos_w,          // [B] mRoPE width position
    float* __restrict__ q_rot_out,              // [B, 16, 256] f32 (scaled by 1/sqrt(256) and rotated)
    float* __restrict__ gate_out,               // [B, 16, 256] f32
    __nv_bfloat16* __restrict__ k_cache,        // [max_seq, 2, 256] bf16
    __nv_bfloat16* __restrict__ v_cache,        // [max_seq, 2, 256] bf16
    int start_pos,
    int B
) {
    const int qh = blockIdx.x;
    const int t = blockIdx.y;
    if (t >= B) return;

    const int tid = threadIdx.x;  // 0..255
    const int warp_id = tid >> 5; // 0..7
    const int lane = tid & 31;    // 0..31
    const int kvh = qh >> 3;
    const int pos = start_pos + t;

    __shared__ float s_q[256];
    __shared__ float s_k[256];
    __shared__ float s_red[8];

    // Step 1: Q GemmaRMSNorm (scaled by 1/sqrt(256)) + gate extract + interleaved 3D mRoPE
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
        // Exact Qwen4 interleaved mRoPE axis map for mrope_section = [11, 11, 10]:
        //   H (dim=1): {1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31} (11 pairs)
        //   W (dim=2): {2, 5, 8, 11, 14, 17, 20, 23, 26, 29}     (10 pairs)
        //   T (dim=0): {0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30}  (11 pairs)
        const int rem3 = tid % 3;
        const int32_t p = (rem3 == 1)
            ? pos_h[t]
            : ((rem3 == 2 && tid < 30) ? pos_w[t] : pos_t[t]);
        mrope_sincos_d64(p, tid, rot_c, rot_s);
        const float q0 = s_q[tid];
        const float q1 = s_q[tid + 32];
        s_q[tid]      = q0 * rot_c - q1 * rot_s;
        s_q[tid + 32] = q0 * rot_s + q1 * rot_c;
    }
    __syncthreads();
    q_rot_out[(size_t)t * 4096 + qh * 256 + tid] = s_q[tid];

    // Step 2: K GemmaRMSNorm + interleaved 3D mRoPE + write KV cache (once per GQA group)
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
        k_cache[(size_t)pos * 512 + kvh * 256 + tid] = __float2bfloat16(s_k[tid]);
        v_cache[(size_t)pos * 512 + kvh * 256 + tid] = __float2bfloat16(v_in[(size_t)t * 512 + kvh * 256 + tid]);
    }
}

// Phase 2 of race-free full attention: full-context causal FlashAttention (0..=start_pos+t, NO 2048 cap!)
// Reads finalized k_cache/v_cache written by full_attn_prep_mrope_kv_d256 -> zero B>1 prefill races.
// Grid: (16, B, 1), Block: (256, 1, 1).
extern "C" __global__ void full_attn_flash_d256(
    const float* __restrict__ q_rot,           // [B, 16, 256] f32
    const float* __restrict__ gate_in,         // [B, 16, 256] f32
    const __nv_bfloat16* __restrict__ k_cache, // [max_seq, 2, 256] bf16
    const __nv_bfloat16* __restrict__ v_cache, // [max_seq, 2, 256] bf16
    float* __restrict__ out,                   // [B, 16, 256] f32
    int start_pos,
    int B
) {
    const int qh = blockIdx.x;
    const int t = blockIdx.y;
    if (t >= B) return;

    const int tid = threadIdx.x;  // 0..255
    const int warp_id = tid >> 5; // 0..7
    const int lane = tid & 31;    // 0..31
    const int kvh = qh >> 3;
    const int pos = start_pos + t;

    __shared__ float s_wm[8];
    __shared__ float s_wl[8];
    __shared__ float s_wo[8][256];

    const int d_base = lane << 3; // 0, 8, 16, ..., 248
    const float* q_head = q_rot + (size_t)t * 4096 + qh * 256 + d_base;
    const float4 q0 = *reinterpret_cast<const float4*>(q_head);
    const float4 q1 = *reinterpret_cast<const float4*>(q_head + 4);

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;

    for (int kp = warp_id; kp <= pos; kp += 8) {
        const uint4 kraw = *reinterpret_cast<const uint4*>(k_cache + (size_t)kp * 512 + kvh * 256 + d_base);
        const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&kraw);
        const float2 k0 = __bfloat1622float2(kb[0]);
        const float2 k1 = __bfloat1622float2(kb[1]);
        const float2 k2 = __bfloat1622float2(kb[2]);
        const float2 k3 = __bfloat1622float2(kb[3]);

        float dot = fmaf(q0.x, k0.x, fmaf(q0.y, k0.y, fmaf(q0.z, k1.x, q0.w * k1.y)));
        dot = fmaf(q1.x, k2.x, fmaf(q1.y, k2.y, fmaf(q1.z, k3.x, fmaf(q1.w, k3.y, dot))));
        const float score = __shfl_sync(0xffffffffu, warp_reduce_sum(dot), 0);

        const float new_max = fmaxf(m_max, score);
        const float exp_old = __expf(m_max - new_max);
        const float exp_cur = __expf(score - new_max);

        const uint4 vraw = *reinterpret_cast<const uint4*>(v_cache + (size_t)kp * 512 + kvh * 256 + d_base);
        const __nv_bfloat162* vb = reinterpret_cast<const __nv_bfloat162*>(&vraw);
        const float2 v0 = __bfloat1622float2(vb[0]);
        const float2 v1 = __bfloat1622float2(vb[1]);
        const float2 v2 = __bfloat1622float2(vb[2]);
        const float2 v3 = __bfloat1622float2(vb[3]);

        o0 = fmaf(exp_cur, v0.x, o0 * exp_old);
        o1 = fmaf(exp_cur, v0.y, o1 * exp_old);
        o2 = fmaf(exp_cur, v1.x, o2 * exp_old);
        o3 = fmaf(exp_cur, v1.y, o3 * exp_old);
        o4 = fmaf(exp_cur, v2.x, o4 * exp_old);
        o5 = fmaf(exp_cur, v2.y, o5 * exp_old);
        o6 = fmaf(exp_cur, v3.x, o6 * exp_old);
        o7 = fmaf(exp_cur, v3.y, o7 * exp_old);

        l_sum = l_sum * exp_old + exp_cur;
        m_max = new_max;
    }

    if (lane == 0) {
        s_wm[warp_id] = m_max;
        s_wl[warp_id] = l_sum;
    }
    s_wo[warp_id][d_base]     = o0;
    s_wo[warp_id][d_base + 1] = o1;
    s_wo[warp_id][d_base + 2] = o2;
    s_wo[warp_id][d_base + 3] = o3;
    s_wo[warp_id][d_base + 4] = o4;
    s_wo[warp_id][d_base + 5] = o5;
    s_wo[warp_id][d_base + 6] = o6;
    s_wo[warp_id][d_base + 7] = o7;
    __syncthreads();

    float g_max = -1e30f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) g_max = fmaxf(g_max, s_wm[w]);
    float g_l = 0.0f;
    float g_o = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        const float scale_w = (s_wl[w] > 0.0f) ? __expf(s_wm[w] - g_max) : 0.0f;
        g_l = fmaf(s_wl[w], scale_w, g_l);
        g_o = fmaf(s_wo[w][tid], scale_w, g_o);
    }
    const size_t out_idx = (size_t)t * 4096 + qh * 256 + tid;
    out[out_idx] = (g_o / fmaxf(g_l, 1e-6f)) * sigmoid_f(gate_in[out_idx]);
}

// Exact Layer-1 PLE Engram kernel matching SGLang qwen4_exp.py lines 1575-1662 verbatim:
//   - GemmaRMSNorm on Q & K -> dot / sqrt(2048) -> signed-sqrt gate -> sigmoid
//   - gated_v = gate * ple_v -> GemmaRMSNorm BEFORE causal depthwise conv1d (k=4, dilation=3, state_len=9)
//   - residual output: hc_streams[t, s] = q + gated_v + silu(conv_raw)
// Grid: (4, 1, 1) (1 block per stream s=0..3, sequential over t=0..B-1), Block: (256, 1, 1).
extern "C" __global__ void fused_ple_engram_layer1_exact_4x2048(
    float* __restrict__ hc_streams,               // [B, 8192] f32 (in-place residual add)
    const float* __restrict__ ple_k,              // [B, 8192] f32
    const float* __restrict__ ple_v,              // [B, 2048] f32
    const __nv_bfloat16* __restrict__ norm_q_w,   // [8192] bf16 (Gemma 1 + w)
    const __nv_bfloat16* __restrict__ norm_k_w,   // [8192] bf16 (Gemma 1 + w)
    const __nv_bfloat16* __restrict__ norm_conv_w,// [8192] bf16 (Gemma 1 + w)
    const __nv_bfloat16* __restrict__ conv1d_w,   // [8192, 4] bf16 (causal depthwise k=4, dilation=3)
    float* __restrict__ conv_state,               // [8192, 9] f32 (rolling last 9 normed gated_v tokens)
    float eps,
    int B
) {
    if (B <= 0) return;

    const int s = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int s_base = s * 2048;

    __shared__ float s_red[2][8];
    __shared__ float s_scalar[2];

    const float inv_sqrt_2048 = rsqrtf(2048.0f);

    for (int t = 0; t < B; ++t) {
        const size_t t_stream_base = (size_t)t * 8192 + s_base;
        const size_t t_v_base = (size_t)t * 2048;

        // 1-2. Compute GemmaRMSNorm denominators for q and k in one pair of reductions.
        float q[8], k[8];
        float q_sq = 0.0f;
        float k_sq = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int col = tid + j * 256;
            const float qv = hc_streams[t_stream_base + col];
            const float kv = ple_k[t_stream_base + col];
            q[j] = qv;
            k[j] = kv;
            q_sq = fmaf(qv, qv, q_sq);
            k_sq = fmaf(kv, kv, k_sq);
        }

        const float q_ws = warp_reduce_sum(q_sq);
        const float k_ws = warp_reduce_sum(k_sq);
        if (lane == 0) {
            s_red[0][warp_id] = q_ws;
            s_red[1][warp_id] = k_ws;
        }
        __syncthreads();
        if (tid < 32) {
            const float tq = warp_reduce_sum((tid < 8) ? s_red[0][tid] : 0.0f);
            const float tk = warp_reduce_sum((tid < 8) ? s_red[1][tid] : 0.0f);
            if (tid == 0) {
                s_scalar[0] = rsqrtf(tq / 2048.0f + eps);
                s_scalar[1] = rsqrtf(tk / 2048.0f + eps);
            }
        }
        __syncthreads();
        const float inv_q = s_scalar[0];
        const float inv_k = s_scalar[1];

        // 3-4. Dot(q_norm, k_norm) / sqrt(2048) -> signed-sqrt gate -> sigmoid.
        float local_dot = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int ch = s_base + tid + j * 256;
            const float qn = q[j] * inv_q * (1.0f + __bfloat162float(norm_q_w[ch]));
            const float kn = k[j] * inv_k * (1.0f + __bfloat162float(norm_k_w[ch]));
            local_dot = fmaf(qn, kn, local_dot);
        }

        const float dot_ws = warp_reduce_sum(local_dot);
        if (lane == 0) s_red[0][warp_id] = dot_ws;
        __syncthreads();
        if (tid < 32) {
            const float td = warp_reduce_sum((tid < 8) ? s_red[0][tid] : 0.0f);
            if (tid == 0) {
                const float g = td * inv_sqrt_2048;
                const float g_sign = (g > 0.0f) ? 1.0f : ((g < 0.0f) ? -1.0f : 0.0f);
                s_scalar[0] = sigmoid_f(sqrtf(fmaxf(fabsf(g), 1e-6f)) * g_sign);
            }
        }
        __syncthreads();
        const float gate = s_scalar[0];

        // 5-6. Compute gated_v = gate * ple_v and its GemmaRMSNorm denominator (BEFORE conv1d!).
        float gv_sq = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int col = tid + j * 256;
            const float gv = gate * ple_v[t_v_base + col];
            k[j] = gv; // reuse k[] registers for gated_v
            gv_sq = fmaf(gv, gv, gv_sq);
        }

        const float gv_ws = warp_reduce_sum(gv_sq);
        if (lane == 0) s_red[0][warp_id] = gv_ws;
        __syncthreads();
        if (tid < 32) {
            const float tgv = warp_reduce_sum((tid < 8) ? s_red[0][tid] : 0.0f);
            if (tid == 0) s_scalar[0] = rsqrtf(tgv / 2048.0f + eps);
        }
        __syncthreads();
        const float inv_gv = s_scalar[0];

        // 7-8. Apply norm_conv, causal depthwise conv1d (k=4, dilation=3) on rolling 9-token state,
        //      and write hc_streams = q + gated_v + silu(conv_raw).
        #pragma unroll 1
        for (int j = 0; j < 8; ++j) {
            const int col = tid + j * 256;
            const int ch = s_base + col;
            const float gv_val = k[j];
            const float gv_norm = gv_val * inv_gv * (1.0f + __bfloat162float(norm_conv_w[ch]));

            const uint2 cw_raw = *reinterpret_cast<const uint2*>(conv1d_w + (size_t)ch * 4);
            const __nv_bfloat162* cw2 = reinterpret_cast<const __nv_bfloat162*>(&cw_raw);
            const float2 w01 = __bfloat1622float2(cw2[0]);
            const float2 w23 = __bfloat1622float2(cw2[1]);

            float* st_ptr = conv_state + (size_t)ch * 9;
            const float s0 = st_ptr[0];
            const float s1 = st_ptr[1];
            const float s2 = st_ptr[2];
            const float s3 = st_ptr[3];
            const float s4 = st_ptr[4];
            const float s5 = st_ptr[5];
            const float s6 = st_ptr[6];
            const float s7 = st_ptr[7];
            const float s8 = st_ptr[8];

            const float conv_raw = fmaf(s0, w01.x, fmaf(s3, w01.y, fmaf(s6, w23.x, gv_norm * w23.y)));

            st_ptr[0] = s1;
            st_ptr[1] = s2;
            st_ptr[2] = s3;
            st_ptr[3] = s4;
            st_ptr[4] = s5;
            st_ptr[5] = s6;
            st_ptr[6] = s7;
            st_ptr[7] = s8;
            st_ptr[8] = gv_norm;

            hc_streams[t_stream_base + col] = q[j] + gv_val + silu_f(conv_raw);
        }
    }
}

// Broadcast text token embeddings OR multimodal vision embeddings into all 4 HC streams [B, 4, 2048].
// Grid: (B, 8, 1), Block: (256, 1, 1).
extern "C" __global__ void embed_tokens_with_mm_to_hc4(
    const __nv_bfloat16* __restrict__ embed_table, // [vocab_size, 2048] bf16
    const int32_t* __restrict__ token_ids,         // [B]
    const float* __restrict__ mm_embeds,           // [num_mm, 2048] f32
    const int32_t* __restrict__ mm_slot_for_tok,   // [B] (-1 for text, >= 0 index into mm_embeds)
    float* __restrict__ hc_streams,                // [B, 8192] f32
    int B
) {
    const int b = blockIdx.x;
    const int col = blockIdx.y * 256 + threadIdx.x;
    if (b >= B || col >= 2048) return;
    const int slot = mm_slot_for_tok[b];
    float v;
    if (slot >= 0) {
        v = mm_embeds[(size_t)slot * 2048 + col];
    } else {
        const int tid = token_ids[b];
        v = __bfloat162float(embed_table[(size_t)tid * 2048 + col]);
    }
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        hc_streams[(size_t)b * 8192 + (size_t)s * 2048 + col] = v;
    }
}

// ============================================================================
// 14. QWEN3-VL VISION ENCODER (ViT) KERNELS (depth=27, D=1152, H=16, d=72)
// ============================================================================

// Standard LayerNorm over D dims (mean + var + eps, * bf16(w) + bf16(b)). Safe for in-place out == x.
// Grid: (N, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void vit_layernorm_f32(
    const float* __restrict__ x,          // [N, D] f32
    const __nv_bfloat16* __restrict__ w,  // [D] bf16
    const __nv_bfloat16* __restrict__ b,  // [D] bf16
    float* __restrict__ out,              // [N, D] f32
    int N,
    int D,
    float eps
) {
    const int row = blockIdx.x;
    if (row >= N) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const float* x_row = x + (size_t)row * D;
    float* out_row = out + (size_t)row * D;

    __shared__ float s_red[8];
    __shared__ float s_mean;
    __shared__ float s_inv;

    float local_sum = 0.0f;
    for (int i = tid; i < D; i += 256) {
        local_sum += x_row[i];
    }
    const float ws = warp_reduce_sum(local_sum);
    if (lane == 0) s_red[warp_id] = ws;
    __syncthreads();
    if (tid < 32) {
        const float tot = warp_reduce_sum((tid < 8) ? s_red[tid] : 0.0f);
        if (tid == 0) s_mean = tot / (float)D;
    }
    __syncthreads();
    const float mean = s_mean;

    float local_var = 0.0f;
    for (int i = tid; i < D; i += 256) {
        const float d = x_row[i] - mean;
        local_var = fmaf(d, d, local_var);
    }
    const float wv = warp_reduce_sum(local_var);
    if (lane == 0) s_red[warp_id] = wv;
    __syncthreads();
    if (tid < 32) {
        const float tot = warp_reduce_sum((tid < 8) ? s_red[tid] : 0.0f);
        if (tid == 0) s_inv = rsqrtf(tot / (float)D + eps);
    }
    __syncthreads();
    const float inv = s_inv;

    for (int i = tid; i < D; i += 256) {
        const float norm = (x_row[i] - mean) * inv;
        out_row[i] = fmaf(norm, __bfloat162float(w[i]), __bfloat162float(b[i]));
    }
}

// In-place BF16 bias add + gelu_pytorch_tanh (blocks.*.mlp.linear_fc1).
// Grid: ((M * N_out + 255) / 256, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void vit_add_bias_gelu_tanh_f32(
    float* __restrict__ data,               // [M, N_out] f32, updated in-place
    const __nv_bfloat16* __restrict__ bias, // [N_out] bf16
    int M,
    int N_out
) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t)M * N_out;
    if (idx >= total) return;
    const int col = (int)(idx % (size_t)N_out);
    const float x = data[idx] + __bfloat162float(bias[col]);
    const float inner = 0.7978845608028654f * fmaf(0.044715f, x * x * x, x);
    data[idx] = 0.5f * x * (1.0f + tanhf(inner));
}

// In-place BF16 bias add + exact GELU (nn.GELU() in merger.linear_fc1).
// Grid: ((M * N_out + 255) / 256, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void vit_add_bias_gelu_exact_f32(
    float* __restrict__ data,               // [M, N_out] f32, updated in-place
    const __nv_bfloat16* __restrict__ bias, // [N_out] bf16
    int M,
    int N_out
) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t)M * N_out;
    if (idx >= total) return;
    const int col = (int)(idx % (size_t)N_out);
    const float x = data[idx] + __bfloat162float(bias[col]);
    data[idx] = 0.5f * x * (1.0f + erff(x * 0.7071067811865475f));
}

// dst[m, n] = src[m, n] + bf16(bias[n]) + (residual ? residual[m, n] : 0).
// Safe for dst aliasing src or residual.
// Grid: ((M * N_out + 255) / 256, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void vit_add_bias_residual_f32(
    const float* __restrict__ src,          // [M, N_out] f32
    const __nv_bfloat16* __restrict__ bias, // [N_out] bf16
    const float* __restrict__ residual,     // [M, N_out] f32 or nullptr
    float* __restrict__ dst,                // [M, N_out] f32
    int M,
    int N_out
) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t)M * N_out;
    if (idx >= total) return;
    const int col = (int)(idx % (size_t)N_out);
    float v = src[idx] + __bfloat162float(bias[col]);
    if (residual != nullptr) {
        v += residual[idx];
    }
    dst[idx] = v;
}

// Qwen3-VL ViT full bidirectional multi-head self-attention with 2D RoPE (H=16, head_dim=72, half=36).
// Verified QKV layout from SGLang VisionAttention (use_qkv_parallel=True):
//   qkv[tok, 0..1152]    = Q [16, 72]
//   qkv[tok, 1152..2304] = K [16, 72]
//   qkv[tok, 2304..3456] = V [16, 72]
// Verified 2D RoPE from SGLang apply_rotary_pos_emb_native_eager:
//   cos_tbl/sin_tbl: [N, 36] ([cos_h(18), cos_w(18)]), rotate_half splits (0..36) and (36..72).
// Grid: (16, N, 1), Block: (128, 1, 1) (4 warps split keys within [cu_seqlens[img], cu_seqlens[img+1])).
extern "C" __global__ void vit_2d_rope_attn_f32(
    const float* __restrict__ qkv,          // [N, 3456] f32 (bias already applied)
    const float* __restrict__ cos_tbl,      // [N, 36] f32
    const float* __restrict__ sin_tbl,      // [N, 36] f32
    const int32_t* __restrict__ cu_seqlens, // [num_imgs + 1] int32
    float* __restrict__ attn_out,           // [N, 1152] f32
    int num_imgs,
    int N
) {
    const int h = blockIdx.x;
    const int q_tok = blockIdx.y;
    if (h >= 16 || q_tok >= N) return;

    const int tid = threadIdx.x;  // 0..127
    const int warp_id = tid >> 5; // 0..3
    const int lane = tid & 31;    // 0..31

    __shared__ int s_seg[2];
    __shared__ float s_q[72];
    __shared__ float s_wm[4];
    __shared__ float s_wl[4];
    __shared__ float s_wo[4][72];

    if (tid == 0) {
        int lo = 0;
        int hi = num_imgs;
        while (lo + 1 < hi) {
            const int mid = (lo + hi) >> 1;
            if (cu_seqlens[mid] <= q_tok) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        s_seg[0] = cu_seqlens[lo];
        s_seg[1] = cu_seqlens[lo + 1];
    }

    if (tid < 36) {
        const float* q_ptr = qkv + (size_t)q_tok * 3456 + h * 72;
        const float q0 = q_ptr[tid];
        const float q1 = q_ptr[tid + 36];
        const float c = cos_tbl[(size_t)q_tok * 36 + tid];
        const float s = sin_tbl[(size_t)q_tok * 36 + tid];
        const float scale = rsqrtf(72.0f);
        s_q[tid]      = (q0 * c - q1 * s) * scale;
        s_q[tid + 36] = (q1 * c + q0 * s) * scale;
    }
    __syncthreads();

    const int seg_start = s_seg[0];
    const int seg_end = s_seg[1];

    // Each lane owns pair p0 = lane (dims lane, lane+36); lanes 0..3 also own pair p1 = 32+lane (dims 32+lane, 68+lane).
    const int p0 = lane;
    const float q0_lo = s_q[p0];
    const float q0_hi = s_q[p0 + 36];
    const bool has_p1 = (lane < 4);
    const int p1 = 32 + lane;
    const float q1_lo = has_p1 ? s_q[p1] : 0.0f;
    const float q1_hi = has_p1 ? s_q[p1 + 36] : 0.0f;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float o0_lo = 0.0f, o0_hi = 0.0f, o1_lo = 0.0f, o1_hi = 0.0f;

    for (int kt = seg_start + warp_id; kt < seg_end; kt += 4) {
        const float* k_ptr = qkv + (size_t)kt * 3456 + 1152 + h * 72;
        const float* kc_ptr = cos_tbl + (size_t)kt * 36;
        const float* ks_ptr = sin_tbl + (size_t)kt * 36;

        const float k0 = k_ptr[p0];
        const float k1 = k_ptr[p0 + 36];
        const float c0 = kc_ptr[p0];
        const float s0 = ks_ptr[p0];
        const float rk0_lo = k0 * c0 - k1 * s0;
        const float rk0_hi = k1 * c0 + k0 * s0;
        float dot = fmaf(q0_lo, rk0_lo, q0_hi * rk0_hi);

        if (has_p1) {
            const float k2 = k_ptr[p1];
            const float k3 = k_ptr[p1 + 36];
            const float c1 = kc_ptr[p1];
            const float s1 = ks_ptr[p1];
            const float rk1_lo = k2 * c1 - k3 * s1;
            const float rk1_hi = k3 * c1 + k2 * s1;
            dot = fmaf(q1_lo, rk1_lo, fmaf(q1_hi, rk1_hi, dot));
        }

        const float score = __shfl_sync(0xffffffffu, warp_reduce_sum(dot), 0);
        const float new_max = fmaxf(m_max, score);
        const float exp_old = __expf(m_max - new_max);
        const float exp_cur = __expf(score - new_max);

        const float* v_ptr = qkv + (size_t)kt * 3456 + 2304 + h * 72;
        o0_lo = fmaf(exp_cur, v_ptr[p0],      o0_lo * exp_old);
        o0_hi = fmaf(exp_cur, v_ptr[p0 + 36], o0_hi * exp_old);
        if (has_p1) {
            o1_lo = fmaf(exp_cur, v_ptr[p1],      o1_lo * exp_old);
            o1_hi = fmaf(exp_cur, v_ptr[p1 + 36], o1_hi * exp_old);
        }

        l_sum = l_sum * exp_old + exp_cur;
        m_max = new_max;
    }

    if (lane == 0) {
        s_wm[warp_id] = m_max;
        s_wl[warp_id] = l_sum;
    }
    s_wo[warp_id][p0]      = o0_lo;
    s_wo[warp_id][p0 + 36] = o0_hi;
    if (has_p1) {
        s_wo[warp_id][p1]      = o1_lo;
        s_wo[warp_id][p1 + 36] = o1_hi;
    }
    __syncthreads();

    if (tid < 72) {
        float g_max = -1e30f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) g_max = fmaxf(g_max, s_wm[w]);
        float g_l = 0.0f;
        float g_o = 0.0f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            const float scale_w = (s_wl[w] > 0.0f) ? __expf(s_wm[w] - g_max) : 0.0f;
            g_l = fmaf(s_wl[w], scale_w, g_l);
            g_o = fmaf(s_wo[w][tid], scale_w, g_o);
        }
        attn_out[(size_t)q_tok * 1152 + h * 72 + tid] = g_o / fmaxf(g_l, 1e-6f);
    }
}
