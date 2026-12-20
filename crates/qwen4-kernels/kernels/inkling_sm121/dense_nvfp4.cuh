#pragma once

#include "common_sm121.cuh"

template <int MAX_B, bool SOFTCAP30>
__device__ __forceinline__ void gemv_nvfp4_impl(
    const uint8_t* __restrict__ W_u8,
    const uint8_t* __restrict__ W_scale,
    float tensor_scale,
    const __nv_bfloat16* __restrict__ X,
    float* __restrict__ Y,
    int N, int K, int M
) {
    __shared__ float2 s_lut[256];
    s_lut[threadIdx.x] = make_float2(
        e2m1_to_f32(threadIdx.x & 0xFu),
        e2m1_to_f32(threadIdx.x >> 4));
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp;
    if (row >= N) return;

    const int k_vec = K >> 5;
    const int scales_per_row = K >> 4;
    const uint4* w_row = reinterpret_cast<const uint4*>(W_u8 + (size_t)row * (K >> 1));
    const uint16_t* s_row = reinterpret_cast<const uint16_t*>(W_scale + (size_t)row * scales_per_row);

    float acc[MAX_B];
    #pragma unroll
    for (int i = 0; i < MAX_B; ++i) acc[i] = 0.0f;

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
            if (b < M) {
                const __nv_bfloat16* xb = X + (size_t)b * K + k_base;
                uint4 xr0 = *reinterpret_cast<const uint4*>(xb);
                uint4 xr1 = *reinterpret_cast<const uint4*>(xb + 8);
                uint4 xr2 = *reinterpret_cast<const uint4*>(xb + 16);
                uint4 xr3 = *reinterpret_cast<const uint4*>(xb + 24);
                const __nv_bfloat162* x0 = reinterpret_cast<const __nv_bfloat162*>(&xr0);
                const __nv_bfloat162* x1 = reinterpret_cast<const __nv_bfloat162*>(&xr1);
                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xr2);
                const __nv_bfloat162* x3 = reinterpret_cast<const __nv_bfloat162*>(&xr3);
                float2 a0 = bf162_to_f2(x0[0]), a1 = bf162_to_f2(x0[1]);
                float2 a2 = bf162_to_f2(x0[2]), a3 = bf162_to_f2(x0[3]);
                float2 a4 = bf162_to_f2(x1[0]), a5 = bf162_to_f2(x1[1]);
                float2 a6 = bf162_to_f2(x1[2]), a7 = bf162_to_f2(x1[3]);
                float2 a8 = bf162_to_f2(x2[0]), a9 = bf162_to_f2(x2[1]);
                float2 b0 = bf162_to_f2(x2[2]), b1 = bf162_to_f2(x2[3]);
                float2 b2 = bf162_to_f2(x3[0]), b3 = bf162_to_f2(x3[1]);
                float2 b4 = bf162_to_f2(x3[2]), b5 = bf162_to_f2(x3[3]);
                float g0 = fmaf(w0.x, a0.x, fmaf(w0.y, a0.y, fmaf(w1.x, a1.x, w1.y * a1.y)));
                g0 = fmaf(w2.x, a2.x, fmaf(w2.y, a2.y, fmaf(w3.x, a3.x, fmaf(w3.y, a3.y, g0))));
                g0 = fmaf(w4.x, a4.x, fmaf(w4.y, a4.y, fmaf(w5.x, a5.x, fmaf(w5.y, a5.y, g0))));
                g0 = fmaf(w6.x, a6.x, fmaf(w6.y, a6.y, fmaf(w7.x, a7.x, fmaf(w7.y, a7.y, g0))));
                float g1 = fmaf(w8.x, a8.x, fmaf(w8.y, a8.y, fmaf(w9.x, a9.x, w9.y * a9.y)));
                g1 = fmaf(w10.x, b0.x, fmaf(w10.y, b0.y, fmaf(w11.x, b1.x, fmaf(w11.y, b1.y, g1))));
                g1 = fmaf(w12.x, b2.x, fmaf(w12.y, b2.y, fmaf(w13.x, b3.x, fmaf(w13.y, b3.y, g1))));
                g1 = fmaf(w14.x, b4.x, fmaf(w14.y, b4.y, fmaf(w15.x, b5.x, fmaf(w15.y, b5.y, g1))));
                acc[b] = fmaf(g0, sc.x, fmaf(g1, sc.y, acc[b]));
            }
        }
    }

    #pragma unroll
    for (int b = 0; b < MAX_B; ++b) {
        if (b < M) {
            float sum = warp_reduce_sum(acc[b]) * tensor_scale;
            if (SOFTCAP30) sum = softcap(sum, 30.0f);
            if (lane == 0) Y[(size_t)b * N + row] = sum;
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void inkling_gemv_nvfp4_w4a16(
    const uint8_t* __restrict__ W_u8,
    const uint8_t* __restrict__ W_scale,
    float tensor_scale,
    const __nv_bfloat16* __restrict__ X,
    float* __restrict__ Y,
    int N, int K, int M
) {
    if (M <= 1)      gemv_nvfp4_impl<1, false>(W_u8, W_scale, tensor_scale, X, Y, N, K, M);
    else if (M == 2) gemv_nvfp4_impl<2, false>(W_u8, W_scale, tensor_scale, X, Y, N, K, M);
    else if (M <= 4) gemv_nvfp4_impl<4, false>(W_u8, W_scale, tensor_scale, X, Y, N, K, M);
    else             gemv_nvfp4_impl<8, false>(W_u8, W_scale, tensor_scale, X, Y, N, K, M);
}

extern "C" __global__ __launch_bounds__(256) void inkling_lm_head_nvfp4_softcap30(
    const uint8_t* __restrict__ W_u8,
    const uint8_t* __restrict__ W_scale,
    float tensor_scale,
    const __nv_bfloat16* __restrict__ X,
    float* __restrict__ Y,
    int M
) {
    const int N = INK_VOCAB, K = INK_D;
    if (M <= 1)      gemv_nvfp4_impl<1, true>(W_u8, W_scale, tensor_scale, X, Y, N, K, M);
    else if (M == 2) gemv_nvfp4_impl<2, true>(W_u8, W_scale, tensor_scale, X, Y, N, K, M);
    else if (M <= 4) gemv_nvfp4_impl<4, true>(W_u8, W_scale, tensor_scale, X, Y, N, K, M);
    else             gemv_nvfp4_impl<8, true>(W_u8, W_scale, tensor_scale, X, Y, N, K, M);
}

template <int MAX_B, bool SOFTCAP30>
__device__ __forceinline__ void gemv_bf16_impl(
    const __nv_bfloat16* __restrict__ W,
    const __nv_bfloat16* __restrict__ X,
    float* __restrict__ Y,
    int N, int K, int M
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp;
    if (row >= N) return;

    const int k_vec = K >> 3;
    const uint4* w_row = reinterpret_cast<const uint4*>(W + (size_t)row * K);

    float acc[MAX_B];
    #pragma unroll
    for (int b = 0; b < MAX_B; ++b) acc[b] = 0.0f;

    for (int i = lane; i < k_vec; i += 32) {
        uint4 raw = ld_cs_u4(w_row + i);
        const __nv_bfloat162* bf2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        float2 w0 = bf162_to_f2(bf2[0]);
        float2 w1 = bf162_to_f2(bf2[1]);
        float2 w2 = bf162_to_f2(bf2[2]);
        float2 w3 = bf162_to_f2(bf2[3]);
        const int k_base = i << 3;
        #pragma unroll
        for (int b = 0; b < MAX_B; ++b) {
            if (b < M) {
                const __nv_bfloat16* xb = X + (size_t)b * K + k_base;
                uint4 xr = *reinterpret_cast<const uint4*>(xb);
                const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xr);
                float2 a0 = bf162_to_f2(xp[0]);
                float2 a1 = bf162_to_f2(xp[1]);
                float2 a2 = bf162_to_f2(xp[2]);
                float2 a3 = bf162_to_f2(xp[3]);
                acc[b] = fmaf(w0.x, a0.x, fmaf(w0.y, a0.y,
                         fmaf(w1.x, a1.x, fmaf(w1.y, a1.y,
                         fmaf(w2.x, a2.x, fmaf(w2.y, a2.y,
                         fmaf(w3.x, a3.x, fmaf(w3.y, a3.y, acc[b]))))))));
            }
        }
    }

    #pragma unroll
    for (int b = 0; b < MAX_B; ++b) {
        if (b < M) {
            float sum = warp_reduce_sum(acc[b]);
            if (SOFTCAP30) sum = softcap(sum, 30.0f);
            if (lane == 0) Y[(size_t)b * N + row] = sum;
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void inkling_gemv_bf16(
    const __nv_bfloat16* __restrict__ W,
    const __nv_bfloat16* __restrict__ X,
    float* __restrict__ Y,
    int N, int K, int M
) {
    if (M <= 1)      gemv_bf16_impl<1, false>(W, X, Y, N, K, M);
    else if (M == 2) gemv_bf16_impl<2, false>(W, X, Y, N, K, M);
    else if (M <= 4) gemv_bf16_impl<4, false>(W, X, Y, N, K, M);
    else             gemv_bf16_impl<8, false>(W, X, Y, N, K, M);
}

extern "C" __global__ __launch_bounds__(256) void inkling_lm_head_bf16_softcap30(
    const __nv_bfloat16* __restrict__ W,
    const __nv_bfloat16* __restrict__ X,
    float* __restrict__ Y,
    int M
) {
    const int N = INK_VOCAB, K = INK_D;
    if (M <= 1)      gemv_bf16_impl<1, true>(W, X, Y, N, K, M);
    else if (M == 2) gemv_bf16_impl<2, true>(W, X, Y, N, K, M);
    else if (M <= 4) gemv_bf16_impl<4, true>(W, X, Y, N, K, M);
    else             gemv_bf16_impl<8, true>(W, X, Y, N, K, M);
}

extern "C" __global__ __launch_bounds__(1024) void inkling_argmax_f32(
    const float* __restrict__ logits,
    int32_t* __restrict__ argmax_out,
    float* __restrict__ max_out,
    int N
) {
    __shared__ float s_val[32];
    __shared__ int32_t s_idx[32];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float best_v = -3.402823466e+38f;
    int32_t best_i = 0x7fffffff;
    int i4 = (tid << 2);
    int n4 = N & ~3;
    for (; i4 < n4; i4 += blockDim.x << 2) {
        float4 v = *reinterpret_cast<const float4*>(logits + i4);
        float vv[4] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int32_t idx = i4 + j;
            if (vv[j] > best_v || (vv[j] == best_v && idx < best_i)) {
                best_v = vv[j]; best_i = idx;
            }
        }
    }
    for (int idx = n4 + tid; idx < N; idx += blockDim.x) {
        float vv = logits[idx];
        if (vv > best_v || (vv == best_v && idx < best_i)) { best_v = vv; best_i = idx; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, best_v, off);
        int32_t oi = __shfl_down_sync(0xffffffffu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    if (lane == 0) { s_val[warp] = best_v; s_idx[warp] = best_i; }
    __syncthreads();
    if (tid == 0) {
        float bv = s_val[0];
        int32_t bi = s_idx[0];
        for (int w = 1; w < 32; ++w) {
            if (s_val[w] > bv || (s_val[w] == bv && s_idx[w] < bi)) {
                bv = s_val[w]; bi = s_idx[w];
            }
        }
        if (argmax_out != nullptr) *argmax_out = bi;
        if (max_out != nullptr) *max_out = bv;
    }
}

extern "C" __global__ __launch_bounds__(256) void inkling_dequant_nvfp4_to_bf16(
    const uint8_t* __restrict__ W_u8,
    const uint8_t* __restrict__ W_scale,
    float tensor_scale,
    __nv_bfloat16* __restrict__ out,
    int N, int K
) {
    const int chunks_per_row = K >> 5;
    const int total = N * chunks_per_row;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (; idx < total; idx += stride) {
        int row = idx / chunks_per_row;
        int c = idx % chunks_per_row;
        uint4 raw = ld_cs_u4(reinterpret_cast<const uint4*>(W_u8 + (size_t)row * (K >> 1)) + c);
        const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
        uint16_t sp = reinterpret_cast<const uint16_t*>(W_scale + (size_t)row * (K >> 4))[c];
        float2 sc = fp8x2_to_f2(sp);
        __nv_bfloat16* orow = out + (size_t)row * K + (c << 5);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float2 w = e2m1x2_to_f2(bytes[j]);
            orow[j * 2]     = f32_to_bf16(w.x * sc.x * tensor_scale);
            orow[j * 2 + 1] = f32_to_bf16(w.y * sc.x * tensor_scale);
        }
        #pragma unroll
        for (int j = 8; j < 16; ++j) {
            float2 w = e2m1x2_to_f2(bytes[j]);
            orow[j * 2]     = f32_to_bf16(w.x * sc.y * tensor_scale);
            orow[j * 2 + 1] = f32_to_bf16(w.y * sc.y * tensor_scale);
        }
    }
}

__device__ __forceinline__ uint8_t f32_to_e2m1_nibble_nvfp4(float v) {
    if (isnan(v) || v == 0.0f) return 0;
    const uint32_t sign = (v < 0.0f) ? 8u : 0u;
    const float a = fabsf(v);
    uint32_t code;
    if (a <= 0.25f)      code = 0;
    else if (a < 0.75f)  code = 1;
    else if (a <= 1.25f) code = 2;
    else if (a < 1.75f)  code = 3;
    else if (a <= 2.5f)  code = 4;
    else if (a < 3.5f)   code = 5;
    else if (a <= 5.0f)  code = 6;
    else                 code = 7;
    return (code == 0) ? (uint8_t)0 : (uint8_t)(sign | code);
}

__device__ __forceinline__ int nvfp4_swizzle128x4_index(int row, int col, int scale_cols) {
    const int padded_cols = ((scale_cols + 3) >> 2) << 2;
    const int col_tiles = padded_cols >> 2;
    const int row_tile = row >> 7;
    const int lane = row & 31;
    const int sub_block = (row >> 5) & 3;
    const int col_tile = col >> 2;
    const int lc = col & 3;
    return ((row_tile * col_tiles) + col_tile) * 512 + lane * 16 + sub_block * 4 + lc;
}

extern "C" __global__ __launch_bounds__(256) void inkling_quantize_bf16_to_nvfp4_swizzled(
    const __nv_bfloat16* __restrict__ x,
    uint8_t* __restrict__ out_packed,
    uint8_t* __restrict__ out_scales_swizzled,
    float* __restrict__ out_global_scale,
    float inv_global_scale,
    int M, int K
) {
    const int scale_cols = K >> 4;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const bool inv_ok = (inv_global_scale > 0.0f) && isfinite(inv_global_scale);
    if (idx == 0 && out_global_scale != nullptr) {
        *out_global_scale = inv_ok ? (1.0f / inv_global_scale) : 0.0f;
    }
    if (idx >= M * scale_cols) return;
    const int row = idx / scale_cols;
    const int blk = idx % scale_cols;
    const __nv_bfloat16* src = x + (size_t)row * K + blk * 16;
    const uint4 r0 = *reinterpret_cast<const uint4*>(src);
    const uint4 r1 = *reinterpret_cast<const uint4*>(src + 8);
    const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
    const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
    float vals[16];
    float amax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 a = bf162_to_f2(p0[j]);
        float2 b = bf162_to_f2(p1[j]);
        vals[j * 2] = a.x;         vals[j * 2 + 1] = a.y;
        vals[8 + j * 2] = b.x;     vals[8 + j * 2 + 1] = b.y;
        amax = fmaxf(amax, fabsf(a.x));
        amax = fmaxf(amax, fabsf(a.y));
        amax = fmaxf(amax, fabsf(b.x));
        amax = fmaxf(amax, fabsf(b.y));
    }
    const float inv = inv_ok ? inv_global_scale : 0.0f;
    float s_blk = amax * inv / 6.0f;
    s_blk = fminf(fmaxf(s_blk, 1e-6f), 448.0f);
    const uint8_t scale_byte = f32_to_e4m3(s_blk);
    const float eff = e4m3_to_f32(scale_byte) * (inv_ok ? (1.0f / inv) : 0.0f);
    const float inv_eff = (eff > 0.0f) ? (1.0f / eff) : 0.0f;
    uint8_t* dst = out_packed + (size_t)row * (K >> 1) + blk * 8;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint8_t lo = f32_to_e2m1_nibble_nvfp4(vals[j * 2] * inv_eff);
        const uint8_t hi = f32_to_e2m1_nibble_nvfp4(vals[j * 2 + 1] * inv_eff);
        dst[j] = (uint8_t)((hi << 4) | lo);
    }
    out_scales_swizzled[nvfp4_swizzle128x4_index(row, blk, scale_cols)] = scale_byte;
}
