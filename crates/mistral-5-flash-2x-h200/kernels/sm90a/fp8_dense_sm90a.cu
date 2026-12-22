#include "h200_engine_api.h"
#include "common_sm90a.cuh"
#include "tensor_core_sm90a.cuh"
#include "cublaslt_sm90a.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>
#include <atomic>
#include <type_traits>

namespace {

constexpr int kDenseStages = 4;
constexpr int kHeadInputs = 5632;
constexpr int kHeadOutputs = 131072;
constexpr int kHeadRows = 4;
constexpr uint32_t kDenseTileBytes = 64u * 128u;
constexpr uint32_t kDenseTxBytes = 2u * kDenseTileBytes;
constexpr uint32_t kDenseOutStride = 68u;
constexpr uint32_t kDenseOutStride128 = 132u;
constexpr int kGemvOutPerCta = 8;
constexpr int kMaxPersistentCtas = 1056;
constexpr int kMaxMultiCtas = 792;

__device__ __forceinline__ int fp8_prescale_row(float amax, float& sc_out) {
    if (isfinite(amax) && amax > 0.0f && amax < 16.0f && amax >= 0.0625f) {
        sc_out = 1.0f;
        return 1;
    }
    if (isfinite(amax) && amax >= 16.0f) {
        int exp_v = 0;
        frexpf(amax / 16.0f, &exp_v);
        const float sc = ldexpf(1.0f, exp_v);
        const float inv_s = 1.0f / sc;
        if (isfinite(sc) && sc > 0.0f && isfinite(inv_s)) {
            sc_out = sc;
            return 1;
        }
    }
    sc_out = 1.0f;
    return 0;
}

__global__ void __launch_bounds__(128) bf16_prescale_h2_kernel(
    const uint16_t* input, __half2* out_h2, float* out_scales, int k
) {
    __shared__ float s_warp_max[4];
    __shared__ float s_row_scale;
    __shared__ int s_row_ok;

    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int u4_count = k >> 3;
    const uint16_t* in_row = input + static_cast<size_t>(row) * k;
    __half2* dst_row = out_h2 + static_cast<size_t>(row) * (k >> 1);

    float lmax = 0.0f;
    for (int idx = tid; idx < u4_count; idx += 128) {
        const uint4 v = h200_load_u4(in_row + static_cast<size_t>(idx) * 8u);
        const uint32_t ws[4] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 f = h200_bf16x2_to_f32x2(
                *reinterpret_cast<const __nv_bfloat162*>(&ws[p]));
            lmax = fmaxf(lmax, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, off));
    }
    if (lane == 0) {
        s_warp_max[warp] = lmax;
    }
    __syncthreads();
    if (tid == 0) {
        const float amax = fmaxf(
            fmaxf(s_warp_max[0], s_warp_max[1]),
            fmaxf(s_warp_max[2], s_warp_max[3]));
        float sc = 1.0f;
        const int ok = fp8_prescale_row(amax, sc);
        s_row_ok = ok;
        s_row_scale = sc;
        out_scales[row] = ok ? sc : 0.0f;
    }
    __syncthreads();
    if (!s_row_ok) {
        return;
    }
    const float inv_s = 1.0f / s_row_scale;
    for (int idx = tid; idx < u4_count; idx += 128) {
        const uint4 v = h200_load_u4(in_row + static_cast<size_t>(idx) * 8u);
        const uint32_t ws[4] = {v.x, v.y, v.z, v.w};
        uint32_t h_out[4];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 f = h200_bf16x2_to_f32x2(
                *reinterpret_cast<const __nv_bfloat162*>(&ws[p]));
            const __half2 h2 = __floats2half2_rn(f.x * inv_s, f.y * inv_s);
            h_out[p] = *reinterpret_cast<const uint32_t*>(&h2);
        }
        h200_store_u4(dst_row + static_cast<size_t>(idx) * 4u,
            make_uint4(h_out[0], h_out[1], h_out[2], h_out[3]));
    }
}

__device__ __forceinline__ float load_bf16(uint16_t value) {
    return __uint_as_float(static_cast<uint32_t>(value) << 16);
}

__device__ __forceinline__ float round_pow2_scale(float amax) {
    if (amax == 0.0f) {
        return 1.0f;
    }
    if (!isfinite(amax)) {
        return amax;
    }
    const float normalized = amax * (1.0f / 448.0f);
    if (normalized == 0.0f) {
        return __uint_as_float(1u);
    }
    int exponent = 0;
    const float fraction = frexpf(normalized, &exponent);
    const float scale = ldexpf(1.0f, exponent - (fraction == 0.5f ? 1 : 0));
    return scale == 0.0f ? __uint_as_float(1u) : scale;
}

template <int MaxM, int ScaleMode>
__device__ __forceinline__ void fp8_gemv_compute_vec_f32(
    const uint4& w_vec, const uint16_t* in_row, float vs, float& acc
) {
    const uint32_t w_words[4] = {w_vec.x, w_vec.y, w_vec.z, w_vec.w};
    const uint4 in0 = h200_load_u4(in_row);
    const uint4 in1 = h200_load_u4(in_row + 8);
    const uint32_t in_words[8] = {
        in0.x, in0.y, in0.z, in0.w, in1.x, in1.y, in1.z, in1.w
    };
    float d = 0.0f;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        const float2 a = h200_fp8x2_to_f32x2(static_cast<uint16_t>(w_words[w] & 0xffffu));
        const float2 b = h200_fp8x2_to_f32x2(static_cast<uint16_t>(w_words[w] >> 16));
        const float2 x0 = h200_bf16x2_to_f32x2(
            *reinterpret_cast<const __nv_bfloat162*>(&in_words[w * 2]));
        const float2 x1 = h200_bf16x2_to_f32x2(
            *reinterpret_cast<const __nv_bfloat162*>(&in_words[w * 2 + 1]));
        d = fmaf(x0.x, a.x, d);
        d = fmaf(x0.y, a.y, d);
        d = fmaf(x1.x, b.x, d);
        d = fmaf(x1.y, b.y, d);
    }
    if constexpr (ScaleMode == 0) {
        acc += d;
    } else {
        acc = fmaf(d, vs, acc);
    }
}

__device__ __forceinline__ float fp8_gemv_dot16_hfma2(
    const uint4& w_vec, const uint32_t* x_h2
) {
    const uint32_t w_words[4] = {w_vec.x, w_vec.y, w_vec.z, w_vec.w};
    __half2 h_acc = __float2half2_rn(0.0f);
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        const __half2 w0 = __half2(__nv_cvt_fp8x2_to_halfraw2(
            static_cast<__nv_fp8x2_storage_t>(w_words[w] & 0xffffu), __NV_E4M3));
        const __half2 w1 = __half2(__nv_cvt_fp8x2_to_halfraw2(
            static_cast<__nv_fp8x2_storage_t>(w_words[w] >> 16), __NV_E4M3));
        const __half2 x0 = *reinterpret_cast<const __half2*>(&x_h2[w * 2]);
        const __half2 x1 = *reinterpret_cast<const __half2*>(&x_h2[w * 2 + 1]);
        h_acc = __hfma2(w0, x0, h_acc);
        h_acc = __hfma2(w1, x1, h_acc);
    }
    const float2 f = __half22float2(h_acc);
    return f.x + f.y;
}

template <int ScaleMode>
__global__ void __launch_bounds__(256, 4) fp8_gemv_m1_fast_kernel(
    const uint8_t* weights, const float* scales, const uint16_t* input,
    float* output, int n, int k, int col_tiles, int split_k, int use_smem_in
) {
    extern __shared__ uint8_t g_raw_smem[];
    uint16_t* s_in_bf16 = reinterpret_cast<uint16_t*>(g_raw_smem);
    __half2* s_in_h2 = reinterpret_cast<__half2*>(g_raw_smem);
    __shared__ float s_in_scale;
    __shared__ int s_use_hfma2;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int vectors = k >> 4;
    const int k_blk128 = (k + 127) >> 7;
    const int k_blk32 = (k + 31) >> 5;

    int use_hfma2 = 0;
    float in_scale = 1.0f;
    if (use_smem_in) {
        const int u4_count = k >> 3;
        float local_max = 0.0f;
        for (int idx = tid; idx < u4_count; idx += 256) {
            const uint4 v = h200_load_u4(input + static_cast<size_t>(idx) * 8u);
            h200_store_u4(s_in_bf16 + static_cast<size_t>(idx) * 8u, v);
            const uint32_t ws[4] = {v.x, v.y, v.z, v.w};
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 f = h200_bf16x2_to_f32x2(
                    *reinterpret_cast<const __nv_bfloat162*>(&ws[p]));
                local_max = fmaxf(local_max, fmaxf(fabsf(f.x), fabsf(f.y)));
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, off));
        }
        __shared__ float warp_max[8];
        if (lane == 0) {
            warp_max[warp] = local_max;
        }
        __syncthreads();
        if (tid == 0) {
            float amax = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                amax = fmaxf(amax, warp_max[w]);
            }
            if (isfinite(amax) && amax > 0.0f && amax < 16.0f && amax >= 0.0625f) {
                s_use_hfma2 = 1;
                s_in_scale = 1.0f;
            } else if (isfinite(amax) && amax >= 16.0f) {
                int exp_v = 0;
                frexpf(amax / 16.0f, &exp_v);
                const float sc = ldexpf(1.0f, exp_v);
                s_use_hfma2 = (isfinite(sc) && sc > 0.0f) ? 1 : 0;
                s_in_scale = (isfinite(sc) && sc > 0.0f) ? sc : 1.0f;
            } else {
                s_use_hfma2 = 0;
                s_in_scale = 1.0f;
            }
        }
        __syncthreads();
        use_hfma2 = s_use_hfma2;
        in_scale = s_in_scale;
        if (use_hfma2) {
            const float inv_s = 1.0f / in_scale;
            for (int idx = tid; idx < u4_count; idx += 256) {
                const uint4 v = h200_load_u4(s_in_bf16 + static_cast<size_t>(idx) * 8u);
                const uint32_t ws[4] = {v.x, v.y, v.z, v.w};
                uint32_t h_out[4];
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const float2 f = h200_bf16x2_to_f32x2(
                        *reinterpret_cast<const __nv_bfloat162*>(&ws[p]));
                    const __half2 h2 = __floats2half2_rn(f.x * inv_s, f.y * inv_s);
                    h_out[p] = *reinterpret_cast<const uint32_t*>(&h2);
                }
                h200_store_u4(s_in_h2 + static_cast<size_t>(idx) * 4u,
                    make_uint4(h_out[0], h_out[1], h_out[2], h_out[3]));
            }
            __syncthreads();
        }
    }

    const int vec_per_split = (vectors + split_k - 1) / split_k;
    const int total_tasks = col_tiles * split_k;

    for (int task = static_cast<int>(blockIdx.x); task < total_tasks;
         task += static_cast<int>(gridDim.x)) {
        const int split_id = task / col_tiles;
        const int tile_x = task - split_id * col_tiles;
        const int col = tile_x * kGemvOutPerCta + warp;
        if (col >= n) {
            continue;
        }
        const float sc0 = ScaleMode == 0 ? scales[col] : 1.0f;
        const int vec_begin = split_id * vec_per_split;
        const int vec_end = min(vectors, vec_begin + vec_per_split);
        const uint8_t* w_row = weights + static_cast<size_t>(col) * k;
        float acc = 0.0f;

        if (use_smem_in && use_hfma2) {
            if constexpr (ScaleMode == 0) {
                int vec = vec_begin + lane;
                for (; vec + 32 < vec_end; vec += 64) {
                    const uint4 w0 = h200_ld_l2_256b_evict_first_u4(
                        w_row + static_cast<size_t>(vec) * 16u);
                    const uint4 w1 = h200_ld_l2_256b_evict_first_u4(
                        w_row + static_cast<size_t>(vec + 32) * 16u);
                    const uint4 x0a = h200_load_u4(s_in_h2 + static_cast<size_t>(vec) * 8u);
                    const uint4 x0b = h200_load_u4(s_in_h2 + static_cast<size_t>(vec) * 8u + 4u);
                    const uint32_t x0[8] = {x0a.x, x0a.y, x0a.z, x0a.w, x0b.x, x0b.y, x0b.z, x0b.w};
                    const uint4 x1a = h200_load_u4(s_in_h2 + static_cast<size_t>(vec + 32) * 8u);
                    const uint4 x1b = h200_load_u4(s_in_h2 + static_cast<size_t>(vec + 32) * 8u + 4u);
                    const uint32_t x1[8] = {x1a.x, x1a.y, x1a.z, x1a.w, x1b.x, x1b.y, x1b.z, x1b.w};
                    acc += fp8_gemv_dot16_hfma2(w0, x0) + fp8_gemv_dot16_hfma2(w1, x1);
                }
                for (; vec < vec_end; vec += 32) {
                    const uint4 w0 = h200_ld_l2_256b_evict_first_u4(
                        w_row + static_cast<size_t>(vec) * 16u);
                    const uint4 x0a = h200_load_u4(s_in_h2 + static_cast<size_t>(vec) * 8u);
                    const uint4 x0b = h200_load_u4(s_in_h2 + static_cast<size_t>(vec) * 8u + 4u);
                    const uint32_t x0[8] = {x0a.x, x0a.y, x0a.z, x0a.w, x0b.x, x0b.y, x0b.z, x0b.w};
                    acc += fp8_gemv_dot16_hfma2(w0, x0);
                }
            } else if constexpr (ScaleMode == 1) {
                const float* sc_row = scales + static_cast<size_t>(col >> 7) * k_blk128;
                const int blk_start = vec_begin >> 3;
                const int blk_end = (vec_end + 7) >> 3;
                for (int blk_base = blk_start; blk_base < blk_end; blk_base += 4) {
                    const int blk = blk_base + (lane >> 3);
                    const int v_idx = (blk << 3) + (lane & 7);
                    if (blk < blk_end && v_idx >= vec_begin && v_idx < vec_end) {
                        const uint4 w0 = h200_ld_l2_256b_evict_first_u4(
                            w_row + static_cast<size_t>(v_idx) * 16u);
                        const uint4 x0a = h200_load_u4(s_in_h2 + static_cast<size_t>(v_idx) * 8u);
                        const uint4 x0b = h200_load_u4(s_in_h2 + static_cast<size_t>(v_idx) * 8u + 4u);
                        const uint32_t x0[8] = {x0a.x, x0a.y, x0a.z, x0a.w, x0b.x, x0b.y, x0b.z, x0b.w};
                        acc = fmaf(fp8_gemv_dot16_hfma2(w0, x0), sc_row[blk], acc);
                    }
                }
            } else {
                const float* sc_row = scales + static_cast<size_t>(col) * k_blk32;
                int vec = vec_begin + lane;
                for (; vec + 96 < vec_end; vec += 128) {
                    const uint4 w0 = h200_ld_l2_256b_evict_first_u4(
                        w_row + static_cast<size_t>(vec) * 16u);
                    const uint4 w1 = h200_ld_l2_256b_evict_first_u4(
                        w_row + static_cast<size_t>(vec + 32) * 16u);
                    const uint4 w2 = h200_ld_l2_256b_evict_first_u4(
                        w_row + static_cast<size_t>(vec + 64) * 16u);
                    const uint4 w3 = h200_ld_l2_256b_evict_first_u4(
                        w_row + static_cast<size_t>(vec + 96) * 16u);
                    const float s0 = __uint_as_float(
                        h200_ld_l2_256b_evict_first_u32(&sc_row[vec >> 1]));
                    const float s1 = __uint_as_float(
                        h200_ld_l2_256b_evict_first_u32(&sc_row[(vec + 32) >> 1]));
                    const float s2 = __uint_as_float(
                        h200_ld_l2_256b_evict_first_u32(&sc_row[(vec + 64) >> 1]));
                    const float s3 = __uint_as_float(
                        h200_ld_l2_256b_evict_first_u32(&sc_row[(vec + 96) >> 1]));
                    const uint4 x0a = h200_load_u4(s_in_h2 + static_cast<size_t>(vec) * 8u);
                    const uint4 x0b = h200_load_u4(s_in_h2 + static_cast<size_t>(vec) * 8u + 4u);
                    const uint32_t x0[8] = {x0a.x, x0a.y, x0a.z, x0a.w, x0b.x, x0b.y, x0b.z, x0b.w};
                    acc = fmaf(fp8_gemv_dot16_hfma2(w0, x0), s0, acc);
                    const uint4 x1a = h200_load_u4(s_in_h2 + static_cast<size_t>(vec + 32) * 8u);
                    const uint4 x1b = h200_load_u4(s_in_h2 + static_cast<size_t>(vec + 32) * 8u + 4u);
                    const uint32_t x1[8] = {x1a.x, x1a.y, x1a.z, x1a.w, x1b.x, x1b.y, x1b.z, x1b.w};
                    acc = fmaf(fp8_gemv_dot16_hfma2(w1, x1), s1, acc);
                    const uint4 x2a = h200_load_u4(s_in_h2 + static_cast<size_t>(vec + 64) * 8u);
                    const uint4 x2b = h200_load_u4(s_in_h2 + static_cast<size_t>(vec + 64) * 8u + 4u);
                    const uint32_t x2[8] = {x2a.x, x2a.y, x2a.z, x2a.w, x2b.x, x2b.y, x2b.z, x2b.w};
                    acc = fmaf(fp8_gemv_dot16_hfma2(w2, x2), s2, acc);
                    const uint4 x3a = h200_load_u4(s_in_h2 + static_cast<size_t>(vec + 96) * 8u);
                    const uint4 x3b = h200_load_u4(s_in_h2 + static_cast<size_t>(vec + 96) * 8u + 4u);
                    const uint32_t x3[8] = {x3a.x, x3a.y, x3a.z, x3a.w, x3b.x, x3b.y, x3b.z, x3b.w};
                    acc = fmaf(fp8_gemv_dot16_hfma2(w3, x3), s3, acc);
                }
                for (; vec + 32 < vec_end; vec += 64) {
                    const uint4 w0 = h200_ld_l2_256b_evict_first_u4(
                        w_row + static_cast<size_t>(vec) * 16u);
                    const uint4 w1 = h200_ld_l2_256b_evict_first_u4(
                        w_row + static_cast<size_t>(vec + 32) * 16u);
                    const float s0 = __uint_as_float(
                        h200_ld_l2_256b_evict_first_u32(&sc_row[vec >> 1]));
                    const float s1 = __uint_as_float(
                        h200_ld_l2_256b_evict_first_u32(&sc_row[(vec + 32) >> 1]));
                    const uint4 x0a = h200_load_u4(s_in_h2 + static_cast<size_t>(vec) * 8u);
                    const uint4 x0b = h200_load_u4(s_in_h2 + static_cast<size_t>(vec) * 8u + 4u);
                    const uint32_t x0[8] = {x0a.x, x0a.y, x0a.z, x0a.w, x0b.x, x0b.y, x0b.z, x0b.w};
                    const uint4 x1a = h200_load_u4(s_in_h2 + static_cast<size_t>(vec + 32) * 8u);
                    const uint4 x1b = h200_load_u4(s_in_h2 + static_cast<size_t>(vec + 32) * 8u + 4u);
                    const uint32_t x1[8] = {x1a.x, x1a.y, x1a.z, x1a.w, x1b.x, x1b.y, x1b.z, x1b.w};
                    acc = fmaf(fp8_gemv_dot16_hfma2(w0, x0), s0, acc);
                    acc = fmaf(fp8_gemv_dot16_hfma2(w1, x1), s1, acc);
                }
                for (; vec < vec_end; vec += 32) {
                    const uint4 w0 = h200_ld_l2_256b_evict_first_u4(
                        w_row + static_cast<size_t>(vec) * 16u);
                    const float s0 = __uint_as_float(
                        h200_ld_l2_256b_evict_first_u32(&sc_row[vec >> 1]));
                    const uint4 x0a = h200_load_u4(s_in_h2 + static_cast<size_t>(vec) * 8u);
                    const uint4 x0b = h200_load_u4(s_in_h2 + static_cast<size_t>(vec) * 8u + 4u);
                    const uint32_t x0[8] = {x0a.x, x0a.y, x0a.z, x0a.w, x0b.x, x0b.y, x0b.z, x0b.w};
                    acc = fmaf(fp8_gemv_dot16_hfma2(w0, x0), s0, acc);
                }
            }
            acc *= in_scale;
        } else {
            const uint16_t* in_src = use_smem_in ? s_in_bf16 : input;
            if constexpr (ScaleMode == 0) {
                int vec = vec_begin + lane;
                for (; vec + 32 < vec_end; vec += 64) {
                    const uint4 w0 = h200_ld_l2_256b_evict_first_u4(
                        w_row + static_cast<size_t>(vec) * 16u);
                    const uint4 w1 = h200_ld_l2_256b_evict_first_u4(
                        w_row + static_cast<size_t>(vec + 32) * 16u);
                    fp8_gemv_compute_vec_f32<1, 0>(w0, in_src + static_cast<size_t>(vec) * 16u, 1.0f, acc);
                    fp8_gemv_compute_vec_f32<1, 0>(w1, in_src + static_cast<size_t>(vec + 32) * 16u, 1.0f, acc);
                }
                for (; vec < vec_end; vec += 32) {
                    const uint4 w0 = h200_ld_l2_256b_evict_first_u4(
                        w_row + static_cast<size_t>(vec) * 16u);
                    fp8_gemv_compute_vec_f32<1, 0>(w0, in_src + static_cast<size_t>(vec) * 16u, 1.0f, acc);
                }
            } else if constexpr (ScaleMode == 1) {
                const float* sc_row = scales + static_cast<size_t>(col >> 7) * k_blk128;
                for (int vec = vec_begin + lane; vec < vec_end; vec += 32) {
                    const uint4 w0 = h200_ld_l2_256b_evict_first_u4(
                        w_row + static_cast<size_t>(vec) * 16u);
                    fp8_gemv_compute_vec_f32<1, 1>(
                        w0, in_src + static_cast<size_t>(vec) * 16u, sc_row[vec >> 3], acc);
                }
            } else {
                const float* sc_row = scales + static_cast<size_t>(col) * k_blk32;
                for (int vec = vec_begin + lane; vec < vec_end; vec += 32) {
                    const uint4 w0 = h200_ld_l2_256b_evict_first_u4(
                        w_row + static_cast<size_t>(vec) * 16u);
                    fp8_gemv_compute_vec_f32<1, 2>(
                        w0, in_src + static_cast<size_t>(vec) * 16u, sc_row[vec >> 1], acc);
                }
            }
        }

        const float sum = h200_warp_reduce_sum(acc) * sc0;
        if (lane == 0) {
            float* dst = output + col;
            if (split_k == 1) {
                *dst = sum;
            } else {
                atomicAdd(dst, sum);
            }
        }
    }
}

template <int MaxM, int ScaleMode>
__device__ __forceinline__ void fp8_gemv_unpack_h2_vec(
    const uint4& w_vec, __half2 (&w_h2)[8]
) {
    const uint32_t w_words[4] = {w_vec.x, w_vec.y, w_vec.z, w_vec.w};
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        w_h2[w * 2] = __half2(__nv_cvt_fp8x2_to_halfraw2(
            static_cast<__nv_fp8x2_storage_t>(w_words[w] & 0xffffu), __NV_E4M3));
        w_h2[w * 2 + 1] = __half2(__nv_cvt_fp8x2_to_halfraw2(
            static_cast<__nv_fp8x2_storage_t>(w_words[w] >> 16), __NV_E4M3));
    }
}

__device__ __forceinline__ float fp8_gemv_dot16_h2_unpacked(
    const __half2 (&w_h2)[8], const uint32_t* x_h2
) {
    __half2 h_acc = __float2half2_rn(0.0f);
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        h_acc = __hfma2(w_h2[p], *reinterpret_cast<const __half2*>(&x_h2[p]), h_acc);
    }
    const float2 f = __half22float2(h_acc);
    return f.x + f.y;
}

template <int MaxM, int ScaleMode>
__device__ __forceinline__ void fp8_gemv_multi_accum_vec(
    const uint4& w0_vec, const uint4& w1_vec, const __half2* h2_src,
    int row_h2_stride, int vec, int m, bool has_c1, float vs0, float vs1,
    float (&acc0)[MaxM], float (&acc1)[MaxM]
) {
    const size_t x_col = static_cast<size_t>(vec) * 8u;
    const uint32_t w0w[4] = {w0_vec.x, w0_vec.y, w0_vec.z, w0_vec.w};
    const uint32_t w1w[4] = {w1_vec.x, w1_vec.y, w1_vec.z, w1_vec.w};
    __half2 h0[MaxM];
    __half2 h1[MaxM];
    #pragma unroll
    for (int r = 0; r < MaxM; ++r) {
        h0[r] = __float2half2_rn(0.0f);
        h1[r] = __float2half2_rn(0.0f);
    }
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        const __half2 a0 = __half2(__nv_cvt_fp8x2_to_halfraw2(
            static_cast<__nv_fp8x2_storage_t>(w0w[half * 2] & 0xffffu), __NV_E4M3));
        const __half2 b0 = __half2(__nv_cvt_fp8x2_to_halfraw2(
            static_cast<__nv_fp8x2_storage_t>(w0w[half * 2] >> 16), __NV_E4M3));
        const __half2 c0 = __half2(__nv_cvt_fp8x2_to_halfraw2(
            static_cast<__nv_fp8x2_storage_t>(w0w[half * 2 + 1] & 0xffffu), __NV_E4M3));
        const __half2 d0 = __half2(__nv_cvt_fp8x2_to_halfraw2(
            static_cast<__nv_fp8x2_storage_t>(w0w[half * 2 + 1] >> 16), __NV_E4M3));
        __half2 a1 = __float2half2_rn(0.0f);
        __half2 b1 = __float2half2_rn(0.0f);
        __half2 c1 = __float2half2_rn(0.0f);
        __half2 d1 = __float2half2_rn(0.0f);
        if (has_c1) {
            a1 = __half2(__nv_cvt_fp8x2_to_halfraw2(
                static_cast<__nv_fp8x2_storage_t>(w1w[half * 2] & 0xffffu), __NV_E4M3));
            b1 = __half2(__nv_cvt_fp8x2_to_halfraw2(
                static_cast<__nv_fp8x2_storage_t>(w1w[half * 2] >> 16), __NV_E4M3));
            c1 = __half2(__nv_cvt_fp8x2_to_halfraw2(
                static_cast<__nv_fp8x2_storage_t>(w1w[half * 2 + 1] & 0xffffu), __NV_E4M3));
            d1 = __half2(__nv_cvt_fp8x2_to_halfraw2(
                static_cast<__nv_fp8x2_storage_t>(w1w[half * 2 + 1] >> 16), __NV_E4M3));
        }
        const size_t x_off = x_col + static_cast<size_t>(half) * 4u;
        #pragma unroll
        for (int r = 0; r < MaxM; ++r) {
            if (r < m) {
                const uint4 xv = h200_load_u4(
                    h2_src + static_cast<size_t>(r) * row_h2_stride + x_off);
                const __half2 x0 = *reinterpret_cast<const __half2*>(&xv.x);
                const __half2 x1 = *reinterpret_cast<const __half2*>(&xv.y);
                const __half2 x2 = *reinterpret_cast<const __half2*>(&xv.z);
                const __half2 x3 = *reinterpret_cast<const __half2*>(&xv.w);
                h0[r] = __hfma2(a0, x0, h0[r]);
                h0[r] = __hfma2(b0, x1, h0[r]);
                h0[r] = __hfma2(c0, x2, h0[r]);
                h0[r] = __hfma2(d0, x3, h0[r]);
                if (has_c1) {
                    h1[r] = __hfma2(a1, x0, h1[r]);
                    h1[r] = __hfma2(b1, x1, h1[r]);
                    h1[r] = __hfma2(c1, x2, h1[r]);
                    h1[r] = __hfma2(d1, x3, h1[r]);
                }
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < MaxM; ++r) {
        if (r < m) {
            const float2 f0 = __half22float2(h0[r]);
            const float d0 = f0.x + f0.y;
            if constexpr (ScaleMode == 0) {
                acc0[r] += d0;
            } else {
                acc0[r] = fmaf(d0, vs0, acc0[r]);
            }
            if (has_c1) {
                const float2 f1 = __half22float2(h1[r]);
                const float d1 = f1.x + f1.y;
                if constexpr (ScaleMode == 0) {
                    acc1[r] += d1;
                } else {
                    acc1[r] = fmaf(d1, vs1, acc1[r]);
                }
            }
        }
    }
}

template <int MaxM, int ScaleMode>
__device__ __forceinline__ void fp8_gemv_1col_accum_vec(
    const uint4& w_vec, const __half2* h2_src, int row_h2_stride,
    int vec, int m, float vs, float (&acc)[MaxM]
) {
    const size_t x_col = static_cast<size_t>(vec) * 8u;
    const uint32_t ww[4] = {w_vec.x, w_vec.y, w_vec.z, w_vec.w};
    __half2 h[MaxM];
    #pragma unroll
    for (int r = 0; r < MaxM; ++r) {
        h[r] = __float2half2_rn(0.0f);
    }
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        const __half2 a = __half2(__nv_cvt_fp8x2_to_halfraw2(
            static_cast<__nv_fp8x2_storage_t>(ww[half * 2] & 0xffffu), __NV_E4M3));
        const __half2 b = __half2(__nv_cvt_fp8x2_to_halfraw2(
            static_cast<__nv_fp8x2_storage_t>(ww[half * 2] >> 16), __NV_E4M3));
        const __half2 c = __half2(__nv_cvt_fp8x2_to_halfraw2(
            static_cast<__nv_fp8x2_storage_t>(ww[half * 2 + 1] & 0xffffu), __NV_E4M3));
        const __half2 d = __half2(__nv_cvt_fp8x2_to_halfraw2(
            static_cast<__nv_fp8x2_storage_t>(ww[half * 2 + 1] >> 16), __NV_E4M3));
        const size_t x_off = x_col + static_cast<size_t>(half) * 4u;
        #pragma unroll
        for (int r = 0; r < MaxM; ++r) {
            if (r < m) {
                const uint4 xv = h200_load_u4(
                    h2_src + static_cast<size_t>(r) * row_h2_stride + x_off);
                h[r] = __hfma2(a, *reinterpret_cast<const __half2*>(&xv.x), h[r]);
                h[r] = __hfma2(b, *reinterpret_cast<const __half2*>(&xv.y), h[r]);
                h[r] = __hfma2(c, *reinterpret_cast<const __half2*>(&xv.z), h[r]);
                h[r] = __hfma2(d, *reinterpret_cast<const __half2*>(&xv.w), h[r]);
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < MaxM; ++r) {
        if (r < m) {
            const float2 f = __half22float2(h[r]);
            const float dv = f.x + f.y;
            if constexpr (ScaleMode == 0) {
                acc[r] += dv;
            } else {
                acc[r] = fmaf(dv, vs, acc[r]);
            }
        }
    }
}

__device__ __forceinline__ float2 fp8_gemv_dot16_bf16_pair(
    const uint4& w0_vec, const uint4& w1_vec, const uint16_t* rp, bool has_c1
) {
    const uint4 xa = h200_load_u4(rp);
    const uint4 xb = h200_load_u4(rp + 8);
    float d0 = 0.0f;
    float d1 = 0.0f;
    #pragma unroll 1
    for (int w = 0; w < 4; ++w) {
        const uint32_t xv0 = (w == 0) ? xa.x : ((w == 1) ? xa.z : ((w == 2) ? xb.x : xb.z));
        const uint32_t xv1 = (w == 0) ? xa.y : ((w == 1) ? xa.w : ((w == 2) ? xb.y : xb.w));
        const uint32_t w0w = (w == 0) ? w0_vec.x : ((w == 1) ? w0_vec.y : ((w == 2) ? w0_vec.z : w0_vec.w));
        const float2 x0 = h200_bf16x2_to_f32x2(*reinterpret_cast<const __nv_bfloat162*>(&xv0));
        const float2 x1 = h200_bf16x2_to_f32x2(*reinterpret_cast<const __nv_bfloat162*>(&xv1));
        const float2 a0 = h200_fp8x2_to_f32x2(static_cast<uint16_t>(w0w & 0xffffu));
        const float2 b0 = h200_fp8x2_to_f32x2(static_cast<uint16_t>(w0w >> 16));
        d0 = fmaf(x0.x, a0.x, d0);
        d0 = fmaf(x0.y, a0.y, d0);
        d0 = fmaf(x1.x, b0.x, d0);
        d0 = fmaf(x1.y, b0.y, d0);
        if (has_c1) {
            const uint32_t w1w = (w == 0) ? w1_vec.x : ((w == 1) ? w1_vec.y : ((w == 2) ? w1_vec.z : w1_vec.w));
            const float2 a1 = h200_fp8x2_to_f32x2(static_cast<uint16_t>(w1w & 0xffffu));
            const float2 b1 = h200_fp8x2_to_f32x2(static_cast<uint16_t>(w1w >> 16));
            d1 = fmaf(x0.x, a1.x, d1);
            d1 = fmaf(x0.y, a1.y, d1);
            d1 = fmaf(x1.x, b1.x, d1);
            d1 = fmaf(x1.y, b1.y, d1);
        }
    }
    return make_float2(d0, d1);
}

__device__ __forceinline__ unsigned striped_peak(uint4 value) {
    const unsigned words[4] = {value.x, value.y, value.z, value.w};
    unsigned peak = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const unsigned lo = words[i] & 0x7fffu;
        const unsigned hi = (words[i] >> 16) & 0x7fffu;
        peak = max(peak, max(lo <= 0x7f80u ? lo : 0u, hi <= 0x7f80u ? hi : 0u));
    }
    return peak;
}

__device__ __forceinline__ uint4 striped_convert(uint4 value, float inv_scale) {
    const unsigned words[4] = {value.x, value.y, value.z, value.w};
    unsigned converted[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 x = h200_bf16x2_to_f32x2(*reinterpret_cast<const __nv_bfloat162*>(&words[i]));
        const __half2 y = __floats2half2_rn(x.x * inv_scale, x.y * inv_scale);
        converted[i] = *reinterpret_cast<const unsigned*>(&y);
    }
    return make_uint4(converted[0], converted[1], converted[2], converted[3]);
}

__global__ void __launch_bounds__(256, 4) striped_pack(
    const uint16_t* __restrict__ input, __half2* __restrict__ packed,
    float* __restrict__ scales, int k
) {
    __shared__ unsigned warp_max[8];
    __shared__ float scale;
    const int tid = static_cast<int>(threadIdx.x);
    const int row = static_cast<int>(blockIdx.x);
    const int count = k >> 3;
    const uint4* src = reinterpret_cast<const uint4*>(input) + row * count;
    uint4* dst = reinterpret_cast<uint4*>(packed) + row * count;
    unsigned peak = 0;
    for (int i = tid; i < count; i += 256) peak = max(peak, striped_peak(src[i]));
    peak = __reduce_max_sync(0xffffffffu, peak);
    if ((tid & 31) == 0) warp_max[tid >> 5] = peak;
    __syncthreads();
    if (tid == 0) {
        #pragma unroll
        for (int w = 1; w < 8; ++w) peak = max(peak, warp_max[w]);
        float factor;
        scale = fp8_prescale_row(__uint_as_float(peak << 16), factor) ? factor : 0.0f;
        scales[row] = scale;
    }
    __syncthreads();
    if (scale > 0.0f) {
        const float inv = 1.0f / scale;
        for (int i = tid; i < count; i += 256) {
            dst[(i >> 1) + (i & 1) * (count >> 1)] = striped_convert(src[i], inv);
        }
    }
}

template<int Rows>
__device__ __forceinline__ void striped_dot(
    uint4 w0, uint4 w1, const __half2* x, int vectors, int vec, float vs, float second,
    float (&a)[Rows], float (&b)[Rows]
) {
    __half2 h0[8];
    __half2 h1[8];
    fp8_gemv_unpack_h2_vec<Rows, 1>(w0, h0);
    fp8_gemv_unpack_h2_vec<Rows, 1>(w1, h1);
    #pragma unroll
    for (int r = 0; r < Rows; ++r) {
        const uint4* src = reinterpret_cast<const uint4*>(x) + (r * 2) * vectors + vec;
        const uint4 lo = src[0];
        const uint4 hi = src[vectors];
        const uint32_t words[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
        a[r] = fmaf(fp8_gemv_dot16_h2_unpacked(h0, words), vs, a[r]);
        b[r] = fmaf(fp8_gemv_dot16_h2_unpacked(h1, words), second, b[r]);
    }
}

template<int Splits, int Width>
__device__ __forceinline__ float ordered_sum(const float (&parts)[Splits][Width], int i) {
    float sum = 0.0f;
    #pragma unroll
    for (int s = 0; s < Splits; ++s) sum = __fadd_rn(sum, parts[s][i]);
    return sum;
}

template<int Splits, int Rows, class Output>
__device__ __forceinline__ void ordered_store(
    float (&a)[Rows], float (&b)[Rows], Output* output, int n, int col
) {
    __shared__ float parts[Splits][2 * Rows];
    const int tid = static_cast<int>(threadIdx.x);
    #pragma unroll
    for (int r = 0; r < Rows; ++r) {
        const float lo = h200_warp_reduce_sum(a[r]);
        const float hi = h200_warp_reduce_sum(b[r]);
        if ((tid & 31) == 0 && tid < 32 * Splits) {
            parts[tid >> 5][2 * r] = lo;
            parts[tid >> 5][2 * r + 1] = hi;
        }
    }
    __syncthreads();
    if (tid < 2 * Rows) {
        output[(tid >> 1) * n + col + (tid & 1)] = ordered_sum(parts, tid);
    }
}

template<int Rows, class Output, bool Head = false>
__device__ __forceinline__ void striped_project(
    const uint8_t* __restrict__ weights, const float* __restrict__ scales,
    const uint16_t* __restrict__ input, const __half2* __restrict__ packed,
    float (&row_scale)[Rows], Output* __restrict__ output, int n, int k, int block, int splits = 1
) {
    const int lane = threadIdx.x & 31;
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int col = (splits == 1 ? block * 4 + warp : block) * 2;
    const uint8_t* w = weights + col * k;
    const float* tile = scales + (Head ? col * (k >> 5) : (col >> 7) * (k >> 7));
    float a[Rows] = {};
    float b[Rows] = {};
    static_assert(Rows >= 1 && Rows <= 8);
    bool ok = true;
    #pragma unroll
    for (int i = 0; i < Rows; ++i) ok &= row_scale[i] > 0.0f;
    const int vectors = k >> 4;
    const int slice = splits == 3 ? 118 : 88;
    const int begin = splits == 1 ? 0 : warp * slice;
    const int end = splits == 1 ? vectors : min(vectors, begin + slice);
    if (ok) {
        #pragma unroll (Rows <= 4 ? 2 : 1)
        for (int v = begin + lane; v < end; v += 32) {
            const uint4 w0 = h200_ld_l2_256b_evict_first_u4(w + v * 16);
            const uint4 w1 = h200_ld_l2_256b_evict_first_u4(w + k + v * 16);
            const float sc = __ldg(tile + (v >> (Head ? 1 : 3)));
            const float second = Head ? __ldg(tile + (k >> 5) + (v >> 1)) : sc;
            striped_dot(w0, w1, packed, vectors, v, sc, second, a, b);
        }
        #pragma unroll
        for (int r = 0; r < Rows; ++r) {
            a[r] *= row_scale[r];
            b[r] *= row_scale[r];
        }
    } else {
        #pragma unroll 1
        for (int v = begin + lane; v < end; v += 32) {
            const uint4 w0 = h200_ld_l2_256b_evict_first_u4(w + v * 16);
            const uint4 w1 = h200_ld_l2_256b_evict_first_u4(w + k + v * 16);
            const float sc = __ldg(tile + (v >> (Head ? 1 : 3)));
            const float second = Head ? __ldg(tile + (k >> 5) + (v >> 1)) : sc;
            #pragma unroll
            for (int r = 0; r < Rows; ++r) {
                const float2 d = fp8_gemv_dot16_bf16_pair(
                    w0, w1, input + r * k + v * 16, true);
                a[r] = fmaf(d.x, sc, a[r]);
                b[r] = fmaf(d.y, second, b[r]);
            }
        }
    }
    if (splits == 3) return ordered_store<3>(a, b, output, n, col);
    if (splits == 4) return ordered_store<4>(a, b, output, n, col);
    #pragma unroll
    for (int r = 0; r < Rows; ++r) {
        const float lo = h200_warp_reduce_sum(a[r]);
        const float hi = h200_warp_reduce_sum(b[r]);
        if (!lane) {
            output[r * n + col] = lo;
            output[r * n + col + 1] = hi;
        }
    }
}

template<int Rows, class Output, bool Head = false>
__global__ void __launch_bounds__(128, (Rows <= 4 ? 4 : 3)) striped_global(
    const uint8_t* __restrict__ weights, const float* __restrict__ scales,
    const uint16_t* __restrict__ input, const __half2* __restrict__ packed,
    const float* __restrict__ row_scales, Output* __restrict__ output, int n, int k
) {
    float row_scale[Rows];
    #pragma unroll
    for (int i = 0; i < Rows; ++i) row_scale[i] = __ldg(row_scales + i);
    striped_project<Rows, Output, Head>(weights, scales, input, packed, row_scale, output, n, k, blockIdx.x);
}

template<int Rows, int K>
__global__ void __launch_bounds__(128, 4) striped_shared(
    const uint8_t* __restrict__ weights, const float* __restrict__ scales,
    const uint16_t* __restrict__ input, float* __restrict__ output, int n
) {
    static_assert(Rows <= 4);
    static_assert(K == 1280 || K == 1536);
    constexpr int count = K / 8;
    constexpr int per_lane = count / 32;
    __shared__ uint4 packed[Rows * count];
    __shared__ float scale[Rows];
    const int row = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (row < Rows) {
        const uint4* src = reinterpret_cast<const uint4*>(input) + row * count;
        uint4 data[per_lane];
        unsigned peak = 0;
        #pragma unroll
        for (int j = 0; j < per_lane; ++j) {
            data[j] = src[j * 32 + lane];
            peak = max(peak, striped_peak(data[j]));
        }
        peak = __reduce_max_sync(0xffffffffu, peak);
        float factor;
        const int valid = fp8_prescale_row(__uint_as_float(peak << 16), factor);
        if (!lane) scale[row] = valid ? factor : 0.0f;
        if (valid) {
            const float inv = 1.0f / factor;
            #pragma unroll
            for (int j = 0; j < per_lane; ++j) {
                const int i = j * 32 + lane;
                packed[row * count + (i >> 1) + (i & 1) * (count >> 1)] = striped_convert(data[j], inv);
            }
        }
    }
    __syncthreads();
    float row_scale[Rows];
    #pragma unroll
    for (int i = 0; i < Rows; ++i) row_scale[i] = scale[i];
    striped_project(weights, scales, input, reinterpret_cast<const __half2*>(packed),
                    row_scale, output, n, K, blockIdx.x);
}

constexpr bool use_striped_projection(int m, int n, int k, int scale_mode, int split_k) {
    if (m < 1 || m > 8 || scale_mode != 1 || split_k != 1) return false;
    if (m == 1 && k == 5632 && (n == 1280 || n == 1536 || n == 2560)) return true;
    return (k == 5632 && (n == 7680 || n == 3840 || n == 3584 || n == 4096 || n == 11264)) ||
           (n == 5632 && (k == 1280 || k == 1536 || k == 3584 || k == 4096 || k == 11264));
}

constexpr bool ordered_fp8(int m, int n, int k, int scale_mode, int splits) {
    if (m < 1 || m > 8 || k != 5632 || scale_mode != 1) return false;
    return (n == 256 && splits == 8) ||
           (m > 1 && (n == 1280 || n == 1536) && splits == 4) ||
           (m > 1 && n == 2560 && splits == 3);
}

constexpr bool ordered_bf16(int m, int n, int k, int splits) {
    return m >= 1 && m <= 8 && k == 5632 && splits == 8 &&
           (n == 60 || n == 128 || n == 256 || n == 512 || n == 1024);
}

template<int Rows, int Splits>
__global__ void __launch_bounds__(32 * Splits, (Rows == 6 ? 32 : 24) / Splits) fp8_ordered(
    const uint8_t* __restrict__ weights, const float* __restrict__ scales,
    const uint16_t* __restrict__ input, const __half2* __restrict__ packed,
    const float* __restrict__ row_scales, float* __restrict__ output, int n
) {
    constexpr int k = 5632;
    constexpr int vectors = k / 16;
    constexpr int slice = (vectors + Splits - 1) / Splits;
    const int col = static_cast<int>(blockIdx.x) * 2;
    const int begin = static_cast<int>(threadIdx.x >> 5) * slice;
    const int end = min(vectors, begin + slice);
    const int lane = threadIdx.x & 31;
    const uint8_t* w = weights + col * k;
    const float* sc = scales + (col >> 7) * (k >> 7);
    float a[Rows] = {};
    float b[Rows] = {};
    bool fast = true;
    #pragma unroll
    for (int r = 0; r < Rows; ++r) fast &= __ldg(row_scales + r) > 0.0f;
    if (fast) {
        const int start = Rows == 1 ? (begin & ~7) : begin;
        #pragma unroll 1
        for (int v = start + lane; v < end; v += 32) {
            if constexpr (Rows == 1) {
                if (v < begin) continue;
            }
            const uint4 w0 = h200_ld_l2_256b_evict_first_u4(w + v * 16);
            const uint4 w1 = h200_ld_l2_256b_evict_first_u4(w + k + v * 16);
            const float vs = __ldg(sc + (v >> 3));
            striped_dot(w0, w1, packed, vectors, v, vs, vs, a, b);
        }
        #pragma unroll
        for (int r = 0; r < Rows; ++r) {
            const float scale = __ldg(row_scales + r);
            a[r] *= scale;
            b[r] *= scale;
        }
    } else {
        #pragma unroll 1
        for (int v = begin + lane; v < end; v += 32) {
            const uint4 w0 = h200_ld_l2_256b_evict_first_u4(w + v * 16);
            const uint4 w1 = h200_ld_l2_256b_evict_first_u4(w + k + v * 16);
            const float vs = __ldg(sc + (v >> 3));
            #pragma unroll
            for (int r = 0; r < Rows; ++r) {
                const float2 d = fp8_gemv_dot16_bf16_pair(w0, w1, input + r * k + v * 16, true);
                a[r] = fmaf(d.x, vs, a[r]);
                b[r] = fmaf(d.y, vs, b[r]);
            }
        }
    }
    ordered_store<Splits>(a, b, output, n, col);
}

template<int Rows>
__global__ void __launch_bounds__(256) bf16_ordered(
    const uint16_t* __restrict__ weights, const uint16_t* __restrict__ input,
    float* __restrict__ output, int n
) {
    constexpr int k = 5632;
    constexpr int slice = k / (8 * 8);
    const int col = static_cast<int>(blockIdx.x) * 2;
    const int begin = static_cast<int>(threadIdx.x >> 5) * slice;
    const int lane = threadIdx.x & 31;
    const uint16_t* w = weights + col * k;
    float a[Rows] = {};
    float b[Rows] = {};
    #pragma unroll 1
    for (int v = lane; v < slice; v += 32) {
        const int base = (begin + v) * 8;
        const uint4 lo = h200_ld_l2_256b_evict_first_u4(w + base);
        const uint4 hi = h200_ld_l2_256b_evict_first_u4(w + k + base);
        const uint32_t wl[4] = {lo.x, lo.y, lo.z, lo.w};
        const uint32_t wh[4] = {hi.x, hi.y, hi.z, hi.w};
        #pragma unroll
        for (int r = 0; r < Rows; ++r) {
            const uint4 x = h200_load_u4(input + r * k + base);
            const uint32_t words[4] = {x.x, x.y, x.z, x.w};
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 left = h200_bf16x2_to_f32x2(*reinterpret_cast<const __nv_bfloat162*>(&wl[p]));
                const float2 right = h200_bf16x2_to_f32x2(*reinterpret_cast<const __nv_bfloat162*>(&wh[p]));
                const float2 v2 = h200_bf16x2_to_f32x2(*reinterpret_cast<const __nv_bfloat162*>(&words[p]));
                a[r] = fmaf(v2.x, left.x, a[r]);
                a[r] = fmaf(v2.y, left.y, a[r]);
                b[r] = fmaf(v2.x, right.x, b[r]);
                b[r] = fmaf(v2.y, right.y, b[r]);
            }
        }
    }
    ordered_store<8>(a, b, output, n, col);
}

template<int Rows = 1>
void launch_ordered(
    const void* weights, const float* scales, const uint16_t* input, const __half2* packed,
    const float* row_scales, float* output, int m, int n, int splits, cudaStream_t stream
) {
    if constexpr (Rows < 8) {
        if (m != Rows) {
            launch_ordered<Rows + 1>(weights, scales, input, packed, row_scales, output, m, n, splits, stream);
            return;
        }
    }
    if (!scales) {
        bf16_ordered<Rows><<<n / 2, 256, 0, stream>>>(
            static_cast<const uint16_t*>(weights), input, output, n);
        return;
    }
    const uint8_t* w = static_cast<const uint8_t*>(weights);
    if constexpr (Rows > 1) {
        if (splits == 3) {
            fp8_ordered<Rows, 3><<<n / 2, 96, 0, stream>>>(
                w, scales, input, packed, row_scales, output, n);
            return;
        }
        if (splits == 4) {
            fp8_ordered<Rows, 4><<<n / 2, 128, 0, stream>>>(
                w, scales, input, packed, row_scales, output, n);
            return;
        }
    }
    fp8_ordered<Rows, 8><<<n / 2, 256, 0, stream>>>(
        w, scales, input, packed, row_scales, output, n);
}

template <int MaxM, int ScaleMode>
__global__ void __launch_bounds__(256, 4) fp8_gemv_multi_1col_kernel(
    const uint8_t* weights, const float* scales, const uint16_t* input,
    const __half2* in_h2_global, const float* in_scales_global,
    float* output, int m, int n, int k, int col_tiles, int split_k
) {
    __shared__ float s_row_scale[MaxM];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    int my_ok = 1;
    if (tid < m) {
        const float sc = __ldg(&in_scales_global[tid]);
        s_row_scale[tid] = sc;
        my_ok = (sc > 0.0f) ? 1 : 0;
    }
    const int all_h2 = __syncthreads_and(my_ok);
    const int vectors = k >> 4;
    const int k_blk128 = (k + 127) >> 7;
    const int k_blk32 = (k + 31) >> 5;
    const int row_h2_stride = k >> 1;
    const int vec_per_split = (vectors + split_k - 1) / split_k;
    const int total_tasks = col_tiles * split_k;

    for (int task = static_cast<int>(blockIdx.x); task < total_tasks;
         task += static_cast<int>(gridDim.x)) {
        const int split_id = task / col_tiles;
        const int tile_x = task - split_id * col_tiles;
        const int col = tile_x * 8 + warp;
        if (col >= n) {
            continue;
        }
        const float sc0 = ScaleMode == 0 ? __ldg(&scales[col]) : 1.0f;
        const int vec_begin = split_id * vec_per_split;
        const int vec_end = min(vectors, vec_begin + vec_per_split);
        const uint8_t* w_row = weights + static_cast<size_t>(col) * k;
        const float* s_row = ScaleMode == 1
            ? (scales + static_cast<size_t>(col >> 7) * k_blk128)
            : (ScaleMode == 2 ? (scales + static_cast<size_t>(col) * k_blk32) : nullptr);
        float acc[MaxM];
        #pragma unroll
        for (int r = 0; r < MaxM; ++r) {
            acc[r] = 0.0f;
        }
        if (all_h2) {
            int vec = vec_begin + lane;
            for (; vec + 32 < vec_end; vec += 64) {
                const int vec_b = vec + 32;
                const uint4 w_a = h200_ld_l2_256b_evict_first_u4(
                    w_row + static_cast<size_t>(vec) * 16u);
                const uint4 w_b = h200_ld_l2_256b_evict_first_u4(
                    w_row + static_cast<size_t>(vec_b) * 16u);
                const float vs_a = ScaleMode == 0 ? 1.0f
                    : (ScaleMode == 1 ? __ldg(&s_row[vec >> 3])
                        : __uint_as_float(h200_ld_l2_256b_evict_first_u32(&s_row[vec >> 1])));
                const float vs_b = ScaleMode == 0 ? 1.0f
                    : (ScaleMode == 1 ? __ldg(&s_row[vec_b >> 3])
                        : __uint_as_float(h200_ld_l2_256b_evict_first_u32(&s_row[vec_b >> 1])));
                fp8_gemv_1col_accum_vec<MaxM, ScaleMode>(
                    w_a, in_h2_global, row_h2_stride, vec, m, vs_a, acc);
                fp8_gemv_1col_accum_vec<MaxM, ScaleMode>(
                    w_b, in_h2_global, row_h2_stride, vec_b, m, vs_b, acc);
            }
            for (; vec < vec_end; vec += 32) {
                const uint4 w_a = h200_ld_l2_256b_evict_first_u4(
                    w_row + static_cast<size_t>(vec) * 16u);
                const float vs_a = ScaleMode == 0 ? 1.0f
                    : (ScaleMode == 1 ? __ldg(&s_row[vec >> 3])
                        : __uint_as_float(h200_ld_l2_256b_evict_first_u32(&s_row[vec >> 1])));
                fp8_gemv_1col_accum_vec<MaxM, ScaleMode>(
                    w_a, in_h2_global, row_h2_stride, vec, m, vs_a, acc);
            }
            #pragma unroll
            for (int r = 0; r < MaxM; ++r) {
                if (r < m) {
                    acc[r] *= s_row_scale[r];
                }
            }
        } else {
            const uint4 z = make_uint4(0u, 0u, 0u, 0u);
            for (int vec = vec_begin + lane; vec < vec_end; vec += 32) {
                const uint4 w_a = h200_ld_l2_256b_evict_first_u4(
                    w_row + static_cast<size_t>(vec) * 16u);
                const float vs_a = ScaleMode == 0 ? 1.0f
                    : (ScaleMode == 1 ? __ldg(&s_row[vec >> 3]) : __ldg(&s_row[vec >> 1]));
                const int base = vec * 16;
                #pragma unroll
                for (int r = 0; r < MaxM; ++r) {
                    if (r < m) {
                        const float2 ds = fp8_gemv_dot16_bf16_pair(
                            w_a, z, input + static_cast<size_t>(r) * k + base, false);
                        if constexpr (ScaleMode == 0) {
                            acc[r] += ds.x;
                        } else {
                            acc[r] = fmaf(ds.x, vs_a, acc[r]);
                        }
                    }
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < MaxM; ++r) {
            if (r < m) {
                const float sum = h200_warp_reduce_sum(acc[r]) * sc0;
                if (lane == 0) {
                    float* dst = output + static_cast<size_t>(r) * n + col;
                    if (split_k == 1) {
                        *dst = sum;
                    } else {
                        atomicAdd(dst, sum);
                    }
                }
            }
        }
    }
}

template <int MaxM, int ScaleMode>
__global__ void __launch_bounds__(128, 6) fp8_gemv_multi_kernel(
    const uint8_t* weights, const float* scales, const uint16_t* input,
    const __half2* in_h2_global, const float* in_scales_global,
    float* output, int m, int n, int k, int col_tiles, int split_k, int use_red_add,
    int in_mode
) {
    extern __shared__ uint8_t gm_raw_smem[];
    uint16_t* s_in_bf16 = reinterpret_cast<uint16_t*>(gm_raw_smem);
    __half2* s_in_h2 = reinterpret_cast<__half2*>(gm_raw_smem);
    __shared__ float s_row_scale[MaxM];
    __shared__ float s_warp_max[MaxM][4];
    __shared__ int s_all_ok;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int vectors = k >> 4;
    const int k_blk128 = (k + 127) >> 7;
    const int k_blk32 = (k + 31) >> 5;
    const int u4_count = k >> 3;
    const int row_h2_stride = k >> 1;

    int any_all_hfma2 = 0;
    if (in_mode == 1) {
        for (int r = 0; r < m; ++r) {
            const uint16_t* in_row = input + static_cast<size_t>(r) * k;
            uint16_t* s_row_bf = s_in_bf16 + static_cast<size_t>(r) * k;
            float lmax = 0.0f;
            for (int idx = tid; idx < u4_count; idx += 128) {
                const uint4 v = h200_load_u4(in_row + static_cast<size_t>(idx) * 8u);
                h200_store_u4(s_row_bf + static_cast<size_t>(idx) * 8u, v);
                const uint32_t ws[4] = {v.x, v.y, v.z, v.w};
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const float2 f = h200_bf16x2_to_f32x2(
                        *reinterpret_cast<const __nv_bfloat162*>(&ws[p]));
                    lmax = fmaxf(lmax, fmaxf(fabsf(f.x), fabsf(f.y)));
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, off));
            }
            if (lane == 0) {
                s_warp_max[r][warp] = lmax;
            }
        }
        __syncthreads();
        if (tid == 0) {
            int all_ok = 1;
            for (int r = 0; r < m; ++r) {
                const float amax = fmaxf(
                    fmaxf(s_warp_max[r][0], s_warp_max[r][1]),
                    fmaxf(s_warp_max[r][2], s_warp_max[r][3]));
                float sc = 1.0f;
                const int ok = fp8_prescale_row(amax, sc);
                s_row_scale[r] = sc;
                if (!ok) {
                    all_ok = 0;
                }
            }
            s_all_ok = all_ok;
        }
        __syncthreads();
        any_all_hfma2 = s_all_ok;
        if (any_all_hfma2) {
            for (int r = 0; r < m; ++r) {
                const float inv_s = 1.0f / s_row_scale[r];
                uint16_t* s_row_bf = s_in_bf16 + static_cast<size_t>(r) * k;
                __half2* s_row_h2 = s_in_h2 + static_cast<size_t>(r) * row_h2_stride;
                for (int idx = tid; idx < u4_count; idx += 128) {
                    const uint4 v = h200_load_u4(s_row_bf + static_cast<size_t>(idx) * 8u);
                    const uint32_t ws[4] = {v.x, v.y, v.z, v.w};
                    uint32_t h_out[4];
                    #pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const float2 f = h200_bf16x2_to_f32x2(
                            *reinterpret_cast<const __nv_bfloat162*>(&ws[p]));
                        const __half2 h2 = __floats2half2_rn(f.x * inv_s, f.y * inv_s);
                        h_out[p] = *reinterpret_cast<const uint32_t*>(&h2);
                    }
                    h200_store_u4(s_row_h2 + static_cast<size_t>(idx) * 4u,
                        make_uint4(h_out[0], h_out[1], h_out[2], h_out[3]));
                }
            }
            __syncthreads();
        }
    } else if (in_mode == 2) {
        int my_ok = 1;
        if (tid < m) {
            const float sc = __ldg(&in_scales_global[tid]);
            s_row_scale[tid] = sc;
            my_ok = (sc > 0.0f) ? 1 : 0;
        }
        any_all_hfma2 = __syncthreads_and(my_ok);
    }

    const __half2* h2_src = (in_mode == 1) ? s_in_h2 : in_h2_global;
    const int vec_per_split = (vectors + split_k - 1) / split_k;
    const int total_tasks = col_tiles * split_k;

    for (int task = static_cast<int>(blockIdx.x); task < total_tasks;
         task += static_cast<int>(gridDim.x)) {
        const int split_id = task / col_tiles;
        const int tile_x = task - split_id * col_tiles;
        const int col0 = tile_x * kGemvOutPerCta + warp * 2;
        if (col0 >= n) {
            continue;
        }
        const bool has_c1 = (col0 + 1) < n;
        const float sc0 = ScaleMode == 0 ? __ldg(&scales[col0]) : 1.0f;
        const float sc1 = (ScaleMode == 0 && has_c1) ? __ldg(&scales[col0 + 1]) : (ScaleMode == 0 ? 0.0f : 1.0f);
        const int vec_begin = split_id * vec_per_split;
        const int vec_end = min(vectors, vec_begin + vec_per_split);
        const uint8_t* w0_row = weights + static_cast<size_t>(col0) * k;
        const uint8_t* w1_row = has_c1 ? (w0_row + k) : w0_row;
        const float* s0_row = ScaleMode == 1
            ? (scales + static_cast<size_t>(col0 >> 7) * k_blk128)
            : (ScaleMode == 2 ? (scales + static_cast<size_t>(col0) * k_blk32) : nullptr);
        const float* s1_row = ScaleMode == 1
            ? (scales + static_cast<size_t>((col0 + 1) >> 7) * k_blk128)
            : (ScaleMode == 2 && has_c1 ? (scales + static_cast<size_t>(col0 + 1) * k_blk32) : nullptr);

        float acc0[MaxM];
        float acc1[MaxM];
        #pragma unroll
        for (int r = 0; r < MaxM; ++r) {
            acc0[r] = 0.0f;
            acc1[r] = 0.0f;
        }

        if (any_all_hfma2) {
            int vec = vec_begin + lane;
            if constexpr (MaxM <= 4) {
                for (; vec + 32 < vec_end; vec += 64) {
                    const int vec_b = vec + 32;
                    const uint4 w0_a = h200_ld_l2_256b_evict_first_u4(
                        w0_row + static_cast<size_t>(vec) * 16u);
                    const uint4 w1_a = has_c1
                        ? h200_ld_l2_256b_evict_first_u4(w1_row + static_cast<size_t>(vec) * 16u)
                        : make_uint4(0u, 0u, 0u, 0u);
                    const uint4 w0_b = h200_ld_l2_256b_evict_first_u4(
                        w0_row + static_cast<size_t>(vec_b) * 16u);
                    const uint4 w1_b = has_c1
                        ? h200_ld_l2_256b_evict_first_u4(w1_row + static_cast<size_t>(vec_b) * 16u)
                        : make_uint4(0u, 0u, 0u, 0u);
                    const float vs0_a = ScaleMode == 0 ? 1.0f
                        : (ScaleMode == 1 ? __ldg(&s0_row[vec >> 3]) : __ldg(&s0_row[vec >> 1]));
                    const float vs1_a = (ScaleMode == 0 || !has_c1) ? 1.0f
                        : (ScaleMode == 1 ? __ldg(&s1_row[vec >> 3]) : __ldg(&s1_row[vec >> 1]));
                    fp8_gemv_multi_accum_vec<MaxM, ScaleMode>(
                        w0_a, w1_a, h2_src, row_h2_stride, vec, m, has_c1,
                        vs0_a, vs1_a, acc0, acc1);
                    const float vs0_b = ScaleMode == 0 ? 1.0f
                        : (ScaleMode == 1 ? __ldg(&s0_row[vec_b >> 3]) : __ldg(&s0_row[vec_b >> 1]));
                    const float vs1_b = (ScaleMode == 0 || !has_c1) ? 1.0f
                        : (ScaleMode == 1 ? __ldg(&s1_row[vec_b >> 3]) : __ldg(&s1_row[vec_b >> 1]));
                    fp8_gemv_multi_accum_vec<MaxM, ScaleMode>(
                        w0_b, w1_b, h2_src, row_h2_stride, vec_b, m, has_c1,
                        vs0_b, vs1_b, acc0, acc1);
                }
            }
            for (; vec < vec_end; vec += 32) {
                const uint4 w0_vec = h200_ld_l2_256b_evict_first_u4(
                    w0_row + static_cast<size_t>(vec) * 16u);
                const uint4 w1_vec = has_c1
                    ? h200_ld_l2_256b_evict_first_u4(w1_row + static_cast<size_t>(vec) * 16u)
                    : make_uint4(0u, 0u, 0u, 0u);
                const float vs0 = ScaleMode == 0 ? 1.0f
                    : (ScaleMode == 1 ? __ldg(&s0_row[vec >> 3]) : __ldg(&s0_row[vec >> 1]));
                const float vs1 = (ScaleMode == 0 || !has_c1) ? 1.0f
                    : (ScaleMode == 1 ? __ldg(&s1_row[vec >> 3]) : __ldg(&s1_row[vec >> 1]));
                __half2 w0_h2[8];
                __half2 w1_h2[8];
                fp8_gemv_unpack_h2_vec<MaxM, ScaleMode>(w0_vec, w0_h2);
                if (has_c1) {
                    fp8_gemv_unpack_h2_vec<MaxM, ScaleMode>(w1_vec, w1_h2);
                }
                const size_t x_col = static_cast<size_t>(vec) * 8u;
                #pragma unroll
                for (int r = 0; r < MaxM; ++r) {
                    if (r < m) {
                        const __half2* xp = h2_src + static_cast<size_t>(r) * row_h2_stride + x_col;
                        const uint4 xa = h200_load_u4(xp);
                        const uint4 xb = h200_load_u4(xp + 4u);
                        const uint32_t xw[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
                        const float d0 = fp8_gemv_dot16_h2_unpacked(w0_h2, xw);
                        if constexpr (ScaleMode == 0) {
                            acc0[r] += d0;
                        } else {
                            acc0[r] = fmaf(d0, vs0, acc0[r]);
                        }
                        if (has_c1) {
                            const float d1 = fp8_gemv_dot16_h2_unpacked(w1_h2, xw);
                            if constexpr (ScaleMode == 0) {
                                acc1[r] += d1;
                            } else {
                                acc1[r] = fmaf(d1, vs1, acc1[r]);
                            }
                        }
                    }
                }
            }
            #pragma unroll
            for (int r = 0; r < MaxM; ++r) {
                if (r < m) {
                    acc0[r] *= s_row_scale[r];
                    acc1[r] *= s_row_scale[r];
                }
            }
        } else {
            const uint16_t* in_src = (in_mode == 1) ? s_in_bf16 : input;
            for (int vec = vec_begin + lane; vec < vec_end; vec += 32) {
                const uint4 w0_vec = h200_ld_l2_256b_evict_first_u4(
                    w0_row + static_cast<size_t>(vec) * 16u);
                const uint4 w1_vec = has_c1
                    ? h200_ld_l2_256b_evict_first_u4(w1_row + static_cast<size_t>(vec) * 16u)
                    : make_uint4(0u, 0u, 0u, 0u);
                const int base = vec * 16;
                const float vs0 = ScaleMode == 0 ? 1.0f
                    : (ScaleMode == 1 ? __ldg(&s0_row[vec >> 3]) : __ldg(&s0_row[vec >> 1]));
                const float vs1 = (ScaleMode == 0 || !has_c1) ? 1.0f
                    : (ScaleMode == 1 ? __ldg(&s1_row[vec >> 3]) : __ldg(&s1_row[vec >> 1]));
                #pragma unroll
                for (int r = 0; r < MaxM; ++r) {
                    if (r < m) {
                        const uint16_t* rp = in_src + static_cast<size_t>(r) * k + base;
                        const float2 ds = fp8_gemv_dot16_bf16_pair(w0_vec, w1_vec, rp, has_c1);
                        if constexpr (ScaleMode == 0) {
                            acc0[r] += ds.x;
                            if (has_c1) {
                                acc1[r] += ds.y;
                            }
                        } else {
                            acc0[r] = fmaf(ds.x, vs0, acc0[r]);
                            if (has_c1) {
                                acc1[r] = fmaf(ds.y, vs1, acc1[r]);
                            }
                        }
                    }
                }
            }
        }

        #pragma unroll
        for (int r = 0; r < MaxM; ++r) {
            if (r < m) {
                const float sum0 = h200_warp_reduce_sum(acc0[r]) * sc0;
                const float sum1 = has_c1 ? (h200_warp_reduce_sum(acc1[r]) * sc1) : 0.0f;
                if (lane == 0) {
                    float* dst = output + static_cast<size_t>(r) * n + col0;
                    if (split_k == 1) {
                        dst[0] = sum0;
                        if (has_c1) {
                            dst[1] = sum1;
                        }
                    } else if (use_red_add && has_c1) {
                        h200_red_add_v2_f32(dst, sum0, sum1);
                    } else {
                        atomicAdd(dst, sum0);
                        if (has_c1) {
                            atomicAdd(dst + 1, sum1);
                        }
                    }
                }
            }
        }
    }
}

__global__ void __launch_bounds__(128) fp8_gemv_unaligned_kernel(
    const uint8_t* weights, const float* scales, const uint16_t* input,
    float* output, int n, int k
) {
    const int col = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const float scale = scales[col];
    const size_t w_off = static_cast<size_t>(col) * k;
    const size_t in_off = static_cast<size_t>(row) * k;
    float sum = 0.0f;
    for (int idx = tid * 2; idx + 1 < k; idx += 256) {
        const uint16_t packed = static_cast<uint16_t>(weights[w_off + idx]) |
            (static_cast<uint16_t>(weights[w_off + idx + 1]) << 8);
        const float2 wf = h200_fp8x2_to_f32x2(packed);
        sum = fmaf(load_bf16(input[in_off + idx]), wf.x, sum);
        sum = fmaf(load_bf16(input[in_off + idx + 1]), wf.y, sum);
    }
    if (tid == 0 && (k & 1) != 0) {
        const int tail = k - 1;
        const float2 wf = h200_fp8x2_to_f32x2(static_cast<uint16_t>(weights[w_off + tail]));
        sum = fmaf(load_bf16(input[in_off + tail]), wf.x, sum);
    }
    sum = h200_warp_reduce_sum(sum);
    __shared__ float warp_sums[4];
    if ((tid & 31) == 0) {
        warp_sums[tid >> 5] = sum;
    }
    __syncthreads();
    if (tid == 0) {
        output[static_cast<size_t>(row) * n + col] =
            (warp_sums[0] + warp_sums[1] + warp_sums[2] + warp_sums[3]) * scale;
    }
}

template <int MaxM>
__global__ void __launch_bounds__(128) bf16_gemv_multi_kernel(
    const uint16_t* weights, const uint16_t* input, float* logits,
    int m, int vocab, int hidden, int col_tiles, int split_k, int use_red_add
) {
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int vectors = hidden >> 3;
    const int vec_per_split = (vectors + split_k - 1) / split_k;
    const int total_tasks = col_tiles * split_k;

    for (int task = static_cast<int>(blockIdx.x); task < total_tasks;
         task += static_cast<int>(gridDim.x)) {
        const int split_id = task / col_tiles;
        const int tile_x = task - split_id * col_tiles;
        const int col0 = tile_x * kGemvOutPerCta + warp * 2;
        if (col0 >= vocab) {
            continue;
        }
        const bool has_c1 = (col0 + 1) < vocab;
        const int vec_begin = split_id * vec_per_split;
        const int vec_end = min(vectors, vec_begin + vec_per_split);
        const uint16_t* w0_row = weights + static_cast<size_t>(col0) * hidden;
        const uint16_t* w1_row = has_c1 ? (w0_row + hidden) : w0_row;

        float acc0[MaxM];
        float acc1[MaxM];
        #pragma unroll
        for (int r = 0; r < MaxM; ++r) {
            acc0[r] = 0.0f;
            acc1[r] = 0.0f;
        }

        for (int vec = vec_begin + lane; vec < vec_end; vec += 32) {
            const uint4 w0_vec = h200_ld_l2_256b_evict_first_u4(w0_row + static_cast<size_t>(vec) * 8u);
            const uint4 w1_vec = has_c1
                ? h200_ld_l2_256b_evict_first_u4(w1_row + static_cast<size_t>(vec) * 8u)
                : make_uint4(0u, 0u, 0u, 0u);
            const uint32_t w0_words[4] = {w0_vec.x, w0_vec.y, w0_vec.z, w0_vec.w};
            const uint32_t w1_words[4] = {w1_vec.x, w1_vec.y, w1_vec.z, w1_vec.w};
            float2 wf0[4];
            float2 wf1[4];
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                wf0[p] = h200_bf16x2_to_f32x2(
                    *reinterpret_cast<const __nv_bfloat162*>(&w0_words[p]));
                if (has_c1) {
                    wf1[p] = h200_bf16x2_to_f32x2(
                        *reinterpret_cast<const __nv_bfloat162*>(&w1_words[p]));
                }
            }
            const int base = vec * 8;
            #pragma unroll
            for (int r = 0; r < MaxM; ++r) {
                if (r < m) {
                    const uint4 in_vec = h200_load_u4(input + static_cast<size_t>(r) * hidden + base);
                    const uint32_t in_words[4] = {in_vec.x, in_vec.y, in_vec.z, in_vec.w};
                    #pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const float2 xf = h200_bf16x2_to_f32x2(
                            *reinterpret_cast<const __nv_bfloat162*>(&in_words[p]));
                        acc0[r] = fmaf(xf.x, wf0[p].x, acc0[r]);
                        acc0[r] = fmaf(xf.y, wf0[p].y, acc0[r]);
                        if (has_c1) {
                            acc1[r] = fmaf(xf.x, wf1[p].x, acc1[r]);
                            acc1[r] = fmaf(xf.y, wf1[p].y, acc1[r]);
                        }
                    }
                }
            }
        }

        #pragma unroll
        for (int r = 0; r < MaxM; ++r) {
            if (r < m) {
                const float sum0 = h200_warp_reduce_sum(acc0[r]);
                const float sum1 = has_c1 ? h200_warp_reduce_sum(acc1[r]) : 0.0f;
                if (lane == 0) {
                    float* dst = logits + static_cast<size_t>(r) * vocab + col0;
                    if (split_k == 1) {
                        dst[0] = sum0;
                        if (has_c1) {
                            dst[1] = sum1;
                        }
                    } else if (use_red_add && has_c1) {
                        h200_red_add_v2_f32(dst, sum0, sum1);
                    } else {
                        atomicAdd(dst, sum0);
                        if (has_c1) {
                            atomicAdd(dst + 1, sum1);
                        }
                    }
                }
            }
        }
    }
}

__global__ void __launch_bounds__(128) fp8_quantize_activations_kernel(
    const uint16_t* input, uint8_t* output, float* scales, int k
) {
    __shared__ float warp_maxima[4];
    __shared__ float row_scale;
    const size_t row_off = static_cast<size_t>(blockIdx.x) * k;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int vectors = k >> 3;
    float maximum = 0.0f;
    for (int vec = tid; vec < vectors; vec += 128) {
        const uint4 raw = h200_load_u4(input + row_off + static_cast<size_t>(vec) * 8u);
        const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 f = h200_bf16x2_to_f32x2(
                *reinterpret_cast<const __nv_bfloat162*>(&words[p]));
            maximum = fmaxf(maximum, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
    }
    for (int idx = vectors * 8 + tid; idx < k; idx += 128) {
        maximum = fmaxf(maximum, fabsf(load_bf16(input[row_off + idx])));
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, offset));
    }
    if (lane == 0) {
        warp_maxima[warp] = maximum;
    }
    __syncthreads();
    if (tid == 0) {
        const float value = fmaxf(
            fmaxf(warp_maxima[0], warp_maxima[1]),
            fmaxf(warp_maxima[2], warp_maxima[3]));
        const float scale = round_pow2_scale(value);
        row_scale = scale;
        scales[blockIdx.x] = scale;
    }
    __syncthreads();
    const float scale = row_scale;
    const bool finite_pos = isfinite(scale) && scale > 0.0f;
    const bool fast_inv = finite_pos && scale >= 1e-30f;
    const float inv = fast_inv ? (1.0f / scale) : 0.0f;
    for (int vec = tid; vec < vectors; vec += 128) {
        const size_t col = static_cast<size_t>(vec) * 8u;
        const uint4 raw = h200_load_u4(input + row_off + col);
        const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
        uint16_t pairs[4];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 f = h200_bf16x2_to_f32x2(
                *reinterpret_cast<const __nv_bfloat162*>(&words[p]));
            if (fast_inv) {
                pairs[p] = h200_f32x2_to_fp8x2(f.x, f.y, inv);
            } else if (finite_pos) {
                pairs[p] = h200_f32x2_to_fp8x2(f.x / scale, f.y / scale, 1.0f);
            } else {
                pairs[p] = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(
                    make_float2(nanf(""), nanf("")), __NV_SATFINITE, __NV_E4M3));
            }
        }
        *reinterpret_cast<uint2*>(output + row_off + col) = make_uint2(
            static_cast<uint32_t>(pairs[0]) | (static_cast<uint32_t>(pairs[1]) << 16),
            static_cast<uint32_t>(pairs[2]) | (static_cast<uint32_t>(pairs[3]) << 16));
    }
    for (int idx = vectors * 8 + tid; idx < k; idx += 128) {
        const float x = load_bf16(input[row_off + idx]);
        const float scaled = fast_inv ? (x * inv) : (finite_pos ? (x / scale) : nanf(""));
        output[row_off + idx] = static_cast<uint8_t>(
            __nv_cvt_float_to_fp8(scaled, __NV_SATFINITE, __NV_E4M3));
    }
}

template<int Warps>
__global__ void __launch_bounds__(Warps * 32) fp8_quantize_act_groups_kernel(
    const uint16_t* input, uint8_t* output, float* scales, int m, int k, int num_groups,
    const uint16_t* other
) {
    if (blockIdx.z) {
        input = other;
        output += static_cast<size_t>(m) * k;
        scales += static_cast<size_t>(m) * num_groups;
    }
    const int grp = static_cast<int>(blockIdx.x) * Warps + (threadIdx.x >> 5);
    if (grp >= num_groups) return;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int col_base = grp * 128;
    const int lane_col = col_base + lane * 4;
    for (int row = static_cast<int>(blockIdx.y); row < m; row += static_cast<int>(gridDim.y)) {
        const size_t row_off = static_cast<size_t>(row) * k;
        float vals[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float amax = 0.0f;
        const bool full_vec = (lane_col + 4 <= k);
        if (full_vec) {
            const uint2 raw = *reinterpret_cast<const uint2*>(input + row_off + lane_col);
            const float2 f0 = h200_bf16x2_to_f32x2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
            const float2 f1 = h200_bf16x2_to_f32x2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
            vals[0] = f0.x;
            vals[1] = f0.y;
            vals[2] = f1.x;
            vals[3] = f1.y;
            amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
        } else {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int col = lane_col + i;
                const float v = col < k ? load_bf16(input[row_off + col]) : 0.0f;
                vals[i] = v;
                amax = fmaxf(amax, fabsf(v));
            }
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, offset));
        }
        const float scale = round_pow2_scale(amax);
        if (lane == 0) {
            scales[static_cast<size_t>(row) * num_groups + grp] = scale;
        }
        const bool finite_pos = isfinite(scale) && scale > 0.0f;
        const bool fast_inv = finite_pos && scale >= 1e-30f;
        const float inv = fast_inv ? (1.0f / scale) : 0.0f;
        uint16_t packed_pairs[2];
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            if (fast_inv) {
                packed_pairs[p] = h200_f32x2_to_fp8x2(vals[p * 2], vals[p * 2 + 1], inv);
            } else if (finite_pos) {
                packed_pairs[p] = h200_f32x2_to_fp8x2(
                    vals[p * 2] / scale, vals[p * 2 + 1] / scale, 1.0f);
            } else {
                packed_pairs[p] = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(
                    make_float2(nanf(""), nanf("")), __NV_SATFINITE, __NV_E4M3));
            }
        }
        if (full_vec) {
            *reinterpret_cast<uint32_t*>(output + row_off + lane_col) =
                static_cast<uint32_t>(packed_pairs[0]) |
                (static_cast<uint32_t>(packed_pairs[1]) << 16);
        } else {
            const uint32_t packed = static_cast<uint32_t>(packed_pairs[0]) |
                (static_cast<uint32_t>(packed_pairs[1]) << 16);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int col = lane_col + i;
                if (col < k) {
                    output[row_off + col] = static_cast<uint8_t>((packed >> (i * 8)) & 0xffu);
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256, 1) fp8_wgmma_kernel(
    __grid_constant__ const CUtensorMap act_map,
    __grid_constant__ const CUtensorMap w_map,
    float* output,
    int m,
    int n,
    int k,
    const float* activation_scales,
    const float* weight_scales,
    int scale_mode,
    int num_k_tiles,
    int output_aligned16
) {
    extern __shared__ uint8_t raw_smem[];
    const uint32_t raw_addr = static_cast<uint32_t>(__cvta_generic_to_shared(raw_smem));
    const uint32_t pad = ((raw_addr + 1023u) & ~1023u) - raw_addr;
    uint8_t* aligned_smem = raw_smem + pad;

    uint8_t* a_smem = aligned_smem;
    uint8_t* b_smem = a_smem + kDenseStages * kDenseTileBytes;
    uint64_t* full_bars = reinterpret_cast<uint64_t*>(b_smem + kDenseStages * kDenseTileBytes);
    uint64_t* empty_bars = full_bars + kDenseStages;

    h200_tensor::pipeline_init_barriers(full_bars, empty_bars, kDenseStages, 1u, 128u);

    const int n0 = static_cast<int>(blockIdx.x) * 64;
    const int m0 = static_cast<int>(blockIdx.y) * 64;
    const int k_blk32 = (k + 31) / 32;
    const int wg = static_cast<int>(threadIdx.x >> 7);
    const int local_tid = static_cast<int>(threadIdx.x & 127u);

    if (wg == 0) {
        if (local_tid == 0) {
            for (int iter = 0; iter < num_k_tiles; ++iter) {
                const int stage = iter & (kDenseStages - 1);
                const uint32_t base = static_cast<uint32_t>(iter * 128);
                h200_tensor::pipeline_producer_acquire(empty_bars, stage, iter, kDenseStages);
                h200_mbarrier_expect_tx(&full_bars[stage], kDenseTxBytes);
                h200_tma_tensor_2d(
                    a_smem + stage * kDenseTileBytes, &act_map,
                    base, static_cast<uint32_t>(m0), &full_bars[stage]);
                h200_tma_tensor_2d(
                    b_smem + stage * kDenseTileBytes, &w_map,
                    base, static_cast<uint32_t>(n0), &full_bars[stage]);
            }
        }
    } else {
        const int warp = local_tid >> 5;
        const int lane = local_tid & 31;
        const int group = lane >> 2;
        const int quad = lane & 3;
        const int r0 = warp * 16 + group;
        const int r1 = r0 + 8;

        float acc[32];
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            acc[i] = 0.0f;
        }

        for (int iter = 0; iter < num_k_tiles; ++iter) {
            const int stage = iter & (kDenseStages - 1);
            const int valid_steps = min(4, (k - iter * 128 + 31) / 32);
            h200_tensor::pipeline_consumer_wait(full_bars, stage, iter, kDenseStages);
            const uint8_t* a_tile = a_smem + stage * kDenseTileBytes;
            const uint8_t* b_tile = b_smem + stage * kDenseTileBytes;
            if (scale_mode == 2) {
                const float as0 = (m0 + r0 < m)
                    ? activation_scales[static_cast<size_t>(m0 + r0) * num_k_tiles + iter] : 0.0f;
                const float as1 = (m0 + r1 < m)
                    ? activation_scales[static_cast<size_t>(m0 + r1) * num_k_tiles + iter] : 0.0f;
                for (int step = 0; step < valid_steps; ++step) {
                    float acc_k[32];
                    h200_tensor::fence();
                    h200_tensor::mma_fp8_m64n64k32_ss<0>(
                        acc_k,
                        h200_tensor::descriptor_sw128(a_tile + static_cast<uint32_t>(step * 32), 16u, 1024u),
                        h200_tensor::descriptor_sw128(b_tile + static_cast<uint32_t>(step * 32), 16u, 1024u));
                    h200_tensor::commit();
                    h200_tensor::wait<0>();
                    const int kb = iter * 4 + step;
                    #pragma unroll
                    for (int block = 0; block < 8; ++block) {
                        const int c = block * 8 + quad * 2;
                        const float cs0 = (n0 + c < n)
                            ? weight_scales[static_cast<size_t>(n0 + c) * k_blk32 + kb] : 0.0f;
                        const float cs1 = (n0 + c + 1 < n)
                            ? weight_scales[static_cast<size_t>(n0 + c + 1) * k_blk32 + kb] : 0.0f;
                        acc[block * 4] = fmaf(acc_k[block * 4], as0 * cs0, acc[block * 4]);
                        acc[block * 4 + 1] = fmaf(acc_k[block * 4 + 1], as0 * cs1, acc[block * 4 + 1]);
                        acc[block * 4 + 2] = fmaf(acc_k[block * 4 + 2], as1 * cs0, acc[block * 4 + 2]);
                        acc[block * 4 + 3] = fmaf(acc_k[block * 4 + 3], as1 * cs1, acc[block * 4 + 3]);
                    }
                }
                h200_tensor::pipeline_consumer_release(empty_bars, stage);
            } else {
                float acc_k[32];
                if (valid_steps >= 4) {
                    h200_tensor::fence();
                    h200_tensor::mma_fp8_m64n64k32_ss<0>(
                        acc_k,
                        h200_tensor::descriptor_sw128(a_tile, 16u, 1024u),
                        h200_tensor::descriptor_sw128(b_tile, 16u, 1024u));
                    h200_tensor::mma_fp8_m64n64k32_ss<1>(
                        acc_k,
                        h200_tensor::descriptor_sw128(a_tile + 32u, 16u, 1024u),
                        h200_tensor::descriptor_sw128(b_tile + 32u, 16u, 1024u));
                    h200_tensor::mma_fp8_m64n64k32_ss<1>(
                        acc_k,
                        h200_tensor::descriptor_sw128(a_tile + 64u, 16u, 1024u),
                        h200_tensor::descriptor_sw128(b_tile + 64u, 16u, 1024u));
                    h200_tensor::mma_fp8_m64n64k32_ss<1>(
                        acc_k,
                        h200_tensor::descriptor_sw128(a_tile + 96u, 16u, 1024u),
                        h200_tensor::descriptor_sw128(b_tile + 96u, 16u, 1024u));
                    h200_tensor::commit();
                } else if (valid_steps == 3) {
                    h200_tensor::fence();
                    h200_tensor::mma_fp8_m64n64k32_ss<0>(
                        acc_k,
                        h200_tensor::descriptor_sw128(a_tile, 16u, 1024u),
                        h200_tensor::descriptor_sw128(b_tile, 16u, 1024u));
                    h200_tensor::mma_fp8_m64n64k32_ss<1>(
                        acc_k,
                        h200_tensor::descriptor_sw128(a_tile + 32u, 16u, 1024u),
                        h200_tensor::descriptor_sw128(b_tile + 32u, 16u, 1024u));
                    h200_tensor::mma_fp8_m64n64k32_ss<1>(
                        acc_k,
                        h200_tensor::descriptor_sw128(a_tile + 64u, 16u, 1024u),
                        h200_tensor::descriptor_sw128(b_tile + 64u, 16u, 1024u));
                    h200_tensor::commit();
                } else if (valid_steps == 2) {
                    h200_tensor::fence();
                    h200_tensor::mma_fp8_m64n64k32_ss<0>(
                        acc_k,
                        h200_tensor::descriptor_sw128(a_tile, 16u, 1024u),
                        h200_tensor::descriptor_sw128(b_tile, 16u, 1024u));
                    h200_tensor::mma_fp8_m64n64k32_ss<1>(
                        acc_k,
                        h200_tensor::descriptor_sw128(a_tile + 32u, 16u, 1024u),
                        h200_tensor::descriptor_sw128(b_tile + 32u, 16u, 1024u));
                    h200_tensor::commit();
                } else {
                    h200_tensor::fence();
                    h200_tensor::mma_fp8_m64n64k32_ss<0>(
                        acc_k,
                        h200_tensor::descriptor_sw128(a_tile, 16u, 1024u),
                        h200_tensor::descriptor_sw128(b_tile, 16u, 1024u));
                    h200_tensor::commit();
                }
                h200_tensor::wait<0>();
                h200_tensor::pipeline_consumer_release(empty_bars, stage);
                if (scale_mode == 1) {
                    const float ws = weight_scales[
                        static_cast<size_t>(n0 >> 7) * num_k_tiles + iter];
                    const float as0 = (m0 + r0 < m)
                        ? (activation_scales[static_cast<size_t>(m0 + r0) * num_k_tiles + iter] * ws) : 0.0f;
                    const float as1 = (m0 + r1 < m)
                        ? (activation_scales[static_cast<size_t>(m0 + r1) * num_k_tiles + iter] * ws) : 0.0f;
                    #pragma unroll
                    for (int block = 0; block < 8; ++block) {
                        acc[block * 4] = fmaf(acc_k[block * 4], as0, acc[block * 4]);
                        acc[block * 4 + 1] = fmaf(acc_k[block * 4 + 1], as0, acc[block * 4 + 1]);
                        acc[block * 4 + 2] = fmaf(acc_k[block * 4 + 2], as1, acc[block * 4 + 2]);
                        acc[block * 4 + 3] = fmaf(acc_k[block * 4 + 3], as1, acc[block * 4 + 3]);
                    }
                } else {
                    #pragma unroll
                    for (int i = 0; i < 32; ++i) {
                        acc[i] += acc_k[i];
                    }
                }
            }
        }

        h200_tensor::wg_bar_sync<2>();
        const float rs0 = (scale_mode == 0 && m0 + r0 < m) ? activation_scales[m0 + r0] : 1.0f;
        const float rs1 = (scale_mode == 0 && m0 + r1 < m) ? activation_scales[m0 + r1] : 1.0f;
        float* out_smem = reinterpret_cast<float*>(a_smem);
        #pragma unroll
        for (int block = 0; block < 8; ++block) {
            const int c = block * 8 + quad * 2;
            const float cs0 = (scale_mode == 0 && n0 + c < n) ? weight_scales[n0 + c] : (scale_mode == 0 ? 0.0f : 1.0f);
            const float cs1 = (scale_mode == 0 && n0 + c + 1 < n) ? weight_scales[n0 + c + 1] : (scale_mode == 0 ? 0.0f : 1.0f);
            out_smem[r0 * kDenseOutStride + c] = acc[block * 4] * rs0 * cs0;
            out_smem[r0 * kDenseOutStride + c + 1] = acc[block * 4 + 1] * rs0 * cs1;
            out_smem[r1 * kDenseOutStride + c] = acc[block * 4 + 2] * rs1 * cs0;
            out_smem[r1 * kDenseOutStride + c + 1] = acc[block * 4 + 3] * rs1 * cs1;
        }
        h200_tensor::wg_bar_sync<2>();

        const bool vec_store = output_aligned16 && ((n & 3) == 0);
        for (int idx = local_tid; idx < 64 * 16; idx += 128) {
            const int m_local = idx >> 4;
            const int c4 = idx & 15;
            const int m_out = m0 + m_local;
            const int n_out = n0 + c4 * 4;
            if (m_out < m) {
                const float4 vals = h200_load_f4(out_smem + m_local * kDenseOutStride + c4 * 4);
                float* dst = output + static_cast<size_t>(m_out) * n + n_out;
                if (vec_store && n_out + 4 <= n) {
                    h200_store_f4(dst, vals);
                } else {
                    if (n_out < n) dst[0] = vals.x;
                    if (n_out + 1 < n) dst[1] = vals.y;
                    if (n_out + 2 < n) dst[2] = vals.z;
                    if (n_out + 3 < n) dst[3] = vals.w;
                }
            }
        }
    }
    __syncthreads();
    h200_tensor::pipeline_inval_barriers(full_bars, empty_bars, kDenseStages);
    __syncthreads();
}

__host__ __device__ constexpr int dense_box_rows(int m, int height) {
    return m < height ? m : height;
}

__device__ constexpr int dense_tile_start(int m, int first, int height) {
    return first && first + height > m ? m - height : first;
}

template<int Stages, int Stride, int Height, int Threads>
__device__ __forceinline__ int dense_load_bytes(uint8_t *smem, int m) {
    constexpr int bytes = Height * 128;
    const int loaded = dense_box_rows(m, Height) * 128;
    if (loaded < bytes) {
        for (int off = loaded + static_cast<int>(threadIdx.x) * 16; off < bytes; off += Threads * 16) {
            #pragma unroll
            for (int stage = 0; stage < Stages; ++stage) {
                h200_store_u4(smem + stage * Stride + off, make_uint4(0u, 0u, 0u, 0u));
            }
        }
        h200_tensor::proxy_fence();
    }
    return loaded;
}

constexpr int kNarrowBf16Stages = 8;
constexpr int kNarrowBf16TileBytes = (64 + 16) * 128;

constexpr bool use_narrow_bf16(int m, int n, int k) {
    return m >= 9 && m <= 15 && k == 5632 && (n == 60 || n == 128 || n == 512);
}

__global__ void __launch_bounds__(160) narrow_tma(
    __grid_constant__ const CUtensorMap w_map, __grid_constant__ const CUtensorMap x_map,
    float* output, int m, int n
) {
    constexpr int tx = kNarrowBf16TileBytes;
    extern __shared__ uint8_t raw_smem[];
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(raw_smem));
    uint8_t* smem = raw_smem + ((-addr) & 1023u);
    auto* full = reinterpret_cast<uint64_t*>(smem + tx * kNarrowBf16Stages);
    auto* empty = full + kNarrowBf16Stages;
    h200_tensor::pipeline_init_barriers(full, empty, kNarrowBf16Stages, 1u, 4u);
    const int n0 = static_cast<int>(blockIdx.x) * 64;
    const int tid = static_cast<int>(threadIdx.x);
    if (tid == 128) {
        for (int i = 0; i < 5632 / 64; ++i) {
            const int stage = i & (kNarrowBf16Stages - 1);
            h200_tensor::pipeline_producer_acquire(empty, stage, i, kNarrowBf16Stages);
            h200_mbarrier_expect_tx(full + stage, tx);
            uint8_t* tile = smem + stage * tx;
            h200_tma_tensor_2d(tile, &w_map, i * 64, n0, full + stage);
            h200_tma_tensor_2d(tile + kDenseTileBytes, &x_map, i * 64, 0, full + stage);
        }
    } else if (tid < 128) {
        float a[8] = {};
        for (int i = 0; i < 5632 / 64; ++i) {
            const int stage = i & (kNarrowBf16Stages - 1);
            h200_tensor::pipeline_consumer_wait(full, stage, i, kNarrowBf16Stages);
            const uint8_t* tile = smem + stage * tx;
            h200_tensor::fence();
            #pragma unroll
            for (int step = 0; step < 4; ++step) {
                const uint64_t w = h200_tensor::descriptor_sw128(tile + step * 32, 16u, 1024u);
                const uint64_t x = h200_tensor::descriptor_sw128(tile + kDenseTileBytes + step * 32, 16u, 1024u);
                asm volatile(
                    "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 "
                    "{%0, %1, %2, %3, %4, %5, %6, %7}, %8, %9, 1, 1, 1, 0, 0;"
                    : "+f"(a[0]), "+f"(a[1]), "+f"(a[2]), "+f"(a[3]),
                      "+f"(a[4]), "+f"(a[5]), "+f"(a[6]), "+f"(a[7])
                    : "l"(w), "l"(x)
                    : "memory");
            }
            h200_tensor::commit();
            h200_tensor::wait<0>();
            if ((tid & 31) == 0) h200_tensor::pipeline_consumer_release(empty, stage);
        }
        const int first = n0 + (tid / 32) * 16 + (tid % 32) / 4;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row = (tid % 4) * 2 + (i & 1) + (i / 4) * 8;
            const int col = first + ((i & 2) ? 8 : 0);
            if (row < m && col < n) output[row * n + col] = a[i];
        }
    }
    __syncthreads();
    h200_tensor::pipeline_inval_barriers(full, empty, kNarrowBf16Stages);
}

__global__ void __launch_bounds__(256, 1) bf16_wgmma_kernel(
    __grid_constant__ const CUtensorMap act_map,
    __grid_constant__ const CUtensorMap w_map,
    float* output,
    int m,
    int n,
    int k,
    int output_aligned16
) {
    extern __shared__ uint8_t raw_smem[];
    const uint32_t raw_addr = static_cast<uint32_t>(__cvta_generic_to_shared(raw_smem));
    const uint32_t pad = ((raw_addr + 1023u) & ~1023u) - raw_addr;
    uint8_t* aligned_smem = raw_smem + pad;

    uint8_t* a_smem = aligned_smem;
    uint8_t* b_smem = a_smem + kDenseStages * kDenseTileBytes;
    uint64_t* full_bars = reinterpret_cast<uint64_t*>(b_smem + kDenseStages * kDenseTileBytes);
    uint64_t* empty_bars = full_bars + kDenseStages;

    h200_tensor::pipeline_init_barriers(full_bars, empty_bars, kDenseStages, 1u, 128u);

    const int n0 = static_cast<int>(blockIdx.x) * 64;
    const int m0 = static_cast<int>(blockIdx.y) * 64;
    const int num_k_tiles = (k + 63) / 64;
    const int wg = static_cast<int>(threadIdx.x >> 7);
    const int local_tid = static_cast<int>(threadIdx.x & 127u);

    if (wg == 0) {
        if (local_tid == 0) {
            for (int iter = 0; iter < num_k_tiles; ++iter) {
                const int stage = iter & (kDenseStages - 1);
                const uint32_t base = static_cast<uint32_t>(iter * 64);
                h200_tensor::pipeline_producer_acquire(empty_bars, stage, iter, kDenseStages);
                h200_mbarrier_expect_tx(&full_bars[stage], kDenseTxBytes);
                h200_tma_tensor_2d(
                    a_smem + stage * kDenseTileBytes, &act_map,
                    base, static_cast<uint32_t>(m0), &full_bars[stage]);
                h200_tma_tensor_2d(
                    b_smem + stage * kDenseTileBytes, &w_map,
                    base, static_cast<uint32_t>(n0), &full_bars[stage]);
            }
        }
    } else {
        float acc[32];
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            acc[i] = 0.0f;
        }

        for (int iter = 0; iter < num_k_tiles; ++iter) {
            const int stage = iter & (kDenseStages - 1);
            const int valid_steps = min(4, (k - iter * 64 + 15) / 16);
            h200_tensor::pipeline_consumer_wait(full_bars, stage, iter, kDenseStages);
            const uint8_t* a_tile = a_smem + stage * kDenseTileBytes;
            const uint8_t* b_tile = b_smem + stage * kDenseTileBytes;
            if (valid_steps >= 4) {
                h200_tensor::fence();
                h200_tensor::mma_bf16_m64n64k16_ss<1>(
                    acc,
                    h200_tensor::descriptor_sw128(a_tile, 16u, 1024u),
                    h200_tensor::descriptor_sw128(b_tile, 16u, 1024u));
                h200_tensor::mma_bf16_m64n64k16_ss<1>(
                    acc,
                    h200_tensor::descriptor_sw128(a_tile + 32u, 16u, 1024u),
                    h200_tensor::descriptor_sw128(b_tile + 32u, 16u, 1024u));
                h200_tensor::mma_bf16_m64n64k16_ss<1>(
                    acc,
                    h200_tensor::descriptor_sw128(a_tile + 64u, 16u, 1024u),
                    h200_tensor::descriptor_sw128(b_tile + 64u, 16u, 1024u));
                h200_tensor::mma_bf16_m64n64k16_ss<1>(
                    acc,
                    h200_tensor::descriptor_sw128(a_tile + 96u, 16u, 1024u),
                    h200_tensor::descriptor_sw128(b_tile + 96u, 16u, 1024u));
                h200_tensor::commit();
            } else if (valid_steps == 3) {
                h200_tensor::fence();
                h200_tensor::mma_bf16_m64n64k16_ss<1>(
                    acc,
                    h200_tensor::descriptor_sw128(a_tile, 16u, 1024u),
                    h200_tensor::descriptor_sw128(b_tile, 16u, 1024u));
                h200_tensor::mma_bf16_m64n64k16_ss<1>(
                    acc,
                    h200_tensor::descriptor_sw128(a_tile + 32u, 16u, 1024u),
                    h200_tensor::descriptor_sw128(b_tile + 32u, 16u, 1024u));
                h200_tensor::mma_bf16_m64n64k16_ss<1>(
                    acc,
                    h200_tensor::descriptor_sw128(a_tile + 64u, 16u, 1024u),
                    h200_tensor::descriptor_sw128(b_tile + 64u, 16u, 1024u));
                h200_tensor::commit();
            } else if (valid_steps == 2) {
                h200_tensor::fence();
                h200_tensor::mma_bf16_m64n64k16_ss<1>(
                    acc,
                    h200_tensor::descriptor_sw128(a_tile, 16u, 1024u),
                    h200_tensor::descriptor_sw128(b_tile, 16u, 1024u));
                h200_tensor::mma_bf16_m64n64k16_ss<1>(
                    acc,
                    h200_tensor::descriptor_sw128(a_tile + 32u, 16u, 1024u),
                    h200_tensor::descriptor_sw128(b_tile + 32u, 16u, 1024u));
                h200_tensor::commit();
            } else {
                h200_tensor::fence();
                h200_tensor::mma_bf16_m64n64k16_ss<1>(
                    acc,
                    h200_tensor::descriptor_sw128(a_tile, 16u, 1024u),
                    h200_tensor::descriptor_sw128(b_tile, 16u, 1024u));
                h200_tensor::commit();
            }
            h200_tensor::wait<0>();
            h200_tensor::pipeline_consumer_release(empty_bars, stage);
        }

        h200_tensor::wg_bar_sync<2>();
        const int warp = local_tid >> 5;
        const int lane = local_tid & 31;
        const int group = lane >> 2;
        const int quad = lane & 3;
        const int r0 = warp * 16 + group;
        const int r1 = r0 + 8;
        float* out_smem = reinterpret_cast<float*>(a_smem);
        #pragma unroll
        for (int block = 0; block < 8; ++block) {
            const int c = block * 8 + quad * 2;
            out_smem[r0 * kDenseOutStride + c] = acc[block * 4];
            out_smem[r0 * kDenseOutStride + c + 1] = acc[block * 4 + 1];
            out_smem[r1 * kDenseOutStride + c] = acc[block * 4 + 2];
            out_smem[r1 * kDenseOutStride + c + 1] = acc[block * 4 + 3];
        }
        h200_tensor::wg_bar_sync<2>();

        const bool vec_store = output_aligned16 && ((n & 3) == 0);
        for (int idx = local_tid; idx < 64 * 16; idx += 128) {
            const int m_local = idx >> 4;
            const int c4 = idx & 15;
            const int m_out = m0 + m_local;
            const int n_out = n0 + c4 * 4;
            if (m_out < m && n_out < n) {
                const float4 vals = h200_load_f4(out_smem + m_local * kDenseOutStride + c4 * 4);
                float* dst = output + static_cast<size_t>(m_out) * n + n_out;
                if (vec_store && n_out + 4 <= n) {
                    h200_store_f4(dst, vals);
                } else {
                    dst[0] = vals.x;
                    if (n_out + 1 < n) dst[1] = vals.y;
                    if (n_out + 2 < n) dst[2] = vals.z;
                    if (n_out + 3 < n) dst[3] = vals.w;
                }
            }
        }
    }
    __syncthreads();
    h200_tensor::pipeline_inval_barriers(full_bars, empty_bars, kDenseStages);
    __syncthreads();
}

__global__ void __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
fp8_wgmma_m128n128_cluster2_kernel(
    __grid_constant__ const CUtensorMap act_map,
    __grid_constant__ const CUtensorMap w_map,
    float* output,
    int m,
    int n,
    int k,
    const float* activation_scales,
    const float* weight_scales,
    int scale_mode,
    int num_k_tiles,
    int output_aligned16
) {
    extern __shared__ uint8_t raw_smem[];
    const uint32_t raw_addr = static_cast<uint32_t>(__cvta_generic_to_shared(raw_smem));
    const uint32_t pad = ((raw_addr + 1023u) & ~1023u) - raw_addr;
    uint8_t* aligned_smem = raw_smem + pad;

    constexpr uint32_t kHalfBytes = 2u * kDenseTileBytes;
    constexpr uint32_t kStageTxBytes = 4u * kDenseTileBytes;
    uint8_t* a_smem = aligned_smem;
    uint8_t* b_smem = a_smem + kDenseStages * kHalfBytes;
    uint64_t* full_bars = reinterpret_cast<uint64_t*>(b_smem + kDenseStages * kHalfBytes);
    uint64_t* empty_bars = full_bars + kDenseStages;

    const uint32_t cta_rank = h200_cluster_rank_x();
    const uint32_t empty_arrivals = cta_rank == 0u ? 512u : 256u;
    h200_tensor::pipeline_init_barriers(full_bars, empty_bars, kDenseStages, 1u, empty_arrivals);
    h200_cluster_sync();

    const int n0 = static_cast<int>(blockIdx.x) * 128;
    const int m0 = static_cast<int>(blockIdx.y) * 128;
    const int k_blk32 = (k + 31) / 32;
    const int wg = static_cast<int>(threadIdx.x >> 7);
    const int local_tid = static_cast<int>(threadIdx.x & 127u);

    if (wg == 0) {
        h200_setmaxnreg_dec<40>();
        if (local_tid == 0) {
            for (int iter = 0; iter < num_k_tiles; ++iter) {
                const int stage = iter & (kDenseStages - 1);
                const uint32_t base = static_cast<uint32_t>(iter * 128);
                h200_tensor::pipeline_producer_acquire(empty_bars, stage, iter, kDenseStages);
                h200_mbarrier_expect_tx(&full_bars[stage], kStageTxBytes);
                if (cta_rank == 0u) {
                    h200_tma_tensor_2d_mcast(
                        a_smem + stage * kHalfBytes, &act_map,
                        base, static_cast<uint32_t>(m0), &full_bars[stage], 0x3u);
                    h200_tma_tensor_2d_mcast(
                        a_smem + stage * kHalfBytes + kDenseTileBytes, &act_map,
                        base, static_cast<uint32_t>(m0 + 64), &full_bars[stage], 0x3u);
                }
                h200_tma_tensor_2d(
                    b_smem + stage * kHalfBytes, &w_map,
                    base, static_cast<uint32_t>(n0), &full_bars[stage]);
                h200_tma_tensor_2d(
                    b_smem + stage * kHalfBytes + kDenseTileBytes, &w_map,
                    base, static_cast<uint32_t>(n0 + 64), &full_bars[stage]);
            }
        }
    } else {
        h200_setmaxnreg_inc<232>();
        const int cons_wg = wg - 1;
        const int m_base_local = cons_wg * 64;
        const int warp = local_tid >> 5;
        const int lane = local_tid & 31;
        const int group = lane >> 2;
        const int quad = lane & 3;
        const int r0 = m_base_local + warp * 16 + group;
        const int r1 = r0 + 8;

        float acc[64];
        #pragma unroll
        for (int i = 0; i < 64; ++i) {
            acc[i] = 0.0f;
        }

        for (int iter = 0; iter < num_k_tiles; ++iter) {
            const int stage = iter & (kDenseStages - 1);
            const int valid_steps = min(4, (k - iter * 128 + 31) / 32);
            h200_tensor::pipeline_consumer_wait(full_bars, stage, iter, kDenseStages);
            const uint8_t* a_tile = a_smem + stage * kHalfBytes + cons_wg * kDenseTileBytes;
            const uint8_t* b_tile = b_smem + stage * kHalfBytes;
            if (scale_mode == 2) {
                const float as0 = (m0 + r0 < m)
                    ? activation_scales[static_cast<size_t>(m0 + r0) * num_k_tiles + iter] : 0.0f;
                const float as1 = (m0 + r1 < m)
                    ? activation_scales[static_cast<size_t>(m0 + r1) * num_k_tiles + iter] : 0.0f;
                for (int step = 0; step < valid_steps; ++step) {
                    float acc_k[64];
                    h200_tensor::fence();
                    h200_tensor::mma_fp8_m64n128k32_ss<0>(
                        acc_k,
                        h200_tensor::descriptor_sw128(a_tile + static_cast<uint32_t>(step * 32), 16u, 1024u),
                        h200_tensor::descriptor_sw128(b_tile + static_cast<uint32_t>(step * 32), 16u, 1024u));
                    h200_tensor::commit();
                    h200_tensor::wait<0>();
                    const int kb = iter * 4 + step;
                    #pragma unroll
                    for (int block = 0; block < 16; ++block) {
                        const int c = block * 8 + quad * 2;
                        const float cs0 = (n0 + c < n)
                            ? weight_scales[static_cast<size_t>(n0 + c) * k_blk32 + kb] : 0.0f;
                        const float cs1 = (n0 + c + 1 < n)
                            ? weight_scales[static_cast<size_t>(n0 + c + 1) * k_blk32 + kb] : 0.0f;
                        acc[block * 4] = fmaf(acc_k[block * 4], as0 * cs0, acc[block * 4]);
                        acc[block * 4 + 1] = fmaf(acc_k[block * 4 + 1], as0 * cs1, acc[block * 4 + 1]);
                        acc[block * 4 + 2] = fmaf(acc_k[block * 4 + 2], as1 * cs0, acc[block * 4 + 2]);
                        acc[block * 4 + 3] = fmaf(acc_k[block * 4 + 3], as1 * cs1, acc[block * 4 + 3]);
                    }
                }
                h200_tensor::pipeline_consumer_release(empty_bars, stage);
                if (cta_rank == 1u) {
                    h200_mbarrier_arrive_cluster(&empty_bars[stage], 0u);
                }
            } else {
                float acc_k[64];
                if (valid_steps >= 4) {
                    h200_tensor::fence();
                    h200_tensor::mma_fp8_m64n128k32_ss<0>(
                        acc_k,
                        h200_tensor::descriptor_sw128(a_tile, 16u, 1024u),
                        h200_tensor::descriptor_sw128(b_tile, 16u, 1024u));
                    h200_tensor::mma_fp8_m64n128k32_ss<1>(
                        acc_k,
                        h200_tensor::descriptor_sw128(a_tile + 32u, 16u, 1024u),
                        h200_tensor::descriptor_sw128(b_tile + 32u, 16u, 1024u));
                    h200_tensor::mma_fp8_m64n128k32_ss<1>(
                        acc_k,
                        h200_tensor::descriptor_sw128(a_tile + 64u, 16u, 1024u),
                        h200_tensor::descriptor_sw128(b_tile + 64u, 16u, 1024u));
                    h200_tensor::mma_fp8_m64n128k32_ss<1>(
                        acc_k,
                        h200_tensor::descriptor_sw128(a_tile + 96u, 16u, 1024u),
                        h200_tensor::descriptor_sw128(b_tile + 96u, 16u, 1024u));
                    h200_tensor::commit();
                } else if (valid_steps == 3) {
                    h200_tensor::fence();
                    h200_tensor::mma_fp8_m64n128k32_ss<0>(
                        acc_k,
                        h200_tensor::descriptor_sw128(a_tile, 16u, 1024u),
                        h200_tensor::descriptor_sw128(b_tile, 16u, 1024u));
                    h200_tensor::mma_fp8_m64n128k32_ss<1>(
                        acc_k,
                        h200_tensor::descriptor_sw128(a_tile + 32u, 16u, 1024u),
                        h200_tensor::descriptor_sw128(b_tile + 32u, 16u, 1024u));
                    h200_tensor::mma_fp8_m64n128k32_ss<1>(
                        acc_k,
                        h200_tensor::descriptor_sw128(a_tile + 64u, 16u, 1024u),
                        h200_tensor::descriptor_sw128(b_tile + 64u, 16u, 1024u));
                    h200_tensor::commit();
                } else if (valid_steps == 2) {
                    h200_tensor::fence();
                    h200_tensor::mma_fp8_m64n128k32_ss<0>(
                        acc_k,
                        h200_tensor::descriptor_sw128(a_tile, 16u, 1024u),
                        h200_tensor::descriptor_sw128(b_tile, 16u, 1024u));
                    h200_tensor::mma_fp8_m64n128k32_ss<1>(
                        acc_k,
                        h200_tensor::descriptor_sw128(a_tile + 32u, 16u, 1024u),
                        h200_tensor::descriptor_sw128(b_tile + 32u, 16u, 1024u));
                    h200_tensor::commit();
                } else {
                    h200_tensor::fence();
                    h200_tensor::mma_fp8_m64n128k32_ss<0>(
                        acc_k,
                        h200_tensor::descriptor_sw128(a_tile, 16u, 1024u),
                        h200_tensor::descriptor_sw128(b_tile, 16u, 1024u));
                    h200_tensor::commit();
                }
                h200_tensor::wait<0>();
                h200_tensor::pipeline_consumer_release(empty_bars, stage);
                if (cta_rank == 1u) {
                    h200_mbarrier_arrive_cluster(&empty_bars[stage], 0u);
                }
                if (scale_mode == 1) {
                    const float ws = weight_scales[
                        static_cast<size_t>(n0 >> 7) * num_k_tiles + iter];
                    const float as0 = (m0 + r0 < m)
                        ? (activation_scales[static_cast<size_t>(m0 + r0) * num_k_tiles + iter] * ws) : 0.0f;
                    const float as1 = (m0 + r1 < m)
                        ? (activation_scales[static_cast<size_t>(m0 + r1) * num_k_tiles + iter] * ws) : 0.0f;
                    #pragma unroll
                    for (int block = 0; block < 16; ++block) {
                        acc[block * 4] = fmaf(acc_k[block * 4], as0, acc[block * 4]);
                        acc[block * 4 + 1] = fmaf(acc_k[block * 4 + 1], as0, acc[block * 4 + 1]);
                        acc[block * 4 + 2] = fmaf(acc_k[block * 4 + 2], as1, acc[block * 4 + 2]);
                        acc[block * 4 + 3] = fmaf(acc_k[block * 4 + 3], as1, acc[block * 4 + 3]);
                    }
                } else {
                    #pragma unroll
                    for (int i = 0; i < 64; ++i) {
                        acc[i] += acc_k[i];
                    }
                }
            }
        }

        asm volatile("bar.sync 2, 256;" ::: "memory");
        const float rs0 = (scale_mode == 0 && m0 + r0 < m) ? activation_scales[m0 + r0] : 1.0f;
        const float rs1 = (scale_mode == 0 && m0 + r1 < m) ? activation_scales[m0 + r1] : 1.0f;
        float* out_smem = reinterpret_cast<float*>(a_smem);
        #pragma unroll
        for (int block = 0; block < 16; ++block) {
            const int c = block * 8 + quad * 2;
            const float cs0 = (scale_mode == 0 && n0 + c < n) ? weight_scales[n0 + c] : (scale_mode == 0 ? 0.0f : 1.0f);
            const float cs1 = (scale_mode == 0 && n0 + c + 1 < n) ? weight_scales[n0 + c + 1] : (scale_mode == 0 ? 0.0f : 1.0f);
            out_smem[r0 * kDenseOutStride128 + c] = acc[block * 4] * rs0 * cs0;
            out_smem[r0 * kDenseOutStride128 + c + 1] = acc[block * 4 + 1] * rs0 * cs1;
            out_smem[r1 * kDenseOutStride128 + c] = acc[block * 4 + 2] * rs1 * cs0;
            out_smem[r1 * kDenseOutStride128 + c + 1] = acc[block * 4 + 3] * rs1 * cs1;
        }
        asm volatile("bar.sync 2, 256;" ::: "memory");

        const bool vec_store = output_aligned16 && ((n & 3) == 0);
        const int cons_tid = cons_wg * 128 + local_tid;
        for (int idx = cons_tid; idx < 128 * 32; idx += 256) {
            const int m_local = idx >> 5;
            const int c4 = idx & 31;
            const int m_out = m0 + m_local;
            const int n_out = n0 + c4 * 4;
            if (m_out < m) {
                const float4 vals = h200_load_f4(out_smem + m_local * kDenseOutStride128 + c4 * 4);
                float* dst = output + static_cast<size_t>(m_out) * n + n_out;
                if (vec_store && n_out + 4 <= n) {
                    h200_store_f4(dst, vals);
                } else {
                    if (n_out < n) dst[0] = vals.x;
                    if (n_out + 1 < n) dst[1] = vals.y;
                    if (n_out + 2 < n) dst[2] = vals.z;
                    if (n_out + 3 < n) dst[3] = vals.w;
                }
            }
        }
    }
    h200_cluster_sync();
    h200_tensor::pipeline_inval_barriers(full_bars, empty_bars, kDenseStages);
    h200_cluster_sync();
}

constexpr int kStages256 = 3;
constexpr uint32_t kAHalf256Bytes = 2u * kDenseTileBytes;
constexpr uint32_t kBHalf256Bytes = 4u * kDenseTileBytes;
constexpr uint32_t kTx256Bytes = kAHalf256Bytes + kBHalf256Bytes;

__global__ void __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
fp8_wgmma_m128n256_row_cluster2_kernel(
    __grid_constant__ const CUtensorMap act_map,
    __grid_constant__ const CUtensorMap w_map,
    float* output,
    int m,
    int n,
    const float* activation_scales,
    const float* weight_scales,
    int num_k_tiles,
    int m_tiles,
    int n_pairs,
    int output_aligned16
) {
    extern __shared__ uint8_t raw_smem[];
    const uint32_t raw_addr = static_cast<uint32_t>(__cvta_generic_to_shared(raw_smem));
    const uint32_t pad = ((raw_addr + 1023u) & ~1023u) - raw_addr;
    uint8_t* aligned_smem = raw_smem + pad;

    uint8_t* a_smem = aligned_smem;
    uint8_t* b_smem = a_smem + kStages256 * kAHalf256Bytes;
    uint64_t* full_bars = reinterpret_cast<uint64_t*>(b_smem + kStages256 * kBHalf256Bytes);
    uint64_t* empty_bars = full_bars + kStages256;
    uint64_t* tile_done_bars = empty_bars + kStages256;

    const uint32_t cta_rank = h200_cluster_rank_x();
    const uint32_t empty_arrivals = cta_rank == 0u ? 512u : 256u;
    h200_tensor::pipeline_init_barriers(full_bars, empty_bars, kStages256, 1u, empty_arrivals);
    if (threadIdx.x == 0u) {
        h200_mbarrier_init(&tile_done_bars[0], 512u);
        h200_mbarrier_init(&tile_done_bars[1], 512u);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    h200_cluster_sync();

    const int pair_grid = static_cast<int>(gridDim.x) >> 1;
    const int my_pair = static_cast<int>(blockIdx.x) >> 1;
    const int total_pairs = m_tiles * n_pairs;
    constexpr int kGroupM = 4;

    const int wg = static_cast<int>(threadIdx.x >> 7);
    const int local_tid = static_cast<int>(threadIdx.x & 127u);

    if (wg == 0) {
        h200_setmaxnreg_dec<40>();
        int p_stage = 0;
        uint32_t p_phase = 0u;
        int p_step = 0;
        int tile_step = 0;
        for (int pair_idx = my_pair; pair_idx < total_pairs; pair_idx += pair_grid) {
            const int group_span = kGroupM * n_pairs;
            const int group_id = pair_idx / group_span;
            const int first_m = group_id * kGroupM;
            const int cur_m_span = min(kGroupM, m_tiles - first_m);
            const int in_group = pair_idx - group_id * group_span;
            const int m_tile = first_m + (in_group % cur_m_span);
            const int n_pair = in_group / cur_m_span;
            const int n_tile = n_pair * 2 + static_cast<int>(cta_rank);
            const int m0 = m_tile * 128;
            const int n0 = n_tile * 256;
            if (local_tid == 0) {
                if (tile_step > 0) {
                    const int prev = tile_step - 1;
                    h200_mbarrier_wait(
                        &tile_done_bars[prev & 1],
                        static_cast<uint32_t>((prev >> 1) & 1));
                }
                for (int iter = 0; iter < num_k_tiles; ++iter) {
                    const uint32_t base = static_cast<uint32_t>(iter * 128);
                    if (p_step >= kStages256) {
                        h200_mbarrier_wait(&empty_bars[p_stage], p_phase ^ 1u);
                    }
                    h200_mbarrier_expect_tx(&full_bars[p_stage], kTx256Bytes);
                    if (cta_rank == 0u) {
                        h200_tma_tensor_2d_mcast(
                            a_smem + p_stage * kAHalf256Bytes, &act_map,
                            base, static_cast<uint32_t>(m0), &full_bars[p_stage], 0x3u);
                        h200_tma_tensor_2d_mcast(
                            a_smem + p_stage * kAHalf256Bytes + kDenseTileBytes, &act_map,
                            base, static_cast<uint32_t>(m0 + 64), &full_bars[p_stage], 0x3u);
                    }
                    uint8_t* b_dst = b_smem + p_stage * kBHalf256Bytes;
                    #pragma unroll
                    for (uint32_t sub = 0u; sub < 4u; ++sub) {
                        h200_tma_tensor_2d(
                            b_dst + sub * kDenseTileBytes, &w_map,
                            base, static_cast<uint32_t>(n0 + sub * 64u), &full_bars[p_stage]);
                    }
                    ++p_step;
                    ++p_stage;
                    if (p_stage == kStages256) {
                        p_stage = 0;
                        p_phase ^= 1u;
                    }
                }
            }
            ++tile_step;
        }
    } else {
        h200_setmaxnreg_inc<232>();
        const int cons_wg = wg - 1;
        const int m_base_local = cons_wg * 64;
        const int warp = local_tid >> 5;
        const int lane = local_tid & 31;
        const int group = lane >> 2;
        const int quad = lane & 3;
        const int r0 = m_base_local + warp * 16 + group;
        const int r1 = r0 + 8;
        const int cons_tid = cons_wg * 128 + local_tid;
        const bool vec_store = output_aligned16 && ((n & 3) == 0);

        int c_stage = 0;
        uint32_t c_phase = 0u;
        int tile_step = 0;

        for (int pair_idx = my_pair; pair_idx < total_pairs; pair_idx += pair_grid) {
            const int group_span = kGroupM * n_pairs;
            const int group_id = pair_idx / group_span;
            const int first_m = group_id * kGroupM;
            const int cur_m_span = min(kGroupM, m_tiles - first_m);
            const int in_group = pair_idx - group_id * group_span;
            const int m_tile = first_m + (in_group % cur_m_span);
            const int n_pair = in_group / cur_m_span;
            const int n_tile = n_pair * 2 + static_cast<int>(cta_rank);
            const int m0 = m_tile * 128;
            const int n0 = n_tile * 256;

            float acc_lo[64];
            float acc_hi[64];
            #pragma unroll
            for (int i = 0; i < 64; ++i) {
                acc_lo[i] = 0.0f;
                acc_hi[i] = 0.0f;
            }

            for (int iter = 0; iter < num_k_tiles; ++iter) {
                h200_mbarrier_wait(&full_bars[c_stage], c_phase);
                const uint8_t* a_tile = a_smem + c_stage * kAHalf256Bytes + cons_wg * kDenseTileBytes;
                const uint8_t* b_lo = b_smem + c_stage * kBHalf256Bytes;
                const uint8_t* b_hi = b_lo + 2u * kDenseTileBytes;

                h200_tensor::fence();
                #pragma unroll
                for (int step = 0; step < 4; ++step) {
                    const uint32_t off = static_cast<uint32_t>(step * 32);
                    h200_tensor::mma_fp8_m64n128k32_ss<1>(
                        acc_lo,
                        h200_tensor::descriptor_sw128(a_tile + off, 16u, 1024u),
                        h200_tensor::descriptor_sw128(b_lo + off, 16u, 1024u));
                }
                #pragma unroll
                for (int step = 0; step < 4; ++step) {
                    const uint32_t off = static_cast<uint32_t>(step * 32);
                    h200_tensor::mma_fp8_m64n128k32_ss<1>(
                        acc_hi,
                        h200_tensor::descriptor_sw128(a_tile + off, 16u, 1024u),
                        h200_tensor::descriptor_sw128(b_hi + off, 16u, 1024u));
                }
                h200_tensor::commit();
                h200_tensor::wait<0>();
                h200_tensor::pipeline_consumer_release(empty_bars, c_stage);
                if (cta_rank == 1u) {
                    h200_mbarrier_arrive_cluster(&empty_bars[c_stage], 0u);
                }
                ++c_stage;
                if (c_stage == kStages256) {
                    c_stage = 0;
                    c_phase ^= 1u;
                }
            }

            asm volatile("bar.sync 2, 256;" ::: "memory");
            const float rs0 = (m0 + r0 < m) ? activation_scales[m0 + r0] : 1.0f;
            const float rs1 = (m0 + r1 < m) ? activation_scales[m0 + r1] : 1.0f;
            float* out_smem = reinterpret_cast<float*>(a_smem);
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int n_half = n0 + half * 128;
                #pragma unroll
                for (int block = 0; block < 16; ++block) {
                    const int c = block * 8 + quad * 2;
                    const float cs0 = (n_half + c < n) ? weight_scales[n_half + c] : 0.0f;
                    const float cs1 = (n_half + c + 1 < n) ? weight_scales[n_half + c + 1] : 0.0f;
                    const float v0 = half == 0 ? acc_lo[block * 4] : acc_hi[block * 4];
                    const float v1 = half == 0 ? acc_lo[block * 4 + 1] : acc_hi[block * 4 + 1];
                    const float v2 = half == 0 ? acc_lo[block * 4 + 2] : acc_hi[block * 4 + 2];
                    const float v3 = half == 0 ? acc_lo[block * 4 + 3] : acc_hi[block * 4 + 3];
                    out_smem[r0 * kDenseOutStride128 + c] = v0 * rs0 * cs0;
                    out_smem[r0 * kDenseOutStride128 + c + 1] = v1 * rs0 * cs1;
                    out_smem[r1 * kDenseOutStride128 + c] = v2 * rs1 * cs0;
                    out_smem[r1 * kDenseOutStride128 + c + 1] = v3 * rs1 * cs1;
                }
                asm volatile("bar.sync 2, 256;" ::: "memory");
                for (int idx = cons_tid; idx < 128 * 32; idx += 256) {
                    const int m_local = idx >> 5;
                    const int c4 = idx & 31;
                    const int m_out = m0 + m_local;
                    const int n_out = n_half + c4 * 4;
                    if (m_out < m) {
                        const float4 vals = h200_load_f4(out_smem + m_local * kDenseOutStride128 + c4 * 4);
                        float* dst = output + static_cast<size_t>(m_out) * n + n_out;
                        if (vec_store && n_out + 4 <= n) {
                            h200_store_f4(dst, vals);
                        } else {
                            if (n_out < n) dst[0] = vals.x;
                            if (n_out + 1 < n) dst[1] = vals.y;
                            if (n_out + 2 < n) dst[2] = vals.z;
                            if (n_out + 3 < n) dst[3] = vals.w;
                        }
                    }
                }
                asm volatile("bar.sync 2, 256;" ::: "memory");
            }
            const int done_slot = tile_step & 1;
            h200_mbarrier_arrive(&tile_done_bars[done_slot]);
            h200_mbarrier_arrive_cluster(&tile_done_bars[done_slot], cta_rank ^ 1u);
            ++tile_step;
        }
    }
    h200_cluster_sync();
    h200_tensor::pipeline_inval_barriers(full_bars, empty_bars, kStages256);
    if (threadIdx.x == 0u) {
        h200_mbarrier_inval(&tile_done_bars[0]);
        h200_mbarrier_inval(&tile_done_bars[1]);
    }
    h200_cluster_sync();
}

__global__ void __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1)
bf16_wgmma_m128n128_cluster2_kernel(
    __grid_constant__ const CUtensorMap act_map,
    __grid_constant__ const CUtensorMap w_map,
    float* output,
    int m,
    int n,
    int k,
    int output_aligned16
) {
    extern __shared__ uint8_t raw_smem[];
    const uint32_t raw_addr = static_cast<uint32_t>(__cvta_generic_to_shared(raw_smem));
    const uint32_t pad = ((raw_addr + 1023u) & ~1023u) - raw_addr;
    uint8_t* aligned_smem = raw_smem + pad;

    constexpr uint32_t kHalfBytes = 2u * kDenseTileBytes;
    constexpr uint32_t kStageTxBytes = 4u * kDenseTileBytes;
    uint8_t* a_smem = aligned_smem;
    uint8_t* b_smem = a_smem + kDenseStages * kHalfBytes;
    uint64_t* full_bars = reinterpret_cast<uint64_t*>(b_smem + kDenseStages * kHalfBytes);
    uint64_t* empty_bars = full_bars + kDenseStages;

    const uint32_t cta_rank = h200_cluster_rank_x();
    const uint32_t empty_arrivals = cta_rank == 0u ? 512u : 256u;
    h200_tensor::pipeline_init_barriers(full_bars, empty_bars, kDenseStages, 1u, empty_arrivals);
    h200_cluster_sync();

    const int n0 = static_cast<int>(blockIdx.x) * 128;
    const int m0 = static_cast<int>(blockIdx.y) * 128;
    const int num_k_tiles = (k + 63) / 64;
    const int wg = static_cast<int>(threadIdx.x >> 7);
    const int local_tid = static_cast<int>(threadIdx.x & 127u);

    if (wg == 0) {
        h200_setmaxnreg_dec<40>();
        if (local_tid == 0) {
            for (int iter = 0; iter < num_k_tiles; ++iter) {
                const int stage = iter & (kDenseStages - 1);
                const uint32_t base = static_cast<uint32_t>(iter * 64);
                h200_tensor::pipeline_producer_acquire(empty_bars, stage, iter, kDenseStages);
                h200_mbarrier_expect_tx(&full_bars[stage], kStageTxBytes);
                if (cta_rank == 0u) {
                    h200_tma_tensor_2d_mcast(
                        a_smem + stage * kHalfBytes, &act_map,
                        base, static_cast<uint32_t>(m0), &full_bars[stage], 0x3u);
                    h200_tma_tensor_2d_mcast(
                        a_smem + stage * kHalfBytes + kDenseTileBytes, &act_map,
                        base, static_cast<uint32_t>(m0 + 64), &full_bars[stage], 0x3u);
                }
                h200_tma_tensor_2d(
                    b_smem + stage * kHalfBytes, &w_map,
                    base, static_cast<uint32_t>(n0), &full_bars[stage]);
                h200_tma_tensor_2d(
                    b_smem + stage * kHalfBytes + kDenseTileBytes, &w_map,
                    base, static_cast<uint32_t>(n0 + 64), &full_bars[stage]);
            }
        }
    } else {
        h200_setmaxnreg_inc<232>();
        const int cons_wg = wg - 1;
        const int m_base_local = cons_wg * 64;
        float acc[64];
        #pragma unroll
        for (int i = 0; i < 64; ++i) {
            acc[i] = 0.0f;
        }

        for (int iter = 0; iter < num_k_tiles; ++iter) {
            const int stage = iter & (kDenseStages - 1);
            const int valid_steps = min(4, (k - iter * 64 + 15) / 16);
            h200_tensor::pipeline_consumer_wait(full_bars, stage, iter, kDenseStages);
            const uint8_t* a_tile = a_smem + stage * kHalfBytes + cons_wg * kDenseTileBytes;
            const uint8_t* b_tile = b_smem + stage * kHalfBytes;
            if (valid_steps >= 4) {
                h200_tensor::fence();
                h200_tensor::mma_bf16_m64n128k16_ss(
                    acc,
                    h200_tensor::descriptor_sw128(a_tile, 16u, 1024u),
                    h200_tensor::descriptor_sw128(b_tile, 16u, 1024u));
                h200_tensor::mma_bf16_m64n128k16_ss(
                    acc,
                    h200_tensor::descriptor_sw128(a_tile + 32u, 16u, 1024u),
                    h200_tensor::descriptor_sw128(b_tile + 32u, 16u, 1024u));
                h200_tensor::mma_bf16_m64n128k16_ss(
                    acc,
                    h200_tensor::descriptor_sw128(a_tile + 64u, 16u, 1024u),
                    h200_tensor::descriptor_sw128(b_tile + 64u, 16u, 1024u));
                h200_tensor::mma_bf16_m64n128k16_ss(
                    acc,
                    h200_tensor::descriptor_sw128(a_tile + 96u, 16u, 1024u),
                    h200_tensor::descriptor_sw128(b_tile + 96u, 16u, 1024u));
                h200_tensor::commit();
            } else if (valid_steps == 3) {
                h200_tensor::fence();
                h200_tensor::mma_bf16_m64n128k16_ss(
                    acc,
                    h200_tensor::descriptor_sw128(a_tile, 16u, 1024u),
                    h200_tensor::descriptor_sw128(b_tile, 16u, 1024u));
                h200_tensor::mma_bf16_m64n128k16_ss(
                    acc,
                    h200_tensor::descriptor_sw128(a_tile + 32u, 16u, 1024u),
                    h200_tensor::descriptor_sw128(b_tile + 32u, 16u, 1024u));
                h200_tensor::mma_bf16_m64n128k16_ss(
                    acc,
                    h200_tensor::descriptor_sw128(a_tile + 64u, 16u, 1024u),
                    h200_tensor::descriptor_sw128(b_tile + 64u, 16u, 1024u));
                h200_tensor::commit();
            } else if (valid_steps == 2) {
                h200_tensor::fence();
                h200_tensor::mma_bf16_m64n128k16_ss(
                    acc,
                    h200_tensor::descriptor_sw128(a_tile, 16u, 1024u),
                    h200_tensor::descriptor_sw128(b_tile, 16u, 1024u));
                h200_tensor::mma_bf16_m64n128k16_ss(
                    acc,
                    h200_tensor::descriptor_sw128(a_tile + 32u, 16u, 1024u),
                    h200_tensor::descriptor_sw128(b_tile + 32u, 16u, 1024u));
                h200_tensor::commit();
            } else {
                h200_tensor::fence();
                h200_tensor::mma_bf16_m64n128k16_ss(
                    acc,
                    h200_tensor::descriptor_sw128(a_tile, 16u, 1024u),
                    h200_tensor::descriptor_sw128(b_tile, 16u, 1024u));
                h200_tensor::commit();
            }
            h200_tensor::wait<0>();
            h200_tensor::pipeline_consumer_release(empty_bars, stage);
            if (cta_rank == 1u) {
                h200_mbarrier_arrive_cluster(&empty_bars[stage], 0u);
            }
        }

        asm volatile("bar.sync 2, 256;" ::: "memory");
        const int warp = local_tid >> 5;
        const int lane = local_tid & 31;
        const int group = lane >> 2;
        const int quad = lane & 3;
        const int r0 = m_base_local + warp * 16 + group;
        const int r1 = r0 + 8;
        float* out_smem = reinterpret_cast<float*>(a_smem);
        #pragma unroll
        for (int block = 0; block < 16; ++block) {
            const int c = block * 8 + quad * 2;
            out_smem[r0 * kDenseOutStride128 + c] = acc[block * 4];
            out_smem[r0 * kDenseOutStride128 + c + 1] = acc[block * 4 + 1];
            out_smem[r1 * kDenseOutStride128 + c] = acc[block * 4 + 2];
            out_smem[r1 * kDenseOutStride128 + c + 1] = acc[block * 4 + 3];
        }
        asm volatile("bar.sync 2, 256;" ::: "memory");

        const bool vec_store = output_aligned16 && ((n & 3) == 0);
        const int cons_tid = cons_wg * 128 + local_tid;
        for (int idx = cons_tid; idx < 128 * 32; idx += 256) {
            const int m_local = idx >> 5;
            const int c4 = idx & 31;
            const int m_out = m0 + m_local;
            const int n_out = n0 + c4 * 4;
            if (m_out < m && n_out < n) {
                const float4 vals = h200_load_f4(out_smem + m_local * kDenseOutStride128 + c4 * 4);
                float* dst = output + static_cast<size_t>(m_out) * n + n_out;
                if (vec_store && n_out + 4 <= n) {
                    h200_store_f4(dst, vals);
                } else {
                    dst[0] = vals.x;
                    if (n_out + 1 < n) dst[1] = vals.y;
                    if (n_out + 2 < n) dst[2] = vals.z;
                    if (n_out + 3 < n) dst[3] = vals.w;
                }
            }
        }
    }
    h200_cluster_sync();
    h200_tensor::pipeline_inval_barriers(full_bars, empty_bars, kDenseStages);
    h200_cluster_sync();
}

__global__ void fp8_scale_output_kernel(
    float* output, const float* activation_scales, const float* weight_scales,
    size_t count, int n
) {
    const size_t first = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    if ((n & 3) == 0) {
        const size_t vec_count = count >> 2;
        const size_t n_vec = static_cast<size_t>(n >> 2);
        for (size_t vec = first; vec < vec_count; vec += stride) {
            const size_t row = vec / n_vec;
            const size_t col = (vec - row * n_vec) << 2;
            const float row_scale = activation_scales[row];
            const float4 w = h200_load_f4(weight_scales + col);
            const float4 v = h200_load_f4(output + (vec << 2));
            h200_store_f4(output + (vec << 2), make_float4(
                v.x * row_scale * w.x,
                v.y * row_scale * w.y,
                v.z * row_scale * w.z,
                v.w * row_scale * w.w));
        }
        return;
    }
    for (size_t index = first; index < count; index += stride) {
        const size_t row = index / static_cast<size_t>(n);
        const size_t col = index - row * static_cast<size_t>(n);
        output[index] *= activation_scales[row] * weight_scales[col];
    }
}

bool pointer_aligned(const void* pointer, size_t alignment) {
    return (reinterpret_cast<uintptr_t>(pointer) & (alignment - 1u)) == 0u;
}

H200Status last_error() {
    return cudaGetLastError() == cudaSuccess ? H200_OK : H200_ERR_CUDA;
}

template <typename KernelT>
H200Status ensure_dense_smem(KernelT kernel, std::atomic<uint64_t>& mask, int smem_bytes) {
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess || device < 0 || device >= 64) {
        return cudaFuncSetAttribute(
            kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes) == cudaSuccess
            ? H200_OK : H200_ERR_CUDA;
    }
    const uint64_t bit = 1ull << static_cast<uint32_t>(device);
    if ((mask.load(std::memory_order_acquire) & bit) != 0u) {
        return H200_OK;
    }
    if (cudaFuncSetAttribute(
            kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes) != cudaSuccess) {
        return H200_ERR_CUDA;
    }
    mask.fetch_or(bit, std::memory_order_release);
    return H200_OK;
}

constexpr bool use_narrow_projection(int m, int n) {
    return m >= 40 && m <= 64 && n <= 4096;
}

constexpr bool use_block_pipeline(int m, int n, int k, int scale_mode) {
    const bool multi = k <= 1536 || (m <= 256 && (n != 7680 || m <= 128) &&
        (n != 11264 || m >= 128));
    return m > 8 && m <= 1024 && (m <= 64 || multi) && scale_mode == 1 && n > 0 && k > 0 &&
        (n & 127) == 0 && (k & 127) == 0;
}

constexpr int large_projection_groups(int m, int n, int k, int scale_mode) {
    if (m <= 256 || scale_mode != 1 || n <= 0 || k <= 0 || ((n | k) & 127)) return 0;
    return n <= 512 || n == 1280 || k <= 1536 ? 1 : 2;
}

template<int Width, int Stages, class Output, int Groups = 1>
__device__ __forceinline__ void block_fp8_product(
    const CUtensorMap &a_map, const CUtensorMap &b_map, Output *output, int m, int n,
    const float *a_scales, const float *b_scales, int tiles, int first, int n0
) {
    static_assert(Width == 32 || Width == 64 || Width == 128);
    static_assert(Groups == 1 || (Groups == 2 && Width == 128));
    static_assert(Stages >= 2 && (Stages & (Stages - 1)) == 0);
    const int m0 = dense_tile_start(m, first, 64 * Groups);
    constexpr int a_bytes = 64 * Groups * 128;
    constexpr int b_bytes = Width * 128;
    constexpr int tx_bytes = a_bytes + b_bytes;
    extern __shared__ uint8_t raw_smem[];
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(raw_smem));
    uint8_t *smem = raw_smem + ((-addr) & 1023u);
    auto *full = reinterpret_cast<uint64_t *>(smem + tx_bytes * Stages);
    auto *empty = full + Stages;
    const int tid = static_cast<int>(threadIdx.x);
    const int loaded_bytes = dense_load_bytes<Stages, tx_bytes, 64 * Groups, 128 * Groups + 32>(smem, m);
    h200_tensor::pipeline_init_barriers(full, empty, Stages, 1u, 4u * Groups);
    if (tid == 128 * Groups) {
        for (int i = 0; i < tiles; ++i) {
            const int stage = i & (Stages - 1);
            h200_tensor::pipeline_producer_acquire(empty, stage, i, Stages);
            h200_mbarrier_expect_tx(full + stage, loaded_bytes + b_bytes);
            uint8_t *a = smem + stage * tx_bytes;
            h200_tma_tensor_2d(a, &a_map, i * 128, m0, full + stage);
            h200_tma_tensor_2d(a + a_bytes, &b_map, i * 128, n0, full + stage);
        }
    } else if (tid < 128 * Groups) {
        const int row = m0 + (tid / 32) * 16 + ((tid % 32) / 4);
        const int pair = n0 + (tid % 4) * 2;
        float acc[Width / 2] = {};
        const float *ws = b_scales + (n0 / 128) * tiles;
        const float *as0 = a_scales + (row < m ? row : 0) * tiles;
        const float *as1 = a_scales + (row + 8 < m ? row + 8 : 0) * tiles;
        for (int i = 0; i < tiles; ++i) {
            const int stage = i & (Stages - 1);
            const float weight = ws[i];
            const float scale0 = as0[i] * weight;
            const float scale1 = as1[i] * weight;
            h200_tensor::pipeline_consumer_wait(full, stage, i, Stages);
            const uint8_t *a = smem + stage * tx_bytes;
            float partial[Width / 2];
            h200_tensor::fence();
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const auto da = h200_tensor::descriptor_sw128(
                    a + (tid / 128) * kDenseTileBytes + 32 * k, 16u, 1024u);
                const auto db = h200_tensor::descriptor_sw128(a + a_bytes + 32 * k, 16u, 1024u);
                if constexpr (Width == 32) {
                    if (!k) h200_tensor::mma_fp8_m64n32k32_ss<0>(partial, da, db);
                    else h200_tensor::mma_fp8_m64n32k32_ss<1>(partial, da, db);
                } else if constexpr (Width == 128) {
                    if (!k) h200_tensor::mma_fp8_m64n128k32_ss<0>(partial, da, db);
                    else h200_tensor::mma_fp8_m64n128k32_ss<1>(partial, da, db);
                } else {
                    if (!k) h200_tensor::mma_fp8_m64n64k32_ss<0>(partial, da, db);
                    else h200_tensor::mma_fp8_m64n64k32_ss<1>(partial, da, db);
                }
            }
            h200_tensor::commit();
            h200_tensor::wait<0>();
            if ((tid & 31) == 0) h200_tensor::pipeline_consumer_release(empty, stage);
            #pragma unroll
            for (int j = 0; j < Width / 2; ++j) {
                acc[j] = fmaf(partial[j], (j & 2) ? scale1 : scale0, acc[j]);
            }
        }
        #pragma unroll
        for (int j = 0; j < Width / 2; j += 2) {
            const int r = row + ((j & 2) ? 8 : 0);
            if (r >= first && r < m) {
                Output *p = output + r * n + pair + (j / 4) * 8;
                if constexpr (std::is_same_v<Output, float>) {
                    *reinterpret_cast<float2 *>(p) = make_float2(acc[j], acc[j + 1]);
                } else {
                    *reinterpret_cast<__nv_bfloat162 *>(p) = __floats2bfloat162_rn(acc[j], acc[j + 1]);
                }
            }
        }
    }
    __syncthreads();
    h200_tensor::pipeline_inval_barriers(full, empty, Stages);
}

template<int Width, int Stages, int Groups>
__global__ void __launch_bounds__(128 * Groups + 32) block_fp8_pipeline(
    __grid_constant__ const CUtensorMap a_map, __grid_constant__ const CUtensorMap b_map,
    float *output, int m, int n, const float *a_scales, const float *b_scales, int tiles
) {
    const int n0 = static_cast<int>(Width == 128 ? blockIdx.y : blockIdx.x) * Width;
    const int m0 = static_cast<int>(Width == 128 ? blockIdx.x : blockIdx.y) * 64 * Groups;
    block_fp8_product<Width, Stages, float, Groups>(
        a_map, b_map, output, m, n, a_scales, b_scales, tiles, m0, n0);
}

template<int Width, int Stages, int Groups = 1>
constexpr int kBlockFp8Bytes = Stages * ((64 * Groups + Width) * 128 + 16) + 1024;

template<int Width, int Stages, int Groups = 1>
H200Status launch_block_pipeline(const CUtensorMap &a_map, const CUtensorMap &b_map,
    float *output, int m, int n, const float *a_scales, const float *b_scales,
    int tiles, cudaStream_t stream) {
    static std::atomic<uint64_t> initialized{0u};
    constexpr int smem = kBlockFp8Bytes<Width, Stages, Groups>;
    const H200Status status = ensure_dense_smem(block_fp8_pipeline<Width, Stages, Groups>, initialized, smem);
    if (status != H200_OK) return status;
    const dim3 grid = Width == 128 ? dim3((m + 64 * Groups - 1) / (64 * Groups), n / Width)
                                   : dim3(n / Width, (m + 63) / 64);
    block_fp8_pipeline<Width, Stages, Groups><<<grid, 128 * Groups + 32, smem, stream>>>(
        a_map, b_map, output, m, n, a_scales, b_scales, tiles);
    return last_error();
}

constexpr bool use_striped_head(int m, int n, int k, int scale_mode, int splits) {
    const bool rows = m == 1 || (m >= 5 && m <= 8);
    return rows && n == kHeadOutputs && k == kHeadInputs && scale_mode == 2 && splits == 1;
}

constexpr bool use_decode_head(int m, int n, int k, int scale_mode) {
    const bool rows = (m >= 2 && m <= 4) || (m >= 9 && m <= 256);
    return rows && n == kHeadOutputs && k == kHeadInputs && scale_mode == 2;
}

template<bool Decode>
__device__ __forceinline__ bool head_prescaled(const float *factors, int rows, int base, int active) {
    const int first = Decode ? 0 : base;
    const int count = Decode ? rows : active;
    bool all = true;
    #pragma unroll
    for (int row = 0; row < (Decode ? 8 : kHeadRows); ++row) {
        if (row < count && !(factors[first + row] > 0.f)) all = false;
    }
    return all;
}

template<bool Decode>
__global__ void __launch_bounds__(256, 3) prefill_head_kernel(
    const uint8_t *, const float *, const uint16_t *, const __half2 *, const float *, float *, int);

__device__ __forceinline__ void accumulate_decode_head(
    float (&acc)[16], const float (&partial)[16], const float *scales,
    int quad, int step, float as0, float as1
) {
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        const int col = b * 8 + quad * 2;
        const float s0 = scales[col * 4 + step];
        const float s1 = scales[(col + 1) * 4 + step];
        acc[b * 4] = fmaf(partial[b * 4], as0 * s0, acc[b * 4]);
        acc[b * 4 + 1] = fmaf(partial[b * 4 + 1], as0 * s1, acc[b * 4 + 1]);
        acc[b * 4 + 2] = fmaf(partial[b * 4 + 2], as1 * s0, acc[b * 4 + 2]);
        acc[b * 4 + 3] = fmaf(partial[b * 4 + 3], as1 * s1, acc[b * 4 + 3]);
    }
}

constexpr int kHeadOperands = (64 + 32) * 128;
constexpr int kHeadScaleBytes = 32 * 4 * sizeof(float);
constexpr int kHeadTransfer = kHeadOperands + kHeadScaleBytes;

__global__ void __launch_bounds__(160) fp8_decode_head_kernel(
    __grid_constant__ const CUtensorMap a_map, __grid_constant__ const CUtensorMap w_map,
    __grid_constant__ const CUtensorMap scale_map, const float *a_scales, float *output, int m
) {
    constexpr int tiles = kHeadInputs / 128;
    extern __shared__ uint8_t raw_smem[];
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(raw_smem));
    uint8_t *smem = raw_smem + ((-addr) & 1023u);
    uint8_t *scale_data = smem + kDenseStages * kHeadOperands;
    auto *full = reinterpret_cast<uint64_t *>(smem + kDenseStages * kHeadTransfer);
    auto *empty = full + kDenseStages;
    const int loaded_bytes = dense_load_bytes<kDenseStages, kHeadOperands, 64, 160>(smem, m);
    h200_tensor::pipeline_init_barriers(full, empty, kDenseStages, 1u, 4u);
    const int n0 = static_cast<int>(blockIdx.x) * 32;
    const int first = static_cast<int>(blockIdx.y) * 64;
    const int m0 = dense_tile_start(m, first, 64);
    const int tid = static_cast<int>(threadIdx.x);
    if (tid == 128) {
        #pragma unroll 1
        for (int i = 0; i < tiles; ++i) {
            const int stage = i & (kDenseStages - 1);
            h200_tensor::pipeline_producer_acquire(empty, stage, i, kDenseStages);
            h200_mbarrier_expect_tx(full + stage, loaded_bytes + kHeadTransfer - kDenseTileBytes);
            uint8_t *a = smem + stage * kHeadOperands;
            h200_tma_tensor_2d(a, &a_map, i * 128, m0, full + stage);
            h200_tma_tensor_2d(a + kDenseTileBytes, &w_map, i * 128, n0, full + stage);
            h200_tma_tensor_2d(scale_data + stage * kHeadScaleBytes, &scale_map, i * 16, n0, full + stage);
        }
    } else if (tid < 128) {
        const int row = m0 + (tid / 32) * 16 + ((tid % 32) / 4);
        const int quad = tid & 3;
        const float *as0 = a_scales + (row < m ? row : 0) * tiles;
        const float *as1 = a_scales + (row + 8 < m ? row + 8 : 0) * tiles;
        float acc[16] = {};
        #pragma unroll 1
        for (int i = 0; i < tiles; ++i) {
            const int stage = i & (kDenseStages - 1);
            const float x0 = as0[i];
            const float x1 = as1[i];
            h200_tensor::pipeline_consumer_wait(full, stage, i, kDenseStages);
            const float *weights = reinterpret_cast<const float *>(scale_data + stage * kHeadScaleBytes);
            #pragma unroll 1
            for (int step = 0; step < 4; ++step) {
                const uint8_t *a = smem + stage * kHeadOperands + 32 * step;
                float partial[16];
                h200_tensor::fence();
                h200_tensor::mma_fp8_m64n32k32_ss<0>(partial,
                    h200_tensor::descriptor_sw128(a, 16u, 1024u),
                    h200_tensor::descriptor_sw128(a + kDenseTileBytes, 16u, 1024u));
                h200_tensor::commit();
                h200_tensor::wait<0>();
                accumulate_decode_head(acc, partial, weights, quad, step, x0, x1);
            }
            __syncwarp();
            if ((tid & 31) == 0) h200_tensor::pipeline_consumer_release(empty, stage);
        }
        #pragma unroll
        for (int j = 0; j < 16; j += 2) {
            const int r = row + ((j & 2) ? 8 : 0);
            if (r >= first && r < m) {
                float *dst = output + r * kHeadOutputs + n0 + quad * 2 + (j / 4) * 8;
                *reinterpret_cast<float2 *>(dst) = make_float2(acc[j], acc[j + 1]);
            }
        }
    }
    __syncthreads();
    h200_tensor::pipeline_inval_barriers(full, empty, kDenseStages);
}

template<bool BlockPipeline>
H200Status launch_fp8_wgmma(
    const uint8_t* weights, const uint8_t* input, float* output,
    int m, int n, int k, const float* activation_scales, const float* weight_scales,
    int scale_mode, int num_k_tiles, cudaStream_t stream
) {
    static std::atomic<uint64_t> mask64{0u};
    static std::atomic<uint64_t> mask128{0u};
    const int groups = BlockPipeline ? large_projection_groups(m, n, k, scale_mode) : 0;
    const bool large = groups && pointer_aligned(output, 8);
    const bool fast = BlockPipeline && use_block_pipeline(m, n, k, scale_mode) &&
        pointer_aligned(output, 8);
    const bool head = BlockPipeline && use_decode_head(m, n, k, scale_mode) &&
        pointer_aligned(weight_scales, 16) && pointer_aligned(output, 8);
    const int act_rows = large ? 64 * groups : fast || head ? dense_box_rows(m, 64) : 64;
    CUtensorMap act_map = {};
    CUtensorMap w_map = {};
    H200Status status = h200_tensor::encode_tma_2d(
        &act_map, CU_TENSOR_MAP_DATA_TYPE_UINT8, input,
        static_cast<uint64_t>(k), static_cast<uint64_t>(m),
        static_cast<uint64_t>(k), 128u, act_rows, CU_TENSOR_MAP_SWIZZLE_128B);
    if (status != H200_OK) {
        return status;
    }
    const bool narrow = head || (fast && use_narrow_projection(m, n));
    status = h200_tensor::encode_tma_2d(
        &w_map, CU_TENSOR_MAP_DATA_TYPE_UINT8, weights,
        static_cast<uint64_t>(k), static_cast<uint64_t>(n),
        static_cast<uint64_t>(k), 128u, large ? 128u : narrow ? 32u : 64u, CU_TENSOR_MAP_SWIZZLE_128B);
    if (status != H200_OK) {
        return status;
    }
    if (large) {
        if (groups == 2) {
            return launch_block_pipeline<128, 4, 2>(act_map, w_map, output, m, n,
                activation_scales, weight_scales, num_k_tiles, stream);
        }
        return launch_block_pipeline<128, 4>(act_map, w_map, output, m, n,
            activation_scales, weight_scales, num_k_tiles, stream);
    }
    if (head) {
        CUtensorMap scale_map{};
        status = h200_tensor::encode_tma_2d(&scale_map, CU_TENSOR_MAP_DATA_TYPE_UINT8,
            weight_scales, k / 8, n, k / 8, 16u, 32u, CU_TENSOR_MAP_SWIZZLE_NONE);
        if (status != H200_OK) return status;
        static std::atomic<uint64_t> initialized{0u};
        constexpr int smem = kDenseStages * (kHeadTransfer + 16) + 1024;
        status = ensure_dense_smem(fp8_decode_head_kernel, initialized, smem);
        if (status != H200_OK) return status;
        fp8_decode_head_kernel<<<dim3(n / 32, (m + 63) / 64), 160, smem, stream>>>(
            act_map, w_map, scale_map, activation_scales, output, m);
        return last_error();
    }
    if (fast) {
        if (narrow) {
            return launch_block_pipeline<32, 4>(act_map, w_map, output, m, n,
                activation_scales, weight_scales, num_k_tiles, stream);
        }
        return launch_block_pipeline<64, 4>(act_map, w_map, output, m, n,
            activation_scales, weight_scales, num_k_tiles, stream);
    }
    const int n_tiles_256 = (n + 255) / 256;
    const int n_tiles_128 = (n + 127) / 128;
    const int m_tiles_128 = (m + 127) / 128;
    if (m > 64 && scale_mode == 0 && (n & 255) == 0 && (k & 127) == 0 &&
        n_tiles_256 >= 2 && (n_tiles_256 & 1) == 0) {
        static std::atomic<uint64_t> mask256_r{0u};
        const int smem_bytes = static_cast<int>(
            kStages256 * (kTx256Bytes + 2u * sizeof(uint64_t)) + 2u * sizeof(uint64_t) + 1024u);
        status = ensure_dense_smem(fp8_wgmma_m128n256_row_cluster2_kernel, mask256_r, smem_bytes);
        if (status != H200_OK) {
            return status;
        }
        const int n_pairs = n_tiles_256 >> 1;
        const int total_pairs = m_tiles_128 * n_pairs;
        const int grid_pairs = total_pairs < 66 ? total_pairs : 66;
        const dim3 grid(grid_pairs * 2, 1);
        fp8_wgmma_m128n256_row_cluster2_kernel<<<grid, 384, smem_bytes, stream>>>(
            act_map, w_map, output, m, n, activation_scales, weight_scales,
            num_k_tiles, m_tiles_128, n_pairs, pointer_aligned(output, 16) ? 1 : 0);
        return last_error();
    }
    if (m > 64 && n_tiles_128 >= 2 && (n_tiles_128 & 1) == 0) {
        const int smem_bytes = static_cast<int>(
            kDenseStages * (2u * kDenseTxBytes + 2u * sizeof(uint64_t)) + 1024u);
        status = ensure_dense_smem(fp8_wgmma_m128n128_cluster2_kernel, mask128, smem_bytes);
        if (status != H200_OK) {
            return status;
        }
        const dim3 grid(n_tiles_128, m_tiles_128);
        fp8_wgmma_m128n128_cluster2_kernel<<<grid, 384, smem_bytes, stream>>>(
            act_map, w_map, output, m, n, k, activation_scales, weight_scales,
            scale_mode, num_k_tiles, pointer_aligned(output, 16) ? 1 : 0);
        return last_error();
    }
    const int smem_bytes = static_cast<int>(
        kDenseStages * (kDenseTxBytes + 2u * sizeof(uint64_t)) + 1024u);
    status = ensure_dense_smem(fp8_wgmma_kernel, mask64, smem_bytes);
    if (status != H200_OK) {
        return status;
    }
    const dim3 grid((n + 63) / 64, (m + 63) / 64);
    fp8_wgmma_kernel<<<grid, 256, smem_bytes, stream>>>(
        act_map, w_map, output, m, n, k, activation_scales, weight_scales,
        scale_mode, num_k_tiles, pointer_aligned(output, 16) ? 1 : 0);
    return last_error();
}

bool valid_bf16_layout(
    const uint16_t* weights, const uint16_t* input, float* output,
    int m, int n, int k, int stride
) {
    return weights && input && output && m > 0 && m <= 65535 * 64 && n > 0 && n <= INT32_MAX - 127 &&
        k > 0 && k <= INT32_MAX - 63 && stride >= k && ((stride | k) & 7) == 0 &&
        pointer_aligned(weights, 16) && pointer_aligned(input, 16) && pointer_aligned(output, alignof(float));
}

H200Status launch_bf16_wgmma(
    const uint16_t* weights, const uint16_t* input, float* output,
    int m, int n, int k, int stride, cudaStream_t stream, bool narrow
) {
    static std::atomic<uint64_t> mask64{0u};
    static std::atomic<uint64_t> mask128{0u};
    CUtensorMap act_map = {};
    CUtensorMap w_map = {};
    const uint64_t stride_bytes = static_cast<uint64_t>(k) * sizeof(uint16_t);
    H200Status status = h200_tensor::encode_tma_2d(
        &act_map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, input,
        static_cast<uint64_t>(k), static_cast<uint64_t>(m),
        stride_bytes, 64u, narrow ? 16u : 64u, CU_TENSOR_MAP_SWIZZLE_128B);
    if (status != H200_OK) {
        return status;
    }
    status = h200_tensor::encode_tma_2d(
        &w_map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, weights,
        static_cast<uint64_t>(k), static_cast<uint64_t>(n),
        static_cast<uint64_t>(stride) * sizeof(uint16_t), 64u, 64u, CU_TENSOR_MAP_SWIZZLE_128B);
    if (status != H200_OK) {
        return status;
    }
    if (narrow) {
        static std::atomic<uint64_t> initialized{0u};
        constexpr int bytes = kNarrowBf16Stages * (kNarrowBf16TileBytes + 16) + 1024;
        status = ensure_dense_smem(narrow_tma, initialized, bytes);
        if (status != H200_OK) return status;
        narrow_tma<<<(n + 63) / 64, 160, bytes, stream>>>(w_map, act_map, output, m, n);
        return last_error();
    }
    const int n_tiles_128 = (n + 127) / 128;
    const int m_tiles_128 = (m + 127) / 128;
    if (m > 64 && n_tiles_128 >= 2 && (n_tiles_128 & 1) == 0) {
        const int smem_bytes = static_cast<int>(
            kDenseStages * (2u * kDenseTxBytes + 2u * sizeof(uint64_t)) + 1024u);
        status = ensure_dense_smem(bf16_wgmma_m128n128_cluster2_kernel, mask128, smem_bytes);
        if (status != H200_OK) {
            return status;
        }
        const dim3 grid(n_tiles_128, m_tiles_128);
        bf16_wgmma_m128n128_cluster2_kernel<<<grid, 384, smem_bytes, stream>>>(
            act_map, w_map, output, m, n, k, pointer_aligned(output, 16) ? 1 : 0);
        return last_error();
    }
    const int smem_bytes = static_cast<int>(
        kDenseStages * (kDenseTxBytes + 2u * sizeof(uint64_t)) + 1024u);
    status = ensure_dense_smem(bf16_wgmma_kernel, mask64, smem_bytes);
    if (status != H200_OK) {
        return status;
    }
    const dim3 grid((n + 63) / 64, (m + 63) / 64);
    bf16_wgmma_kernel<<<grid, 256, smem_bytes, stream>>>(
        act_map, w_map, output, m, n, k, pointer_aligned(output, 16) ? 1 : 0);
    return last_error();
}

struct DenseWorkspace {
    void* values;
    float* scales;
};

bool dense_workspace_view(void* data, size_t bytes, int m, int k, DenseWorkspace& result) {
    if (!data || !pointer_aligned(data, 16) || m < 1 || m > h200_gemm::kMoeMaxRows || k <= 0 || (k & 15)) return false;
    const size_t values = static_cast<size_t>(m) * k * (m <= 8 ? sizeof(uint16_t) : 1u);
    const size_t groups = m <= 8 ? 1u : (static_cast<size_t>(k) + 127u) / 128u;
    if (bytes < values + m * groups * sizeof(float)) return false;
    result = {data, reinterpret_cast<float*>(static_cast<uint8_t*>(data) + values)};
    return true;
}

template<bool BlockPipeline = true>
H200Status fp8_tensor_core_matmul(
    const uint8_t* weights, const float* weight_scales, int scale_mode, const uint16_t* input,
    float* output, int m, int n, int k, DenseWorkspace activation, cudaStream_t stream
) {
    const int num_k_tiles = (k + 127) / 128;
    void* quantized = activation.values;
    float* activation_scales = activation.scales;
    H200Status status;
    if (scale_mode != 0) {
        const unsigned int q_grid_y = static_cast<unsigned int>(m < 65535 ? m : 65535);
        constexpr int warps = BlockPipeline ? 4 : 1;
        fp8_quantize_act_groups_kernel<warps><<<dim3((num_k_tiles + warps - 1) / warps, q_grid_y), warps * 32, 0, stream>>>(
            input, static_cast<uint8_t*>(quantized),
            activation_scales, m, k, num_k_tiles, nullptr);
        status = last_error();
        if (status != H200_OK) {
            return status;
        }
        return launch_fp8_wgmma<BlockPipeline>(
            weights, static_cast<const uint8_t*>(quantized), output, m, n, k,
            activation_scales, weight_scales,
            scale_mode, num_k_tiles, stream);
    }
    fp8_quantize_activations_kernel<<<m, 128, 0, stream>>>(
        input, static_cast<uint8_t*>(quantized),
        activation_scales, k);
    status = last_error();
    if (status != H200_OK) {
        return status;
    }
    const bool aligned_64 = ((m & 63) == 0) && ((n & 63) == 0) && ((k & 31) == 0);
    if (aligned_64 || m < 16 || (n & 3) != 0 ||
        !pointer_aligned(weight_scales, 16) || !pointer_aligned(output, 16)) {
        return launch_fp8_wgmma<BlockPipeline>(
            weights, static_cast<const uint8_t*>(quantized), output, m, n, k,
            activation_scales, weight_scales,
            0, num_k_tiles, stream);
    }
    status = h200_gemm::matmul_fp8(
        weights, static_cast<const uint8_t*>(quantized), output, m, n, k, stream);
    if (status != H200_OK) {
        return status;
    }
    const size_t count = static_cast<size_t>(m) * n;
    const size_t items = (n & 3) == 0 ? (count >> 2) : count;
    const size_t blocks = (items + 255u) / 256u;
    if (blocks > 2147483647ull) {
        return H200_ERR_UNSUPPORTED;
    }
    fp8_scale_output_kernel<<<static_cast<unsigned int>(blocks), 256, 0, stream>>>(
        output, activation_scales, weight_scales, count, n);
    return last_error();
}

template <typename KernelT>
H200Status ensure_dense_carveout(KernelT kernel, std::atomic<uint64_t>& mask, int pct) {
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess || device < 0 || device >= 64) {
        return cudaFuncSetAttribute(
            kernel, cudaFuncAttributePreferredSharedMemoryCarveout, pct) == cudaSuccess
            ? H200_OK : H200_ERR_CUDA;
    }
    const uint64_t bit = 1ull << static_cast<uint32_t>(device);
    if ((mask.load(std::memory_order_acquire) & bit) != 0u) {
        return H200_OK;
    }
    if (cudaFuncSetAttribute(
            kernel, cudaFuncAttributePreferredSharedMemoryCarveout, pct) != cudaSuccess) {
        return H200_ERR_CUDA;
    }
    mask.fetch_or(bit, std::memory_order_release);
    return H200_OK;
}

template <int MaxM>
void launch_fp8_gemv_multi(
    const uint8_t* weights, const float* weight_scales, const uint16_t* input,
    const __half2* in_h2_global, const float* in_scales_global,
    float* output, int m, int n, int k, int col_tiles, int split_k, int use_red_add,
    int m_smem, int in_mode, int scale_mode, int grid_ctas, cudaStream_t stream
) {
    static std::atomic<uint64_t> carve_m0{0u};
    static std::atomic<uint64_t> carve_m1{0u};
    static std::atomic<uint64_t> carve_m2{0u};
    if (scale_mode == 0) {
        ensure_dense_carveout(fp8_gemv_multi_kernel<MaxM, 0>, carve_m0, 50);
        fp8_gemv_multi_kernel<MaxM, 0><<<grid_ctas, 128, m_smem, stream>>>(
            weights, weight_scales, input, in_h2_global, in_scales_global,
            output, m, n, k, col_tiles, split_k, use_red_add, in_mode);
    } else if (scale_mode == 1) {
        ensure_dense_carveout(fp8_gemv_multi_kernel<MaxM, 1>, carve_m1, 50);
        fp8_gemv_multi_kernel<MaxM, 1><<<grid_ctas, 128, m_smem, stream>>>(
            weights, weight_scales, input, in_h2_global, in_scales_global,
            output, m, n, k, col_tiles, split_k, use_red_add, in_mode);
    } else {
        ensure_dense_carveout(fp8_gemv_multi_kernel<MaxM, 2>, carve_m2, 50);
        fp8_gemv_multi_kernel<MaxM, 2><<<grid_ctas, 128, m_smem, stream>>>(
            weights, weight_scales, input, in_h2_global, in_scales_global,
            output, m, n, k, col_tiles, split_k, use_red_add, in_mode);
    }
}

}

static H200Status resolve_dense_workspace(
    void* workspace, size_t bytes, int m, int k, int scale_mode, cudaStream_t stream,
    DenseWorkspace& result
) {
    if (workspace) {
        return dense_workspace_view(workspace, bytes, m, k, result) ? H200_OK : H200_ERR_INVALID;
    }
    const size_t values = static_cast<size_t>(m) * k * (m <= 8 ? sizeof(uint16_t) : 1u);
    const size_t groups = (m <= 8 || scale_mode == 0) ? 1u : (static_cast<size_t>(k) + 127u) / 128u;
    void* scales = nullptr;
    H200Status status = h200_gemm::acquire_scratch(
        h200_gemm::ScratchSlot::Fp8ActFp8, values, stream, &result.values);
    if (status != H200_OK) return status;
    status = h200_gemm::acquire_scratch(
        h200_gemm::ScratchSlot::Fp8ActScales, m * groups * sizeof(float), stream, &scales);
    result.scales = static_cast<float*>(scales);
    return status;
}

template<int Rows = 1>
static H200Status launch_striped(
    const uint8_t* weights, const float* scales, const uint16_t* input, float* output,
    int m, int n, int k, cudaStream_t stream, void* workspace, size_t bytes
) {
    if constexpr (Rows < 8) {
        if (m > Rows) return launch_striped<Rows + 1>(
            weights, scales, input, output, m, n, k, stream, workspace, bytes);
    }
    if constexpr (Rows <= 4) {
        if (k == 1280) {
            striped_shared<Rows, 1280><<<n / 8, 128, 0, stream>>>(weights, scales, input, output, n);
            return last_error();
        }
        if (k == 1536) {
            striped_shared<Rows, 1536><<<n / 8, 128, 0, stream>>>(weights, scales, input, output, n);
            return last_error();
        }
    }
    DenseWorkspace activation{};
    H200Status status = resolve_dense_workspace(workspace, bytes, Rows, k, 1, stream, activation);
    if (status != H200_OK) return status;
    auto* packed = static_cast<__half2*>(activation.values);
    striped_pack<<<Rows, 256, 0, stream>>>(input, packed, activation.scales, k);
    status = last_error();
    if (status != H200_OK) return status;
    if constexpr (Rows == 1 || Rows >= 5) {
        if (n == kHeadOutputs) {
            striped_global<Rows, float, true><<<n / 8, 128, 0, stream>>>(
                weights, scales, input, packed, activation.scales, output, n, k);
            return last_error();
        }
    }
    striped_global<Rows><<<n / 8, 128, 0, stream>>>(
        weights, scales, input, packed, activation.scales, output, n, k);
    return last_error();
}

template<bool EnableStriped, bool EnableOrdered = true, bool EnableDecodeHead = EnableStriped>
static H200Status launch_fp8_matmul_scaled(
    const uint8_t* weights, const float* weight_scales, int scale_mode,
    const uint16_t* input, float* output, int m, int n, int k, void* stream,
    void* workspace = nullptr, size_t workspace_bytes = 0
) {
    if (!weights || !weight_scales || !input || !output || m <= 0 || n <= 0 || k <= 0 ||
        scale_mode < 0 || scale_mode > 2) {
        return H200_ERR_INVALID;
    }
    const cudaStream_t cuda_stream = static_cast<cudaStream_t>(stream);
    if (m <= 8) {
        const bool vectorized = (k & 15) == 0 && pointer_aligned(weights, 16) &&
            pointer_aligned(input, 16);
        if (vectorized) {
            const int vectors = k >> 4;
            const int col_tiles = (n + kGemvOutPerCta - 1) / kGemvOutPerCta;
            int split_k = 1;
            if (col_tiles < 132 && vectors >= 64) {
                const int candidate = vectors / 32;
                split_k = candidate < 8 ? candidate : 8;
            } else if (m > 1 && col_tiles < 396 && vectors >= 64) {
                const int target_split = (kMaxMultiCtas + col_tiles - 1) / col_tiles;
                const int vec_cap = vectors / 32;
                int cand = target_split < 4 ? target_split : 4;
                if (cand > vec_cap) {
                    cand = vec_cap;
                }
                split_k = cand > 1 ? cand : 1;
            }
            const bool ordered = EnableOrdered && ordered_fp8(m, n, k, scale_mode, split_k);
            if ((EnableStriped && use_striped_projection(m, n, k, scale_mode, split_k)) ||
                (EnableDecodeHead && use_striped_head(m, n, k, scale_mode, split_k))) {
                return launch_striped(weights, weight_scales, input, output,
                    m, n, k, cuda_stream, workspace, workspace_bytes);
            }
            const size_t act_bytes = static_cast<size_t>(m) * k * sizeof(uint16_t);
            const bool global = ordered || (m > 1 && act_bytes > 16384u);
            DenseWorkspace activation{};
            if (global) {
                const H200Status resolved = resolve_dense_workspace(
                    workspace, workspace_bytes, m, k, scale_mode, cuda_stream, activation);
                if (resolved != H200_OK) return resolved;
                auto* packed = static_cast<__half2*>(activation.values);
                if (ordered) {
                    striped_pack<<<m, 256, 0, cuda_stream>>>(input, packed, activation.scales, k);
                    const H200Status status = last_error();
                    if (status != H200_OK) return status;
                    launch_ordered(weights, weight_scales, input, packed,
                                   activation.scales, output, m, n, split_k, cuda_stream);
                    return last_error();
                }
                bf16_prescale_h2_kernel<<<m, 128, 0, cuda_stream>>>(
                    input, packed, activation.scales, k);
                const H200Status status = last_error();
                if (status != H200_OK) return status;
            }
            if constexpr (EnableOrdered) split_k = 1;
            if (split_k > 1 && cudaMemsetAsync(
                    output, 0, static_cast<size_t>(m) * n * sizeof(float), cuda_stream) != cudaSuccess) {
                return H200_ERR_CUDA;
            }
            const int use_red_add = ((n & 1) == 0 && pointer_aligned(output, 8)) ? 1 : 0;
            const int total_tasks = col_tiles * split_k;
            const int grid_ctas = total_tasks < kMaxPersistentCtas ? total_tasks : kMaxPersistentCtas;
            if (m == 1) {
                const int smem_bytes = (static_cast<size_t>(k) * sizeof(uint16_t) <= 48128u)
                    ? static_cast<int>(static_cast<size_t>(k) * sizeof(uint16_t))
                    : 0;
                const int use_smem_in = smem_bytes > 0 ? 1 : 0;
                if (scale_mode == 0) {
                    fp8_gemv_m1_fast_kernel<0><<<grid_ctas, 256, smem_bytes, cuda_stream>>>(
                        weights, weight_scales, input, output, n, k,
                        col_tiles, split_k, use_smem_in);
                } else if (scale_mode == 1) {
                    fp8_gemv_m1_fast_kernel<1><<<grid_ctas, 256, smem_bytes, cuda_stream>>>(
                        weights, weight_scales, input, output, n, k,
                        col_tiles, split_k, use_smem_in);
                } else {
                    fp8_gemv_m1_fast_kernel<2><<<grid_ctas, 256, smem_bytes, cuda_stream>>>(
                        weights, weight_scales, input, output, n, k,
                        col_tiles, split_k, use_smem_in);
                }
            } else {
                const int m_smem = global ? 0 : static_cast<int>(act_bytes);
                const int in_mode = global ? 2 : 1;
                const __half2* in_h2_global = static_cast<__half2*>(activation.values);
                const float* in_scales_global = activation.scales;
                const int multi_ctas = total_tasks < kMaxMultiCtas ? total_tasks : kMaxMultiCtas;
                static const int sm1_1col_enabled = []() {
                    const char* env = std::getenv("FLASH422B_FP8_1COL_SM1");
                    return (env && env[0] == '0' && env[1] == '\0') ? 0 : 1;
                }();
                if (EnableDecodeHead && use_decode_head(m, n, k, scale_mode)) {
                    prefill_head_kernel<true><<<dim3(n / 8, (m + kHeadRows - 1) / kHeadRows), 256, 0, cuda_stream>>>(
                        weights, weight_scales, input, in_h2_global, in_scales_global, output, m);
                } else if (m <= 4 && in_mode == 2 && scale_mode == 2 && n >= 65536) {
                    const int ctas_1c = total_tasks < kMaxPersistentCtas ? total_tasks : kMaxPersistentCtas;
                    static std::atomic<uint64_t> carve_1c2{0u};
                    ensure_dense_carveout(fp8_gemv_multi_1col_kernel<4, 2>, carve_1c2, 50);
                    fp8_gemv_multi_1col_kernel<4, 2><<<ctas_1c, 256, 0, cuda_stream>>>(
                        weights, weight_scales, input, in_h2_global, in_scales_global,
                        output, m, n, k, col_tiles, split_k);
                } else if (m <= 4 && in_mode == 2 && scale_mode == 1 && sm1_1col_enabled != 0) {
                    const int ctas_1c = total_tasks < kMaxPersistentCtas ? total_tasks : kMaxPersistentCtas;
                    static std::atomic<uint64_t> carve_1c1{0u};
                    ensure_dense_carveout(fp8_gemv_multi_1col_kernel<4, 1>, carve_1c1, 50);
                    fp8_gemv_multi_1col_kernel<4, 1><<<ctas_1c, 256, 0, cuda_stream>>>(
                        weights, weight_scales, input, in_h2_global, in_scales_global,
                        output, m, n, k, col_tiles, split_k);
                } else if (m <= 4) {
                    launch_fp8_gemv_multi<4>(
                        weights, weight_scales, input, in_h2_global, in_scales_global,
                        output, m, n, k, col_tiles, split_k, use_red_add,
                        m_smem, in_mode, scale_mode, multi_ctas, cuda_stream);
                } else if (m == 5) {
                    launch_fp8_gemv_multi<5>(
                        weights, weight_scales, input, in_h2_global, in_scales_global,
                        output, m, n, k, col_tiles, split_k, use_red_add,
                        m_smem, in_mode, scale_mode, multi_ctas, cuda_stream);
                } else if (m == 6) {
                    launch_fp8_gemv_multi<6>(
                        weights, weight_scales, input, in_h2_global, in_scales_global,
                        output, m, n, k, col_tiles, split_k, use_red_add,
                        m_smem, in_mode, scale_mode, multi_ctas, cuda_stream);
                } else {
                    launch_fp8_gemv_multi<8>(
                        weights, weight_scales, input, in_h2_global, in_scales_global,
                        output, m, n, k, col_tiles, split_k, use_red_add,
                        m_smem, in_mode, scale_mode, multi_ctas, cuda_stream);
                }
            }
        } else if (scale_mode == 0) {
            dim3 grid(n, m);
            fp8_gemv_unaligned_kernel<<<grid, 128, 0, cuda_stream>>>(
                weights, weight_scales, input, output, n, k);
        } else {
            return H200_ERR_INVALID;
        }
        return last_error();
    }
    if ((k & 15) != 0 || !pointer_aligned(weights, 16) || !pointer_aligned(input, 16)) {
        return H200_ERR_INVALID;
    }
    DenseWorkspace activation{};
    const H200Status resolved = resolve_dense_workspace(
        workspace, workspace_bytes, m, k, scale_mode, cuda_stream, activation);
    if (resolved != H200_OK) return resolved;
    return fp8_tensor_core_matmul(
        weights, weight_scales, scale_mode, input, output, m, n, k, activation, cuda_stream);
}

extern "C" H200Status h200_fp8_matmul_scaled(
    const uint8_t* weights, const float* weight_scales, int scale_mode,
    const uint16_t* input, float* output, int m, int n, int k, void* stream
) {
    return launch_fp8_matmul_scaled<true>(
        weights, weight_scales, scale_mode, input, output, m, n, k, stream);
}

extern "C" H200Status h200_fp8_matmul_scaled_workspace(
    const uint8_t* weights, const float* weight_scales, int scale_mode,
    const uint16_t* input, float* output, int m, int n, int k, void* stream,
    void* workspace, size_t workspace_bytes
) {
    if (!workspace || !workspace_bytes) return H200_ERR_INVALID;
    return launch_fp8_matmul_scaled<true>(
        weights, weight_scales, scale_mode, input, output, m, n, k, stream, workspace, workspace_bytes);
}

struct GdpStripe {
    int part;
    int n;
    int block;
    int splits = 1;
};

__device__ constexpr GdpStripe gdp_stripe(int block, bool ordered = false) {
    if (ordered) {
        if (block < 1280) return {0, 2560, block, 3};
        if (block < 1920) return {3, 1280, block - 1280, 4};
        block -= 1600;
    }
    if (block < 320) return {0, 2560, block};
    if (block < 1280) return {1, 7680, block - 320};
    if (block < 1760) return {2, 3840, block - 1280};
    return {3, 1280, block - 1760};
}

struct StripeSet {
    const uint8_t* weights[4];
    const float* scales[4];
    __nv_bfloat16* outputs[4];
};

template<int Rows>
__global__ void __launch_bounds__(128, (Rows <= 4 ? 4 : 3)) grouped_striped_gdp(
    const __grid_constant__ StripeSet set, const uint16_t* __restrict__ input,
    const __half2* __restrict__ packed, const float* __restrict__ row_scales
) {
    const auto stripe = gdp_stripe(blockIdx.x, Rows > 1);
    float row_scale[Rows];
    #pragma unroll
    for (int i = 0; i < Rows; ++i) row_scale[i] = __ldg(row_scales + i);
    striped_project(set.weights[stripe.part], set.scales[stripe.part], input, packed, row_scale,
                    set.outputs[stripe.part], stripe.n, 5632, stripe.block, stripe.splits);
}

template<int Rows = 1>
static H200Status launch_gdp_rows(
    const uint8_t* const* weights, const float* const* scales, const uint16_t* input,
    uint16_t* const* outputs, int m, DenseWorkspace activation, cudaStream_t stream
) {
    if constexpr (Rows < 8) {
        if (m > Rows) return launch_gdp_rows<Rows + 1>(
            weights, scales, input, outputs, m, activation, stream);
    }
    const auto* packed = static_cast<const __half2*>(activation.values);
    StripeSet set{};
    for (int i = 0; i < 4; ++i) {
        set.weights[i] = weights[i];
        set.scales[i] = scales[i];
        set.outputs[i] = reinterpret_cast<__nv_bfloat16*>(outputs[i]);
    }
    grouped_striped_gdp<Rows><<<(Rows == 1 ? 1920 : 3360), 128, 0, stream>>>(
        set, input, packed, activation.scales);
    return last_error();
}

struct GdpTiles {
    CUtensorMap weights[4];
    const float* scales[4];
    uint16_t* outputs[4];
};

template<int Width, int Groups>
__global__ void __launch_bounds__(128 * Groups + 32) grouped_gdp_tiles(
    __grid_constant__ const CUtensorMap input, __grid_constant__ const GdpTiles set,
    const float* input_scales, int m
) {
    const auto stripe = gdp_stripe(blockIdx.x * (Width / 8));
    block_fp8_product<Width, kDenseStages, uint16_t, Groups>(
        input, set.weights[stripe.part], set.outputs[stripe.part], m, stripe.n,
        input_scales, set.scales[stripe.part], 5632 / 128,
        static_cast<int>(blockIdx.y) * 64 * Groups, stripe.block * 8);
}

template<int Width, int Groups>
static H200Status launch_gdp_tiles(
    const uint8_t* const* weights, const float* const* scales, const uint8_t* packed,
    const float* factors, uint16_t* const* outputs, const int* widths, int m, cudaStream_t stream
) {
    constexpr int k = 5632;
    constexpr int height = 64 * Groups;
    CUtensorMap input{};
    H200Status status = h200_tensor::encode_tma_2d(&input, CU_TENSOR_MAP_DATA_TYPE_UINT8,
        packed, k, m, k, 128, dense_box_rows(m, height), CU_TENSOR_MAP_SWIZZLE_128B);
    if (status != H200_OK) return status;
    GdpTiles set{};
    for (int i = 0; i < 4; ++i) {
        status = h200_tensor::encode_tma_2d(&set.weights[i], CU_TENSOR_MAP_DATA_TYPE_UINT8,
            weights[i], k, widths[i], k, 128, Width, CU_TENSOR_MAP_SWIZZLE_128B);
        if (status != H200_OK) return status;
        set.scales[i] = scales[i];
        set.outputs[i] = outputs[i];
    }
    static std::atomic<uint64_t> initialized{0u};
    constexpr int smem = kBlockFp8Bytes<Width, kDenseStages, Groups>;
    status = ensure_dense_smem(grouped_gdp_tiles<Width, Groups>, initialized, smem);
    if (status != H200_OK) return status;
    const dim3 grid(15360 / Width, (m + height - 1) / height);
    grouped_gdp_tiles<Width, Groups><<<grid, 128 * Groups + 32, smem, stream>>>(input, set, factors, m);
    return last_error();
}

extern "C" H200Status h200_fp8_gdp_project(
    const uint8_t* const* weights, const float* const* scales, const uint16_t* input,
    uint16_t* const* outputs, int m, void* stream, void* workspace, size_t bytes
) {
    constexpr int k = 5632;
    constexpr int widths[] = {2560, 7680, 3840, 1280};
    DenseWorkspace activation{};
    if (!weights || !scales || !input || !outputs || m < 1 || m > h200_gemm::kMoeMaxRows ||
        !pointer_aligned(input, 16) || !dense_workspace_view(workspace, bytes, m, k, activation)) {
        return H200_ERR_INVALID;
    }
    for (int i = 0; i < 4; ++i) {
        if (!weights[i] || !scales[i] || !outputs[i] || !pointer_aligned(weights[i], 16) ||
            !pointer_aligned(scales[i], 4) || !pointer_aligned(outputs[i], 8)) {
            return H200_ERR_INVALID;
        }
    }
    const auto cuda_stream = static_cast<cudaStream_t>(stream);
    if (m <= 8) {
        striped_pack<<<m, 256, 0, cuda_stream>>>(
            input, static_cast<__half2*>(activation.values), activation.scales, k);
        const H200Status status = last_error();
        if (status != H200_OK) return status;
        return launch_gdp_rows(weights, scales, input, outputs, m, activation, cuda_stream);
    }
    constexpr int tiles = k / 128;
    auto* packed = static_cast<uint8_t*>(activation.values);
    fp8_quantize_act_groups_kernel<4><<<dim3((tiles + 3) / 4, m), 128, 0, cuda_stream>>>(
        input, packed, activation.scales, m, k, tiles, nullptr);
    H200Status status = last_error();
    if (status != H200_OK) return status;
    if (m > 256) {
        return launch_gdp_tiles<128, 2>(weights, scales, packed, activation.scales, outputs, widths, m, cuda_stream);
    }
    return launch_gdp_tiles<64, 1>(weights, scales, packed, activation.scales, outputs, widths, m, cuda_stream);
}

struct InputStripe {
    int part;
    int n;
    int offset;
};

__device__ constexpr InputStripe input_stripe(bool pair, int col) {
    if (pair) {
        if (col < 1536) return {0, 1536, col};
        return {1, 3584, col - 1536};
    }
    if (col < 4096) return {0, 4096, col};
    if (col < 4352) return {1, 256, col - 4096};
    return {2, 256, col - 4352};
}

struct InputTiles {
    CUtensorMap input[2];
    CUtensorMap weights[3];
    const float *scales[3];
    float *outputs[3];
};

template<int Width, int Groups>
__global__ void __launch_bounds__(128 * Groups + 32) grouped_input_tiles(
    __grid_constant__ const InputTiles set, const float* input_scales, int m
) {
    const bool pair = !set.outputs[2];
    const auto stripe = input_stripe(pair, static_cast<int>(blockIdx.x) * Width);
    const int which = pair ? stripe.part : 0;
    constexpr int tiles = 5632 / 128;
    block_fp8_product<Width, kDenseStages, float, Groups>(
        set.input[which], set.weights[stripe.part], set.outputs[stripe.part], m, stripe.n,
        input_scales + which * m * tiles, set.scales[stripe.part], tiles,
        static_cast<int>(blockIdx.y) * 64 * Groups, stripe.offset);
}

template<int Width, int Groups>
static H200Status launch_input_tiles(
    const uint8_t* const* weights, const float* const* scales, DenseWorkspace activation,
    float* const* outputs, int count, int m, cudaStream_t stream
) {
    constexpr int k = 5632;
    constexpr int height = 64 * Groups;
    InputTiles set{};
    const bool pair = count == 2;
    const int widths[] = {pair ? 1536 : 4096, pair ? 3584 : 256, 256};
    for (int i = 0; i < (pair ? 2 : 1); ++i) {
        const auto* packed = static_cast<const uint8_t*>(activation.values) + i * m * k;
        const auto status = h200_tensor::encode_tma_2d(&set.input[i], CU_TENSOR_MAP_DATA_TYPE_UINT8,
            packed, k, m, k, 128, dense_box_rows(m, height), CU_TENSOR_MAP_SWIZZLE_128B);
        if (status != H200_OK) return status;
    }
    for (int i = 0; i < count; ++i) {
        const auto status = h200_tensor::encode_tma_2d(&set.weights[i], CU_TENSOR_MAP_DATA_TYPE_UINT8,
            weights[i], k, widths[i], k, 128, Width, CU_TENSOR_MAP_SWIZZLE_128B);
        if (status != H200_OK) return status;
        set.scales[i] = scales[i];
        set.outputs[i] = outputs[i];
    }
    static std::atomic<uint64_t> initialized{0u};
    constexpr int smem = kBlockFp8Bytes<Width, kDenseStages, Groups>;
    const auto status = ensure_dense_smem(grouped_input_tiles<Width, Groups>, initialized, smem);
    if (status != H200_OK) return status;
    const dim3 grid((pair ? 5120 : 4608) / Width, (m + height - 1) / height);
    grouped_input_tiles<Width, Groups><<<grid, 128 * Groups + 32, smem, stream>>>(set, activation.scales, m);
    return last_error();
}

extern "C" H200Status h200_fp8_grouped_inputs(
    const uint8_t* const* weights, const float* const* scales, const uint16_t* input, const uint16_t* other,
    float* const* outputs, int count, int m, void* stream, void* workspace, size_t bytes
) {
    constexpr int k = 5632;
    const int inputs = count == 2 ? 2 : 1;
    DenseWorkspace activation{};
    if (!weights || !scales || !input || !outputs || (count != 2 && count != 3) ||
        (other != nullptr) != (count == 2) || m < 9 || m > h200_gemm::kMoeMaxRows ||
        !pointer_aligned(input, 16) || (other && !pointer_aligned(other, 16)) ||
        !dense_workspace_view(workspace, bytes, m, k * inputs, activation)) return H200_ERR_INVALID;
    for (int i = 0; i < count; ++i) {
        if (!weights[i] || !scales[i] || !outputs[i] || !pointer_aligned(weights[i], 16) ||
            !pointer_aligned(scales[i], 4) || !pointer_aligned(outputs[i], 8)) return H200_ERR_INVALID;
    }
    const auto cuda_stream = static_cast<cudaStream_t>(stream);
    fp8_quantize_act_groups_kernel<4><<<dim3(11, m, inputs), 128, 0, cuda_stream>>>(
        input, static_cast<uint8_t*>(activation.values), activation.scales, m, k, k / 128, other);
    const auto status = last_error();
    if (status != H200_OK) return status;
    if (m <= 64) return launch_input_tiles<32, 1>(weights, scales, activation, outputs, count, m, cuda_stream);
    if (m <= 256) return launch_input_tiles<64, 1>(weights, scales, activation, outputs, count, m, cuda_stream);
    return launch_input_tiles<128, 2>(weights, scales, activation, outputs, count, m, cuda_stream);
}

extern "C" H200Status h200_fp8_matmul_from_blocks(
    const uint8_t* weights, const float* weight_scales, float* output, int m, int n, int k,
    void* stream, void* workspace, size_t bytes
) {
    DenseWorkspace blocks{};
    if (!weights || !weight_scales || !output || m <= 8 || n <= 0 || (k & 127) ||
        !pointer_aligned(weights, 16) || !dense_workspace_view(workspace, bytes, m, k, blocks)) {
        return H200_ERR_INVALID;
    }
    return launch_fp8_wgmma<true>(
        weights, static_cast<const uint8_t*>(blocks.values), output, m, n, k, blocks.scales,
        weight_scales, 1, k / 128, static_cast<cudaStream_t>(stream));
}

template<bool EnableOrdered>
static H200Status launch_bf16_lm_head(
    const uint16_t* weights, const uint16_t* input, float* logits,
    int m, int vocab, int hidden, void* stream
) {
    if (!valid_bf16_layout(weights, input, logits, m, vocab, hidden, hidden)) {
        return H200_ERR_INVALID;
    }
    const cudaStream_t cuda_stream = static_cast<cudaStream_t>(stream);
    if (m <= 8) {
        const int vectors = hidden >> 3;
        const int col_tiles = (vocab + kGemvOutPerCta - 1) / kGemvOutPerCta;
        int split_k = 1;
        if (col_tiles < 132 && vectors >= 64) {
            const int candidate = vectors / 32;
            split_k = candidate < 8 ? candidate : 8;
        }
        if (EnableOrdered && ordered_bf16(m, vocab, hidden, split_k)) {
            launch_ordered(weights, nullptr, input, nullptr, nullptr, logits, m, vocab, split_k, cuda_stream);
            return last_error();
        }
        if constexpr (EnableOrdered) split_k = 1;
        if (split_k > 1 && cudaMemsetAsync(
                logits, 0, static_cast<size_t>(m) * vocab * sizeof(float), cuda_stream) != cudaSuccess) {
            return H200_ERR_CUDA;
        }
        const int use_red_add = ((vocab & 1) == 0 && pointer_aligned(logits, 8)) ? 1 : 0;
        const int total_tasks = col_tiles * split_k;
        const int grid_ctas = total_tasks < kMaxPersistentCtas ? total_tasks : kMaxPersistentCtas;
        if (m == 1) {
            bf16_gemv_multi_kernel<1><<<grid_ctas, 128, 0, cuda_stream>>>(
                weights, input, logits, m, vocab, hidden, col_tiles, split_k, use_red_add);
        } else if (m <= 4) {
            bf16_gemv_multi_kernel<4><<<grid_ctas, 128, 0, cuda_stream>>>(
                weights, input, logits, m, vocab, hidden, col_tiles, split_k, use_red_add);
        } else {
            bf16_gemv_multi_kernel<8><<<grid_ctas, 128, 0, cuda_stream>>>(
                weights, input, logits, m, vocab, hidden, col_tiles, split_k, use_red_add);
        }
        return last_error();
    }
    return launch_bf16_wgmma(weights, input, logits, m, vocab, hidden, hidden, cuda_stream,
        EnableOrdered && use_narrow_bf16(m, vocab, hidden));
}

extern "C" H200Status h200_bf16_strided(
    const uint16_t* weights, const uint16_t* input, float* logits,
    int m, int vocab, int hidden, int stride, cudaStream_t stream
) {
    if (m < 16 || !valid_bf16_layout(weights, input, logits, m, vocab, hidden, stride)) {
        return H200_ERR_INVALID;
    }
    return launch_bf16_wgmma(weights, input, logits, m, vocab, hidden, stride, stream, false);
}

extern "C" H200Status h200_bf16_lm_head(
    const uint16_t* weights, const uint16_t* input, float* logits,
    int m, int vocab, int hidden, void* stream
) {
    return launch_bf16_lm_head<true>(weights, input, logits, m, vocab, hidden, stream);
}

namespace {
template<bool Decode>
__global__ void __launch_bounds__(256, 3) prefill_head_kernel(
        const uint8_t *weights, const float *scales, const uint16_t *hidden,
        const __half2 *packed, const float *factors, float *logits, int rows) {
    constexpr int k = kHeadInputs;
    constexpr int n = kHeadOutputs;
    const int base = blockIdx.y * kHeadRows;
    const int active = min(rows - base, kHeadRows);
    const int lane = threadIdx.x & 31;
    const int col = blockIdx.x * 8 + (threadIdx.x >> 5);
    const uint8_t *w = weights + static_cast<size_t>(col) * k;
    const float *s = scales + static_cast<size_t>(col) * (k / 32);
    const bool all = head_prescaled<Decode>(factors, rows, base, active);
    packed += base * (k / 2);
    factors += base;
    logits += base * n;
    if (all) {
        float acc[kHeadRows] = {};
        #pragma unroll 2
        for (int v = lane; v < k / 16; v += 32) {
            const uint4 weight = h200_ld_l2_256b_evict_first_u4(w + v * 16);
            const float scale = __uint_as_float(h200_ld_l2_256b_evict_first_u32(s + (v >> 1)));
            fp8_gemv_1col_accum_vec<kHeadRows, 2>(weight, packed, k / 2, v, active, scale, acc);
        }
        #pragma unroll
        for (int row = 0; row < kHeadRows; ++row) {
            if (row < active) {
                const float sum = h200_warp_reduce_sum(acc[row] * factors[row]);
                if (lane == 0) logits[row * n + col] = sum;
            }
        }
    } else {
        #pragma unroll 1
        for (int row = 0; row < active; ++row) {
            float acc[1] = {};
            const float factor = Decode ? 0.f : factors[row];
            #pragma unroll 1
            for (int v = lane; v < k / 16; v += 32) {
                const uint4 weight = h200_ld_l2_256b_evict_first_u4(w + v * 16);
                const float scale = __uint_as_float(h200_ld_l2_256b_evict_first_u32(s + (v >> 1)));
                if (factor > 0.f) {
                    fp8_gemv_1col_accum_vec<1, 2>(weight, packed + row * (k / 2), k / 2, v, 1, scale, acc);
                } else {
                    fp8_gemv_compute_vec_f32<1, 2>(weight, hidden + (base + row) * k + v * 16, scale, acc[0]);
                }
            }
            const float sum = h200_warp_reduce_sum(factor > 0.f ? acc[0] * factor : acc[0]);
            if (lane == 0) logits[row * n + col] = sum;
        }
    }
}
}

extern "C" H200Status h200_fp8_prefill_head(const uint8_t *weights, const float *scales,
        const uint16_t *hidden, float *logits, int rows, void *stream,
        void *workspace, size_t bytes) {
    if (!weights || !scales || !hidden || !logits || rows < 2 || rows > 32 ||
        !workspace || !pointer_aligned(workspace, 16) || !pointer_aligned(weights, 16) ||
        !pointer_aligned(hidden, 16) || bytes < rows * (kHeadInputs * sizeof(uint16_t) + sizeof(float))) {
        return H200_ERR_INVALID;
    }
    auto active = static_cast<cudaStream_t>(stream);
    auto *packed = static_cast<__half2 *>(workspace);
    auto *factors = reinterpret_cast<float *>(packed + rows * (kHeadInputs / 2));
    bf16_prescale_h2_kernel<<<rows, 128, 0, active>>>(hidden, packed, factors, kHeadInputs);
    const H200Status status = last_error();
    if (status != H200_OK) return status;
    const dim3 grid(kHeadOutputs / 8, (rows + kHeadRows - 1) / kHeadRows);
    prefill_head_kernel<false><<<grid, 256, 0, active>>>(weights, scales, hidden, packed, factors, logits, rows);
    return last_error();
}
