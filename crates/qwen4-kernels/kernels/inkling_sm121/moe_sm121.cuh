#pragma once

#include "common_sm121.cuh"

__device__ __forceinline__ float moe_softcap_swiglu(float g, float u) {
    return softcap(g, 4.0f) * sigmoid_f(g) * softcap(u, 25.0f);
}

__device__ __forceinline__ float nvfp4_dot32(
    uint4 raw, const __nv_bfloat16* __restrict__ xb, float2 sc
) {
    const uint32_t cw[4] = {raw.x, raw.y, raw.z, raw.w};
    float g0 = 0.0f, g1 = 0.0f;
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        #pragma unroll
        for (int q = 0; q < 2; ++q) {
            uint4 xr = *reinterpret_cast<const uint4*>(xb + half * 16 + q * 8);
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xr);
            float acc = (half == 0) ? g0 : g1;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int bj = half * 8 + q * 4 + j;
                uint8_t wb = (uint8_t)((cw[bj >> 2] >> (8 * (bj & 3))) & 0xFFu);
                float2 w = e2m1x2_to_f2(wb);
                float2 a = bf162_to_f2(xp[j]);
                acc = fmaf(w.x, a.x, fmaf(w.y, a.y, acc));
            }
            if (half == 0) g0 = acc; else g1 = acc;
        }
    }
    return fmaf(g0, sc.x, g1 * sc.y);
}

__device__ __forceinline__ float mxfp8_dot16(
    const uint8_t* __restrict__ wbytes, const __nv_bfloat16* __restrict__ xb, float scale
) {
    uint4 xr0 = *reinterpret_cast<const uint4*>(xb);
    uint4 xr1 = *reinterpret_cast<const uint4*>(xb + 8);
    const __nv_bfloat162* x0 = reinterpret_cast<const __nv_bfloat162*>(&xr0);
    const __nv_bfloat162* x1 = reinterpret_cast<const __nv_bfloat162*>(&xr1);
    float acc = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 w = fp8x2_to_f2((uint16_t)(wbytes[2 * j] | (wbytes[2 * j + 1] << 8)));
        float2 a = bf162_to_f2(x0[j]);
        acc = fmaf(w.x, a.x, fmaf(w.y, a.y, acc));
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 w = fp8x2_to_f2((uint16_t)(wbytes[8 + 2 * j] | (wbytes[9 + 2 * j] << 8)));
        float2 a = bf162_to_f2(x1[j]);
        acc = fmaf(w.x, a.x, fmaf(w.y, a.y, acc));
    }
    return acc * scale;
}

extern "C" __global__ __launch_bounds__(256) void inkling_moe_router_top8(
    const __nv_bfloat16* __restrict__ W_gate,
    const float* __restrict__ bias,
    const __nv_bfloat16* __restrict__ x,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_w,
    int M
) {
    const int tok = blockIdx.x;
    if (tok >= M) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    __shared__ float s_sig[128];
    __shared__ uint8_t s_used[128];
    if (tid < 128) s_used[tid] = 0;

    const __nv_bfloat16* xrow = x + (size_t)tok * INK_D;
    const int k_vec = INK_D >> 3;
    for (int r = warp; r < INK_EXPERTS; r += 8) {
        const uint4* w_row = reinterpret_cast<const uint4*>(W_gate + (size_t)r * INK_D);
        float acc = 0.0f;
        for (int i = lane; i < k_vec; i += 32) {
            uint4 raw = w_row[i];
            const __nv_bfloat162* bf2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
            uint4 xr = *reinterpret_cast<const uint4*>(xrow + (i << 3));
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xr);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 w = bf162_to_f2(bf2[j]);
                float2 a = bf162_to_f2(xp[j]);
                acc = fmaf(w.x, a.x, fmaf(w.y, a.y, acc));
            }
        }
        float tot = warp_reduce_sum(acc);
        if (lane == 0) s_sig[r] = sigmoid_f(tot);
    }
    __syncthreads();
    if (tid == 0) {
        int32_t pick[8];
        float psig[8];
        float sum = 0.0f;
        for (int k = 0; k < 8; ++k) {
            float best = -3.402823466e+38f;
            int32_t bi = 0;
            for (int i = 0; i < INK_EXPERTS; ++i) {
                if (s_used[i]) continue;
                float v = s_sig[i] + ((bias != nullptr) ? bias[i] : 0.0f);
                if (v > best) { best = v; bi = i; }
            }
            s_used[bi] = 1;
            pick[k] = bi;
            psig[k] = s_sig[bi];
            sum += s_sig[bi];
        }
        float inv = 8.0f / (sum + 1e-20f);
        for (int k = 0; k < 8; ++k) {
            out_ids[(size_t)tok * 8 + k] = pick[k];
            out_w[(size_t)tok * 8 + k] = psig[k] * inv;
        }
    }
}

extern "C" __global__ __launch_bounds__(128) void inkling_moe_nvfp4_gate_up_w4a16(
    const uint8_t* __restrict__ gate_u8, const uint8_t* __restrict__ gate_sc,
    const float* __restrict__ gate_ts,
    const uint8_t* __restrict__ up_u8, const uint8_t* __restrict__ up_sc,
    const float* __restrict__ up_ts,
    const int32_t* __restrict__ ids,
    const __nv_bfloat16* __restrict__ X,
    __nv_bfloat16* __restrict__ mid,
    int M
) {
    const int slot = blockIdx.y;
    const int tok = blockIdx.z;
    if (tok >= M) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= INK_INTER) return;
    const int e = ids[(size_t)tok * 8 + slot];

    const size_t row_off_u8 = ((size_t)e * INK_INTER + row) * (INK_D >> 1);
    const size_t row_off_sc = ((size_t)e * INK_INTER + row) * (INK_D >> 4);
    const uint4* g_ptr = reinterpret_cast<const uint4*>(gate_u8 + row_off_u8);
    const uint16_t* gs_ptr = reinterpret_cast<const uint16_t*>(gate_sc + row_off_sc);
    const uint4* u_ptr = reinterpret_cast<const uint4*>(up_u8 + row_off_u8);
    const uint16_t* us_ptr = reinterpret_cast<const uint16_t*>(up_sc + row_off_sc);
    const __nv_bfloat16* xrow = X + (size_t)tok * INK_D;

    float g_acc = 0.0f, u_acc = 0.0f;
    const int k_vec = INK_D >> 5;
    for (int i = lane; i < k_vec; i += 32) {
        uint4 gr = ld_cs_u4(g_ptr + i);
        uint4 ur = ld_cs_u4(u_ptr + i);
        float2 gs = fp8x2_to_f2(gs_ptr[i]);
        float2 us = fp8x2_to_f2(us_ptr[i]);
        const __nv_bfloat16* xb = xrow + (i << 5);
        g_acc += nvfp4_dot32(gr, xb, gs);
        u_acc += nvfp4_dot32(ur, xb, us);
    }
    float g = warp_reduce_sum_all(g_acc) * ((gate_ts != nullptr) ? gate_ts[e] : 1.0f);
    float u = warp_reduce_sum_all(u_acc) * ((up_ts != nullptr) ? up_ts[e] : 1.0f);
    if (lane == 0) {
        mid[(((size_t)tok * 8) + slot) * INK_INTER + row] =
            f32_to_bf16(moe_softcap_swiglu(g, u));
    }
}

extern "C" __global__ __launch_bounds__(128) void inkling_moe_nvfp4_decode_w4a16(
    const uint8_t* __restrict__ down_u8, const uint8_t* __restrict__ down_sc,
    const float* __restrict__ down_ts,
    const int32_t* __restrict__ ids,
    const float* __restrict__ weights,
    const __nv_bfloat16* __restrict__ mid,
    __nv_bfloat16* __restrict__ out,
    int M
) {
    const int tok = blockIdx.y;
    if (tok >= M) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= INK_D) return;

    float total = 0.0f;
    const int k_vec = INK_INTER >> 5;
    #pragma unroll
    for (int slot = 0; slot < 8; ++slot) {
        const int e = ids[(size_t)tok * 8 + slot];
        const float rw = weights[(size_t)tok * 8 + slot] * ((down_ts != nullptr) ? down_ts[e] : 1.0f);
        const size_t row_off_u8 = ((size_t)e * INK_D + row) * (INK_INTER >> 1);
        const size_t row_off_sc = ((size_t)e * INK_D + row) * (INK_INTER >> 4);
        const uint4* d_ptr = reinterpret_cast<const uint4*>(down_u8 + row_off_u8);
        const uint16_t* ds_ptr = reinterpret_cast<const uint16_t*>(down_sc + row_off_sc);
        const __nv_bfloat16* arow = mid + (((size_t)tok * 8) + slot) * INK_INTER;
        float part = 0.0f;
        for (int i = lane; i < k_vec; i += 32) {
            uint4 dr = ld_cs_u4(d_ptr + i);
            float2 ds = fp8x2_to_f2(ds_ptr[i]);
            part += nvfp4_dot32(dr, arow + (i << 5), ds);
        }
        total = fmaf(part, rw, total);
    }
    float sum = warp_reduce_sum(total);
    if (lane == 0) out[(size_t)tok * INK_D + row] = f32_to_bf16(sum);
}

extern "C" __global__ __launch_bounds__(128) void inkling_moe_nvfp4_grouped_batched(
    const uint8_t* __restrict__ gate_u8, const uint8_t* __restrict__ gate_sc,
    const float* __restrict__ gate_ts,
    const uint8_t* __restrict__ up_u8, const uint8_t* __restrict__ up_sc,
    const float* __restrict__ up_ts,
    const int32_t* __restrict__ sorted_tokens,
    const int32_t* __restrict__ offsets,
    const __nv_bfloat16* __restrict__ X,
    __nv_bfloat16* __restrict__ mid_sorted
) {
    const int e = blockIdx.x / 288;
    const int rb = blockIdx.x % 288;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = rb * 4 + warp;
    if (row >= INK_INTER) return;
    const int a0 = offsets[e];
    const int a1 = offsets[e + 1];
    const size_t row_off_u8 = ((size_t)e * INK_INTER + row) * (INK_D >> 1);
    const size_t row_off_sc = ((size_t)e * INK_INTER + row) * (INK_D >> 4);
    const uint4* g_ptr = reinterpret_cast<const uint4*>(gate_u8 + row_off_u8);
    const uint16_t* gs_ptr = reinterpret_cast<const uint16_t*>(gate_sc + row_off_sc);
    const uint4* u_ptr = reinterpret_cast<const uint4*>(up_u8 + row_off_u8);
    const uint16_t* us_ptr = reinterpret_cast<const uint16_t*>(up_sc + row_off_sc);
    const int k_vec = INK_D >> 5;
    const float gts = (gate_ts != nullptr) ? gate_ts[e] : 1.0f;
    const float uts = (up_ts != nullptr) ? up_ts[e] : 1.0f;
    __shared__ float s_gate[4][4];
    for (int cs = a0; cs < a1; cs += 4) {
        const int tile = min(4, a1 - cs);
        float gacc[8];
        #pragma unroll
        for (int bi = 0; bi < 8; ++bi) gacc[bi] = 0.0f;
        for (int i = lane; i < k_vec; i += 32) {
            uint4 gr = ld_cs_u4(g_ptr + i);
            float2 gs = fp8x2_to_f2(gs_ptr[i]);
            #pragma unroll
            for (int bi = 0; bi < 8; ++bi) { if (bi >= tile) continue;
                int tok = sorted_tokens[cs + bi];
                gacc[bi] += nvfp4_dot32(gr, X + (size_t)tok * INK_D + (i << 5), gs);
            }
        }
        #pragma unroll
        for (int bi = 0; bi < 8; ++bi) { if (bi >= tile) continue;
            float g = warp_reduce_sum_all(gacc[bi]) * gts;
            if (lane == 0) s_gate[warp][bi] = g;
        }
        __syncwarp();
        float uacc[8];
        #pragma unroll
        for (int bi = 0; bi < 8; ++bi) uacc[bi] = 0.0f;
        for (int i = lane; i < k_vec; i += 32) {
            uint4 ur = ld_cs_u4(u_ptr + i);
            float2 us = fp8x2_to_f2(us_ptr[i]);
            #pragma unroll
            for (int bi = 0; bi < 8; ++bi) { if (bi >= tile) continue;
                int tok = sorted_tokens[cs + bi];
                uacc[bi] += nvfp4_dot32(ur, X + (size_t)tok * INK_D + (i << 5), us);
            }
        }
        #pragma unroll
        for (int bi = 0; bi < 8; ++bi) { if (bi >= tile) continue;
            float u = warp_reduce_sum_all(uacc[bi]) * uts;
            if (lane == 0) {
                mid_sorted[((size_t)(cs + bi)) * INK_INTER + row] =
                    f32_to_bf16(moe_softcap_swiglu(s_gate[warp][bi], u));
            }
        }
        __syncwarp();
    }
}

extern "C" __global__ __launch_bounds__(128) void inkling_moe_nvfp4_grouped_down(
    const uint8_t* __restrict__ down_u8, const uint8_t* __restrict__ down_sc,
    const float* __restrict__ down_ts,
    const int32_t* __restrict__ sorted_tokens,
    const int32_t* __restrict__ offsets,
    const float* __restrict__ weights_sorted,
    const __nv_bfloat16* __restrict__ mid_sorted,
    float* __restrict__ out_f32
) {
    const int e = blockIdx.x / 576;
    const int rb = blockIdx.x % 576;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = rb * 4 + warp;
    if (row >= INK_D) return;
    const int a0 = offsets[e];
    const int a1 = offsets[e + 1];
    const size_t row_off_u8 = ((size_t)e * INK_D + row) * (INK_INTER >> 1);
    const size_t row_off_sc = ((size_t)e * INK_D + row) * (INK_INTER >> 4);
    const uint4* d_ptr = reinterpret_cast<const uint4*>(down_u8 + row_off_u8);
    const uint16_t* ds_ptr = reinterpret_cast<const uint16_t*>(down_sc + row_off_sc);
    const int k_vec = INK_INTER >> 5;
    const float ts = (down_ts != nullptr) ? down_ts[e] : 1.0f;
    for (int cs = a0; cs < a1; cs += 4) {
        const int tile = min(4, a1 - cs);
        float acc[4];
        #pragma unroll
        for (int bi = 0; bi < 4; ++bi) acc[bi] = 0.0f;
        for (int i = lane; i < k_vec; i += 32) {
            uint4 dr = ld_cs_u4(d_ptr + i);
            float2 ds = fp8x2_to_f2(ds_ptr[i]);
            #pragma unroll
            for (int bi = 0; bi < 4; ++bi) { if (bi >= tile) continue;
                const __nv_bfloat16* arow =
                    mid_sorted + (size_t)(cs + bi) * INK_INTER + (i << 5);
                acc[bi] += nvfp4_dot32(dr, arow, ds);
            }
        }
        #pragma unroll
            for (int bi = 0; bi < 4; ++bi) { if (bi >= tile) continue;
            float tot = warp_reduce_sum(acc[bi]) * ts * weights_sorted[cs + bi];
            if (lane == 0) {
                int tok = sorted_tokens[cs + bi];
                atomicAdd(out_f32 + (size_t)tok * INK_D + row, tot);
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128) void inkling_moe_mxfp8_gate_up_w8a16(
    const uint8_t* __restrict__ gate_u8, const uint8_t* __restrict__ gate_sc,
    const float* __restrict__ gate_ts,
    const uint8_t* __restrict__ up_u8, const uint8_t* __restrict__ up_sc,
    const float* __restrict__ up_ts,
    const int32_t* __restrict__ ids,
    const __nv_bfloat16* __restrict__ X,
    __nv_bfloat16* __restrict__ mid,
    int M
) {
    const int slot = blockIdx.y;
    const int tok = blockIdx.z;
    if (tok >= M) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= INK_INTER) return;
    const int e = ids[(size_t)tok * 8 + slot];
    const size_t row_off_u8 = ((size_t)e * INK_INTER + row) * INK_D;
    const size_t row_off_sc = ((size_t)e * INK_INTER + row) * (INK_D >> 5);
    const uint4* g_ptr = reinterpret_cast<const uint4*>(gate_u8 + row_off_u8);
    const uint8_t* gs_ptr = gate_sc + row_off_sc;
    const uint4* u_ptr = reinterpret_cast<const uint4*>(up_u8 + row_off_u8);
    const uint8_t* us_ptr = up_sc + row_off_sc;
    const __nv_bfloat16* xrow = X + (size_t)tok * INK_D;
    float g_acc = 0.0f, u_acc = 0.0f;
    const int k_vec = INK_D >> 4;
    for (int i = lane; i < k_vec; i += 32) {
        uint4 gr = ld_cs_u4(g_ptr + i);
        uint4 ur = ld_cs_u4(u_ptr + i);
        float gsc = ue8m0_to_f32(gs_ptr[i >> 1]);
        float usc = ue8m0_to_f32(us_ptr[i >> 1]);
        const __nv_bfloat16* xb = xrow + (i << 4);
        g_acc += mxfp8_dot16(reinterpret_cast<const uint8_t*>(&gr), xb, gsc);
        u_acc += mxfp8_dot16(reinterpret_cast<const uint8_t*>(&ur), xb, usc);
    }
    float gts = (gate_ts != nullptr) ? gate_ts[e] : 1.0f;
    float uts = (up_ts != nullptr) ? up_ts[e] : 1.0f;
    float g = warp_reduce_sum_all(g_acc) * gts;
    float u = warp_reduce_sum_all(u_acc) * uts;
    if (lane == 0) {
        mid[(((size_t)tok * 8) + slot) * INK_INTER + row] =
            f32_to_bf16(moe_softcap_swiglu(g, u));
    }
}

extern "C" __global__ __launch_bounds__(128) void inkling_moe_mxfp8_decode_w8a16(
    const uint8_t* __restrict__ down_u8, const uint8_t* __restrict__ down_sc,
    const float* __restrict__ down_ts,
    const int32_t* __restrict__ ids,
    const float* __restrict__ weights,
    const __nv_bfloat16* __restrict__ mid,
    __nv_bfloat16* __restrict__ out,
    int M
) {
    const int tok = blockIdx.y;
    if (tok >= M) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= INK_D) return;
    float total = 0.0f;
    const int k_vec = INK_INTER >> 4;
    #pragma unroll
    for (int slot = 0; slot < 8; ++slot) {
        const int e = ids[(size_t)tok * 8 + slot];
        const float dts = (down_ts != nullptr) ? down_ts[e] : 1.0f;
        const float rw = weights[(size_t)tok * 8 + slot] * dts;
        const size_t row_off_u8 = ((size_t)e * INK_D + row) * INK_INTER;
        const size_t row_off_sc = ((size_t)e * INK_D + row) * (INK_INTER >> 5);
        const uint4* d_ptr = reinterpret_cast<const uint4*>(down_u8 + row_off_u8);
        const uint8_t* ds_ptr = down_sc + row_off_sc;
        const __nv_bfloat16* arow = mid + (((size_t)tok * 8) + slot) * INK_INTER;
        float part = 0.0f;
        for (int i = lane; i < k_vec; i += 32) {
            uint4 dr = ld_cs_u4(d_ptr + i);
            float dsc = ue8m0_to_f32(ds_ptr[i >> 1]);
            part += mxfp8_dot16(reinterpret_cast<const uint8_t*>(&dr), arow + (i << 4), dsc);
        }
        total = fmaf(part, rw, total);
    }
    float sum = warp_reduce_sum(total);
    if (lane == 0) out[(size_t)tok * INK_D + row] = f32_to_bf16(sum);
}

extern "C" __global__ __launch_bounds__(128) void inkling_moe_mxfp8_grouped_batched(
    const uint8_t* __restrict__ gate_u8, const uint8_t* __restrict__ gate_sc,
    const float* __restrict__ gate_ts,
    const uint8_t* __restrict__ up_u8, const uint8_t* __restrict__ up_sc,
    const float* __restrict__ up_ts,
    const int32_t* __restrict__ sorted_tokens,
    const int32_t* __restrict__ offsets,
    const __nv_bfloat16* __restrict__ X,
    __nv_bfloat16* __restrict__ mid_sorted
) {
    const int e = blockIdx.x / 288;
    const int rb = blockIdx.x % 288;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = rb * 4 + warp;
    if (row >= INK_INTER) return;
    const int a0 = offsets[e];
    const int a1 = offsets[e + 1];
    const size_t row_off_u8 = ((size_t)e * INK_INTER + row) * INK_D;
    const size_t row_off_sc = ((size_t)e * INK_INTER + row) * (INK_D >> 5);
    const uint4* g_ptr = reinterpret_cast<const uint4*>(gate_u8 + row_off_u8);
    const uint8_t* gs_ptr = gate_sc + row_off_sc;
    const uint4* u_ptr = reinterpret_cast<const uint4*>(up_u8 + row_off_u8);
    const uint8_t* us_ptr = up_sc + row_off_sc;
    const int k_vec = INK_D >> 4;
    const float gts = (gate_ts != nullptr) ? gate_ts[e] : 1.0f;
    const float uts = (up_ts != nullptr) ? up_ts[e] : 1.0f;
    for (int cs = a0; cs < a1; cs += 8) {
        const int tile = min(8, a1 - cs);
        float gacc[8], uacc[8];
        #pragma unroll
        for (int bi = 0; bi < 8; ++bi) { gacc[bi] = 0.0f; uacc[bi] = 0.0f; }
        for (int i = lane; i < k_vec; i += 32) {
            uint4 gr = ld_cs_u4(g_ptr + i);
            uint4 ur = ld_cs_u4(u_ptr + i);
            float gsc = ue8m0_to_f32(gs_ptr[i >> 1]);
            float usc = ue8m0_to_f32(us_ptr[i >> 1]);
            #pragma unroll
            for (int bi = 0; bi < 8; ++bi) { if (bi >= tile) continue;
                int tok = sorted_tokens[cs + bi];
                const __nv_bfloat16* xb = X + (size_t)tok * INK_D + (i << 4);
                gacc[bi] += mxfp8_dot16(reinterpret_cast<const uint8_t*>(&gr), xb, gsc);
                uacc[bi] += mxfp8_dot16(reinterpret_cast<const uint8_t*>(&ur), xb, usc);
            }
        }
        #pragma unroll
            for (int bi = 0; bi < 8; ++bi) { if (bi >= tile) continue;
            float g = warp_reduce_sum_all(gacc[bi]) * gts;
            float u = warp_reduce_sum_all(uacc[bi]) * uts;
            if (lane == 0) {
                mid_sorted[((size_t)(cs + bi)) * INK_INTER + row] =
                    f32_to_bf16(moe_softcap_swiglu(g, u));
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128) void inkling_moe_mxfp8_grouped_down(
    const uint8_t* __restrict__ down_u8, const uint8_t* __restrict__ down_sc,
    const float* __restrict__ down_ts,
    const int32_t* __restrict__ sorted_tokens,
    const int32_t* __restrict__ offsets,
    const float* __restrict__ weights_sorted,
    const __nv_bfloat16* __restrict__ mid_sorted,
    float* __restrict__ out_f32
) {
    const int e = blockIdx.x / 576;
    const int rb = blockIdx.x % 576;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = rb * 4 + warp;
    if (row >= INK_D) return;
    const int a0 = offsets[e];
    const int a1 = offsets[e + 1];
    const size_t row_off_u8 = ((size_t)e * INK_D + row) * INK_INTER;
    const size_t row_off_sc = ((size_t)e * INK_D + row) * (INK_INTER >> 5);
    const uint4* d_ptr = reinterpret_cast<const uint4*>(down_u8 + row_off_u8);
    const uint8_t* ds_ptr = down_sc + row_off_sc;
    const int k_vec = INK_INTER >> 4;
    const float ts = (down_ts != nullptr) ? down_ts[e] : 1.0f;
    for (int cs = a0; cs < a1; cs += 8) {
        const int tile = min(8, a1 - cs);
        float acc[8];
        #pragma unroll
        for (int bi = 0; bi < 8; ++bi) acc[bi] = 0.0f;
        for (int i = lane; i < k_vec; i += 32) {
            uint4 dr = ld_cs_u4(d_ptr + i);
            float dsc = ue8m0_to_f32(ds_ptr[i >> 1]);
            #pragma unroll
            for (int bi = 0; bi < 8; ++bi) { if (bi >= tile) continue;
                const __nv_bfloat16* arow =
                    mid_sorted + (size_t)(cs + bi) * INK_INTER + (i << 4);
                acc[bi] += mxfp8_dot16(reinterpret_cast<const uint8_t*>(&dr), arow, dsc);
            }
        }
        #pragma unroll
            for (int bi = 0; bi < 8; ++bi) { if (bi >= tile) continue;
            float tot = warp_reduce_sum(acc[bi]) * ts * weights_sorted[cs + bi];
            if (lane == 0) {
                int tok = sorted_tokens[cs + bi];
                atomicAdd(out_f32 + (size_t)tok * INK_D + row, tot);
            }
        }
    }
}

extern "C" __global__ void inkling_f32_to_bf16(
    const float* __restrict__ in, __nv_bfloat16* __restrict__ out, int N
) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x);
    int stride = gridDim.x * blockDim.x;
    int n4 = N & ~3;
    for (int base = i * 4; base < n4; base += stride * 4) {
        float4 v = *reinterpret_cast<const float4*>(in + base);
        __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(out + base);
        op[0] = f2_to_bf162(v.x, v.y);
        op[1] = f2_to_bf162(v.z, v.w);
    }
    for (int idx = n4 + i; idx < N; idx += stride) out[idx] = f32_to_bf16(in[idx]);
}
