#pragma once

#include "common_sm121a.cuh"

static constexpr int NC_MOE_W2_SPARSE_BLKS = NC_MOE_INTER / 1024;
static_assert(NC_MOE_INTER % 1024 == 0, "MoE w2 sparse kernels process 1024 intermediate columns per block");
static_assert(NC_MOE_INTER % 64 == 0, "MoE w1 b64 grouped kernel covers 64 intermediate rows per block");

__device__ __forceinline__ uint4x2_nc nc_moe_ld_cs_u8_v8_pol(const void* ptr, uint64_t pol) {
    uint4x2_nc v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && \
    (defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 9)))
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.v8.b32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, [%8], %9;"
        : "=r"(v.lo.x), "=r"(v.lo.y), "=r"(v.lo.z), "=r"(v.lo.w),
          "=r"(v.hi.x), "=r"(v.hi.y), "=r"(v.hi.z), "=r"(v.hi.w)
        : "l"(ptr), "l"(pol));
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    const uint4* p4 = reinterpret_cast<const uint4*>(ptr);
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
                 : "=r"(v.lo.x), "=r"(v.lo.y), "=r"(v.lo.z), "=r"(v.lo.w)
                 : "l"(p4), "l"(pol));
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
                 : "=r"(v.hi.x), "=r"(v.hi.y), "=r"(v.hi.z), "=r"(v.hi.w)
                 : "l"(p4 + 1), "l"(pol));
#else
    (void)pol;
    const uint4* p4 = reinterpret_cast<const uint4*>(ptr);
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.lo.x), "=r"(v.lo.y), "=r"(v.lo.z), "=r"(v.lo.w)
                 : "l"(p4));
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.hi.x), "=r"(v.hi.y), "=r"(v.hi.z), "=r"(v.hi.w)
                 : "l"(p4 + 1));
#endif
    return v;
}

__device__ __forceinline__ uint32_t nc_moe_ld_cs_u32_pol(const uint32_t* ptr, uint64_t pol) {
    uint32_t v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;"
                 : "=r"(v) : "l"(ptr), "l"(pol));
#else
    (void)pol;
    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
#endif
    return v;
}

__device__ __forceinline__ uint16_t nc_moe_ld_cs_u16_pol(const uint16_t* ptr, uint64_t pol) {
    uint16_t v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.u16 %0, [%1], %2;"
                 : "=h"(v) : "l"(ptr), "l"(pol));
#else
    (void)pol;
    asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(v) : "l"(ptr));
#endif
    return v;
}

extern "C" __global__ __launch_bounds__(32) void nc_moe_topk10_from_logits(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_w,
    int M
) {
    const int tok = blockIdx.x;
    if (tok >= M) return;
    const int lane = threadIdx.x;

    const float* row = logits + (size_t)tok * NC_MOE_E;
    float sig[16];
    float key[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int e = lane + (j << 5);
        const float s = sigmoid_f(row[e]);
        sig[j] = s;
        key[j] = s + bias[e];
    }

    int32_t pick[NC_MOE_K];
    float psig[NC_MOE_K];
    float sum = 0.0f;

    #pragma unroll
    for (int k = 0; k < NC_MOE_K; ++k) {
        float best_k = -3.402823466e+38f;
        int32_t best_e = 0;
        float best_s = 0.0f;
        int best_j = 0;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            if (key[j] > best_k) {
                best_k = key[j];
                best_e = lane + (j << 5);
                best_s = sig[j];
                best_j = j;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ok = __shfl_xor_sync(0xffffffffu, best_k, off);
            const int32_t oe = __shfl_xor_sync(0xffffffffu, best_e, off);
            const float os = __shfl_xor_sync(0xffffffffu, best_s, off);
            if (ok > best_k || (ok == best_k && oe < best_e)) {
                best_k = ok;
                best_e = oe;
                best_s = os;
            }
        }
        if ((best_e & 31) == lane) {
            key[best_j] = -3.402823466e+38f;
        }
        pick[k] = best_e;
        psig[k] = best_s;
        sum += best_s;
    }

    if (lane < NC_MOE_K) {
        const float inv = NC_MOE_SCALE / (sum + 1e-20f);
        out_ids[(size_t)tok * NC_MOE_K + lane] = pick[lane];
        out_w[(size_t)tok * NC_MOE_K + lane] = psig[lane] * inv;
    }
}

__device__ __forceinline__ void nc_nvfp4_accum32_fp16_u4(
    const uint4& raw,
    uint16_t sc_raw,
    const uint4& xr0,
    const uint4& xr1,
    const uint4& xr2,
    const uint4& xr3,
    float& acc
) {
    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
    const float2 sc = fp8x2_to_f2(sc_raw);

    const __half2* x0 = reinterpret_cast<const __half2*>(&xr0);
    const __half2* x1 = reinterpret_cast<const __half2*>(&xr1);
    __half2 a0 = __hmul2(decode_fp4x2_to_h2(bytes[0]), x0[0]);
    a0 = __hfma2(decode_fp4x2_to_h2(bytes[1]), x0[1], a0);
    a0 = __hfma2(decode_fp4x2_to_h2(bytes[2]), x0[2], a0);
    a0 = __hfma2(decode_fp4x2_to_h2(bytes[3]), x0[3], a0);
    a0 = __hfma2(decode_fp4x2_to_h2(bytes[4]), x1[0], a0);
    a0 = __hfma2(decode_fp4x2_to_h2(bytes[5]), x1[1], a0);
    a0 = __hfma2(decode_fp4x2_to_h2(bytes[6]), x1[2], a0);
    a0 = __hfma2(decode_fp4x2_to_h2(bytes[7]), x1[3], a0);
    const float2 f0 = __half22float2(a0);
    acc = fmaf(f0.x + f0.y, sc.x, acc);

    const __half2* x2 = reinterpret_cast<const __half2*>(&xr2);
    const __half2* x3 = reinterpret_cast<const __half2*>(&xr3);
    __half2 a1 = __hmul2(decode_fp4x2_to_h2(bytes[8]), x2[0]);
    a1 = __hfma2(decode_fp4x2_to_h2(bytes[9]), x2[1], a1);
    a1 = __hfma2(decode_fp4x2_to_h2(bytes[10]), x2[2], a1);
    a1 = __hfma2(decode_fp4x2_to_h2(bytes[11]), x2[3], a1);
    a1 = __hfma2(decode_fp4x2_to_h2(bytes[12]), x3[0], a1);
    a1 = __hfma2(decode_fp4x2_to_h2(bytes[13]), x3[1], a1);
    a1 = __hfma2(decode_fp4x2_to_h2(bytes[14]), x3[2], a1);
    a1 = __hfma2(decode_fp4x2_to_h2(bytes[15]), x3[3], a1);
    const float2 f1 = __half22float2(a1);
    acc = fmaf(f1.x + f1.y, sc.y, acc);
}

extern "C" __global__ __launch_bounds__(128, 8) void nc_moe_nvfp4_w1_decode(
    const uint8_t* __restrict__ w1_u8,
    const uint8_t* __restrict__ w1_sc,
    const float* __restrict__ w1_ts,
    const int32_t* __restrict__ top_ids,
    const __nv_bfloat16* __restrict__ X,
    __nv_bfloat16* __restrict__ mid,
    int M
) {
    const int slot = blockIdx.y;
    const int tok = blockIdx.z;
    if (tok >= M) return;

    __shared__ __align__(16) uint4 s_x[108];
    const int tid = threadIdx.x;
    if (tid < 96) {
        const uint4* x_u4 = reinterpret_cast<const uint4*>(X + (size_t)tok * NC_MOE_LAT);
        s_x[smem_pad_u4(tid)] = bf16x8_to_fp16x8(x_u4[tid]);
    }
    __syncthreads();

    const int sub_row = tid >> 2;
    const int l4 = tid & 3;
    const int row = blockIdx.x * 32 + sub_row;
    if (row >= NC_MOE_INTER) return;

    const int eid = top_ids[(size_t)tok * NC_MOE_K + slot];
    const float ts = w1_ts[eid];

    const uint4* w_row = reinterpret_cast<const uint4*>(
        w1_u8 + ((size_t)eid * NC_MOE_INTER + row) * (NC_MOE_LAT >> 1));
    const uint32_t* s_row_u32 = reinterpret_cast<const uint32_t*>(
        w1_sc + ((size_t)eid * NC_MOE_INTER + row) * (NC_MOE_LAT >> 4));

    float acc = 0.0f;
    const uint64_t pol = createpolicy_l2_evict_first();
    uint4x2_nc raw_cur = nc_moe_ld_cs_u8_v8_pol(w_row + (l4 << 1), pol);
    uint32_t sc_cur = nc_moe_ld_cs_u32_pol(s_row_u32 + l4, pol);
    #pragma unroll
    for (int p = 0; p < 3; ++p) {
        const int c2 = p * 4 + l4;
        uint4x2_nc raw_next;
        uint32_t sc_next = 0u;
        if (p + 1 < 3) {
            const int nc2 = (p + 1) * 4 + l4;
            raw_next = nc_moe_ld_cs_u8_v8_pol(w_row + (nc2 << 1), pol);
            sc_next = nc_moe_ld_cs_u32_pol(s_row_u32 + nc2, pol);
        }
        const int xb0 = c2 << 3;
        const int xb1 = xb0 + 4;
        nc_nvfp4_accum32_fp16_u4(
            raw_cur.lo, static_cast<uint16_t>(sc_cur & 0xFFFFu),
            s_x[smem_pad_u4(xb0)], s_x[smem_pad_u4(xb0 + 1)],
            s_x[smem_pad_u4(xb0 + 2)], s_x[smem_pad_u4(xb0 + 3)], acc);
        nc_nvfp4_accum32_fp16_u4(
            raw_cur.hi, static_cast<uint16_t>(sc_cur >> 16),
            s_x[smem_pad_u4(xb1)], s_x[smem_pad_u4(xb1 + 1)],
            s_x[smem_pad_u4(xb1 + 2)], s_x[smem_pad_u4(xb1 + 3)], acc);
        raw_cur = raw_next;
        sc_cur = sc_next;
    }

    acc += __shfl_down_sync(0xffffffffu, acc, 2);
    acc += __shfl_down_sync(0xffffffffu, acc, 1);

    if (l4 == 0) {
        mid[((size_t)tok * NC_MOE_K + slot) * NC_MOE_INTER + row] =
            f32_to_bf16(clamped_relu2_f(acc * ts));
    }
}

extern "C" __global__ __launch_bounds__(512) void nc_moe_group_pairs(
    const int32_t* __restrict__ top_ids,
    int32_t* __restrict__ expert_offs,
    int32_t* __restrict__ sorted_pairs,
    int32_t* __restrict__ tile_expert,
    int32_t* __restrict__ tile_start,
    int32_t* __restrict__ tile_len,
    int32_t* __restrict__ num_tiles_out,
    int total_pairs,
    int tile_cap
) {
    static_assert(NC_MOE_E == 512, "nc_moe_group_pairs requires blockDim.x == NC_MOE_E == 512 on (1,1,1) grid");
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    __shared__ int32_t s_cnt[NC_MOE_E];
    __shared__ int32_t s_off[NC_MOE_E + 1];
    __shared__ int32_t s_cur[NC_MOE_E];
    __shared__ int32_t s_wsum_c[16];
    __shared__ int32_t s_wsum_t[16];

    if (tid < NC_MOE_E) s_cnt[tid] = 0;
    __syncthreads();

    for (int i = tid; i < total_pairs; i += 512) {
        int e = top_ids[i];
        if (e >= 0 && e < NC_MOE_E) atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();

    const int cap = (tile_cap >= 64) ? 64 : (tile_cap >= 32) ? 32 : (tile_cap >= 16) ? 16 : 8;
    int c = (tid < NC_MOE_E) ? s_cnt[tid] : 0;
    int nt = (c + cap - 1) / cap;
    int vc = c;
    int vt = nt;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int xc = __shfl_up_sync(0xffffffffu, vc, off);
        int xt = __shfl_up_sync(0xffffffffu, vt, off);
        if (lane >= off) { vc += xc; vt += xt; }
    }
    if (lane == 31) {
        s_wsum_c[warp] = vc;
        s_wsum_t[warp] = vt;
    }
    __syncthreads();

    if (warp == 0 && lane < 16) {
        int wc = s_wsum_c[lane];
        int wt = s_wsum_t[lane];
        #pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            int xc = __shfl_up_sync(0x0000ffffu, wc, off);
            int xt = __shfl_up_sync(0x0000ffffu, wt, off);
            if (lane >= off) { wc += xc; wt += xt; }
        }
        s_wsum_c[lane] = wc;
        s_wsum_t[lane] = wt;
    }
    __syncthreads();

    const int base_c = (warp > 0) ? s_wsum_c[warp - 1] : 0;
    const int base_t = (warp > 0) ? s_wsum_t[warp - 1] : 0;
    const int ex_off = base_c + vc - c;
    const int tl_off = base_t + vt - nt;
    s_off[tid] = ex_off;
    s_cur[tid] = ex_off;
    if (tid == NC_MOE_E - 1) {
        s_off[NC_MOE_E] = base_c + vc;
        *num_tiles_out = base_t + vt;
    }
    __syncthreads();

    for (int k = 0; k < nt; ++k) {
        tile_expert[tl_off + k] = tid;
        tile_start[tl_off + k] = ex_off + k * cap;
        tile_len[tl_off + k] = min(cap, c - k * cap);
    }

    expert_offs[tid] = ex_off;
    if (tid == 0) expert_offs[NC_MOE_E] = s_off[NC_MOE_E];

    for (int i = tid; i < total_pairs; i += 512) {
        int e = top_ids[i];
        if (e >= 0 && e < NC_MOE_E) {
            int dst = atomicAdd(&s_cur[e], 1);
            sorted_pairs[dst] = i;
        }
    }
}

template <int MAX_TILE>
__device__ __forceinline__ void nc_moe_nvfp4_w1_grouped_core(
    const uint8_t* __restrict__ w1_u8,
    const uint8_t* __restrict__ w1_sc,
    const float* __restrict__ w1_ts,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_len,
    const int32_t* __restrict__ sorted_pairs,
    const __nv_bfloat16* __restrict__ X,
    __nv_bfloat16* __restrict__ mid,
    const int32_t* __restrict__ d_num_tiles
) {
    const int nt = *d_num_tiles;
    const int tid = threadIdx.x;
    const int sub_row = tid >> 2;
    const int l4 = tid & 3;
    const int row = blockIdx.x * 32 + sub_row;

    __shared__ __align__(16) uint4 s_x[MAX_TILE][108];

    for (int tile = blockIdx.y; tile < nt; tile += gridDim.y) {
        const int eid = tile_expert[tile];
        const int st = tile_start[tile];
        const int ln = tile_len[tile];
        const float ts = w1_ts[eid];

        int pairs[MAX_TILE];
        const int warp_x = tid >> 5;
        const int lane_x = tid & 31;
        #pragma unroll
        for (int b = 0; b < MAX_TILE; ++b) {
            pairs[b] = (b < ln) ? sorted_pairs[st + b] : 0;
        }
        for (int b = warp_x; b < ln; b += 4) {
            const int tok = pairs[b] / NC_MOE_K;
            const uint4* x_u4 = reinterpret_cast<const uint4*>(X + (size_t)tok * NC_MOE_LAT);
            #pragma unroll
            for (int k = 0; k < 3; ++k) {
                const int u = lane_x + (k << 5);
                s_x[b][smem_pad_u4(u)] = bf16x8_to_fp16x8(__ldg(x_u4 + u));
            }
        }
        __syncthreads();

        if (row < NC_MOE_INTER) {
            const uint4* w_row = reinterpret_cast<const uint4*>(
                w1_u8 + ((size_t)eid * NC_MOE_INTER + row) * (NC_MOE_LAT >> 1));
            const uint32_t* s_row_u32 = reinterpret_cast<const uint32_t*>(
                w1_sc + ((size_t)eid * NC_MOE_INTER + row) * (NC_MOE_LAT >> 4));
            const uint64_t pol = createpolicy_l2_evict_first();

            if (ln == 1) {
                float acc0 = 0.0f;
                uint4x2_nc raw_cur = nc_moe_ld_cs_u8_v8_pol(w_row + (l4 << 1), pol);
                uint32_t sc_cur = nc_moe_ld_cs_u32_pol(s_row_u32 + l4, pol);
                #pragma unroll
                for (int p = 0; p < 3; ++p) {
                    const int c2 = p * 4 + l4;
                    uint4x2_nc raw_next;
                    uint32_t sc_next = 0u;
                    if (p + 1 < 3) {
                        const int nc2 = (p + 1) * 4 + l4;
                        raw_next = nc_moe_ld_cs_u8_v8_pol(w_row + (nc2 << 1), pol);
                        sc_next = nc_moe_ld_cs_u32_pol(s_row_u32 + nc2, pol);
                    }
                    const int xb0 = c2 << 3;
                    const int xb1 = xb0 + 4;
                    nc_nvfp4_accum32_fp16_u4(
                        raw_cur.lo, static_cast<uint16_t>(sc_cur & 0xFFFFu),
                        s_x[0][smem_pad_u4(xb0)], s_x[0][smem_pad_u4(xb0 + 1)],
                        s_x[0][smem_pad_u4(xb0 + 2)], s_x[0][smem_pad_u4(xb0 + 3)], acc0);
                    nc_nvfp4_accum32_fp16_u4(
                        raw_cur.hi, static_cast<uint16_t>(sc_cur >> 16),
                        s_x[0][smem_pad_u4(xb1)], s_x[0][smem_pad_u4(xb1 + 1)],
                        s_x[0][smem_pad_u4(xb1 + 2)], s_x[0][smem_pad_u4(xb1 + 3)], acc0);
                    raw_cur = raw_next;
                    sc_cur = sc_next;
                }
                acc0 += __shfl_down_sync(0xffffffffu, acc0, 2);
                acc0 += __shfl_down_sync(0xffffffffu, acc0, 1);
                if (l4 == 0) {
                    mid[(size_t)pairs[0] * NC_MOE_INTER + row] =
                        f32_to_bf16(clamped_relu2_f(acc0 * ts));
                }
            } else {
                float acc[MAX_TILE];
                #pragma unroll
                for (int b = 0; b < MAX_TILE; ++b) acc[b] = 0.0f;

                uint4x2_nc raw_cur = nc_moe_ld_cs_u8_v8_pol(w_row + (l4 << 1), pol);
                uint32_t sc_cur = nc_moe_ld_cs_u32_pol(s_row_u32 + l4, pol);
                #pragma unroll
                for (int p = 0; p < 3; ++p) {
                    const int c2 = p * 4 + l4;
                    uint4x2_nc raw_next;
                    uint32_t sc_next = 0u;
                    if (p + 1 < 3) {
                        const int nc2 = (p + 1) * 4 + l4;
                        raw_next = nc_moe_ld_cs_u8_v8_pol(w_row + (nc2 << 1), pol);
                        sc_next = nc_moe_ld_cs_u32_pol(s_row_u32 + nc2, pol);
                    }
                    const int xb0 = c2 << 3;
                    const int xb1 = xb0 + 4;
                    const int p0 = smem_pad_u4(xb0), p1 = smem_pad_u4(xb0 + 1);
                    const int p2 = smem_pad_u4(xb0 + 2), p3 = smem_pad_u4(xb0 + 3);
                    const int p4 = smem_pad_u4(xb1), p5 = smem_pad_u4(xb1 + 1);
                    const int p6 = smem_pad_u4(xb1 + 2), p7 = smem_pad_u4(xb1 + 3);

                    {
                        const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw_cur.lo);
                        const float2 sc = fp8x2_to_f2(static_cast<uint16_t>(sc_cur & 0xFFFFu));
                        {
                            const __half2 w0 = decode_fp4x2_to_h2(bytes[0]), w1 = decode_fp4x2_to_h2(bytes[1]);
                            const __half2 w2 = decode_fp4x2_to_h2(bytes[2]), w3 = decode_fp4x2_to_h2(bytes[3]);
                            const __half2 w4 = decode_fp4x2_to_h2(bytes[4]), w5 = decode_fp4x2_to_h2(bytes[5]);
                            const __half2 w6 = decode_fp4x2_to_h2(bytes[6]), w7 = decode_fp4x2_to_h2(bytes[7]);
                            #pragma unroll
                            for (int b = 0; b < MAX_TILE; ++b) {
                                if (b < ln) {
                                    const uint4 xr0 = s_x[b][p0], xr1 = s_x[b][p1];
                                    const __half2* x0 = reinterpret_cast<const __half2*>(&xr0);
                                    const __half2* x1 = reinterpret_cast<const __half2*>(&xr1);
                                    __half2 a0 = __hmul2(w0, x0[0]);
                                    a0 = __hfma2(w1, x0[1], a0); a0 = __hfma2(w2, x0[2], a0); a0 = __hfma2(w3, x0[3], a0);
                                    a0 = __hfma2(w4, x1[0], a0); a0 = __hfma2(w5, x1[1], a0); a0 = __hfma2(w6, x1[2], a0); a0 = __hfma2(w7, x1[3], a0);
                                    const float2 f0 = __half22float2(a0);
                                    acc[b] = fmaf(f0.x + f0.y, sc.x, acc[b]);
                                }
                            }
                        }
                        {
                            const __half2 w0 = decode_fp4x2_to_h2(bytes[8]), w1 = decode_fp4x2_to_h2(bytes[9]);
                            const __half2 w2 = decode_fp4x2_to_h2(bytes[10]), w3 = decode_fp4x2_to_h2(bytes[11]);
                            const __half2 w4 = decode_fp4x2_to_h2(bytes[12]), w5 = decode_fp4x2_to_h2(bytes[13]);
                            const __half2 w6 = decode_fp4x2_to_h2(bytes[14]), w7 = decode_fp4x2_to_h2(bytes[15]);
                            #pragma unroll
                            for (int b = 0; b < MAX_TILE; ++b) {
                                if (b < ln) {
                                    const uint4 xr2 = s_x[b][p2], xr3 = s_x[b][p3];
                                    const __half2* x2 = reinterpret_cast<const __half2*>(&xr2);
                                    const __half2* x3 = reinterpret_cast<const __half2*>(&xr3);
                                    __half2 a1 = __hmul2(w0, x2[0]);
                                    a1 = __hfma2(w1, x2[1], a1); a1 = __hfma2(w2, x2[2], a1); a1 = __hfma2(w3, x2[3], a1);
                                    a1 = __hfma2(w4, x3[0], a1); a1 = __hfma2(w5, x3[1], a1); a1 = __hfma2(w6, x3[2], a1); a1 = __hfma2(w7, x3[3], a1);
                                    const float2 f1 = __half22float2(a1);
                                    acc[b] = fmaf(f1.x + f1.y, sc.y, acc[b]);
                                }
                            }
                        }
                    }
                    {
                        const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw_cur.hi);
                        const float2 sc = fp8x2_to_f2(static_cast<uint16_t>(sc_cur >> 16));
                        {
                            const __half2 w0 = decode_fp4x2_to_h2(bytes[0]), w1 = decode_fp4x2_to_h2(bytes[1]);
                            const __half2 w2 = decode_fp4x2_to_h2(bytes[2]), w3 = decode_fp4x2_to_h2(bytes[3]);
                            const __half2 w4 = decode_fp4x2_to_h2(bytes[4]), w5 = decode_fp4x2_to_h2(bytes[5]);
                            const __half2 w6 = decode_fp4x2_to_h2(bytes[6]), w7 = decode_fp4x2_to_h2(bytes[7]);
                            #pragma unroll
                            for (int b = 0; b < MAX_TILE; ++b) {
                                if (b < ln) {
                                    const uint4 xr0 = s_x[b][p4], xr1 = s_x[b][p5];
                                    const __half2* x0 = reinterpret_cast<const __half2*>(&xr0);
                                    const __half2* x1 = reinterpret_cast<const __half2*>(&xr1);
                                    __half2 a0 = __hmul2(w0, x0[0]);
                                    a0 = __hfma2(w1, x0[1], a0); a0 = __hfma2(w2, x0[2], a0); a0 = __hfma2(w3, x0[3], a0);
                                    a0 = __hfma2(w4, x1[0], a0); a0 = __hfma2(w5, x1[1], a0); a0 = __hfma2(w6, x1[2], a0); a0 = __hfma2(w7, x1[3], a0);
                                    const float2 f0 = __half22float2(a0);
                                    acc[b] = fmaf(f0.x + f0.y, sc.x, acc[b]);
                                }
                            }
                        }
                        {
                            const __half2 w0 = decode_fp4x2_to_h2(bytes[8]), w1 = decode_fp4x2_to_h2(bytes[9]);
                            const __half2 w2 = decode_fp4x2_to_h2(bytes[10]), w3 = decode_fp4x2_to_h2(bytes[11]);
                            const __half2 w4 = decode_fp4x2_to_h2(bytes[12]), w5 = decode_fp4x2_to_h2(bytes[13]);
                            const __half2 w6 = decode_fp4x2_to_h2(bytes[14]), w7 = decode_fp4x2_to_h2(bytes[15]);
                            #pragma unroll
                            for (int b = 0; b < MAX_TILE; ++b) {
                                if (b < ln) {
                                    const uint4 xr2 = s_x[b][p6], xr3 = s_x[b][p7];
                                    const __half2* x2 = reinterpret_cast<const __half2*>(&xr2);
                                    const __half2* x3 = reinterpret_cast<const __half2*>(&xr3);
                                    __half2 a1 = __hmul2(w0, x2[0]);
                                    a1 = __hfma2(w1, x2[1], a1); a1 = __hfma2(w2, x2[2], a1); a1 = __hfma2(w3, x2[3], a1);
                                    a1 = __hfma2(w4, x3[0], a1); a1 = __hfma2(w5, x3[1], a1); a1 = __hfma2(w6, x3[2], a1); a1 = __hfma2(w7, x3[3], a1);
                                    const float2 f1 = __half22float2(a1);
                                    acc[b] = fmaf(f1.x + f1.y, sc.y, acc[b]);
                                }
                            }
                        }
                    }
                    raw_cur = raw_next;
                    sc_cur = sc_next;
                }

                #pragma unroll
                for (int b = 0; b < MAX_TILE; ++b) {
                    if (b < ln) {
                        float v = acc[b];
                        v += __shfl_down_sync(0xffffffffu, v, 2);
                        v += __shfl_down_sync(0xffffffffu, v, 1);
                        if (l4 == 0) {
                            mid[(size_t)pairs[b] * NC_MOE_INTER + row] =
                                f32_to_bf16(clamped_relu2_f(v * ts));
                        }
                    }
                }
            }
        }
        if (tile + gridDim.y < nt) __syncthreads();
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void nc_moe_nvfp4_w1_grouped(
    const uint8_t* __restrict__ w1_u8, const uint8_t* __restrict__ w1_sc,
    const float* __restrict__ w1_ts, const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_start, const int32_t* __restrict__ tile_len,
    const int32_t* __restrict__ sorted_pairs, const __nv_bfloat16* __restrict__ X,
    __nv_bfloat16* __restrict__ mid, const int32_t* __restrict__ d_num_tiles
) {
    nc_moe_nvfp4_w1_grouped_core<8>(
        w1_u8, w1_sc, w1_ts, tile_expert, tile_start, tile_len, sorted_pairs, X, mid, d_num_tiles);
}

__device__ __forceinline__ void mma_m16n8k16_f32_f16(
    float (&d)[4],
    const uint32_t (&a)[4],
    const uint32_t (&b)[2],
    const float (&c)[4]
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3])
    );
}

__device__ __forceinline__ uint4 nc_moe_ld_cs_u4_pol(const uint4* ptr, uint64_t pol) {
    uint4 v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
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

__device__ __forceinline__ uint8_t nc_moe_cvt_e2m1x2_f32(float lo, float hi) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    uint16_t packed;
    asm("{\n\t"
        ".reg .b8 __fp4x2_b;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 __fp4x2_b, %1, %2;\n\t"
        "mov.b16 %0, {__fp4x2_b, 0};\n\t"
        "}"
        : "=h"(packed)
        : "f"(hi), "f"(lo));
    return static_cast<uint8_t>(packed & 0xFFu);
#else
    return static_cast<uint8_t>((f32_to_e2m1_nibble(lo) & 0xFu) | ((f32_to_e2m1_nibble(hi) & 0xFu) << 4));
#endif
}

__device__ __forceinline__ void nc_moe_mxf4_xpose4(uint4& v, int t4) {
    const uint32_t r1 = __shfl_xor_sync(0xffffffffu, (t4 & 1) ? v.x : v.y, 1);
    if (t4 & 1) v.x = r1; else v.y = r1;
    const uint32_t r2 = __shfl_xor_sync(0xffffffffu, (t4 & 1) ? v.z : v.w, 1);
    if (t4 & 1) v.z = r2; else v.w = r2;
    const uint32_t r3 = __shfl_xor_sync(0xffffffffu, (t4 & 2) ? v.x : v.z, 2);
    if (t4 & 2) v.x = r3; else v.z = r3;
    const uint32_t r4 = __shfl_xor_sync(0xffffffffu, (t4 & 2) ? v.y : v.w, 2);
    if (t4 & 2) v.y = r4; else v.w = r4;
}

__device__ __forceinline__ void nc_moe_mma_m16n8k64_nvfp4(
    float (&d)[4],
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb,
    const float (&c)[4]
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    const uint16_t sel = 0u;
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13}, "
        "{%14}, {%15,%16}, {%17}, {%18,%19};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]),
          "r"(sfa), "h"(sel), "h"(sel),
          "r"(sfb), "h"(sel), "h"(sel));
#else
    (void)a0; (void)a1; (void)a2; (void)a3;
    (void)b0; (void)b1; (void)sfa; (void)sfb;
    d[0] = c[0]; d[1] = c[1]; d[2] = c[2]; d[3] = c[3];
#endif
}

__device__ __forceinline__ void nc_moe_quant_bf16_k256_to_mxf4_pt(
    const __nv_bfloat16* __restrict__ src_row,
    bool valid_row,
    int lane,
    int row_parity,
    uint8_t* __restrict__ dst_pt_row,
    uint8_t* __restrict__ dst_sc_row,
    float& dst_ts_slot
) {
    uint32_t* pt32 = reinterpret_cast<uint32_t*>(dst_pt_row);
    const int pt_u4 = ((lane >> 4) << 2) + (lane & 3);
    const int pt_u4_swz = pt_u4 ^ ((row_parity & 1) << 2);
    const int pt_idx = (pt_u4_swz << 2) | ((lane >> 2) & 3);
    if (!valid_row) {
        pt32[pt_idx] = 0u;
        if ((lane & 1) == 0) dst_sc_row[lane >> 1] = 0u;
        if (lane == 0) dst_ts_slot = 0.0f;
        return;
    }
    const uint4 raw = *reinterpret_cast<const uint4*>(src_row + (lane << 3));
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
    const float2 f0 = bf162_to_f2(b2[0]);
    const float2 f1 = bf162_to_f2(b2[1]);
    const float2 f2 = bf162_to_f2(b2[2]);
    const float2 f3 = bf162_to_f2(b2[3]);

    float lane_amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
    lane_amax = fmaxf(lane_amax, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
    const float pair_amax = fmaxf(lane_amax, __shfl_xor_sync(0xffffffffu, lane_amax, 1));
    float row_amax = pair_amax;
    #pragma unroll
    for (int off = 16; off > 1; off >>= 1) {
        row_amax = fmaxf(row_amax, __shfl_xor_sync(0xffffffffu, row_amax, off));
    }

    const float tile_ts = (row_amax > 0.0f) ? (row_amax * (1.0f / (6.0f * 448.0f))) : 0.0f;
    const float inv_ts = (tile_ts > 0.0f) ? (1.0f / tile_ts) : 0.0f;
    const uint8_t sb = (tile_ts > 0.0f)
        ? (uint8_t)__nv_cvt_float_to_fp8(fminf(fmaxf((pair_amax * (1.0f / 6.0f)) * inv_ts, 0.0f), 448.0f), __NV_SATFINITE, __NV_E4M3)
        : 0u;
    const float eff_sb = fp8_to_f32(sb);
    const float inv_q = (eff_sb > 0.0f && tile_ts > 0.0f) ? (1.0f / (eff_sb * tile_ts)) : 0.0f;

    const uint32_t q0 = nc_moe_cvt_e2m1x2_f32(f0.x * inv_q, f0.y * inv_q);
    const uint32_t q1 = nc_moe_cvt_e2m1x2_f32(f1.x * inv_q, f1.y * inv_q);
    const uint32_t q2 = nc_moe_cvt_e2m1x2_f32(f2.x * inv_q, f2.y * inv_q);
    const uint32_t q3 = nc_moe_cvt_e2m1x2_f32(f3.x * inv_q, f3.y * inv_q);
    pt32[pt_idx] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
    if ((lane & 1) == 0) dst_sc_row[lane >> 1] = sb;
    if (lane == 0) dst_ts_slot = tile_ts;
}

__device__ __forceinline__ float nc_moe_dot8_u32_f32(
    uint32_t w, uint32_t x01, uint32_t x23, uint32_t x45, uint32_t x67
) {
    const float2 w0 = __half22float2(decode_fp4x2_to_h2((uint8_t)(w & 0xFFu)));
    const float2 w1 = __half22float2(decode_fp4x2_to_h2((uint8_t)((w >> 8) & 0xFFu)));
    const float2 w2 = __half22float2(decode_fp4x2_to_h2((uint8_t)((w >> 16) & 0xFFu)));
    const float2 w3 = __half22float2(decode_fp4x2_to_h2((uint8_t)(w >> 24)));
    const __half2_raw h0 = {(unsigned short)(x01 & 0xFFFFu), (unsigned short)(x01 >> 16)};
    const __half2_raw h1 = {(unsigned short)(x23 & 0xFFFFu), (unsigned short)(x23 >> 16)};
    const __half2_raw h2 = {(unsigned short)(x45 & 0xFFFFu), (unsigned short)(x45 >> 16)};
    const __half2_raw h3 = {(unsigned short)(x67 & 0xFFFFu), (unsigned short)(x67 >> 16)};
    const float2 x0 = __half22float2(__half2(h0));
    const float2 x1 = __half22float2(__half2(h1));
    const float2 x2 = __half22float2(__half2(h2));
    const float2 x3 = __half22float2(__half2(h3));
    return fmaf(w0.x, x0.x, fmaf(w0.y, x0.y,
           fmaf(w1.x, x1.x, fmaf(w1.y, x1.y,
           fmaf(w2.x, x2.x, fmaf(w2.y, x2.y,
           fmaf(w3.x, x3.x, w3.y * x3.y)))))));
}

__device__ __forceinline__ int nc_w1_b16_swz(int b, int u) {
    return (u ^ ((u >> 3) & 3)) ^ (b & 7);
}

extern "C" __global__ __launch_bounds__(128, 4) void nc_moe_nvfp4_w1_grouped_b16(
    const uint8_t* __restrict__ w1_u8, const uint8_t* __restrict__ w1_sc,
    const float* __restrict__ w1_ts, const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_start, const int32_t* __restrict__ tile_len,
    const int32_t* __restrict__ sorted_pairs, const __nv_bfloat16* __restrict__ X,
    __nv_bfloat16* __restrict__ mid, const int32_t* __restrict__ d_num_tiles
) {
    const int row_base = blockIdx.x * 32;
    if (row_base >= NC_MOE_INTER) return;
    const int nt = *d_num_tiles;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int t4 = lane & 3;
    const uint64_t pol = createpolicy_l2_evict_first();

    __shared__ __align__(16) uint4 s_x_u4[16][96];

    for (int tile = blockIdx.y; tile < nt; tile += gridDim.y) {
        const int eid = tile_expert[tile];
        const int st = tile_start[tile];
        const int ln = min(16, tile_len[tile]);
        if (ln <= 0) continue;
        const float ts = w1_ts[eid];

        if (ln <= 4) {
            for (int b = warp; b < ln; b += 4) {
                const int tok = sorted_pairs[st + b] / NC_MOE_K;
                const uint4* x_u4 = reinterpret_cast<const uint4*>(X + (size_t)tok * NC_MOE_LAT);
                #pragma unroll
                for (int k = 0; k < 3; ++k) {
                    const int u = lane + (k << 5);
                    s_x_u4[b][nc_w1_b16_swz(b, u)] = bf16x8_to_fp16x8(__ldg(x_u4 + u));
                }
            }
            __syncthreads();

            const int sub_row = tid >> 2;
            const int l4 = tid & 3;
            const int row = row_base + sub_row;
            const uint4* w_row = reinterpret_cast<const uint4*>(
                w1_u8 + ((size_t)eid * NC_MOE_INTER + row) * (NC_MOE_LAT >> 1));
            const uint32_t* s_row_u32 = reinterpret_cast<const uint32_t*>(
                w1_sc + ((size_t)eid * NC_MOE_INTER + row) * (NC_MOE_LAT >> 4));
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            #pragma unroll
            for (int p = 0; p < 3; ++p) {
                const int c2 = p * 4 + l4;
                const uint4x2_nc raw_cur = nc_moe_ld_cs_u8_v8_pol(w_row + (c2 << 1), pol);
                const uint32_t sc_cur = nc_moe_ld_cs_u32_pol(s_row_u32 + c2, pol);
                const int xb0 = c2 << 3;
                const int c2m = c2 & 3;
                {
                    const float2 sc = fp8x2_to_f2(static_cast<uint16_t>(sc_cur & 0xFFFFu));
                    for (int b = 0; b < ln; ++b) {
                        const int mk = c2m ^ b;
                        const uint4 r0 = s_x_u4[b][xb0 + (0 ^ mk)];
                        const uint4 r1 = s_x_u4[b][xb0 + (1 ^ mk)];
                        const uint4 r2 = s_x_u4[b][xb0 + (2 ^ mk)];
                        const uint4 r3 = s_x_u4[b][xb0 + (3 ^ mk)];
                        const float d0 = nc_moe_dot8_u32_f32(raw_cur.lo.x, r0.x, r0.y, r0.z, r0.w)
                                       + nc_moe_dot8_u32_f32(raw_cur.lo.y, r1.x, r1.y, r1.z, r1.w);
                        const float d1 = nc_moe_dot8_u32_f32(raw_cur.lo.z, r2.x, r2.y, r2.z, r2.w)
                                       + nc_moe_dot8_u32_f32(raw_cur.lo.w, r3.x, r3.y, r3.z, r3.w);
                        const float inc = fmaf(d0, sc.x, d1 * sc.y);
                        if (b == 0) acc0 += inc;
                        else if (b == 1) acc1 += inc;
                        else if (b == 2) acc2 += inc;
                        else acc3 += inc;
                    }
                }
                {
                    const float2 sc = fp8x2_to_f2(static_cast<uint16_t>(sc_cur >> 16));
                    for (int b = 0; b < ln; ++b) {
                        const int mk = c2m ^ b;
                        const uint4 r0 = s_x_u4[b][xb0 + (4 ^ mk)];
                        const uint4 r1 = s_x_u4[b][xb0 + (5 ^ mk)];
                        const uint4 r2 = s_x_u4[b][xb0 + (6 ^ mk)];
                        const uint4 r3 = s_x_u4[b][xb0 + (7 ^ mk)];
                        const float d0 = nc_moe_dot8_u32_f32(raw_cur.hi.x, r0.x, r0.y, r0.z, r0.w)
                                       + nc_moe_dot8_u32_f32(raw_cur.hi.y, r1.x, r1.y, r1.z, r1.w);
                        const float d1 = nc_moe_dot8_u32_f32(raw_cur.hi.z, r2.x, r2.y, r2.z, r2.w)
                                       + nc_moe_dot8_u32_f32(raw_cur.hi.w, r3.x, r3.y, r3.z, r3.w);
                        const float inc = fmaf(d0, sc.x, d1 * sc.y);
                        if (b == 0) acc0 += inc;
                        else if (b == 1) acc1 += inc;
                        else if (b == 2) acc2 += inc;
                        else acc3 += inc;
                    }
                }
            }
            acc0 += __shfl_down_sync(0xffffffffu, acc0, 2);
            acc0 += __shfl_down_sync(0xffffffffu, acc0, 1);
            if (ln > 1) {
                acc1 += __shfl_down_sync(0xffffffffu, acc1, 2);
                acc1 += __shfl_down_sync(0xffffffffu, acc1, 1);
            }
            if (ln > 2) {
                acc2 += __shfl_down_sync(0xffffffffu, acc2, 2);
                acc2 += __shfl_down_sync(0xffffffffu, acc2, 1);
            }
            if (ln > 3) {
                acc3 += __shfl_down_sync(0xffffffffu, acc3, 2);
                acc3 += __shfl_down_sync(0xffffffffu, acc3, 1);
            }
            if (l4 == 0) {
                mid[(size_t)sorted_pairs[st + 0] * NC_MOE_INTER + row] = f32_to_bf16(clamped_relu2_f(acc0 * ts));
                if (ln > 1) mid[(size_t)sorted_pairs[st + 1] * NC_MOE_INTER + row] = f32_to_bf16(clamped_relu2_f(acc1 * ts));
                if (ln > 2) mid[(size_t)sorted_pairs[st + 2] * NC_MOE_INTER + row] = f32_to_bf16(clamped_relu2_f(acc2 * ts));
                if (ln > 3) mid[(size_t)sorted_pairs[st + 3] * NC_MOE_INTER + row] = f32_to_bf16(clamped_relu2_f(acc3 * ts));
            }
        } else {
            for (int b = warp; b < 16; b += 4) {
                if (b < ln) {
                    const int tok = sorted_pairs[st + b] / NC_MOE_K;
                    const uint4* x_u4 = reinterpret_cast<const uint4*>(X + (size_t)tok * NC_MOE_LAT);
                    #pragma unroll
                    for (int k = 0; k < 3; ++k) {
                        const int u = lane + (k << 5);
                        s_x_u4[b][nc_w1_b16_swz(b, u)] = bf16x8_to_fp16x8(__ldg(x_u4 + u));
                    }
                } else {
                    #pragma unroll
                    for (int k = 0; k < 3; ++k) {
                        const int u = lane + (k << 5);
                        s_x_u4[b][nc_w1_b16_swz(b, u)] = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            }
            __syncthreads();

            const int w_row_idx = row_base + warp * 8 + grp;
            const uint4* w_row_u4 = reinterpret_cast<const uint4*>(
                w1_u8 + ((size_t)eid * NC_MOE_INTER + w_row_idx) * (NC_MOE_LAT >> 1));
            const uint32_t* s_row_u32 = reinterpret_cast<const uint32_t*>(
                w1_sc + ((size_t)eid * NC_MOE_INTER + w_row_idx) * (NC_MOE_LAT >> 4));
            const int sh = t4 << 3;
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

            #pragma unroll 1
            for (int kp2 = 0; kp2 < 12; ++kp2) {
                const uint4x2_nc w_cur = nc_moe_ld_cs_u8_v8_pol(w_row_u4 + (kp2 << 1), pol);
                const uint32_t sc_cur = nc_moe_ld_cs_u32_pol(s_row_u32 + kp2, pol);
                const uint32_t wls[4] = {w_cur.lo.x, w_cur.lo.z, w_cur.hi.x, w_cur.hi.z};
                const uint32_t whs[4] = {w_cur.lo.y, w_cur.lo.w, w_cur.hi.y, w_cur.hi.w};
                #pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    const int kb = (kp2 << 2) + sub;
                    const int u_lo = kb << 1;
                    const int p_lo = (u_lo ^ ((u_lo >> 3) & 3)) ^ grp;
                    const int p_hi = p_lo ^ 1;
                    uint32_t a[4];
                    a[0] = reinterpret_cast<const uint32_t*>(&s_x_u4[grp][p_lo])[t4];
                    a[1] = reinterpret_cast<const uint32_t*>(&s_x_u4[grp + 8][p_lo])[t4];
                    a[2] = reinterpret_cast<const uint32_t*>(&s_x_u4[grp][p_hi])[t4];
                    a[3] = reinterpret_cast<const uint32_t*>(&s_x_u4[grp + 8][p_hi])[t4];

                    const uint8_t sc_b = (uint8_t)((sc_cur >> (sub << 3)) & 0xFFu);
                    const __half sc_h = __nv_cvt_fp8_to_halfraw(sc_b, __NV_E4M3);
                    const __half2 sc_h2 = __half2half2(sc_h);
                    const uint8_t byte0 = (uint8_t)((wls[sub] >> sh) & 0xFFu);
                    const uint8_t byte1 = (uint8_t)((whs[sub] >> sh) & 0xFFu);
                    uint32_t b[2];
                    b[0] = h2_to_u32(__hmul2(decode_fp4x2_to_h2(byte0), sc_h2));
                    b[1] = h2_to_u32(__hmul2(decode_fp4x2_to_h2(byte1), sc_h2));
                    mma_m16n8k16_f32_f16(acc, a, b, acc);
                }
            }

            const int c0 = row_base + warp * 8 + t4 * 2;
            const int c1 = c0 + 1;
            if (grp < ln) {
                const size_t p0 = (size_t)sorted_pairs[st + grp] * NC_MOE_INTER;
                mid[p0 + c0] = f32_to_bf16(clamped_relu2_f(acc[0] * ts));
                mid[p0 + c1] = f32_to_bf16(clamped_relu2_f(acc[1] * ts));
            }
            if (grp + 8 < ln) {
                const size_t p1 = (size_t)sorted_pairs[st + grp + 8] * NC_MOE_INTER;
                mid[p1 + c0] = f32_to_bf16(clamped_relu2_f(acc[2] * ts));
                mid[p1 + c1] = f32_to_bf16(clamped_relu2_f(acc[3] * ts));
            }
        }
        if (tile + gridDim.y < nt) __syncthreads();
    }
}

extern "C" __global__ __launch_bounds__(256) void nc_f32_to_rmsnorm_bf16(
    const float* __restrict__ in_pairs,
    const float* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out_bf16,
    int D, int M, float eps
) {
    const int tok = blockIdx.x;
    if (tok >= M) return;
    const int tid = threadIdx.x;
    const float* base = in_pairs + (size_t)tok * NC_MOE_K * D;
    __nv_bfloat16* y = out_bf16 + (size_t)tok * D;

    __shared__ float s_red[8];
    float vals[3];
    float ss = 0.0f;
    #pragma unroll
    for (int rep = 0; rep < 3; ++rep) {
        const int col = rep * 256 + tid;
        float sum = 0.0f;
        #pragma unroll
        for (int k = 0; k < NC_MOE_K; ++k) {
            sum += base[(size_t)k * D + col];
        }
        const float vb = bf16_to_f32(f32_to_bf16(sum));
        vals[rep] = vb;
        ss = fmaf(vb, vb, ss);
    }
    const float inv = rsqrtf(block_reduce_sum_256(ss, s_red) / (float)D + eps);
    #pragma unroll
    for (int rep = 0; rep < 3; ++rep) {
        const int col = rep * 256 + tid;
        y[col] = f32_to_bf16(vals[rep] * inv * norm_w[col]);
    }
}

// Sums the top-k weighted per-expert latent contributions for each token.
// pair_contribs is [M, NC_MOE_K, D], already weighted by top_w (and w2_ts) in the w2 kernels.
// out_sum is contiguous [M, D] f32, with the exact same per-column summation order as the
// top-k loop in nc_f32_to_rmsnorm_bf16 (k = 0 .. NC_MOE_K - 1).
extern "C" __global__ __launch_bounds__(256) void nc_moe_sum_topk_f32(
    const float* __restrict__ pair_contribs,
    float* __restrict__ out_sum,
    int D, int M
) {
    const int tok = blockIdx.x;
    if (tok >= M) return;
    const int tid = threadIdx.x;
    const float* base = pair_contribs + (size_t)tok * NC_MOE_K * D;
    float* dst = out_sum + (size_t)tok * D;
    if ((D & 3) == 0) {
        const int d4 = D >> 2;
        for (int v = tid; v < d4; v += 256) {
            const float4* base4 = reinterpret_cast<const float4*>(base);
            float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            #pragma unroll
            for (int k = 0; k < NC_MOE_K; ++k) {
                const float4 x = base4[(size_t)k * d4 + v];
                sum.x += x.x;
                sum.y += x.y;
                sum.z += x.z;
                sum.w += x.w;
            }
            reinterpret_cast<float4*>(dst)[v] = sum;
        }
    } else {
        for (int col = tid; col < D; col += 256) {
            float sum = 0.0f;
            #pragma unroll
            for (int k = 0; k < NC_MOE_K; ++k) {
                sum += base[(size_t)k * D + col];
            }
            dst[col] = sum;
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void nc_moe_sum_topk_bf16(
    const float* __restrict__ pair_contribs,
    __nv_bfloat16* __restrict__ out_bf16,
    int D, int M
) {
    const int tok = blockIdx.x;
    if (tok >= M) return;
    const int tid = threadIdx.x;
    const float* base = pair_contribs + (size_t)tok * NC_MOE_K * D;
    __nv_bfloat16* dst = out_bf16 + (size_t)tok * D;
    if ((D & 3) == 0) {
        const int d4 = D >> 2;
        const float4* base4 = reinterpret_cast<const float4*>(base);
        uint2* dst2 = reinterpret_cast<uint2*>(dst);
        for (int v = tid; v < d4; v += 256) {
            float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            #pragma unroll
            for (int k = 0; k < NC_MOE_K; ++k) {
                const float4 x = base4[(size_t)k * d4 + v];
                sum.x += x.x;
                sum.y += x.y;
                sum.z += x.z;
                sum.w += x.w;
            }
            const __nv_bfloat162 b0 = f2_to_bf162(sum.x, sum.y);
            const __nv_bfloat162 b1 = f2_to_bf162(sum.z, sum.w);
            dst2[v] = make_uint2(
                *reinterpret_cast<const uint32_t*>(&b0),
                *reinterpret_cast<const uint32_t*>(&b1));
        }
    } else {
        for (int col = tid; col < D; col += 256) {
            float sum = 0.0f;
            #pragma unroll
            for (int k = 0; k < NC_MOE_K; ++k) {
                sum += base[(size_t)k * D + col];
            }
            dst[col] = f32_to_bf16(sum);
        }
    }
}

// RMSNorm from an already-summed contiguous f32 latent row [M, D] to bf16.
// Mirrors nc_f32_to_rmsnorm_bf16 exactly, including the final bf16 rounding of the
// summed latent before the norm statistics and output scaling.
extern "C" __global__ __launch_bounds__(256) void nc_f32_vec_to_rmsnorm_bf16(
    const float* __restrict__ in_vec,
    const float* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out_bf16,
    int D, int M, float eps
) {
    const int tok = blockIdx.x;
    if (tok >= M) return;
    const int tid = threadIdx.x;
    const float* base = in_vec + (size_t)tok * D;
    __nv_bfloat16* y = out_bf16 + (size_t)tok * D;

    __shared__ float s_red[8];
    float vals[3];
    float ss = 0.0f;
    #pragma unroll
    for (int rep = 0; rep < 3; ++rep) {
        const int col = rep * 256 + tid;
        if (col < D) {
            const float vb = bf16_to_f32(f32_to_bf16(base[col]));
            vals[rep] = vb;
            ss = fmaf(vb, vb, ss);
        } else {
            vals[rep] = 0.0f;
        }
    }
    const float inv = rsqrtf(block_reduce_sum_256(ss, s_red) / (float)D + eps);
    #pragma unroll
    for (int rep = 0; rep < 3; ++rep) {
        const int col = rep * 256 + tid;
        if (col < D) {
            y[col] = f32_to_bf16(vals[rep] * inv * norm_w[col]);
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void nc_transpose_w2_nvfp4_col_major(
    const uint8_t* __restrict__ src_u8,
    const uint8_t* __restrict__ src_sc,
    uint8_t* __restrict__ dst_u8,
    uint8_t* __restrict__ dst_sc
) {
    const int kblk = blockIdx.x;
    const int eid = blockIdx.y;
    const int tid = threadIdx.x;
    const int r_in = tid >> 4;
    const int c_in = tid & 15;
    const uint32_t sub_mask = (r_in & 1) ? 0xFFFF0000u : 0x0000FFFFu;

    __shared__ float s_tile[16][17];

    for (int rblk = 0; rblk < NC_MOE_LAT / 16; ++rblk) {
        const int row = (rblk << 4) + r_in;
        const uint8_t byte = src_u8[((size_t)eid * NC_MOE_LAT + row) * (NC_MOE_INTER >> 1) + (kblk << 3) + (c_in >> 1)];
        const uint32_t nib = (c_in & 1) ? (byte >> 4) : (byte & 0xFu);
        const float sc = fp8_to_f32(src_sc[((size_t)eid * NC_MOE_LAT + row) * (NC_MOE_INTER >> 4) + kblk]);
        s_tile[c_in][r_in] = e2m1_to_f32(nib) * sc;
        __syncthreads();

        const int c_out = r_in;
        const int r_out = c_in;
        const float v = s_tile[c_out][r_out];
        float amax = fabsf(v);
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(sub_mask, amax, off));
        }
        const uint8_t sc_fp8 = (amax == 0.0f) ? 0u : f32_to_fp8_e4m3(amax * (1.0f / 6.0f));
        const float eff = fp8_to_f32(sc_fp8);
        const float inv = (eff == 0.0f) ? 0.0f : (1.0f / eff);
        const uint8_t qnib = f32_to_e2m1_nibble(v * inv);
        const uint8_t qhi = (uint8_t)__shfl_down_sync(sub_mask, (uint32_t)qnib, 1);

        const int col = (kblk << 4) + c_out;
        if ((r_out & 1) == 0) {
            dst_u8[((size_t)eid * NC_MOE_INTER + col) * (NC_MOE_LAT >> 1) + (rblk << 3) + (r_out >> 1)] =
                (qnib & 0xFu) | ((qhi & 0xFu) << 4);
        }
        if (r_out == 0) {
            dst_sc[((size_t)eid * NC_MOE_INTER + col) * (NC_MOE_LAT >> 4) + rblk] = sc_fp8;
        }
        __syncthreads();
    }
}

extern "C" __global__ __launch_bounds__(256, 6) void nc_moe_nvfp4_w2_colmajor_sparse(
    const uint8_t* __restrict__ w2_col_u8,
    const uint8_t* __restrict__ w2_col_sc,
    const float* __restrict__ w2_ts,
    const int32_t* __restrict__ top_ids,
    const float* __restrict__ top_w,
    const __nv_bfloat16* __restrict__ mid,
    float* __restrict__ out_pairs,
    int total_pairs
) {
    const int chunk = blockIdx.x;
    const int pair = blockIdx.y;
    if (pair >= total_pairs) return;

    const int eid = top_ids[pair];
    const float coeff = top_w[pair] * w2_ts[eid];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ uint16_t s_col[1024];
    __shared__ float s_val[1024];
    __shared__ int s_wcnt[8];
    __shared__ float s_red[8][256];

    const uint8_t* e_u8 = w2_col_u8 + ((size_t)eid * NC_MOE_INTER) * (NC_MOE_LAT >> 1) + (size_t)chunk * 128 + (lane << 2);
    const uint8_t* e_sc = w2_col_sc + ((size_t)eid * NC_MOE_INTER) * (NC_MOE_LAT >> 4) + (size_t)chunk * 16;
    const __nv_bfloat16* m_row = mid + (size_t)pair * NC_MOE_INTER;
    const uint64_t pol = createpolicy_l2_evict_first();

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    #pragma unroll 1
    for (int blk = 0; blk < NC_MOE_W2_SPARSE_BLKS; ++blk) {
        const int j0 = (blk << 10) + (tid << 2);
        const uint2 raw4 = *reinterpret_cast<const uint2*>(m_row + j0);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw4);
        const float2 f01 = bf162_to_f2(b2[0]);
        const float2 f23 = bf162_to_f2(b2[1]);
        const int nz0 = (f01.x > 0.0f) ? 1 : 0;
        const int nz1 = (f01.y > 0.0f) ? 1 : 0;
        const int nz2 = (f23.x > 0.0f) ? 1 : 0;
        const int nz3 = (f23.y > 0.0f) ? 1 : 0;
        const int cnt = nz0 + nz1 + nz2 + nz3;

        int pref = cnt;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int x = __shfl_up_sync(0xffffffffu, pref, off);
            if (lane >= off) pref += x;
        }
        if (lane == 31) s_wcnt[warp] = pref;
        __syncthreads();

        int w_base = 0;
        int nnz = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            const int wc = s_wcnt[w];
            if (w < warp) w_base += wc;
            nnz += wc;
        }
        if (nnz == 0) {
            __syncthreads();
            continue;
        }
        int dst_i = w_base + pref - cnt;
        if (nz0) { s_col[dst_i] = (uint16_t)(j0 + 0); s_val[dst_i] = f01.x; ++dst_i; }
        if (nz1) { s_col[dst_i] = (uint16_t)(j0 + 1); s_val[dst_i] = f01.y; ++dst_i; }
        if (nz2) { s_col[dst_i] = (uint16_t)(j0 + 2); s_val[dst_i] = f23.x; ++dst_i; }
        if (nz3) { s_col[dst_i] = (uint16_t)(j0 + 3); s_val[dst_i] = f23.y; ++dst_i; }
        __syncthreads();

        int k = warp;
        if (k < nnz) {
            const int col0 = (int)s_col[k];
            float xv0 = s_val[k];
            uint32_t raw0 = nc_moe_ld_cs_u32_pol(reinterpret_cast<const uint32_t*>(e_u8 + (size_t)col0 * 384), pol);
            uint8_t sc0 = (lane < 16) ? __ldg(&e_sc[(size_t)col0 * 48 + lane]) : 0u;
            #pragma unroll 1
            while (k < nnz) {
                const int nk = k + 8;
                uint32_t raw1 = 0u;
                uint8_t sc1 = 0u;
                float xv1 = 0.0f;
                if (nk < nnz) {
                    const int col1 = (int)s_col[nk];
                    xv1 = s_val[nk];
                    raw1 = nc_moe_ld_cs_u32_pol(reinterpret_cast<const uint32_t*>(e_u8 + (size_t)col1 * 384), pol);
                    sc1 = (lane < 16) ? __ldg(&e_sc[(size_t)col1 * 48 + lane]) : 0u;
                }
                const float sc_cur = __shfl_sync(0xffffffffu, fp8_to_f32(sc0), lane >> 1);
                const float xsc = xv0 * sc_cur;
                const float2 w01 = __half22float2(decode_fp4x2_to_h2((uint8_t)(raw0 & 0xFFu)));
                const float2 w23 = __half22float2(decode_fp4x2_to_h2((uint8_t)((raw0 >> 8) & 0xFFu)));
                const float2 w45 = __half22float2(decode_fp4x2_to_h2((uint8_t)((raw0 >> 16) & 0xFFu)));
                const float2 w67 = __half22float2(decode_fp4x2_to_h2((uint8_t)(raw0 >> 24)));
                a0 = fmaf(w01.x, xsc, a0); a1 = fmaf(w01.y, xsc, a1);
                a2 = fmaf(w23.x, xsc, a2); a3 = fmaf(w23.y, xsc, a3);
                a4 = fmaf(w45.x, xsc, a4); a5 = fmaf(w45.y, xsc, a5);
                a6 = fmaf(w67.x, xsc, a6); a7 = fmaf(w67.y, xsc, a7);
                raw0 = raw1; sc0 = sc1; xv0 = xv1;
                k = nk;
            }
        }
        __syncthreads();
    }

    s_red[warp][(lane << 3) + 0] = a0;
    s_red[warp][(lane << 3) + 1] = a1;
    s_red[warp][(lane << 3) + 2] = a2;
    s_red[warp][(lane << 3) + 3] = a3;
    s_red[warp][(lane << 3) + 4] = a4;
    s_red[warp][(lane << 3) + 5] = a5;
    s_red[warp][(lane << 3) + 6] = a6;
    s_red[warp][(lane << 3) + 7] = a7;
    __syncthreads();

    const float sum = s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid]
                    + s_red[4][tid] + s_red[5][tid] + s_red[6][tid] + s_red[7][tid];
    out_pairs[(size_t)pair * NC_MOE_LAT + (chunk << 8) + tid] = sum * coeff;
}

extern "C" __global__ __launch_bounds__(128, 6) void nc_moe_nvfp4_w2_colmajor_grouped_b16(
    const uint8_t* __restrict__ w2_col_u8,
    const uint8_t* __restrict__ w2_col_sc,
    const float* __restrict__ w2_ts,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_len,
    const int32_t* __restrict__ sorted_pairs,
    const float* __restrict__ top_w,
    const __nv_bfloat16* __restrict__ mid,
    float* __restrict__ out_pairs,
    const int32_t* __restrict__ d_num_tiles
) {
    const int nt = *d_num_tiles;
    const int chunk = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_m[4][128];
    __shared__ uint16_t s_acols[128];
    __shared__ int s_nnz;
    __shared__ float s_red[4][128];

    const uint64_t pol = createpolicy_l2_evict_first();
    const uint32_t sc_word_src = lane >> 4;
    const int sc_byte_shift = ((lane >> 2) & 3) << 3;

    for (int tile = blockIdx.y; tile < nt; tile += gridDim.y) {
        const int eid = tile_expert[tile];
        const int st = tile_start[tile];
        const int ln = tile_len[tile];
        const float ts = w2_ts[eid];

        const uint8_t* e_u8 = w2_col_u8 + ((size_t)eid * NC_MOE_INTER) * (NC_MOE_LAT >> 1) + (size_t)chunk * 64 + (lane << 1);
        const uint8_t* e_sc = w2_col_sc + ((size_t)eid * NC_MOE_INTER) * (NC_MOE_LAT >> 4) + (size_t)chunk * 8;

        for (int h0 = 0; h0 < ln; h0 += 4) {
            const int hln = min(4, ln - h0);
            int pairs[4];
            float coeffs[4];
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                if (b < hln) {
                    pairs[b] = sorted_pairs[st + h0 + b];
                    coeffs[b] = top_w[pairs[b]] * ts;
                } else {
                    pairs[b] = 0;
                    coeffs[b] = 0.0f;
                }
            }

            float a0_0 = 0.0f, a1_0 = 0.0f, a2_0 = 0.0f, a3_0 = 0.0f;
            float a0_1 = 0.0f, a1_1 = 0.0f, a2_1 = 0.0f, a3_1 = 0.0f;
            float a0_2 = 0.0f, a1_2 = 0.0f, a2_2 = 0.0f, a3_2 = 0.0f;
            float a0_3 = 0.0f, a1_3 = 0.0f, a2_3 = 0.0f, a3_3 = 0.0f;

            #pragma unroll 1
            for (int c0 = 0; c0 < NC_MOE_INTER; c0 += 128) {
                uint8_t any = 0u;
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    float v = 0.0f;
                    if (b < hln) {
                        v = bf16_to_f32(mid[(size_t)pairs[b] * NC_MOE_INTER + c0 + tid]);
                        if (v > 0.0f) any = 1u;
                    }
                    s_m[b][tid] = v;
                }
                if (tid == 0) s_nnz = 0;
                __syncthreads();
                if (any) {
                    const int idx = atomicAdd(&s_nnz, 1);
                    s_acols[idx] = (uint16_t)tid;
                }
                __syncthreads();

                const int nnz = s_nnz;
                for (int k = warp; k < nnz; k += 4) {
                    const int lc = (int)s_acols[k];
                    const int col = c0 + lc;
                    const uint16_t raw16 = nc_moe_ld_cs_u16_pol(
                        reinterpret_cast<const uint16_t*>(e_u8 + (size_t)col * 384), pol);
                    const uint32_t sc4 = (lane < 2)
                        ? *(reinterpret_cast<const uint32_t*>(e_sc + (size_t)col * 48) + lane)
                        : 0u;
                    const uint32_t sc_word = __shfl_sync(0xffffffffu, sc4, sc_word_src);
                    const float sc = fp8_to_f32((uint8_t)((sc_word >> sc_byte_shift) & 0xFFu));
                    const float2 w01 = __half22float2(decode_fp4x2_to_h2((uint8_t)(raw16 & 0xFFu)));
                    const float2 w23 = __half22float2(decode_fp4x2_to_h2((uint8_t)(raw16 >> 8)));
                    const float v0 = s_m[0][lc] * sc;
                    if (v0 > 0.0f) {
                        a0_0 = fmaf(w01.x, v0, a0_0); a1_0 = fmaf(w01.y, v0, a1_0);
                        a2_0 = fmaf(w23.x, v0, a2_0); a3_0 = fmaf(w23.y, v0, a3_0);
                    }
                    const float v1 = s_m[1][lc] * sc;
                    if (v1 > 0.0f) {
                        a0_1 = fmaf(w01.x, v1, a0_1); a1_1 = fmaf(w01.y, v1, a1_1);
                        a2_1 = fmaf(w23.x, v1, a2_1); a3_1 = fmaf(w23.y, v1, a3_1);
                    }
                    const float v2 = s_m[2][lc] * sc;
                    if (v2 > 0.0f) {
                        a0_2 = fmaf(w01.x, v2, a0_2); a1_2 = fmaf(w01.y, v2, a1_2);
                        a2_2 = fmaf(w23.x, v2, a2_2); a3_2 = fmaf(w23.y, v2, a3_2);
                    }
                    const float v3 = s_m[3][lc] * sc;
                    if (v3 > 0.0f) {
                        a0_3 = fmaf(w01.x, v3, a0_3); a1_3 = fmaf(w01.y, v3, a1_3);
                        a2_3 = fmaf(w23.x, v3, a2_3); a3_3 = fmaf(w23.y, v3, a3_3);
                    }
                }
                __syncthreads();
            }

            const float o0[4] = {a0_0, a0_1, a0_2, a0_3};
            const float o1[4] = {a1_0, a1_1, a1_2, a1_3};
            const float o2[4] = {a2_0, a2_1, a2_2, a2_3};
            const float o3[4] = {a3_0, a3_1, a3_2, a3_3};
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                if (b < hln) {
                    s_red[warp][(lane << 2) + 0] = o0[b];
                    s_red[warp][(lane << 2) + 1] = o1[b];
                    s_red[warp][(lane << 2) + 2] = o2[b];
                    s_red[warp][(lane << 2) + 3] = o3[b];
                    __syncthreads();
                    const float sum = s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid];
                    out_pairs[(size_t)pairs[b] * NC_MOE_LAT + (chunk << 7) + tid] = sum * coeffs[b];
                    __syncthreads();
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void nc_moe_nvfp4_w1_grouped_b64_mxf4(
    const uint8_t* __restrict__ w1_u8,
    const uint8_t* __restrict__ w1_sc,
    const float* __restrict__ w1_ts,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_len,
    const int32_t* __restrict__ sorted_pairs,
    const __nv_bfloat16* __restrict__ X,
    __nv_bfloat16* __restrict__ mid,
    const int32_t* __restrict__ d_num_tiles
) {
    const int nt = *d_num_tiles;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int t4 = lane & 3;
    const int row_base = blockIdx.x * 64 + warp * 16;
    if (blockIdx.x * 64 >= NC_MOE_INTER) return;
    const int row_a = row_base + gid;
    const int row_b = row_a + 8;
    const uint64_t pol = createpolicy_l2_evict_first();

    __shared__ __align__(16) uint8_t s_x_pt[64][128];
    __shared__ __align__(16) uint8_t s_x_sc[64][16];
    __shared__ float s_x_ts[64];
    __shared__ int32_t s_pairs[64];

    for (int tile = blockIdx.y; tile < nt; tile += gridDim.y) {
        const int eid = tile_expert[tile];
        const int st = tile_start[tile];
        const int ln = min(64, tile_len[tile]);
        if (ln <= 0) continue;
        const int ln_pad = (ln + 7) & ~7;
        const float ts = w1_ts[eid];

        if (tid < ln) {
            s_pairs[tid] = sorted_pairs[st + tid];
        }
        __syncthreads();

        float acc[8][4];
        #pragma unroll
        for (int ht = 0; ht < 8; ++ht) {
            acc[ht][0] = 0.0f; acc[ht][1] = 0.0f; acc[ht][2] = 0.0f; acc[ht][3] = 0.0f;
        }

        #pragma unroll 1
        for (int k_outer = 0; k_outer < 3; ++k_outer) {
            const int k0 = k_outer << 8;
            for (int b = warp; b < ln_pad; b += 4) {
                const bool valid = (b < ln);
                const int tok = valid ? (s_pairs[b] / NC_MOE_K) : 0;
                nc_moe_quant_bf16_k256_to_mxf4_pt(
                    X + (size_t)tok * NC_MOE_LAT + k0,
                    valid, lane, b & 1, s_x_pt[b], s_x_sc[b], s_x_ts[b]);
            }
            __syncthreads();

            const size_t e_row_base = (size_t)eid * NC_MOE_INTER;
            {
                const int r_a = row_base + gid;
                const int r_b = r_a + 8;
                const size_t w_off = (size_t)k_outer * 128;
                const uint8_t* wa_p = w1_u8 + (e_row_base + r_a) * (NC_MOE_LAT >> 1) + w_off;
                const uint8_t* wb_p = w1_u8 + (e_row_base + r_b) * (NC_MOE_LAT >> 1) + w_off;
                const uint8_t* ws_p = w1_sc + (e_row_base + ((t4 & 1) ? r_b : r_a)) * (NC_MOE_LAT >> 4) + (size_t)k_outer * 16;
                uint4 wa0 = nc_moe_ld_cs_u4_pol(reinterpret_cast<const uint4*>(wa_p) + t4, pol);
                uint4 wb0 = nc_moe_ld_cs_u4_pol(reinterpret_cast<const uint4*>(wb_p) + t4, pol);
                const uint2 sfa0 = __ldg(reinterpret_cast<const uint2*>(ws_p));
                const int xv0_u4 = t4 ^ ((gid & 1) << 2);
                nc_moe_mxf4_xpose4(wa0, t4);
                nc_moe_mxf4_xpose4(wb0, t4);
                #pragma unroll
                for (int ht = 0; ht < 8; ++ht) {
                    const int rb = ht * 8;
                    if (rb < ln) {
                        const uint4 xv = *reinterpret_cast<const uint4*>(&s_x_pt[rb + gid][xv0_u4 << 4]);
                        const uint2 sfb = *reinterpret_cast<const uint2*>(&s_x_sc[rb + gid][0]);
                        float t0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        nc_moe_mma_m16n8k64_nvfp4(t0, wa0.x, wb0.x, wa0.y, wb0.y, xv.x, xv.y, sfa0.x, sfb.x, t0);
                        nc_moe_mma_m16n8k64_nvfp4(t0, wa0.z, wb0.z, wa0.w, wb0.w, xv.z, xv.w, sfa0.y, sfb.y, t0);
                        const float ts0 = s_x_ts[rb + t4 * 2];
                        const float ts1 = s_x_ts[rb + t4 * 2 + 1];
                        acc[ht][0] = fmaf(t0[0], ts0, acc[ht][0]);
                        acc[ht][1] = fmaf(t0[1], ts1, acc[ht][1]);
                        acc[ht][2] = fmaf(t0[2], ts0, acc[ht][2]);
                        acc[ht][3] = fmaf(t0[3], ts1, acc[ht][3]);
                    }
                }
            }

            {
                const int r_a = row_base + gid;
                const int r_b = r_a + 8;
                const size_t w_off = (size_t)k_outer * 128 + 64;
                const uint8_t* wa_p = w1_u8 + (e_row_base + r_a) * (NC_MOE_LAT >> 1) + w_off;
                const uint8_t* wb_p = w1_u8 + (e_row_base + r_b) * (NC_MOE_LAT >> 1) + w_off;
                const uint8_t* ws_p = w1_sc + (e_row_base + ((t4 & 1) ? r_b : r_a)) * (NC_MOE_LAT >> 4) + (size_t)k_outer * 16 + 8;
                uint4 wa1 = nc_moe_ld_cs_u4_pol(reinterpret_cast<const uint4*>(wa_p) + t4, pol);
                uint4 wb1 = nc_moe_ld_cs_u4_pol(reinterpret_cast<const uint4*>(wb_p) + t4, pol);
                const uint2 sfa1 = __ldg(reinterpret_cast<const uint2*>(ws_p));
                const int xv1_u4 = (4 + t4) ^ ((gid & 1) << 2);
                nc_moe_mxf4_xpose4(wa1, t4);
                nc_moe_mxf4_xpose4(wb1, t4);
                #pragma unroll
                for (int ht = 0; ht < 8; ++ht) {
                    const int rb = ht * 8;
                    if (rb < ln) {
                        const uint4 xv = *reinterpret_cast<const uint4*>(&s_x_pt[rb + gid][xv1_u4 << 4]);
                        const uint2 sfb = *reinterpret_cast<const uint2*>(&s_x_sc[rb + gid][8]);
                        float t1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        nc_moe_mma_m16n8k64_nvfp4(t1, wa1.x, wb1.x, wa1.y, wb1.y, xv.x, xv.y, sfa1.x, sfb.x, t1);
                        nc_moe_mma_m16n8k64_nvfp4(t1, wa1.z, wb1.z, wa1.w, wb1.w, xv.z, xv.w, sfa1.y, sfb.y, t1);
                        const float ts0 = s_x_ts[rb + t4 * 2];
                        const float ts1 = s_x_ts[rb + t4 * 2 + 1];
                        acc[ht][0] = fmaf(t1[0], ts0, acc[ht][0]);
                        acc[ht][1] = fmaf(t1[1], ts1, acc[ht][1]);
                        acc[ht][2] = fmaf(t1[2], ts0, acc[ht][2]);
                        acc[ht][3] = fmaf(t1[3], ts1, acc[ht][3]);
                    }
                }
            }
            if (k_outer < 2) __syncthreads();
        }

        #pragma unroll
        for (int ht = 0; ht < 8; ++ht) {
            const int b0 = ht * 8 + t4 * 2;
            const int b1 = b0 + 1;
            if (b0 < ln) {
                const size_t p0 = (size_t)s_pairs[b0] * NC_MOE_INTER;
                mid[p0 + row_a] = f32_to_bf16(clamped_relu2_f(acc[ht][0] * ts));
                mid[p0 + row_b] = f32_to_bf16(clamped_relu2_f(acc[ht][2] * ts));
            }
            if (b1 < ln) {
                const size_t p1 = (size_t)s_pairs[b1] * NC_MOE_INTER;
                mid[p1 + row_a] = f32_to_bf16(clamped_relu2_f(acc[ht][1] * ts));
                mid[p1 + row_b] = f32_to_bf16(clamped_relu2_f(acc[ht][3] * ts));
            }
        }
        if (tile + gridDim.y < nt) __syncthreads();
    }
}

__device__ __forceinline__ void nc_moe_st_cs_f2(float* ptr, float x, float y) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    asm volatile("st.global.cs.v2.f32 [%0], {%1, %2};" :: "l"(ptr), "f"(x), "f"(y));
#else
    *reinterpret_cast<float2*>(ptr) = make_float2(x, y);
#endif
}

__device__ __forceinline__ int nc_w2_tc_swz(int n, int c) {
    return (c + ((n & 7) << 1) + (n >> 3)) & 15;
}

__device__ __forceinline__ void nc_w2_tc_store_pair(
    uint32_t (&s_w_t)[128][16],
    int col_l,
    int r16,
    uint32_t raw_e,
    uint32_t sc_e_word,
    uint32_t raw_o,
    uint32_t sc_o_word,
    int sc_byte_shift
) {
    const __half sc_he = __nv_cvt_fp8_to_halfraw((uint8_t)((sc_e_word >> sc_byte_shift) & 0xFFu), __NV_E4M3);
    const __half sc_ho = __nv_cvt_fp8_to_halfraw((uint8_t)((sc_o_word >> sc_byte_shift) & 0xFFu), __NV_E4M3);
    const __half2 sc_e2 = __half2half2(sc_he);
    const __half2 sc_o2 = __half2half2(sc_ho);
    const __half2 e0 = __hmul2(decode_fp4x2_to_h2((uint8_t)(raw_e & 0xFFu)), sc_e2);
    const __half2 e1 = __hmul2(decode_fp4x2_to_h2((uint8_t)((raw_e >> 8) & 0xFFu)), sc_e2);
    const __half2 e2 = __hmul2(decode_fp4x2_to_h2((uint8_t)((raw_e >> 16) & 0xFFu)), sc_e2);
    const __half2 e3 = __hmul2(decode_fp4x2_to_h2((uint8_t)(raw_e >> 24)), sc_e2);
    const __half2 o0 = __hmul2(decode_fp4x2_to_h2((uint8_t)(raw_o & 0xFFu)), sc_o2);
    const __half2 o1 = __hmul2(decode_fp4x2_to_h2((uint8_t)((raw_o >> 8) & 0xFFu)), sc_o2);
    const __half2 o2 = __hmul2(decode_fp4x2_to_h2((uint8_t)((raw_o >> 16) & 0xFFu)), sc_o2);
    const __half2 o3 = __hmul2(decode_fp4x2_to_h2((uint8_t)(raw_o >> 24)), sc_o2);
    const int nb = r16 << 3;
    s_w_t[nb + 0][nc_w2_tc_swz(nb + 0, col_l)] = h2_to_u32(__halves2half2(__low2half(e0), __low2half(o0)));
    s_w_t[nb + 1][nc_w2_tc_swz(nb + 1, col_l)] = h2_to_u32(__halves2half2(__high2half(e0), __high2half(o0)));
    s_w_t[nb + 2][nc_w2_tc_swz(nb + 2, col_l)] = h2_to_u32(__halves2half2(__low2half(e1), __low2half(o1)));
    s_w_t[nb + 3][nc_w2_tc_swz(nb + 3, col_l)] = h2_to_u32(__halves2half2(__high2half(e1), __high2half(o1)));
    s_w_t[nb + 4][nc_w2_tc_swz(nb + 4, col_l)] = h2_to_u32(__halves2half2(__low2half(e2), __low2half(o2)));
    s_w_t[nb + 5][nc_w2_tc_swz(nb + 5, col_l)] = h2_to_u32(__halves2half2(__high2half(e2), __high2half(o2)));
    s_w_t[nb + 6][nc_w2_tc_swz(nb + 6, col_l)] = h2_to_u32(__halves2half2(__low2half(e3), __low2half(o3)));
    s_w_t[nb + 7][nc_w2_tc_swz(nb + 7, col_l)] = h2_to_u32(__halves2half2(__high2half(e3), __high2half(o3)));
}

extern "C" __global__ __launch_bounds__(256, 3) void nc_moe_nvfp4_w2_colmajor_grouped_tc(
    const uint8_t* __restrict__ w2_col_u8,
    const uint8_t* __restrict__ w2_col_sc,
    const float* __restrict__ w2_ts,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_len,
    const int32_t* __restrict__ sorted_pairs,
    const float* __restrict__ top_w,
    const __nv_bfloat16* __restrict__ mid,
    float* __restrict__ out_pairs,
    const int32_t* __restrict__ d_num_tiles
) {
    const int nt = *d_num_tiles;
    const int chunk = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int t4 = lane & 3;
    const int col_l = tid >> 4;
    const int r16 = tid & 15;
    const int sc_src_lane = (lane & 16) | (r16 >> 3);
    const int sc_byte_shift = ((r16 >> 1) & 3) << 3;
    const uint64_t pol = createpolicy_l2_evict_first();

    __shared__ __align__(16) uint32_t s_w_t[2][128][16];
    __shared__ __align__(16) __half s_m[2][64][40];
    __shared__ int32_t s_pairs[64];
    __shared__ float s_coeffs[64];

    for (int tile = blockIdx.y; tile < nt; tile += gridDim.y) {
        const int eid = tile_expert[tile];
        const int st = tile_start[tile];
        const int ln = min(64, tile_len[tile]);
        if (ln <= 0) continue;
        const int n_mtiles = (ln + 15) >> 4;
        const int m_pad = n_mtiles << 4;
        const float ts = w2_ts[eid];

        if (tid < ln) {
            const int p = sorted_pairs[st + tid];
            s_pairs[tid] = p;
            s_coeffs[tid] = top_w[p] * ts;
        }
        __syncthreads();

        const uint8_t* e_u8 = w2_col_u8 + ((size_t)eid * NC_MOE_INTER) * (NC_MOE_LAT >> 1)
                            + (size_t)chunk * 64 + (r16 << 2);
        const uint8_t* e_sc = w2_col_sc + ((size_t)eid * NC_MOE_INTER) * (NC_MOE_LAT >> 4)
                            + (size_t)chunk * 8;

        float acc[4][2][4];
        #pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            #pragma unroll
            for (int nt_i = 0; nt_i < 2; ++nt_i) {
                acc[mt][nt_i][0] = 0.0f; acc[mt][nt_i][1] = 0.0f;
                acc[mt][nt_i][2] = 0.0f; acc[mt][nt_i][3] = 0.0f;
            }
        }

        const int m_idx = tid >> 2;
        const int seg = tid & 3;
        const int m_pair = (m_idx < ln) ? s_pairs[m_idx] : 0;
        const __nv_bfloat16* m_ptr = mid + (size_t)m_pair * NC_MOE_INTER + (seg << 3);

        {
            const int col_e = col_l << 1;
            const int col_o = col_e + 1;
            const uint32_t raw_e = nc_moe_ld_cs_u32_pol(
                reinterpret_cast<const uint32_t*>(e_u8 + (size_t)col_e * 384), pol);
            const uint32_t raw_o = nc_moe_ld_cs_u32_pol(
                reinterpret_cast<const uint32_t*>(e_u8 + (size_t)col_o * 384), pol);
            const uint32_t sc_e0 = (r16 < 2)
                ? __ldg(reinterpret_cast<const uint32_t*>(e_sc + (size_t)col_e * 48) + r16)
                : 0u;
            const uint32_t sc_o0 = (r16 < 2)
                ? __ldg(reinterpret_cast<const uint32_t*>(e_sc + (size_t)col_o * 48) + r16)
                : 0u;
            const uint4 x0 = (m_idx < ln)
                ? *reinterpret_cast<const uint4*>(m_ptr)
                : make_uint4(0u, 0u, 0u, 0u);
            const uint32_t sc_we = __shfl_sync(0xffffffffu, sc_e0, sc_src_lane);
            const uint32_t sc_wo = __shfl_sync(0xffffffffu, sc_o0, sc_src_lane);
            nc_w2_tc_store_pair(s_w_t[0], col_l, r16, raw_e, sc_we, raw_o, sc_wo, sc_byte_shift);
            if (m_idx < m_pad) {
                *reinterpret_cast<uint4*>(&s_m[0][m_idx][seg << 3]) =
                    (m_idx < ln) ? bf16x8_to_fp16x8(x0) : make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        const int n_warp_base = warp * 16;
        const int n0 = n_warp_base + grp;
        const int n1 = n_warp_base + 8 + grp;
        #pragma unroll 1
        for (int c0 = 0; c0 < NC_MOE_INTER; c0 += 32) {
            const int cur = (c0 >> 5) & 1;
            const int nxt = cur ^ 1;
            const bool has_next = (c0 + 32 < NC_MOE_INTER);
            uint32_t raw_en = 0u, raw_on = 0u, sc_en = 0u, sc_on = 0u;
            uint4 x_n = make_uint4(0u, 0u, 0u, 0u);
            if (has_next) {
                const int col_en = c0 + 32 + (col_l << 1);
                const int col_on = col_en + 1;
                raw_en = nc_moe_ld_cs_u32_pol(
                    reinterpret_cast<const uint32_t*>(e_u8 + (size_t)col_en * 384), pol);
                raw_on = nc_moe_ld_cs_u32_pol(
                    reinterpret_cast<const uint32_t*>(e_u8 + (size_t)col_on * 384), pol);
                sc_en = (r16 < 2)
                    ? __ldg(reinterpret_cast<const uint32_t*>(e_sc + (size_t)col_en * 48) + r16)
                    : 0u;
                sc_on = (r16 < 2)
                    ? __ldg(reinterpret_cast<const uint32_t*>(e_sc + (size_t)col_on * 48) + r16)
                    : 0u;
                if (m_idx < ln) {
                    x_n = *reinterpret_cast<const uint4*>(m_ptr + c0 + 32);
                }
            }

            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int kc0 = (sub << 3) + t4;
                const int kc1 = kc0 + 4;
                uint32_t b0[2], b1[2];
                b0[0] = s_w_t[cur][n0][nc_w2_tc_swz(n0, kc0)];
                b0[1] = s_w_t[cur][n0][nc_w2_tc_swz(n0, kc1)];
                b1[0] = s_w_t[cur][n1][nc_w2_tc_swz(n1, kc0)];
                b1[1] = s_w_t[cur][n1][nc_w2_tc_swz(n1, kc1)];
                const int k_lo = (sub << 4) + (t4 << 1);
                const int k_hi = k_lo + 8;

                #pragma unroll
                for (int mt = 0; mt < 4; ++mt) {
                    if (mt < n_mtiles) {
                        const int m0 = mt * 16;
                        uint32_t a[4];
                        a[0] = *reinterpret_cast<const uint32_t*>(&s_m[cur][m0 + grp][k_lo]);
                        a[1] = *reinterpret_cast<const uint32_t*>(&s_m[cur][m0 + grp + 8][k_lo]);
                        a[2] = *reinterpret_cast<const uint32_t*>(&s_m[cur][m0 + grp][k_hi]);
                        a[3] = *reinterpret_cast<const uint32_t*>(&s_m[cur][m0 + grp + 8][k_hi]);
                        mma_m16n8k16_f32_f16(acc[mt][0], a, b0, acc[mt][0]);
                        mma_m16n8k16_f32_f16(acc[mt][1], a, b1, acc[mt][1]);
                    }
                }
            }

            if (has_next) {
                const uint32_t sc_we = __shfl_sync(0xffffffffu, sc_en, sc_src_lane);
                const uint32_t sc_wo = __shfl_sync(0xffffffffu, sc_on, sc_src_lane);
                nc_w2_tc_store_pair(s_w_t[nxt], col_l, r16, raw_en, sc_we, raw_on, sc_wo, sc_byte_shift);
                if (m_idx < m_pad) {
                    *reinterpret_cast<uint4*>(&s_m[nxt][m_idx][seg << 3]) =
                        (m_idx < ln) ? bf16x8_to_fp16x8(x_n) : make_uint4(0u, 0u, 0u, 0u);
                }
                __syncthreads();
            }
        }

        const int out_n0 = chunk * 128 + n_warp_base + t4 * 2;
        const int out_n1 = out_n0 + 8;
        #pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            if (mt < n_mtiles) {
                const int mr0 = mt * 16 + grp;
                const int mr1 = mr0 + 8;
                if (mr0 < ln) {
                    const float cf = s_coeffs[mr0];
                    float* dst = out_pairs + (size_t)s_pairs[mr0] * NC_MOE_LAT;
                    nc_moe_st_cs_f2(dst + out_n0, acc[mt][0][0] * cf, acc[mt][0][1] * cf);
                    nc_moe_st_cs_f2(dst + out_n1, acc[mt][1][0] * cf, acc[mt][1][1] * cf);
                }
                if (mr1 < ln) {
                    const float cf = s_coeffs[mr1];
                    float* dst = out_pairs + (size_t)s_pairs[mr1] * NC_MOE_LAT;
                    nc_moe_st_cs_f2(dst + out_n0, acc[mt][0][2] * cf, acc[mt][0][3] * cf);
                    nc_moe_st_cs_f2(dst + out_n1, acc[mt][1][2] * cf, acc[mt][1][3] * cf);
                }
            }
        }
        if (tile + gridDim.y < nt) __syncthreads();
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void nc_moe_nvfp4_w2_colmajor_grouped_sparse_union(
    const uint8_t* __restrict__ w2_col_u8,
    const uint8_t* __restrict__ w2_col_sc,
    const float* __restrict__ w2_ts,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_len,
    const int32_t* __restrict__ sorted_pairs,
    const float* __restrict__ top_w,
    const __nv_bfloat16* __restrict__ mid,
    float* __restrict__ out_pairs,
    const int32_t* __restrict__ d_num_tiles
) {
    const int nt = *d_num_tiles;
    const int chunk = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int subw = tid >> 4;
    const int l16 = tid & 15;
    const uint64_t pol = createpolicy_l2_evict_first();

    __shared__ float s_m[8][128];
    __shared__ uint16_t s_acols[128];
    __shared__ int s_wcnt[4];
    __shared__ float s_red[8][128];

    for (int tile = blockIdx.y; tile < nt; tile += gridDim.y) {
        const int eid = tile_expert[tile];
        const int st = tile_start[tile];
        const int ln = min(8, tile_len[tile]);
        if (ln <= 0) continue;
        const float ts = w2_ts[eid];

        int pairs[8];
        float coeffs[8];
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            if (b < ln) {
                pairs[b] = sorted_pairs[st + b];
                coeffs[b] = top_w[pairs[b]] * ts;
            } else {
                pairs[b] = 0;
                coeffs[b] = 0.0f;
            }
        }

        const uint8_t* e_u8 = w2_col_u8 + ((size_t)eid * NC_MOE_INTER) * (NC_MOE_LAT >> 1)
                            + (size_t)chunk * 64 + (l16 << 2);
        const uint8_t* e_sc = w2_col_sc + ((size_t)eid * NC_MOE_INTER) * (NC_MOE_LAT >> 4)
                            + (size_t)chunk * 8;

        if (ln == 1) {
            float a[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            const __nv_bfloat16* m_row = mid + (size_t)pairs[0] * NC_MOE_INTER;
            #pragma unroll 1
            for (int c0 = 0; c0 < NC_MOE_INTER; c0 += 128) {
                const float v = bf16_to_f32(m_row[c0 + tid]);
                s_m[0][tid] = v;
                const int nz = (v > 0.0f) ? 1 : 0;
                int pref = nz;
                #pragma unroll
                for (int off = 1; off < 32; off <<= 1) {
                    const int x = __shfl_up_sync(0xffffffffu, pref, off);
                    if (lane >= off) pref += x;
                }
                if (lane == 31) s_wcnt[warp] = pref;
                __syncthreads();
                int w_base = 0;
                int nnz = 0;
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    const int wc = s_wcnt[w];
                    if (w < warp) w_base += wc;
                    nnz += wc;
                }
                if (nz) s_acols[w_base + pref - 1] = (uint16_t)tid;
                __syncthreads();
                for (int k = subw; k < nnz; k += 8) {
                    const int lc = (int)s_acols[k];
                    const int col = c0 + lc;
                    const uint32_t raw32 = nc_moe_ld_cs_u32_pol(
                        reinterpret_cast<const uint32_t*>(e_u8 + (size_t)col * 384), pol);
                    const float sc = fp8_to_f32(e_sc[(size_t)col * 48 + (l16 >> 1)]);
                    const float xsc = s_m[0][lc] * sc;
                    const float2 w01 = __half22float2(decode_fp4x2_to_h2((uint8_t)(raw32 & 0xFFu)));
                    const float2 w23 = __half22float2(decode_fp4x2_to_h2((uint8_t)((raw32 >> 8) & 0xFFu)));
                    const float2 w45 = __half22float2(decode_fp4x2_to_h2((uint8_t)((raw32 >> 16) & 0xFFu)));
                    const float2 w67 = __half22float2(decode_fp4x2_to_h2((uint8_t)(raw32 >> 24)));
                    a[0] = fmaf(w01.x, xsc, a[0]); a[1] = fmaf(w01.y, xsc, a[1]);
                    a[2] = fmaf(w23.x, xsc, a[2]); a[3] = fmaf(w23.y, xsc, a[3]);
                    a[4] = fmaf(w45.x, xsc, a[4]); a[5] = fmaf(w45.y, xsc, a[5]);
                    a[6] = fmaf(w67.x, xsc, a[6]); a[7] = fmaf(w67.y, xsc, a[7]);
                }
                __syncthreads();
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) s_red[subw][(l16 << 3) + j] = a[j];
            __syncthreads();
            const float sum = s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid]
                            + s_red[4][tid] + s_red[5][tid] + s_red[6][tid] + s_red[7][tid];
            out_pairs[(size_t)pairs[0] * NC_MOE_LAT + (chunk << 7) + tid] = sum * coeffs[0];
            __syncthreads();
            continue;
        }

        float acc[8][8];
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) acc[b][j] = 0.0f;
        }

        #pragma unroll 1
        for (int c0 = 0; c0 < NC_MOE_INTER; c0 += 128) {
            int any = 0;
            #pragma unroll
            for (int b = 0; b < 8; ++b) {
                float v = 0.0f;
                if (b < ln) {
                    v = bf16_to_f32(mid[(size_t)pairs[b] * NC_MOE_INTER + c0 + tid]);
                    if (v > 0.0f) any = 1;
                }
                s_m[b][tid] = v;
            }
            int pref = any;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const int x = __shfl_up_sync(0xffffffffu, pref, off);
                if (lane >= off) pref += x;
            }
            if (lane == 31) s_wcnt[warp] = pref;
            __syncthreads();
            int w_base = 0;
            int nnz = 0;
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                const int wc = s_wcnt[w];
                if (w < warp) w_base += wc;
                nnz += wc;
            }
            if (any) s_acols[w_base + pref - 1] = (uint16_t)tid;
            __syncthreads();
            for (int k = subw; k < nnz; k += 8) {
                const int lc = (int)s_acols[k];
                const int col = c0 + lc;
                const uint32_t raw32 = nc_moe_ld_cs_u32_pol(
                    reinterpret_cast<const uint32_t*>(e_u8 + (size_t)col * 384), pol);
                const float sc = fp8_to_f32(e_sc[(size_t)col * 48 + (l16 >> 1)]);
                const float2 w01 = __half22float2(decode_fp4x2_to_h2((uint8_t)(raw32 & 0xFFu)));
                const float2 w23 = __half22float2(decode_fp4x2_to_h2((uint8_t)((raw32 >> 8) & 0xFFu)));
                const float2 w45 = __half22float2(decode_fp4x2_to_h2((uint8_t)((raw32 >> 16) & 0xFFu)));
                const float2 w67 = __half22float2(decode_fp4x2_to_h2((uint8_t)(raw32 >> 24)));
                #pragma unroll
                for (int b = 0; b < 8; ++b) {
                    if (b < ln) {
                        const float vb = s_m[b][lc] * sc;
                        if (vb > 0.0f) {
                            acc[b][0] = fmaf(w01.x, vb, acc[b][0]); acc[b][1] = fmaf(w01.y, vb, acc[b][1]);
                            acc[b][2] = fmaf(w23.x, vb, acc[b][2]); acc[b][3] = fmaf(w23.y, vb, acc[b][3]);
                            acc[b][4] = fmaf(w45.x, vb, acc[b][4]); acc[b][5] = fmaf(w45.y, vb, acc[b][5]);
                            acc[b][6] = fmaf(w67.x, vb, acc[b][6]); acc[b][7] = fmaf(w67.y, vb, acc[b][7]);
                        }
                    }
                }
            }
            __syncthreads();
        }

        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            if (b < ln) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) s_red[subw][(l16 << 3) + j] = acc[b][j];
                __syncthreads();
                const float sum = s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid]
                                + s_red[4][tid] + s_red[5][tid] + s_red[6][tid] + s_red[7][tid];
                out_pairs[(size_t)pairs[b] * NC_MOE_LAT + (chunk << 7) + tid] = sum * coeffs[b];
                __syncthreads();
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 6) void nc_moe_nvfp4_w2_colmajor_sparse_split(
    const uint8_t* __restrict__ w2_col_u8,
    const uint8_t* __restrict__ w2_col_sc,
    const float* __restrict__ w2_ts,
    const int32_t* __restrict__ top_ids,
    const float* __restrict__ top_w,
    const __nv_bfloat16* __restrict__ mid,
    float* __restrict__ out_pairs,
    int total_pairs,
    int col_splits
) {
    const int chunk = blockIdx.x;
    const int pair = blockIdx.y;
    const int sp = blockIdx.z;
    if (pair >= total_pairs || sp >= col_splits) return;

    const int eid = top_ids[pair];
    const float coeff = top_w[pair] * w2_ts[eid];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ uint16_t s_col[1024];
    __shared__ float s_val[1024];
    __shared__ int s_wcnt[8];
    __shared__ float s_red[8][256];

    const uint8_t* e_u8 = w2_col_u8 + ((size_t)eid * NC_MOE_INTER) * (NC_MOE_LAT >> 1) + (size_t)chunk * 128 + (lane << 2);
    const uint8_t* e_sc = w2_col_sc + ((size_t)eid * NC_MOE_INTER) * (NC_MOE_LAT >> 4) + (size_t)chunk * 16;
    const __nv_bfloat16* m_row = mid + (size_t)pair * NC_MOE_INTER;
    const uint64_t pol = createpolicy_l2_evict_first();

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    #pragma unroll 1
    for (int blk = sp; blk < NC_MOE_W2_SPARSE_BLKS; blk += col_splits) {
        const int j0 = (blk << 10) + (tid << 2);
        const uint2 raw4 = *reinterpret_cast<const uint2*>(m_row + j0);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw4);
        const float2 f01 = bf162_to_f2(b2[0]);
        const float2 f23 = bf162_to_f2(b2[1]);
        const int nz0 = (f01.x > 0.0f) ? 1 : 0;
        const int nz1 = (f01.y > 0.0f) ? 1 : 0;
        const int nz2 = (f23.x > 0.0f) ? 1 : 0;
        const int nz3 = (f23.y > 0.0f) ? 1 : 0;
        const int cnt = nz0 + nz1 + nz2 + nz3;

        int pref = cnt;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int x = __shfl_up_sync(0xffffffffu, pref, off);
            if (lane >= off) pref += x;
        }
        if (lane == 31) s_wcnt[warp] = pref;
        __syncthreads();

        int w_base = 0;
        int nnz = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            const int wc = s_wcnt[w];
            if (w < warp) w_base += wc;
            nnz += wc;
        }
        if (nnz == 0) {
            __syncthreads();
            continue;
        }
        int dst_i = w_base + pref - cnt;
        if (nz0) { s_col[dst_i] = (uint16_t)(j0 + 0); s_val[dst_i] = f01.x; ++dst_i; }
        if (nz1) { s_col[dst_i] = (uint16_t)(j0 + 1); s_val[dst_i] = f01.y; ++dst_i; }
        if (nz2) { s_col[dst_i] = (uint16_t)(j0 + 2); s_val[dst_i] = f23.x; ++dst_i; }
        if (nz3) { s_col[dst_i] = (uint16_t)(j0 + 3); s_val[dst_i] = f23.y; ++dst_i; }
        __syncthreads();

        int k = warp;
        if (k < nnz) {
            const int col0 = (int)s_col[k];
            float xv0 = s_val[k];
            uint32_t raw0 = nc_moe_ld_cs_u32_pol(reinterpret_cast<const uint32_t*>(e_u8 + (size_t)col0 * 384), pol);
            uint8_t sc0 = (lane < 16) ? __ldg(&e_sc[(size_t)col0 * 48 + lane]) : 0u;
            #pragma unroll 1
            while (k < nnz) {
                const int nk = k + 8;
                uint32_t raw1 = 0u;
                uint8_t sc1 = 0u;
                float xv1 = 0.0f;
                if (nk < nnz) {
                    const int col1 = (int)s_col[nk];
                    xv1 = s_val[nk];
                    raw1 = nc_moe_ld_cs_u32_pol(reinterpret_cast<const uint32_t*>(e_u8 + (size_t)col1 * 384), pol);
                    sc1 = (lane < 16) ? __ldg(&e_sc[(size_t)col1 * 48 + lane]) : 0u;
                }
                const float sc_cur = __shfl_sync(0xffffffffu, fp8_to_f32(sc0), lane >> 1);
                const float xsc = xv0 * sc_cur;
                const float2 w01 = __half22float2(decode_fp4x2_to_h2((uint8_t)(raw0 & 0xFFu)));
                const float2 w23 = __half22float2(decode_fp4x2_to_h2((uint8_t)((raw0 >> 8) & 0xFFu)));
                const float2 w45 = __half22float2(decode_fp4x2_to_h2((uint8_t)((raw0 >> 16) & 0xFFu)));
                const float2 w67 = __half22float2(decode_fp4x2_to_h2((uint8_t)(raw0 >> 24)));
                a0 = fmaf(w01.x, xsc, a0); a1 = fmaf(w01.y, xsc, a1);
                a2 = fmaf(w23.x, xsc, a2); a3 = fmaf(w23.y, xsc, a3);
                a4 = fmaf(w45.x, xsc, a4); a5 = fmaf(w45.y, xsc, a5);
                a6 = fmaf(w67.x, xsc, a6); a7 = fmaf(w67.y, xsc, a7);
                raw0 = raw1; sc0 = sc1; xv0 = xv1;
                k = nk;
            }
        }
        __syncthreads();
    }

    s_red[warp][(lane << 3) + 0] = a0;
    s_red[warp][(lane << 3) + 1] = a1;
    s_red[warp][(lane << 3) + 2] = a2;
    s_red[warp][(lane << 3) + 3] = a3;
    s_red[warp][(lane << 3) + 4] = a4;
    s_red[warp][(lane << 3) + 5] = a5;
    s_red[warp][(lane << 3) + 6] = a6;
    s_red[warp][(lane << 3) + 7] = a7;
    __syncthreads();

    const float sum = s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid]
                    + s_red[4][tid] + s_red[5][tid] + s_red[6][tid] + s_red[7][tid];
    atomicAdd(&out_pairs[(size_t)pair * NC_MOE_LAT + (chunk << 8) + tid], sum * coeff);
}

__device__ __forceinline__ uint8_t nc_moe_e2m1_to_e4m3(uint32_t nib) {
    const uint32_t word = (nib & 4u) ? 0x4C484440u : 0x3C383000u;
    const uint32_t mag = (word >> ((nib & 3u) << 3)) & 0x7Fu;
    return (uint8_t)(mag | ((nib & 8u) << 4));
}

__device__ __forceinline__ void nc_moe_mma_m16n8k32_e4m3(
    float (&d)[4],
    const uint32_t (&a)[4],
    const uint32_t (&b)[2],
    const float (&c)[4]
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    asm volatile(
        "mma.sync.aligned.kind::f8f6f4.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
#else
    (void)a; (void)b;
    d[0] = c[0]; d[1] = c[1]; d[2] = c[2]; d[3] = c[3];
#endif
}

extern "C" __global__ __launch_bounds__(256, 2) void nc_moe_nvfp4_w2_colmajor_grouped_qmma(
    const uint8_t* __restrict__ w2_col_u8,
    const uint8_t* __restrict__ w2_col_sc,
    const float* __restrict__ w2_ts,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_len,
    const int32_t* __restrict__ sorted_pairs,
    const float* __restrict__ top_w,
    const __nv_bfloat16* __restrict__ mid,
    float* __restrict__ out_pairs,
    const int32_t* __restrict__ d_num_tiles
) {
    const int nt = *d_num_tiles;
    const int chunk = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int t4 = lane & 3;
    const int col_l = tid >> 4;
    const int r16 = tid & 15;
    const int sc_src_lane = (lane & 16) | (r16 >> 3);
    const int sc_byte_shift = ((r16 >> 1) & 3) << 3;
    const uint64_t pol = createpolicy_l2_evict_first();

    __shared__ __align__(16) uint8_t s_w[128][32];
    __shared__ __align__(16) float s_sc[8][32];
    __shared__ __align__(16) __nv_bfloat16 s_m_raw[64][32];
    __shared__ __align__(16) uint8_t s_m_q[8][16][32];
    __shared__ float s_m_sc[8][16];
    __shared__ int32_t s_pairs[64];
    __shared__ float s_coeffs[64];

    for (int tile = blockIdx.y; tile < nt; tile += gridDim.y) {
        const int eid = tile_expert[tile];
        const int st = tile_start[tile];
        const int ln = min(64, tile_len[tile]);
        if (ln <= 0) continue;
        const int n_mtiles = (ln + 15) >> 4;
        const float ts = w2_ts[eid];

        if (tid < ln) {
            const int p = sorted_pairs[st + tid];
            s_pairs[tid] = p;
            s_coeffs[tid] = top_w[p] * ts;
        }
        __syncthreads();

        const uint8_t* e_u8 = w2_col_u8 + ((size_t)eid * NC_MOE_INTER) * (NC_MOE_LAT >> 1)
                            + (size_t)chunk * 64 + (r16 << 2);
        const uint8_t* e_sc = w2_col_sc + ((size_t)eid * NC_MOE_INTER) * (NC_MOE_LAT >> 4)
                            + (size_t)chunk * 8;

        float acc[4][2][4];
        #pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            #pragma unroll
            for (int nt_i = 0; nt_i < 2; ++nt_i) {
                acc[mt][nt_i][0] = 0.0f; acc[mt][nt_i][1] = 0.0f;
                acc[mt][nt_i][2] = 0.0f; acc[mt][nt_i][3] = 0.0f;
            }
        }

        const int n_warp_base = warp * 16;
        #pragma unroll 1
        for (int c0 = 0; c0 < NC_MOE_INTER; c0 += 32) {
            #pragma unroll
            for (int half_c = 0; half_c < 2; ++half_c) {
                const int kl = half_c * 16 + col_l;
                const int col = c0 + kl;
                const uint32_t raw32 = nc_moe_ld_cs_u32_pol(
                    reinterpret_cast<const uint32_t*>(e_u8 + (size_t)col * 384), pol);
                const uint32_t sc4 = (r16 < 2)
                    ? *(reinterpret_cast<const uint32_t*>(e_sc + (size_t)col * 48) + r16)
                    : 0u;
                const uint32_t sc_word = __shfl_sync(0xffffffffu, sc4, sc_src_lane);
                if ((r16 & 1) == 0) {
                    s_sc[r16 >> 1][kl] = fp8_to_f32((uint8_t)((sc_word >> sc_byte_shift) & 0xFFu));
                }
                const int n_base = r16 << 3;
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const uint32_t by = (raw32 >> (b << 3)) & 0xFFu;
                    s_w[n_base + b * 2 + 0][kl] = nc_moe_e2m1_to_e4m3(by & 0xFu);
                    s_w[n_base + b * 2 + 1][kl] = nc_moe_e2m1_to_e4m3(by >> 4);
                }
            }

            const int m_pad = n_mtiles << 4;
            for (int idx = tid; idx < m_pad * 4; idx += 256) {
                const int m_idx = idx >> 2;
                const int seg = idx & 3;
                if (m_idx < ln) {
                    *reinterpret_cast<uint4*>(&s_m_raw[m_idx][seg << 3]) =
                        *reinterpret_cast<const uint4*>(
                            mid + (size_t)s_pairs[m_idx] * NC_MOE_INTER + c0 + (seg << 3));
                } else {
                    *reinterpret_cast<uint4*>(&s_m_raw[m_idx][seg << 3]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            __syncthreads();

            const float w_sc = s_sc[warp][lane];
            const int c_lo = t4 * 4;
            const int c_hi = c_lo + 16;
            uint32_t b0[2], b1[2];
            b0[0] = *reinterpret_cast<const uint32_t*>(&s_w[n_warp_base + grp][c_lo]);
            b0[1] = *reinterpret_cast<const uint32_t*>(&s_w[n_warp_base + grp][c_hi]);
            b1[0] = *reinterpret_cast<const uint32_t*>(&s_w[n_warp_base + 8 + grp][c_lo]);
            b1[1] = *reinterpret_cast<const uint32_t*>(&s_w[n_warp_base + 8 + grp][c_hi]);

            #pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                if (mt < n_mtiles) {
                    const int m0 = mt * 16;
                    #pragma unroll
                    for (int mr = 0; mr < 16; ++mr) {
                        const int mi = m0 + mr;
                        const float v = (mi < ln) ? (bf16_to_f32(s_m_raw[mi][lane]) * w_sc) : 0.0f;
                        const float am = warp_reduce_max_all(fabsf(v));
                        const float asc = pow2_ceil_scale_from_amax(am, 0.0f);
                        const float inv = (asc == 0.0f) ? 0.0f : (1.0f / asc);
                        s_m_q[warp][mr][lane] = f32_to_fp8_e4m3(v * inv);
                        if (lane == 0) s_m_sc[warp][mr] = asc;
                    }
                    __syncwarp();
                    uint32_t a[4];
                    a[0] = *reinterpret_cast<const uint32_t*>(&s_m_q[warp][grp][c_lo]);
                    a[1] = *reinterpret_cast<const uint32_t*>(&s_m_q[warp][grp + 8][c_lo]);
                    a[2] = *reinterpret_cast<const uint32_t*>(&s_m_q[warp][grp][c_hi]);
                    a[3] = *reinterpret_cast<const uint32_t*>(&s_m_q[warp][grp + 8][c_hi]);
                    float t0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    float t1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    nc_moe_mma_m16n8k32_e4m3(t0, a, b0, t0);
                    nc_moe_mma_m16n8k32_e4m3(t1, a, b1, t1);
                    const float sc0 = s_m_sc[warp][grp];
                    const float sc1 = s_m_sc[warp][grp + 8];
                    acc[mt][0][0] = fmaf(t0[0], sc0, acc[mt][0][0]);
                    acc[mt][0][1] = fmaf(t0[1], sc0, acc[mt][0][1]);
                    acc[mt][0][2] = fmaf(t0[2], sc1, acc[mt][0][2]);
                    acc[mt][0][3] = fmaf(t0[3], sc1, acc[mt][0][3]);
                    acc[mt][1][0] = fmaf(t1[0], sc0, acc[mt][1][0]);
                    acc[mt][1][1] = fmaf(t1[1], sc0, acc[mt][1][1]);
                    acc[mt][1][2] = fmaf(t1[2], sc1, acc[mt][1][2]);
                    acc[mt][1][3] = fmaf(t1[3], sc1, acc[mt][1][3]);
                }
            }
            __syncthreads();
        }

        const int out_n0 = chunk * 128 + n_warp_base + t4 * 2;
        const int out_n1 = out_n0 + 8;
        #pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            if (mt < n_mtiles) {
                const int mr0 = mt * 16 + grp;
                const int mr1 = mr0 + 8;
                if (mr0 < ln) {
                    const float cf = s_coeffs[mr0];
                    float* dst = out_pairs + (size_t)s_pairs[mr0] * NC_MOE_LAT;
                    nc_moe_st_cs_f2(dst + out_n0, acc[mt][0][0] * cf, acc[mt][0][1] * cf);
                    nc_moe_st_cs_f2(dst + out_n1, acc[mt][1][0] * cf, acc[mt][1][1] * cf);
                }
                if (mr1 < ln) {
                    const float cf = s_coeffs[mr1];
                    float* dst = out_pairs + (size_t)s_pairs[mr1] * NC_MOE_LAT;
                    nc_moe_st_cs_f2(dst + out_n0, acc[mt][0][2] * cf, acc[mt][0][3] * cf);
                    nc_moe_st_cs_f2(dst + out_n1, acc[mt][1][2] * cf, acc[mt][1][3] * cf);
                }
            }
        }
        if (tile + gridDim.y < nt) __syncthreads();
    }
}
