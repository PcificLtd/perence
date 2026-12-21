#pragma once

#include "common_sm121a.cuh"

__device__ __forceinline__ uint32_t nc_dsa_ld_cs_u32_pol(const uint32_t* ptr, uint64_t pol) {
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

__device__ __forceinline__ uint4 nc_dsa_ld_cs_u4_pol(const uint4* ptr, uint64_t pol) {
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

__device__ __forceinline__ void nc_dsa_mma_m16n8k32_e4m3(
    float (&d)[4],
    const uint32_t (&a)[4],
    const uint32_t (&b)[2],
    const float (&c)[4]
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    asm volatile(
        "mma.sync.aligned.kind::f8f6f4.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3])
    );
#else
    (void)a; (void)b;
    d[0] = c[0]; d[1] = c[1]; d[2] = c[2]; d[3] = c[3];
#endif
}

extern "C" __global__ __launch_bounds__(128) void nc_dsa_write_kv_fp8(
    const __nv_bfloat16* __restrict__ qkv,
    uint8_t* __restrict__ kv_pool,
    const int32_t* __restrict__ page_tables,
    const int32_t* __restrict__ tok_slot_ids,
    const int32_t* __restrict__ tok_positions,
    int max_pages_per_slot,
    int M
) {
    const int tok = blockIdx.x;
    if (tok >= M) return;
    const int slot = tok_slot_ids[tok];
    const int pos = tok_positions[tok];
    if (slot < 0 || pos < 0) return;

    const int page_idx = page_tables[(size_t)slot * max_pages_per_slot + (pos / NC_PAGE)];
    const int in_page = pos % NC_PAGE;
    uint8_t* dst_row = kv_pool + ((size_t)page_idx * NC_PAGE + in_page) * NC_KV_FP8_ROW;
    float* dst_sc = reinterpret_cast<float*>(dst_row + 512);

    const __nv_bfloat16* kv_src = qkv + (size_t)tok * NC_DSA_QKVDIM + NC_DSA_QDIM;
    const int tid = threadIdx.x;
    __shared__ float s_max[4];

    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        float v = bf16_to_f32(kv_src[g * 128 + tid]);
        float am = warp_reduce_max_all(fabsf(v));
        if ((tid & 31) == 0) s_max[tid >> 5] = am;
        __syncthreads();
        float amax = fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3]));
        float sc = pow2_ceil_scale_from_amax(amax, 0.0f);
        float inv = (sc == 0.0f) ? 0.0f : (1.0f / sc);
        dst_row[g * 128 + tid] = f32_to_fp8_e4m3(v * inv);
        if (tid == 0) dst_sc[g] = sc;
        __syncthreads();
    }
}

extern "C" __global__ __launch_bounds__(256) void nc_dsa_write_kv_bf16(
    const __nv_bfloat16* __restrict__ qkv,
    __nv_bfloat16* __restrict__ kv_pool,
    const int32_t* __restrict__ page_tables,
    const int32_t* __restrict__ tok_slot_ids,
    const int32_t* __restrict__ tok_positions,
    int max_pages_per_slot,
    int M
) {
    const int tok = blockIdx.x;
    if (tok >= M) return;
    const int slot = tok_slot_ids[tok];
    const int pos = tok_positions[tok];
    if (slot < 0 || pos < 0) return;

    const int page_idx = page_tables[(size_t)slot * max_pages_per_slot + (pos / NC_PAGE)];
    const int in_page = pos % NC_PAGE;
    __nv_bfloat16* dst = kv_pool + ((size_t)page_idx * NC_PAGE + in_page) * 512;
    const __nv_bfloat16* src = qkv + (size_t)tok * NC_DSA_QKVDIM + NC_DSA_QDIM;
    const int tid = threadIdx.x;
    dst[tid] = src[tid];
    dst[tid + 256] = src[tid + 256];
}

extern "C" __global__ __launch_bounds__(128) void nc_dsa_idx_k_norm_write_fp8(
    const __nv_bfloat16* __restrict__ idx_kw,
    const float* __restrict__ k_norm_w,
    const float* __restrict__ k_norm_b,
    uint8_t* __restrict__ idx_k_pool,
    const int32_t* __restrict__ page_tables,
    const int32_t* __restrict__ tok_slot_ids,
    const int32_t* __restrict__ tok_positions,
    int max_pages_per_slot,
    int M
) {
    const int tok = blockIdx.x;
    if (tok >= M) return;
    const int slot = tok_slot_ids[tok];
    const int pos = tok_positions[tok];
    if (slot < 0 || pos < 0) return;

    const int tid = threadIdx.x;
    __shared__ float s_red[4];

    float x = bf16_to_f32(idx_kw[(size_t)tok * (NC_IDX_HD + NC_IDX_NH) + tid]);
    float wsum = warp_reduce_sum_all(x);
    if ((tid & 31) == 0) s_red[tid >> 5] = wsum;
    __syncthreads();
    float mean = (s_red[0] + s_red[1] + s_red[2] + s_red[3]) * (1.0f / 128.0f);

    float diff = x - mean;
    float vsum = warp_reduce_sum_all(diff * diff);
    if ((tid & 31) == 0) s_red[tid >> 5] = vsum;
    __syncthreads();
    float rstd = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) * (1.0f / 128.0f) + NC_IDX_EPS);

    float y = bf16_to_f32(f32_to_bf16(diff * rstd * k_norm_w[tid] + k_norm_b[tid]));
    float am = warp_reduce_max_all(fabsf(y));
    if ((tid & 31) == 0) s_red[tid >> 5] = am;
    __syncthreads();
    float amax = fmaxf(fmaxf(s_red[0], s_red[1]), fmaxf(s_red[2], s_red[3]));
    float sc = pow2_ceil_scale_from_amax(amax, 1e-10f);
    float inv = (sc == 0.0f) ? 0.0f : (1.0f / sc);

    const int page_idx = page_tables[(size_t)slot * max_pages_per_slot + (pos / NC_PAGE)];
    const int in_page = pos % NC_PAGE;
    uint8_t* dst = idx_k_pool + ((size_t)page_idx * NC_PAGE + in_page) * NC_IDX_FP8_ROW;
    dst[tid] = f32_to_fp8_e4m3(y * inv);
    if (tid == 0) *reinterpret_cast<float*>(dst + 128) = sc;
}

__device__ __forceinline__ void nc_dsa_mma_m16n8k16(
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

extern "C" __global__ __launch_bounds__(256, 3) void nc_dsa_indexer_score_fp8_tiled32(
    const __nv_bfloat16* __restrict__ idx_q,
    const __nv_bfloat16* __restrict__ idx_kw,
    const uint8_t* __restrict__ idx_k_pool,
    const int32_t* __restrict__ page_tables,
    const int32_t* __restrict__ tok_slot_ids,
    const int32_t* __restrict__ tok_positions,
    float* __restrict__ out_scores,
    int max_pages_per_slot,
    int score_stride,
    int qn
) {
    const int page_logical = blockIdx.x;
    const int tid = threadIdx.x;
    const int slot = tok_slot_ids[0];
    if (slot < 0 || qn <= 0) return;

    extern __shared__ __align__(16) uint8_t s_dyn[];
    uint8_t (*s_q)[4 * 128] = reinterpret_cast<uint8_t (*)[4 * 128]>(s_dyn);
    uint8_t (*s_k)[128] = reinterpret_cast<uint8_t (*)[128]>(s_dyn + 16384);
    float (*s_qsc)[4] = reinterpret_cast<float (*)[4]>(s_dyn + 24576);
    float* s_ksc = reinterpret_cast<float*>(s_dyn + 25088);
    float (*s_w)[4] = reinterpret_cast<float (*)[4]>(s_dyn + 25344);
    int32_t* s_pos = reinterpret_cast<int32_t*>(s_dyn + 25856);
    int32_t& s_max_pos = *reinterpret_cast<int32_t*>(s_dyn + 25984);

    if (tid < 32) {
        s_pos[tid] = (tid < qn) ? tok_positions[tid] : -1;
    }
    if (tid < 128) {
        const int qi = tid >> 2;
        const int h = tid & 3;
        const float w_scale = rsqrtf(128.0f * 4.0f);
        s_w[qi][h] = (qi < qn) ? (bf16_to_f32(idx_kw[(size_t)qi * 132 + 128 + h]) * w_scale) : 0.0f;
    }
    __syncthreads();

    if (tid == 0) {
        int mp = -1;
        for (int i = 0; i < qn; ++i) {
            if (s_pos[i] > mp) mp = s_pos[i];
        }
        s_max_pos = mp;
    }
    __syncthreads();

    const int max_pos = s_max_pos;
    const int k_start = page_logical * NC_PAGE;
    if (max_pos < NC_TOPK || k_start > max_pos) return;

    const int warp = tid >> 5;
    const int lane = tid & 31;
    for (int row_id = warp; row_id < 128; row_id += 8) {
        const int qi = row_id >> 2;
        const int h = row_id & 3;
        if (qi < qn) {
            const __nv_bfloat162* q_b2 = reinterpret_cast<const __nv_bfloat162*>(
                idx_q + ((size_t)qi * 4 + h) * 128);
            const float2 f01 = bf162_to_f2(q_b2[lane * 2 + 0]);
            const float2 f23 = bf162_to_f2(q_b2[lane * 2 + 1]);
            const float am = warp_reduce_max_all(
                fmaxf(fmaxf(fabsf(f01.x), fabsf(f01.y)), fmaxf(fabsf(f23.x), fabsf(f23.y))));
            const float qsc = pow2_ceil_scale_from_amax(am, 1e-10f);
            const float inv = (qsc == 0.0f) ? 0.0f : (1.0f / qsc);
            const uint32_t b0 = (uint32_t)f32_to_fp8_e4m3(f01.x * inv);
            const uint32_t b1 = (uint32_t)f32_to_fp8_e4m3(f01.y * inv);
            const uint32_t b2 = (uint32_t)f32_to_fp8_e4m3(f23.x * inv);
            const uint32_t b3 = (uint32_t)f32_to_fp8_e4m3(f23.y * inv);
            reinterpret_cast<uint32_t*>(&s_q[qi][h * 128])[lane] =
                b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            if (lane == 0) s_qsc[qi][h] = qsc;
        } else {
            reinterpret_cast<uint32_t*>(&s_q[qi][h * 128])[lane] = 0u;
            if (lane == 0) s_qsc[qi][h] = 0.0f;
        }
    }

    const int page_phys = page_tables[(size_t)slot * max_pages_per_slot + page_logical];
    const uint8_t* page_ptr = idx_k_pool + (size_t)page_phys * NC_PAGE * NC_IDX_FP8_ROW;
    const uint64_t pol = createpolicy_l2_evict_first();
    const int key_load = tid >> 2;
    const int lane4 = tid & 3;
    if (k_start + key_load <= max_pos) {
        const uint8_t* k_row = page_ptr + (size_t)key_load * NC_IDX_FP8_ROW;
        if (lane4 == 0) {
            s_ksc[key_load] = __uint_as_float(
                nc_dsa_ld_cs_u32_pol(reinterpret_cast<const uint32_t*>(k_row + 128), pol));
        }
        const uint32_t* k_u32 = reinterpret_cast<const uint32_t*>(k_row);
        uint32_t* sk_u32 = reinterpret_cast<uint32_t*>(s_k[key_load]);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int idx_u = i * 4 + lane4;
            sk_u32[idx_u] = nc_dsa_ld_cs_u32_pol(k_u32 + idx_u, pol);
        }
    } else {
        if (lane4 == 0) s_ksc[key_load] = 0.0f;
        uint32_t* sk_u32 = reinterpret_cast<uint32_t*>(s_k[key_load]);
        #pragma unroll
        for (int i = 0; i < 8; ++i) sk_u32[i * 4 + lane4] = 0u;
    }
    __syncthreads();

    const int grp = lane >> 2;
    const int t4 = lane & 3;
    const int row0 = (warp >> 2) * 16;
    const int col0 = (warp & 3) * 16;

    const int qr0 = row0 + grp;
    const int qr1 = row0 + grp + 8;
    const int kc0 = col0 + t4 * 2;
    const int kc1 = col0 + 8 + t4 * 2;
    const float sc00 = s_ksc[kc0 + 0];
    const float sc01 = s_ksc[kc0 + 1];
    const float sc10 = s_ksc[kc1 + 0];
    const float sc11 = s_ksc[kc1 + 1];

    float tot0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float tot1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float d1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const int h_off = h * 128;
        #pragma unroll
        for (int d_off = 0; d_off < 128; d_off += 32) {
            const int c_lo = d_off + t4 * 4;
            const int c_hi = c_lo + 16;
            uint32_t a[4];
            a[0] = *reinterpret_cast<const uint32_t*>(&s_q[qr0][h_off + c_lo]);
            a[1] = *reinterpret_cast<const uint32_t*>(&s_q[qr1][h_off + c_lo]);
            a[2] = *reinterpret_cast<const uint32_t*>(&s_q[qr0][h_off + c_hi]);
            a[3] = *reinterpret_cast<const uint32_t*>(&s_q[qr1][h_off + c_hi]);

            uint32_t b0[2];
            b0[0] = *reinterpret_cast<const uint32_t*>(&s_k[col0 + grp][c_lo]);
            b0[1] = *reinterpret_cast<const uint32_t*>(&s_k[col0 + grp][c_hi]);
            nc_dsa_mma_m16n8k32_e4m3(d0, a, b0, d0);

            uint32_t b1[2];
            b1[0] = *reinterpret_cast<const uint32_t*>(&s_k[col0 + 8 + grp][c_lo]);
            b1[1] = *reinterpret_cast<const uint32_t*>(&s_k[col0 + 8 + grp][c_hi]);
            nc_dsa_mma_m16n8k32_e4m3(d1, a, b1, d1);
        }
        const float w0 = s_w[qr0][h] * s_qsc[qr0][h];
        const float w1 = s_w[qr1][h] * s_qsc[qr1][h];
        tot0[0] = fmaf(w0, fmaxf(0.0f, d0[0] * sc00), tot0[0]);
        tot0[1] = fmaf(w0, fmaxf(0.0f, d0[1] * sc01), tot0[1]);
        tot0[2] = fmaf(w1, fmaxf(0.0f, d0[2] * sc00), tot0[2]);
        tot0[3] = fmaf(w1, fmaxf(0.0f, d0[3] * sc01), tot0[3]);
        tot1[0] = fmaf(w0, fmaxf(0.0f, d1[0] * sc10), tot1[0]);
        tot1[1] = fmaf(w0, fmaxf(0.0f, d1[1] * sc11), tot1[1]);
        tot1[2] = fmaf(w1, fmaxf(0.0f, d1[2] * sc10), tot1[2]);
        tot1[3] = fmaf(w1, fmaxf(0.0f, d1[3] * sc11), tot1[3]);
    }

    if (qr0 < qn) {
        const int pq = s_pos[qr0];
        if (pq >= NC_TOPK) {
            float* dst = out_scores + (size_t)qr0 * score_stride;
            if (k_start + kc0 + 0 < score_stride) dst[k_start + kc0 + 0] = (k_start + kc0 + 0 <= pq) ? tot0[0] : -3.402823466e+38f;
            if (k_start + kc0 + 1 < score_stride) dst[k_start + kc0 + 1] = (k_start + kc0 + 1 <= pq) ? tot0[1] : -3.402823466e+38f;
            if (k_start + kc1 + 0 < score_stride) dst[k_start + kc1 + 0] = (k_start + kc1 + 0 <= pq) ? tot1[0] : -3.402823466e+38f;
            if (k_start + kc1 + 1 < score_stride) dst[k_start + kc1 + 1] = (k_start + kc1 + 1 <= pq) ? tot1[1] : -3.402823466e+38f;
        }
    }
    if (qr1 < qn) {
        const int pq = s_pos[qr1];
        if (pq >= NC_TOPK) {
            float* dst = out_scores + (size_t)qr1 * score_stride;
            if (k_start + kc0 + 0 < score_stride) dst[k_start + kc0 + 0] = (k_start + kc0 + 0 <= pq) ? tot0[2] : -3.402823466e+38f;
            if (k_start + kc0 + 1 < score_stride) dst[k_start + kc0 + 1] = (k_start + kc0 + 1 <= pq) ? tot0[3] : -3.402823466e+38f;
            if (k_start + kc1 + 0 < score_stride) dst[k_start + kc1 + 0] = (k_start + kc1 + 0 <= pq) ? tot1[2] : -3.402823466e+38f;
            if (k_start + kc1 + 1 < score_stride) dst[k_start + kc1 + 1] = (k_start + kc1 + 1 <= pq) ? tot1[3] : -3.402823466e+38f;
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void nc_dsa_indexer_score_fp8(
    const __nv_bfloat16* __restrict__ idx_q,
    const __nv_bfloat16* __restrict__ idx_kw,
    const uint8_t* __restrict__ idx_k_pool,
    const int32_t* __restrict__ page_tables,
    const int32_t* __restrict__ tok_slot_ids,
    const int32_t* __restrict__ tok_positions,
    float* __restrict__ out_scores,
    int max_pages_per_slot,
    int score_stride,
    int M
) {
    const int page_logical = blockIdx.x;
    const int tok = blockIdx.y;
    if (tok >= M) return;

    const int pos = tok_positions[tok];
    const int slot = tok_slot_ids[tok];
    const int k_start = page_logical * NC_PAGE;
    if (slot < 0 || pos < NC_TOPK || k_start > pos) return;

    __shared__ float s_q[4 * 128];
    __shared__ float s_w[4];
    const int tid = threadIdx.x;
    const __nv_bfloat16* q_row = idx_q + (size_t)tok * (4 * 128);
    s_q[tid] = bf16_to_f32(q_row[tid]);
    s_q[tid + 256] = bf16_to_f32(q_row[tid + 256]);
    if (tid < 4) {
        const float w_scale = rsqrtf(128.0f * 4.0f);
        s_w[tid] = bf16_to_f32(idx_kw[(size_t)tok * 132 + 128 + tid]) * w_scale;
    }
    __syncthreads();

    const int page_phys = page_tables[(size_t)slot * max_pages_per_slot + page_logical];
    const uint8_t* page_ptr = idx_k_pool + (size_t)page_phys * NC_PAGE * NC_IDX_FP8_ROW;

    const int key_in_page = tid >> 2;
    const int lane4 = tid & 3;
    const int k_pos = k_start + key_in_page;
    if (k_pos > pos) {
        if (lane4 == 0 && k_pos < score_stride) {
            out_scores[(size_t)tok * score_stride + k_pos] = -3.402823466e+38f;
        }
        return;
    }

    const uint8_t* k_row = page_ptr + (size_t)key_in_page * NC_IDX_FP8_ROW;
    const uint64_t pol = createpolicy_l2_evict_first();
    const float k_sc = __uint_as_float(
        nc_dsa_ld_cs_u32_pol(reinterpret_cast<const uint32_t*>(k_row + 128), pol));

    float kv[32];
    const uint32_t* k_u32 = reinterpret_cast<const uint32_t*>(k_row);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t w = nc_dsa_ld_cs_u32_pol(k_u32 + i * 4 + lane4, pol);
        const float2 p0 = fp8x2_to_f2(static_cast<uint16_t>(w & 0xFFFFu));
        const float2 p1 = fp8x2_to_f2(static_cast<uint16_t>(w >> 16));
        kv[4 * i + 0] = p0.x; kv[4 * i + 1] = p0.y;
        kv[4 * i + 2] = p1.x; kv[4 * i + 3] = p1.y;
    }

    float total = 0.0f;
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        float dot = 0.0f;
        const float* qh = s_q + h * 128;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float4 q4 = *reinterpret_cast<const float4*>(qh + (i * 4 + lane4) * 4);
            dot = fmaf(q4.x, kv[4 * i + 0], dot);
            dot = fmaf(q4.y, kv[4 * i + 1], dot);
            dot = fmaf(q4.z, kv[4 * i + 2], dot);
            dot = fmaf(q4.w, kv[4 * i + 3], dot);
        }
        dot += __shfl_xor_sync(0xffffffffu, dot, 1);
        dot += __shfl_xor_sync(0xffffffffu, dot, 2);
        total = fmaf(s_w[h], fmaxf(0.0f, dot * k_sc), total);
    }
    if (lane4 == 0) {
        out_scores[(size_t)tok * score_stride + k_pos] = total;
    }
}

__device__ __forceinline__ uint32_t float_to_ordered_u32(float v) {
    uint32_t b = __float_as_uint(v);
    uint32_t mask = (b & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return b ^ mask;
}

extern "C" __global__ __launch_bounds__(256) void nc_dsa_topk_select_2048(
    const float* __restrict__ scores,
    const int32_t* __restrict__ tok_positions,
    int32_t* __restrict__ out_topk,
    int score_stride,
    int M
) {
    const int tok = blockIdx.x;
    if (tok >= M) return;
    const int pos = tok_positions[tok];
    if (pos < NC_TOPK) return;

    const int n = pos + 1;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* row = scores + (size_t)tok * score_stride;
    int32_t* dst = out_topk + (size_t)tok * NC_TOPK;

    __shared__ uint32_t s_hist[4096];
    __shared__ uint32_t s_wsum[16];
    __shared__ uint32_t s_prefix;
    __shared__ int32_t s_need;
    __shared__ int32_t s_out_cnt;
    __shared__ int32_t s_exact_shift;

    if (tid == 0) {
        s_prefix = 0u;
        s_need = NC_TOPK;
        s_out_cnt = 0;
        s_exact_shift = -1;
    }
    __syncthreads();

    const int n_vec = n >> 2;
    const float4* row4 = reinterpret_cast<const float4*>(row);

    static constexpr int SHIFTS[3] = {20, 10, 0};
    static constexpr int BINS[3] = {4096, 1024, 1024};

    for (int pass = 0; pass < 3; ++pass) {
        const int shift = SHIFTS[pass];
        const int bins = BINS[pass];
        const uint32_t bin_mask = (uint32_t)(bins - 1);
        const uint32_t pref_mask = (pass == 0) ? 0u : (~0u << (shift + (pass == 1 ? 10 : 10)));
        const uint32_t cur_pref = s_prefix;

        for (int b = tid; b < bins; b += 256) s_hist[b] = 0u;
        __syncthreads();

        const uint32_t zero_ord = 0x80000000u;
        const bool zero_matches = ((zero_ord & pref_mask) == cur_pref);
        uint32_t local_zeros = 0u;

        const uint64_t pol_row = createpolicy_l2_evict_first();
        for (int i = tid; i < n_vec; i += 256) {
            const uint4 vr = nc_dsa_ld_cs_u4_pol(reinterpret_cast<const uint4*>(row4 + i), pol_row);
            const float4 v = make_float4(
                __uint_as_float(vr.x), __uint_as_float(vr.y),
                __uint_as_float(vr.z), __uint_as_float(vr.w));
            const uint32_t o0 = float_to_ordered_u32(v.x);
            const uint32_t o1 = float_to_ordered_u32(v.y);
            const uint32_t o2 = float_to_ordered_u32(v.z);
            const uint32_t o3 = float_to_ordered_u32(v.w);
            if (o0 == zero_ord) { if (zero_matches) ++local_zeros; } else if ((o0 & pref_mask) == cur_pref) atomicAdd(&s_hist[(o0 >> shift) & bin_mask], 1u);
            if (o1 == zero_ord) { if (zero_matches) ++local_zeros; } else if ((o1 & pref_mask) == cur_pref) atomicAdd(&s_hist[(o1 >> shift) & bin_mask], 1u);
            if (o2 == zero_ord) { if (zero_matches) ++local_zeros; } else if ((o2 & pref_mask) == cur_pref) atomicAdd(&s_hist[(o2 >> shift) & bin_mask], 1u);
            if (o3 == zero_ord) { if (zero_matches) ++local_zeros; } else if ((o3 & pref_mask) == cur_pref) atomicAdd(&s_hist[(o3 >> shift) & bin_mask], 1u);
        }
        for (int i = (n_vec << 2) + tid; i < n; i += 256) {
            const uint32_t ord = float_to_ordered_u32(row[i]);
            if (ord == zero_ord) {
                if (zero_matches) ++local_zeros;
            } else if ((ord & pref_mask) == cur_pref) {
                atomicAdd(&s_hist[(ord >> shift) & bin_mask], 1u);
            }
        }
        if (zero_matches) {
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                local_zeros += __shfl_down_sync(0xffffffffu, local_zeros, off);
            }
            if (lane == 0 && local_zeros > 0u) {
                atomicAdd(&s_hist[(zero_ord >> shift) & bin_mask], local_zeros);
            }
        }
        __syncthreads();

        const int chunks = bins >> 8;
        for (int g = warp; g < chunks; g += 8) {
            uint32_t s = 0u;
            #pragma unroll
            for (int k = 0; k < 8; ++k) s += s_hist[(g << 8) + (k << 5) + lane];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffffu, s, off);
            if (lane == 0) s_wsum[g] = s;
        }
        __syncthreads();

        if (tid == 0) {
            int32_t rem = s_need;
            int chosen_chunk = 0;
            for (int g = chunks - 1; g >= 0; --g) {
                const int32_t gc = (int32_t)s_wsum[g];
                if (rem <= gc) {
                    chosen_chunk = g;
                    break;
                }
                rem -= gc;
            }
            const int b_hi = (chosen_chunk << 8) + 255;
            const int b_lo = chosen_chunk << 8;
            int chosen = b_lo;
            int32_t chosen_c = 0;
            for (int b = b_hi; b >= b_lo; --b) {
                const int32_t c = (int32_t)s_hist[b];
                if (rem <= c) {
                    chosen = b;
                    chosen_c = c;
                    break;
                }
                rem -= c;
            }
            s_prefix = cur_pref | ((uint32_t)chosen << shift);
            s_need = rem;
            if (rem == chosen_c) {
                s_exact_shift = shift;
            }
        }
        __syncthreads();
        if (s_exact_shift >= 0) break;
    }

    const uint32_t thresh = s_prefix;
    const int exact_shift = s_exact_shift;
    if (exact_shift >= 0) {
        for (int i = tid; i < n_vec; i += 256) {
            const float4 v = row4[i];
            const int base = i << 2;
            if (float_to_ordered_u32(v.x) >= thresh) { int32_t idx = atomicAdd(&s_out_cnt, 1); if (idx < NC_TOPK) dst[idx] = base + 0; }
            if (float_to_ordered_u32(v.y) >= thresh) { int32_t idx = atomicAdd(&s_out_cnt, 1); if (idx < NC_TOPK) dst[idx] = base + 1; }
            if (float_to_ordered_u32(v.z) >= thresh) { int32_t idx = atomicAdd(&s_out_cnt, 1); if (idx < NC_TOPK) dst[idx] = base + 2; }
            if (float_to_ordered_u32(v.w) >= thresh) { int32_t idx = atomicAdd(&s_out_cnt, 1); if (idx < NC_TOPK) dst[idx] = base + 3; }
        }
        for (int i = (n_vec << 2) + tid; i < n; i += 256) {
            if (float_to_ordered_u32(row[i]) >= thresh) {
                int32_t idx = atomicAdd(&s_out_cnt, 1);
                if (idx < NC_TOPK) dst[idx] = i;
            }
        }
        return;
    }

    for (int i = tid; i < n_vec; i += 256) {
        const float4 v = row4[i];
        const int base = i << 2;
        if (float_to_ordered_u32(v.x) > thresh) { int32_t idx = atomicAdd(&s_out_cnt, 1); if (idx < NC_TOPK) dst[idx] = base + 0; }
        if (float_to_ordered_u32(v.y) > thresh) { int32_t idx = atomicAdd(&s_out_cnt, 1); if (idx < NC_TOPK) dst[idx] = base + 1; }
        if (float_to_ordered_u32(v.z) > thresh) { int32_t idx = atomicAdd(&s_out_cnt, 1); if (idx < NC_TOPK) dst[idx] = base + 2; }
        if (float_to_ordered_u32(v.w) > thresh) { int32_t idx = atomicAdd(&s_out_cnt, 1); if (idx < NC_TOPK) dst[idx] = base + 3; }
    }
    for (int i = (n_vec << 2) + tid; i < n; i += 256) {
        if (float_to_ordered_u32(row[i]) > thresh) {
            int32_t idx = atomicAdd(&s_out_cnt, 1);
            if (idx < NC_TOPK) dst[idx] = i;
        }
    }
    __syncthreads();
    if (s_out_cnt >= NC_TOPK) return;
    for (int i = tid; i < n_vec; i += 256) {
        if (s_out_cnt >= NC_TOPK) break;
        const float4 v = row4[i];
        const int base = i << 2;
        if (float_to_ordered_u32(v.x) == thresh) { int32_t idx = atomicAdd(&s_out_cnt, 1); if (idx < NC_TOPK) dst[idx] = base + 0; }
        if (float_to_ordered_u32(v.y) == thresh) { int32_t idx = atomicAdd(&s_out_cnt, 1); if (idx < NC_TOPK) dst[idx] = base + 1; }
        if (float_to_ordered_u32(v.z) == thresh) { int32_t idx = atomicAdd(&s_out_cnt, 1); if (idx < NC_TOPK) dst[idx] = base + 2; }
        if (float_to_ordered_u32(v.w) == thresh) { int32_t idx = atomicAdd(&s_out_cnt, 1); if (idx < NC_TOPK) dst[idx] = base + 3; }
    }
    for (int i = (n_vec << 2) + tid; i < n; i += 256) {
        if (s_out_cnt >= NC_TOPK) break;
        if (float_to_ordered_u32(row[i]) == thresh) {
            int32_t idx = atomicAdd(&s_out_cnt, 1);
            if (idx < NC_TOPK) dst[idx] = i;
        }
    }
}

template <bool IS_FP8>
__device__ __forceinline__ void nc_dsa_mqa_splitk_core(
    const __nv_bfloat16* __restrict__ qkv,
    const void* __restrict__ kv_pool_void,
    const int32_t* __restrict__ page_tables,
    const int32_t* __restrict__ tok_slot_ids,
    const int32_t* __restrict__ tok_positions,
    const int32_t* __restrict__ topk_indices,
    float* __restrict__ partial_out,
    float* __restrict__ partial_lse,
    int max_pages_per_slot,
    int num_splits,
    int M
) {
    const int h = blockIdx.x;
    const int tok = blockIdx.y;
    const int sp = blockIdx.z;
    if (tok >= M || h >= NC_DSA_NH) return;

    const int slot = tok_slot_ids[tok];
    const int pos = tok_positions[tok];
    const int d = threadIdx.x;
    const float scale = rsqrtf((float)NC_DSA_HD);

    const int total_keys = (pos < NC_TOPK) ? (pos + 1) : NC_TOPK;
    const bool use_topk = (pos >= NC_TOPK);
    const int chunk = (total_keys + num_splits - 1) / num_splits;
    const int k_begin = sp * chunk;
    const int k_end = min(total_keys, k_begin + chunk);

    float q_val = bf16_to_f32(qkv[(size_t)tok * NC_DSA_QKVDIM + h * NC_DSA_HD + d]) * scale;
    float acc = 0.0f;
    float m_max = -3.402823466e+38f;
    float l_sum = 0.0f;

    __shared__ float s_red[8];
    const int32_t* pt = page_tables + (size_t)slot * max_pages_per_slot;
    const int32_t* tk = use_topk ? (topk_indices + (size_t)tok * NC_TOPK) : nullptr;

    for (int ki = k_begin; ki < k_end; ++ki) {
        const int k_pos = use_topk ? tk[ki] : ki;
        if (k_pos < 0 || k_pos > pos) continue;
        const int page_phys = pt[k_pos / NC_PAGE];
        const int in_page = k_pos % NC_PAGE;

        float kv_k, kv_v;
        if constexpr (IS_FP8) {
            const uint8_t* row = reinterpret_cast<const uint8_t*>(kv_pool_void)
                + ((size_t)page_phys * NC_PAGE + in_page) * NC_KV_FP8_ROW;
            const float* sc = reinterpret_cast<const float*>(row + 512);
            const int g = d >> 7;
            kv_k = fp8_to_f32(row[d]) * sc[g];
            kv_v = fp8_to_f32(row[256 + d]) * sc[2 + g];
        } else {
            const __nv_bfloat16* row = reinterpret_cast<const __nv_bfloat16*>(kv_pool_void)
                + ((size_t)page_phys * NC_PAGE + in_page) * 512;
            kv_k = bf16_to_f32(row[d]);
            kv_v = bf16_to_f32(row[256 + d]);
        }

        float qk = block_reduce_sum_256(q_val * kv_k, s_red);
        float new_max = fmaxf(m_max, qk);
        float exp_old = (m_max < -1e30f) ? 0.0f : __expf(m_max - new_max);
        float p = __expf(qk - new_max);
        l_sum = l_sum * exp_old + p;
        acc = acc * exp_old + p * kv_v;
        m_max = new_max;
    }

    const size_t base = (((size_t)tok * NC_DSA_NH + h) * num_splits + sp);
    partial_out[base * NC_DSA_HD + d] = acc;
    if (d == 0) {
        partial_lse[base * 2 + 0] = m_max;
        partial_lse[base * 2 + 1] = l_sum;
    }
}

extern "C" __global__ __launch_bounds__(256) void nc_dsa_mqa_splitk_fp8(
    const __nv_bfloat16* __restrict__ qkv,
    const uint8_t* __restrict__ kv_pool,
    const int32_t* __restrict__ page_tables,
    const int32_t* __restrict__ tok_slot_ids,
    const int32_t* __restrict__ tok_positions,
    const int32_t* __restrict__ topk_indices,
    float* __restrict__ partial_out,
    float* __restrict__ partial_lse,
    int max_pages_per_slot,
    int num_splits,
    int M
) {
    nc_dsa_mqa_splitk_core<true>(
        qkv, kv_pool, page_tables, tok_slot_ids, tok_positions, topk_indices,
        partial_out, partial_lse, max_pages_per_slot, num_splits, M);
}

extern "C" __global__ __launch_bounds__(256) void nc_dsa_mqa_splitk_bf16(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ kv_pool,
    const int32_t* __restrict__ page_tables,
    const int32_t* __restrict__ tok_slot_ids,
    const int32_t* __restrict__ tok_positions,
    const int32_t* __restrict__ topk_indices,
    float* __restrict__ partial_out,
    float* __restrict__ partial_lse,
    int max_pages_per_slot,
    int num_splits,
    int M
) {
    nc_dsa_mqa_splitk_core<false>(
        qkv, kv_pool, page_tables, tok_slot_ids, tok_positions, topk_indices,
        partial_out, partial_lse, max_pages_per_slot, num_splits, M);
}

extern "C" __global__ __launch_bounds__(256) void nc_dsa_splitk_merge(
    const float* __restrict__ partial_out,
    const float* __restrict__ partial_lse,
    __nv_bfloat16* __restrict__ out,
    int num_splits,
    int M
) {
    const int h = blockIdx.x;
    const int tok = blockIdx.y;
    const int d = threadIdx.x;
    if (tok >= M || h >= NC_DSA_NH) return;

    const size_t head_base = ((size_t)tok * NC_DSA_NH + h) * num_splits;
    float g_max = -3.402823466e+38f;
    for (int sp = 0; sp < num_splits; ++sp) {
        float l = partial_lse[(head_base + sp) * 2 + 1];
        if (l > 0.0f) {
            g_max = fmaxf(g_max, partial_lse[(head_base + sp) * 2 + 0]);
        }
    }
    float total_l = 0.0f;
    float total_o = 0.0f;
    for (int sp = 0; sp < num_splits; ++sp) {
        float l = partial_lse[(head_base + sp) * 2 + 1];
        if (l > 0.0f) {
            float m = partial_lse[(head_base + sp) * 2 + 0];
            float w = __expf(m - g_max);
            total_l += l * w;
            total_o += partial_out[(head_base + sp) * NC_DSA_HD + d] * w;
        }
    }
    float val = (total_l > 0.0f) ? (total_o / total_l) : 0.0f;
    out[(size_t)tok * NC_DSA_QDIM + h * NC_DSA_HD + d] = f32_to_bf16(val);
}

template <bool IS_FP8>
__device__ __forceinline__ void nc_dsa_mqa_fused16_core(
    const __nv_bfloat16* __restrict__ qkv,
    const void* __restrict__ kv_pool_void,
    const int32_t* __restrict__ page_tables,
    const int32_t* __restrict__ tok_slot_ids,
    const int32_t* __restrict__ tok_positions,
    const int32_t* __restrict__ topk_indices,
    __nv_bfloat16* __restrict__ out,
    int max_pages_per_slot,
    int M
) {
    const int tok = blockIdx.x;
    if (tok >= M) return;
    const int slot = tok_slot_ids[tok];
    const int pos = tok_positions[tok];
    if (slot < 0 || pos < 0) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int h = tid >> 4;
    const int l16 = tid & 15;
    const int d0 = l16 << 4;
    const float scale = rsqrtf((float)NC_DSA_HD);

    float qv[16];
    float acc[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        qv[i] = 0.0f;
        acc[i] = 0.0f;
    }
    if (h < NC_DSA_NH) {
        const __nv_bfloat16* q_row = qkv + (size_t)tok * NC_DSA_QKVDIM + h * NC_DSA_HD + d0;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            qv[i] = bf16_to_f32(q_row[i]) * scale;
        }
    }
    float m_max = -3.402823466e+38f;
    float l_sum = 0.0f;

    __shared__ __align__(16) float s_k[2][8][256];
    __shared__ __align__(16) float s_v[2][8][256];
    __shared__ uint8_t s_valid[2][8];

    const int total_keys = (pos < NC_TOPK) ? (pos + 1) : NC_TOPK;
    const bool use_topk = (pos >= NC_TOPK);
    const int32_t* pt = page_tables + (size_t)slot * max_pages_per_slot;
    const int32_t* tk = use_topk ? (topk_indices + (size_t)tok * NC_TOPK) : nullptr;
    const int is_v = lane >> 4;
    const int out_off = (lane & 15) * 16;

    if (total_keys > 0) {
        int valid_w = 0;
        const int ki = warp;
        if (ki < total_keys) {
            const int k_pos = use_topk ? tk[ki] : ki;
            if (k_pos >= 0 && k_pos <= pos) {
                valid_w = 1;
                const int page_phys = pt[k_pos / NC_PAGE];
                const int in_page = k_pos % NC_PAGE;
                if constexpr (IS_FP8) {
                    const uint8_t* row = reinterpret_cast<const uint8_t*>(kv_pool_void)
                        + ((size_t)page_phys * NC_PAGE + in_page) * NC_KV_FP8_ROW;
                    const float4 sc = *reinterpret_cast<const float4*>(row + 512);
                    const uint4 raw = *reinterpret_cast<const uint4*>(row + lane * 16);
                    const float sc_val = (is_v == 0)
                        ? ((lane < 8) ? sc.x : sc.y)
                        : ((lane < 24) ? sc.z : sc.w);
                    float* dst_f = is_v ? s_v[0][warp] : s_k[0][warp];
                    const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
                    #pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        const float2 p0 = fp8x2_to_f2(static_cast<uint16_t>(words[u] & 0xFFFFu));
                        const float2 p1 = fp8x2_to_f2(static_cast<uint16_t>(words[u] >> 16));
                        dst_f[out_off + u * 4 + 0] = p0.x * sc_val;
                        dst_f[out_off + u * 4 + 1] = p0.y * sc_val;
                        dst_f[out_off + u * 4 + 2] = p1.x * sc_val;
                        dst_f[out_off + u * 4 + 3] = p1.y * sc_val;
                    }
                } else {
                    const __nv_bfloat16* row = reinterpret_cast<const __nv_bfloat16*>(kv_pool_void)
                        + ((size_t)page_phys * NC_PAGE + in_page) * 512;
                    const uint4 rk = *reinterpret_cast<const uint4*>(row + lane * 8);
                    const uint4 rv = *reinterpret_cast<const uint4*>(row + 256 + lane * 8);
                    const __nv_bfloat162* bk = reinterpret_cast<const __nv_bfloat162*>(&rk);
                    const __nv_bfloat162* bv = reinterpret_cast<const __nv_bfloat162*>(&rv);
                    #pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        const float2 fk = bf162_to_f2(bk[u]);
                        const float2 fv = bf162_to_f2(bv[u]);
                        s_k[0][warp][lane * 8 + u * 2 + 0] = fk.x;
                        s_k[0][warp][lane * 8 + u * 2 + 1] = fk.y;
                        s_v[0][warp][lane * 8 + u * 2 + 0] = fv.x;
                        s_v[0][warp][lane * 8 + u * 2 + 1] = fv.y;
                    }
                }
            }
        }
        if (lane == 0) s_valid[0][warp] = (uint8_t)valid_w;
        __syncthreads();
    }

    for (int kb = 0; kb < total_keys; kb += 8) {
        const int cur = (kb >> 3) & 1;
        const int nxt = cur ^ 1;
        const bool has_next = (kb + 8 < total_keys);
        int valid_n = 0;
        uint4 raw_n = make_uint4(0u, 0u, 0u, 0u);
        uint4 rv_n = make_uint4(0u, 0u, 0u, 0u);
        float4 sc_n = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (has_next) {
            const int ki_n = kb + 8 + warp;
            if (ki_n < total_keys) {
                const int k_pos = use_topk ? tk[ki_n] : ki_n;
                if (k_pos >= 0 && k_pos <= pos) {
                    valid_n = 1;
                    const int page_phys = pt[k_pos / NC_PAGE];
                    const int in_page = k_pos % NC_PAGE;
                    if constexpr (IS_FP8) {
                        const uint8_t* row = reinterpret_cast<const uint8_t*>(kv_pool_void)
                            + ((size_t)page_phys * NC_PAGE + in_page) * NC_KV_FP8_ROW;
                        sc_n = *reinterpret_cast<const float4*>(row + 512);
                        raw_n = *reinterpret_cast<const uint4*>(row + lane * 16);
                    } else {
                        const __nv_bfloat16* row = reinterpret_cast<const __nv_bfloat16*>(kv_pool_void)
                            + ((size_t)page_phys * NC_PAGE + in_page) * 512;
                        raw_n = *reinterpret_cast<const uint4*>(row + lane * 8);
                        rv_n = *reinterpret_cast<const uint4*>(row + 256 + lane * 8);
                    }
                }
            }
        }

        const bool all_valid = !use_topk && (kb + 8 <= total_keys);
        float qk[8];
        float tile_max = m_max;
        int any_valid = all_valid ? 1 : 0;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (all_valid || s_valid[cur][r]) {
                any_valid = 1;
                const float4 k0 = *reinterpret_cast<const float4*>(&s_k[cur][r][d0 + 0]);
                const float4 k1 = *reinterpret_cast<const float4*>(&s_k[cur][r][d0 + 4]);
                const float4 k2 = *reinterpret_cast<const float4*>(&s_k[cur][r][d0 + 8]);
                const float4 k3 = *reinterpret_cast<const float4*>(&s_k[cur][r][d0 + 12]);
                float d = fmaf(qv[0], k0.x, fmaf(qv[1], k0.y, fmaf(qv[2], k0.z, qv[3] * k0.w)));
                d = fmaf(qv[4], k1.x, fmaf(qv[5], k1.y, fmaf(qv[6], k1.z, fmaf(qv[7], k1.w, d))));
                d = fmaf(qv[8], k2.x, fmaf(qv[9], k2.y, fmaf(qv[10], k2.z, fmaf(qv[11], k2.w, d))));
                d = fmaf(qv[12], k3.x, fmaf(qv[13], k3.y, fmaf(qv[14], k3.z, fmaf(qv[15], k3.w, d))));
                d += __shfl_xor_sync(0xffffffffu, d, 8);
                d += __shfl_xor_sync(0xffffffffu, d, 4);
                d += __shfl_xor_sync(0xffffffffu, d, 2);
                d += __shfl_xor_sync(0xffffffffu, d, 1);
                qk[r] = d;
                tile_max = fmaxf(tile_max, d);
            } else {
                qk[r] = -3.402823466e+38f;
            }
        }
        if (any_valid) {
            const float exp_old = (m_max < -1e30f) ? 0.0f : __expf(m_max - tile_max);
            l_sum *= exp_old;
            #pragma unroll
            for (int i = 0; i < 16; ++i) acc[i] *= exp_old;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (all_valid || s_valid[cur][r]) {
                    const float p = __expf(qk[r] - tile_max);
                    l_sum += p;
                    const float4 v0 = *reinterpret_cast<const float4*>(&s_v[cur][r][d0 + 0]);
                    const float4 v1 = *reinterpret_cast<const float4*>(&s_v[cur][r][d0 + 4]);
                    const float4 v2 = *reinterpret_cast<const float4*>(&s_v[cur][r][d0 + 8]);
                    const float4 v3 = *reinterpret_cast<const float4*>(&s_v[cur][r][d0 + 12]);
                    acc[0] = fmaf(p, v0.x, acc[0]); acc[1] = fmaf(p, v0.y, acc[1]);
                    acc[2] = fmaf(p, v0.z, acc[2]); acc[3] = fmaf(p, v0.w, acc[3]);
                    acc[4] = fmaf(p, v1.x, acc[4]); acc[5] = fmaf(p, v1.y, acc[5]);
                    acc[6] = fmaf(p, v1.z, acc[6]); acc[7] = fmaf(p, v1.w, acc[7]);
                    acc[8] = fmaf(p, v2.x, acc[8]); acc[9] = fmaf(p, v2.y, acc[9]);
                    acc[10] = fmaf(p, v2.z, acc[10]); acc[11] = fmaf(p, v2.w, acc[11]);
                    acc[12] = fmaf(p, v3.x, acc[12]); acc[13] = fmaf(p, v3.y, acc[13]);
                    acc[14] = fmaf(p, v3.z, acc[14]); acc[15] = fmaf(p, v3.w, acc[15]);
                }
            }
            m_max = tile_max;
        }
        if (has_next) {
            if (valid_n) {
                if constexpr (IS_FP8) {
                    const float sc_val = (is_v == 0)
                        ? ((lane < 8) ? sc_n.x : sc_n.y)
                        : ((lane < 24) ? sc_n.z : sc_n.w);
                    float* dst_f = is_v ? s_v[nxt][warp] : s_k[nxt][warp];
                    const uint32_t words[4] = {raw_n.x, raw_n.y, raw_n.z, raw_n.w};
                    #pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        const float2 p0 = fp8x2_to_f2(static_cast<uint16_t>(words[u] & 0xFFFFu));
                        const float2 p1 = fp8x2_to_f2(static_cast<uint16_t>(words[u] >> 16));
                        dst_f[out_off + u * 4 + 0] = p0.x * sc_val;
                        dst_f[out_off + u * 4 + 1] = p0.y * sc_val;
                        dst_f[out_off + u * 4 + 2] = p1.x * sc_val;
                        dst_f[out_off + u * 4 + 3] = p1.y * sc_val;
                    }
                } else {
                    const __nv_bfloat162* bk = reinterpret_cast<const __nv_bfloat162*>(&raw_n);
                    const __nv_bfloat162* bv = reinterpret_cast<const __nv_bfloat162*>(&rv_n);
                    #pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        const float2 fk = bf162_to_f2(bk[u]);
                        const float2 fv = bf162_to_f2(bv[u]);
                        s_k[nxt][warp][lane * 8 + u * 2 + 0] = fk.x;
                        s_k[nxt][warp][lane * 8 + u * 2 + 1] = fk.y;
                        s_v[nxt][warp][lane * 8 + u * 2 + 0] = fv.x;
                        s_v[nxt][warp][lane * 8 + u * 2 + 1] = fv.y;
                    }
                }
            }
            if (lane == 0) s_valid[nxt][warp] = (uint8_t)valid_n;
            __syncthreads();
        }
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    if (h < NC_DSA_NH) {
        __nv_bfloat16* o_row = out + (size_t)tok * NC_DSA_QDIM + h * NC_DSA_HD + d0;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            o_row[i] = f32_to_bf16(acc[i] * inv_l);
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void nc_dsa_mqa_fused16_fp8(
    const __nv_bfloat16* __restrict__ qkv,
    const uint8_t* __restrict__ kv_pool,
    const int32_t* __restrict__ page_tables,
    const int32_t* __restrict__ tok_slot_ids,
    const int32_t* __restrict__ tok_positions,
    const int32_t* __restrict__ topk_indices,
    __nv_bfloat16* __restrict__ out,
    int max_pages_per_slot,
    int M
) {
    const int tok = blockIdx.x;
    if (tok >= M) return;
    const int slot = tok_slot_ids[tok];
    const int pos = tok_positions[tok];
    if (slot < 0 || pos < 0) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int t4 = lane & 3;
    const int is_v = lane >> 4;
    const int out_off = (lane & 15) * 16;
    const float scale = rsqrtf((float)NC_DSA_HD);
    constexpr int Q_ROWS = (NC_DSA_NH <= 8) ? 8 : 16;
    constexpr int Q_REPS = (Q_ROWS == 8) ? 1 : 2;

    __shared__ __align__(16) __half s_q[Q_ROWS][264];
    __shared__ __align__(16) __half s_k[32][264];
    __shared__ __align__(16) __half s_v[32][264];
    __shared__ __align__(16) __half s_p[Q_ROWS][32];
    __shared__ __align__(16) float s_qk[Q_ROWS][32];
    __shared__ float s_m[Q_ROWS];
    __shared__ float s_l[Q_ROWS];
    __shared__ float s_exp[Q_ROWS];
    __shared__ uint8_t s_valid[32];

    const __nv_bfloat16* q_base = qkv + (size_t)tok * NC_DSA_QKVDIM;
    for (int i = tid; i < Q_ROWS * 32; i += 256) {
        const int r = i >> 5;
        const int c = (i & 31) << 3;
        if (r < NC_DSA_NH) {
            const uint4 qb = *reinterpret_cast<const uint4*>(q_base + r * NC_DSA_HD + c);
            *reinterpret_cast<uint4*>(&s_q[r][c]) = make_uint4(
                bf16x2_u32_to_fp16x2_scale_u32(qb.x, scale),
                bf16x2_u32_to_fp16x2_scale_u32(qb.y, scale),
                bf16x2_u32_to_fp16x2_scale_u32(qb.z, scale),
                bf16x2_u32_to_fp16x2_scale_u32(qb.w, scale));
        } else {
            *reinterpret_cast<uint4*>(&s_q[r][c]) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    if (tid < Q_ROWS) {
        s_m[tid] = -3.402823466e+38f;
        s_l[tid] = 0.0f;
        s_exp[tid] = 0.0f;
    }
    __syncthreads();

    float acc[4][4];
    #pragma unroll
    for (int nj = 0; nj < 4; ++nj) {
        acc[nj][0] = 0.0f; acc[nj][1] = 0.0f; acc[nj][2] = 0.0f; acc[nj][3] = 0.0f;
    }

    const int total_keys = (pos < NC_TOPK) ? (pos + 1) : NC_TOPK;
    const bool use_topk = (pos >= NC_TOPK);
    const int32_t* pt = page_tables + (size_t)slot * max_pages_per_slot;
    const int32_t* tk = use_topk ? (topk_indices + (size_t)tok * NC_TOPK) : nullptr;
    const int n_warp_base = warp * 32;

    #pragma unroll 1
    for (int kb = 0; kb < total_keys; kb += 32) {
        #pragma unroll
        for (int s_i = 0; s_i < 4; ++s_i) {
            const int r = s_i * 8 + warp;
            const int ki = kb + r;
            int valid_w = 0;
            if (ki < total_keys) {
                const int k_pos = use_topk ? tk[ki] : ki;
                if (k_pos >= 0 && k_pos <= pos) {
                    valid_w = 1;
                    const int page_phys = pt[k_pos / NC_PAGE];
                    const int in_page = k_pos % NC_PAGE;
                    const uint8_t* row = kv_pool + ((size_t)page_phys * NC_PAGE + in_page) * NC_KV_FP8_ROW;
                    const float4 sc = __ldg(reinterpret_cast<const float4*>(row + 512));
                    const uint4 raw = __ldg(reinterpret_cast<const uint4*>(row + (lane << 4)));
                    const float sc_val = (is_v == 0)
                        ? ((lane < 8) ? sc.x : sc.y)
                        : ((lane < 24) ? sc.z : sc.w);
                    const __half2 sc_h2 = __float2half2_rn(sc_val);
                    __half* dst_h = is_v ? s_v[r] : s_k[r];
                    uint4* dst4 = reinterpret_cast<uint4*>(dst_h + out_off);
                    const __half2 h0 = __hmul2(decode_fp8x2_to_h2((uint16_t)(raw.x & 0xFFFFu)), sc_h2);
                    const __half2 h1 = __hmul2(decode_fp8x2_to_h2((uint16_t)(raw.x >> 16)), sc_h2);
                    const __half2 h2 = __hmul2(decode_fp8x2_to_h2((uint16_t)(raw.y & 0xFFFFu)), sc_h2);
                    const __half2 h3 = __hmul2(decode_fp8x2_to_h2((uint16_t)(raw.y >> 16)), sc_h2);
                    const __half2 h4 = __hmul2(decode_fp8x2_to_h2((uint16_t)(raw.z & 0xFFFFu)), sc_h2);
                    const __half2 h5 = __hmul2(decode_fp8x2_to_h2((uint16_t)(raw.z >> 16)), sc_h2);
                    const __half2 h6 = __hmul2(decode_fp8x2_to_h2((uint16_t)(raw.w & 0xFFFFu)), sc_h2);
                    const __half2 h7 = __hmul2(decode_fp8x2_to_h2((uint16_t)(raw.w >> 16)), sc_h2);
                    dst4[0] = make_uint4(h2_to_u32(h0), h2_to_u32(h1), h2_to_u32(h2), h2_to_u32(h3));
                    dst4[1] = make_uint4(h2_to_u32(h4), h2_to_u32(h5), h2_to_u32(h6), h2_to_u32(h7));
                }
            }
            if (!valid_w) {
                __half* dst_h = is_v ? s_v[r] : s_k[r];
                uint4* dst4 = reinterpret_cast<uint4*>(dst_h + out_off);
                dst4[0] = make_uint4(0u, 0u, 0u, 0u);
                dst4[1] = make_uint4(0u, 0u, 0u, 0u);
            }
            if (lane == 0) s_valid[r] = (uint8_t)valid_w;
        }
        __syncthreads();

        if (warp < 4) {
            const int col0 = warp * 8;
            float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll 4
            for (int kk = 0; kk < NC_DSA_HD; kk += 16) {
                const int k_lo = kk + t4 * 2;
                const int k_hi = k_lo + 8;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_q[grp][k_lo]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_q[grp][k_hi]);
                uint32_t a1 = 0u;
                uint32_t a3 = 0u;
                if constexpr (Q_ROWS == 16) {
                    a1 = *reinterpret_cast<const uint32_t*>(&s_q[grp + 8][k_lo]);
                    a3 = *reinterpret_cast<const uint32_t*>(&s_q[grp + 8][k_hi]);
                }
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_k[col0 + grp][k_lo]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_k[col0 + grp][k_hi]);
                mma_m16n8k16_f16_f32(d[0], d[1], d[2], d[3], a0, a1, a2, a3, b0, b1, d[0], d[1], d[2], d[3]);
            }
            const int c0 = col0 + t4 * 2;
            s_qk[grp][c0 + 0] = d[0];
            s_qk[grp][c0 + 1] = d[1];
            if constexpr (Q_ROWS == 16) {
                s_qk[grp + 8][c0 + 0] = d[2];
                s_qk[grp + 8][c0 + 1] = d[3];
            }
        }
        __syncthreads();

        const bool v_ok = (s_valid[lane] != 0);
        #pragma unroll
        for (int rep = 0; rep < Q_REPS; ++rep) {
            const int hi = warp + rep * 8;
            const float sc = v_ok ? s_qk[hi][lane] : -3.402823466e+38f;
            const float row_max = warp_reduce_max_all(sc);
            const float prev_m = s_m[hi];
            const float tile_max = fmaxf(prev_m, row_max);
            if (tile_max < -1e30f) {
                s_p[hi][lane] = __float2half_rn(0.0f);
                if (lane == 0) s_exp[hi] = 1.0f;
            } else {
                const float exp_old = (prev_m < -1e30f) ? 0.0f : __expf(prev_m - tile_max);
                const float p = v_ok ? __expf(sc - tile_max) : 0.0f;
                s_p[hi][lane] = __float2half_rn(p);
                const float psum = warp_reduce_sum_all(p);
                if (lane == 0) {
                    s_l[hi] = s_l[hi] * exp_old + psum;
                    s_m[hi] = tile_max;
                    s_exp[hi] = exp_old;
                }
            }
        }
        __syncthreads();

        const float eo0 = s_exp[grp];
        #pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
            acc[nj][0] *= eo0; acc[nj][1] *= eo0;
        }
        if constexpr (Q_ROWS == 16) {
            const float eo1 = s_exp[grp + 8];
            #pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                acc[nj][2] *= eo1; acc[nj][3] *= eo1;
            }
        }

        #pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
            const int k_lo = kk + t4 * 2;
            const int k_hi = k_lo + 8;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_p[grp][k_lo]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_p[grp][k_hi]);
            uint32_t a1 = 0u;
            uint32_t a3 = 0u;
            if constexpr (Q_ROWS == 16) {
                a1 = *reinterpret_cast<const uint32_t*>(&s_p[grp + 8][k_lo]);
                a3 = *reinterpret_cast<const uint32_t*>(&s_p[grp + 8][k_hi]);
            }
            #pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                const int n0 = n_warp_base + nj * 8 + grp;
                const uint32_t lo0 = *reinterpret_cast<const uint16_t*>(&s_v[k_lo + 0][n0]);
                const uint32_t hi0 = *reinterpret_cast<const uint16_t*>(&s_v[k_lo + 1][n0]);
                const uint32_t lo1 = *reinterpret_cast<const uint16_t*>(&s_v[k_hi + 0][n0]);
                const uint32_t hi1 = *reinterpret_cast<const uint16_t*>(&s_v[k_hi + 1][n0]);
                const uint32_t b0 = lo0 | (hi0 << 16);
                const uint32_t b1 = lo1 | (hi1 << 16);
                mma_m16n8k16_f16_f32(
                    acc[nj][0], acc[nj][1], acc[nj][2], acc[nj][3],
                    a0, a1, a2, a3, b0, b1,
                    acc[nj][0], acc[nj][1], acc[nj][2], acc[nj][3]);
            }
        }
        if (kb + 32 < total_keys) __syncthreads();
    }

    const float inv_l0 = (s_l[grp] > 0.0f) ? (1.0f / s_l[grp]) : 0.0f;
    __nv_bfloat16* o0_base = out + (size_t)tok * NC_DSA_QDIM + grp * NC_DSA_HD + n_warp_base + t4 * 2;
    #pragma unroll
    for (int nj = 0; nj < 4; ++nj) {
        const int off = nj * 8;
        o0_base[off + 0] = f32_to_bf16(acc[nj][0] * inv_l0);
        o0_base[off + 1] = f32_to_bf16(acc[nj][1] * inv_l0);
    }
    if constexpr (Q_ROWS == 16) {
        if (grp + 8 < NC_DSA_NH) {
            const float inv_l1 = (s_l[grp + 8] > 0.0f) ? (1.0f / s_l[grp + 8]) : 0.0f;
            __nv_bfloat16* o1_base = o0_base + 8 * NC_DSA_HD;
            #pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                const int off = nj * 8;
                o1_base[off + 0] = f32_to_bf16(acc[nj][2] * inv_l1);
                o1_base[off + 1] = f32_to_bf16(acc[nj][3] * inv_l1);
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void nc_dsa_mqa_fused16_bf16(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ kv_pool,
    const int32_t* __restrict__ page_tables,
    const int32_t* __restrict__ tok_slot_ids,
    const int32_t* __restrict__ tok_positions,
    const int32_t* __restrict__ topk_indices,
    __nv_bfloat16* __restrict__ out,
    int max_pages_per_slot,
    int M
) {
    nc_dsa_mqa_fused16_core<false>(
        qkv, kv_pool, page_tables, tok_slot_ids, tok_positions, topk_indices, out, max_pages_per_slot, M);
}

template <bool IS_FP8>
__device__ __forceinline__ void nc_dsa_mqa_fused16_splitk_core(
    const __nv_bfloat16* __restrict__ qkv,
    const void* __restrict__ kv_pool_void,
    const int32_t* __restrict__ page_tables,
    const int32_t* __restrict__ tok_slot_ids,
    const int32_t* __restrict__ tok_positions,
    const int32_t* __restrict__ topk_indices,
    float* __restrict__ partial_out,
    float* __restrict__ partial_lse,
    int max_pages_per_slot,
    int num_splits,
    int M
) {
    const int tok = blockIdx.x;
    const int sp = blockIdx.y;
    if (tok >= M || sp >= num_splits) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    constexpr int TP2_SPLIT8 = (NC_DSA_NH == 8) ? 1 : 0;
    constexpr int EPT = TP2_SPLIT8 ? 8 : 16;
    const int h = TP2_SPLIT8 ? warp : (tid >> 4);
    const int lh = TP2_SPLIT8 ? lane : (tid & 15);
    const int d0 = lh * EPT;

    const int slot = tok_slot_ids[tok];
    const int pos = tok_positions[tok];
    const size_t base = (((size_t)tok * NC_DSA_NH + h) * num_splits + sp);
    if (slot < 0 || pos < 0) {
        if (h < NC_DSA_NH) {
            for (int i = 0; i < EPT; ++i) partial_out[base * NC_DSA_HD + d0 + i] = 0.0f;
            if (lh == 0) {
                partial_lse[base * 2 + 0] = -3.402823466e+38f;
                partial_lse[base * 2 + 1] = 0.0f;
            }
        }
        return;
    }

    const int total_keys = (pos < NC_TOPK) ? (pos + 1) : NC_TOPK;
    const bool use_topk = (pos >= NC_TOPK);
    const int chunk = (total_keys + num_splits - 1) / num_splits;
    const int k_begin = sp * chunk;
    const int k_end = min(total_keys, k_begin + chunk);
    if (k_begin >= k_end) {
        if (h < NC_DSA_NH) {
            for (int i = 0; i < EPT; ++i) partial_out[base * NC_DSA_HD + d0 + i] = 0.0f;
            if (lh == 0) {
                partial_lse[base * 2 + 0] = -3.402823466e+38f;
                partial_lse[base * 2 + 1] = 0.0f;
            }
        }
        return;
    }

    const float scale = rsqrtf((float)NC_DSA_HD);
    float qv[EPT];
    float acc[EPT];
    #pragma unroll
    for (int i = 0; i < EPT; ++i) {
        qv[i] = 0.0f;
        acc[i] = 0.0f;
    }
    if (h < NC_DSA_NH) {
        const __nv_bfloat16* q_row = qkv + (size_t)tok * NC_DSA_QKVDIM + h * NC_DSA_HD + d0;
        #pragma unroll
        for (int i = 0; i < EPT; ++i) {
            qv[i] = bf16_to_f32(q_row[i]) * scale;
        }
    }
    float m_max = -3.402823466e+38f;
    float l_sum = 0.0f;

    __shared__ __align__(16) float s_k[8][256];
    __shared__ __align__(16) float s_v[8][256];
    __shared__ uint8_t s_valid[8];

    const int32_t* pt = page_tables + (size_t)slot * max_pages_per_slot;
    const int32_t* tk = use_topk ? (topk_indices + (size_t)tok * NC_TOPK) : nullptr;
    const uint64_t pol = createpolicy_l2_evict_first();

    for (int kb = k_begin; kb < k_end; kb += 8) {
        const int ki = kb + warp;
        int valid_w = 0;
        if (ki < k_end) {
            const int k_pos = use_topk ? tk[ki] : ki;
            if (k_pos >= 0 && k_pos <= pos) {
                valid_w = 1;
                const int page_phys = pt[k_pos / NC_PAGE];
                const int in_page = k_pos % NC_PAGE;
                if constexpr (IS_FP8) {
                    const uint8_t* row = reinterpret_cast<const uint8_t*>(kv_pool_void)
                        + ((size_t)page_phys * NC_PAGE + in_page) * NC_KV_FP8_ROW;
                    const float4 sc = *reinterpret_cast<const float4*>(row + 512);
                    const uint4 raw = nc_dsa_ld_cs_u4_pol(reinterpret_cast<const uint4*>(row + lane * 16), pol);
                    const int is_v = lane >> 4;
                    const float sc_val = (is_v == 0)
                        ? ((lane < 8) ? sc.x : sc.y)
                        : ((lane < 24) ? sc.z : sc.w);
                    float* dst_f = is_v ? s_v[warp] : s_k[warp];
                    const int out_off = (lane & 15) * 16;
                    const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
                    #pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        const float2 p0 = fp8x2_to_f2(static_cast<uint16_t>(words[u] & 0xFFFFu));
                        const float2 p1 = fp8x2_to_f2(static_cast<uint16_t>(words[u] >> 16));
                        dst_f[out_off + u * 4 + 0] = p0.x * sc_val;
                        dst_f[out_off + u * 4 + 1] = p0.y * sc_val;
                        dst_f[out_off + u * 4 + 2] = p1.x * sc_val;
                        dst_f[out_off + u * 4 + 3] = p1.y * sc_val;
                    }
                } else {
                    const __nv_bfloat16* row = reinterpret_cast<const __nv_bfloat16*>(kv_pool_void)
                        + ((size_t)page_phys * NC_PAGE + in_page) * 512;
                    const uint4 rk = nc_dsa_ld_cs_u4_pol(reinterpret_cast<const uint4*>(row + lane * 8), pol);
                    s_k[warp][lane * 8 + 0] = __bfloat162float(__ushort_as_bfloat16(static_cast<unsigned short>(rk.x & 0xFFFFu)));
                    s_k[warp][lane * 8 + 1] = __bfloat162float(__ushort_as_bfloat16(static_cast<unsigned short>(rk.x >> 16)));
                    s_k[warp][lane * 8 + 2] = __bfloat162float(__ushort_as_bfloat16(static_cast<unsigned short>(rk.y & 0xFFFFu)));
                    s_k[warp][lane * 8 + 3] = __bfloat162float(__ushort_as_bfloat16(static_cast<unsigned short>(rk.y >> 16)));
                    s_k[warp][lane * 8 + 4] = __bfloat162float(__ushort_as_bfloat16(static_cast<unsigned short>(rk.z & 0xFFFFu)));
                    s_k[warp][lane * 8 + 5] = __bfloat162float(__ushort_as_bfloat16(static_cast<unsigned short>(rk.z >> 16)));
                    s_k[warp][lane * 8 + 6] = __bfloat162float(__ushort_as_bfloat16(static_cast<unsigned short>(rk.w & 0xFFFFu)));
                    s_k[warp][lane * 8 + 7] = __bfloat162float(__ushort_as_bfloat16(static_cast<unsigned short>(rk.w >> 16)));
                    const uint4 rv = nc_dsa_ld_cs_u4_pol(reinterpret_cast<const uint4*>(row + 256 + lane * 8), pol);
                    s_v[warp][lane * 8 + 0] = __bfloat162float(__ushort_as_bfloat16(static_cast<unsigned short>(rv.x & 0xFFFFu)));
                    s_v[warp][lane * 8 + 1] = __bfloat162float(__ushort_as_bfloat16(static_cast<unsigned short>(rv.x >> 16)));
                    s_v[warp][lane * 8 + 2] = __bfloat162float(__ushort_as_bfloat16(static_cast<unsigned short>(rv.y & 0xFFFFu)));
                    s_v[warp][lane * 8 + 3] = __bfloat162float(__ushort_as_bfloat16(static_cast<unsigned short>(rv.y >> 16)));
                    s_v[warp][lane * 8 + 4] = __bfloat162float(__ushort_as_bfloat16(static_cast<unsigned short>(rv.z & 0xFFFFu)));
                    s_v[warp][lane * 8 + 5] = __bfloat162float(__ushort_as_bfloat16(static_cast<unsigned short>(rv.z >> 16)));
                    s_v[warp][lane * 8 + 6] = __bfloat162float(__ushort_as_bfloat16(static_cast<unsigned short>(rv.w & 0xFFFFu)));
                    s_v[warp][lane * 8 + 7] = __bfloat162float(__ushort_as_bfloat16(static_cast<unsigned short>(rv.w >> 16)));
                }
            }
        }
        if (lane == 0) s_valid[warp] = (uint8_t)valid_w;
        __syncthreads();

        float qk[8];
        float tile_max = m_max;
        int any_valid = 0;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (s_valid[r]) {
                any_valid = 1;
                float d;
                if constexpr (TP2_SPLIT8) {
                    const float4 k0 = *reinterpret_cast<const float4*>(&s_k[r][d0 + 0]);
                    const float4 k1 = *reinterpret_cast<const float4*>(&s_k[r][d0 + 4]);
                    d = fmaf(qv[0], k0.x, fmaf(qv[1], k0.y, fmaf(qv[2], k0.z, qv[3] * k0.w)));
                    d = fmaf(qv[4], k1.x, fmaf(qv[5], k1.y, fmaf(qv[6], k1.z, fmaf(qv[7], k1.w, d))));
                    d += __shfl_xor_sync(0xffffffffu, d, 16);
                } else {
                    const float4 k0 = *reinterpret_cast<const float4*>(&s_k[r][d0 + 0]);
                    const float4 k1 = *reinterpret_cast<const float4*>(&s_k[r][d0 + 4]);
                    const float4 k2 = *reinterpret_cast<const float4*>(&s_k[r][d0 + 8]);
                    const float4 k3 = *reinterpret_cast<const float4*>(&s_k[r][d0 + 12]);
                    d = fmaf(qv[0], k0.x, fmaf(qv[1], k0.y, fmaf(qv[2], k0.z, qv[3] * k0.w)));
                    d = fmaf(qv[4], k1.x, fmaf(qv[5], k1.y, fmaf(qv[6], k1.z, fmaf(qv[7], k1.w, d))));
                    d = fmaf(qv[8], k2.x, fmaf(qv[9], k2.y, fmaf(qv[10], k2.z, fmaf(qv[11], k2.w, d))));
                    d = fmaf(qv[12], k3.x, fmaf(qv[13], k3.y, fmaf(qv[14], k3.z, fmaf(qv[15], k3.w, d))));
                }
                d += __shfl_xor_sync(0xffffffffu, d, 8);
                d += __shfl_xor_sync(0xffffffffu, d, 4);
                d += __shfl_xor_sync(0xffffffffu, d, 2);
                d += __shfl_xor_sync(0xffffffffu, d, 1);
                qk[r] = d;
                tile_max = fmaxf(tile_max, d);
            } else {
                qk[r] = -3.402823466e+38f;
            }
        }
        if (any_valid) {
            const float exp_old = (m_max < -1e30f) ? 0.0f : __expf(m_max - tile_max);
            l_sum *= exp_old;
            #pragma unroll
            for (int i = 0; i < EPT; ++i) acc[i] *= exp_old;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (s_valid[r]) {
                    const float p = __expf(qk[r] - tile_max);
                    l_sum += p;
                    const float4 v0 = *reinterpret_cast<const float4*>(&s_v[r][d0 + 0]);
                    const float4 v1 = *reinterpret_cast<const float4*>(&s_v[r][d0 + 4]);
                    acc[0] = fmaf(p, v0.x, acc[0]); acc[1] = fmaf(p, v0.y, acc[1]);
                    acc[2] = fmaf(p, v0.z, acc[2]); acc[3] = fmaf(p, v0.w, acc[3]);
                    acc[4] = fmaf(p, v1.x, acc[4]); acc[5] = fmaf(p, v1.y, acc[5]);
                    acc[6] = fmaf(p, v1.z, acc[6]); acc[7] = fmaf(p, v1.w, acc[7]);
                    if constexpr (!TP2_SPLIT8) {
                        const float4 v2 = *reinterpret_cast<const float4*>(&s_v[r][d0 + 8]);
                        const float4 v3 = *reinterpret_cast<const float4*>(&s_v[r][d0 + 12]);
                        acc[8] = fmaf(p, v2.x, acc[8]); acc[9] = fmaf(p, v2.y, acc[9]);
                        acc[10] = fmaf(p, v2.z, acc[10]); acc[11] = fmaf(p, v2.w, acc[11]);
                        acc[12] = fmaf(p, v3.x, acc[12]); acc[13] = fmaf(p, v3.y, acc[13]);
                        acc[14] = fmaf(p, v3.z, acc[14]); acc[15] = fmaf(p, v3.w, acc[15]);
                    }
                }
            }
            m_max = tile_max;
        }
        __syncthreads();
    }

    if (h < NC_DSA_NH) {
        #pragma unroll
        for (int i = 0; i < EPT; ++i) {
            partial_out[base * NC_DSA_HD + d0 + i] = acc[i];
        }
        if (lh == 0) {
            partial_lse[base * 2 + 0] = m_max;
            partial_lse[base * 2 + 1] = l_sum;
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void nc_dsa_mqa_fused16_splitk_fp8(
    const __nv_bfloat16* __restrict__ qkv,
    const uint8_t* __restrict__ kv_pool,
    const int32_t* __restrict__ page_tables,
    const int32_t* __restrict__ tok_slot_ids,
    const int32_t* __restrict__ tok_positions,
    const int32_t* __restrict__ topk_indices,
    float* __restrict__ partial_out,
    float* __restrict__ partial_lse,
    int max_pages_per_slot,
    int num_splits,
    int M
) {
    nc_dsa_mqa_fused16_splitk_core<true>(
        qkv, kv_pool, page_tables, tok_slot_ids, tok_positions, topk_indices,
        partial_out, partial_lse, max_pages_per_slot, num_splits, M);
}

extern "C" __global__ __launch_bounds__(256, 2) void nc_dsa_mqa_fused16_splitk_bf16(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ kv_pool,
    const int32_t* __restrict__ page_tables,
    const int32_t* __restrict__ tok_slot_ids,
    const int32_t* __restrict__ tok_positions,
    const int32_t* __restrict__ topk_indices,
    float* __restrict__ partial_out,
    float* __restrict__ partial_lse,
    int max_pages_per_slot,
    int num_splits,
    int M
) {
    nc_dsa_mqa_fused16_splitk_core<false>(
        qkv, kv_pool, page_tables, tok_slot_ids, tok_positions, topk_indices,
        partial_out, partial_lse, max_pages_per_slot, num_splits, M);
}

__device__ __forceinline__ void nc_dsa_prune_2048_inplace(
    uint32_t* sc,
    int32_t* ids,
    int cnt,
    uint32_t& out_thresh,
    uint32_t* s_hist,
    uint32_t* s_keep,
    int16_t* s_holes,
    int16_t* s_mv,
    uint32_t& s_pref,
    int32_t& s_need,
    int32_t& s_nholes,
    int32_t& s_nmv,
    int32_t& s_tie_k_cutoff,
    int tid
) {
    if (tid == 0) { s_pref = 0u; s_need = NC_TOPK; }
    __syncthreads();
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        const uint32_t pm = (pass == 0) ? 0u : (~0u << (shift + 8));
        const uint32_t cp = s_pref;
        if (tid < 256) s_hist[tid] = 0u;
        __syncthreads();
        for (int i = tid; i < cnt; i += blockDim.x) {
            const uint32_t o = sc[i];
            if ((o & pm) == cp) atomicAdd(&s_hist[(o >> shift) & 0xFFu], 1u);
        }
        __syncthreads();
        if (tid == 0) {
            int32_t rem = s_need;
            int chosen = 0;
            for (int b = 255; b >= 0; --b) {
                const int32_t c = (int32_t)s_hist[b];
                if (rem <= c) { chosen = b; break; }
                rem -= c;
            }
            s_pref = cp | ((uint32_t)chosen << shift);
            s_need = rem;
        }
        __syncthreads();
    }
    const uint32_t thresh = s_pref;
    const int32_t tie_need = s_need;

    if (tid == 0) { s_pref = 0u; s_need = tie_need; }
    __syncthreads();
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        const uint32_t pm = (pass == 0) ? 0u : (~0u << (shift + 8));
        const uint32_t cp = s_pref;
        if (tid < 256) s_hist[tid] = 0u;
        __syncthreads();
        for (int i = tid; i < cnt; i += blockDim.x) {
            if (sc[i] == thresh) {
                const uint32_t kp = (uint32_t)ids[i];
                if ((kp & pm) == cp) atomicAdd(&s_hist[(kp >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();
        if (tid == 0) {
            int32_t rem = s_need;
            int chosen = 0;
            for (int b = 0; b < 256; ++b) {
                const int32_t c = (int32_t)s_hist[b];
                if (rem <= c) { chosen = b; break; }
                rem -= c;
            }
            s_pref = cp | ((uint32_t)chosen << shift);
            s_need = rem;
        }
        __syncthreads();
    }
    if (tid == 0) {
        s_tie_k_cutoff = (int32_t)s_pref;
        s_nholes = 0;
        s_nmv = 0;
    }
    for (int w = tid; w < 80; w += blockDim.x) s_keep[w] = 0u;
    __syncthreads();

    const int32_t k_cut = s_tie_k_cutoff;
    for (int i = tid; i < cnt; i += blockDim.x) {
        const uint32_t o = sc[i];
        const bool keep = (o > thresh) || (tie_need > 0 && o == thresh && ids[i] <= k_cut);
        if (keep) {
            atomicOr(&s_keep[i >> 5], 1u << (i & 31));
        }
    }
    __syncthreads();

    for (int i = tid; i < NC_TOPK; i += blockDim.x) {
        if (((s_keep[i >> 5] >> (i & 31)) & 1u) == 0u) {
            const int h_i = atomicAdd(&s_nholes, 1);
            if (h_i < 512) s_holes[h_i] = (int16_t)i;
        }
    }
    for (int i = NC_TOPK + tid; i < cnt; i += blockDim.x) {
        if (((s_keep[i >> 5] >> (i & 31)) & 1u) != 0u) {
            const int m_i = atomicAdd(&s_nmv, 1);
            if (m_i < 512) s_mv[m_i] = (int16_t)i;
        }
    }
    __syncthreads();

    const int nmv = min(s_nmv, s_nholes);
    for (int j = tid; j < nmv; j += blockDim.x) {
        const int dst = (int)s_holes[j];
        const int src = (int)s_mv[j];
        sc[dst] = sc[src];
        ids[dst] = ids[src];
    }
    if (tid == 0) out_thresh = thresh;
    __syncthreads();
}

extern "C" __global__ __launch_bounds__(512, 1) void nc_dsa_indexer_topk_fp8_q128_stripe(
    const __nv_bfloat16* __restrict__ idx_q,
    const __nv_bfloat16* __restrict__ idx_kw,
    const uint8_t* __restrict__ idx_k_pool,
    const int32_t* __restrict__ page_tables,
    const int32_t* __restrict__ tok_slot_ids,
    const int32_t* __restrict__ tok_positions,
    uint32_t* __restrict__ cand_sc_buf,
    int32_t* __restrict__ cand_id_buf,
    int32_t* __restrict__ stripe_cnt_buf,
    int max_pages_per_slot,
    int q_base,
    int m_total,
    int num_stripes,
    int cap
) {
    const int stripe = blockIdx.x;
    const int qt_idx = blockIdx.y;
    const int q0 = q_base + qt_idx * 128;
    const int qn = min(128, m_total - q0);
    if (qn <= 0 || stripe >= num_stripes) return;
    const int slot = tok_slot_ids[q0];
    if (slot < 0) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    extern __shared__ __align__(16) uint8_t s_dyn[];
    uint8_t (*s_q)[4 * 128] = reinterpret_cast<uint8_t (*)[4 * 128]>(s_dyn);
    uint8_t (*s_k)[128] = reinterpret_cast<uint8_t (*)[128]>(s_dyn + 65536);
    float (*s_qsc)[4] = reinterpret_cast<float (*)[4]>(s_dyn + 73728);
    float* s_ksc = reinterpret_cast<float*>(s_dyn + 75776);
    float (*s_w)[4] = reinterpret_cast<float (*)[4]>(s_dyn + 76032);
    int32_t* s_pos = reinterpret_cast<int32_t*>(s_dyn + 78080);
    uint32_t* s_thresh = reinterpret_cast<uint32_t*>(s_dyn + 78592);
    int32_t* s_cnt = reinterpret_cast<int32_t*>(s_dyn + 79104);
    uint8_t* s_pruned = s_dyn + 79616;
    uint32_t* s_hist = reinterpret_cast<uint32_t*>(s_dyn + 79744);
    uint32_t* s_keep = reinterpret_cast<uint32_t*>(s_dyn + 80768);
    int16_t* s_holes = reinterpret_cast<int16_t*>(s_dyn + 81088);
    int16_t* s_mv = reinterpret_cast<int16_t*>(s_dyn + 82112);
    int32_t* s_ctrl = reinterpret_cast<int32_t*>(s_dyn + 83136);

    int32_t& s_max_pos = s_ctrl[0];
    int32_t& s_need_prune = s_ctrl[1];
    uint32_t& s_p_pref = *reinterpret_cast<uint32_t*>(&s_ctrl[2]);
    int32_t& s_p_need = s_ctrl[3];
    int32_t& s_nholes = s_ctrl[4];
    int32_t& s_nmv = s_ctrl[5];
    int32_t& s_kcut = s_ctrl[6];

    if (tid < 128) {
        s_pos[tid] = (tid < qn) ? tok_positions[q0 + tid] : -1;
        s_thresh[tid] = 0u;
        s_cnt[tid] = 0;
        s_pruned[tid] = 0u;
    }
    for (int i = tid; i < 512; i += 512) {
        const int qi = i >> 2;
        const int h = i & 3;
        const float w_scale = rsqrtf(128.0f * 4.0f);
        s_w[qi][h] = (qi < qn) ? (bf16_to_f32(idx_kw[(size_t)(q0 + qi) * 132 + 128 + h]) * w_scale) : 0.0f;
    }
    __syncthreads();

    if (tid == 0) {
        int mp = -1;
        for (int i = 0; i < qn; ++i) {
            if (s_pos[i] > mp) mp = s_pos[i];
        }
        s_max_pos = mp;
    }
    __syncthreads();

    const int max_pos = s_max_pos;
    if (max_pos < NC_TOPK) return;

    const int total_pages = (max_pos / NC_PAGE) + 1;
    const int p_chunk = (total_pages + num_stripes - 1) / num_stripes;
    const int p_begin = stripe * p_chunk;
    const int p_end = min(total_pages, p_begin + p_chunk);
    const size_t stripe_q_base = ((size_t)qt_idx * num_stripes + stripe) * 128;

    if (p_begin >= p_end) {
        if (tid < qn) stripe_cnt_buf[stripe_q_base + tid] = 0;
        return;
    }

    for (int row_id = warp; row_id < 512; row_id += 16) {
        const int qi = row_id >> 2;
        const int h = row_id & 3;
        if (qi < qn) {
            const __nv_bfloat162* q_b2 = reinterpret_cast<const __nv_bfloat162*>(
                idx_q + ((size_t)(q0 + qi) * 4 + h) * 128);
            const float2 f01 = bf162_to_f2(q_b2[lane * 2 + 0]);
            const float2 f23 = bf162_to_f2(q_b2[lane * 2 + 1]);
            const float am = warp_reduce_max_all(
                fmaxf(fmaxf(fabsf(f01.x), fabsf(f01.y)), fmaxf(fabsf(f23.x), fabsf(f23.y))));
            const float qsc = pow2_ceil_scale_from_amax(am, 1e-10f);
            const float inv = (qsc == 0.0f) ? 0.0f : (1.0f / qsc);
            const uint32_t b0 = (uint32_t)f32_to_fp8_e4m3(f01.x * inv);
            const uint32_t b1 = (uint32_t)f32_to_fp8_e4m3(f01.y * inv);
            const uint32_t b2 = (uint32_t)f32_to_fp8_e4m3(f23.x * inv);
            const uint32_t b3 = (uint32_t)f32_to_fp8_e4m3(f23.y * inv);
            reinterpret_cast<uint32_t*>(&s_q[qi][h * 128])[lane] =
                b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            if (lane == 0) s_qsc[qi][h] = qsc;
        } else {
            reinterpret_cast<uint32_t*>(&s_q[qi][h * 128])[lane] = 0u;
            if (lane == 0) s_qsc[qi][h] = 0.0f;
        }
    }
    __syncthreads();

    const int grp = lane >> 2;
    const int t4 = lane & 3;
    const int row0 = (warp >> 1) * 16;
    const int col0 = (warp & 1) * 32;
    const int qr0 = row0 + grp;
    const int qr1 = row0 + grp + 8;
    const int pq0 = (qr0 < qn) ? s_pos[qr0] : -1;
    const int pq1 = (qr1 < qn) ? s_pos[qr1] : -1;
    const uint64_t pol = createpolicy_l2_evict_first();
    const int prune_trigger = cap - 64;

    uint32_t* my_sc0 = cand_sc_buf + (stripe_q_base + qr0) * (size_t)cap;
    int32_t* my_id0 = cand_id_buf + (stripe_q_base + qr0) * (size_t)cap;
    uint32_t* my_sc1 = cand_sc_buf + (stripe_q_base + qr1) * (size_t)cap;
    int32_t* my_id1 = cand_id_buf + (stripe_q_base + qr1) * (size_t)cap;

    for (int page_logical = p_begin; page_logical < p_end; ++page_logical) {
        const int k_start = page_logical * NC_PAGE;
        const int page_phys = page_tables[(size_t)slot * max_pages_per_slot + page_logical];
        const uint8_t* page_ptr = idx_k_pool + (size_t)page_phys * NC_PAGE * NC_IDX_FP8_ROW;

        if (tid < 256) {
            const int key_load = tid >> 2;
            const int lane4 = tid & 3;
            if (k_start + key_load <= max_pos) {
                const uint8_t* k_row = page_ptr + (size_t)key_load * NC_IDX_FP8_ROW;
                if (lane4 == 0) {
                    s_ksc[key_load] = __uint_as_float(
                        nc_dsa_ld_cs_u32_pol(reinterpret_cast<const uint32_t*>(k_row + 128), pol));
                }
                const uint32_t* k_u32 = reinterpret_cast<const uint32_t*>(k_row);
                uint32_t* sk_u32 = reinterpret_cast<uint32_t*>(s_k[key_load]);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int idx_u = i * 4 + lane4;
                    sk_u32[idx_u] = nc_dsa_ld_cs_u32_pol(k_u32 + idx_u, pol);
                }
            } else {
                if (lane4 == 0) s_ksc[key_load] = 0.0f;
                uint32_t* sk_u32 = reinterpret_cast<uint32_t*>(s_k[key_load]);
                #pragma unroll
                for (int i = 0; i < 8; ++i) sk_u32[i * 4 + lane4] = 0u;
            }
        }
        if (tid == 0) s_need_prune = 0;
        __syncthreads();

        #pragma unroll 1
        for (int nh = 0; nh < 2; ++nh) {
            const int sub_col0 = col0 + nh * 16;
            float tot0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float tot1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const int kc0 = sub_col0 + t4 * 2;
            const int kc1 = kc0 + 8;
            const float sc00 = s_ksc[kc0 + 0], sc01 = s_ksc[kc0 + 1];
            const float sc10 = s_ksc[kc1 + 0], sc11 = s_ksc[kc1 + 1];

            #pragma unroll
            for (int h = 0; h < 4; ++h) {
                float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float d1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                const int h_off = h * 128;
                #pragma unroll
                for (int d_off = 0; d_off < 128; d_off += 32) {
                    const int c_lo = d_off + t4 * 4;
                    const int c_hi = c_lo + 16;
                    uint32_t a[4];
                    a[0] = *reinterpret_cast<const uint32_t*>(&s_q[qr0][h_off + c_lo]);
                    a[1] = *reinterpret_cast<const uint32_t*>(&s_q[qr1][h_off + c_lo]);
                    a[2] = *reinterpret_cast<const uint32_t*>(&s_q[qr0][h_off + c_hi]);
                    a[3] = *reinterpret_cast<const uint32_t*>(&s_q[qr1][h_off + c_hi]);
                    uint32_t b0[2], b1[2];
                    b0[0] = *reinterpret_cast<const uint32_t*>(&s_k[sub_col0 + grp][c_lo]);
                    b0[1] = *reinterpret_cast<const uint32_t*>(&s_k[sub_col0 + grp][c_hi]);
                    nc_dsa_mma_m16n8k32_e4m3(d0, a, b0, d0);
                    b1[0] = *reinterpret_cast<const uint32_t*>(&s_k[sub_col0 + 8 + grp][c_lo]);
                    b1[1] = *reinterpret_cast<const uint32_t*>(&s_k[sub_col0 + 8 + grp][c_hi]);
                    nc_dsa_mma_m16n8k32_e4m3(d1, a, b1, d1);
                }
                const float w0 = s_w[qr0][h] * s_qsc[qr0][h];
                const float w1 = s_w[qr1][h] * s_qsc[qr1][h];
                tot0[0] = fmaf(w0, fmaxf(0.0f, d0[0] * sc00), tot0[0]);
                tot0[1] = fmaf(w0, fmaxf(0.0f, d0[1] * sc01), tot0[1]);
                tot0[2] = fmaf(w1, fmaxf(0.0f, d0[2] * sc00), tot0[2]);
                tot0[3] = fmaf(w1, fmaxf(0.0f, d0[3] * sc01), tot0[3]);
                tot1[0] = fmaf(w0, fmaxf(0.0f, d1[0] * sc10), tot1[0]);
                tot1[1] = fmaf(w0, fmaxf(0.0f, d1[1] * sc11), tot1[1]);
                tot1[2] = fmaf(w1, fmaxf(0.0f, d1[2] * sc10), tot1[2]);
                tot1[3] = fmaf(w1, fmaxf(0.0f, d1[3] * sc11), tot1[3]);
            }

            if (pq0 >= NC_TOPK) {
                const uint32_t th0 = s_thresh[qr0];
                const bool pr0 = (s_pruned[qr0] != 0u);
                const int kps[4] = {k_start + kc0, k_start + kc0 + 1, k_start + kc1, k_start + kc1 + 1};
                const float vals[4] = {tot0[0], tot0[1], tot1[0], tot1[1]};
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    if (kps[u] <= pq0) {
                        const uint32_t o = float_to_ordered_u32(vals[u]);
                        if (!pr0 || o > th0) {
                            const int pos_i = atomicAdd(&s_cnt[qr0], 1);
                            my_sc0[pos_i] = o; my_id0[pos_i] = kps[u];
                        }
                    }
                }
            }
            if (pq1 >= NC_TOPK) {
                const uint32_t th1 = s_thresh[qr1];
                const bool pr1 = (s_pruned[qr1] != 0u);
                const int kps[4] = {k_start + kc0, k_start + kc0 + 1, k_start + kc1, k_start + kc1 + 1};
                const float vals[4] = {tot0[2], tot0[3], tot1[2], tot1[3]};
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    if (kps[u] <= pq1) {
                        const uint32_t o = float_to_ordered_u32(vals[u]);
                        if (!pr1 || o > th1) {
                            const int pos_i = atomicAdd(&s_cnt[qr1], 1);
                            my_sc1[pos_i] = o; my_id1[pos_i] = kps[u];
                        }
                    }
                }
            }
        }
        __syncthreads();

        if (tid < qn && s_cnt[tid] >= prune_trigger) s_need_prune = 1;
        __syncthreads();
        if (s_need_prune) {
            for (int qi = 0; qi < qn; ++qi) {
                if (s_cnt[qi] >= prune_trigger) {
                    nc_dsa_prune_2048_inplace(
                        cand_sc_buf + (stripe_q_base + qi) * (size_t)cap,
                        cand_id_buf + (stripe_q_base + qi) * (size_t)cap,
                        s_cnt[qi], s_thresh[qi], s_hist, s_keep, s_holes, s_mv,
                        s_p_pref, s_p_need, s_nholes, s_nmv, s_kcut, tid);
                    if (tid == 0) {
                        s_cnt[qi] = NC_TOPK;
                        s_pruned[qi] = 1u;
                    }
                    __syncthreads();
                }
            }
        }
    }

    for (int qi = 0; qi < qn; ++qi) {
        if (s_cnt[qi] > NC_TOPK) {
            nc_dsa_prune_2048_inplace(
                cand_sc_buf + (stripe_q_base + qi) * (size_t)cap,
                cand_id_buf + (stripe_q_base + qi) * (size_t)cap,
                s_cnt[qi], s_thresh[qi], s_hist, s_keep, s_holes, s_mv,
                s_p_pref, s_p_need, s_nholes, s_nmv, s_kcut, tid);
            if (tid == 0) s_cnt[qi] = NC_TOPK;
            __syncthreads();
        }
    }
    if (tid < qn) {
        stripe_cnt_buf[stripe_q_base + tid] = s_cnt[tid];
    }
}

extern "C" __global__ __launch_bounds__(256) void nc_dsa_indexer_topk_merge(
    const uint32_t* __restrict__ cand_sc_buf,
    const int32_t* __restrict__ cand_id_buf,
    const int32_t* __restrict__ stripe_cnt_buf,
    const int32_t* __restrict__ tok_positions,
    int32_t* __restrict__ out_topk,
    int q_base,
    int m_total,
    int num_stripes,
    int cap
) {
    const int q_rel = blockIdx.x;
    const int q_abs = q_base + q_rel;
    if (q_abs >= m_total) return;
    if (tok_positions[q_abs] < NC_TOPK) return;

    const int qt_idx = q_rel >> 7;
    const int qi = q_rel & 127;
    const int tid = threadIdx.x;

    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_pref;
    __shared__ int32_t s_need;
    __shared__ int32_t s_out_cnt;
    __shared__ int32_t s_kcut;

    if (tid == 0) { s_pref = 0u; s_need = NC_TOPK; s_out_cnt = 0; }
    __syncthreads();

    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        const uint32_t pm = (pass == 0) ? 0u : (~0u << (shift + 8));
        const uint32_t cp = s_pref;
        s_hist[tid] = 0u;
        __syncthreads();
        for (int sp = 0; sp < num_stripes; ++sp) {
            const size_t sb = ((size_t)qt_idx * num_stripes + sp) * 128 + qi;
            const int cnt = stripe_cnt_buf[sb];
            const uint32_t* sc = cand_sc_buf + sb * (size_t)cap;
            for (int i = tid; i < cnt; i += 256) {
                const uint32_t o = sc[i];
                if ((o & pm) == cp) atomicAdd(&s_hist[(o >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();
        if (tid == 0) {
            int32_t rem = s_need;
            int chosen = 0;
            for (int b = 255; b >= 0; --b) {
                const int32_t c = (int32_t)s_hist[b];
                if (rem <= c) { chosen = b; break; }
                rem -= c;
            }
            s_pref = cp | ((uint32_t)chosen << shift);
            s_need = rem;
        }
        __syncthreads();
    }

    const uint32_t thresh = s_pref;
    const int32_t tie_need = s_need;
    if (tid == 0) { s_pref = 0u; s_need = tie_need; }
    __syncthreads();
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        const uint32_t pm = (pass == 0) ? 0u : (~0u << (shift + 8));
        const uint32_t cp = s_pref;
        s_hist[tid] = 0u;
        __syncthreads();
        for (int sp = 0; sp < num_stripes; ++sp) {
            const size_t sb = ((size_t)qt_idx * num_stripes + sp) * 128 + qi;
            const int cnt = stripe_cnt_buf[sb];
            const uint32_t* sc = cand_sc_buf + sb * (size_t)cap;
            const int32_t* ids = cand_id_buf + sb * (size_t)cap;
            for (int i = tid; i < cnt; i += 256) {
                if (sc[i] == thresh) {
                    const uint32_t kp = (uint32_t)ids[i];
                    if ((kp & pm) == cp) atomicAdd(&s_hist[(kp >> shift) & 0xFFu], 1u);
                }
            }
        }
        __syncthreads();
        if (tid == 0) {
            int32_t rem = s_need;
            int chosen = 0;
            for (int b = 0; b < 256; ++b) {
                const int32_t c = (int32_t)s_hist[b];
                if (rem <= c) { chosen = b; break; }
                rem -= c;
            }
            s_pref = cp | ((uint32_t)chosen << shift);
            s_need = rem;
        }
        __syncthreads();
    }
    if (tid == 0) s_kcut = (int32_t)s_pref;
    __syncthreads();

    const int32_t k_cut = s_kcut;
    int32_t* dst = out_topk + (size_t)q_abs * NC_TOPK;
    for (int sp = 0; sp < num_stripes; ++sp) {
        const size_t sb = ((size_t)qt_idx * num_stripes + sp) * 128 + qi;
        const int cnt = stripe_cnt_buf[sb];
        const uint32_t* sc = cand_sc_buf + sb * (size_t)cap;
        const int32_t* ids = cand_id_buf + sb * (size_t)cap;
        for (int i = tid; i < cnt; i += 256) {
            const uint32_t o = sc[i];
            if (o > thresh || (o == thresh && ids[i] <= k_cut)) {
                const int idx = atomicAdd(&s_out_cnt, 1);
                if (idx < NC_TOPK) dst[idx] = ids[i];
            }
        }
    }
}
