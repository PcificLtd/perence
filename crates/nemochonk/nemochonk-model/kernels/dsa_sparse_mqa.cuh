#pragma once

#include "common_sm121a.cuh"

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

extern "C" __global__ __launch_bounds__(256, 2) void nc_dsa_indexer_score_fp8_tiled32(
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
    uint32_t (*s_q)[4 * 64] = reinterpret_cast<uint32_t (*)[4 * 64]>(s_dyn);
    uint32_t (*s_k)[64] = reinterpret_cast<uint32_t (*)[64]>(s_dyn + 32768);
    float* s_ksc = reinterpret_cast<float*>(s_dyn + 49152);
    float (*s_w)[4] = reinterpret_cast<float (*)[4]>(s_dyn + 49408);
    int32_t* s_pos = reinterpret_cast<int32_t*>(s_dyn + 49920);
    int32_t& s_max_pos = *reinterpret_cast<int32_t*>(s_dyn + 50048);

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

    const __nv_bfloat162* q_b2 = reinterpret_cast<const __nv_bfloat162*>(idx_q);
    for (int qi = 0; qi < qn; ++qi) {
        const __half2 h2 = __float22half2_rn(__bfloat1622float2(q_b2[(size_t)qi * 256 + tid]));
        s_q[qi][tid] = *reinterpret_cast<const uint32_t*>(&h2);
    }
    for (int qi = qn; qi < 32; ++qi) {
        s_q[qi][tid] = 0u;
    }

    const int page_phys = page_tables[(size_t)slot * max_pages_per_slot + page_logical];
    const uint8_t* page_ptr = idx_k_pool + (size_t)page_phys * NC_PAGE * NC_IDX_FP8_ROW;
    const int key_load = tid >> 2;
    const int lane4 = tid & 3;
    if (k_start + key_load <= max_pos) {
        const uint8_t* k_row = page_ptr + (size_t)key_load * NC_IDX_FP8_ROW;
        if (lane4 == 0) {
            s_ksc[key_load] = *reinterpret_cast<const float*>(k_row + 128);
        }
        const uint32_t* k_u32 = reinterpret_cast<const uint32_t*>(k_row + lane4 * 32);
        const int p0 = lane4 * 16;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t w = k_u32[i];
            const __half2 a = __float22half2_rn(fp8x2_to_f2(static_cast<uint16_t>(w & 0xFFFFu)));
            const __half2 b = __float22half2_rn(fp8x2_to_f2(static_cast<uint16_t>(w >> 16)));
            s_k[key_load][p0 + 2 * i + 0] = *reinterpret_cast<const uint32_t*>(&a);
            s_k[key_load][p0 + 2 * i + 1] = *reinterpret_cast<const uint32_t*>(&b);
        }
    } else {
        if (lane4 == 0) s_ksc[key_load] = 0.0f;
        const int p0 = lane4 * 16;
        #pragma unroll
        for (int i = 0; i < 16; ++i) s_k[key_load][p0 + i] = 0u;
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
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
        const int h_off = h * 64;
        #pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            const int p0 = kk * 8;
            uint32_t a[4];
            a[0] = s_q[qr0][h_off + p0 + t4];
            a[1] = s_q[qr1][h_off + p0 + t4];
            a[2] = s_q[qr0][h_off + p0 + 4 + t4];
            a[3] = s_q[qr1][h_off + p0 + 4 + t4];

            uint32_t b0[2];
            b0[0] = s_k[col0 + grp][p0 + t4];
            b0[1] = s_k[col0 + grp][p0 + 4 + t4];
            nc_dsa_mma_m16n8k16(d0, a, b0, d0);

            uint32_t b1[2];
            b1[0] = s_k[col0 + 8 + grp][p0 + t4];
            b1[1] = s_k[col0 + 8 + grp][p0 + 4 + t4];
            nc_dsa_mma_m16n8k16(d1, a, b1, d1);
        }
        const float w0 = s_w[qr0][h];
        const float w1 = s_w[qr1][h];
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
    const float k_sc = *reinterpret_cast<const float*>(k_row + 128);
    const int d0 = lane4 * 32;

    float kv[32];
    const uint32_t* k_u32 = reinterpret_cast<const uint32_t*>(k_row + d0);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t w = k_u32[i];
        const float2 p0 = fp8x2_to_f2(static_cast<uint16_t>(w & 0xFFFFu));
        const float2 p1 = fp8x2_to_f2(static_cast<uint16_t>(w >> 16));
        kv[4 * i + 0] = p0.x; kv[4 * i + 1] = p0.y;
        kv[4 * i + 2] = p1.x; kv[4 * i + 3] = p1.y;
    }

    float total = 0.0f;
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        float dot = 0.0f;
        const float* qh = s_q + h * 128 + d0;
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            dot = fmaf(qh[i], kv[i], dot);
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
    const float* row = scores + (size_t)tok * score_stride;
    int32_t* dst = out_topk + (size_t)tok * NC_TOPK;

    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ int32_t s_need;
    __shared__ int32_t s_out_cnt;

    if (tid == 0) {
        s_prefix = 0u;
        s_need = NC_TOPK;
        s_out_cnt = 0;
    }
    __syncthreads();

    const int n_vec = n >> 2;
    const float4* row4 = reinterpret_cast<const float4*>(row);

    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        const uint32_t pref_mask = (pass == 0) ? 0u : (~0u << (shift + 8));
        const uint32_t cur_pref = s_prefix;

        s_hist[tid] = 0u;
        __syncthreads();

        const uint32_t zero_ord = 0x80000000u;
        const bool zero_matches = ((zero_ord & pref_mask) == cur_pref);
        uint32_t local_zeros = 0u;

        for (int i = tid; i < n_vec; i += 256) {
            const float4 v = row4[i];
            const uint32_t o0 = float_to_ordered_u32(v.x);
            const uint32_t o1 = float_to_ordered_u32(v.y);
            const uint32_t o2 = float_to_ordered_u32(v.z);
            const uint32_t o3 = float_to_ordered_u32(v.w);
            if (o0 == zero_ord) { if (zero_matches) ++local_zeros; } else if ((o0 & pref_mask) == cur_pref) atomicAdd(&s_hist[(o0 >> shift) & 0xFFu], 1u);
            if (o1 == zero_ord) { if (zero_matches) ++local_zeros; } else if ((o1 & pref_mask) == cur_pref) atomicAdd(&s_hist[(o1 >> shift) & 0xFFu], 1u);
            if (o2 == zero_ord) { if (zero_matches) ++local_zeros; } else if ((o2 & pref_mask) == cur_pref) atomicAdd(&s_hist[(o2 >> shift) & 0xFFu], 1u);
            if (o3 == zero_ord) { if (zero_matches) ++local_zeros; } else if ((o3 & pref_mask) == cur_pref) atomicAdd(&s_hist[(o3 >> shift) & 0xFFu], 1u);
        }
        for (int i = (n_vec << 2) + tid; i < n; i += 256) {
            uint32_t ord = float_to_ordered_u32(row[i]);
            if (ord == zero_ord) {
                if (zero_matches) ++local_zeros;
            } else if ((ord & pref_mask) == cur_pref) {
                atomicAdd(&s_hist[(ord >> shift) & 0xFFu], 1u);
            }
        }
        if (zero_matches) {
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                local_zeros += __shfl_down_sync(0xffffffffu, local_zeros, off);
            }
            if ((tid & 31) == 0 && local_zeros > 0u) {
                atomicAdd(&s_hist[(zero_ord >> shift) & 0xFFu], local_zeros);
            }
        }
        __syncthreads();

        if (tid == 0) {
            int32_t rem = s_need;
            int chosen = 0;
            for (int b = 255; b >= 0; --b) {
                int32_t c = (int32_t)s_hist[b];
                if (rem <= c) {
                    chosen = b;
                    break;
                }
                rem -= c;
            }
            s_prefix = cur_pref | ((uint32_t)chosen << shift);
            s_need = rem;
        }
        __syncthreads();
    }

    const uint32_t thresh = s_prefix;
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
    for (int i = tid; i < n; i += 256) {
        if (s_out_cnt >= NC_TOPK) break;
        uint32_t ord = float_to_ordered_u32(row[i]);
        if (ord == thresh) {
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
    const int h = tid >> 4;
    const int l16 = tid & 15;
    const int d0 = l16 << 4;
    const float scale = rsqrtf((float)NC_DSA_HD);

    float qv[16];
    float acc[16];
    const __nv_bfloat16* q_row = qkv + (size_t)tok * NC_DSA_QKVDIM + h * NC_DSA_HD + d0;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        qv[i] = bf16_to_f32(q_row[i]) * scale;
        acc[i] = 0.0f;
    }
    float m_max = -3.402823466e+38f;
    float l_sum = 0.0f;

    __shared__ float s_k[256];
    __shared__ float s_v[256];

    const int total_keys = (pos < NC_TOPK) ? (pos + 1) : NC_TOPK;
    const bool use_topk = (pos >= NC_TOPK);
    const int32_t* pt = page_tables + (size_t)slot * max_pages_per_slot;
    const int32_t* tk = use_topk ? (topk_indices + (size_t)tok * NC_TOPK) : nullptr;

    for (int ki = 0; ki < total_keys; ++ki) {
        const int k_pos = use_topk ? tk[ki] : ki;
        if (k_pos < 0 || k_pos > pos) continue;
        const int page_phys = pt[k_pos / NC_PAGE];
        const int in_page = k_pos % NC_PAGE;

        if constexpr (IS_FP8) {
            const uint8_t* row = reinterpret_cast<const uint8_t*>(kv_pool_void)
                + ((size_t)page_phys * NC_PAGE + in_page) * NC_KV_FP8_ROW;
            const float* sc = reinterpret_cast<const float*>(row + 512);
            const int g = tid >> 7;
            s_k[tid] = fp8_to_f32(row[tid]) * sc[g];
            s_v[tid] = fp8_to_f32(row[256 + tid]) * sc[2 + g];
        } else {
            const __nv_bfloat16* row = reinterpret_cast<const __nv_bfloat16*>(kv_pool_void)
                + ((size_t)page_phys * NC_PAGE + in_page) * 512;
            s_k[tid] = bf16_to_f32(row[tid]);
            s_v[tid] = bf16_to_f32(row[256 + tid]);
        }
        __syncthreads();

        float qk = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) qk = fmaf(qv[i], s_k[d0 + i], qk);
        qk += __shfl_xor_sync(0xffffffffu, qk, 8);
        qk += __shfl_xor_sync(0xffffffffu, qk, 4);
        qk += __shfl_xor_sync(0xffffffffu, qk, 2);
        qk += __shfl_xor_sync(0xffffffffu, qk, 1);

        const float new_max = fmaxf(m_max, qk);
        const float exp_old = (m_max < -1e30f) ? 0.0f : __expf(m_max - new_max);
        const float p = __expf(qk - new_max);
        l_sum = l_sum * exp_old + p;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            acc[i] = fmaf(p, s_v[d0 + i], acc[i] * exp_old);
        }
        m_max = new_max;
        __syncthreads();
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    __nv_bfloat16* o_row = out + (size_t)tok * NC_DSA_QDIM + h * NC_DSA_HD + d0;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        o_row[i] = f32_to_bf16(acc[i] * inv_l);
    }
}

extern "C" __global__ __launch_bounds__(256) void nc_dsa_mqa_fused16_fp8(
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
    nc_dsa_mqa_fused16_core<true>(
        qkv, kv_pool, page_tables, tok_slot_ids, tok_positions, topk_indices, out, max_pages_per_slot, M);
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
