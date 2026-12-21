#pragma once

#include "common_sm121a.cuh"

extern "C" __global__ __launch_bounds__(256) void nc_embed_to_wide_streams(
    const __nv_bfloat16* __restrict__ emb_table,
    const int32_t* __restrict__ token_ids,
    __nv_bfloat16* __restrict__ streams,
    int M
) {
    const int tok = blockIdx.x;
    if (tok >= M) return;
    const int tid = threadIdx.x;
    const int id = token_ids[tok];
    const uint4* src = reinterpret_cast<const uint4*>(emb_table + (size_t)id * NC_D);
    const int n_vec = NC_D >> 3;
    uint4* dst0 = reinterpret_cast<uint4*>(streams + ((size_t)tok * NC_STREAMS + 0) * NC_D);
    uint4* dst1 = reinterpret_cast<uint4*>(streams + ((size_t)tok * NC_STREAMS + 1) * NC_D);
    uint4* dst2 = reinterpret_cast<uint4*>(streams + ((size_t)tok * NC_STREAMS + 2) * NC_D);
    for (int i = tid; i < n_vec; i += 256) {
        uint4 v = src[i];
        dst0[i] = v;
        dst1[i] = v;
        dst2[i] = v;
    }
}

extern "C" __global__ __launch_bounds__(256) void nc_override_embed_streams(
    const __nv_bfloat16* __restrict__ img_rows,
    const int32_t* __restrict__ tok_offsets,
    __nv_bfloat16* __restrict__ dst,
    int num_img_rows,
    int num_streams,
    int max_tok
) {
    const int r = blockIdx.x;
    if (r >= num_img_rows) return;
    const int tok = tok_offsets[r];
    if (tok < 0 || tok >= max_tok) return;
    const int tid = threadIdx.x;
    const uint4* src = reinterpret_cast<const uint4*>(img_rows + (size_t)r * NC_D);
    const int n_vec = NC_D >> 3;
    if (num_streams == 3) {
        uint4* d0 = reinterpret_cast<uint4*>(dst + ((size_t)tok * NC_STREAMS + 0) * NC_D);
        uint4* d1 = reinterpret_cast<uint4*>(dst + ((size_t)tok * NC_STREAMS + 1) * NC_D);
        uint4* d2 = reinterpret_cast<uint4*>(dst + ((size_t)tok * NC_STREAMS + 2) * NC_D);
        for (int i = tid; i < n_vec; i += 256) {
            uint4 v = src[i];
            d0[i] = v;
            d1[i] = v;
            d2[i] = v;
        }
    } else {
        uint4* d0 = reinterpret_cast<uint4*>(dst + (size_t)tok * NC_D);
        for (int i = tid; i < n_vec; i += 256) {
            d0[i] = src[i];
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void nc_embed_single(
    const __nv_bfloat16* __restrict__ emb_table,
    const int32_t* __restrict__ token_ids,
    __nv_bfloat16* __restrict__ out,
    int M
) {
    const int tok = blockIdx.x;
    if (tok >= M) return;
    const int tid = threadIdx.x;
    const int id = token_ids[tok];
    const uint4* src = reinterpret_cast<const uint4*>(emb_table + (size_t)id * NC_D);
    uint4* dst = reinterpret_cast<uint4*>(out + (size_t)tok * NC_D);
    const int n_vec = NC_D >> 3;
    for (int i = tid; i < n_vec; i += 256) {
        dst[i] = src[i];
    }
}

extern "C" __global__ __launch_bounds__(256) void nc_embed_single_at(
    const __nv_bfloat16* __restrict__ emb_table,
    const int32_t* __restrict__ token_ids,
    int idx,
    __nv_bfloat16* __restrict__ out
) {
    const int tid = threadIdx.x;
    const int id = token_ids[idx];
    const uint4* src = reinterpret_cast<const uint4*>(emb_table + (size_t)id * NC_D);
    uint4* dst = reinterpret_cast<uint4*>(out);
    const int n_vec = NC_D >> 3;
    for (int i = tid; i < n_vec; i += 256) {
        dst[i] = src[i];
    }
}

extern "C" __global__ __launch_bounds__(256) void nc_copy_slot_hidden(
    __nv_bfloat16* __restrict__ slot_pool,
    __nv_bfloat16* __restrict__ buf,
    const int32_t* __restrict__ d_tok_slots,
    int tok_idx_offset,
    int to_slot
) {
    const int b = blockIdx.x;
    const int slot = d_tok_slots[b];
    if (slot < 0) return;
    const int tid = threadIdx.x;
    const int n_vec = NC_D >> 3;
    uint4* s_ptr = reinterpret_cast<uint4*>(slot_pool + (size_t)slot * NC_D);
    uint4* b_ptr = reinterpret_cast<uint4*>(buf + (size_t)(to_slot ? (tok_idx_offset + b) : b) * NC_D);
    if (to_slot) {
        for (int i = tid; i < n_vec; i += 256) s_ptr[i] = b_ptr[i];
    } else {
        for (int i = tid; i < n_vec; i += 256) b_ptr[i] = s_ptr[i];
    }
}

template <bool STREAM_CS>
__device__ __forceinline__ void nc_wide_read_dual_rmsnorm_impl(
    const __nv_bfloat16* __restrict__ streams,
    const float* __restrict__ read_logit1,
    const float* __restrict__ norm_w1,
    __nv_bfloat16* __restrict__ out1,
    const float* __restrict__ read_logit2,
    const float* __restrict__ norm_w2,
    __nv_bfloat16* __restrict__ out2,
    int M
) {
    const int tok = blockIdx.x;
    if (tok >= M) return;
    const int tid = threadIdx.x;
    const bool has2 = (out2 != nullptr);

    const float f1_0 = bf16_to_f32(f32_to_bf16(sigmoid_f(read_logit1[0])));
    const float f1_1 = bf16_to_f32(f32_to_bf16(sigmoid_f(read_logit1[1])));
    const float f1_2 = bf16_to_f32(f32_to_bf16(sigmoid_f(read_logit1[2])));
    float f2_0 = 0.0f, f2_1 = 0.0f, f2_2 = 0.0f;
    if (has2) {
        f2_0 = bf16_to_f32(f32_to_bf16(sigmoid_f(read_logit2[0])));
        f2_1 = bf16_to_f32(f32_to_bf16(sigmoid_f(read_logit2[1])));
        f2_2 = bf16_to_f32(f32_to_bf16(sigmoid_f(read_logit2[2])));
    }

    const uint4* s0 = reinterpret_cast<const uint4*>(streams + ((size_t)tok * 3 + 0) * NC_D);
    const uint4* s1 = reinterpret_cast<const uint4*>(streams + ((size_t)tok * 3 + 1) * NC_D);
    const uint4* s2 = reinterpret_cast<const uint4*>(streams + ((size_t)tok * 3 + 2) * NC_D);

    __shared__ float s_red[16];
    uint4 local1[2];
    uint4 local2[2];
    float ss1 = 0.0f;
    float ss2 = 0.0f;

    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int u = tid + j * 256;
        if (u < (NC_D >> 3)) {
            uint4 r0, r1, r2;
            if constexpr (STREAM_CS) {
                r0 = ld_cs_u4(s0 + u);
                r1 = ld_cs_u4(s1 + u);
                r2 = ld_cs_u4(s2 + u);
            } else {
                r0 = s0[u];
                r1 = s1[u];
                r2 = s2[u];
            }
            const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
            const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&r2);
            __nv_bfloat162* o1p = reinterpret_cast<__nv_bfloat162*>(&local1[j]);
            __nv_bfloat162* o2p = reinterpret_cast<__nv_bfloat162*>(&local2[j]);
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float2 x0 = bf162_to_f2(b0[e]);
                const float2 x1 = bf162_to_f2(b1[e]);
                const float2 x2 = bf162_to_f2(b2[e]);
                const __nv_bfloat162 m1b = f2_to_bf162(
                    fmaf(f1_0, x0.x, fmaf(f1_1, x1.x, f1_2 * x2.x)),
                    fmaf(f1_0, x0.y, fmaf(f1_1, x1.y, f1_2 * x2.y)));
                o1p[e] = m1b;
                const float2 m1 = bf162_to_f2(m1b);
                ss1 = fmaf(m1.x, m1.x, fmaf(m1.y, m1.y, ss1));
                if (has2) {
                    const __nv_bfloat162 m2b = f2_to_bf162(
                        fmaf(f2_0, x0.x, fmaf(f2_1, x1.x, f2_2 * x2.x)),
                        fmaf(f2_0, x0.y, fmaf(f2_1, x1.y, f2_2 * x2.y)));
                    o2p[e] = m2b;
                    const float2 m2 = bf162_to_f2(m2b);
                    ss2 = fmaf(m2.x, m2.x, fmaf(m2.y, m2.y, ss2));
                }
            }
        }
    }

    float sum1, sum2;
    block_reduce_sum2_256(ss1, ss2, s_red, sum1, sum2);
    const float inv1 = rsqrtf(sum1 * (1.0f / (float)NC_D) + NC_NORM_EPS);
    const float inv2 = rsqrtf(sum2 * (1.0f / (float)NC_D) + NC_NORM_EPS);

    uint4* o1 = reinterpret_cast<uint4*>(out1 + (size_t)tok * NC_D);
    uint4* o2 = has2 ? reinterpret_cast<uint4*>(out2 + (size_t)tok * NC_D) : nullptr;
    const float4* nw1 = reinterpret_cast<const float4*>(norm_w1);
    const float4* nw2 = has2 ? reinterpret_cast<const float4*>(norm_w2) : nullptr;

    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int u = tid + j * 256;
        if (u < (NC_D >> 3)) {
            const float4 wa0 = nw1[u * 2 + 0];
            const float4 wa1 = nw1[u * 2 + 1];
            const __nv_bfloat162* m1p = reinterpret_cast<const __nv_bfloat162*>(&local1[j]);
            uint4 res1;
            __nv_bfloat162* r1p = reinterpret_cast<__nv_bfloat162*>(&res1);
            const float2 f0 = bf162_to_f2(m1p[0]);
            const float2 f1 = bf162_to_f2(m1p[1]);
            const float2 f2 = bf162_to_f2(m1p[2]);
            const float2 f3 = bf162_to_f2(m1p[3]);
            r1p[0] = f2_to_bf162(f0.x * inv1 * wa0.x, f0.y * inv1 * wa0.y);
            r1p[1] = f2_to_bf162(f1.x * inv1 * wa0.z, f1.y * inv1 * wa0.w);
            r1p[2] = f2_to_bf162(f2.x * inv1 * wa1.x, f2.y * inv1 * wa1.y);
            r1p[3] = f2_to_bf162(f3.x * inv1 * wa1.z, f3.y * inv1 * wa1.w);
            o1[u] = res1;

            if (has2) {
                const float4 wb0 = nw2[u * 2 + 0];
                const float4 wb1 = nw2[u * 2 + 1];
                const __nv_bfloat162* m2p = reinterpret_cast<const __nv_bfloat162*>(&local2[j]);
                uint4 res2;
                __nv_bfloat162* r2p = reinterpret_cast<__nv_bfloat162*>(&res2);
                const float2 g0 = bf162_to_f2(m2p[0]);
                const float2 g1 = bf162_to_f2(m2p[1]);
                const float2 g2 = bf162_to_f2(m2p[2]);
                const float2 g3 = bf162_to_f2(m2p[3]);
                r2p[0] = f2_to_bf162(g0.x * inv2 * wb0.x, g0.y * inv2 * wb0.y);
                r2p[1] = f2_to_bf162(g1.x * inv2 * wb0.z, g1.y * inv2 * wb0.w);
                r2p[2] = f2_to_bf162(g2.x * inv2 * wb1.x, g2.y * inv2 * wb1.y);
                r2p[3] = f2_to_bf162(g3.x * inv2 * wb1.z, g3.y * inv2 * wb1.w);
                o2[u] = res2;
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void nc_wide_read_dual_rmsnorm(
    const __nv_bfloat16* __restrict__ streams,
    const float* __restrict__ read_logit1,
    const float* __restrict__ norm_w1,
    __nv_bfloat16* __restrict__ out1,
    const float* __restrict__ read_logit2,
    const float* __restrict__ norm_w2,
    __nv_bfloat16* __restrict__ out2,
    int M
) {
    if (M >= 1024) {
        nc_wide_read_dual_rmsnorm_impl<true>(streams, read_logit1, norm_w1, out1, read_logit2, norm_w2, out2, M);
    } else {
        nc_wide_read_dual_rmsnorm_impl<false>(streams, read_logit1, norm_w1, out1, read_logit2, norm_w2, out2, M);
    }
}

template <bool STREAM_CS>
__device__ __forceinline__ void nc_wide_write_and_read_impl(
    __nv_bfloat16* __restrict__ streams,
    const __nv_bfloat16* __restrict__ update,
    const __nv_bfloat16* __restrict__ extra_update,
    const float* __restrict__ write_logit,
    const float* __restrict__ ret_logit,
    const float* __restrict__ next_read_logit,
    const float* __restrict__ next_norm_w,
    __nv_bfloat16* __restrict__ next_out,
    int M
) {
    const int tok = blockIdx.x;
    if (tok >= M) return;
    const int tid = threadIdx.x;
    uint64_t pol_ef = 0ull;
    if constexpr (STREAM_CS) pol_ef = createpolicy_l2_evict_first();
    (void)pol_ef;

    const float w0 = 2.0f * sigmoid_f(write_logit[0]);
    const float w1 = 2.0f * sigmoid_f(write_logit[1]);
    const float w2 = 2.0f * sigmoid_f(write_logit[2]);
    const float r0 = fmaf(sigmoid_f(-ret_logit[0]), -NC_MAX_FORGET, 1.0f);
    const float r1 = fmaf(sigmoid_f(-ret_logit[1]), -NC_MAX_FORGET, 1.0f);
    const float r2 = fmaf(sigmoid_f(-ret_logit[2]), -NC_MAX_FORGET, 1.0f);

    const bool do_read = (next_out != nullptr);
    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f;
    if (do_read) {
        f0 = bf16_to_f32(f32_to_bf16(sigmoid_f(next_read_logit[0])));
        f1 = bf16_to_f32(f32_to_bf16(sigmoid_f(next_read_logit[1])));
        f2 = bf16_to_f32(f32_to_bf16(sigmoid_f(next_read_logit[2])));
    }

    uint4* s0 = reinterpret_cast<uint4*>(streams + ((size_t)tok * 3 + 0) * NC_D);
    uint4* s1 = reinterpret_cast<uint4*>(streams + ((size_t)tok * 3 + 1) * NC_D);
    uint4* s2 = reinterpret_cast<uint4*>(streams + ((size_t)tok * 3 + 2) * NC_D);
    const uint4* up = reinterpret_cast<const uint4*>(update + (size_t)tok * NC_D);
    const uint4* ex = (extra_update != nullptr)
        ? reinterpret_cast<const uint4*>(extra_update + (size_t)tok * NC_D)
        : nullptr;

    __shared__ float s_red[8];
    uint4 local_mix[2];
    float ss = 0.0f;

    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int u = tid + j * 256;
        if (u < (NC_D >> 3)) {
            const uint4 ru = STREAM_CS ? ld_cs_u4(up + u) : up[u];
            const uint4 re = (ex != nullptr) ? (STREAM_CS ? ld_cs_u4(ex + u) : ex[u]) : make_uint4(0u, 0u, 0u, 0u);
            uint4 rs0, rs1, rs2;
            if constexpr (STREAM_CS) {
                rs0 = ld_rw_ef_u4(s0 + u, pol_ef);
                rs1 = ld_rw_ef_u4(s1 + u, pol_ef);
                rs2 = ld_rw_ef_u4(s2 + u, pol_ef);
            } else {
                rs0 = s0[u];
                rs1 = s1[u];
                rs2 = s2[u];
            }
            const __nv_bfloat162* ub = reinterpret_cast<const __nv_bfloat162*>(&ru);
            const __nv_bfloat162* eb = reinterpret_cast<const __nv_bfloat162*>(&re);
            const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&rs0);
            const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&rs1);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&rs2);
            uint4 os0, os1, os2;
            __nv_bfloat162* o0p = reinterpret_cast<__nv_bfloat162*>(&os0);
            __nv_bfloat162* o1p = reinterpret_cast<__nv_bfloat162*>(&os1);
            __nv_bfloat162* o2p = reinterpret_cast<__nv_bfloat162*>(&os2);
            __nv_bfloat162* mp = reinterpret_cast<__nv_bfloat162*>(&local_mix[j]);
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                float2 uv = bf162_to_f2(ub[e]);
                if (ex != nullptr) {
                    const float2 ev = bf162_to_f2(eb[e]);
                    uv.x += ev.x;
                    uv.y += ev.y;
                }
                const float2 x0 = bf162_to_f2(b0[e]);
                const float2 x1 = bf162_to_f2(b1[e]);
                const float2 x2 = bf162_to_f2(b2[e]);
                const __nv_bfloat162 n0b = f2_to_bf162(fmaf(uv.x, w0, x0.x * r0), fmaf(uv.y, w0, x0.y * r0));
                const __nv_bfloat162 n1b = f2_to_bf162(fmaf(uv.x, w1, x1.x * r1), fmaf(uv.y, w1, x1.y * r1));
                const __nv_bfloat162 n2b = f2_to_bf162(fmaf(uv.x, w2, x2.x * r2), fmaf(uv.y, w2, x2.y * r2));
                o0p[e] = n0b;
                o1p[e] = n1b;
                o2p[e] = n2b;
                if (do_read) {
                    const float2 n0 = bf162_to_f2(n0b);
                    const float2 n1 = bf162_to_f2(n1b);
                    const float2 n2 = bf162_to_f2(n2b);
                    const __nv_bfloat162 mb = f2_to_bf162(
                        fmaf(f0, n0.x, fmaf(f1, n1.x, f2 * n2.x)),
                        fmaf(f0, n0.y, fmaf(f1, n1.y, f2 * n2.y)));
                    mp[e] = mb;
                    const float2 mf = bf162_to_f2(mb);
                    ss = fmaf(mf.x, mf.x, fmaf(mf.y, mf.y, ss));
                }
            }
            if constexpr (STREAM_CS) {
                st_ef_u4(s0 + u, os0, pol_ef);
                st_ef_u4(s1 + u, os1, pol_ef);
                st_ef_u4(s2 + u, os2, pol_ef);
            } else {
                s0[u] = os0;
                s1[u] = os1;
                s2[u] = os2;
            }
        }
    }

    if (do_read) {
        const float inv = rsqrtf(block_reduce_sum_256(ss, s_red) * (1.0f / (float)NC_D) + NC_NORM_EPS);
        uint4* o = reinterpret_cast<uint4*>(next_out + (size_t)tok * NC_D);
        const float4* nw = reinterpret_cast<const float4*>(next_norm_w);
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int u = tid + j * 256;
            if (u < (NC_D >> 3)) {
                const float4 wa0 = __ldg(nw + u * 2 + 0);
                const float4 wa1 = __ldg(nw + u * 2 + 1);
                const __nv_bfloat162* mp = reinterpret_cast<const __nv_bfloat162*>(&local_mix[j]);
                uint4 res;
                __nv_bfloat162* rp = reinterpret_cast<__nv_bfloat162*>(&res);
                const float2 g0 = bf162_to_f2(mp[0]);
                const float2 g1 = bf162_to_f2(mp[1]);
                const float2 g2 = bf162_to_f2(mp[2]);
                const float2 g3 = bf162_to_f2(mp[3]);
                rp[0] = f2_to_bf162(g0.x * inv * wa0.x, g0.y * inv * wa0.y);
                rp[1] = f2_to_bf162(g1.x * inv * wa0.z, g1.y * inv * wa0.w);
                rp[2] = f2_to_bf162(g2.x * inv * wa1.x, g2.y * inv * wa1.y);
                rp[3] = f2_to_bf162(g3.x * inv * wa1.z, g3.y * inv * wa1.w);
                o[u] = res;
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void nc_wide_write_and_read(
    __nv_bfloat16* __restrict__ streams,
    const __nv_bfloat16* __restrict__ update,
    const __nv_bfloat16* __restrict__ extra_update,
    const float* __restrict__ write_logit,
    const float* __restrict__ ret_logit,
    const float* __restrict__ next_read_logit,
    const float* __restrict__ next_norm_w,
    __nv_bfloat16* __restrict__ next_out,
    int M
) {
    if (M >= 1024) {
        nc_wide_write_and_read_impl<true>(
            streams, update, extra_update, write_logit, ret_logit,
            next_read_logit, next_norm_w, next_out, M);
    } else {
        nc_wide_write_and_read_impl<false>(
            streams, update, extra_update, write_logit, ret_logit,
            next_read_logit, next_norm_w, next_out, M);
    }
}

template <bool STREAM_CS>
__device__ __forceinline__ void nc_wide_write_and_dual_read_impl(
    __nv_bfloat16* __restrict__ streams,
    const __nv_bfloat16* __restrict__ update,
    const __nv_bfloat16* __restrict__ extra_update,
    const float* __restrict__ write_logit,
    const float* __restrict__ ret_logit,
    const float* __restrict__ next_read_logit1,
    const float* __restrict__ next_norm_w1,
    __nv_bfloat16* __restrict__ next_out1,
    const float* __restrict__ next_read_logit2,
    const float* __restrict__ next_norm_w2,
    __nv_bfloat16* __restrict__ next_out2,
    int M
) {
    const int tok = blockIdx.x;
    if (tok >= M) return;
    const int tid = threadIdx.x;
    uint64_t pol_ef = 0ull;
    if constexpr (STREAM_CS) pol_ef = createpolicy_l2_evict_first();
    (void)pol_ef;

    const float w0 = 2.0f * sigmoid_f(write_logit[0]);
    const float w1 = 2.0f * sigmoid_f(write_logit[1]);
    const float w2 = 2.0f * sigmoid_f(write_logit[2]);
    const float r0 = fmaf(sigmoid_f(-ret_logit[0]), -NC_MAX_FORGET, 1.0f);
    const float r1 = fmaf(sigmoid_f(-ret_logit[1]), -NC_MAX_FORGET, 1.0f);
    const float r2 = fmaf(sigmoid_f(-ret_logit[2]), -NC_MAX_FORGET, 1.0f);

    const bool has1 = (next_out1 != nullptr);
    const bool has2 = (next_out2 != nullptr);
    float f1_0 = 0.0f, f1_1 = 0.0f, f1_2 = 0.0f;
    float f2_0 = 0.0f, f2_1 = 0.0f, f2_2 = 0.0f;
    if (has1) {
        f1_0 = bf16_to_f32(f32_to_bf16(sigmoid_f(next_read_logit1[0])));
        f1_1 = bf16_to_f32(f32_to_bf16(sigmoid_f(next_read_logit1[1])));
        f1_2 = bf16_to_f32(f32_to_bf16(sigmoid_f(next_read_logit1[2])));
    }
    if (has2) {
        f2_0 = bf16_to_f32(f32_to_bf16(sigmoid_f(next_read_logit2[0])));
        f2_1 = bf16_to_f32(f32_to_bf16(sigmoid_f(next_read_logit2[1])));
        f2_2 = bf16_to_f32(f32_to_bf16(sigmoid_f(next_read_logit2[2])));
    }

    uint4* s0 = reinterpret_cast<uint4*>(streams + ((size_t)tok * 3 + 0) * NC_D);
    uint4* s1 = reinterpret_cast<uint4*>(streams + ((size_t)tok * 3 + 1) * NC_D);
    uint4* s2 = reinterpret_cast<uint4*>(streams + ((size_t)tok * 3 + 2) * NC_D);
    const uint4* up = reinterpret_cast<const uint4*>(update + (size_t)tok * NC_D);
    const uint4* ex = (extra_update != nullptr)
        ? reinterpret_cast<const uint4*>(extra_update + (size_t)tok * NC_D)
        : nullptr;

    __shared__ float s_red[16];
    uint4 local1[2];
    uint4 local2[2];
    float ss1 = 0.0f;
    float ss2 = 0.0f;

    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int u = tid + j * 256;
        if (u < (NC_D >> 3)) {
            const uint4 ru = STREAM_CS ? ld_cs_u4(up + u) : up[u];
            const uint4 re = (ex != nullptr) ? (STREAM_CS ? ld_cs_u4(ex + u) : ex[u]) : make_uint4(0u, 0u, 0u, 0u);
            uint4 rs0, rs1, rs2;
            if constexpr (STREAM_CS) {
                rs0 = ld_rw_ef_u4(s0 + u, pol_ef);
                rs1 = ld_rw_ef_u4(s1 + u, pol_ef);
                rs2 = ld_rw_ef_u4(s2 + u, pol_ef);
            } else {
                rs0 = s0[u];
                rs1 = s1[u];
                rs2 = s2[u];
            }
            const __nv_bfloat162* ub = reinterpret_cast<const __nv_bfloat162*>(&ru);
            const __nv_bfloat162* eb = reinterpret_cast<const __nv_bfloat162*>(&re);
            const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&rs0);
            const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&rs1);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&rs2);
            uint4 os0, os1, os2;
            __nv_bfloat162* o0p = reinterpret_cast<__nv_bfloat162*>(&os0);
            __nv_bfloat162* o1p = reinterpret_cast<__nv_bfloat162*>(&os1);
            __nv_bfloat162* o2p = reinterpret_cast<__nv_bfloat162*>(&os2);
            __nv_bfloat162* m1p = reinterpret_cast<__nv_bfloat162*>(&local1[j]);
            __nv_bfloat162* m2p = reinterpret_cast<__nv_bfloat162*>(&local2[j]);
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                float2 uv = bf162_to_f2(ub[e]);
                if (ex != nullptr) {
                    const float2 ev = bf162_to_f2(eb[e]);
                    uv.x += ev.x;
                    uv.y += ev.y;
                }
                const float2 x0 = bf162_to_f2(b0[e]);
                const float2 x1 = bf162_to_f2(b1[e]);
                const float2 x2 = bf162_to_f2(b2[e]);
                const __nv_bfloat162 n0b = f2_to_bf162(fmaf(uv.x, w0, x0.x * r0), fmaf(uv.y, w0, x0.y * r0));
                const __nv_bfloat162 n1b = f2_to_bf162(fmaf(uv.x, w1, x1.x * r1), fmaf(uv.y, w1, x1.y * r1));
                const __nv_bfloat162 n2b = f2_to_bf162(fmaf(uv.x, w2, x2.x * r2), fmaf(uv.y, w2, x2.y * r2));
                o0p[e] = n0b;
                o1p[e] = n1b;
                o2p[e] = n2b;
                if (has1 || has2) {
                    const float2 n0 = bf162_to_f2(n0b);
                    const float2 n1 = bf162_to_f2(n1b);
                    const float2 n2 = bf162_to_f2(n2b);
                    if (has1) {
                        const __nv_bfloat162 m1b = f2_to_bf162(
                            fmaf(f1_0, n0.x, fmaf(f1_1, n1.x, f1_2 * n2.x)),
                            fmaf(f1_0, n0.y, fmaf(f1_1, n1.y, f1_2 * n2.y)));
                        m1p[e] = m1b;
                        const float2 m1 = bf162_to_f2(m1b);
                        ss1 = fmaf(m1.x, m1.x, fmaf(m1.y, m1.y, ss1));
                    }
                    if (has2) {
                        const __nv_bfloat162 m2b = f2_to_bf162(
                            fmaf(f2_0, n0.x, fmaf(f2_1, n1.x, f2_2 * n2.x)),
                            fmaf(f2_0, n0.y, fmaf(f2_1, n1.y, f2_2 * n2.y)));
                        m2p[e] = m2b;
                        const float2 m2 = bf162_to_f2(m2b);
                        ss2 = fmaf(m2.x, m2.x, fmaf(m2.y, m2.y, ss2));
                    }
                }
            }
            if constexpr (STREAM_CS) {
                st_ef_u4(s0 + u, os0, pol_ef);
                st_ef_u4(s1 + u, os1, pol_ef);
                st_ef_u4(s2 + u, os2, pol_ef);
            } else {
                s0[u] = os0;
                s1[u] = os1;
                s2[u] = os2;
            }
        }
    }

    if (has1 || has2) {
        float sum1, sum2;
        block_reduce_sum2_256(ss1, ss2, s_red, sum1, sum2);
        const float inv1 = rsqrtf(sum1 * (1.0f / (float)NC_D) + NC_NORM_EPS);
        const float inv2 = rsqrtf(sum2 * (1.0f / (float)NC_D) + NC_NORM_EPS);
        uint4* o1 = has1 ? reinterpret_cast<uint4*>(next_out1 + (size_t)tok * NC_D) : nullptr;
        uint4* o2 = has2 ? reinterpret_cast<uint4*>(next_out2 + (size_t)tok * NC_D) : nullptr;
        const float4* nw1 = has1 ? reinterpret_cast<const float4*>(next_norm_w1) : nullptr;
        const float4* nw2 = has2 ? reinterpret_cast<const float4*>(next_norm_w2) : nullptr;
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int u = tid + j * 256;
            if (u < (NC_D >> 3)) {
                if (has1) {
                    const float4 wa0 = __ldg(nw1 + u * 2 + 0);
                    const float4 wa1 = __ldg(nw1 + u * 2 + 1);
                    const __nv_bfloat162* m1p = reinterpret_cast<const __nv_bfloat162*>(&local1[j]);
                    uint4 res1;
                    __nv_bfloat162* r1p = reinterpret_cast<__nv_bfloat162*>(&res1);
                    const float2 g0 = bf162_to_f2(m1p[0]);
                    const float2 g1 = bf162_to_f2(m1p[1]);
                    const float2 g2 = bf162_to_f2(m1p[2]);
                    const float2 g3 = bf162_to_f2(m1p[3]);
                    r1p[0] = f2_to_bf162(g0.x * inv1 * wa0.x, g0.y * inv1 * wa0.y);
                    r1p[1] = f2_to_bf162(g1.x * inv1 * wa0.z, g1.y * inv1 * wa0.w);
                    r1p[2] = f2_to_bf162(g2.x * inv1 * wa1.x, g2.y * inv1 * wa1.y);
                    r1p[3] = f2_to_bf162(g3.x * inv1 * wa1.z, g3.y * inv1 * wa1.w);
                    o1[u] = res1;
                }
                if (has2) {
                    const float4 wb0 = __ldg(nw2 + u * 2 + 0);
                    const float4 wb1 = __ldg(nw2 + u * 2 + 1);
                    const __nv_bfloat162* m2p = reinterpret_cast<const __nv_bfloat162*>(&local2[j]);
                    uint4 res2;
                    __nv_bfloat162* r2p = reinterpret_cast<__nv_bfloat162*>(&res2);
                    const float2 g0 = bf162_to_f2(m2p[0]);
                    const float2 g1 = bf162_to_f2(m2p[1]);
                    const float2 g2 = bf162_to_f2(m2p[2]);
                    const float2 g3 = bf162_to_f2(m2p[3]);
                    r2p[0] = f2_to_bf162(g0.x * inv2 * wb0.x, g0.y * inv2 * wb0.y);
                    r2p[1] = f2_to_bf162(g1.x * inv2 * wb0.z, g1.y * inv2 * wb0.w);
                    r2p[2] = f2_to_bf162(g2.x * inv2 * wb1.x, g2.y * inv2 * wb1.y);
                    r2p[3] = f2_to_bf162(g3.x * inv2 * wb1.z, g3.y * inv2 * wb1.w);
                    o2[u] = res2;
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void nc_wide_write_and_dual_read(
    __nv_bfloat16* __restrict__ streams,
    const __nv_bfloat16* __restrict__ update,
    const __nv_bfloat16* __restrict__ extra_update,
    const float* __restrict__ write_logit,
    const float* __restrict__ ret_logit,
    const float* __restrict__ next_read_logit1,
    const float* __restrict__ next_norm_w1,
    __nv_bfloat16* __restrict__ next_out1,
    const float* __restrict__ next_read_logit2,
    const float* __restrict__ next_norm_w2,
    __nv_bfloat16* __restrict__ next_out2,
    int M
) {
    if (M >= 1024) {
        nc_wide_write_and_dual_read_impl<true>(
            streams, update, extra_update, write_logit, ret_logit,
            next_read_logit1, next_norm_w1, next_out1,
            next_read_logit2, next_norm_w2, next_out2, M);
    } else {
        nc_wide_write_and_dual_read_impl<false>(
            streams, update, extra_update, write_logit, ret_logit,
            next_read_logit1, next_norm_w1, next_out1,
            next_read_logit2, next_norm_w2, next_out2, M);
    }
}

extern "C" __global__ __launch_bounds__(256) void nc_rmsnorm_bf16(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int D, int M, float eps
) {
    const int tok = blockIdx.x;
    if (tok >= M) return;
    const int tid = threadIdx.x;
    const __nv_bfloat16* xrow = x + (size_t)tok * D;
    __nv_bfloat16* orow = out + (size_t)tok * D;
    __shared__ float s_red[8];
    if (D == NC_D) {
        const uint4* xu = reinterpret_cast<const uint4*>(xrow);
        uint4* ou = reinterpret_cast<uint4*>(orow);
        const float4* wf = reinterpret_cast<const float4*>(w);
        uint4 buf[2];
        float ss = 0.0f;
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int u = tid + j * 256;
            if (u < (NC_D >> 3)) {
                buf[j] = xu[u];
                const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&buf[j]);
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float2 v = bf162_to_f2(xp[e]);
                    ss = fmaf(v.x, v.x, fmaf(v.y, v.y, ss));
                }
            }
        }
        const float inv = rsqrtf(block_reduce_sum_256(ss, s_red) * (1.0f / (float)NC_D) + eps);
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int u = tid + j * 256;
            if (u < (NC_D >> 3)) {
                const float4 w0 = wf[u * 2 + 0];
                const float4 w1 = wf[u * 2 + 1];
                const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&buf[j]);
                uint4 res;
                __nv_bfloat162* rp = reinterpret_cast<__nv_bfloat162*>(&res);
                const float2 g0 = bf162_to_f2(xp[0]);
                const float2 g1 = bf162_to_f2(xp[1]);
                const float2 g2 = bf162_to_f2(xp[2]);
                const float2 g3 = bf162_to_f2(xp[3]);
                rp[0] = f2_to_bf162(g0.x * inv * w0.x, g0.y * inv * w0.y);
                rp[1] = f2_to_bf162(g1.x * inv * w0.z, g1.y * inv * w0.w);
                rp[2] = f2_to_bf162(g2.x * inv * w1.x, g2.y * inv * w1.y);
                rp[3] = f2_to_bf162(g3.x * inv * w1.z, g3.y * inv * w1.w);
                ou[u] = res;
            }
        }
        return;
    }
    float ss = 0.0f;
    for (int c = tid; c < D; c += 256) {
        float v = bf16_to_f32(xrow[c]);
        ss = fmaf(v, v, ss);
    }
    float inv = rsqrtf(block_reduce_sum_256(ss, s_red) / (float)D + eps);
    for (int c = tid; c < D; c += 256) {
        orow[c] = f32_to_bf16(bf16_to_f32(xrow[c]) * inv * w[c]);
    }
}

extern "C" __global__ __launch_bounds__(256) void nc_residual_add_rmsnorm_bf16(
    __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    const float* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int D, int M, float eps
) {
    const int tok = blockIdx.x;
    if (tok >= M) return;
    const int tid = threadIdx.x;
    __nv_bfloat16* rrow = residual + (size_t)tok * D;
    const __nv_bfloat16* arow = a + (size_t)tok * D;
    const __nv_bfloat16* brow = (b != nullptr) ? (b + (size_t)tok * D) : nullptr;
    __nv_bfloat16* orow = out + (size_t)tok * D;
    __shared__ float s_red[8];
    if (D == NC_D) {
        uint4* ru = reinterpret_cast<uint4*>(rrow);
        const uint4* au = reinterpret_cast<const uint4*>(arow);
        const uint4* bu = (brow != nullptr) ? reinterpret_cast<const uint4*>(brow) : nullptr;
        uint4* ou = reinterpret_cast<uint4*>(orow);
        const float4* wf = reinterpret_cast<const float4*>(w);
        uint4 buf[2];
        float ss = 0.0f;
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int u = tid + j * 256;
            if (u < (NC_D >> 3)) {
                const uint4 rr = ru[u];
                const uint4 aa = au[u];
                const uint4 bb = (bu != nullptr) ? bu[u] : make_uint4(0u, 0u, 0u, 0u);
                const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(&rr);
                const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&aa);
                const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bb);
                __nv_bfloat162* vp = reinterpret_cast<__nv_bfloat162*>(&buf[j]);
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float2 rf = bf162_to_f2(r2[e]);
                    const float2 af = bf162_to_f2(a2[e]);
                    float vx = rf.x + af.x;
                    float vy = rf.y + af.y;
                    if (bu != nullptr) {
                        const float2 bf = bf162_to_f2(b2[e]);
                        vx += bf.x;
                        vy += bf.y;
                    }
                    const __nv_bfloat162 vb = f2_to_bf162(vx, vy);
                    vp[e] = vb;
                    const float2 vf = bf162_to_f2(vb);
                    ss = fmaf(vf.x, vf.x, fmaf(vf.y, vf.y, ss));
                }
                ru[u] = buf[j];
            }
        }
        const float inv = rsqrtf(block_reduce_sum_256(ss, s_red) * (1.0f / (float)NC_D) + eps);
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int u = tid + j * 256;
            if (u < (NC_D >> 3)) {
                const float4 w0 = wf[u * 2 + 0];
                const float4 w1 = wf[u * 2 + 1];
                const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(&buf[j]);
                uint4 res;
                __nv_bfloat162* rp = reinterpret_cast<__nv_bfloat162*>(&res);
                const float2 g0 = bf162_to_f2(vp[0]);
                const float2 g1 = bf162_to_f2(vp[1]);
                const float2 g2 = bf162_to_f2(vp[2]);
                const float2 g3 = bf162_to_f2(vp[3]);
                rp[0] = f2_to_bf162(g0.x * inv * w0.x, g0.y * inv * w0.y);
                rp[1] = f2_to_bf162(g1.x * inv * w0.z, g1.y * inv * w0.w);
                rp[2] = f2_to_bf162(g2.x * inv * w1.x, g2.y * inv * w1.y);
                rp[3] = f2_to_bf162(g3.x * inv * w1.z, g3.y * inv * w1.w);
                ou[u] = res;
            }
        }
        return;
    }
    float ss = 0.0f;
    for (int c = tid; c < D; c += 256) {
        float v = bf16_to_f32(rrow[c]) + bf16_to_f32(arow[c]);
        if (brow != nullptr) v += bf16_to_f32(brow[c]);
        float vb = bf16_to_f32(f32_to_bf16(v));
        rrow[c] = f32_to_bf16(vb);
        ss = fmaf(vb, vb, ss);
    }
    float inv = rsqrtf(block_reduce_sum_256(ss, s_red) / (float)D + eps);
    for (int c = tid; c < D; c += 256) {
        orow[c] = f32_to_bf16(bf16_to_f32(rrow[c]) * inv * w[c]);
    }
}

extern "C" __global__ __launch_bounds__(256) void nc_mtp_fuse_eh(
    const __nv_bfloat16* __restrict__ e,
    const __nv_bfloat16* __restrict__ h,
    const float* __restrict__ norm_e,
    const float* __restrict__ norm_h,
    __nv_bfloat16* __restrict__ out_cat,
    int M
) {
    const int tok = blockIdx.x;
    if (tok >= M) return;
    const int tid = threadIdx.x;
    const uint4* eu = reinterpret_cast<const uint4*>(e + (size_t)tok * NC_D);
    const uint4* hu = reinterpret_cast<const uint4*>(h + (size_t)tok * NC_D);
    uint4* de = reinterpret_cast<uint4*>(out_cat + (size_t)tok * (2 * NC_D));
    uint4* dh = de + (NC_D >> 3);
    const float4* nef = reinterpret_cast<const float4*>(norm_e);
    const float4* nhf = reinterpret_cast<const float4*>(norm_h);
    __shared__ float s_red[16];

    uint4 be[2], bh[2];
    float sse = 0.0f, ssh = 0.0f;
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int u = tid + j * 256;
        if (u < (NC_D >> 3)) {
            be[j] = eu[u];
            bh[j] = hu[u];
            const __nv_bfloat162* ep = reinterpret_cast<const __nv_bfloat162*>(&be[j]);
            const __nv_bfloat162* hp = reinterpret_cast<const __nv_bfloat162*>(&bh[j]);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 ve = bf162_to_f2(ep[k]);
                const float2 vh = bf162_to_f2(hp[k]);
                sse = fmaf(ve.x, ve.x, fmaf(ve.y, ve.y, sse));
                ssh = fmaf(vh.x, vh.x, fmaf(vh.y, vh.y, ssh));
            }
        }
    }
    float sume, sumh;
    block_reduce_sum2_256(sse, ssh, s_red, sume, sumh);
    const float inve = rsqrtf(sume * (1.0f / (float)NC_D) + NC_NORM_EPS);
    const float invh = rsqrtf(sumh * (1.0f / (float)NC_D) + NC_NORM_EPS);
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int u = tid + j * 256;
        if (u < (NC_D >> 3)) {
            const float4 ne0 = nef[u * 2 + 0], ne1 = nef[u * 2 + 1];
            const float4 nh0 = nhf[u * 2 + 0], nh1 = nhf[u * 2 + 1];
            const __nv_bfloat162* ep = reinterpret_cast<const __nv_bfloat162*>(&be[j]);
            const __nv_bfloat162* hp = reinterpret_cast<const __nv_bfloat162*>(&bh[j]);
            uint4 re, rh;
            __nv_bfloat162* rep = reinterpret_cast<__nv_bfloat162*>(&re);
            __nv_bfloat162* rhp = reinterpret_cast<__nv_bfloat162*>(&rh);
            const float2 e0 = bf162_to_f2(ep[0]), e1 = bf162_to_f2(ep[1]);
            const float2 e2 = bf162_to_f2(ep[2]), e3 = bf162_to_f2(ep[3]);
            const float2 h0 = bf162_to_f2(hp[0]), h1 = bf162_to_f2(hp[1]);
            const float2 h2 = bf162_to_f2(hp[2]), h3 = bf162_to_f2(hp[3]);
            rep[0] = f2_to_bf162(e0.x * inve * ne0.x, e0.y * inve * ne0.y);
            rep[1] = f2_to_bf162(e1.x * inve * ne0.z, e1.y * inve * ne0.w);
            rep[2] = f2_to_bf162(e2.x * inve * ne1.x, e2.y * inve * ne1.y);
            rep[3] = f2_to_bf162(e3.x * inve * ne1.z, e3.y * inve * ne1.w);
            rhp[0] = f2_to_bf162(h0.x * invh * nh0.x, h0.y * invh * nh0.y);
            rhp[1] = f2_to_bf162(h1.x * invh * nh0.z, h1.y * invh * nh0.w);
            rhp[2] = f2_to_bf162(h2.x * invh * nh1.x, h2.y * invh * nh1.y);
            rhp[3] = f2_to_bf162(h3.x * invh * nh1.z, h3.y * invh * nh1.w);
            de[u] = re;
            dh[u] = rh;
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void nc_layernorm_bf16(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    __nv_bfloat16* __restrict__ out,
    int D, int M, float eps
) {
    const int tok = blockIdx.x;
    if (tok >= M) return;
    const int tid = threadIdx.x;
    const __nv_bfloat16* xrow = x + (size_t)tok * D;
    __nv_bfloat16* orow = out + (size_t)tok * D;
    __shared__ float s_red[8];

    float sum = 0.0f;
    for (int c = tid; c < D; c += 256) sum += bf16_to_f32(xrow[c]);
    float mean = block_reduce_sum_256(sum, s_red) / (float)D;

    float var_sum = 0.0f;
    for (int c = tid; c < D; c += 256) {
        float d = bf16_to_f32(xrow[c]) - mean;
        var_sum = fmaf(d, d, var_sum);
    }
    float rstd = rsqrtf(block_reduce_sum_256(var_sum, s_red) / (float)D + eps);
    for (int c = tid; c < D; c += 256) {
        float y = (bf16_to_f32(xrow[c]) - mean) * rstd * w[c] + b[c];
        orow[c] = f32_to_bf16(y);
    }
}

extern "C" __global__ __launch_bounds__(256) void nc_clamped_relu2_bf16(
    __nv_bfloat16* __restrict__ x,
    int64_t total_elems
) {
    int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x;
    if (i < total_elems) {
        x[i] = f32_to_bf16(clamped_relu2_f(bf16_to_f32(x[i])));
    }
}

extern "C" __global__ __launch_bounds__(256) void nc_clamped_relu2_bf16_vec8(
    __nv_bfloat16* __restrict__ x,
    int64_t total_elems
) {
    const int64_t n_vec = total_elems >> 3;
    const int64_t vi = (int64_t)blockIdx.x * 256 + threadIdx.x;
    if (vi < n_vec) {
        uint4* xu = reinterpret_cast<uint4*>(x);
        uint4 v = xu[vi];
        __nv_bfloat162* b2 = reinterpret_cast<__nv_bfloat162*>(&v);
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float2 f = bf162_to_f2(b2[e]);
            b2[e] = f2_to_bf162(clamped_relu2_f(f.x), clamped_relu2_f(f.y));
        }
        xu[vi] = v;
        return;
    }
    const int64_t tail_base = n_vec << 3;
    const int64_t tail_i = tail_base + (vi - n_vec);
    if (tail_i < total_elems) {
        x[tail_i] = f32_to_bf16(clamped_relu2_f(bf16_to_f32(x[tail_i])));
    }
}

__device__ __forceinline__ uint32_t nc_cvt_e2m1x2_f32_u32(float lo, float hi) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    uint16_t packed_pair;
    asm(
        "{\n\t"
        ".reg .b8 __fp4x2_b;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 __fp4x2_b, %1, %2;\n\t"
        "mov.b16 %0, {__fp4x2_b, 0};\n\t"
        "}"
        : "=h"(packed_pair)
        : "f"(hi), "f"(lo));
    return (uint32_t)(packed_pair & 0xFFu);
#else
    const uint32_t l = (uint32_t)f32_to_e2m1_nibble(lo);
    const uint32_t h = (uint32_t)f32_to_e2m1_nibble(hi);
    return (l & 0xFu) | ((h & 0xFu) << 4);
#endif
}

extern "C" __global__ __launch_bounds__(256) void nc_quantize_bf16_to_nvfp4_swz(
    const __nv_bfloat16* __restrict__ X,
    uint8_t* __restrict__ Q_u8,
    uint8_t* __restrict__ Q_sc_swz,
    float act_tensor_scale,
    int M_actual, int M_pad, int K
) {
    const int row = blockIdx.x;
    const int kb_base = blockIdx.y * 16;
    const int g_in_cta = threadIdx.x >> 4;
    const int lane16 = threadIdx.x & 15;
    const int kb = kb_base + g_in_cta;
    const int k_blocks = K >> 4;
    if (row >= M_pad || kb >= k_blocks) return;

    const uint32_t half_mask = (threadIdx.x & 16) ? 0xFFFF0000u : 0x0000FFFFu;
    const int base = threadIdx.x & 16;
    const int col = (kb << 4) + lane16;
    const float v = (row < M_actual) ? bf16_to_f32(__ldg(&X[(size_t)row * K + col])) : 0.0f;
    float a = fabsf(v);
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        a = fmaxf(a, __shfl_xor_sync(half_mask, a, off));
    }
    const float sc_f32 = (a == 0.0f) ? 0.0f : (a / (6.0f * act_tensor_scale));
    const uint8_t sc_fp8 = f32_to_fp8_e4m3(sc_f32);
    const float eff = fp8_to_f32(sc_fp8) * act_tensor_scale;
    const float inv = (eff == 0.0f) ? 0.0f : (1.0f / eff);

    const float scaled = v * inv;
    const float scaled_hi = __shfl_down_sync(half_mask, scaled, 1);
    uint32_t b = 0u;
    if ((lane16 & 1) == 0) {
        b = nc_cvt_e2m1x2_f32_u32(scaled, scaled_hi);
    }
    const uint32_t b0 = __shfl_sync(half_mask, b, base + 0);
    const uint32_t b1 = __shfl_sync(half_mask, b, base + 2);
    const uint32_t b2 = __shfl_sync(half_mask, b, base + 4);
    const uint32_t b3 = __shfl_sync(half_mask, b, base + 6);
    const uint32_t b4 = __shfl_sync(half_mask, b, base + 8);
    const uint32_t b5 = __shfl_sync(half_mask, b, base + 10);
    const uint32_t b6 = __shfl_sync(half_mask, b, base + 12);
    const uint32_t b7 = __shfl_sync(half_mask, b, base + 14);
    if (lane16 == 0) {
        const uint2 packed = make_uint2(
            b0 | (b1 << 8) | (b2 << 16) | (b3 << 24),
            b4 | (b5 << 8) | (b6 << 16) | (b7 << 24));
        *reinterpret_cast<uint2*>(Q_u8 + (size_t)row * (K >> 1) + (kb << 3)) = packed;

        const int kb_pad = ((k_blocks + 3) >> 2) << 2;
        const int k_tiles = kb_pad >> 2;
        const int r_tile = row >> 7;
        const int r_inner = row & 127;
        const int r_sub = r_inner >> 5;
        const int r_lane = r_inner & 31;
        const int k_tile = kb >> 2;
        const int k_lane = kb & 3;
        const size_t dst = ((size_t)(r_tile * k_tiles + k_tile) << 9)
                         + (size_t)(r_lane * 16 + r_sub * 4 + k_lane);
        Q_sc_swz[dst] = sc_fp8;
    }
}

extern "C" __global__ __launch_bounds__(64) void nc_quantize_bf16_to_nvfp4_swz_v2(
    const __nv_bfloat16* __restrict__ X,
    uint8_t* __restrict__ Q_u8,
    uint8_t* __restrict__ Q_sc_swz,
    float act_tensor_scale,
    int M_actual, int M_pad, int K
) {
    const int row = blockIdx.x;
    if (row >= M_pad) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int k_blocks = K >> 4;
    const int kb = blockIdx.y * 64 + tid;
    const bool valid = (kb < k_blocks);
    const bool real_row = (row < M_actual);

    uint32_t sc_u32 = 0u;
    if (valid) {
        float2 p0 = make_float2(0.0f, 0.0f), p1 = make_float2(0.0f, 0.0f);
        float2 p2 = make_float2(0.0f, 0.0f), p3 = make_float2(0.0f, 0.0f);
        float2 p4 = make_float2(0.0f, 0.0f), p5 = make_float2(0.0f, 0.0f);
        float2 p6 = make_float2(0.0f, 0.0f), p7 = make_float2(0.0f, 0.0f);
        if (real_row) {
            const uint4* xp = reinterpret_cast<const uint4*>(X + (size_t)row * K + (kb << 4));
            const uint4 x0 = __ldg(xp);
            const uint4 x1 = __ldg(xp + 1);
            const __nv_bfloat162_raw b0 = { (unsigned short)(x0.x & 0xFFFFu), (unsigned short)(x0.x >> 16) };
            const __nv_bfloat162_raw b1 = { (unsigned short)(x0.y & 0xFFFFu), (unsigned short)(x0.y >> 16) };
            const __nv_bfloat162_raw b2 = { (unsigned short)(x0.z & 0xFFFFu), (unsigned short)(x0.z >> 16) };
            const __nv_bfloat162_raw b3 = { (unsigned short)(x0.w & 0xFFFFu), (unsigned short)(x0.w >> 16) };
            const __nv_bfloat162_raw b4 = { (unsigned short)(x1.x & 0xFFFFu), (unsigned short)(x1.x >> 16) };
            const __nv_bfloat162_raw b5 = { (unsigned short)(x1.y & 0xFFFFu), (unsigned short)(x1.y >> 16) };
            const __nv_bfloat162_raw b6 = { (unsigned short)(x1.z & 0xFFFFu), (unsigned short)(x1.z >> 16) };
            const __nv_bfloat162_raw b7 = { (unsigned short)(x1.w & 0xFFFFu), (unsigned short)(x1.w >> 16) };
            p0 = __bfloat1622float2(__nv_bfloat162(b0));
            p1 = __bfloat1622float2(__nv_bfloat162(b1));
            p2 = __bfloat1622float2(__nv_bfloat162(b2));
            p3 = __bfloat1622float2(__nv_bfloat162(b3));
            p4 = __bfloat1622float2(__nv_bfloat162(b4));
            p5 = __bfloat1622float2(__nv_bfloat162(b5));
            p6 = __bfloat1622float2(__nv_bfloat162(b6));
            p7 = __bfloat1622float2(__nv_bfloat162(b7));
        }
        float a0 = fmaxf(fmaxf(fabsf(p0.x), fabsf(p0.y)), fmaxf(fabsf(p1.x), fabsf(p1.y)));
        float a1 = fmaxf(fmaxf(fabsf(p2.x), fabsf(p2.y)), fmaxf(fabsf(p3.x), fabsf(p3.y)));
        float a2 = fmaxf(fmaxf(fabsf(p4.x), fabsf(p4.y)), fmaxf(fabsf(p5.x), fabsf(p5.y)));
        float a3 = fmaxf(fmaxf(fabsf(p6.x), fabsf(p6.y)), fmaxf(fabsf(p7.x), fabsf(p7.y)));
        const float a = fmaxf(fmaxf(a0, a1), fmaxf(a2, a3));
        const float sc_f32 = (a == 0.0f) ? 0.0f : (a / (6.0f * act_tensor_scale));
        const uint8_t sc_fp8 = f32_to_fp8_e4m3(sc_f32);
        const float eff = fp8_to_f32(sc_fp8) * act_tensor_scale;
        const float inv = (eff == 0.0f) ? 0.0f : (1.0f / eff);
        sc_u32 = (uint32_t)sc_fp8;

        const uint32_t q0 = nc_cvt_e2m1x2_f32_u32(p0.x * inv, p0.y * inv);
        const uint32_t q1 = nc_cvt_e2m1x2_f32_u32(p1.x * inv, p1.y * inv);
        const uint32_t q2 = nc_cvt_e2m1x2_f32_u32(p2.x * inv, p2.y * inv);
        const uint32_t q3 = nc_cvt_e2m1x2_f32_u32(p3.x * inv, p3.y * inv);
        const uint32_t q4 = nc_cvt_e2m1x2_f32_u32(p4.x * inv, p4.y * inv);
        const uint32_t q5 = nc_cvt_e2m1x2_f32_u32(p5.x * inv, p5.y * inv);
        const uint32_t q6 = nc_cvt_e2m1x2_f32_u32(p6.x * inv, p6.y * inv);
        const uint32_t q7 = nc_cvt_e2m1x2_f32_u32(p7.x * inv, p7.y * inv);
        *reinterpret_cast<uint2*>(Q_u8 + (size_t)row * (K >> 1) + (kb << 3)) = make_uint2(
            q0 | (q1 << 8) | (q2 << 16) | (q3 << 24),
            q4 | (q5 << 8) | (q6 << 16) | (q7 << 24));
    }

    const int lane_grp4 = lane & ~3;
    const uint32_t s0 = __shfl_sync(0xffffffffu, sc_u32, lane_grp4 + 0);
    const uint32_t s1 = __shfl_sync(0xffffffffu, sc_u32, lane_grp4 + 1);
    const uint32_t s2 = __shfl_sync(0xffffffffu, sc_u32, lane_grp4 + 2);
    const uint32_t s3 = __shfl_sync(0xffffffffu, sc_u32, lane_grp4 + 3);
    if ((lane & 3) == 0 && valid) {
        const int kb_pad = ((k_blocks + 3) >> 2) << 2;
        const int k_tiles = kb_pad >> 2;
        const int r_tile = row >> 7;
        const int r_inner = row & 127;
        const int r_sub = r_inner >> 5;
        const int r_lane = r_inner & 31;
        const int k_tile = kb >> 2;
        const size_t dst = ((size_t)(r_tile * k_tiles + k_tile) << 9)
                         + (size_t)(r_lane * 16 + r_sub * 4);
        if (kb + 3 < k_blocks) {
            *reinterpret_cast<uint32_t*>(Q_sc_swz + dst) = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
        } else {
            Q_sc_swz[dst + 0] = (uint8_t)s0;
            if (kb + 1 < k_blocks) Q_sc_swz[dst + 1] = (uint8_t)s1;
            if (kb + 2 < k_blocks) Q_sc_swz[dst + 2] = (uint8_t)s2;
        }
    }
}

// Simple FP32 -> BF16 conversion for row-parallel f32 partial outputs after all-reduce.
extern "C" __global__ __launch_bounds__(256) void nc_f32_to_bf16(
    const float* __restrict__ in,
    __nv_bfloat16* __restrict__ out,
    int64_t n
) {
    int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x;
    const int64_t stride = (int64_t)gridDim.x * 256;
    for (; i < n; i += stride) out[i] = f32_to_bf16(in[i]);
}

extern "C" __global__ __launch_bounds__(256) void nc_add_bf16_inplace(
    __nv_bfloat16* __restrict__ dst,
    const __nv_bfloat16* __restrict__ src,
    int64_t n
) {
    const int64_t tid = (int64_t)blockIdx.x * 256 + threadIdx.x;
    const int64_t stride = (int64_t)gridDim.x * 256;
    if ((n & 7) == 0 && ((((uintptr_t)dst | (uintptr_t)src) & 15u) == 0u)) {
        const int64_t n8 = n >> 3;
        uint4* d4 = reinterpret_cast<uint4*>(dst);
        const uint4* s4 = reinterpret_cast<const uint4*>(src);
        for (int64_t i = tid; i < n8; i += stride) {
            uint4 a = d4[i];
            const uint4 b = s4[i];
            __nv_bfloat162* a2 = reinterpret_cast<__nv_bfloat162*>(&a);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&b);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                a2[j] = __hadd2(a2[j], b2[j]);
            }
            d4[i] = a;
        }
    } else {
        for (int64_t i = tid; i < n; i += stride) {
            dst[i] = f32_to_bf16(bf16_to_f32(dst[i]) + bf16_to_f32(src[i]));
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void nc_slice_bf16_cols(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int rows, int src_cols, int col_off, int dst_cols
) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const __nv_bfloat16* s = src + (size_t)row * src_cols + col_off;
    __nv_bfloat16* d = dst + (size_t)row * dst_cols;
    if (((dst_cols | src_cols | col_off) & 7) == 0 && ((((uintptr_t)s | (uintptr_t)d) & 15u) == 0u)) {
        const int n8 = dst_cols >> 3;
        const uint4* s4 = reinterpret_cast<const uint4*>(s);
        uint4* d4 = reinterpret_cast<uint4*>(d);
        for (int i = threadIdx.x; i < n8; i += 256) {
            d4[i] = s4[i];
        }
    } else {
        for (int i = threadIdx.x; i < dst_cols; i += 256) {
            d[i] = s[i];
        }
    }
}
