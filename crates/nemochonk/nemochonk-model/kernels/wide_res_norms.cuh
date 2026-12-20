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

    const __nv_bfloat16* s0 = streams + ((size_t)tok * 3 + 0) * NC_D;
    const __nv_bfloat16* s1 = streams + ((size_t)tok * 3 + 1) * NC_D;
    const __nv_bfloat16* s2 = streams + ((size_t)tok * 3 + 2) * NC_D;

    __shared__ float s_red[8];
    __shared__ float s_mix1[NC_D];

    float ss1 = 0.0f;
    float ss2 = 0.0f;
    float local2[12];
    for (int k = 0; k < 12; ++k) {
        const int c = k * 256 + tid;
        float x0 = bf16_to_f32(s0[c]);
        float x1 = bf16_to_f32(s1[c]);
        float x2 = bf16_to_f32(s2[c]);
        float m1 = bf16_to_f32(f32_to_bf16(fmaf(f1_0, x0, fmaf(f1_1, x1, f1_2 * x2))));
        s_mix1[c] = m1;
        ss1 = fmaf(m1, m1, ss1);
        if (has2) {
            float m2 = bf16_to_f32(f32_to_bf16(fmaf(f2_0, x0, fmaf(f2_1, x1, f2_2 * x2))));
            local2[k] = m2;
            ss2 = fmaf(m2, m2, ss2);
        }
    }
    float inv1 = rsqrtf(block_reduce_sum_256(ss1, s_red) * (1.0f / (float)NC_D) + NC_NORM_EPS);
    __nv_bfloat16* o1 = out1 + (size_t)tok * NC_D;
    for (int k = 0; k < 12; ++k) {
        const int c = k * 256 + tid;
        o1[c] = f32_to_bf16(s_mix1[c] * inv1 * norm_w1[c]);
    }
    if (has2) {
        float inv2 = rsqrtf(block_reduce_sum_256(ss2, s_red) * (1.0f / (float)NC_D) + NC_NORM_EPS);
        __nv_bfloat16* o2 = out2 + (size_t)tok * NC_D;
        for (int k = 0; k < 12; ++k) {
            const int c = k * 256 + tid;
            o2[c] = f32_to_bf16(local2[k] * inv2 * norm_w2[c]);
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
    const int tok = blockIdx.x;
    if (tok >= M) return;
    const int tid = threadIdx.x;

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

    __nv_bfloat16* s0 = streams + ((size_t)tok * 3 + 0) * NC_D;
    __nv_bfloat16* s1 = streams + ((size_t)tok * 3 + 1) * NC_D;
    __nv_bfloat16* s2 = streams + ((size_t)tok * 3 + 2) * NC_D;
    const __nv_bfloat16* up = update + (size_t)tok * NC_D;
    const __nv_bfloat16* ex = (extra_update != nullptr) ? (extra_update + (size_t)tok * NC_D) : nullptr;

    __shared__ float s_red[8];
    float local_mix[12];
    float ss = 0.0f;

    for (int k = 0; k < 12; ++k) {
        const int c = k * 256 + tid;
        float u = bf16_to_f32(up[c]);
        if (ex != nullptr) u += bf16_to_f32(ex[c]);
        float nx0 = bf16_to_f32(f32_to_bf16(fmaf(u, w0, bf16_to_f32(s0[c]) * r0)));
        float nx1 = bf16_to_f32(f32_to_bf16(fmaf(u, w1, bf16_to_f32(s1[c]) * r1)));
        float nx2 = bf16_to_f32(f32_to_bf16(fmaf(u, w2, bf16_to_f32(s2[c]) * r2)));
        s0[c] = f32_to_bf16(nx0);
        s1[c] = f32_to_bf16(nx1);
        s2[c] = f32_to_bf16(nx2);
        if (do_read) {
            float m = bf16_to_f32(f32_to_bf16(fmaf(f0, nx0, fmaf(f1, nx1, f2 * nx2))));
            local_mix[k] = m;
            ss = fmaf(m, m, ss);
        }
    }

    if (do_read) {
        float inv = rsqrtf(block_reduce_sum_256(ss, s_red) * (1.0f / (float)NC_D) + NC_NORM_EPS);
        __nv_bfloat16* o = next_out + (size_t)tok * NC_D;
        for (int k = 0; k < 12; ++k) {
            const int c = k * 256 + tid;
            o[c] = f32_to_bf16(local_mix[k] * inv * next_norm_w[c]);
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
    const int tok = blockIdx.x;
    if (tok >= M) return;
    const int tid = threadIdx.x;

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

    __nv_bfloat16* s0 = streams + ((size_t)tok * 3 + 0) * NC_D;
    __nv_bfloat16* s1 = streams + ((size_t)tok * 3 + 1) * NC_D;
    __nv_bfloat16* s2 = streams + ((size_t)tok * 3 + 2) * NC_D;
    const __nv_bfloat16* up = update + (size_t)tok * NC_D;
    const __nv_bfloat16* ex = (extra_update != nullptr) ? (extra_update + (size_t)tok * NC_D) : nullptr;

    __shared__ float s_red[8];
    float local1[12];
    float local2[12];
    float ss1 = 0.0f;
    float ss2 = 0.0f;

    #pragma unroll
    for (int k = 0; k < 12; ++k) {
        const int c = k * 256 + tid;
        float u = bf16_to_f32(up[c]);
        if (ex != nullptr) u += bf16_to_f32(ex[c]);
        const float nx0 = bf16_to_f32(f32_to_bf16(fmaf(u, w0, bf16_to_f32(s0[c]) * r0)));
        const float nx1 = bf16_to_f32(f32_to_bf16(fmaf(u, w1, bf16_to_f32(s1[c]) * r1)));
        const float nx2 = bf16_to_f32(f32_to_bf16(fmaf(u, w2, bf16_to_f32(s2[c]) * r2)));
        s0[c] = f32_to_bf16(nx0);
        s1[c] = f32_to_bf16(nx1);
        s2[c] = f32_to_bf16(nx2);
        if (has1) {
            const float m1 = bf16_to_f32(f32_to_bf16(fmaf(f1_0, nx0, fmaf(f1_1, nx1, f1_2 * nx2))));
            local1[k] = m1;
            ss1 = fmaf(m1, m1, ss1);
        }
        if (has2) {
            const float m2 = bf16_to_f32(f32_to_bf16(fmaf(f2_0, nx0, fmaf(f2_1, nx1, f2_2 * nx2))));
            local2[k] = m2;
            ss2 = fmaf(m2, m2, ss2);
        }
    }

    if (has1) {
        const float inv1 = rsqrtf(block_reduce_sum_256(ss1, s_red) * (1.0f / (float)NC_D) + NC_NORM_EPS);
        __nv_bfloat16* o1 = next_out1 + (size_t)tok * NC_D;
        #pragma unroll
        for (int k = 0; k < 12; ++k) {
            const int c = k * 256 + tid;
            o1[c] = f32_to_bf16(local1[k] * inv1 * next_norm_w1[c]);
        }
    }
    if (has2) {
        const float inv2 = rsqrtf(block_reduce_sum_256(ss2, s_red) * (1.0f / (float)NC_D) + NC_NORM_EPS);
        __nv_bfloat16* o2 = next_out2 + (size_t)tok * NC_D;
        #pragma unroll
        for (int k = 0; k < 12; ++k) {
            const int c = k * 256 + tid;
            o2[c] = f32_to_bf16(local2[k] * inv2 * next_norm_w2[c]);
        }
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
    const __nv_bfloat16* erow = e + (size_t)tok * NC_D;
    const __nv_bfloat16* hrow = h + (size_t)tok * NC_D;
    __nv_bfloat16* dst_e = out_cat + (size_t)tok * (2 * NC_D);
    __nv_bfloat16* dst_h = dst_e + NC_D;
    __shared__ float s_red[8];

    float sse = 0.0f, ssh = 0.0f;
    for (int c = tid; c < NC_D; c += 256) {
        float ve = bf16_to_f32(erow[c]);
        float vh = bf16_to_f32(hrow[c]);
        sse = fmaf(ve, ve, sse);
        ssh = fmaf(vh, vh, ssh);
    }
    float inve = rsqrtf(block_reduce_sum_256(sse, s_red) * (1.0f / (float)NC_D) + NC_NORM_EPS);
    float invh = rsqrtf(block_reduce_sum_256(ssh, s_red) * (1.0f / (float)NC_D) + NC_NORM_EPS);
    for (int c = tid; c < NC_D; c += 256) {
        dst_e[c] = f32_to_bf16(bf16_to_f32(erow[c]) * inve * norm_e[c]);
        dst_h[c] = f32_to_bf16(bf16_to_f32(hrow[c]) * invh * norm_h[c]);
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

    const int col = (kb << 4) + lane16;
    float v = (row < M_actual) ? bf16_to_f32(X[(size_t)row * K + col]) : 0.0f;
    float a = fabsf(v);
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, off));
    }
    float sc_f32 = (a == 0.0f) ? 0.0f : (a / (6.0f * act_tensor_scale));
    uint8_t sc_fp8 = f32_to_fp8_e4m3(sc_f32);
    float eff = fp8_to_f32(sc_fp8) * act_tensor_scale;
    float inv = (eff == 0.0f) ? 0.0f : (1.0f / eff);

    uint8_t nib = f32_to_e2m1_nibble(v * inv);
    uint8_t hi = (uint8_t)__shfl_down_sync(0xffffffffu, (uint32_t)nib, 1);
    if ((lane16 & 1) == 0) {
        Q_u8[(size_t)row * (K >> 1) + (col >> 1)] = (nib & 0xFu) | ((hi & 0xFu) << 4);
    }
    if (lane16 == 0) {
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
