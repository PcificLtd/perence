#pragma once

static constexpr int kDfConvOut = (kDim / 16) * 4;
static constexpr int kDfSelRank = 256;
static constexpr int kDfSelTopK = 16;
static constexpr uint32_t kDfMaskTok = 201818u;

__global__ void mg5090_copy_tap_kernel(
    const __nv_bfloat16* __restrict__ h,
    __nv_bfloat16* __restrict__ taps,
    int tap_idx,
    int n_tok) {
    const int d_vec = kDim >> 3;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n_tok * d_vec;
    if (idx >= total) return;
    int t = idx / d_vec;
    int d = idx % d_vec;
    const uint4 v = reinterpret_cast<const uint4*>(h)[idx];
    reinterpret_cast<uint4*>(taps + ((size_t)t * 5 + (size_t)tap_idx) * kDim)[d] = v;
}

template <int TILE_M>
__global__ __launch_bounds__(128, 6) void mg5090_df_conv_proj_tile_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ proj_w,
    float* __restrict__ delta_out,
    int n_tok) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    const int m0 = blockIdx.y * TILE_M;
    if (row >= kDfConvOut || m0 >= n_tok) return;
    const int mc = min(TILE_M, n_tok - m0);
    const __nv_bfloat162* wr = reinterpret_cast<const __nv_bfloat162*>(proj_w + (size_t)row * kDim);
    float acc[TILE_M];
    #pragma unroll
    for (int m = 0; m < TILE_M; ++m) acc[m] = 0.0f;
    for (int i = lane; i < kDim / 2; i += 32) {
        float2 wv = __bfloat1622float2(wr[i]);
        #pragma unroll
        for (int m = 0; m < TILE_M; ++m) {
            if (m >= mc) break;
            float2 xv = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(x + (size_t)(m0 + m) * kDim)[i]);
            acc[m] = fmaf(xv.x, wv.x, fmaf(xv.y, wv.y, acc[m]));
        }
    }
    #pragma unroll
    for (int m = 0; m < TILE_M; ++m) {
        if (m >= mc) break;
        float s = warp_sum_f32(acc[m]);
        if (lane == 0) delta_out[(size_t)(m0 + m) * kDfConvOut + row] = s;
    }
}

__global__ void mg5090_df_apply_dyn_conv2_bf16_quant_fp4_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ base_k,
    const __nv_bfloat16* __restrict__ delta,
    uint8_t* __restrict__ x_fp4,
    uint8_t* __restrict__ x_swz,
    uint8_t* __restrict__ x_pt,
    uint8_t* __restrict__ x_s_flat,
    float input_scale,
    int n_tok,
    int sub_idx,
    int blk_len = 0) {
    pdl_wait_prior();
    const int n_groups = kDim >> 4;
    const int kp_div4 = align_up_i(n_groups, 4) >> 2;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = n_tok * n_groups;
    if (idx < total) {
        const int t = idx / n_groups;
        const int local_t = (blk_len > 0) ? (t % blk_len) : t;
        const int g = idx % n_groups;
        const int c0 = g << 4;
        const float d0 = __bfloat162float(delta[(size_t)t * kDfConvOut + (sub_idx * 2 + 0) * n_groups + g]);
        const float d1 = __bfloat162float(delta[(size_t)t * kDfConvOut + (sub_idx * 2 + 1) * n_groups + g]);
        const uint4 x_p0 = *reinterpret_cast<const uint4*>(x + (size_t)t * kDim + c0);
        const uint4 x_p1 = *reinterpret_cast<const uint4*>(x + (size_t)t * kDim + c0 + 8);
        const uint4 b0_p0 = *reinterpret_cast<const uint4*>(base_k + (sub_idx * 2 + 0) * kDim + c0);
        const uint4 b0_p1 = *reinterpret_cast<const uint4*>(base_k + (sub_idx * 2 + 0) * kDim + c0 + 8);
        const uint4 b1_p0 = *reinterpret_cast<const uint4*>(base_k + (sub_idx * 2 + 1) * kDim + c0);
        const uint4 b1_p1 = *reinterpret_cast<const uint4*>(base_k + (sub_idx * 2 + 1) * kDim + c0 + 8);
        uint4 pr_p0 = make_uint4(0u, 0u, 0u, 0u), pr_p1 = make_uint4(0u, 0u, 0u, 0u);
        if (local_t > 0) {
            pr_p0 = *reinterpret_cast<const uint4*>(x + (size_t)(t - 1) * kDim + c0);
            pr_p1 = *reinterpret_cast<const uint4*>(x + (size_t)(t - 1) * kDim + c0 + 8);
        }
        const __nv_bfloat162* xs0 = reinterpret_cast<const __nv_bfloat162*>(&x_p0);
        const __nv_bfloat162* xs1 = reinterpret_cast<const __nv_bfloat162*>(&x_p1);
        const __nv_bfloat162* bk00 = reinterpret_cast<const __nv_bfloat162*>(&b0_p0);
        const __nv_bfloat162* bk01 = reinterpret_cast<const __nv_bfloat162*>(&b0_p1);
        const __nv_bfloat162* bk10 = reinterpret_cast<const __nv_bfloat162*>(&b1_p0);
        const __nv_bfloat162* bk11 = reinterpret_cast<const __nv_bfloat162*>(&b1_p1);
        const __nv_bfloat162* prs0 = reinterpret_cast<const __nv_bfloat162*>(&pr_p0);
        const __nv_bfloat162* prs1 = reinterpret_cast<const __nv_bfloat162*>(&pr_p1);
        float vals[16];
        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 xc = __bfloat1622float2(xs0[i]), xp = __bfloat1622float2(prs0[i]);
            float2 w0 = __bfloat1622float2(bk00[i]), w1 = __bfloat1622float2(bk10[i]);
            float v0 = (w0.x + d0) * xc.x + (w1.x + d1) * xp.x;
            float v1 = (w0.y + d0) * xc.y + (w1.y + d1) * xp.y;
            vals[i * 2] = v0; vals[i * 2 + 1] = v1;
            amax = fmaxf(amax, fmaxf(fabsf(v0), fabsf(v1)));
            float2 xc2 = __bfloat1622float2(xs1[i]), xp2 = __bfloat1622float2(prs1[i]);
            float2 w02 = __bfloat1622float2(bk01[i]), w12 = __bfloat1622float2(bk11[i]);
            float v2 = (w02.x + d0) * xc2.x + (w12.x + d1) * xp2.x;
            float v3 = (w02.y + d0) * xc2.y + (w12.y + d1) * xp2.y;
            vals[8 + i * 2] = v2; vals[8 + i * 2 + 1] = v3;
            amax = fmaxf(amax, fmaxf(fabsf(v2), fabsf(v3)));
        }
        float sf = (amax > 0.0f) ? fminf(fmaxf(amax / (6.0f * input_scale), 1.0f / 512.0f), 448.0f) : 0.0f;
        uint8_t sb = __nv_fp8_e4m3(sf).__x;
        float s_rt = fp8_e4m3_to_f32_dev(sb) * input_scale;
        float inv_q = (s_rt > 1e-12f) ? (1.0f / s_rt) : 0.0f;
        uint8_t bytes[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) bytes[i] = pack_e2m1x2_rn(vals[i * 2] * inv_q, vals[i * 2 + 1] * inv_q);
        uint2 out_u2;
        memcpy(&out_u2, bytes, 8);
        if (x_pt && x_s_flat) {
            mg5090_store_mxf4_pt_u2(x_pt, x_s_flat, t, kDim, g, out_u2, sb);
        } else {
            *reinterpret_cast<uint2*>(x_fp4 + (size_t)t * (kDim >> 1) + (size_t)g * 8) = out_u2;
            x_swz[swz_128x4_index(t, g, kp_div4)] = sb;
        }
    }
    pdl_launch_dependents();
}

__global__ void mg5090_df_apply_dyn_conv2_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ base_k,
    const __nv_bfloat16* __restrict__ delta,
    const __nv_bfloat16* __restrict__ residual,
    __nv_bfloat16* __restrict__ out,
    int n_tok,
    int sub_idx,
    int blk_len = 0) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n_tok * kDim;
    if (idx >= total) return;
    int t = idx / kDim;
    int local_t = (blk_len > 0) ? (t % blk_len) : t;
    int c = idx % kDim;
    int g = c >> 4;
    const int n_groups = kDim >> 4;
    float d0 = delta ? __bfloat162float(delta[(size_t)t * kDfConvOut + (sub_idx * 2 + 0) * n_groups + g]) : 0.0f;
    float d1 = delta ? __bfloat162float(delta[(size_t)t * kDfConvOut + (sub_idx * 2 + 1) * n_groups + g]) : 0.0f;
    float k0 = __bfloat162float(base_k[(sub_idx * 2 + 0) * kDim + c]) + d0;
    float k1 = __bfloat162float(base_k[(sub_idx * 2 + 1) * kDim + c]) + d1;
    float curr = __bfloat162float(x[(size_t)t * kDim + c]);
    float prev = (local_t > 0) ? __bfloat162float(x[(size_t)(t - 1) * kDim + c]) : 0.0f;
    float v = k0 * curr + k1 * prev;
    if (residual) v += __bfloat162float(residual[idx]);
    out[idx] = __float2bfloat16_rn(v);
}

__global__ void mg5090_df_apply_dyn_conv2_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ base_k,
    const float* __restrict__ delta,
    const __nv_bfloat16* __restrict__ residual,
    __nv_bfloat16* __restrict__ out,
    int n_tok,
    int sub_idx) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n_tok * kDim;
    if (idx >= total) return;
    int t = idx / kDim;
    int c = idx % kDim;
    int g = c >> 4;
    const int n_groups = kDim >> 4;
    float d0 = delta ? delta[(size_t)t * kDfConvOut + (sub_idx * 2 + 0) * n_groups + g] : 0.0f;
    float d1 = delta ? delta[(size_t)t * kDfConvOut + (sub_idx * 2 + 1) * n_groups + g] : 0.0f;
    float k0 = __bfloat162float(base_k[(sub_idx * 2 + 0) * kDim + c]) + d0;
    float k1 = __bfloat162float(base_k[(sub_idx * 2 + 1) * kDim + c]) + d1;
    float curr = __bfloat162float(x[(size_t)t * kDim + c]);
    float prev = (t > 0) ? __bfloat162float(x[(size_t)(t - 1) * kDim + c]) : 0.0f;
    float v = k0 * curr + k1 * prev;
    if (residual) v += __bfloat162float(residual[idx]);
    out[idx] = __float2bfloat16_rn(v);
}

__global__ void mg5090_df_qknorm_rope_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_blk,
    __nv_bfloat16* __restrict__ v_blk,
    void* __restrict__ df_swa_pool,
    float* __restrict__ df_swa_scales,
    const int32_t* __restrict__ pos0_ptr,
    int n_tok,
    int pos0,
    int slot,
    int df_layer,
    int swa_bf16,
    int write_to_ring,
    size_t swa_slot_stride_bytes,
    size_t target_swa_bytes,
    size_t df_swa_layer_bytes,
    const int32_t* __restrict__ b_slots = nullptr,
    const int32_t* __restrict__ b_pos = nullptr,
    const int32_t* __restrict__ b_write = nullptr,
    const int32_t* __restrict__ slot_ptr = nullptr) {
    pdl_wait_prior();
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    if (t >= n_tok) { pdl_launch_dependents(); return; }
    const int lane = threadIdx.x;
    const int eff_slot = b_slots ? b_slots[t] : (slot_ptr ? *slot_ptr : slot);
    const int pos = b_pos ? b_pos[t] : ((pos0_ptr ? *pos0_ptr : pos0) + t);
    const __nv_bfloat16* row = qkv + (size_t)t * kDfQkvDim;

    if (h < kQHeads) {
        if (!q_out) return;
        float v = __bfloat162float(row[h * kHeadDim + lane]);
        float ss = warp_sum_f32(v * v);
        __shared__ float sw[4];
        if ((lane & 31) == 0) sw[lane >> 5] = ss;
        __syncthreads();
        if (lane == 0) sw[0] = rsqrtf((sw[0] + sw[1] + sw[2] + sw[3]) / (float)kHeadDim + kRmsEps);
        __syncthreads();
        __shared__ float qs[kHeadDim];
        qs[lane] = v * sw[0] * __bfloat162float(q_norm_w[lane]);
        __syncthreads();
        if (lane < kHeadDim / 2) {
            float s, c;
            __sincosf((float)pos * c_rope_inv_freq[lane], &s, &c);
            float x0 = qs[lane], x1 = qs[lane + kHeadDim / 2];
            qs[lane] = x0 * c - x1 * s;
            qs[lane + kHeadDim / 2] = x1 * c + x0 * s;
        }
        __syncthreads();
        q_out[(size_t)t * kQDim + h * kHeadDim + lane] = __float2bfloat16_rn(qs[lane]);
        return;
    }

    const int is_v = (h >= kQHeads + kDfKvHeads) ? 1 : 0;
    const int kvh = is_v ? (h - kQHeads - kDfKvHeads) : (h - kQHeads);
    float v = __bfloat162float(row[kQDim + (is_v ? kDfKvDim : 0) + kvh * kHeadDim + lane]);
    __shared__ float ks[kHeadDim];
    __shared__ float ksw[4];

    if (!is_v) {
        float ss = warp_sum_f32(v * v);
        if ((lane & 31) == 0) ksw[lane >> 5] = ss;
        __syncthreads();
        if (lane == 0) ksw[0] = rsqrtf((ksw[0] + ksw[1] + ksw[2] + ksw[3]) / (float)kHeadDim + kRmsEps);
        __syncthreads();
        ks[lane] = v * ksw[0] * __bfloat162float(k_norm_w[lane]);
        __syncthreads();
        if (lane < kHeadDim / 2) {
            float s, c;
            __sincosf((float)pos * c_rope_inv_freq[lane], &s, &c);
            float x0 = ks[lane], x1 = ks[lane + kHeadDim / 2];
            ks[lane] = x0 * c - x1 * s;
            ks[lane + kHeadDim / 2] = x1 * c + x0 * s;
        }
        __syncthreads();
        v = ks[lane];
        if (k_blk) k_blk[(size_t)t * kDfKvDim + kvh * kHeadDim + lane] = __float2bfloat16_rn(v);
    } else if (v_blk) {
        v_blk[(size_t)t * kDfKvDim + kvh * kHeadDim + lane] = __float2bfloat16_rn(v);
    }

    if (!write_to_ring || (b_write && !b_write[t])) return;
    size_t tok_slot = (size_t)(pos & (kSwaWin - 1));
    size_t bpe = swa_bf16 ? 2 : 1;
    size_t plane_bytes = (size_t)kSwaWin * kDfKvHeads * kHeadDim * bpe;
    uint8_t* base = reinterpret_cast<uint8_t*>(df_swa_pool)
                  + (size_t)eff_slot * swa_slot_stride_bytes + target_swa_bytes
                  + (size_t)df_layer * df_swa_layer_bytes + (size_t)is_v * plane_bytes;
    size_t elem_off = (tok_slot * kDfKvHeads + kvh) * kHeadDim + lane;
    if (swa_bf16) {
        reinterpret_cast<__nv_bfloat16*>(base)[elem_off] = __float2bfloat16_rn(v);
    } else {
        float am = warp_max_f32(fabsf(v));
        if ((lane & 31) == 0) ksw[lane >> 5] = am;
        __syncthreads();
        size_t sc_off = (((size_t)eff_slot * kDfLayers + df_layer) * 2 + is_v) * kSwaWin * kDfKvHeads + tok_slot * kDfKvHeads + kvh;
        if (lane == 0) {
            float m = fmaxf(fmaxf(ksw[0], ksw[1]), fmaxf(ksw[2], ksw[3]));
            ksw[0] = fmaxf(m / 448.0f, 1e-6f);
            df_swa_scales[sc_off] = ksw[0];
        }
        __syncthreads();
        base[elem_off] = f32_to_fp8_e4m3_dev(v / ksw[0]);
    }
    pdl_launch_dependents();
}

static constexpr int kDfAttnSplits = 16;

__global__ __launch_bounds__(128, 3) void mg5090_df_bidir_attn_tc_splitkv_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_blk,
    const __nv_bfloat16* __restrict__ v_blk,
    const void* __restrict__ df_swa_pool,
    const float* __restrict__ df_swa_scales,
    float* __restrict__ partial_o,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    const int32_t* __restrict__ ctx_end_ptr,
    int n_tok,
    int ctx_end_fixed,
    int slot,
    int df_layer,
    int swa_bf16,
    size_t swa_slot_stride_bytes,
    size_t target_swa_bytes,
    size_t df_swa_layer_bytes,
    int n_splits,
    const int32_t* __restrict__ b_slots = nullptr,
    const int32_t* __restrict__ b_ctx_end = nullptr,
    int row_stride = 0,
    const int32_t* __restrict__ slot_ptr = nullptr) {
    pdl_wait_prior();
    constexpr int TILE_KV = 32;
    constexpr int STR = 136;
    const int bi = blockIdx.x;
    const int cur_slot = b_slots ? b_slots[bi] : (slot_ptr ? *slot_ptr : slot);
    const int row_base = b_slots ? (bi * row_stride) : 0;
    const int kvh = blockIdx.y;
    const int sp = blockIdx.z;
    if (kvh >= kDfKvHeads || sp >= n_splits) { pdl_launch_dependents(); return; }
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;
    const int tid = lane & 3;
    const int q_start = kvh * 4;
    const int tok_base = wid * 4;
    const int rt0 = tok_base + (gid >> 2);
    const int rqh0 = q_start + (gid & 3);
    const int rt1 = tok_base + ((gid + 8) >> 2);
    const int rqh1 = q_start + (gid & 3);
    const bool valid_r0 = (rt0 < n_tok);
    const bool valid_r1 = (rt1 < n_tok);
    const bool warp_active = (tok_base < n_tok);

    const int ctx_end = b_ctx_end ? b_ctx_end[bi] : (ctx_end_ptr ? *ctx_end_ptr : ctx_end_fixed);
    const int win_start = max(0, ctx_end - (kSwaWin - n_tok));
    const int seq_len = max(0, ctx_end - win_start);
    const int chunk = (seq_len + n_splits - 1) / n_splits;
    const int s_begin = win_start + sp * chunk;
    const int s_end = min(ctx_end, s_begin + chunk);
    const bool do_blk = (sp == n_splits - 1);

    if (s_begin >= s_end && !do_blk) {
        if (valid_r0) {
            size_t stat0 = ((size_t)(row_base + rt0) * kQHeads + rqh0) * n_splits + sp;
            if (tid == 0) { partial_m[stat0] = -1e30f; partial_l[stat0] = 0.0f; }
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                *reinterpret_cast<float2*>(partial_o + stat0 * kHeadDim + dt * 8 + tid * 2) = make_float2(0.0f, 0.0f);
            }
        }
        if (valid_r1) {
            size_t stat1 = ((size_t)(row_base + rt1) * kQHeads + rqh1) * n_splits + sp;
            if (tid == 0) { partial_m[stat1] = -1e30f; partial_l[stat1] = 0.0f; }
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                *reinterpret_cast<float2*>(partial_o + stat1 * kHeadDim + dt * 8 + tid * 2) = make_float2(0.0f, 0.0f);
            }
        }
        pdl_launch_dependents();
        return;
    }

    uint32_t q_frag[8][4];
    if (warp_active) {
        const __nv_bfloat16* qb0 = valid_r0 ? (q + (size_t)(row_base + rt0) * kQDim + rqh0 * kHeadDim) : nullptr;
        const __nv_bfloat16* qb1 = valid_r1 ? (q + (size_t)(row_base + rt1) * kQDim + rqh1 * kHeadDim) : nullptr;
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            int c0 = ks * 16 + tid * 2;
            int c1 = c0 + 8;
            float2 a00 = valid_r0 ? __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(qb0 + c0)) : make_float2(0.0f, 0.0f);
            float2 a01 = valid_r0 ? __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(qb0 + c1)) : make_float2(0.0f, 0.0f);
            float2 a10 = valid_r1 ? __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(qb1 + c0)) : make_float2(0.0f, 0.0f);
            float2 a11 = valid_r1 ? __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(qb1 + c1)) : make_float2(0.0f, 0.0f);
            q_frag[ks][0] = pack_h2_f32(a00.x, a00.y);
            q_frag[ks][1] = pack_h2_f32(a10.x, a10.y);
            q_frag[ks][2] = pack_h2_f32(a01.x, a01.y);
            q_frag[ks][3] = pack_h2_f32(a11.x, a11.y);
        }
    }

    float o_acc[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) { o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f; o_acc[dt][2] = 0.0f; o_acc[dt][3] = 0.0f; }
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.0f, l1 = 0.0f;

    __shared__ __align__(16) __half s_k[TILE_KV][STR];
    __shared__ __align__(16) __half s_v[TILE_KV][STR];

    const size_t bpe = swa_bf16 ? 2 : 1;
    const size_t plane_bytes = (size_t)kSwaWin * kDfKvHeads * kHeadDim * bpe;
    const uint8_t* k_base = reinterpret_cast<const uint8_t*>(df_swa_pool)
                          + (size_t)cur_slot * swa_slot_stride_bytes + target_swa_bytes
                          + (size_t)df_layer * df_swa_layer_bytes;
    const uint8_t* v_base = k_base + plane_bytes;
    const size_t k_sc_base = ((size_t)cur_slot * kDfLayers + df_layer) * 2 * kSwaWin * kDfKvHeads;
    const size_t v_sc_base = k_sc_base + kSwaWin * kDfKvHeads;

    auto run_tile = [&](int cnt) {
        __syncthreads();
        if (warp_active && cnt > 0) {
            float sc[4][4];
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) { sc[nt][0] = 0.0f; sc[nt][1] = 0.0f; sc[nt][2] = 0.0f; sc[nt][3] = 0.0f; }
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                int n_col = min(nt * 8 + gid, cnt - 1);
                #pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    int k_c0 = ks * 16 + tid * 2;
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_k[n_col][k_c0]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_k[n_col][k_c0 + 8]);
                    mma_m16n8k16_f32_f16(
                        sc[nt][0], sc[nt][1], sc[nt][2], sc[nt][3],
                        q_frag[ks][0], q_frag[ks][1], q_frag[ks][2], q_frag[ks][3],
                        b0, b1,
                        sc[nt][0], sc[nt][1], sc[nt][2], sc[nt][3]);
                }
            }
            float rm0 = -1e30f, rm1 = -1e30f;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                int col0 = nt * 8 + tid * 2;
                int col1 = col0 + 1;
                bool ok0 = (col0 < cnt);
                bool ok1 = (col1 < cnt);
                sc[nt][0] = ok0 ? (sc[nt][0] * kAttnScaleLog2e) : -1e30f;
                sc[nt][1] = ok1 ? (sc[nt][1] * kAttnScaleLog2e) : -1e30f;
                sc[nt][2] = ok0 ? (sc[nt][2] * kAttnScaleLog2e) : -1e30f;
                sc[nt][3] = ok1 ? (sc[nt][3] * kAttnScaleLog2e) : -1e30f;
                rm0 = fmaxf(rm0, fmaxf(sc[nt][0], sc[nt][1]));
                rm1 = fmaxf(rm1, fmaxf(sc[nt][2], sc[nt][3]));
            }
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));
            float mn0 = fmaxf(m0, rm0), mn1 = fmaxf(m1, rm1);
            float a0 = (m0 > -1e29f) ? exp2f(m0 - mn0) : 0.0f;
            float a1 = (m1 > -1e29f) ? exp2f(m1 - mn1) : 0.0f;
            float rl0 = 0.0f, rl1 = 0.0f;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                sc[nt][0] = (sc[nt][0] > -1e29f) ? exp2f(sc[nt][0] - mn0) : 0.0f;
                sc[nt][1] = (sc[nt][1] > -1e29f) ? exp2f(sc[nt][1] - mn0) : 0.0f;
                sc[nt][2] = (sc[nt][2] > -1e29f) ? exp2f(sc[nt][2] - mn1) : 0.0f;
                sc[nt][3] = (sc[nt][3] > -1e29f) ? exp2f(sc[nt][3] - mn1) : 0.0f;
                rl0 += sc[nt][0] + sc[nt][1];
                rl1 += sc[nt][2] + sc[nt][3];
            }
            rl0 += __shfl_xor_sync(0xffffffffu, rl0, 1); rl0 += __shfl_xor_sync(0xffffffffu, rl0, 2);
            rl1 += __shfl_xor_sync(0xffffffffu, rl1, 1); rl1 += __shfl_xor_sync(0xffffffffu, rl1, 2);
            l0 = l0 * a0 + rl0; l1 = l1 * a1 + rl1;
            m0 = mn0; m1 = mn1;
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                o_acc[dt][0] *= a0; o_acc[dt][1] *= a0;
                o_acc[dt][2] *= a1; o_acc[dt][3] *= a1;
            }
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                uint32_t pf0 = pack_h2_f32(sc[ks * 2][0], sc[ks * 2][1]);
                uint32_t pf1 = pack_h2_f32(sc[ks * 2][2], sc[ks * 2][3]);
                uint32_t pf2 = pack_h2_f32(sc[ks * 2 + 1][0], sc[ks * 2 + 1][1]);
                uint32_t pf3 = pack_h2_f32(sc[ks * 2 + 1][2], sc[ks * 2 + 1][3]);
                #pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    int d_col = dt * 8 + gid;
                    int r0 = ks * 16 + tid * 2;
                    int r1 = r0 + 8;
                    float va = (r0 < cnt) ? __half2float(s_v[r0][d_col]) : 0.0f;
                    float vb = (r0 + 1 < cnt) ? __half2float(s_v[r0 + 1][d_col]) : 0.0f;
                    float vc = (r1 < cnt) ? __half2float(s_v[r1][d_col]) : 0.0f;
                    float vd = (r1 + 1 < cnt) ? __half2float(s_v[r1 + 1][d_col]) : 0.0f;
                    uint32_t bv0 = pack_h2_f32(va, vb);
                    uint32_t bv1 = pack_h2_f32(vc, vd);
                    mma_m16n8k16_f32_f16(
                        o_acc[dt][0], o_acc[dt][1], o_acc[dt][2], o_acc[dt][3],
                        pf0, pf1, pf2, pf3, bv0, bv1,
                        o_acc[dt][0], o_acc[dt][1], o_acc[dt][2], o_acc[dt][3]);
                }
            }
        }
        __syncthreads();
    };

    for (int pb = s_begin; pb < s_end; pb += TILE_KV) {
        const int cnt = min(TILE_KV, s_end - pb);
        for (int idx = threadIdx.x; idx < cnt * 32; idx += 128) {
            int j = idx >> 5;
            int ln = idx & 31;
            int p = pb + j;
            int dd = ln * 4;
            size_t ti = (size_t)(p & (kSwaWin - 1));
            size_t off = (ti * kDfKvHeads + kvh) * kHeadDim + dd;
            if (swa_bf16) {
                const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(k_base) + (off >> 1);
                const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(v_base) + (off >> 1);
                float2 ka = __bfloat1622float2(kp[0]), kb = __bfloat1622float2(kp[1]);
                float2 va = __bfloat1622float2(vp[0]), vb = __bfloat1622float2(vp[1]);
                s_k[j][dd + 0] = __float2half_rn(ka.x); s_k[j][dd + 1] = __float2half_rn(ka.y);
                s_k[j][dd + 2] = __float2half_rn(kb.x); s_k[j][dd + 3] = __float2half_rn(kb.y);
                s_v[j][dd + 0] = __float2half_rn(va.x); s_v[j][dd + 1] = __float2half_rn(va.y);
                s_v[j][dd + 2] = __float2half_rn(vb.x); s_v[j][dd + 3] = __float2half_rn(vb.y);
            } else {
                uint32_t kpk = *reinterpret_cast<const uint32_t*>(k_base + off);
                uint32_t vpk = *reinterpret_cast<const uint32_t*>(v_base + off);
                float ksc = df_swa_scales[k_sc_base + ti * kDfKvHeads + kvh];
                float vsc = df_swa_scales[v_sc_base + ti * kDfKvHeads + kvh];
                float2 k01 = unpack_fp8x2_f2(static_cast<uint16_t>(kpk));
                float2 k23 = unpack_fp8x2_f2(static_cast<uint16_t>(kpk >> 16));
                float2 v01 = unpack_fp8x2_f2(static_cast<uint16_t>(vpk));
                float2 v23 = unpack_fp8x2_f2(static_cast<uint16_t>(vpk >> 16));
                s_k[j][dd + 0] = __float2half_rn(k01.x * ksc); s_k[j][dd + 1] = __float2half_rn(k01.y * ksc);
                s_k[j][dd + 2] = __float2half_rn(k23.x * ksc); s_k[j][dd + 3] = __float2half_rn(k23.y * ksc);
                s_v[j][dd + 0] = __float2half_rn(v01.x * vsc); s_v[j][dd + 1] = __float2half_rn(v01.y * vsc);
                s_v[j][dd + 2] = __float2half_rn(v23.x * vsc); s_v[j][dd + 3] = __float2half_rn(v23.y * vsc);
            }
        }
        run_tile(cnt);
    }

    if (do_blk) {
        const int cnt = min(TILE_KV, n_tok);
        for (int idx = threadIdx.x; idx < cnt * 32; idx += 128) {
            int j = idx >> 5;
            int ln = idx & 31;
            int dd = ln * 4;
            const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(k_blk + (size_t)(row_base + j) * kDfKvDim + kvh * kHeadDim + dd);
            const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(v_blk + (size_t)(row_base + j) * kDfKvDim + kvh * kHeadDim + dd);
            float2 ka = __bfloat1622float2(kp[0]), kb = __bfloat1622float2(kp[1]);
            float2 va = __bfloat1622float2(vp[0]), vb = __bfloat1622float2(vp[1]);
            s_k[j][dd + 0] = __float2half_rn(ka.x); s_k[j][dd + 1] = __float2half_rn(ka.y);
            s_k[j][dd + 2] = __float2half_rn(kb.x); s_k[j][dd + 3] = __float2half_rn(kb.y);
            s_v[j][dd + 0] = __float2half_rn(va.x); s_v[j][dd + 1] = __float2half_rn(va.y);
            s_v[j][dd + 2] = __float2half_rn(vb.x); s_v[j][dd + 3] = __float2half_rn(vb.y);
        }
        run_tile(cnt);
    }

    if (valid_r0) {
        size_t stat0 = ((size_t)(row_base + rt0) * kQHeads + rqh0) * n_splits + sp;
        if (tid == 0) { partial_m[stat0] = m0; partial_l[stat0] = l0; }
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            *reinterpret_cast<float2*>(partial_o + stat0 * kHeadDim + dt * 8 + tid * 2) = make_float2(o_acc[dt][0], o_acc[dt][1]);
        }
    }
    if (valid_r1) {
        size_t stat1 = ((size_t)(row_base + rt1) * kQHeads + rqh1) * n_splits + sp;
        if (tid == 0) { partial_m[stat1] = m1; partial_l[stat1] = l1; }
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            *reinterpret_cast<float2*>(partial_o + stat1 * kHeadDim + dt * 8 + tid * 2) = make_float2(o_acc[dt][2], o_acc[dt][3]);
        }
    }
    pdl_launch_dependents();
}

__global__ void mg5090_df_attn_merge_kernel(
    const float* __restrict__ partial_o,
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    __nv_bfloat16* __restrict__ out,
    uint8_t* __restrict__ act_fp4,
    uint8_t* __restrict__ act_swz,
    uint8_t* __restrict__ act_pt,
    uint8_t* __restrict__ act_s_flat,
    float act_s2,
    int n_tok,
    int n_splits) {
    pdl_wait_prior();
    const int t = blockIdx.x;
    const int gh = blockIdx.y;
    const int lane = threadIdx.x;
    if (t >= n_tok || gh >= kQHeads) return;
    const int d0 = lane * 4;
    const size_t base = ((size_t)t * kQHeads + gh) * n_splits;
    float gmax = -1e30f;
    for (int s = 0; s < n_splits; ++s) gmax = fmaxf(gmax, partial_m[base + s]);
    float lsum = 0.0f;
    float4 osum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int s = 0; s < n_splits; ++s) {
        float l = partial_l[base + s];
        if (l > 0.0f) {
            float e = exp2f(partial_m[base + s] - gmax);
            lsum += l * e;
            float4 ov = *reinterpret_cast<const float4*>(partial_o + (base + s) * kHeadDim + d0);
            osum.x = fmaf(ov.x, e, osum.x);
            osum.y = fmaf(ov.y, e, osum.y);
            osum.z = fmaf(ov.z, e, osum.z);
            osum.w = fmaf(ov.w, e, osum.w);
        }
    }
    float inv_l = (lsum > 0.0f) ? (1.0f / lsum) : 0.0f;
    float r0 = osum.x * inv_l;
    float r1 = osum.y * inv_l;
    float r2 = osum.z * inv_l;
    float r3 = osum.w * inv_l;
    if (act_fp4) {
        float am = fmaxf(fmaxf(fabsf(r0), fabsf(r1)), fmaxf(fabsf(r2), fabsf(r3)));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
        float sf = (am > 0.0f) ? fminf(fmaxf(am / (6.0f * act_s2), 1.0f / 512.0f), 448.0f) : 0.0f;
        uint8_t sb = __nv_fp8_e4m3(sf).__x;
        float s_rt = fp8_e4m3_to_f32_dev(sb) * act_s2;
        float inv_q = (s_rt > 1e-12f) ? (1.0f / s_rt) : 0.0f;
        uint8_t b0 = pack_e2m1x2_rn(r0 * inv_q, r1 * inv_q);
        uint8_t b1 = pack_e2m1x2_rn(r2 * inv_q, r3 * inv_q);
        if (act_pt && act_s_flat) {
            mg5090_store_mxf4_pt_u16_warp(act_pt, act_s_flat, t, kQDim, gh, lane, (uint16_t)b0 | ((uint16_t)b1 << 8), sb);
        } else {
            *reinterpret_cast<uint16_t*>(act_fp4 + (size_t)t * (kQDim >> 1) + (size_t)gh * 64 + (size_t)lane * 2) = (uint16_t)b0 | ((uint16_t)b1 << 8);
            if ((lane & 3) == 0) {
                const int kp_div4_q = align_up_i(kQDim >> 4, 4) >> 2;
                act_swz[swz_128x4_index(t, gh * 8 + (lane >> 2), kp_div4_q)] = sb;
            }
        }
    } else {
        __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(out + (size_t)t * kQDim + gh * kHeadDim + d0);
        op[0] = __floats2bfloat162_rn(r0, r1);
        op[1] = __floats2bfloat162_rn(r2, r3);
    }
    pdl_launch_dependents();
}

__global__ void mg5090_add_bf16_inplace_kernel(__nv_bfloat16* __restrict__ a, const __nv_bfloat16* __restrict__ b, int n) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    if (i + 1 < n) {
        float2 fa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(a + i));
        float2 fb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(b + i));
        *reinterpret_cast<__nv_bfloat162*>(a + i) = __floats2bfloat162_rn(fa.x + fb.x, fa.y + fb.y);
    } else if (i < n) {
        a[i] = __float2bfloat16_rn(__bfloat162float(a[i]) + __bfloat162float(b[i]));
    }
}

__global__ void mg5090_extract_topk_bf16_stage1_kernel(
    const __nv_bfloat16* __restrict__ logits,
    float* __restrict__ part_val,
    uint32_t* __restrict__ part_idx,
    int n_pos,
    int n_splits,
    int eff_k,
    int apply_softcap) {
    pdl_wait_prior();
    const int b = blockIdx.x;
    const int sp = blockIdx.y;
    if (b >= n_pos || sp >= n_splits) { pdl_launch_dependents(); return; }
    const int K = min(max(eff_k, 1), kMaxTopK);
    const int chunk = (kVocab + n_splits - 1) / n_splits;
    const int v_start = sp * chunk;
    const int v_end = min(kVocab, v_start + chunk);
    const __nv_bfloat16* row = logits + (size_t)b * kVocab;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;

    float lmax = -1e30f;
    uint32_t li = 0u;
    for (int v = v_start + tid; v < v_end; v += blockDim.x) {
        float lv = __bfloat162float(row[v]);
        if (lv > lmax) { lmax = lv; li = (uint32_t)v; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, lmax, off);
        uint32_t oi = __shfl_xor_sync(0xffffffffu, li, off);
        if (ov > lmax || (ov == lmax && oi < li)) { lmax = ov; li = oi; }
    }
    __shared__ float wmax[8];
    __shared__ uint32_t widx[8];
    if (lane == 0) { wmax[wid] = lmax; widx[wid] = li; }
    __syncthreads();
    __shared__ float s_max;
    __shared__ uint32_t s_idx0;
    if (tid == 0) {
        float m = wmax[0]; uint32_t mi = widx[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (wmax[w] > m || (wmax[w] == m && widx[w] < mi)) { m = wmax[w]; mi = widx[w]; }
        }
        s_max = m;
        s_idx0 = mi;
    }
    __syncthreads();

    if (K == 1) {
        if (tid == 0) {
            float bv = s_max;
            part_val[(size_t)b * n_splits + sp] = apply_softcap ? (kSoftcap * tanhf((bv * kOutMult) / kSoftcap)) : bv;
            part_idx[(size_t)b * n_splits + sp] = s_idx0;
        }
        pdl_launch_dependents();
        return;
    }

    __shared__ uint32_t hist[512];
    __shared__ uint32_t s_count;
    __shared__ uint32_t s_bthr;
    __shared__ float s_vals[256];
    __shared__ uint32_t s_idxs[256];
    hist[tid] = 0u;
    hist[tid + 256] = 0u;
    if (tid == 0) s_count = 0u;
    s_vals[tid] = -1e30f;
    s_idxs[tid] = 0u;
    __syncthreads();

    const float gmax = s_max;
    const float span = 64.0f;
    const float inv_rng = 511.0f / span;
    if (tid == 0) {
        s_vals[0] = gmax;
        s_idxs[0] = s_idx0;
        s_count = 1u;
    }
    __syncthreads();
    for (int v = v_start + tid; v < v_end; v += blockDim.x) {
        if ((uint32_t)v == s_idx0) continue;
        float lv = __bfloat162float(row[v]);
        float d = gmax - lv;
        if (d < span) {
            int bin = max(0, min(511, (int)((span - d) * inv_rng)));
            atomicAdd(&hist[bin], 1u);
        }
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t acc = 1u; int bt = 0;
        for (int bin = 511; bin >= 0; --bin) {
            acc += hist[bin];
            if (acc >= (uint32_t)K) { bt = bin; break; }
        }
        s_bthr = (uint32_t)bt;
    }
    __syncthreads();
    const float thr_hi = gmax - span * (1.0f - (float)(s_bthr + 1) / 511.0f);
    const float thr_lo = gmax - span * (1.0f - (float)s_bthr / 511.0f);
    for (int v = v_start + tid; v < v_end; v += blockDim.x) {
        if ((uint32_t)v == s_idx0) continue;
        float lv = __bfloat162float(row[v]);
        if (lv >= thr_hi) {
            uint32_t pos = atomicAdd(&s_count, 1u);
            if (pos < 256u) { s_vals[pos] = lv; s_idxs[pos] = (uint32_t)v; }
        }
    }
    __syncthreads();
    if (s_count < (uint32_t)K) {
        for (int v = v_start + tid; v < v_end; v += blockDim.x) {
            if ((uint32_t)v == s_idx0) continue;
            float lv = __bfloat162float(row[v]);
            if (lv < thr_hi && lv >= thr_lo) {
                uint32_t pos = atomicAdd(&s_count, 1u);
                if (pos < 256u) { s_vals[pos] = lv; s_idxs[pos] = (uint32_t)v; }
            }
        }
        __syncthreads();
    }
    if (s_count < (uint32_t)K) {
        for (int v = v_start + tid; v < v_end; v += blockDim.x) {
            if ((uint32_t)v == s_idx0) continue;
            float lv = __bfloat162float(row[v]);
            if (lv < thr_lo) {
                uint32_t pos = atomicAdd(&s_count, 1u);
                if (pos < 256u) { s_vals[pos] = lv; s_idxs[pos] = (uint32_t)v; }
            }
        }
        __syncthreads();
    }
    for (int k = 2; k <= 256; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            int ixj = tid ^ j;
            if (ixj > tid) {
                bool desc = ((tid & k) == 0);
                float a = s_vals[tid], c = s_vals[ixj];
                uint32_t ia = s_idxs[tid], ic = s_idxs[ixj];
                bool swp = desc ? (c > a || (c == a && ic < ia)) : (a > c || (a == c && ia < ic));
                if (swp) {
                    s_vals[tid] = c; s_vals[ixj] = a;
                    s_idxs[tid] = ic; s_idxs[ixj] = ia;
                }
            }
            __syncthreads();
        }
    }
    if (tid < K) {
        float bv = s_vals[tid];
        float* ov = part_val + ((size_t)b * n_splits + sp) * K;
        uint32_t* oi = part_idx + ((size_t)b * n_splits + sp) * K;
        ov[tid] = (apply_softcap && bv > -1e29f) ? (kSoftcap * tanhf((bv * kOutMult) / kSoftcap)) : bv;
        oi[tid] = s_idxs[tid];
    }
    pdl_launch_dependents();
}

__global__ void mg5090_extract_topk_stage2_kernel(
    const float* __restrict__ part_val,
    const uint32_t* __restrict__ part_idx,
    float* __restrict__ cand_val,
    uint32_t* __restrict__ cand_idx,
    int n_pos,
    int n_splits,
    int eff_k) {
    pdl_wait_prior();
    const int b = blockIdx.x;
    if (b >= n_pos) { pdl_launch_dependents(); return; }
    const int K = min(max(eff_k, 1), kMaxTopK);
    const int total = n_splits * K;
    const float* pv = part_val + (size_t)b * total;
    const uint32_t* pi = part_idx + (size_t)b * total;
    const int tid = threadIdx.x;
    __shared__ float s_vals[512];
    __shared__ uint32_t s_idxs[512];
    int i0 = tid, i1 = tid + 256;
    s_vals[i0] = (i0 < total) ? pv[i0] : -1e30f;
    s_idxs[i0] = (i0 < total) ? pi[i0] : 0u;
    s_vals[i1] = (i1 < total) ? pv[i1] : -1e30f;
    s_idxs[i1] = (i1 < total) ? pi[i1] : 0u;
    __syncthreads();
    for (int k = 2; k <= 512; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            #pragma unroll
            for (int pair = 0; pair < 2; ++pair) {
                int idx = tid + pair * 256;
                int ixj = idx ^ j;
                if (ixj > idx) {
                    bool desc = ((idx & k) == 0);
                    float a = s_vals[idx], c = s_vals[ixj];
                    uint32_t ia = s_idxs[idx], ic = s_idxs[ixj];
                    bool swp = desc ? (c > a || (c == a && ic < ia)) : (a > c || (a == c && ia < ic));
                    if (swp) {
                        s_vals[idx] = c; s_vals[ixj] = a;
                        s_idxs[idx] = ic; s_idxs[ixj] = ia;
                    }
                }
            }
            __syncthreads();
        }
    }
    if (tid < K) {
        cand_val[(size_t)b * K + tid] = s_vals[tid];
        cand_idx[(size_t)b * K + tid] = s_idxs[tid];
    }
    pdl_launch_dependents();
}

__global__ void mg5090_extract_topk_kernel(
    const float* __restrict__ logits,
    float* __restrict__ cand_val,
    uint32_t* __restrict__ cand_idx,
    int n_pos,
    int eff_k) {
    const int b = blockIdx.x;
    if (b >= n_pos) return;
    const int K = min(max(eff_k, 1), kMaxTopK);
    const float* row = logits + (size_t)b * kVocab;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    __shared__ float wv[8][kMaxTopK];
    __shared__ uint32_t wi[8][kMaxTopK];
    if (lane == 0) {
        for (int j = 0; j < K; ++j) { wv[wid][j] = -1e30f; wi[wid][j] = 0u; }
    }
    __syncwarp();
    float thr = -1e30f;
    for (int vb = 0; vb < kVocab; vb += blockDim.x) {
        int v = vb + tid;
        float lv = (v < kVocab) ? row[v] : -1e30f;
        unsigned int mask = __ballot_sync(0xffffffffu, lv > thr);
        while (mask) {
            int src = __ffs(mask) - 1;
            mask &= (mask - 1);
            float sv = __shfl_sync(0xffffffffu, lv, src);
            uint32_t si = __shfl_sync(0xffffffffu, (uint32_t)v, src);
            if (lane == 0 && sv > wv[wid][K - 1]) {
                int p = K - 1;
                while (p > 0 && sv > wv[wid][p - 1]) {
                    wv[wid][p] = wv[wid][p - 1];
                    wi[wid][p] = wi[wid][p - 1];
                    --p;
                }
                wv[wid][p] = sv;
                wi[wid][p] = si;
                thr = wv[wid][K - 1];
            }
            thr = __shfl_sync(0xffffffffu, thr, 0);
        }
    }
    __syncthreads();
    if (tid == 0) {
        int ptr[8] = {0};
        float* ov = cand_val + (size_t)b * K;
        uint32_t* oi = cand_idx + (size_t)b * K;
        for (int j = 0; j < K; ++j) {
            int bw = 0; float bv = -1e30f;
            for (int w = 0; w < 8; ++w) {
                if (ptr[w] < K && wv[w][ptr[w]] > bv) { bv = wv[w][ptr[w]]; bw = w; }
            }
            ov[j] = bv;
            oi[j] = wi[bw][ptr[bw]];
            ptr[bw]++;
        }
    }
}

__global__ void mg5090_df_candidate_select_kernel(
    const uint32_t* __restrict__ anchor_ptr,
    uint32_t anchor_fixed,
    const float* __restrict__ cand_val,
    const uint32_t* __restrict__ cand_idx,
    const __nv_bfloat16* __restrict__ h_proj_bf16,
    const __nv_bfloat16* __restrict__ pred_cb,
    const __nv_bfloat16* __restrict__ succ_cb,
    uint32_t* __restrict__ out_draft,
    float* __restrict__ q_probs_out,
    uint32_t* __restrict__ q_idx_out,
    int* __restrict__ q_n_out,
    int draft_k,
    int cand_stride,
    int use_selector,
    int use_leviathan,
    const C1GraphArgs* __restrict__ gargs,
    float temp_fixed,
    float top_p_fixed,
    int top_k_fixed,
    float min_p_fixed,
    uint64_t seed_fixed) {
    pdl_wait_prior();
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int use_c = min(cand_stride, kDfSelTopK);
    const float temp = gargs ? gargs->temp : temp_fixed;
    const float top_p = gargs ? gargs->top_p : top_p_fixed;
    const int top_k = gargs ? gargs->top_k : top_k_fixed;
    const float min_p = gargs ? gargs->min_p : min_p_fixed;
    const uint64_t seed = gargs ? gargs->seed : seed_fixed;

    __shared__ float s_sc[kMaxTopK];
    __shared__ uint32_t s_id[kMaxTopK];
    __shared__ uint32_t s_prev;
    __shared__ float s_ph[kDfSelRank];
    if (tid == 0) s_prev = anchor_ptr ? *anchor_ptr : anchor_fixed;
    __syncthreads();

    for (int t = 0; t < draft_k; ++t) {
        const uint32_t prev = s_prev;
        if (use_selector) {
            const __nv_bfloat16* pr = pred_cb + (size_t)prev * kDfSelRank;
            const __nv_bfloat16* hp = h_proj_bf16 + (size_t)(t + 1) * kDfSelRank;
            if (tid < kDfSelRank) {
                s_ph[tid] = __bfloat162float(pr[tid]) * __bfloat162float(hp[tid]);
            }
            __syncthreads();
            if (wid < use_c) {
                const uint32_t cid = cand_idx[(size_t)t * cand_stride + wid];
                const uint4* sr4 = reinterpret_cast<const uint4*>(succ_cb + (size_t)cid * kDfSelRank);
                const uint4 sv = sr4[lane];
                const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&sv);
                const int r0 = lane * 8;
                float acc = 0.0f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 f = __bfloat1622float2(s2[i]);
                    acc = fmaf(s_ph[r0 + i * 2], f.x, fmaf(s_ph[r0 + i * 2 + 1], f.y, acc));
                }
                float pair = warp_sum_f32(acc);
                if (lane == 0) {
                    s_sc[wid] = cand_val[(size_t)t * cand_stride + wid] + pair;
                    s_id[wid] = cid;
                }
            }
            const int kn = (use_leviathan && temp > 1e-5f) ? ((top_k > 0 && top_k <= cand_stride) ? top_k : cand_stride) : use_c;
            if (tid >= use_c && tid < kn) {
                s_sc[tid] = cand_val[(size_t)t * cand_stride + tid];
                s_id[tid] = cand_idx[(size_t)t * cand_stride + tid];
            }
            __syncthreads();
        } else if (wid == 0) {
            const int kn = (use_leviathan && temp > 1e-5f) ? ((top_k > 0 && top_k <= cand_stride) ? top_k : cand_stride) : 1;
            for (int c = lane; c < kn; c += 32) {
                s_sc[c] = cand_val[(size_t)t * cand_stride + c];
                s_id[c] = cand_idx[(size_t)t * cand_stride + c];
            }
        }
        if (!use_selector) __syncthreads();

        if (use_leviathan && temp > 1e-5f) {
            const int kn = (top_k > 0 && top_k <= cand_stride) ? top_k : cand_stride;
            if (tid >= kn && tid < 64) { s_sc[tid] = -1e30f; s_id[tid] = 0u; }
            __syncthreads();
            for (int k = 2; k <= 64; k <<= 1) {
                for (int j = k >> 1; j > 0; j >>= 1) {
                    if (tid < 64) {
                        int ixj = tid ^ j;
                        if (ixj > tid) {
                            bool desc = ((tid & k) == 0);
                            float a = s_sc[tid], c = s_sc[ixj];
                            uint32_t ia = s_id[tid], ic = s_id[ixj];
                            bool swp = desc ? (c > a || (c == a && ic < ia)) : (a > c || (a == c && ia < ic));
                            if (swp) {
                                s_sc[tid] = c; s_sc[ixj] = a;
                                s_id[tid] = ic; s_id[ixj] = ia;
                            }
                        }
                    }
                    __syncthreads();
                }
            }
        }

        if (tid == 0) {
            if (use_leviathan && temp > 1e-5f) {
                const int kn = (top_k > 0 && top_k <= cand_stride) ? top_k : cand_stride;
                float inv_t = 1.0f / temp;
                float prb[kMaxTopK];
                float sum = 0.0f;
                for (int j = 0; j < kn; ++j) { prb[j] = expf((s_sc[j] - s_sc[0]) * inv_t); sum += prb[j]; }
                float inv_s = 1.0f / fmaxf(sum, 1e-12f);
                float p_floor = (prb[0] * inv_s) * min_p;
                float keep_sum = 0.0f;
                int keep_n = 0;
                for (int j = 0; j < kn; ++j) {
                    float pj = prb[j] * inv_s;
                    if (j > 0 && pj < p_floor) break;
                    prb[j] = pj; keep_sum += pj; keep_n = j + 1;
                    if (keep_sum >= top_p) break;
                }
                float norm_inv = 1.0f / fmaxf(keep_sum, 1e-12f);
                float u = splitmix01(seed, 0x9999ULL + (uint64_t)t);
                float cdf = 0.0f;
                uint32_t chosen = s_id[0];
                bool picked = false;
                for (int j = 0; j < keep_n; ++j) {
                    float pj = prb[j] * norm_inv;
                    q_probs_out[(size_t)t * kMaxTopK + j] = pj;
                    q_idx_out[(size_t)t * kMaxTopK + j] = s_id[j];
                    cdf += pj;
                    if (!picked && u <= cdf) { chosen = s_id[j]; picked = true; }
                }
                q_n_out[t] = keep_n;
                out_draft[t] = chosen;
                s_prev = chosen;
            } else if (!use_selector) {
                uint32_t id0 = s_id[0];
                out_draft[t] = id0;
                q_n_out[t] = 0;
                s_prev = id0;
            } else {
                float best_s = s_sc[0];
                uint32_t best_id = s_id[0];
                for (int c = 1; c < use_c; ++c) {
                    if (s_sc[c] > best_s) { best_s = s_sc[c]; best_id = s_id[c]; }
                }
                out_draft[t] = best_id;
                q_n_out[t] = 0;
                s_prev = best_id;
            }
        }
        __syncthreads();
    }
    pdl_launch_dependents();
}

__global__ void mg5090_df_verify_accept_topk_kernel(
    const float* __restrict__ cand_val,
    const uint32_t* __restrict__ cand_idx,
    const uint32_t* __restrict__ draft_toks,
    const float* __restrict__ q_probs,
    const uint32_t* __restrict__ q_idx,
    const int* __restrict__ q_n,
    int draft_k,
    int cand_stride,
    int use_leviathan,
    const C1GraphArgs* __restrict__ gargs,
    float temp_fixed,
    float top_p_fixed,
    int top_k_fixed,
    float min_p_fixed,
    uint64_t seed_fixed,
    uint32_t* __restrict__ out_toks,
    int* __restrict__ n_emit_out,
    int* __restrict__ n_acc_out) {
    pdl_wait_prior();
    if (threadIdx.x != 0) { pdl_launch_dependents(); return; }
    const float temp = gargs ? gargs->temp : temp_fixed;
    const float top_p = gargs ? gargs->top_p : top_p_fixed;
    const int top_k = gargs ? gargs->top_k : top_k_fixed;
    const float min_p = gargs ? gargs->min_p : min_p_fixed;
    const uint64_t seed = gargs ? gargs->seed : seed_fixed;
    int accepted = 0;
    for (int i = 0; i <= draft_k; ++i) {
        const float* fv = cand_val + (size_t)i * cand_stride;
        const uint32_t* fi = cand_idx + (size_t)i * cand_stride;
        if (temp <= 1e-5f) {
            uint32_t tok = fi[0];
            out_toks[i] = tok;
            if (i == draft_k || tok != draft_toks[i]) { accepted = i; break; }
            accepted = i + 1;
            continue;
        }
        const int use_k = (top_k > 0 && top_k <= cand_stride) ? top_k : cand_stride;
        const float inv_t = 1.0f / temp;
        float probs[kMaxTopK];
        float sum = 0.0f;
        for (int j = 0; j < use_k; ++j) { probs[j] = expf((fv[j] - fv[0]) * inv_t); sum += probs[j]; }
        float inv_s = 1.0f / fmaxf(sum, 1e-12f);
        float p_floor = (probs[0] * inv_s) * min_p;
        float keep_sum = 0.0f;
        int keep_n = 0;
        for (int j = 0; j < use_k; ++j) {
            float pj = probs[j] * inv_s;
            if (j > 0 && pj < p_floor) break;
            probs[j] = pj; keep_sum += pj; keep_n = j + 1;
            if (keep_sum >= top_p) break;
        }
        float p_norm = 1.0f / fmaxf(keep_sum, 1e-12f);
        for (int j = 0; j < keep_n; ++j) probs[j] *= p_norm;
        if (i < draft_k && use_leviathan && q_n && q_n[i] > 0) {
            const uint32_t d = draft_toks[i];
            const int qn = q_n[i];
            float p_d = 0.0f, q_d = 0.0f;
            for (int j = 0; j < keep_n; ++j) if (fi[j] == d) { p_d = probs[j]; break; }
            for (int j = 0; j < qn; ++j) if (q_idx[(size_t)i * kMaxTopK + j] == d) { q_d = q_probs[(size_t)i * kMaxTopK + j]; break; }
            float u_acc = splitmix01(seed, (uint64_t)i * 2ULL + 1ULL);
            if (q_d > 0.0f && u_acc * q_d <= p_d) {
                out_toks[i] = d;
                accepted = i + 1;
            } else {
                float r_sum = 0.0f;
                float res_p[kMaxTopK];
                for (int j = 0; j < keep_n; ++j) {
                    float qv = 0.0f;
                    for (int m = 0; m < qn; ++m) if (q_idx[(size_t)i * kMaxTopK + m] == fi[j]) { qv = q_probs[(size_t)i * kMaxTopK + m]; break; }
                    float rv = fmaxf(0.0f, probs[j] - qv);
                    res_p[j] = rv;
                    r_sum += rv;
                }
                uint32_t bonus = fi[0];
                if (r_sum > 1e-12f) {
                    float u_res = splitmix01(seed, (uint64_t)i * 2ULL + 2ULL) * r_sum;
                    float cdf = 0.0f;
                    for (int j = 0; j < keep_n; ++j) {
                        cdf += res_p[j];
                        if (u_res <= cdf) { bonus = fi[j]; break; }
                    }
                } else {
                    float u_res = splitmix01(seed, (uint64_t)i * 2ULL + 2ULL);
                    float cdf = 0.0f;
                    for (int j = 0; j < keep_n; ++j) {
                        cdf += probs[j];
                        if (u_res <= cdf) { bonus = fi[j]; break; }
                    }
                }
                out_toks[i] = bonus;
                accepted = i;
                break;
            }
        } else {
            float u = splitmix01(seed, (uint64_t)i * 2ULL + 1ULL);
            float cdf = 0.0f;
            uint32_t chosen = fi[0];
            for (int j = 0; j < keep_n; ++j) { cdf += probs[j]; if (u <= cdf) { chosen = fi[j]; break; } }
            out_toks[i] = chosen;
            if (i == draft_k || chosen != draft_toks[i]) { accepted = i; break; }
            accepted = i + 1;
        }
    }
    if (accepted > draft_k) accepted = draft_k;
    *n_acc_out = accepted;
    *n_emit_out = accepted + 1;
    pdl_launch_dependents();
}

__global__ void mg5090_copy_draft_to_ids_batch_kernel(
    const uint32_t* __restrict__ anchors,
    const uint32_t* __restrict__ draft_toks,
    uint32_t* __restrict__ out_ids,
    int draft_k) {
    pdl_wait_prior();
    const int bi = blockIdx.x;
    const int row_stride = draft_k + 1;
    const int t = threadIdx.x;
    if (t == 0) out_ids[(size_t)bi * row_stride] = anchors[bi];
    else if (t <= draft_k) out_ids[(size_t)bi * row_stride + t] = draft_toks[(size_t)bi * draft_k + (t - 1)];
    pdl_launch_dependents();
}

__global__ void mg5090_build_df_acc_mask_kernel(
    const int32_t* __restrict__ n_acc,
    int32_t* __restrict__ write_mask,
    int row_stride) {
    pdl_wait_prior();
    const int bi = blockIdx.x;
    const int t = threadIdx.x;
    if (t < row_stride) {
        write_mask[(size_t)bi * row_stride + t] = (t <= n_acc[bi]) ? 1 : 0;
    }
    pdl_launch_dependents();
}

__global__ void mg5090_df_candidate_select_batch_kernel(
    const uint32_t* __restrict__ anchors,
    const float* __restrict__ cand_val,
    const uint32_t* __restrict__ cand_idx,
    const __nv_bfloat16* __restrict__ h_proj_bf16,
    const __nv_bfloat16* __restrict__ pred_cb,
    const __nv_bfloat16* __restrict__ succ_cb,
    uint32_t* __restrict__ out_draft,
    float* __restrict__ q_probs_out,
    uint32_t* __restrict__ q_idx_out,
    int* __restrict__ q_n_out,
    int draft_k,
    int row_stride,
    int cand_stride,
    int use_selector,
    int use_leviathan,
    const float* __restrict__ temps,
    const float* __restrict__ top_ps,
    const int32_t* __restrict__ top_ks,
    const float* __restrict__ min_ps,
    const uint64_t* __restrict__ seeds) {
    pdl_wait_prior();
    const int bi = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int use_c = min(cand_stride, kDfSelTopK);
    const float temp = temps[bi];
    const float top_p = top_ps[bi];
    const int top_k = top_ks[bi];
    const float min_p = min_ps[bi];
    const uint64_t seed = seeds[bi];

    const float* cv_b = cand_val + (size_t)bi * row_stride * cand_stride;
    const uint32_t* ci_b = cand_idx + (size_t)bi * row_stride * cand_stride;
    const __nv_bfloat16* hp_b = h_proj_bf16 + (size_t)bi * row_stride * kDfSelRank;
    uint32_t* od_b = out_draft + (size_t)bi * draft_k;
    float* qp_b = q_probs_out + (size_t)bi * draft_k * kMaxTopK;
    uint32_t* qi_b = q_idx_out + (size_t)bi * draft_k * kMaxTopK;
    int* qn_b = q_n_out + (size_t)bi * draft_k;

    __shared__ float s_sc[kMaxTopK];
    __shared__ uint32_t s_id[kMaxTopK];
    __shared__ uint32_t s_prev;
    __shared__ float s_ph[kDfSelRank];
    if (tid == 0) s_prev = anchors[bi];
    __syncthreads();

    for (int t = 0; t < draft_k; ++t) {
        const uint32_t prev = s_prev;
        if (use_selector) {
            const __nv_bfloat16* pr = pred_cb + (size_t)prev * kDfSelRank;
            const __nv_bfloat16* hp = hp_b + (size_t)(t + 1) * kDfSelRank;
            if (tid < kDfSelRank) {
                s_ph[tid] = __bfloat162float(pr[tid]) * __bfloat162float(hp[tid]);
            }
            __syncthreads();
            if (wid < use_c) {
                const uint32_t cid = ci_b[(size_t)t * cand_stride + wid];
                const uint4* sr4 = reinterpret_cast<const uint4*>(succ_cb + (size_t)cid * kDfSelRank);
                const uint4 sv = sr4[lane];
                const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&sv);
                const int r0 = lane * 8;
                float acc = 0.0f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 f = __bfloat1622float2(s2[i]);
                    acc = fmaf(s_ph[r0 + i * 2], f.x, fmaf(s_ph[r0 + i * 2 + 1], f.y, acc));
                }
                float pair = warp_sum_f32(acc);
                if (lane == 0) {
                    s_sc[wid] = cv_b[(size_t)t * cand_stride + wid] + pair;
                    s_id[wid] = cid;
                }
            }
            const int kn = (use_leviathan && temp > 1e-5f) ? ((top_k > 0 && top_k <= cand_stride) ? top_k : cand_stride) : use_c;
            if (tid >= use_c && tid < kn) {
                s_sc[tid] = cv_b[(size_t)t * cand_stride + tid];
                s_id[tid] = ci_b[(size_t)t * cand_stride + tid];
            }
            __syncthreads();
        } else if (wid == 0) {
            const int kn = (use_leviathan && temp > 1e-5f) ? ((top_k > 0 && top_k <= cand_stride) ? top_k : cand_stride) : 1;
            for (int c = lane; c < kn; c += 32) {
                s_sc[c] = cv_b[(size_t)t * cand_stride + c];
                s_id[c] = ci_b[(size_t)t * cand_stride + c];
            }
        }
        if (!use_selector) __syncthreads();

        if (use_leviathan && temp > 1e-5f) {
            const int kn = (top_k > 0 && top_k <= cand_stride) ? top_k : cand_stride;
            if (tid >= kn && tid < 64) { s_sc[tid] = -1e30f; s_id[tid] = 0u; }
            __syncthreads();
            for (int k = 2; k <= 64; k <<= 1) {
                for (int j = k >> 1; j > 0; j >>= 1) {
                    if (tid < 64) {
                        int ixj = tid ^ j;
                        if (ixj > tid) {
                            bool desc = ((tid & k) == 0);
                            float a = s_sc[tid], c = s_sc[ixj];
                            uint32_t ia = s_id[tid], ic = s_id[ixj];
                            bool swp = desc ? (c > a || (c == a && ic < ia)) : (a > c || (a == c && ia < ic));
                            if (swp) {
                                s_sc[tid] = c; s_sc[ixj] = a;
                                s_id[tid] = ic; s_id[ixj] = ia;
                            }
                        }
                    }
                    __syncthreads();
                }
            }
        }

        if (tid == 0) {
            if (use_leviathan && temp > 1e-5f) {
                const int kn = (top_k > 0 && top_k <= cand_stride) ? top_k : cand_stride;
                float inv_t = 1.0f / temp;
                float prb[kMaxTopK];
                float sum = 0.0f;
                for (int j = 0; j < kn; ++j) { prb[j] = expf((s_sc[j] - s_sc[0]) * inv_t); sum += prb[j]; }
                float inv_s = 1.0f / fmaxf(sum, 1e-12f);
                float p_floor = (prb[0] * inv_s) * min_p;
                float keep_sum = 0.0f;
                int keep_n = 0;
                for (int j = 0; j < kn; ++j) {
                    float pj = prb[j] * inv_s;
                    if (j > 0 && pj < p_floor) break;
                    prb[j] = pj; keep_sum += pj; keep_n = j + 1;
                    if (keep_sum >= top_p) break;
                }
                float norm_inv = 1.0f / fmaxf(keep_sum, 1e-12f);
                float u = splitmix01(seed, 0x9999ULL + (uint64_t)t);
                float cdf = 0.0f;
                uint32_t chosen = s_id[0];
                bool picked = false;
                for (int j = 0; j < keep_n; ++j) {
                    float pj = prb[j] * norm_inv;
                    qp_b[(size_t)t * kMaxTopK + j] = pj;
                    qi_b[(size_t)t * kMaxTopK + j] = s_id[j];
                    cdf += pj;
                    if (!picked && u <= cdf) { chosen = s_id[j]; picked = true; }
                }
                qn_b[t] = keep_n;
                od_b[t] = chosen;
                s_prev = chosen;
            } else if (!use_selector) {
                uint32_t id0 = s_id[0];
                od_b[t] = id0;
                qn_b[t] = 0;
                s_prev = id0;
            } else {
                float best_s = s_sc[0];
                uint32_t best_id = s_id[0];
                for (int c = 1; c < use_c; ++c) {
                    if (s_sc[c] > best_s) { best_s = s_sc[c]; best_id = s_id[c]; }
                }
                od_b[t] = best_id;
                qn_b[t] = 0;
                s_prev = best_id;
            }
        }
        __syncthreads();
    }
    pdl_launch_dependents();
}

__global__ void mg5090_df_verify_accept_topk_batch_kernel(
    const float* __restrict__ cand_val,
    const uint32_t* __restrict__ cand_idx,
    const uint32_t* __restrict__ draft_toks,
    const float* __restrict__ q_probs,
    const uint32_t* __restrict__ q_idx,
    const int* __restrict__ q_n,
    int draft_k,
    int row_stride,
    int cand_stride,
    int use_leviathan,
    const float* __restrict__ temps,
    const float* __restrict__ top_ps,
    const int32_t* __restrict__ top_ks,
    const float* __restrict__ min_ps,
    const uint64_t* __restrict__ seeds,
    uint32_t* __restrict__ out_toks,
    int* __restrict__ n_emit_out,
    int* __restrict__ n_acc_out,
    const float* __restrict__ rep_pens = nullptr,
    const float* __restrict__ freq_pens = nullptr,
    const float* __restrict__ pres_pens = nullptr,
    const uint32_t* __restrict__ seen_toks = nullptr,
    const int32_t* __restrict__ n_seen_arr = nullptr,
    int seen_stride = 0) {
    pdl_wait_prior();
    if (threadIdx.x != 0) { pdl_launch_dependents(); return; }
    const int bi = blockIdx.x;
    const float temp = temps[bi];
    const float top_p = top_ps[bi];
    const int top_k = top_ks[bi];
    const float min_p = min_ps[bi];
    const uint64_t seed = seeds[bi];
    const float rep_pen = rep_pens ? rep_pens[bi] : 1.0f;
    const float freq_pen = freq_pens ? freq_pens[bi] : 0.0f;
    const float pres_pen = pres_pens ? pres_pens[bi] : 0.0f;
    const int n_seen = (seen_toks && n_seen_arr) ? n_seen_arr[bi] : 0;
    const uint32_t* seen_b = (seen_toks && seen_stride > 0) ? (seen_toks + (size_t)bi * seen_stride) : nullptr;
    const bool slot_has_pen = (fabsf(rep_pen - 1.0f) > 1e-5f || fabsf(freq_pen) > 1e-5f || fabsf(pres_pen) > 1e-5f) && seen_b != nullptr;
    const int eff_lev = (use_leviathan && !slot_has_pen) ? 1 : 0;

    const float* cv_b = cand_val + (size_t)bi * row_stride * cand_stride;
    const uint32_t* ci_b = cand_idx + (size_t)bi * row_stride * cand_stride;
    const uint32_t* dt_b = draft_toks + (size_t)bi * draft_k;
    const float* qp_b = q_probs + (size_t)bi * draft_k * kMaxTopK;
    const uint32_t* qi_b = q_idx + (size_t)bi * draft_k * kMaxTopK;
    const int* qn_b = q_n + (size_t)bi * draft_k;
    uint32_t* ot_b = out_toks + (size_t)bi * row_stride;

    int accepted = 0;
    for (int i = 0; i <= draft_k; ++i) {
        const float* fv_raw = cv_b + (size_t)i * cand_stride;
        const uint32_t* fi_raw = ci_b + (size_t)i * cand_stride;
        float pv[kMaxTopK];
        uint32_t pi[kMaxTopK];
        const float* fv = fv_raw;
        const uint32_t* fi = fi_raw;
        if (slot_has_pen && (n_seen > 0 || i > 0)) {
            const int n_cand = min(cand_stride, kMaxTopK);
            for (int j = 0; j < n_cand; ++j) {
                float v = fv_raw[j];
                uint32_t tid_c = fi_raw[j];
                int cnt = 0;
                for (int s = 0; s < n_seen; ++s) if (seen_b[s] == tid_c) ++cnt;
                for (int e = 0; e < i; ++e) if (ot_b[e] == tid_c) ++cnt;
                if (cnt > 0) {
                    v = (v > 0.0f) ? (v / rep_pen) : (v * rep_pen);
                    v -= (float)cnt * freq_pen + pres_pen;
                }
                pv[j] = v;
                pi[j] = tid_c;
            }
            for (int j = 1; j < n_cand; ++j) {
                float kv = pv[j];
                uint32_t ki = pi[j];
                int p = j - 1;
                while (p >= 0 && (pv[p] < kv || (pv[p] == kv && pi[p] > ki))) {
                    pv[p + 1] = pv[p];
                    pi[p + 1] = pi[p];
                    --p;
                }
                pv[p + 1] = kv;
                pi[p + 1] = ki;
            }
            fv = pv;
            fi = pi;
        }
        if (temp <= 1e-5f) {
            uint32_t tok = fi[0];
            ot_b[i] = tok;
            if (i == draft_k || tok != dt_b[i]) { accepted = i; break; }
            accepted = i + 1;
            continue;
        }
        const int use_k = (top_k > 0 && top_k <= cand_stride) ? top_k : cand_stride;
        const float inv_t = 1.0f / temp;
        float probs[kMaxTopK];
        float sum = 0.0f;
        for (int j = 0; j < use_k; ++j) { probs[j] = expf((fv[j] - fv[0]) * inv_t); sum += probs[j]; }
        float inv_s = 1.0f / fmaxf(sum, 1e-12f);
        float p_floor = (probs[0] * inv_s) * min_p;
        float keep_sum = 0.0f;
        int keep_n = 0;
        for (int j = 0; j < use_k; ++j) {
            float pj = probs[j] * inv_s;
            if (j > 0 && pj < p_floor) break;
            probs[j] = pj; keep_sum += pj; keep_n = j + 1;
            if (keep_sum >= top_p) break;
        }
        float p_norm = 1.0f / fmaxf(keep_sum, 1e-12f);
        for (int j = 0; j < keep_n; ++j) probs[j] *= p_norm;
        if (i < draft_k && eff_lev && qn_b && qn_b[i] > 0) {
            const uint32_t d = dt_b[i];
            const int qn = qn_b[i];
            float p_d = 0.0f, q_d = 0.0f;
            for (int j = 0; j < keep_n; ++j) if (fi[j] == d) { p_d = probs[j]; break; }
            for (int j = 0; j < qn; ++j) if (qi_b[(size_t)i * kMaxTopK + j] == d) { q_d = qp_b[(size_t)i * kMaxTopK + j]; break; }
            float u_acc = splitmix01(seed, (uint64_t)i * 2ULL + 1ULL);
            if (q_d > 0.0f && u_acc * q_d <= p_d) {
                ot_b[i] = d;
                accepted = i + 1;
            } else {
                float r_sum = 0.0f;
                float res_p[kMaxTopK];
                for (int j = 0; j < keep_n; ++j) {
                    float qv = 0.0f;
                    for (int m = 0; m < qn; ++m) if (qi_b[(size_t)i * kMaxTopK + m] == fi[j]) { qv = qp_b[(size_t)i * kMaxTopK + m]; break; }
                    float rv = fmaxf(0.0f, probs[j] - qv);
                    res_p[j] = rv;
                    r_sum += rv;
                }
                uint32_t bonus = fi[0];
                if (r_sum > 1e-12f) {
                    float u_res = splitmix01(seed, (uint64_t)i * 2ULL + 2ULL) * r_sum;
                    float cdf = 0.0f;
                    for (int j = 0; j < keep_n; ++j) {
                        cdf += res_p[j];
                        if (u_res <= cdf) { bonus = fi[j]; break; }
                    }
                } else {
                    float u_res = splitmix01(seed, (uint64_t)i * 2ULL + 2ULL);
                    float cdf = 0.0f;
                    for (int j = 0; j < keep_n; ++j) {
                        cdf += probs[j];
                        if (u_res <= cdf) { bonus = fi[j]; break; }
                    }
                }
                ot_b[i] = bonus;
                accepted = i;
                break;
            }
        } else {
            float u = splitmix01(seed, (uint64_t)i * 2ULL + 1ULL);
            float cdf = 0.0f;
            uint32_t chosen = fi[0];
            for (int j = 0; j < keep_n; ++j) { cdf += probs[j]; if (u <= cdf) { chosen = fi[j]; break; } }
            ot_b[i] = chosen;
            if (i == draft_k || chosen != dt_b[i]) { accepted = i; break; }
            accepted = i + 1;
        }
    }
    if (accepted > draft_k) accepted = draft_k;
    n_acc_out[bi] = accepted;
    n_emit_out[bi] = accepted + 1;
    pdl_launch_dependents();
}


