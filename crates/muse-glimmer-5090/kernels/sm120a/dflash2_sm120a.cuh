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
    constexpr int d_vec = kDim >> 3;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = n_tok * d_vec;
    if (idx >= total) return;
    const int t = idx / d_vec;
    const int local_t = (blk_len > 0) ? (t % blk_len) : t;
    const int cv = idx % d_vec;
    const int c = cv << 3;
    const int g = c >> 4;
    constexpr int n_groups = kDim >> 4;
    const float d0 = delta ? __bfloat162float(delta[(size_t)t * kDfConvOut + (sub_idx * 2 + 0) * n_groups + g]) : 0.0f;
    const float d1 = delta ? __bfloat162float(delta[(size_t)t * kDfConvOut + (sub_idx * 2 + 1) * n_groups + g]) : 0.0f;
    const uint4 bk0 = *reinterpret_cast<const uint4*>(base_k + (sub_idx * 2 + 0) * kDim + c);
    const uint4 bk1 = *reinterpret_cast<const uint4*>(base_k + (sub_idx * 2 + 1) * kDim + c);
    const uint4 xc = *reinterpret_cast<const uint4*>(x + (size_t)t * kDim + c);
    const uint4 xp = (local_t > 0) ? *reinterpret_cast<const uint4*>(x + (size_t)(t - 1) * kDim + c) : make_uint4(0u, 0u, 0u, 0u);
    const uint4 rs = residual ? *reinterpret_cast<const uint4*>(residual + (size_t)idx * 8) : make_uint4(0u, 0u, 0u, 0u);
    const __nv_bfloat162* k0p = reinterpret_cast<const __nv_bfloat162*>(&bk0);
    const __nv_bfloat162* k1p = reinterpret_cast<const __nv_bfloat162*>(&bk1);
    const __nv_bfloat162* xcp = reinterpret_cast<const __nv_bfloat162*>(&xc);
    const __nv_bfloat162* xpp = reinterpret_cast<const __nv_bfloat162*>(&xp);
    const __nv_bfloat162* rsp = reinterpret_cast<const __nv_bfloat162*>(&rs);
    uint4 ov;
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 w0 = __bfloat1622float2(k0p[i]);
        float2 w1 = __bfloat1622float2(k1p[i]);
        float2 cc = __bfloat1622float2(xcp[i]);
        float2 pp = __bfloat1622float2(xpp[i]);
        float2 rr = __bfloat1622float2(rsp[i]);
        float v0 = (w0.x + d0) * cc.x + (w1.x + d1) * pp.x + rr.x;
        float v1 = (w0.y + d0) * cc.y + (w1.y + d1) * pp.y + rr.y;
        op[i] = __floats2bfloat162_rn(v0, v1);
    }
    *reinterpret_cast<uint4*>(out + (size_t)idx * 8) = ov;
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
        if (!q_out) { pdl_launch_dependents(); return; }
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

    if (!write_to_ring || (b_write && !b_write[t])) { pdl_launch_dependents(); return; }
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

static constexpr int kDfAttnSplits = 32;

__device__ __forceinline__ void mg5090_df_cp_async_cg_16_l2_256b_z(void* smem_dst, const void* gmem_src, int src_bytes) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && (__CUDA_ARCH__ != 1210)
    const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16, %2;\n"
                 :: "r"(saddr), "l"(gmem_src), "r"(src_bytes) : "memory");
#else
    if (src_bytes == 16) {
        *reinterpret_cast<uint4*>(smem_dst) = *reinterpret_cast<const uint4*>(gmem_src);
    } else {
        *reinterpret_cast<uint4*>(smem_dst) = make_uint4(0u, 0u, 0u, 0u);
    }
#endif
}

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
    constexpr int STR_H16 = 136;
    constexpr int STR_FP8 = 144;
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
        if (valid_r0 && tid == 0) {
            size_t stat0 = ((size_t)(row_base + rt0) * kQHeads + rqh0) * n_splits + sp;
            partial_m[stat0] = -1e30f; partial_l[stat0] = 0.0f;
        }
        if (valid_r1 && tid == 0) {
            size_t stat1 = ((size_t)(row_base + rt1) * kQHeads + rqh1) * n_splits + sp;
            partial_m[stat1] = -1e30f; partial_l[stat1] = 0.0f;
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
    float s_cur = 1.0f;

    __shared__ __align__(16) uint8_t s_kv_raw[2 * 2 * TILE_KV * STR_FP8];
    __shared__ float s_k_sc[2][TILE_KV];
    __shared__ float s_v_sc[2][TILE_KV];
    uint8_t (*s_k_fp8)[TILE_KV][STR_FP8] = reinterpret_cast<uint8_t (*)[TILE_KV][STR_FP8]>(s_kv_raw);
    uint8_t (*s_v_fp8)[TILE_KV][STR_FP8] = reinterpret_cast<uint8_t (*)[TILE_KV][STR_FP8]>(s_kv_raw + 2 * TILE_KV * STR_FP8);
    __half (*s_k_h16)[STR_H16] = reinterpret_cast<__half (*)[STR_H16]>(s_kv_raw);
    __half (*s_v_h16)[STR_H16] = reinterpret_cast<__half (*)[STR_H16]>(s_kv_raw + TILE_KV * STR_H16 * sizeof(__half));

    const size_t bpe = swa_bf16 ? 2 : 1;
    const size_t plane_bytes = (size_t)kSwaWin * kDfKvHeads * kHeadDim * bpe;
    const uint8_t* k_base = reinterpret_cast<const uint8_t*>(df_swa_pool)
                          + (size_t)cur_slot * swa_slot_stride_bytes + target_swa_bytes
                          + (size_t)df_layer * df_swa_layer_bytes;
    const uint8_t* v_base = k_base + plane_bytes;
    const size_t k_sc_base = ((size_t)cur_slot * kDfLayers + df_layer) * 2 * kSwaWin * kDfKvHeads;
    const size_t v_sc_base = k_sc_base + kSwaWin * kDfKvHeads;

    auto run_h16_tile = [&](int cnt) {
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
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_k_h16[n_col][k_c0]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_k_h16[n_col][k_c0 + 8]);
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
            float s_next = (l0 > 0.0f || l1 > 0.0f) ? fmaxf(s_cur, 1.0f) : 1.0f;
            float inv_s = 1.0f / s_next;
            float o_mul0 = a0 * (s_cur * inv_s);
            float o_mul1 = a1 * (s_cur * inv_s);
            s_cur = s_next;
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
            if (o_mul0 != 1.0f) {
                #pragma unroll
                for (int dt = 0; dt < 16; ++dt) { o_acc[dt][0] *= o_mul0; o_acc[dt][1] *= o_mul0; }
            }
            if (o_mul1 != 1.0f) {
                #pragma unroll
                for (int dt = 0; dt < 16; ++dt) { o_acc[dt][2] *= o_mul1; o_acc[dt][3] *= o_mul1; }
            }
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                uint32_t pf0 = pack_h2_f32(sc[ks * 2][0] * inv_s, sc[ks * 2][1] * inv_s);
                uint32_t pf1 = pack_h2_f32(sc[ks * 2][2] * inv_s, sc[ks * 2][3] * inv_s);
                uint32_t pf2 = pack_h2_f32(sc[ks * 2 + 1][0] * inv_s, sc[ks * 2 + 1][1] * inv_s);
                uint32_t pf3 = pack_h2_f32(sc[ks * 2 + 1][2] * inv_s, sc[ks * 2 + 1][3] * inv_s);
                #pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    int d_col = dt * 8 + gid;
                    int r0 = ks * 16 + tid * 2;
                    int r1 = r0 + 8;
                    __half va = (r0 < cnt) ? s_v_h16[r0][d_col] : __float2half(0.0f);
                    __half vb = (r0 + 1 < cnt) ? s_v_h16[r0 + 1][d_col] : __float2half(0.0f);
                    __half vc = (r1 < cnt) ? s_v_h16[r1][d_col] : __float2half(0.0f);
                    __half vd = (r1 + 1 < cnt) ? s_v_h16[r1 + 1][d_col] : __float2half(0.0f);
                    __half2 vh0 = __halves2half2(va, vb);
                    __half2 vh1 = __halves2half2(vc, vd);
                    uint32_t bv0 = *reinterpret_cast<const uint32_t*>(&vh0);
                    uint32_t bv1 = *reinterpret_cast<const uint32_t*>(&vh1);
                    mma_m16n8k16_f32_f16(
                        o_acc[dt][0], o_acc[dt][1], o_acc[dt][2], o_acc[dt][3],
                        pf0, pf1, pf2, pf3, bv0, bv1,
                        o_acc[dt][0], o_acc[dt][1], o_acc[dt][2], o_acc[dt][3]);
                }
            }
        }
        __syncthreads();
    };

    if (!swa_bf16 && s_begin < s_end) {
        auto load_fp8_tile = [&](int st, int pb, int cnt) {
            for (int idx = threadIdx.x; idx < TILE_KV * 8; idx += 128) {
                const int j = idx >> 3;
                const int g = idx & 7;
                const int dd = g << 4;
                const bool ok = (j < cnt);
                const uint8_t* k_ptr = k_base;
                const uint8_t* v_ptr = v_base;
                if (ok) {
                    const size_t ti = (size_t)((pb + j) & (kSwaWin - 1));
                    const size_t off = (ti * kDfKvHeads + kvh) * kHeadDim + dd;
                    k_ptr += off;
                    v_ptr += off;
                    if (g == 0) {
                        s_k_sc[st][j] = __ldg(df_swa_scales + k_sc_base + ti * kDfKvHeads + kvh);
                        s_v_sc[st][j] = __ldg(df_swa_scales + v_sc_base + ti * kDfKvHeads + kvh);
                    }
                } else if (g == 0) {
                    s_k_sc[st][j] = 0.0f;
                    s_v_sc[st][j] = 0.0f;
                }
                mg5090_df_cp_async_cg_16_l2_256b_z(&s_k_fp8[st][j][dd], k_ptr, ok ? 16 : 0);
                mg5090_df_cp_async_cg_16_l2_256b_z(&s_v_fp8[st][j][dd], v_ptr, ok ? 16 : 0);
            }
        };
        load_fp8_tile(0, s_begin, min(TILE_KV, s_end - s_begin));
        asm volatile("cp.async.commit_group;" ::: "memory");
        for (int pb = s_begin, st = 0; pb < s_end; pb += TILE_KV, st ^= 1) {
            const int cnt = min(TILE_KV, s_end - pb);
            const int pb_n = pb + TILE_KV;
            const bool has_next = (pb_n < s_end);
            if (has_next) {
                load_fp8_tile(st ^ 1, pb_n, min(TILE_KV, s_end - pb_n));
                asm volatile("cp.async.commit_group;" ::: "memory");
                asm volatile("cp.async.wait_group 1;" ::: "memory");
            } else {
                asm volatile("cp.async.wait_group 0;" ::: "memory");
            }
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
                        __half2 kh0 = __nv_cvt_fp8x2_to_halfraw2(*reinterpret_cast<const uint16_t*>(&s_k_fp8[st][n_col][k_c0]), __NV_E4M3);
                        __half2 kh1 = __nv_cvt_fp8x2_to_halfraw2(*reinterpret_cast<const uint16_t*>(&s_k_fp8[st][n_col][k_c0 + 8]), __NV_E4M3);
                        mma_m16n8k16_f32_f16(
                            sc[nt][0], sc[nt][1], sc[nt][2], sc[nt][3],
                            q_frag[ks][0], q_frag[ks][1], q_frag[ks][2], q_frag[ks][3],
                            *reinterpret_cast<const uint32_t*>(&kh0),
                            *reinterpret_cast<const uint32_t*>(&kh1),
                            sc[nt][0], sc[nt][1], sc[nt][2], sc[nt][3]);
                    }
                }
                float rm0 = -1e30f, rm1 = -1e30f;
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    int loc0 = nt * 8 + tid * 2;
                    bool ok0 = (loc0 < cnt);
                    bool ok1 = (loc0 + 1 < cnt);
                    float ks0 = s_k_sc[st][loc0] * kAttnScaleLog2e;
                    float ks1 = s_k_sc[st][loc0 + 1] * kAttnScaleLog2e;
                    sc[nt][0] = ok0 ? (sc[nt][0] * ks0) : -1e30f;
                    sc[nt][1] = ok1 ? (sc[nt][1] * ks1) : -1e30f;
                    sc[nt][2] = ok0 ? (sc[nt][2] * ks0) : -1e30f;
                    sc[nt][3] = ok1 ? (sc[nt][3] * ks1) : -1e30f;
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
                float v_lane = (lane < cnt) ? s_v_sc[st][lane] : 0.0f;
                v_lane = fmaxf(v_lane, __shfl_xor_sync(0xffffffffu, v_lane, 16));
                v_lane = fmaxf(v_lane, __shfl_xor_sync(0xffffffffu, v_lane, 8));
                v_lane = fmaxf(v_lane, __shfl_xor_sync(0xffffffffu, v_lane, 4));
                v_lane = fmaxf(v_lane, __shfl_xor_sync(0xffffffffu, v_lane, 2));
                v_lane = fmaxf(v_lane, __shfl_xor_sync(0xffffffffu, v_lane, 1));
                float s_new = (v_lane > 1e-12f) ? (v_lane * (1.0f / 256.0f)) : 1.0f;
                float s_next = (l0 > 0.0f || l1 > 0.0f) ? fmaxf(s_cur, s_new) : s_new;
                float inv_s = 1.0f / s_next;
                float o_mul0 = a0 * (s_cur * inv_s);
                float o_mul1 = a1 * (s_cur * inv_s);
                s_cur = s_next;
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
                if (o_mul0 != 1.0f) {
                    #pragma unroll
                    for (int dt = 0; dt < 16; ++dt) { o_acc[dt][0] *= o_mul0; o_acc[dt][1] *= o_mul0; }
                }
                if (o_mul1 != 1.0f) {
                    #pragma unroll
                    for (int dt = 0; dt < 16; ++dt) { o_acc[dt][2] *= o_mul1; o_acc[dt][3] *= o_mul1; }
                }
                #pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    const int loc0_a = (ks * 2) * 8 + tid * 2;
                    const int loc0_b = (ks * 2 + 1) * 8 + tid * 2;
                    const float va0 = s_v_sc[st][loc0_a] * inv_s;
                    const float va1 = s_v_sc[st][loc0_a + 1] * inv_s;
                    const float vb0 = s_v_sc[st][loc0_b] * inv_s;
                    const float vb1 = s_v_sc[st][loc0_b + 1] * inv_s;
                    uint32_t pf0 = pack_h2_f32(sc[ks * 2][0] * va0, sc[ks * 2][1] * va1);
                    uint32_t pf1 = pack_h2_f32(sc[ks * 2][2] * va0, sc[ks * 2][3] * va1);
                    uint32_t pf2 = pack_h2_f32(sc[ks * 2 + 1][0] * vb0, sc[ks * 2 + 1][1] * vb1);
                    uint32_t pf3 = pack_h2_f32(sc[ks * 2 + 1][2] * vb0, sc[ks * 2 + 1][3] * vb1);
                    #pragma unroll
                    for (int dt = 0; dt < 16; ++dt) {
                        int d_col = dt * 8 + gid;
                        int r0 = ks * 16 + tid * 2;
                        int r1 = r0 + 8;
                        uint16_t vp0 = static_cast<uint16_t>(s_v_fp8[st][r0][d_col]) | (static_cast<uint16_t>(s_v_fp8[st][r0 + 1][d_col]) << 8);
                        uint16_t vp1 = static_cast<uint16_t>(s_v_fp8[st][r1][d_col]) | (static_cast<uint16_t>(s_v_fp8[st][r1 + 1][d_col]) << 8);
                        __half2 vh0 = __nv_cvt_fp8x2_to_halfraw2(vp0, __NV_E4M3);
                        __half2 vh1 = __nv_cvt_fp8x2_to_halfraw2(vp1, __NV_E4M3);
                        mma_m16n8k16_f32_f16(
                            o_acc[dt][0], o_acc[dt][1], o_acc[dt][2], o_acc[dt][3],
                            pf0, pf1, pf2, pf3,
                            *reinterpret_cast<const uint32_t*>(&vh0),
                            *reinterpret_cast<const uint32_t*>(&vh1),
                            o_acc[dt][0], o_acc[dt][1], o_acc[dt][2], o_acc[dt][3]);
                    }
                }
            }
            __syncthreads();
        }
    } else if (swa_bf16) {
        for (int pb = s_begin; pb < s_end; pb += TILE_KV) {
            const int cnt = min(TILE_KV, s_end - pb);
            for (int idx = threadIdx.x; idx < cnt * 32; idx += 128) {
                int j = idx >> 5;
                int ln = idx & 31;
                int p = pb + j;
                int dd = ln * 4;
                size_t ti = (size_t)(p & (kSwaWin - 1));
                size_t off = (ti * kDfKvHeads + kvh) * kHeadDim + dd;
                const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(k_base) + (off >> 1);
                const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(v_base) + (off >> 1);
                float2 ka = __bfloat1622float2(kp[0]), kb = __bfloat1622float2(kp[1]);
                float2 va = __bfloat1622float2(vp[0]), vb = __bfloat1622float2(vp[1]);
                s_k_h16[j][dd + 0] = __float2half_rn(ka.x); s_k_h16[j][dd + 1] = __float2half_rn(ka.y);
                s_k_h16[j][dd + 2] = __float2half_rn(kb.x); s_k_h16[j][dd + 3] = __float2half_rn(kb.y);
                s_v_h16[j][dd + 0] = __float2half_rn(va.x); s_v_h16[j][dd + 1] = __float2half_rn(va.y);
                s_v_h16[j][dd + 2] = __float2half_rn(vb.x); s_v_h16[j][dd + 3] = __float2half_rn(vb.y);
            }
            run_h16_tile(cnt);
        }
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
            s_k_h16[j][dd + 0] = __float2half_rn(ka.x); s_k_h16[j][dd + 1] = __float2half_rn(ka.y);
            s_k_h16[j][dd + 2] = __float2half_rn(kb.x); s_k_h16[j][dd + 3] = __float2half_rn(kb.y);
            s_v_h16[j][dd + 0] = __float2half_rn(va.x); s_v_h16[j][dd + 1] = __float2half_rn(va.y);
            s_v_h16[j][dd + 2] = __float2half_rn(vb.x); s_v_h16[j][dd + 3] = __float2half_rn(vb.y);
        }
        run_h16_tile(cnt);
    }

    if (valid_r0) {
        size_t stat0 = ((size_t)(row_base + rt0) * kQHeads + rqh0) * n_splits + sp;
        if (tid == 0) { partial_m[stat0] = m0; partial_l[stat0] = l0; }
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            *reinterpret_cast<float2*>(partial_o + stat0 * kHeadDim + dt * 8 + tid * 2) = make_float2(o_acc[dt][0] * s_cur, o_acc[dt][1] * s_cur);
        }
    }
    if (valid_r1) {
        size_t stat1 = ((size_t)(row_base + rt1) * kQHeads + rqh1) * n_splits + sp;
        if (tid == 0) { partial_m[stat1] = m1; partial_l[stat1] = l1; }
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            *reinterpret_cast<float2*>(partial_o + stat1 * kHeadDim + dt * 8 + tid * 2) = make_float2(o_acc[dt][2] * s_cur, o_acc[dt][3] * s_cur);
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
    float lm = -1e30f;
    for (int s = lane; s < n_splits; s += 32) {
        if (partial_l[base + s] > 0.0f) lm = fmaxf(lm, partial_m[base + s]);
    }
    const float gmax = warp_max_f32(lm);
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
    if (((v_start | v_end) & 7) == 0) {
        const uint4* row4 = reinterpret_cast<const uint4*>(row);
        const int v8_s = v_start >> 3;
        const int v8_e = v_end >> 3;
        for (int v8 = v8_s + tid; v8 < v8_e; v8 += blockDim.x) {
            const uint4 pk = row4[v8];
            const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&pk);
            const int base_i = v8 << 3;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 fv = __bfloat1622float2(p2[i]);
                if (fv.x > lmax) { lmax = fv.x; li = (uint32_t)(base_i + i * 2); }
                if (fv.y > lmax) { lmax = fv.y; li = (uint32_t)(base_i + i * 2 + 1); }
            }
        }
    } else {
        for (int v = v_start + tid; v < v_end; v += blockDim.x) {
            float lv = __bfloat162float(row[v]);
            if (lv > lmax) { lmax = lv; li = (uint32_t)v; }
        }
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
    if (((v_start | v_end) & 7) == 0) {
        const uint4* row4 = reinterpret_cast<const uint4*>(row);
        const int v8_s = v_start >> 3;
        const int v8_e = v_end >> 3;
        for (int v8 = v8_s + tid; v8 < v8_e; v8 += blockDim.x) {
            const uint4 pk = row4[v8];
            const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&pk);
            const int base_i = v8 << 3;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 fv = __bfloat1622float2(p2[i]);
                uint32_t i0 = (uint32_t)(base_i + i * 2);
                uint32_t i1 = i0 + 1u;
                float d0 = gmax - fv.x;
                if (i0 != s_idx0 && d0 < span) atomicAdd(&hist[max(0, min(511, (int)((span - d0) * inv_rng)))], 1u);
                float d1 = gmax - fv.y;
                if (i1 != s_idx0 && d1 < span) atomicAdd(&hist[max(0, min(511, (int)((span - d1) * inv_rng)))], 1u);
            }
        }
    } else {
        for (int v = v_start + tid; v < v_end; v += blockDim.x) {
            if ((uint32_t)v == s_idx0) continue;
            float lv = __bfloat162float(row[v]);
            float d = gmax - lv;
            if (d < span) {
                int bin = max(0, min(511, (int)((span - d) * inv_rng)));
                atomicAdd(&hist[bin], 1u);
            }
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
    if (((v_start | v_end) & 7) == 0) {
        const uint4* row4 = reinterpret_cast<const uint4*>(row);
        const int v8_s = v_start >> 3;
        const int v8_e = v_end >> 3;
        for (int v8 = v8_s + tid; v8 < v8_e; v8 += blockDim.x) {
            const uint4 pk = row4[v8];
            const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&pk);
            const int base_i = v8 << 3;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 fv = __bfloat1622float2(p2[i]);
                uint32_t i0 = (uint32_t)(base_i + i * 2);
                uint32_t i1 = i0 + 1u;
                if (i0 != s_idx0 && fv.x >= thr_hi) {
                    uint32_t pos = atomicAdd(&s_count, 1u);
                    if (pos < 256u) { s_vals[pos] = fv.x; s_idxs[pos] = i0; }
                }
                if (i1 != s_idx0 && fv.y >= thr_hi) {
                    uint32_t pos = atomicAdd(&s_count, 1u);
                    if (pos < 256u) { s_vals[pos] = fv.y; s_idxs[pos] = i1; }
                }
            }
        }
    } else {
        for (int v = v_start + tid; v < v_end; v += blockDim.x) {
            if ((uint32_t)v == s_idx0) continue;
            float lv = __bfloat162float(row[v]);
            if (lv >= thr_hi) {
                uint32_t pos = atomicAdd(&s_count, 1u);
                if (pos < 256u) { s_vals[pos] = lv; s_idxs[pos] = (uint32_t)v; }
            }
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

__device__ __forceinline__ float mg5090_warp_incl_sum_f32(float x, int lane);

__device__ __forceinline__ void mg5090_warp_sort64_desc(float& v0, uint32_t& id0, float& v1, uint32_t& id1, int lane) {
    auto cmp_ex = [](float& v, uint32_t& id, int idx, int j, int k) {
        float ov = __shfl_xor_sync(0xffffffffu, v, j);
        uint32_t oi = __shfl_xor_sync(0xffffffffu, id, j);
        bool desc = ((idx & k) == 0);
        bool hi = ((idx & j) != 0);
        bool take_max = (desc != hi);
        bool pick_other = take_max ? (ov > v || (ov == v && oi < id)) : (v > ov || (v == ov && id < oi));
        if (pick_other) { v = ov; id = oi; }
    };
    #pragma unroll
    for (int k = 2; k <= 32; k <<= 1) {
        #pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            cmp_ex(v0, id0, lane, j, k);
            cmp_ex(v1, id1, lane + 32, j, k);
        }
    }
    if (v1 > v0 || (v1 == v0 && id1 < id0)) {
        float tv = v0; v0 = v1; v1 = tv;
        uint32_t ti = id0; id0 = id1; id1 = ti;
    }
    #pragma unroll
    for (int j = 16; j > 0; j >>= 1) {
        cmp_ex(v0, id0, lane, j, 64);
        cmp_ex(v1, id1, lane + 32, j, 64);
    }
}

__device__ __forceinline__ uint32_t mg5090_df_warp_select_row(
    const float* s_sc,
    const uint32_t* s_id,
    int kn,
    int use_selector,
    int use_c,
    int use_leviathan,
    float temp,
    float top_p,
    float min_p,
    uint64_t seed,
    int t,
    float* q_probs_row,
    uint32_t* q_idx_row,
    int* q_n_ptr,
    int lane) {
    if (use_leviathan && temp > 1e-5f) {
        const int j0 = lane;
        const int j1 = lane + 32;
        float v0 = (j0 < kn) ? s_sc[j0] : -1e30f;
        uint32_t id0 = (j0 < kn) ? s_id[j0] : 0u;
        float v1 = (j1 < kn) ? s_sc[j1] : -1e30f;
        uint32_t id1 = (j1 < kn) ? s_id[j1] : 0u;
        if (use_selector) mg5090_warp_sort64_desc(v0, id0, v1, id1, lane);
        const float top_v = __shfl_sync(0xffffffffu, v0, 0);
        const uint32_t top_id = __shfl_sync(0xffffffffu, id0, 0);
        const float inv_t = 1.0f / temp;
        float p0 = (j0 < kn) ? expf((v0 - top_v) * inv_t) : 0.0f;
        float p1 = (j1 < kn) ? expf((v1 - top_v) * inv_t) : 0.0f;
        float sum = warp_sum_f32(p0 + p1);
        float inv_s = 1.0f / fmaxf(sum, 1e-12f);
        p0 *= inv_s;
        p1 *= inv_s;
        float p_floor = __shfl_sync(0xffffffffu, p0, 0) * min_p;
        uint32_t bad0 = __ballot_sync(0xffffffffu, j0 > 0 && j0 < kn && p0 < p_floor);
        uint32_t bad1 = __ballot_sync(0xffffffffu, j1 < kn && p1 < p_floor);
        int minp_lim = bad0 ? (__ffs(bad0) - 1) : (bad1 ? (32 + __ffs(bad1) - 1) : kn);
        if (j0 >= minp_lim) p0 = 0.0f;
        if (j1 >= minp_lim) p1 = 0.0f;
        float pref0 = mg5090_warp_incl_sum_f32(p0, lane);
        float s0 = __shfl_sync(0xffffffffu, pref0, 31);
        float pref1 = s0 + mg5090_warp_incl_sum_f32(p1, lane);
        uint32_t tp0 = __ballot_sync(0xffffffffu, j0 < minp_lim && pref0 >= top_p);
        uint32_t tp1 = __ballot_sync(0xffffffffu, j1 < minp_lim && pref1 >= top_p);
        int keep_n = tp0 ? __ffs(tp0) : (tp1 ? (32 + __ffs(tp1)) : minp_lim);
        keep_n = max(1, min(keep_n, minp_lim));
        if (j0 >= keep_n) p0 = 0.0f;
        if (j1 >= keep_n) p1 = 0.0f;
        float keep_sum = warp_sum_f32(p0 + p1);
        float norm_inv = 1.0f / fmaxf(keep_sum, 1e-12f);
        p0 *= norm_inv;
        p1 *= norm_inv;
        if (j0 < keep_n) { q_probs_row[j0] = p0; q_idx_row[j0] = id0; }
        if (j1 < keep_n) { q_probs_row[j1] = p1; q_idx_row[j1] = id1; }
        float u = splitmix01(seed, 0x9999ULL + (uint64_t)t);
        float cp0 = mg5090_warp_incl_sum_f32(p0, lane);
        float cs0 = __shfl_sync(0xffffffffu, cp0, 31);
        float cp1 = cs0 + mg5090_warp_incl_sum_f32(p1, lane);
        uint32_t hm0 = __ballot_sync(0xffffffffu, j0 < keep_n && u <= cp0);
        uint32_t hm1 = __ballot_sync(0xffffffffu, j1 < keep_n && u <= cp1);
        uint32_t chosen = top_id;
        if (hm0) chosen = __shfl_sync(0xffffffffu, id0, __ffs(hm0) - 1);
        else if (hm1) chosen = __shfl_sync(0xffffffffu, id1, __ffs(hm1) - 1);
        if (lane == 0) *q_n_ptr = keep_n;
        return chosen;
    }
    if (!use_selector) {
        if (lane == 0) *q_n_ptr = 0;
        return s_id[0];
    }
    float bv = (lane < use_c) ? s_sc[lane] : -1e30f;
    uint32_t bi = (lane < use_c) ? s_id[lane] : 0u;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, bv, off);
        uint32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) *q_n_ptr = 0;
    return bi;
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
            __syncwarp();
        }

        if (wid == 0) {
            const int kn = (use_leviathan && temp > 1e-5f) ? ((top_k > 0 && top_k <= cand_stride) ? top_k : cand_stride) : use_c;
            uint32_t chosen = mg5090_df_warp_select_row(
                s_sc, s_id, kn, use_selector, use_c, use_leviathan, temp, top_p, min_p, seed, t,
                q_probs_out + (size_t)t * kMaxTopK, q_idx_out + (size_t)t * kMaxTopK, &q_n_out[t], lane);
            if (lane == 0) {
                out_draft[t] = chosen;
                s_prev = chosen;
            }
        }
        if (use_selector) __syncthreads();
    }
    pdl_launch_dependents();
}

__device__ __forceinline__ float mg5090_warp_incl_sum_f32(float x, int lane) {
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        float y = __shfl_up_sync(0xffffffffu, x, off);
        if (lane >= off) x += y;
    }
    return x;
}

__device__ __forceinline__ bool mg5090_df_verify_accept_row_warp(
    const float* __restrict__ fv,
    const uint32_t* __restrict__ fi,
    int cand_stride,
    uint32_t draft_tok,
    int i,
    int draft_k,
    int use_lev,
    const float* __restrict__ q_probs_row,
    const uint32_t* __restrict__ q_idx_row,
    int qn,
    float temp,
    float top_p,
    int top_k,
    float min_p,
    uint64_t seed,
    uint32_t* __restrict__ out_tok_ptr,
    int& accepted,
    int lane) {
    if (temp <= 1e-5f) {
        uint32_t tok = fi[0];
        bool stop = (i == draft_k || tok != draft_tok);
        if (lane == 0) {
            *out_tok_ptr = tok;
            accepted = stop ? i : (i + 1);
        }
        return stop;
    }
    const int use_k = (top_k > 0 && top_k <= cand_stride) ? top_k : cand_stride;
    const int j0 = lane;
    const int j1 = lane + 32;
    const float inv_t = 1.0f / temp;
    const float fv0 = __shfl_sync(0xffffffffu, (lane == 0) ? fv[0] : 0.0f, 0);
    float p0 = (j0 < use_k) ? expf((fv[j0] - fv0) * inv_t) : 0.0f;
    float p1 = (j1 < use_k) ? expf((fv[j1] - fv0) * inv_t) : 0.0f;
    float sum = warp_sum_f32(p0 + p1);
    float inv_s = 1.0f / fmaxf(sum, 1e-12f);
    p0 *= inv_s;
    p1 *= inv_s;
    float p_top = __shfl_sync(0xffffffffu, p0, 0);
    float p_floor = p_top * min_p;
    uint32_t bad0 = __ballot_sync(0xffffffffu, j0 > 0 && j0 < use_k && p0 < p_floor);
    uint32_t bad1 = __ballot_sync(0xffffffffu, j1 < use_k && p1 < p_floor);
    int minp_lim = bad0 ? (__ffs(bad0) - 1) : (bad1 ? (32 + __ffs(bad1) - 1) : use_k);
    if (j0 >= minp_lim) p0 = 0.0f;
    if (j1 >= minp_lim) p1 = 0.0f;
    float pref0 = mg5090_warp_incl_sum_f32(p0, lane);
    float s0 = __shfl_sync(0xffffffffu, pref0, 31);
    float pref1 = s0 + mg5090_warp_incl_sum_f32(p1, lane);
    uint32_t tp0 = __ballot_sync(0xffffffffu, j0 < minp_lim && pref0 >= top_p);
    uint32_t tp1 = __ballot_sync(0xffffffffu, j1 < minp_lim && pref1 >= top_p);
    int keep_n = tp0 ? __ffs(tp0) : (tp1 ? (32 + __ffs(tp1)) : minp_lim);
    keep_n = max(1, min(keep_n, minp_lim));
    if (j0 >= keep_n) p0 = 0.0f;
    if (j1 >= keep_n) p1 = 0.0f;
    float keep_sum = warp_sum_f32(p0 + p1);
    float p_norm = 1.0f / fmaxf(keep_sum, 1e-12f);
    p0 *= p_norm;
    p1 *= p_norm;

    uint32_t id0 = (j0 < keep_n) ? fi[j0] : 0xffffffffu;
    uint32_t id1 = (j1 < keep_n) ? fi[j1] : 0xffffffffu;
    if (i < draft_k && use_lev && qn > 0) {
        uint32_t qi0 = (j0 < qn) ? q_idx_row[j0] : 0xfffffffeu;
        uint32_t qi1 = (j1 < qn) ? q_idx_row[j1] : 0xfffffffeu;
        float qp0 = (j0 < qn) ? q_probs_row[j0] : 0.0f;
        float qp1 = (j1 < qn) ? q_probs_row[j1] : 0.0f;
        float pd = warp_sum_f32(((j0 < keep_n && id0 == draft_tok) ? p0 : 0.0f) + ((j1 < keep_n && id1 == draft_tok) ? p1 : 0.0f));
        float qd = warp_sum_f32(((qi0 == draft_tok) ? qp0 : 0.0f) + ((qi1 == draft_tok) ? qp1 : 0.0f));
        float u_acc = splitmix01(seed, (uint64_t)i * 2ULL + 1ULL);
        if (qd > 0.0f && u_acc * qd <= pd) {
            if (lane == 0) {
                *out_tok_ptr = draft_tok;
                accepted = i + 1;
            }
            return false;
        }
        float qv0 = 0.0f;
        float qv1 = 0.0f;
        for (int m = 0; m < qn; ++m) {
            int src = m & 31;
            uint32_t mq = __shfl_sync(0xffffffffu, (m < 32) ? qi0 : qi1, src);
            float mp = __shfl_sync(0xffffffffu, (m < 32) ? qp0 : qp1, src);
            if (j0 < keep_n && id0 == mq) qv0 = mp;
            if (j1 < keep_n && id1 == mq) qv1 = mp;
        }
        float rv0 = (j0 < keep_n) ? fmaxf(0.0f, p0 - qv0) : 0.0f;
        float rv1 = (j1 < keep_n) ? fmaxf(0.0f, p1 - qv1) : 0.0f;
        float r_sum = warp_sum_f32(rv0 + rv1);
        float c0 = (r_sum > 1e-12f) ? rv0 : p0;
        float c1 = (r_sum > 1e-12f) ? rv1 : p1;
        float target = (r_sum > 1e-12f) ? (splitmix01(seed, (uint64_t)i * 2ULL + 2ULL) * r_sum) : splitmix01(seed, (uint64_t)i * 2ULL + 2ULL);
        float cp0 = mg5090_warp_incl_sum_f32(c0, lane);
        float cs0 = __shfl_sync(0xffffffffu, cp0, 31);
        float cp1 = cs0 + mg5090_warp_incl_sum_f32(c1, lane);
        uint32_t hm0 = __ballot_sync(0xffffffffu, j0 < keep_n && target <= cp0);
        uint32_t hm1 = __ballot_sync(0xffffffffu, j1 < keep_n && target <= cp1);
        uint32_t bonus = fi[0];
        if (hm0) {
            int wl = __ffs(hm0) - 1;
            bonus = __shfl_sync(0xffffffffu, id0, wl);
        } else if (hm1) {
            int wl = __ffs(hm1) - 1;
            bonus = __shfl_sync(0xffffffffu, id1, wl);
        }
        if (lane == 0) {
            *out_tok_ptr = bonus;
            accepted = i;
        }
        return true;
    }
    float u = splitmix01(seed, (uint64_t)i * 2ULL + 1ULL);
    float cp0 = mg5090_warp_incl_sum_f32(p0, lane);
    float cs0 = __shfl_sync(0xffffffffu, cp0, 31);
    float cp1 = cs0 + mg5090_warp_incl_sum_f32(p1, lane);
    uint32_t hm0 = __ballot_sync(0xffffffffu, j0 < keep_n && u <= cp0);
    uint32_t hm1 = __ballot_sync(0xffffffffu, j1 < keep_n && u <= cp1);
    uint32_t chosen = fi[0];
    if (hm0) {
        int wl = __ffs(hm0) - 1;
        chosen = __shfl_sync(0xffffffffu, id0, wl);
    } else if (hm1) {
        int wl = __ffs(hm1) - 1;
        chosen = __shfl_sync(0xffffffffu, id1, wl);
    }
    bool stop = (i == draft_k || chosen != draft_tok);
    if (lane == 0) {
        *out_tok_ptr = chosen;
        accepted = stop ? i : (i + 1);
    }
    return stop;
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
    const int lane = threadIdx.x & 31;
    const float temp = gargs ? gargs->temp : temp_fixed;
    const float top_p = gargs ? gargs->top_p : top_p_fixed;
    const int top_k = gargs ? gargs->top_k : top_k_fixed;
    const float min_p = gargs ? gargs->min_p : min_p_fixed;
    const uint64_t seed = gargs ? gargs->seed : seed_fixed;
    int accepted = 0;
    for (int i = 0; i <= draft_k; ++i) {
        const float* fv = cand_val + (size_t)i * cand_stride;
        const uint32_t* fi = cand_idx + (size_t)i * cand_stride;
        uint32_t d = (i < draft_k) ? draft_toks[i] : 0u;
        int qn = (i < draft_k && use_leviathan && q_n) ? q_n[i] : 0;
        const float* qp_r = q_probs + (size_t)i * kMaxTopK;
        const uint32_t* qi_r = q_idx + (size_t)i * kMaxTopK;
        bool stop = mg5090_df_verify_accept_row_warp(
            fv, fi, cand_stride, d, i, draft_k, use_leviathan,
            qp_r, qi_r, qn, temp, top_p, top_k, min_p, seed,
            &out_toks[i], accepted, lane);
        if (stop) break;
    }
    if (lane == 0) {
        if (accepted > draft_k) accepted = draft_k;
        *n_acc_out = accepted;
        *n_emit_out = accepted + 1;
    }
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
            __syncwarp();
        }

        if (wid == 0) {
            const int kn = (use_leviathan && temp > 1e-5f) ? ((top_k > 0 && top_k <= cand_stride) ? top_k : cand_stride) : use_c;
            uint32_t chosen = mg5090_df_warp_select_row(
                s_sc, s_id, kn, use_selector, use_c, use_leviathan, temp, top_p, min_p, seed, t,
                qp_b + (size_t)t * kMaxTopK, qi_b + (size_t)t * kMaxTopK, &qn_b[t], lane);
            if (lane == 0) {
                od_b[t] = chosen;
                s_prev = chosen;
            }
        }
        if (use_selector) __syncthreads();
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
    const int bi = blockIdx.x;
    const int tid = threadIdx.x;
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

    __shared__ int s_ht[256];
    __shared__ int s_cnt[kMaxTopK];
    __shared__ float s_pv[kMaxTopK];
    __shared__ uint32_t s_pi[kMaxTopK];
    __shared__ int s_stop;

    int accepted = 0;
    for (int i = 0; i <= draft_k; ++i) {
        const float* fv_raw = cv_b + (size_t)i * cand_stride;
        const uint32_t* fi_raw = ci_b + (size_t)i * cand_stride;
        const float* fv = fv_raw;
        const uint32_t* fi = fi_raw;
        if (slot_has_pen && (n_seen > 0 || i > 0)) {
            const int n_cand = min(cand_stride, kMaxTopK);
            for (int h = tid; h < 256; h += blockDim.x) s_ht[h] = -1;
            if (tid < kMaxTopK) s_cnt[tid] = 0;
            __syncthreads();
            if (tid < n_cand) {
                uint32_t cid = fi_raw[tid];
                s_pi[tid] = cid;
                s_pv[tid] = fv_raw[tid];
                uint32_t sl = (cid * 2654435761u) >> 24;
                for (int probe = 0; probe < 256; ++probe) {
                    if (atomicCAS(&s_ht[sl], -1, tid) == -1) break;
                    sl = (sl + 1u) & 255u;
                }
            }
            __syncthreads();
            for (int s = tid; s < n_seen; s += blockDim.x) {
                uint32_t tk = seen_b[s];
                uint32_t sl = (tk * 2654435761u) >> 24;
                for (int probe = 0; probe < 256; ++probe) {
                    int idx = s_ht[sl];
                    if (idx < 0) break;
                    if (s_pi[idx] == tk) {
                        atomicAdd(&s_cnt[idx], 1);
                        break;
                    }
                    sl = (sl + 1u) & 255u;
                }
            }
            if (tid < i) {
                uint32_t tk = ot_b[tid];
                uint32_t sl = (tk * 2654435761u) >> 24;
                for (int probe = 0; probe < 256; ++probe) {
                    int idx = s_ht[sl];
                    if (idx < 0) break;
                    if (s_pi[idx] == tk) {
                        atomicAdd(&s_cnt[idx], 1);
                        break;
                    }
                    sl = (sl + 1u) & 255u;
                }
            }
            __syncthreads();
            if (tid < n_cand) {
                int cnt = s_cnt[tid];
                float v = s_pv[tid];
                if (cnt > 0) {
                    v = (v > 0.0f) ? (v / rep_pen) : (v * rep_pen);
                    v -= (float)cnt * freq_pen + pres_pen;
                }
                s_pv[tid] = v;
            } else if (tid < 64) {
                s_pv[tid] = -1e30f;
                s_pi[tid] = 0xffffffffu;
            }
            __syncthreads();
            for (int k = 2; k <= 64; k <<= 1) {
                for (int j = k >> 1; j > 0; j >>= 1) {
                    if (tid < 64) {
                        int ixj = tid ^ j;
                        if (ixj > tid) {
                            bool desc = ((tid & k) == 0);
                            float a = s_pv[tid], c = s_pv[ixj];
                            uint32_t ia = s_pi[tid], ic = s_pi[ixj];
                            bool swp = desc ? (c > a || (c == a && ic < ia)) : (a > c || (a == c && ia < ic));
                            if (swp) {
                                s_pv[tid] = c; s_pv[ixj] = a;
                                s_pi[tid] = ic; s_pi[ixj] = ia;
                            }
                        }
                    }
                    __syncthreads();
                }
            }
            fv = s_pv;
            fi = s_pi;
        }
        if (tid < 32) {
            uint32_t d = (i < draft_k) ? dt_b[i] : 0u;
            int qn = (i < draft_k && eff_lev && qn_b) ? qn_b[i] : 0;
            const float* qp_r = qp_b + (size_t)i * kMaxTopK;
            const uint32_t* qi_r = qi_b + (size_t)i * kMaxTopK;
            bool stop = mg5090_df_verify_accept_row_warp(
                fv, fi, cand_stride, d, i, draft_k, eff_lev,
                qp_r, qi_r, qn, temp, top_p, top_k, min_p, seed,
                &ot_b[i], accepted, tid);
            if (tid == 0) s_stop = stop ? 1 : 0;
        }
        __syncthreads();
        if (s_stop) break;
    }
    if (tid == 0) {
        if (accepted > draft_k) accepted = draft_k;
        n_acc_out[bi] = accepted;
        n_emit_out[bi] = accepted + 1;
    }
    pdl_launch_dependents();
}

