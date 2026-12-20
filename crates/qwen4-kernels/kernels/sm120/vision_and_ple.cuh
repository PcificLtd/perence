#pragma once

extern "C" __global__ void fused_ple_engram_layer1_exact_4x2048(
    float* __restrict__ hc_streams,
    const float* __restrict__ ple_k,
    const float* __restrict__ ple_v,
    const __nv_bfloat16* __restrict__ norm_q_w,
    const __nv_bfloat16* __restrict__ norm_k_w,
    const __nv_bfloat16* __restrict__ norm_conv_w,
    const __nv_bfloat16* __restrict__ conv1d_w,
    float* __restrict__ conv_state,
    float eps,
    int B
) {
    if (B <= 0) return;

    const int s = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int s_base = s * 2048;

    __shared__ float s_red[2][8];
    __shared__ float s_scalar[2];

    const float inv_sqrt_2048 = rsqrtf(2048.0f);

    float s_st[8][9];
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int col0 = (tid << 2) + (p << 10);
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int ch = s_base + col0 + e;
            const int idx = (p << 2) + e;
            const float* st_ptr = conv_state + (size_t)ch * 9;
            #pragma unroll
            for (int r = 0; r < 9; ++r) s_st[idx][r] = st_ptr[r];
        }
    }

    for (int t = 0; t < B; ++t) {
        const size_t t_stream_base = (size_t)t * 8192 + s_base;
        const size_t t_v_base = (size_t)t * 2048;

        float4 qv4[2], kv4[2];
        float q_sq = 0.0f;
        float k_sq = 0.0f;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int col0 = (tid << 2) + (p << 10);
            const float4 qv = *reinterpret_cast<const float4*>(hc_streams + t_stream_base + col0);
            const float4 kv = *reinterpret_cast<const float4*>(ple_k + t_stream_base + col0);
            qv4[p] = qv;
            kv4[p] = kv;
            q_sq = fmaf(qv.x, qv.x, fmaf(qv.y, qv.y, fmaf(qv.z, qv.z, fmaf(qv.w, qv.w, q_sq))));
            k_sq = fmaf(kv.x, kv.x, fmaf(kv.y, kv.y, fmaf(kv.z, kv.z, fmaf(kv.w, kv.w, k_sq))));
        }

        const float q_ws = warp_reduce_sum(q_sq);
        const float k_ws = warp_reduce_sum(k_sq);
        if (lane == 0) {
            s_red[0][warp_id] = q_ws;
            s_red[1][warp_id] = k_ws;
        }
        __syncthreads();
        if (tid < 32) {
            const float tq = warp_reduce_sum((tid < 8) ? s_red[0][tid] : 0.0f);
            const float tk = warp_reduce_sum((tid < 8) ? s_red[1][tid] : 0.0f);
            if (tid == 0) {
                s_scalar[0] = rsqrtf(tq / 2048.0f + eps);
                s_scalar[1] = rsqrtf(tk / 2048.0f + eps);
            }
        }
        __syncthreads();
        const float inv_q = s_scalar[0];
        const float inv_k = s_scalar[1];

        float local_dot = 0.0f;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int ch0 = s_base + (tid << 2) + (p << 10);
            const uint2 nqr = *reinterpret_cast<const uint2*>(norm_q_w + ch0);
            const uint2 nkr = *reinterpret_cast<const uint2*>(norm_k_w + ch0);
            const __nv_bfloat162* nq2 = reinterpret_cast<const __nv_bfloat162*>(&nqr);
            const __nv_bfloat162* nk2 = reinterpret_cast<const __nv_bfloat162*>(&nkr);
            const float2 nq01 = __bfloat1622float2(nq2[0]);
            const float2 nq23 = __bfloat1622float2(nq2[1]);
            const float2 nk01 = __bfloat1622float2(nk2[0]);
            const float2 nk23 = __bfloat1622float2(nk2[1]);
            local_dot = fmaf(qv4[p].x * inv_q * (1.0f + nq01.x), kv4[p].x * inv_k * (1.0f + nk01.x), local_dot);
            local_dot = fmaf(qv4[p].y * inv_q * (1.0f + nq01.y), kv4[p].y * inv_k * (1.0f + nk01.y), local_dot);
            local_dot = fmaf(qv4[p].z * inv_q * (1.0f + nq23.x), kv4[p].z * inv_k * (1.0f + nk23.x), local_dot);
            local_dot = fmaf(qv4[p].w * inv_q * (1.0f + nq23.y), kv4[p].w * inv_k * (1.0f + nk23.y), local_dot);
        }

        const float dot_ws = warp_reduce_sum(local_dot);
        if (lane == 0) s_red[0][warp_id] = dot_ws;
        __syncthreads();
        if (tid < 32) {
            const float td = warp_reduce_sum((tid < 8) ? s_red[0][tid] : 0.0f);
            if (tid == 0) {
                const float g = td * inv_sqrt_2048;
                const float g_sign = (g > 0.0f) ? 1.0f : ((g < 0.0f) ? -1.0f : 0.0f);
                s_scalar[0] = sigmoid_f(sqrtf(fmaxf(fabsf(g), 1e-6f)) * g_sign);
            }
        }
        __syncthreads();
        const float gate = s_scalar[0];

        float gv_sq = 0.0f;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int col0 = (tid << 2) + (p << 10);
            const float4 vv = *reinterpret_cast<const float4*>(ple_v + t_v_base + col0);
            const float4 gv = make_float4(gate * vv.x, gate * vv.y, gate * vv.z, gate * vv.w);
            kv4[p] = gv;
            gv_sq = fmaf(gv.x, gv.x, fmaf(gv.y, gv.y, fmaf(gv.z, gv.z, fmaf(gv.w, gv.w, gv_sq))));
        }

        const float gv_ws = warp_reduce_sum(gv_sq);
        if (lane == 0) s_red[0][warp_id] = gv_ws;
        __syncthreads();
        if (tid < 32) {
            const float tgv = warp_reduce_sum((tid < 8) ? s_red[0][tid] : 0.0f);
            if (tid == 0) s_scalar[0] = rsqrtf(tgv / 2048.0f + eps);
        }
        __syncthreads();
        const float inv_gv = s_scalar[0];

        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int col0 = (tid << 2) + (p << 10);
            const int ch0 = s_base + col0;
            const uint2 ncr = *reinterpret_cast<const uint2*>(norm_conv_w + ch0);
            const __nv_bfloat162* nc2 = reinterpret_cast<const __nv_bfloat162*>(&ncr);
            const float2 nc01 = __bfloat1622float2(nc2[0]);
            const float2 nc23 = __bfloat1622float2(nc2[1]);
            const float gva[4] = { kv4[p].x, kv4[p].y, kv4[p].z, kv4[p].w };
            const float nca[4] = { nc01.x, nc01.y, nc23.x, nc23.y };
            const float qva[4] = { qv4[p].x, qv4[p].y, qv4[p].z, qv4[p].w };
            float outv[4];
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int ch = ch0 + e;
                const int idx = (p << 2) + e;
                const float gv_norm = gva[e] * inv_gv * (1.0f + nca[e]);
                const uint2 cw_raw = *reinterpret_cast<const uint2*>(conv1d_w + (size_t)ch * 4);
                const __nv_bfloat162* cw2 = reinterpret_cast<const __nv_bfloat162*>(&cw_raw);
                const float2 w01 = __bfloat1622float2(cw2[0]);
                const float2 w23 = __bfloat1622float2(cw2[1]);
                const float conv_raw = fmaf(
                    s_st[idx][0], w01.x,
                    fmaf(s_st[idx][3], w01.y, fmaf(s_st[idx][6], w23.x, gv_norm * w23.y))
                );
                #pragma unroll
                for (int r = 0; r < 8; ++r) s_st[idx][r] = s_st[idx][r + 1];
                s_st[idx][8] = gv_norm;
                outv[e] = qva[e] + gva[e] + silu_f(conv_raw);
            }
            *reinterpret_cast<float4*>(hc_streams + t_stream_base + col0) =
                make_float4(outv[0], outv[1], outv[2], outv[3]);
        }
    }

    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int col0 = (tid << 2) + (p << 10);
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int ch = s_base + col0 + e;
            const int idx = (p << 2) + e;
            float* st_ptr = conv_state + (size_t)ch * 9;
            #pragma unroll
            for (int r = 0; r < 9; ++r) st_ptr[r] = s_st[idx][r];
        }
    }
}

extern "C" __global__ void vit_add_bias_residual_f32(
    const float* __restrict__ src,
    const __nv_bfloat16* __restrict__ bias,
    const float* __restrict__ residual,
    float* __restrict__ dst,
    int M,
    int N_out
) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t)M * N_out;
    if (idx >= total) return;
    const int col = (int)(idx % (size_t)N_out);
    float v = src[idx] + __bfloat162float(bias[col]);
    if (residual != nullptr) {
        v += residual[idx];
    }
    dst[idx] = v;
}

extern "C" __global__ void dequant_fp8_engram_to_f32(
    const uint8_t* __restrict__ src_fp8,
    float* __restrict__ dst_f32,
    float weight_scale,
    int total
) {
    if (total <= 0) return;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    const int vec_count = total >> 4;
    const uint4* src_v = reinterpret_cast<const uint4*>(src_fp8);
    float4* dst_v = reinterpret_cast<float4*>(dst_f32);

    for (int i = tid; i < vec_count; i += stride) {
        const uint4 raw = ld_cs_u4(src_v + i);
        const uint16_t* pairs = reinterpret_cast<const uint16_t*>(&raw);
        const float2 f0 = fp8x2_to_f2(pairs[0]);
        const float2 f1 = fp8x2_to_f2(pairs[1]);
        const float2 f2 = fp8x2_to_f2(pairs[2]);
        const float2 f3 = fp8x2_to_f2(pairs[3]);
        const float2 f4 = fp8x2_to_f2(pairs[4]);
        const float2 f5 = fp8x2_to_f2(pairs[5]);
        const float2 f6 = fp8x2_to_f2(pairs[6]);
        const float2 f7 = fp8x2_to_f2(pairs[7]);
        const size_t base = (size_t)i << 2;
        dst_v[base]     = make_float4(f0.x * weight_scale, f0.y * weight_scale, f1.x * weight_scale, f1.y * weight_scale);
        dst_v[base + 1] = make_float4(f2.x * weight_scale, f2.y * weight_scale, f3.x * weight_scale, f3.y * weight_scale);
        dst_v[base + 2] = make_float4(f4.x * weight_scale, f4.y * weight_scale, f5.x * weight_scale, f5.y * weight_scale);
        dst_v[base + 3] = make_float4(f6.x * weight_scale, f6.y * weight_scale, f7.x * weight_scale, f7.y * weight_scale);
    }

    const int tail_start = vec_count << 4;
    for (int idx = tail_start + tid; idx < total; idx += stride) {
        const uint16_t pair = (uint16_t)src_fp8[idx];
        dst_f32[idx] = fp8x2_to_f2(pair).x * weight_scale;
    }
}

extern "C" __global__ void vit_bf16_absmax_scale_f32(
    const __nv_bfloat16* __restrict__ src,
    float* __restrict__ d_scale,
    int total
) {
    __shared__ float s_max[256];
    const int tid = threadIdx.x;
    const int gid = blockIdx.x * blockDim.x + tid;
    const int stride = gridDim.x * blockDim.x;
    float local_max = 0.0f;
    const int vec_n = total >> 3;
    const uint4* __restrict__ src_v = reinterpret_cast<const uint4*>(src);
    for (int vi = gid; vi < vec_n; vi += stride) {
        const uint4 pack = src_v[vi];
        const __nv_bfloat16* elems = reinterpret_cast<const __nv_bfloat16*>(&pack);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float v = fabsf(__bfloat162float(elems[j]));
            if (v > local_max) local_max = v;
        }
    }
    const int tail_start = vec_n << 3;
    for (int i = tail_start + gid; i < total; i += stride) {
        const float v = fabsf(__bfloat162float(src[i]));
        if (v > local_max) local_max = v;
    }
    s_max[tid] = local_max;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off && s_max[tid + off] > s_max[tid]) {
            s_max[tid] = s_max[tid + off];
        }
        __syncthreads();
    }
    if (tid == 0) {
        const float scale = fmaxf(s_max[0] / 448.0f, 1e-12f);
        atomicMax(reinterpret_cast<int*>(d_scale), __float_as_int(scale));
    }
}

extern "C" __global__ void vit_bf16_to_fp8_e4m3_tensor(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst_fp8,
    const float* __restrict__ d_scale,
    int total
) {
    const float inv_scale = 1.0f / fmaxf(*d_scale, 1e-12f);
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    const int vec_n = total >> 3;
    const uint4* __restrict__ src_v = reinterpret_cast<const uint4*>(src);
    uint2* __restrict__ dst_v = reinterpret_cast<uint2*>(dst_fp8);
    for (int vi = gid; vi < vec_n; vi += stride) {
        const uint4 pack = src_v[vi];
        const __nv_bfloat16* elems = reinterpret_cast<const __nv_bfloat16*>(&pack);
        uint8_t q[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float v = __bfloat162float(elems[j]) * inv_scale;
            const float clamped = fminf(fmaxf(v, -448.0f), 448.0f);
            q[j] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(clamped, __NV_SATFINITE, __NV_E4M3));
        }
        uint2 out_pack;
        out_pack.x = static_cast<uint32_t>(q[0]) | (static_cast<uint32_t>(q[1]) << 8)
            | (static_cast<uint32_t>(q[2]) << 16) | (static_cast<uint32_t>(q[3]) << 24);
        out_pack.y = static_cast<uint32_t>(q[4]) | (static_cast<uint32_t>(q[5]) << 8)
            | (static_cast<uint32_t>(q[6]) << 16) | (static_cast<uint32_t>(q[7]) << 24);
        dst_v[vi] = out_pack;
    }
    const int tail_start = vec_n << 3;
    for (int i = tail_start + gid; i < total; i += stride) {
        const float v = __bfloat162float(src[i]) * inv_scale;
        const float clamped = fminf(fmaxf(v, -448.0f), 448.0f);
        dst_fp8[i] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(clamped, __NV_SATFINITE, __NV_E4M3));
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void splice_ple_conv_state_after_reject_gpu(
    const float* __restrict__ ple_conv_pre,
    const float* ple_conv_post,
    float* ple_conv_live,
    int verify_b,
    int adv
) {
    pdl_wait_primary();

    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < 8192 && verify_b >= 2 && verify_b <= 8 && adv >= 1 && adv < verify_b) {
        const size_t base = (size_t)c * 9;
        const int keep_pre = 9 - adv;
        const int post_g0_off = 9 - verify_b;
        float out[9];
        #pragma unroll
        for (int k = 0; k < 9; ++k) {
            if (k < keep_pre) {
                out[k] = ple_conv_pre[base + adv + k];
            } else {
                out[k] = ple_conv_post[base + post_g0_off + (k - keep_pre)];
            }
        }
        #pragma unroll
        for (int k = 0; k < 9; ++k) {
            ple_conv_live[base + k] = out[k];
        }
    }

    pdl_launch_dependents();
}

extern "C" __global__ __launch_bounds__(128, 3) void vit_2d_rope_attn_tc_bf16_sm120(
    const __nv_bfloat16* __restrict__ qkv,
    const float* __restrict__ cos_tbl,
    const float* __restrict__ sin_tbl,
    const int32_t* __restrict__ cu_seqlens,
    __nv_bfloat16* __restrict__ attn_out,
    int num_imgs,
    int N
) {
    v9p_pdl_wait_primary();

    const int h = blockIdx.x;
    const int q_start = blockIdx.y * 64;
    if (h >= 16 || num_imgs <= 0 || q_start >= N) return;

    const int q_len = min(64, N - q_start);
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int tid_in_grp = lane & 3;
    const float scale = rsqrtf(72.0f);

    __shared__ __align__(16) __nv_bfloat16 s_q[64][80];
    __shared__ __align__(16) __nv_bfloat16 s_k[64][80];
    __shared__ __align__(16) __nv_bfloat16 s_v_T[72][66];
    __shared__ int32_t s_seg_start[64];
    __shared__ int32_t s_seg_end[64];
    __shared__ int32_t s_tile_range[2];

    if (tid < 64) {
        const int qt = q_start + tid;
        if (qt < N) {
            int lo = 0;
            int hi = num_imgs;
            while (lo + 1 < hi) {
                const int mid = (lo + hi) >> 1;
                if (cu_seqlens[mid] <= qt) lo = mid;
                else hi = mid;
            }
            s_seg_start[tid] = cu_seqlens[lo];
            s_seg_end[tid]   = cu_seqlens[lo + 1];
        } else {
            s_seg_start[tid] = N;
            s_seg_end[tid]   = 0;
        }
    }
    __syncthreads();

    if (warp_id == 0 && v9p_elect_one()) {
        int ts = N;
        int te = 0;
        #pragma unroll
        for (int i = 0; i < 64; ++i) {
            if (s_seg_start[i] < ts) ts = s_seg_start[i];
            if (s_seg_end[i] > te) te = s_seg_end[i];
        }
        s_tile_range[0] = ts;
        s_tile_range[1] = te;
    }

    for (int idx = tid; idx < 64 * 40; idx += 128) {
        const int ql = idx / 40;
        const int p  = idx - ql * 40;
        if (p < 36) {
            if (ql < q_len) {
                const int qt = q_start + ql;
                const __nv_bfloat16* qp = qkv + (size_t)qt * 3456 + h * 72;
                const float q0 = __bfloat162float(qp[p]);
                const float q1 = __bfloat162float(qp[p + 36]);
                const float c  = cos_tbl[(size_t)qt * 36 + p];
                const float s  = sin_tbl[(size_t)qt * 36 + p];
                s_q[ql][p]      = __float2bfloat16((q0 * c - q1 * s) * scale);
                s_q[ql][p + 36] = __float2bfloat16((q1 * c + q0 * s) * scale);
            } else {
                s_q[ql][p]      = __float2bfloat16(0.0f);
                s_q[ql][p + 36] = __float2bfloat16(0.0f);
            }
        } else {
            const int pad_d = 72 + (p - 36) * 2;
            s_q[ql][pad_d]     = __float2bfloat16(0.0f);
            s_q[ql][pad_d + 1] = __float2bfloat16(0.0f);
        }
    }
    __syncthreads();

    const int tile_start = s_tile_range[0];
    const int tile_end   = s_tile_range[1];
    const int r_lo_local = warp_id * 16 + group_id;
    const int r_hi_local = r_lo_local + 8;
    const int seg_s_lo = s_seg_start[r_lo_local];
    const int seg_e_lo = s_seg_end[r_lo_local];
    const int seg_s_hi = s_seg_start[r_hi_local];
    const int seg_e_hi = s_seg_end[r_hi_local];

    float m_lo = -3.402823466e+38f;
    float m_hi = -3.402823466e+38f;
    float l_lo = 0.0f;
    float l_hi = 0.0f;
    float o_acc[9][4];
    #pragma unroll
    for (int dt = 0; dt < 9; ++dt) {
        o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f; o_acc[dt][2] = 0.0f; o_acc[dt][3] = 0.0f;
    }

    for (int kb = tile_start; kb < tile_end; kb += 64) {
        const int tile_len = min(64, tile_end - kb);

        for (int idx = tid; idx < 64 * 40; idx += 128) {
            const int kl = idx / 40;
            const int p  = idx - kl * 40;
            if (p < 36) {
                if (kl < tile_len) {
                    const int kt = kb + kl;
                    const __nv_bfloat16* kp = qkv + (size_t)kt * 3456 + 1152 + h * 72;
                    const __nv_bfloat16* vp = qkv + (size_t)kt * 3456 + 2304 + h * 72;
                    const float k0 = __bfloat162float(kp[p]);
                    const float k1 = __bfloat162float(kp[p + 36]);
                    const float c  = cos_tbl[(size_t)kt * 36 + p];
                    const float s  = sin_tbl[(size_t)kt * 36 + p];
                    s_k[kl][p]      = __float2bfloat16(k0 * c - k1 * s);
                    s_k[kl][p + 36] = __float2bfloat16(k1 * c + k0 * s);
                    s_v_T[p][kl]      = vp[p];
                    s_v_T[p + 36][kl] = vp[p + 36];
                } else {
                    s_k[kl][p]      = __float2bfloat16(0.0f);
                    s_k[kl][p + 36] = __float2bfloat16(0.0f);
                    s_v_T[p][kl]      = __float2bfloat16(0.0f);
                    s_v_T[p + 36][kl] = __float2bfloat16(0.0f);
                }
            } else {
                const int pad_d = 72 + (p - 36) * 2;
                s_k[kl][pad_d]     = __float2bfloat16(0.0f);
                s_k[kl][pad_d + 1] = __float2bfloat16(0.0f);
            }
        }
        __syncthreads();

        float s_sc[8][4];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            s_sc[nt][0] = 0.0f; s_sc[nt][1] = 0.0f; s_sc[nt][2] = 0.0f; s_sc[nt][3] = 0.0f;
        }
        #pragma unroll
        for (int k0 = 0; k0 < 80; k0 += 16) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_q[r_lo_local][k0 + tid_in_grp * 2]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_q[r_hi_local][k0 + tid_in_grp * 2]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_q[r_lo_local][k0 + 8 + tid_in_grp * 2]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_q[r_hi_local][k0 + 8 + tid_in_grp * 2]);
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int kl = nt * 8 + group_id;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_k[kl][k0 + tid_in_grp * 2]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_k[kl][k0 + 8 + tid_in_grp * 2]);
                v9p_mma_m16n8k16_bf16(
                    a0, a1, a2, a3, b0, b1,
                    s_sc[nt][0], s_sc[nt][1], s_sc[nt][2], s_sc[nt][3]
                );
            }
        }

        float t_max_lo = -3.402823466e+38f;
        float t_max_hi = -3.402823466e+38f;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int c0 = nt * 8 + tid_in_grp * 2;
            const int c1 = c0 + 1;
            const int kt0 = kb + c0;
            const int kt1 = kb + c1;
            if (c0 >= tile_len || kt0 < seg_s_lo || kt0 >= seg_e_lo) s_sc[nt][0] = -3.402823466e+38f;
            if (c1 >= tile_len || kt1 < seg_s_lo || kt1 >= seg_e_lo) s_sc[nt][1] = -3.402823466e+38f;
            if (c0 >= tile_len || kt0 < seg_s_hi || kt0 >= seg_e_hi) s_sc[nt][2] = -3.402823466e+38f;
            if (c1 >= tile_len || kt1 < seg_s_hi || kt1 >= seg_e_hi) s_sc[nt][3] = -3.402823466e+38f;
            t_max_lo = fmaxf(t_max_lo, fmaxf(s_sc[nt][0], s_sc[nt][1]));
            t_max_hi = fmaxf(t_max_hi, fmaxf(s_sc[nt][2], s_sc[nt][3]));
        }
        t_max_lo = fmaxf(t_max_lo, __shfl_xor_sync(0xffffffffu, t_max_lo, 1));
        t_max_lo = fmaxf(t_max_lo, __shfl_xor_sync(0xffffffffu, t_max_lo, 2));
        t_max_hi = fmaxf(t_max_hi, __shfl_xor_sync(0xffffffffu, t_max_hi, 1));
        t_max_hi = fmaxf(t_max_hi, __shfl_xor_sync(0xffffffffu, t_max_hi, 2));

        const float new_m_lo = (t_max_lo > -1e37f) ? fmaxf(m_lo, t_max_lo) : m_lo;
        const float new_m_hi = (t_max_hi > -1e37f) ? fmaxf(m_hi, t_max_hi) : m_hi;
        const float exp_old_lo = (l_lo > 0.0f && t_max_lo > -1e37f) ? __expf(m_lo - new_m_lo) : 1.0f;
        const float exp_old_hi = (l_hi > 0.0f && t_max_hi > -1e37f) ? __expf(m_hi - new_m_hi) : 1.0f;

        if (l_lo > 0.0f && t_max_lo > -1e37f) {
            #pragma unroll
            for (int dt = 0; dt < 9; ++dt) {
                o_acc[dt][0] *= exp_old_lo;
                o_acc[dt][1] *= exp_old_lo;
            }
            l_lo *= exp_old_lo;
        }
        if (l_hi > 0.0f && t_max_hi > -1e37f) {
            #pragma unroll
            for (int dt = 0; dt < 9; ++dt) {
                o_acc[dt][2] *= exp_old_hi;
                o_acc[dt][3] *= exp_old_hi;
            }
            l_hi *= exp_old_hi;
        }

        float t_l_lo = 0.0f;
        float t_l_hi = 0.0f;
        uint32_t p_lo[8];
        uint32_t p_hi[8];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const float e0 = (s_sc[nt][0] > -1e37f) ? __expf(s_sc[nt][0] - new_m_lo) : 0.0f;
            const float e1 = (s_sc[nt][1] > -1e37f) ? __expf(s_sc[nt][1] - new_m_lo) : 0.0f;
            const float e2 = (s_sc[nt][2] > -1e37f) ? __expf(s_sc[nt][2] - new_m_hi) : 0.0f;
            const float e3 = (s_sc[nt][3] > -1e37f) ? __expf(s_sc[nt][3] - new_m_hi) : 0.0f;
            t_l_lo += e0 + e1;
            t_l_hi += e2 + e3;
            p_lo[nt] = v9p_pack_bf2_u32(__floats2bfloat162_rn(e0, e1));
            p_hi[nt] = v9p_pack_bf2_u32(__floats2bfloat162_rn(e2, e3));
        }
        t_l_lo += __shfl_xor_sync(0xffffffffu, t_l_lo, 1);
        t_l_lo += __shfl_xor_sync(0xffffffffu, t_l_lo, 2);
        t_l_hi += __shfl_xor_sync(0xffffffffu, t_l_hi, 1);
        t_l_hi += __shfl_xor_sync(0xffffffffu, t_l_hi, 2);
        l_lo += t_l_lo;
        l_hi += t_l_hi;
        m_lo = new_m_lo;
        m_hi = new_m_hi;

        #pragma unroll
        for (int kp = 0; kp < 4; ++kp) {
            const int kl_base = kp * 16;
            const uint32_t a0 = p_lo[kp * 2];
            const uint32_t a1 = p_hi[kp * 2];
            const uint32_t a2 = p_lo[kp * 2 + 1];
            const uint32_t a3 = p_hi[kp * 2 + 1];
            #pragma unroll
            for (int dt = 0; dt < 9; ++dt) {
                const int dc = dt * 8 + group_id;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_v_T[dc][kl_base + tid_in_grp * 2]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_v_T[dc][kl_base + 8 + tid_in_grp * 2]);
                v9p_mma_m16n8k16_bf16(
                    a0, a1, a2, a3, b0, b1,
                    o_acc[dt][0], o_acc[dt][1], o_acc[dt][2], o_acc[dt][3]
                );
            }
        }
        __syncthreads();
    }

    const float inv_l_lo = 1.0f / fmaxf(l_lo, 1e-6f);
    const float inv_l_hi = 1.0f / fmaxf(l_hi, 1e-6f);
    const int q_lo = q_start + r_lo_local;
    const int q_hi = q_start + r_hi_local;

    #pragma unroll
    for (int dt = 0; dt < 9; ++dt) {
        const int c0 = dt * 8 + tid_in_grp * 2;
        if (q_lo < N) {
            *reinterpret_cast<__nv_bfloat162*>(
                attn_out + (size_t)q_lo * 1152 + h * 72 + c0
            ) = __floats2bfloat162_rn(o_acc[dt][0] * inv_l_lo, o_acc[dt][1] * inv_l_lo);
        }
        if (q_hi < N) {
            *reinterpret_cast<__nv_bfloat162*>(
                attn_out + (size_t)q_hi * 1152 + h * 72 + c0
            ) = __floats2bfloat162_rn(o_acc[dt][2] * inv_l_hi, o_acc[dt][3] * inv_l_hi);
        }
    }

    v9p_pdl_launch_dependents();
}

extern "C" __global__ __launch_bounds__(256, 4) void ple_engram_layer1_prep_gate_prefill_sm120(
    const float* __restrict__ hc_streams,
    const float* __restrict__ ple_k,
    const float* __restrict__ ple_v,
    const __nv_bfloat16* __restrict__ norm_q_w,
    const __nv_bfloat16* __restrict__ norm_k_w,
    float* __restrict__ gate_inv_out,
    float eps,
    int B,
    int unused_flags
) {
    v9p_pdl_wait_primary();
    (void)unused_flags;

    const int s = blockIdx.x;
    const int t = blockIdx.y;
    if (s >= 4 || t >= B) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int s_base = s * 2048;
    const size_t t_s_base = (size_t)t * 8192 + s_base;
    const size_t t_v_base = (size_t)t * 2048;

    __shared__ float s_red[2][8];
    __shared__ float s_scalar[2];

    float q[8], k[8];
    float q_sq = 0.0f;
    float k_sq = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int col = tid + j * 256;
        const float qv = hc_streams[t_s_base + col];
        const float kv = ple_k[t_s_base + col];
        q[j] = qv;
        k[j] = kv;
        q_sq = fmaf(qv, qv, q_sq);
        k_sq = fmaf(kv, kv, k_sq);
    }

    const float q_ws = v9p_warp_reduce_sum(q_sq);
    const float k_ws = v9p_warp_reduce_sum(k_sq);
    if (lane == 0) {
        s_red[0][warp_id] = q_ws;
        s_red[1][warp_id] = k_ws;
    }
    __syncthreads();
    if (tid < 32) {
        const float tq = v9p_warp_reduce_sum((tid < 8) ? s_red[0][tid] : 0.0f);
        const float tk = v9p_warp_reduce_sum((tid < 8) ? s_red[1][tid] : 0.0f);
        if (tid == 0) {
            s_scalar[0] = rsqrtf(tq / 2048.0f + eps);
            s_scalar[1] = rsqrtf(tk / 2048.0f + eps);
        }
    }
    __syncthreads();
    const float inv_q = s_scalar[0];
    const float inv_k = s_scalar[1];

    float local_dot = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int ch = s_base + tid + j * 256;
        const float qn = q[j] * inv_q * (1.0f + __bfloat162float(norm_q_w[ch]));
        const float kn = k[j] * inv_k * (1.0f + __bfloat162float(norm_k_w[ch]));
        local_dot = fmaf(qn, kn, local_dot);
    }
    const float dot_ws = v9p_warp_reduce_sum(local_dot);
    if (lane == 0) s_red[0][warp_id] = dot_ws;
    __syncthreads();
    if (tid < 32) {
        const float td = v9p_warp_reduce_sum((tid < 8) ? s_red[0][tid] : 0.0f);
        if (tid == 0) {
            const float g = td * rsqrtf(2048.0f);
            const float g_sign = (g > 0.0f) ? 1.0f : ((g < 0.0f) ? -1.0f : 0.0f);
            s_scalar[0] = v9p_sigmoid_f(sqrtf(fmaxf(fabsf(g), 1e-6f)) * g_sign);
        }
    }
    __syncthreads();
    const float gate = s_scalar[0];

    float gv_sq = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int col = tid + j * 256;
        const float gv = gate * ple_v[t_v_base + col];
        gv_sq = fmaf(gv, gv, gv_sq);
    }
    const float gv_ws = v9p_warp_reduce_sum(gv_sq);
    if (lane == 0) s_red[0][warp_id] = gv_ws;
    __syncthreads();
    if (tid < 32) {
        const float tgv = v9p_warp_reduce_sum((tid < 8) ? s_red[0][tid] : 0.0f);
        if (tid == 0) {
            const size_t out_off = ((size_t)t * 4 + s) * 2;
            gate_inv_out[out_off]     = gate;
            gate_inv_out[out_off + 1] = rsqrtf(tgv / 2048.0f + eps);
        }
    }

    v9p_pdl_launch_dependents();
}

extern "C" __global__ __launch_bounds__(256, 4) void ple_engram_layer1_prefill_2d_sm120(
    float* __restrict__ hc_streams,
    const float* __restrict__ ple_v,
    const float* __restrict__ gate_inv,
    const __nv_bfloat16* __restrict__ norm_conv_w,
    const __nv_bfloat16* __restrict__ conv1d_w,
    const float* __restrict__ conv_state,
    int B
) {
    v9p_pdl_wait_primary();

    const int ch = blockIdx.x * 256 + threadIdx.x;
    const int t = blockIdx.y;
    if (ch >= 8192 || t >= B) return;

    const int s = ch >> 11;
    const int col = ch & 2047;
    const float nw = 1.0f + __bfloat162float(norm_conv_w[ch]);

    const uint2 cw_raw = *reinterpret_cast<const uint2*>(conv1d_w + (size_t)ch * 4);
    const __nv_bfloat162* cw2 = reinterpret_cast<const __nv_bfloat162*>(&cw_raw);
    const float2 w01 = __bfloat1622float2(cw2[0]);
    const float2 w23 = __bfloat1622float2(cw2[1]);

    const size_t st_off = (size_t)ch * 9;

    const float tap_m9 = (t >= 9)
        ? ((gate_inv[((size_t)(t - 9) * 4 + s) * 2] * ple_v[(size_t)(t - 9) * 2048 + col])
            * gate_inv[((size_t)(t - 9) * 4 + s) * 2 + 1] * nw)
        : conv_state[st_off + t];
    const float tap_m6 = (t >= 6)
        ? ((gate_inv[((size_t)(t - 6) * 4 + s) * 2] * ple_v[(size_t)(t - 6) * 2048 + col])
            * gate_inv[((size_t)(t - 6) * 4 + s) * 2 + 1] * nw)
        : conv_state[st_off + t + 3];
    const float tap_m3 = (t >= 3)
        ? ((gate_inv[((size_t)(t - 3) * 4 + s) * 2] * ple_v[(size_t)(t - 3) * 2048 + col])
            * gate_inv[((size_t)(t - 3) * 4 + s) * 2 + 1] * nw)
        : conv_state[st_off + t + 6];

    const size_t cur_gi = ((size_t)t * 4 + s) * 2;
    const float gv_val = gate_inv[cur_gi] * ple_v[(size_t)t * 2048 + col];
    const float gv_norm = gv_val * gate_inv[cur_gi + 1] * nw;

    const float conv_raw = fmaf(tap_m9, w01.x, fmaf(tap_m6, w01.y, fmaf(tap_m3, w23.x, gv_norm * w23.y)));
    hc_streams[(size_t)t * 8192 + ch] += gv_val + v9p_silu_f(conv_raw);

    v9p_pdl_launch_dependents();
}

extern "C" __global__ __launch_bounds__(256, 4) void ple_engram_layer1_update_conv_sm120(
    const float* __restrict__ ple_v,
    const float* __restrict__ gate_inv,
    const __nv_bfloat16* __restrict__ norm_conv_w,
    float* __restrict__ conv_state,
    int B
) {
    v9p_pdl_wait_primary();

    const int ch = blockIdx.x * 256 + threadIdx.x;
    if (ch >= 8192 || B <= 0) return;

    const int s = ch >> 11;
    const int col = ch & 2047;
    const float nw = 1.0f + __bfloat162float(norm_conv_w[ch]);

    float* st_ptr = conv_state + (size_t)ch * 9;
    float old_st[9];
    #pragma unroll
    for (int r = 0; r < 9; ++r) {
        old_st[r] = st_ptr[r];
    }

    #pragma unroll
    for (int r = 0; r < 9; ++r) {
        const int tau = B - 9 + r;
        if (tau >= 0) {
            const size_t gi = ((size_t)tau * 4 + s) * 2;
            st_ptr[r] = (gate_inv[gi] * ple_v[(size_t)tau * 2048 + col]) * gate_inv[gi + 1] * nw;
        } else {
            st_ptr[r] = old_st[r + B];
        }
    }

    v9p_pdl_launch_dependents();
}

extern "C" __global__ __launch_bounds__(128, 8) void vit_pos_embed_interp_bf16_sm120(
    const __nv_bfloat16* __restrict__ pos_embed_bf16,
    const int32_t* __restrict__ grid_thw,
    const int32_t* __restrict__ img_patch_offsets,
    const __nv_bfloat16* __restrict__ patch_bias_bf16,
    __nv_bfloat16* __restrict__ hidden_bf16,
    int num_imgs,
    int N,
    int add_inplace
) {
    v9p_pdl_wait_primary();

    const int patch_idx = blockIdx.x;
    if (patch_idx >= N || num_imgs <= 0) return;

    int lo = 0;
    int hi = num_imgs;
    while (lo + 1 < hi) {
        const int mid = (lo + hi) >> 1;
        if (img_patch_offsets[mid] <= patch_idx) lo = mid;
        else hi = mid;
    }
    const int h = grid_thw[lo * 3 + 1];
    const int w = grid_thw[lo * 3 + 2];
    const int local_idx = patch_idx - img_patch_offsets[lo];
    const int sp_idx = local_idx % (h * w);

    const int blocks_w = w >> 1;
    const int block_idx = sp_idx >> 2;
    const int in_block = sp_idx & 3;
    const int bh = block_idx / blocks_w;
    const int bw = block_idx - bh * blocks_w;
    const int iy = (bh << 1) + (in_block >> 1);
    const int ix = (bw << 1) + (in_block & 1);

    const float pos_h = (h > 1) ? ((float)iy * 47.0f / (float)(h - 1)) : 0.0f;
    const int hf = min((int)floorf(pos_h), 47);
    const int hc = min(hf + 1, 47);
    const float dh = pos_h - (float)hf;

    const float pos_w = (w > 1) ? ((float)ix * 47.0f / (float)(w - 1)) : 0.0f;
    const int wf = min((int)floorf(pos_w), 47);
    const int wc = min(wf + 1, 47);
    const float dw = pos_w - (float)wf;

    const float w00 = (1.0f - dh) * (1.0f - dw);
    const float w01 = (1.0f - dh) * dw;
    const float w10 = dh * (1.0f - dw);
    const float w11 = dh * dw;

    const size_t off00 = (size_t)(hf * 48 + wf) * 1152;
    const size_t off01 = (size_t)(hf * 48 + wc) * 1152;
    const size_t off10 = (size_t)(hc * 48 + wf) * 1152;
    const size_t off11 = (size_t)(hc * 48 + wc) * 1152;
    __nv_bfloat16* dst_row = hidden_bf16 + (size_t)patch_idx * 1152;

    for (int v = threadIdx.x; v < 144; v += 128) {
        const int d = v << 3;
        const uint4 r00 = *reinterpret_cast<const uint4*>(pos_embed_bf16 + off00 + d);
        const uint4 r01 = *reinterpret_cast<const uint4*>(pos_embed_bf16 + off01 + d);
        const uint4 r10 = *reinterpret_cast<const uint4*>(pos_embed_bf16 + off10 + d);
        const uint4 r11 = *reinterpret_cast<const uint4*>(pos_embed_bf16 + off11 + d);
        const __nv_bfloat162* b00 = reinterpret_cast<const __nv_bfloat162*>(&r00);
        const __nv_bfloat162* b01 = reinterpret_cast<const __nv_bfloat162*>(&r01);
        const __nv_bfloat162* b10 = reinterpret_cast<const __nv_bfloat162*>(&r10);
        const __nv_bfloat162* b11 = reinterpret_cast<const __nv_bfloat162*>(&r11);

        uint4 bias_r = make_uint4(0u, 0u, 0u, 0u);
        uint4 prev_r = make_uint4(0u, 0u, 0u, 0u);
        if (patch_bias_bf16 != nullptr) {
            bias_r = *reinterpret_cast<const uint4*>(patch_bias_bf16 + d);
        }
        if (add_inplace != 0) {
            prev_r = *reinterpret_cast<const uint4*>(dst_row + d);
        }
        const __nv_bfloat162* bb = reinterpret_cast<const __nv_bfloat162*>(&bias_r);
        const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&prev_r);

        __nv_bfloat162 out2[4];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 f00 = __bfloat1622float2(b00[p]);
            const float2 f01 = __bfloat1622float2(b01[p]);
            const float2 f10 = __bfloat1622float2(b10[p]);
            const float2 f11 = __bfloat1622float2(b11[p]);
            float vx = fmaf(w00, f00.x, fmaf(w01, f01.x, fmaf(w10, f10.x, w11 * f11.x)));
            float vy = fmaf(w00, f00.y, fmaf(w01, f01.y, fmaf(w10, f10.y, w11 * f11.y)));
            if (patch_bias_bf16 != nullptr) {
                const float2 fb = __bfloat1622float2(bb[p]);
                vx += fb.x;
                vy += fb.y;
            }
            if (add_inplace != 0) {
                const float2 fp = __bfloat1622float2(bp[p]);
                vx += fp.x;
                vy += fp.y;
            }
            out2[p] = __floats2bfloat162_rn(vx, vy);
        }
        *reinterpret_cast<uint4*>(dst_row + d) = *reinterpret_cast<const uint4*>(out2);
    }

    v9p_pdl_launch_dependents();
}

extern "C" __global__ __launch_bounds__(256, 4) void vit_residual_add_ln_bf16_sm120(
    const __nv_bfloat16* __restrict__ src,
    const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ residual,
    __nv_bfloat16* __restrict__ residual_out,
    const __nv_bfloat16* __restrict__ ln_w,
    const __nv_bfloat16* __restrict__ ln_b,
    __nv_bfloat16* __restrict__ ln_out,
    int N,
    int D,
    float eps
) {
    v9p_pdl_wait_primary();

    const int row = blockIdx.x;
    if (row >= N || D <= 0) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_red[8];
    __shared__ float s_stat[2];

    const size_t row_off = (size_t)row * D;
    const __nv_bfloat16* src_row = src + row_off;
    const __nv_bfloat16* res_row = (residual != nullptr) ? (residual + row_off) : nullptr;
    __nv_bfloat16* res_out_row = (residual_out != nullptr) ? (residual_out + row_off) : nullptr;
    __nv_bfloat16* out_row = ln_out + row_off;

    if ((D & 7) == 0 && D <= 2048) {
        const int num_vec = D >> 3;
        float vals[8];
        float local_sum = 0.0f;
        const bool active = (tid < num_vec);
        const int d = tid << 3;

        if (active) {
            const uint4 sr = *reinterpret_cast<const uint4*>(src_row + d);
            const __nv_bfloat162* sb = reinterpret_cast<const __nv_bfloat162*>(&sr);
            uint4 br = (bias != nullptr) ? *reinterpret_cast<const uint4*>(bias + d) : make_uint4(0u, 0u, 0u, 0u);
            uint4 rr = (res_row != nullptr) ? *reinterpret_cast<const uint4*>(res_row + d) : make_uint4(0u, 0u, 0u, 0u);
            const __nv_bfloat162* bb = reinterpret_cast<const __nv_bfloat162*>(&br);
            const __nv_bfloat162* rb = reinterpret_cast<const __nv_bfloat162*>(&rr);
            __nv_bfloat162 rout[4];
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float2 fv = __bfloat1622float2(sb[p]);
                if (bias != nullptr) {
                    const float2 fb = __bfloat1622float2(bb[p]);
                    fv.x += fb.x; fv.y += fb.y;
                }
                if (res_row != nullptr) {
                    const float2 fr = __bfloat1622float2(rb[p]);
                    fv.x += fr.x; fv.y += fr.y;
                }
                vals[p * 2]     = fv.x;
                vals[p * 2 + 1] = fv.y;
                local_sum += fv.x + fv.y;
                if (res_out_row != nullptr) {
                    rout[p] = __floats2bfloat162_rn(fv.x, fv.y);
                }
            }
            if (res_out_row != nullptr) {
                *reinterpret_cast<uint4*>(res_out_row + d) = *reinterpret_cast<const uint4*>(rout);
            }
        }

        const float ws = v9p_warp_reduce_sum(local_sum);
        if (lane == 0) s_red[warp_id] = ws;
        __syncthreads();
        if (tid < 32) {
            const float tot = v9p_warp_reduce_sum((tid < 8) ? s_red[tid] : 0.0f);
            if (tid == 0) s_stat[0] = tot / (float)D;
        }
        __syncthreads();
        const float mean = s_stat[0];

        float local_var = 0.0f;
        if (active) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float diff = vals[i] - mean;
                local_var = fmaf(diff, diff, local_var);
            }
        }
        const float wv = v9p_warp_reduce_sum(local_var);
        if (lane == 0) s_red[warp_id] = wv;
        __syncthreads();
        if (tid < 32) {
            const float tot = v9p_warp_reduce_sum((tid < 8) ? s_red[tid] : 0.0f);
            if (tid == 0) s_stat[1] = rsqrtf(tot / (float)D + eps);
        }
        __syncthreads();
        const float inv = s_stat[1];

        if (active) {
            const uint4 wr = *reinterpret_cast<const uint4*>(ln_w + d);
            const uint4 lbr = *reinterpret_cast<const uint4*>(ln_b + d);
            const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wr);
            const __nv_bfloat162* lbb = reinterpret_cast<const __nv_bfloat162*>(&lbr);
            __nv_bfloat162 out2[4];
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 fw = __bfloat1622float2(wb[p]);
                const float2 flb = __bfloat1622float2(lbb[p]);
                const float y0 = fmaf((vals[p * 2] - mean) * inv, fw.x, flb.x);
                const float y1 = fmaf((vals[p * 2 + 1] - mean) * inv, fw.y, flb.y);
                out2[p] = __floats2bfloat162_rn(y0, y1);
            }
            *reinterpret_cast<uint4*>(out_row + d) = *reinterpret_cast<const uint4*>(out2);
        }
    } else {
        float local_sum = 0.0f;
        for (int i = tid; i < D; i += 256) {
            float v = __bfloat162float(src_row[i]);
            if (bias != nullptr) v += __bfloat162float(bias[i]);
            if (res_row != nullptr) v += __bfloat162float(res_row[i]);
            if (res_out_row != nullptr) res_out_row[i] = __float2bfloat16(v);
            local_sum += v;
        }
        const float ws = v9p_warp_reduce_sum(local_sum);
        if (lane == 0) s_red[warp_id] = ws;
        __syncthreads();
        if (tid < 32) {
            const float tot = v9p_warp_reduce_sum((tid < 8) ? s_red[tid] : 0.0f);
            if (tid == 0) s_stat[0] = tot / (float)D;
        }
        __syncthreads();
        const float mean = s_stat[0];

        float local_var = 0.0f;
        for (int i = tid; i < D; i += 256) {
            float v;
            if (res_out_row != nullptr) {
                v = __bfloat162float(res_out_row[i]);
            } else {
                v = __bfloat162float(src_row[i]);
                if (bias != nullptr) v += __bfloat162float(bias[i]);
                if (res_row != nullptr) v += __bfloat162float(res_row[i]);
            }
            const float diff = v - mean;
            local_var = fmaf(diff, diff, local_var);
        }
        const float wv = v9p_warp_reduce_sum(local_var);
        if (lane == 0) s_red[warp_id] = wv;
        __syncthreads();
        if (tid < 32) {
            const float tot = v9p_warp_reduce_sum((tid < 8) ? s_red[tid] : 0.0f);
            if (tid == 0) s_stat[1] = rsqrtf(tot / (float)D + eps);
        }
        __syncthreads();
        const float inv = s_stat[1];

        for (int i = tid; i < D; i += 256) {
            float v;
            if (res_out_row != nullptr) {
                v = __bfloat162float(res_out_row[i]);
            } else {
                v = __bfloat162float(src_row[i]);
                if (bias != nullptr) v += __bfloat162float(bias[i]);
                if (res_row != nullptr) v += __bfloat162float(res_row[i]);
            }
            const float y = fmaf((v - mean) * inv, __bfloat162float(ln_w[i]), __bfloat162float(ln_b[i]));
            out_row[i] = __float2bfloat16(y);
        }
    }

    v9p_pdl_launch_dependents();
}

extern "C" __global__ __launch_bounds__(256, 4) void vit_bias_gelu_bf16_sm120(
    const __nv_bfloat16* __restrict__ src,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ dst,
    int M,
    int N_out,
    int use_tanh
) {
    v9p_pdl_wait_primary();

    if (M <= 0 || N_out <= 0) return;

    const size_t stride = (size_t)gridDim.x * blockDim.x;
    const size_t start = (size_t)blockIdx.x * blockDim.x + threadIdx.x;

    if ((N_out & 7) == 0) {
        const size_t n_vec = (size_t)(N_out >> 3);
        const size_t total_vec = (size_t)M * n_vec;
        for (size_t v = start; v < total_vec; v += stride) {
            const int col8 = (int)(v % n_vec) << 3;
            const uint4 sr = *reinterpret_cast<const uint4*>(src + (v << 3));
            const uint4 br = *reinterpret_cast<const uint4*>(bias + col8);
            const __nv_bfloat162* sb = reinterpret_cast<const __nv_bfloat162*>(&sr);
            const __nv_bfloat162* bb = reinterpret_cast<const __nv_bfloat162*>(&br);
            __nv_bfloat162 out2[4];
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 fs = __bfloat1622float2(sb[p]);
                const float2 fb = __bfloat1622float2(bb[p]);
                const float x0 = fs.x + fb.x;
                const float x1 = fs.y + fb.y;
                float y0, y1;
                if (use_tanh != 0) {
                    const float i0 = 0.7978845608028654f * fmaf(0.044715f, x0 * x0 * x0, x0);
                    const float i1 = 0.7978845608028654f * fmaf(0.044715f, x1 * x1 * x1, x1);
                    y0 = 0.5f * x0 * (1.0f + tanhf(i0));
                    y1 = 0.5f * x1 * (1.0f + tanhf(i1));
                } else {
                    y0 = 0.5f * x0 * (1.0f + erff(x0 * 0.7071067811865475f));
                    y1 = 0.5f * x1 * (1.0f + erff(x1 * 0.7071067811865475f));
                }
                out2[p] = __floats2bfloat162_rn(y0, y1);
            }
            *reinterpret_cast<uint4*>(dst + (v << 3)) = *reinterpret_cast<const uint4*>(out2);
        }
    } else {
        const size_t total = (size_t)M * (size_t)N_out;
        for (size_t idx = start; idx < total; idx += stride) {
            const int col = (int)(idx % (size_t)N_out);
            const float x = __bfloat162float(src[idx]) + __bfloat162float(bias[col]);
            float y;
            if (use_tanh != 0) {
                const float inner = 0.7978845608028654f * fmaf(0.044715f, x * x * x, x);
                y = 0.5f * x * (1.0f + tanhf(inner));
            } else {
                y = 0.5f * x * (1.0f + erff(x * 0.7071067811865475f));
            }
            dst[idx] = __float2bfloat16(y);
        }
    }

    v9p_pdl_launch_dependents();
}

extern "C" __global__ __launch_bounds__(256, 4) void fused_ple_engram_layer1_multi_slot_v14_sm120(
    float* __restrict__ hc_streams,
    const float* __restrict__ k_proj,
    const float* __restrict__ v_proj,
    const __nv_bfloat16* __restrict__ norm_query,
    const __nv_bfloat16* __restrict__ norm_key,
    const __nv_bfloat16* __restrict__ norm_conv,
    const __nv_bfloat16* __restrict__ conv_w,
    const uint64_t* __restrict__ conv_state_ptrs,
    float eps,
    int C
) {
    const int row = blockIdx.y;
    if (row >= C) return;

    const int s = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int s_base = s * 2048;

    __shared__ float s_red[2][8];
    __shared__ float s_scalar[2];

    const float inv_sqrt_2048 = rsqrtf(2048.0f);

    pdl_wait_primary();

    float* hc = hc_streams + (size_t)row * 8192 + s_base;
    const float* kp = k_proj + (size_t)row * 8192 + s_base;
    const float* vp = v_proj + (size_t)row * 2048;
    float* conv_state = reinterpret_cast<float*>(conv_state_ptrs[row]);

    float q[8], k[8];
    float q_sq = 0.0f;
    float k_sq = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int col = tid + j * 256;
        const float qv = hc[col];
        const float kv = kp[col];
        q[j] = qv;
        k[j] = kv;
        q_sq = fmaf(qv, qv, q_sq);
        k_sq = fmaf(kv, kv, k_sq);
    }

    const float q_ws = warp_reduce_sum(q_sq);
    const float k_ws = warp_reduce_sum(k_sq);
    if (lane == 0) {
        s_red[0][warp_id] = q_ws;
        s_red[1][warp_id] = k_ws;
    }
    __syncthreads();
    if (tid < 32) {
        const float tq = warp_reduce_sum((tid < 8) ? s_red[0][tid] : 0.0f);
        const float tk = warp_reduce_sum((tid < 8) ? s_red[1][tid] : 0.0f);
        if (tid == 0) {
            s_scalar[0] = rsqrtf(tq / 2048.0f + eps);
            s_scalar[1] = rsqrtf(tk / 2048.0f + eps);
        }
    }
    __syncthreads();
    const float inv_q = s_scalar[0];
    const float inv_k = s_scalar[1];

    float local_dot = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int ch = s_base + tid + j * 256;
        const float qn = q[j] * inv_q * (1.0f + __bfloat162float(norm_query[ch]));
        const float kn = k[j] * inv_k * (1.0f + __bfloat162float(norm_key[ch]));
        local_dot = fmaf(qn, kn, local_dot);
    }

    const float dot_ws = warp_reduce_sum(local_dot);
    if (lane == 0) s_red[0][warp_id] = dot_ws;
    __syncthreads();
    if (tid < 32) {
        const float td = warp_reduce_sum((tid < 8) ? s_red[0][tid] : 0.0f);
        if (tid == 0) {
            const float g = td * inv_sqrt_2048;
            const float g_sign = (g > 0.0f) ? 1.0f : ((g < 0.0f) ? -1.0f : 0.0f);
            s_scalar[0] = sigmoid_f(sqrtf(fmaxf(fabsf(g), 1e-6f)) * g_sign);
        }
    }
    __syncthreads();
    const float gate = s_scalar[0];

    float gv_sq = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int col = tid + j * 256;
        const float gv = gate * vp[col];
        k[j] = gv;
        gv_sq = fmaf(gv, gv, gv_sq);
    }

    const float gv_ws = warp_reduce_sum(gv_sq);
    if (lane == 0) s_red[0][warp_id] = gv_ws;
    __syncthreads();
    if (tid < 32) {
        const float tgv = warp_reduce_sum((tid < 8) ? s_red[0][tid] : 0.0f);
        if (tid == 0) s_scalar[0] = rsqrtf(tgv / 2048.0f + eps);
    }
    __syncthreads();
    const float inv_gv = s_scalar[0];

    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int col = tid + j * 256;
        const int ch = s_base + col;
        const float gv_val = k[j];
        const float gv_norm = gv_val * inv_gv * (1.0f + __bfloat162float(norm_conv[ch]));

        const uint2 cw_raw = *reinterpret_cast<const uint2*>(conv_w + (size_t)ch * 4);
        const __nv_bfloat162* cw2 = reinterpret_cast<const __nv_bfloat162*>(&cw_raw);
        const float2 w01 = __bfloat1622float2(cw2[0]);
        const float2 w23 = __bfloat1622float2(cw2[1]);

        float* st_ptr = conv_state + (size_t)ch * 9;
        const float s0 = st_ptr[0];
        const float s1 = st_ptr[1];
        const float s2 = st_ptr[2];
        const float s3 = st_ptr[3];
        const float s4 = st_ptr[4];
        const float s5 = st_ptr[5];
        const float s6 = st_ptr[6];
        const float s7 = st_ptr[7];
        const float s8 = st_ptr[8];

        const float conv_raw = fmaf(s0, w01.x, fmaf(s3, w01.y, fmaf(s6, w23.x, gv_norm * w23.y)));

        st_ptr[0] = s1;
        st_ptr[1] = s2;
        st_ptr[2] = s3;
        st_ptr[3] = s4;
        st_ptr[4] = s5;
        st_ptr[5] = s6;
        st_ptr[6] = s7;
        st_ptr[7] = s8;
        st_ptr[8] = gv_norm;

        hc[col] = q[j] + gv_val + silu_f(conv_raw);
    }

    pdl_launch_dependents();
}

extern "C" __global__ __launch_bounds__(256, 4) void ple_engram_layer1_verify_multi_slot_v25_sm120(
    float* __restrict__ hc_streams,
    const float* __restrict__ k_proj,
    const float* __restrict__ v_proj,
    const __nv_bfloat16* __restrict__ norm_query,
    const __nv_bfloat16* __restrict__ norm_key,
    const __nv_bfloat16* __restrict__ norm_conv,
    const __nv_bfloat16* __restrict__ conv_w,
    const uint64_t* __restrict__ conv_state_ptrs,
    float* __restrict__ conv_history_out,
    float eps,
    int C,
    int K
) {
    const int s = blockIdx.x;
    const int c = blockIdx.y;
    if (s >= 4 || c >= C || c >= V25_MAX_SLOTS || K < 1 || K > V25_MAX_K) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int s_base = s * 2048;

    __shared__ float s_red[2][8];
    __shared__ float s_scalar[2];

    const float inv_sqrt_2048 = rsqrtf(2048.0f);

    pdl_wait_primary();

    const float* conv_state = reinterpret_cast<const float*>(conv_state_ptrs[c]);
    float* hist = conv_history_out + (size_t)c * (K + 9) * 8192 + s_base;

    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int col = tid + j * 256;
        const float* st_ptr = conv_state + (size_t)(s_base + col) * 9;
        #pragma unroll
        for (int i = 0; i < 9; ++i) {
            hist[(size_t)i * 8192 + col] = st_ptr[i];
        }
    }

    for (int k = 0; k < K; ++k) {
        const size_t row = (size_t)c * K + k;
        float* hc = hc_streams + (size_t)row * 8192 + s_base;
        const float* kp = k_proj + (size_t)row * 8192 + s_base;
        const float* vp = v_proj + (size_t)row * 2048;

        float q[8], kv[8];
        float q_sq = 0.0f;
        float k_sq = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int col = tid + j * 256;
            const float qv = hc[col];
            const float kvv = kp[col];
            q[j] = qv;
            kv[j] = kvv;
            q_sq = fmaf(qv, qv, q_sq);
            k_sq = fmaf(kvv, kvv, k_sq);
        }

        const float q_ws = warp_reduce_sum(q_sq);
        const float k_ws = warp_reduce_sum(k_sq);
        if (lane == 0) {
            s_red[0][warp_id] = q_ws;
            s_red[1][warp_id] = k_ws;
        }
        __syncthreads();
        if (tid < 32) {
            const float tq = warp_reduce_sum((tid < 8) ? s_red[0][tid] : 0.0f);
            const float tk = warp_reduce_sum((tid < 8) ? s_red[1][tid] : 0.0f);
            if (tid == 0) {
                s_scalar[0] = rsqrtf(tq / 2048.0f + eps);
                s_scalar[1] = rsqrtf(tk / 2048.0f + eps);
            }
        }
        __syncthreads();
        const float inv_q = s_scalar[0];
        const float inv_k = s_scalar[1];

        float local_dot = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int ch = s_base + tid + j * 256;
            const float qn = q[j] * inv_q * (1.0f + __bfloat162float(norm_query[ch]));
            const float kn = kv[j] * inv_k * (1.0f + __bfloat162float(norm_key[ch]));
            local_dot = fmaf(qn, kn, local_dot);
        }

        const float dot_ws = warp_reduce_sum(local_dot);
        if (lane == 0) s_red[0][warp_id] = dot_ws;
        __syncthreads();
        if (tid < 32) {
            const float td = warp_reduce_sum((tid < 8) ? s_red[0][tid] : 0.0f);
            if (tid == 0) {
                const float g = td * inv_sqrt_2048;
                const float g_sign = (g > 0.0f) ? 1.0f : ((g < 0.0f) ? -1.0f : 0.0f);
                s_scalar[0] = sigmoid_f(sqrtf(fmaxf(fabsf(g), 1e-6f)) * g_sign);
            }
        }
        __syncthreads();
        const float gate = s_scalar[0];

        float gv_sq = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int col = tid + j * 256;
            const float gv = gate * vp[col];
            kv[j] = gv;
            gv_sq = fmaf(gv, gv, gv_sq);
        }

        const float gv_ws = warp_reduce_sum(gv_sq);
        if (lane == 0) s_red[0][warp_id] = gv_ws;
        __syncthreads();
        if (tid < 32) {
            const float tgv = warp_reduce_sum((tid < 8) ? s_red[0][tid] : 0.0f);
            if (tid == 0) s_scalar[0] = rsqrtf(tgv / 2048.0f + eps);
        }
        __syncthreads();
        const float inv_gv = s_scalar[0];

        const float* win = hist + (size_t)k * 8192;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int col = tid + j * 256;
            const int ch = s_base + col;
            const float gv_val = kv[j];
            const float gv_norm = gv_val * inv_gv * (1.0f + __bfloat162float(norm_conv[ch]));

            const uint2 cw_raw = *reinterpret_cast<const uint2*>(conv_w + (size_t)ch * 4);
            const __nv_bfloat162* cw2 = reinterpret_cast<const __nv_bfloat162*>(&cw_raw);
            const float2 w01 = __bfloat1622float2(cw2[0]);
            const float2 w23 = __bfloat1622float2(cw2[1]);

            const float s0 = win[col];
            const float s3 = win[(size_t)3 * 8192 + col];
            const float s6 = win[(size_t)6 * 8192 + col];
            const float conv_raw = fmaf(s0, w01.x, fmaf(s3, w01.y, fmaf(s6, w23.x, gv_norm * w23.y)));
            hist[(size_t)(k + 9) * 8192 + col] = gv_norm;

            hc[col] = q[j] + gv_val + silu_f(conv_raw);
        }
    }

    pdl_launch_dependents();
}

extern "C" __global__ __launch_bounds__(256, 4) void ple_conv_rollback_multi_slot_v25_sm120(
    const float* __restrict__ conv_history,
    const uint64_t* __restrict__ conv_state_ptrs,
    const int32_t* __restrict__ num_accepted,
    int num_channels,
    int C,
    int K
) {
    const int ch = blockIdx.x * 256 + threadIdx.x;
    const int c = blockIdx.y;
    if (ch >= num_channels || c >= C || c >= V25_MAX_SLOTS || K < 1 || K > V25_MAX_K) return;

    pdl_wait_primary();

    const int adv = min(max(num_accepted[c], 0), K);
    const float* h = conv_history + ((size_t)c * (K + 9) + adv) * num_channels + ch;
    float* st = reinterpret_cast<float*>(conv_state_ptrs[c]) + (size_t)ch * 9;
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        st[i] = h[(size_t)i * num_channels];
    }
    pdl_launch_dependents();
}

extern "C" __global__ __launch_bounds__(128, 4) void vit_gemm_fp8_tc_v34_sm120(
    const __nv_bfloat16* __restrict__ W_bf16,
    const __nv_bfloat16* __restrict__ X_bf16,
    __nv_bfloat16* __restrict__ Y_bf16,
    float* __restrict__ Y_f32,
    int N,
    int M,
    int K,
    int out_is_bf16
) {
    __shared__ __align__(16) uint8_t s_x[32][36];
    __shared__ __align__(16) uint8_t s_w[32][36];
    __shared__ float s_xsc[32];
    __shared__ float s_wsc[32];

    pdl_wait_primary();

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int wm = warp >> 1;
    const int wn = warp & 1;
    const int n0 = blockIdx.x * 32;
    const int m0 = blockIdx.y * 32;
    if (n0 >= N || m0 >= M) {
        pdl_launch_dependents();
        return;
    }

    float acc[2][4];
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f;
        acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    const int q_row = tid >> 2;
    const int q_seg = (tid & 3) << 3;

    for (int k0 = 0; k0 < K; k0 += 32) {
        {
            const int gr = m0 + q_row;
            float xv[8];
            float amax = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int gk = k0 + q_seg + i;
                const float v = (gr < M && gk < K) ? __bfloat162float(X_bf16[(size_t)gr * K + gk]) : 0.0f;
                xv[i] = v;
                amax = fmaxf(amax, fabsf(v));
            }
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            const float sc = (amax > 1e-30f) ? (amax * (1.0f / 448.0f)) : 1.0f;
            const float inv = (amax > 1e-30f) ? (448.0f / amax) : 0.0f;
            if ((tid & 3) == 0) s_xsc[q_row] = sc;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                s_x[q_row][q_seg + i] = f32_to_fp8_e4m3_sm120(xv[i] * inv);
            }
        }
        {
            const int gn = n0 + q_row;
            float wv[8];
            float amax = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int gk = k0 + q_seg + i;
                const float v = (gn < N && gk < K) ? __bfloat162float(W_bf16[(size_t)gn * K + gk]) : 0.0f;
                wv[i] = v;
                amax = fmaxf(amax, fabsf(v));
            }
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            const float sc = (amax > 1e-30f) ? (amax * (1.0f / 448.0f)) : 1.0f;
            const float inv = (amax > 1e-30f) ? (448.0f / amax) : 0.0f;
            if ((tid & 3) == 0) s_wsc[q_row] = sc;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                s_w[q_row][q_seg + i] = f32_to_fp8_e4m3_sm120(wv[i] * inv);
            }
        }
        __syncthreads();

        const int mr = wm * 16 + g;
        const int bo = t << 2;
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_x[mr][bo]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_x[mr + 8][bo]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_x[mr][bo + 16]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_x[mr + 8][bo + 16]);
        const float xsc_lo = s_xsc[mr];
        const float xsc_hi = s_xsc[mr + 8];
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int nr = wn * 16 + nt * 8 + g;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_w[nr][bo]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_w[nr][bo + 16]);
            float d[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            mma_m16n8k32_e4m3_f32_v34(a0, a1, a2, a3, b0, b1, d);
            const int c0 = wn * 16 + nt * 8 + (t << 1);
            const float wsc0 = s_wsc[c0];
            const float wsc1 = s_wsc[c0 + 1];
            acc[nt][0] = fmaf(d[0], xsc_lo * wsc0, acc[nt][0]);
            acc[nt][1] = fmaf(d[1], xsc_lo * wsc1, acc[nt][1]);
            acc[nt][2] = fmaf(d[2], xsc_hi * wsc0, acc[nt][2]);
            acc[nt][3] = fmaf(d[3], xsc_hi * wsc1, acc[nt][3]);
        }
        __syncthreads();
    }

    const int r_lo = m0 + wm * 16 + g;
    const int r_hi = r_lo + 8;
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        const int c0 = n0 + wn * 16 + nt * 8 + (t << 1);
        if (out_is_bf16 != 0 && Y_bf16 != nullptr) {
            if (r_lo < M) {
                if (c0 < N) Y_bf16[(size_t)r_lo * N + c0] = __float2bfloat16_rn(acc[nt][0]);
                if (c0 + 1 < N) Y_bf16[(size_t)r_lo * N + c0 + 1] = __float2bfloat16_rn(acc[nt][1]);
            }
            if (r_hi < M) {
                if (c0 < N) Y_bf16[(size_t)r_hi * N + c0] = __float2bfloat16_rn(acc[nt][2]);
                if (c0 + 1 < N) Y_bf16[(size_t)r_hi * N + c0 + 1] = __float2bfloat16_rn(acc[nt][3]);
            }
        } else if (Y_f32 != nullptr) {
            if (r_lo < M) {
                if (c0 < N) Y_f32[(size_t)r_lo * N + c0] = acc[nt][0];
                if (c0 + 1 < N) Y_f32[(size_t)r_lo * N + c0 + 1] = acc[nt][1];
            }
            if (r_hi < M) {
                if (c0 < N) Y_f32[(size_t)r_hi * N + c0] = acc[nt][2];
                if (c0 + 1 < N) Y_f32[(size_t)r_hi * N + c0 + 1] = acc[nt][3];
            }
        }
    }

    pdl_launch_dependents();
}

extern "C" __global__ void engram_gather_dequant_dual_f32_fp16_v35_sm120(
    const int32_t* __restrict__ token_ngrams,
    const uint64_t* __restrict__ shard_ptrs,
    const int64_t* __restrict__ layer_mults,
    const int64_t* __restrict__ head_offsets,
    const int64_t* __restrict__ head_vocabs,
    float* __restrict__ dst_f32,
    __half* __restrict__ dst_fp16,
    uint64_t rows_per_shard,
    uint64_t total_rows,
    float weight_scale,
    int batch_size
) {
    pdl_wait_primary();

    const int b = blockIdx.x;
    const int h = blockIdx.y;
    const int lane = threadIdx.x;
    if (b < batch_size && h < 16 && lane < 32) {
        const int64_t tok_t = (int64_t)token_ngrams[(size_t)b * 3u + 0u];
        const int64_t prev1 = (int64_t)token_ngrams[(size_t)b * 3u + 1u];
        const int64_t prev2 = (int64_t)token_ngrams[(size_t)b * 3u + 2u];

        const int64_t bigram_mix = (tok_t * layer_mults[0]) ^ (prev1 * layer_mults[1]);
        const int64_t mix = (h < 8) ? bigram_mix : (bigram_mix ^ (prev2 * layer_mults[2]));

        const int64_t vocab = head_vocabs[h];
        int64_t rem = mix % vocab;
        if (rem < 0) rem += vocab;

        uint64_t global_row = (uint64_t)head_offsets[h] + (uint64_t)rem;
        if (global_row >= total_rows) {
            global_row = total_rows - 1;
        }

        const uint64_t shard_idx = global_row / rows_per_shard;
        const uint64_t row_in_shard = global_row % rows_per_shard;
        const uint8_t* src = reinterpret_cast<const uint8_t*>(
            shard_ptrs[shard_idx] + row_in_shard * 128ull
        ) + lane * 4;

        uint32_t raw4;
        if ((((uintptr_t)src) & 3u) == 0u) {
            raw4 = *reinterpret_cast<const uint32_t*>(src);
        } else {
            raw4 = (uint32_t)src[0]
                 | ((uint32_t)src[1] << 8)
                 | ((uint32_t)src[2] << 16)
                 | ((uint32_t)src[3] << 24);
        }
        const float2 f0 = fp8x2_to_f2((uint16_t)(raw4 & 0xffffu));
        const float2 f1 = fp8x2_to_f2((uint16_t)(raw4 >> 16));
        const float v0 = f0.x * weight_scale;
        const float v1 = f0.y * weight_scale;
        const float v2 = f1.x * weight_scale;
        const float v3 = f1.y * weight_scale;

        const size_t base = ((size_t)b * 2048u) + ((size_t)h * 128u);
        float4* dst_v = reinterpret_cast<float4*>(dst_f32 + base);
        dst_v[lane] = make_float4(v0, v1, v2, v3);

        if (dst_fp16 != nullptr) {
            const __half2 h01 = __floats2half2_rn(v0, v1);
            const __half2 h23 = __floats2half2_rn(v2, v3);
            __half2* dst_h = reinterpret_cast<__half2*>(dst_fp16 + base);
            dst_h[lane * 2 + 0] = h01;
            dst_h[lane * 2 + 1] = h23;
        }
    }

    pdl_launch_dependents();
}

extern "C" __global__ __launch_bounds__(256, 4) void vit_resize_norm_patchify_rgb_v35_sm120(
    const uint8_t* __restrict__ src_rgb,
    float* __restrict__ dst_patches,
    int src_h,
    int src_w,
    int dst_h,
    int dst_w
) {
    pdl_wait_primary();

    const int grid_h = dst_h >> 4;
    const int grid_w = dst_w >> 4;
    const int blocks_w = grid_w >> 1;
    const int num_patches = grid_h * grid_w;
    const int patch_idx = blockIdx.x;
    const int tid = threadIdx.x;

    if (patch_idx < num_patches && src_h > 0 && src_w > 0 && dst_h > 0 && dst_w > 0) {
        const int block_id = patch_idx >> 2;
        const int local_m = patch_idx & 3;
        const int bh = block_id / blocks_w;
        const int bw = block_id - bh * blocks_w;
        const int mh = local_m >> 1;
        const int mw = local_m & 1;

        const int ph = tid >> 4;
        const int pw = tid & 15;
        const int dy = ((bh << 1) + mh) * 16 + ph;
        const int dx = ((bw << 1) + mw) * 16 + pw;

        float rgb[3] = {0.0f, 0.0f, 0.0f};
        if (src_h == dst_h && src_w == dst_w) {
            const size_t off = ((size_t)dy * (size_t)src_w + (size_t)dx) * 3u;
            rgb[0] = (float)src_rgb[off + 0u];
            rgb[1] = (float)src_rgb[off + 1u];
            rgb[2] = (float)src_rgb[off + 2u];
        } else {
            const float fy = ((float)dy + 0.5f) * ((float)src_h / (float)dst_h) - 0.5f;
            const float fx = ((float)dx + 0.5f) * ((float)src_w / (float)dst_w) - 0.5f;
            const int iy = (int)floorf(fy);
            const int ix = (int)floorf(fx);
            const float ty = fy - (float)iy;
            const float tx = fx - (float)ix;

            float wy[4];
            float wx[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                wy[k] = catmull_rom_w_v35(ty - (float)(k - 1));
                wx[k] = catmull_rom_w_v35(tx - (float)(k - 1));
            }
            float w_sum = 0.0f;
            #pragma unroll
            for (int ky = 0; ky < 4; ++ky) {
                const int sy = max(0, min(src_h - 1, iy + ky - 1));
                #pragma unroll
                for (int kx = 0; kx < 4; ++kx) {
                    const int sx = max(0, min(src_w - 1, ix + kx - 1));
                    const float w = wy[ky] * wx[kx];
                    const size_t off = ((size_t)sy * (size_t)src_w + (size_t)sx) * 3u;
                    rgb[0] = fmaf(w, (float)src_rgb[off + 0u], rgb[0]);
                    rgb[1] = fmaf(w, (float)src_rgb[off + 1u], rgb[1]);
                    rgb[2] = fmaf(w, (float)src_rgb[off + 2u], rgb[2]);
                    w_sum += w;
                }
            }
            const float inv_w = (fabsf(w_sum) > 1e-6f) ? (1.0f / w_sum) : 0.0f;
            #pragma unroll
            for (int c = 0; c < 3; ++c) {
                rgb[c] = fminf(255.0f, fmaxf(0.0f, rgb[c] * inv_w));
            }
        }

        const size_t patch_base = (size_t)patch_idx * 1536u;
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            const float norm = (rgb[c] * (1.0f / 255.0f) - 0.5f) * 2.0f;
            const size_t off0 = patch_base + (size_t)(c * 2) * 256u + (size_t)tid;
            const size_t off1 = off0 + 256u;
            dst_patches[off0] = norm;
            dst_patches[off1] = norm;
        }
    }

    pdl_launch_dependents();
}
