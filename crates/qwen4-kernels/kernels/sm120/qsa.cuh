#pragma once

extern "C" __global__ __launch_bounds__(128, 4) void full_attn_paged_fp8_qsa_sparse_verify_v26_sm120(
    const float* __restrict__ q_rot,
    const float* __restrict__ gate_in,
    const uint8_t* __restrict__ k_pages,
    const float* __restrict__ k_scales,
    const uint8_t* __restrict__ v_pages,
    const float* __restrict__ v_scales,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ selected_blocks,
    const int32_t* __restrict__ num_selected,
    float* __restrict__ out,
    __half* __restrict__ out_fp16,
    int max_pages_per_seq,
    int page_shift,
    int C,
    int K
) {
    pdl_wait_primary();

    const int kvh = blockIdx.x;
    const int r = blockIdx.y;
    if (kvh < 2 && K >= 1 && K <= V25_MAX_K && C >= 1 && C <= V25_MAX_SLOTS && r < C * K) {
        const int c = r / K;
        const int k = r - c * K;
        const int ns = min(num_selected[r], V26_QSA_SEL);
        qsa_sparse_attn_core_v26(q_rot, gate_in, k_pages, k_scales, v_pages, v_scales,
                                 page_table + (size_t)c * max_pages_per_seq, page_shift,
                                 selected_blocks + (size_t)r * V26_QSA_SEL, ns, seq_lens[c] + k,
                                 (size_t)r, kvh, out, out_fp16);
    }

    pdl_launch_dependents();
}

extern "C" __global__ __launch_bounds__(128, 4) void full_attn_paged_fp8_qsa_sparse_verify_splitk_v34_sm120(
    const float* __restrict__ q_rot,
    const float* __restrict__ gate_in,
    const uint8_t* __restrict__ k_pages,
    const float* __restrict__ k_scales,
    const uint8_t* __restrict__ v_pages,
    const float* __restrict__ v_scales,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ selected_blocks,
    const int32_t* __restrict__ num_selected,
    float* __restrict__ out,
    __half* __restrict__ out_fp16,
    float* __restrict__ partial_out,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    int max_pages_per_seq,
    int page_shift,
    int C,
    int K,
    int num_splits
) {
    __shared__ __align__(128) union {
        uint8_t s_q[16][256];
        struct {
            int32_t s_ublk[1024];
            uint8_t s_umask[1024];
        } u;
    } s_qu;
    __shared__ __align__(128) uint8_t s_kv[32][256];
    __shared__ __align__(16) uint8_t s_p[16][32];
    __shared__ __align__(16) float s_sc[4][16][32];
    __shared__ float s_qsc[16];
    __shared__ float s_ksc[32];
    __shared__ float s_vsc[32];
    __shared__ float s_alpha[16];
    __shared__ float s_psc[16];
    __shared__ float s_mcur[16];
    __shared__ float s_lsum[16];
    __shared__ int32_t s_kpos[32];
    __shared__ uint8_t s_kmask[32];
    __shared__ int32_t s_n_union;
    __shared__ int32_t s_sel0_sorted;

    pdl_wait_primary();

    const int kvh = blockIdx.x;
    const int split = blockIdx.y;
    const int pairs = (K + 1) >> 1;
    const int pair_idx = blockIdx.z;
    const int c = pair_idx / pairs;
    const int k0 = (pair_idx - c * pairs) << 1;
    const int k1 = k0 + 1;
    const bool has_k1 = (k1 < K);
    if (kvh >= 2 || c >= C || split >= num_splits || K < 1 || C < 1) {
        pdl_launch_dependents();
        return;
    }

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int sw_g = (g & 7) << 4;
    const int sm_row = (warp_id << 2) + (lane >> 3);
    const size_t r0 = (size_t)c * K + k0;
    const size_t r1 = has_k1 ? (r0 + 1) : r0;
    const int base_len = seq_lens[c];
    const int qpos0 = base_len + k0;
    const int qpos1 = has_k1 ? (base_len + k1) : -1;
    const int max_qpos = has_k1 ? qpos1 : qpos0;

    {
        const int q_half = tid >> 3;
        const int q_seg = tid & 7;
        const bool active = (q_half < 8) || has_k1;
        const size_t row_q = (q_half < 8) ? r0 : r1;
        const int qh = kvh * 8 + (q_half & 7);
        const float* src = q_rot + (row_q * 16 + qh) * 256 + (q_seg << 5);
        float amax = 0.0f;
        float vals[32];
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            const float v = active ? src[i] : 0.0f;
            vals[i] = v;
            amax = fmaxf(amax, fabsf(v));
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
        const float sc = (amax > 1e-30f) ? (amax * (1.0f / 448.0f)) : 1.0f;
        const float inv = (amax > 1e-30f) ? (448.0f / amax) : 0.0f;
        if (q_seg == 0) s_qsc[q_half] = sc;
        const int q_sw = (q_half & 7) << 4;
        const int seg_base = q_seg << 5;
        #pragma unroll
        for (int i = 0; i < 32; i += 4) {
            const uint32_t pk4 =
                (uint32_t)f32_to_fp8_e4m3_sm120(vals[i] * inv)
                | ((uint32_t)f32_to_fp8_e4m3_sm120(vals[i + 1] * inv) << 8)
                | ((uint32_t)f32_to_fp8_e4m3_sm120(vals[i + 2] * inv) << 16)
                | ((uint32_t)f32_to_fp8_e4m3_sm120(vals[i + 3] * inv) << 24);
            *reinterpret_cast<uint32_t*>(&s_qu.s_q[q_half][(seg_base + i) ^ q_sw]) = pk4;
        }
    }
    __syncthreads();

    uint32_t q_reg[2][4];
    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
        const int doff = (warp_id << 6) + (ks << 5) + (t << 2);
        const int d0s = doff ^ sw_g;
        const int d1s = (doff + 16) ^ sw_g;
        q_reg[ks][0] = *reinterpret_cast<const uint32_t*>(&s_qu.s_q[g][d0s]);
        q_reg[ks][1] = *reinterpret_cast<const uint32_t*>(&s_qu.s_q[g + 8][d0s]);
        q_reg[ks][2] = *reinterpret_cast<const uint32_t*>(&s_qu.s_q[g][d1s]);
        q_reg[ks][3] = *reinterpret_cast<const uint32_t*>(&s_qu.s_q[g + 8][d1s]);
    }
    if (tid < 16) {
        s_mcur[tid] = -1e30f;
        s_lsum[tid] = 0.0f;
    }
    __syncthreads();

    const int32_t* pt_row = page_table + (size_t)c * max_pages_per_seq;
    const int32_t* sel0 = selected_blocks + r0 * V26_QSA_SEL;
    const int ns0 = min(max(num_selected[r0], 0), V26_QSA_SEL);
    const int32_t* sel1 = has_k1 ? (selected_blocks + r1 * V26_QSA_SEL) : sel0;
    const int ns1 = has_k1 ? min(max(num_selected[r1], 0), V26_QSA_SEL) : 0;

    if (tid == 0) s_sel0_sorted = has_k1 ? 1 : 0;
    __syncthreads();
    if (has_k1 && ns0 > 0) {
        int bad = 0;
        for (int i = tid; i < ns0; i += 128) {
            const int32_t cur = sel0[i];
            if (cur < 0 || (i > 0 && cur <= sel0[i - 1])) bad = 1;
        }
        if (__syncthreads_or(bad)) {
            if (tid == 0) s_sel0_sorted = 0;
        }
        __syncthreads();
    }
    const bool use_union = has_k1 && (s_sel0_sorted != 0);

    if (use_union) {
        if (tid == 0) s_n_union = ns0;
        for (int i = tid; i < ns0; i += 128) {
            s_qu.u.s_ublk[i] = sel0[i];
            s_qu.u.s_umask[i] = 1u;
        }
        __syncthreads();
        for (int j = tid; j < ns1; j += 128) {
            const int32_t blk = sel1[j];
            if (blk < 0) continue;
            int lo = 0;
            int hi = ns0;
            while (lo < hi) {
                const int mid = (lo + hi) >> 1;
                if (s_qu.u.s_ublk[mid] < blk) lo = mid + 1;
                else hi = mid;
            }
            if (lo < ns0 && s_qu.u.s_ublk[lo] == blk) {
                s_qu.u.s_umask[lo] = 3u;
            } else {
                const int idx = atomicAdd(&s_n_union, 1);
                if (idx < 1024) {
                    s_qu.u.s_ublk[idx] = blk;
                    s_qu.u.s_umask[idx] = 2u;
                }
            }
        }
        __syncthreads();

        const int n_union = min(s_n_union, 1024);
        const int total_tiles = (n_union + 7) >> 3;
        const int tiles_per_split = (total_tiles + num_splits - 1) / num_splits;
        const int t_beg = split * tiles_per_split;
        const int t_end = min(total_tiles, t_beg + tiles_per_split);

        float o_acc[8][4];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            o_acc[nt][0] = 0.0f; o_acc[nt][1] = 0.0f;
            o_acc[nt][2] = 0.0f; o_acc[nt][3] = 0.0f;
        }

        const int sub = g & 3;
        const int po = t << 2;
        const int vr0 = po + sub;
        const int vr1 = po + 16 + sub;
        const int sw0 = (vr0 & 7) << 4;
        const int sw1 = (vr1 & 7) << 4;

        #pragma unroll 1
        for (int tile = t_beg; tile < t_end; ++tile) {
            const int u_base = tile << 3;
            if (tid < 32) {
                const int u = u_base + (tid >> 2);
                const int blk = (u < n_union) ? s_qu.u.s_ublk[u] : -1;
                const int kp = (blk >= 0) ? ((blk << 2) + (tid & 3)) : -1;
                const int64_t phys = (kp >= 0 && kp <= max_qpos) ? qsa_kv_row_v26(pt_row, kp, page_shift) : -1;
                s_kpos[tid] = (phys >= 0) ? kp : 0x7fffffff;
                s_kmask[tid] = (phys >= 0) ? s_qu.u.s_umask[u] : 0u;
                s_ksc[tid] = (phys >= 0) ? k_scales[phys * 2 + kvh] : 0.0f;
                s_vsc[tid] = (phys >= 0) ? v_scales[phys * 2 + kvh] : 0.0f;
            }
            __syncthreads();

            #pragma unroll
            for (int pass = 0; pass < 4; ++pass) {
                const int idx = pass * 128 + tid;
                const int r = idx >> 4;
                const int col = (idx & 15) << 4;
                const int kp = s_kpos[r];
                const int64_t phys = (kp <= max_qpos) ? qsa_kv_row_v26(pt_row, kp, page_shift) : -1;
                const bool ok = (phys >= 0);
                const size_t kv_off = ok ? ((((size_t)phys * 2 + kvh) * 256) + col) : 0u;
                cp_async_cg_16b_l2_256b_zero_sm120a(&s_kv[r][col ^ ((r & 7) << 4)], k_pages + kv_off, ok);
            }
            v9p_cp_async_commit();
            v9p_cp_async_wait<0>();
            __syncthreads();

            float s_tile[4][4];
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                s_tile[nt][0] = 0.0f; s_tile[nt][1] = 0.0f;
                s_tile[nt][2] = 0.0f; s_tile[nt][3] = 0.0f;
            }
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int doff = (warp_id << 6) + (ks << 5) + (t << 2);
                const int d0s = doff ^ sw_g;
                const int d1s = (doff + 16) ^ sw_g;
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int kr = (nt << 3) + g;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_kv[kr][d0s]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_kv[kr][d1s]);
                    mma_m16n8k32_e4m3_f32_v34(q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3], b0, b1, s_tile[nt]);
                }
            }
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int col = (nt << 3) + (t << 1);
                s_sc[warp_id][g][attn_sc32_swz_sm120a(g, col)]             = s_tile[nt][0];
                s_sc[warp_id][g][attn_sc32_swz_sm120a(g, col + 1)]         = s_tile[nt][1];
                s_sc[warp_id][g + 8][attn_sc32_swz_sm120a(g + 8, col)]     = s_tile[nt][2];
                s_sc[warp_id][g + 8][attn_sc32_swz_sm120a(g + 8, col + 1)] = s_tile[nt][3];
            }
            __syncthreads();

            #pragma unroll
            for (int pass = 0; pass < 4; ++pass) {
                const int idx = pass * 128 + tid;
                const int r = idx >> 4;
                const int col = (idx & 15) << 4;
                const int kp = s_kpos[r];
                const int64_t phys = (kp <= max_qpos) ? qsa_kv_row_v26(pt_row, kp, page_shift) : -1;
                const bool ok = (phys >= 0);
                const size_t kv_off = ok ? ((((size_t)phys * 2 + kvh) * 256) + col) : 0u;
                cp_async_cg_16b_l2_256b_zero_sm120a(&s_kv[r][col ^ ((r & 7) << 4)], v_pages + kv_off, ok);
            }
            v9p_cp_async_commit();

            {
                const int c_base = (lane & 7) << 2;
                const int q_pos_r = (sm_row < 8) ? qpos0 : qpos1;
                const uint8_t row_bit = (sm_row < 8) ? 1u : 2u;
                const float qsc_r = s_qsc[sm_row];
                float sv[4];
                float rmax = -1e30f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int col = c_base + j;
                    const int swc = attn_sc32_swz_sm120a(sm_row, col);
                    const bool ok = (s_kpos[col] <= q_pos_r) && ((s_kmask[col] & row_bit) != 0);
                    const float sc = ok
                        ? (s_sc[0][sm_row][swc] + s_sc[1][sm_row][swc] + s_sc[2][sm_row][swc] + s_sc[3][sm_row][swc]) * qsc_r * s_ksc[col]
                        : -1e30f;
                    sv[j] = sc;
                    rmax = fmaxf(rmax, sc);
                }
                rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));
                rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
                rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 4));
                const float m_old = s_mcur[sm_row];
                const float m_new = fmaxf(m_old, rmax);
                const float alpha = (m_old > -1e29f) ? __expf(m_old - m_new) : 0.0f;
                float psum = 0.0f;
                float pv[4];
                float pvmax = 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int col = c_base + j;
                    const bool ok = (s_kpos[col] <= q_pos_r) && ((s_kmask[col] & row_bit) != 0);
                    const float p = ok ? __expf(sv[j] - m_new) : 0.0f;
                    psum += p;
                    pv[j] = p * s_vsc[col];
                    pvmax = fmaxf(pvmax, pv[j]);
                }
                psum += __shfl_xor_sync(0xffffffffu, psum, 1);
                psum += __shfl_xor_sync(0xffffffffu, psum, 2);
                psum += __shfl_xor_sync(0xffffffffu, psum, 4);
                pvmax = fmaxf(pvmax, __shfl_xor_sync(0xffffffffu, pvmax, 1));
                pvmax = fmaxf(pvmax, __shfl_xor_sync(0xffffffffu, pvmax, 2));
                pvmax = fmaxf(pvmax, __shfl_xor_sync(0xffffffffu, pvmax, 4));
                const float psc = (pvmax > 1e-30f) ? (pvmax * (1.0f / 448.0f)) : 1.0f;
                const float pinv = (pvmax > 1e-30f) ? (448.0f / pvmax) : 0.0f;
                *reinterpret_cast<uint32_t*>(&s_p[sm_row][c_base]) =
                    (uint32_t)f32_to_fp8_e4m3_sm120(pv[0] * pinv)
                    | ((uint32_t)f32_to_fp8_e4m3_sm120(pv[1] * pinv) << 8)
                    | ((uint32_t)f32_to_fp8_e4m3_sm120(pv[2] * pinv) << 16)
                    | ((uint32_t)f32_to_fp8_e4m3_sm120(pv[3] * pinv) << 24);
                if ((lane & 7) == 0) {
                    s_alpha[sm_row] = alpha;
                    s_psc[sm_row] = psc;
                    s_mcur[sm_row] = m_new;
                    s_lsum[sm_row] = s_lsum[sm_row] * alpha + psum;
                }
            }
            v9p_cp_async_wait<0>();
            __syncthreads();

            const float a_lo = s_alpha[g];
            const float a_hi = s_alpha[g + 8];
            const float psc_lo = s_psc[g];
            const float psc_hi = s_psc[g + 8];
            const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&s_p[g][po]);
            const uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&s_p[g + 8][po]);
            const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&s_p[g][po + 16]);
            const uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&s_p[g + 8][po + 16]);
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                o_acc[nt][0] *= a_lo;
                o_acc[nt][1] *= a_lo;
                o_acc[nt][2] *= a_hi;
                o_acc[nt][3] *= a_hi;
                const int d0 = (warp_id << 6) + (nt << 3) + (g & ~3);
                const uint32_t w0_in = *reinterpret_cast<const uint32_t*>(&s_kv[vr0][d0 ^ sw0]);
                const uint32_t w1_in = *reinterpret_cast<const uint32_t*>(&s_kv[vr1][d0 ^ sw1]);
                const uint32_t vb0 = transpose_4x4_bytes_v36(w0_in, sub);
                const uint32_t vb1 = transpose_4x4_bytes_v36(w1_in, sub);
                float d[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
                mma_m16n8k32_e4m3_f32_v34(pa0, pa1, pa2, pa3, vb0, vb1, d);
                o_acc[nt][0] = fmaf(d[0], psc_lo, o_acc[nt][0]);
                o_acc[nt][1] = fmaf(d[1], psc_lo, o_acc[nt][1]);
                o_acc[nt][2] = fmaf(d[2], psc_hi, o_acc[nt][2]);
                o_acc[nt][3] = fmaf(d[3], psc_hi, o_acc[nt][3]);
            }
            __syncthreads();
        }

        const int qh = kvh * 8 + g;
        if (num_splits == 1) {
            const float l_lo = fmaxf(s_lsum[g], 1e-6f);
            const float l_hi = fmaxf(s_lsum[g + 8], 1e-6f);
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int d = (warp_id << 6) + (nt << 3) + (t << 1);
                const size_t idx0 = (r0 * 16 + qh) * 256 + d;
                const float v00 = (o_acc[nt][0] / l_lo) * sigmoid_f(gate_in[idx0]);
                const float v01 = (o_acc[nt][1] / l_lo) * sigmoid_f(gate_in[idx0 + 1]);
                *reinterpret_cast<float2*>(&out[idx0]) = make_float2(v00, v01);
                if (out_fp16 != nullptr) {
                    *reinterpret_cast<__half2*>(&out_fp16[idx0]) = __floats2half2_rn(v00, v01);
                }
                const size_t idx1 = (r1 * 16 + qh) * 256 + d;
                const float v10 = (o_acc[nt][2] / l_hi) * sigmoid_f(gate_in[idx1]);
                const float v11 = (o_acc[nt][3] / l_hi) * sigmoid_f(gate_in[idx1 + 1]);
                *reinterpret_cast<float2*>(&out[idx1]) = make_float2(v10, v11);
                if (out_fp16 != nullptr) {
                    *reinterpret_cast<__half2*>(&out_fp16[idx1]) = __floats2half2_rn(v10, v11);
                }
            }
        } else {
            const size_t ml0 = (r0 * 16 + qh) * num_splits + split;
            const size_t ml1 = (r1 * 16 + qh) * num_splits + split;
            if (warp_id == 0 && t == 0) {
                partial_m[ml0] = s_mcur[g];
                partial_l[ml0] = s_lsum[g];
                partial_m[ml1] = s_mcur[g + 8];
                partial_l[ml1] = s_lsum[g + 8];
            }
            const bool live0 = (s_lsum[g] > 0.0f);
            const bool live1 = (s_lsum[g + 8] > 0.0f);
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int d = (warp_id << 6) + (nt << 3) + (t << 1);
                *reinterpret_cast<float2*>(&partial_out[ml0 * 256 + d]) =
                    live0 ? make_float2(o_acc[nt][0], o_acc[nt][1]) : make_float2(0.0f, 0.0f);
                *reinterpret_cast<float2*>(&partial_out[ml1 * 256 + d]) =
                    live1 ? make_float2(o_acc[nt][2], o_acc[nt][3]) : make_float2(0.0f, 0.0f);
            }
        }
        pdl_launch_dependents();
        return;
    }

    const int num_toks = has_k1 ? 2 : 1;
    for (int tok = 0; tok < num_toks; ++tok) {
        const size_t row_cur = (tok == 0) ? r0 : r1;
        const int q_pos = (tok == 0) ? qpos0 : qpos1;
        const int32_t* sel_row = (tok == 0) ? sel0 : sel1;
        const int ns = (tok == 0) ? ns0 : ns1;
        const int total_tiles = (ns + 7) >> 3;
        const int tiles_per_split = (total_tiles + num_splits - 1) / num_splits;
        const int t_beg = split * tiles_per_split;
        const int t_end = min(total_tiles, t_beg + tiles_per_split);
        const int q_off = tok * 8;

        float o_acc[8][4];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            o_acc[nt][0] = 0.0f; o_acc[nt][1] = 0.0f;
            o_acc[nt][2] = 0.0f; o_acc[nt][3] = 0.0f;
        }
        float m_cur = -1e30f;
        float l_cur = 0.0f;
        const int sub = g & 3;
        const int po = t << 2;
        const int vr0 = po + sub;
        const int vr1 = po + 16 + sub;
        const int sw0 = (vr0 & 7) << 4;
        const int sw1 = (vr1 & 7) << 4;

        #pragma unroll 1
        for (int tile = t_beg; tile < t_end; ++tile) {
            if (tid < 32) {
                const int u = (tile << 3) + (tid >> 2);
                const int blk = (u < ns) ? sel_row[u] : -1;
                const int kp = (blk >= 0) ? ((blk << 2) + (tid & 3)) : -1;
                const int64_t phys = (kp >= 0 && kp <= q_pos) ? qsa_kv_row_v26(pt_row, kp, page_shift) : -1;
                s_kpos[tid] = (phys >= 0) ? kp : 0x7fffffff;
                s_ksc[tid] = (phys >= 0) ? k_scales[phys * 2 + kvh] : 0.0f;
                s_vsc[tid] = (phys >= 0) ? v_scales[phys * 2 + kvh] : 0.0f;
            }
            __syncthreads();

            #pragma unroll
            for (int pass = 0; pass < 4; ++pass) {
                const int idx = pass * 128 + tid;
                const int r = idx >> 4;
                const int col = (idx & 15) << 4;
                const int kp = s_kpos[r];
                const int64_t phys = (kp <= q_pos) ? qsa_kv_row_v26(pt_row, kp, page_shift) : -1;
                const bool ok = (phys >= 0);
                const size_t kv_off = ok ? ((((size_t)phys * 2 + kvh) * 256) + col) : 0u;
                cp_async_cg_16b_l2_256b_zero_sm120a(&s_kv[r][col ^ ((r & 7) << 4)], k_pages + kv_off, ok);
            }
            v9p_cp_async_commit();
            v9p_cp_async_wait<0>();
            __syncthreads();

            float s_tile[4][4];
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                s_tile[nt][0] = 0.0f; s_tile[nt][1] = 0.0f;
                s_tile[nt][2] = 0.0f; s_tile[nt][3] = 0.0f;
            }
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int doff = (warp_id << 6) + (ks << 5) + (t << 2);
                const int d0s = doff ^ sw_g;
                const int d1s = (doff + 16) ^ sw_g;
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int kr = (nt << 3) + g;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_kv[kr][d0s]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_kv[kr][d1s]);
                    mma_m16n8k32_e4m3_f32_v34(q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3], b0, b1, s_tile[nt]);
                }
            }
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int col = (nt << 3) + (t << 1);
                s_sc[warp_id][g][attn_sc32_swz_sm120a(g, col)]             = s_tile[nt][0];
                s_sc[warp_id][g][attn_sc32_swz_sm120a(g, col + 1)]         = s_tile[nt][1];
                s_sc[warp_id][g + 8][attn_sc32_swz_sm120a(g + 8, col)]     = s_tile[nt][2];
                s_sc[warp_id][g + 8][attn_sc32_swz_sm120a(g + 8, col + 1)] = s_tile[nt][3];
            }
            __syncthreads();

            #pragma unroll
            for (int pass = 0; pass < 4; ++pass) {
                const int idx = pass * 128 + tid;
                const int r = idx >> 4;
                const int col = (idx & 15) << 4;
                const int kp = s_kpos[r];
                const int64_t phys = (kp <= q_pos) ? qsa_kv_row_v26(pt_row, kp, page_shift) : -1;
                const bool ok = (phys >= 0);
                const size_t kv_off = ok ? ((((size_t)phys * 2 + kvh) * 256) + col) : 0u;
                cp_async_cg_16b_l2_256b_zero_sm120a(&s_kv[r][col ^ ((r & 7) << 4)], v_pages + kv_off, ok);
            }
            v9p_cp_async_commit();

            if (sm_row < 8) {
                const int sr = q_off + sm_row;
                const int c_base = (lane & 7) << 2;
                const float qsc_r = s_qsc[sr];
                float sv[4];
                float rmax = -1e30f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int col = c_base + j;
                    const int swc = attn_sc32_swz_sm120a(sr, col);
                    const bool ok = (s_kpos[col] <= q_pos);
                    const float sc = ok
                        ? (s_sc[0][sr][swc] + s_sc[1][sr][swc] + s_sc[2][sr][swc] + s_sc[3][sr][swc]) * qsc_r * s_ksc[col]
                        : -1e30f;
                    sv[j] = sc;
                    rmax = fmaxf(rmax, sc);
                }
                rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));
                rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
                rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 4));
                const float m_new = fmaxf(m_cur, rmax);
                const float alpha = (m_cur > -1e29f) ? __expf(m_cur - m_new) : 0.0f;
                float psum = 0.0f;
                float pv[4];
                float pvmax = 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int col = c_base + j;
                    const bool ok = (s_kpos[col] <= q_pos);
                    const float p = ok ? __expf(sv[j] - m_new) : 0.0f;
                    psum += p;
                    pv[j] = p * s_vsc[col];
                    pvmax = fmaxf(pvmax, pv[j]);
                }
                psum += __shfl_xor_sync(0xffffffffu, psum, 1);
                psum += __shfl_xor_sync(0xffffffffu, psum, 2);
                psum += __shfl_xor_sync(0xffffffffu, psum, 4);
                pvmax = fmaxf(pvmax, __shfl_xor_sync(0xffffffffu, pvmax, 1));
                pvmax = fmaxf(pvmax, __shfl_xor_sync(0xffffffffu, pvmax, 2));
                pvmax = fmaxf(pvmax, __shfl_xor_sync(0xffffffffu, pvmax, 4));
                const float psc = (pvmax > 1e-30f) ? (pvmax * (1.0f / 448.0f)) : 1.0f;
                const float pinv = (pvmax > 1e-30f) ? (448.0f / pvmax) : 0.0f;
                *reinterpret_cast<uint32_t*>(&s_p[sm_row][c_base]) =
                    (uint32_t)f32_to_fp8_e4m3_sm120(pv[0] * pinv)
                    | ((uint32_t)f32_to_fp8_e4m3_sm120(pv[1] * pinv) << 8)
                    | ((uint32_t)f32_to_fp8_e4m3_sm120(pv[2] * pinv) << 16)
                    | ((uint32_t)f32_to_fp8_e4m3_sm120(pv[3] * pinv) << 24);
                if ((lane & 7) == 0) {
                    s_alpha[sm_row] = alpha;
                    s_psc[sm_row] = psc;
                    m_cur = m_new;
                    l_cur = l_cur * alpha + psum;
                    s_lsum[sm_row] = l_cur;
                }
            }
            v9p_cp_async_wait<0>();
            __syncthreads();

            const float alpha_g = s_alpha[g];
            const float psc_g = s_psc[g];
            const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&s_p[g][po]);
            const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&s_p[g][po + 16]);
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                o_acc[nt][0] *= alpha_g;
                o_acc[nt][1] *= alpha_g;
                const int d0 = (warp_id << 6) + (nt << 3) + (g & ~3);
                const uint32_t w0_in = *reinterpret_cast<const uint32_t*>(&s_kv[vr0][d0 ^ sw0]);
                const uint32_t w1_in = *reinterpret_cast<const uint32_t*>(&s_kv[vr1][d0 ^ sw1]);
                const uint32_t vb0 = transpose_4x4_bytes_v36(w0_in, sub);
                const uint32_t vb1 = transpose_4x4_bytes_v36(w1_in, sub);
                float d[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
                mma_m16n8k32_e4m3_f32_v34(pa0, 0u, pa2, 0u, vb0, vb1, d);
                o_acc[nt][0] = fmaf(d[0], psc_g, o_acc[nt][0]);
                o_acc[nt][1] = fmaf(d[1], psc_g, o_acc[nt][1]);
            }
            __syncthreads();
        }

        if (sm_row < 8 && (lane & 7) == 0) {
            s_lsum[sm_row] = l_cur;
            s_alpha[sm_row] = m_cur;
        }
        __syncthreads();

        const int qh = kvh * 8 + g;
        if (num_splits == 1) {
            const float l_den = fmaxf(s_lsum[g], 1e-6f);
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int d = (warp_id << 6) + (nt << 3) + 2 * t;
                const size_t out_idx = (row_cur * 16 + qh) * 256 + d;
                const float v0 = (o_acc[nt][0] / l_den) * sigmoid_f(gate_in[out_idx]);
                const float v1 = (o_acc[nt][1] / l_den) * sigmoid_f(gate_in[out_idx + 1]);
                *reinterpret_cast<float2*>(&out[out_idx]) = make_float2(v0, v1);
                if (out_fp16 != nullptr) {
                    *reinterpret_cast<__half2*>(&out_fp16[out_idx]) = __floats2half2_rn(v0, v1);
                }
            }
        } else {
            const size_t ml_idx = (row_cur * 16 + qh) * num_splits + split;
            if (warp_id == 0 && t == 0) {
                partial_m[ml_idx] = s_alpha[g];
                partial_l[ml_idx] = s_lsum[g];
            }
            const bool live = (s_lsum[g] > 0.0f);
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int d = (warp_id << 6) + (nt << 3) + 2 * t;
                const size_t po_idx = ml_idx * 256 + d;
                *reinterpret_cast<float2*>(&partial_out[po_idx]) =
                    live ? make_float2(o_acc[nt][0], o_acc[nt][1]) : make_float2(0.0f, 0.0f);
            }
        }
        __syncthreads();
    }

    pdl_launch_dependents();
}

extern "C" __global__ __launch_bounds__(128, 2) void full_attn_flash_fp8_qsa_sparse_prefill_pair2_v34_sm120(
    const float* __restrict__ q_rot,
    const float* __restrict__ gate_in,
    const uint8_t* __restrict__ k_cache_fp8,
    const float* __restrict__ k_scales,
    const uint8_t* __restrict__ v_cache_fp8,
    const float* __restrict__ v_scales,
    const int32_t* __restrict__ selected_blocks,
    const int32_t* __restrict__ num_selected,
    float* __restrict__ out,
    int start_pos,
    int B
) {
    __shared__ __align__(128) uint8_t s_q[16][256];
    __shared__ __align__(128) uint8_t s_kv[32][256];
    __shared__ __align__(16) uint8_t s_p[16][32];
    __shared__ float s_qsc[16];
    __shared__ float s_ksc[32];
    __shared__ float s_vsc[32];
    __shared__ __align__(16) float s_sc[4][16][32];
    __shared__ float s_alpha[16];
    __shared__ float s_psc[16];
    __shared__ float s_mcur[16];
    __shared__ float s_lsum[16];
    __shared__ int32_t s_ublk[1024];
    __shared__ uint8_t s_umask[1024];
    __shared__ int32_t s_kpos[32];
    __shared__ uint8_t s_kmask[32];
    __shared__ int32_t s_n_union;

    pdl_wait_primary();

    const int kvh = blockIdx.x;
    const int b0 = blockIdx.y * 2;
    if (kvh >= 2 || b0 >= B) {
        pdl_launch_dependents();
        return;
    }

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int sm_row = (warp << 2) + (lane >> 3);

    const int b1 = b0 + 1;
    const bool has_b1 = (b1 < B);
    const int qpos0 = start_pos + b0;
    const int qpos1 = has_b1 ? (start_pos + b1) : -1;
    const int max_qpos = has_b1 ? qpos1 : qpos0;

    const int ns0 = min(max(num_selected[b0], 0), V26_QSA_SEL);
    const int ns1 = has_b1 ? min(max(num_selected[b1], 0), V26_QSA_SEL) : 0;
    const int32_t* sel0 = selected_blocks + (size_t)b0 * V26_QSA_SEL;
    const int32_t* sel1 = has_b1 ? (selected_blocks + (size_t)b1 * V26_QSA_SEL) : nullptr;

    if (tid == 0) s_n_union = ns0;
    for (int i = tid; i < ns0; i += 128) {
        s_ublk[i] = sel0[i];
        s_umask[i] = 1u;
    }
    __syncthreads();

    if (has_b1 && ns1 > 0) {
        for (int j = tid; j < ns1; j += 128) {
            const int32_t blk = sel1[j];
            if (blk < 0) continue;
            int lo = 0;
            int hi = ns0;
            while (lo < hi) {
                const int mid = (lo + hi) >> 1;
                if (s_ublk[mid] < blk) lo = mid + 1;
                else hi = mid;
            }
            if (lo < ns0 && s_ublk[lo] == blk) {
                s_umask[lo] = 3u;
            } else {
                const int idx = atomicAdd(&s_n_union, 1);
                if (idx < 1024) {
                    s_ublk[idx] = blk;
                    s_umask[idx] = 2u;
                }
            }
        }
        __syncthreads();
    }
    const int n_union = min(s_n_union, 1024);
    const int pair_kv_tiles = (n_union + 7) >> 3;

    {
        const int qr = tid >> 3;
        const int seg = (tid & 7) << 5;
        const bool live = (qr < 8) || has_b1;
        const int b_cur = (qr < 8) ? b0 : b1;
        const int qh = kvh * 8 + (qr & 7);
        const float* src = q_rot + ((size_t)b_cur * 16 + qh) * 256 + seg;
        float vals[32];
        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            const float v = live ? src[i] : 0.0f;
            vals[i] = v;
            amax = fmaxf(amax, fabsf(v));
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
        const float sc = (amax > 1e-30f) ? (amax * (1.0f / 448.0f)) : 1.0f;
        const float inv = (amax > 1e-30f) ? (448.0f / amax) : 0.0f;
        if ((tid & 7) == 0) s_qsc[qr] = sc;
        const int q_sw = (qr & 7) << 4;
        #pragma unroll
        for (int i = 0; i < 32; i += 4) {
            const uint32_t pk4 =
                (uint32_t)f32_to_fp8_e4m3_sm120(vals[i] * inv)
                | ((uint32_t)f32_to_fp8_e4m3_sm120(vals[i + 1] * inv) << 8)
                | ((uint32_t)f32_to_fp8_e4m3_sm120(vals[i + 2] * inv) << 16)
                | ((uint32_t)f32_to_fp8_e4m3_sm120(vals[i + 3] * inv) << 24);
            *reinterpret_cast<uint32_t*>(&s_q[qr][(seg + i) ^ q_sw]) = pk4;
        }
    }
    if (tid < 16) {
        s_mcur[tid] = -1e30f;
        s_lsum[tid] = 0.0f;
    }
    __syncthreads();

    float o_acc[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        o_acc[nt][0] = 0.0f; o_acc[nt][1] = 0.0f;
        o_acc[nt][2] = 0.0f; o_acc[nt][3] = 0.0f;
    }

    const int sw_g = (g & 7) << 4;
    #pragma unroll 1
    for (int kt = 0; kt < pair_kv_tiles; ++kt) {
        const int u_base = kt << 3;
        if (tid < 32) {
            const int u = u_base + (tid >> 2);
            const int blk = (u < n_union) ? s_ublk[u] : -1;
            const int kp = (blk >= 0) ? ((blk << 2) + (tid & 3)) : -1;
            const bool ok = (kp >= 0) && (kp <= max_qpos);
            s_kpos[tid] = ok ? kp : 0x7fffffff;
            s_kmask[tid] = ok ? s_umask[u] : 0u;
            s_ksc[tid] = ok ? k_scales[(size_t)kp * 2 + kvh] : 0.0f;
            s_vsc[tid] = ok ? v_scales[(size_t)kp * 2 + kvh] : 0.0f;
        }
        __syncthreads();

        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int idx = pass * 128 + tid;
            const int r = idx >> 4;
            const int col = (idx & 15) << 4;
            const int kp = s_kpos[r];
            const bool ok = (kp <= max_qpos);
            const size_t kv_off = ok ? ((((size_t)kp * 2 + kvh) * 256) + col) : 0u;
            cp_async_cg_16b_l2_256b_zero_sm120a(&s_kv[r][col ^ ((r & 7) << 4)], k_cache_fp8 + kv_off, ok);
        }
        v9p_cp_async_commit();
        v9p_cp_async_wait<0>();
        __syncthreads();

        float s_tile[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            s_tile[nt][0] = 0.0f; s_tile[nt][1] = 0.0f;
            s_tile[nt][2] = 0.0f; s_tile[nt][3] = 0.0f;
        }
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int doff = (warp << 6) + (ks << 5) + (t << 2);
            const int d0s = doff ^ sw_g;
            const int d1s = (doff + 16) ^ sw_g;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_q[g][d0s]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_q[g + 8][d0s]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_q[g][d1s]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_q[g + 8][d1s]);
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int kr = (nt << 3) + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_kv[kr][d0s]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_kv[kr][d1s]);
                mma_m16n8k32_e4m3_f32_v34(a0, a1, a2, a3, b0, b1, s_tile[nt]);
            }
        }
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int col = (nt << 3) + (t << 1);
            s_sc[warp][g][attn_sc32_swz_sm120a(g, col)]             = s_tile[nt][0];
            s_sc[warp][g][attn_sc32_swz_sm120a(g, col + 1)]         = s_tile[nt][1];
            s_sc[warp][g + 8][attn_sc32_swz_sm120a(g + 8, col)]     = s_tile[nt][2];
            s_sc[warp][g + 8][attn_sc32_swz_sm120a(g + 8, col + 1)] = s_tile[nt][3];
        }
        __syncthreads();

        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int idx = pass * 128 + tid;
            const int r = idx >> 4;
            const int col = (idx & 15) << 4;
            const int kp = s_kpos[r];
            const bool ok = (kp <= max_qpos);
            const size_t kv_off = ok ? ((((size_t)kp * 2 + kvh) * 256) + col) : 0u;
            cp_async_cg_16b_l2_256b_zero_sm120a(&s_kv[r][col ^ ((r & 7) << 4)], v_cache_fp8 + kv_off, ok);
        }
        v9p_cp_async_commit();

        {
            const int c_base = (lane & 7) << 2;
            const int q_pos_r = (sm_row < 8) ? qpos0 : qpos1;
            const uint8_t row_bit = (sm_row < 8) ? 1u : 2u;
            const float qsc_r = s_qsc[sm_row];
            float sv[4];
            float rmax = -1e30f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int col = c_base + j;
                const int swc = attn_sc32_swz_sm120a(sm_row, col);
                const bool ok = (s_kpos[col] <= q_pos_r) && ((s_kmask[col] & row_bit) != 0);
                const float sc = ok
                    ? (s_sc[0][sm_row][swc] + s_sc[1][sm_row][swc] + s_sc[2][sm_row][swc] + s_sc[3][sm_row][swc]) * qsc_r * s_ksc[col]
                    : -1e30f;
                sv[j] = sc;
                rmax = fmaxf(rmax, sc);
            }
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 4));
            const float m_old = s_mcur[sm_row];
            const float m_new = fmaxf(m_old, rmax);
            const float alpha = (m_old > -1e29f) ? __expf(m_old - m_new) : 0.0f;
            float psum = 0.0f;
            float pv[4];
            float pvmax = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int col = c_base + j;
                const bool ok = (s_kpos[col] <= q_pos_r) && ((s_kmask[col] & row_bit) != 0);
                const float p = ok ? __expf(sv[j] - m_new) : 0.0f;
                psum += p;
                pv[j] = p * s_vsc[col];
                pvmax = fmaxf(pvmax, pv[j]);
            }
            psum += __shfl_xor_sync(0xffffffffu, psum, 1);
            psum += __shfl_xor_sync(0xffffffffu, psum, 2);
            psum += __shfl_xor_sync(0xffffffffu, psum, 4);
            pvmax = fmaxf(pvmax, __shfl_xor_sync(0xffffffffu, pvmax, 1));
            pvmax = fmaxf(pvmax, __shfl_xor_sync(0xffffffffu, pvmax, 2));
            pvmax = fmaxf(pvmax, __shfl_xor_sync(0xffffffffu, pvmax, 4));
            const float psc = (pvmax > 1e-30f) ? (pvmax * (1.0f / 448.0f)) : 1.0f;
            const float pinv = (pvmax > 1e-30f) ? (448.0f / pvmax) : 0.0f;
            *reinterpret_cast<uint32_t*>(&s_p[sm_row][c_base]) =
                (uint32_t)f32_to_fp8_e4m3_sm120(pv[0] * pinv)
                | ((uint32_t)f32_to_fp8_e4m3_sm120(pv[1] * pinv) << 8)
                | ((uint32_t)f32_to_fp8_e4m3_sm120(pv[2] * pinv) << 16)
                | ((uint32_t)f32_to_fp8_e4m3_sm120(pv[3] * pinv) << 24);
            if ((lane & 7) == 0) {
                s_alpha[sm_row] = alpha;
                s_psc[sm_row] = psc;
                s_mcur[sm_row] = m_new;
                s_lsum[sm_row] = s_lsum[sm_row] * alpha + psum;
            }
        }
        v9p_cp_async_wait<0>();
        __syncthreads();

        const float a_lo = s_alpha[g];
        const float a_hi = s_alpha[g + 8];
        const float psc_lo = s_psc[g];
        const float psc_hi = s_psc[g + 8];
        const int po = t << 2;
        const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&s_p[g][po]);
        const uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&s_p[g + 8][po]);
        const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&s_p[g][po + 16]);
        const uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&s_p[g + 8][po + 16]);
        const int sub = g & 3;
        const int vr0 = po + sub;
        const int vr1 = po + 16 + sub;
        const int sw0 = (vr0 & 7) << 4;
        const int sw1 = (vr1 & 7) << 4;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            o_acc[nt][0] *= a_lo;
            o_acc[nt][1] *= a_lo;
            o_acc[nt][2] *= a_hi;
            o_acc[nt][3] *= a_hi;
            const int d0 = (warp << 6) + (nt << 3) + (g & ~3);
            const uint32_t w0_in = *reinterpret_cast<const uint32_t*>(&s_kv[vr0][d0 ^ sw0]);
            const uint32_t w1_in = *reinterpret_cast<const uint32_t*>(&s_kv[vr1][d0 ^ sw1]);
            const uint32_t vb0 = transpose_4x4_bytes_v36(w0_in, sub);
            const uint32_t vb1 = transpose_4x4_bytes_v36(w1_in, sub);
            float d[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            mma_m16n8k32_e4m3_f32_v34(pa0, pa1, pa2, pa3, vb0, vb1, d);
            o_acc[nt][0] = fmaf(d[0], psc_lo, o_acc[nt][0]);
            o_acc[nt][1] = fmaf(d[1], psc_lo, o_acc[nt][1]);
            o_acc[nt][2] = fmaf(d[2], psc_hi, o_acc[nt][2]);
            o_acc[nt][3] = fmaf(d[3], psc_hi, o_acc[nt][3]);
        }
        __syncthreads();
    }

    const int qh = kvh * 8 + g;
    const float l_lo = fmaxf(s_lsum[g], 1e-6f);
    const float l_hi = fmaxf(s_lsum[g + 8], 1e-6f);
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const int d = (warp << 6) + (nt << 3) + (t << 1);
        const size_t idx0 = ((size_t)b0 * 16 + qh) * 256 + d;
        *reinterpret_cast<float2*>(&out[idx0]) = make_float2(
            (o_acc[nt][0] / l_lo) * sigmoid_f(gate_in[idx0]),
            (o_acc[nt][1] / l_lo) * sigmoid_f(gate_in[idx0 + 1])
        );
        if (has_b1) {
            const size_t idx1 = ((size_t)b1 * 16 + qh) * 256 + d;
            *reinterpret_cast<float2*>(&out[idx1]) = make_float2(
                (o_acc[nt][2] / l_hi) * sigmoid_f(gate_in[idx1]),
                (o_acc[nt][3] / l_hi) * sigmoid_f(gate_in[idx1 + 1])
            );
        }
    }

    pdl_launch_dependents();
}

extern "C" __global__ __launch_bounds__(128, 3) void full_attn_flash_fp8_qsa_sparse_pair2_bf16g_quant_v34_sm120(
    const uint8_t* __restrict__ q_rot_fp8,
    const float* __restrict__ q_scales,
    const __nv_bfloat16* __restrict__ q_and_gate,
    const uint8_t* __restrict__ k_cache_fp8,
    const float* __restrict__ k_scales,
    const uint8_t* __restrict__ v_cache_fp8,
    const float* __restrict__ v_scales,
    const int32_t* __restrict__ selected_blocks,
    const int32_t* __restrict__ num_selected,
    uint8_t* __restrict__ dst_packed,
    uint8_t* __restrict__ dst_swz,
    float act_ts,
    int start_pos,
    int B,
    int M_padded,
    int dst_row_offset
) {
    __shared__ __align__(128) uint8_t s_q[16][256];
    __shared__ __align__(128) uint8_t s_kv[32][256];
    __shared__ __align__(16) uint8_t s_p[16][32];
    __shared__ float s_qsc[16];
    __shared__ float s_ksc[32];
    __shared__ float s_vsc[32];
    __shared__ float s_sc[4][16][36];
    __shared__ float s_alpha[16];
    __shared__ float s_psc[16];
    __shared__ float s_mcur[16];
    __shared__ float s_lsum[16];
    __shared__ int32_t s_ublk[1024];
    __shared__ uint8_t s_umask[1024];
    __shared__ int32_t s_kpos[32];
    __shared__ uint8_t s_kmask[32];
    __shared__ int32_t s_n_union;

    pdl_wait_primary();

    const int b0 = blockIdx.x * 2;
    const int kvh = blockIdx.y;
    const int total_end = dst_row_offset + B;
    const int rows_padded = ((M_padded > total_end ? M_padded : total_end) + 127) & ~127;
    const int ob0 = b0 + dst_row_offset;
    const int ob1 = ob0 + 1;
    if (kvh >= 2 || ob0 >= rows_padded) {
        pdl_launch_dependents();
        return;
    }

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int sm_row = (warp << 2) + (lane >> 3);

    const int b1 = b0 + 1;

    if (b0 >= B) {
        const int qh = kvh * 8 + g;
        #pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            const int k_block = (qh << 4) + (warp << 2) + pair;
            const int d0 = (warp << 6) + (pair << 4) + (t << 1);
            const int d1 = d0 + 8;
            if (t == 0) {
                const size_t tile_k = (size_t)(k_block >> 2);
                const size_t k_inner = (size_t)(k_block & 3);
                const size_t sw0 = ((size_t)(ob0 >> 7) * 64 + tile_k) * 512 + (size_t)(ob0 & 31) * 16 + (size_t)((ob0 & 127) >> 5) * 4 + k_inner;
                dst_swz[sw0] = 0u;
                if (ob1 < rows_padded) {
                    const size_t sw1 = ((size_t)(ob1 >> 7) * 64 + tile_k) * 512 + (size_t)(ob1 & 31) * 16 + (size_t)((ob1 & 127) >> 5) * 4 + k_inner;
                    dst_swz[sw1] = 0u;
                }
            }
            if (ob0 < M_padded) {
                const size_t base0 = (size_t)ob0 * 2048 + (size_t)qh * 128;
                dst_packed[base0 + (d0 >> 1)] = 0u;
                dst_packed[base0 + (d1 >> 1)] = 0u;
            }
            if (ob1 < M_padded) {
                const size_t base1 = (size_t)ob1 * 2048 + (size_t)qh * 128;
                dst_packed[base1 + (d0 >> 1)] = 0u;
                dst_packed[base1 + (d1 >> 1)] = 0u;
            }
        }
        pdl_launch_dependents();
        return;
    }
    const bool has_b1 = (b1 < B);
    const int qpos0 = start_pos + b0;
    const int qpos1 = has_b1 ? (start_pos + b1) : -1;
    const int max_qpos = has_b1 ? qpos1 : qpos0;

    const int ns0 = min(max(num_selected[b0], 0), V26_QSA_SEL);
    const int ns1 = has_b1 ? min(max(num_selected[b1], 0), V26_QSA_SEL) : 0;
    const int32_t* sel0 = selected_blocks + (size_t)b0 * V26_QSA_SEL;
    const int32_t* sel1 = has_b1 ? (selected_blocks + (size_t)b1 * V26_QSA_SEL) : nullptr;

    if (tid == 0) s_n_union = ns0;
    for (int i = tid; i < ns0; i += 128) {
        s_ublk[i] = sel0[i];
        s_umask[i] = 1u;
    }
    __syncthreads();

    if (has_b1 && ns1 > 0) {
        for (int j = tid; j < ns1; j += 128) {
            const int32_t blk = sel1[j];
            if (blk < 0) continue;
            int lo = 0;
            int hi = ns0;
            while (lo < hi) {
                const int mid = (lo + hi) >> 1;
                if (s_ublk[mid] < blk) lo = mid + 1;
                else hi = mid;
            }
            if (lo < ns0 && s_ublk[lo] == blk) {
                s_umask[lo] = 3u;
            } else {
                const int idx = atomicAdd(&s_n_union, 1);
                if (idx < 1024) {
                    s_ublk[idx] = blk;
                    s_umask[idx] = 2u;
                }
            }
        }
        __syncthreads();
    }
    const int n_union = min(s_n_union, 1024);
    const int pair_kv_tiles = (n_union + 7) >> 3;

    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int u = pass * 128 + tid;
        const int qr = u >> 4;
        const int col16 = (u & 15) << 4;
        const bool live = (qr < 8) || has_b1;
        const int b_cur = (qr < 8) ? b0 : b1;
        const int qh = kvh * 8 + (qr & 7);
        *reinterpret_cast<uint4*>(&s_q[qr][col16 ^ ((qr & 7) << 4)]) = live
            ? *reinterpret_cast<const uint4*>(q_rot_fp8 + ((size_t)b_cur * 16 + qh) * 256 + col16)
            : make_uint4(0u, 0u, 0u, 0u);
    }
    if (tid < 16) {
        const bool live = (tid < 8) || has_b1;
        const int b_cur = (tid < 8) ? b0 : b1;
        const int qh = kvh * 8 + (tid & 7);
        s_qsc[tid] = live ? q_scales[(size_t)b_cur * 16 + qh] : 1.0f;
    }
    if (tid < 16) {
        s_mcur[tid] = -1e30f;
        s_lsum[tid] = 0.0f;
    }
    __syncthreads();

    float o_acc[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        o_acc[nt][0] = 0.0f; o_acc[nt][1] = 0.0f;
        o_acc[nt][2] = 0.0f; o_acc[nt][3] = 0.0f;
    }

    #pragma unroll 1
    for (int kt = 0; kt < pair_kv_tiles; ++kt) {
        const int u_base = kt << 3;
        if (tid < 32) {
            const int u = u_base + (tid >> 2);
            const int blk = (u < n_union) ? s_ublk[u] : -1;
            const int kp = (blk >= 0) ? ((blk << 2) + (tid & 3)) : -1;
            const bool ok = (kp >= 0) && (kp <= max_qpos);
            s_kpos[tid] = ok ? kp : 0x7fffffff;
            s_kmask[tid] = ok ? s_umask[u] : 0u;
            s_ksc[tid] = ok ? k_scales[(size_t)kp * 2 + kvh] : 0.0f;
            s_vsc[tid] = ok ? v_scales[(size_t)kp * 2 + kvh] : 0.0f;
        }
        __syncthreads();

        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int idx = pass * 128 + tid;
            const int r = idx >> 4;
            const int col = (idx & 15) << 4;
            const int kp = s_kpos[r];
            const bool ok = (kp <= max_qpos);
            const size_t kv_off = ok ? ((((size_t)kp * 2 + kvh) * 256) + col) : 0;
            *reinterpret_cast<uint4*>(&s_kv[r][col ^ ((r & 7) << 4)]) = ok
                ? *reinterpret_cast<const uint4*>(k_cache_fp8 + kv_off)
                : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        float s_tile[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            s_tile[nt][0] = 0.0f; s_tile[nt][1] = 0.0f;
            s_tile[nt][2] = 0.0f; s_tile[nt][3] = 0.0f;
        }
        const int sw_g = (g & 7) << 4;
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int doff = (warp << 6) + (ks << 5) + (t << 2);
            const int d0s = doff ^ sw_g;
            const int d1s = (doff + 16) ^ sw_g;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_q[g][d0s]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_q[g + 8][d0s]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_q[g][d1s]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_q[g + 8][d1s]);
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int kr = (nt << 3) + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_kv[kr][d0s]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_kv[kr][d1s]);
                mma_m16n8k32_e4m3_f32_v34(a0, a1, a2, a3, b0, b1, s_tile[nt]);
            }
        }
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int c = (nt << 3) + (t << 1);
            s_sc[warp][g][c]          = s_tile[nt][0];
            s_sc[warp][g][c + 1]      = s_tile[nt][1];
            s_sc[warp][g + 8][c]      = s_tile[nt][2];
            s_sc[warp][g + 8][c + 1]  = s_tile[nt][3];
        }
        __syncthreads();

        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int idx = pass * 128 + tid;
            const int r = idx >> 4;
            const int col = (idx & 15) << 4;
            const int kp = s_kpos[r];
            const bool ok = (kp <= max_qpos);
            const size_t kv_off = ok ? ((((size_t)kp * 2 + kvh) * 256) + col) : 0;
            *reinterpret_cast<uint4*>(&s_kv[r][col ^ ((r & 7) << 4)]) = ok
                ? *reinterpret_cast<const uint4*>(v_cache_fp8 + kv_off)
                : make_uint4(0u, 0u, 0u, 0u);
        }

        {
            const int c_base = (lane & 7) << 2;
            const int q_pos_r = (sm_row < 8) ? qpos0 : qpos1;
            const uint8_t row_bit = (sm_row < 8) ? 1u : 2u;
            const float qsc_r = s_qsc[sm_row];
            float sv[4];
            float rmax = -1e30f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = c_base + j;
                const bool ok = (s_kpos[c] <= q_pos_r) && ((s_kmask[c] & row_bit) != 0);
                const float sc = ok
                    ? (s_sc[0][sm_row][c] + s_sc[1][sm_row][c] + s_sc[2][sm_row][c] + s_sc[3][sm_row][c]) * qsc_r * s_ksc[c]
                    : -1e30f;
                sv[j] = sc;
                rmax = fmaxf(rmax, sc);
            }
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 4));
            const float m_old = s_mcur[sm_row];
            const float m_new = fmaxf(m_old, rmax);
            const float alpha = (m_old > -1e29f) ? __expf(m_old - m_new) : 0.0f;
            float psum = 0.0f;
            float pv[4];
            float pvmax = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = c_base + j;
                const bool ok = (s_kpos[c] <= q_pos_r) && ((s_kmask[c] & row_bit) != 0);
                const float p = ok ? __expf(sv[j] - m_new) : 0.0f;
                psum += p;
                pv[j] = p * s_vsc[c];
                pvmax = fmaxf(pvmax, pv[j]);
            }
            psum += __shfl_xor_sync(0xffffffffu, psum, 1);
            psum += __shfl_xor_sync(0xffffffffu, psum, 2);
            psum += __shfl_xor_sync(0xffffffffu, psum, 4);
            pvmax = fmaxf(pvmax, __shfl_xor_sync(0xffffffffu, pvmax, 1));
            pvmax = fmaxf(pvmax, __shfl_xor_sync(0xffffffffu, pvmax, 2));
            pvmax = fmaxf(pvmax, __shfl_xor_sync(0xffffffffu, pvmax, 4));
            const float psc = (pvmax > 1e-30f) ? (pvmax * (1.0f / 448.0f)) : 1.0f;
            const float pinv = (pvmax > 1e-30f) ? (448.0f / pvmax) : 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                s_p[sm_row][c_base + j] = f32_to_fp8_e4m3_sm120(pv[j] * pinv);
            }
            if ((lane & 7) == 0) {
                s_alpha[sm_row] = alpha;
                s_psc[sm_row] = psc;
                s_mcur[sm_row] = m_new;
                s_lsum[sm_row] = s_lsum[sm_row] * alpha + psum;
            }
        }
        __syncthreads();

        const float a_lo = s_alpha[g];
        const float a_hi = s_alpha[g + 8];
        const float psc_lo = s_psc[g];
        const float psc_hi = s_psc[g + 8];
        const int po = t << 2;
        const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&s_p[g][po]);
        const uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&s_p[g + 8][po]);
        const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&s_p[g][po + 16]);
        const uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&s_p[g + 8][po + 16]);
        const int sub = g & 3;
        const int base_lane = lane & ~12;
        const uint32_t bsh = (uint32_t)(sub << 3);
        const int vr0 = po + sub;
        const int vr1 = po + 16 + sub;
        const int sw0 = (vr0 & 7) << 4;
        const int sw1 = (vr1 & 7) << 4;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            o_acc[nt][0] *= a_lo;
            o_acc[nt][1] *= a_lo;
            o_acc[nt][2] *= a_hi;
            o_acc[nt][3] *= a_hi;
            const int d0 = (warp << 6) + (nt << 3) + (g & ~3);
            const uint32_t w0_in = *reinterpret_cast<const uint32_t*>(&s_kv[vr0][d0 ^ sw0]);
            const uint32_t w1_in = *reinterpret_cast<const uint32_t*>(&s_kv[vr1][d0 ^ sw1]);
            const uint32_t v00 = __shfl_sync(0xffffffffu, w0_in, base_lane + 0);
            const uint32_t v01 = __shfl_sync(0xffffffffu, w0_in, base_lane + 4);
            const uint32_t v02 = __shfl_sync(0xffffffffu, w0_in, base_lane + 8);
            const uint32_t v03 = __shfl_sync(0xffffffffu, w0_in, base_lane + 12);
            const uint32_t vb0 =
                ((v00 >> bsh) & 0xffu) |
                (((v01 >> bsh) & 0xffu) << 8) |
                (((v02 >> bsh) & 0xffu) << 16) |
                (((v03 >> bsh) & 0xffu) << 24);
            const uint32_t v10 = __shfl_sync(0xffffffffu, w1_in, base_lane + 0);
            const uint32_t v11 = __shfl_sync(0xffffffffu, w1_in, base_lane + 4);
            const uint32_t v12 = __shfl_sync(0xffffffffu, w1_in, base_lane + 8);
            const uint32_t v13 = __shfl_sync(0xffffffffu, w1_in, base_lane + 12);
            const uint32_t vb1 =
                ((v10 >> bsh) & 0xffu) |
                (((v11 >> bsh) & 0xffu) << 8) |
                (((v12 >> bsh) & 0xffu) << 16) |
                (((v13 >> bsh) & 0xffu) << 24);
            float d[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            mma_m16n8k32_e4m3_f32_v34(pa0, pa1, pa2, pa3, vb0, vb1, d);
            o_acc[nt][0] = fmaf(d[0], psc_lo, o_acc[nt][0]);
            o_acc[nt][1] = fmaf(d[1], psc_lo, o_acc[nt][1]);
            o_acc[nt][2] = fmaf(d[2], psc_hi, o_acc[nt][2]);
            o_acc[nt][3] = fmaf(d[3], psc_hi, o_acc[nt][3]);
        }
        __syncthreads();
    }

    const int qh = kvh * 8 + g;
    const float inv_l_lo = 1.0f / fmaxf(s_lsum[g], 1e-6f);
    const float inv_l_hi = 1.0f / fmaxf(s_lsum[g + 8], 1e-6f);
    const __nv_bfloat16* gate0_base = q_and_gate + ((size_t)b0 * 16 + qh) * 512 + 256;
    const __nv_bfloat16* gate1_base = q_and_gate + ((size_t)b1 * 16 + qh) * 512 + 256;
    const size_t pk0_base = (size_t)ob0 * 2048 + (size_t)qh * 128;
    const size_t pk1_base = (size_t)ob1 * 2048 + (size_t)qh * 128;
    #pragma unroll
    for (int pair = 0; pair < 4; ++pair) {
        const int nt0 = pair << 1;
        const int nt1 = nt0 + 1;
        const int d0 = (warp << 6) + (pair << 4) + (t << 1);
        const int d1 = d0 + 8;
        const int k_block = (qh << 4) + (warp << 2) + pair;
        const size_t tile_k = (size_t)(k_block >> 2);
        const size_t k_inner = (size_t)(k_block & 3);

        const float2 g0a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gate0_base + d0));
        const float2 g0b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gate0_base + d1));
        const float r0 = (o_acc[nt0][0] * inv_l_lo) * sigmoid_f(g0a.x);
        const float r1 = (o_acc[nt0][1] * inv_l_lo) * sigmoid_f(g0a.y);
        const float r2 = (o_acc[nt1][0] * inv_l_lo) * sigmoid_f(g0b.x);
        const float r3 = (o_acc[nt1][1] * inv_l_lo) * sigmoid_f(g0b.y);
        float amax0 = fmaxf(fmaxf(fabsf(r0), fabsf(r1)), fmaxf(fabsf(r2), fabsf(r3)));
        amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffffu, amax0, 1));
        amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffffu, amax0, 2));
        const uint8_t sc0 = f32_to_fp8_e4m3_sm120((act_ts > 0.0f) ? ((amax0 * (1.0f / 6.0f)) / act_ts) : 0.0f);
        if (t == 0 && ob0 < rows_padded) {
            const size_t sw0 = ((size_t)(ob0 >> 7) * 64 + tile_k) * 512
                + (size_t)(ob0 & 31) * 16 + (size_t)((ob0 & 127) >> 5) * 4 + k_inner;
            dst_swz[sw0] = sc0;
        }
        if (ob0 < M_padded) {
            const float eff0 = fp8x2_to_f2((uint16_t)sc0).x * act_ts;
            const float inv0 = (eff0 > 1e-30f) ? (1.0f / eff0) : 0.0f;
            dst_packed[pk0_base + (d0 >> 1)] = encode_e2m1x2_hw_sm120(r0 * inv0, r1 * inv0);
            dst_packed[pk0_base + (d1 >> 1)] = encode_e2m1x2_hw_sm120(r2 * inv0, r3 * inv0);
        }

        if (has_b1 || dst_row_offset == 0) {
            float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
            if (has_b1) {
                const float2 g1a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gate1_base + d0));
                const float2 g1b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gate1_base + d1));
                q0 = (o_acc[nt0][2] * inv_l_hi) * sigmoid_f(g1a.x);
                q1 = (o_acc[nt0][3] * inv_l_hi) * sigmoid_f(g1a.y);
                q2 = (o_acc[nt1][2] * inv_l_hi) * sigmoid_f(g1b.x);
                q3 = (o_acc[nt1][3] * inv_l_hi) * sigmoid_f(g1b.y);
            }
            float amax1 = has_b1 ? fmaxf(fmaxf(fabsf(q0), fabsf(q1)), fmaxf(fabsf(q2), fabsf(q3))) : 0.0f;
            amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffffu, amax1, 1));
            amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffffu, amax1, 2));
            const uint8_t sc1 = has_b1
                ? f32_to_fp8_e4m3_sm120((act_ts > 0.0f) ? ((amax1 * (1.0f / 6.0f)) / act_ts) : 0.0f)
                : 0u;
            if (t == 0 && ob1 < rows_padded) {
                const size_t sw1 = ((size_t)(ob1 >> 7) * 64 + tile_k) * 512
                    + (size_t)(ob1 & 31) * 16 + (size_t)((ob1 & 127) >> 5) * 4 + k_inner;
                dst_swz[sw1] = sc1;
            }
            if (ob1 < M_padded) {
                const float eff1 = fp8x2_to_f2((uint16_t)sc1).x * act_ts;
                const float inv1 = (has_b1 && eff1 > 1e-30f) ? (1.0f / eff1) : 0.0f;
                dst_packed[pk1_base + (d0 >> 1)] = has_b1 ? encode_e2m1x2_hw_sm120(q0 * inv1, q1 * inv1) : 0u;
                dst_packed[pk1_base + (d1 >> 1)] = has_b1 ? encode_e2m1x2_hw_sm120(q2 * inv1, q3 * inv1) : 0u;
            }
        }
    }

    pdl_launch_dependents();
}

#ifdef QWEN4_PRO6000_SM120A
extern "C" __global__ __launch_bounds__(128, 8) void qsa_indexer_prep_pool_mrope3d_fp8_ring_sm120(
    const float* __restrict__ index_qk,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const int32_t* __restrict__ pos_t,
    const int32_t* __restrict__ pos_h,
    const int32_t* __restrict__ pos_w,
    const int32_t* __restrict__ row_slot,
    __nv_bfloat16* __restrict__ idx_q_out,
    __nv_bfloat16* __restrict__ raw_k_buf,
    uint8_t* __restrict__ pooled_k_fp8,
    float* __restrict__ pooled_k_scales,
    int max_tokens,
    float eps,
    int B,
    unsigned raw_mask
)
#else
extern "C" __global__ __launch_bounds__(128, 8) void qsa_indexer_prep_pool_mrope3d_fp8_v35_sm120(
    const float* __restrict__ index_qk,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const int32_t* __restrict__ pos_t,
    const int32_t* __restrict__ pos_h,
    const int32_t* __restrict__ pos_w,
    const int32_t* __restrict__ row_slot,
    __nv_bfloat16* __restrict__ idx_q_out,
    __nv_bfloat16* __restrict__ raw_k_buf,
    uint8_t* __restrict__ pooled_k_fp8,
    float* __restrict__ pooled_k_scales,
    int max_tokens,
    float eps,
    int B
)
#endif
{
#ifndef QWEN4_PRO6000_SM120A
    constexpr unsigned raw_mask = ~0u;
#endif
    __shared__ float s_k[4][128];
    __shared__ int32_t s_src[4];
    __shared__ float s_amax[4];

    pdl_wait_primary();

    const int b = blockIdx.x;
    if (b < B) {
        const int tid = threadIdx.x;
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int pt = pos_t[b];
        const int ph = (pos_h != nullptr) ? pos_h[b] : pt;
        const int pw = (pos_w != nullptr) ? pos_w[b] : pt;
        const int slot = (row_slot != nullptr) ? row_slot[b] : 0;

        float x0, x1, x2, x3;
        idx_head_norm_rope_v26(
            index_qk + (size_t)b * 640u + warp * 128u, q_norm_w, pt, ph, pw, eps, lane, x0, x1, x2, x3
        );
        __nv_bfloat16* q_dst = idx_q_out + ((size_t)b * 4u + warp) * 128u;
        q_dst[lane]      = __float2bfloat16_rn(x0);
        q_dst[lane + 32] = __float2bfloat16_rn(x1);
        q_dst[lane + 64] = __float2bfloat16_rn(x2);
        q_dst[lane + 96] = __float2bfloat16_rn(x3);

        const int d = warp;
        const int bd = b - d;
        const bool in_block = d <= (pt & 3);
        const bool in_batch = in_block && bd >= 0 && pos_t[bd] == pt - d &&
            ((row_slot != nullptr) ? row_slot[bd] : 0) == slot;
        if (in_batch) {
            const int pt_d = pt - d;
            const int ph_d = (pos_h != nullptr) ? pos_h[bd] : pt_d;
            const int pw_d = (pos_w != nullptr) ? pos_w[bd] : pt_d;
            idx_head_norm_rope_v26(
                index_qk + (size_t)bd * 640u + 512u, k_norm_w, pt_d, ph_d, pw_d, eps, lane, x0, x1, x2, x3
            );
            s_k[d][lane]      = x0;
            s_k[d][lane + 32] = x1;
            s_k[d][lane + 64] = x2;
            s_k[d][lane + 96] = x3;
        }
        if (lane == 0) s_src[d] = in_batch ? 1 : (in_block ? 0 : -1);
        __syncthreads();

        if (pt >= 0 && pt < max_tokens) {
            const size_t raw_stride = min((unsigned)max_tokens - 1, raw_mask) + 1u;
            __nv_bfloat16* k_slot = raw_k_buf + (size_t)slot * raw_stride * 128u;
            k_slot[(size_t)(pt & raw_mask) * 128u + tid] = __float2bfloat16_rn(s_k[0][tid]);
            const bool next_in_batch = (b + 1 < B) && pos_t[b + 1] == pt + 1 &&
                ((row_slot != nullptr) ? row_slot[b + 1] : 0) == slot;
            if ((pt & 3) == 3 || !next_in_batch) {
                float sum = 0.0f;
                #pragma unroll
                for (int dd = 3; dd >= 0; --dd) {
                    const int src = s_src[dd];
                    const float v = (src == 1) ? s_k[dd][tid]
                        : ((src == 0) ? __bfloat162float(k_slot[(size_t)((pt - dd) & raw_mask) * 128u + tid]) : 0.0f);
                    sum += v;
                }
                const float mean_v = __fdiv_rn(sum, (float)((pt & 3) + 1));
                float wmax = fabsf(mean_v);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    wmax = fmaxf(wmax, __shfl_xor_sync(0xffffffffu, wmax, off));
                }
                if (lane == 0) s_amax[warp] = wmax;
                __syncthreads();
                const float bmax = fmaxf(fmaxf(s_amax[0], s_amax[1]), fmaxf(s_amax[2], s_amax[3]));
                const float scale = (bmax > 1e-6f) ? (bmax * (1.0f / 448.0f)) : 1.0f;
                const float inv_scale = (bmax > 1e-6f) ? (448.0f / bmax) : 1.0f;
                const size_t max_blocks = (size_t)((max_tokens + 3) >> 2);
                const size_t blk_idx = (size_t)slot * max_blocks + (size_t)(pt >> 2);
                pooled_k_fp8[blk_idx * 128u + tid] = f32_to_fp8_e4m3_sm120(mean_v * inv_scale);
                if (tid == 0) {
                    pooled_k_scales[blk_idx] = scale;
                }
            }
        }
    }

    pdl_launch_dependents();
}

__device__ __forceinline__ int qsa_hscore_swz(int row, int col) {
    return col ^ (((row & 3) << 3) | ((row >> 2) & 1));
}

#ifdef QWEN4_PRO6000_SM120A
template<int Threads, bool Decode = true>
__device__ __forceinline__ void qsa_ordered_prefix(
    const uint16_t* keys, int n, uint32_t cutoff, int remaining, int need, int32_t* sel, uint32_t* hist
) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    int seen_gt = 0;
    int seen_eq = 0;
    constexpr int width = Decode ? 8 : 4;
    const uint32_t next_high = Decode ? (cutoff | 255u) + 1u : 65536u;
    const int misaligned = Decode ? (reinterpret_cast<uintptr_t>(keys) & 15u) >> 1 : 0;
    for (int base = -misaligned; base < n; base += Threads * width) {
        const int first = base + tid * width;
        uint32_t gt = 0, eq = 0;
        if (first >= 0 && first + width <= n) {
            uint32_t words[width / 2];
            if constexpr (Decode) {
                const uint4 v = __ldg(reinterpret_cast<const uint4*>(keys + first));
                words[0] = v.x;
                words[1] = v.y;
                words[2] = v.z;
                words[3] = v.w;
            } else {
                const uint2 v = reinterpret_cast<const uint2*>(keys)[first >> 2];
                words[0] = v.x;
                words[1] = v.y;
            }
            #pragma unroll
            for (int i = 0; i < width; ++i) {
                const uint32_t key = (words[i >> 1] >> ((i & 1) * 16)) & 65535u;
                gt |= (uint32_t)(key > cutoff && key < next_high) << i;
                eq |= (uint32_t)(key == cutoff) << i;
            }
        } else {
            #pragma unroll
            for (int i = 0; i < width; ++i) {
                if ((unsigned)(first + i) < (unsigned)n) {
                    const uint32_t key = keys[first + i];
                    gt |= (uint32_t)(key > cutoff && key < next_high) << i;
                    eq |= (uint32_t)(key == cutoff) << i;
                }
            }
        }
        const uint32_t local = (__popc(gt) << 16) | __popc(eq);
        uint32_t sum = local;
        #pragma unroll
        for (int offset = 1; offset < 32; offset <<= 1) {
            const uint32_t earlier = __shfl_up_sync(0xffffffffu, sum, offset);
            if (lane >= offset) sum += earlier;
        }
        if (lane == 31) hist[warp] = sum;
        __syncthreads();
        uint32_t before = sum - local, total = 0;
        #pragma unroll
        for (int w = 0; w < Threads / 32; ++w) {
            if (w < warp) before += hist[w];
            total += hist[w];
        }
        int equal_before = seen_eq + (before & 65535);
        int pos = seen_gt + (before >> 16) + min(equal_before, remaining);
        #pragma unroll
        for (int i = 0; i < width; ++i) {
            if ((gt & (1u << i)) || ((eq & (1u << i)) && equal_before++ < remaining)) {
                sel[pos++] = first + i;
            }
        }
        seen_gt += total >> 16;
        seen_eq += total & 65535;
        __syncthreads();
        if (Decode && seen_gt + min(seen_eq, remaining) == need) break;
    }
}

template<int Threads>
__device__ __forceinline__ void qsa_select_ordered(
    int row, int n, const uint16_t* keys, const uint32_t* high,
    int32_t* selected, int32_t* counts, uint32_t* hist, int32_t* pick
) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    int32_t* sel = selected + (size_t)row * V26_QSA_SEL;
    if (tid == 0) counts[row] = min(n, V26_QSA_SEL);
    if (n <= V26_QSA_SEL) {
        for (int i = tid; i < V26_QSA_SEL; i += Threads) sel[i] = i < n ? i : -1;
        return;
    }

    uint32_t cutoff = 0;
    int remaining = V26_QSA_SEL;
    #pragma unroll
    for (int shift = 8; shift >= 0; shift -= 8) {
        const bool known = shift && high != nullptr;
        if (!known) {
            #pragma unroll
            for (int i = tid; i < Threads * 8; i += Threads) hist[i] = 0;
            __syncthreads();
            #pragma unroll 1
            for (int base = 0; base < n; base += Threads * 4) {
                uint32_t data[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int i = base + j * Threads + tid;
                    data[j] = i < n ? keys[i] : 0u;
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int i = base + j * Threads + tid;
                    const uint32_t key = data[j];
                    const bool valid = i < n && (shift || ((key & 0xff00u) == cutoff));
                    if (valid) {
                        const uint32_t digit = (key >> shift) & 255u;
                        atomicAdd(hist + warp * 256 + digit, 1u);
                    }
                }
            }
            __syncthreads();
            #pragma unroll
            for (int digit = tid; digit < 256; digit += Threads) {
                uint32_t count = 0;
                #pragma unroll
                for (int w = 0; w < Threads / 32; ++w) count += hist[w * 256 + digit];
                hist[digit] = count;
            }
            __syncthreads();
        }
        if (tid == 0) {
            int digit = known && Threads == 256 ? 127 : 255;
            const uint32_t* bins = known ? high : hist;
            int need = remaining;
            while (digit && (int)bins[digit] < need) {
                need -= (int)bins[digit--];
            }
            pick[0] = digit;
            pick[1] = need;
        }
        __syncthreads();
        cutoff |= (uint32_t)pick[0] << shift;
        remaining = pick[1];
    }

    qsa_ordered_prefix<Threads, false>(keys, n, cutoff, remaining, V26_QSA_SEL, sel, hist);
}

template<int Threads>
__device__ __forceinline__ void qsa_select_scores(
    const int32_t* positions, const uint16_t* scores, int32_t* selected, int32_t* counts,
    int max_blocks, int stride
) {
    __shared__ __align__(16) uint32_t hist[Threads * 8];
    __shared__ int32_t pick[2];
    pdl_wait_primary();
    const int row = blockIdx.x;
    const int n = min(max_blocks, max(1, (positions[row] + 4) >> 2));
    qsa_select_ordered<Threads>(row, n, scores + (size_t)row * stride, nullptr,
        selected, counts, hist, pick);
    pdl_launch_dependents();
}

extern "C" __global__ __launch_bounds__(128, 2) void qsa_select_ordered_128_pro6000_sm120a(
    const int32_t* positions, const uint16_t* scores, int32_t* selected, int32_t* counts,
    int max_blocks, int stride
) {
    qsa_select_scores<128>(positions, scores, selected, counts, max_blocks, stride);
}

extern "C" __global__ __launch_bounds__(512, 2) void qsa_select_ordered_512_pro6000_sm120a(
    const int32_t* positions, const uint16_t* scores, int32_t* selected, int32_t* counts,
    int max_blocks, int stride
) {
    qsa_select_scores<512>(positions, scores, selected, counts, max_blocks, stride);
}

#define qsa_indexer_score_topk_tc_fp8_v35_sm120 qsa_indexer_score_topk_tc_fp8_split_v35_sm120
#endif
extern "C" __global__ __launch_bounds__(128, 2) void qsa_indexer_score_topk_tc_fp8_v35_sm120(
    const __nv_bfloat16* __restrict__ idx_q,
    const uint8_t* __restrict__ pooled_k_fp8,
    const float* __restrict__ pooled_k_scales,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ row_slot,
    uint16_t* __restrict__ score_scratch_u16,
    int32_t* __restrict__ selected_blocks,
    int32_t* __restrict__ num_selected,
    int max_blocks,
    int score_stride,
    int B
) {
    __shared__ __align__(16) union {
        uint32_t ordered_hist[1024];
        struct {
            union {
                uint32_t q[4][16][32];
                uint32_t k[64][32];
            } qk;
            float hscore[4][16][64];
        } score;
        struct {
            uint32_t lo_hist[256];
            int32_t sel[V26_QSA_SEL];
            int32_t eq_hi_blk[2048];
            uint8_t eq_hi_lo[2048];
        } select;
    } s_phase;
    __shared__ __align__(16) uint32_t s_hi_hist[16][256];
    __shared__ __align__(16) float s_qsc[4][16];
    __shared__ __align__(16) float s_ksc[64];
    __shared__ int32_t s_nb[16];
    __shared__ int32_t s_slot[16];
    __shared__ int32_t s_is_sparse[16];
    __shared__ int32_t s_pick[2];
    __shared__ int32_t s_tile_meta[2];
#ifndef QWEN4_PRO6000_SM120A
    __shared__ int32_t s_wcnt[2][4];
    __shared__ int32_t s_gt_cnt;
    __shared__ int32_t s_eq_hi_cnt;
    __shared__ int32_t s_rem_eq;
#endif

    pdl_wait_primary();

#ifdef QWEN4_PRO6000_SM120A
    if (idx_q == nullptr) {
        qsa_select_ordered<128>(blockIdx.x, min(max_blocks, max(1, (positions[blockIdx.x] + 4) >> 2)),
            score_scratch_u16 + (size_t)blockIdx.x * score_stride, nullptr,
            selected_blocks, num_selected, s_phase.ordered_hist, s_pick);
        pdl_launch_dependents();
        return;
    }
    const bool score_only = gridDim.y > 1;
    const int first = blockIdx.y * 64;
    const int step = gridDim.y * 64;
#else
    constexpr bool score_only = false;
    constexpr int first = 0;
    constexpr int step = 64;
#endif
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    uint16_t* cta_keys = score_scratch_u16 + (size_t)blockIdx.x * 16u * (size_t)score_stride;

    #pragma unroll 1
    for (int q_base = blockIdx.x * 16; q_base < B; q_base += gridDim.x * 16) {
        const int q_cnt = min(16, B - q_base);
        if (tid < 16) {
            if (tid < q_cnt) {
                const int p = positions[q_base + tid];
                const int sl = (row_slot != nullptr) ? row_slot[q_base + tid] : 0;
                const int seq_len = max(1, min(p + 1, max_blocks * 4));
                s_nb[tid] = (seq_len + 3) >> 2;
                s_slot[tid] = sl;
                s_is_sparse[tid] = (seq_len > V26_QSA_DENSE_LEN) ? 1 : 0;
            } else {
                s_nb[tid] = 0;
                s_slot[tid] = 0;
                s_is_sparse[tid] = 0;
            }
        }
        __syncthreads();

        if (tid == 0) {
            int nb_max = 0;
            int first_slot = -1;
            int same = 1;
            for (int r = 0; r < q_cnt; ++r) {
                if (s_is_sparse[r]) {
                    if (s_nb[r] > nb_max) nb_max = s_nb[r];
                    if (first_slot < 0) first_slot = s_slot[r];
                    else if (s_slot[r] != first_slot) same = 0;
                }
            }
            s_tile_meta[0] = nb_max;
            s_tile_meta[1] = same ? first_slot : -1;
        }
        __syncthreads();

        for (int r = 0; r < q_cnt; ++r) {
            if (!s_is_sparse[r] && !score_only) {
                const int nb = s_nb[r];
                int32_t* sel = selected_blocks + (size_t)(q_base + r) * V26_QSA_SEL;
                for (int j = tid; j < V26_QSA_SEL; j += 128) {
                    sel[j] = (j < nb) ? j : -1;
                }
                if (tid == 0) num_selected[q_base + r] = nb;
            }
        }

        const int nb_max = s_tile_meta[0];
        const int tile_slot = s_tile_meta[1];
        if (nb_max == 0) {
            __syncthreads();
            continue;
        }

        #pragma unroll
        for (int pass = 0; pass < 32; ++pass) {
            const int idx = pass * 128 + tid;
            s_hi_hist[idx >> 8][idx & 255] = 0u;
        }
        __syncthreads();

        if (tile_slot >= 0) {
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                uint32_t pk4 = 0u;
                float qsc = 0.0f;
                if (r < q_cnt && s_is_sparse[r]) {
                    const uint2 raw = __ldg(reinterpret_cast<const uint2*>(
                        idx_q + ((size_t)(q_base + r) * 4u + (size_t)warp) * 128u + (size_t)(lane << 2)
                    ));
                    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
                    const float2 f0 = __bfloat1622float2(b2[0]);
                    const float2 f1 = __bfloat1622float2(b2[1]);
                    float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 16));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                    qsc = (amax > 1e-6f) ? (amax * (1.0f / 448.0f)) : 1.0f;
                    const float inv_qsc = (amax > 1e-6f) ? (448.0f / amax) : 1.0f;
                    pk4 = (uint32_t)f32_to_fp8_e4m3_sm120(f0.x * inv_qsc)
                        | ((uint32_t)f32_to_fp8_e4m3_sm120(f0.y * inv_qsc) << 8)
                        | ((uint32_t)f32_to_fp8_e4m3_sm120(f1.x * inv_qsc) << 16)
                        | ((uint32_t)f32_to_fp8_e4m3_sm120(f1.y * inv_qsc) << 24);
                }
                s_phase.score.qk.q[warp][r][lane] = pk4;
                if (lane == 0) {
                    s_qsc[warp][r] = qsc;
                }
            }
            __syncthreads();

            uint32_t q_reg[4][4];
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int doff = (ks << 3) + t;
                q_reg[ks][0] = s_phase.score.qk.q[warp][g][doff];
                q_reg[ks][1] = s_phase.score.qk.q[warp][g + 8][doff];
                q_reg[ks][2] = s_phase.score.qk.q[warp][g][doff + 4];
                q_reg[ks][3] = s_phase.score.qk.q[warp][g + 8][doff + 4];
            }
            const float qsc_g0 = s_qsc[warp][g];
            const float qsc_g1 = s_qsc[warp][g + 8];
            __syncthreads();

            const uint8_t* pk = pooled_k_fp8 + (size_t)tile_slot * (size_t)max_blocks * 128u;
            const float* pksc = pooled_k_scales + (size_t)tile_slot * (size_t)max_blocks;
            const int sw_g = (g & 7) << 2;

            uint4 p_k[4];
            #pragma unroll
            for (int pass = 0; pass < 4; ++pass) {
                const int u = pass * 128 + tid;
                const int kr = u >> 3;
                const int c4 = u & 7;
                const int blk = first + kr;
                p_k[pass] = (blk < nb_max)
                    ? __ldg(reinterpret_cast<const uint4*>(pk + (size_t)blk * 128u) + c4)
                    : make_uint4(0u, 0u, 0u, 0u);
            }
            float p_ksc = (tid < 64 && first + tid < nb_max) ? __ldg(pksc + first + tid) : 0.0f;

            #pragma unroll 1
            for (int blk0 = first; blk0 < nb_max; blk0 += step) {
                #pragma unroll
                for (int pass = 0; pass < 4; ++pass) {
                    const int u = pass * 128 + tid;
                    const int kr = u >> 3;
                    const int c4 = u & 7;
                    const int sw_u32 = (c4 ^ (kr & 7)) << 2;
                    *reinterpret_cast<uint4*>(&s_phase.score.qk.k[kr][sw_u32]) = p_k[pass];
                }
                if (tid < 64) {
                    s_ksc[tid] = p_ksc;
                }
                __syncthreads();

                const int next_blk0 = blk0 + step;
                if (next_blk0 < nb_max) {
                    #pragma unroll
                    for (int pass = 0; pass < 4; ++pass) {
                        const int u = pass * 128 + tid;
                        const int kr = u >> 3;
                        const int c4 = u & 7;
                        const int blk = next_blk0 + kr;
                        p_k[pass] = (blk < nb_max)
                            ? __ldg(reinterpret_cast<const uint4*>(pk + (size_t)blk * 128u) + c4)
                            : make_uint4(0u, 0u, 0u, 0u);
                    }
                    if (tid < 64) {
                        const int blk = next_blk0 + tid;
                        p_ksc = (blk < nb_max) ? __ldg(pksc + blk) : 0.0f;
                    }
                }

                float acc[8][4];
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    acc[nt][0] = 0.0f; acc[nt][1] = 0.0f;
                    acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
                }
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const int doff = (ks << 3) + t;
                    const int p0s = doff ^ sw_g;
                    const int p1s = (doff + 4) ^ sw_g;
                    const uint32_t a0 = q_reg[ks][0];
                    const uint32_t a1 = q_reg[ks][1];
                    const uint32_t a2 = q_reg[ks][2];
                    const uint32_t a3 = q_reg[ks][3];
                    #pragma unroll
                    for (int nt = 0; nt < 8; ++nt) {
                        const int kr = (nt << 3) + g;
                        const uint32_t b0 = s_phase.score.qk.k[kr][p0s];
                        const uint32_t b1 = s_phase.score.qk.k[kr][p1s];
                        mma_m16n8k32_e4m3_f32_v34(a0, a1, a2, a3, b0, b1, acc[nt]);
                    }
                }
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    const int c = (nt << 3) + (t << 1);
                    s_phase.score.hscore[warp][g][qsa_hscore_swz(g, c)]             = fmaxf(acc[nt][0], 0.0f) * qsc_g0;
                    s_phase.score.hscore[warp][g][qsa_hscore_swz(g, c + 1)]         = fmaxf(acc[nt][1], 0.0f) * qsc_g0;
                    s_phase.score.hscore[warp][g + 8][qsa_hscore_swz(g + 8, c)]     = fmaxf(acc[nt][2], 0.0f) * qsc_g1;
                    s_phase.score.hscore[warp][g + 8][qsa_hscore_swz(g + 8, c + 1)] = fmaxf(acc[nt][3], 0.0f) * qsc_g1;
                }
                __syncthreads();

                #pragma unroll
                for (int pass = 0; pass < 8; ++pass) {
                    const int idx = pass * 128 + tid;
                    const int r = idx >> 6;
                    const int c = idx & 63;
                    if (r < q_cnt && s_is_sparse[r]) {
                        const int nb_r = s_nb[r];
                        const int blk = blk0 + c;
                        if (blk < nb_r) {
                            uint16_t key;
                            if (blk == nb_r - 1) {
                                key = 0x7f80u;
                            } else {
                                const int cs = qsa_hscore_swz(r, c);
                                const float raw = (s_phase.score.hscore[0][r][cs]
                                                 + s_phase.score.hscore[1][r][cs]
                                                 + s_phase.score.hscore[2][r][cs]
                                                 + s_phase.score.hscore[3][r][cs])
                                                 * s_ksc[c];
                                const float sc = isfinite(raw) ? raw : 0.0f;
                                key = (uint16_t)(__float_as_uint(sc) >> 16);
                            }
                            cta_keys[(size_t)r * (size_t)score_stride + blk] = key;
                            if (!score_only) atomicAdd(&s_hi_hist[r][key >> 8], 1u);
                        }
                    }
                }
                __syncthreads();
            }
        } else if (!score_only || blockIdx.y == 0) {
            for (int r = 0; r < q_cnt; ++r) {
                if (!s_is_sparse[r]) continue;
                const int nb_r = s_nb[r];
                const uint8_t* pk = pooled_k_fp8 + (size_t)s_slot[r] * (size_t)max_blocks * 128u;
                const float* pksc = pooled_k_scales + (size_t)s_slot[r] * (size_t)max_blocks;
                const __nv_bfloat16* qrow = idx_q + (size_t)(q_base + r) * 512u;
                auto load_bf16x4 = [](const __nv_bfloat16* ptr) -> float4 {
                    const uint2 raw = __ldg(reinterpret_cast<const uint2*>(ptr));
                    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
                    const float2 f0 = __bfloat1622float2(b2[0]);
                    const float2 f1 = __bfloat1622float2(b2[1]);
                    return make_float4(f0.x, f0.y, f1.x, f1.y);
                };
                const float4 q0 = load_bf16x4(qrow + 0u   + (lane << 2));
                const float4 q1 = load_bf16x4(qrow + 128u + (lane << 2));
                const float4 q2 = load_bf16x4(qrow + 256u + (lane << 2));
                const float4 q3 = load_bf16x4(qrow + 384u + (lane << 2));
                for (int blk = warp; blk < nb_r; blk += 4) {
                    const uint32_t raw4 = __ldg(reinterpret_cast<const uint32_t*>(pk + (size_t)blk * 128u) + lane);
                    const float2 k0 = fp8x2_to_f2((uint16_t)(raw4 & 0xffffu));
                    const float2 k1 = fp8x2_to_f2((uint16_t)(raw4 >> 16));
                    float d0 = warp_reduce_sum_all_sm120(q0.x * k0.x + q0.y * k0.y + q0.z * k1.x + q0.w * k1.y);
                    float d1 = warp_reduce_sum_all_sm120(q1.x * k0.x + q1.y * k0.y + q1.z * k1.x + q1.w * k1.y);
                    float d2 = warp_reduce_sum_all_sm120(q2.x * k0.x + q2.y * k0.y + q2.z * k1.x + q2.w * k1.y);
                    float d3 = warp_reduce_sum_all_sm120(q3.x * k0.x + q3.y * k0.y + q3.z * k1.x + q3.w * k1.y);
                    if (lane == 0) {
                        uint16_t key;
                        if (blk == nb_r - 1) {
                            key = 0x7f80u;
                        } else {
                            const float raw = (fmaxf(d0, 0.0f) + fmaxf(d1, 0.0f)
                                             + fmaxf(d2, 0.0f) + fmaxf(d3, 0.0f)) * __ldg(pksc + blk);
                            const float sc = isfinite(raw) ? raw : 0.0f;
                            key = (uint16_t)(__float_as_uint(sc) >> 16);
                        }
                        cta_keys[(size_t)r * (size_t)score_stride + blk] = key;
                        if (!score_only) atomicAdd(&s_hi_hist[r][key >> 8], 1u);
                    }
                }
                __syncthreads();
            }
        }

#ifdef QWEN4_PRO6000_SM120A
        if (score_only) continue;
        __syncthreads();
        #pragma unroll 1
        for (int r = 0; r < q_cnt; ++r) {
            if (!s_is_sparse[r]) continue;
            qsa_select_ordered<128>(q_base + r, s_nb[r], cta_keys + (size_t)r * score_stride, s_hi_hist[r],
                selected_blocks, num_selected, s_phase.ordered_hist, s_pick);
            __syncthreads();
        }
#else
        #pragma unroll 1
        for (int r = 0; r < q_cnt; ++r) {
            if (!s_is_sparse[r]) continue;
            const int nb = s_nb[r];
            const uint16_t* keys = cta_keys + (size_t)r * (size_t)score_stride;
            int32_t* sel = selected_blocks + (size_t)(q_base + r) * V26_QSA_SEL;

            s_phase.select.lo_hist[tid] = 0u;
            s_phase.select.lo_hist[tid + 128] = 0u;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                s_phase.select.sel[p * 128 + tid] = 0x7fffffff;
            }
            if (tid == 0) {
                int cum = 0;
                int digit = 255;
                for (; digit > 0; --digit) {
                    const int c = (int)s_hi_hist[r][digit];
                    if (cum + c >= V26_QSA_SEL) break;
                    cum += c;
                }
                s_pick[0] = digit;
                s_pick[1] = V26_QSA_SEL - cum;
                s_gt_cnt = 0;
                s_eq_hi_cnt = 0;
            }
            __syncthreads();
            const uint32_t hi_digit = (uint32_t)s_pick[0];
            int remaining = s_pick[1];

            auto process_key = [&](int blk, uint32_t k16) {
                const uint32_t hi = k16 >> 8;
                if (hi > hi_digit) {
                    const int pos = atomicAdd(&s_gt_cnt, 1);
                    if (pos < V26_QSA_SEL) {
                        s_phase.select.sel[pos] = blk;
                    }
                } else if (hi == hi_digit) {
                    const uint32_t lo = k16 & 255u;
                    atomicAdd(&s_phase.select.lo_hist[lo], 1u);
                    const int epos = atomicAdd(&s_eq_hi_cnt, 1);
                    if (epos < 2048) {
                        s_phase.select.eq_hi_blk[epos] = blk;
                        s_phase.select.eq_hi_lo[epos] = (uint8_t)lo;
                    }
                }
            };

            const int vec_nb = nb >> 3;
            const uint4* keys_v4 = reinterpret_cast<const uint4*>(keys);
            #pragma unroll 1
            for (int v = tid; v < vec_nb; v += 128) {
                const uint4 w = __ldg(keys_v4 + v);
                const int b0 = v << 3;
                process_key(b0 + 0, w.x & 0xffffu);
                process_key(b0 + 1, w.x >> 16);
                process_key(b0 + 2, w.y & 0xffffu);
                process_key(b0 + 3, w.y >> 16);
                process_key(b0 + 4, w.z & 0xffffu);
                process_key(b0 + 5, w.z >> 16);
                process_key(b0 + 6, w.w & 0xffffu);
                process_key(b0 + 7, w.w >> 16);
            }
            const int tail_blk = (vec_nb << 3) + tid;
            if (tail_blk < nb) {
                process_key(tail_blk, (uint32_t)__ldg(keys + tail_blk));
            }
            __syncthreads();

            if (tid == 0) {
                int cum = 0;
                int digit = 255;
                for (; digit > 0; --digit) {
                    const int c = (int)s_phase.select.lo_hist[digit];
                    if (cum + c >= remaining) break;
                    cum += c;
                }
                s_pick[0] = digit;
                s_pick[1] = remaining - cum;
                s_rem_eq = remaining - cum;
            }
            __syncthreads();
            const uint32_t lo_digit = (uint32_t)s_pick[0];
            const uint32_t prefix = (hi_digit << 8) | lo_digit;
            remaining = s_pick[1];
            const int eq_hi_cnt = s_eq_hi_cnt;

            if (eq_hi_cnt <= 2048) {
                for (int i = tid; i < eq_hi_cnt; i += 128) {
                    const uint32_t lo = (uint32_t)s_phase.select.eq_hi_lo[i];
                    if (lo > lo_digit) {
                        const int pos = atomicAdd(&s_gt_cnt, 1);
                        if (pos < V26_QSA_SEL) {
                            s_phase.select.sel[pos] = s_phase.select.eq_hi_blk[i];
                        }
                    } else if (lo == lo_digit) {
                        if (atomicSub(&s_rem_eq, 1) > 0) {
                            const int pos = atomicAdd(&s_gt_cnt, 1);
                            if (pos < V26_QSA_SEL) {
                                s_phase.select.sel[pos] = s_phase.select.eq_hi_blk[i];
                            }
                        }
                    }
                }
                __syncthreads();

                #pragma unroll
                for (int size = 2; size <= V26_QSA_SEL; size <<= 1) {
                    #pragma unroll
                    for (int stride = size >> 1; stride > 0; stride >>= 1) {
                        #pragma unroll
                        for (int p = 0; p < 2; ++p) {
                            const int idx = p * 128 + tid;
                            const int low = idx & (stride - 1);
                            const int pos = ((idx - low) << 1) | low;
                            const int partner = pos + stride;
                            const bool asc = ((pos & size) == 0);
                            const int32_t a = s_phase.select.sel[pos];
                            const int32_t b = s_phase.select.sel[partner];
                            if ((a > b) == asc) {
                                s_phase.select.sel[pos] = b;
                                s_phase.select.sel[partner] = a;
                            }
                        }
                        __syncthreads();
                    }
                }
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const int i = p * 128 + tid;
                    sel[i] = s_phase.select.sel[i];
                }
                if (tid == 0) {
                    num_selected[q_base + r] = V26_QSA_SEL;
                }
                __syncthreads();
                continue;
            }

            int run_eq = 0;
            int run_take = 0;
            const uint32_t lane_lo = (1u << lane) - 1u;
            #pragma unroll 1
            for (int base = 0; base < nb; base += 128) {
                const int blk = base + tid;
                const uint32_t k16 = (blk < nb) ? (uint32_t)__ldg(keys + blk) : 0u;
                const bool gt = (blk < nb) && (k16 > prefix);
                const bool eq = (blk < nb) && (k16 == prefix);
                const uint32_t gt_m = __ballot_sync(0xffffffffu, gt);
                const uint32_t eq_m = __ballot_sync(0xffffffffu, eq);
                if (lane == 0) {
                    s_wcnt[0][warp] = __popc(eq_m);
                    s_wcnt[1][warp] = __popc(gt_m);
                }
                __syncthreads();
                int eq_before_w = 0, eq_tot = 0;
                int gt_before_w = 0, gt_tot = 0;
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    if (w < warp) {
                        eq_before_w += s_wcnt[0][w];
                        gt_before_w += s_wcnt[1][w];
                    }
                    eq_tot += s_wcnt[0][w];
                    gt_tot += s_wcnt[1][w];
                }
                const int eq_in_w = __popc(eq_m & lane_lo);
                const int gt_in_w = __popc(gt_m & lane_lo);
                const int eq_rank = run_eq + eq_before_w + eq_in_w;
                const bool take_eq = eq && (eq_rank < remaining);
                const bool take = gt || take_eq;
                if (take) {
                    const int eq_rem_here = max(0, remaining - run_eq);
                    const int eq_taken_before = min(eq_before_w + eq_in_w, eq_rem_here);
                    const int out_pos = run_take + gt_before_w + gt_in_w + eq_taken_before;
                    if (out_pos < V26_QSA_SEL) sel[out_pos] = blk;
                }
                const int eq_taken_blk = max(0, min(eq_tot, remaining - run_eq));
                run_eq += eq_tot;
                run_take += gt_tot + eq_taken_blk;
                __syncthreads();
            }
            if (tid == 0) num_selected[q_base + r] = V26_QSA_SEL;
            __syncthreads();
        }
#endif
    }

    pdl_launch_dependents();
}

#undef qsa_indexer_score_topk_tc_fp8_v35_sm120

extern "C" __global__ __launch_bounds__(128, 4) void qsa_decode_score_splitk_tc_fp8_v35_sm120(
    const __nv_bfloat16* __restrict__ idx_q,
    const uint8_t* __restrict__ pooled_k_fp8,
    const float* __restrict__ pooled_k_scales,
    const int32_t* __restrict__ positions,
    uint16_t* __restrict__ score_scratch_u16,
    uint32_t* __restrict__ global_hi_hist,
    int max_blocks,
    int local_window_blocks,
    int B
) {
    __shared__ __align__(16) uint32_t s_q[2][16][32];
    __shared__ __align__(16) float s_qsc[2][16];
    __shared__ __align__(16) uint32_t s_k[64][32];
    __shared__ __align__(16) float s_ksc[64];
    __shared__ __align__(16) uint32_t s_hi_hist[8][256];
    __shared__ int32_t s_nb[8];
    __shared__ int32_t s_pinned[8];
    __shared__ int32_t s_nb_max;

    pdl_wait_primary();

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int b_clamped = max(0, min(B, 8));
    const int win_blks = max(1, min(local_window_blocks, V26_QSA_SEL));

    if (tid < b_clamped) {
        const int p = positions[tid];
        const int seq_len = max(1, min(p + 1, max_blocks * 4));
        const int nb = (seq_len > V26_QSA_DENSE_LEN) ? ((seq_len + 3) >> 2) : 0;
        s_nb[tid] = nb;
        s_pinned[tid] = max(0, nb - win_blks);
    }
    __syncthreads();
    if (tid == 0) {
        int m = 0;
        for (int qi = 0; qi < b_clamped; ++qi) {
            if (s_nb[qi] > m) m = s_nb[qi];
        }
        s_nb_max = m;
    }
    __syncthreads();

    const int nb_max = s_nb_max;
    if (nb_max > 0) {
        for (int qi = 0; qi < b_clamped; ++qi) {
            s_hi_hist[qi][tid] = 0u;
            s_hi_hist[qi][tid + 128] = 0u;
        }
        const int m_tiles = (b_clamped + 3) >> 2;
        for (int mt = 0; mt < m_tiles; ++mt) {
            #pragma unroll
            for (int rp = 0; rp < 4; ++rp) {
                const int r = (rp << 2) + warp;
                const int qi = (mt << 2) + (r >> 2);
                const int h = r & 3;
                uint32_t pk4 = 0u;
                float qsc = 0.0f;
                if (qi < b_clamped && s_nb[qi] > 0) {
                    const uint2 raw = __ldg(reinterpret_cast<const uint2*>(
                        idx_q + ((size_t)qi * 4u + (size_t)h) * 128u + (size_t)(lane << 2)
                    ));
                    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
                    const float2 f0 = __bfloat1622float2(b2[0]);
                    const float2 f1 = __bfloat1622float2(b2[1]);
                    float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 16));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                    qsc = (amax > 1e-6f) ? (amax * (1.0f / 448.0f)) : 1.0f;
                    const float inv_qsc = (amax > 1e-6f) ? (448.0f / amax) : 1.0f;
                    pk4 = (uint32_t)f32_to_fp8_e4m3_sm120(f0.x * inv_qsc)
                        | ((uint32_t)f32_to_fp8_e4m3_sm120(f0.y * inv_qsc) << 8)
                        | ((uint32_t)f32_to_fp8_e4m3_sm120(f1.x * inv_qsc) << 16)
                        | ((uint32_t)f32_to_fp8_e4m3_sm120(f1.y * inv_qsc) << 24);
                }
                s_q[mt][r][lane ^ ((r & 7) << 2)] = pk4;
                if (lane == 0) {
                    s_qsc[mt][r] = qsc;
                }
            }
        }
        __syncthreads();

        const int sw_g = (g & 7) << 2;
        const int qi_lo_local = (g >> 2);
        const int qi_hi_local = 2 + (g >> 2);
        const bool is_head_leader = ((g & 3) == 0);
        const float qsc0_lo = s_qsc[0][g];
        const float qsc0_hi = s_qsc[0][g + 8];
        const float qsc1_lo = (m_tiles > 1) ? s_qsc[1][g] : 0.0f;
        const float qsc1_hi = (m_tiles > 1) ? s_qsc[1][g + 8] : 0.0f;

        const int first_blk0 = blockIdx.x * 64;
        if (first_blk0 < nb_max) {
            uint4 p_k[4];
            #pragma unroll
            for (int pass = 0; pass < 4; ++pass) {
                const int u = pass * 128 + tid;
                const int kr = u >> 3;
                const int c4 = u & 7;
                const int blk = first_blk0 + kr;
                p_k[pass] = (blk < nb_max)
                    ? __ldg(reinterpret_cast<const uint4*>(pooled_k_fp8 + (size_t)blk * 128u) + c4)
                    : make_uint4(0u, 0u, 0u, 0u);
            }
            float p_ksc = (tid < 64 && first_blk0 + tid < nb_max)
                ? __ldg(pooled_k_scales + first_blk0 + tid)
                : 0.0f;

            #pragma unroll 1
            for (int blk0 = first_blk0; blk0 < nb_max; blk0 += gridDim.x * 64) {
                #pragma unroll
                for (int pass = 0; pass < 4; ++pass) {
                    const int u = pass * 128 + tid;
                    const int kr = u >> 3;
                    const int c4 = u & 7;
                    const int sw_u32 = (c4 ^ (kr & 7)) << 2;
                    *reinterpret_cast<uint4*>(&s_k[kr][sw_u32]) = p_k[pass];
                }
                if (tid < 64) {
                    s_ksc[tid] = p_ksc;
                }
                __syncthreads();

                const int next_blk0 = blk0 + gridDim.x * 64;
                if (next_blk0 < nb_max) {
                    #pragma unroll
                    for (int pass = 0; pass < 4; ++pass) {
                        const int u = pass * 128 + tid;
                        const int kr = u >> 3;
                        const int c4 = u & 7;
                        const int blk = next_blk0 + kr;
                        p_k[pass] = (blk < nb_max)
                            ? __ldg(reinterpret_cast<const uint4*>(pooled_k_fp8 + (size_t)blk * 128u) + c4)
                            : make_uint4(0u, 0u, 0u, 0u);
                    }
                    if (tid < 64) {
                        const int blk = next_blk0 + tid;
                        p_ksc = (blk < nb_max) ? __ldg(pooled_k_scales + blk) : 0.0f;
                    }
                }

                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int kr_base = (warp << 4) + (nt << 3);
                    const int blk_off0 = kr_base + (t << 1);
                    const int blk_off1 = blk_off0 + 1;
                    const int blk_c0 = blk0 + blk_off0;
                    const int blk_c1 = blk0 + blk_off1;
                    const float sc_c0 = s_ksc[blk_off0];
                    const float sc_c1 = s_ksc[blk_off1];

                    #pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        if (mt >= m_tiles) break;
                        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        #pragma unroll
                        for (int ks = 0; ks < 4; ++ks) {
                            const int doff = (ks << 3) + t;
                            const int p0s = doff ^ sw_g;
                            const int p1s = (doff + 4) ^ sw_g;
                            const uint32_t a0 = s_q[mt][g][p0s];
                            const uint32_t a1 = s_q[mt][g + 8][p0s];
                            const uint32_t a2 = s_q[mt][g][p1s];
                            const uint32_t a3 = s_q[mt][g + 8][p1s];
                            const int kr = kr_base + g;
                            const uint32_t b0 = s_k[kr][p0s];
                            const uint32_t b1 = s_k[kr][p1s];
                            mma_m16n8k32_e4m3_f32_v34(a0, a1, a2, a3, b0, b1, acc);
                        }

                        const float q_lo = (mt == 0) ? qsc0_lo : qsc1_lo;
                        const float q_hi = (mt == 0) ? qsc0_hi : qsc1_hi;
                        float r0 = fmaxf(acc[0], 0.0f) * q_lo;
                        float r1 = fmaxf(acc[1], 0.0f) * q_lo;
                        float r2 = fmaxf(acc[2], 0.0f) * q_hi;
                        float r3 = fmaxf(acc[3], 0.0f) * q_hi;
                        r0 += __shfl_xor_sync(0xffffffffu, r0, 4);
                        r0 += __shfl_xor_sync(0xffffffffu, r0, 8);
                        r1 += __shfl_xor_sync(0xffffffffu, r1, 4);
                        r1 += __shfl_xor_sync(0xffffffffu, r1, 8);
                        r2 += __shfl_xor_sync(0xffffffffu, r2, 4);
                        r2 += __shfl_xor_sync(0xffffffffu, r2, 8);
                        r3 += __shfl_xor_sync(0xffffffffu, r3, 4);
                        r3 += __shfl_xor_sync(0xffffffffu, r3, 8);

                        if (is_head_leader) {
                            auto hist_add = [&](int qi, uint32_t hi_b, bool valid) __attribute__((always_inline)) {
                                const uint32_t m = __ballot_sync(0x000f000fu, valid);
                                if (valid) {
                                    const uint32_t tag = ((uint32_t)qi << 8) | hi_b;
                                    const uint32_t peers = __match_any_sync(m, tag);
                                    if (lane == (__ffs(peers) - 1)) {
                                        atomicAdd(&s_hi_hist[qi][hi_b], (uint32_t)__popc(peers));
                                    }
                                }
                            };
                            const int qi_lo = (mt << 2) + qi_lo_local;
                            const bool v_lo = (qi_lo < b_clamped);
                            const int nb_lo = v_lo ? s_nb[qi_lo] : 0;
                            const int pin_lo = v_lo ? s_pinned[qi_lo] : 0;
                            const bool v_lo0 = v_lo && (blk_c0 < nb_lo);
                            const bool v_lo1 = v_lo && (blk_c1 < nb_lo);
                            uint16_t key0 = 0u, key1 = 0u;
                            if (v_lo0) {
                                if (blk_c0 >= pin_lo) {
                                    key0 = 0x7f80u;
                                } else {
                                    const float v = r0 * sc_c0;
                                    const float sc = isfinite(v) ? v : 0.0f;
                                    key0 = (uint16_t)(__float_as_uint(sc) >> 16);
                                }
                                score_scratch_u16[(size_t)qi_lo * (size_t)max_blocks + blk_c0] = key0;
                            }
                            hist_add(qi_lo, key0 >> 8, v_lo0);
                            if (v_lo1) {
                                if (blk_c1 >= pin_lo) {
                                    key1 = 0x7f80u;
                                } else {
                                    const float v = r1 * sc_c1;
                                    const float sc = isfinite(v) ? v : 0.0f;
                                    key1 = (uint16_t)(__float_as_uint(sc) >> 16);
                                }
                                score_scratch_u16[(size_t)qi_lo * (size_t)max_blocks + blk_c1] = key1;
                            }
                            hist_add(qi_lo, key1 >> 8, v_lo1);

                            const int qi_hi = (mt << 2) + qi_hi_local;
                            const bool v_hi = (qi_hi < b_clamped);
                            const int nb_hi = v_hi ? s_nb[qi_hi] : 0;
                            const int pin_hi = v_hi ? s_pinned[qi_hi] : 0;
                            const bool v_hi0 = v_hi && (blk_c0 < nb_hi);
                            const bool v_hi1 = v_hi && (blk_c1 < nb_hi);
                            uint16_t key2 = 0u, key3 = 0u;
                            if (v_hi0) {
                                if (blk_c0 >= pin_hi) {
                                    key2 = 0x7f80u;
                                } else {
                                    const float v = r2 * sc_c0;
                                    const float sc = isfinite(v) ? v : 0.0f;
                                    key2 = (uint16_t)(__float_as_uint(sc) >> 16);
                                }
                                score_scratch_u16[(size_t)qi_hi * (size_t)max_blocks + blk_c0] = key2;
                            }
                            hist_add(qi_hi, key2 >> 8, v_hi0);
                            if (v_hi1) {
                                if (blk_c1 >= pin_hi) {
                                    key3 = 0x7f80u;
                                } else {
                                    const float v = r3 * sc_c1;
                                    const float sc = isfinite(v) ? v : 0.0f;
                                    key3 = (uint16_t)(__float_as_uint(sc) >> 16);
                                }
                                score_scratch_u16[(size_t)qi_hi * (size_t)max_blocks + blk_c1] = key3;
                            }
                            hist_add(qi_hi, key3 >> 8, v_hi1);
                        }
                    }
                }
                __syncthreads();
            }
        }

        for (int qi = 0; qi < b_clamped; ++qi) {
            const uint32_t c0 = s_hi_hist[qi][tid];
            if (c0 > 0u) atomicAdd(&global_hi_hist[(size_t)qi * 256u + tid], c0);
            const uint32_t c1 = s_hi_hist[qi][tid + 128];
            if (c1 > 0u) atomicAdd(&global_hi_hist[(size_t)qi * 256u + tid + 128], c1);
        }
    }

    pdl_launch_dependents();
}

#ifdef QWEN4_PRO6000_SM120A
__device__ __forceinline__ int qsa_buffered_tie_limit(
    const uint32_t* candidates, int count, uint32_t digit, int need, uint32_t* hist
) {
    const int tid = threadIdx.x;
    uint32_t prefix = 0;
    #pragma unroll 1
    for (int shift = 16; shift >= 0; shift -= 8) {
        hist[tid] = 0;
        __syncthreads();
        for (int i = tid; i < count; i += 256) {
            const uint32_t packed = __ldcg(candidates + i);
            const uint32_t blk = packed >> 8;
            if ((packed & 255u) == digit && ((blk ^ prefix) >> (shift + 8)) == 0) {
                atomicAdd(hist + ((blk >> shift) & 255u), 1u);
            }
        }
        __syncthreads();
        if (tid == 0) {
            int bin = 0;
            while (bin < 255 && (int)hist[bin] < need) need -= (int)hist[bin++];
            hist[0] = bin;
            hist[1] = need;
        }
        __syncthreads();
        prefix |= hist[0] << shift;
        need = hist[1];
        __syncthreads();
    }
    return (int)prefix;
}
#endif
extern "C" __global__ __launch_bounds__(256, 4) void qsa_decode_topk_select_sort_v36_sm120(
    const int32_t* __restrict__ positions,
    const uint16_t* __restrict__ score_scratch_u16,
    uint32_t* __restrict__ global_hi_hist,
    uint32_t* __restrict__ global_lo_hist,
    int32_t* __restrict__ global_meta,
    uint32_t* __restrict__ eq_buf,
    int32_t* __restrict__ selected_blocks,
    int32_t* __restrict__ num_selected,
    int max_blocks,
    int B
) {
    __shared__ uint32_t s_hi[256];
    __shared__ uint32_t s_lo_hist[256];
    __shared__ int32_t s_sel[V26_QSA_SEL];
    __shared__ int32_t s_hi_digit;
    __shared__ int32_t s_hi_rem;
    __shared__ int32_t s_lo_digit;
    __shared__ int32_t s_lo_rem;
    __shared__ int32_t s_out_cnt;
    __shared__ int32_t s_eq_tie_cnt;
    __shared__ int32_t s_is_last;

    pdl_wait_primary();

    const int qi = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    if (qi < B) {
        const int p = positions[qi];
        const int seq_len = max(1, min(p + 1, max_blocks * 4));
        const int nb = (seq_len + 3) >> 2;
        uint32_t* hi_row = global_hi_hist + (size_t)qi * 256u;
        uint32_t* lo_row = global_lo_hist + (size_t)qi * 256u;
        int32_t* meta = global_meta + (size_t)qi * 4u;
        uint32_t* eq_row = eq_buf + (size_t)qi * 4096u;
        int32_t* sel_out = selected_blocks + (size_t)qi * V26_QSA_SEL;

        if (seq_len <= V26_QSA_DENSE_LEN) {
            __threadfence();
            if (tid == 0) {
                s_is_last = (atomicAdd(&meta[2], 1) == (int)gridDim.y - 1) ? 1 : 0;
            }
            __syncthreads();
            if (s_is_last) {
                hi_row[tid] = 0u;
                lo_row[tid] = 0u;
                if (tid < 4) meta[tid] = 0;
                for (int j = tid; j < V26_QSA_SEL; j += 256) {
                    sel_out[j] = (j < nb) ? j : -1;
                }
                if (tid == 0) num_selected[qi] = nb;
            }
            pdl_launch_dependents();
            return;
        }

        s_hi[tid] = __ldg(hi_row + tid);
        s_lo_hist[tid] = 0u;
        __syncthreads();

        if (tid == 0) {
            int cum = 0;
            int digit = 255;
            for (; digit > 0; --digit) {
                const int c = (int)s_hi[digit];
                if (cum + c >= V26_QSA_SEL) break;
                cum += c;
            }
            s_hi_digit = digit;
            s_hi_rem = V26_QSA_SEL - cum;
        }
        __syncthreads();

        const int hi_digit = s_hi_digit;
        const bool use_eq_buf = (s_hi[hi_digit] <= 4096u);
        const uint16_t* keys = score_scratch_u16 + (size_t)qi * (size_t)max_blocks;
        const int nb_vec = nb >> 3;
        const bool aligned_u4 = ((reinterpret_cast<uintptr_t>(keys) & 15u) == 0u);

        auto process_key = [&](int blk, uint32_t k16, bool valid) __attribute__((always_inline)) {
            const int hi = (int)(k16 >> 8);
            const bool gt = valid && (hi > hi_digit);
            const uint32_t gt_mask = __ballot_sync(0xffffffffu, gt);
            if (gt) {
                const int leader = __ffs(gt_mask) - 1;
                int base = 0;
                if (lane == leader) {
                    base = atomicAdd(&meta[0], (int)__popc(gt_mask));
                }
                base = __shfl_sync(gt_mask, base, leader);
                const int pos = base + __popc(gt_mask & ((1u << lane) - 1u));
                if (pos < V26_QSA_SEL) sel_out[pos] = blk;
            }
            const bool match = valid && (hi == hi_digit);
            const uint32_t active = __ballot_sync(0xffffffffu, match);
            if (match) {
                const uint32_t lo = k16 & 255u;
                const uint32_t peers = __match_any_sync(active, lo);
                if (lane == (__ffs(peers) - 1)) {
                    atomicAdd(&s_lo_hist[lo], (uint32_t)__popc(peers));
                }
                if (use_eq_buf) {
                    const int leader = __ffs(active) - 1;
                    int eq_base = 0;
                    if (lane == leader) {
                        eq_base = atomicAdd(&meta[1], (int)__popc(active));
                    }
                    eq_base = __shfl_sync(active, eq_base, leader);
                    const int eq_idx = eq_base + __popc(active & ((1u << lane) - 1u));
                    if (eq_idx < 4096) {
                        eq_row[eq_idx] = ((uint32_t)blk << 8) | lo;
                    }
                }
            }
        };

        if (aligned_u4) {
            const uint4* keys_u4 = reinterpret_cast<const uint4*>(keys);
            const int vec_stride = (int)gridDim.y * 256;
            for (int base = blockIdx.y * 256; base < nb_vec; base += vec_stride) {
                const int v = base + tid;
                const bool ok = (v < nb_vec);
                const uint4 pack = ok ? __ldg(keys_u4 + v) : make_uint4(0u, 0u, 0u, 0u);
                const int b0 = v << 3;
                process_key(b0 + 0, pack.x & 0xffffu, ok);
                process_key(b0 + 1, pack.x >> 16, ok);
                process_key(b0 + 2, pack.y & 0xffffu, ok);
                process_key(b0 + 3, pack.y >> 16, ok);
                process_key(b0 + 4, pack.z & 0xffffu, ok);
                process_key(b0 + 5, pack.z >> 16, ok);
                process_key(b0 + 6, pack.w & 0xffffu, ok);
                process_key(b0 + 7, pack.w >> 16, ok);
            }
            if (blockIdx.y == 0) {
                const int tail0 = nb_vec << 3;
                if (tail0 < nb) {
                    const int blk = tail0 + tid;
                    const bool ok = (blk < nb);
                    process_key(blk, ok ? (uint32_t)__ldg(keys + blk) : 0u, ok);
                }
            }
        } else {
            const int stride = (int)gridDim.y * 256;
            for (int base = blockIdx.y * 256; base < nb; base += stride) {
                const int blk = base + tid;
                const bool ok = (blk < nb);
                process_key(blk, ok ? (uint32_t)__ldg(keys + blk) : 0u, ok);
            }
        }
        __syncthreads();

        const uint32_t c_lo = s_lo_hist[tid];
        if (c_lo > 0u) {
            atomicAdd(&lo_row[tid], c_lo);
        }
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            s_is_last = (atomicAdd(&meta[2], 1) == (int)gridDim.y - 1) ? 1 : 0;
        }
        __syncthreads();

        if (s_is_last) {
            s_lo_hist[tid] = __ldcg(&lo_row[tid]);
            hi_row[tid] = 0u;
            lo_row[tid] = 0u;

            const int cur_out = min(__ldcg(&meta[0]), V26_QSA_SEL);
            const int eq_cnt = __ldcg(&meta[1]);
            s_sel[tid] = (tid < cur_out) ? __ldcg(&sel_out[tid]) : 0x7fffffff;
            s_sel[tid + 256] = (tid + 256 < cur_out) ? __ldcg(&sel_out[tid + 256]) : 0x7fffffff;
            __syncthreads();

            if (tid == 0) {
                const int hi_rem = s_hi_rem;
                int cum = 0;
                int digit = 255;
                for (; digit > 0; --digit) {
                    const int c = (int)s_lo_hist[digit];
                    if (cum + c >= hi_rem) break;
                    cum += c;
                }
                s_lo_digit = digit;
                s_lo_rem = hi_rem - cum;
                s_out_cnt = cur_out;
                s_eq_tie_cnt = 0;
                meta[0] = 0;
                meta[1] = 0;
                meta[2] = 0;
                meta[3] = 0;
            }
            __syncthreads();

            const uint32_t lo_digit = (uint32_t)s_lo_digit;
            const int lo_rem = s_lo_rem;
            const bool buffered = use_eq_buf && eq_cnt <= 4096;
#ifdef QWEN4_PRO6000_SM120A
            const int tie_count = (int)s_lo_hist[lo_digit];
            const bool contested = tie_count > lo_rem;
            const bool rank_ties = contested && tie_count <= 256;
            const int tie_limit = contested && !rank_ties && buffered
                ? qsa_buffered_tie_limit(eq_row, eq_cnt, lo_digit, lo_rem, s_hi) : max_blocks;
            auto record_tie = [&](int blk, bool) {
                if (rank_ties) {
                    s_hi[atomicAdd(&s_eq_tie_cnt, 1)] = blk;
                } else if (blk <= tie_limit) {
                    const int pos = atomicAdd(&s_out_cnt, 1);
                    if (pos < V26_QSA_SEL) s_sel[pos] = blk;
                }
            };
#else
            auto record_tie = [&](int blk, bool check_remaining) {
                if ((!check_remaining || *(volatile int32_t*)&s_eq_tie_cnt < lo_rem)
                    && atomicAdd(&s_eq_tie_cnt, 1) < lo_rem) {
                    const int pos = atomicAdd(&s_out_cnt, 1);
                    if (pos < V26_QSA_SEL) s_sel[pos] = blk;
                }
            };
#endif
            if (buffered) {
                for (int i = tid; i < eq_cnt; i += 256) {
                    const uint32_t packed = __ldcg(&eq_row[i]);
                    const uint32_t lo = packed & 255u;
                    const int32_t blk = (int32_t)(packed >> 8);
                    if (lo > lo_digit) {
                        const int pos = atomicAdd(&s_out_cnt, 1);
                        if (pos < V26_QSA_SEL) s_sel[pos] = blk;
                    } else if (lo == lo_digit) {
                        record_tie(blk, false);
                    }
                }
#ifdef QWEN4_PRO6000_SM120A
            } else if (contested && !rank_ties) {
                qsa_ordered_prefix<256>(keys, nb, ((uint32_t)hi_digit << 8) | lo_digit, lo_rem,
                    V26_QSA_SEL - cur_out, s_sel + cur_out, s_hi);
#endif
            } else {
                const uint32_t prefix = ((uint32_t)hi_digit << 8) | lo_digit;
                auto check_fb = [&](int blk, uint32_t k16) __attribute__((always_inline)) {
                    if ((int)(k16 >> 8) == hi_digit) {
                        if (k16 > prefix) {
                            const int pos = atomicAdd(&s_out_cnt, 1);
                            if (pos < V26_QSA_SEL) s_sel[pos] = blk;
                        } else if (k16 == prefix) {
                            record_tie(blk, true);
                        }
                    }
                };
                if (aligned_u4) {
                    const uint4* keys_u4 = reinterpret_cast<const uint4*>(keys);
                    for (int v = tid; v < nb_vec; v += 256) {
                        if (*(volatile int32_t*)&s_out_cnt >= V26_QSA_SEL) break;
                        const uint4 pack = __ldg(keys_u4 + v);
                        const int b0 = v << 3;
                        check_fb(b0 + 0, pack.x & 0xffffu);
                        check_fb(b0 + 1, pack.x >> 16);
                        check_fb(b0 + 2, pack.y & 0xffffu);
                        check_fb(b0 + 3, pack.y >> 16);
                        check_fb(b0 + 4, pack.z & 0xffffu);
                        check_fb(b0 + 5, pack.z >> 16);
                        check_fb(b0 + 6, pack.w & 0xffffu);
                        check_fb(b0 + 7, pack.w >> 16);
                    }
                    const int tail0 = nb_vec << 3;
                    if (tail0 + tid < nb && *(volatile int32_t*)&s_out_cnt < V26_QSA_SEL) {
                        check_fb(tail0 + tid, (uint32_t)__ldg(keys + tail0 + tid));
                    }
                } else {
                    for (int blk = tid; blk < nb; blk += 256) {
                        if (*(volatile int32_t*)&s_out_cnt >= V26_QSA_SEL) break;
                        check_fb(blk, (uint32_t)__ldg(keys + blk));
                    }
                }
            }
            __syncthreads();

#ifdef QWEN4_PRO6000_SM120A
            if (rank_ties) {
                if (tid < tie_count) {
                    const uint32_t blk = s_hi[tid];
                    int rank = 0;
                    for (int i = 0; i < tie_count; ++i) rank += s_hi[i] < blk;
                    if (rank < lo_rem) s_sel[V26_QSA_SEL - lo_rem + rank] = blk;
                }
                __syncthreads();
            }
            const int filled = contested ? V26_QSA_SEL : min(s_out_cnt, V26_QSA_SEL);
#else
            const int filled = min(s_out_cnt, V26_QSA_SEL);
#endif
            for (int i = filled + tid; i < V26_QSA_SEL; i += 256) {
                s_sel[i] = 0x7fffffff;
            }
            __syncthreads();

            for (int size = 2; size <= V26_QSA_SEL; size <<= 1) {
                for (int stride = size >> 1; stride > 0; stride >>= 1) {
                    const int blk_idx = tid / stride;
                    const int off = tid - blk_idx * stride;
                    const int i = blk_idx * (stride << 1) + off;
                    const int j = i + stride;
                    const bool asc = ((i & size) == 0);
                    const int32_t vi = s_sel[i];
                    const int32_t vj = s_sel[j];
                    if ((vi > vj) == asc) {
                        s_sel[i] = vj;
                        s_sel[j] = vi;
                    }
                    __syncthreads();
                }
            }

            sel_out[tid] = s_sel[tid];
            sel_out[tid + 256] = s_sel[tid + 256];
            if (tid == 0) {
                num_selected[qi] = filled;
            }
        }
    }

    pdl_launch_dependents();
}

extern "C" __global__ __launch_bounds__(128, 4) void full_attn_qsa_sparse_decode_devpos_v35_sm120(
    const float* __restrict__ q_rot,
    const float* __restrict__ gate_in,
    const uint8_t* __restrict__ k_cache_fp8,
    const float* __restrict__ k_scales,
    const uint8_t* __restrict__ v_cache_fp8,
    const float* __restrict__ v_scales,
    const int32_t* __restrict__ selected_blocks,
    const int32_t* __restrict__ num_selected,
    float* __restrict__ out,
    __half* __restrict__ out_fp16,
    float* __restrict__ partial_out,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    const int32_t* __restrict__ d_seq_pos,
    int num_splits,
    int B
) {
    pdl_wait_primary();

    const int kvh = blockIdx.x;
    const int b = blockIdx.y;
    const int split = blockIdx.z;
    if (kvh < 2 && b < B && split < num_splits) {
        const int start_pos = d_seq_pos[0];
        const int ns = min(num_selected[b], V26_QSA_SEL);
        qsa_sparse_attn_core_v26(
            q_rot, gate_in, k_cache_fp8, k_scales, v_cache_fp8, v_scales,
            nullptr, 0, selected_blocks + (size_t)b * V26_QSA_SEL, ns, start_pos + b,
            (size_t)b, kvh, out, out_fp16, split, num_splits, partial_out, partial_m, partial_l
        );
    }

    pdl_launch_dependents();
}

#if defined(QWEN4_PRO6000_SM120A)
static constexpr int qsa_sparse_blocks = 4;
#else
static constexpr int qsa_sparse_blocks = 6;
#endif
extern "C" __global__ __launch_bounds__(128, qsa_sparse_blocks) void full_attn_flash_fp8_qsa_sparse_tok1_bf16g_quant_v36_sm120(
    const uint8_t* __restrict__ q_rot_fp8,
    const float* __restrict__ q_scales,
    const __nv_bfloat16* __restrict__ q_and_gate,
    const uint8_t* __restrict__ k_cache_fp8,
    const float* __restrict__ k_scales,
    const uint8_t* __restrict__ v_cache_fp8,
    const float* __restrict__ v_scales,
    const int32_t* __restrict__ selected_blocks,
    const int32_t* __restrict__ num_selected,
    uint8_t* __restrict__ dst_packed,
    uint8_t* __restrict__ dst_swz,
    float act_ts,
    int start_pos,
    int B,
    int M_padded,
    int dst_row_offset
) {
    __shared__ __align__(128) union {
        uint8_t kv[2][32][256];
        float out_ep[4][8][64];
    } s_mem;
    __shared__ __align__(16) float s_sc[4][8][36];
    __shared__ __align__(16) uint8_t s_p[8][32];
    __shared__ float s_qsc[8];
    __shared__ float s_lsum[8];
    __shared__ float s_alpha[8];
    __shared__ float s_psc[8];
    __shared__ __align__(8) float s_ksc[2][32];
    __shared__ float s_vsc[2][32];
    __shared__ int32_t s_kpos[2][32];

    pdl_wait_primary();

    const int b = blockIdx.x;
    const int kvh = blockIdx.y;
    const int total_end = dst_row_offset + B;
    const int rows_padded = ((M_padded > total_end ? M_padded : total_end) + 127) & ~127;
    const int ob = b + dst_row_offset;
    if (kvh >= 2 || ob >= rows_padded) {
        pdl_launch_dependents();
        return;
    }

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    if (b >= B) {
        const int qh = kvh * 8 + g;
        #pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            const int k_block = (qh << 4) + (warp << 2) + pair;
            const int d0 = (warp << 6) + (pair << 4) + (t << 1);
            const int d1 = d0 + 8;
            if (t == 0) {
                const size_t tile_k = (size_t)(k_block >> 2);
                const size_t k_inner = (size_t)(k_block & 3);
                const size_t sw = ((size_t)(ob >> 7) * 64 + tile_k) * 512
                    + (size_t)(ob & 31) * 16 + (size_t)((ob & 127) >> 5) * 4 + k_inner;
                dst_swz[sw] = 0u;
            }
            if (ob < M_padded) {
                const size_t base = (size_t)ob * 2048 + (size_t)qh * 128;
                dst_packed[base + (d0 >> 1)] = 0u;
                dst_packed[base + (d1 >> 1)] = 0u;
            }
        }
        pdl_launch_dependents();
        return;
    }

    const int qpos = start_pos + b;
    const int ns = min(max(num_selected[b], 0), V26_QSA_SEL);
    const int kv_tiles = (ns + 7) >> 3;
    const int32_t* sel = selected_blocks + (size_t)b * V26_QSA_SEL;

    const int qh_g = kvh * 8 + g;
    uint32_t q_reg[2][2];
    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
        const size_t qoff = ((size_t)b * 16 + qh_g) * 256 + (warp << 6) + (ks << 5) + (t << 2);
        q_reg[ks][0] = *reinterpret_cast<const uint32_t*>(q_rot_fp8 + qoff);
        q_reg[ks][1] = *reinterpret_cast<const uint32_t*>(q_rot_fp8 + qoff + 16);
    }

    if (tid < 8) {
        s_qsc[tid] = q_scales[(size_t)b * 16 + kvh * 8 + tid];
        s_lsum[tid] = 0.0f;
    }

    if (kv_tiles > 0 && tid < 32) {
        const int u = tid >> 2;
        const int blk = (u < ns) ? sel[u] : -1;
        const int kp = (blk >= 0) ? ((blk << 2) + (tid & 3)) : -1;
        const bool ok = (kp >= 0) && (kp <= qpos);
        s_kpos[0][tid] = ok ? kp : 0x7fffffff;
        s_ksc[0][tid] = ok ? k_scales[(size_t)kp * 2 + kvh] : 0.0f;
        s_vsc[0][tid] = ok ? v_scales[(size_t)kp * 2 + kvh] : 0.0f;
    }
    __syncthreads();

    if (kv_tiles > 0) {
        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int idx = pass * 128 + tid;
            const int r = idx >> 4;
            const int col = (idx & 15) << 4;
            const int kp = s_kpos[0][r];
            const bool ok = (kp <= qpos);
            const size_t kv_off = ok ? ((((size_t)kp * 2 + kvh) * 256) + col) : 0;
            cp_async_ca_16b_zero_v36(&s_mem.kv[0][r][col ^ ((r & 7) << 4)], k_cache_fp8 + kv_off, ok);
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();
    }

    float o_acc[4][4];
    #pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        o_acc[mt][0] = 0.0f; o_acc[mt][1] = 0.0f;
        o_acc[mt][2] = 0.0f; o_acc[mt][3] = 0.0f;
    }

    const int sm_qh = tid >> 4;
    float running_max = -1e30f;
    const int sm_c0 = (tid & 15) << 1;
    #pragma unroll 1
    for (int kt = 0; kt < kv_tiles; ++kt) {
        if (kt + 1 < kv_tiles && tid < 32) {
            const int u = ((kt + 1) << 3) + (tid >> 2);
            const int blk = (u < ns) ? sel[u] : -1;
            const int kp = (blk >= 0) ? ((blk << 2) + (tid & 3)) : -1;
            const bool ok = (kp >= 0) && (kp <= qpos);
            s_kpos[1][tid] = ok ? kp : 0x7fffffff;
            s_ksc[1][tid] = ok ? k_scales[(size_t)kp * 2 + kvh] : 0.0f;
            s_vsc[1][tid] = ok ? v_scales[(size_t)kp * 2 + kvh] : 0.0f;
        }
        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int idx = pass * 128 + tid;
            const int r = idx >> 4;
            const int col = (idx & 15) << 4;
            const int kp = s_kpos[0][r];
            const bool ok = (kp <= qpos);
            const size_t kv_off = ok ? ((((size_t)kp * 2 + kvh) * 256) + col) : 0;
            cp_async_ca_16b_zero_v36(&s_mem.kv[1][r][col ^ ((r & 7) << 4)], v_cache_fp8 + kv_off, ok);
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");

        float s_tile[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const uint32_t qb0 = q_reg[ks][0];
            const uint32_t qb1 = q_reg[ks][1];
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
#if defined(QWEN4_PRO6000_SM120A)
                const int row = (mt << 4) + (lane & 15);
                const int d = ((warp << 6) + (ks << 5) + (lane & 16)) ^ ((lane & 7) << 4);
                const uint32_t addr = __cvta_generic_to_shared(&s_mem.kv[0][row][d]);
                uint32_t a0, a1, a2, a3;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                             : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(addr) : "memory");
#else
                const int sw_g = (g & 7) << 4;
                const int doff = (warp << 6) + (ks << 5) + (t << 2);
                const int d0s = doff ^ sw_g;
                const int d1s = (doff + 16) ^ sw_g;
                const int kr0 = (mt << 4) + g;
                const int kr1 = kr0 + 8;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_mem.kv[0][kr0][d0s]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_mem.kv[0][kr1][d0s]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_mem.kv[0][kr0][d1s]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_mem.kv[0][kr1][d1s]);
#endif
                mma_m16n8k32_e4m3_f32_v34(a0, a1, a2, a3, qb0, qb1, s_tile[mt]);
            }
        }
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int kv0 = (mt << 4) + g;
            s_sc[warp][t << 1][kv0]           = s_tile[mt][0];
            s_sc[warp][(t << 1) + 1][kv0]     = s_tile[mt][1];
            s_sc[warp][t << 1][kv0 + 8]       = s_tile[mt][2];
            s_sc[warp][(t << 1) + 1][kv0 + 8] = s_tile[mt][3];
        }

        __syncthreads();

        if (kt + 1 < kv_tiles) {
            #pragma unroll
            for (int pass = 0; pass < 4; ++pass) {
                const int idx = pass * 128 + tid;
                const int r = idx >> 4;
                const int col = (idx & 15) << 4;
                const int kp = s_kpos[1][r];
                const bool ok = (kp <= qpos);
                const size_t kv_off = ok ? ((((size_t)kp * 2 + kvh) * 256) + col) : 0;
                cp_async_ca_16b_zero_v36(&s_mem.kv[0][r][col ^ ((r & 7) << 4)], k_cache_fp8 + kv_off, ok);
            }
            asm volatile("cp.async.commit_group;\n" ::: "memory");
        }

        int tile_zero = 0;
        {
            const float qsc_r = s_qsc[sm_qh];
            const bool ok0 = (s_kpos[0][sm_c0] <= qpos);
            const bool ok1 = (s_kpos[0][sm_c0 + 1] <= qpos);
            float2 sum = *reinterpret_cast<const float2*>(&s_sc[0][sm_qh][sm_c0]);
            #pragma unroll
            for (int ix = 1; ix < 4; ++ix) {
                const float2 v = *reinterpret_cast<const float2*>(&s_sc[ix][sm_qh][sm_c0]);
                sum.x += v.x;
                sum.y += v.y;
            }
            const float2 ksc = *reinterpret_cast<const float2*>(&s_ksc[0][sm_c0]);
            const float sv0 = ok0 ? sum.x * qsc_r * ksc.x : -1e30f;
            const float sv1 = ok1 ? sum.y * qsc_r * ksc.y : -1e30f;
            float rmax = fmaxf(sv0, sv1);
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 4));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 8));
            const float m_old = running_max;
            tile_zero = (kt > 0 && m_old > -1e29f && (rmax - m_old) < -15.0f) ? 1 : 0;
            const float m_new = fmaxf(m_old, rmax);
            running_max = m_new;
            const float alpha = (m_old > -1e29f) ? __expf(m_old - m_new) : 0.0f;
            const float p0 = ok0 ? __expf(sv0 - m_new) : 0.0f;
            const float p1 = ok1 ? __expf(sv1 - m_new) : 0.0f;
            float psum = p0 + p1;
            const float pv0 = p0 * s_vsc[0][sm_c0];
            const float pv1 = p1 * s_vsc[0][sm_c0 + 1];
            float pvmax = fmaxf(pv0, pv1);
            psum += __shfl_xor_sync(0xffffffffu, psum, 1);
            psum += __shfl_xor_sync(0xffffffffu, psum, 2);
            psum += __shfl_xor_sync(0xffffffffu, psum, 4);
            psum += __shfl_xor_sync(0xffffffffu, psum, 8);
            pvmax = fmaxf(pvmax, __shfl_xor_sync(0xffffffffu, pvmax, 1));
            pvmax = fmaxf(pvmax, __shfl_xor_sync(0xffffffffu, pvmax, 2));
            pvmax = fmaxf(pvmax, __shfl_xor_sync(0xffffffffu, pvmax, 4));
            pvmax = fmaxf(pvmax, __shfl_xor_sync(0xffffffffu, pvmax, 8));
            const float psc = (pvmax > 1e-30f) ? (pvmax * (1.0f / 448.0f)) : 1.0f;
            const float pinv = (pvmax > 1e-30f) ? (448.0f / pvmax) : 0.0f;
            *reinterpret_cast<uint16_t*>(&s_p[sm_qh][sm_c0]) =
                f32_to_fp8_e4m3_sm120(pv0 * pinv) | (uint16_t(f32_to_fp8_e4m3_sm120(pv1 * pinv)) << 8);
            if ((tid & 15) == 0) {
                s_alpha[sm_qh] = alpha;
                s_psc[sm_qh] = psc;
                s_lsum[sm_qh] = s_lsum[sm_qh] * alpha + psum;
            }
        }
        if (kt + 1 < kv_tiles) {
            asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        }
        const bool skip_pv = (__syncthreads_and(tile_zero) != 0);

        if (!skip_pv) {
            const float a0_q = s_alpha[t << 1];
            const float a1_q = s_alpha[(t << 1) + 1];
            const float psc0_q = s_psc[t << 1];
            const float psc1_q = s_psc[(t << 1) + 1];
            const uint32_t pb0 = *reinterpret_cast<const uint32_t*>(&s_p[g][t << 2]);
            const uint32_t pb1 = *reinterpret_cast<const uint32_t*>(&s_p[g][16 + (t << 2)]);
            #pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                o_acc[mt][0] *= a0_q;
                o_acc[mt][1] *= a1_q;
                o_acc[mt][2] *= a0_q;
                o_acc[mt][3] *= a1_q;
#if defined(QWEN4_PRO6000_SM120A)
                const int dc = ((warp << 6) + (mt << 4)) ^ ((lane & 7) << 4);
                const uint32_t addr = __cvta_generic_to_shared(&s_mem.kv[1][lane][dc]);
                uint32_t a0, a1, a2, a3;
                asm volatile("ldmatrix.sync.aligned.m16n16.x2.trans.shared::cta.b8 {%0, %1, %2, %3}, [%4];"
                             : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(addr) : "memory");
#else
                const int sub = g & 3;
                const int vr0 = (t << 2) + sub;
                const int vr1 = 16 + vr0;
                const int sw0 = (vr0 & 7) << 4;
                const int sw1 = (vr1 & 7) << 4;
                const int d_lo = (warp << 6) + (mt << 4) + (g & ~3);
                const int d_hi = d_lo + 8;
                const uint32_t w0_lo = *reinterpret_cast<const uint32_t*>(&s_mem.kv[1][vr0][d_lo ^ sw0]);
                const uint32_t w1_lo = *reinterpret_cast<const uint32_t*>(&s_mem.kv[1][vr1][d_lo ^ sw1]);
                const uint32_t w0_hi = *reinterpret_cast<const uint32_t*>(&s_mem.kv[1][vr0][d_hi ^ sw0]);
                const uint32_t w1_hi = *reinterpret_cast<const uint32_t*>(&s_mem.kv[1][vr1][d_hi ^ sw1]);

                const uint32_t a0 = transpose_4x4_bytes_v36(w0_lo, sub);
                const uint32_t a1 = transpose_4x4_bytes_v36(w0_hi, sub);
                const uint32_t a2 = transpose_4x4_bytes_v36(w1_lo, sub);
                const uint32_t a3 = transpose_4x4_bytes_v36(w1_hi, sub);

#endif
                float d[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
                mma_m16n8k32_e4m3_f32_v34(a0, a1, a2, a3, pb0, pb1, d);
                o_acc[mt][0] = fmaf(d[0], psc0_q, o_acc[mt][0]);
                o_acc[mt][1] = fmaf(d[1], psc1_q, o_acc[mt][1]);
                o_acc[mt][2] = fmaf(d[2], psc0_q, o_acc[mt][2]);
                o_acc[mt][3] = fmaf(d[3], psc1_q, o_acc[mt][3]);
            }
        }

        if (kt + 1 < kv_tiles) {
            if (tid < 32) {
                s_kpos[0][tid] = s_kpos[1][tid];
                s_ksc[0][tid] = s_ksc[1][tid];
                s_vsc[0][tid] = s_vsc[1][tid];
            }
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            __syncthreads();
        }
    }

    const float inv_l0 = 1.0f / fmaxf(s_lsum[t << 1], 1e-6f);
    const float inv_l1 = 1.0f / fmaxf(s_lsum[(t << 1) + 1], 1e-6f);
    const int qh0 = kvh * 8 + (t << 1);
    const int qh1 = qh0 + 1;
    const __nv_bfloat16* gate0 = q_and_gate + ((size_t)b * 16 + qh0) * 512 + 256;
    const __nv_bfloat16* gate1 = q_and_gate + ((size_t)b * 16 + qh1) * 512 + 256;
    #pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        const int d_lo = (warp << 6) + (mt << 4) + g;
        const int d_hi = d_lo + 8;
        s_mem.out_ep[warp][t << 1][(mt << 4) + g]          = (o_acc[mt][0] * inv_l0) * sigmoid_f(__bfloat162float(gate0[d_lo]));
        s_mem.out_ep[warp][(t << 1) + 1][(mt << 4) + g]    = (o_acc[mt][1] * inv_l1) * sigmoid_f(__bfloat162float(gate1[d_lo]));
        s_mem.out_ep[warp][t << 1][(mt << 4) + g + 8]      = (o_acc[mt][2] * inv_l0) * sigmoid_f(__bfloat162float(gate0[d_hi]));
        s_mem.out_ep[warp][(t << 1) + 1][(mt << 4) + g + 8]= (o_acc[mt][3] * inv_l1) * sigmoid_f(__bfloat162float(gate1[d_hi]));
    }
    __syncwarp();

    const size_t pk_base = (size_t)ob * 2048 + (size_t)qh_g * 128;
    #pragma unroll
    for (int pair = 0; pair < 4; ++pair) {
        const int lc0 = (pair << 4) + (t << 1);
        const int lc1 = lc0 + 8;
        const int d0 = (warp << 6) + lc0;
        const int d1 = d0 + 8;
        const int k_block = (qh_g << 4) + (warp << 2) + pair;
        const size_t tile_k = (size_t)(k_block >> 2);
        const size_t k_inner = (size_t)(k_block & 3);

        const float r0 = s_mem.out_ep[warp][g][lc0];
        const float r1 = s_mem.out_ep[warp][g][lc0 + 1];
        const float r2 = s_mem.out_ep[warp][g][lc1];
        const float r3 = s_mem.out_ep[warp][g][lc1 + 1];
        float amax = fmaxf(fmaxf(fabsf(r0), fabsf(r1)), fmaxf(fabsf(r2), fabsf(r3)));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        const uint8_t sc = f32_to_fp8_e4m3_sm120((act_ts > 0.0f) ? ((amax * (1.0f / 6.0f)) / act_ts) : 0.0f);
        if (t == 0 && ob < rows_padded) {
            const size_t sw = ((size_t)(ob >> 7) * 64 + tile_k) * 512
                + (size_t)(ob & 31) * 16 + (size_t)((ob & 127) >> 5) * 4 + k_inner;
            dst_swz[sw] = sc;
        }
        if (ob < M_padded) {
            const float eff = fp8x2_to_f2((uint16_t)sc).x * act_ts;
            const float inv = (eff > 1e-30f) ? (1.0f / eff) : 0.0f;
            dst_packed[pk_base + (d0 >> 1)] = encode_e2m1x2_hw_sm120(r0 * inv, r1 * inv);
            dst_packed[pk_base + (d1 >> 1)] = encode_e2m1x2_hw_sm120(r2 * inv, r3 * inv);
        }
    }

    pdl_launch_dependents();
}

#ifdef QWEN4_PRO6000_SM120A
#define qsa_indexer_score_topk_tc_fp8_bm32_1pass_v36_sm120 qsa_indexer_score_topk_tc_fp8_bm32_1pass_split_v36_sm120
#endif
extern "C" __global__ __launch_bounds__(256, 2) void qsa_indexer_score_topk_tc_fp8_bm32_1pass_v36_sm120(
    const __nv_bfloat16* __restrict__ idx_q,
    const uint8_t* __restrict__ pooled_k_fp8,
    const float* __restrict__ pooled_k_scales,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ row_slot,
    uint16_t* __restrict__ score_scratch_u16,
    int32_t* __restrict__ selected_blocks,
    int32_t* __restrict__ num_selected,
    int max_blocks,
    int score_stride,
    int B
) {
    __shared__ __align__(16) union {
        uint32_t ordered_hist[2048];
        struct {
            uint32_t k[32][32];
            float hscore[2][4][16][32];
        } score;
        uint32_t q_stage[2][4][16][32];
        struct {
            uint32_t lo_hist[256];
            int32_t sel[V26_QSA_SEL];
            int32_t eq_hi_blk[3072];
            uint8_t eq_hi_lo[3072];
        } select;
    } s_phase;
    __shared__ __align__(16) uint32_t s_hi_hist[32][128];
    __shared__ __align__(16) float s_qsc[2][4][16];
    __shared__ __align__(16) float s_ksc[32];
    __shared__ int32_t s_nb[32];
    __shared__ int32_t s_slot[32];
    __shared__ uint8_t s_is_sparse[32];
    __shared__ int32_t s_pick[2];
    __shared__ int32_t s_tile_meta[2];
#ifndef QWEN4_PRO6000_SM120A
    __shared__ int32_t s_gt_cnt;
    __shared__ int32_t s_eq_hi_cnt;
    __shared__ int32_t s_rem_eq;
#endif

    pdl_wait_primary();

#ifdef QWEN4_PRO6000_SM120A
    if (idx_q == nullptr) {
        qsa_select_ordered<256>(blockIdx.x, min(max_blocks, max(1, (positions[blockIdx.x] + 4) >> 2)),
            score_scratch_u16 + (size_t)blockIdx.x * score_stride, nullptr,
            selected_blocks, num_selected, s_phase.ordered_hist, s_pick);
        pdl_launch_dependents();
        return;
    }
    const bool score_only = gridDim.y > 1;
    const int first = blockIdx.y * 32;
    const int step = gridDim.y * 32;
#else
    constexpr bool score_only = false;
    constexpr int first = 0;
    constexpr int step = 32;
#endif
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int hq = warp >> 2;
    const int head = warp & 3;
    const int g = lane >> 2;
    const int t = lane & 3;
    uint16_t* cta_keys = score_scratch_u16 + (size_t)blockIdx.x * 32u * (size_t)score_stride;

    #pragma unroll 1
    for (int q_base = blockIdx.x * 32; q_base < B; q_base += gridDim.x * 32) {
        const int q_cnt = min(32, B - q_base);
        if (tid < 32) {
            if (tid < q_cnt) {
                const int p = positions[q_base + tid];
                const int sl = (row_slot != nullptr) ? row_slot[q_base + tid] : 0;
                const int seq_len = max(1, min(p + 1, max_blocks * 4));
                s_nb[tid] = (seq_len + 3) >> 2;
                s_slot[tid] = sl;
                s_is_sparse[tid] = (seq_len > V26_QSA_DENSE_LEN) ? 1u : 0u;
            } else {
                s_nb[tid] = 0;
                s_slot[tid] = 0;
                s_is_sparse[tid] = 0u;
            }
        }
        __syncthreads();

        if (tid == 0) {
            int nb_max = 0;
            int first_slot = -1;
            int same = 1;
            for (int r = 0; r < q_cnt; ++r) {
                if (s_is_sparse[r]) {
                    if (s_nb[r] > nb_max) nb_max = s_nb[r];
                    if (first_slot < 0) first_slot = s_slot[r];
                    else if (s_slot[r] != first_slot) same = 0;
                }
            }
            s_tile_meta[0] = nb_max;
            s_tile_meta[1] = same ? first_slot : -1;
        }
        __syncthreads();

        for (int r = 0; r < q_cnt; ++r) {
            if (!s_is_sparse[r] && !score_only) {
                const int nb = s_nb[r];
                int32_t* sel = selected_blocks + (size_t)(q_base + r) * V26_QSA_SEL;
                for (int j = tid; j < V26_QSA_SEL; j += 256) {
                    sel[j] = (j < nb) ? j : -1;
                }
                if (tid == 0) num_selected[q_base + r] = nb;
            }
        }

        const int nb_max = s_tile_meta[0];
        const int tile_slot = s_tile_meta[1];
        if (nb_max == 0) {
            __syncthreads();
            continue;
        }

        #pragma unroll
        for (int p = 0; p < 16; ++p) {
            const int idx = p * 256 + tid;
            s_hi_hist[idx >> 7][idx & 127] = 0u;
        }
        __syncthreads();

        if (tile_slot >= 0) {
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                const int row = (hq << 4) + r;
                uint32_t pk4 = 0u;
                float qsc = 0.0f;
                if (row < q_cnt && s_is_sparse[row]) {
                    const uint2 raw = __ldg(reinterpret_cast<const uint2*>(
                        idx_q + ((size_t)(q_base + row) * 4u + (size_t)head) * 128u + (size_t)(lane << 2)
                    ));
                    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
                    const float2 f0 = __bfloat1622float2(b2[0]);
                    const float2 f1 = __bfloat1622float2(b2[1]);
                    float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 16));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                    qsc = (amax > 1e-6f) ? (amax * (1.0f / 448.0f)) : 1.0f;
                    const float inv_qsc = (amax > 1e-6f) ? (448.0f / amax) : 1.0f;
                    pk4 = (uint32_t)f32_to_fp8_e4m3_sm120(f0.x * inv_qsc)
                        | ((uint32_t)f32_to_fp8_e4m3_sm120(f0.y * inv_qsc) << 8)
                        | ((uint32_t)f32_to_fp8_e4m3_sm120(f1.x * inv_qsc) << 16)
                        | ((uint32_t)f32_to_fp8_e4m3_sm120(f1.y * inv_qsc) << 24);
                }
                s_phase.q_stage[hq][head][r][lane] = pk4;
                if (lane == 0) s_qsc[hq][head][r] = qsc;
            }
            __syncthreads();

            uint32_t q_reg[4][4];
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int doff = (ks << 3) + t;
                q_reg[ks][0] = s_phase.q_stage[hq][head][g][doff];
                q_reg[ks][1] = s_phase.q_stage[hq][head][g + 8][doff];
                q_reg[ks][2] = s_phase.q_stage[hq][head][g][doff + 4];
                q_reg[ks][3] = s_phase.q_stage[hq][head][g + 8][doff + 4];
            }
            const float qsc_g0 = s_qsc[hq][head][g];
            const float qsc_g1 = s_qsc[hq][head][g + 8];
            __syncthreads();

            const uint8_t* pk = pooled_k_fp8 + (size_t)tile_slot * (size_t)max_blocks * 128u;
            const float* pksc = pooled_k_scales + (size_t)tile_slot * (size_t)max_blocks;
            const int sw_g = (g & 7) << 2;
            const int kr_ld = tid >> 3;
            const int c4_ld = tid & 7;
            const int sw_u32_ld = (c4_ld ^ (kr_ld & 7)) << 2;

            const int blk = first + kr_ld;
            uint4 p_k = (blk < nb_max)
                ? __ldg(reinterpret_cast<const uint4*>(pk + (size_t)blk * 128u) + c4_ld)
                : make_uint4(0u, 0u, 0u, 0u);
            float p_ksc = (tid < 32 && first + tid < nb_max) ? __ldg(pksc + first + tid) : 0.0f;

            #pragma unroll 1
            for (int blk0 = first; blk0 < nb_max; blk0 += step) {
                *reinterpret_cast<uint4*>(&s_phase.score.k[kr_ld][sw_u32_ld]) = p_k;
                if (tid < 32) s_ksc[tid] = p_ksc;
                __syncthreads();

                const int next_blk0 = blk0 + step;
                if (next_blk0 < nb_max) {
                    const int blk_n = next_blk0 + kr_ld;
                    p_k = (blk_n < nb_max)
                        ? __ldg(reinterpret_cast<const uint4*>(pk + (size_t)blk_n * 128u) + c4_ld)
                        : make_uint4(0u, 0u, 0u, 0u);
                    if (tid < 32) {
                        const int blk_s = next_blk0 + tid;
                        p_ksc = (blk_s < nb_max) ? __ldg(pksc + blk_s) : 0.0f;
                    }
                }

                float acc[4][4];
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    acc[nt][0] = 0.0f; acc[nt][1] = 0.0f;
                    acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
                }
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const int doff = (ks << 3) + t;
                    const int p0s = doff ^ sw_g;
                    const int p1s = (doff + 4) ^ sw_g;
                    const uint32_t a0 = q_reg[ks][0];
                    const uint32_t a1 = q_reg[ks][1];
                    const uint32_t a2 = q_reg[ks][2];
                    const uint32_t a3 = q_reg[ks][3];
                    #pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const int kr = (nt << 3) + g;
                        const uint32_t b0 = s_phase.score.k[kr][p0s];
                        const uint32_t b1 = s_phase.score.k[kr][p1s];
                        mma_m16n8k32_e4m3_f32_v34(a0, a1, a2, a3, b0, b1, acc[nt]);
                    }
                }
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int c = (nt << 3) + (t << 1);
                    s_phase.score.hscore[hq][head][g][qsa_hscore_swz(g, c)]             = fmaxf(acc[nt][0], 0.0f) * qsc_g0;
                    s_phase.score.hscore[hq][head][g][qsa_hscore_swz(g, c + 1)]         = fmaxf(acc[nt][1], 0.0f) * qsc_g0;
                    s_phase.score.hscore[hq][head][g + 8][qsa_hscore_swz(g + 8, c)]     = fmaxf(acc[nt][2], 0.0f) * qsc_g1;
                    s_phase.score.hscore[hq][head][g + 8][qsa_hscore_swz(g + 8, c + 1)] = fmaxf(acc[nt][3], 0.0f) * qsc_g1;
                }
                __syncthreads();

                const float ksc_lane = s_ksc[lane];
                const int blk = blk0 + lane;
                #pragma unroll
                for (int pass = 0; pass < 4; ++pass) {
                    const int row = (pass << 3) + warp;
                    const int rhq = row >> 4;
                    const int rr = row & 15;
                    const bool active = (row < q_cnt) && (s_is_sparse[row] != 0u) && (blk < s_nb[row]);
                    uint32_t hi = 128u;
                    if (active) {
                        uint16_t key;
                        if (blk == s_nb[row] - 1) {
                            key = 0x7f80u;
                        } else {
                            const int ls = qsa_hscore_swz(rr, lane);
                            const float raw = (s_phase.score.hscore[rhq][0][rr][ls]
                                             + s_phase.score.hscore[rhq][1][rr][ls]
                                             + s_phase.score.hscore[rhq][2][rr][ls]
                                             + s_phase.score.hscore[rhq][3][rr][ls])
                                             * ksc_lane;
                            const float sc = isfinite(raw) ? raw : 0.0f;
                            key = (uint16_t)(__float_as_uint(sc) >> 16);
                        }
                        __stcs(&cta_keys[(size_t)row * (size_t)score_stride + blk], key);
                        hi = (uint32_t)(key >> 8) & 127u;
                    }
                    const uint32_t amask = __ballot_sync(0xffffffffu, active);
                    if (active && !score_only) {
                        const uint32_t peers = __match_any_sync(amask, hi);
                        if (__ffs(peers) - 1 == lane) {
                            s_hi_hist[row][hi] += (uint32_t)__popc(peers);
                        }
                    }
                }
                __syncthreads();
            }
        } else if (!score_only || blockIdx.y == 0) {
            for (int r = 0; r < q_cnt; ++r) {
                if (!s_is_sparse[r]) continue;
                const int nb_r = s_nb[r];
                const uint8_t* pk = pooled_k_fp8 + (size_t)s_slot[r] * (size_t)max_blocks * 128u;
                const float* pksc = pooled_k_scales + (size_t)s_slot[r] * (size_t)max_blocks;
                const __nv_bfloat16* qrow = idx_q + (size_t)(q_base + r) * 512u;
                auto load_bf16x4 = [](const __nv_bfloat16* ptr) -> float4 {
                    const uint2 raw = __ldg(reinterpret_cast<const uint2*>(ptr));
                    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
                    const float2 f0 = __bfloat1622float2(b2[0]);
                    const float2 f1 = __bfloat1622float2(b2[1]);
                    return make_float4(f0.x, f0.y, f1.x, f1.y);
                };
                const float4 q0 = load_bf16x4(qrow + 0u   + (lane << 2));
                const float4 q1 = load_bf16x4(qrow + 128u + (lane << 2));
                const float4 q2 = load_bf16x4(qrow + 256u + (lane << 2));
                const float4 q3 = load_bf16x4(qrow + 384u + (lane << 2));
                for (int blk = warp; blk < nb_r; blk += 8) {
                    const uint32_t raw4 = __ldg(reinterpret_cast<const uint32_t*>(pk + (size_t)blk * 128u) + lane);
                    const float2 k0 = fp8x2_to_f2((uint16_t)(raw4 & 0xffffu));
                    const float2 k1 = fp8x2_to_f2((uint16_t)(raw4 >> 16));
                    float d0 = warp_reduce_sum_all_sm120(q0.x * k0.x + q0.y * k0.y + q0.z * k1.x + q0.w * k1.y);
                    float d1 = warp_reduce_sum_all_sm120(q1.x * k0.x + q1.y * k0.y + q1.z * k1.x + q1.w * k1.y);
                    float d2 = warp_reduce_sum_all_sm120(q2.x * k0.x + q2.y * k0.y + q2.z * k1.x + q2.w * k1.y);
                    float d3 = warp_reduce_sum_all_sm120(q3.x * k0.x + q3.y * k0.y + q3.z * k1.x + q3.w * k1.y);
                    if (lane == 0) {
                        uint16_t key;
                        if (blk == nb_r - 1) {
                            key = 0x7f80u;
                        } else {
                            const float raw = (fmaxf(d0, 0.0f) + fmaxf(d1, 0.0f)
                                             + fmaxf(d2, 0.0f) + fmaxf(d3, 0.0f)) * __ldg(pksc + blk);
                            const float sc = isfinite(raw) ? raw : 0.0f;
                            key = (uint16_t)(__float_as_uint(sc) >> 16);
                        }
                        cta_keys[(size_t)r * (size_t)score_stride + blk] = key;
                        atomicAdd(&s_hi_hist[r][(key >> 8) & 127u], 1u);
                    }
                }
                __syncthreads();
            }
        }

#ifdef QWEN4_PRO6000_SM120A
        if (score_only) continue;
        __syncthreads();
        #pragma unroll 1
        for (int r = 0; r < q_cnt; ++r) {
            if (!s_is_sparse[r]) continue;
            qsa_select_ordered<256>(q_base + r, s_nb[r], cta_keys + (size_t)r * score_stride, s_hi_hist[r],
                selected_blocks, num_selected, s_phase.ordered_hist, s_pick);
            __syncthreads();
        }
#else
        #pragma unroll 1
        for (int r = 0; r < q_cnt; ++r) {
            if (!s_is_sparse[r]) continue;
            const int nb = s_nb[r];
            const uint16_t* keys = cta_keys + (size_t)r * (size_t)score_stride;
            int32_t* sel = selected_blocks + (size_t)(q_base + r) * V26_QSA_SEL;

            s_phase.select.lo_hist[tid] = 0u;
            s_phase.select.sel[tid] = 0x7fffffff;
            s_phase.select.sel[tid + 256] = 0x7fffffff;
            if (tid == 0) {
                int cum = 0;
                int digit = 127;
                for (; digit > 0; --digit) {
                    const int c = (int)s_hi_hist[r][digit];
                    if (cum + c >= V26_QSA_SEL) break;
                    cum += c;
                }
                s_pick[0] = digit;
                s_pick[1] = V26_QSA_SEL - cum;
                s_gt_cnt = 0;
                s_eq_hi_cnt = 0;
            }
            __syncthreads();
            const uint32_t hi_digit = (uint32_t)s_pick[0];
            int remaining = s_pick[1];

            auto process_key = [&](int blk, uint32_t k16) {
                const uint32_t hi = (k16 >> 8) & 127u;
                if (hi > hi_digit) {
                    const int pos = atomicAdd(&s_gt_cnt, 1);
                    if (pos < V26_QSA_SEL) s_phase.select.sel[pos] = blk;
                } else if (hi == hi_digit) {
                    const uint32_t lo = k16 & 255u;
                    atomicAdd(&s_phase.select.lo_hist[lo], 1u);
                    const int epos = atomicAdd(&s_eq_hi_cnt, 1);
                    if (epos < 3072) {
                        s_phase.select.eq_hi_blk[epos] = blk;
                        s_phase.select.eq_hi_lo[epos] = (uint8_t)lo;
                    }
                }
            };

            const int vec_nb = nb >> 3;
            const uint4* keys_v4 = reinterpret_cast<const uint4*>(keys);
            #pragma unroll 1
            for (int v = tid; v < vec_nb; v += 256) {
                const uint4 w = __ldg(keys_v4 + v);
                const int b0 = v << 3;
                process_key(b0 + 0, w.x & 0xffffu);
                process_key(b0 + 1, w.x >> 16);
                process_key(b0 + 2, w.y & 0xffffu);
                process_key(b0 + 3, w.y >> 16);
                process_key(b0 + 4, w.z & 0xffffu);
                process_key(b0 + 5, w.z >> 16);
                process_key(b0 + 6, w.w & 0xffffu);
                process_key(b0 + 7, w.w >> 16);
            }
            const int tail_blk = (vec_nb << 3) + tid;
            if (tail_blk < nb) {
                process_key(tail_blk, (uint32_t)__ldg(keys + tail_blk));
            }
            __syncthreads();

            if (tid == 0) {
                int cum = 0;
                int digit = 255;
                for (; digit > 0; --digit) {
                    const int c = (int)s_phase.select.lo_hist[digit];
                    if (cum + c >= remaining) break;
                    cum += c;
                }
                s_pick[0] = digit;
                s_pick[1] = remaining - cum;
                s_rem_eq = remaining - cum;
            }
            __syncthreads();
            const uint32_t lo_digit = (uint32_t)s_pick[0];
            const int eq_hi_cnt = s_eq_hi_cnt;

            if (eq_hi_cnt <= 3072) {
                for (int i = tid; i < eq_hi_cnt; i += 256) {
                    const uint32_t lo = (uint32_t)s_phase.select.eq_hi_lo[i];
                    if (lo > lo_digit) {
                        const int pos = atomicAdd(&s_gt_cnt, 1);
                        if (pos < V26_QSA_SEL) s_phase.select.sel[pos] = s_phase.select.eq_hi_blk[i];
                    } else if (lo == lo_digit) {
                        if (atomicSub(&s_rem_eq, 1) > 0) {
                            const int pos = atomicAdd(&s_gt_cnt, 1);
                            if (pos < V26_QSA_SEL) s_phase.select.sel[pos] = s_phase.select.eq_hi_blk[i];
                        }
                    }
                }
                __syncthreads();
            } else {
                const uint32_t prefix = (hi_digit << 8) | lo_digit;
                auto finish_key = [&](int blk, uint32_t k16) {
                    if (((k16 >> 8) & 127u) == hi_digit) {
                        if ((k16 & 0x7fffu) > prefix) {
                            const int pos = atomicAdd(&s_gt_cnt, 1);
                            if (pos < V26_QSA_SEL) s_phase.select.sel[pos] = blk;
                        } else if ((k16 & 0x7fffu) == prefix) {
                            if (atomicSub(&s_rem_eq, 1) > 0) {
                                const int pos = atomicAdd(&s_gt_cnt, 1);
                                if (pos < V26_QSA_SEL) s_phase.select.sel[pos] = blk;
                            }
                        }
                    }
                };
                #pragma unroll 1
                for (int v = tid; v < vec_nb; v += 256) {
                    const uint4 w = __ldg(keys_v4 + v);
                    const int b0 = v << 3;
                    finish_key(b0 + 0, w.x & 0xffffu);
                    finish_key(b0 + 1, w.x >> 16);
                    finish_key(b0 + 2, w.y & 0xffffu);
                    finish_key(b0 + 3, w.y >> 16);
                    finish_key(b0 + 4, w.z & 0xffffu);
                    finish_key(b0 + 5, w.z >> 16);
                    finish_key(b0 + 6, w.w & 0xffffu);
                    finish_key(b0 + 7, w.w >> 16);
                }
                if (tail_blk < nb) {
                    finish_key(tail_blk, (uint32_t)__ldg(keys + tail_blk));
                }
                __syncthreads();
            }

            #pragma unroll
            for (int size = 2; size <= V26_QSA_SEL; size <<= 1) {
                #pragma unroll
                for (int stride = size >> 1; stride > 0; stride >>= 1) {
                    const int low = tid & (stride - 1);
                    const int pos = ((tid - low) << 1) | low;
                    const int partner = pos + stride;
                    const bool asc = ((pos & size) == 0);
                    const int32_t a = s_phase.select.sel[pos];
                    const int32_t b = s_phase.select.sel[partner];
                    if ((a > b) == asc) {
                        s_phase.select.sel[pos] = b;
                        s_phase.select.sel[partner] = a;
                    }
                    __syncthreads();
                }
            }

            sel[tid] = s_phase.select.sel[tid];
            sel[tid + 256] = s_phase.select.sel[tid + 256];
            if (tid == 0) num_selected[q_base + r] = V26_QSA_SEL;
            __syncthreads();
        }
        __syncthreads();
#endif
    }

    pdl_launch_dependents();
}

#undef qsa_indexer_score_topk_tc_fp8_bm32_1pass_v36_sm120
