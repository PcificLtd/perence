#pragma once

namespace rtx5090 {

__device__ __forceinline__ void red_global_add_v2_f32_sm120a(float* addr, float a, float b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile(
        "red.relaxed.gpu.global.add.v2.f32 [%0], {%1, %2};\n"
        :
        : "l"(addr), "f"(a), "f"(b)
        : "memory"
    );
#else
    atomicAdd(addr, a);
    atomicAdd(addr + 1, b);
#endif
}

__device__ __forceinline__ uint32_t ld_acquire_u32_sm120a(const uint32_t* addr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    uint32_t v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n" : "=r"(v) : "l"(addr) : "memory");
    return v;
#else
    return atomicAdd(const_cast<uint32_t*>(addr), 0u);
#endif
}

__device__ __forceinline__ uint32_t atom_release_add_u32_sm120a(uint32_t* addr, uint32_t val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    uint32_t old;
    asm volatile("atom.release.gpu.global.add.u32 %0, [%1], %2;\n"
                 : "=r"(old) : "l"(addr), "r"(val) : "memory");
    return old;
#else
    __threadfence();
    return atomicAdd(addr, val);
#endif
}

__device__ __forceinline__ uint32_t atom_acq_rel_add_u32_sm120a(uint32_t* addr, uint32_t val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    uint32_t old;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;\n"
                 : "=r"(old) : "l"(addr), "r"(val) : "memory");
    return old;
#else
    __threadfence();
    return atomicAdd(addr, val);
#endif
}

__device__ __forceinline__ void st_release_u32_sm120a(uint32_t* addr, uint32_t val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("st.release.gpu.global.u32 [%0], %1;\n" : : "l"(addr), "r"(val) : "memory");
#else
    __threadfence();
    atomicExch(addr, val);
#endif
}

template <int NUM_STRIPS>
__device__ __forceinline__ void moe_w4a4_tma_down_reduce_wide_l2_impl(
    const uint8_t* __restrict__ down_u8,
    const uint8_t* __restrict__ down_sc,
    const float* __restrict__ down_ts,
    const int32_t* __restrict__ expert_counts,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ tile_offsets,
    const int32_t* __restrict__ sorted_tok_slot,
    const float* __restrict__ topk_weights,
    const uint8_t* __restrict__ mid_packed,
    const uint8_t* __restrict__ mid_scales,
    const float* __restrict__ mid_gs,
    float* __restrict__ block_out
) {
    static_assert(NUM_STRIPS == 1 || NUM_STRIPS == 2 || NUM_STRIPS == 4);
    constexpr int N_BLOCKS_PER_STRIP = 32 / NUM_STRIPS;
    constexpr int N_GROUP = 4;
    constexpr int N_GROUPS_PER_STRIP = N_BLOCKS_PER_STRIP / N_GROUP;
    constexpr int G_MASK = N_GROUPS_PER_STRIP - 1;

    __shared__ __align__(16) uint8_t s_asc_full[64][32];
#if defined(QWEN4_PRO6000_SM120A)
    __shared__ __align__(128) uint8_t s_a_full[4][64][64];
    constexpr int M_STEPS = 2;
    union __align__(128) WideScratch {
        uint8_t weights[2][64][64];
        float out[32][64];
    };
    __shared__ WideScratch scratch;
    auto& s_w = scratch.weights;
    auto& s_out = scratch.out;
    __shared__ __align__(16) uint8_t s_wsc[4][64][8];
#else
    __shared__ __align__(128) uint8_t s_a_full[64][256];
    constexpr int M_STEPS = 1;
    __shared__ __align__(128) uint8_t s_w[2][64][64];
    __shared__ __align__(16) uint8_t s_wsc[2][64][8];
    __shared__ __align__(16) float s_out[16][64];
#endif
    __shared__ __align__(16) int32_t s_tok[64];
#if !defined(QWEN4_PRO6000_SM120A)
    __shared__ __align__(16) int32_t s_ts[64];
#endif
    __shared__ __align__(16) float s_scale[64];
    const uint64_t evict_pol = createpolicy_l2_evict_first_sm120();

    pdl_wait_primary();

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int mg = warp >> 2;
    const int nw = warp & 3;
    const int ar = tid >> 2;
    const int ac = (tid & 3) << 4;
    const int sw_ac = v26_swz64(ar, ac);

    const int total_tiles = tile_offsets[256];
    const int strip_work = total_tiles * N_GROUPS_PER_STRIP;

    for (int strip = 0; strip < NUM_STRIPS; ++strip) {
        const int nb_base = strip * N_BLOCKS_PER_STRIP;
        for (int work = blockIdx.x; work < strip_work; work += gridDim.x) {
            const int tile_id = work / N_GROUPS_PER_STRIP;
            const int grp = work & G_MASK;
            const int nb_grp0 = nb_base + (grp << 2);
            const int e = v34_bsearch_expert(tile_offsets, tile_id);
            const int e_cnt = expert_counts[e];
            const int e_off = expert_offsets[e];
            const int local_tile = tile_id - tile_offsets[e];
            const int row0 = local_tile * 64;
            const int tile_m = min(64, e_cnt - row0);
            if (tile_m <= 0) continue;

            const bool cache_w = (e_cnt > 64);
            auto stage_w = [&](int nb, int kt) {
                const int n_base = nb << 6;
                const size_t w_row_off = ((size_t)e * 2048 + n_base + ar) * 256 + ac;
                const size_t sc_row_off = ((size_t)e * 2048 + n_base + ar) * 32;
                const int st = kt & 1;
                const size_t nk = (size_t)kt * 64;
                if (cache_w) {
                    cp_async_cg_16b_l2_256b_zero_sm120a(&s_w[st][ar][sw_ac], down_u8 + w_row_off + nk, true);
                } else {
                    cp_async_cg_16b_evict_first_5090(&s_w[st][ar][sw_ac], down_u8 + w_row_off + nk, evict_pol);
                }
#if defined(QWEN4_PRO6000_SM120A)
                if (kt == 0) {
                    cp_async_ca_8b_5090(&s_wsc[t][ar ^ (t << 2)][0], down_sc + sc_row_off + t * 8);
                }
#else
                if (ac == 0) {
                    cp_async_ca_8b_5090(&s_wsc[st][ar][0], down_sc + sc_row_off + (size_t)kt * 8);
                }
#endif
                v9p_cp_async_commit();
            };

            const float d_ts = down_ts[e];
#if defined(QWEN4_PRO6000_SM120A)
            const bool valid = ar < tile_m;
            const int ts = valid ? sorted_tok_slot[e_off + row0 + ar] : -1;
            if (t == 0) {
                s_tok[ar] = valid ? (ts >> 3) : -1;
                s_scale[ar] = valid ? (mid_gs[ts] * d_ts * topk_weights[ts]) : 0.0f;
            }
            const int ts_ar = ts;
#else
            if (tid < 64) {
                const bool valid = (tid < tile_m);
                const int ts = valid ? sorted_tok_slot[e_off + row0 + tid] : -1;
                s_ts[tid] = ts;
                s_tok[tid] = valid ? (ts >> 3) : -1;
                s_scale[tid] = valid ? (mid_gs[ts] * d_ts * topk_weights[ts]) : 0.0f;
            }
            __syncthreads();

            const int ts_ar = s_ts[ar];
#endif
            const bool live_ar = (ts_ar >= 0);
            const size_t a_base = live_ar ? ((size_t)ts_ar * 256 + ac) : 0u;
            #pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                const uint4 av = live_ar
                    ? *reinterpret_cast<const uint4*>(mid_packed + a_base + (size_t)kt * 64)
                    : make_uint4(0u, 0u, 0u, 0u);
#if defined(QWEN4_PRO6000_SM120A)
                *reinterpret_cast<uint4*>(&s_a_full[kt][ar][sw_ac]) = av;
#else
                *reinterpret_cast<uint4*>(&s_a_full[ar][(kt << 6) + sw_ac]) = av;
#endif
            }
#if defined(QWEN4_PRO6000_SM120A)
            const int sc = (tid & 3) << 3;
            const uint2 asv = live_ar
                ? *reinterpret_cast<const uint2*>(mid_scales + (size_t)ts_ar * 32 + sc)
                : make_uint2(0u, 0u);
            *reinterpret_cast<uint2*>(&s_asc_full[ar][sc ^ (((ar >> 2) & 3) << 3)]) = asv;
#else
            if (ac < 32) {
                const uint4 asv = live_ar
                    ? *reinterpret_cast<const uint4*>(mid_scales + (size_t)ts_ar * 32 + ac)
                    : make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&s_asc_full[ar][ac]) = asv;
            }
#endif

            #pragma unroll 1
            for (int ng = 0; ng < N_GROUP; ++ng) {
                const int nb = nb_grp0 + ng;
                const int n_base = nb << 6;

                float acc[2][2][4];
                #pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    #pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) acc[mt][nt][k] = 0.0f;
                    }
                }

                stage_w(nb, 0);
                #pragma unroll 1
                for (int kt = 0; kt < 4; ++kt) {
                    const int st = kt & 1;
                    if (kt + 1 < 4) {
                        stage_w(nb, kt + 1);
                        v9p_cp_async_wait<1>();
                    } else {
                        v9p_cp_async_wait<0>();
                    }
                    __syncthreads();

#if !defined(QWEN4_PRO6000_SM120A)
                    const int kt_off = kt << 6;
#endif
                    const int kts_off = kt << 3;
                    #pragma unroll
                    for (int ks = 0; ks < 2; ++ks) {
#if defined(QWEN4_PRO6000_SM120A)
                        const int wr = (nw << 4) + ((lane & 16) >> 1) + (lane & 7);
                        const int wc = v26_swz64(wr, (ks << 5) + ((lane & 8) << 1));
                        uint32_t bf[2][2];
                        ldmatrix_m8n8_x4_bf16_v36(&s_w[st][wr][wc], bf[0][0], bf[0][1], bf[1][0], bf[1][1]);
#else
                        const int bo = (ks << 5) + (t << 2);
#endif
                        const int so = ks << 2;
                        uint32_t af[2][4];
                        uint32_t sfa[2];
                        #pragma unroll
                        for (int mt = 0; mt < 2; ++mt) {
                            const int r = (mg << 5) + (mt << 4) + g;
#if defined(QWEN4_PRO6000_SM120A)
                            const int mr = (mg << 5) + (mt << 4) + (lane & 15);
                            const int mc = (ks << 5) + (lane & 16);
                            ldmatrix_m8n8_x4_bf16_v36(&s_a_full[kt][mr][v26_swz64(mr, mc)],
                                af[mt][0], af[mt][1], af[mt][2], af[mt][3]);
                            const int sr = r + ((t & 1) << 3);
                            const int scol = (kts_off + so) ^ (((sr >> 2) & 3) << 3);
                            sfa[mt] = *reinterpret_cast<const uint32_t*>(&s_asc_full[sr][scol]);
#else
                            af[mt][0] = lds_b32_v26(&s_a_full[r][kt_off + v26_swz64(r, bo)]);
                            af[mt][1] = lds_b32_v26(&s_a_full[r + 8][kt_off + v26_swz64(r + 8, bo)]);
                            af[mt][2] = lds_b32_v26(&s_a_full[r][kt_off + v26_swz64(r, bo + 16)]);
                            af[mt][3] = lds_b32_v26(&s_a_full[r + 8][kt_off + v26_swz64(r + 8, bo + 16)]);
                            sfa[mt] = *reinterpret_cast<const uint32_t*>(&s_asc_full[r + ((t & 1) << 3)][kts_off + so]);
#endif
                        }
                        #pragma unroll
                        for (int nt = 0; nt < 2; ++nt) {
                            const int n = (nw << 4) + (nt << 3) + g;
#if defined(QWEN4_PRO6000_SM120A)
                            const uint32_t b0 = bf[nt][0];
                            const uint32_t b1 = bf[nt][1];
                            const uint32_t sfb = *reinterpret_cast<const uint32_t*>(&s_wsc[kt][n ^ (kt << 2)][so]);
#else
                            const uint32_t b0 = lds_b32_v26(&s_w[st][n][v26_swz64(n, bo)]);
                            const uint32_t b1 = lds_b32_v26(&s_w[st][n][v26_swz64(n, bo + 16)]);
                            const uint32_t sfb = *reinterpret_cast<const uint32_t*>(&s_wsc[st][n][so]);
#endif
                            #pragma unroll
                            for (int mt = 0; mt < 2; ++mt) {
                                mma_nvfp4_m16n8k64_v26(
                                    af[mt][0], af[mt][1], af[mt][2], af[mt][3], b0, b1, sfa[mt], sfb,
                                    acc[mt][nt]
                                );
                            }
                        }
                    }
                    __syncthreads();
                }

#if defined(QWEN4_PRO6000_SM120A)
                const int col4 = (lane & 15) << 2;
#else
                const int col_v2 = n_base + (lane << 1);
#endif
                #pragma unroll
                for (int half_mg = 0; half_mg < 2; ++half_mg) {
                    #pragma unroll
                    for (int first = 0; first < 2; first += M_STEPS) {
                        const int r_base = (half_mg << 5) + (first << 4);
                        if (r_base >= tile_m) continue;
                        if (mg == half_mg) {
                            #pragma unroll
                            for (int local = 0; local < M_STEPS; ++local) {
                                const int mt = first + local;
                                const int out_row = (local << 4) + g;
                                const int r0 = r_base + out_row;
                                const int r1 = r0 + 8;
                                const float sc0 = (r0 < tile_m) ? s_scale[r0] : 0.0f;
                                const float sc1 = (r1 < tile_m) ? s_scale[r1] : 0.0f;
                                #pragma unroll
                                for (int nt = 0; nt < 2; ++nt) {
#if defined(QWEN4_PRO6000_SM120A)
                                    const int lc = ((nw << 4) + (nt << 3) + (t << 1)) ^ ((g & 3) << 3);
#else
                                    const int lc = (nw << 4) + (nt << 3) + (t << 1);
#endif
                                    *reinterpret_cast<float2*>(&s_out[out_row][lc]) =
                                        make_float2(acc[mt][nt][0] * sc0, acc[mt][nt][1] * sc0);
                                    *reinterpret_cast<float2*>(&s_out[out_row + 8][lc]) =
                                        make_float2(acc[mt][nt][2] * sc1, acc[mt][nt][3] * sc1);
                                }
                            }
                        }
                        __syncthreads();

                        const int lim = min(M_STEPS * 16, tile_m - r_base);
#if defined(QWEN4_PRO6000_SM120A)
                        #pragma unroll 1
                        for (int lr = tid >> 4; lr < lim; lr += 16) {
                            const int tok = s_tok[r_base + lr];
                            if (tok >= 0) {
                                const int lc = col4 ^ ((lr & 3) << 3);
                                const float4 v = *reinterpret_cast<const float4*>(&s_out[lr][lc]);
                                float* dst = block_out + (size_t)tok * 2048ULL + n_base + col4;
                                asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
                                    :: "l"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
                            }
                        }
#else
                        #pragma unroll 1
                        for (int lr = warp; lr < lim; lr += 8) {
                            const int tok = s_tok[r_base + lr];
                            if (tok >= 0) {
                                const float2 v = *reinterpret_cast<const float2*>(&s_out[lr][lane << 1]);
                                red_global_add_v2_f32_sm120a(block_out + (size_t)tok * 2048ULL + col_v2, v.x, v.y);
                            }
                        }
#endif
                        if (r_base + M_STEPS * 16 < tile_m || (M_STEPS == 2 && ng + 1 < N_GROUP)) {
                            __syncthreads();
                        }
                    }
                }
            }
#if defined(QWEN4_PRO6000_SM120A)
            if (work + gridDim.x < strip_work || strip + 1 < NUM_STRIPS) {
                __syncthreads();
            }
#endif
        }
    }

    pdl_launch_dependents();
}

}

extern "C" __global__ __launch_bounds__(256, 3) void moe_w4a4_tma_down_reduce_rtx5090_sm120a(
    const uint8_t* __restrict__ down_u8,
    const uint8_t* __restrict__ down_sc,
    const float* __restrict__ down_ts,
    const int32_t* __restrict__ expert_counts,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ tile_offsets,
    const int32_t* __restrict__ sorted_tok_slot,
    const float* __restrict__ topk_weights,
    const uint8_t* __restrict__ mid_packed,
    const uint8_t* __restrict__ mid_scales,
    const float* __restrict__ mid_gs,
    float* __restrict__ block_out
) {
    rtx5090::moe_w4a4_tma_down_reduce_wide_l2_impl<1>(
        down_u8, down_sc, down_ts, expert_counts, expert_offsets, tile_offsets,
        sorted_tok_slot, topk_weights, mid_packed, mid_scales, mid_gs, block_out
    );
}

extern "C" __global__ __launch_bounds__(256, 3) void moe_w4a4_tma_down_reduce_2strip_rtx5090_sm120a(
    const uint8_t* __restrict__ down_u8,
    const uint8_t* __restrict__ down_sc,
    const float* __restrict__ down_ts,
    const int32_t* __restrict__ expert_counts,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ tile_offsets,
    const int32_t* __restrict__ sorted_tok_slot,
    const float* __restrict__ topk_weights,
    const uint8_t* __restrict__ mid_packed,
    const uint8_t* __restrict__ mid_scales,
    const float* __restrict__ mid_gs,
    float* __restrict__ block_out
) {
    rtx5090::moe_w4a4_tma_down_reduce_wide_l2_impl<2>(
        down_u8, down_sc, down_ts, expert_counts, expert_offsets, tile_offsets,
        sorted_tok_slot, topk_weights, mid_packed, mid_scales, mid_gs, block_out
    );
}

#if defined(QWEN4_PRO6000_SM120A)
extern "C" __global__ __launch_bounds__(256, 3) void moe_w4a4_tma_down_reduce_4strip_pro6000_sm120a(
    const uint8_t* __restrict__ down_u8,
    const uint8_t* __restrict__ down_sc,
    const float* __restrict__ down_ts,
    const int32_t* __restrict__ expert_counts,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ tile_offsets,
    const int32_t* __restrict__ sorted_tok_slot,
    const float* __restrict__ topk_weights,
    const uint8_t* __restrict__ mid_packed,
    const uint8_t* __restrict__ mid_scales,
    const float* __restrict__ mid_gs,
    float* __restrict__ block_out
) {
    rtx5090::moe_w4a4_tma_down_reduce_wide_l2_impl<4>(
        down_u8, down_sc, down_ts, expert_counts, expert_offsets, tile_offsets,
        sorted_tok_slot, topk_weights, mid_packed, mid_scales, mid_gs, block_out
    );
}
#endif

extern "C" __global__ __cluster_dims__(1, 4, 1) __launch_bounds__(256, 4)
void fused_gdn_verify_pingpong_cluster4_rtx5090_sm120a(
    const float* __restrict__ qkv,
    const float* __restrict__ a_proj,
    const float* __restrict__ b_proj,
    const __nv_bfloat16* __restrict__ A_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    const __nv_bfloat16* __restrict__ ssm_in,
    __nv_bfloat16* __restrict__ ssm_out,
    __nv_bfloat16* __restrict__ replay_kv_log,
    float* __restrict__ replay_gb_log,
    const float* __restrict__ z,
    const __nv_bfloat16* __restrict__ norm_w,
    float* __restrict__ out,
    __half* __restrict__ out_fp16,
    int B,
    int tree_alt7
) {
    const int vh = blockIdx.x;
    const int col_tile = blockIdx.y;
    if (vh >= 32 || col_tile >= 4 || B <= 0 || B > 8) return;

    const int dv_base = col_tile << 5;
    const int kh = vh >> 1;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    __shared__ __align__(16) __nv_bfloat16 s_state[128][32];
    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_q_wsq[4];
    __shared__ float s_k_wsq[4];
    __shared__ float s_red_v[8][32];
    __shared__ float s_red_y[8][32];
    __shared__ float s_y_out[8][32];
    __shared__ float s_part_sq[8];

    const __nv_bfloat16* in_head_ptr = ssm_in + (size_t)vh * 128 * 128;
    __nv_bfloat16* out_head_ptr = ssm_out + (size_t)vh * 128 * 128;
    const float a_exp = -__expf(__bfloat162float(A_log[vh]));
    const float dt_b = __bfloat162float(dt_bias[vh]);
    const float q_scale = rsqrtf(128.0f);

    pdl_wait_primary();

    {
        const int r0 = tid >> 2;
        const int c4 = (tid & 3) << 3;
        *reinterpret_cast<uint4*>(&s_state[r0][c4]) =
            *reinterpret_cast<const uint4*>(in_head_ptr + (size_t)r0 * 128 + dv_base + c4);
        *reinterpret_cast<uint4*>(&s_state[r0 + 64][c4]) =
            *reinterpret_cast<const uint4*>(in_head_ptr + (size_t)(r0 + 64) * 128 + dv_base + c4);
    }
    __syncthreads();

    float s_reg[16];
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        s_reg[r] = __bfloat162float(s_state[warp_id + (r << 3)][lane]);
    }

    for (int t = 0; t < B; ++t) {
        const float* qkv_t = qkv + (size_t)t * 8192;
        if (tid < 128) {
            const float q_raw = qkv_t[kh * 128 + tid];
            const float k_raw = qkv_t[2048 + kh * 128 + tid];
            s_q[tid] = q_raw;
            s_k[tid] = k_raw;
            const float q_wsq = warp_reduce_sum(q_raw * q_raw);
            const float k_wsq = warp_reduce_sum(k_raw * k_raw);
            if (lane == 0) {
                s_q_wsq[warp_id] = q_wsq;
                s_k_wsq[warp_id] = k_wsq;
            }
        }
        __syncthreads();

        const float inv_q = rsqrtf(s_q_wsq[0] + s_q_wsq[1] + s_q_wsq[2] + s_q_wsq[3] + 1e-6f) * q_scale;
        const float inv_k = rsqrtf(s_k_wsq[0] + s_k_wsq[1] + s_k_wsq[2] + s_k_wsq[3] + 1e-6f);
        if (tid < 128) {
            s_q[tid] *= inv_q;
            s_k[tid] *= inv_k;
        }
        const float x_a = a_proj[(size_t)t * 32 + vh] + dt_b;
        const float sp = (x_a > 20.0f) ? x_a : log1pf(__expf(x_a));
        const float decay = __expf(a_exp * sp);
        const float beta = sigmoid_f(b_proj[(size_t)t * 32 + vh]);
        __syncthreads();

        const bool log_step = (tree_alt7 != 0 && B == 8) ? (t < 6 || t == 7) : (t + 1 < B);
        if (log_step) {
            if (replay_kv_log != nullptr) {
                const size_t kv_t_base = (size_t)t * (48 * 128);
                if (((vh & 1) == 0) && col_tile == 0 && tid < 128) {
                    replay_kv_log[kv_t_base + (size_t)kh * 128 + tid] =
                        __float2bfloat16(s_k[tid]);
                }
                if (tid < 32) {
                    replay_kv_log[kv_t_base + (size_t)(16 + vh) * 128 + dv_base + tid] =
                        __float2bfloat16(qkv_t[4096 + vh * 128 + dv_base + tid]);
                }
            }
            if (replay_gb_log != nullptr && col_tile == 0 && tid == 0) {
                const size_t gb_t_base = (size_t)t * 64;
                replay_gb_log[gb_t_base + vh] = decay;
                replay_gb_log[gb_t_base + 32 + vh] = beta;
            }
        }

        float pred_v = 0.0f;
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            const int ki = warp_id + (r << 3);
            s_reg[r] *= decay;
            pred_v = fmaf(s_reg[r], s_k[ki], pred_v);
        }
        s_red_v[warp_id][lane] = pred_v;
        __syncthreads();

        const float full_pred_v =
            ((s_red_v[0][lane] + s_red_v[1][lane]) + (s_red_v[2][lane] + s_red_v[3][lane])) +
            ((s_red_v[4][lane] + s_red_v[5][lane]) + (s_red_v[6][lane] + s_red_v[7][lane]));
        const float v_val = qkv_t[4096 + vh * 128 + dv_base + lane];
        const float delta = beta * (v_val - full_pred_v);

        float y = 0.0f;
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            const int ki = warp_id + (r << 3);
            s_reg[r] = fmaf(s_k[ki], delta, s_reg[r]);
            y = fmaf(s_reg[r], s_q[ki], y);
        }
        s_red_y[warp_id][lane] = y;
        __syncthreads();

        if (warp_id == 0) {
            const float y_col =
                ((s_red_y[0][lane] + s_red_y[1][lane]) + (s_red_y[2][lane] + s_red_y[3][lane])) +
                ((s_red_y[4][lane] + s_red_y[5][lane]) + (s_red_y[6][lane] + s_red_y[7][lane]));
            s_y_out[t][lane] = y_col;
            const float psq = warp_reduce_sum(y_col * y_col);
            if (lane == 0) {
                s_part_sq[t] = psq;
            }
        }

        if (tree_alt7 != 0 && B == 8) {
            if (t == 0) {
                #pragma unroll
                for (int r = 0; r < 16; ++r) {
                    s_state[warp_id + (r << 3)][lane] = __float2bfloat16(s_reg[r]);
                }
            }
            if (t == 6) {
                __syncthreads();
                float s0_reg[16];
                #pragma unroll
                for (int r = 0; r < 16; ++r) {
                    s0_reg[r] = __bfloat162float(s_state[warp_id + (r << 3)][lane]);
                }
                __syncthreads();
                #pragma unroll
                for (int r = 0; r < 16; ++r) {
                    s_state[warp_id + (r << 3)][lane] = __float2bfloat16(s_reg[r]);
                }
                __syncthreads();
                const int r0 = tid >> 2;
                const int c4 = (tid & 3) << 3;
                *reinterpret_cast<uint4*>(out_head_ptr + (size_t)r0 * 128 + dv_base + c4) =
                    *reinterpret_cast<const uint4*>(&s_state[r0][c4]);
                *reinterpret_cast<uint4*>(out_head_ptr + (size_t)(r0 + 64) * 128 + dv_base + c4) =
                    *reinterpret_cast<const uint4*>(&s_state[r0 + 64][c4]);
                #pragma unroll
                for (int r = 0; r < 16; ++r) {
                    s_reg[r] = s0_reg[r];
                }
            }
        }
        if (t + 1 < B) {
            __syncthreads();
        }
    }

    if (!(tree_alt7 != 0 && B == 8)) {
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            s_state[warp_id + (r << 3)][lane] = __float2bfloat16(s_reg[r]);
        }
        __syncthreads();
        const int r0 = tid >> 2;
        const int c4 = (tid & 3) << 3;
        *reinterpret_cast<uint4*>(out_head_ptr + (size_t)r0 * 128 + dv_base + c4) =
            *reinterpret_cast<const uint4*>(&s_state[r0][c4]);
        *reinterpret_cast<uint4*>(out_head_ptr + (size_t)(r0 + 64) * 128 + dv_base + c4) =
            *reinterpret_cast<const uint4*>(&s_state[r0 + 64][c4]);
    }

    cluster_sync_sm120();

    if (warp_id < B) {
        const int t = warp_id;
        const float sq0 = ld_dsmem_f32_sm120(&s_part_sq[t], 0u);
        const float sq1 = ld_dsmem_f32_sm120(&s_part_sq[t], 1u);
        const float sq2 = ld_dsmem_f32_sm120(&s_part_sq[t], 2u);
        const float sq3 = ld_dsmem_f32_sm120(&s_part_sq[t], 3u);
        const float inv_rms = rsqrtf(((sq0 + sq1) + (sq2 + sq3)) * (1.0f / 128.0f) + 1e-6f);
        const float nw = __bfloat162float(norm_w[dv_base + lane]);
        const size_t idx = (size_t)t * 4096 + (size_t)vh * 128 + dv_base + lane;
        const float res = s_y_out[t][lane] * inv_rms * nw * sigmoid_f(z[idx]);
        if (out != nullptr) {
            out[idx] = res;
        }
        if (out_fp16 != nullptr) {
            out_fp16[idx] = __float2half_rn(res);
        }
    }
    cluster_sync_sm120();
    pdl_launch_dependents();
}

extern "C" __global__ __launch_bounds__(128, 4)
void fused_hc_down_up_mix_128_rtx5090_sm120a(
    const uint8_t* __restrict__ W_down_u8,
    const uint8_t* __restrict__ W_down_scale,
    float down_tensor_scale,
    const __half* X_fp16,
    const uint8_t* __restrict__ W_up_u8,
    const uint8_t* __restrict__ W_up_scale,
    float up_tensor_scale,
    const float* __restrict__ normed,
    float* __restrict__ out,
    __half* __restrict__ out_fp16,
    float* __restrict__ partials_f32,
    __half* __restrict__ x_low_fp16,
    uint32_t* __restrict__ done_u32,
    int B,
    int _reserved_n
) {
    __shared__ __align__(16) __half s_low[8][272];
    __shared__ __align__(16) float s_red[4][4][32][4];
    __shared__ uint32_t s_arrived;
    if (_reserved_n != 256 || gridDim.x != 128u || B < 1 || B > 8) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row_tile = static_cast<int>(blockIdx.x) >> 3;
    const int k_slice = static_cast<int>(blockIdx.x) & 7;
    const int row_base = row_tile * 16;

    Nvfp4TcStreamV17Sm120 st_down = nvfp4_tc_begin_v17_sm120(
        W_down_u8 + (size_t)k_slice * 512,
        W_down_scale + (size_t)k_slice * 64,
        256, 8192, row_base, warp_id, lane
    );
    pdl_wait_primary();

    float acc_down[4];
#if defined(QWEN4_PRO6000_SM120A)
    nvfp4_tc_accum_v17_sm120<false, 4>(st_down, X_fp16 + (size_t)k_slice * 1024,
        8192, 1024, B, warp_id, lane, acc_down);
#else
    nvfp4_tc_accum_v17_sm120(
        st_down, X_fp16 + (size_t)k_slice * 1024, 8192, 1024, B, warp_id, lane, acc_down
    );
#endif
    tc_tile_stash_v17_sm120(s_red[0], acc_down, tid);
    __syncthreads();

    const int l = tid >> 2;
    const int j = tid & 3;
    const int col = ((l & 3) << 1) | (j & 1);
    const int row = row_base + (l >> 2) + ((j >> 1) << 3);
    if (col < B) {
        partials_f32[((size_t)k_slice * 8 + col) * 256 + row] =
            tc_tile_sum_v17_sm120(s_red[0], l, j);
    }
    __syncthreads();
    if (tid == 0) {
        s_arrived = rtx5090::atom_acq_rel_add_u32_sm120a(&done_u32[row_tile], 1u);
    }
    __syncthreads();

    const int col_base = static_cast<int>(blockIdx.x) * 16;
    const int out_col = col_base + (l >> 2) + ((j >> 1) << 3);
#if defined(QWEN4_PRO6000_SM120A)
    float stream_value[4];
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        stream_value[s] = col < B ? normed[(size_t)col * 8192 + s * 2048 + out_col] : 0.0f;
    }
#endif
    if (s_arrived == 7u) {
        if (col < B) {
            float sum = 0.0f;
            #pragma unroll
            for (int s = 0; s < 8; ++s) {
                sum += __ldcg(&partials_f32[((size_t)s * 8 + col) * 256 + row]);
            }
            x_low_fp16[(size_t)col * 256 + row] = __float2half_rn(silu_f(sum * down_tensor_scale * 0.25f));
        }
        __syncthreads();
        if (tid == 0) {
            done_u32[row_tile] = 0u;
            rtx5090::atom_release_add_u32_sm120a(&done_u32[16], 1u);
        }
    }

    Nvfp4TcStreamV17Sm120 st_up[4];
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        st_up[s] = nvfp4_tc_begin_v17_sm120(
            W_up_u8, W_up_scale, 8192, 256, s * 2048 + col_base, warp_id, lane
        );
    }
    if (tid == 0) {
        while (rtx5090::ld_acquire_u32_sm120a(&done_u32[16]) < 16u) {
            __nanosleep(8);
        }
    }
    __syncthreads();

    for (int i = tid; i < B * 32; i += 128) {
        reinterpret_cast<uint4*>(s_low[i >> 5])[i & 31] =
            __ldcg(reinterpret_cast<const uint4*>(x_low_fp16) + i);
    }
    __syncthreads();
    if (tid == 0) {
        if (rtx5090::atom_acq_rel_add_u32_sm120a(&done_u32[17], 1u) == 127u) {
            rtx5090::st_release_u32_sm120a(&done_u32[16], 0u);
            rtx5090::st_release_u32_sm120a(&done_u32[17], 0u);
        }
    }

    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        float acc_up[4];
        nvfp4_tc_accum_v17_sm120(st_up[s], &s_low[0][0], 272, 256, B, warp_id, lane, acc_up);
        tc_tile_stash_v17_sm120(s_red[s], acc_up, tid);
    }
    __syncthreads();

    const int tok = col;
    if (tok < B) {
        float contrib = 0.0f;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const float gate = sigmoid_f(tc_tile_sum_v17_sm120(s_red[s], l, j) * up_tensor_scale);
#if defined(QWEN4_PRO6000_SM120A)
            contrib = fmaf(gate, stream_value[s], contrib);
#else
            contrib = fmaf(gate, normed[(size_t)tok * 8192 + s * 2048 + out_col], contrib);
#endif
        }
        const float val = contrib * 0.25f;
        const size_t idx = (size_t)tok * 2048 + out_col;
        if (out != nullptr) {
            out[idx] = val;
        }
        if (out_fp16 != nullptr) {
            out_fp16[idx] = __float2half_rn(val);
        }
    }
    pdl_launch_dependents();
}

#if defined(QWEN4_PRO6000_SM120A)
extern "C" __global__ __launch_bounds__(512, 1)
void fused_router_and_shared_gate_up_pro6000_sm120a(
    const __nv_bfloat16* __restrict__ W_router_bf16,
    const uint8_t* __restrict__ W_sh_gate_u8,
    const uint8_t* __restrict__ W_sh_gate_sc,
    float sh_gate_ts,
    const uint8_t* __restrict__ W_sh_up_u8,
    const uint8_t* __restrict__ W_sh_up_sc,
    float sh_up_ts,
    const __nv_bfloat16* __restrict__ sh_gate_w,
    const float* __restrict__ x_f32,
    const __half* __restrict__ x_fp16,
    float* __restrict__ router_logits,
    float* __restrict__ sh_mid,
    float* __restrict__ sh_gate_scalar,
    int N_sh,
    int K,
    int B
)
#else
extern "C" __global__ __cluster_dims__(4, 1, 1) __launch_bounds__(128, 4)
void fused_router_and_shared_gate_up_cluster4_rtx5090_sm120a(
    const __nv_bfloat16* __restrict__ W_router_bf16,
    const uint8_t* __restrict__ W_sh_gate_u8,
    const uint8_t* __restrict__ W_sh_gate_sc,
    float sh_gate_ts,
    const uint8_t* __restrict__ W_sh_up_u8,
    const uint8_t* __restrict__ W_sh_up_sc,
    float sh_up_ts,
    const __nv_bfloat16* __restrict__ sh_gate_w,
    const float* __restrict__ x_f32,
    const __half* __restrict__ x_fp16,
    float* __restrict__ router_logits,
    float* __restrict__ sh_mid,
    float* __restrict__ sh_gate_scalar,
    int N_sh,
    int K,
    int B
)
#endif
{
#if defined(QWEN4_PRO6000_SM120A)
    const int cluster_id = blockIdx.x;
    const int rank = threadIdx.x >> 7;
    const int tid = threadIdx.x & 127;
    __shared__ __align__(16) float scratch[4][4][32][4];
    auto& s_red = scratch[rank];
#else
    const int cluster_id = static_cast<int>(blockIdx.x) >> 2;
    const int rank = static_cast<int>(blockIdx.x) & 3;
    const int tid = threadIdx.x;
    __shared__ __align__(16) float s_red[4][32][4];
    __shared__ __align__(16) float s_part[8][16];
#endif
    const int sh_clusters = (N_sh + 15) >> 4;
    if (cluster_id > 16 + sh_clusters || B < 1 || B > 8 || (K & 255) != 0) return;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    if (cluster_id == 16 + sh_clusters) {
#if defined(QWEN4_PRO6000_SM120A)
        __shared__ float gates[4][8][4];
        auto& s_g = gates[rank];
#else
        __shared__ float s_g[8][4];
#endif
        const int slice_v16 = K >> 6;
        const int base_v16 = rank * slice_v16;
        pdl_wait_primary();
        for (int b = 0; b < B; ++b) {
            float gdot = 0.0f;
            for (int i = tid; i < slice_v16; i += 128) {
                const int idx16 = base_v16 + i;
                const uint4 graw0 = reinterpret_cast<const uint4*>(sh_gate_w)[idx16 * 2];
                const uint4 graw1 = reinterpret_cast<const uint4*>(sh_gate_w)[idx16 * 2 + 1];
                const float4* xp = reinterpret_cast<const float4*>(x_f32 + (size_t)b * K + (idx16 << 4));
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const uint4 gr = (h == 0) ? graw0 : graw1;
                    const float4 xa = xp[2 * h];
                    const float4 xc = xp[2 * h + 1];
                    const float2 g0 = bf16x2_bits_to_f2_v15_sm120(gr.x);
                    const float2 g1 = bf16x2_bits_to_f2_v15_sm120(gr.y);
                    const float2 g2 = bf16x2_bits_to_f2_v15_sm120(gr.z);
                    const float2 g3 = bf16x2_bits_to_f2_v15_sm120(gr.w);
                    gdot = fmaf(g0.x, xa.x, fmaf(g0.y, xa.y, fmaf(g1.x, xa.z, fmaf(g1.y, xa.w, gdot))));
                    gdot = fmaf(g2.x, xc.x, fmaf(g2.y, xc.y, fmaf(g3.x, xc.z, fmaf(g3.y, xc.w, gdot))));
                }
            }
            const float wg = warp_reduce_sum(gdot);
            if (lane == 0) s_g[b][warp_id] = wg;
        }
        __syncthreads();
#if defined(QWEN4_PRO6000_SM120A)
        if (rank == 0 && tid < B) {
            auto partial = [&](int r) {
                const float* values = gates[r][tid];
                return ((values[0] + values[1]) + values[2]) + values[3];
            };
            const float sum = (partial(0) + partial(1)) + (partial(2) + partial(3));
            sh_gate_scalar[tid] = sigmoid_f(sum);
        }
#else
        if (tid < B) {
            s_part[tid][0] = ((s_g[tid][0] + s_g[tid][1]) + s_g[tid][2]) + s_g[tid][3];
        }
        cluster_sync_sm120();
        if (rank == 0 && tid < B) {
            const float sum =
                (s_part[tid][0] + ld_dsmem_f32_sm120(&s_part[tid][0], 1u)) +
                (ld_dsmem_f32_sm120(&s_part[tid][0], 2u) + ld_dsmem_f32_sm120(&s_part[tid][0], 3u));
            sh_gate_scalar[tid] = sigmoid_f(sum);
        }
        cluster_sync_sm120();
#endif
        pdl_launch_dependents();
        return;
    }

    const int l = tid >> 2;
    const int j = tid & 3;
    const int col = ((l & 3) << 1) | (j & 1);
    const int local_row = (l >> 2) + ((j >> 1) << 3);

    if (cluster_id >= 16) {
        const int row_base = (cluster_id - 16) * 16;
        const int k_half = rank & 1;
        const int k_len = K >> 1;
        const bool is_up = (rank >= 2);
        const uint8_t* w_u8 = (is_up ? W_sh_up_u8 : W_sh_gate_u8) + (size_t)k_half * (k_len >> 1);
        const uint8_t* w_sc = (is_up ? W_sh_up_sc : W_sh_gate_sc) + (size_t)k_half * (k_len >> 4);
        Nvfp4TcStreamV17Sm120 st = nvfp4_tc_begin_v17_sm120(w_u8, w_sc, N_sh, K, row_base, warp_id, lane);
        pdl_wait_primary();
        float acc[4];
        nvfp4_tc_accum_v17_sm120(
            st, x_fp16 + (size_t)k_half * k_len, K, k_len, B, warp_id, lane, acc);
        tc_tile_stash_v17_sm120(s_red, acc, tid);
        __syncthreads();
#if defined(QWEN4_PRO6000_SM120A)
        const int row = row_base + local_row;
        if (rank == 0 && col < B && row < N_sh) {
            const float g = (tc_tile_sum_v17_sm120(scratch[0], l, j) + tc_tile_sum_v17_sm120(scratch[1], l, j)) * sh_gate_ts;
            const float u = (tc_tile_sum_v17_sm120(scratch[2], l, j) + tc_tile_sum_v17_sm120(scratch[3], l, j)) * sh_up_ts;
            sh_mid[(size_t)col * N_sh + row] = silu_f(g) * u;
        }
#else
        if (col < B) {
            s_part[col][local_row] = tc_tile_sum_v17_sm120(s_red, l, j);
        }
        cluster_sync_sm120();
        const int row = row_base + local_row;
        if (rank == 0 && col < B && row < N_sh) {
            const float g = (s_part[col][local_row] + ld_dsmem_f32_sm120(&s_part[col][local_row], 1u)) * sh_gate_ts;
            const float u = (ld_dsmem_f32_sm120(&s_part[col][local_row], 2u) +
                             ld_dsmem_f32_sm120(&s_part[col][local_row], 3u)) * sh_up_ts;
            sh_mid[(size_t)col * N_sh + row] = silu_f(g) * u;
        }
        cluster_sync_sm120();
#endif
        pdl_launch_dependents();
        return;
    }

    const int g = lane >> 2;
    const int t = lane & 3;
    const int row_base = cluster_id * 16;
    const int k_slice = K >> 2;
    const int k_off = rank * k_slice;
    const __nv_bfloat16* w_lo = W_router_bf16 + (size_t)(row_base + g) * K + k_off + (t << 4);
    const __nv_bfloat16* w_hi = W_router_bf16 + (size_t)(row_base + g + 8) * K + k_off + (t << 4);
    const bool tok = g < B;
    const float* xg = x_f32 + (size_t)(tok ? g : 0) * K + k_off + (t << 4);
    const int n_chunks = k_slice >> 6;

    uint4 wl0 = make_uint4(0u, 0u, 0u, 0u), wl1 = wl0, wh0 = wl0, wh1 = wl0;
    if (warp_id < n_chunks) {
        wl0 = ld_l2_256b_u4_sm120(reinterpret_cast<const uint4*>(w_lo + (warp_id << 6)));
        wl1 = ld_l2_256b_u4_sm120(reinterpret_cast<const uint4*>(w_lo + (warp_id << 6)) + 1);
        wh0 = ld_l2_256b_u4_sm120(reinterpret_cast<const uint4*>(w_hi + (warp_id << 6)));
        wh1 = ld_l2_256b_u4_sm120(reinterpret_cast<const uint4*>(w_hi + (warp_id << 6)) + 1);
    }
    pdl_wait_primary();

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll 1
    for (int c = warp_id; c < n_chunks; c += 4) {
        const uint32_t lq[8] = {wl0.x, wl0.y, wl0.z, wl0.w, wl1.x, wl1.y, wl1.z, wl1.w};
        const uint32_t hq[8] = {wh0.x, wh0.y, wh0.z, wh0.w, wh1.x, wh1.y, wh1.z, wh1.w};
        if (c + 4 < n_chunks) {
            wl0 = ld_l2_256b_u4_sm120(reinterpret_cast<const uint4*>(w_lo + ((c + 4) << 6)));
            wl1 = ld_l2_256b_u4_sm120(reinterpret_cast<const uint4*>(w_lo + ((c + 4) << 6)) + 1);
            wh0 = ld_l2_256b_u4_sm120(reinterpret_cast<const uint4*>(w_hi + ((c + 4) << 6)));
            wh1 = ld_l2_256b_u4_sm120(reinterpret_cast<const uint4*>(w_hi + ((c + 4) << 6)) + 1);
        }
        #pragma unroll
        for (int jj = 0; jj < 4; ++jj) {
            const float4 xv = tok ? reinterpret_cast<const float4*>(xg + (c << 6))[jj] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            uint32_t b0_hi, b0_lo, b1_hi, b1_lo;
            bf16_hi_lo_bits_v18_sm120(xv.x, xv.y, b0_hi, b0_lo);
            bf16_hi_lo_bits_v18_sm120(xv.z, xv.w, b1_hi, b1_lo);
            mma_m16n8k16_bf16_v17_sm120(lq[2 * jj], hq[2 * jj], lq[2 * jj + 1], hq[2 * jj + 1], b0_hi, b1_hi, acc);
            mma_m16n8k16_bf16_v17_sm120(lq[2 * jj], hq[2 * jj], lq[2 * jj + 1], hq[2 * jj + 1], b0_lo, b1_lo, acc);
        }
    }
    tc_tile_stash_v17_sm120(s_red, acc, tid);
    __syncthreads();
#if defined(QWEN4_PRO6000_SM120A)
    if (rank == 0 && col < B) {
        const float sum =
            (tc_tile_sum_v17_sm120(scratch[0], l, j) + tc_tile_sum_v17_sm120(scratch[1], l, j)) +
            (tc_tile_sum_v17_sm120(scratch[2], l, j) + tc_tile_sum_v17_sm120(scratch[3], l, j));
        router_logits[(size_t)col * 256 + row_base + local_row] = sum;
    }
#else
    if (col < B) {
        s_part[col][local_row] = tc_tile_sum_v17_sm120(s_red, l, j);
    }
    cluster_sync_sm120();
    if (rank == 0 && col < B) {
        const float sum =
            (s_part[col][local_row] + ld_dsmem_f32_sm120(&s_part[col][local_row], 1u)) +
            (ld_dsmem_f32_sm120(&s_part[col][local_row], 2u) + ld_dsmem_f32_sm120(&s_part[col][local_row], 3u));
        router_logits[(size_t)col * 256 + row_base + local_row] = sum;
    }
    cluster_sync_sm120();
#endif
    pdl_launch_dependents();
}

#if !defined(QWEN4_PRO6000_SM120A)
extern "C" __global__ __cluster_dims__(1, 4, 1) __launch_bounds__(256, 4)
void gdn_verify_deferred_replay_cluster4_rtx5090_sm120a(
    const float* __restrict__ qkv_post_conv,
    const float* __restrict__ a_proj,
    const float* __restrict__ b_proj,
    const __nv_bfloat16* __restrict__ a_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    __nv_bfloat16* const* __restrict__ ssm_in_ptrs,
    __nv_bfloat16* const* __restrict__ ssm_out_ptrs,
    const __nv_bfloat16* const* __restrict__ prev_replay_kv_ptrs,
    const float* const* __restrict__ prev_replay_gb_ptrs,
    const int32_t* __restrict__ prev_adv,
    __nv_bfloat16* const* __restrict__ replay_kv_out_ptrs,
    float* const* __restrict__ replay_gb_out_ptrs,
    const float* __restrict__ z_buf,
    const __nv_bfloat16* __restrict__ norm_w,
    float* __restrict__ out,
    __half* __restrict__ out_fp16,
    uint32_t* __restrict__ head_done,
    int C,
    int K,
    int max_log_steps
) {
    (void)head_done;
    const int vh = blockIdx.x;
    const int col_tile = blockIdx.y;
    const int c = blockIdx.z;
    if (vh >= 32 || col_tile >= 4 || c >= C || K < 1 || K > V25_MAX_K) return;

    const int kh = vh >> 1;
    const int dv_base = col_tile << 5;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    __shared__ __align__(16) __nv_bfloat16 s_state[128][32];
    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_q_wsq[4];
    __shared__ float s_k_wsq[4];
    __shared__ float s_red_v[8][32];
    __shared__ float s_red_y[8][32];
    __shared__ float s_y_out[V25_MAX_K][32];
    __shared__ float s_part_sq[V25_MAX_K];

    pdl_wait_primary();

    __nv_bfloat16* in_head = ssm_in_ptrs[c] + (size_t)vh * 128 * 128;
    __nv_bfloat16* out_head = (ssm_out_ptrs != nullptr)
        ? (ssm_out_ptrs[c] + (size_t)vh * 128 * 128)
        : nullptr;

    {
        const int r0 = tid >> 2;
        const int c4 = (tid & 3) << 3;
        const uint4* p0 = reinterpret_cast<const uint4*>(in_head + (size_t)r0 * 128 + dv_base + c4);
        const uint4* p1 = reinterpret_cast<const uint4*>(in_head + (size_t)(r0 + 64) * 128 + dv_base + c4);
        *reinterpret_cast<uint4*>(&s_state[r0][c4]) = (C >= 32) ? ld_cs_u4_sm120(p0) : *p0;
        *reinterpret_cast<uint4*>(&s_state[r0 + 64][c4]) = (C >= 32) ? ld_cs_u4_sm120(p1) : *p1;
    }
    __syncthreads();

    float s_reg[16];
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        s_reg[r] = __bfloat162float(s_state[warp_id + (r << 3)][lane]);
    }

    const int n_prev = (prev_adv != nullptr && prev_replay_kv_ptrs != nullptr && prev_replay_gb_ptrs != nullptr)
        ? min(max(prev_adv[c], 0), max_log_steps)
        : 0;
    const __nv_bfloat16* p_kv = (n_prev > 0) ? prev_replay_kv_ptrs[c] : nullptr;
    const float* p_gb = (n_prev > 0) ? prev_replay_gb_ptrs[c] : nullptr;

    if (n_prev > 0 && p_kv != nullptr && p_gb != nullptr) {
        for (int t = 0; t < n_prev; ++t) {
            const size_t kv_t_base = (size_t)t * (48 * 128);
            if (tid < 128) {
                s_k[tid] = __bfloat162float(p_kv[kv_t_base + (size_t)kh * 128 + tid]);
            }
            const float decay = p_gb[(size_t)t * 64 + vh];
            const float beta = p_gb[(size_t)t * 64 + 32 + vh];
            __syncthreads();

            float pred_v = 0.0f;
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                const int ki = warp_id + (r << 3);
                s_reg[r] *= decay;
                pred_v = fmaf(s_reg[r], s_k[ki], pred_v);
            }
            s_red_v[warp_id][lane] = pred_v;
            __syncthreads();

            const float full_pred_v =
                ((s_red_v[0][lane] + s_red_v[1][lane]) + (s_red_v[2][lane] + s_red_v[3][lane])) +
                ((s_red_v[4][lane] + s_red_v[5][lane]) + (s_red_v[6][lane] + s_red_v[7][lane]));
            const float v_val = __bfloat162float(p_kv[kv_t_base + (size_t)(16 + vh) * 128 + dv_base + lane]);
            const float delta = beta * (v_val - full_pred_v);
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                s_reg[r] = fmaf(s_k[warp_id + (r << 3)], delta, s_reg[r]);
            }
            __syncthreads();
        }
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            const __nv_bfloat16 bf = __float2bfloat16(s_reg[r]);
            s_state[warp_id + (r << 3)][lane] = bf;
            s_reg[r] = __bfloat162float(bf);
        }
        __syncthreads();
        {
            const int r0 = tid >> 2;
            const int c4 = (tid & 3) << 3;
            *reinterpret_cast<uint4*>(in_head + (size_t)r0 * 128 + dv_base + c4) =
                *reinterpret_cast<const uint4*>(&s_state[r0][c4]);
            *reinterpret_cast<uint4*>(in_head + (size_t)(r0 + 64) * 128 + dv_base + c4) =
                *reinterpret_cast<const uint4*>(&s_state[r0 + 64][c4]);
        }
        __syncthreads();
    }

    __nv_bfloat16* log_kv = replay_kv_out_ptrs[c];
    float* log_gb = replay_gb_out_ptrs[c];
    const float a_exp = -__expf(__bfloat162float(a_log[vh]));
    const float dt_b = __bfloat162float(dt_bias[vh]);
    const float q_scale = rsqrtf(128.0f);

    for (int k_step = 0; k_step < K; ++k_step) {
        const size_t row_idx = (size_t)c * K + k_step;
        const float* qkv_r = qkv_post_conv + row_idx * 8192;
        if (tid < 128) {
            const float q_raw = qkv_r[(size_t)kh * 128 + tid];
            const float k_raw = qkv_r[(size_t)(16 + kh) * 128 + tid];
            s_q[tid] = q_raw;
            s_k[tid] = k_raw;
            const float q_wsq = warp_reduce_sum(q_raw * q_raw);
            const float k_wsq = warp_reduce_sum(k_raw * k_raw);
            if (lane == 0) {
                s_q_wsq[warp_id] = q_wsq;
                s_k_wsq[warp_id] = k_wsq;
            }
        }
        __syncthreads();

        const float q_inv = rsqrtf(s_q_wsq[0] + s_q_wsq[1] + s_q_wsq[2] + s_q_wsq[3] + 1e-6f) * q_scale;
        const float k_inv = rsqrtf(s_k_wsq[0] + s_k_wsq[1] + s_k_wsq[2] + s_k_wsq[3] + 1e-6f);
        if (tid < 128) {
            s_q[tid] = s_q[tid] * q_inv;
            s_k[tid] = s_k[tid] * k_inv;
        }
        const float a_in = a_proj[row_idx * 32 + vh] + dt_b;
        const float sp = (a_in > 20.0f) ? a_in : __logf(1.0f + __expf(a_in));
        const float decay = __expf(a_exp * sp);
        const float beta = sigmoid_f(b_proj[row_idx * 32 + vh]);
        __syncthreads();

        if (k_step < max_log_steps) {
            const size_t kv_t_base = (size_t)k_step * (48 * 128);
            if (log_kv != nullptr) {
                if (col_tile == 0 && (vh & 1) == 0 && tid < 128) {
                    log_kv[kv_t_base + (size_t)kh * 128 + tid] = __float2bfloat16(s_k[tid]);
                }
                if (tid < 32) {
                    log_kv[kv_t_base + (size_t)(16 + vh) * 128 + dv_base + tid] =
                        __float2bfloat16(qkv_r[(size_t)(32 + vh) * 128 + dv_base + tid]);
                }
            }
            if (log_gb != nullptr && col_tile == 0 && tid == 0) {
                log_gb[(size_t)k_step * 64 + vh] = decay;
                log_gb[(size_t)k_step * 64 + 32 + vh] = beta;
            }
        }

        float pred_v = 0.0f;
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            const int ki = warp_id + (r << 3);
            s_reg[r] *= decay;
            pred_v = fmaf(s_reg[r], s_k[ki], pred_v);
        }
        s_red_v[warp_id][lane] = pred_v;
        __syncthreads();

        const float full_pred_v =
            ((s_red_v[0][lane] + s_red_v[1][lane]) + (s_red_v[2][lane] + s_red_v[3][lane])) +
            ((s_red_v[4][lane] + s_red_v[5][lane]) + (s_red_v[6][lane] + s_red_v[7][lane]));
        const float v_val = qkv_r[(size_t)(32 + vh) * 128 + dv_base + lane];
        const float delta = beta * (v_val - full_pred_v);

        float y = 0.0f;
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            const int ki = warp_id + (r << 3);
            s_reg[r] = fmaf(s_k[ki], delta, s_reg[r]);
            y = fmaf(s_reg[r], s_q[ki], y);
        }
        s_red_y[warp_id][lane] = y;
        __syncthreads();

        if (warp_id == 0) {
            const float y_col =
                ((s_red_y[0][lane] + s_red_y[1][lane]) + (s_red_y[2][lane] + s_red_y[3][lane])) +
                ((s_red_y[4][lane] + s_red_y[5][lane]) + (s_red_y[6][lane] + s_red_y[7][lane]));
            s_y_out[k_step][lane] = y_col;
            const float psq = warp_reduce_sum(y_col * y_col);
            if (lane == 0) {
                s_part_sq[k_step] = psq;
            }
        }
        if (k_step + 1 < K) {
            __syncthreads();
        }
    }

    if (out_head != nullptr) {
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            s_state[warp_id + (r << 3)][lane] = __float2bfloat16(s_reg[r]);
        }
        __syncthreads();
        {
            const int r0 = tid >> 2;
            const int c4 = (tid & 3) << 3;
            *reinterpret_cast<uint4*>(out_head + (size_t)r0 * 128 + dv_base + c4) =
                *reinterpret_cast<const uint4*>(&s_state[r0][c4]);
            *reinterpret_cast<uint4*>(out_head + (size_t)(r0 + 64) * 128 + dv_base + c4) =
                *reinterpret_cast<const uint4*>(&s_state[r0 + 64][c4]);
        }
    }

    cluster_sync_sm120();

    const float nw = __bfloat162float(norm_w[dv_base + lane]);
    for (int t = warp_id; t < K; t += 8) {
        const float sq0 = ld_dsmem_f32_sm120(&s_part_sq[t], 0u);
        const float sq1 = ld_dsmem_f32_sm120(&s_part_sq[t], 1u);
        const float sq2 = ld_dsmem_f32_sm120(&s_part_sq[t], 2u);
        const float sq3 = ld_dsmem_f32_sm120(&s_part_sq[t], 3u);
        const float inv_rms = rsqrtf(((sq0 + sq1) + (sq2 + sq3)) * (1.0f / 128.0f) + 1e-6f);
        const size_t idx = ((size_t)c * K + t) * 4096 + (size_t)vh * 128 + dv_base + lane;
        const float gated = (s_y_out[t][lane] * inv_rms * nw) * sigmoid_f(z_buf[idx]);
        if (out != nullptr) {
            out[idx] = gated;
        }
        if (out_fp16 != nullptr) {
            out_fp16[idx] = __float2half_rn(gated);
        }
    }
    cluster_sync_sm120();
    pdl_launch_dependents();
}
#endif

#if defined(QWEN4_PRO6000_SM120A)
__device__ __forceinline__ float hc_sum16(const float* v) {
    float q[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        q[i] = (v[4*i] + v[4*i+1]) + (v[4*i+2] + v[4*i+3]);
    }
    return (q[0] + q[1]) + (q[2] + q[3]);
}

extern "C" __global__ __launch_bounds__(512, 2)
void fused_hc_inject_rmsnorm_pro6000_sm120a(
#else
extern "C" __global__ __cluster_dims__(4, 1, 1) __launch_bounds__(128, 4)
void fused_hc_inject_rmsnorm_cluster4_rtx5090_sm120a(
#endif
    const __nv_bfloat16* __restrict__ inject_w_bf16,
    const float* __restrict__ prev_hc_normed,
    const float* __restrict__ block_out,
    float* __restrict__ hc_streams,
    const __nv_bfloat16* __restrict__ next_norm_w_bf16,
    float* __restrict__ next_hc_normed,
    __half* __restrict__ next_hc_normed_fp16,
    float eps,
    int B
) {
#if defined(QWEN4_PRO6000_SM120A)
    const int s = static_cast<int>(blockIdx.x);
    const int rank = static_cast<int>(threadIdx.x) >> 7;
    const int b = static_cast<int>(blockIdx.y);
    if (s >= 4 || b >= B || B <= 0) return;

    const int tid = threadIdx.x & 127;
    const int warp_id = threadIdx.x >> 5;
    const int lane = tid & 31;

    __shared__ float s_red[16];
    __shared__ float s_sq[16];

#else
    const int s = static_cast<int>(blockIdx.x) >> 2;
    const int rank = static_cast<int>(blockIdx.x) & 3;
    const int b = static_cast<int>(blockIdx.y);
    if (s >= 4 || b >= B || B <= 0) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_red[4];
    __shared__ float s_part_dot;
    __shared__ float s_part_sq;
#endif

    const uint4* w_row = reinterpret_cast<const uint4*>(inject_w_bf16 + (size_t)s * 8192);
    const int vec_base = rank * 256;
    const uint4 w0_raw = w_row[vec_base + tid];
    const uint4 w1_raw = w_row[vec_base + 128 + tid];

    pdl_wait_primary();

    const float* prev_tok = prev_hc_normed + (size_t)b * 8192;
    float dot = 0.0f;
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int vec_idx = vec_base + pass * 128 + tid;
        const uint4 raw = (pass == 0) ? w0_raw : w1_raw;
        const __nv_bfloat162* bf2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        const float2 w0 = __bfloat1622float2(bf2[0]);
        const float2 w1 = __bfloat1622float2(bf2[1]);
        const float2 w2 = __bfloat1622float2(bf2[2]);
        const float2 w3 = __bfloat1622float2(bf2[3]);

        const float* xb = prev_tok + (vec_idx << 3);
        const float4 x0 = *reinterpret_cast<const float4*>(xb);
        const float4 x1 = *reinterpret_cast<const float4*>(xb + 4);
        dot = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x0.z, fmaf(w1.y, x0.w, dot))));
        dot = fmaf(w2.x, x1.x, fmaf(w2.y, x1.y, fmaf(w3.x, x1.z, fmaf(w3.y, x1.w, dot))));
    }

#if defined(QWEN4_PRO6000_SM120A)
    const float ws = warp_reduce_sum(dot);
    if (lane == 0) s_red[warp_id] = ws;
    __syncthreads();
    const float tot = hc_sum16(s_red);
#else
    const float ws = warp_reduce_sum(dot);
    if (lane == 0) s_red[warp_id] = ws;
    __syncthreads();
    if (tid == 0) {
        s_part_dot = (s_red[0] + s_red[1]) + (s_red[2] + s_red[3]);
    }
    cluster_sync_sm120();

    const float tot =
        (ld_dsmem_f32_sm120(&s_part_dot, 0u) + ld_dsmem_f32_sm120(&s_part_dot, 1u)) +
        (ld_dsmem_f32_sm120(&s_part_dot, 2u) + ld_dsmem_f32_sm120(&s_part_dot, 3u));
#endif
    const float alpha = 2.0f * sigmoid_f(tot * 0.25f);

    const int col = (rank << 9) + (tid << 2);
    const size_t stream_off = (size_t)b * 8192 + (size_t)s * 2048 + col;
    const float4 bo = *reinterpret_cast<const float4*>(block_out + (size_t)b * 2048 + col);
    float4 v = *reinterpret_cast<const float4*>(hc_streams + stream_off);

    v.x = fmaf(bo.x, alpha, v.x);
    v.y = fmaf(bo.y, alpha, v.y);
    v.z = fmaf(bo.z, alpha, v.z);
    v.w = fmaf(bo.w, alpha, v.w);
    *reinterpret_cast<float4*>(hc_streams + stream_off) = v;

    const float lsq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, v.w * v.w)));
#if defined(QWEN4_PRO6000_SM120A)
    const float wsq = warp_reduce_sum(lsq);
    if (lane == 0) s_sq[warp_id] = wsq;
    __syncthreads();
    const float tot_sq = hc_sum16(s_sq);
#else
    const float wsq = warp_reduce_sum(lsq);
    if (lane == 0) s_red[warp_id] = wsq;
    __syncthreads();
    if (tid == 0) {
        s_part_sq = (s_red[0] + s_red[1]) + (s_red[2] + s_red[3]);
    }
    cluster_sync_sm120();

    const float tot_sq =
        (ld_dsmem_f32_sm120(&s_part_sq, 0u) + ld_dsmem_f32_sm120(&s_part_sq, 1u)) +
        (ld_dsmem_f32_sm120(&s_part_sq, 2u) + ld_dsmem_f32_sm120(&s_part_sq, 3u));
#endif
    const float inv = rsqrtf(tot_sq * (1.0f / 2048.0f) + eps);

    const uint2 nwr = *reinterpret_cast<const uint2*>(next_norm_w_bf16 + (size_t)s * 2048 + col);
    const __nv_bfloat162* nw2 = reinterpret_cast<const __nv_bfloat162*>(&nwr);
    const float2 g0 = __bfloat1622float2(nw2[0]);
    const float2 g1 = __bfloat1622float2(nw2[1]);

    float4 n0;
    n0.x = v.x * inv * (g0.x + 1.0f);
    n0.y = v.y * inv * (g0.y + 1.0f);
    n0.z = v.z * inv * (g1.x + 1.0f);
    n0.w = v.w * inv * (g1.y + 1.0f);

    if (next_hc_normed != nullptr) {
        *reinterpret_cast<float4*>(next_hc_normed + stream_off) = n0;
    }
    if (next_hc_normed_fp16 != nullptr) {
        __half2 h[2];
        h[0] = __floats2half2_rn(n0.x, n0.y);
        h[1] = __floats2half2_rn(n0.z, n0.w);
        *reinterpret_cast<uint2*>(next_hc_normed_fp16 + stream_off) =
            *reinterpret_cast<const uint2*>(h);
    }
#if !defined(QWEN4_PRO6000_SM120A)
    cluster_sync_sm120();
#endif
    pdl_launch_dependents();
}

#if defined(QWEN4_PRO6000_SM120A)
extern "C" __global__ __launch_bounds__(512, 2)
void gemv_nvfp4_tc_b8_splitk_pro6000_sm120a(
#else
extern "C" __global__ __cluster_dims__(4, 1, 1) __launch_bounds__(128, 4)
void gemv_nvfp4_tc_b8_splitk_cluster4_rtx5090_sm120a(
#endif
    const uint8_t* __restrict__ W_u8,
    const uint8_t* __restrict__ W_scale,
    float tensor_scale,
    const __half* __restrict__ X_fp16,
    float* __restrict__ Y,
    int N,
    int K,
    int B
) {
#if defined(QWEN4_PRO6000_SM120A)
    const int row_base = blockIdx.x * 16;
    const int rank = threadIdx.x >> 7;
    const int tid = threadIdx.x & 127;
    __shared__ __align__(16) float scratch[4][4][32][4];
    auto& s_red = scratch[rank];
#else
    const int row_base = (blockIdx.x >> 2) * 16;
    const int rank = blockIdx.x & 3;
    const int tid = threadIdx.x;
    __shared__ __align__(16) float s_red[4][32][4];
    __shared__ __align__(16) float s_part[8][16];
#endif
    if (row_base >= N || B < 1 || B > 8 || (K & 255) != 0) return;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int k_slice = K >> 2;
    const uint8_t* w_u8 = W_u8 + (size_t)rank * (size_t)(k_slice >> 1);
    const uint8_t* w_sc = W_scale + (size_t)rank * (size_t)(k_slice >> 4);
    Nvfp4TcStreamV17Sm120 st = nvfp4_tc_begin_v17_sm120(w_u8, w_sc, N, K, row_base, warp_id, lane);
    pdl_wait_primary();
    float acc[4];
#if defined(QWEN4_PRO6000_SM120A)
    nvfp4_tc_accum_v17_sm120<false, 2>(
#else
    nvfp4_tc_accum_v17_sm120(
#endif
        st, X_fp16 + (size_t)rank * (size_t)k_slice, K, k_slice, B, warp_id, lane, acc
    );
    tc_tile_stash_v17_sm120(s_red, acc, tid);
    __syncthreads();
    const int l = tid >> 2;
    const int j = tid & 3;
    const int col = ((l & 3) << 1) | (j & 1);
    const int local_row = (l >> 2) + ((j >> 1) << 3);
    const int row = row_base + local_row;
#if defined(QWEN4_PRO6000_SM120A)
    if (rank == 0 && col < B && row < N) {
        const float sum =
            (tc_tile_sum_v17_sm120(scratch[0], l, j) + tc_tile_sum_v17_sm120(scratch[1], l, j)) +
            (tc_tile_sum_v17_sm120(scratch[2], l, j) + tc_tile_sum_v17_sm120(scratch[3], l, j));
        Y[(size_t)col * N + row] = sum * tensor_scale;
    }
#else
    if (col < B) {
        s_part[col][local_row] = tc_tile_sum_v17_sm120(s_red, l, j);
    }
    cluster_sync_sm120();
    if (rank == 0 && col < B && row < N) {
        const float sum =
            (s_part[col][local_row] + ld_dsmem_f32_sm120(&s_part[col][local_row], 1u)) +
            (ld_dsmem_f32_sm120(&s_part[col][local_row], 2u) +
             ld_dsmem_f32_sm120(&s_part[col][local_row], 3u));
        Y[(size_t)col * N + row] = sum * tensor_scale;
    }
    cluster_sync_sm120();
#endif
    pdl_launch_dependents();
}
