#pragma once

__device__ __forceinline__ uint2 load_expert_pair_5090(const uint8_t* p) {
    uint2 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v2.u32 {%0, %1}, [%2];"
                 : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}

__device__ __forceinline__ int expert_for_tile(const int32_t* offsets) {
    const int tile = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const int group = lane * 8;
    const unsigned coarse = __ballot_sync(0xffffffffu, group + offsets[group] / 32 <= tile);
    const int e = (__popc(coarse) - 1) * 8 + (lane & 7);
    const unsigned fine = __ballot_sync(0xffffffffu, e + offsets[e] / 32 <= tile);
    return (__popc(coarse) - 1) * 8 + __popc(fine & 255u) - 1;
}

extern "C" __global__ __launch_bounds__(128, 6) void moe_nvfp4_gate_up_swiglu_w4a16_tiled_5090(
    const uint8_t* __restrict__ gate_u8,
    const uint8_t* __restrict__ gate_sc,
    const float* __restrict__ gate_ts,
    const uint8_t* __restrict__ up_u8,
    const uint8_t* __restrict__ up_sc,
    const float* __restrict__ up_ts,
    const int32_t* __restrict__ expert_counts,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ sorted_tok_slot,
    const __half* __restrict__ X_fp16,
    __half* __restrict__ mid_out_fp16
) {
    __shared__ __align__(16) __half s_x[2][32][V28_X_LD];
    __shared__ int32_t s_ts[32];
    __shared__ int32_t s_tok[32];

    pdl_wait_primary();

    const int e = expert_for_tile(expert_offsets);
    const int offset = expert_offsets[e];
    const int first = (int(blockIdx.y) - e - offset / 32) * 32;
    const int cnt = min(32, expert_counts[e] - first);
    if (cnt > 0) {
        const int row0 = offset + first;
        const int tid = threadIdx.x;
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int g = lane >> 2;
        const int tq = lane & 3;
        const int n_blk = blockIdx.x * 64;
        const float gts = gate_ts[e];
        const float uts = up_ts[e];
        const bool reuse_in_l2 = expert_counts[e] > 32;

        const int nr0 = n_blk + warp * 16 + g;
        const size_t w_base0 = ((size_t)e * 512 + nr0) * 1024 + tq * 8;
        const size_t sc_base0 = ((size_t)e * 512 + nr0) * 128;

        if (cnt <= 8) {
            const int tok = sorted_tok_slot[row0 + (g < cnt ? g : 0)] >> 3;
            const __half* x = X_fp16 + tok * 2048 + tq * 2;
            float gate[4] = {}, up[4] = {};
            #pragma unroll 1
            for (int kt = 0; kt < 32; ++kt) {
                uint2 wg[2], wu[2];
                uint32_t sg[2], su[2];
                #pragma unroll
                for (int n = 0; n < 2; ++n) {
                    const size_t wo = w_base0 + kt * 32 + n * 8192;
                    const size_t so = sc_base0 + kt * 4 + n * 1024;
                    wg[n] = load_expert_pair_5090(gate_u8 + wo);
                    wu[n] = load_expert_pair_5090(up_u8 + wo);
                    sg[n] = ld_u32_v31(gate_sc + so, false);
                    su[n] = ld_u32_v31(up_sc + so, false);
                }
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const __half* slice = x + kt * 64 + k * 16;
                    const uint32_t a = *reinterpret_cast<const uint32_t*>(slice);
                    const uint32_t b = *reinterpret_cast<const uint32_t*>(slice + 8);
                    const int src = g * 4 + k;
                    uint32_t gw[4], uw[4];
                    #pragma unroll
                    for (int n = 0; n < 2; ++n) {
                        const __half gs = v9p_fp8_to_half(static_cast<uint8_t>(sg[n] >> (k * 8)));
                        const __half us = v9p_fp8_to_half(static_cast<uint8_t>(su[n] >> (k * 8)));
                        auto scaled = [&](uint32_t v, __half s) {
                            const uint32_t word = __shfl_sync(0xffffffffu, v, src);
                            return fp4x2_scaled_h2_v28(static_cast<uint8_t>(word >> (tq * 8)), __half2(s, s));
                        };
                        gw[n] = scaled(wg[n].x, gs);
                        gw[n + 2] = scaled(wg[n].y, gs);
                        uw[n] = scaled(wu[n].x, us);
                        uw[n + 2] = scaled(wu[n].y, us);
                    }
                    v9p_mma_m16n8k16_f16(gw[0], gw[1], gw[2], gw[3], a, b, gate[0], gate[1], gate[2], gate[3]);
                    v9p_mma_m16n8k16_f16(uw[0], uw[1], uw[2], uw[3], a, b, up[0], up[1], up[2], up[3]);
                }
            }
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int row = tq * 2 + i;
                if (row < cnt) {
                    const int ts = sorted_tok_slot[row0 + row];
                    #pragma unroll
                    for (int n = 0; n < 2; ++n) {
                        const int idx = n * 2 + i;
                        mid_out_fp16[ts * 512 + nr0 + n * 8] =
                            __float2half_rn(silu_f(gate[idx] * gts) * (up[idx] * uts));
                    }
                }
            }
            pdl_launch_dependents();
            return;
        }

        const int x_r0 = tid >> 3;
        const int x_r1 = 16 + x_r0;
        const int x_c = (tid & 7) << 3;

        const bool has_m1 = (cnt > 16);

        if (tid < 32) {
            const bool valid = tid < cnt;
            const int id = valid ? sorted_tok_slot[row0 + tid] : 0;
            s_ts[tid] = valid ? id : -1;
            s_tok[tid] = id >> 3;
        }
        __syncthreads();

        const uint32_t xb0 = (x_r0 < cnt) ? 16u : 0u;
        const uint32_t xb1 = (x_r1 < cnt) ? 16u : 0u;
        const __half* xs0 = X_fp16 + (size_t)s_tok[x_r0] * 2048 + x_c;
        const __half* xs1 = X_fp16 + (size_t)s_tok[x_r1] * 2048 + x_c;

        auto issue_x = [&](int stage, int kt) {
            cp_async_cg_16b_l2_256b_zero_sm120a(&s_x[stage][x_r0][x_c], xs0 + kt * 64, xb0 != 0u);
            if (has_m1) {
                cp_async_cg_16b_l2_256b_zero_sm120a(&s_x[stage][x_r1][x_c], xs1 + kt * 64, xb1 != 0u);
            }
        };

        float acc_g[2][2][4];
        float acc_u[2][2][4];
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    acc_g[mt][nt][i] = 0.0f;
                    acc_u[mt][nt][i] = 0.0f;
                }
            }
        }

        constexpr int NUM_K_TILES = 2048 / 64;
        issue_x(0, 0);
        v9p_cp_async_commit();
        v9p_cp_async_wait<0>();
        __syncthreads();

        #pragma unroll 1
        for (int kt = 0; kt < NUM_K_TILES; ++kt) {
            const int cur = kt & 1;
            if (kt + 1 < NUM_K_TILES) {
                issue_x(cur ^ 1, kt + 1);
                v9p_cp_async_commit();
            }

            const size_t w_off = w_base0 + (size_t)kt * 32;
            const size_t sc_off = sc_base0 + (size_t)kt * 4;
            uint2 wg_cur[2], wu_cur[2];
            uint32_t sg_cur[2], su_cur[2];
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const size_t wo = w_off + (size_t)nt * (8 * 1024);
                const size_t so = sc_off + (size_t)nt * (8 * 128);
                wg_cur[nt] = load_expert_pair_5090(gate_u8 + wo);
                wu_cur[nt] = load_expert_pair_5090(up_u8 + wo);
                sg_cur[nt] = ld_u32_v31(gate_sc + so, reuse_in_l2);
                su_cur[nt] = ld_u32_v31(up_sc + so, reuse_in_l2);
            }

            #pragma unroll
            for (int kb = 0; kb < 4; ++kb) {
                const int k_off = (kb << 4) + 2 * tq;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_x[cur][g][k_off]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_x[cur][g + 8][k_off]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_x[cur][g][k_off + 8]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_x[cur][g + 8][k_off + 8]);
                uint32_t b0 = 0u, b1 = 0u, b2 = 0u, b3 = 0u;
                if (has_m1) {
                    b0 = *reinterpret_cast<const uint32_t*>(&s_x[cur][16 + g][k_off]);
                    b1 = *reinterpret_cast<const uint32_t*>(&s_x[cur][24 + g][k_off]);
                    b2 = *reinterpret_cast<const uint32_t*>(&s_x[cur][16 + g][k_off + 8]);
                    b3 = *reinterpret_cast<const uint32_t*>(&s_x[cur][24 + g][k_off + 8]);
                }
                const int src_lane = (g << 2) | kb;
                const int b_shift = tq << 3;
                const int s_shift = kb << 3;
                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const uint32_t glo = __shfl_sync(0xffffffffu, wg_cur[nt].x, src_lane);
                    const uint32_t ghi = __shfl_sync(0xffffffffu, wg_cur[nt].y, src_lane);
                    const uint32_t ulo = __shfl_sync(0xffffffffu, wu_cur[nt].x, src_lane);
                    const uint32_t uhi = __shfl_sync(0xffffffffu, wu_cur[nt].y, src_lane);
                    const __half sg = v9p_fp8_to_half(static_cast<uint8_t>((sg_cur[nt] >> s_shift) & 0xffu));
                    const __half su = v9p_fp8_to_half(static_cast<uint8_t>((su_cur[nt] >> s_shift) & 0xffu));
                    const __half2 sg2(sg, sg);
                    const __half2 su2(su, su);
                    const uint32_t g0 = fp4x2_scaled_h2_v28(static_cast<uint8_t>((glo >> b_shift) & 0xffu), sg2);
                    const uint32_t g1 = fp4x2_scaled_h2_v28(static_cast<uint8_t>((ghi >> b_shift) & 0xffu), sg2);
                    const uint32_t u0 = fp4x2_scaled_h2_v28(static_cast<uint8_t>((ulo >> b_shift) & 0xffu), su2);
                    const uint32_t u1 = fp4x2_scaled_h2_v28(static_cast<uint8_t>((uhi >> b_shift) & 0xffu), su2);
                    v9p_mma_m16n8k16_f16(a0, a1, a2, a3, g0, g1, acc_g[0][nt][0], acc_g[0][nt][1], acc_g[0][nt][2], acc_g[0][nt][3]);
                    v9p_mma_m16n8k16_f16(a0, a1, a2, a3, u0, u1, acc_u[0][nt][0], acc_u[0][nt][1], acc_u[0][nt][2], acc_u[0][nt][3]);
                    if (has_m1) {
                        v9p_mma_m16n8k16_f16(b0, b1, b2, b3, g0, g1, acc_g[1][nt][0], acc_g[1][nt][1], acc_g[1][nt][2], acc_g[1][nt][3]);
                        v9p_mma_m16n8k16_f16(b0, b1, b2, b3, u0, u1, acc_u[1][nt][0], acc_u[1][nt][1], acc_u[1][nt][2], acc_u[1][nt][3]);
                    }
                }
            }

            if (kt + 1 < NUM_K_TILES) {
                v9p_cp_async_wait<0>();
                __syncthreads();
            }
        }

        const int ts0_lo = s_ts[g];
        const int ts0_hi = s_ts[g + 8];
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int col0 = n_blk + warp * 16 + nt * 8 + 2 * tq;
            if (ts0_lo >= 0) {
                const float y0 = silu_f(acc_g[0][nt][0] * gts) * (acc_u[0][nt][0] * uts);
                const float y1 = silu_f(acc_g[0][nt][1] * gts) * (acc_u[0][nt][1] * uts);
                *reinterpret_cast<__half2*>(mid_out_fp16 + (size_t)ts0_lo * 512 + col0) =
                    __floats2half2_rn(y0, y1);
            }
            if (ts0_hi >= 0) {
                const float y2 = silu_f(acc_g[0][nt][2] * gts) * (acc_u[0][nt][2] * uts);
                const float y3 = silu_f(acc_g[0][nt][3] * gts) * (acc_u[0][nt][3] * uts);
                *reinterpret_cast<__half2*>(mid_out_fp16 + (size_t)ts0_hi * 512 + col0) =
                    __floats2half2_rn(y2, y3);
            }
        }
        if (has_m1) {
            const int ts1_lo = s_ts[16 + g];
            const int ts1_hi = s_ts[24 + g];
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int col0 = n_blk + warp * 16 + nt * 8 + 2 * tq;
                if (ts1_lo >= 0) {
                    const float y0 = silu_f(acc_g[1][nt][0] * gts) * (acc_u[1][nt][0] * uts);
                    const float y1 = silu_f(acc_g[1][nt][1] * gts) * (acc_u[1][nt][1] * uts);
                    *reinterpret_cast<__half2*>(mid_out_fp16 + (size_t)ts1_lo * 512 + col0) =
                        __floats2half2_rn(y0, y1);
                }
                if (ts1_hi >= 0) {
                    const float y2 = silu_f(acc_g[1][nt][2] * gts) * (acc_u[1][nt][2] * uts);
                    const float y3 = silu_f(acc_g[1][nt][3] * gts) * (acc_u[1][nt][3] * uts);
                    *reinterpret_cast<__half2*>(mid_out_fp16 + (size_t)ts1_hi * 512 + col0) =
                        __floats2half2_rn(y2, y3);
                }
            }
        }
    }

    pdl_launch_dependents();
}

extern "C" __global__ __launch_bounds__(128, 8) void moe_nvfp4_down_w4a16_tiled_5090(
    const uint8_t* __restrict__ down_u8,
    const uint8_t* __restrict__ down_sc,
    const float* __restrict__ down_ts,
    const int32_t* __restrict__ expert_counts,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ sorted_tok_slot,
    const float* __restrict__ topk_weights,
    const __half* __restrict__ mid_in_fp16,
    __nv_bfloat16* __restrict__ slot_out_bf
) {
    __shared__ __align__(16) __half s_mid[2][32][V28_X_LD];
    __shared__ int32_t s_ts[32];
    __shared__ float s_rw[32];

    pdl_wait_primary();

    const int e = expert_for_tile(expert_offsets);
    const int offset = expert_offsets[e];
    const int first = (int(blockIdx.y) - e - offset / 32) * 32;
    const int cnt = min(32, expert_counts[e] - first);
    if (cnt > 0) {
        const int row0 = offset + first;
        const int tid = threadIdx.x;
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int g = lane >> 2;
        const int tq = lane & 3;
        const int n_blk = blockIdx.x * 64;
        const float dts = down_ts[e];
        const bool reuse_in_l2 = expert_counts[e] > 32;

        const int nr0 = n_blk + warp * 16 + g;
        const size_t w_base0 = ((size_t)e * 2048 + nr0) * 256 + tq * 8;
        const size_t sc_base0 = ((size_t)e * 2048 + nr0) * 32;

        const int x_r0 = tid >> 3;
        const int x_r1 = 16 + x_r0;
        const int x_c = (tid & 7) << 3;

        const bool has_m1 = (cnt > 16);

        if (tid < 32) {
            const bool valid = tid < cnt;
            const int id = valid ? sorted_tok_slot[row0 + tid] : 0;
            s_ts[tid] = valid ? id : -1;
            s_rw[tid] = valid ? (topk_weights[id] * dts) : 0.0f;
        }
        __syncthreads();

        const uint32_t xb0 = (x_r0 < cnt) ? 16u : 0u;
        const uint32_t xb1 = (x_r1 < cnt) ? 16u : 0u;
        const __half* xs0 = mid_in_fp16 + (size_t)max(s_ts[x_r0], 0) * 512 + x_c;
        const __half* xs1 = mid_in_fp16 + (size_t)max(s_ts[x_r1], 0) * 512 + x_c;

        auto issue_mid = [&](int stage, int kt) {
            cp_async_cg_16b_l2_256b_zero_sm120a(&s_mid[stage][x_r0][x_c], xs0 + kt * 64, xb0 != 0u);
            if (has_m1) {
                cp_async_cg_16b_l2_256b_zero_sm120a(&s_mid[stage][x_r1][x_c], xs1 + kt * 64, xb1 != 0u);
            }
        };

        float acc[2][2][4];
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) acc[mt][nt][i] = 0.0f;
            }
        }

        constexpr int NUM_K_TILES = 512 / 64;
        issue_mid(0, 0);
        v9p_cp_async_commit();
        v9p_cp_async_wait<0>();
        __syncthreads();

        #pragma unroll 1
        for (int kt = 0; kt < NUM_K_TILES; ++kt) {
            const int cur = kt & 1;
            if (kt + 1 < NUM_K_TILES) {
                issue_mid(cur ^ 1, kt + 1);
                v9p_cp_async_commit();
            }

            const size_t w_off = w_base0 + (size_t)kt * 32;
            const size_t sc_off = sc_base0 + (size_t)kt * 4;
            uint2 w_cur[2];
            uint32_t sc_cur[2];
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                w_cur[nt] = ld_u2_v31(down_u8 + w_off + (size_t)nt * (8 * 256), reuse_in_l2);
                sc_cur[nt] = ld_u32_v31(down_sc + sc_off + (size_t)nt * (8 * 32), reuse_in_l2);
            }

            #pragma unroll
            for (int kb = 0; kb < 4; ++kb) {
                const int k_off = (kb << 4) + 2 * tq;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_mid[cur][g][k_off]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_mid[cur][g + 8][k_off]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_mid[cur][g][k_off + 8]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_mid[cur][g + 8][k_off + 8]);
                uint32_t b0 = 0u, b1 = 0u, b2 = 0u, b3 = 0u;
                if (has_m1) {
                    b0 = *reinterpret_cast<const uint32_t*>(&s_mid[cur][16 + g][k_off]);
                    b1 = *reinterpret_cast<const uint32_t*>(&s_mid[cur][24 + g][k_off]);
                    b2 = *reinterpret_cast<const uint32_t*>(&s_mid[cur][16 + g][k_off + 8]);
                    b3 = *reinterpret_cast<const uint32_t*>(&s_mid[cur][24 + g][k_off + 8]);
                }
                const int src_lane = (g << 2) | kb;
                const int b_shift = tq << 3;
                const int s_shift = kb << 3;
                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const uint32_t wlo = __shfl_sync(0xffffffffu, w_cur[nt].x, src_lane);
                    const uint32_t whi = __shfl_sync(0xffffffffu, w_cur[nt].y, src_lane);
                    const __half2 sc2 = __half2half2(v9p_fp8_to_half(
                        static_cast<uint8_t>((sc_cur[nt] >> s_shift) & 0xffu)));
                    const uint32_t d0 = fp4x2_scaled_h2_v28(static_cast<uint8_t>((wlo >> b_shift) & 0xffu), sc2);
                    const uint32_t d1 = fp4x2_scaled_h2_v28(static_cast<uint8_t>((whi >> b_shift) & 0xffu), sc2);
                    v9p_mma_m16n8k16_f16(a0, a1, a2, a3, d0, d1, acc[0][nt][0], acc[0][nt][1], acc[0][nt][2], acc[0][nt][3]);
                    if (has_m1) {
                        v9p_mma_m16n8k16_f16(b0, b1, b2, b3, d0, d1, acc[1][nt][0], acc[1][nt][1], acc[1][nt][2], acc[1][nt][3]);
                    }
                }
            }

            if (kt + 1 < NUM_K_TILES) {
                v9p_cp_async_wait<0>();
                __syncthreads();
            }
        }

        const int ts0_lo = s_ts[g];
        const int ts0_hi = s_ts[g + 8];
        const float rw0_lo = s_rw[g];
        const float rw0_hi = s_rw[g + 8];
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int col0 = n_blk + warp * 16 + nt * 8 + 2 * tq;
            if (ts0_lo >= 0) {
                *reinterpret_cast<__nv_bfloat162*>(slot_out_bf + (size_t)ts0_lo * 2048 + col0) =
                    __floats2bfloat162_rn(acc[0][nt][0] * rw0_lo, acc[0][nt][1] * rw0_lo);
            }
            if (ts0_hi >= 0) {
                *reinterpret_cast<__nv_bfloat162*>(slot_out_bf + (size_t)ts0_hi * 2048 + col0) =
                    __floats2bfloat162_rn(acc[0][nt][2] * rw0_hi, acc[0][nt][3] * rw0_hi);
            }
        }
        if (has_m1) {
            const int ts1_lo = s_ts[16 + g];
            const int ts1_hi = s_ts[24 + g];
            const float rw1_lo = s_rw[16 + g];
            const float rw1_hi = s_rw[24 + g];
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int col0 = n_blk + warp * 16 + nt * 8 + 2 * tq;
                if (ts1_lo >= 0) {
                    *reinterpret_cast<__nv_bfloat162*>(slot_out_bf + (size_t)ts1_lo * 2048 + col0) =
                        __floats2bfloat162_rn(acc[1][nt][0] * rw1_lo, acc[1][nt][1] * rw1_lo);
                }
                if (ts1_hi >= 0) {
                    *reinterpret_cast<__nv_bfloat162*>(slot_out_bf + (size_t)ts1_hi * 2048 + col0) =
                        __floats2bfloat162_rn(acc[1][nt][2] * rw1_hi, acc[1][nt][3] * rw1_hi);
                }
            }
        }
    }

    pdl_launch_dependents();
}
