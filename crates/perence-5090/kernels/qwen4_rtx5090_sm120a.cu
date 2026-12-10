// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Pcific Marketplaces Ltd
//
// RTX 5090 (`sm_120a`, 170 SMs, 96 MiB L2 / 60 MiB persisting, 1.73 TB/s GDDR7) kernel overlay.
// Layers cleanly on top of `crates/qwen4-kernels/kernels/qwen4_sm120.cu` so Spark GB10 (`sm_121a`)
// stays untouched while `perence-5090` gets wide-L2 1-strip and 2-strip persistent TMA MoE
// down-reduce kernels with register-pipelined `ld_cs_u4_sm120` (L2 evict_first) and PDL.

// Enable 256B L2 prefetching on wide-L2 discrete Blackwell GPUs (96 MiB RTX 5090, 128 MiB PRO 6000)
// while keeping GB10 (`sm_121a`, 24 MiB L2) on its proven `ld_cs_u4_sm120` evict-first path.
#define QWEN4_WIDE_L2_SM120A 1
#define QWEN4_LD_L2_256B_DEFINED 1
__device__ __forceinline__ uint4 ld_l2_256b_u4_sm120(const uint4* ptr) {
    uint4 v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr)
    );
#else
    v = __ldg(ptr);
#endif
    return v;
}

#include "../../qwen4-kernels/kernels/qwen4_sm120.cu"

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
    static_assert(NUM_STRIPS == 1 || NUM_STRIPS == 2, "RTX 5090 wide-L2 uses 1 or 2 strips");
    constexpr int N_BLOCKS_PER_STRIP = 32 / NUM_STRIPS;
    constexpr int N_GROUP = 4;
    constexpr int N_GROUPS_PER_STRIP = N_BLOCKS_PER_STRIP / N_GROUP;
    constexpr int G_SHIFT = (NUM_STRIPS == 1) ? 3 : 2;
    constexpr int G_MASK = N_GROUPS_PER_STRIP - 1;

    // Stage ALL K=512 mid_packed (16 KiB) + mid_scales (2 KiB) once in SMEM and reuse across
    // 4 consecutive N-blocks (256 output cols), slashing mid_packed reads & bsearches by 4x!
    // Half-row s_out[32][64] (8 KiB) keeps total static SMEM at 31.15 KiB -> 3 CTAs/SM (768 thr/SM).
    __shared__ __align__(128) uint8_t s_a_full[64][256];
    __shared__ __align__(16) uint8_t s_asc_full[64][32];
    __shared__ __align__(128) uint8_t s_w[64][64];
    __shared__ __align__(16) uint8_t s_wsc[64][8];
    __shared__ __align__(16) int32_t s_tok[64];
    __shared__ __align__(16) int32_t s_ts[64];
    __shared__ __align__(16) float s_scale[64];
    __shared__ __align__(16) float s_out[32][64];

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
            const int tile_id = work >> G_SHIFT;
            const int grp = work & G_MASK;
            const int nb_grp0 = nb_base + (grp << 2);
            const int e = v34_bsearch_expert(tile_offsets, tile_id);
            const int e_cnt = expert_counts[e];
            const int e_off = expert_offsets[e];
            const int local_tile = tile_id - tile_offsets[e];
            const int row0 = local_tile * 64;
            const int tile_m = min(64, e_cnt - row0);
            if (tile_m <= 0) continue;

            const float d_ts = down_ts[e];
            if (tid < 64) {
                const bool valid = (tid < tile_m);
                const int ts = valid ? sorted_tok_slot[e_off + row0 + tid] : -1;
                s_ts[tid] = ts;
                s_tok[tid] = valid ? (ts >> 3) : -1;
                s_scale[tid] = valid ? (mid_gs[ts] * d_ts * topk_weights[ts]) : 0.0f;
            }
            __syncthreads();

            // Load ALL 4 K-tiles of mid_packed + mid_scales ONCE for this M=64 tile.
            const int ts_ar = s_ts[ar];
            const bool live_ar = (ts_ar >= 0);
            const size_t a_base = live_ar ? ((size_t)ts_ar * 256 + ac) : 0u;
            #pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                const uint4 av = live_ar
                    ? *reinterpret_cast<const uint4*>(mid_packed + a_base + (size_t)kt * 64)
                    : make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&s_a_full[ar][(kt << 6) + sw_ac]) = av;
            }
            if (ac < 32) {
                const uint4 asv = live_ar
                    ? *reinterpret_cast<const uint4*>(mid_scales + (size_t)ts_ar * 32 + ac)
                    : make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&s_asc_full[ar][ac]) = asv;
            }

            const bool cache_w = (e_cnt > 64);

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

                const size_t w_row_off = ((size_t)e * 2048 + n_base + ar) * 256 + ac;
                const size_t sc_row_off = ((size_t)e * 2048 + n_base + ar) * 32;
                const uint4* w_ptr0 = reinterpret_cast<const uint4*>(down_u8 + w_row_off);
                const uint2* wsc_ptr0 = reinterpret_cast<const uint2*>(down_sc + sc_row_off);
                uint4 p_w = ld_l2_256b_u4_sm120(w_ptr0);
                uint2 p_wsc = (ac == 0)
                    ? (cache_w ? *wsc_ptr0 : ld_cs_u2_sm120(wsc_ptr0))
                    : make_uint2(0u, 0u);

                #pragma unroll 1
                for (int kt = 0; kt < 4; ++kt) {
                    *reinterpret_cast<uint4*>(&s_w[ar][sw_ac]) = p_w;
                    if (ac == 0) {
                        *reinterpret_cast<uint2*>(&s_wsc[ar][0]) = p_wsc;
                    }
                    __syncthreads();

                    if (kt + 1 < 4) {
                        const size_t nk = (size_t)(kt + 1) * 64;
                        const size_t nks = (size_t)(kt + 1) * 8;
                        p_w = ld_l2_256b_u4_sm120(reinterpret_cast<const uint4*>(down_u8 + w_row_off + nk));
                        if (ac == 0) {
                            const uint2* wsc_ptr_n = reinterpret_cast<const uint2*>(down_sc + sc_row_off + nks);
                            p_wsc = cache_w ? *wsc_ptr_n : ld_cs_u2_sm120(wsc_ptr_n);
                        }
                    }

                    const int kt_off = kt << 6;
                    const int kts_off = kt << 3;
                    #pragma unroll
                    for (int ks = 0; ks < 2; ++ks) {
                        const int bo = (ks << 5) + (t << 2);
                        const int so = ks << 2;
                        uint32_t af[2][4];
                        uint32_t sfa[2];
                        #pragma unroll
                        for (int mt = 0; mt < 2; ++mt) {
                            const int r = (mg << 5) + (mt << 4) + g;
                            af[mt][0] = lds_b32_v26(&s_a_full[r][kt_off + v26_swz64(r, bo)]);
                            af[mt][1] = lds_b32_v26(&s_a_full[r + 8][kt_off + v26_swz64(r + 8, bo)]);
                            af[mt][2] = lds_b32_v26(&s_a_full[r][kt_off + v26_swz64(r, bo + 16)]);
                            af[mt][3] = lds_b32_v26(&s_a_full[r + 8][kt_off + v26_swz64(r + 8, bo + 16)]);
                            sfa[mt] = *reinterpret_cast<const uint32_t*>(&s_asc_full[r + ((t & 1) << 3)][kts_off + so]);
                        }
                        #pragma unroll
                        for (int nt = 0; nt < 2; ++nt) {
                            const int n = (nw << 4) + (nt << 3) + g;
                            const uint32_t b0 = lds_b32_v26(&s_w[n][v26_swz64(n, bo)]);
                            const uint32_t b1 = lds_b32_v26(&s_w[n][v26_swz64(n, bo + 16)]);
                            const uint32_t sfb = *reinterpret_cast<const uint32_t*>(&s_wsc[n][so]);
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

                // Half-row coalesced SMEM epilogue: stage 32 rows at a time into s_out[32][64]
                // and emit 256-byte (2 full L2 lines) coalesced red.relaxed.gpu.global.add.v2.f32!
                const int col_v2 = n_base + (lane << 1);
                #pragma unroll
                for (int half_mg = 0; half_mg < 2; ++half_mg) {
                    if (mg == half_mg) {
                        #pragma unroll
                        for (int mt = 0; mt < 2; ++mt) {
                            const int lr0 = (mt << 4) + g;
                            const int lr1 = lr0 + 8;
                            const int r0 = (half_mg << 5) + lr0;
                            const int r1 = (half_mg << 5) + lr1;
                            const float sc0 = (r0 < tile_m) ? s_scale[r0] : 0.0f;
                            const float sc1 = (r1 < tile_m) ? s_scale[r1] : 0.0f;
                            #pragma unroll
                            for (int nt = 0; nt < 2; ++nt) {
                                const int lc = (nw << 4) + (nt << 3) + (t << 1);
                                *reinterpret_cast<float2*>(&s_out[lr0][lc]) =
                                    make_float2(acc[mt][nt][0] * sc0, acc[mt][nt][1] * sc0);
                                *reinterpret_cast<float2*>(&s_out[lr1][lc]) =
                                    make_float2(acc[mt][nt][2] * sc1, acc[mt][nt][3] * sc1);
                            }
                        }
                    }
                    __syncthreads();

                    const int r_base = half_mg << 5;
                    const int lim = min(32, max(0, tile_m - r_base));
                    #pragma unroll 1
                    for (int lr = warp; lr < lim; lr += 8) {
                        const int tok = s_tok[r_base + lr];
                        if (tok >= 0) {
                            const float2 v = *reinterpret_cast<const float2*>(&s_out[lr][lane << 1]);
                            red_global_add_v2_f32_sm120a(block_out + (size_t)tok * 2048ULL + col_v2, v.x, v.y);
                        }
                    }
                    __syncthreads();
                }
            }
        }
    }

    pdl_launch_dependents();
}

}  // namespace rtx5090

// 1-strip 96 MiB L2 down-reduce for RTX 5090 (`B <= 4096`: full 32 MiB block_out in 96 MiB L2,
// exposing 8x more parallel N-blocks per wave across 170 SMs).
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

// 2-strip 96 MiB L2 down-reduce for RTX 5090 (`B > 4096`: 32 MiB per strip at B=8192).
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

// ============================================================================
// Batch 2 (RTX 5090): 4-CTA Blackwell Cluster GDN Verify + RMSNorm + SiLU Gate
// ============================================================================
// - Grid: (32, 4, 1) = 128 CTAs (32 clusters of 4 CTAs), Block: (256, 1, 1), Cluster: (1, 4, 1).
// - Each CTA owns 32 contiguous BF16 columns = 64 B (two full 32B GDDR7 sectors, 100% coalesced).
// - Zero `__threadfence()`, zero `atomicAdd(head_done)`, zero `raw_out` VRAM round-trip:
//   the 4 CTAs in each head's cluster exchange partial `sum(y^2)` via Blackwell DSMEM
//   (`cluster_sync_sm120` + `ld_dsmem_f32_sm120`) and write `out_fp16` directly from SMEM.
extern "C" __global__ __cluster_dims__(1, 4, 1) __launch_bounds__(256, 4)
void fused_gdn_verify_pingpong_cluster4_rtx5090_sm120a(
    const float* __restrict__ qkv,             // [B, 8192] (2048 Q | 2048 K | 4096 V)
    const float* __restrict__ a_proj,          // [B, 32]
    const float* __restrict__ b_proj,          // [B, 32]
    const __nv_bfloat16* __restrict__ A_log,   // [32] bf16
    const __nv_bfloat16* __restrict__ dt_bias, // [32] bf16
    const __nv_bfloat16* __restrict__ ssm_in,  // [32, 128, 128] bf16 (S_live, read-only)
    __nv_bfloat16* __restrict__ ssm_out,       // [32, 128, 128] bf16 (S_alt)
    __nv_bfloat16* __restrict__ replay_kv_log, // [B-1, 48, 128] bf16 (nullable)
    float* __restrict__ replay_gb_log,         // [B-1, 64] f32 (nullable)
    const float* __restrict__ z,               // [B, 32, 128] f32
    const __nv_bfloat16* __restrict__ norm_w,  // [128] bf16 (non-shifted)
    float* __restrict__ out,                   // [B, 32, 128] f32 (nullable)
    __half* __restrict__ out_fp16,             // [B, 32, 128] fp16 (nullable)
    int B,
    int tree_alt7
) {
    const int vh = blockIdx.x;       // 0..31
    const int col_tile = blockIdx.y; // 0..3 (cluster rank 0..3)
    if (vh >= 32 || col_tile >= 4 || B <= 0 || B > 8) return;

    const int dv_base = col_tile << 5; // 32 contiguous columns (64 B full sectors)
    const int kh = vh >> 1;
    const int tid = threadIdx.x;       // 0..255
    const int warp_id = tid >> 5;      // 0..7 (k_grp = 0..7)
    const int lane = tid & 31;         // 0..31 (local column 0..31)

    __shared__ __align__(16) __nv_bfloat16 s_state[128][32]; // 8 KiB BF16 state tile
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

    // 64B full-sector coalesced load of [128, 32] BF16 state: 4 threads/row x 16B = 64B/row!
    {
        const int r0 = tid >> 2;       // 0..63
        const int c4 = (tid & 3) << 3; // 0, 8, 16, 24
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

        const float x_a = a_proj[(size_t)t * 32 + vh] + dt_b;
        const float sp = (x_a > 20.0f) ? x_a : log1pf(__expf(x_a));
        const float decay = __expf(a_exp * sp);
        const float beta = sigmoid_f(b_proj[(size_t)t * 32 + vh]);

        const bool log_step = (tree_alt7 != 0 && B == 8) ? (t < 6 || t == 7) : (t + 1 < B);
        if (log_step) {
            if (replay_kv_log != nullptr) {
                const size_t kv_t_base = (size_t)t * (48 * 128);
                if (((vh & 1) == 0) && col_tile == 0 && tid < 128) {
                    replay_kv_log[kv_t_base + (size_t)kh * 128 + tid] =
                        __float2bfloat16(s_k[tid] * inv_k);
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
            pred_v = fmaf(s_reg[r], s_k[ki] * inv_k, pred_v);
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
            s_reg[r] = fmaf(s_k[ki] * inv_k, delta, s_reg[r]);
            y = fmaf(s_reg[r], s_q[ki] * inv_q, y);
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

    // Store final post-(B-1) state with 64B full-sector coalesced stores (non-tree mode).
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

    // 4-CTA Blackwell cluster DSMEM RMSNorm + SiLU gate directly from SMEM (zero threadfence!).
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


// ============================================================================
// Batch 2 (RTX 5090): 128-CTA Single-Launch Fused `hc_down + hc_up_mix` (B=1..=8)
// ============================================================================
// - Grid: (128, 1, 1), Block: (128, 1, 1). STRICTLY for full-GPU 170-SM RTX 5090 (128 < 170 SMs,
//   100% resident simultaneously so the 16-tile arrival barrier cannot deadlock).
// - Eliminates 79 kernel launches per decode step vs the 2-kernel V21 path and extends fusion
//   across all B = 1..=8 (including B = 2..=4).
extern "C" __global__ __launch_bounds__(128, 4)
void fused_hc_down_up_mix_128_rtx5090_sm120a(
    const uint8_t* __restrict__ W_down_u8,    // [256, 4096] packed NVFP4 (K = 8192)
    const uint8_t* __restrict__ W_down_scale, // [256, 512] FP8 E4M3
    float down_tensor_scale,
    const __half* X_fp16,                     // [B, 8192]
    const uint8_t* __restrict__ W_up_u8,      // [8192, 128] packed NVFP4 (K = 256)
    const uint8_t* __restrict__ W_up_scale,   // [8192, 16] FP8 E4M3
    float up_tensor_scale,
    const float* __restrict__ normed,         // [B, 8192] f32
    float* __restrict__ out,                  // [B, 2048] f32 (nullable)
    __half* __restrict__ out_fp16,            // [B, 2048] fp16 (nullable)
    float* __restrict__ partials_f32,         // [8, 8, 256] f32 split-K scratch
    __half* __restrict__ x_low_fp16,          // [B, 256] fp16 post-SiLU handoff
    uint32_t* __restrict__ done_u32,          // [18] u32 arrival counters (self-resetting)
    int B,                                    // 1 <= B <= 8
    int _reserved_n                           // 256
) {
    __shared__ __align__(16) __half s_low[8][272];
    __shared__ __align__(16) float s_red[4][4][32][4];
    __shared__ uint32_t s_arrived;
    if (_reserved_n != 256 || gridDim.x != 128u || B < 1 || B > 8) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row_tile = static_cast<int>(blockIdx.x) >> 3; // 0..15
    const int k_slice = static_cast<int>(blockIdx.x) & 7;   // 0..7
    const int row_base = row_tile * 16;

    Nvfp4TcStreamV17Sm120 st_down = nvfp4_tc_begin_v17_sm120(
        W_down_u8 + (size_t)k_slice * 512,
        W_down_scale + (size_t)k_slice * 64,
        256, 8192, row_base, warp_id, lane
    );
    pdl_wait_primary();

    float acc_down[4];
    nvfp4_tc_accum_v17_sm120(
        st_down, X_fp16 + (size_t)k_slice * 1024, 8192, 1024, B, warp_id, lane, acc_down
    );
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

    // Prefetch W_up tiles while waiting on the remaining 15 row tiles (~150 ns on 170+ SMs).
    const int col_base = static_cast<int>(blockIdx.x) * 16;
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

    for (int i = tid; i < B * 256; i += 128) {
        s_low[i >> 8][i & 255] = __ldcg(&x_low_fp16[i]);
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
    const int out_col = col_base + (l >> 2) + ((j >> 1) << 3);
    if (tok < B) {
        float contrib = 0.0f;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const float gate = sigmoid_f(tc_tile_sum_v17_sm120(s_red[s], l, j) * up_tensor_scale);
            contrib = fmaf(gate, normed[(size_t)tok * 8192 + s * 2048 + out_col], contrib);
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

// ============================================================================
// Batch 3 (RTX 5090): 4-CTA Cluster Router + Shared Gate/Up (196 CTAs, DSMEM)
// ============================================================================
// - Drop-in ABI of `fused_router_and_shared_gate_up_tc_b8_v18_sm120` (16 args).
// - Grid: ((16 + (N_sh + 15) / 16 + 1) * 4, 1, 1) = 196 CTAs for N_sh = 512 (49 clusters of 4 CTAs,
//   all 196 CTAs resident simultaneously on 170-SM RTX 5090 at LB(128, 4) = 680 slots).
// - Router clusters [0..16): 4-way split-K across the 4 CTAs (K/4 = 512 per CTA -> 4x parallelism),
//   reduced in Blackwell DSMEM (`ld_dsmem_f32_sm120`) with zero global scratch / zero atomics.
// - Shared gate/up clusters [16..48): ranks 0,1 compute W_sh_gate (K/2 each) while ranks 2,3
//   compute W_sh_up (K/2 each) SIMULTANEOUSLY (4x less work/CTA vs V18's serial gate+up!).
// - Shared scalar gate cluster 48: 4-way split-K across 4 CTAs reduced in DSMEM.
extern "C" __global__ __cluster_dims__(4, 1, 1) __launch_bounds__(128, 4)
void fused_router_and_shared_gate_up_cluster4_rtx5090_sm120a(
    const __nv_bfloat16* __restrict__ W_router_bf16, // [256, K] bf16
    const uint8_t* __restrict__ W_sh_gate_u8,        // [N_sh, K/2] packed NVFP4
    const uint8_t* __restrict__ W_sh_gate_sc,        // [N_sh, K/16] FP8 E4M3
    float sh_gate_ts,
    const uint8_t* __restrict__ W_sh_up_u8,          // [N_sh, K/2] packed NVFP4
    const uint8_t* __restrict__ W_sh_up_sc,          // [N_sh, K/16] FP8 E4M3
    float sh_up_ts,
    const __nv_bfloat16* __restrict__ sh_gate_w,     // [K] bf16
    const float* __restrict__ x_f32,                 // [B, K] f32
    const __half* __restrict__ x_fp16,               // [B, K] f16
    float* __restrict__ router_logits,               // [B, 256] f32
    float* __restrict__ sh_mid,                      // [B, N_sh] f32
    float* __restrict__ sh_gate_scalar,              // [B] f32
    int N_sh,
    int K,
    int B
) {
    const int cluster_id = static_cast<int>(blockIdx.x) >> 2;
    const int rank = static_cast<int>(blockIdx.x) & 3;
    const int sh_clusters = (N_sh + 15) >> 4;
    if (cluster_id > 16 + sh_clusters || B < 1 || B > 8 || (K & 255) != 0) return;

    __shared__ __align__(16) float s_red[4][32][4];
    __shared__ __align__(16) float s_part[8][16];
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    // 1. Shared scalar gate cluster (4-way split-K over K).
    if (cluster_id == 16 + sh_clusters) {
        __shared__ float s_g[8][4];
        const int slice_v16 = K >> 6; // (K / 4) / 16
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
        pdl_launch_dependents();
        return;
    }

    const int l = tid >> 2;
    const int j = tid & 3;
    const int col = ((l & 3) << 1) | (j & 1);
    const int local_row = (l >> 2) + ((j >> 1) << 3);

    // 2. Shared gate/up clusters: ranks 0,1 split-K gate; ranks 2,3 split-K up in parallel!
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
        nvfp4_tc_accum_v17_sm120(st, x_fp16 + (size_t)k_half * k_len, K, k_len, B, warp_id, lane, acc);
        tc_tile_stash_v17_sm120(s_red, acc, tid);
        __syncthreads();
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
        pdl_launch_dependents();
        return;
    }

    // 3. Router clusters [0..16): 4-way split-K over K = 2048 -> 512 per CTA (4x parallelism).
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
        wl0 = ld_cs_u4_sm120(reinterpret_cast<const uint4*>(w_lo + (warp_id << 6)));
        wl1 = ld_cs_u4_sm120(reinterpret_cast<const uint4*>(w_lo + (warp_id << 6)) + 1);
        wh0 = ld_cs_u4_sm120(reinterpret_cast<const uint4*>(w_hi + (warp_id << 6)));
        wh1 = ld_cs_u4_sm120(reinterpret_cast<const uint4*>(w_hi + (warp_id << 6)) + 1);
    }
    pdl_wait_primary();

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll 1
    for (int c = warp_id; c < n_chunks; c += 4) {
        const uint32_t lq[8] = {wl0.x, wl0.y, wl0.z, wl0.w, wl1.x, wl1.y, wl1.z, wl1.w};
        const uint32_t hq[8] = {wh0.x, wh0.y, wh0.z, wh0.w, wh1.x, wh1.y, wh1.z, wh1.w};
        if (c + 4 < n_chunks) {
            wl0 = ld_cs_u4_sm120(reinterpret_cast<const uint4*>(w_lo + ((c + 4) << 6)));
            wl1 = ld_cs_u4_sm120(reinterpret_cast<const uint4*>(w_lo + ((c + 4) << 6)) + 1);
            wh0 = ld_cs_u4_sm120(reinterpret_cast<const uint4*>(w_hi + ((c + 4) << 6)));
            wh1 = ld_cs_u4_sm120(reinterpret_cast<const uint4*>(w_hi + ((c + 4) << 6)) + 1);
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
    pdl_launch_dependents();
}


// ============================================================================
// Batch 5 (RTX 5090): 4-CTA Blackwell Cluster Multi-Slot Deferred-Replay GDN Verify
// ============================================================================
// Exact 20-arg drop-in replacement for `gdn_verify_deferred_replay_v34_sm120`:
// - Grid: (32, 4, C) = 128*C CTAs (32*C clusters of 4 CTAs), Block: (256, 1, 1), Cluster: (1, 4, 1).
// - Each CTA owns 32 contiguous BF16 columns = 64 B (two full 32B GDDR7 sectors, 100% coalesced).
// - Eliminates the serial `sub=0..1` double-loop (2x fewer Q/K/decay/beta recomputations & barriers),
//   keeps `s_reg[16]` hot from Phase A directly into Phase B, and replaces global `__threadfence()`
//   + `atomicAdd(head_done)` + `out` VRAM round-trip with Blackwell DSMEM `ld_dsmem_f32_sm120`.
extern "C" __global__ __cluster_dims__(1, 4, 1) __launch_bounds__(256, 4)
void gdn_verify_deferred_replay_cluster4_rtx5090_sm120a(
    const float* __restrict__ qkv_post_conv,                        // [C * K, 8192]
    const float* __restrict__ a_proj,                               // [C * K, 32]
    const float* __restrict__ b_proj,                               // [C * K, 32]
    const __nv_bfloat16* __restrict__ a_log,                        // [32] bf16
    const __nv_bfloat16* __restrict__ dt_bias,                      // [32] bf16
    __nv_bfloat16* const* __restrict__ ssm_in_ptrs,                 // [C] (live bank; Phase A writes S_commit)
    __nv_bfloat16* const* __restrict__ ssm_out_ptrs,                // [C] (alt bank; Phase B writes post-K)
    const __nv_bfloat16* const* __restrict__ prev_replay_kv_ptrs,   // [C] nullable
    const float* const* __restrict__ prev_replay_gb_ptrs,           // [C] nullable
    const int32_t* __restrict__ prev_adv,                           // [C] nullable
    __nv_bfloat16* const* __restrict__ replay_kv_out_ptrs,          // [C]
    float* const* __restrict__ replay_gb_out_ptrs,                  // [C]
    const float* __restrict__ z_buf,                                // [C * K, 4096]
    const __nv_bfloat16* __restrict__ norm_w,                       // [128]
    float* __restrict__ out,                                        // [C * K, 4096] (nullable)
    __half* __restrict__ out_fp16,                                  // [C * K, 4096] (nullable)
    uint32_t* __restrict__ head_done,                               // unused (kept for 20-arg ABI parity)
    int C,
    int K,
    int max_log_steps
) {
    (void)head_done;
    const int vh = blockIdx.x;       // 0..31
    const int col_tile = blockIdx.y; // 0..3 (cluster rank 0..3)
    const int c = blockIdx.z;        // 0..C-1
    if (vh >= 32 || col_tile >= 4 || c >= C || K < 1 || K > V25_MAX_K) return;

    const int kh = vh >> 1;
    const int dv_base = col_tile << 5; // 32 contiguous BF16 columns = 64B full sectors
    const int tid = threadIdx.x;       // 0..255
    const int warp_id = tid >> 5;      // 0..7 (k_grp = 0..7)
    const int lane = tid & 31;         // 0..31 (local col 0..31)

    __shared__ __align__(16) __nv_bfloat16 s_state[128][32]; // 8,192 B
    __shared__ float s_q[128];                               //   512 B
    __shared__ float s_k[128];                               //   512 B
    __shared__ float s_q_wsq[4];                             //    16 B
    __shared__ float s_k_wsq[4];                             //    16 B
    __shared__ float s_red_v[8][32];                         // 1,024 B
    __shared__ float s_red_y[8][32];                         // 1,024 B
    __shared__ float s_y_out[V25_MAX_K][32];                 // 2,048 B
    __shared__ float s_part_sq[V25_MAX_K];                   //    64 B

    pdl_wait_primary();

    __nv_bfloat16* in_head = ssm_in_ptrs[c] + (size_t)vh * 128 * 128;
    __nv_bfloat16* out_head = (ssm_out_ptrs != nullptr)
        ? (ssm_out_ptrs[c] + (size_t)vh * 128 * 128)
        : nullptr;

    // 64B full-sector coalesced load of [128, 32] BF16 state (4 threads/row x 16B = 64B/row).
    // At C >= 32 (64 MiB SSM/layer across 30 layers), stream with `ld_cs_u4_sm120` so SSM reads do
    // not evict MoE weights and activations from the 128 MiB L2 cache.
    {
        const int r0 = tid >> 2;       // 0..63
        const int c4 = (tid & 3) << 3; // 0, 8, 16, 24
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

    // Phase A: Single-pass 32-col deferred replay in registers + coalesced 64B store of S_commit.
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

    // Phase B: Single-pass 32-col K-token verify directly from hot s_reg[16].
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

    // 64B full-sector coalesced store of final post-K state into out_head (skipped in always-deferred
    // single-bank mode where ssm_out_ptrs == nullptr, saving 1.92 GiB/round at C=64!).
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

    // 4-CTA Blackwell cluster DSMEM RMSNorm + sigmoid(z) gate directly from SMEM (zero threadfence!).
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

// ============================================================================
// Batch 6 (RTX 5090): 4-CTA Blackwell Cluster Wide HC Inject + RMSNorm (B=1..=16)
// ============================================================================
// Exact 9-arg drop-in replacement for `fused_hc_inject_rmsnorm_fp16_bf16_sm120` (the #1 hottest
// kernel in Perence at ~622K launches, previously SM-starved at 4..32 CTAs on 170-SM RTX 5090):
// - Grid: (16, B, 1) = 16*B CTAs (64 CTAs at B=4, 128 CTAs at B=8, 256 CTAs at B=16 = 4x wider!),
//   Block: (128, 1, 1), Cluster: (4, 1, 1).
// - Phase 1 splits the 8192-elem BF16 inject dot across 4 CTAs (2048 elems/CTA = 2 passes of 8)
//   and reduces in Blackwell DSMEM (`ld_dsmem_f32_sm120`) with zero global atomics.
// - Phase 2 splits the 2048-elem stream update + Gemma RMSNorm across the same 4 CTAs (512 elems
//   = 1 float4/thread!), reduces sum(v^2) in DSMEM, and emits both F32 and FP16 outputs before
//   `cluster_sync_sm120(); pdl_launch_dependents();`.
extern "C" __global__ __cluster_dims__(4, 1, 1) __launch_bounds__(128, 4)
void fused_hc_inject_rmsnorm_cluster4_rtx5090_sm120a(
    const __nv_bfloat16* __restrict__ inject_w_bf16,    // [4, 8192] bf16
    const float* __restrict__ prev_hc_normed,           // [B, 8192] f32 (disjoint from next_hc_normed)
    const float* __restrict__ block_out,                // [B, 2048] f32
    float* __restrict__ hc_streams,                     // [B, 4, 2048] f32 (updated IN-PLACE)
    const __nv_bfloat16* __restrict__ next_norm_w_bf16, // [4, 2048] bf16 (Gemma 1 + w)
    float* __restrict__ next_hc_normed,                 // [B, 8192] f32 (nullable, disjoint from prev)
    __half* __restrict__ next_hc_normed_fp16,           // [B, 8192] fp16 (nullable)
    float eps,
    int B
) {
    const int s = static_cast<int>(blockIdx.x) >> 2;    // 0..3
    const int rank = static_cast<int>(blockIdx.x) & 3;  // 0..3 (cluster rank)
    const int b = static_cast<int>(blockIdx.y);         // 0..B-1
    if (s >= 4 || b >= B || B <= 0) return;

    const int tid = threadIdx.x;  // 0..127
    const int warp_id = tid >> 5; // 0..3
    const int lane = tid & 31;    // 0..31

    __shared__ float s_red[4];
    __shared__ float s_part_dot;
    __shared__ float s_part_sq;

    // Hoist first 128-bit inject weight load above `pdl_wait_primary()`.
    const uint4* w_row = reinterpret_cast<const uint4*>(inject_w_bf16 + (size_t)s * 8192);
    const int vec_base = rank * 256; // 256 uint4s = 2048 BF16 elems per rank
    const uint4 w0_raw = w_row[vec_base + tid];

    pdl_wait_primary();

    // Phase 1: 4-way split dot(inject_w_bf16[s, rank*2048..+2048], prev_hc_normed[b, ...]).
    const float* prev_tok = prev_hc_normed + (size_t)b * 8192;
    float dot = 0.0f;
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int vec_idx = vec_base + pass * 128 + tid;
        const uint4 raw = (pass == 0) ? w0_raw : w_row[vec_idx];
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
    const float alpha = 2.0f * sigmoid_f(tot * 0.25f);

    // Phase 2: 4-way split stream update + register-resident Gemma RMSNorm (512 cols/rank = 4 cols/thread).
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
    cluster_sync_sm120();
    pdl_launch_dependents();
}

// ============================================================================
// 8. 4-CTA Cluster DSMEM Split-K NVFP4 x FP16 Tensor-Core GEMV (B = 1..8)
// ============================================================================
// Replaces the 128-CTA `gemv_nvfp4_tc_b8_v17_sm120` for `N <= 2048, K >= 1024`
// (`gdn_out` and `o_proj`, `[2048, 4096]`, 40 calls/step) on 188-SM RTX PRO 6000.
// Launches `4 * (N / 16) = 512` CTAs across all 188 SMs in 4-CTA DSMEM clusters
// (`128` clusters at `LB(128, 4)` = 752 slots): each rank accumulates `K / 4`
// (`1024` elems = 16 K-tiles) via `nvfp4_tc_accum_v17_sm120`, then rank 0 reduces
// all 4 peers directly in hardware DSMEM (`ld_dsmem_f32_sm120`) with zero atomics
// and zero global scratch!
// Grid: ((N / 16) * 4, 1, 1), Block: (128, 1, 1). Requires N % 16 == 0, K % 256 == 0.
extern "C" __global__ __cluster_dims__(4, 1, 1) __launch_bounds__(128, 4)
void gemv_nvfp4_tc_b8_splitk_cluster4_rtx5090_sm120a(
    const uint8_t* __restrict__ W_u8,    // [N, K/2] packed NVFP4
    const uint8_t* __restrict__ W_scale, // [N, K/16] FP8 E4M3
    float tensor_scale,
    const __half* __restrict__ X_fp16,   // [B, K]
    float* __restrict__ Y,               // [B, N]
    int N,
    int K,
    int B
) {
    const int cluster_id = static_cast<int>(blockIdx.x) >> 2;
    const int rank = static_cast<int>(blockIdx.x) & 3;
    const int row_base = cluster_id * 16;
    if (row_base >= N || B < 1 || B > 8 || (K & 255) != 0) return;

    __shared__ __align__(16) float s_red[4][32][4];
    __shared__ __align__(16) float s_part[8][16];
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const int k_slice = K >> 2;
    const uint8_t* w_u8 = W_u8 + (size_t)rank * (size_t)(k_slice >> 1);
    const uint8_t* w_sc = W_scale + (size_t)rank * (size_t)(k_slice >> 4);
    Nvfp4TcStreamV17Sm120 st = nvfp4_tc_begin_v17_sm120(w_u8, w_sc, N, K, row_base, warp_id, lane);
    pdl_wait_primary();
    float acc[4];
    nvfp4_tc_accum_v17_sm120(
        st, X_fp16 + (size_t)rank * (size_t)k_slice, K, k_slice, B, warp_id, lane, acc
    );
    tc_tile_stash_v17_sm120(s_red, acc, tid);
    __syncthreads();
    const int l = tid >> 2;
    const int j = tid & 3;
    const int col = ((l & 3) << 1) | (j & 1);
    const int local_row = (l >> 2) + ((j >> 1) << 3);
    if (col < B) {
        s_part[col][local_row] = tc_tile_sum_v17_sm120(s_red, l, j);
    }
    cluster_sync_sm120();
    const int row = row_base + local_row;
    if (rank == 0 && col < B && row < N) {
        const float sum =
            (s_part[col][local_row] + ld_dsmem_f32_sm120(&s_part[col][local_row], 1u)) +
            (ld_dsmem_f32_sm120(&s_part[col][local_row], 2u) +
             ld_dsmem_f32_sm120(&s_part[col][local_row], 3u));
        Y[(size_t)col * N + row] = sum * tensor_scale;
    }
    cluster_sync_sm120();
    pdl_launch_dependents();
}
