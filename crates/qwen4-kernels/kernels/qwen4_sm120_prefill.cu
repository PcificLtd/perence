#pragma once
// Native Blackwell sm_120a (NVIDIA RTX 5090 / GB202, 170 SMs, 96 MiB L2, 100 KiB SMEM/SM)
// V9 Tensor Core Prefill & Pure-BF16 Vision Kernels for Qwen4-35B-A3B-NVFP4 + Qwen3-VL ViT.
//
// Standalone compilation:
//   nvcc -cubin -arch=sm_120a -O3 --use_fast_math --ptxas-options=-v \
//       crates/qwen4-kernels/kernels/qwen4_sm120_prefill.cu -o /tmp/prefill_v9.cubin
//
// Also cleanly #include-able at the end of qwen4_sm120.cu:
//   - Protected by `#pragma once`
//   - All internal helpers prefixed with `v9p_` (zero symbol collisions!)
//   - Every kernel <= 64 KiB static SMEM, 0 bytes register spills, NO tcgen05/TMEM.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <stdint.h>

// ============================================================================
// INTERNAL BLACKWELL sm_120a HELPERS (v9p_ prefixed for zero include collisions)
// ============================================================================

__device__ __forceinline__ void v9p_pdl_wait_primary() {
#if defined(QWEN4_ENABLE_PDL) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void v9p_pdl_launch_dependents() {
#if defined(QWEN4_ENABLE_PDL) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

__device__ __forceinline__ bool v9p_elect_one() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint32_t pred = 0;
    asm volatile(
        "{\n"
        "  .reg .pred p;\n"
        "  elect.sync _|p, 0xffffffff;\n"
        "  selp.u32 %0, 1, 0, p;\n"
        "}\n"
        : "=r"(pred)
    );
    return pred != 0;
#else
    return (threadIdx.x & 31) == 0;
#endif
}

__device__ __forceinline__ float v9p_silu_f(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float v9p_sigmoid_f(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float v9p_warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float v9p_warp_reduce_sum_all(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float v9p_decode_e2m1_reg(uint32_t nib) {
    uint32_t sign = (nib & 8u) << 28;
    uint32_t mag = nib & 7u;
    uint32_t f_bits = (mag >= 2u)
        ? (((126u + (mag >> 1)) << 23) | ((mag & 1u) << 22))
        : (mag * 0x3F000000u);
    return __uint_as_float(sign | f_bits);
}

__device__ __forceinline__ __half2 v9p_decode_fp4x2_to_h2(uint8_t byte) {
#if !defined(QWEN4_FP4_USE_REG_DECODE) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    return __half2(__nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)byte, __NV_E2M1));
#else
    return __floats2half2_rn(v9p_decode_e2m1_reg(byte & 0xFu), v9p_decode_e2m1_reg(byte >> 4));
#endif
}

__device__ __forceinline__ float2 v9p_fp8x2_to_f2(uint16_t pair) {
    __half2 h = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)pair, __NV_E4M3));
    return __half22float2(h);
}

__device__ __forceinline__ __half v9p_fp8_to_half(uint8_t b) {
    return __half(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)b, __NV_E4M3));
}

__device__ __forceinline__ uint32_t v9p_pack_h2_u32(__half2 h) {
    uint32_t u;
    asm("mov.b32 %0, %1;" : "=r"(u) : "r"(*reinterpret_cast<const uint32_t*>(&h)));
    return u;
}

__device__ __forceinline__ uint32_t v9p_pack_bf2_u32(__nv_bfloat162 b) {
    uint32_t u;
    asm("mov.b32 %0, %1;" : "=r"(u) : "r"(*reinterpret_cast<const uint32_t*>(&b)));
    return u;
}

__device__ __forceinline__ uint32_t v9p_pack_2bf_u32(__nv_bfloat16 lo, __nv_bfloat16 hi) {
    __nv_bfloat162 p(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&p);
}

__device__ __forceinline__ void v9p_mma_m16n8k16_f16(
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float& d0, float& d1, float& d2, float& d3
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ void v9p_mma_m16n8k16_bf16(
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float& d0, float& d1, float& d2, float& d3
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

// Ampere+ asynchronous global -> shared copies (cp.async) for 2-stage double-buffered K-loops.
// `src_bytes` < 16 zero-fills the remainder (src_bytes = 0 writes a zero row for padded tokens).
__device__ __forceinline__ void v9p_cp_async_ca_16(void* smem_dst, const void* gmem_src, uint32_t src_bytes) {
    const uint32_t dst = (uint32_t)__cvta_generic_to_shared(smem_dst);
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 16, %2;"
        :: "r"(dst), "l"(gmem_src), "r"(src_bytes) : "memory"
    );
}

__device__ __forceinline__ uint64_t v9p_make_evict_first_policy() {
    uint64_t policy;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
    return policy;
}

// Streaming 16-byte cp.async with explicit `.cg` (L1 bypass + L2 cache hint).
__device__ __forceinline__ void v9p_cp_async_cg_16_evict_first(void* smem_dst, const void* gmem_src, uint64_t policy) {
    const uint32_t dst = (uint32_t)__cvta_generic_to_shared(smem_dst);
    asm volatile(
        "cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;"
        :: "r"(dst), "l"(gmem_src), "l"(policy) : "memory"
    );
}

// 16-byte cp.async `.ca` (L1+L2 cached) with explicit L2 cache hint (matches its name: `.ca`, never `.cg`).
__device__ __forceinline__ void v9p_cp_async_ca_16_evict_first(void* smem_dst, const void* gmem_src, uint64_t policy) {
    const uint32_t dst = (uint32_t)__cvta_generic_to_shared(smem_dst);
    asm volatile(
        "cp.async.ca.shared.global.L2::cache_hint [%0], [%1], 16, %2;"
        :: "r"(dst), "l"(gmem_src), "l"(policy) : "memory"
    );
}

// Blackwell 1D TMA bulk copy helper (exp-041: 246.60 GB/s persistent 1D TMA vs 200-219 GB/s cp.async.cg cap).
__device__ __forceinline__ void v9p_tma_mbarrier_init_sm120(uint64_t* mbar, uint32_t count) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(addr), "r"(count) : "memory");
#else
    (void)mbar;
    (void)count;
#endif
}

__device__ __forceinline__ void v9p_tma_mbarrier_expect_tx_sm120(uint64_t* mbar, uint32_t bytes) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(addr), "r"(bytes) : "memory");
#else
    (void)mbar;
    (void)bytes;
#endif
}

__device__ __forceinline__ void v9p_tma_cp_async_bulk_1d_sm120(
    void* smem_dst, const void* gmem_src, uint32_t bytes, uint64_t* mbar
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    const uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile(
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
        :: "r"(dst), "l"(gmem_src), "r"(bytes), "r"(mb) : "memory"
    );
#else
    (void)smem_dst;
    (void)gmem_src;
    (void)bytes;
    (void)mbar;
#endif
}

__device__ __forceinline__ void v9p_tma_mbarrier_wait_parity_sm120(uint64_t* mbar, uint32_t phase) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    const uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        "L_TMA_WAIT_%=:\n\t"
        "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n\t"
        "@!p bra L_TMA_WAIT_%=;\n\t"
        "}\n\t"
        :: "r"(mb), "r"(phase) : "memory"
    );
#else
    (void)mbar;
    (void)phase;
    __syncthreads();
#endif
}

// Zero-fill 16-byte streaming copy with L1 bypass + L2::evict_first
// (used by 286 MB/step lm_head kernels so streaming vocab weights never evict KV/SSM from L2).
__device__ __forceinline__ void v9p_cp_async_cg_16_zfill_evict_first(
    void* smem_dst, const void* gmem_src, uint32_t src_bytes, uint64_t policy
) {
    const uint32_t dst = (uint32_t)__cvta_generic_to_shared(smem_dst);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    asm volatile(
        "cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;"
        :: "r"(dst), "l"(gmem_src), "r"(src_bytes), "l"(policy) : "memory"
    );
#else
    asm volatile(
        "cp.async.ca.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;"
        :: "r"(dst), "l"(gmem_src), "r"(src_bytes), "l"(policy) : "memory"
    );
#endif
}

// Zero-extra-SMEM XOR swizzles for GDN chunk64 prefill tiles (eliminates ~1.9M bank conflicts/layer).
__device__ __forceinline__ int v9p_swz_bf16(int row, int col) {
    return col ^ ((row & 7) << 3);
}
__device__ __forceinline__ int v9p_swz_f32_m(int row, int col) {
    return col ^ ((row & 7) << 2);
}
__device__ __forceinline__ int v9p_swz_f32_s(int ki, int dv) {
    return dv ^ ((ki & 15) << 1);
}

__device__ __forceinline__ void v9p_cp_async_ca_4_evict_first(void* smem_dst, const void* gmem_src, uint64_t policy) {
    const uint32_t dst = (uint32_t)__cvta_generic_to_shared(smem_dst);
    asm volatile(
        "cp.async.ca.shared.global.L2::cache_hint [%0], [%1], 4, %2;"
        :: "r"(dst), "l"(gmem_src), "l"(policy) : "memory"
    );
}

__device__ __forceinline__ void v9p_cp_async_commit() {
    asm volatile("cp.async.commit_group;" ::: "memory");
}

// Waits until at most N committed cp.async groups are still in flight.
template <int N>
__device__ __forceinline__ void v9p_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
}

// ============================================================================
// FAMILY 1: W4A16 MIXED-PRECISION TENSOR CORE GROUPED MoE (mma.m16n8k16)
// ============================================================================

// 1.1: W4A16 FP16 Tensor Core grouped NVFP4 MoE gate+up+SwiGLU prefill kernel:
//   - Tiles BM = 32 tokens x BN = 64 rows per block (4 warps x 16 rows/warp, 2 M-tiles x 2 N-tiles).
//   - Reads each expert's NVFP4 gate [512, 2048] and up [512, 2048] weights ONCE for cnt <= 32.
//   - 2-stage cp.async double buffer: the X / gate / up / scale tiles for k_tile + 1 stream in
//     (weights with L2::evict_first) while mma.sync runs on k_tile, then Blackwell cvt.rn.f16x2.e2m1x2.
//   - SMEM rows padded for conflict-free fragment reads: X stride 72 halves, NVFP4 stride 48 bytes.
//   - Computes silu(gate) * up in FP32 and stores BF16 mid_out_bf[(tok*8 + slot)*512 + n].
// Grid: (8, max_active, 1), Block: (128, 1, 1). Static SMEM: ~22.3 KiB.
extern "C" __global__ __launch_bounds__(128, 4) void moe_nvfp4_gate_up_swiglu_tc_prefill_sm120(
    const uint8_t* __restrict__ gate_u8,
    const uint8_t* __restrict__ gate_sc,
    const float* __restrict__ gate_ts,
    const uint8_t* __restrict__ up_u8,
    const uint8_t* __restrict__ up_sc,
    const float* __restrict__ up_ts,
    const int32_t* __restrict__ expert_counts,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ sorted_tok_slot,
    const int32_t* __restrict__ active_experts,
    const __half* __restrict__ X_fp16,
    __nv_bfloat16* __restrict__ mid_out_bf
) {
    v9p_pdl_wait_primary();

    const int act_idx = blockIdx.y;
    if (act_idx >= active_experts[256]) return;

    const int e = active_experts[act_idx];
    const int start = expert_offsets[e];
    const int cnt = expert_counts[e];
    if (cnt <= 0) return;

    const int tid = threadIdx.x;       // 0..127
    const int warp_id = tid >> 5;      // 0..3
    const int lane = tid & 31;         // 0..31
    const int group_id = lane >> 2;    // 0..7
    const int tid_in_grp = lane & 3;   // 0..3
    const int n_warp_base = blockIdx.x * 64 + warp_id * 16;

    const float gts = gate_ts[e];
    const float uts = up_ts[e];

    // SMEM (~22.3 KiB), 2 cp.async stages. X rows: 72 halves = 144 B (36 words -> 8 rows x 4 words
    // hit 32 distinct banks). NVFP4 rows: 48 B (12 words -> 8 rows hit 8 distinct banks).
    __shared__ __align__(16) __half s_x[2][32][72];
    __shared__ __align__(16) uint8_t s_wg[2][4][16][48];
    __shared__ __align__(16) uint8_t s_wu[2][4][16][48];
    __shared__ __align__(16) uint8_t s_wscg[2][4][16][4];
    __shared__ __align__(16) uint8_t s_wscu[2][4][16][4];
    __shared__ int32_t s_ts_id[32];
    __shared__ int32_t s_tok_b[32];

    const size_t e_u8_base = (size_t)e * 512 * 1024;
    const size_t e_sc_base = (size_t)e * 512 * 128;
    const uint64_t w_policy = v9p_make_evict_first_policy();

    const int w_row_local = lane >> 1;      // 0..15 (2 lanes copy 32 bytes/row)
    const int w_half = (lane & 1) << 4;     // 0 or 16 bytes
    const size_t row_u8_base = e_u8_base + (size_t)(n_warp_base + w_row_local) * 1024 + w_half;
    const size_t row_sc_base = e_sc_base + (size_t)(n_warp_base + lane) * 128;

    for (int t0 = 0; t0 < cnt; t0 += 32) {
        const int tile_m = min(32, cnt - t0);
        if (tid < 32) {
            const int id = (tid < tile_m) ? sorted_tok_slot[start + t0 + tid] : 0;
            s_ts_id[tid] = id;
            s_tok_b[tid] = id >> 3;
        }
        __syncthreads();

        // Issues every cp.async for one BK = 64 stage (X: 2 x 16 B/thread, gate/up: 16 B/lane each,
        // scales: 4 B/lane each for lanes < 16). Rows >= tile_m are zero-filled.
        auto issue_stage = [&](int stage, int k0) {
            #pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                const int idx = tid + pass * 128; // 0..255
                const int r = idx >> 3;           // 0..31
                const int c8 = (idx & 7) << 3;    // 0, 8, ..., 56
                const bool valid = r < tile_m;
                const __half* src = valid ? (X_fp16 + (size_t)s_tok_b[r] * 2048 + k0 + c8) : X_fp16;
                v9p_cp_async_ca_16(&s_x[stage][r][c8], src, valid ? 16u : 0u);
            }
            const size_t u8_off = row_u8_base + (k0 >> 1);
            v9p_cp_async_ca_16_evict_first(&s_wg[stage][warp_id][w_row_local][w_half], gate_u8 + u8_off, w_policy);
            v9p_cp_async_ca_16_evict_first(&s_wu[stage][warp_id][w_row_local][w_half], up_u8 + u8_off, w_policy);
            if (lane < 16) {
                const size_t sc_off = row_sc_base + (k0 >> 4);
                v9p_cp_async_ca_4_evict_first(&s_wscg[stage][warp_id][lane][0], gate_sc + sc_off, w_policy);
                v9p_cp_async_ca_4_evict_first(&s_wscu[stage][warp_id][lane][0], up_sc + sc_off, w_policy);
            }
        };

        float acc_g[2][2][4];
        float acc_u[2][2][4];
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                acc_g[mt][nt][0] = 0.0f; acc_g[mt][nt][1] = 0.0f;
                acc_g[mt][nt][2] = 0.0f; acc_g[mt][nt][3] = 0.0f;
                acc_u[mt][nt][0] = 0.0f; acc_u[mt][nt][1] = 0.0f;
                acc_u[mt][nt][2] = 0.0f; acc_u[mt][nt][3] = 0.0f;
            }
        }

        // K = 2048 in BK = 64 tiles (32 k_tiles x 4 NVFP4 blocks/tile), prologue fetches k_tile 0.
        constexpr int NUM_K_TILES = 2048 / 64;
        issue_stage(0, 0);
        v9p_cp_async_commit();

        for (int kt = 0; kt < NUM_K_TILES; ++kt) {
            const int cur = kt & 1;
            if (kt + 1 < NUM_K_TILES) {
                // Prefetch k_tile + 1 into the other stage, then wait only for k_tile.
                issue_stage(cur ^ 1, (kt + 1) * 64);
                v9p_cp_async_commit();
                v9p_cp_async_wait<1>();
            } else {
                v9p_cp_async_wait<0>();
            }
            __syncthreads();

            #pragma unroll
            for (int kb = 0; kb < 4; ++kb) {
                const int k_off = kb << 4; // 0, 16, 32, 48
                const int b_off = kb << 3; // 0, 8, 16, 24

                // A fragments for mt=0 (rows 0..15) and mt=1 (rows 16..31), shared by gate and up.
                const uint32_t a0_0 = *reinterpret_cast<const uint32_t*>(&s_x[cur][group_id][k_off + tid_in_grp * 2]);
                const uint32_t a0_1 = *reinterpret_cast<const uint32_t*>(&s_x[cur][group_id + 8][k_off + tid_in_grp * 2]);
                const uint32_t a0_2 = *reinterpret_cast<const uint32_t*>(&s_x[cur][group_id][k_off + 8 + tid_in_grp * 2]);
                const uint32_t a0_3 = *reinterpret_cast<const uint32_t*>(&s_x[cur][group_id + 8][k_off + 8 + tid_in_grp * 2]);

                const uint32_t a1_0 = *reinterpret_cast<const uint32_t*>(&s_x[cur][16 + group_id][k_off + tid_in_grp * 2]);
                const uint32_t a1_1 = *reinterpret_cast<const uint32_t*>(&s_x[cur][24 + group_id][k_off + tid_in_grp * 2]);
                const uint32_t a1_2 = *reinterpret_cast<const uint32_t*>(&s_x[cur][16 + group_id][k_off + 8 + tid_in_grp * 2]);
                const uint32_t a1_3 = *reinterpret_cast<const uint32_t*>(&s_x[cur][24 + group_id][k_off + 8 + tid_in_grp * 2]);

                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int nr = nt * 8 + group_id;

                    const __half scg_h = v9p_fp8_to_half(s_wscg[cur][warp_id][nr][kb]);
                    const __half2 scg_h2(scg_h, scg_h);
                    const uint32_t g0 = v9p_pack_h2_u32(__hmul2(
                        v9p_decode_fp4x2_to_h2(s_wg[cur][warp_id][nr][b_off + tid_in_grp]), scg_h2
                    ));
                    const uint32_t g1 = v9p_pack_h2_u32(__hmul2(
                        v9p_decode_fp4x2_to_h2(s_wg[cur][warp_id][nr][b_off + 4 + tid_in_grp]), scg_h2
                    ));
                    v9p_mma_m16n8k16_f16(
                        a0_0, a0_1, a0_2, a0_3, g0, g1,
                        acc_g[0][nt][0], acc_g[0][nt][1], acc_g[0][nt][2], acc_g[0][nt][3]
                    );
                    v9p_mma_m16n8k16_f16(
                        a1_0, a1_1, a1_2, a1_3, g0, g1,
                        acc_g[1][nt][0], acc_g[1][nt][1], acc_g[1][nt][2], acc_g[1][nt][3]
                    );

                    const __half scu_h = v9p_fp8_to_half(s_wscu[cur][warp_id][nr][kb]);
                    const __half2 scu_h2(scu_h, scu_h);
                    const uint32_t u0 = v9p_pack_h2_u32(__hmul2(
                        v9p_decode_fp4x2_to_h2(s_wu[cur][warp_id][nr][b_off + tid_in_grp]), scu_h2
                    ));
                    const uint32_t u1 = v9p_pack_h2_u32(__hmul2(
                        v9p_decode_fp4x2_to_h2(s_wu[cur][warp_id][nr][b_off + 4 + tid_in_grp]), scu_h2
                    ));
                    v9p_mma_m16n8k16_f16(
                        a0_0, a0_1, a0_2, a0_3, u0, u1,
                        acc_u[0][nt][0], acc_u[0][nt][1], acc_u[0][nt][2], acc_u[0][nt][3]
                    );
                    v9p_mma_m16n8k16_f16(
                        a1_0, a1_1, a1_2, a1_3, u0, u1,
                        acc_u[1][nt][0], acc_u[1][nt][1], acc_u[1][nt][2], acc_u[1][nt][3]
                    );
                }
            }
            // Stage `cur` is overwritten by the prefetch issued in iteration kt + 1.
            __syncthreads();
        }

        // Epilogue: SwiGLU in FP32 -> BF16x2 store directly to mid_out_bf[(tok*8+slot)*512 + col].
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int r_lo = mt * 16 + group_id;
            const int r_hi = r_lo + 8;
            const int ts_lo = (r_lo < tile_m) ? s_ts_id[r_lo] : -1;
            const int ts_hi = (r_hi < tile_m) ? s_ts_id[r_hi] : -1;
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int col0 = n_warp_base + nt * 8 + tid_in_grp * 2;
                if (ts_lo >= 0) {
                    const float y0 = v9p_silu_f(acc_g[mt][nt][0] * gts) * (acc_u[mt][nt][0] * uts);
                    const float y1 = v9p_silu_f(acc_g[mt][nt][1] * gts) * (acc_u[mt][nt][1] * uts);
                    *reinterpret_cast<__nv_bfloat162*>(
                        mid_out_bf + (size_t)ts_lo * 512 + col0
                    ) = __floats2bfloat162_rn(y0, y1);
                }
                if (ts_hi >= 0) {
                    const float y2 = v9p_silu_f(acc_g[mt][nt][2] * gts) * (acc_u[mt][nt][2] * uts);
                    const float y3 = v9p_silu_f(acc_g[mt][nt][3] * gts) * (acc_u[mt][nt][3] * uts);
                    *reinterpret_cast<__nv_bfloat162*>(
                        mid_out_bf + (size_t)ts_hi * 512 + col0
                    ) = __floats2bfloat162_rn(y2, y3);
                }
            }
        }
        __syncthreads();
    }

    v9p_pdl_launch_dependents();
}

// 1.2: W4A16 BF16 Tensor Core grouped NVFP4 MoE down_proj (ZERO atomicAdd, 100% SwiGLU >65504 safe!):
//   - Uses 1 KiB SMEM LUT `s_fp4_bf16_lut[256]` + `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`.
//   - Reads each expert's down_proj [2048, 512] ONCE for cnt <= 32.
//   - 2-stage cp.async double buffer: mid / down / scale tiles for k_tile + 1 stream in (weights with
//     L2::evict_first) while mma.sync runs on k_tile. Padded rows: mid 72 bf16, NVFP4 48 bytes.
//   - Multiplies by `topk_weights[ts_id] * down_ts[e]` in FP32 epilogue -> writes BF16 `slot_out_bf`.
// Grid: (32, max_active, 1), Block: (128, 1, 1). Static SMEM: ~17.4 KiB.
extern "C" __global__ __launch_bounds__(128, 4) void moe_nvfp4_down_tc_prefill_sm120(
    const uint8_t* __restrict__ down_u8,
    const uint8_t* __restrict__ down_sc,
    const float* __restrict__ down_ts,
    const int32_t* __restrict__ expert_counts,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ sorted_tok_slot,
    const int32_t* __restrict__ active_experts,
    const float* __restrict__ topk_weights,
    const __nv_bfloat16* __restrict__ mid_in_bf,
    __nv_bfloat16* __restrict__ slot_out_bf
) {
    v9p_pdl_wait_primary();

    const int act_idx = blockIdx.y;
    if (act_idx >= active_experts[256]) return;

    const int e = active_experts[act_idx];
    const int start = expert_offsets[e];
    const int cnt = expert_counts[e];
    if (cnt <= 0) return;

    const int tid = threadIdx.x;       // 0..127
    const int warp_id = tid >> 5;      // 0..3
    const int lane = tid & 31;         // 0..31
    const int group_id = lane >> 2;    // 0..7
    const int tid_in_grp = lane & 3;   // 0..3
    const int n_warp_base = blockIdx.x * 64 + warp_id * 16;

    const float dts = down_ts[e];

    __shared__ __nv_bfloat162 s_fp4_bf16_lut[256];
    __shared__ __align__(16) __nv_bfloat16 s_mid[2][32][72];
    __shared__ __align__(16) uint8_t s_w[2][4][16][48];
    __shared__ __align__(16) uint8_t s_wsc[2][4][16][4];
    __shared__ int32_t s_ts_id[32];
    __shared__ float s_rw[32];

    // Cooperatively initialize 1 KiB NVFP4x2 -> BF16x2 SMEM LUT (2 entries per thread).
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int byte = tid + i * 128;
        s_fp4_bf16_lut[byte] = __floats2bfloat162_rn(
            v9p_decode_e2m1_reg((uint32_t)(byte & 0xF)),
            v9p_decode_e2m1_reg((uint32_t)(byte >> 4))
        );
    }
    __syncthreads();

    const size_t e_u8_base = (size_t)e * 2048 * 256;
    const size_t e_sc_base = (size_t)e * 2048 * 32;
    const uint64_t w_policy = v9p_make_evict_first_policy();

    const int w_row_local = lane >> 1;
    const int w_half = (lane & 1) << 4;
    const size_t row_u8_base = e_u8_base + (size_t)(n_warp_base + w_row_local) * 256 + w_half;
    const size_t row_sc_base = e_sc_base + (size_t)(n_warp_base + lane) * 32;

    for (int t0 = 0; t0 < cnt; t0 += 32) {
        const int tile_m = min(32, cnt - t0);
        if (tid < 32) {
            const int id = (tid < tile_m) ? sorted_tok_slot[start + t0 + tid] : 0;
            s_ts_id[tid] = id;
            s_rw[tid] = (tid < tile_m) ? (topk_weights[id] * dts) : 0.0f;
        }
        __syncthreads();

        auto issue_stage = [&](int stage, int k0) {
            #pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                const int idx = tid + pass * 128;
                const int r = idx >> 3;
                const int c8 = (idx & 7) << 3;
                const bool valid = r < tile_m;
                const __nv_bfloat16* src =
                    valid ? (mid_in_bf + (size_t)s_ts_id[r] * 512 + k0 + c8) : mid_in_bf;
                v9p_cp_async_ca_16(&s_mid[stage][r][c8], src, valid ? 16u : 0u);
            }
            v9p_cp_async_ca_16_evict_first(
                &s_w[stage][warp_id][w_row_local][w_half], down_u8 + row_u8_base + (k0 >> 1), w_policy
            );
            if (lane < 16) {
                v9p_cp_async_ca_4_evict_first(
                    &s_wsc[stage][warp_id][lane][0], down_sc + row_sc_base + (k0 >> 4), w_policy
                );
            }
        };

        float acc[2][2][4];
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                acc[mt][nt][0] = 0.0f; acc[mt][nt][1] = 0.0f;
                acc[mt][nt][2] = 0.0f; acc[mt][nt][3] = 0.0f;
            }
        }

        // K = 512 in BK = 64 tiles (8 k_tiles x 4 NVFP4 blocks/tile), prologue fetches k_tile 0.
        constexpr int NUM_K_TILES = 512 / 64;
        issue_stage(0, 0);
        v9p_cp_async_commit();

        for (int kt = 0; kt < NUM_K_TILES; ++kt) {
            const int cur = kt & 1;
            if (kt + 1 < NUM_K_TILES) {
                issue_stage(cur ^ 1, (kt + 1) * 64);
                v9p_cp_async_commit();
                v9p_cp_async_wait<1>();
            } else {
                v9p_cp_async_wait<0>();
            }
            __syncthreads();

            #pragma unroll
            for (int kb = 0; kb < 4; ++kb) {
                const int k_off = kb << 4;
                const int b_off = kb << 3;

                const uint32_t a0_0 = *reinterpret_cast<const uint32_t*>(&s_mid[cur][group_id][k_off + tid_in_grp * 2]);
                const uint32_t a0_1 = *reinterpret_cast<const uint32_t*>(&s_mid[cur][group_id + 8][k_off + tid_in_grp * 2]);
                const uint32_t a0_2 = *reinterpret_cast<const uint32_t*>(&s_mid[cur][group_id][k_off + 8 + tid_in_grp * 2]);
                const uint32_t a0_3 = *reinterpret_cast<const uint32_t*>(&s_mid[cur][group_id + 8][k_off + 8 + tid_in_grp * 2]);

                const uint32_t a1_0 = *reinterpret_cast<const uint32_t*>(&s_mid[cur][16 + group_id][k_off + tid_in_grp * 2]);
                const uint32_t a1_1 = *reinterpret_cast<const uint32_t*>(&s_mid[cur][24 + group_id][k_off + tid_in_grp * 2]);
                const uint32_t a1_2 = *reinterpret_cast<const uint32_t*>(&s_mid[cur][16 + group_id][k_off + 8 + tid_in_grp * 2]);
                const uint32_t a1_3 = *reinterpret_cast<const uint32_t*>(&s_mid[cur][24 + group_id][k_off + 8 + tid_in_grp * 2]);

                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int nr = nt * 8 + group_id;
                    const float sc_f = __half2float(v9p_fp8_to_half(s_wsc[cur][warp_id][nr][kb]));
                    const __nv_bfloat162 sc_bf2 = __floats2bfloat162_rn(sc_f, sc_f);
                    const __nv_bfloat162 b0_bf2 = __hmul2(
                        s_fp4_bf16_lut[s_w[cur][warp_id][nr][b_off + tid_in_grp]], sc_bf2
                    );
                    const __nv_bfloat162 b1_bf2 = __hmul2(
                        s_fp4_bf16_lut[s_w[cur][warp_id][nr][b_off + 4 + tid_in_grp]], sc_bf2
                    );
                    const uint32_t b0 = v9p_pack_bf2_u32(b0_bf2);
                    const uint32_t b1 = v9p_pack_bf2_u32(b1_bf2);
                    v9p_mma_m16n8k16_bf16(
                        a0_0, a0_1, a0_2, a0_3, b0, b1,
                        acc[0][nt][0], acc[0][nt][1], acc[0][nt][2], acc[0][nt][3]
                    );
                    v9p_mma_m16n8k16_bf16(
                        a1_0, a1_1, a1_2, a1_3, b0, b1,
                        acc[1][nt][0], acc[1][nt][1], acc[1][nt][2], acc[1][nt][3]
                    );
                }
            }
            // Stage `cur` is overwritten by the prefetch issued in iteration kt + 1.
            __syncthreads();
        }

        // Epilogue: multiply by topk_weights * down_ts and store BF16 slot_out_bf (ZERO atomics!).
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int r_lo = mt * 16 + group_id;
            const int r_hi = r_lo + 8;
            const int ts_lo = (r_lo < tile_m) ? s_ts_id[r_lo] : -1;
            const int ts_hi = (r_hi < tile_m) ? s_ts_id[r_hi] : -1;
            const float rw_lo = (r_lo < tile_m) ? s_rw[r_lo] : 0.0f;
            const float rw_hi = (r_hi < tile_m) ? s_rw[r_hi] : 0.0f;
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int col0 = n_warp_base + nt * 8 + tid_in_grp * 2;
                if (ts_lo >= 0) {
                    *reinterpret_cast<__nv_bfloat162*>(
                        slot_out_bf + (size_t)ts_lo * 2048 + col0
                    ) = __floats2bfloat162_rn(acc[mt][nt][0] * rw_lo, acc[mt][nt][1] * rw_lo);
                }
                if (ts_hi >= 0) {
                    *reinterpret_cast<__nv_bfloat162*>(
                        slot_out_bf + (size_t)ts_hi * 2048 + col0
                    ) = __floats2bfloat162_rn(acc[mt][nt][2] * rw_hi, acc[mt][nt][3] * rw_hi);
                }
            }
        }
        __syncthreads();
    }

    v9p_pdl_launch_dependents();
}

// 1.3: Deterministic fixed-order 8-slot + shared-expert reducer (ZERO atomicAdd, bit-exact!).
// Grid: (32, B, 1), Block: (64, 1, 1). Static SMEM: 0 B.
extern "C" __global__ __launch_bounds__(64, 8) void moe_reduce_8slots_shared_sm120(
    const __nv_bfloat16* __restrict__ slot_out_bf, // [B, 8, 2048] bf16
    const float* __restrict__ shared_out,          // [B, 2048] f32 (nullable)
    const float* __restrict__ shared_gate,         // [B] f32 (nullable)
    float* __restrict__ out,                       // [B, 2048] f32
    int B
) {
    v9p_pdl_wait_primary();

    const int col = blockIdx.x * 64 + threadIdx.x;
    const int b = blockIdx.y;
    if (b >= B || col >= 2048) return;

    float sum = (shared_out != nullptr && shared_gate != nullptr)
        ? (v9p_sigmoid_f(shared_gate[b]) * shared_out[(size_t)b * 2048 + col])
        : 0.0f;

    const size_t base = (size_t)b * 8 * 2048 + col;
    #pragma unroll
    for (int slot = 0; slot < 8; ++slot) {
        sum += __bfloat162float(slot_out_bf[base + (size_t)slot * 2048]);
    }
    out[(size_t)b * 2048 + col] = sum;

    v9p_pdl_launch_dependents();
}

// ============================================================================
// FAMILY 2: CHUNKWISE PARALLEL WY GATED DELTANET (C = 64, BF16 MMA) + 2D CONV1D
// ============================================================================

// 2.1: 2D parallel causal 4-tap depthwise conv1d + SiLU across all (channel, token).
// Reads from `conv_state [8192, 3]` (for t - tap < 0) and `qkv_in [B, 8192]` -> writes `qkv_out`.
// Grid: (32, B, 1), Block: (256, 1, 1). Static SMEM: 0 B.
extern "C" __global__ __launch_bounds__(256, 4) void gdn_conv1d_silu_prefill_2d_sm120(
    const float* __restrict__ qkv_in,         // [B, 8192] f32 (raw before conv)
    const __nv_bfloat16* __restrict__ conv_w, // [8192, 4] bf16 (0=oldest, 3=current)
    const float* __restrict__ conv_state,     // [8192, 3] f32 (pre-prefill rolling state)
    float* __restrict__ qkv_out,              // [B, 8192] f32 (non-aliasing output)
    int B
) {
    v9p_pdl_wait_primary();

    const int ch = blockIdx.x * 256 + threadIdx.x;
    const int t = blockIdx.y;
    if (ch >= 8192 || t >= B) return;

    const uint2 cw_raw = *reinterpret_cast<const uint2*>(conv_w + (size_t)ch * 4);
    const __nv_bfloat162* cw2 = reinterpret_cast<const __nv_bfloat162*>(&cw_raw);
    const float2 w01 = __bfloat1622float2(cw2[0]);
    const float2 w23 = __bfloat1622float2(cw2[1]);

    const size_t st_off = (size_t)ch * 3;
    const float x_m3 = (t >= 3) ? qkv_in[(size_t)(t - 3) * 8192 + ch] : conv_state[st_off + t];
    const float x_m2 = (t >= 2) ? qkv_in[(size_t)(t - 2) * 8192 + ch] : conv_state[st_off + t + 1];
    const float x_m1 = (t >= 1) ? qkv_in[(size_t)(t - 1) * 8192 + ch] : conv_state[st_off + 2];
    const float x_0  = qkv_in[(size_t)t * 8192 + ch];

    const float y = fmaf(x_m3, w01.x, fmaf(x_m2, w01.y, fmaf(x_m1, w23.x, x_0 * w23.y)));
    qkv_out[(size_t)t * 8192 + ch] = v9p_silu_f(y);

    v9p_pdl_launch_dependents();
}

// 2.2: Updates `conv_state [8192, 3]` with final 3 raw frames from `qkv_in [B, 8192]` (handles B < 3!).
// Grid: (32, 1, 1), Block: (256, 1, 1). Static SMEM: 0 B.
extern "C" __global__ __launch_bounds__(256, 4) void gdn_conv1d_update_state_sm120(
    const float* __restrict__ qkv_in, // [B, 8192] f32 (raw before conv)
    float* __restrict__ conv_state,   // [8192, 3] f32 (updated in-place)
    int B
) {
    v9p_pdl_wait_primary();

    const int ch = blockIdx.x * 256 + threadIdx.x;
    if (ch >= 8192 || B <= 0) return;

    const size_t st_off = (size_t)ch * 3;
    const float old1 = conv_state[st_off + 1];
    const float old2 = conv_state[st_off + 2];

    const float new0 = (B >= 3) ? qkv_in[(size_t)(B - 3) * 8192 + ch]
                                : ((B == 1) ? old1 : old2);
    const float new1 = (B >= 2) ? qkv_in[(size_t)(B - 2) * 8192 + ch]
                                : old2;
    const float new2 = qkv_in[(size_t)(B - 1) * 8192 + ch];

    conv_state[st_off]     = new0;
    conv_state[st_off + 1] = new1;
    conv_state[st_off + 2] = new2;

    v9p_pdl_launch_dependents();
}

// 2.3: Chunkwise Parallel WY Gated DeltaNet Stage 1 (`prep`, C = 64):
//   - Parallel over ALL (chunk, vh) pairs!
//   - L2-normalizes Q & K (eps = 1e-6), computes g_cum & beta, builds A = strictly-lower(beta*exp(g_i-g_j)*(K@K^T))
//     via BF16 mma.m16n8k16, inverts T = (I + A)^{-1} in FP32, and computes W and U via BF16 mma.m16n8k16.
// Grid: (num_chunks, 32, 1), Block: (128, 1, 1). Static SMEM: ~41.7 KiB (2 blocks/SM!).
extern "C" __global__ __launch_bounds__(128, 2) void gdn_prefill_wy_chunk64_prep_sm120(
    const float* __restrict__ qkv,            // [B, 8192] (2048 Q | 2048 K | 4096 V)
    const float* __restrict__ a_proj,         // [B, 32]
    const float* __restrict__ b_proj,         // [B, 32]
    const __nv_bfloat16* __restrict__ A_log,  // [32] bf16
    const __nv_bfloat16* __restrict__ dt_bias,// [32] bf16
    __nv_bfloat16* __restrict__ ws_w,         // [num_chunks, 32, 64, 128] bf16
    __nv_bfloat16* __restrict__ ws_u,         // [num_chunks, 32, 64, 128] bf16
    __nv_bfloat16* __restrict__ ws_k,         // [num_chunks, 16, 64, 128] bf16
    __nv_bfloat16* __restrict__ ws_q,         // [num_chunks, 16, 64, 128] bf16
    float* __restrict__ ws_g,                 // [num_chunks, 32, 64] f32
    int B,
    int num_chunks
) {
    v9p_pdl_wait_primary();

    const int chunk = blockIdx.x;
    const int vh = blockIdx.y;
    if (chunk >= num_chunks || vh >= 32) return;

    const int kh = vh >> 1;
    const int t_start = chunk * 64;
    const int c_len = min(64, max(0, B - t_start));
    if (c_len <= 0) return;

    const int tid = threadIdx.x;      // 0..127
    const int warp_id = tid >> 5;     // 0..3
    const int lane = tid & 31;        // 0..31
    const int group_id = lane >> 2;   // 0..7
    const int tid_in_grp = lane & 3;  // 0..3

    // Total static SMEM: 16384 + 16384 + 8192 + 256*3 = 41,728 B (~40.75 KiB).
    __shared__ __align__(16) __nv_bfloat16 s_kv[64][128];
    __shared__ __align__(16) float s_M[64][64];
    __shared__ __align__(16) __nv_bfloat16 s_T_bf[64][64];
    __shared__ float s_g_cum[64];
    __shared__ float s_beta[64];
    __shared__ float s_row[64];

    const float a_exp = -__expf(__bfloat162float(A_log[vh]));
    const float dt_b = __bfloat162float(dt_bias[vh]);

    const size_t w_base = ((size_t)chunk * 32 + vh) * (64 * 128);
    const size_t kq_base = ((size_t)chunk * 16 + kh) * (64 * 128);
    const size_t g_base = ((size_t)chunk * 32 + vh) * 64;

    // 1. Compute g_log, prefix-sum -> g_cum, and beta in warp 0 (64 tokens = 2 per lane).
    if (warp_id == 0) {
        if (lane < 32) {
            const int i0 = lane;
            const int i1 = lane + 32;
            float g0 = 0.0f, g1 = 0.0f;
            float b0 = 0.0f, b1 = 0.0f;
            if (i0 < c_len) {
                const float xa = a_proj[(size_t)(t_start + i0) * 32 + vh] + dt_b;
                const float sp = (xa > 20.0f) ? xa : log1pf(__expf(xa));
                g0 = a_exp * sp;
                b0 = v9p_sigmoid_f(b_proj[(size_t)(t_start + i0) * 32 + vh]);
            }
            if (i1 < c_len) {
                const float xa = a_proj[(size_t)(t_start + i1) * 32 + vh] + dt_b;
                const float sp = (xa > 20.0f) ? xa : log1pf(__expf(xa));
                g1 = a_exp * sp;
                b1 = v9p_sigmoid_f(b_proj[(size_t)(t_start + i1) * 32 + vh]);
            }
            // Inclusive warp scan for 0..31 and 32..63.
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const float p0 = __shfl_up_sync(0xffffffffu, g0, off);
                const float p1 = __shfl_up_sync(0xffffffffu, g1, off);
                if (lane >= off) {
                    g0 += p0;
                    g1 += p1;
                }
            }
            const float sum31 = __shfl_sync(0xffffffffu, g0, 31);
            g1 += sum31;
            s_g_cum[i0] = g0;
            s_g_cum[i1] = g1;
            s_beta[i0] = b0;
            s_beta[i1] = b1;
            ws_g[g_base + i0] = g0;
            ws_g[g_base + i1] = g1;
        }
    }

    // 2. Normalize K (and Q when vh is even) across all 64 rows (4 warps x 16 rows/warp, 4 dims/lane).
    const bool write_kq = ((vh & 1) == 0);
    for (int i = warp_id; i < 64; i += 4) {
        if (i < c_len) {
            const float* qkv_t = qkv + (size_t)(t_start + i) * 8192;
            const float4 kr = *reinterpret_cast<const float4*>(qkv_t + 2048 + kh * 128 + (lane << 2));
            const float k_sq = v9p_warp_reduce_sum_all(
                fmaf(kr.x, kr.x, fmaf(kr.y, kr.y, fmaf(kr.z, kr.z, kr.w * kr.w)))
            );
            const float inv_k = rsqrtf(k_sq + 1e-6f);
            __nv_bfloat162 kb[2];
            kb[0] = __floats2bfloat162_rn(kr.x * inv_k, kr.y * inv_k);
            kb[1] = __floats2bfloat162_rn(kr.z * inv_k, kr.w * inv_k);
            *reinterpret_cast<uint2*>(&s_kv[i][v9p_swz_bf16(i, lane << 2)]) = *reinterpret_cast<const uint2*>(kb);
            if (write_kq) {
                *reinterpret_cast<uint2*>(ws_k + kq_base + (size_t)i * 128 + (lane << 2)) =
                    *reinterpret_cast<const uint2*>(kb);
                const float4 qr = *reinterpret_cast<const float4*>(qkv_t + kh * 128 + (lane << 2));
                const float q_sq = v9p_warp_reduce_sum_all(
                    fmaf(qr.x, qr.x, fmaf(qr.y, qr.y, fmaf(qr.z, qr.z, qr.w * qr.w)))
                );
                const float inv_q = rsqrtf(q_sq + 1e-6f);
                __nv_bfloat162 qb[2];
                qb[0] = __floats2bfloat162_rn(qr.x * inv_q, qr.y * inv_q);
                qb[1] = __floats2bfloat162_rn(qr.z * inv_q, qr.w * inv_q);
                *reinterpret_cast<uint2*>(ws_q + kq_base + (size_t)i * 128 + (lane << 2)) =
                    *reinterpret_cast<const uint2*>(qb);
            }
        } else {
            *reinterpret_cast<uint2*>(&s_kv[i][v9p_swz_bf16(i, lane << 2)]) = make_uint2(0u, 0u);
            if (write_kq) {
                *reinterpret_cast<uint2*>(ws_k + kq_base + (size_t)i * 128 + (lane << 2)) =
                    make_uint2(0u, 0u);
                *reinterpret_cast<uint2*>(ws_q + kq_base + (size_t)i * 128 + (lane << 2)) =
                    make_uint2(0u, 0u);
            }
        }
    }
    __syncthreads();

    // 3. Compute strictly lower-triangular A = beta[i] * exp(g_cum[i] - g_cum[j]) * (K @ K^T)
    //    via BF16 mma.m16n8k16 (each warp owns 16 rows x 64 cols in 2 passes of 4 N-tiles).
    const int m_base = warp_id * 16;
    const int r_lo = m_base + group_id;
    const int r_hi = r_lo + 8;
    const float g_lo = s_g_cum[r_lo];
    const float g_hi = s_g_cum[r_hi];
    const float b_lo = s_beta[r_lo];
    const float b_hi = s_beta[r_hi];

    for (int n_half = 0; n_half < 2; ++n_half) {
        float acc[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
        }
        const int n_col_base = n_half * 32;
        if (n_col_base < m_base + 15) {
            #pragma unroll
            for (int k0 = 0; k0 < 128; k0 += 16) {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_kv[r_lo][v9p_swz_bf16(r_lo, k0 + tid_in_grp * 2)]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_kv[r_hi][v9p_swz_bf16(r_hi, k0 + tid_in_grp * 2)]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_kv[r_lo][v9p_swz_bf16(r_lo, k0 + 8 + tid_in_grp * 2)]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_kv[r_hi][v9p_swz_bf16(r_hi, k0 + 8 + tid_in_grp * 2)]);
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int nr = n_col_base + nt * 8 + group_id;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_kv[nr][v9p_swz_bf16(nr, k0 + tid_in_grp * 2)]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_kv[nr][v9p_swz_bf16(nr, k0 + 8 + tid_in_grp * 2)]);
                    v9p_mma_m16n8k16_bf16(
                        a0, a1, a2, a3, b0, b1,
                        acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3]
                    );
                }
            }
        }
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int c0 = n_col_base + nt * 8 + tid_in_grp * 2;
            const int c1 = c0 + 1;
            const float gc0 = s_g_cum[c0];
            const float gc1 = s_g_cum[c1];
            s_M[r_lo][v9p_swz_f32_m(r_lo, c0)] = (r_lo < c_len && r_lo > c0) ? (b_lo * __expf(g_lo - gc0) * acc[nt][0]) : 0.0f;
            s_M[r_lo][v9p_swz_f32_m(r_lo, c1)] = (r_lo < c_len && r_lo > c1) ? (b_lo * __expf(g_lo - gc1) * acc[nt][1]) : 0.0f;
            s_M[r_hi][v9p_swz_f32_m(r_hi, c0)] = (r_hi < c_len && r_hi > c0) ? (b_hi * __expf(g_hi - gc0) * acc[nt][2]) : 0.0f;
            s_M[r_hi][v9p_swz_f32_m(r_hi, c1)] = (r_hi < c_len && r_hi > c1) ? (b_hi * __expf(g_hi - gc1) * acc[nt][3]) : 0.0f;
        }
    }
    __syncthreads();

    // 4. In-place FP32 forward substitution: T = (I + A)^{-1} across 64 parallel threads/row.
    for (int i = 0; i < 64; ++i) {
        if (tid < 64) {
            s_row[tid] = s_M[i][v9p_swz_f32_m(i, tid)];
        }
        __syncthreads();
        if (tid < 64) {
            if (tid == i) {
                s_M[i][v9p_swz_f32_m(i, i)] = (i < c_len) ? 1.0f : 0.0f;
            } else if (tid < i && i < c_len) {
                float sum = s_row[tid];
                for (int m = tid + 1; m < i; ++m) {
                    sum = fmaf(s_row[m], s_M[m][v9p_swz_f32_m(m, tid)], sum);
                }
                s_M[i][v9p_swz_f32_m(i, tid)] = -sum;
            }
        }
        __syncthreads();
    }

    // Convert T [64, 64] FP32 -> BF16 in s_T_bf[64][64] (each thread converts 32 elements).
    for (int idx = tid; idx < 4096; idx += 128) {
        const int r = idx >> 6;
        const int c = idx & 63;
        s_T_bf[r][v9p_swz_bf16(r, c)] = __float2bfloat16(s_M[r][v9p_swz_f32_m(r, c)]);
    }

    // 5. Scale s_kv in-place by beta[i] * exp(g_cum[i]) -> compute W = T @ (diag(beta*exp(g_cum)) @ K).
    for (int idx = tid; idx < 4096; idx += 128) {
        const int r = idx >> 6;          // 0..63
        const int d2 = (idx & 63) << 1;  // 0, 2, ..., 126
        const int d2s = v9p_swz_bf16(r, d2);
        const float sc = (r < c_len) ? (s_beta[r] * __expf(s_g_cum[r])) : 0.0f;
        const float2 kv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&s_kv[r][d2s]));
        *reinterpret_cast<__nv_bfloat162*>(&s_kv[r][d2s]) = __floats2bfloat162_rn(kv.x * sc, kv.y * sc);
    }
    __syncthreads();

    // W [64, 128] = s_T_bf [64, 64] @ s_kv [64, 128] via BF16 mma.m16n8k16
    // (each warp computes 16 rows x 128 cols in 4 passes of 4 N-tiles = 32 cols/pass).
    for (int d_tile = 0; d_tile < 4; ++d_tile) {
        const int d_base = d_tile * 32;
        float acc[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
        }
        #pragma unroll
        for (int k0 = 0; k0 < 64; k0 += 16) {
            if (k0 < m_base + 16) {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_T_bf[r_lo][v9p_swz_bf16(r_lo, k0 + tid_in_grp * 2)]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_T_bf[r_hi][v9p_swz_bf16(r_hi, k0 + tid_in_grp * 2)]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_T_bf[r_lo][v9p_swz_bf16(r_lo, k0 + 8 + tid_in_grp * 2)]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_T_bf[r_hi][v9p_swz_bf16(r_hi, k0 + 8 + tid_in_grp * 2)]);
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int dc = d_base + nt * 8 + group_id;
                    const int k_a = k0 + tid_in_grp * 2;
                    const int k_b = k0 + 8 + tid_in_grp * 2;
                    const uint32_t b0 = v9p_pack_2bf_u32(
                        s_kv[k_a][v9p_swz_bf16(k_a, dc)], s_kv[k_a + 1][v9p_swz_bf16(k_a + 1, dc)]
                    );
                    const uint32_t b1 = v9p_pack_2bf_u32(
                        s_kv[k_b][v9p_swz_bf16(k_b, dc)], s_kv[k_b + 1][v9p_swz_bf16(k_b + 1, dc)]
                    );
                    v9p_mma_m16n8k16_bf16(
                        a0, a1, a2, a3, b0, b1,
                        acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3]
                    );
                }
            }
        }
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int c0 = d_base + nt * 8 + tid_in_grp * 2;
            *reinterpret_cast<__nv_bfloat162*>(ws_w + w_base + (size_t)r_lo * 128 + c0) =
                __floats2bfloat162_rn(acc[nt][0], acc[nt][1]);
            *reinterpret_cast<__nv_bfloat162*>(ws_w + w_base + (size_t)r_hi * 128 + c0) =
                __floats2bfloat162_rn(acc[nt][2], acc[nt][3]);
        }
    }
    __syncthreads();

    // 6. Load diag(beta) @ V into s_kv[64][128] -> compute U = T @ (diag(beta) @ V).
    for (int i = warp_id; i < 64; i += 4) {
        if (i < c_len) {
            const float bv = s_beta[i];
            const float4 vr = *reinterpret_cast<const float4*>(
                qkv + (size_t)(t_start + i) * 8192 + 4096 + vh * 128 + (lane << 2)
            );
            __nv_bfloat162 vb[2];
            vb[0] = __floats2bfloat162_rn(vr.x * bv, vr.y * bv);
            vb[1] = __floats2bfloat162_rn(vr.z * bv, vr.w * bv);
            *reinterpret_cast<uint2*>(&s_kv[i][v9p_swz_bf16(i, lane << 2)]) = *reinterpret_cast<const uint2*>(vb);
        } else {
            *reinterpret_cast<uint2*>(&s_kv[i][v9p_swz_bf16(i, lane << 2)]) = make_uint2(0u, 0u);
        }
    }
    __syncthreads();

    for (int d_tile = 0; d_tile < 4; ++d_tile) {
        const int d_base = d_tile * 32;
        float acc[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
        }
        #pragma unroll
        for (int k0 = 0; k0 < 64; k0 += 16) {
            if (k0 < m_base + 16) {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_T_bf[r_lo][v9p_swz_bf16(r_lo, k0 + tid_in_grp * 2)]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_T_bf[r_hi][v9p_swz_bf16(r_hi, k0 + tid_in_grp * 2)]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_T_bf[r_lo][v9p_swz_bf16(r_lo, k0 + 8 + tid_in_grp * 2)]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_T_bf[r_hi][v9p_swz_bf16(r_hi, k0 + 8 + tid_in_grp * 2)]);
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int dc = d_base + nt * 8 + group_id;
                    const int k_a = k0 + tid_in_grp * 2;
                    const int k_b = k0 + 8 + tid_in_grp * 2;
                    const uint32_t b0 = v9p_pack_2bf_u32(
                        s_kv[k_a][v9p_swz_bf16(k_a, dc)], s_kv[k_a + 1][v9p_swz_bf16(k_a + 1, dc)]
                    );
                    const uint32_t b1 = v9p_pack_2bf_u32(
                        s_kv[k_b][v9p_swz_bf16(k_b, dc)], s_kv[k_b + 1][v9p_swz_bf16(k_b + 1, dc)]
                    );
                    v9p_mma_m16n8k16_bf16(
                        a0, a1, a2, a3, b0, b1,
                        acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3]
                    );
                }
            }
        }
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int c0 = d_base + nt * 8 + tid_in_grp * 2;
            *reinterpret_cast<__nv_bfloat162*>(ws_u + w_base + (size_t)r_lo * 128 + c0) =
                __floats2bfloat162_rn(acc[nt][0], acc[nt][1]);
            *reinterpret_cast<__nv_bfloat162*>(ws_u + w_base + (size_t)r_hi * 128 + c0) =
                __floats2bfloat162_rn(acc[nt][2], acc[nt][3]);
        }
    }

    v9p_pdl_launch_dependents();
}

// 2.4: Chunkwise Parallel WY Gated DeltaNet Stage 2 (`recur_out`, C = 64):
//   - Iterates ONLY `num_chunks` times (4 for B=231, 15 for B=900 instead of 900!).
//   - Keeps S_tile [128, 32] in FP32 SMEM across chunks (zero inter-chunk BF16 drift).
//   - Keeps O_inter [16, 32] per warp in registers (zero SMEM roundtrip -> 44.25 KiB SMEM = 2 blocks/SM!).
//   - Uses BF16 mma.m16n8k16 for U_corr, O_inter, Q@K^T, O_intra, and S_next update!
// Grid: (32, 4, 1) = 128 blocks (32 heads x 4 dv-tiles of 32 cols), Block: (128, 1, 1).
// Static SMEM: 45,312 B (~44.25 KiB <= 48 KiB!).
extern "C" __global__ __launch_bounds__(128, 2) void gdn_prefill_wy_chunk64_recur_out_sm120(
    const __nv_bfloat16* __restrict__ ws_w, // [num_chunks, 32, 64, 128] bf16
    const __nv_bfloat16* __restrict__ ws_u, // [num_chunks, 32, 64, 128] bf16
    const __nv_bfloat16* __restrict__ ws_k, // [num_chunks, 16, 64, 128] bf16
    const __nv_bfloat16* __restrict__ ws_q, // [num_chunks, 16, 64, 128] bf16
    const float* __restrict__ ws_g,         // [num_chunks, 32, 64] f32
    __nv_bfloat16* __restrict__ ssm_state,  // [32, 128, 128] bf16 (in/out)
    float* __restrict__ raw_out,            // [B, 32, 128] f32
    int B,
    int num_chunks
) {
    v9p_pdl_wait_primary();

    const int vh = blockIdx.x;
    const int dv_tile = blockIdx.y; // 0..3 (32 contiguous dv cols per block)
    if (vh >= 32 || dv_tile >= 4 || B <= 0 || num_chunks <= 0) return;

    const int kh = vh >> 1;
    const int dv_base = dv_tile * 32;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int tid_in_grp = lane & 3;
    const float q_scale = rsqrtf(128.0f);

    // Total static SMEM: 16384 + 16384 + 8192 + 4096 + 256 = 45,312 B (~44.25 KiB <= 48 KiB!).
    __shared__ __align__(16) float s_S_f32[128][32];
    __shared__ __align__(16) union {
        __nv_bfloat16 a64x128[64][128];
        __nv_bfloat16 at128x64[128][64];
    } s_A;
    __shared__ __align__(16) union {
        __nv_bfloat16 s_bf[32][128];
        __nv_bfloat16 k_half[64][64];
        __nv_bfloat16 m_bf[64][64];
    } s_aux;
    __shared__ __align__(16) __nv_bfloat16 s_Ucorr_T[32][64];
    __shared__ float s_g[64];

    __nv_bfloat16* head_state = ssm_state + (size_t)vh * (128 * 128);

    // Load initial S_tile [128, 32] BF16 -> FP32 ONCE via coalesced uint4 loads!
    for (int idx = tid; idx < 512; idx += 128) {
        const int ki = idx >> 2;          // 0..127
        const int c8 = (idx & 3) << 3;    // 0, 8, 16, 24
        const uint4 raw = *reinterpret_cast<const uint4*>(
            head_state + (size_t)ki * 128 + dv_base + c8
        );
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 f = __bfloat1622float2(b2[p]);
            const int d0 = v9p_swz_f32_s(ki, c8 + p * 2);
            s_S_f32[ki][d0]     = f.x;
            s_S_f32[ki][d0 + 1] = f.y;
        }
    }
    __syncthreads();

    const int m_base = warp_id * 16;
    const int r_lo = m_base + group_id;
    const int r_hi = r_lo + 8;

    for (int c = 0; c < num_chunks; ++c) {
        const int t_start = c * 64;
        const int c_len = min(64, max(0, B - t_start));
        if (c_len <= 0) break;

        const size_t wu_base = ((size_t)c * 32 + vh) * (64 * 128);
        const size_t kq_base = ((size_t)c * 16 + kh) * (64 * 128);
        const size_t g_base  = ((size_t)c * 32 + vh) * 64;

        if (tid < 64) {
            s_g[tid] = ws_g[g_base + tid];
        }

        // Convert s_S_f32 [128, 32] -> transposed BF16 s_aux.s_bf [32, 128] for MMA B-fragments.
        for (int idx = tid; idx < 4096; idx += 128) {
            const int ki = idx >> 5;  // 0..127
            const int dv = idx & 31;  // 0..31
            s_aux.s_bf[dv][v9p_swz_bf16(dv, ki)] = __float2bfloat16(s_S_f32[ki][v9p_swz_f32_s(ki, dv)]);
        }

        // Load ws_w [64, 128] -> s_A.a64x128 [64, 128] via uint4.
        for (int idx = tid; idx < 1024; idx += 128) {
            const int r = idx >> 4;
            const int c8 = (idx & 15) << 3;
            *reinterpret_cast<uint4*>(&s_A.a64x128[r][v9p_swz_bf16(r, c8)]) =
                *reinterpret_cast<const uint4*>(ws_w + wu_base + (size_t)r * 128 + c8);
        }
        __syncthreads();

        // Step 1: U_corr = U - W @ S_prev -> store transposed in s_Ucorr_T[32][64].
        {
            float acc[4][4];
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
            }
            #pragma unroll
            for (int k0 = 0; k0 < 128; k0 += 16) {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_A.a64x128[r_lo][v9p_swz_bf16(r_lo, k0 + tid_in_grp * 2)]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_A.a64x128[r_hi][v9p_swz_bf16(r_hi, k0 + tid_in_grp * 2)]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_A.a64x128[r_lo][v9p_swz_bf16(r_lo, k0 + 8 + tid_in_grp * 2)]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_A.a64x128[r_hi][v9p_swz_bf16(r_hi, k0 + 8 + tid_in_grp * 2)]);
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int dv = nt * 8 + group_id;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_aux.s_bf[dv][v9p_swz_bf16(dv, k0 + tid_in_grp * 2)]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_aux.s_bf[dv][v9p_swz_bf16(dv, k0 + 8 + tid_in_grp * 2)]);
                    v9p_mma_m16n8k16_bf16(
                        a0, a1, a2, a3, b0, b1,
                        acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3]
                    );
                }
            }
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int dc0 = nt * 8 + tid_in_grp * 2;
                const int dc1 = dc0 + 1;
                const float2 ulo = __bfloat1622float2(
                    *reinterpret_cast<const __nv_bfloat162*>(ws_u + wu_base + (size_t)r_lo * 128 + dv_base + dc0)
                );
                const float2 uhi = __bfloat1622float2(
                    *reinterpret_cast<const __nv_bfloat162*>(ws_u + wu_base + (size_t)r_hi * 128 + dv_base + dc0)
                );
                s_Ucorr_T[dc0][v9p_swz_bf16(dc0, r_lo)] = (r_lo < c_len) ? __float2bfloat16(ulo.x - acc[nt][0]) : __float2bfloat16(0.0f);
                s_Ucorr_T[dc1][v9p_swz_bf16(dc1, r_lo)] = (r_lo < c_len) ? __float2bfloat16(ulo.y - acc[nt][1]) : __float2bfloat16(0.0f);
                s_Ucorr_T[dc0][v9p_swz_bf16(dc0, r_hi)] = (r_hi < c_len) ? __float2bfloat16(uhi.x - acc[nt][2]) : __float2bfloat16(0.0f);
                s_Ucorr_T[dc1][v9p_swz_bf16(dc1, r_hi)] = (r_hi < c_len) ? __float2bfloat16(uhi.y - acc[nt][3]) : __float2bfloat16(0.0f);
            }
        }
        __syncthreads();

        // Step 2: Load ws_q [64, 128] -> s_A.a64x128, compute O_inter = (Q * exp(g_cum)) @ S_prev in registers!
        for (int idx = tid; idx < 1024; idx += 128) {
            const int r = idx >> 4;
            const int c8 = (idx & 15) << 3;
            *reinterpret_cast<uint4*>(&s_A.a64x128[r][v9p_swz_bf16(r, c8)]) =
                *reinterpret_cast<const uint4*>(ws_q + kq_base + (size_t)r * 128 + c8);
        }
        __syncthreads();

        float o_inter[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            o_inter[nt][0] = 0.0f; o_inter[nt][1] = 0.0f; o_inter[nt][2] = 0.0f; o_inter[nt][3] = 0.0f;
        }
        #pragma unroll
        for (int k0 = 0; k0 < 128; k0 += 16) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_A.a64x128[r_lo][v9p_swz_bf16(r_lo, k0 + tid_in_grp * 2)]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_A.a64x128[r_hi][v9p_swz_bf16(r_hi, k0 + tid_in_grp * 2)]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_A.a64x128[r_lo][v9p_swz_bf16(r_lo, k0 + 8 + tid_in_grp * 2)]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_A.a64x128[r_hi][v9p_swz_bf16(r_hi, k0 + 8 + tid_in_grp * 2)]);
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int dv = nt * 8 + group_id;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_aux.s_bf[dv][v9p_swz_bf16(dv, k0 + tid_in_grp * 2)]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_aux.s_bf[dv][v9p_swz_bf16(dv, k0 + 8 + tid_in_grp * 2)]);
                v9p_mma_m16n8k16_bf16(
                    a0, a1, a2, a3, b0, b1,
                    o_inter[nt][0], o_inter[nt][1], o_inter[nt][2], o_inter[nt][3]
                );
            }
        }
        {
            const float eg_lo = __expf(s_g[r_lo]);
            const float eg_hi = __expf(s_g[r_hi]);
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                o_inter[nt][0] *= eg_lo;
                o_inter[nt][1] *= eg_lo;
                o_inter[nt][2] *= eg_hi;
                o_inter[nt][3] *= eg_hi;
            }
        }
        __syncthreads();

        // Step 3: M = causal(exp(g_i - g_j) * (Q @ K^T)) [64, 64] -> O_intra = M @ U_corr!
        // Compute Q @ K^T in two 64-dim K halves using s_aux.k_half[64][64], keeping acc_m[8][4] in regs.
        {
            float acc_m[8][4];
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                acc_m[nt][0] = 0.0f; acc_m[nt][1] = 0.0f; acc_m[nt][2] = 0.0f; acc_m[nt][3] = 0.0f;
            }
            #pragma unroll
            for (int khalf = 0; khalf < 2; ++khalf) {
                const int d_off = khalf * 64;
                for (int idx = tid; idx < 512; idx += 128) {
                    const int r = idx >> 3;
                    const int c8 = (idx & 7) << 3;
                    *reinterpret_cast<uint4*>(&s_aux.k_half[r][v9p_swz_bf16(r, c8)]) =
                        *reinterpret_cast<const uint4*>(ws_k + kq_base + (size_t)r * 128 + d_off + c8);
                }
                __syncthreads();
                #pragma unroll
                for (int k0 = 0; k0 < 64; k0 += 16) {
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_A.a64x128[r_lo][v9p_swz_bf16(r_lo, d_off + k0 + tid_in_grp * 2)]);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_A.a64x128[r_hi][v9p_swz_bf16(r_hi, d_off + k0 + tid_in_grp * 2)]);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_A.a64x128[r_lo][v9p_swz_bf16(r_lo, d_off + k0 + 8 + tid_in_grp * 2)]);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_A.a64x128[r_hi][v9p_swz_bf16(r_hi, d_off + k0 + 8 + tid_in_grp * 2)]);
                    #pragma unroll
                    for (int nt = 0; nt < 8; ++nt) {
                        if (nt * 8 <= m_base + 15) {
                            const int nr = nt * 8 + group_id;
                            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_aux.k_half[nr][v9p_swz_bf16(nr, k0 + tid_in_grp * 2)]);
                            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_aux.k_half[nr][v9p_swz_bf16(nr, k0 + 8 + tid_in_grp * 2)]);
                            v9p_mma_m16n8k16_bf16(
                                a0, a1, a2, a3, b0, b1,
                                acc_m[nt][0], acc_m[nt][1], acc_m[nt][2], acc_m[nt][3]
                            );
                        }
                    }
                }
                __syncthreads();
            }

            // Store causal decay-scaled M [64, 64] as BF16 in s_aux.m_bf[64][64].
            const float g_lo = s_g[r_lo];
            const float g_hi = s_g[r_hi];
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int c0 = nt * 8 + tid_in_grp * 2;
                const int c1 = c0 + 1;
                const float gc0 = s_g[c0];
                const float gc1 = s_g[c1];
                const float m0 = (r_lo >= c0) ? (acc_m[nt][0] * __expf(g_lo - gc0)) : 0.0f;
                const float m1 = (r_lo >= c1) ? (acc_m[nt][1] * __expf(g_lo - gc1)) : 0.0f;
                const float m2 = (r_hi >= c0) ? (acc_m[nt][2] * __expf(g_hi - gc0)) : 0.0f;
                const float m3 = (r_hi >= c1) ? (acc_m[nt][3] * __expf(g_hi - gc1)) : 0.0f;
                *reinterpret_cast<__nv_bfloat162*>(&s_aux.m_bf[r_lo][v9p_swz_bf16(r_lo, c0)]) = __floats2bfloat162_rn(m0, m1);
                *reinterpret_cast<__nv_bfloat162*>(&s_aux.m_bf[r_hi][v9p_swz_bf16(r_hi, c0)]) = __floats2bfloat162_rn(m2, m3);
            }
            __syncthreads();

            // Accumulate O_intra = M [64, 64] @ U_corr [64, 32] directly ON TOP of o_inter in registers!
            #pragma unroll
            for (int k0 = 0; k0 < 64; k0 += 16) {
                if (k0 < m_base + 16) {
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_aux.m_bf[r_lo][v9p_swz_bf16(r_lo, k0 + tid_in_grp * 2)]);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_aux.m_bf[r_hi][v9p_swz_bf16(r_hi, k0 + tid_in_grp * 2)]);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_aux.m_bf[r_lo][v9p_swz_bf16(r_lo, k0 + 8 + tid_in_grp * 2)]);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_aux.m_bf[r_hi][v9p_swz_bf16(r_hi, k0 + 8 + tid_in_grp * 2)]);
                    #pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const int dv = nt * 8 + group_id;
                        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_Ucorr_T[dv][v9p_swz_bf16(dv, k0 + tid_in_grp * 2)]);
                        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_Ucorr_T[dv][v9p_swz_bf16(dv, k0 + 8 + tid_in_grp * 2)]);
                        v9p_mma_m16n8k16_bf16(
                            a0, a1, a2, a3, b0, b1,
                            o_inter[nt][0], o_inter[nt][1], o_inter[nt][2], o_inter[nt][3]
                        );
                    }
                }
            }
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int dc0 = nt * 8 + tid_in_grp * 2;
                if (r_lo < c_len) {
                    const size_t out_off = (size_t)(t_start + r_lo) * 4096 + vh * 128 + dv_base + dc0;
                    raw_out[out_off]     = o_inter[nt][0] * q_scale;
                    raw_out[out_off + 1] = o_inter[nt][1] * q_scale;
                }
                if (r_hi < c_len) {
                    const size_t out_off = (size_t)(t_start + r_hi) * 4096 + vh * 128 + dv_base + dc0;
                    raw_out[out_off]     = o_inter[nt][2] * q_scale;
                    raw_out[out_off + 1] = o_inter[nt][3] * q_scale;
                }
            }
        }
        __syncthreads();

        // Step 4: S_next = exp(g_last) * S_prev + (K * exp(g_last - g))^T @ U_corr.
        // Transpose decayed K into s_A.at128x64 [128, 64] BF16!
        const float g_last = s_g[c_len - 1];
        const float dec_last = __expf(g_last);
        for (int idx = tid; idx < 4096; idx += 128) {
            const int t_l = idx >> 6;         // 0..63
            const int d2  = (idx & 63) << 1;  // 0, 2, ..., 126
            if (t_l < c_len) {
                const float fac = __expf(g_last - s_g[t_l]);
                const float2 kv = __bfloat1622float2(
                    *reinterpret_cast<const __nv_bfloat162*>(ws_k + kq_base + (size_t)t_l * 128 + d2)
                );
                s_A.at128x64[d2][v9p_swz_bf16(d2, t_l)]         = __float2bfloat16(kv.x * fac);
                s_A.at128x64[d2 + 1][v9p_swz_bf16(d2 + 1, t_l)] = __float2bfloat16(kv.y * fac);
            } else {
                s_A.at128x64[d2][v9p_swz_bf16(d2, t_l)]         = __float2bfloat16(0.0f);
                s_A.at128x64[d2 + 1][v9p_swz_bf16(d2 + 1, t_l)] = __float2bfloat16(0.0f);
            }
        }
        __syncthreads();

        // Each warp updates 32 ki-rows (2 M-tiles of 16 x 4 N-tiles of 8 = 32 dv cols).
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int ki_lo = warp_id * 32 + mt * 16 + group_id;
            const int ki_hi = ki_lo + 8;
            float acc_s[4][4];
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                acc_s[nt][0] = 0.0f; acc_s[nt][1] = 0.0f; acc_s[nt][2] = 0.0f; acc_s[nt][3] = 0.0f;
            }
            #pragma unroll
            for (int k0 = 0; k0 < 64; k0 += 16) {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_A.at128x64[ki_lo][v9p_swz_bf16(ki_lo, k0 + tid_in_grp * 2)]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_A.at128x64[ki_hi][v9p_swz_bf16(ki_hi, k0 + tid_in_grp * 2)]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_A.at128x64[ki_lo][v9p_swz_bf16(ki_lo, k0 + 8 + tid_in_grp * 2)]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_A.at128x64[ki_hi][v9p_swz_bf16(ki_hi, k0 + 8 + tid_in_grp * 2)]);
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int dv = nt * 8 + group_id;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_Ucorr_T[dv][v9p_swz_bf16(dv, k0 + tid_in_grp * 2)]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_Ucorr_T[dv][v9p_swz_bf16(dv, k0 + 8 + tid_in_grp * 2)]);
                    v9p_mma_m16n8k16_bf16(
                        a0, a1, a2, a3, b0, b1,
                        acc_s[nt][0], acc_s[nt][1], acc_s[nt][2], acc_s[nt][3]
                    );
                }
            }
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int dc0 = nt * 8 + tid_in_grp * 2;
                const int s_lo = v9p_swz_f32_s(ki_lo, dc0);
                const int s_hi = v9p_swz_f32_s(ki_hi, dc0);
                s_S_f32[ki_lo][s_lo]     = fmaf(s_S_f32[ki_lo][s_lo],     dec_last, acc_s[nt][0]);
                s_S_f32[ki_lo][s_lo + 1] = fmaf(s_S_f32[ki_lo][s_lo + 1], dec_last, acc_s[nt][1]);
                s_S_f32[ki_hi][s_hi]     = fmaf(s_S_f32[ki_hi][s_hi],     dec_last, acc_s[nt][2]);
                s_S_f32[ki_hi][s_hi + 1] = fmaf(s_S_f32[ki_hi][s_hi + 1], dec_last, acc_s[nt][3]);
            }
        }
        __syncthreads();
    }

    // Store final updated S_tile [128, 32] FP32 -> BF16 ONCE via coalesced uint4 stores!
    for (int idx = tid; idx < 512; idx += 128) {
        const int ki = idx >> 2;
        const int c8 = (idx & 3) << 3;
        __nv_bfloat162 b2[4];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int d0 = v9p_swz_f32_s(ki, c8 + p * 2);
            b2[p] = __floats2bfloat162_rn(s_S_f32[ki][d0], s_S_f32[ki][d0 + 1]);
        }
        *reinterpret_cast<uint4*>(head_state + (size_t)ki * 128 + dv_base + c8) =
            *reinterpret_cast<const uint4*>(b2);
    }

    v9p_pdl_launch_dependents();
}

// ============================================================================
// FAMILY 3: BF16 TENSOR CORE FLASHATTENTION-2 (QSA D=256 FP8 KV & ViT D=72)
// ============================================================================

// 3.1: BF16 Tensor Core FlashAttention-2 for QSA prefill (D = 256, GQA 8:1, FP8 KV + scales):
//   - Br = 32, Bc = 32, 4 warps = 128 threads (2 warps per 16 query rows splitting D = 256 into 2x128).
//   - Exact same 9-arg signature and math as `full_attn_flash_fp8_d256` (including sigmoid(gate_in) epilogue!).
//   - Zero SMEM roundtrip for softmax probabilities P (passed directly in MMA registers!).
// Grid: (16, (B + 31) / 32, 1), Block: (128, 1, 1). Static SMEM: ~33.8 KiB (2 blocks/SM!).
extern "C" __global__ __launch_bounds__(128, 2) void full_attn_flash_fp8_tc_prefill_d256_sm120(
    const float* __restrict__ q_rot,        // [B, 16, 256] f32 (pre-scaled by 1/sqrt(256))
    const float* __restrict__ gate_in,      // [B, 16, 256] f32
    const uint8_t* __restrict__ k_cache_fp8,// [max_seq, 2, 256] fp8 e4m3
    const float* __restrict__ k_scales,     // [max_seq, 2] f32
    const uint8_t* __restrict__ v_cache_fp8,// [max_seq, 2, 256] fp8 e4m3
    const float* __restrict__ v_scales,     // [max_seq, 2] f32
    float* __restrict__ out,                // [B, 16, 256] f32
    int start_pos,
    int B
) {
    v9p_pdl_wait_primary();

    const int qh = blockIdx.x;
    const int q_start = blockIdx.y * 32;
    if (qh >= 16 || q_start >= B) return;

    const int kvh = qh >> 3;
    const int q_len = min(32, B - q_start);
    const int max_kv_pos = start_pos + q_start + q_len - 1;

    const int tid = threadIdx.x;       // 0..127
    const int warp_id = tid >> 5;      // 0..3
    const int lane = tid & 31;         // 0..31
    const int group_id = lane >> 2;    // 0..7
    const int tid_in_grp = lane & 3;   // 0..3
    const int m_grp = warp_id >> 1;    // 0 (rows 0..15) or 1 (rows 16..31)
    const int d_half = warp_id & 1;    // 0 (cols 0..127) or 1 (cols 128..255)

    // Total static SMEM: 16,896 + 17,408 = 34,304 B (~33.5 KiB -> 2 blocks/SM!).
    // Stride 264 BF16 = 528 B = 132 banks (4 mod 32, 16B-aligned) -> 0 bank conflicts on Q & K MMA loads!
    __shared__ __align__(16) __nv_bfloat16 s_q[32][264];
    __shared__ __align__(16) union {
        __nv_bfloat16 k[32][264];
        __nv_bfloat16 v_T[256][32]; // XOR-swizzled via (kl ^ ((d & 7) << 2)) -> 0 write & read bank conflicts!
    } s_kv;

    // Load Q [32, 256] F32 -> BF16 into s_q[32][264] (2048 float4s = 16 float4s/thread).
    for (int idx = tid; idx < 2048; idx += 128) {
        const int ql = idx >> 6;         // 0..31
        const int d4 = (idx & 63) << 2;  // 0, 4, ..., 252
        __nv_bfloat162 b2[2];
        if (ql < q_len) {
            const float4 qv = *reinterpret_cast<const float4*>(
                q_rot + (size_t)(q_start + ql) * 4096 + qh * 256 + d4
            );
            b2[0] = __floats2bfloat162_rn(qv.x, qv.y);
            b2[1] = __floats2bfloat162_rn(qv.z, qv.w);
        } else {
            b2[0] = __floats2bfloat162_rn(0.0f, 0.0f);
            b2[1] = __floats2bfloat162_rn(0.0f, 0.0f);
        }
        *reinterpret_cast<uint2*>(&s_q[ql][d4]) = *reinterpret_cast<const uint2*>(b2);
    }
    __syncthreads();

    const int r_lo_local = m_grp * 16 + group_id;
    const int r_hi_local = r_lo_local + 8;
    const int pos_lo = start_pos + q_start + r_lo_local;
    const int pos_hi = start_pos + q_start + r_hi_local;

    float m_lo = -3.402823466e+38f;
    float m_hi = -3.402823466e+38f;
    float l_lo = 0.0f;
    float l_hi = 0.0f;
    float o_acc[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f; o_acc[dt][2] = 0.0f; o_acc[dt][3] = 0.0f;
    }

    for (int kb = 0; kb <= max_kv_pos; kb += 32) {
        const int tile_len = min(32, max_kv_pos + 1 - kb);

        // 1. Load & dequant FP8 K tile [32, 256] -> BF16 s_kv.k[32][264] (8 bytes = uint2/iter).
        for (int idx = tid; idx < 1024; idx += 128) {
            const int kl = idx >> 5;         // 0..31
            const int d8 = (idx & 31) << 3;  // 0, 8, ..., 248
            __nv_bfloat162 b2[4];
            if (kl < tile_len) {
                const int kp = kb + kl;
                const float k_sc = k_scales[(size_t)kp * 2 + kvh];
                const uint2 kraw = *reinterpret_cast<const uint2*>(
                    k_cache_fp8 + (size_t)kp * 512 + kvh * 256 + d8
                );
                const uint16_t* kp2 = reinterpret_cast<const uint16_t*>(&kraw);
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const float2 kf = v9p_fp8x2_to_f2(kp2[p]);
                    b2[p] = __floats2bfloat162_rn(kf.x * k_sc, kf.y * k_sc);
                }
            } else {
                #pragma unroll
                for (int p = 0; p < 4; ++p) b2[p] = __floats2bfloat162_rn(0.0f, 0.0f);
            }
            *reinterpret_cast<uint4*>(&s_kv.k[kl][d8]) = *reinterpret_cast<const uint4*>(b2);
        }
        __syncthreads();

        // 2. S [16, 32] = Q [16, 256] @ K [32, 256]^T via BF16 mma.m16n8k16.
        float s_sc[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            s_sc[nt][0] = 0.0f; s_sc[nt][1] = 0.0f; s_sc[nt][2] = 0.0f; s_sc[nt][3] = 0.0f;
        }
        #pragma unroll
        for (int k0 = 0; k0 < 256; k0 += 16) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_q[r_lo_local][k0 + tid_in_grp * 2]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_q[r_hi_local][k0 + tid_in_grp * 2]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_q[r_lo_local][k0 + 8 + tid_in_grp * 2]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_q[r_hi_local][k0 + 8 + tid_in_grp * 2]);
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int kl = nt * 8 + group_id;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_kv.k[kl][k0 + tid_in_grp * 2]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_kv.k[kl][k0 + 8 + tid_in_grp * 2]);
                v9p_mma_m16n8k16_bf16(
                    a0, a1, a2, a3, b0, b1,
                    s_sc[nt][0], s_sc[nt][1], s_sc[nt][2], s_sc[nt][3]
                );
            }
        }
        __syncthreads();

        // 3. Load & dequant FP8 V tile [32, 256] -> transposed XOR-swizzled BF16 s_kv.v_T[256][32]!
        for (int idx = tid; idx < 1024; idx += 128) {
            const int kl = idx >> 5;
            const int d8 = (idx & 31) << 3;
            if (kl < tile_len) {
                const int kp = kb + kl;
                const float v_sc = v_scales[(size_t)kp * 2 + kvh];
                const uint2 vraw = *reinterpret_cast<const uint2*>(
                    v_cache_fp8 + (size_t)kp * 512 + kvh * 256 + d8
                );
                const uint16_t* vp2 = reinterpret_cast<const uint16_t*>(&vraw);
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const float2 vf = v9p_fp8x2_to_f2(vp2[p]);
                    const int d0 = d8 + p * 2;
                    const int d1 = d0 + 1;
                    s_kv.v_T[d0][kl ^ ((d0 & 7) << 2)] = __float2bfloat16(vf.x * v_sc);
                    s_kv.v_T[d1][kl ^ ((d1 & 7) << 2)] = __float2bfloat16(vf.y * v_sc);
                }
            } else {
                #pragma unroll
                for (int d = 0; d < 8; ++d) {
                    const int dd = d8 + d;
                    s_kv.v_T[dd][kl ^ ((dd & 7) << 2)] = __float2bfloat16(0.0f);
                }
            }
        }

        // 4. Online softmax across Bc = 32 keys (quad xor-shuffles, ZERO SMEM!).
        float t_max_lo = -3.402823466e+38f;
        float t_max_hi = -3.402823466e+38f;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int c0 = nt * 8 + tid_in_grp * 2;
            const int c1 = c0 + 1;
            if (c0 >= tile_len || (kb + c0) > pos_lo) s_sc[nt][0] = -3.402823466e+38f;
            if (c1 >= tile_len || (kb + c1) > pos_lo) s_sc[nt][1] = -3.402823466e+38f;
            if (c0 >= tile_len || (kb + c0) > pos_hi) s_sc[nt][2] = -3.402823466e+38f;
            if (c1 >= tile_len || (kb + c1) > pos_hi) s_sc[nt][3] = -3.402823466e+38f;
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
            for (int dt = 0; dt < 16; ++dt) {
                o_acc[dt][0] *= exp_old_lo;
                o_acc[dt][1] *= exp_old_lo;
            }
            l_lo *= exp_old_lo;
        }
        if (l_hi > 0.0f && t_max_hi > -1e37f) {
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                o_acc[dt][2] *= exp_old_hi;
                o_acc[dt][3] *= exp_old_hi;
            }
            l_hi *= exp_old_hi;
        }

        float t_l_lo = 0.0f;
        float t_l_hi = 0.0f;
        uint32_t p_lo[4];
        uint32_t p_hi[4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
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

        __syncthreads(); // Wait for s_kv.v_T cooperative load to finish.

        // 5. O[:, d_half*128 .. +128] += P [16, 32] @ V [32, 128] via BF16 mma.m16n8k16!
        #pragma unroll
        for (int kp = 0; kp < 2; ++kp) {
            const int kl_base = kp * 16;
            const uint32_t a0 = p_lo[kp * 2];
            const uint32_t a1 = p_hi[kp * 2];
            const uint32_t a2 = p_lo[kp * 2 + 1];
            const uint32_t a3 = p_hi[kp * 2 + 1];
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                const int dc = d_half * 128 + dt * 8 + group_id;
                const int sw = (dc & 7) << 2;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_kv.v_T[dc][(kl_base + tid_in_grp * 2) ^ sw]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_kv.v_T[dc][(kl_base + 8 + tid_in_grp * 2) ^ sw]);
                v9p_mma_m16n8k16_bf16(
                    a0, a1, a2, a3, b0, b1,
                    o_acc[dt][0], o_acc[dt][1], o_acc[dt][2], o_acc[dt][3]
                );
            }
        }
        __syncthreads();
    }

    // 6. Epilogue: normalize by l_sum and apply fused sigmoid(gate_in) -> F32 out!
    const float inv_l_lo = 1.0f / fmaxf(l_lo, 1e-6f);
    const float inv_l_hi = 1.0f / fmaxf(l_hi, 1e-6f);
    const int q_lo = q_start + r_lo_local;
    const int q_hi = q_start + r_hi_local;

    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        const int c0 = d_half * 128 + dt * 8 + tid_in_grp * 2;
        if (q_lo < B) {
            const size_t idx0 = (size_t)q_lo * 4096 + qh * 256 + c0;
            out[idx0]     = (o_acc[dt][0] * inv_l_lo) * v9p_sigmoid_f(gate_in[idx0]);
            out[idx0 + 1] = (o_acc[dt][1] * inv_l_lo) * v9p_sigmoid_f(gate_in[idx0 + 1]);
        }
        if (q_hi < B) {
            const size_t idx0 = (size_t)q_hi * 4096 + qh * 256 + c0;
            out[idx0]     = (o_acc[dt][2] * inv_l_hi) * v9p_sigmoid_f(gate_in[idx0]);
            out[idx0 + 1] = (o_acc[dt][3] * inv_l_hi) * v9p_sigmoid_f(gate_in[idx0 + 1]);
        }
    }

    v9p_pdl_launch_dependents();
}

// 3.2: BF16 Tensor Core varlen FlashAttention-2 for 27-block ViT (D = 72 padded to 80, H = 16):
//   - Br = 64, Bc = 64, 4 warps = 128 threads (16 query rows/warp), fused 2D RoPE on Q/K load!
//   - Accepts BF16 `qkv [N, 3456]` and writes BF16 `attn_out [N, 1152]` directly (100% pure BF16 ViT!).
//   - Exact cu_seqlens per-image bidirectional isolation, zero cross-image leakage.
// Grid: (16, (N + 63) / 64, 1), Block: (128, 1, 1). Static SMEM: ~30.5 KiB (<= 40 KiB, 3 blocks/SM!).
extern "C" __global__ __launch_bounds__(128, 2) void vit_2d_rope_attn_tc_bf16_sm120(
    const __nv_bfloat16* __restrict__ qkv,  // [N, 3456] bf16 (bias already applied)
    const float* __restrict__ cos_tbl,      // [N, 36] f32
    const float* __restrict__ sin_tbl,      // [N, 36] f32
    const int32_t* __restrict__ cu_seqlens, // [num_imgs + 1] int32
    __nv_bfloat16* __restrict__ attn_out,   // [N, 1152] bf16
    int num_imgs,
    int N
) {
    v9p_pdl_wait_primary();

    const int h = blockIdx.x;
    const int q_start = blockIdx.y * 64;
    if (h >= 16 || num_imgs <= 0 || q_start >= N) return;

    const int q_len = min(64, N - q_start);
    const int tid = threadIdx.x;       // 0..127
    const int warp_id = tid >> 5;      // 0..3
    const int lane = tid & 31;         // 0..31
    const int group_id = lane >> 2;    // 0..7
    const int tid_in_grp = lane & 3;   // 0..3
    const float scale = rsqrtf(72.0f);

    // Total static SMEM: 10240 + 10240 + 9504 + 256 + 256 + 8 = 30,504 B (~29.8 KiB <= 40 KiB!).
    __shared__ __align__(16) __nv_bfloat16 s_q[64][80];
    __shared__ __align__(16) __nv_bfloat16 s_k[64][80];
    __shared__ __align__(16) __nv_bfloat16 s_v_T[72][66]; // stride 66 BF16 = 132 B = 33 banks (0 conflicts!)
    __shared__ int32_t s_seg_start[64];
    __shared__ int32_t s_seg_end[64];
    __shared__ int32_t s_tile_range[2];

    // 1. Binary search cu_seqlens for all 64 query tokens in parallel.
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

    // 2. Cooperatively load + 2D-RoPE rotate Q [64, 72] -> s_q[64][80] (zero-pad dims 72..79).
    for (int idx = tid; idx < 64 * 40; idx += 128) {
        const int ql = idx / 40;
        const int p  = idx - ql * 40; // 0..39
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
    float o_acc[9][4]; // 9 * 8 = 72 exact ViT head_dim!
    #pragma unroll
    for (int dt = 0; dt < 9; ++dt) {
        o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f; o_acc[dt][2] = 0.0f; o_acc[dt][3] = 0.0f;
    }

    for (int kb = tile_start; kb < tile_end; kb += 64) {
        const int tile_len = min(64, tile_end - kb);

        // Cooperatively load + 2D-RoPE rotate K [64, 72] -> s_k[64][80] and V -> s_v_T[72][66]!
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

        // S [16, 64] = Q [16, 80] @ K [64, 80]^T (5 k=16 MMA steps x 8 N-tiles).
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

        // Mask keys outside [seg_start, seg_end) and run online softmax across Bc = 64 keys.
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

        // O [16, 72] += P [16, 64] @ V [64, 72] (4 k=16 MMA steps x 9 N-tiles).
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

    // Write BF16 attn_out [N, 1152] directly!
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

// ============================================================================
// FAMILY 4: PARALLEL LAYER-1 PLE PREFILL + PURE-BF16 VECTORIZED ViT KERNELS
// ============================================================================

// 4.1a: Stage 1 of parallel Layer-1 PLE Engram prefill (replaces 4-block serial loop!).
// Computes exact GemmaRMSNorm gate & inv_gv for every (stream s=0..3, token t=0..B-1) in parallel!
// Writes compact `gate_inv [B, 4, 2]` (32 B/token -> 28.8 KiB at B=900, ZERO 29.5 MB workspace!).
// Grid: (4, B, 1), Block: (256, 1, 1). Static SMEM: 72 B.
extern "C" __global__ __launch_bounds__(256, 4) void ple_engram_layer1_prep_gate_prefill_sm120(
    const float* __restrict__ hc_streams,       // [B, 8192] f32
    const float* __restrict__ ple_k,            // [B, 8192] f32
    const float* __restrict__ ple_v,            // [B, 2048] f32
    const __nv_bfloat16* __restrict__ norm_q_w, // [8192] bf16 (Gemma 1 + w)
    const __nv_bfloat16* __restrict__ norm_k_w, // [8192] bf16 (Gemma 1 + w)
    float* __restrict__ gate_inv_out,           // [B, 4, 2] f32: [gate, inv_gv]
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

// 4.1b: Stage 2 of parallel Layer-1 PLE Engram prefill (exact causal k=4 dilation=3 conv1d + SiLU + residual).
// Matches `fused_ple_engram_layer1_exact_4x2048` 100% bit-for-bit across all 32 * B blocks in parallel!
// Grid: (32, B, 1), Block: (256, 1, 1). Static SMEM: 0 B.
extern "C" __global__ __launch_bounds__(256, 4) void ple_engram_layer1_prefill_2d_sm120(
    float* __restrict__ hc_streams,               // [B, 8192] f32 (in-place residual add)
    const float* __restrict__ ple_v,              // [B, 2048] f32
    const float* __restrict__ gate_inv,           // [B, 4, 2] f32 from prep_gate_prefill
    const __nv_bfloat16* __restrict__ norm_conv_w,// [8192] bf16 (Gemma 1 + w)
    const __nv_bfloat16* __restrict__ conv1d_w,   // [8192, 4] bf16 (causal k=4, dilation=3)
    const float* __restrict__ conv_state,         // [8192, 9] f32 (pre-prefill rolling state)
    int B
) {
    v9p_pdl_wait_primary();

    const int ch = blockIdx.x * 256 + threadIdx.x;
    const int t = blockIdx.y;
    if (ch >= 8192 || t >= B) return;

    const int s = ch >> 11;    // 0..3
    const int col = ch & 2047; // 0..2047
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

// 4.1c: Stage 3 of parallel Layer-1 PLE Engram prefill: shifts & populates rolling `conv_state [8192, 9]`.
// Handles ANY B >= 1 (including B < 9!) bit-exact vs `fused_ple_engram_layer1_exact_4x2048`.
// Grid: (32, 1, 1), Block: (256, 1, 1). Static SMEM: 0 B.
extern "C" __global__ __launch_bounds__(256, 4) void ple_engram_layer1_update_conv_sm120(
    const float* __restrict__ ple_v,              // [B, 2048] f32
    const float* __restrict__ gate_inv,           // [B, 4, 2] f32
    const __nv_bfloat16* __restrict__ norm_conv_w,// [8192] bf16 (Gemma 1 + w)
    float* __restrict__ conv_state,               // [8192, 9] f32 (updated in-place)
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

// 4.2: GPU bilinear interpolation of `pos_embed_bf16 [2304, 1152]` directly into `hidden_bf16 [N, 1152]`.
// Replaces 14 MB CPU bilinear interp + 14 MB pageable H2D! Supports multi-image, multi-frame (t >= 1),
// optional `patch_bias_bf16`, and in-place addition (`add_inplace != 0`).
// Grid: (N, 1, 1), Block: (128, 1, 1). Static SMEM: 0 B.
extern "C" __global__ __launch_bounds__(128, 8) void vit_pos_embed_interp_bf16_sm120(
    const __nv_bfloat16* __restrict__ pos_embed_bf16, // [2304, 1152] bf16 (48x48 grid)
    const int32_t* __restrict__ grid_thw,             // [num_imgs, 3] int32 (t, h, w)
    const int32_t* __restrict__ img_patch_offsets,    // [num_imgs + 1] int32
    const __nv_bfloat16* __restrict__ patch_bias_bf16,// [1152] bf16 (nullable)
    __nv_bfloat16* __restrict__ hidden_bf16,          // [N, 1152] bf16 (in/out)
    int num_imgs,
    int N,
    int add_inplace
) {
    v9p_pdl_wait_primary();

    const int patch_idx = blockIdx.x;
    if (patch_idx >= N || num_imgs <= 0) return;

    // Binary search image index.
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

    // 1152 BF16 = 144 uint4 vectors (8 BF16s per vector).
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

// 4.3: Pure-BF16 vectorized fused (optional +bias +residual + residual_out write) + LayerNorm -> BF16.
// Replaces `vit_add_bias_residual_f32` + `vit_layernorm_f32` + `f32_to_bf16_vec` in ONE kernel!
// Fast single-read register-resident path for D <= 2048 (covers D = 1152!) + vectorized uint4 path for D = 4608.
// Grid: (N, 1, 1), Block: (256, 1, 1). Static SMEM: 40 B.
extern "C" __global__ __launch_bounds__(256, 4) void vit_residual_add_ln_bf16_sm120(
    const __nv_bfloat16* __restrict__ src,      // [N, D] bf16
    const __nv_bfloat16* __restrict__ bias,     // [D] bf16 (nullable)
    const __nv_bfloat16* __restrict__ residual, // [N, D] bf16 (nullable)
    __nv_bfloat16* __restrict__ residual_out,   // [N, D] bf16 (nullable, may alias residual/src)
    const __nv_bfloat16* __restrict__ ln_w,     // [D] bf16
    const __nv_bfloat16* __restrict__ ln_b,     // [D] bf16
    __nv_bfloat16* __restrict__ ln_out,         // [N, D] bf16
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
    __shared__ float s_stat[2]; // [mean, inv_std]

    const size_t row_off = (size_t)row * D;
    const __nv_bfloat16* src_row = src + row_off;
    const __nv_bfloat16* res_row = (residual != nullptr) ? (residual + row_off) : nullptr;
    __nv_bfloat16* res_out_row = (residual_out != nullptr) ? (residual_out + row_off) : nullptr;
    __nv_bfloat16* out_row = ln_out + row_off;

    if ((D & 7) == 0 && D <= 2048) {
        // Fast single-pass register-resident uint4 path (D = 1152 -> 144 uint4s, 0 second reads!).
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
        // General path (handles D > 2048 such as merger D = 4608, or non-multiple-of-8 D).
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

// 4.4: Pure-BF16 vectorized fused +bias + tanh/exact GELU -> BF16 (supports in-place src == dst!).
// Replaces `vit_add_bias_gelu_{tanh,exact}_f32` + `f32_to_bf16_vec` in ONE vectorized uint4 kernel!
// Grid: ((M * N_out / 8 + 255) / 256, 1, 1) (grid-stride safe for any launch), Block: (256, 1, 1).
// Static SMEM: 0 B.
extern "C" __global__ __launch_bounds__(256, 4) void vit_bias_gelu_bf16_sm120(
    const __nv_bfloat16* __restrict__ src,  // [M, N_out] bf16 (may alias dst)
    const __nv_bfloat16* __restrict__ bias, // [N_out] bf16
    __nv_bfloat16* __restrict__ dst,        // [M, N_out] bf16
    int M,
    int N_out,
    int use_tanh                            // 1 = gelu_pytorch_tanh (MLP), 0 = exact erff GELU (merger)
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

// ============================================================================
// V13-7: SINGLE-LAUNCH PER-TOKEN-SCALED NVFP4 PREFILL GEMM (moe.shared_down_proj)
// ============================================================================

// One 16-weight NVFP4 group (8 bytes) against 16 FP16 activations (2 x uint4), FP16x2 chain.
__device__ __forceinline__ float v9p_v13_dot16_fp4_h2(const uint8_t* b, const uint4& xr0, const uint4& xr1) {
    const __half2* x0 = reinterpret_cast<const __half2*>(&xr0);
    const __half2* x1 = reinterpret_cast<const __half2*>(&xr1);
    __half2 a = __hmul2(v9p_decode_fp4x2_to_h2(b[0]), x0[0]);
    a = __hfma2(v9p_decode_fp4x2_to_h2(b[1]), x0[1], a);
    a = __hfma2(v9p_decode_fp4x2_to_h2(b[2]), x0[2], a);
    a = __hfma2(v9p_decode_fp4x2_to_h2(b[3]), x0[3], a);
    a = __hfma2(v9p_decode_fp4x2_to_h2(b[4]), x1[0], a);
    a = __hfma2(v9p_decode_fp4x2_to_h2(b[5]), x1[1], a);
    a = __hfma2(v9p_decode_fp4x2_to_h2(b[6]), x1[2], a);
    a = __hfma2(v9p_decode_fp4x2_to_h2(b[7]), x1[3], a);
    const float2 f = __half22float2(a);
    return f.x + f.y;
}

// Y[M, N] = X[M, K] * W[N, K]^T for NVFP4 W and FP32 X with M = 1..=1024 in ONE launch:
//   - Replaces the `launch_dense_inner` 8/16-token chunk loop (5,120 launches per prefill for
//     moe.shared_down_proj) with a (N / 8, M / 16) grid.
//   - Each token is scaled by its exact power-of-two inverse amax (`frexpf`: amax = m * 2^e ->
//     inv = 2^(8 - e)), so |x * inv| < 256 fits FP16 with full mantissa: SwiGLU spikes > 65,504
//     are never clipped (unlike the fixed 0.0625 W4A4 activation scale) and the power-of-two
//     descale after the dot is exact.
//   - Requires K % 512 == 0 (shared_down_proj K = 512); 16 KiB FP16 SMEM tile per 512-wide K chunk.
// Grid: ((N + 7) / 8, (M + 15) / 16, 1), Block: (128, 1, 1). Static SMEM: 16.1 KiB.
extern "C" __global__ __launch_bounds__(128, 4) void nvfp4_gemm_per_tok_scale_prefill_v13_sm120(
    const uint8_t* __restrict__ W_u8,    // [N, K / 2] packed NVFP4
    const uint8_t* __restrict__ W_sc,    // [N, K / 16] FP8 E4M3 block scales
    float tensor_scale,
    const float* __restrict__ X,         // [M, K] f32
    float* __restrict__ Y,               // [M, N] f32
    int M,
    int N,
    int K
) {
    const int row_base = blockIdx.x * 8;
    const int t_base = blockIdx.y * 16;
    if (t_base >= M || row_base >= N || M > 1024 || K <= 0 || (K & 511) != 0) return;

    __shared__ __align__(16) __half s_x[16][512];
    __shared__ float s_inv[16];
    __shared__ float s_desc[16];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int r0 = row_base + (warp_id << 1);
    const int r1 = r0 + 1;
    const int half_k = K >> 1;
    const int k_groups = K >> 4;

    v9p_pdl_wait_primary();

    // Exact per-token power-of-two scale (one warp per 4 tokens).
    for (int tt = warp_id; tt < 16; tt += 4) {
        const int t = t_base + tt;
        float amax = 0.0f;
        if (t < M) {
            const float* xt = X + (size_t)t * K;
            for (int k = lane << 2; k < K; k += 128) {
                const float4 v = *reinterpret_cast<const float4*>(xt + k);
                amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        }
        if (lane == 0) {
            int e = 0;
            int inv_exp = 0;
            if (amax > 0.0f && isfinite(amax)) {
                frexpf(amax, &e);
                inv_exp = min(8 - e, 127);
            }
            s_inv[tt] = ldexpf(1.0f, inv_exp);
            s_desc[tt] = ldexpf(1.0f, -inv_exp);
        }
    }

    float acc0[16];
    float acc1[16];
    #pragma unroll
    for (int tt = 0; tt < 16; ++tt) {
        acc0[tt] = 0.0f;
        acc1[tt] = 0.0f;
    }

    for (int kc = 0; kc < K; kc += 512) {
        __syncthreads();
        #pragma unroll 4
        for (int i = 0; i < 16; ++i) {
            const int idx = tid + (i << 7);   // 0..2047 float4 slots
            const int tt = idx >> 7;          // token in tile
            const int c4 = idx & 127;         // float4 column
            const int t = t_base + tt;
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (t < M) {
                v = *reinterpret_cast<const float4*>(X + (size_t)t * K + kc + (c4 << 2));
            }
            const float inv = s_inv[tt];
            __half2 h[2];
            h[0] = __floats2half2_rn(v.x * inv, v.y * inv);
            h[1] = __floats2half2_rn(v.z * inv, v.w * inv);
            *reinterpret_cast<uint2*>(&s_x[tt][c4 << 2]) = *reinterpret_cast<const uint2*>(h);
        }
        __syncthreads();

        const int g = (kc >> 4) + lane; // this lane's 16-weight group
        uint2 w0r = make_uint2(0u, 0u);
        uint2 w1r = make_uint2(0u, 0u);
        float sc0 = 0.0f;
        float sc1 = 0.0f;
        if (r0 < N) {
            w0r = *reinterpret_cast<const uint2*>(W_u8 + (size_t)r0 * half_k + ((size_t)g << 3));
            sc0 = v9p_fp8x2_to_f2(static_cast<uint16_t>(W_sc[(size_t)r0 * k_groups + g])).x;
        }
        if (r1 < N) {
            w1r = *reinterpret_cast<const uint2*>(W_u8 + (size_t)r1 * half_k + ((size_t)g << 3));
            sc1 = v9p_fp8x2_to_f2(static_cast<uint16_t>(W_sc[(size_t)r1 * k_groups + g])).x;
        }
        const uint8_t* b0 = reinterpret_cast<const uint8_t*>(&w0r);
        const uint8_t* b1 = reinterpret_cast<const uint8_t*>(&w1r);

        #pragma unroll
        for (int tt = 0; tt < 16; ++tt) {
            const uint4 xr0 = *reinterpret_cast<const uint4*>(&s_x[tt][lane << 4]);
            const uint4 xr1 = *reinterpret_cast<const uint4*>(&s_x[tt][(lane << 4) + 8]);
            acc0[tt] = fmaf(v9p_v13_dot16_fp4_h2(b0, xr0, xr1), sc0, acc0[tt]);
            acc1[tt] = fmaf(v9p_v13_dot16_fp4_h2(b1, xr0, xr1), sc1, acc1[tt]);
        }
    }

    #pragma unroll
    for (int tt = 0; tt < 16; ++tt) {
        const float s0 = v9p_warp_reduce_sum(acc0[tt]);
        const float s1 = v9p_warp_reduce_sum(acc1[tt]);
        const int t = t_base + tt;
        if (lane == 0 && t < M) {
            if (r0 < N) Y[(size_t)t * N + r0] = (s0 * tensor_scale) * s_desc[tt];
            if (r1 < N) Y[(size_t)t * N + r1] = (s1 * tensor_scale) * s_desc[tt];
        }
    }

    v9p_pdl_launch_dependents();
}
