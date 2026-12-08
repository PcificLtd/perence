// ============================================================================
// Wave V9 (V32): Blackwell Roofline MoE Down-Projection (B <= 8)
// ============================================================================
// Included at the bottom of `qwen4_sm120.cu`.
//
// `moe_nvfp4_down_reduce_bf16slot_v32_sm120` replaces the latency-bound V16
// `down_proj` (28.5% DRAM BW on GB10 at C = 8) with the exact same 10-arg ABI:
//   - 16 half-warps per 256-thread CTA, each half-warp owns 4 consecutive rows
//     (64 rows/CTA -> grid.x = 32 instead of 256, 8x fewer CTAs).
//   - Half-lane `hl` (0..15) loads 16 bytes (32 FP4 weights = 2 scale groups)
//     via 128-bit `ld_cs_u4_sm120` (`L1::no_allocate.L2::evict_first.L2::256B`)
//     for all 4 rows up front (16 KiB in flight per CTA -> 64 KiB/SM at 4 CTAs/SM).
//   - Caches `mid_in_bf` in bank-conflict-free shared memory (`s_mid[8][64]`,
//     8 KiB) once per 64 output rows instead of re-reading from global/L2 per 8 rows.
// Grid: (32, min(8 * B, 128), 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void moe_nvfp4_down_reduce_bf16slot_v32_sm120(
    const uint8_t* __restrict__ down_u8,
    const uint8_t* __restrict__ down_sc,
    const float* __restrict__ down_ts,
    const int32_t* __restrict__ num_active,
    const int32_t* __restrict__ active_experts,
    const int32_t* __restrict__ group_offsets,
    const int32_t* __restrict__ group_entries,
    const float* __restrict__ topk_weights,      // [B, 8]
    const __nv_bfloat16* __restrict__ mid_in_bf, // [B, 8, 512]
    __nv_bfloat16* __restrict__ slot_out_bf      // [B, 8, 2048]
) {
    const int g = blockIdx.y;
    const int tid = threadIdx.x;
    const int hw = tid >> 4;  // 0..15 half-warp
    const int hl = tid & 15;  // 0..15 lane inside half-warp
    const int row_base = blockIdx.x * 64 + hw * 4;

    pdl_wait_primary();
    if (g >= num_active[0] || blockIdx.x >= 32) return;

    const int e = active_experts[g];
    const int beg = group_offsets[g];
    const int end = group_offsets[g + 1];
    if (beg >= end) {
        pdl_launch_dependents();
        return;
    }

    // Issue all 4 rows' 128-bit weight + 16-bit scale loads up front for maximum
    // memory-level parallelism, staging weights in thread-private SMEM (`s_w[4][256]`,
    // conflict-free LDS.128 just like V15) so the kernel stays at 0 bytes local spill.
    __shared__ __align__(16) uint4 s_w[4][256];
    const size_t base_row_off = (size_t)e * 2048 + row_base;
    const uint4 w0_raw = ld_cs_u4_sm120(reinterpret_cast<const uint4*>(down_u8 + (base_row_off + 0) * 256) + hl);
    const uint4 w1_raw = ld_cs_u4_sm120(reinterpret_cast<const uint4*>(down_u8 + (base_row_off + 1) * 256) + hl);
    const uint4 w2_raw = ld_cs_u4_sm120(reinterpret_cast<const uint4*>(down_u8 + (base_row_off + 2) * 256) + hl);
    const uint4 w3_raw = ld_cs_u4_sm120(reinterpret_cast<const uint4*>(down_u8 + (base_row_off + 3) * 256) + hl);
    const uint32_t sc01 = static_cast<uint32_t>(ld_cs_u16_sm120(reinterpret_cast<const uint16_t*>(down_sc + (base_row_off + 0) * 32) + hl))
        | (static_cast<uint32_t>(ld_cs_u16_sm120(reinterpret_cast<const uint16_t*>(down_sc + (base_row_off + 1) * 32) + hl)) << 16);
    const uint32_t sc23 = static_cast<uint32_t>(ld_cs_u16_sm120(reinterpret_cast<const uint16_t*>(down_sc + (base_row_off + 2) * 32) + hl))
        | (static_cast<uint32_t>(ld_cs_u16_sm120(reinterpret_cast<const uint16_t*>(down_sc + (base_row_off + 3) * 32) + hl)) << 16);
    s_w[0][tid] = w0_raw;
    s_w[1][tid] = w1_raw;
    s_w[2][tid] = w2_raw;
    s_w[3][tid] = w3_raw;
    const float dts = down_ts[e];
    pdl_launch_dependents();

    // Bank-conflict-free shared-memory tile for up to 4 entries of `mid_in_bf[ent][0..511]`.
    // Shrinking s_mid[8][64] -> s_mid[4][64] drops SMEM 25,664 -> ~21,536 B (< 25,344 B cliff),
    // unlocking 4 CTAs/SM (192 CTAs/wave on 48-SM GB10) with single-pass loading (m_r = 0..3).
    __shared__ __align__(16) uint4 s_mid[4][64];
    __shared__ int32_t s_ent[4];
    __shared__ float s_wscale[4];

    const int m_r = tid >> 6; // 0..3
    const int m_c = tid & 63; // 0..63 (each uint4 = 8 BF16)
    const int m_j = m_c & 3;
    const int m_hl = m_c >> 2;
    const int sm_idx = (m_j << 4) | (m_hl ^ (m_j << 1)); // zero-conflict XOR swizzle

    for (int base = beg; base < end; base += 4) {
        const int chunk_n = min(4, end - base);
        if (tid < chunk_n) {
            const int ent = group_entries[base + tid];
            s_ent[tid] = ent;
            s_wscale[tid] = topk_weights[ent] * dts;
        }
        if (m_r < chunk_n) {
            const int ent = group_entries[base + m_r];
            s_mid[m_r][sm_idx] = reinterpret_cast<const uint4*>(mid_in_bf + (size_t)ent * 512)[m_c];
        }
        __syncthreads();

        #pragma unroll 1
        for (int r = 0; r < 4; ++r) {
            const uint4 wr = lds_u4_volatile_v15_sm120(&s_w[r][tid]);
            const uint32_t w0 = wr.x;
            const uint32_t w1 = wr.y;
            const uint32_t w2 = wr.z;
            const uint32_t w3 = wr.w;
            const uint16_t sc_u16 = (r == 0) ? static_cast<uint16_t>(sc01)
                : (r == 1) ? static_cast<uint16_t>(sc01 >> 16)
                : (r == 2) ? static_cast<uint16_t>(sc23)
                : static_cast<uint16_t>(sc23 >> 16);
            const float2 scf = fp8x2_to_f2(sc_u16);
            const int row = row_base + r;

            for (int k = 0; k < chunk_n; ++k) {
                const uint4 mr0 = s_mid[k][hl ^ (0 << 1)];
                const uint4 mr1 = s_mid[k][16 + (hl ^ (1 << 1))];
                const __nv_bfloat162* m0 = reinterpret_cast<const __nv_bfloat162*>(&mr0);
                const __nv_bfloat162* m1 = reinterpret_cast<const __nv_bfloat162*>(&mr1);
                __nv_bfloat162 a0 = __hmul2(decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(w0)), m0[0]);
                a0 = __hfma2(decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(w0 >> 8)), m0[1], a0);
                a0 = __hfma2(decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(w0 >> 16)), m0[2], a0);
                a0 = __hfma2(decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(w0 >> 24)), m0[3], a0);
                a0 = __hfma2(decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(w1)), m1[0], a0);
                a0 = __hfma2(decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(w1 >> 8)), m1[1], a0);
                a0 = __hfma2(decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(w1 >> 16)), m1[2], a0);
                a0 = __hfma2(decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(w1 >> 24)), m1[3], a0);
                const float2 f0 = __bfloat1622float2(a0);

                const uint4 mr2 = s_mid[k][32 + (hl ^ (2 << 1))];
                const uint4 mr3 = s_mid[k][48 + (hl ^ (3 << 1))];
                const __nv_bfloat162* m2 = reinterpret_cast<const __nv_bfloat162*>(&mr2);
                const __nv_bfloat162* m3 = reinterpret_cast<const __nv_bfloat162*>(&mr3);
                __nv_bfloat162 a1 = __hmul2(decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(w2)), m2[0]);
                a1 = __hfma2(decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(w2 >> 8)), m2[1], a1);
                a1 = __hfma2(decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(w2 >> 16)), m2[2], a1);
                a1 = __hfma2(decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(w2 >> 24)), m2[3], a1);
                a1 = __hfma2(decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(w3)), m3[0], a1);
                a1 = __hfma2(decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(w3 >> 8)), m3[1], a1);
                a1 = __hfma2(decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(w3 >> 16)), m3[2], a1);
                a1 = __hfma2(decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(w3 >> 24)), m3[3], a1);
                const float2 f1 = __bfloat1622float2(a1);

                float sum = fmaf(f0.x + f0.y, scf.x, (f1.x + f1.y) * scf.y);
                sum += __shfl_xor_sync(0xffffffffu, sum, 8);
                sum += __shfl_xor_sync(0xffffffffu, sum, 4);
                sum += __shfl_xor_sync(0xffffffffu, sum, 2);
                sum += __shfl_xor_sync(0xffffffffu, sum, 1);
                if (hl == 0) {
                    slot_out_bf[(size_t)s_ent[k] * 2048 + row] = __float2bfloat16(sum * s_wscale[k]);
                }
            }
        }
        if (base + 8 < end) {
            __syncthreads();
        }
    }
}
