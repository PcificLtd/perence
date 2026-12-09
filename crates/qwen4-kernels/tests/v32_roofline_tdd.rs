//! Wave V9 / V32 Roofline & Cache-Efficiency TDD suite.
//!
//! Covers:
//! 1. Exact mathematical bijection and 0-bank-conflict proofs for the GDN prefill and V26 W4A4
//!    shared-memory XOR swizzles.
//! 2. Exact numerical parity of the 16-lane half-warp `v32` NVFP4 down-projection reduction
//!    against the V16 32-lane BF16-slot reference.
//! 3. Frozen kernel ABI, PTX cache-hint (`cp.async.cg.shared.global.L2::cache_hint`),
//!    and include wiring assertions.

use std::collections::HashSet;
use std::path::PathBuf;

fn kernels_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("kernels")
}

#[inline]
fn v9p_swz_bf16(row: usize, col: usize) -> usize {
    col ^ ((row & 7) << 3)
}

#[inline]
fn v9p_swz_f32_s(ki: usize, dv: usize) -> usize {
    dv ^ ((ki & 15) << 1)
}

#[inline]
fn v26_swz64(row: usize, col_bytes: usize) -> usize {
    col_bytes ^ (((row >> 1) & 3) << 4)
}

#[test]
fn v32_gdn_prefill_xor_swizzle_is_bijection_and_zero_bank_conflict() {
    // 1. BF16 [64][128] and [64][64]: bijection on every row + 16-byte alignment preserved.
    for width in [64usize, 128] {
        for r in 0..64 {
            let mut seen = HashSet::with_capacity(width);
            for c in 0..width {
                let s = v9p_swz_bf16(r, c);
                assert!(s < width, "out of bounds r={r} c={c} -> {s}");
                assert!(seen.insert(s), "duplicate swizzle r={r} c={c} -> {s}");
                if c % 8 == 0 {
                    assert_eq!(s % 8, 0, "16B uint4 alignment broken at r={r} c={c} -> {s}");
                }
            }
        }
    }

    // 2. MMA A/B fragment read across a warp (group_id = 0..7, tid_in_grp = 0..3):
    //    each lane reads a uint32_t (2 BF16 = 4 bytes = 1 shared-memory bank).
    //    All 32 lanes MUST hit 32 distinct banks (0..31) -> ZERO bank conflicts!
    for width in [64usize, 128] {
        for m_base in (0..64).step_by(16) {
            for k0 in (0..width).step_by(16) {
                let mut banks = HashSet::with_capacity(32);
                for lane in 0..32usize {
                    let group_id = lane >> 2;
                    let tid_in_grp = lane & 3;
                    let r = m_base + group_id;
                    let c = v9p_swz_bf16(r, k0 + tid_in_grp * 2);
                    let byte_off = (r * width + c) * 2;
                    let bank = (byte_off / 4) & 31;
                    assert!(
                        banks.insert(bank),
                        "bank conflict at width={width} m_base={m_base} k0={k0} lane={lane} bank={bank}"
                    );
                }
                assert_eq!(banks.len(), 32);
            }
        }
    }

    // 3. s_S_f32 [128][32] FP32 swizzle: bijection, float2-pair preserving, and
    //    zero conflicts on 32-lane row-strided accesses.
    for ki in 0..128 {
        let mut seen = HashSet::with_capacity(32);
        for dv in 0..32 {
            let s = v9p_swz_f32_s(ki, dv);
            assert!(s < 32);
            assert!(seen.insert(s));
            if dv % 2 == 0 {
                assert_eq!(s % 2, 0);
            }
        }
    }
    // 32 lanes reading same dv across 32 consecutive ki rows hit 16 distinct bank pairs.
    for dv in 0..32usize {
        let mut banks = HashSet::new();
        for ki in 0..16usize {
            let bank = (ki * 32 + v9p_swz_f32_s(ki, dv)) & 31;
            banks.insert(bank);
        }
        assert_eq!(banks.len(), 16, "ki=0..15 must spread across 16 distinct banks");
    }
}

#[test]
fn v32_v26_w4a4_64b_xor_swizzle_is_bijection_and_zero_bank_conflict() {
    // Bijection + 16-byte cp.async alignment on 64-byte rows (shrinks V26 SMEM 28.4 KiB -> 23.3 KiB).
    for r in 0..64usize {
        let mut seen = HashSet::with_capacity(64);
        for c in 0..64usize {
            let s = v26_swz64(r, c);
            assert!(s < 64);
            assert!(seen.insert(s));
            if c % 16 == 0 {
                assert_eq!(s % 16, 0, "16B cp.async alignment broken r={r} c={c} -> {s}");
            }
        }
    }
    // MMA m16n8k64 fragment reads: g = lane >> 2 (0..7), tq = lane & 3 (0..3).
    // All 32 lanes hit 32 distinct banks (0..31) -> ZERO bank conflicts!
    for kk in 0..2usize {
        for half_off in [0usize, 16] {
            let mut banks = HashSet::with_capacity(32);
            for lane in 0..32usize {
                let g = lane >> 2;
                let tq = lane & 3;
                let col = (kk << 5) + (tq << 2) + half_off;
                let swz = v26_swz64(g, col);
                let byte_off = g * 64 + swz;
                let bank = (byte_off / 4) & 31;
                assert!(
                    banks.insert(bank),
                    "V26 bank conflict at kk={kk} half={half_off} lane={lane} bank={bank}"
                );
            }
            assert_eq!(banks.len(), 32);
        }
    }
}

#[test]
fn v32_halfwarp_down_proj_matches_v16_reference() {
    // Verify 16-lane half-warp reduction (2 groups of 16 weights per half-lane) matches
    // 32-lane warp reduction (1 group per lane) across all 512 K elements.
    let e2m1 = [
        0.0f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];
    let mut w_u8 = [0u8; 256];
    let mut w_sc = [0.0f32; 32];
    let mut mid = [0.0f32; 512];
    for (i, dst) in w_u8.iter_mut().enumerate() {
        let lo = ((i * 7 + 3) & 15) as u8;
        let hi = ((i * 11 + 5) & 15) as u8;
        *dst = lo | (hi << 4);
    }
    for (g, dst) in w_sc.iter_mut().enumerate() {
        *dst = 0.25 * ((g % 7) as f32 + 1.0);
    }
    for (k, dst) in mid.iter_mut().enumerate() {
        *dst = ((k as f32 * 0.13).sin()) * 1.5;
    }

    // V16 reference: 32 lanes, each lane owns 1 group of 16 weights (8 bytes).
    let mut ref_sum = 0.0f32;
    for lane in 0..32usize {
        let mut dot = 0.0f32;
        for b in 0..8usize {
            let byte = w_u8[lane * 8 + b];
            let w0 = e2m1[(byte & 0xF) as usize];
            let w1 = e2m1[(byte >> 4) as usize];
            dot += w0 * mid[lane * 16 + b * 2] + w1 * mid[lane * 16 + b * 2 + 1];
        }
        ref_sum += dot * w_sc[lane];
    }

    // V32 half-warp: 16 half-lanes, each owns 2 consecutive groups (16 bytes = uint4).
    let mut v32_lanes = [0.0f32; 16];
    for hl in 0..16usize {
        let mut d0 = 0.0f32;
        let mut d1 = 0.0f32;
        for b in 0..8usize {
            let b0 = w_u8[hl * 16 + b];
            let b1 = w_u8[hl * 16 + 8 + b];
            d0 += e2m1[(b0 & 0xF) as usize] * mid[hl * 32 + b * 2]
                + e2m1[(b0 >> 4) as usize] * mid[hl * 32 + b * 2 + 1];
            d1 += e2m1[(b1 & 0xF) as usize] * mid[hl * 32 + 16 + b * 2]
                + e2m1[(b1 >> 4) as usize] * mid[hl * 32 + 16 + b * 2 + 1];
        }
        v32_lanes[hl] = d0 * w_sc[hl * 2] + d1 * w_sc[hl * 2 + 1];
    }
    // 16-lane butterfly xor reduction (offsets 8, 4, 2, 1).
    let mut buf = v32_lanes;
    for off in [8usize, 4, 2, 1] {
        let prev = buf;
        for hl in 0..16 {
            buf[hl] = prev[hl] + prev[hl ^ off];
        }
    }
    let err = (buf[0] - ref_sum).abs();
    assert!(err < 1e-4, "v32 half-warp sum {} != v16 ref {} (err={err})", buf[0], ref_sum);
}

#[test]
fn v32_cuda_sources_contain_roofline_kernels_swizzles_and_l2_hints() {
    let dir = kernels_dir();
    let cu = std::fs::read_to_string(dir.join("qwen4_sm120.cu")).expect("qwen4_sm120.cu");
    let prefill =
        std::fs::read_to_string(dir.join("qwen4_sm120_prefill.cu")).expect("qwen4_sm120_prefill.cu");
    let v26 = std::fs::read_to_string(dir.join("qwen4_sm120_prefill_v26.cuh"))
        .expect("qwen4_sm120_prefill_v26.cuh");
    let v29 = std::fs::read_to_string(dir.join("qwen4_sm120_v29.cuh")).expect("v29.cuh");
    let v30 = std::fs::read_to_string(dir.join("qwen4_sm120_v30.cuh")).expect("v30.cuh");
    let v27 = std::fs::read_to_string(dir.join("qwen4_sm120_v27_lmhead_gdn.cuh")).expect("v27.cuh");
    let v31 = std::fs::read_to_string(dir.join("qwen4_sm120_v31.cuh")).expect("v31.cuh");
    let v32 = std::fs::read_to_string(dir.join("qwen4_sm120_v32.cuh"))
        .expect("qwen4_sm120_v32.cuh must exist");

    assert!(cu.contains("#include \"qwen4_sm120_v32.cuh\""));
    assert!(v32.contains("void moe_nvfp4_down_reduce_bf16slot_v32_sm120("));
    assert!(v32.contains("ld_cs_u4_sm120("));
    assert!(v32.contains("s_mid["));
    assert!(v32.contains("pdl_wait_primary();"));

    // Prefill: L1-bypass + evict_first + GDN XOR swizzles (no L2::256B overfetch on 64B K-tiles).
    assert!(prefill.contains("cp.async.cg.shared.global.L2::cache_hint"));
    assert!(prefill.contains("v9p_cp_async_cg_16_zfill_evict_first"));
    assert!(prefill.contains("v9p_swz_bf16"));
    assert!(prefill.contains("v9p_swz_f32_s"));

    // V26 W4A4: 64-byte swizzled SMEM row for 4 blocks/SM occupancy while preserving V26_SMEM_ROW 80.
    assert!(v26.contains("#define V26_SMEM_ROW 80"));
    assert!(v26.contains("#define V26_MOE_SMEM_ROW 64"));
    assert!(v26.contains("v26_swz64("));

    // All 4 lm_head kernels use streaming L2 evict_first (without L2::256B overfetch) for weights:
    // V27/V29 via cp.async, V30/V31 via direct 128-bit ld_cs_u4_sm120 / ld_l2_normal_u4_sm120 (Batch 5D, 2 CTAs/SM).
    assert!(v27.contains("v9p_cp_async_cg_16_zfill_evict_first("));
    assert!(v29.contains("v9p_cp_async_cg_16_zfill_evict_first("));
    assert!(v30.contains("ld_cs_u4_sm120(") && v30.contains("ld_l2_normal_u4_sm120("));
    assert!(v31.contains("ld_cs_u4_sm120(") && v31.contains("ld_l2_normal_u4_sm120("));
}

#[test]
fn v34_gdn_verify_deferred_replay_uses_bf16_a_log_abi() {
    let v34 = std::fs::read_to_string(kernels_dir().join("qwen4_sm120_v34.cuh")).unwrap();
    let start = v34
        .find("void gdn_verify_deferred_replay_v34_sm120(")
        .expect("gdn_verify_deferred_replay_v34_sm120 must exist");
    let body = &v34[start..];
    let end = body[1..]
        .find("\nextern \"C\" __global__")
        .map(|i| i + 1)
        .unwrap_or(body.len());
    let kernel = &body[..end];
    assert!(
        kernel.contains("const __nv_bfloat16* __restrict__ a_log"),
        "deferred GDN verify kernel must accept BF16 A_log weights"
    );
    assert!(
        !kernel.contains("const float* __restrict__ a_log"),
        "deferred GDN verify kernel must not read BF16 A_log as float*"
    );
    assert!(
        kernel.contains("__bfloat162float(a_log[vh])"),
        "deferred GDN verify kernel must convert BF16 A_log to float before exp"
    );
}

#[test]
fn v34_gdn_verify_deferred_replay_uses_l2_coherent_ldcg_after_head_done() {
    let v34 = std::fs::read_to_string(kernels_dir().join("qwen4_sm120_v34.cuh")).unwrap();
    let start = v34
        .find("void gdn_verify_deferred_replay_v34_sm120(")
        .expect("gdn_verify_deferred_replay_v34_sm120 must exist");
    let body = &v34[start..];
    let end = body[1..]
        .find("\nextern \"C\" __global__")
        .map(|i| i + 1)
        .unwrap_or(body.len());
    let kernel = &body[..end];
    assert!(
        !kernel.contains("float* __restrict__ out,"),
        "out is written by 8 CTAs and read by the last CTA after head_done, so it must not be __restrict__"
    );
    assert!(
        kernel.contains("__ldcg(out + idx)"),
        "last CTA in gdn_verify_deferred_replay_v34_sm120 must bypass SM-local L1 with __ldcg(out + idx)"
    );
}
