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

mod common;

#[test]
fn v32_cuda_sources_contain_roofline_kernels_swizzles_and_l2_hints() {
    let dir = kernels_dir();
    let cu = std::fs::read_to_string(dir.join("qwen4_sm120.cu")).expect("qwen4_sm120.cu");
    let all = common::load_all_sm120_sources();

    assert!(cu.contains("#include \"sm120/moe.cuh\""));
    assert!(all.contains("void moe_nvfp4_down_reduce_bf16slot_v32_sm120("));
    assert!(all.contains("ld_cs_u4_sm120("));
    assert!(all.contains("s_mid["));
    assert!(all.contains("pdl_wait_primary();"));

    assert!(all.contains("cp.async.cg.shared.global.L2::cache_hint"));
    assert!(all.contains("v9p_cp_async_cg_16_zfill_evict_first"));
    assert!(all.contains("v9p_swz_bf16"));
    assert!(all.contains("v9p_swz_f32_s"));

    assert!(all.contains("#define V26_SMEM_ROW 80"));
    assert!(all.contains("#define V26_MOE_SMEM_ROW 64"));
    assert!(all.contains("v26_swz64("));

    let lmhead = std::fs::read_to_string(dir.join("sm120/lmhead.cuh")).expect("lmhead.cuh");
    assert!(lmhead.contains("ld_cs_u4_sm120(") && lmhead.contains("ld_l2_normal_u4_sm120("));
}

#[test]
fn v34_gdn_verify_deferred_replay_uses_bf16_a_log_abi() {
    let v34 = std::fs::read_to_string(kernels_dir().join("sm120/gdn.cuh")).unwrap();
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
    let v34 = std::fs::read_to_string(kernels_dir().join("sm120/gdn.cuh")).unwrap();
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

#[test]
fn v32_down_waits_before_reusing_a_four_entry_tile() {
    let source = include_str!("../kernels/sm120/moe.cuh");
    for name in [
        "moe_nvfp4_down_reduce_bf16slot_v32_sm120",
        "moe_nvfp4_down_atomic_v32_sm120",
    ] {
        let body = source
            .split_once(&format!("void {name}("))
            .unwrap()
            .1
            .split_once("\n}")
            .unwrap()
            .0;
        assert!(body.contains("base += 4"));
        assert!(
            body.contains("if (base + 4 < end) {\n            __syncthreads();"),
            "{name} must finish reading shared entries before rows 5 through 8 overwrite them"
        );
    }
}

#[test]
fn m16_gate_pipelines_weight_tiles() {
    let body = include_str!("../kernels/sm120/moe.cuh")
        .split_once("void moe_w4a4_tma_gate_up_swiglu_quant_m16_v34_sm120(")
        .unwrap()
        .1
        .split_once("\n}")
        .unwrap()
        .0;
    assert!(body.contains("s_wg[2][64][64]"));
    assert!(body.contains("s_wu[2][64][64]"));
    assert!(body.contains("cp.async.wait_group 1"));
    let (_, drained) = body.split_once("cp.async.wait_group 0").unwrap();
    assert!(drained.find("__syncthreads()").unwrap() < drained.find("lds_b32_v26").unwrap());
}

#[test]
fn chunk32_recurrence_fits_four_blocks_and_exchanges_adjacent_vectors() {
    let body = include_str!("../kernels/sm120/gdn.cuh")
        .split_once("void gdn_recur_2warp_splitk_chunk32_bf16ws_v36_sm120(")
        .unwrap()
        .1
        .split_once("\n}")
        .unwrap()
        .0;
    assert!(body.contains("s_kh[V36_GDN_CK][128]"));
    assert!(body.contains("s_qh[V36_GDN_CK][128]"));
    assert!(body.contains("float4 s_pq[2][4][32]"));
    for col in (0..128).step_by(8) {
        let mut banks = [false; 8];
        for row in 0..8 {
            let vector = (col ^ (row << 3)) / 8;
            assert!(!banks[vector % 8]);
            banks[vector % 8] = true;
        }
    }
}

#[test]
fn chunk32_recurrence_stages_state_inputs_directly() {
    let body = include_str!("../kernels/sm120/gdn.cuh")
        .split_once("void gdn_recur_2warp_splitk_chunk32_bf16ws_v36_sm120(")
        .unwrap()
        .1
        .split_once("\n}")
        .unwrap()
        .0;
    let (copies, drained) = body.split_once("cp.async.wait_group 0").unwrap();
    assert_eq!(copies.matches("cp_async_cg_16b_l2_256b_zero_sm120a(").count(), 4);
    assert!(drained.find("__syncthreads()").unwrap() < drained.find("ldmatrix_").unwrap());
}

#[test]
fn sparse_scores_avoid_four_way_write_conflicts() {
    let body = include_str!("../kernels/sm120/qsa.cuh")
        .split_once("void full_attn_flash_fp8_qsa_sparse_tok1_bf16g_quant_v36_sm120(")
        .unwrap()
        .1
        .split_once("\n}")
        .unwrap()
        .0;
    assert!(body.contains("float s_sc[4][8][36]"));
    let mut banks = [false; 32];
    for lane in 0..32 {
        let bank = (2 * (lane & 3) * 36 + (lane >> 2)) % 32;
        assert!(!banks[bank]);
        banks[bank] = true;
    }
}

#[test]
fn sparse_scores_keep_the_running_maximum_local() {
    let body = include_str!("../kernels/sm120/qsa.cuh")
        .split_once("void full_attn_flash_fp8_qsa_sparse_tok1_bf16g_quant_v36_sm120(")
        .unwrap()
        .1
        .split_once("\n}")
        .unwrap()
        .0;
    assert!(!body.contains("s_mcur"));
    assert!(body.contains("running_max = m_new;"));
}
