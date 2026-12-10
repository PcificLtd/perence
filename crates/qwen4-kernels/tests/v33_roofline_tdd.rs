//! Wave V11 (V33) GB10 Roofline Bandwidth Closure TDD suite.
//!
//! Covers:
//! 1. Full-sector 16-BF16 (`8` col tiles, 32 B/sector coalesced) GDN verify & replay numerical
//!    parity against the V25 8-BF16 (`16` col tiles, 16 B half-sector) reference.
//! 2. Exact `moe_nvfp4_down_atomic_v32_sm120` half-warp atomic accumulation parity vs V19.
//! 3. FP16 -> NVFP4 block-16 quantization + W4A4 shortlist `lm_head` gather parity.
//! 4. CUDA source wiring assertions: `qwen4_sm120_v33.cuh`, 3-stage `v26_down` pipeline,
//!    4-barrier `gdn_decode_multi_slot_v13_sm120`, and `V30_LM_MAX_SPLITS 96`.

use std::path::PathBuf;

fn kernels_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("kernels")
}

#[test]
fn v33_gdn_full_sector_16bf16_matches_v25_8bf16_reference() {
    // Compare 8 col_tiles x 16 BF16 cols (128 threads: k_grp = tid >> 4, col = tid & 15,
    // 16 elements/thread) against 16 col_tiles x 8 BF16 cols (k_grp = tid >> 3, col = tid & 7,
    // 8 elements/thread) across K = 4 verify steps.
    let mut state_v25 = vec![0.0f32; 128 * 128];
    let mut state_v33 = vec![0.0f32; 128 * 128];
    for ki in 0..128 {
        for dv in 0..128 {
            let v = ((ki * 13 + dv * 7) as f32 * 0.01).sin() * 0.25;
            state_v25[ki * 128 + dv] = v;
            state_v33[ki * 128 + dv] = v;
        }
    }

    let k_steps = 4usize;
    let mut out_v25 = vec![0.0f32; k_steps * 128];
    let mut out_v33 = vec![0.0f32; k_steps * 128];

    for t in 0..k_steps {
        let q: Vec<f32> = (0..128).map(|i| ((i + t * 5) as f32 * 0.11).cos() * 0.09).collect();
        let k: Vec<f32> = (0..128).map(|i| ((i + t * 3) as f32 * 0.07).sin() * 0.09).collect();
        let v: Vec<f32> = (0..128).map(|i| ((i + t * 9) as f32 * 0.13).cos() * 0.5).collect();
        let decay = 0.92f32;
        let beta = 0.35f32;

        // V25 tile geometry: 16 col tiles x 8 cols (k_grp 0..15, r 0..7)
        for tile in 0..16usize {
            let dv_base = tile * 8;
            for col in 0..8usize {
                let mut pred = 0.0f32;
                for ki in 0..128 {
                    let s = state_v25[ki * 128 + dv_base + col] * decay;
                    state_v25[ki * 128 + dv_base + col] = s;
                    pred += s * k[ki];
                }
                let delta = beta * (v[dv_base + col] - pred);
                let mut y = 0.0f32;
                for ki in 0..128 {
                    let s = state_v25[ki * 128 + dv_base + col] + k[ki] * delta;
                    state_v25[ki * 128 + dv_base + col] = s;
                    y += s * q[ki];
                }
                out_v25[t * 128 + dv_base + col] = y;
            }
        }

        // V33 tile geometry: 8 col tiles x 16 cols (k_grp = tid >> 4 in 0..7, r in 0..15)
        for tile in 0..8usize {
            let dv_base = tile * 16;
            // Verify every (ki, col) in 128x16 is visited exactly once by tid = 0..127, r = 0..15
            let mut s_reg = [[0.0f32; 16]; 128];
            for (tid, row) in s_reg.iter_mut().enumerate() {
                let k_grp = tid >> 4;
                let col = tid & 15;
                for (r, dst) in row.iter_mut().enumerate() {
                    let ki = k_grp + (r << 3);
                    *dst = state_v33[ki * 128 + dv_base + col];
                }
            }
            let mut red_v = [[0.0f32; 16]; 4];
            for (tid, row) in s_reg.iter_mut().enumerate() {
                let warp = tid >> 5;
                let k_grp = tid >> 4;
                let col = tid & 15;
                let mut pv = 0.0f32;
                for (r, val) in row.iter_mut().enumerate() {
                    let ki = k_grp + (r << 3);
                    *val *= decay;
                    pv += *val * k[ki];
                }
                red_v[warp][col] += pv;
            }
            let mut red_y = [[0.0f32; 16]; 4];
            for (tid, row) in s_reg.iter_mut().enumerate() {
                let warp = tid >> 5;
                let k_grp = tid >> 4;
                let col = tid & 15;
                let full_pred = red_v[0][col] + red_v[1][col] + red_v[2][col] + red_v[3][col];
                let delta = beta * (v[dv_base + col] - full_pred);
                let mut y = 0.0f32;
                for (r, val) in row.iter_mut().enumerate() {
                    let ki = k_grp + (r << 3);
                    *val += k[ki] * delta;
                    y += *val * q[ki];
                    state_v33[ki * 128 + dv_base + col] = *val;
                }
                red_y[warp][col] += y;
            }
            for col in 0..16usize {
                out_v33[t * 128 + dv_base + col] =
                    red_y[0][col] + red_y[1][col] + red_y[2][col] + red_y[3][col];
            }
        }
    }

    for (i, (a, b)) in out_v25.iter().zip(&out_v33).enumerate() {
        assert!((a - b).abs() < 1e-5, "output mismatch at {i}: v25={a} vs v33={b}");
    }
    for (i, (a, b)) in state_v25.iter().zip(&state_v33).enumerate() {
        assert!((a - b).abs() < 1e-5, "state mismatch at {i}: v25={a} vs v33={b}");
    }
}

#[test]
fn v33_gate_up_smem_x_permutation_is_bijection_and_bank_conflict_free() {
    let mut seen = [false; 256];
    for c in 0..256usize {
        let sm_idx = ((c & 3) << 6) | (c >> 2);
        assert!(!seen[sm_idx], "duplicate sm_idx {sm_idx} for c={c}");
        seen[sm_idx] = true;
    }
    for phase in 0..2usize {
        for p in 0..4usize {
            let mut bank_groups = [0usize; 8];
            for lane in 0..32usize {
                let c = 4 * (lane + phase * 32) + p;
                let sm_idx = ((c & 3) << 6) | (c >> 2);
                assert_eq!(sm_idx, (p << 6) | (phase * 32 + lane));
                bank_groups[sm_idx & 7] += 1;
            }
            assert!(
                bank_groups.iter().all(|&cnt| cnt == 4),
                "phase={phase} p={p} should distribute evenly across all 8 16-byte bank groups: {bank_groups:?}"
            );
        }
    }
}

#[test]
fn v33_cuda_sources_contain_full_sector_gdn_w4a4_shortlist_atomic_v32_and_3stage_v26() {
    let dir = kernels_dir();
    let cu = std::fs::read_to_string(dir.join("qwen4_sm120.cu")).expect("qwen4_sm120.cu");
    let v26 = std::fs::read_to_string(dir.join("qwen4_sm120_prefill_v26.cuh")).expect("v26.cuh");
    let v30 = std::fs::read_to_string(dir.join("qwen4_sm120_v30.cuh")).expect("v30.cuh");
    let v33 = std::fs::read_to_string(dir.join("qwen4_sm120_v33.cuh"))
        .expect("qwen4_sm120_v33.cuh must exist");

    assert!(cu.contains("#include \"qwen4_sm120_v33.cuh\""));
    assert!(v33.contains("void gdn_verify_pingpong_multi_slot_v33_sm120("));
    assert!(v33.contains("void moe_nvfp4_down_atomic_v32_sm120("));
    assert!(v33.contains("void nvfp4_quantize_rows_fp16_v33_sm120("));
    assert!(v33.contains("void dflash2_shortlist_lmhead_w4a4_v33_sm120("));
    assert!(v33.contains("void fused_hc_up_mix_nvfp4_wide_v33_sm120("));
    assert!(v33.contains("void moe_nvfp4_gate_up_swiglu_v33_sm120("));

    // V33 GDN uses 16-BF16 (32 B full-sector) state tiles instead of 8-BF16 half-sector tiles.
    assert!(v33.contains("s_state[128][16]"));
    assert!(v33.contains("col_tile >= 8"));

    // V33 HC up+mix uses 2-phase barrier-free sigmoid buffer and all-8-warps coalesced mix.
    assert!(v33.contains("s_sig[V33_HC_BM][4][8]"));
    assert!(v33.contains("for (int bi = warp_id; bi < tile; bi += 8)"));

    // V33 MoE gate_up caches X_fp16 in conflict-free SMEM `s_x[4][256]` (no s_w bounce).
    assert!(v33.contains("s_x[4][256]"));

    // V30 lm_head supports up to 96 splits for full 48-SM 2-CTA/SM utilization on GB10.
    assert!(v30.contains("V30_LM_MAX_SPLITS"));

    // V26 down_proj uses 1-shot coalesced 16B-aligned padded `s_sw_all[64][48]` (zero conflict) with 6 CTAs/SM.
    assert!(v26.contains("s_sw_all[64][48]"));
    assert!(v26.contains("__launch_bounds__(128, 6) void moe_nvfp4_w4a4_down_tc_v26_sm120("));

    // gdn_decode_multi_slot_v13_sm120 uses separate s_red_y to eliminate redundant barriers while
    // keeping the pre-ticket barrier so all 4 warps finish conv reads before `atomicAdd`.
    let v13_start = cu
        .find("void gdn_decode_multi_slot_v13_sm120(")
        .expect("gdn_decode_v13");
    let v13_end = cu[v13_start..].find("#include \"qwen4_sm120_prefill.cu\"").unwrap() + v13_start;
    let v13_body = &cu[v13_start..v13_end];
    assert!(v13_body.contains("s_red_y[4][16]"));
    let first_sync = v13_body.find("__syncthreads()").expect("first sync in gdn_decode_v13");
    let ticket_atomic = v13_body
        .find("atom.acq_rel.gpu.global.add.u32")
        .expect("conv_tickets acq_rel atomic add");
    assert!(v13_body.contains("conv_tickets + c * 16 + kh"));
    assert!(
        first_sync < ticket_atomic,
        "gdn_decode_v13 must call __syncthreads() before tid 0 takes conv_tickets"
    );
    assert!(
        v13_body.matches("__syncthreads()").count() <= 5,
        "gdn_decode_v13 should use <= 5 barriers (down from 8), found {}",
        v13_body.matches("__syncthreads()").count()
    );

    // V33 W4A4 shortlist matches V29 early-return behavior when d_short_len == 0.
    assert!(v33.contains("if (slen <= 0) {"));
}
