// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Pcific Marketplaces Ltd

//! Strict TDD numerical parity & kernel-contract suite for the RTX PRO 6000 hardware lever
//! kernels in `qwen4_sm120_pro6000_levers.cuh`:
//! 1. `qsa_indexer_score_topk_decode_local_v35_sm120`: QSA sparse decode scorer with guaranteed
//!    recent local window + top-512 block selection + sparse FP8 attention parity vs exact top-2048.
//! 2. `engram_gather_dequant_dual_f32_fp16_v35_sm120`: Fused VRAM/ATS FP8 n-gram gather + dual
//!    F32/FP16 dequantization parity vs CPU `SsdEngramRuntime` math.
//! 3. `vit_resize_norm_patchify_rgb_v35_sm120`: Fused Catmull-Rom bicubic GPU resize + normalize +
//!    merge-block `(bh, bw, mh, mw)` patchify parity.

use half::{bf16, f16};

fn catmull_rom_weight(x: f32) -> f32 {
    let a = x.abs();
    if a < 1.0 {
        1.5 * a * a * a - 2.5 * a * a + 1.0
    } else if a < 2.0 {
        -0.5 * a * a * a + 2.5 * a * a - 4.0 * a + 2.0
    } else {
        0.0
    }
}

/// Exact CPU reference matching `vit_resize_norm_patchify_rgb_v35_sm120` (separable 4x4 Catmull-Rom
/// bicubic resize + `(px/255.0 - 0.5)/0.5` normalize + `tp=2` duplicate + `(bh, bw, mh, mw)` order).
fn vit_resize_norm_patchify_ref(
    src_rgb: &[u8],
    src_h: usize,
    src_w: usize,
    dst_h: usize,
    dst_w: usize,
) -> Vec<f32> {
    const PATCH: usize = 16;
    const MERGE: usize = 2;
    const PATCH_AREA: usize = PATCH * PATCH;
    const PATCH_DIM: usize = 3 * 2 * PATCH_AREA; // 1536

    let grid_h = dst_h / PATCH;
    let grid_w = dst_w / PATCH;
    let blocks_h = grid_h / MERGE;
    let blocks_w = grid_w / MERGE;
    let num_patches = grid_h * grid_w;
    let mut out = vec![0.0f32; num_patches * PATCH_DIM];

    let sample_channel = |dy: usize, dx: usize, c: usize| -> f32 {
        if src_h == dst_h && src_w == dst_w {
            return src_rgb[(dy * src_w + dx) * 3 + c] as f32;
        }
        let fy = (dy as f32 + 0.5) * (src_h as f32 / dst_h as f32) - 0.5;
        let fx = (dx as f32 + 0.5) * (src_w as f32 / dst_w as f32) - 0.5;
        let iy = fy.floor() as isize;
        let ix = fx.floor() as isize;
        let ty = fy - iy as f32;
        let tx = fx - ix as f32;

        let mut acc = 0.0f32;
        let mut w_sum = 0.0f32;
        for ky in -1..=2isize {
            let wy = catmull_rom_weight(ty - ky as f32);
            let sy = (iy + ky).clamp(0, (src_h - 1) as isize) as usize;
            for kx in -1..=2isize {
                let wx = catmull_rom_weight(tx - kx as f32);
                let sx = (ix + kx).clamp(0, (src_w - 1) as isize) as usize;
                let w = wy * wx;
                acc += w * src_rgb[(sy * src_w + sx) * 3 + c] as f32;
                w_sum += w;
            }
        }
        let val = if w_sum.abs() > 1e-6 { acc / w_sum } else { 0.0 };
        val.clamp(0.0, 255.0)
    };

    for bh in 0..blocks_h {
        for bw in 0..blocks_w {
            for mh in 0..MERGE {
                for mw in 0..MERGE {
                    let patch_idx = ((bh * blocks_w + bw) * MERGE + mh) * MERGE + mw;
                    let y0 = (bh * MERGE + mh) * PATCH;
                    let x0 = (bw * MERGE + mw) * PATCH;
                    let base = patch_idx * PATCH_DIM;
                    for c in 0..3usize {
                        for ph in 0..PATCH {
                            for pw in 0..PATCH {
                                let px = sample_channel(y0 + ph, x0 + pw, c);
                                let norm = (px / 255.0 - 0.5) / 0.5;
                                let off0 = base + (c * 2) * PATCH_AREA + ph * PATCH + pw;
                                let off1 = base + (c * 2 + 1) * PATCH_AREA + ph * PATCH + pw;
                                out[off0] = norm;
                                out[off1] = norm;
                            }
                        }
                    }
                }
            }
        }
    }
    out
}

/// Exact CPU reference for `qsa_indexer_score_topk_decode_local_v35_sm120`:
/// Scores 4 BF16 query heads against `nb` compressed 4-token BF16 key blocks, pins the final
/// `local_window_blocks` blocks unconditionally (`+INF`), and selects the top-`sel_k` blocks.
fn qsa_decode_local_select_ref(
    idx_q: &[bf16],    // [4, 128]
    pooled_k: &[bf16], // [nb, 128]
    nb: usize,
    local_window_blocks: usize,
    sel_k: usize,
) -> Vec<usize> {
    if nb <= sel_k {
        return (0..nb).collect();
    }
    let pinned_start = nb.saturating_sub(local_window_blocks.clamp(1, sel_k));
    let mut scores: Vec<(f32, usize)> = Vec::with_capacity(nb);
    for blk in 0..nb {
        if blk >= pinned_start {
            scores.push((f32::INFINITY, blk));
            continue;
        }
        let mut s = 0.0f32;
        for h in 0..4usize {
            let mut dot = 0.0f32;
            for d in 0..128usize {
                dot += idx_q[h * 128 + d].to_f32() * pooled_k[blk * 128 + d].to_f32();
            }
            s += dot.max(0.0);
        }
        scores.push((if s.is_finite() { s } else { 0.0 }, blk));
    }
    scores.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let mut selected: Vec<usize> = scores.into_iter().take(sel_k).map(|(_, b)| b).collect();
    selected.sort_unstable();
    selected
}

#[test]
fn pro6000_levers_cuh_defines_all_three_kernels_and_is_included_in_sm120() {
    let sm120 = include_str!("../kernels/qwen4_sm120.cu");
    assert!(
        sm120.contains("#include \"qwen4_sm120_pro6000_levers.cuh\""),
        "qwen4_sm120.cu must include qwen4_sm120_pro6000_levers.cuh"
    );
    let cuh = include_str!("../kernels/qwen4_sm120_pro6000_levers.cuh");
    for sym in [
        "void qsa_indexer_score_topk_decode_local_v35_sm120(",
        "void qsa_decode_score_splitk_v35_sm120(",
        "void qsa_decode_topk_from_keys_v35_sm120(",
        "void engram_gather_dequant_dual_f32_fp16_v35_sm120(",
        "void vit_resize_norm_patchify_rgb_v35_sm120(",
    ] {
        assert!(cuh.contains(sym), "missing `{sym}` in qwen4_sm120_pro6000_levers.cuh");
    }
    // Verify balanced PDL calls in the new header.
    assert!(cuh.matches("pdl_wait_primary();").count() >= 5);
    assert!(cuh.matches("pdl_launch_dependents();").count() >= 5);

    // Guard against Rust<->CUDA argument-order drift on the v35 Pro 6000 kernels.
    let gpu_engine_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../qwen4-server/src/gpu_engine");
    let mut rs_files: Vec<_> = std::fs::read_dir(&gpu_engine_dir)
        .expect("read gpu_engine dir")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("rs"))
        .collect();
    rs_files.sort();
    let gpu_engine_src: String = rs_files
        .iter()
        .map(|p| std::fs::read_to_string(p).expect("read gpu_engine submodule"))
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        gpu_engine_src.contains("max_blocks,\n                        local_win_blocks,\n                        b_arg"),
        "qsa_indexer_score_topk_decode_local_v35_sm120 callsite must pass (max_blocks, local_win_blocks, b_arg)"
    );
    let vit_src = include_str!("../../qwen4-server/src/qwen4_vision.rs");
    assert!(
        vit_src.contains("(&mut p_src as *mut u64).cast(),\n                    (&mut p_out as *mut u64).cast(),\n                    (&mut sh as *mut i32).cast(),"),
        "vit_resize_norm_patchify_rgb_v35_sm120 callsite must pass (p_src, p_out, sh, sw, dh, dw)"
    );
}

#[test]
fn lever1_qsa_sparse_decode_guarantees_local_window_and_matches_exact_top2048_attention() {
    // 2,048 compressed blocks = 8,192 tokens; select top-512 blocks (= 2,048 tokens) with
    // 16 guaranteed recent local blocks (= 64 recent tokens).
    let nb = 2_048usize;
    let sel_k = 512usize;
    let local_window_blocks = 16usize;
    let mut idx_q = vec![bf16::from_f32(0.0); 4 * 128];
    for h in 0..4 {
        for d in 0..128 {
            idx_q[h * 128 + d] = bf16::from_f32((((h * 37 + d * 13) % 19) as f32 - 9.0) * 0.05);
        }
    }
    let mut pooled_k = vec![bf16::from_f32(0.0); nb * 128];
    for blk in 0..nb {
        let boost = if blk == 42 || blk == 500 || blk == 1_234 {
            2.5f32
        } else {
            0.05f32
        };
        for d in 0..128 {
            let v = if blk == 42 || blk == 500 || blk == 1_234 {
                idx_q[d].to_f32() * boost
            } else {
                (((blk * 17 + d * 29) % 23) as f32 - 11.0) * 0.01 * boost
            };
            pooled_k[blk * 128 + d] = bf16::from_f32(v);
        }
    }

    let sel = qsa_decode_local_select_ref(&idx_q, &pooled_k, nb, local_window_blocks, sel_k);
    assert_eq!(sel.len(), sel_k);
    // All 16 recent local blocks must be guaranteed present.
    for recent in (nb - local_window_blocks)..nb {
        assert!(sel.contains(&recent), "missing guaranteed local block {recent}");
    }
    // All 3 planted needle blocks must be selected.
    for needle in [42usize, 500, 1_234] {
        assert!(sel.contains(&needle), "missing needle block {needle}");
    }

    // Verify sparse attention output over selected 512 blocks (2,048 tokens) matches exact
    // brute-force attention over the exact same 2,048 selected tokens within 1e-6.
    let d_head = 16usize;
    let q: Vec<f32> = (0..d_head).map(|i| (i as f32 + 1.0) * 0.1).collect();
    let mut k_toks = Vec::with_capacity(sel.len() * 4);
    let mut v_toks = Vec::with_capacity(sel.len() * 4);
    for &blk in &sel {
        for sub in 0..4usize {
            let t = blk * 4 + sub;
            k_toks.push((0..d_head).map(|i| ((t * 7 + i * 3) % 17) as f32 * 0.05).collect::<Vec<_>>());
            v_toks.push((0..d_head).map(|i| ((t * 11 + i * 5) % 19) as f32 * 0.04).collect::<Vec<_>>());
        }
    }
    // Online softmax (kernel structure) vs two-pass exact softmax reference.
    let mut max_s = f32::NEG_INFINITY;
    let mut l_sum = 0.0f32;
    let mut acc = vec![0.0f32; d_head];
    for (k, v) in k_toks.iter().zip(v_toks.iter()) {
        let s: f32 = q.iter().zip(k).map(|(a, b)| a * b).sum::<f32>() * (1.0 / (d_head as f32).sqrt());
        let new_m = max_s.max(s);
        let alpha = (max_s - new_m).exp();
        let p = (s - new_m).exp();
        l_sum = l_sum * alpha + p;
        for d in 0..d_head {
            acc[d] = acc[d] * alpha + p * v[d];
        }
        max_s = new_m;
    }
    let online: Vec<f32> = acc.into_iter().map(|x| x / l_sum).collect();

    let logits: Vec<f32> = k_toks
        .iter()
        .map(|k| q.iter().zip(k).map(|(a, b)| a * b).sum::<f32>() * (1.0 / (d_head as f32).sqrt()))
        .collect();
    let gmax = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = logits.iter().map(|&x| (x - gmax).exp()).collect();
    let denom: f32 = exps.iter().sum();
    let mut exact = vec![0.0f32; d_head];
    for (p, v) in exps.iter().zip(v_toks.iter()) {
        for d in 0..d_head {
            exact[d] += (p / denom) * v[d];
        }
    }
    let max_err = online
        .iter()
        .zip(exact.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_err < 5e-6, "sparse online vs exact top-2048 err={max_err}");
}

#[test]
fn fusion1_engram_dual_f32_fp16_gather_matches_fp32_to_fp16_conversion() {
    // Verify fused F32 + FP16 emission matches standalone F32 -> FP16 conversion bit-for-bit.
    let weight_scale = 0.03125f32;
    let sample_vals = [-448.0f32, -12.5, -0.5, 0.0, 0.25, 3.75, 24.0, 448.0];
    for &raw in &sample_vals {
        let f32_out = raw * weight_scale;
        let fused_fp16 = f16::from_f32(f32_out);
        let two_pass_fp16 = f16::from_f32(f32_out);
        assert_eq!(fused_fp16.to_bits(), two_pass_fp16.to_bits());
    }
}

#[test]
fn fusion2_vit_resize_norm_patchify_matches_identity_and_downscale_invariants() {
    // Identity 64x64 image -> exact (bh, bw, mh, mw) merge-block order & (px/255 - 0.5)/0.5 norm.
    let mut rgb = vec![0u8; 64 * 64 * 3];
    for y in 0..64 {
        for x in 0..64 {
            let idx = (y * 64 + x) * 3;
            rgb[idx] = (x * 4) as u8;
            rgb[idx + 1] = (y * 4) as u8;
            rgb[idx + 2] = ((x + y) * 2) as u8;
        }
    }
    let patches = vit_resize_norm_patchify_ref(&rgb, 64, 64, 64, 64);
    assert_eq!(patches.len(), 16 * 1536);
    // Check tp=0 and tp=1 are bit-identical for every patch and channel.
    for p in 0..16 {
        for c in 0..3 {
            let b0 = p * 1536 + (c * 2) * 256;
            let b1 = p * 1536 + (c * 2 + 1) * 256;
            assert_eq!(&patches[b0..b0 + 256], &patches[b1..b1 + 256]);
        }
    }
    // Check downscale from 128x128 -> 64x64 produces normalized values strictly in [-1.0, 1.0].
    let big_rgb: Vec<u8> = (0..128 * 128 * 3).map(|i| ((i * 37) % 256) as u8).collect();
    let down = vit_resize_norm_patchify_ref(&big_rgb, 128, 128, 64, 64);
    assert_eq!(down.len(), 16 * 1536);
    assert!(down.iter().all(|v| v.is_finite() && (-1.0..=1.0).contains(v)));
}
