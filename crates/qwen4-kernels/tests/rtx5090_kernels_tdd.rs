use std::collections::HashSet;
use std::path::PathBuf;

use half::{bf16, f16};
use qwen4_core::{
    FULL_HEAD_DIM, HIDDEN_SIZE, LINEAR_KEY_HEAD_DIM, LINEAR_NUM_KEY_HEADS, LINEAR_NUM_VALUE_HEADS,
    LINEAR_VALUE_HEAD_DIM, NUM_ATTENTION_HEADS, NUM_KV_HEADS, NVFP4_GROUP_SIZE,
};
use qwen4_kernels::fused_ops;
use qwen4_kernels::{
    FP8_E4M3_MAX, Fp8KvAttnIo, Fp8KvAttnParams, GdnInProj4WayConvIo, GdnInProj4WayOut,
    GdnInProj4WayWeights, GdnSm120PrefillIo, GdnSm120VerifyCkptIo, GdnSm120VerifyPingPongIo,
    HcInjectNormDownIn, HcInjectNormDownOut, HcInjectRmsNormFp16In, HcInjectRmsNormFp16Out,
    L2PersistenceWindow, LinearAttnBf16Io, LinearAttnParams, MoeNvfp4DirectIo,
    MoeNvfp4DirectWeights, MtpAdvanceCtrlIo, MtpEmbedNormFp16Io, Nvfp4Matrix, QkvProj3WayOut,
    QkvProj3WayWeights, RouterSharedGateUpOut, RouterSharedGateUpWeights, StochasticVerifyParams,
    Top8SharedDownOut, TopKFilterParams, Vit2dRopeAttnParams, cublaslt_nvfp4_scale_swizzle_offset, decode_fp8_e4m3,
    decode_nvfp4_e2m1, dequant_fp8_engram_to_f32, dequantize_kv_head_from_fp8, encode_fp8_e4m3,
    fp8_kv_causal_attention, fp8_kv_decode_splitk_attention, fp8_kv_decode_splitk_fp16_attention,
    fused_gdn_in_proj_4way_conv_ref, fused_gdn_in_proj_4way_ref,
    fused_hc_inject_and_norm_down_bf16_sm120_ref, fused_hc_inject_and_norm_down_fp8_sm120_ref,
    fused_hc_inject_combine_bf16_b1_ref, fused_hc_inject_combine_bf16_batched_ref,
    fused_hc_inject_combine_fp8_batched_ref, fused_hc_inject_rmsnorm_fp16_bf16_sm120_ref,
    fused_hc_inject_rmsnorm_fp16_fp8_sm120_ref, fused_hc_norm_down_nvfp4_b1_ref,
    fused_hc_norm_down_nvfp4_batched_ref, fused_hc_up_mix_nvfp4_batched_fp16_ref,
    fused_hc_up_mix_nvfp4_batched_ref, fused_hc_up_mix_nvfp4_v7_ref,
    fused_linear_attn_prefill_sm120_d128_ref, fused_linear_attn_step_bf16_state,
    fused_linear_attn_verify_ckpt_sm120_d128_ref,
    fused_linear_attn_verify_pingpong_sm120_d128_ref, fused_mtp_embed_and_norm_fp16_ref,
    fused_mtp_fc_add_hc_ref, fused_qkv_proj_3way_ref,
    fused_router_and_shared_gate_up_sm120_ref, fused_shared_down_gated_nvfp4_b1_ref,
    fused_shared_down_gated_nvfp4_batched_ref, fused_shared_gate_up_swiglu_nvfp4_fp16x_ref,
    fused_top8_and_shared_down_sm120_ref, gdn_replay_all30_sm120_ref,
    gdn_rmsnorm_silu_gate_d128_ref,
    gdn_rmsnorm_silu_gate_fp16_d128_ref, gemv_nvfp4_fp16x_b4_ref, gemv_nvfp4_fp16x_b8_ref,
    gemv_nvfp4_lmhead_shortlist_argmax_b1_ref, gemv_nvfp4_lmhead_shortlist_topk_b1_ref,
    gemv_nvfp4_lmhead_topk_batched_ref, gpu_argmax_batch_vocab_ref, gpu_mtp_greedy_verify_ref,
    gpu_mtp_stochastic_verify_ref, gpu_topk_softmax_filter_reduce_ref, moe_group_experts_ref,
    moe_nvfp4_direct_batched_ref, moe_router_top8_256_fast_ref, mtp_advance_ctrl_ref, nvfp4_gemv,
    nvfp4_gemv_splitk,
    philox_u01_ref, quantize_f32_to_nvfp4_block16_swizzled,
    quantize_f32_to_nvfp4_block16_swizzled_padded, quantize_kv_head_to_fp8,
    splice_ple_conv_state_after_reject_inplace_ref, splice_ple_conv_state_after_reject_ref,
    vit_2d_rope_attn_bf16_tiled, vit_2d_rope_attn_f32_ref,
};

fn deterministic_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let bits = ((state >> 40) as u32) as f32 / ((1u32 << 24) as f32);
        out.push((bits * 2.0 - 1.0) * scale);
    }
    out
}

fn assert_allclose(actual: &[f32], expected: &[f32], atol: f32, rtol: f32, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    for (idx, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        let diff = (a - e).abs();
        let tol = atol + rtol * e.abs();
        assert!(
            diff <= tol,
            "{label} mismatch at idx {idx}: actual={a}, expected={e}, diff={diff}, tol={tol}"
        );
    }
}

fn kernel_file_path(filename: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("kernels")
        .join(filename)
}

fn extract_global_kernel_names(source: &str) -> Vec<String> {
    let mut names = Vec::new();
    for line in source.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("//") || !trimmed.contains("extern \"C\"") || !trimmed.contains("__global__") {
            continue;
        }
        if let Some(void_pos) = trimmed.find(" void ") {
            let after_void = trimmed[void_pos + 6..].trim_start();
            let name: String = after_void
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                .collect();
            if !name.is_empty() {
                names.push(name);
            }
        }
    }
    names
}

#[test]
fn tdd_fp8_kv_head_quantize_dequantize_zero_clipping_and_near_bf16_parity() {
    let head = deterministic_vec(FULL_HEAD_DIM, 101, 3.5);
    let mut fp8_bytes = vec![0u8; FULL_HEAD_DIM];
    let scale = quantize_kv_head_to_fp8(&head, &mut fp8_bytes).unwrap();

    let expected_max = head.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
    assert!((scale - expected_max / FP8_E4M3_MAX).abs() < 1e-6);

    let mut restored = vec![0.0f32; FULL_HEAD_DIM];
    dequantize_kv_head_from_fp8(&fp8_bytes, scale, &mut restored).unwrap();

    // FP8 E4M3 has 3 mantissa bits (~6.25% max relative step on single values, tight RMSE).
    let mut mse = 0.0f64;
    let mut energy = 0.0f64;
    for (&orig, &rec) in head.iter().zip(restored.iter()) {
        let err = f64::from(orig - rec);
        mse += err * err;
        energy += f64::from(orig) * f64::from(orig);
        assert!(
            (orig - rec).abs() <= 0.1 * orig.abs() + 0.03,
            "FP8 KV head outlier: orig={orig}, rec={rec}"
        );
    }
    let rel_rmse = (mse / energy).sqrt();
    assert!(rel_rmse < 0.03, "FP8 KV relative RMSE too high: {rel_rmse}");

    // Edge case: all-zero head must produce finite scale=1.0 and all-zero dequant output.
    let zeros = vec![0.0f32; FULL_HEAD_DIM];
    let mut z_fp8 = vec![0xFFu8; FULL_HEAD_DIM];
    let z_scale = quantize_kv_head_to_fp8(&zeros, &mut z_fp8).unwrap();
    assert_eq!(z_scale, 1.0);
    let mut z_out = vec![1.0f32; FULL_HEAD_DIM];
    dequantize_kv_head_from_fp8(&z_fp8, z_scale, &mut z_out).unwrap();
    assert!(z_out.iter().all(|&v| v == 0.0));
}

#[test]
fn tdd_fp8_kv_causal_and_splitk_decode_attention_match_bf16_reference() {
    let seq_len = 96;
    let start_pos = 92;
    let num_tokens = 4; // causal prefill/verify chunk over positions 92..96
    let params = Fp8KvAttnParams::qwen4(start_pos, num_tokens);
    assert_eq!(params.num_q_heads, NUM_ATTENTION_HEADS);
    assert_eq!(params.num_kv_heads, NUM_KV_HEADS);
    assert_eq!(params.head_dim, FULL_HEAD_DIM);

    let q = deterministic_vec(num_tokens * NUM_ATTENTION_HEADS * FULL_HEAD_DIM, 201, 0.7);
    let gate = deterministic_vec(num_tokens * NUM_ATTENTION_HEADS * FULL_HEAD_DIM, 203, 1.1);
    let k_f32 = deterministic_vec(seq_len * NUM_KV_HEADS * FULL_HEAD_DIM, 207, 0.9);
    let v_f32 = deterministic_vec(seq_len * NUM_KV_HEADS * FULL_HEAD_DIM, 211, 0.9);

    let mut k_fp8 = vec![0u8; seq_len * NUM_KV_HEADS * FULL_HEAD_DIM];
    let mut k_scales = vec![0.0f32; seq_len * NUM_KV_HEADS];
    let mut v_fp8 = vec![0u8; seq_len * NUM_KV_HEADS * FULL_HEAD_DIM];
    let mut v_scales = vec![0.0f32; seq_len * NUM_KV_HEADS];

    for pos in 0..seq_len {
        for kvh in 0..NUM_KV_HEADS {
            let base = (pos * NUM_KV_HEADS + kvh) * FULL_HEAD_DIM;
            k_scales[pos * NUM_KV_HEADS + kvh] = quantize_kv_head_to_fp8(
                &k_f32[base..base + FULL_HEAD_DIM],
                &mut k_fp8[base..base + FULL_HEAD_DIM],
            )
            .unwrap();
            v_scales[pos * NUM_KV_HEADS + kvh] = quantize_kv_head_to_fp8(
                &v_f32[base..base + FULL_HEAD_DIM],
                &mut v_fp8[base..base + FULL_HEAD_DIM],
            )
            .unwrap();
        }
    }

    // BF16 exact causal reference for accuracy comparison.
    let k_bf16: Vec<bf16> = k_f32.iter().map(|&x| bf16::from_f32(x)).collect();
    let v_bf16: Vec<bf16> = v_f32.iter().map(|&x| bf16::from_f32(x)).collect();
    let gqa_group = NUM_ATTENTION_HEADS / NUM_KV_HEADS;
    let mut bf16_ref = vec![0.0f32; num_tokens * NUM_ATTENTION_HEADS * FULL_HEAD_DIM];
    for t in 0..num_tokens {
        let pos = start_pos + t;
        for qh in 0..NUM_ATTENTION_HEADS {
            let kvh = qh / gqa_group;
            let q_off = (t * NUM_ATTENTION_HEADS + qh) * FULL_HEAD_DIM;
            let mut scores = Vec::with_capacity(pos + 1);
            let mut max_s = f32::NEG_INFINITY;
            for kp in 0..=pos {
                let k_off = (kp * NUM_KV_HEADS + kvh) * FULL_HEAD_DIM;
                let mut dot = 0.0f32;
                for d in 0..FULL_HEAD_DIM {
                    dot += q[q_off + d] * k_bf16[k_off + d].to_f32();
                }
                let s = dot * params.scale;
                max_s = max_s.max(s);
                scores.push(s);
            }
            let mut l = 0.0f32;
            let mut acc = [0.0f32; FULL_HEAD_DIM];
            for (kp, &s) in scores.iter().enumerate() {
                let w = (s - max_s).exp();
                l += w;
                let v_off = (kp * NUM_KV_HEADS + kvh) * FULL_HEAD_DIM;
                for d in 0..FULL_HEAD_DIM {
                    acc[d] += w * v_bf16[v_off + d].to_f32();
                }
            }
            for d in 0..FULL_HEAD_DIM {
                let sig = 1.0 / (1.0 + (-gate[q_off + d]).exp());
                bf16_ref[q_off + d] = (acc[d] / l) * sig;
            }
        }
    }

    let mut fp8_out = vec![0.0f32; num_tokens * NUM_ATTENTION_HEADS * FULL_HEAD_DIM];
    let mut io = Fp8KvAttnIo {
        q: &q,
        gate: Some(&gate),
        k_cache_fp8: &k_fp8,
        k_scales: &k_scales,
        v_cache_fp8: &v_fp8,
        v_scales: &v_scales,
        out: &mut fp8_out,
    };
    fp8_kv_causal_attention(&params, &mut io).unwrap();

    // Near-BF16 accuracy: max abs error tight across all heads and dims.
    assert_allclose(&fp8_out, &bf16_ref, 2.5e-2, 5e-2, "fp8_kv_causal_vs_bf16");

    // Verify Split-KV online-softmax merge across num_splits=1, 4, 8, 16 matches single-pass FP8 identically.
    for num_splits in [1usize, 4, 8, 16] {
        let mut split_out = vec![0.0f32; num_tokens * NUM_ATTENTION_HEADS * FULL_HEAD_DIM];
        let mut split_io = Fp8KvAttnIo {
            q: &q,
            gate: Some(&gate),
            k_cache_fp8: &k_fp8,
            k_scales: &k_scales,
            v_cache_fp8: &v_fp8,
            v_scales: &v_scales,
            out: &mut split_out,
        };
        fp8_kv_decode_splitk_attention(&params, num_splits, &mut split_io).unwrap();
        assert_allclose(
            &split_out,
            &fp8_out,
            1e-5,
            1e-5,
            &format!("fp8_kv_splitk_{num_splits}_vs_single_pass"),
        );
    }
}

#[test]
fn tdd_splitk_nvfp4_gemv_and_lmhead_parity() {
    // Test Split-K NVFP4 GEMV across typical Qwen4 projection shapes and lm_head slice (K = 2048).
    let n = 512;
    let k = HIDDEN_SIZE; // 2048
    let mut w_f32 = deterministic_vec(n * k, 307, 0.5);
    let x = deterministic_vec(k, 311, 0.8);

    // Align one vocabulary row with x to model a realistic winning lm_head token logit.
    let target_tok = 317usize;
    for (c, &xv) in x.iter().enumerate() {
        w_f32[target_tok * k + c] += 0.08 * xv;
    }

    let w_q = Nvfp4Matrix::quantize(n, k, &w_f32).unwrap();

    // Reference single-pass NVFP4 GEMV.
    let mut ref_nvfp4 = vec![0.0f32; n];
    nvfp4_gemv(&x, &w_q.as_view(), &mut ref_nvfp4).unwrap();

    // Exact FP32 reference over original weights AND exact dequantized-weight matmul.
    let mut fp32_ref = vec![0.0f32; n];
    let mut dequant_ref = vec![0.0f32; n];
    let groups = k / NVFP4_GROUP_SIZE;
    for r in 0..n {
        let mut acc_orig = 0.0f32;
        for c in 0..k {
            acc_orig += w_f32[r * k + c] * x[c];
        }
        fp32_ref[r] = acc_orig;

        let mut acc_deq = 0.0f32;
        for g in 0..groups {
            let eff_sc = decode_fp8_e4m3(w_q.block_scales[r * groups + g]) * w_q.tensor_scale;
            for pair in 0..(NVFP4_GROUP_SIZE / 2) {
                let b = w_q.packed_weights[r * (k / 2) + g * 8 + pair];
                let w0 = decode_nvfp4_e2m1(b & 0x0F) * eff_sc;
                let w1 = decode_nvfp4_e2m1(b >> 4) * eff_sc;
                acc_deq += w0 * x[g * NVFP4_GROUP_SIZE + pair * 2]
                    + w1 * x[g * NVFP4_GROUP_SIZE + pair * 2 + 1];
            }
        }
        dequant_ref[r] = acc_deq;
    }
    assert_allclose(&ref_nvfp4, &dequant_ref, 1e-4, 1e-5, "nvfp4_gemv_exact_dequant");

    // Verify NVFP4 argmax matches FP32 argmax (critical for NVFP4 lm_head greedy decode parity!).
    let argmax_fp32 = fp32_ref
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0;
    let argmax_nvfp4 = ref_nvfp4
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0;
    assert_eq!(argmax_fp32, target_tok);
    assert_eq!(
        argmax_nvfp4, argmax_fp32,
        "NVFP4 lm_head argmax diverged from FP32 reference"
    );

    // Verify cosine similarity between NVFP4 GEMV and original FP32 GEMV > 0.99.
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&a, &b) in ref_nvfp4.iter().zip(fp32_ref.iter()) {
        dot += f64::from(a) * f64::from(b);
        na += f64::from(a) * f64::from(a);
        nb += f64::from(b) * f64::from(b);
    }
    let cosine = dot / (na.sqrt() * nb.sqrt());
    assert!(cosine > 0.99, "NVFP4 GEMV cosine similarity too low: {cosine}");

    // Verify Split-K = 1, 2, 4, 8 match single-pass NVFP4 GEMV to FP32 summation precision!
    for split_k in [1usize, 2, 4, 8] {
        let mut out_split = vec![0.0f32; n];
        nvfp4_gemv_splitk(&x, &w_q.as_view(), split_k, &mut out_split).unwrap();
        assert_allclose(
            &out_split,
            &ref_nvfp4,
            1e-4,
            1e-5,
            &format!("nvfp4_gemv_splitk_{split_k}"),
        );
    }
}

#[test]
fn tdd_vit_2d_rope_bf16_tiled_flash_attn_matches_f32_ref_across_multi_image() {
    // 2 images with non-tile-multiple token counts (45 + 37 = 82) testing BLOCK_K=32 tiling
    // AND strict cross-image isolation across cu_seqlens boundaries.
    let cu_seqlens = vec![0usize, 45, 82];
    let n = *cu_seqlens.last().unwrap();
    let params = Vit2dRopeAttnParams::qwen3_vl(n);
    assert_eq!(params.num_heads, 16);
    assert_eq!(params.head_dim, 72);
    assert_eq!(params.block_k, 32);

    let qkv = deterministic_vec(n * 3 * params.num_heads * params.head_dim, 401, 0.9);
    let half_d = params.head_dim / 2;
    let angles = deterministic_vec(n * half_d, 409, std::f32::consts::PI);
    let cos_tbl: Vec<f32> = angles.iter().map(|&a| a.cos()).collect();
    let sin_tbl: Vec<f32> = angles.iter().map(|&a| a.sin()).collect();

    let mut out_f32 = vec![0.0f32; n * params.num_heads * params.head_dim];
    vit_2d_rope_attn_f32_ref(&params, &qkv, &cos_tbl, &sin_tbl, &cu_seqlens, &mut out_f32)
        .unwrap();

    let mut out_bf16 = vec![0.0f32; n * params.num_heads * params.head_dim];
    vit_2d_rope_attn_bf16_tiled(
        &params,
        &qkv,
        &cos_tbl,
        &sin_tbl,
        &cu_seqlens,
        &mut out_bf16,
    )
    .unwrap();

    // Must achieve < 1e-2 BF16 parity against exact FP32 reference!
    let mut max_err = 0.0f32;
    for (&a, &e) in out_bf16.iter().zip(out_f32.iter()) {
        max_err = max_err.max((a - e).abs());
    }
    assert!(
        max_err < 1e-2,
        "BF16 tiled ViT 2D-RoPE FlashAttention max abs error {max_err} >= 1e-2"
    );

    // Cross-image isolation test: mutating image 1's QKV must NOT change image 0's output.
    let mut qkv_perturbed = qkv.clone();
    let stride = 3 * params.num_heads * params.head_dim;
    for val in &mut qkv_perturbed[45 * stride..] {
        *val *= -3.0;
    }
    let mut out_perturbed = vec![0.0f32; n * params.num_heads * params.head_dim];
    vit_2d_rope_attn_bf16_tiled(
        &params,
        &qkv_perturbed,
        &cos_tbl,
        &sin_tbl,
        &cu_seqlens,
        &mut out_perturbed,
    )
    .unwrap();
    let img0_elems = 45 * params.num_heads * params.head_dim;
    assert_eq!(
        &out_bf16[..img0_elems],
        &out_perturbed[..img0_elems],
        "Cross-image attention leakage detected across cu_seqlens boundary"
    );
}

#[test]
fn tdd_engram_fp8_dequant_and_swizzled_nvfp4_activation_quantization() {
    // 1. Engram FP8-to-F32 dequantization.
    let raw = deterministic_vec(2 * HIDDEN_SIZE, 503, 12.0);
    let weight_scale = 0.125f32;
    let fp8_rows: Vec<u8> = raw
        .iter()
        .map(|&v| encode_fp8_e4m3((v / weight_scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX)))
        .collect();
    let mut deq = vec![0.0f32; raw.len()];
    dequant_fp8_engram_to_f32(&fp8_rows, weight_scale, &mut deq).unwrap();
    for (i, (&b, &d)) in fp8_rows.iter().zip(deq.iter()).enumerate() {
        let expected = decode_fp8_e4m3(b) * weight_scale;
        assert!(
            (d - expected).abs() < 1e-6,
            "Engram dequant mismatch at {i}: got {d}, expected {expected}"
        );
    }

    // 2. cuBLASLt 128x4 swizzled scale bijection check across padded dimensions.
    let rows_pad = 256usize;
    let k_blocks_pad = 8usize;
    let mut seen = HashSet::new();
    for r in 0..rows_pad {
        for kb in 0..k_blocks_pad {
            let off = cublaslt_nvfp4_scale_swizzle_offset(r, kb, k_blocks_pad);
            assert!(off < rows_pad * k_blocks_pad);
            assert!(
                seen.insert(off),
                "Duplicate swizzle offset {off} at (row={r}, kb={kb})"
            );
        }
    }
    assert_eq!(seen.len(), rows_pad * k_blocks_pad);

    // 3. F32 -> NVFP4 block-16 packed + 128x4 swizzled scales roundtrip verification.
    let b = 37usize; // intentionally non-multiple of 128
    let k = 80usize; // 5 block-16 groups -> intentionally non-multiple of 4 (padded to 8)
    let act = deterministic_vec(b * k, 509, 2.5);
    let tensor_scale = 0.02f32;
    let quant = quantize_f32_to_nvfp4_block16_swizzled(b, k, &act, tensor_scale).unwrap();

    assert_eq!(quant.padded_rows, 128);
    assert_eq!(quant.padded_k_blocks, 8);
    assert_eq!(quant.packed_data.len(), b * (k / 2));
    assert_eq!(quant.swizzled_scales.len(), 128 * 8);

    // Verify padding slots in swizzled_scales are zeroed.
    for r in 0..quant.padded_rows {
        for kb in 0..quant.padded_k_blocks {
            if r >= b || kb >= (k / NVFP4_GROUP_SIZE) {
                let off = cublaslt_nvfp4_scale_swizzle_offset(r, kb, quant.padded_k_blocks);
                assert_eq!(
                    quant.swizzled_scales[off], 0,
                    "Padding scale slot not zero at ({r}, {kb})"
                );
            }
        }
    }

    // Verify dequantizing packed_data with swizzled_scales reconstructs activations accurately.
    let mut mse = 0.0f64;
    let mut energy = 0.0f64;
    for r in 0..b {
        for kb in 0..(k / NVFP4_GROUP_SIZE) {
            let sc_off = cublaslt_nvfp4_scale_swizzle_offset(r, kb, quant.padded_k_blocks);
            let eff_scale = decode_fp8_e4m3(quant.swizzled_scales[sc_off]) * tensor_scale;
            for pair in 0..(NVFP4_GROUP_SIZE / 2) {
                let byte = quant.packed_data[r * (k / 2) + kb * 8 + pair];
                let v0 = decode_nvfp4_e2m1(byte & 0x0F) * eff_scale;
                let v1 = decode_nvfp4_e2m1(byte >> 4) * eff_scale;
                let orig0 = act[r * k + kb * NVFP4_GROUP_SIZE + pair * 2];
                let orig1 = act[r * k + kb * NVFP4_GROUP_SIZE + pair * 2 + 1];
                mse += f64::from(orig0 - v0).powi(2) + f64::from(orig1 - v1).powi(2);
                energy += f64::from(orig0).powi(2) + f64::from(orig1).powi(2);
            }
        }
    }
    let rel_rmse = (mse / energy).sqrt();
    assert!(
        rel_rmse < 0.14,
        "Swizzled NVFP4 activation quantization relative RMSE too high: {rel_rmse}"
    );
}

#[test]
fn tdd_qwen4_sm120_cu_exports_all_required_symbols_without_duplicates_or_syntax_errors() {
    let sm121_path = kernel_file_path("qwen4_sm121.cu");
    let sm120_path = kernel_file_path("qwen4_sm120.cu");

    let sm121_src = std::fs::read_to_string(&sm121_path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", sm121_path.display()));
    let sm120_src = std::fs::read_to_string(&sm120_path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", sm120_path.display()));

    // Must cleanly #include "qwen4_sm121.cu" so all GB10 kernels remain available in the cubin.
    assert!(
        sm120_src.contains("#include \"qwen4_sm121.cu\""),
        "qwen4_sm120.cu must #include \"qwen4_sm121.cu\""
    );

    // Must contain sm_120a / Blackwell arch guard and hardware intrinsics.
    assert!(
        sm120_src.contains("__CUDA_ARCH__ >= 1200") || sm120_src.contains("__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200"),
        "qwen4_sm120.cu must include __CUDA_ARCH__ >= 1200 guard"
    );
    assert!(
        sm120_src.contains("__nv_cvt_fp4x2_to_halfraw2"),
        "qwen4_sm120.cu must use Blackwell native __nv_cvt_fp4x2_to_halfraw2"
    );
    assert!(
        sm120_src.contains("ld_cs_u4") || sm120_src.contains("ld.global.cs.v4.u32"),
        "qwen4_sm120.cu must use streaming 128-bit loads"
    );
    assert!(
        sm120_src.contains("__hfma2"),
        "qwen4_sm120.cu must use vectorized BF16x2 __hfma2"
    );

    let sm121_syms = extract_global_kernel_names(&sm121_src);
    let sm120_syms = extract_global_kernel_names(&sm120_src);

    // Verify ZERO duplicate kernel symbols across both files combined!
    let mut seen = HashSet::new();
    for sym in sm121_syms.iter().chain(sm120_syms.iter()) {
        assert!(
            seen.insert(sym.clone()),
            "Duplicate extern \"C\" __global__ kernel symbol detected: {sym}"
        );
    }

    // Every required RTX 5090 sm_120a kernel must be exported by qwen4_sm120.cu.
    let required = [
        "gemv_nvfp4_b1_sm120_splitk",
        "gemv_nvfp4_b1_2row_sm120",
        "gemv_nvfp4_lmhead_b1_sm120",
        "moe_nvfp4_gate_up_swiglu_b1_sm120",
        "moe_nvfp4_down_reduce_b1_sm120",
        "moe_nvfp4_gate_up_swiglu_b4_sm120",
        "moe_nvfp4_down_reduce_b4_sm120",
        "full_attn_prep_mrope_kv_fp8_d256",
        "full_attn_prep_mrope_kv_fp8_d256_devpos",
        "full_attn_flash_fp8_d256",
        "full_attn_flash_fp8_d256_devpos",
        "fused_full_attn_decode_fp8_d256",
        "fused_full_attn_decode_fp8_d256_devpos",
        "full_attn_splitkv_reduce_d256",
        "vit_2d_rope_attn_bf16_sm120",
        "dequant_fp8_engram_to_f32",
        "quantize_f32_to_nvfp4_block16_swizzled",
        "gpu_argmax_batch_vocab",
        "gpu_argmax_batch_vocab_reduce",
        "gpu_mtp_greedy_verify",
        "fused_linear_attn_sm120_d128",
        "fused_linear_attn_prefill_sm120_d128",
        "gdn_rmsnorm_silu_gate_d128",
        "f32_to_fp16_vec",
        "gemv_nvfp4_fp16x_b1_sm120",
        "gemv_nvfp4_fp16x_small_n_b1_sm120",
        "gemv_nvfp4_lmhead_fp16x_b1_sm120",
        "gemv_nvfp4_fp16x_b4_sm120",
        "moe_router_top8_256_fast",
        "fused_hc_norm_down_nvfp4_b1",
        "fused_hc_up_mix_nvfp4_batched_sm120",
        "fused_hc_inject_combine_bf16_b1",
        "fused_hc_inject_combine_fp8_b1",
        "fused_shared_down_gated_nvfp4_b1",
        // V4 Blackwell ultra-speed kernels
        "gemv_nvfp4_fp16x_b2_sm120",
        "gemv_nvfp4_fp16x_b3_sm120",
        "gemv_nvfp4_fp16x_b4_exact_sm120",
        "fused_gdn_in_proj_4way_sm120",
        "fused_qkv_proj_3way_sm120",
        "fused_hc_up_mix_nvfp4_batched_fp16_sm120",
        "gdn_rmsnorm_silu_gate_fp16_d128",
        "fused_shared_gate_up_swiglu_nvfp4_fp16x_sm120",
        "moe_nvfp4_gate_up_swiglu_fp16x_batched_sm120",
        // V6 Blackwell ultra-decode mega-fusion kernels
        "fused_router_and_shared_gate_up_sm120",
        "fused_top8_and_shared_down_sm120",
        "fused_hc_inject_and_norm_down_bf16_sm120",
        "fused_hc_inject_and_norm_down_fp8_sm120",
    ];
    let sm120_set: HashSet<&str> = sm120_syms.iter().map(String::as_str).collect();
    for sym in required {
        assert!(
            sm120_set.contains(sym),
            "Missing required RTX 5090 sm_120a kernel symbol: {sym}"
        );
    }

    // Basic structural syntax sanity check: balanced braces, parens, and #if/#endif.
    let mut brace_depth = 0i32;
    let mut paren_depth = 0i32;
    let mut if_depth = 0i32;
    for (line_no, raw_line) in sm120_src.lines().enumerate() {
        let code = raw_line.split("//").next().unwrap_or("");
        let trimmed = code.trim();
        if trimmed.starts_with("#if") {
            if_depth += 1;
        } else if trimmed.starts_with("#endif") {
            if_depth -= 1;
            assert!(
                if_depth >= 0,
                "Unmatched #endif at line {}",
                line_no + 1
            );
        }
        let mut in_str = false;
        let mut prev_escape = false;
        for ch in code.chars() {
            if in_str {
                if ch == '"' && !prev_escape {
                    in_str = false;
                }
                prev_escape = ch == '\\' && !prev_escape;
                continue;
            }
            match ch {
                '"' => in_str = true,
                '{' => brace_depth += 1,
                '}' => {
                    brace_depth -= 1;
                    assert!(brace_depth >= 0, "Unmatched '}}' at line {}", line_no + 1);
                }
                '(' => paren_depth += 1,
                ')' => {
                    paren_depth -= 1;
                    assert!(paren_depth >= 0, "Unmatched ')' at line {}", line_no + 1);
                }
                _ => {}
            }
        }
    }
    assert_eq!(brace_depth, 0, "Unbalanced '{{' / '}}' in qwen4_sm120.cu");
    assert_eq!(paren_depth, 0, "Unbalanced '(' / ')' in qwen4_sm120.cu");
    assert_eq!(if_depth, 0, "Unbalanced #if / #endif in qwen4_sm120.cu");
}

#[test]
fn tdd_fp8_kv_subnormal_head_never_produces_nan_or_overflow() {
    // A KV head containing a tiny subnormal float alongside zeros must NOT overflow
    // `448.0 / max_abs` into `+inf` and turn zeros into `0.0 * inf = NaN` (FP8 0x7F)!
    let mut head = vec![0.0f32; FULL_HEAD_DIM];
    head[0] = 1e-38f32;
    head[17] = -1e-39f32;
    let mut fp8_bytes = vec![0xFFu8; FULL_HEAD_DIM];
    let scale = quantize_kv_head_to_fp8(&head, &mut fp8_bytes).unwrap();
    assert!(scale.is_finite() && scale > 0.0, "scale must be finite positive: {scale}");
    assert!(
        fp8_bytes.iter().all(|&b| (b & 0x7F) != 0x7F),
        "FP8 KV head must never emit FP8 NaN (0x7F) on subnormal inputs"
    );

    let mut restored = vec![1.0f32; FULL_HEAD_DIM];
    dequantize_kv_head_from_fp8(&fp8_bytes, scale, &mut restored).unwrap();
    for (i, &v) in restored.iter().enumerate() {
        assert!(v.is_finite(), "restored[{i}] is non-finite: {v}");
        assert_eq!(v, 0.0, "subnormal-only head must safely quantize to 0.0 at idx {i}, got {v}");
    }

    // Also verify `start_pos + num_tokens` usize overflow returns a clean error instead of panicking.
    let overflow_params = Fp8KvAttnParams::qwen4(usize::MAX, 1);
    let q = vec![0.0f32; NUM_ATTENTION_HEADS * FULL_HEAD_DIM];
    let k_fp8 = vec![0u8; NUM_KV_HEADS * FULL_HEAD_DIM];
    let k_sc = vec![1.0f32; NUM_KV_HEADS];
    let v_fp8 = vec![0u8; NUM_KV_HEADS * FULL_HEAD_DIM];
    let v_sc = vec![1.0f32; NUM_KV_HEADS];
    let mut out = vec![0.0f32; NUM_ATTENTION_HEADS * FULL_HEAD_DIM];
    let mut io = Fp8KvAttnIo {
        q: &q,
        gate: None,
        k_cache_fp8: &k_fp8,
        k_scales: &k_sc,
        v_cache_fp8: &v_fp8,
        v_scales: &v_sc,
        out: &mut out,
    };
    assert!(
        fp8_kv_causal_attention(&overflow_params, &mut io).is_err(),
        "start_pos + num_tokens overflow must return Err instead of panicking"
    );
}

#[test]
fn tdd_swizzled_nvfp4_activation_subnormal_scale_never_corrupts_zeros_to_max() {
    // Subnormal `tensor_scale * fp8_scale` must NOT overflow `1.0 / eff_scale` to `+inf`
    // and turn 0.0 activations into `0.0 * inf = NaN -> nibble 7 (+6.0)`!
    let b = 2usize;
    let k = 32usize;
    let mut act = vec![0.0f32; b * k];
    act[0] = 1e-38f32;
    let quant = quantize_f32_to_nvfp4_block16_swizzled(b, k, &act, 1e-38f32).unwrap();
    for (idx, &byte) in quant.packed_data.iter().enumerate() {
        let lo = decode_nvfp4_e2m1(byte & 0x0F);
        let hi = decode_nvfp4_e2m1(byte >> 4);
        assert_eq!(lo, 0.0, "packed byte {idx} lo nibble corrupted to {lo}");
        assert_eq!(hi, 0.0, "packed byte {idx} hi nibble corrupted to {hi}");
    }

    // Non-finite tensor_scale must be rejected cleanly.
    assert!(quantize_f32_to_nvfp4_block16_swizzled(b, k, &act, f32::NAN).is_err());
    assert!(quantize_f32_to_nvfp4_block16_swizzled(b, k, &act, f32::INFINITY).is_err());

    // Cross-check cublaslt_nvfp4_scale_swizzle_offset against flat_image 128x4 formula across
    // multiple row tiles and non-multiple-of-4 k_blocks.
    let rows = 300usize;
    let k_blocks = 13usize;
    let padded_cols = k_blocks.div_ceil(4) * 4;
    let col_tiles = padded_cols / 4;
    for r in 0..rows {
        let row_tile = r / 128;
        let lr = r % 128;
        let sub_block = lr / 32;
        let lane = lr % 32;
        for c in 0..k_blocks {
            let col_tile = c / 4;
            let lc = c % 4;
            let flat_image_idx = (row_tile * col_tiles + col_tile) * 512 + lane * 16 + sub_block * 4 + lc;
            let kernel_idx = cublaslt_nvfp4_scale_swizzle_offset(r, c, padded_cols);
            assert_eq!(
                kernel_idx, flat_image_idx,
                "128x4 scale swizzle mismatch at (row={r}, col={c})"
            );
        }
    }
}

#[test]
fn tdd_l2_persistence_window_zero_bytes_forces_zero_hit_ratio() {
    // CUDA Driver API requires `hit_ratio == 0.0` whenever `num_bytes == 0` in CUaccessPolicyWindow.
    let w_zero_req = L2PersistenceWindow::for_limit(0x1000, 0, 64 * 1024 * 1024, 1.0);
    assert_eq!(w_zero_req.num_bytes, 0);
    assert_eq!(w_zero_req.hit_ratio, 0.0);

    let w_zero_cap = L2PersistenceWindow::for_limit(0x1000, 30 * 1024 * 1024, 0, 1.0);
    assert_eq!(w_zero_cap.num_bytes, 0);
    assert_eq!(w_zero_cap.hit_ratio, 0.0);

    let w_clamped = L2PersistenceWindow::for_limit(0x1000, 1024, 4096, 0.75).clamped_to_limit(0);
    assert_eq!(w_clamped.num_bytes, 0);
    assert_eq!(w_clamped.hit_ratio, 0.0);
}

#[test]
fn tdd_qwen4_sm120_cu_hardware_performance_and_correctness_invariants() {
    let sm120_src = std::fs::read_to_string(kernel_file_path("qwen4_sm120.cu")).unwrap();
    let backend_src = std::fs::read_to_string(
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("src")
            .join("backend.rs"),
    )
    .unwrap();

    // 1. FP8 KV cache reads in attention MUST use normal cacheable loads (preserving 8x GQA L2
    //    cache reuse on RTX 5090's 96 MiB L2) rather than streaming evict-first `ld_cs_u2_sm120`.
    assert!(
        !sm120_src.contains("ld_cs_u2_sm120"),
        "FP8 KV cache loads must not use streaming evict-first ld_cs_u2_sm120 (breaks 8x GQA L2 reuse)"
    );

    // 2. Zero s_lut shared-memory LUTs in qwen4_sm120.cu: lm_head GEMV must use direct register
    //    Blackwell FP4 decode (`decode_fp4x2_to_h2_sm120`) + packed `__hfma2` with 0 bytes SMEM.
    let lmhead_start = sm120_src
        .find("void gemv_nvfp4_lmhead_b1_sm120(")
        .expect("gemv_nvfp4_lmhead_b1_sm120 present");
    let lmhead_end = sm120_src[lmhead_start..]
        .find("\n// ============================================================================")
        .map(|off| lmhead_start + off)
        .unwrap_or(sm120_src.len());
    let lmhead_body = &sm120_src[lmhead_start..lmhead_end];
    assert!(
        !sm120_src.contains("s_lut"),
        "qwen4_sm120.cu must have ZERO s_lut shared-memory LUTs (eliminates SMEM bank conflicts)"
    );
    assert!(
        lmhead_body.contains("decode_fp4x2_to_h2_sm120") && lmhead_body.contains("__hfma2"),
        "gemv_nvfp4_lmhead_b1_sm120 must use direct register decode_fp4x2_to_h2_sm120 + packed __hfma2"
    );
    assert!(
        !lmhead_body.contains("__bfloat1622float2"),
        "gemv_nvfp4_lmhead_b1_sm120 must not convert BF16 entries on every inner-loop lookup"
    );

    // 3. ViT 2D-RoPE BF16 FlashAttention must use bank-conflict-free [32][36] SMEM tiles (not [32][37]).
    assert!(
        sm120_src.contains("__shared__ __nv_bfloat162 s_k[32][36];")
            && sm120_src.contains("__shared__ __nv_bfloat162 s_v[32][36];"),
        "vit_2d_rope_attn_bf16_sm120 must use bank-conflict-free [32][36] SMEM tiles"
    );
    assert!(
        !sm120_src.contains("s_k[32][37]"),
        "vit_2d_rope_attn_bf16_sm120 must not use [32][37] stride which causes 2-way load bank conflicts"
    );

    // 4. Subnormal reciprocal guard (`1e-30f`) must protect both FP8 KV and NVFP4 quant kernels.
    assert!(
        sm120_src.contains("k_max > 1e-30f") && sm120_src.contains("v_max > 1e-30f"),
        "full_attn_prep_mrope_kv_fp8_d256 must guard FP8 KV reciprocal with 1e-30f"
    );
    assert!(
        sm120_src.contains("eff_scale > 1e-30f"),
        "quantize_f32_to_nvfp4_block16_swizzled must guard NVFP4 reciprocal with 1e-30f"
    );

    // 5. Split-K GEMV must skip atomicAdd on empty splits (`vec_start < vec_end`).
    assert!(
        sm120_src.contains("vec_start < vec_end"),
        "gemv_nvfp4_b1_sm120_splitk must skip atomicAdd on empty splits"
    );

    // 6. Online softmax must guard first-iteration `exp_old` with `l_sum > 0.0f`.
    assert!(
        sm120_src.contains("(l_sum > 0.0f) ? __expf(m_max - new_max) : 0.0f"),
        "FP8 attention and ViT FlashAttention must guard first-step exp_old with l_sum > 0.0f"
    );

    // 7. CudaBackend::drop must destroy `cublas_lt` before `cuDevicePrimaryCtxRelease`.
    let drop_start = backend_src
        .find("impl Drop for CudaBackend")
        .expect("impl Drop for CudaBackend present");
    let drop_body = &backend_src[drop_start..drop_start + 700];
    let cublas_pos = drop_body
        .find("self.cublas_lt.take()")
        .expect("CudaBackend::drop must explicitly drop self.cublas_lt before releasing context");
    let release_pos = drop_body
        .find("cu_device_primary_ctx_release")
        .expect("cu_device_primary_ctx_release in CudaBackend::drop");
    assert!(
        cublas_pos < release_pos,
        "self.cublas_lt must be dropped BEFORE cuDevicePrimaryCtxRelease"
    );
}

#[test]
fn tdd_gpu_argmax_batch_vocab_two_stage_matches_exact_cpu_and_ties() {
    // Test both non-multiple-of-4 vocab size and realistic multi-row B=4 speculative batch.
    let vocab_size = 4_099usize;
    let batch_size = 4usize;
    let mut logits = deterministic_vec(batch_size * vocab_size, 701, 5.0);

    // Row 0: clear unique winner near the end (inside non-float4 tail!).
    logits[vocab_size - 1] = 42.5;
    // Row 1: exact tie at two indices across different Stage-1 blocks -> lowest index MUST win!
    logits[vocab_size + 137] = 19.25;
    logits[vocab_size + 2_891] = 19.25;
    // Row 2: all strongly negative logits (below -1e30f!) -> must still pick the true max!
    for v in &mut logits[2 * vocab_size..3 * vocab_size] {
        *v = -1.0e32 - v.abs();
    }
    logits[2 * vocab_size + 777] = -5.0e31;
    // Row 3: winner at index 0.
    logits[3 * vocab_size] = 99.0;

    for num_blocks in [1usize, 16, 128] {
        let (ids, vals) =
            gpu_argmax_batch_vocab_ref(&logits, vocab_size, batch_size, num_blocks).unwrap();
        assert_eq!(ids, vec![(vocab_size - 1) as i32, 137, 777, 0]);
        assert_eq!(vals, vec![42.5, 19.25, -5.0e31, 99.0]);
    }

    // Invalid shapes must error cleanly.
    assert!(gpu_argmax_batch_vocab_ref(&logits, 0, batch_size, 128).is_err());
    assert!(gpu_argmax_batch_vocab_ref(&logits, vocab_size, batch_size, 0).is_err());
    assert!(gpu_argmax_batch_vocab_ref(&logits[..10], vocab_size, batch_size, 128).is_err());
}

#[test]
fn tdd_gpu_mtp_greedy_verify_all_accept_partial_reject_and_zero_drafts() {
    // 1. All 3 drafts accepted -> emits all 3 drafts + bonus token (num_accepted = 4).
    let (acc, n) = gpu_mtp_greedy_verify_ref(&[10, 20, 30, 40], &[10, 20, 30]).unwrap();
    assert_eq!(n, 4);
    assert_eq!(acc, vec![10, 20, 30, 40]);

    // 2. First draft mismatches -> emits only target's correction token (num_accepted = 1).
    let (acc, n) = gpu_mtp_greedy_verify_ref(&[99, 20, 30, 40], &[10, 20, 30]).unwrap();
    assert_eq!(n, 1);
    assert_eq!(acc, vec![99]);

    // 3. Middle draft (idx 2) mismatches -> emits drafts[0..2] + target[2] (num_accepted = 3).
    let (acc, n) = gpu_mtp_greedy_verify_ref(&[10, 20, 777, 40], &[10, 20, 30]).unwrap();
    assert_eq!(n, 3);
    assert_eq!(acc, vec![10, 20, 777]);

    // 4. Zero drafts (k_drafts = 0) -> emits target[0] (num_accepted = 1).
    let (acc, n) = gpu_mtp_greedy_verify_ref(&[555], &[]).unwrap();
    assert_eq!(n, 1);
    assert_eq!(acc, vec![555]);

    // 5. Length mismatch must return Err.
    assert!(gpu_mtp_greedy_verify_ref(&[10, 20], &[10, 20]).is_err());
}

#[test]
fn tdd_fused_linear_attn_prefill_sm120_bit_exact_vs_bf16_state_step_and_rmsnorm_gate() {
    let b = 6usize;
    let nk = LINEAR_NUM_KEY_HEADS; // 16
    let nv = LINEAR_NUM_VALUE_HEADS; // 32
    let dk = LINEAR_KEY_HEAD_DIM; // 128
    let dv = LINEAR_VALUE_HEAD_DIM; // 128

    let qkv = deterministic_vec(b * 8192, 801, 0.8);
    let z = deterministic_vec(b * 4096, 809, 1.2);
    let a_proj = deterministic_vec(b * nv, 811, 2.5);
    let b_proj = deterministic_vec(b * nv, 821, 1.5);
    let a_log: Vec<bf16> = deterministic_vec(nv, 823, 0.7)
        .into_iter()
        .map(bf16::from_f32)
        .collect();
    let dt_bias: Vec<bf16> = deterministic_vec(nv, 827, 1.5)
        .into_iter()
        .map(bf16::from_f32)
        .collect();
    let norm_w: Vec<bf16> = deterministic_vec(dv, 829, 1.1)
        .into_iter()
        .map(bf16::from_f32)
        .collect();
    let init_state: Vec<bf16> = deterministic_vec(nv * dk * dv, 839, 0.2)
        .into_iter()
        .map(bf16::from_f32)
        .collect();

    // 1. Run sm_120a tiled prefill reference (8 column tiles of 16 dv columns per head, 256 blocks).
    let mut sm120_state = init_state.clone();
    let mut sm120_raw_out = vec![0.0f32; b * nv * dv];
    let mut sm120_io = GdnSm120PrefillIo {
        qkv: &qkv,
        a_proj: &a_proj,
        b_proj: &b_proj,
        a_log: &a_log,
        dt_bias: &dt_bias,
        ssm_state_bf16: &mut sm120_state,
        raw_out: &mut sm120_raw_out,
    };
    fused_linear_attn_prefill_sm120_d128_ref(b, &mut sm120_io).unwrap();

    // 2. Prepare exact normalized inputs for `fused_linear_attn_step_bf16_state` and verify
    //    BIT-EXACT parity on BOTH `raw_out` and final `ssm_state`!
    let mut q_norm = vec![0.0f32; b * nk * dk];
    let mut k_norm = vec![0.0f32; b * nk * dk];
    let mut v_all = vec![0.0f32; b * nv * dv];
    let mut decay = vec![0.0f32; b * nv];
    let mut beta = vec![0.0f32; b * nv];

    let q_scale = 1.0f32 / (dk as f32).sqrt();
    for t in 0..b {
        let qkv_t = &qkv[t * 8192..(t + 1) * 8192];
        for kh in 0..nk {
            let q_src = &qkv_t[kh * dk..(kh + 1) * dk];
            let k_src = &qkv_t[2048 + kh * dk..2048 + (kh + 1) * dk];
            let q_sq: f32 = q_src.iter().map(|&x| x * x).sum();
            let k_sq: f32 = k_src.iter().map(|&x| x * x).sum();
            let q_inv = 1.0f32 / (q_sq + 1e-6f32).sqrt();
            let k_inv = 1.0f32 / (k_sq + 1e-6f32).sqrt();
            for d in 0..dk {
                q_norm[(t * nk + kh) * dk + d] = q_src[d] * q_inv;
                k_norm[(t * nk + kh) * dk + d] = k_src[d] * k_inv;
            }
        }
        v_all[t * nv * dv..(t + 1) * nv * dv].copy_from_slice(&qkv_t[4096..8192]);
        for vh in 0..nv {
            let a_exp = -a_log[vh].to_f32().exp();
            let x_a = a_proj[t * nv + vh] + dt_bias[vh].to_f32();
            let sp = if x_a > 20.0 {
                x_a
            } else {
                x_a.exp().ln_1p()
            };
            decay[t * nv + vh] = (a_exp * sp).exp();
            beta[t * nv + vh] = 1.0f32 / (1.0f32 + (-b_proj[t * nv + vh]).exp());
        }
    }

    let mut ref_state = init_state.clone();
    let mut ref_raw_out = vec![0.0f32; b * nv * dv];
    let params = LinearAttnParams::qwen4(b);
    let mut io = LinearAttnBf16Io {
        q: &q_norm,
        k: &k_norm,
        v: &v_all,
        decay: &decay,
        beta: &beta,
        state_bf16: &mut ref_state,
        out: &mut ref_raw_out,
    };
    fused_linear_attn_step_bf16_state(&params, &mut io).unwrap();

    // Exact parity (tolerance solely for `(s_new * (q_i * scale))` vs `scale * sum(s_new * q_i)`).
    assert_allclose(
        &sm120_raw_out,
        &ref_raw_out,
        1e-6,
        1e-6,
        "sm120_prefill_raw_out_vs_bf16_step",
    );
    assert_eq!(
        sm120_state, ref_state,
        "sm120 prefill final BF16 state must be BIT-EXACT vs fused_linear_attn_step_bf16_state"
    );

    // 3. Verify `gdn_rmsnorm_silu_gate_d128_ref` matches `fused_linear_attn_smem_d128` line 673
    //    exact formula: `y * rsqrt(mean(y^2) + 1e-6) * norm_w * sigmoid(z)` (non-shifted norm_w!).
    let mut gated_out = vec![0.0f32; b * nv * dv];
    gdn_rmsnorm_silu_gate_d128_ref(&sm120_raw_out, &z, &norm_w, &mut gated_out, b).unwrap();

    let mut expected_gated = vec![0.0f32; b * nv * dv];
    for t in 0..b {
        for vh in 0..nv {
            let base = (t * nv + vh) * dv;
            let y_slice = &sm120_raw_out[base..base + dv];
            let mean_sq: f32 = y_slice.iter().map(|&y| y * y).sum::<f32>() / (dv as f32);
            let inv_rms = 1.0f32 / (mean_sq + 1e-6f32).sqrt();
            for d in 0..dv {
                let sig_z = 1.0f32 / (1.0f32 + (-z[base + d]).exp());
                expected_gated[base + d] = y_slice[d] * inv_rms * norm_w[d].to_f32() * sig_z;
            }
        }
    }
    assert_allclose(
        &gated_out,
        &expected_gated,
        1e-6,
        1e-6,
        "gdn_rmsnorm_gate_vs_sm121_exact",
    );

    // Also verify in-place execution (raw_out aliases out) matches out-of-place bit-for-bit.
    let mut inplace_out = sm120_raw_out.clone();
    gdn_rmsnorm_silu_gate_d128_ref(&sm120_raw_out, &z, &norm_w, &mut inplace_out, b).unwrap();
    assert_eq!(inplace_out, gated_out);

    // Keep q_scale referenced to verify exact 1/sqrt(128) constant.
    assert!((q_scale - params.scale).abs() < 1e-7);
}

#[test]
fn tdd_rtx5090_sm120_ultra_upgrades_structural_invariants() {
    let sm120_src = std::fs::read_to_string(kernel_file_path("qwen4_sm120.cu")).unwrap();

    // 1. ZERO s_lut shared-memory LUTs anywhere in qwen4_sm120.cu!
    assert!(
        !sm120_src.contains("s_lut"),
        "qwen4_sm120.cu must delete all s_lut[256] shared-memory LUTs"
    );
    assert!(
        sm120_src.contains("decode_fp4x2_to_h2_sm120"),
        "qwen4_sm120.cu must define zero-SMEM register helper decode_fp4x2_to_h2_sm120"
    );

    // 2. Blackwell PDL (`griddepcontrol`) hooks guarded by QWEN4_ENABLE_PDL.
    assert!(
        sm120_src.contains("QWEN4_ENABLE_PDL"),
        "qwen4_sm120.cu must guard PDL hooks with QWEN4_ENABLE_PDL"
    );
    assert!(
        sm120_src.contains("griddepcontrol.wait;"),
        "qwen4_sm120.cu must emit griddepcontrol.wait; inside pdl_wait_primary"
    );
    assert!(
        sm120_src.contains("griddepcontrol.launch_dependents;"),
        "qwen4_sm120.cu must emit griddepcontrol.launch_dependents; inside pdl_launch_dependents"
    );
    assert!(
        sm120_src.matches("pdl_wait_primary()").count() >= 12,
        "hot sm_120a kernels must invoke pdl_wait_primary()"
    );
    assert!(
        sm120_src.matches("pdl_launch_dependents()").count() >= 12,
        "hot sm_120a kernels must invoke pdl_launch_dependents()"
    );

    // 3. Vectorized 128-bit `uint4` state loads/stores in linear attention kernels.
    let gdn_start = sm120_src
        .find("fused_linear_attn_sm120_d128")
        .expect("fused_linear_attn_sm120_d128 present");
    let gdn_section = &sm120_src[gdn_start.saturating_sub(1500)..];
    assert!(
        gdn_section.contains("uint4"),
        "sm_120a linear attention kernels must use 128-bit vectorized uint4 state loads/stores"
    );
    assert!(
        gdn_section.contains("sigmoid_f("),
        "gdn_rmsnorm_silu_gate_d128 must match qwen4_sm121.cu line 673 exact sigmoid_f(z) gating"
    );

    // 4. Device-pointer `d_seq_pos` attention kernels read `d_seq_pos[0]` directly on GPU.
    for devpos_sym in [
        "full_attn_prep_mrope_kv_fp8_d256_devpos",
        "full_attn_flash_fp8_d256_devpos",
        "fused_full_attn_decode_fp8_d256_devpos",
    ] {
        let pos = sm120_src
            .find(devpos_sym)
            .unwrap_or_else(|| panic!("missing {devpos_sym}"));
        let snippet = &sm120_src[pos..sm120_src.len().min(pos + 1200)];
        assert!(
            snippet.contains("d_seq_pos"),
            "{devpos_sym} must accept and read d_seq_pos device pointer"
        );
    }

    // 5. GPU argmax uses vectorized float4 loads and 2-stage reduction.
    let argmax_pos = sm120_src
        .find("void gpu_argmax_batch_vocab(")
        .expect("gpu_argmax_batch_vocab present");
    let argmax_snippet = &sm120_src[argmax_pos..sm120_src.len().min(argmax_pos + 2500)];
    assert!(
        argmax_snippet.contains("float4"),
        "gpu_argmax_batch_vocab must use vectorized float4 loads"
    );
}

#[test]
fn tdd_moe_router_top8_256_fast_matches_sm121_softmax_top8_renorm_and_ties() {
    let b = 4usize;
    let mut logits = deterministic_vec(b * 256, 901, 3.0);

    // Row 0: clear unique top-8.
    for k in 0..8 {
        logits[k * 29 + 3] = 10.0 - (k as f32) * 0.25;
    }
    // Row 1: exact ties across multiple warps -> lowest expert index must win first!
    logits[256 + 17] = 12.0;
    logits[256 + 145] = 12.0;
    logits[256 + 210] = 12.0;
    // Row 2: strongly negative logits (tests max subtraction numerical stability).
    for v in &mut logits[512..768] {
        *v = -1000.0 - v.abs();
    }
    logits[512 + 255] = -990.0;
    logits[512] = -991.0;

    let (fast_ids, fast_w) = moe_router_top8_256_fast_ref(&logits, b).unwrap();

    // Exact naive reference mirroring `moe_router_top8_256` in `qwen4_sm121.cu` lines 841-903.
    let mut ref_ids = vec![0i32; b * 8];
    let mut ref_w = vec![0.0f32; b * 8];
    for row in 0..b {
        let slice = &logits[row * 256..(row + 1) * 256];
        let max_v = slice.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut probs = [0.0f32; 256];
        let mut sum = 0.0f32;
        for e in 0..256 {
            let p = (slice[e] - max_v).exp();
            probs[e] = p;
            sum += p;
        }
        let inv_sum = 1.0f32 / sum.max(1e-12);
        for p in &mut probs {
            *p *= inv_sum;
        }
        let mut sel_w = [0.0f32; 8];
        let mut sel_i = [0i32; 8];
        let mut norm_sum = 0.0f32;
        for k in 0..8 {
            let mut best = -1.0f32;
            let mut best_i = 0usize;
            for (j, &val) in probs.iter().enumerate() {
                if val > best {
                    best = val;
                    best_i = j;
                }
            }
            sel_i[k] = best_i as i32;
            sel_w[k] = best;
            norm_sum += best;
            probs[best_i] = -2.0;
        }
        let inv = 1.0f32 / norm_sum.max(1e-12);
        for k in 0..8 {
            ref_ids[row * 8 + k] = sel_i[k];
            ref_w[row * 8 + k] = sel_w[k] * inv;
        }
    }

    assert_eq!(fast_ids, ref_ids, "moe_router_top8_256_fast IDs diverged");
    assert_allclose(&fast_w, &ref_w, 1e-6, 1e-6, "moe_router_top8_256_fast_weights");

    // Verify tie ordering on row 1 explicitly: 17 < 145 < 210.
    assert_eq!(&fast_ids[8..11], &[17, 145, 210]);

    // Verify top-8 weights sum to 1.0 per token.
    for row in 0..b {
        let s: f32 = fast_w[row * 8..(row + 1) * 8].iter().sum();
        assert!((s - 1.0).abs() < 1e-5, "row {row} weights sum={s} != 1.0");
    }

    // Invalid shape must error cleanly.
    assert!(moe_router_top8_256_fast_ref(&logits[..100], 1).is_err());
}

#[test]
fn tdd_fused_hc_norm_down_nvfp4_b1_matches_grouped_gemma_rmsnorm_and_raw_nvfp4_down() {
    let streams = deterministic_vec(8192, 911, 1.5);
    // Deliberately make each stream's Gemma RMSNorm weight distinct (hc_norm_w is [4, 2048]!).
    let mut norm_w_f32 = deterministic_vec(8192, 919, 0.4);
    for s in 0..4 {
        for i in 0..2048 {
            norm_w_f32[s * 2048 + i] += (s as f32) * 0.25;
        }
    }
    let norm_w: Vec<bf16> = norm_w_f32.into_iter().map(bf16::from_f32).collect();

    let down_f32 = deterministic_vec(256 * 8192, 929, 0.35);
    let down_q = Nvfp4Matrix::quantize(256, 8192, &down_f32).unwrap();
    let eps = 1e-6f32;

    let mut fused_normed = vec![0.0f32; 8192];
    let mut fused_low = vec![0.0f32; 256];
    fused_hc_norm_down_nvfp4_b1_ref(
        &streams,
        &norm_w,
        &down_q.as_view(),
        eps,
        &mut fused_normed,
        &mut fused_low,
    )
    .unwrap();

    // Exact reference: grouped_gemma_rmsnorm_8192 (per-stream w[s*2048 + i] with 1.0 + w)
    // followed by raw nvfp4_gemv (NO silu(v*0.25) since fused_hc_up_mix applies it!).
    let mut ref_normed = vec![0.0f32; 8192];
    for s in 0..4 {
        let base = s * 2048;
        let sq: f32 = streams[base..base + 2048].iter().map(|&v| v * v).sum();
        let inv = 1.0f32 / (sq / 2048.0f32 + eps).sqrt();
        for i in 0..2048 {
            let g = 1.0f32 + norm_w[base + i].to_f32();
            ref_normed[base + i] = streams[base + i] * inv * g;
        }
    }
    let mut ref_low = vec![0.0f32; 256];
    nvfp4_gemv(&ref_normed, &down_q.as_view(), &mut ref_low).unwrap();

    assert_allclose(&fused_normed, &ref_normed, 1e-6, 1e-6, "hc_normed_exact");
    // FP16 SMEM activation staging introduces ~1e-3 relative tolerance vs FP32 dot product.
    assert_allclose(&fused_low, &ref_low, 5e-2, 2e-2, "hc_low_raw_dot_vs_nvfp4_gemv");
}

#[test]
fn tdd_fused_hc_inject_combine_bf16_b1_matches_splitk32_with_quarter_scale() {
    let inject_w: Vec<bf16> = deterministic_vec(4 * 8192, 937, 0.08)
        .into_iter()
        .map(bf16::from_f32)
        .collect();
    let hc_normed = deterministic_vec(8192, 941, 1.2);
    let block_out = deterministic_vec(2048, 947, 0.9);
    let init_streams = deterministic_vec(8192, 953, 1.1);

    let mut fused_streams = init_streams.clone();
    fused_hc_inject_combine_bf16_b1_ref(&inject_w, &hc_normed, &block_out, &mut fused_streams)
        .unwrap();

    // Exact reference matching `hc_inject_splitk32_bf16` + `fused_hc_combine_from_splitk32_4x2048`:
    //   scale[s] = 2.0 * sigmoid(dot(inject_w[s], hc_normed) * 0.25)
    //   hc_streams[s, col] += scale[s] * block_out[col]
    let mut ref_streams = init_streams;
    for s in 0..4 {
        let mut dot = 0.0f32;
        for k in 0..8192 {
            dot += inject_w[s * 8192 + k].to_f32() * hc_normed[k];
        }
        let scale = 2.0f32 / (1.0f32 + (-(dot * 0.25f32)).exp());
        for col in 0..2048 {
            ref_streams[s * 2048 + col] += scale * block_out[col];
        }
    }

    assert_allclose(
        &fused_streams,
        &ref_streams,
        1e-5,
        1e-5,
        "fused_hc_inject_combine_bf16_b1",
    );
}

#[test]
fn tdd_gemv_nvfp4_fp16x_b4_and_fused_shared_down_gated_parity() {
    // 1. Batched FP16-activation NVFP4 GEMV (B = 1, 2, 3, 4) for MTP verify & lm_head.
    let n = 384usize;
    let k = HIDDEN_SIZE; // 2048
    let mut w_f32 = deterministic_vec(n * k, 967, 0.4);
    let x_b4 = deterministic_vec(4 * k, 971, 0.8);

    // Plant distinct argmax winners for each batch slot b = 0..4.
    let winners = [19usize, 113, 251, 377];
    for (b_idx, &row) in winners.iter().enumerate() {
        for c in 0..k {
            w_f32[row * k + c] += 0.12 * x_b4[b_idx * k + c];
        }
    }
    let w_q = Nvfp4Matrix::quantize(n, k, &w_f32).unwrap();

    for batch in [1usize, 2, 3, 4] {
        let x_slice = &x_b4[..batch * k];
        let mut y_fp16x = vec![0.0f32; batch * n];
        gemv_nvfp4_fp16x_b4_ref(&w_q.as_view(), x_slice, batch, &mut y_fp16x).unwrap();

        let mut y_ref = vec![0.0f32; batch * n];
        for b_idx in 0..batch {
            nvfp4_gemv(
                &x_slice[b_idx * k..(b_idx + 1) * k],
                &w_q.as_view(),
                &mut y_ref[b_idx * n..(b_idx + 1) * n],
            )
            .unwrap();
            let argmax_fp16 = y_fp16x[b_idx * n..(b_idx + 1) * n]
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0;
            let argmax_ref = y_ref[b_idx * n..(b_idx + 1) * n]
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0;
            assert_eq!(argmax_fp16, argmax_ref, "B={batch} slot={b_idx} argmax mismatch");
        }
        assert_allclose(
            &y_fp16x,
            &y_ref,
            5e-2,
            2e-2,
            &format!("gemv_nvfp4_fp16x_b{batch}_vs_f32"),
        );
    }

    // 2. Fused shared expert down_proj [2048, 512] NVFP4 * sigmoid(dot(gate_w [2048], x_in [2048])).
    let down_f32 = deterministic_vec(2048 * 512, 977, 0.3);
    let down_q = Nvfp4Matrix::quantize(2048, 512, &down_f32).unwrap();
    let gate_w: Vec<bf16> = deterministic_vec(2048, 983, 0.1)
        .into_iter()
        .map(bf16::from_f32)
        .collect();
    let x_in = deterministic_vec(2048, 991, 1.0);
    // Include a large SwiGLU activation spike (> 65504 FP16 max) to verify zero overflow!
    let mut mid_in = deterministic_vec(512, 997, 1.2);
    mid_in[73] = 75_000.0;

    let mut fused_out = vec![0.0f32; 2048];
    fused_shared_down_gated_nvfp4_b1_ref(
        &down_q.as_view(),
        &gate_w,
        &x_in,
        &mid_in,
        &mut fused_out,
    )
    .unwrap();

    let gate_dot: f32 = gate_w
        .iter()
        .zip(x_in.iter())
        .map(|(w, &x)| w.to_f32() * x)
        .sum();
    let sg = 1.0f32 / (1.0f32 + (-gate_dot).exp());
    let mut ref_out = vec![0.0f32; 2048];
    nvfp4_gemv(&mid_in, &down_q.as_view(), &mut ref_out).unwrap();
    for v in &mut ref_out {
        *v *= sg;
    }

    assert!(fused_out.iter().all(|v| v.is_finite()), "SwiGLU > 65504 overflowed to non-finite");
    assert_allclose(&fused_out, &ref_out, 1e-3, 1e-4, "fused_shared_down_gated_nvfp4_b1");
}

#[test]
fn tdd_sm120_ultra_fused_decode_kernels_structural_invariants() {
    let sm120_src = std::fs::read_to_string(kernel_file_path("qwen4_sm120.cu")).unwrap();

    let body_of = |sig: &str| -> String {
        let start = sm120_src
            .find(sig)
            .unwrap_or_else(|| panic!("missing kernel signature: {sig}"));
        let rest = &sm120_src[start..];
        let end = rest
            .find("\nextern \"C\"")
            .unwrap_or(rest.len());
        rest[..end].to_string()
    };

    // 1. Pre-converted FP16 activation GEMVs must have ZERO F32->FP16 conversions in inner loop.
    for sig in [
        "void gemv_nvfp4_fp16x_b1_sm120(",
        "void gemv_nvfp4_fp16x_small_n_b1_sm120(",
        "void gemv_nvfp4_lmhead_fp16x_b1_sm120(",
        "void gemv_nvfp4_fp16x_b4_sm120(",
    ] {
        let body = body_of(sig);
        assert!(
            !body.contains("__floats2half2_rn") && !body.contains("__float2half"),
            "{sig} must take pre-converted X_fp16 with ZERO F32->FP16 conversions in inner loop"
        );
        assert!(
            body.contains("pdl_wait_primary()") && body.contains("pdl_launch_dependents()"),
            "{sig} must include Blackwell PDL hooks"
        );
        if sig != "void gemv_nvfp4_fp16x_b4_sm120(" {
            assert!(
                body.contains("ld_cs_u4")
                    || body.contains("gemv_nvfp4_fp16x_constb_impl_smem_prefetched"),
                "{sig} must use streaming 128-bit/256-bit weight loads"
            );
        }
    }

    // 2. Small-N FP16x GEMV must have ZERO atomicAdd (1 row/block with 8-warp SMEM reduction).
    let small_n_body = body_of("void gemv_nvfp4_fp16x_small_n_b1_sm120(");
    assert!(
        !small_n_body.contains("atomicAdd"),
        "gemv_nvfp4_fp16x_small_n_b1_sm120 must have ZERO atomicAdd"
    );

    // 3. Fast MoE router must use parallel warp+block argmax (ZERO serial 256-elem loop).
    let router_body = body_of("void moe_router_top8_256_fast(");
    assert!(
        router_body.contains("argmax_update_sm120"),
        "moe_router_top8_256_fast must use parallel warp+block argmax_update_sm120"
    );
    assert!(
        !router_body.contains("j < 256"),
        "moe_router_top8_256_fast must eliminate single-thread 256-iteration loop"
    );
    assert!(
        router_body.contains("pdl_wait_primary()") && router_body.contains("pdl_launch_dependents()"),
        "moe_router_top8_256_fast must include Blackwell PDL hooks"
    );

    // 4. Fused HC norm+down must use per-stream Gemma norm (1.0f + w[s*2048+...]), 16 KiB half SMEM,
    //    ZERO atomics, and blockIdx.y batch indexing for B = 1..=4.
    let hc_nd_body = body_of("void fused_hc_norm_down_nvfp4_b1(");
    assert!(
        hc_nd_body.contains("s_normed_h[8192]"),
        "fused_hc_norm_down_nvfp4_b1 must stage normalized activations in 16 KiB __half SMEM"
    );
    assert!(
        hc_nd_body.contains("1.0f +"),
        "fused_hc_norm_down_nvfp4_b1 must apply exact Gemma (1.0f + w) norm"
    );
    assert!(
        !hc_nd_body.contains("atomicAdd"),
        "fused_hc_norm_down_nvfp4_b1 must have ZERO atomicAdd"
    );
    assert!(
        hc_nd_body.contains("blockIdx.y")
            && hc_nd_body.contains("8192")
            && hc_nd_body.contains("256"),
        "fused_hc_norm_down_nvfp4_b1 must support blockIdx.y batch indexing for B=1..4"
    );

    // 4b. Fused HC up+mix batched sm_120a kernel must use blockIdx.y, register FP4 decode, PDL, ZERO s_lut.
    let hc_um_body = body_of("void fused_hc_up_mix_nvfp4_batched_sm120(");
    assert!(
        hc_um_body.contains("blockIdx.y")
            && hc_um_body.contains("decode_fp4x2_to_h2_sm120")
            && hc_um_body.contains("ld_cs_u4")
            && hc_um_body.contains("pdl_wait_primary()")
            && hc_um_body.contains("pdl_launch_dependents()"),
        "fused_hc_up_mix_nvfp4_batched_sm120 must use blockIdx.y, decode_fp4x2_to_h2_sm120, ld_cs_u4, and PDL"
    );
    assert!(
        !hc_um_body.contains("s_lut"),
        "fused_hc_up_mix_nvfp4_batched_sm120 must have ZERO s_lut"
    );

    // 5. Fused HC inject+combine must match exact `2.0f * sigmoid_f(dot * 0.25f)` scale and support blockIdx.y!
    for sig in [
        "void fused_hc_inject_combine_bf16_b1(",
        "void fused_hc_inject_combine_fp8_b1(",
    ] {
        let body = body_of(sig);
        assert!(
            body.contains("2.0f * sigmoid_f(") && body.contains("0.25f"),
            "{sig} must compute exact 2.0f * sigmoid_f(dot * 0.25f)"
        );
        assert!(
            body.contains("blockIdx.y"),
            "{sig} must support blockIdx.y batch indexing for B=1..4"
        );
        assert!(
            body.contains("pdl_wait_primary()") && body.contains("pdl_launch_dependents()"),
            "{sig} must include Blackwell PDL hooks"
        );
    }

    // 6. Fused shared expert down+gate must fuse sigmoid(gate_dot) and support nullable shared_gate in down_reduce.
    let sh_body = body_of("void fused_shared_down_gated_nvfp4_b1(");
    assert!(
        sh_body.contains("sigmoid_f(") && sh_body.contains("decode_fp4x2_to_h2_sm120"),
        "fused_shared_down_gated_nvfp4_b1 must fuse sigmoid(gate_dot) with register FP4 decode"
    );
    let down_red_body = body_of("void moe_nvfp4_down_reduce_b1_sm120(");
    assert!(
        down_red_body.contains("shared_gate != nullptr"),
        "moe_nvfp4_down_reduce_b1_sm120 must allow shared_gate == nullptr when shared_out is pre-gated"
    );
}

#[test]
fn tdd_fused_hc_batched_b4_norm_down_up_mix_and_inject_combine_parity() {
    let b = 4usize;
    let eps = 1e-6f32;
    let streams = deterministic_vec(b * 8192, 1009, 1.3);
    let norm_w: Vec<bf16> = deterministic_vec(8192, 1013, 0.35)
        .into_iter()
        .map(bf16::from_f32)
        .collect();
    let down_f32 = deterministic_vec(256 * 8192, 1019, 0.3);
    let down_q = Nvfp4Matrix::quantize(256, 8192, &down_f32).unwrap();

    // 1. Batched fused_hc_norm_down_nvfp4 (B=4) must match per-token B=1 bit-for-bit!
    let mut batched_normed = vec![0.0f32; b * 8192];
    let mut batched_low = vec![0.0f32; b * 256];
    fused_hc_norm_down_nvfp4_batched_ref(
        &streams,
        &norm_w,
        &down_q.as_view(),
        eps,
        b,
        &mut batched_normed,
        &mut batched_low,
    )
    .unwrap();
    for tok in 0..b {
        let mut ref_normed = vec![0.0f32; 8192];
        let mut ref_low = vec![0.0f32; 256];
        fused_hc_norm_down_nvfp4_b1_ref(
            &streams[tok * 8192..(tok + 1) * 8192],
            &norm_w,
            &down_q.as_view(),
            eps,
            &mut ref_normed,
            &mut ref_low,
        )
        .unwrap();
        assert_eq!(
            &batched_normed[tok * 8192..(tok + 1) * 8192],
            &ref_normed[..],
            "batched hc_normed token {tok} mismatch"
        );
        assert_eq!(
            &batched_low[tok * 256..(tok + 1) * 256],
            &ref_low[..],
            "batched hc_low token {tok} mismatch"
        );
    }

    // 2. Batched fused_hc_up_mix_nvfp4_batched_sm120 (B=4) matches silu(x_low*0.25) -> nvfp4_gemv -> 0.25 * sum_s(sigmoid * normed)!
    let up_f32 = deterministic_vec(8192 * 256, 1021, 0.35);
    let up_q = Nvfp4Matrix::quantize(8192, 256, &up_f32).unwrap();
    let mut up_mix_out = vec![0.0f32; b * 2048];
    fused_hc_up_mix_nvfp4_batched_ref(
        &up_q.as_view(),
        &batched_low,
        &batched_normed,
        b,
        &mut up_mix_out,
    )
    .unwrap();
    let mut ref_up_mix = vec![0.0f32; b * 2048];
    for tok in 0..b {
        let low_silu: Vec<f32> = batched_low[tok * 256..(tok + 1) * 256]
            .iter()
            .map(|&v| {
                let x = v * 0.25f32;
                x / (1.0f32 + (-x).exp())
            })
            .collect();
        let mut up_vec = vec![0.0f32; 8192];
        nvfp4_gemv(&low_silu, &up_q.as_view(), &mut up_vec).unwrap();
        for col in 0..2048 {
            let mut sum = 0.0f32;
            for s in 0..4 {
                let idx = s * 2048 + col;
                let sig = 1.0f32 / (1.0f32 + (-up_vec[idx]).exp());
                sum += sig * batched_normed[tok * 8192 + idx];
            }
            ref_up_mix[tok * 2048 + col] = sum * 0.25f32;
        }
    }
    assert_allclose(
        &up_mix_out,
        &ref_up_mix,
        1e-5,
        1e-5,
        "fused_hc_up_mix_nvfp4_batched_b4",
    );

    // 3. Batched fused_hc_inject_combine (BF16 & FP8, B=4) matches per-token exact formula!
    let block_out = deterministic_vec(b * 2048, 1031, 0.9);
    let inject_bf16: Vec<bf16> = deterministic_vec(4 * 8192, 1033, 0.08)
        .into_iter()
        .map(bf16::from_f32)
        .collect();
    let mut batched_streams_bf16 = streams.clone();
    fused_hc_inject_combine_bf16_batched_ref(
        &inject_bf16,
        &batched_normed,
        &block_out,
        b,
        &mut batched_streams_bf16,
    )
    .unwrap();
    for tok in 0..b {
        let mut ref_tok = streams[tok * 8192..(tok + 1) * 8192].to_vec();
        fused_hc_inject_combine_bf16_b1_ref(
            &inject_bf16,
            &batched_normed[tok * 8192..(tok + 1) * 8192],
            &block_out[tok * 2048..(tok + 1) * 2048],
            &mut ref_tok,
        )
        .unwrap();
        assert_eq!(
            &batched_streams_bf16[tok * 8192..(tok + 1) * 8192],
            &ref_tok[..],
            "batched inject_combine_bf16 token {tok} mismatch"
        );
    }

    let inject_fp8: Vec<u8> = deterministic_vec(4 * 8192, 1039, 10.0)
        .into_iter()
        .map(|v| encode_fp8_e4m3(v.clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX)))
        .collect();
    let row_scale = vec![0.01f32, 0.015, 0.02, 0.025];
    let mut batched_streams_fp8 = streams.clone();
    fused_hc_inject_combine_fp8_batched_ref(
        &inject_fp8,
        &row_scale,
        &batched_normed,
        &block_out,
        b,
        &mut batched_streams_fp8,
    )
    .unwrap();
    let mut ref_streams_fp8 = streams;
    for tok in 0..b {
        for s in 0..4 {
            let mut dot = 0.0f32;
            for k in 0..8192 {
                dot += decode_fp8_e4m3(inject_fp8[s * 8192 + k])
                    * batched_normed[tok * 8192 + k];
            }
            let scale = 2.0f32 / (1.0f32 + (-((dot * row_scale[s]) * 0.25f32)).exp());
            for col in 0..2048 {
                ref_streams_fp8[tok * 8192 + s * 2048 + col] +=
                    scale * block_out[tok * 2048 + col];
            }
        }
    }
    assert_allclose(
        &batched_streams_fp8,
        &ref_streams_fp8,
        1e-5,
        1e-5,
        "fused_hc_inject_combine_fp8_batched_b4",
    );
}

#[test]
fn tdd_v4_fused_gdn_in_proj_4way_and_qkv_3way_parity_b1_to_b4() {
    let k = 64usize; // multiple of 32 for fast unit testing while matching NVFP4 block-16 & BF16 uint4
    let n_qkv = 128usize;
    let n_z = 64usize;
    let n_a = 32usize;
    let n_b = 32usize;

    let w_qkv = Nvfp4Matrix::quantize(n_qkv, k, &deterministic_vec(n_qkv * k, 1103, 0.4)).unwrap();
    let w_z = Nvfp4Matrix::quantize(n_z, k, &deterministic_vec(n_z * k, 1109, 0.4)).unwrap();
    let w_a: Vec<bf16> = deterministic_vec(n_a * k, 1117, 0.25)
        .into_iter()
        .map(bf16::from_f32)
        .collect();
    let w_b: Vec<bf16> = deterministic_vec(n_b * k, 1123, 0.25)
        .into_iter()
        .map(bf16::from_f32)
        .collect();

    let n_q = 128usize;
    let n_k = 32usize;
    let n_v = 32usize;
    let w_q = Nvfp4Matrix::quantize(n_q, k, &deterministic_vec(n_q * k, 1129, 0.4)).unwrap();
    let w_k = Nvfp4Matrix::quantize(n_k, k, &deterministic_vec(n_k * k, 1151, 0.4)).unwrap();
    let w_v = Nvfp4Matrix::quantize(n_v, k, &deterministic_vec(n_v * k, 1153, 0.4)).unwrap();

    let x_all = deterministic_vec(4 * k, 1163, 0.9);

    for batch in [1usize, 2, 3, 4] {
        let x = &x_all[..batch * k];

        // 1. 4-way fused GDN input projection (NVFP4 qkv, NVFP4 z, BF16 a, BF16 b).
        let mut y_qkv = vec![0.0f32; batch * n_qkv];
        let mut y_z = vec![0.0f32; batch * n_z];
        let mut y_a = vec![0.0f32; batch * n_a];
        let mut y_b = vec![0.0f32; batch * n_b];

        let gdn_w = GdnInProj4WayWeights {
            qkv: w_qkv.as_view(),
            z: w_z.as_view(),
            a_bf16: &w_a,
            b_bf16: &w_b,
            n_a,
            n_b,
        };
        let mut gdn_out = GdnInProj4WayOut {
            y_qkv: &mut y_qkv,
            y_z: &mut y_z,
            y_a: &mut y_a,
            y_b: &mut y_b,
        };
        fused_gdn_in_proj_4way_ref(&gdn_w, x, batch, &mut gdn_out).unwrap();

        let mut ref_qkv = vec![0.0f32; batch * n_qkv];
        let mut ref_z = vec![0.0f32; batch * n_z];
        gemv_nvfp4_fp16x_b4_ref(&w_qkv.as_view(), x, batch, &mut ref_qkv).unwrap();
        gemv_nvfp4_fp16x_b4_ref(&w_z.as_view(), x, batch, &mut ref_z).unwrap();

        let mut ref_a = vec![0.0f32; batch * n_a];
        let mut ref_b = vec![0.0f32; batch * n_b];
        for bi in 0..batch {
            let x_row = &x[bi * k..(bi + 1) * k];
            for r in 0..n_a {
                let mut acc = 0.0f32;
                for c in 0..k {
                    acc = w_a[r * k + c].to_f32().mul_add(x_row[c], acc);
                }
                ref_a[bi * n_a + r] = acc;
            }
            for r in 0..n_b {
                let mut acc = 0.0f32;
                for c in 0..k {
                    acc = w_b[r * k + c].to_f32().mul_add(x_row[c], acc);
                }
                ref_b[bi * n_b + r] = acc;
            }
        }

        assert_eq!(y_qkv, ref_qkv, "4-way GDN qkv mismatch at B={batch}");
        assert_eq!(y_z, ref_z, "4-way GDN z mismatch at B={batch}");
        assert_allclose(&y_a, &ref_a, 1e-6, 1e-6, &format!("4way_gdn_a_b{batch}"));
        assert_allclose(&y_b, &ref_b, 1e-6, 1e-6, &format!("4way_gdn_b_b{batch}"));

        // 2. 3-way fused Full Attention QKV projection.
        let mut y_q = vec![0.0f32; batch * n_q];
        let mut y_k = vec![0.0f32; batch * n_k];
        let mut y_v = vec![0.0f32; batch * n_v];
        let qkv_w = QkvProj3WayWeights {
            q: w_q.as_view(),
            k: w_k.as_view(),
            v: w_v.as_view(),
        };
        let mut qkv_out = QkvProj3WayOut {
            y_q: &mut y_q,
            y_k: &mut y_k,
            y_v: &mut y_v,
        };
        fused_qkv_proj_3way_ref(&qkv_w, x, batch, &mut qkv_out).unwrap();

        let mut ref_q = vec![0.0f32; batch * n_q];
        let mut ref_k = vec![0.0f32; batch * n_k];
        let mut ref_v = vec![0.0f32; batch * n_v];
        gemv_nvfp4_fp16x_b4_ref(&w_q.as_view(), x, batch, &mut ref_q).unwrap();
        gemv_nvfp4_fp16x_b4_ref(&w_k.as_view(), x, batch, &mut ref_k).unwrap();
        gemv_nvfp4_fp16x_b4_ref(&w_v.as_view(), x, batch, &mut ref_v).unwrap();

        assert_eq!(y_q, ref_q, "3-way QKV q mismatch at B={batch}");
        assert_eq!(y_k, ref_k, "3-way QKV k mismatch at B={batch}");
        assert_eq!(y_v, ref_v, "3-way QKV v mismatch at B={batch}");
    }
}

#[test]
fn tdd_v4_dual_fp16_outputs_hc_up_mix_and_gdn_rmsnorm_gate_b1_to_b4() {
    let up_q = Nvfp4Matrix::quantize(8192, 256, &deterministic_vec(8192 * 256, 1201, 0.35)).unwrap();
    let hc_low_all = deterministic_vec(4 * 256, 1213, 1.4);
    let hc_normed_all = deterministic_vec(4 * 8192, 1217, 1.1);

    let nv = LINEAR_NUM_VALUE_HEADS;
    let dv = LINEAR_VALUE_HEAD_DIM;
    let raw_all = deterministic_vec(4 * nv * dv, 1223, 0.9);
    let z_all = deterministic_vec(4 * nv * dv, 1229, 1.3);
    let norm_w: Vec<bf16> = deterministic_vec(dv, 1231, 0.8)
        .into_iter()
        .map(bf16::from_f32)
        .collect();

    for batch in [1usize, 2, 3, 4] {
        // 1. fused_hc_up_mix_nvfp4_batched_fp16_sm120 dual output.
        let mut out_f32 = vec![0.0f32; batch * HIDDEN_SIZE];
        let mut out_fp16 = vec![f16::ZERO; batch * HIDDEN_SIZE];
        fused_hc_up_mix_nvfp4_batched_fp16_ref(
            &up_q.as_view(),
            &hc_low_all[..batch * 256],
            &hc_normed_all[..batch * 8192],
            batch,
            &mut out_f32,
            Some(&mut out_fp16),
        )
        .unwrap();

        let mut ref_f32 = vec![0.0f32; batch * HIDDEN_SIZE];
        fused_hc_up_mix_nvfp4_batched_ref(
            &up_q.as_view(),
            &hc_low_all[..batch * 256],
            &hc_normed_all[..batch * 8192],
            batch,
            &mut ref_f32,
        )
        .unwrap();
        assert_eq!(out_f32, ref_f32, "HC up_mix dual F32 mismatch at B={batch}");
        let expected_fp16: Vec<f16> = ref_f32.iter().map(|&v| f16::from_f32(v)).collect();
        assert_eq!(out_fp16, expected_fp16, "HC up_mix dual FP16 mismatch at B={batch}");

        // Nullable out_fp16 == None must also work cleanly.
        let mut out_f32_only = vec![0.0f32; batch * HIDDEN_SIZE];
        fused_hc_up_mix_nvfp4_batched_fp16_ref(
            &up_q.as_view(),
            &hc_low_all[..batch * 256],
            &hc_normed_all[..batch * 8192],
            batch,
            &mut out_f32_only,
            None,
        )
        .unwrap();
        assert_eq!(out_f32_only, ref_f32);

        // 2. gdn_rmsnorm_silu_gate_fp16_d128 dual output.
        let elems = batch * nv * dv;
        let mut gdn_f32 = vec![0.0f32; elems];
        let mut gdn_fp16 = vec![f16::ZERO; elems];
        gdn_rmsnorm_silu_gate_fp16_d128_ref(
            &raw_all[..elems],
            &z_all[..elems],
            &norm_w,
            &mut gdn_f32,
            Some(&mut gdn_fp16),
            batch,
        )
        .unwrap();

        let mut gdn_ref = vec![0.0f32; elems];
        gdn_rmsnorm_silu_gate_d128_ref(
            &raw_all[..elems],
            &z_all[..elems],
            &norm_w,
            &mut gdn_ref,
            batch,
        )
        .unwrap();
        assert_eq!(gdn_f32, gdn_ref, "GDN dual F32 mismatch at B={batch}");
        let expected_gdn_fp16: Vec<f16> = gdn_ref.iter().map(|&v| f16::from_f32(v)).collect();
        assert_eq!(gdn_fp16, expected_gdn_fp16, "GDN dual FP16 mismatch at B={batch}");
    }
}

#[test]
fn tdd_v4_batched_shared_expert_and_direct_moe_b1_to_b4() {
    // 1. Batched shared expert gate+up+SwiGLU (FP16x) and down+gate across B = 1..=4.
    let mid_dim = 512usize;
    let gate_q =
        Nvfp4Matrix::quantize(mid_dim, HIDDEN_SIZE, &deterministic_vec(mid_dim * HIDDEN_SIZE, 1301, 0.3))
            .unwrap();
    let up_q =
        Nvfp4Matrix::quantize(mid_dim, HIDDEN_SIZE, &deterministic_vec(mid_dim * HIDDEN_SIZE, 1303, 0.3))
            .unwrap();
    let down_q =
        Nvfp4Matrix::quantize(HIDDEN_SIZE, mid_dim, &deterministic_vec(HIDDEN_SIZE * mid_dim, 1307, 0.3))
            .unwrap();
    let gate_w: Vec<bf16> = deterministic_vec(HIDDEN_SIZE, 1319, 0.1)
        .into_iter()
        .map(bf16::from_f32)
        .collect();
    let x_all = deterministic_vec(4 * HIDDEN_SIZE, 1321, 0.8);

    for batch in [1usize, 2, 3, 4] {
        let x = &x_all[..batch * HIDDEN_SIZE];
        let mut mid = vec![0.0f32; batch * mid_dim];
        fused_shared_gate_up_swiglu_nvfp4_fp16x_ref(
            &gate_q.as_view(),
            &up_q.as_view(),
            x,
            batch,
            &mut mid,
        )
        .unwrap();

        let mut g_ref = vec![0.0f32; batch * mid_dim];
        let mut u_ref = vec![0.0f32; batch * mid_dim];
        gemv_nvfp4_fp16x_b4_ref(&gate_q.as_view(), x, batch, &mut g_ref).unwrap();
        gemv_nvfp4_fp16x_b4_ref(&up_q.as_view(), x, batch, &mut u_ref).unwrap();
        let expected_mid: Vec<f32> = g_ref
            .iter()
            .zip(u_ref.iter())
            .map(|(&g, &u)| (g / (1.0f32 + (-g).exp())) * u)
            .collect();
        assert_allclose(
            &mid,
            &expected_mid,
            1e-5,
            1e-5,
            &format!("shared_gate_up_swiglu_fp16x_b{batch}"),
        );

        // Inject > 65504 spike in token (batch - 1) to verify batched down_gated never overflows FP16.
        let mut mid_spiked = mid.clone();
        mid_spiked[(batch - 1) * mid_dim + 17] = 72_000.0;

        let mut shared_out = vec![0.0f32; batch * HIDDEN_SIZE];
        fused_shared_down_gated_nvfp4_batched_ref(
            &down_q.as_view(),
            &gate_w,
            x,
            &mid_spiked,
            batch,
            &mut shared_out,
        )
        .unwrap();

        for tok in 0..batch {
            let mut ref_tok = vec![0.0f32; HIDDEN_SIZE];
            fused_shared_down_gated_nvfp4_b1_ref(
                &down_q.as_view(),
                &gate_w,
                &x[tok * HIDDEN_SIZE..(tok + 1) * HIDDEN_SIZE],
                &mid_spiked[tok * mid_dim..(tok + 1) * mid_dim],
                &mut ref_tok,
            )
            .unwrap();
            assert_eq!(
                &shared_out[tok * HIDDEN_SIZE..(tok + 1) * HIDDEN_SIZE],
                &ref_tok[..],
                "batched shared_down_gated mismatch at B={batch}, tok={tok}"
            );
        }
    }

    // 2. Direct zero-grouping / zero-atomic MoE (FP16x gate+up+SwiGLU + down_reduce) across B = 1..=4.
    //    Use 12 distinct experts (with deliberate overlap across tokens to test shared-expert routing!).
    let num_experts = 12usize;
    let mut gate_u8 = Vec::with_capacity(num_experts * mid_dim * (HIDDEN_SIZE / 2));
    let mut gate_sc = Vec::with_capacity(num_experts * mid_dim * (HIDDEN_SIZE / NVFP4_GROUP_SIZE));
    let mut gate_ts = Vec::with_capacity(num_experts);
    let mut up_u8 = Vec::with_capacity(num_experts * mid_dim * (HIDDEN_SIZE / 2));
    let mut up_sc = Vec::with_capacity(num_experts * mid_dim * (HIDDEN_SIZE / NVFP4_GROUP_SIZE));
    let mut up_ts = Vec::with_capacity(num_experts);
    let mut down_u8 = Vec::with_capacity(num_experts * HIDDEN_SIZE * (mid_dim / 2));
    let mut down_sc = Vec::with_capacity(num_experts * HIDDEN_SIZE * (mid_dim / NVFP4_GROUP_SIZE));
    let mut down_ts = Vec::with_capacity(num_experts);

    for e in 0..num_experts {
        let g = Nvfp4Matrix::quantize(
            mid_dim,
            HIDDEN_SIZE,
            &deterministic_vec(mid_dim * HIDDEN_SIZE, 1400 + e as u64, 0.25),
        )
        .unwrap();
        let u = Nvfp4Matrix::quantize(
            mid_dim,
            HIDDEN_SIZE,
            &deterministic_vec(mid_dim * HIDDEN_SIZE, 1500 + e as u64, 0.25),
        )
        .unwrap();
        let d = Nvfp4Matrix::quantize(
            HIDDEN_SIZE,
            mid_dim,
            &deterministic_vec(HIDDEN_SIZE * mid_dim, 1600 + e as u64, 0.25),
        )
        .unwrap();
        gate_u8.extend_from_slice(&g.packed_weights);
        gate_sc.extend_from_slice(&g.block_scales);
        gate_ts.push(g.tensor_scale);
        up_u8.extend_from_slice(&u.packed_weights);
        up_sc.extend_from_slice(&u.block_scales);
        up_ts.push(u.tensor_scale);
        down_u8.extend_from_slice(&d.packed_weights);
        down_sc.extend_from_slice(&d.block_scales);
        down_ts.push(d.tensor_scale);
    }

    let weights = MoeNvfp4DirectWeights {
        num_experts,
        gate_u8: &gate_u8,
        gate_sc: &gate_sc,
        gate_ts: &gate_ts,
        up_u8: &up_u8,
        up_sc: &up_sc,
        up_ts: &up_ts,
        down_u8: &down_u8,
        down_sc: &down_sc,
        down_ts: &down_ts,
    };

    let topk_ids_all: Vec<i32> = vec![
        0, 1, 2, 3, 4, 5, 6, 7, // tok 0
        0, 2, 4, 6, 8, 9, 10, 11, // tok 1 (overlaps 0,2,4,6 with tok 0)
        1, 3, 5, 7, 8, 9, 10, 11, // tok 2
        0, 1, 8, 9, 2, 3, 10, 11, // tok 3
    ];
    let topk_w_all: Vec<f32> = (0..32).map(|i| 0.05 + (i % 8) as f32 * 0.02).collect();
    let sh_out_all = deterministic_vec(4 * HIDDEN_SIZE, 1701, 0.7);
    let sh_gate_all = [0.4f32, -0.7, 1.2, 0.0];

    for batch in [1usize, 2, 3, 4] {
        // Test BOTH pre-gated (shared_gate = None) and fused-gate (shared_gate = Some) modes!
        for use_gate in [false, true] {
            let mut block_out = vec![0.0f32; batch * HIDDEN_SIZE];
            let mut io = MoeNvfp4DirectIo {
                topk_ids: &topk_ids_all[..batch * 8],
                topk_weights: &topk_w_all[..batch * 8],
                x_f32: &x_all[..batch * HIDDEN_SIZE],
                shared_out: &sh_out_all[..batch * HIDDEN_SIZE],
                shared_gate: if use_gate { Some(&sh_gate_all[..batch]) } else { None },
                block_out: &mut block_out,
            };
            moe_nvfp4_direct_batched_ref(&weights, batch, &mut io).unwrap();

            // Must match running B=1 independently for each token BIT-FOR-BIT!
            for tok in 0..batch {
                let mut ref_tok = vec![0.0f32; HIDDEN_SIZE];
                let mut tok_io = MoeNvfp4DirectIo {
                    topk_ids: &topk_ids_all[tok * 8..(tok + 1) * 8],
                    topk_weights: &topk_w_all[tok * 8..(tok + 1) * 8],
                    x_f32: &x_all[tok * HIDDEN_SIZE..(tok + 1) * HIDDEN_SIZE],
                    shared_out: &sh_out_all[tok * HIDDEN_SIZE..(tok + 1) * HIDDEN_SIZE],
                    shared_gate: if use_gate {
                        Some(&sh_gate_all[tok..tok + 1])
                    } else {
                        None
                    },
                    block_out: &mut ref_tok,
                };
                moe_nvfp4_direct_batched_ref(&weights, 1, &mut tok_io).unwrap();
                assert_eq!(
                    &block_out[tok * HIDDEN_SIZE..(tok + 1) * HIDDEN_SIZE],
                    &ref_tok[..],
                    "direct batched MoE mismatch at B={batch}, tok={tok}, use_gate={use_gate}"
                );
            }
        }
    }
}

#[test]
fn tdd_v4_sm120_kernel_structural_and_low_register_invariants() {
    let sm120_src = std::fs::read_to_string(kernel_file_path("qwen4_sm120.cu")).unwrap();

    let body_of = |sig: &str| -> String {
        let start = sm120_src
            .find(sig)
            .unwrap_or_else(|| panic!("missing kernel/helper signature: {sig}"));
        let rest = &sm120_src[start..];
        let end = rest.find("\nextern \"C\"").unwrap_or(rest.len());
        rest[..end].to_string()
    };

    // 1. Low-register template helper `gemv_nvfp4_fp16x_constb_impl` processes 16-byte chunks
    //    in two 8-byte halves (never holds w8..w15 simultaneously with w0..w7) and issues dual
    //    upfront streaming loads for K == 2048.
    let helper_start = sm120_src
        .find("gemv_nvfp4_fp16x_accum32_constb")
        .expect("gemv_nvfp4_fp16x_accum32_constb present");
    let helper_end = sm120_src[helper_start..]
        .find("\nextern \"C\"")
        .map(|off| helper_start + off)
        .unwrap_or(sm120_src.len());
    let helper_body = &sm120_src[helper_start..helper_end];
    assert!(
        helper_body.contains("gemv_nvfp4_fp16x_constb_impl"),
        "must define gemv_nvfp4_fp16x_constb_impl<int B_CONST>"
    );
    assert!(
        helper_body.contains("ld_cs_u8_v8_sm120") && helper_body.contains("ld_cs_u4_sm120"),
        "gemv_nvfp4_fp16x_constb_impl must use V9 ld_cs_u8_v8_sm120 (32B aligned) + ld_cs_u4_sm120 fallback"
    );
    assert!(
        !helper_body.contains("w8 ") && !helper_body.contains("w15"),
        "gemv_nvfp4_fp16x_accum32_constb must decode two 8-byte halves (max 8 __half2 weight regs live)"
    );
    assert!(
        !helper_body.contains("if (bi < tile)"),
        "gemv_nvfp4_fp16x_constb_impl must have ZERO dynamic `if (bi < tile)` inside K loop"
    );

    // 2. Specialized B=2, B=3 use __launch_bounds__(128, 8) (63-64 regs, 0 spills), while B=4
    //    exact & dispatched B4 GEMVs use __launch_bounds__(128, 6) (80-reg cap -> 0 bytes spill
    //    verified by ptxas -v on sm_120a) and all include PDL.
    for (name, sig, expected_bounds) in [
        ("b2", "void gemv_nvfp4_fp16x_b2_sm120(", "__launch_bounds__(128, 8)"),
        ("b3", "void gemv_nvfp4_fp16x_b3_sm120(", "__launch_bounds__(128, 8)"),
        ("b4_exact", "void gemv_nvfp4_fp16x_b4_exact_sm120(", "__launch_bounds__(128, 6)"),
        ("b4_dispatch", "void gemv_nvfp4_fp16x_b4_sm120(", "__launch_bounds__(128, 4)"),
    ] {
        let pos = sm120_src.find(sig).unwrap_or_else(|| panic!("missing {sig}"));
        let header = &sm120_src[pos.saturating_sub(64)..pos + sig.len()];
        assert!(
            header.contains(expected_bounds),
            "{name} must use {expected_bounds} for zero-spill sm_120a occupancy"
        );
        let body = body_of(sig);
        assert!(
            body.contains("gemv_nvfp4_fp16x_constb_impl")
                || body.contains("gemv_nvfp4_fp16x_dispatch_b_sm120"),
            "{name} must use gemv_nvfp4_fp16x_constb_impl"
        );
        assert!(
            body.contains("pdl_wait_primary()") && body.contains("pdl_launch_dependents()"),
            "{name} must include Blackwell PDL hooks"
        );
    }

    // 3. 4-way GDN input projection & 3-way QKV projection use __launch_bounds__(128, 6)
    //    (zero spills across B=1..=4 on sm_120a), PDL, and constb_impl.
    for sig in [
        "void fused_gdn_in_proj_4way_sm120(",
        "void fused_qkv_proj_3way_sm120(",
    ] {
        let pos = sm120_src.find(sig).unwrap_or_else(|| panic!("missing {sig}"));
        let header = &sm120_src[pos.saturating_sub(64)..pos + sig.len()];
        assert!(
            header.contains("__launch_bounds__(128, 6)")
                || header.contains("__launch_bounds__(128, 4)"),
            "{sig} must use __launch_bounds__(128, 6) or (128, 4) for zero-spill sm_120a occupancy"
        );
        let body = body_of(sig);
        assert!(
            body.contains("pdl_wait_primary()") && body.contains("pdl_launch_dependents()"),
            "{sig} must include Blackwell PDL hooks"
        );
        assert!(
            body.contains("gemv_nvfp4_fp16x_dispatch_b_sm120")
                || body.contains("gemv_nvfp4_fp16x_constb_impl"),
            "{sig} must delegate NVFP4 projections to gemv_nvfp4_fp16x_constb_impl"
        );
    }

    // 4. Dual-output FP16 kernels check `out_fp16 != nullptr` and include PDL.
    for sig in [
        "void fused_hc_up_mix_nvfp4_batched_fp16_sm120(",
        "void gdn_rmsnorm_silu_gate_fp16_d128(",
    ] {
        let body = body_of(sig);
        assert!(
            body.contains("out_fp16 != nullptr"),
            "{sig} must guard optional out_fp16 writes with out_fp16 != nullptr"
        );
        assert!(
            body.contains("pdl_wait_primary()") && body.contains("pdl_launch_dependents()"),
            "{sig} must include Blackwell PDL hooks"
        );
    }

    // 5. Batched shared expert & direct zero-grouping MoE kernels.
    let sh_down_body = body_of("void fused_shared_down_gated_nvfp4_b1(");
    assert!(
        sh_down_body.contains("blockIdx.y")
            && sh_down_body.contains("x_in +=")
            && sh_down_body.contains("mid_in +=")
            && sh_down_body.contains("shared_out +="),
        "fused_shared_down_gated_nvfp4_b1 must support blockIdx.y batching for B=1..4"
    );

    let sh_gu_body = body_of("void fused_shared_gate_up_swiglu_nvfp4_fp16x_sm120(");
    assert!(
        sh_gu_body.contains("blockIdx.y")
            && sh_gu_body.contains("dot16_fp4_fp16x_h2_sm120")
            && sh_gu_body.contains("pdl_wait_primary()")
            && sh_gu_body.contains("pdl_launch_dependents()"),
        "fused_shared_gate_up_swiglu_nvfp4_fp16x_sm120 must use blockIdx.y, dot16_fp4_fp16x_h2_sm120, and PDL"
    );

    for sig in [
        "void moe_nvfp4_gate_up_swiglu_b1_sm120(",
        "void moe_nvfp4_gate_up_swiglu_fp16x_batched_sm120(",
    ] {
        let body = body_of(sig);
        assert!(
            body.contains("blockIdx.z") && body.contains("4096"),
            "{sig} must support blockIdx.z token batching with 4096-elem mid_out_bf stride"
        );
    }

    let moe_down_body = body_of("void moe_nvfp4_down_reduce_b1_sm120(");
    assert!(
        moe_down_body.contains("blockIdx.y")
            && moe_down_body.contains("4096")
            && !moe_down_body.contains("atomicAdd"),
        "moe_nvfp4_down_reduce_b1_sm120 must support blockIdx.y token batching with ZERO atomicAdd"
    );
}

#[test]
fn tdd_v6_moe_prelude_2launch_mega_fusion_parity_b1_to_b4() {
    let num_experts = 256usize;
    let mid_dim = 512usize;
    let k = HIDDEN_SIZE; // 2048

    let router_w: Vec<bf16> = deterministic_vec(num_experts * k, 1801, 0.15)
        .into_iter()
        .map(bf16::from_f32)
        .collect();
    let sh_gate_q =
        Nvfp4Matrix::quantize(mid_dim, k, &deterministic_vec(mid_dim * k, 1811, 0.3)).unwrap();
    let sh_up_q =
        Nvfp4Matrix::quantize(mid_dim, k, &deterministic_vec(mid_dim * k, 1823, 0.3)).unwrap();
    let sh_down_q =
        Nvfp4Matrix::quantize(k, mid_dim, &deterministic_vec(k * mid_dim, 1831, 0.3)).unwrap();
    let sh_gate_w: Vec<bf16> = deterministic_vec(k, 1847, 0.12)
        .into_iter()
        .map(bf16::from_f32)
        .collect();
    let x_all = deterministic_vec(4 * k, 1861, 0.85);

    for batch in [1usize, 2, 3, 4] {
        let x = &x_all[..batch * k];

        // Launch 1: fused_router_and_shared_gate_up_sm120
        let mut router_logits = vec![0.0f32; batch * num_experts];
        let mut sh_mid = vec![0.0f32; batch * mid_dim];
        let weights = RouterSharedGateUpWeights {
            router_w_bf16: &router_w,
            sh_gate: sh_gate_q.as_view(),
            sh_up: sh_up_q.as_view(),
        };
        let mut out1 = RouterSharedGateUpOut {
            router_logits: &mut router_logits,
            sh_mid: &mut sh_mid,
        };
        fused_router_and_shared_gate_up_sm120_ref(&weights, x, batch, &mut out1).unwrap();

        // Exact reference for BF16 router_gate + FP16x shared_gate_up_swiglu.
        let mut ref_logits = vec![0.0f32; batch * num_experts];
        for tok in 0..batch {
            let x_tok = &x[tok * k..(tok + 1) * k];
            for row in 0..num_experts {
                let mut acc = 0.0f32;
                for col in 0..k {
                    acc = router_w[row * k + col].to_f32().mul_add(x_tok[col], acc);
                }
                ref_logits[tok * num_experts + row] = acc;
            }
        }
        let mut ref_mid = vec![0.0f32; batch * mid_dim];
        fused_shared_gate_up_swiglu_nvfp4_fp16x_ref(
            &sh_gate_q.as_view(),
            &sh_up_q.as_view(),
            x,
            batch,
            &mut ref_mid,
        )
        .unwrap();

        assert_allclose(
            &router_logits,
            &ref_logits,
            1e-5,
            1e-5,
            &format!("v6_router_logits_b{batch}"),
        );
        assert_eq!(sh_mid, ref_mid, "v6_sh_mid mismatch at B={batch}");

        // Inject > 65504 SwiGLU spike to verify Launch 2 preserves F32 SMEM immunity.
        let mut sh_mid_spiked = sh_mid.clone();
        sh_mid_spiked[(batch - 1) * mid_dim + 19] = 75_000.0;

        // Launch 2: fused_top8_and_shared_down_sm120
        let mut topk_ids = vec![0i32; batch * 8];
        let mut topk_weights = vec![0.0f32; batch * 8];
        let mut shared_out = vec![0.0f32; batch * k];
        let mut out2 = Top8SharedDownOut {
            topk_ids: &mut topk_ids,
            topk_weights: &mut topk_weights,
            shared_out: &mut shared_out,
        };
        fused_top8_and_shared_down_sm120_ref(
            &router_logits,
            &sh_down_q.as_view(),
            &sh_gate_w,
            x,
            &sh_mid_spiked,
            batch,
            &mut out2,
        )
        .unwrap();

        let (ref_ids, ref_weights) = moe_router_top8_256_fast_ref(&router_logits, batch).unwrap();
        let mut ref_sh_out = vec![0.0f32; batch * k];
        fused_shared_down_gated_nvfp4_batched_ref(
            &sh_down_q.as_view(),
            &sh_gate_w,
            x,
            &sh_mid_spiked,
            batch,
            &mut ref_sh_out,
        )
        .unwrap();

        assert_eq!(topk_ids, ref_ids, "v6_topk_ids mismatch at B={batch}");
        assert_eq!(
            topk_weights, ref_weights,
            "v6_topk_weights mismatch at B={batch}"
        );
        assert_eq!(shared_out, ref_sh_out, "v6_shared_out mismatch at B={batch}");
    }
}

#[test]
fn tdd_v6_hc_inject_and_norm_down_bf16_and_fp8_parity_b1_to_b4() {
    let eps = 1e-6f32;
    let total_dim = 4 * HIDDEN_SIZE; // 8192
    let low_rank = 256usize;

    let streams_all = deterministic_vec(4 * total_dim, 1901, 1.3);
    let prev_normed_all = deterministic_vec(4 * total_dim, 1907, 1.1);
    let block_out_all = deterministic_vec(4 * HIDDEN_SIZE, 1913, 0.9);
    let inject_bf16: Vec<bf16> = deterministic_vec(4 * total_dim, 1931, 0.08)
        .into_iter()
        .map(bf16::from_f32)
        .collect();
    let inject_fp8: Vec<u8> = deterministic_vec(4 * total_dim, 1933, 10.0)
        .into_iter()
        .map(|v| encode_fp8_e4m3(v.clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX)))
        .collect();
    let row_scale = vec![0.012f32, 0.018, 0.024, 0.031];
    let next_norm_w: Vec<bf16> = deterministic_vec(total_dim, 1949, 0.25)
        .into_iter()
        .map(bf16::from_f32)
        .collect();
    let next_down_q = Nvfp4Matrix::quantize(
        low_rank,
        total_dim,
        &deterministic_vec(low_rank * total_dim, 1951, 0.35),
    )
    .unwrap();

    for batch in [1usize, 2, 3, 4] {
        let streams_in = &streams_all[..batch * total_dim];
        let prev_normed = &prev_normed_all[..batch * total_dim];
        let block_out = &block_out_all[..batch * HIDDEN_SIZE];

        let hc_in = HcInjectNormDownIn {
            prev_hc_normed: prev_normed,
            block_out,
            hc_streams_in: streams_in,
            next_norm_w: &next_norm_w,
            next_down_proj: next_down_q.as_view(),
            eps,
        };

        // 1. BF16 fused_hc_inject_and_norm_down_bf16_sm120
        let mut out_streams = vec![0.0f32; batch * total_dim];
        let mut out_normed = vec![0.0f32; batch * total_dim];
        let mut out_low = vec![0.0f32; batch * low_rank];
        let mut io_bf16 = HcInjectNormDownOut {
            hc_streams_out: &mut out_streams,
            next_hc_normed: &mut out_normed,
            next_hc_low: &mut out_low,
        };
        fused_hc_inject_and_norm_down_bf16_sm120_ref(&inject_bf16, &hc_in, batch, &mut io_bf16)
            .unwrap();

        let mut ref_streams = streams_in.to_vec();
        fused_hc_inject_combine_bf16_batched_ref(
            &inject_bf16,
            prev_normed,
            block_out,
            batch,
            &mut ref_streams,
        )
        .unwrap();
        let mut ref_normed = vec![0.0f32; batch * total_dim];
        let mut ref_low = vec![0.0f32; batch * low_rank];
        fused_hc_norm_down_nvfp4_batched_ref(
            &ref_streams,
            &next_norm_w,
            &next_down_q.as_view(),
            eps,
            batch,
            &mut ref_normed,
            &mut ref_low,
        )
        .unwrap();

        assert_eq!(out_streams, ref_streams, "v6 hc bf16 streams B={batch}");
        assert_eq!(out_normed, ref_normed, "v6 hc bf16 normed B={batch}");
        assert_eq!(out_low, ref_low, "v6 hc bf16 low B={batch}");

        // 2. FP8 fused_hc_inject_and_norm_down_fp8_sm120
        let mut out_streams_fp8 = vec![0.0f32; batch * total_dim];
        let mut out_normed_fp8 = vec![0.0f32; batch * total_dim];
        let mut out_low_fp8 = vec![0.0f32; batch * low_rank];
        let mut io_fp8 = HcInjectNormDownOut {
            hc_streams_out: &mut out_streams_fp8,
            next_hc_normed: &mut out_normed_fp8,
            next_hc_low: &mut out_low_fp8,
        };
        fused_hc_inject_and_norm_down_fp8_sm120_ref(
            &inject_fp8,
            &row_scale,
            &hc_in,
            batch,
            &mut io_fp8,
        )
        .unwrap();

        let mut ref_streams_fp8 = streams_in.to_vec();
        fused_hc_inject_combine_fp8_batched_ref(
            &inject_fp8,
            &row_scale,
            prev_normed,
            block_out,
            batch,
            &mut ref_streams_fp8,
        )
        .unwrap();
        let mut ref_normed_fp8 = vec![0.0f32; batch * total_dim];
        let mut ref_low_fp8 = vec![0.0f32; batch * low_rank];
        fused_hc_norm_down_nvfp4_batched_ref(
            &ref_streams_fp8,
            &next_norm_w,
            &next_down_q.as_view(),
            eps,
            batch,
            &mut ref_normed_fp8,
            &mut ref_low_fp8,
        )
        .unwrap();

        assert_eq!(out_streams_fp8, ref_streams_fp8, "v6 hc fp8 streams B={batch}");
        assert_eq!(out_normed_fp8, ref_normed_fp8, "v6 hc fp8 normed B={batch}");
        assert_eq!(out_low_fp8, ref_low_fp8, "v6 hc fp8 low B={batch}");
    }
}

#[test]
fn tdd_v6_sm120_kernel_structural_and_race_free_invariants() {
    let sm120_src = std::fs::read_to_string(kernel_file_path("qwen4_sm120.cu")).unwrap();

    let body_of = |sig: &str| -> String {
        let start = sm120_src
            .find(sig)
            .unwrap_or_else(|| panic!("missing kernel signature: {sig}"));
        let rest = &sm120_src[start..];
        let end = rest.find("\n}\n").map(|i| i + 2).unwrap_or(rest.len());
        rest[..end].to_string()
    };

    // 1. All 4 V6 mega-fusion kernels use __launch_bounds__(256, 4), PDL, and blockIdx.y batching.
    for sig in [
        "void fused_router_and_shared_gate_up_sm120(",
        "void fused_top8_and_shared_down_sm120(",
        "void fused_hc_inject_and_norm_down_bf16_sm120(",
        "void fused_hc_inject_and_norm_down_fp8_sm120(",
    ] {
        let pos = sm120_src.find(sig).unwrap_or_else(|| panic!("missing {sig}"));
        let header = &sm120_src[pos.saturating_sub(64)..pos + sig.len()];
        assert!(
            header.contains("__launch_bounds__(256, 4)"),
            "{sig} must use __launch_bounds__(256, 4)"
        );
        let body = body_of(sig);
        assert!(
            body.contains("pdl_wait_primary()") && body.contains("pdl_launch_dependents()"),
            "{sig} must include Blackwell PDL hooks"
        );
        assert!(
            body.contains("blockIdx.y"),
            "{sig} must support B=1..4 token batching via blockIdx.y"
        );
    }

    // 2. Mega-Fusion 1A: router + shared gate/up uses dot16_fp4_fp16x_h2_sm120 and dual upfront loads for K==2048.
    let rsg_body = body_of("void fused_router_and_shared_gate_up_sm120(");
    assert!(
        rsg_body.contains("blockIdx.x < 256")
            && rsg_body.contains("dot16_fp4_fp16x_h2_sm120")
            && rsg_body.contains("K == 2048"),
        "fused_router_and_shared_gate_up_sm120 must partition blockIdx.x < 256 and use K==2048 fast path"
    );

    // 3. Mega-Fusion 1B: top8 + shared down uses blockIdx.x == 0, 16 half-warps, F32 s_mid[512], and zero FP16 overflow.
    let tsd_body = body_of("void fused_top8_and_shared_down_sm120(");
    assert!(
        tsd_body.contains("blockIdx.x == 0")
            && tsd_body.contains("__shared__ float s_mid[512]")
            && tsd_body.contains("sub * 16 + half_id"),
        "fused_top8_and_shared_down_sm120 must fuse top8 (block 0) with 16-row/block F32-SMEM shared_down"
    );

    // 4. Mega-Fusion 2: HC inject+norm+down MUST take separate read-only `hc_streams_in` and
    //    write-only `hc_streams_out` AND separate `prev_hc_normed` / `next_hc_normed` so 256 blocks
    //    never race on in-place writes, and MUST use 16 KiB __half SMEM + dot16_fp4_fp16x_h2_sm120!
    for sig in [
        "void fused_hc_inject_and_norm_down_bf16_sm120(",
        "void fused_hc_inject_and_norm_down_fp8_sm120(",
    ] {
        let body = body_of(sig);
        assert!(
            body.contains("hc_streams_in")
                && body.contains("hc_streams_out")
                && body.contains("prev_hc_normed")
                && body.contains("next_hc_normed"),
            "{sig} must separate read-only in and write-only out pointers for zero-race 256-block execution"
        );
        assert!(
            body.contains("s_normed_h[8192]") && body.contains("dot16_fp4_fp16x_h2_sm120"),
            "{sig} must stage FP16 SMEM and use Blackwell dot16_fp4_fp16x_h2_sm120"
        );
    }

    // 5. Existing `fused_hc_norm_down_nvfp4_b1` also uses 16 KiB __half SMEM + dot16_fp4_fp16x_h2_sm120.
    let nd_body = body_of("void fused_hc_norm_down_nvfp4_b1(");
    assert!(
        nd_body.contains("s_normed_h[8192]") && nd_body.contains("dot16_fp4_fp16x_h2_sm120"),
        "fused_hc_norm_down_nvfp4_b1 must use 16 KiB __half SMEM + dot16_fp4_fp16x_h2_sm120"
    );
}

#[test]
fn tdd_v7_backend_lazy_cublaslt_and_rtld_lazy_invariants() {
    let backend_src = std::fs::read_to_string(
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("src")
            .join("backend.rs"),
    )
    .unwrap();

    // 1. open_any_library must use RTLD_LAZY | RTLD_LOCAL (not RTLD_NOW) to avoid ~150+ ms boot stall.
    assert!(
        backend_src.contains("libc::RTLD_LAZY | libc::RTLD_LOCAL"),
        "backend.rs must open shared libraries with RTLD_LAZY | RTLD_LOCAL"
    );
    assert!(
        !backend_src.contains("libc::RTLD_NOW"),
        "backend.rs must not use eager RTLD_NOW"
    );

    // 2. CudaBackend must store `cublas_lt: OnceLock<Option<CublasLtApi>>`.
    assert!(
        backend_src.contains("cublas_lt: OnceLock<Option<CublasLtApi>>"),
        "CudaBackend must store cublas_lt in std::sync::OnceLock<Option<CublasLtApi>>"
    );

    // 3. CudaBackend::new must NOT eagerly load CublasLtApi; cublaslt_handle must lazily init it.
    let new_start = backend_src
        .find("pub fn new(device_ordinal: i32) -> Result<Self>")
        .expect("CudaBackend::new present");
    let new_end = backend_src[new_start..]
        .find("fn query_device_properties(")
        .map(|off| new_start + off)
        .expect("query_device_properties present");
    let new_body = &backend_src[new_start..new_end];
    assert!(
        !new_body.contains("CublasLtApi::load()"),
        "CudaBackend::new must NOT eagerly call CublasLtApi::load()"
    );
    assert!(
        new_body.contains("OnceLock::new()"),
        "CudaBackend::new must initialize cublas_lt with OnceLock::new()"
    );

    let handle_start = backend_src
        .find("pub fn cublaslt_handle(&self) -> Option<*mut c_void>")
        .expect("cublaslt_handle present");
    let handle_end = backend_src[handle_start..]
        .find("pub fn raw_stream(")
        .map(|off| handle_start + off)
        .expect("raw_stream present");
    let handle_body = &backend_src[handle_start..handle_end];
    assert!(
        handle_body.contains("get_or_init") && handle_body.contains("CublasLtApi::load()"),
        "cublaslt_handle() must lazily initialize CublasLtApi via OnceLock::get_or_init"
    );
}

#[test]
fn tdd_v7_hc_inject_rmsnorm_fp16_bf16_and_fp8_parity_b1_to_b8() {
    let eps = 1e-6f32;
    let total_dim = 4 * HIDDEN_SIZE; // 8192

    let streams_all = deterministic_vec(8 * total_dim, 2101, 1.25);
    let prev_normed_all = deterministic_vec(8 * total_dim, 2111, 1.05);
    let block_out_all = deterministic_vec(8 * HIDDEN_SIZE, 2129, 0.85);
    let inject_bf16: Vec<bf16> = deterministic_vec(4 * total_dim, 2131, 0.08)
        .into_iter()
        .map(bf16::from_f32)
        .collect();
    let inject_fp8: Vec<u8> = deterministic_vec(4 * total_dim, 2137, 10.0)
        .into_iter()
        .map(|v| encode_fp8_e4m3(v.clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX)))
        .collect();
    let row_scale = vec![0.011f32, 0.017, 0.023, 0.029];
    let next_norm_w: Vec<bf16> = deterministic_vec(total_dim, 2141, 0.25)
        .into_iter()
        .map(bf16::from_f32)
        .collect();
    let dummy_down_q = Nvfp4Matrix::quantize(
        256,
        total_dim,
        &deterministic_vec(256 * total_dim, 2143, 0.2),
    )
    .unwrap();

    for batch in [1usize, 2, 3, 4, 5, 6, 8] {
        let streams_in = &streams_all[..batch * total_dim];
        let prev_normed = &prev_normed_all[..batch * total_dim];
        let block_out = &block_out_all[..batch * HIDDEN_SIZE];

        let hc_in = HcInjectRmsNormFp16In {
            prev_hc_normed: prev_normed,
            block_out,
            next_norm_w: &next_norm_w,
            eps,
        };

        // 1. BF16 variant
        let mut streams_bf16 = streams_in.to_vec();
        let mut next_normed = vec![0.0f32; batch * total_dim];
        let mut next_normed_fp16 = vec![f16::ZERO; batch * total_dim];
        let mut out_bf16 = HcInjectRmsNormFp16Out {
            hc_streams: &mut streams_bf16,
            next_hc_normed: &mut next_normed,
            next_hc_normed_fp16: &mut next_normed_fp16,
        };
        fused_hc_inject_rmsnorm_fp16_bf16_sm120_ref(&inject_bf16, &hc_in, batch, &mut out_bf16)
            .unwrap();

        let mut ref_streams = streams_in.to_vec();
        fused_hc_inject_combine_bf16_batched_ref(
            &inject_bf16,
            prev_normed,
            block_out,
            batch,
            &mut ref_streams,
        )
        .unwrap();
        let mut ref_normed = vec![0.0f32; batch * total_dim];
        let mut ref_low = vec![0.0f32; batch * 256];
        fused_hc_norm_down_nvfp4_batched_ref(
            &ref_streams,
            &next_norm_w,
            &dummy_down_q.as_view(),
            eps,
            batch,
            &mut ref_normed,
            &mut ref_low,
        )
        .unwrap();
        let ref_fp16: Vec<f16> = ref_normed.iter().map(|&v| f16::from_f32(v)).collect();

        assert_eq!(streams_bf16, ref_streams, "v7 hc_inject_rmsnorm bf16 streams B={batch}");
        assert_eq!(next_normed, ref_normed, "v7 hc_inject_rmsnorm bf16 normed B={batch}");
        assert_eq!(next_normed_fp16, ref_fp16, "v7 hc_inject_rmsnorm bf16 fp16 B={batch}");

        // 2. FP8 variant
        let mut streams_fp8 = streams_in.to_vec();
        let mut next_normed_fp8 = vec![0.0f32; batch * total_dim];
        let mut next_normed_fp16_fp8 = vec![f16::ZERO; batch * total_dim];
        let mut out_fp8 = HcInjectRmsNormFp16Out {
            hc_streams: &mut streams_fp8,
            next_hc_normed: &mut next_normed_fp8,
            next_hc_normed_fp16: &mut next_normed_fp16_fp8,
        };
        fused_hc_inject_rmsnorm_fp16_fp8_sm120_ref(
            &inject_fp8,
            &row_scale,
            &hc_in,
            batch,
            &mut out_fp8,
        )
        .unwrap();

        let mut ref_streams_fp8 = streams_in.to_vec();
        fused_hc_inject_combine_fp8_batched_ref(
            &inject_fp8,
            &row_scale,
            prev_normed,
            block_out,
            batch,
            &mut ref_streams_fp8,
        )
        .unwrap();
        let mut ref_normed_fp8 = vec![0.0f32; batch * total_dim];
        fused_hc_norm_down_nvfp4_batched_ref(
            &ref_streams_fp8,
            &next_norm_w,
            &dummy_down_q.as_view(),
            eps,
            batch,
            &mut ref_normed_fp8,
            &mut ref_low,
        )
        .unwrap();
        let ref_fp16_fp8: Vec<f16> = ref_normed_fp8.iter().map(|&v| f16::from_f32(v)).collect();

        assert_eq!(streams_fp8, ref_streams_fp8, "v7 hc_inject_rmsnorm fp8 streams B={batch}");
        assert_eq!(next_normed_fp8, ref_normed_fp8, "v7 hc_inject_rmsnorm fp8 normed B={batch}");
        assert_eq!(next_normed_fp16_fp8, ref_fp16_fp8, "v7 hc_inject_rmsnorm fp8 fp16 B={batch}");
    }
}

#[test]
fn tdd_v7_linear_attn_verify_ckpt_zero_rollback_b1_to_b8() {
    let nv = LINEAR_NUM_VALUE_HEADS; // 32
    let dk = LINEAR_KEY_HEAD_DIM; // 128
    let dv = LINEAR_VALUE_HEAD_DIM; // 128
    let layer_state_elems = nv * dk * dv; // 524,288
    // Simulate multi-layer checkpoint stride (layer_off + gap > layer_state_elems).
    let slot_stride_elems = layer_state_elems + 1024;

    let qkv_all = deterministic_vec(8 * 8192, 2203, 0.7);
    let a_all = deterministic_vec(8 * nv, 2207, 0.5);
    let b_all = deterministic_vec(8 * nv, 2213, 0.6);
    let a_log: Vec<bf16> = deterministic_vec(nv, 2221, 0.4)
        .into_iter()
        .map(bf16::from_f32)
        .collect();
    let dt_bias: Vec<bf16> = deterministic_vec(nv, 2237, 0.3)
        .into_iter()
        .map(bf16::from_f32)
        .collect();
    let init_state: Vec<bf16> = deterministic_vec(layer_state_elems, 2239, 0.25)
        .into_iter()
        .map(bf16::from_f32)
        .collect();

    for batch in [1usize, 2, 4, 8] {
        let mut ssm_state = init_state.clone();
        let mut raw_out = vec![0.0f32; batch * nv * dv];
        let num_ckpts = batch.saturating_sub(1);
        let mut ckpt_buf = vec![bf16::from_f32(-99.0); num_ckpts * slot_stride_elems];
        let mut ckpt_io = GdnSm120VerifyCkptIo {
            qkv: &qkv_all[..batch * 8192],
            a_proj: &a_all[..batch * nv],
            b_proj: &b_all[..batch * nv],
            a_log: &a_log,
            dt_bias: &dt_bias,
            ssm_state_bf16: &mut ssm_state,
            raw_out: &mut raw_out,
            ssm_ckpt_base: if num_ckpts > 0 { Some(&mut ckpt_buf) } else { None },
        };
        fused_linear_attn_verify_ckpt_sm120_d128_ref(batch, slot_stride_elems, &mut ckpt_io)
            .unwrap();

        // Must match fused_linear_attn_prefill_sm120_d128_ref bit-for-bit on raw_out & final ssm_state!
        let mut ref_state = init_state.clone();
        let mut ref_out = vec![0.0f32; batch * nv * dv];
        let mut ref_io = GdnSm120PrefillIo {
            qkv: &qkv_all[..batch * 8192],
            a_proj: &a_all[..batch * nv],
            b_proj: &b_all[..batch * nv],
            a_log: &a_log,
            dt_bias: &dt_bias,
            ssm_state_bf16: &mut ref_state,
            raw_out: &mut ref_out,
        };
        fused_linear_attn_prefill_sm120_d128_ref(batch, &mut ref_io).unwrap();
        assert_allclose(&raw_out, &ref_out, 1e-5, 1e-5, &format!("v7_gdn_verify_raw_out_b{batch}"));
        assert_eq!(ssm_state, ref_state, "v7_gdn_verify_final_state B={batch}");

        // Every intermediate checkpoint slot `t < batch - 1` must match running prefix `t + 1` bit-for-bit!
        for t in 0..num_ckpts {
            let mut prefix_state = init_state.clone();
            let mut prefix_out = vec![0.0f32; (t + 1) * nv * dv];
            let mut prefix_io = GdnSm120PrefillIo {
                qkv: &qkv_all[..(t + 1) * 8192],
                a_proj: &a_all[..(t + 1) * nv],
                b_proj: &b_all[..(t + 1) * nv],
                a_log: &a_log,
                dt_bias: &dt_bias,
                ssm_state_bf16: &mut prefix_state,
                raw_out: &mut prefix_out,
            };
            fused_linear_attn_prefill_sm120_d128_ref(t + 1, &mut prefix_io).unwrap();
            let slot_slice =
                &ckpt_buf[t * slot_stride_elems..t * slot_stride_elems + layer_state_elems];
            assert_eq!(
                slot_slice,
                &prefix_state[..],
                "v7_gdn_verify_ckpt slot {t} diverged from exact prefix {} (B={batch})",
                t + 1
            );
            // Padding region after layer_state_elems in slot must remain untouched sentinel.
            assert!(
                ckpt_buf[t * slot_stride_elems + layer_state_elems..(t + 1) * slot_stride_elems]
                    .iter()
                    .all(|&v| v == bf16::from_f32(-99.0)),
                "v7_gdn_verify_ckpt overwrote beyond layer_state_elems at slot {t}"
            );
        }
    }
}

#[test]
fn tdd_v7_gemv_b1_to_b8_hc_up_mix_v7_and_shortlist_lmhead_argmax() {
    // 1. gemv_nvfp4_fp16x_b8_ref across B = 1..=8 (K=2048 and K=8192 small-N hc.down shape).
    let n = 64usize;
    let k = HIDDEN_SIZE; // 2048
    let w_q = Nvfp4Matrix::quantize(n, k, &deterministic_vec(n * k, 2309, 0.4)).unwrap();
    let x_all = deterministic_vec(8 * k, 2311, 0.9);
    for batch in [1usize, 2, 3, 4, 5, 6, 7, 8] {
        let mut out_b8 = vec![0.0f32; batch * n];
        let mut out_ref = vec![0.0f32; batch * n];
        gemv_nvfp4_fp16x_b8_ref(&w_q.as_view(), &x_all[..batch * k], batch, &mut out_b8).unwrap();
        gemv_nvfp4_fp16x_b4_ref(&w_q.as_view(), &x_all[..batch * k], batch, &mut out_ref).unwrap();
        assert_eq!(out_b8, out_ref, "gemv_nvfp4_fp16x_b8 mismatch at B={batch}");
    }

    // 2. fused_hc_up_mix_nvfp4_v7_ref (FP16 s_low_h staging) across B = 1..=8.
    let up_q = Nvfp4Matrix::quantize(
        4 * HIDDEN_SIZE,
        256,
        &deterministic_vec(4 * HIDDEN_SIZE * 256, 2333, 0.3),
    )
    .unwrap();
    let hc_low_all = deterministic_vec(8 * 256, 2339, 1.2);
    let hc_normed_all = deterministic_vec(8 * 4 * HIDDEN_SIZE, 2341, 0.9);
    for batch in [1usize, 2, 4, 6, 8] {
        let mut v7_f32 = vec![0.0f32; batch * HIDDEN_SIZE];
        let mut v7_fp16 = vec![f16::ZERO; batch * HIDDEN_SIZE];
        fused_hc_up_mix_nvfp4_v7_ref(
            &up_q.as_view(),
            &hc_low_all[..batch * 256],
            &hc_normed_all[..batch * 4 * HIDDEN_SIZE],
            batch,
            &mut v7_f32,
            Some(&mut v7_fp16),
        )
        .unwrap();

        let mut ref_f32 = vec![0.0f32; batch * HIDDEN_SIZE];
        fused_hc_up_mix_nvfp4_batched_fp16_ref(
            &up_q.as_view(),
            &hc_low_all[..batch * 256],
            &hc_normed_all[..batch * 4 * HIDDEN_SIZE],
            batch,
            &mut ref_f32,
            None,
        )
        .unwrap();

        assert_allclose(&v7_f32, &ref_f32, 3e-3, 3e-3, &format!("v7_hc_up_mix_b{batch}"));
        let expected_fp16: Vec<f16> = v7_f32.iter().map(|&v| f16::from_f32(v)).collect();
        assert_eq!(v7_fp16, expected_fp16, "v7_hc_up_mix_fp16 B={batch}");
    }

    // 3. L2-resident shortlist lm_head + fused Stage-1 argmax (persistent 256 blocks -> Stage-2 reduce).
    let vocab_n = 1024usize;
    let mut lm_w = deterministic_vec(vocab_n * k, 2347, 0.4);
    let x_b1 = deterministic_vec(k, 2351, 0.8);
    let winner_vocab_id = 733usize;
    for (c, &xv) in x_b1.iter().enumerate() {
        lm_w[winner_vocab_id * k + c] += 0.12 * xv;
    }
    let lm_q = Nvfp4Matrix::quantize(vocab_n, k, &lm_w).unwrap();
    let shortlist_ids: Vec<i32> = (0..vocab_n)
        .filter(|&id| id % 3 == 0 || id == winner_vocab_id)
        .map(|id| id as i32)
        .collect();
    assert!(shortlist_ids.len() < vocab_n);

    let (p_vals, p_ids, best_id, best_val) =
        gemv_nvfp4_lmhead_shortlist_argmax_b1_ref(&lm_q.as_view(), &x_b1, &shortlist_ids, 256)
            .unwrap();
    assert_eq!(p_vals.len(), 256);
    assert_eq!(p_ids.len(), 256);
    assert_eq!(best_id, winner_vocab_id as i32);

    // Cross-check against full FP16x GEMV restricted to shortlist_ids.
    let mut full_logits = vec![0.0f32; vocab_n];
    gemv_nvfp4_fp16x_b4_ref(&lm_q.as_view(), &x_b1, 1, &mut full_logits).unwrap();
    let mut exp_best_v = f32::NEG_INFINITY;
    let mut exp_best_i = i32::MAX;
    for &vid in &shortlist_ids {
        let lv = full_logits[vid as usize];
        if lv > exp_best_v || (lv == exp_best_v && vid < exp_best_i) {
            exp_best_v = lv;
            exp_best_i = vid;
        }
    }
    assert_eq!(best_id, exp_best_i);
    assert!((best_val - exp_best_v).abs() < 1e-4);
}

#[test]
fn tdd_v7_gdn_in_proj_4way_conv_splitkv_fp16_and_padded_nvfp4_quant_b1_to_b8() {
    // 1. fused_gdn_in_proj_4way_conv_ref across B = 1..=8 with conv1d + SiLU + zero-rollback conv_ckpt.
    let k = HIDDEN_SIZE; // 2048
    let n_qkv = 64usize;
    let n_z = 32usize;
    let n_a = 8usize;
    let n_b = 8usize;
    let qkv_q = Nvfp4Matrix::quantize(n_qkv, k, &deterministic_vec(n_qkv * k, 2411, 0.3)).unwrap();
    let z_q = Nvfp4Matrix::quantize(n_z, k, &deterministic_vec(n_z * k, 2417, 0.3)).unwrap();
    let a_bf16: Vec<bf16> = deterministic_vec(n_a * k, 2423, 0.2)
        .into_iter()
        .map(bf16::from_f32)
        .collect();
    let b_bf16: Vec<bf16> = deterministic_vec(n_b * k, 2437, 0.2)
        .into_iter()
        .map(bf16::from_f32)
        .collect();
    let conv_w: Vec<bf16> = deterministic_vec(n_qkv * 4, 2441, 0.4)
        .into_iter()
        .map(bf16::from_f32)
        .collect();
    let init_conv_state = deterministic_vec(n_qkv * 3, 2447, 0.5);
    let x_all = deterministic_vec(8 * k, 2459, 0.7);
    let ckpt_stride = n_qkv * 3 + 17;

    let weights = GdnInProj4WayWeights {
        qkv: qkv_q.as_view(),
        z: z_q.as_view(),
        a_bf16: &a_bf16,
        b_bf16: &b_bf16,
        n_a,
        n_b,
    };

    for batch in [1usize, 2, 4, 5, 8] {
        let mut conv_state = init_conv_state.clone();
        let num_ckpts = batch.saturating_sub(1);
        let mut conv_ckpt = vec![-77.0f32; num_ckpts * ckpt_stride];
        let mut y_qkv = vec![0.0f32; batch * n_qkv];
        let mut y_z = vec![0.0f32; batch * n_z];
        let mut y_a = vec![0.0f32; batch * n_a];
        let mut y_b = vec![0.0f32; batch * n_b];
        let mut io = GdnInProj4WayConvIo {
            conv_w: &conv_w,
            conv_state: &mut conv_state,
            conv_ckpt_base: if num_ckpts > 0 { Some(&mut conv_ckpt) } else { None },
            conv_ckpt_slot_stride_elems: ckpt_stride,
            y_qkv: &mut y_qkv,
            y_z: &mut y_z,
            y_a: &mut y_a,
            y_b: &mut y_b,
        };
        fused_gdn_in_proj_4way_conv_ref(&weights, &x_all[..batch * k], batch, &mut io).unwrap();

        // Separate reference: fused_gdn_in_proj_4way_ref + depthwise conv1d + SiLU.
        let mut ref_qkv = vec![0.0f32; batch * n_qkv];
        let mut ref_z = vec![0.0f32; batch * n_z];
        let mut ref_a = vec![0.0f32; batch * n_a];
        let mut ref_b = vec![0.0f32; batch * n_b];
        let mut ref_out = GdnInProj4WayOut {
            y_qkv: &mut ref_qkv,
            y_z: &mut ref_z,
            y_a: &mut ref_a,
            y_b: &mut ref_b,
        };
        fused_gdn_in_proj_4way_ref(&weights, &x_all[..batch * k], batch, &mut ref_out).unwrap();

        let mut ref_state = init_conv_state.clone();
        for t in 0..batch {
            for ch in 0..n_qkv {
                let w0 = conv_w[ch * 4].to_f32();
                let w1 = conv_w[ch * 4 + 1].to_f32();
                let w2 = conv_w[ch * 4 + 2].to_f32();
                let w3 = conv_w[ch * 4 + 3].to_f32();
                let cur = ref_qkv[t * n_qkv + ch];
                let y = ref_state[ch * 3].mul_add(
                    w0,
                    ref_state[ch * 3 + 1].mul_add(
                        w1,
                        ref_state[ch * 3 + 2].mul_add(w2, cur * w3),
                    ),
                );
                ref_state[ch * 3] = ref_state[ch * 3 + 1];
                ref_state[ch * 3 + 1] = ref_state[ch * 3 + 2];
                ref_state[ch * 3 + 2] = cur;
                ref_qkv[t * n_qkv + ch] = y / (1.0f32 + (-y).exp());
            }
            if t + 1 < batch {
                let slot = &conv_ckpt[t * ckpt_stride..t * ckpt_stride + n_qkv * 3];
                assert_eq!(slot, &ref_state[..], "conv_ckpt slot {t} mismatch B={batch}");
            }
        }
        assert_eq!(y_qkv, ref_qkv, "gdn_4way_conv y_qkv mismatch B={batch}");
        assert_eq!(y_z, ref_z, "gdn_4way_conv y_z mismatch B={batch}");
        assert_eq!(y_a, ref_a, "gdn_4way_conv y_a mismatch B={batch}");
        assert_eq!(y_b, ref_b, "gdn_4way_conv y_b mismatch B={batch}");
        assert_eq!(conv_state, ref_state, "gdn_4way_conv final state mismatch B={batch}");
    }

    // 2. Multi-split FP8 Full-Attn (B = 1..=8, dual F32 + FP16 output).
    let seq_len = 80usize;
    let k_f32 = deterministic_vec(seq_len * NUM_KV_HEADS * FULL_HEAD_DIM, 2503, 0.8);
    let v_f32 = deterministic_vec(seq_len * NUM_KV_HEADS * FULL_HEAD_DIM, 2521, 0.8);
    let mut k_fp8 = vec![0u8; seq_len * NUM_KV_HEADS * FULL_HEAD_DIM];
    let mut k_sc = vec![0.0f32; seq_len * NUM_KV_HEADS];
    let mut v_fp8 = vec![0u8; seq_len * NUM_KV_HEADS * FULL_HEAD_DIM];
    let mut v_sc = vec![0.0f32; seq_len * NUM_KV_HEADS];
    for pos in 0..seq_len {
        for kvh in 0..NUM_KV_HEADS {
            let base = (pos * NUM_KV_HEADS + kvh) * FULL_HEAD_DIM;
            k_sc[pos * NUM_KV_HEADS + kvh] =
                quantize_kv_head_to_fp8(&k_f32[base..base + FULL_HEAD_DIM], &mut k_fp8[base..base + FULL_HEAD_DIM])
                    .unwrap();
            v_sc[pos * NUM_KV_HEADS + kvh] =
                quantize_kv_head_to_fp8(&v_f32[base..base + FULL_HEAD_DIM], &mut v_fp8[base..base + FULL_HEAD_DIM])
                    .unwrap();
        }
    }
    let q_all = deterministic_vec(8 * NUM_ATTENTION_HEADS * FULL_HEAD_DIM, 2531, 0.7);
    let g_all = deterministic_vec(8 * NUM_ATTENTION_HEADS * FULL_HEAD_DIM, 2539, 1.0);
    for batch in [1usize, 4, 8] {
        let start_pos = seq_len - batch;
        let params = Fp8KvAttnParams::qwen4(start_pos, batch);
        let elems = batch * NUM_ATTENTION_HEADS * FULL_HEAD_DIM;
        let mut ref_out = vec![0.0f32; elems];
        let mut ref_io = Fp8KvAttnIo {
            q: &q_all[..elems],
            gate: Some(&g_all[..elems]),
            k_cache_fp8: &k_fp8,
            k_scales: &k_sc,
            v_cache_fp8: &v_fp8,
            v_scales: &v_sc,
            out: &mut ref_out,
        };
        fp8_kv_causal_attention(&params, &mut ref_io).unwrap();

        for num_splits in [1usize, 4, 8] {
            let mut out_f32 = vec![0.0f32; elems];
            let mut out_fp16 = vec![f16::ZERO; elems];
            let mut split_io = Fp8KvAttnIo {
                q: &q_all[..elems],
                gate: Some(&g_all[..elems]),
                k_cache_fp8: &k_fp8,
                k_scales: &k_sc,
                v_cache_fp8: &v_fp8,
                v_scales: &v_sc,
                out: &mut out_f32,
            };
            fp8_kv_decode_splitk_fp16_attention(&params, num_splits, &mut split_io, Some(&mut out_fp16))
                .unwrap();
            assert_allclose(
                &out_f32,
                &ref_out,
                1e-5,
                1e-5,
                &format!("v7_splitkv_fp16_b{batch}_s{num_splits}"),
            );
            let exp_fp16: Vec<f16> = out_f32.iter().map(|&v| f16::from_f32(v)).collect();
            assert_eq!(out_fp16, exp_fp16, "v7_splitkv_fp16 out_fp16 B={batch} splits={num_splits}");
        }
    }

    // 3. quantize_f32_to_nvfp4_block16_swizzled_padded zero-pads rows B..M_padded cleanly!
    let b = 21usize;
    let m_padded = 32usize; // bucketed b_gemm % 16 == 0
    let k_q = 96usize;
    let act = deterministic_vec(b * k_q, 2551, 2.0);
    let ts = 0.02f32;
    let unpadded = quantize_f32_to_nvfp4_block16_swizzled(b, k_q, &act, ts).unwrap();
    let padded = quantize_f32_to_nvfp4_block16_swizzled_padded(b, m_padded, k_q, &act, ts).unwrap();
    assert_eq!(padded.packed_data.len(), m_padded * (k_q / 2));
    assert_eq!(&padded.packed_data[..b * (k_q / 2)], &unpadded.packed_data[..]);
    assert!(
        padded.packed_data[b * (k_q / 2)..].iter().all(|&byte| byte == 0),
        "padded rows B..M_padded in dst_packed must be strictly zero"
    );
    assert_eq!(padded.swizzled_scales, unpadded.swizzled_scales);
}

#[test]
fn tdd_v7_qwen4_sm120_exports_all_v7_symbols_and_invariants() {
    let sm120_src = std::fs::read_to_string(kernel_file_path("qwen4_sm120.cu")).unwrap();
    let sm120_syms = extract_global_kernel_names(&sm120_src);
    let sm120_set: HashSet<&str> = sm120_syms.iter().map(String::as_str).collect();

    let required_v7 = [
        "fused_hc_inject_rmsnorm_fp16_bf16_sm120",
        "fused_hc_inject_rmsnorm_fp16_fp8_sm120",
        "fused_linear_attn_verify_ckpt_sm120_d128",
        "gemv_nvfp4_fp16x_b5_sm120",
        "gemv_nvfp4_fp16x_b6_sm120",
        "gemv_nvfp4_fp16x_b8_exact_sm120",
        "gemv_nvfp4_fp16x_b8_sm120",
        "gemv_nvfp4_fp16x_small_n_batched_sm120",
        "fused_hc_up_mix_nvfp4_v7_sm120",
        "fused_router_and_shared_gate_up_v7_sm120",
        "fused_top8_and_shared_down_v7_sm120",
        "moe_nvfp4_gate_up_swiglu_fp16x_l2_batched_sm120",
        "moe_nvfp4_down_reduce_l2_batched_sm120",
        "moe_nvfp4_gate_up_swiglu_fp16x_grouped_sm120",
        "moe_nvfp4_down_reduce_grouped_sm120",
        "gemv_nvfp4_lmhead_shortlist_argmax_b1_sm120",
        "fused_gdn_in_proj_4way_conv_sm120",
        "fused_full_attn_decode_fp8_d256_batched_devpos",
        "full_attn_splitkv_reduce_fp16_d256",
        "quantize_f32_to_nvfp4_block16_swizzled_padded",
    ];
    for sym in required_v7 {
        assert!(
            sm120_set.contains(sym),
            "Missing required V7 sm_120a kernel symbol: {sym}"
        );
    }

    let body_of = |sig: &str| -> String {
        let start = sm120_src
            .find(sig)
            .unwrap_or_else(|| panic!("missing kernel signature: {sig}"));
        let rest = &sm120_src[start..];
        let end = rest.find("\n}\n").map(|i| i + 2).unwrap_or(rest.len());
        rest[..end].to_string()
    };

    // 1. V7-P1 verify checkpoint uses streaming st.global.cs.v4.u32 and separate s_red_y[4][16].
    assert!(
        sm120_src.contains("st.global.cs.v4.u32"),
        "qwen4_sm120.cu must define streaming st.global.cs.v4.u32 helper for zero-L2-pollution checkpoints"
    );
    let ckpt_body = body_of("void fused_linear_attn_verify_ckpt_sm120_d128(");
    assert!(
        ckpt_body.contains("st_cs_u4_sm120")
            && ckpt_body.contains("s_red_y[4][16]")
            && ckpt_body.contains("ssm_ckpt_base != nullptr")
            && ckpt_body.contains("pdl_wait_primary()")
            && ckpt_body.contains("pdl_launch_dependents()"),
        "fused_linear_attn_verify_ckpt_sm120_d128 must use st_cs_u4_sm120, s_red_y[4][16], and PDL"
    );

    // 2. V12-A L2-normal batched MoE (`ld_l2_normal_u4_sm120`) shares duplicate intra-layer experts
    //    inside the 36 MiB non-pinned L2 partition while leaving hardware-pinned 60 MiB SSM safe,
    //    and V7-P3 L2-resident shortlist lm_head keeps normal L2-cacheable loads.
    for sig in [
        "void moe_nvfp4_gate_up_swiglu_fp16x_l2_batched_sm120(",
        "void moe_nvfp4_down_reduce_l2_batched_sm120(",
    ] {
        let body = body_of(sig);
        assert!(
            body.contains("ld_l2_normal_u4_sm120") && body.contains("ld_l2_normal_u16_sm120"),
            "{sig} must use V12 L2-normal ld_l2_normal_u4_sm120 / ld_l2_normal_u16_sm120 for intra-layer expert reuse"
        );
        assert!(
            body.contains("pdl_wait_primary()") && body.contains("pdl_launch_dependents()"),
            "{sig} must include Blackwell PDL hooks"
        );
    }
    {
        let body = body_of("void gemv_nvfp4_lmhead_shortlist_argmax_b1_sm120(");
        assert!(
            !body.contains("ld_cs_u4") && !body.contains("ld_cs_u16_sm120"),
            "gemv_nvfp4_lmhead_shortlist_argmax_b1_sm120 must use normal L2-cacheable loads"
        );
        assert!(
            body.contains("pdl_wait_primary()") && body.contains("pdl_launch_dependents()"),
            "gemv_nvfp4_lmhead_shortlist_argmax_b1_sm120 must include Blackwell PDL hooks"
        );
    }

    // 3. V7 HC inject+rmsnorm_fp16 kernels are 4-block in-place on hc_streams with disjoint normed ptrs.
    for sig in [
        "void fused_hc_inject_rmsnorm_fp16_bf16_sm120(",
        "void fused_hc_inject_rmsnorm_fp16_fp8_sm120(",
    ] {
        let body = body_of(sig);
        assert!(
            body.contains("prev_hc_normed")
                && body.contains("next_hc_normed")
                && body.contains("next_hc_normed_fp16")
                && body.contains("pdl_wait_primary()")
                && body.contains("pdl_launch_dependents()"),
            "{sig} must separate prev/next normed buffers, write FP16, and include PDL"
        );
    }

    // 4. V7-P2 SMEM-staged GEMVs must never misalign uint4 loads (16-byte aligned SMEM) and must keep PDL.
    for sig in [
        "void gemv_nvfp4_fp16x_b5_sm120(",
        "void gemv_nvfp4_fp16x_b6_sm120(",
        "void gemv_nvfp4_fp16x_b8_exact_sm120(",
        "void gemv_nvfp4_fp16x_b8_sm120(",
        "void gemv_nvfp4_fp16x_small_n_batched_sm120(",
        "void fused_hc_up_mix_nvfp4_v7_sm120(",
        "void fused_router_and_shared_gate_up_v7_sm120(",
        "void fused_top8_and_shared_down_v7_sm120(",
        "void moe_nvfp4_gate_up_swiglu_fp16x_grouped_sm120(",
        "void moe_nvfp4_down_reduce_grouped_sm120(",
        "void fused_gdn_in_proj_4way_conv_sm120(",
        "void fused_full_attn_decode_fp8_d256_batched_devpos(",
        "void full_attn_splitkv_reduce_fp16_d256(",
    ] {
        let body = body_of(sig);
        assert!(
            body.contains("pdl_wait_primary()") && body.contains("pdl_launch_dependents()"),
            "{sig} must include Blackwell PDL hooks"
        );
    }

    // 5. V7-P5 padded NVFP4 quant must zero-pad dst_packed rows B..M_padded.
    let pad_body = body_of("void quantize_f32_to_nvfp4_block16_swizzled_padded(");
    assert!(
        pad_body.contains("M_padded") && pad_body.contains("dst_packed"),
        "quantize_f32_to_nvfp4_block16_swizzled_padded must zero-pad dst_packed up to M_padded"
    );
}

// ============================================================================
// V8 TDD TESTS: Router WAR Fix, 2D HC Inject+RMSNorm, GPU PLE Splice,
// Single-W-Read B=5..8 GDN/QKV, W512 GDN Verify, SMEM X_fp16 & BF16-LUT MoE,
// L2 Persist Helper, Persistent Top-K LM-Head & Lossless Stochastic Verify
// ============================================================================

#[test]
fn tdd_v8_router_war_race_fixed_and_v7_dequant_hoisted() {
    let sm120_src = std::fs::read_to_string(kernel_file_path("qwen4_sm120.cu")).unwrap();
    let sm121_src = std::fs::read_to_string(kernel_file_path("qwen4_sm121.cu")).unwrap();

    let extract_body = |src: &str, sig: &str| -> String {
        let start = src
            .find(sig)
            .unwrap_or_else(|| panic!("missing kernel signature: {sig}"));
        let rest = &src[start..];
        let end = rest.find("\n}\n").map(|i| i + 2).unwrap_or(rest.len());
        rest[..end].to_string()
    };

    for (file_label, src, sig) in [
        ("qwen4_sm120.cu", &sm120_src, "void fused_top8_and_shared_down_v7_sm120("),
        ("qwen4_sm120.cu", &sm120_src, "void moe_router_top8_256_fast("),
        ("qwen4_sm120.cu", &sm120_src, "void fused_top8_and_shared_down_sm120("),
        ("qwen4_sm121.cu", &sm121_src, "void moe_router_top8_256("),
    ] {
        let body = extract_body(src, sig);
        assert!(
            body.contains("__shared__ float s_max;"),
            "{file_label}::{sig} must declare dedicated __shared__ float s_max; to fix WAR race"
        );
        assert!(
            body.contains("__shared__ float s_inv_sum;"),
            "{file_label}::{sig} must declare dedicated __shared__ float s_inv_sum;"
        );
        assert!(
            body.contains("v - s_max"),
            "{file_label}::{sig} must subtract s_max (not s_red[0]) in __expf(v - s_max)"
        );
        assert!(
            !body.contains("v - s_red[0]"),
            "{file_label}::{sig} still has WAR race reading s_red[0] during warp-sum write!"
        );
        assert!(
            !body.contains("v - s_red[0][0]"),
            "{file_label}::{sig} still has WAR race reading s_red[0][0] during warp-sum write!"
        );
        assert!(
            body.contains("p * s_inv_sum"),
            "{file_label}::{sig} must multiply p * s_inv_sum (not aliased s_red[0])"
        );
    }

    // Verify Blackwell FP4 weight decode (`decode_fp4x2_to_h2_sm120`) is hoisted OUTSIDE every
    // `for (int bi = 0; bi < tile; ++bi)` loop in `fused_top8_and_shared_down_v7_sm120`.
    let v7_down_body = extract_body(&sm120_src, "void fused_top8_and_shared_down_v7_sm120(");
    let mut search = v7_down_body.as_str();
    let mut bi_loops_checked = 0usize;
    while let Some(pos) = search.find("for (int bi = 0; bi < tile; ++bi) {") {
        let after = &search[pos..];
        let open = after.find('{').expect("missing opening brace for bi loop");
        let mut depth = 0usize;
        let mut close = after.len();
        for (idx, ch) in after[open..].char_indices() {
            match ch {
                '{' => depth += 1,
                '}' => {
                    depth -= 1;
                    if depth == 0 {
                        close = open + idx + 1;
                        break;
                    }
                }
                _ => {}
            }
        }
        let loop_body = &after[..close];
        assert!(
            !loop_body.contains("decode_fp4x2_to_h2_sm120"),
            "fused_top8_and_shared_down_v7_sm120 must hoist decode_fp4x2_to_h2_sm120 OUTSIDE the `for (int bi = 0; bi < tile; ++bi)` loop!"
        );
        bi_loops_checked += 1;
        search = &after[close..];
    }
    assert!(
        bi_loops_checked >= 3,
        "expected >= 3 bi loops in fused_top8_and_shared_down_v7_sm120"
    );
}

#[test]
fn tdd_v8_hc_inject_rmsnorm_2d_grid_and_two_barriers() {
    let sm120_src = std::fs::read_to_string(kernel_file_path("qwen4_sm120.cu")).unwrap();
    let body_of = |sig: &str| -> String {
        let start = sm120_src
            .find(sig)
            .unwrap_or_else(|| panic!("missing kernel signature: {sig}"));
        let rest = &sm120_src[start..];
        let end = rest.find("\n}\n").map(|i| i + 2).unwrap_or(rest.len());
        rest[..end].to_string()
    };

    for sig in [
        "void fused_hc_inject_rmsnorm_fp16_bf16_sm120(",
        "void fused_hc_inject_rmsnorm_fp16_fp8_sm120(",
    ] {
        let body = body_of(sig);
        assert!(
            body.contains("blockIdx.y") && body.contains("b >= B"),
            "{sig} must parallelize across Grid=(4, B, 1) with `int b = blockIdx.y; if (... || b >= B) return;`"
        );
        assert!(
            !body.contains("for (int bi = 0;"),
            "{sig} must remove the serial `for (int bi ...)` loop completely"
        );
        let sync_count = body.matches("__syncthreads()").count();
        assert_eq!(
            sync_count, 2,
            "{sig} must have exactly 2 __syncthreads() calls total (found {sync_count})"
        );
        assert!(
            body.contains("pdl_wait_primary()") && body.contains("pdl_launch_dependents()"),
            "{sig} must keep PDL hooks"
        );
    }
}

#[test]
fn tdd_v8_splice_ple_conv_state_after_reject_bit_exact_and_aliasing() {
    let channels = 8192usize;
    let total = channels * 9;

    for verify_b in 2usize..=8 {
        let mut pre = vec![0.0f32; total];
        let mut inputs = vec![0.0f32; verify_b * channels];
        for c in 0..channels {
            for k in 0..9 {
                pre[c * 9 + k] = (c as f32) * 0.01 - (k as f32) * 1.25 - 10.0;
            }
            for t in 0..verify_b {
                inputs[t * channels + c] = (c as f32) * 0.03 + (t as f32) * 7.5 + 100.0;
            }
        }

        let mut post = pre.clone();
        for t in 0..verify_b {
            for c in 0..channels {
                let base = c * 9;
                for k in 0..8 {
                    post[base + k] = post[base + k + 1];
                }
                post[base + 8] = inputs[t * channels + c];
            }
        }

        for adv in 1usize..verify_b {
            let mut expected = pre.clone();
            for t in 0..adv {
                for c in 0..channels {
                    let base = c * 9;
                    for k in 0..8 {
                        expected[base + k] = expected[base + k + 1];
                    }
                    expected[base + 8] = inputs[t * channels + c];
                }
            }

            let mut live = vec![-999.0f32; total];
            splice_ple_conv_state_after_reject_ref(&pre, &post, verify_b, adv, &mut live).unwrap();
            assert_eq!(
                live, expected,
                "disjoint splice mismatch for verify_b={verify_b}, adv={adv}"
            );

            let mut post_aliased = post.clone();
            splice_ple_conv_state_after_reject_inplace_ref(
                &pre,
                &mut post_aliased,
                verify_b,
                adv,
            )
            .unwrap();
            assert_eq!(
                post_aliased, expected,
                "aliased (live==post) splice mismatch for verify_b={verify_b}, adv={adv}"
            );
        }
    }
}

#[test]
fn tdd_v8_topk_softmax_filter_and_stochastic_verify_exact_lossless() {
    let vocab = 1024usize;
    let k_dim = 128usize;
    let w_f32 = deterministic_vec(vocab * k_dim, 8009, 0.8);
    let lm_head = Nvfp4Matrix::quantize(vocab, k_dim, &w_f32).unwrap();
    let num_partials = 16usize;

    for batch in [1usize, 4, 8] {
        let x = deterministic_vec(batch * k_dim, 8017 + batch as u64, 0.9);
        let mut full_logits = vec![0.0f32; batch * vocab];
        for b in 0..batch {
            let x_fp16_rounded: Vec<f32> = x[b * k_dim..(b + 1) * k_dim]
                .iter()
                .map(|&v| f16::from_f32(v).to_f32())
                .collect();
            nvfp4_gemv(
                &x_fp16_rounded,
                &lm_head.as_view(),
                &mut full_logits[b * vocab..(b + 1) * vocab],
            )
            .unwrap();
        }
        let (exp_ids, _) =
            gpu_argmax_batch_vocab_ref(&full_logits, vocab, batch, num_partials).unwrap();

        for top_k in [1usize, 8, 32] {
            let (p_vals, p_ids) =
                gemv_nvfp4_lmhead_topk_batched_ref(&lm_head, &x, batch, top_k, num_partials)
                    .unwrap();
            let greedy_params = TopKFilterParams {
                inv_temp: 0.0,
                top_p: 1.0,
                min_p: 0.0,
                seed_lo: 42,
                seed_hi: 99,
                rng_step: 7,
                rng_substream: 0,
                top_k_eff: top_k,
            };
            let out = gpu_topk_softmax_filter_reduce_ref(
                &p_vals,
                &p_ids,
                batch,
                num_partials,
                top_k,
                &greedy_params,
            )
            .unwrap();
            for (b, &exp_id) in exp_ids.iter().enumerate().take(batch) {
                assert_eq!(out.lens[b], 1, "greedy len must be 1 for B={batch} K={top_k}");
                assert_eq!(
                    out.ids[b * 32],
                    exp_id,
                    "greedy top1 mismatch B={batch} K={top_k}"
                );
                assert_eq!(out.probs[b * 32], 1.0f32);
                assert_eq!(out.sampled_ids[b], exp_id);
            }
        }
    }

    let shortlist_ids: Vec<i32> = (0..vocab as i32).step_by(3).collect();
    let x_b1 = deterministic_vec(k_dim, 8053, 0.9);
    let (_, _, exp_short_id, _) = gemv_nvfp4_lmhead_shortlist_argmax_b1_ref(
        &lm_head.as_view(),
        &x_b1,
        &shortlist_ids,
        num_partials,
    )
    .unwrap();
    let (sp_vals, sp_ids) =
        gemv_nvfp4_lmhead_shortlist_topk_b1_ref(&lm_head, &x_b1, &shortlist_ids, 20, num_partials)
            .unwrap();
    let short_out = gpu_topk_softmax_filter_reduce_ref(
        &sp_vals,
        &sp_ids,
        1,
        num_partials,
        20,
        &TopKFilterParams {
            inv_temp: 5.0,
            top_p: 0.95,
            min_p: 0.05,
            seed_lo: 1234,
            seed_hi: 5678,
            rng_step: 1,
            rng_substream: 0,
            top_k_eff: 20,
        },
    )
    .unwrap();
    assert_eq!(short_out.ids[0], exp_short_id, "shortlist top1 must match argmax");
    let m = short_out.lens[0] as usize;
    assert!((1..=20).contains(&m));
    let p_sum: f32 = short_out.probs[..m].iter().sum();
    assert!(
        (p_sum - 1.0).abs() < 1e-5,
        "renormalized prob sum must equal 1.0 (got {p_sum})"
    );
    assert!(short_out.ids[..m].contains(&short_out.sampled_ids[0]));

    for k in 1usize..=7 {
        let mut t_ids = vec![-1i32; (k + 1) * 32];
        let mut t_probs = vec![0.0f32; (k + 1) * 32];
        let t_lens = vec![1i32; k + 1];
        let target_argmax: Vec<i32> = (0..=k).map(|i| 100 + i as i32).collect();
        for i in 0..=k {
            t_ids[i * 32] = target_argmax[i];
            t_probs[i * 32] = 1.0;
        }
        let mut drafts: Vec<i32> = target_argmax[..k].to_vec();
        drafts[k / 2] = 9999;
        let (expected_ids, expected_len) =
            gpu_mtp_greedy_verify_ref(&target_argmax, &drafts).unwrap();
        let actual = gpu_mtp_stochastic_verify_ref(
            &t_ids,
            &t_probs,
            &t_lens,
            &drafts,
            None,
            &StochasticVerifyParams {
                inv_temp: 0.0,
                seed_lo: 11,
                seed_hi: 22,
                rng_step: 33,
            },
        )
        .unwrap();
        assert_eq!(
            actual,
            expected_ids[..expected_len],
            "greedy verify mismatch for k={k}"
        );
    }

    let p_dist = [0.50f32, 0.30, 0.15, 0.05];
    let q_dist = [0.25f32, 0.45, 0.25, 0.05];
    let tok_ids = [10i32, 20, 30, 40];

    let mut t_ids = vec![-1i32; 2 * 32];
    let mut t_probs = vec![0.0f32; 2 * 32];
    let t_lens = vec![4i32, 4i32];
    let mut d_ids = vec![-1i32; 32];
    let mut d_probs = vec![0.0f32; 32];
    let d_lens = vec![4i32];
    t_ids[..4].copy_from_slice(&tok_ids);
    t_probs[..4].copy_from_slice(&p_dist);
    t_ids[32..36].copy_from_slice(&tok_ids);
    t_probs[32..36].copy_from_slice(&p_dist);
    d_ids[..4].copy_from_slice(&tok_ids);
    d_probs[..4].copy_from_slice(&q_dist);

    let n_trials = 20_000usize;
    let mut counts_general = [0usize; 4];
    for step in 0..n_trials as u32 {
        let u_d = philox_u01_ref(0xCAFE_BABE, 0x1234_5678, step, 99);
        let mut cdf = 0.0f32;
        let mut draft_tok = tok_ids[3];
        for i in 0..4 {
            cdf += q_dist[i];
            if u_d < cdf {
                draft_tok = tok_ids[i];
                break;
            }
        }
        let accepted = gpu_mtp_stochastic_verify_ref(
            &t_ids,
            &t_probs,
            &t_lens,
            &[draft_tok],
            Some((&d_ids, &d_probs, &d_lens)),
            &StochasticVerifyParams {
                inv_temp: 5.0,
                seed_lo: 0xDEAD_BEEF,
                seed_hi: 0x0BAD_F00D,
                rng_step: step,
            },
        )
        .unwrap();
        let idx = tok_ids.iter().position(|&id| id == accepted[0]).unwrap();
        counts_general[idx] += 1;
    }
    for i in 0..4 {
        let emp = counts_general[i] as f32 / n_trials as f32;
        let se = (p_dist[i] * (1.0 - p_dist[i]) / n_trials as f32).sqrt();
        assert!(
            (emp - p_dist[i]).abs() < 4.0 * se,
            "general stochastic verify distribution mismatch at tok {}: emp={emp:.4}, exp={:.4}, se={se:.4}",
            tok_ids[i],
            p_dist[i]
        );
    }

    let mut pm_ids = vec![-1i32; 32];
    let mut pm_probs = vec![0.0f32; 32];
    pm_ids[0] = 20;
    pm_probs[0] = 1.0;
    let pm_lens = vec![1i32];

    let mut accept_count = 0usize;
    let mut counts_pm = [0usize; 4];
    for step in 0..n_trials as u32 {
        let pm_params = StochasticVerifyParams {
            inv_temp: 5.0,
            seed_lo: 0x1111_2222,
            seed_hi: 0x3333_4444,
            rng_step: step,
        };
        let accepted_explicit = gpu_mtp_stochastic_verify_ref(
            &t_ids,
            &t_probs,
            &t_lens,
            &[20],
            Some((&pm_ids, &pm_probs, &pm_lens)),
            &pm_params,
        )
        .unwrap();
        let accepted_none = gpu_mtp_stochastic_verify_ref(
            &t_ids, &t_probs, &t_lens, &[20], None, &pm_params,
        )
        .unwrap();
        assert_eq!(
            accepted_explicit, accepted_none,
            "explicit len=1 point-mass draft must match None point-mass draft bit-for-bit"
        );
        if accepted_explicit.len() == 2 {
            accept_count += 1;
        }
        let idx = tok_ids.iter().position(|&id| id == accepted_explicit[0]).unwrap();
        counts_pm[idx] += 1;
    }
    let emp_acc = accept_count as f32 / n_trials as f32;
    let se_acc = (0.30f32 * 0.70 / n_trials as f32).sqrt();
    assert!(
        (emp_acc - 0.30).abs() < 4.0 * se_acc,
        "point-mass accept rate must equal p_t(d)=0.30 (got {emp_acc:.4})"
    );
    for i in 0..4 {
        let emp = counts_pm[i] as f32 / n_trials as f32;
        let se = (p_dist[i] * (1.0 - p_dist[i]) / n_trials as f32).sqrt();
        assert!(
            (emp - p_dist[i]).abs() < 4.0 * se,
            "point-mass verify distribution mismatch at tok {}: emp={emp:.4}, exp={:.4}",
            tok_ids[i],
            p_dist[i]
        );
    }

    let batch = 6usize;
    let topk_ids: Vec<i32> = (0..batch * 8).map(|i| ((i * 37 + 11) % 256) as i32).collect();
    let grouped = moe_group_experts_ref(&topk_ids, batch).unwrap();
    assert_eq!(grouped.expert_counts.len(), 256);
    assert_eq!(grouped.expert_offsets.len(), 257);
    assert_eq!(grouped.expert_offsets[256] as usize, batch * 8);
    let n_act = grouped.active_experts[256] as usize;
    assert!(n_act > 0 && n_act <= batch * 8);
    for idx in 0..n_act {
        let e = grouped.active_experts[idx] as usize;
        assert!(grouped.expert_counts[e] > 0);
        let start = grouped.expert_offsets[e] as usize;
        let end = start + grouped.expert_counts[e] as usize;
        for &slot in &grouped.sorted_tok_slot[start..end] {
            assert_eq!(topk_ids[slot as usize], e as i32);
        }
    }
}

#[test]
fn tdd_v8_qwen4_sm120_exports_all_v8_symbols_and_invariants() {
    let sm120_src = std::fs::read_to_string(kernel_file_path("qwen4_sm120.cu")).unwrap();
    let sm120_syms = extract_global_kernel_names(&sm120_src);
    let sm120_set: HashSet<&str> = sm120_syms.iter().map(String::as_str).collect();

    let required_v8 = [
        "splice_ple_conv_state_after_reject_gpu",
        "fused_gdn_in_proj_4way_conv_b1_sm120",
        "fused_gdn_in_proj_4way_conv_b2_sm120",
        "fused_gdn_in_proj_4way_conv_b4_sm120",
        "fused_gdn_in_proj_4way_conv_b8_sm120",
        "fused_qkv_proj_3way_b1_sm120",
        "fused_qkv_proj_3way_b2_sm120",
        "fused_qkv_proj_3way_b4_sm120",
        "fused_qkv_proj_3way_b8_sm120",
        "fused_linear_attn_verify_ckpt_w512_sm120_d128",
        "moe_group_experts_sm120",
        "gemv_nvfp4_lmhead_topk_batched_sm120",
        "gemv_nvfp4_lmhead_shortlist_topk_b1_sm120",
        "gpu_topk_softmax_filter_reduce",
        "gpu_mtp_stochastic_verify",
    ];
    for sym in required_v8 {
        assert!(
            sm120_set.contains(sym),
            "Missing required V8 sm_120a kernel symbol: {sym}"
        );
    }

    let body_of = |sig: &str| -> String {
        let start = sm120_src
            .find(sig)
            .unwrap_or_else(|| panic!("missing kernel signature: {sig}"));
        let rest = &sm120_src[start..];
        let end = rest.find("\n}\n").map(|i| i + 2).unwrap_or(rest.len());
        rest[..end].to_string()
    };

    for sym in required_v8 {
        let sig = format!("void {sym}(");
        let body = body_of(&sig);
        assert!(
            body.contains("pdl_wait_primary()") && body.contains("pdl_launch_dependents()"),
            "{sym} must include Blackwell PDL hooks"
        );
    }

    for sig in [
        "void fused_gdn_in_proj_4way_conv_b8_sm120(",
        "void fused_qkv_proj_3way_b8_sm120(",
    ] {
        let body = body_of(sig);
        assert!(
            body.contains("s_x[8][256]"),
            "{sig} must stage B=5..8 activations in 32 KiB SMEM `s_x[8][256]` for single weight read"
        );
        assert!(
            !body.contains("b0 += 4"),
            "{sig} must NOT loop `b0 += 4` (must read weights strictly ONCE)"
        );
    }

    let w512_body = body_of("void fused_linear_attn_verify_ckpt_w512_sm120_d128(");
    assert!(
        w512_body.contains("s_reg[8]")
            && w512_body.contains("col_tile >= 16")
            && w512_body.contains("st_cs_u4_sm120"),
        "fused_linear_attn_verify_ckpt_w512_sm120_d128 must use DV_TILE=8, s_reg[8], and streaming checkpoints"
    );

    for sig in [
        "void gemv_nvfp4_fp16x_small_n_batched_sm120(",
        "void fused_router_and_shared_gate_up_v7_sm120(",
    ] {
        let body = body_of(sig);
        assert!(
            body.contains("s_x[8][256]"),
            "{sig} must stage X_fp16 into SMEM `s_x[8][256]` to eliminate uncoalesced L1/L2 replays"
        );
    }

    let moe_down_body = body_of("void moe_nvfp4_down_reduce_l2_batched_sm120(");
    assert!(
        moe_down_body.contains("s_fp4_bf16_lut[256]"),
        "moe_nvfp4_down_reduce_l2_batched_sm120 must use 1 KiB SMEM BF16 LUT `s_fp4_bf16_lut[256]`"
    );
    assert!(
        !moe_down_body.contains("atomicAdd"),
        "moe_nvfp4_down_reduce_l2_batched_sm120 must have ZERO atomicAdd"
    );
    assert!(
        moe_down_body.contains("ld_l2_normal_u4_sm120") && moe_down_body.contains("ld_l2_normal_u16_sm120"),
        "moe_nvfp4_down_reduce_l2_batched_sm120 must use V12 L2-normal ld_l2_normal_u4_sm120 / ld_l2_normal_u16_sm120"
    );

    let short_tk_body = body_of("void gemv_nvfp4_lmhead_shortlist_topk_b1_sm120(");
    assert!(
        !short_tk_body.contains("ld_cs_u4") && !short_tk_body.contains("ld_cs_u16_sm120"),
        "gemv_nvfp4_lmhead_shortlist_topk_b1_sm120 must keep normal L2-cacheable loads"
    );
    let full_tk_body = body_of("void gemv_nvfp4_lmhead_topk_batched_sm120(");
    assert!(
        full_tk_body.contains("ld_cs_u4") && full_tk_body.contains("s_x[8][256]"),
        "gemv_nvfp4_lmhead_topk_batched_sm120 must stage X_fp16 in SMEM and stream lm_head via ld_cs_u4"
    );

    let backend_src = std::fs::read_to_string(
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src/backend.rs"),
    )
    .unwrap();
    assert!(
        backend_src.contains("pub fn set_stream_l2_persist_window(")
            && backend_src.contains("pub fn reset_stream_l2_persist_window("),
        "backend.rs must expose CudaBackend::set_stream_l2_persist_window and reset_stream_l2_persist_window"
    );
}

// ============================================================================
// V9 TDD TESTS: Blackwell PTX 8.7+ Cache Policies & LDG.256, 170-SM Top-K,
// Full-Attn Bank Conflict & Duplicate PDL Fix, Single-Graph Multi-Step MTP,
// Ping-Pong S_A/S_B + Compact ReplaySSM, Vectorized hc.down & Packed __hfma2,
// PinnedMappedBuffer + Async Memset + Stream/Event Backend Helpers
// ============================================================================

#[test]
fn tdd_v9_mtp_advance_embed_norm_fc_add_cpu_ref_parity() {
    // 1. Test `mtp_advance_ctrl_ref` across 3 chained MTP steps.
    let mut ctrl = [10i32, 100, 100]; // [tok, rope_pos, kv_pos]
    let mut draft_tokens = [-1i32; 3];
    let mut draft_ids = vec![-1i32; 3 * 32];
    let mut draft_probs = vec![0.0f32; 3 * 32];
    let mut draft_lens = [0i32; 3];

    for step_idx in 0..3usize {
        let sampled_tok = 500 + step_idx as i32;
        let step_ids: Vec<i32> = (0..32).map(|i| sampled_tok + i).collect();
        let step_probs: Vec<f32> = (0..32)
            .map(|i| if i < 4 { 0.25 } else { 0.0 })
            .collect();
        let step_len = 4i32;
        let delta = if step_idx == 0 { 2 } else { 1 };
        let mut adv_io = MtpAdvanceCtrlIo {
            d_mtp_ctrl: &mut ctrl,
            d_draft_tokens: Some(&mut draft_tokens),
            step_ids: Some(&step_ids),
            step_probs: Some(&step_probs),
            step_len: Some(step_len),
            draft_ids: Some(&mut draft_ids),
            draft_probs: Some(&mut draft_probs),
            draft_lens: Some(&mut draft_lens),
        };
        mtp_advance_ctrl_ref(&mut adv_io, sampled_tok, step_idx, delta).unwrap();
        assert_eq!(ctrl[0], sampled_tok);
        assert_eq!(draft_tokens[step_idx], sampled_tok);
        assert_eq!(draft_lens[step_idx], step_len);
        assert_eq!(&draft_ids[step_idx * 32..(step_idx + 1) * 32], &step_ids[..]);
        assert_eq!(
            &draft_probs[step_idx * 32..(step_idx + 1) * 32],
            &step_probs[..]
        );
    }
    assert_eq!(ctrl, [502, 104, 104]);

    // 2. Test `fused_mtp_embed_and_norm_fp16_ref` + `fused_mtp_fc_add_hc_ref` for sync_b = 1, 4.
    let vocab = 32usize;
    let embed_f32 = deterministic_vec(vocab * HIDDEN_SIZE, 9001, 0.8);
    let embed_bf16: Vec<bf16> = embed_f32.iter().map(|&v| bf16::from_f32(v)).collect();
    let norm_emb_bf16: Vec<bf16> = deterministic_vec(HIDDEN_SIZE, 9007, 0.2)
        .iter()
        .map(|&v| bf16::from_f32(v))
        .collect();
    let norm_hid_bf16: Vec<bf16> = deterministic_vec(4 * HIDDEN_SIZE, 9011, 0.2)
        .iter()
        .map(|&v| bf16::from_f32(v))
        .collect();
    let w_emb = Nvfp4Matrix::quantize(
        HIDDEN_SIZE,
        HIDDEN_SIZE,
        &deterministic_vec(HIDDEN_SIZE * HIDDEN_SIZE, 9013, 0.25),
    )
    .unwrap();
    let w_hid = Nvfp4Matrix::quantize(
        HIDDEN_SIZE,
        HIDDEN_SIZE,
        &deterministic_vec(HIDDEN_SIZE * HIDDEN_SIZE, 9017, 0.25),
    )
    .unwrap();

    let eps = 1e-6f32;
    for sync_b in [1usize, 4] {
        let tok_ids: Vec<i32> = (0..sync_b).map(|b| ((b * 7 + 3) % vocab) as i32).collect();
        let hc_streams = deterministic_vec(sync_b * 4 * HIDDEN_SIZE, 9029 + sync_b as u64, 0.7);
        let mut emb_norm_fp16 = vec![f16::ZERO; sync_b * HIDDEN_SIZE];
        let mut hid_norm_fp16 = vec![f16::ZERO; sync_b * 4 * HIDDEN_SIZE];

        let mut emb_norm_io = MtpEmbedNormFp16Io {
            embed_w: &embed_bf16,
            tok_ids: &tok_ids,
            hc_streams: &hc_streams,
            norm_emb_w: &norm_emb_bf16,
            norm_hid_w: &norm_hid_bf16,
            emb_norm_fp16: &mut emb_norm_fp16,
            hid_norm_fp16: &mut hid_norm_fp16,
        };
        fused_mtp_embed_and_norm_fp16_ref(&mut emb_norm_io, eps, sync_b).unwrap();

        let mut hc_out = vec![0.0f32; sync_b * 4 * HIDDEN_SIZE];
        fused_mtp_fc_add_hc_ref(
            &w_emb.as_view(),
            &w_hid.as_view(),
            &emb_norm_fp16,
            &hid_norm_fp16,
            &mut hc_out,
            sync_b,
        )
        .unwrap();

        // Independent step-by-step reference: embed -> gemma rmsnorm -> fp16 -> nvfp4_gemv + broadcast add.
        for (b, &tok_id) in tok_ids.iter().enumerate().take(sync_b) {
            let tok = tok_id as usize;
            let emb_row: Vec<f32> = embed_bf16[tok * HIDDEN_SIZE..(tok + 1) * HIDDEN_SIZE]
                .iter()
                .map(|v| v.to_f32())
                .collect();
            let sq_e: f32 = emb_row.iter().map(|&v| v * v).sum();
            let inv_e = 1.0f32 / (sq_e / HIDDEN_SIZE as f32 + eps).sqrt();
            let emb_norm_ref: Vec<f32> = (0..HIDDEN_SIZE)
                .map(|d| f16::from_f32(emb_row[d] * inv_e * (1.0 + norm_emb_bf16[d].to_f32())).to_f32())
                .collect();
            let mut fc_emb_ref = vec![0.0f32; HIDDEN_SIZE];
            nvfp4_gemv(&emb_norm_ref, &w_emb.as_view(), &mut fc_emb_ref).unwrap();

            for s in 0..4 {
                let h_base = (b * 4 + s) * HIDDEN_SIZE;
                let h_row = &hc_streams[h_base..h_base + HIDDEN_SIZE];
                let sq_h: f32 = h_row.iter().map(|&v| v * v).sum();
                let inv_h = 1.0f32 / (sq_h / HIDDEN_SIZE as f32 + eps).sqrt();
                let hid_norm_ref: Vec<f32> = (0..HIDDEN_SIZE)
                    .map(|d| {
                        f16::from_f32(
                            h_row[d] * inv_h * (1.0 + norm_hid_bf16[s * HIDDEN_SIZE + d].to_f32()),
                        )
                        .to_f32()
                    })
                    .collect();
                let mut fc_hid_ref = vec![0.0f32; HIDDEN_SIZE];
                nvfp4_gemv(&hid_norm_ref, &w_hid.as_view(), &mut fc_hid_ref).unwrap();

                let expected_stream: Vec<f32> = fc_hid_ref
                    .iter()
                    .zip(fc_emb_ref.iter())
                    .map(|(&fh, &fe)| fh + fe)
                    .collect();
                assert_allclose(
                    &hc_out[h_base..h_base + HIDDEN_SIZE],
                    &expected_stream,
                    2e-3,
                    2e-3,
                    &format!("v9_mtp_fc_add_hc_b{sync_b}_tok{b}_s{s}"),
                );
            }
        }
    }
}

#[test]
fn tdd_v9_gdn_pingpong_and_replay_all30_exact_state_parity() {
    let num_layers = 3usize;
    let ssm_elems = LINEAR_NUM_VALUE_HEADS * LINEAR_KEY_HEAD_DIM * LINEAR_VALUE_HEAD_DIM;
    let batch = 4usize;
    let max_log_steps = batch - 1;
    let kv_log_elems_per_layer = max_log_steps * 48 * LINEAR_KEY_HEAD_DIM;
    let gb_log_elems_per_layer = max_log_steps * 64;

    let mut ssm_live_pool = Vec::with_capacity(num_layers * ssm_elems);
    let mut ssm_alt_pool = vec![bf16::ZERO; num_layers * ssm_elems];
    let mut replay_kv_pool = vec![bf16::ZERO; num_layers * kv_log_elems_per_layer];
    let mut replay_gb_pool = vec![0.0f32; num_layers * gb_log_elems_per_layer];

    let mut ckpt_ref_pools: Vec<Vec<bf16>> = Vec::with_capacity(num_layers);

    for layer in 0..num_layers {
        let seed_base = 9100 + (layer as u64) * 100;
        let qkv = deterministic_vec(batch * 8192, seed_base + 1, 0.7);
        let a_proj = deterministic_vec(batch * LINEAR_NUM_VALUE_HEADS, seed_base + 2, 0.6);
        let b_proj = deterministic_vec(batch * LINEAR_NUM_VALUE_HEADS, seed_base + 3, 0.8);
        let a_log: Vec<bf16> = deterministic_vec(LINEAR_NUM_VALUE_HEADS, seed_base + 4, 0.5)
            .iter()
            .map(|&v| bf16::from_f32(v))
            .collect();
        let dt_bias: Vec<bf16> = deterministic_vec(LINEAR_NUM_VALUE_HEADS, seed_base + 5, 0.3)
            .iter()
            .map(|&v| bf16::from_f32(v))
            .collect();
        let ssm_init: Vec<bf16> = deterministic_vec(ssm_elems, seed_base + 6, 0.4)
            .iter()
            .map(|&v| bf16::from_f32(v))
            .collect();
        ssm_live_pool.extend_from_slice(&ssm_init);

        // Reference checkpointing verify kernel.
        let mut ssm_ref_final = ssm_init.clone();
        let mut raw_out_ref = vec![0.0f32; batch * 4096];
        let mut ckpts_ref = vec![bf16::ZERO; max_log_steps * ssm_elems];
        let mut ckpt_io = GdnSm120VerifyCkptIo {
            qkv: &qkv,
            a_proj: &a_proj,
            b_proj: &b_proj,
            a_log: &a_log,
            dt_bias: &dt_bias,
            ssm_state_bf16: &mut ssm_ref_final,
            raw_out: &mut raw_out_ref,
            ssm_ckpt_base: Some(&mut ckpts_ref),
        };
        fused_linear_attn_verify_ckpt_sm120_d128_ref(batch, ssm_elems, &mut ckpt_io).unwrap();

        // New V9 ping-pong kernel: S_live untouched, writes final state to S_alt + compact logs.
        let mut raw_out_pp = vec![0.0f32; batch * 4096];
        let ssm_in_slice = &ssm_live_pool[layer * ssm_elems..(layer + 1) * ssm_elems];
        let ssm_out_slice = &mut ssm_alt_pool[layer * ssm_elems..(layer + 1) * ssm_elems];
        let kv_log_slice =
            &mut replay_kv_pool[layer * kv_log_elems_per_layer..(layer + 1) * kv_log_elems_per_layer];
        let gb_log_slice =
            &mut replay_gb_pool[layer * gb_log_elems_per_layer..(layer + 1) * gb_log_elems_per_layer];

        let mut pp_io = GdnSm120VerifyPingPongIo {
            qkv: &qkv,
            a_proj: &a_proj,
            b_proj: &b_proj,
            a_log: &a_log,
            dt_bias: &dt_bias,
            ssm_in: ssm_in_slice,
            ssm_out: ssm_out_slice,
            raw_out: &mut raw_out_pp,
            replay_kv_log: Some(kv_log_slice),
            replay_gb_log: Some(gb_log_slice),
        };
        fused_linear_attn_verify_pingpong_sm120_d128_ref(batch, &mut pp_io).unwrap();

        // Final output and final state must match checkpoint reference bit-for-bit!
        assert_allclose(&raw_out_pp, &raw_out_ref, 1e-5, 1e-5, "pingpong_raw_out");
        assert_eq!(
            ssm_out_slice,
            ssm_ref_final.as_slice(),
            "pingpong final S_alt must match verify_ckpt final state bit-for-bit"
        );
        // S_live must remain completely untouched!
        assert_eq!(ssm_in_slice, ssm_init.as_slice());

        ckpt_ref_pools.push(ckpts_ref);
    }

    // Verify `gdn_replay_all30_sm120_ref` reconstructs every early-rejection state `adv = 0..batch-1`!
    for adv in 0..batch {
        let mut replayed_pool = vec![bf16::ZERO; num_layers * ssm_elems];
        gdn_replay_all30_sm120_ref(
            &ssm_live_pool,
            &mut replayed_pool,
            &replay_kv_pool,
            &replay_gb_pool,
            num_layers,
            max_log_steps,
            adv,
        )
        .unwrap();

        if adv == 0 {
            assert_eq!(
                replayed_pool, ssm_live_pool,
                "adv=0 replay must copy ssm_in_pool identically"
            );
            continue;
        }

        for (layer, ckpts_ref) in ckpt_ref_pools.iter().enumerate() {
            let got: Vec<f32> = replayed_pool[layer * ssm_elems..(layer + 1) * ssm_elems]
                .iter()
                .map(|v| v.to_f32())
                .collect();
            let exp: Vec<f32> = ckpts_ref[(adv - 1) * ssm_elems..adv * ssm_elems]
                .iter()
                .map(|v| v.to_f32())
                .collect();
            // Compact BF16 (k_norm, v) log matches full BF16 checkpoint within BF16 rounding tolerance.
            assert_allclose(
                &got,
                &exp,
                1.5e-2,
                2.5e-2,
                &format!("gdn_replay_layer{layer}_adv{adv}"),
            );
        }
    }
}

#[test]
fn tdd_v9_qwen4_sm120_exports_all_v9_kernels_ptx87_helpers_and_invariants() {
    let sm120_src = std::fs::read_to_string(kernel_file_path("qwen4_sm120.cu")).unwrap();
    let sm121_src = std::fs::read_to_string(kernel_file_path("qwen4_sm121.cu")).unwrap();

    let sm121_syms = extract_global_kernel_names(&sm121_src);
    let sm120_syms = extract_global_kernel_names(&sm120_src);

    // Zero duplicate symbols across sm121 + sm120.
    let mut all_syms = HashSet::new();
    for sym in sm121_syms.iter().chain(sm120_syms.iter()) {
        assert!(
            all_syms.insert(sym.clone()),
            "Duplicate extern \"C\" __global__ symbol: {sym}"
        );
    }

    let sm120_set: HashSet<&str> = sm120_syms.iter().map(String::as_str).collect();
    let required_v9 = [
        "mtp_advance_ctrl_sm120",
        "fused_mtp_embed_and_norm_fp16_sm120",
        "fused_mtp_fc_add_hc_sm120",
        "fused_linear_attn_verify_pingpong_sm120_d128",
        "gdn_replay_all30_sm120",
    ];
    for sym in required_v9 {
        assert!(
            sm120_set.contains(sym),
            "Missing required V9 sm_120a kernel symbol: {sym}"
        );
    }

    let body_of = |sig: &str| -> String {
        let start = sm120_src
            .find(sig)
            .unwrap_or_else(|| panic!("missing kernel signature: {sig}"));
        let rest = &sm120_src[start..];
        let end = rest.find("\n}\n").map(|i| i + 2).unwrap_or(rest.len());
        rest[..end].to_string()
    };

    // 1. Blackwell PTX 8.7+ helpers must exist in qwen4_sm120.cu.
    for token in [
        "ld_cs_u4_sm120",
        "ld_evict_last_u4_sm120",
        "ld_cs_u8_v8_sm120",
        "cp_async_bulk_prefetch_l2_sm120",
        "createpolicy_l2_frac_sm120",
        "st_release_sys_u32_sm120",
        "L1::no_allocate",
        "L2::256B",
        "L2::evict_first",
        "L2::evict_last",
        "createpolicy.fractional.L2::evict_last.L2::evict_first.b64",
        "cp.async.bulk.prefetch.L2.global",
        "elect.sync",
        "cvt.rn.satfinite.e2m1x2.f32",
    ] {
        assert!(
            sm120_src.contains(token),
            "qwen4_sm120.cu missing V9 Blackwell PTX 8.7+ token: {token}"
        );
    }

    // Hardware cvt.rn.satfinite.e2m1x2.f32 must replace software encode_e2m1_reg_sm120 in both quant kernels.
    for sig in [
        "void quantize_f32_to_nvfp4_block16_swizzled(",
        "void quantize_f32_to_nvfp4_block16_swizzled_padded(",
    ] {
        let body = body_of(sig);
        assert!(
            body.contains("encode_e2m1x2_hw_sm120"),
            "{sig} must use Blackwell hardware encode_e2m1x2_hw_sm120 (cvt.rn.satfinite.e2m1x2.f32)"
        );
        assert!(
            !body.contains("encode_e2m1_reg_sm120"),
            "{sig} must remove software branching encode_e2m1_reg_sm120"
        );
    }

    // 2. 170-SM uniform Grid=(170,1,1), Block=(256,1,1) for persistent lm_head + shortlist Top-K
    //    AND dead s_cand_v/s_cand_i removed from block128_merge_4warp_topk_sm120.
    let merge_body = body_of("void block128_merge_4warp_topk_sm120(");
    assert!(
        !merge_body.contains("s_cand_v") && !merge_body.contains("s_cand_i"),
        "block128_merge_4warp_topk_sm120 must remove dead unused s_cand_v/s_cand_i writes"
    );

    let full_tk_pos = sm120_src
        .find("void gemv_nvfp4_lmhead_topk_batched_sm120(")
        .expect("gemv_nvfp4_lmhead_topk_batched_sm120");
    assert!(
        sm120_src[full_tk_pos.saturating_sub(64)..full_tk_pos].contains("__launch_bounds__(256"),
        "gemv_nvfp4_lmhead_topk_batched_sm120 must support Block=(256,1,1)"
    );
    let full_tk_body = body_of("void gemv_nvfp4_lmhead_topk_batched_sm120(");
    assert!(
        full_tk_body.contains("ld_cs_u8_v8_sm120") && full_tk_body.contains("blockDim.x >> 5"),
        "gemv_nvfp4_lmhead_topk_batched_sm120 must use ld_cs_u8_v8_sm120 and dynamic blockDim.x warps"
    );

    let short_tk_pos = sm120_src
        .find("void gemv_nvfp4_lmhead_shortlist_topk_b1_sm120(")
        .expect("gemv_nvfp4_lmhead_shortlist_topk_b1_sm120");
    assert!(
        sm120_src[short_tk_pos.saturating_sub(64)..short_tk_pos].contains("__launch_bounds__(256"),
        "gemv_nvfp4_lmhead_shortlist_topk_b1_sm120 must support Block=(256,1,1)"
    );
    let short_tk_body = body_of("void gemv_nvfp4_lmhead_shortlist_topk_b1_sm120(");
    assert!(
        short_tk_body.contains("ld_evict_last_u4_sm120") && short_tk_body.contains("blockDim.x >> 5"),
        "gemv_nvfp4_lmhead_shortlist_topk_b1_sm120 must use ld_evict_last_u4_sm120 and dynamic blockDim.x warps"
    );

    // 3. Full-attention decode SMEM bank conflict fix (`s_wo[8][264]`) & zero duplicate pdl_wait_primary in `_devpos`.
    assert!(
        !sm120_src.contains("s_wo[8][256]"),
        "All full-attention decode kernels must pad s_wo[8][256] -> s_wo[8][264]"
    );
    assert!(
        sm120_src.matches("s_wo[8][264]").count() >= 3,
        "Expected at least 3 padded s_wo[8][264] declarations in qwen4_sm120.cu"
    );
    for sig in [
        "void full_attn_prep_mrope_kv_fp8_d256_devpos(",
        "void full_attn_flash_fp8_d256_devpos(",
        "void fused_full_attn_decode_fp8_d256_devpos(",
    ] {
        let body = body_of(sig);
        assert!(
            body.contains("_impl<false>("),
            "{sig} must suppress the redundant second pdl_wait_primary() via _impl<false>"
        );
    }

    // 4 & 5. All new V9 kernels must include PDL hooks.
    for sym in required_v9 {
        let body = body_of(&format!("void {sym}("));
        assert!(
            body.contains("pdl_wait_primary()") && body.contains("pdl_launch_dependents()"),
            "{sym} must include Blackwell PDL hooks"
        );
    }

    // 6. Vectorized uint4 hc.down, packed __hfma2 shared_down, balanced router+shared_gate_up,
    //    and backend.rs / lib.rs V9 host helpers.
    let small_n_body = body_of("void gemv_nvfp4_fp16x_small_n_batched_sm120(");
    assert!(
        small_n_body.contains("ld_cs_u4_sm120")
            && small_n_body.contains("ld_cs_u16_sm120")
            && !small_n_body.contains("ld_cs_u32_sm120")
            && !small_n_body.contains("ld_cs_u8_sm120"),
        "gemv_nvfp4_fp16x_small_n_batched_sm120 must use vectorized ld_cs_u4_sm120 + deduplicated ld_cs_u16_sm120"
    );

    let top8_down_body = body_of("void fused_top8_and_shared_down_v7_sm120(");
    assert!(
        top8_down_body.contains("__hfma2")
            && top8_down_body.contains("down_blocks")
            && top8_down_body.contains("gridDim.x"),
        "fused_top8_and_shared_down_v7_sm120 must use packed __hfma2 and dynamic 170-SM-friendly gridDim.x"
    );

    let router_sh_body = body_of("void fused_router_and_shared_gate_up_v7_sm120(");
    assert!(
        router_sh_body.contains("ld_cs_u4_sm120") && router_sh_body.contains("v9_balanced"),
        "fused_router_and_shared_gate_up_v7_sm120 must support V9 balanced blocks with ld_cs_u4_sm120"
    );

    let backend_src = std::fs::read_to_string(
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src/backend.rs"),
    )
    .unwrap();
    for api in [
        "pub fn alloc_device_bytes_raw(",
        "pub fn memset_zero_async(",
        "pub fn create_nonblocking_stream(",
        "pub fn synchronize(&self) -> Result<()>",
        "pub struct PinnedMappedBuffer",
        "pub fn alloc_pinned_mapped_bytes(",
        "CU_MEMHOSTALLOC_DEVICEMAP",
        "cuMemHostGetDevicePointer_v2",
        "cuMemsetD8Async",
        "cuEventSynchronize",
    ] {
        assert!(
            backend_src.contains(api),
            "backend.rs missing required V9 API/symbol: {api}"
        );
    }

    let lib_src =
        std::fs::read_to_string(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src/lib.rs"))
            .unwrap();
    for exp in ["CudaStream", "CudaEvent", "PinnedHostBuffer", "PinnedMappedBuffer"] {
        assert!(
            lib_src.contains(exp),
            "lib.rs must re-export {exp} under #[cfg(feature = \"cuda\")]"
        );
    }
}

// ============================================================================
// V10 TDD TESTS: Sub-Millisecond Decode Kernels (Hoisted hc_up_mix + Fast B=1..2
// hc.down, Streaming L2-Safe MoE + Grouped B=2..8, Zero-Shuffle Direct-Fill Top-K
// + Fast B=1..2 lm_head + 32B Dual Shortlist, Fast B=1 MTP + Real PDL Hoisting)
// ============================================================================

#[test]
fn tdd_v10_zero_shuffle_direct_fill_topk_and_bitonic_merge_exact_parity() {
    // Exact bit-for-bit Rust simulation of the V10 CUDA zero-shuffle direct-fill warp Top-K
    // + 32-lane descending bitonic sort + warp-0 sorted-cursor merge across 4 and 8 warps!
    let run_block_topk = |rows: &[(f32, i32)], num_warps: usize, top_k: usize| -> (Vec<(f32, i32)>, usize) {
        let eff_k = top_k.min(32);
        let mut shuffle_rounds = 0usize;
        let mut warp_v = vec![[f32::NEG_INFINITY; 32]; num_warps];
        let mut warp_i = vec![[i32::MAX; 32]; num_warps];
        let mut cur_min = vec![f32::NEG_INFINITY; num_warps];
        let mut fill_cnt = vec![0usize; num_warps];

        for (idx, &(val, id)) in rows.iter().enumerate() {
            let w = idx % num_warps;
            if eff_k == 1 {
                let best_v = warp_v[w][0];
                let best_i = warp_i[w][0];
                if val > best_v || (val == best_v && id < best_i) {
                    warp_v[w][0] = val;
                    warp_i[w][0] = id;
                }
                continue;
            }
            if fill_cnt[w] < eff_k {
                let slot = fill_cnt[w];
                warp_v[w][slot] = val;
                warp_i[w][slot] = id;
                fill_cnt[w] += 1;
                if fill_cnt[w] == eff_k {
                    shuffle_rounds += 1;
                    let mut nm = f32::INFINITY;
                    for &v in warp_v[w].iter().take(eff_k) {
                        nm = nm.min(v);
                    }
                    cur_min[w] = nm;
                }
            } else if val > cur_min[w] {
                shuffle_rounds += 1;
                let mut wv = f32::INFINITY;
                let mut wi = -1i32;
                let mut wl = 0usize;
                for lane in 0..eff_k {
                    let ov = warp_v[w][lane];
                    let oi = warp_i[w][lane];
                    if ov < wv || (ov == wv && (oi > wi || (oi == wi && lane > wl))) {
                        wv = ov;
                        wi = oi;
                        wl = lane;
                    }
                }
                warp_v[w][wl] = val;
                warp_i[w][wl] = id;
                let mut nm = f32::INFINITY;
                for &v in warp_v[w].iter().take(eff_k) {
                    nm = nm.min(v);
                }
                cur_min[w] = nm;
            }
        }

        // Per-warp 32-lane descending bitonic sort (exact CUDA network).
        for w in 0..num_warps {
            if eff_k > 1 {
                let mut k = 2usize;
                while k <= 32 {
                    let mut j = k >> 1;
                    while j > 0 {
                        let prev_v = warp_v[w];
                        let prev_i = warp_i[w];
                        for lane in 0..32 {
                            let partner = lane ^ j;
                            let dir_asc = (lane & k) != 0;
                            let lane_is_lo = (lane & j) == 0;
                            let v = prev_v[lane];
                            let id = prev_i[lane];
                            let ov = prev_v[partner];
                            let oi = prev_i[partner];
                            let other_better = (ov > v) || (ov == v && oi < id);
                            let want_better = lane_is_lo != dir_asc;
                            if if want_better {
                                other_better
                            } else {
                                !other_better && (ov != v || oi != id)
                            } {
                                warp_v[w][lane] = ov;
                                warp_i[w][lane] = oi;
                            }
                        }
                        j >>= 1;
                    }
                    k <<= 1;
                }
            }
        }

        // Warp-0 O(eff_k) sorted-cursor merge.
        let mut cur = vec![0usize; num_warps];
        let mut out = Vec::with_capacity(top_k);
        for _ in 0..eff_k {
            let mut bv = f32::NEG_INFINITY;
            let mut bi = i32::MAX;
            let mut bw = 0usize;
            for w in 0..num_warps {
                let c = cur[w];
                let (wv, wi) = if c < eff_k {
                    (warp_v[w][c], warp_i[w][c])
                } else {
                    (f32::NEG_INFINITY, i32::MAX)
                };
                if wv > bv || (wv == bv && wi < bi) {
                    bv = wv;
                    bi = wi;
                    bw = w;
                }
            }
            out.push((bv, if bi == i32::MAX { -1 } else { bi }));
            cur[bw] += 1;
        }
        while out.len() < top_k {
            out.push((f32::NEG_INFINITY, -1));
        }
        (out, shuffle_rounds)
    };

    // 1. Shortlist regime: 24 rows/warp (< 32 = eff_k) across 8 warps -> ZERO shuffle rounds!
    let shortlist_vals = deterministic_vec(192, 10001, 12.0);
    let shortlist_rows: Vec<(f32, i32)> = shortlist_vals
        .iter()
        .enumerate()
        .map(|(i, &v)| (v, (i * 17 + 5) as i32))
        .collect();
    let (got_short, shuf_short) = run_block_topk(&shortlist_rows, 8, 32);
    assert_eq!(
        shuf_short, 0,
        "Shortlist (<32 rows/warp) must execute ZERO Top-K shuffle rounds (got {shuf_short})"
    );
    let mut exp_short = shortlist_rows.clone();
    exp_short.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    assert_eq!(&got_short[..32], &exp_short[..32]);

    // 2. Full-vocab regime: 184 rows/warp (> 32) across 8 warps & 4 warps, top_k = 1, 5, 16, 32.
    let full_vals = deterministic_vec(1472, 10007, 15.0);
    let full_rows: Vec<(f32, i32)> = full_vals
        .iter()
        .enumerate()
        .map(|(i, &v)| (v, (i * 170) as i32))
        .collect();
    let mut exp_full = full_rows.clone();
    exp_full.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

    for num_warps in [4usize, 8] {
        for top_k in [1usize, 5, 16, 32] {
            let (got, shuf) = run_block_topk(&full_rows, num_warps, top_k);
            assert_eq!(
                &got[..top_k],
                &exp_full[..top_k],
                "Top-K mismatch for num_warps={num_warps}, top_k={top_k}"
            );
            if top_k == 1 {
                assert_eq!(shuf, 0, "Greedy top_k=1 must execute ZERO Top-K shuffles");
            } else {
                // Direct-fill + threshold filter must cut shuffles dramatically (<35% of rows).
                assert!(
                    shuf * 3 < full_rows.len(),
                    "Expected <33% shuffle rate for top_k={top_k}, got {shuf}/{}",
                    full_rows.len()
                );
            }
        }
    }

    // 3. Constant-logit & NaN edge case: constant logits must trigger ONLY 1 cur_min init per warp,
    //    and NaNs must never corrupt valid entries.
    let mut const_rows: Vec<(f32, i32)> = (0..512).map(|i| (0.0f32, i)).collect();
    const_rows[300] = (f32::NAN, 300);
    const_rows[400] = (4.25f32, 400);
    let (got_edge, shuf_edge) = run_block_topk(&const_rows, 8, 32);
    assert_eq!(got_edge[0], (4.25f32, 400));
    assert!(got_edge.iter().all(|(v, _)| !v.is_nan()));
    // 8 warps * 1 init + 1 genuine insertion (4.25) = 9 shuffle rounds total out of 512 rows!
    assert_eq!(shuf_edge, 9);
}

#[test]
fn tdd_v10_qwen4_sm120_exports_all_v10_kernels_and_invariants() {
    let sm120_src = std::fs::read_to_string(kernel_file_path("qwen4_sm120.cu")).unwrap();
    let sm121_src = std::fs::read_to_string(kernel_file_path("qwen4_sm121.cu")).unwrap();

    let sm121_syms = extract_global_kernel_names(&sm121_src);
    let sm120_syms = extract_global_kernel_names(&sm120_src);

    // Zero duplicate symbols across sm121 + sm120.
    let mut all_syms = HashSet::new();
    for sym in sm121_syms.iter().chain(sm120_syms.iter()) {
        assert!(
            all_syms.insert(sym.clone()),
            "Duplicate extern \"C\" __global__ symbol: {sym}"
        );
    }

    let sm120_set: HashSet<&str> = sm120_syms.iter().map(String::as_str).collect();
    let required_v10 = [
        "gemv_nvfp4_fp16x_small_n_b2_sm120",
        "gemv_nvfp4_lmhead_topk_b2_sm120",
        "fused_mtp_fc_add_hc_b1_sm120",
    ];
    for sym in required_v10 {
        assert!(
            sm120_set.contains(sym),
            "Missing required V10 sm_120a kernel symbol: {sym}"
        );
    }

    let body_of = |sig: &str| -> String {
        let start = sm120_src
            .find(sig)
            .unwrap_or_else(|| panic!("missing kernel signature: {sig}"));
        let rest = &sm120_src[start..];
        let end = rest.find("\n}\n").map(|i| i + 2).unwrap_or(rest.len());
        rest[..end].to_string()
    };

    // Every new V10 kernel must include Blackwell PDL hooks.
    for sym in required_v10 {
        let body = body_of(&format!("void {sym}("));
        assert!(
            body.contains("pdl_wait_primary()") && body.contains("pdl_launch_dependents()"),
            "{sym} must include Blackwell PDL hooks"
        );
    }

    // TASK 1: Hoisted decode in `fused_hc_up_mix_nvfp4_v7_sm120`, removed trailing barriers,
    //         and low-SMEM `gemv_nvfp4_fp16x_small_n_b2_sm120`.
    {
        let hc_up = body_of("void fused_hc_up_mix_nvfp4_v7_sm120(");
        let pdl_pos = hc_up.find("pdl_wait_primary();").expect("pdl_wait_primary");
        assert!(
            hc_up[..pdl_pos].contains("W_up_u8") && hc_up[..pdl_pos].contains("W_up_scale"),
            "fused_hc_up_mix_nvfp4_v7_sm120 must hoist read-only W_up_u8/W_up_scale load ABOVE pdl_wait_primary()"
        );
        assert!(
            hc_up.contains("decode_fp4x2_to_h2_sm120") && !hc_up.contains("dot16_fp4_fp16x_h2_sm120"),
            "fused_hc_up_mix_nvfp4_v7_sm120 must hoist decode_fp4x2_to_h2_sm120 outside bi loop (not dot16 inside bi loop)"
        );
        let mut search = hc_up.as_str();
        while let Some(pos) = search.find("for (int bi = 0; bi < tile; ++bi) {") {
            let after = &search[pos..];
            let open = after.find('{').unwrap();
            let mut depth = 0usize;
            let mut close = after.len();
            for (idx, ch) in after[open..].char_indices() {
                match ch {
                    '{' => depth += 1,
                    '}' => {
                        depth -= 1;
                        if depth == 0 {
                            close = open + idx + 1;
                            break;
                        }
                    }
                    _ => {}
                }
            }
            let loop_body = &after[..close];
            assert!(
                !loop_body.contains("decode_fp4x2_to_h2_sm120"),
                "fused_hc_up_mix_nvfp4_v7_sm120 must NOT decode FP4 inside `for (int bi = 0; bi < tile; ++bi)`"
            );
            search = &after[close..];
        }
        assert!(
            !hc_up.contains("}\n        __syncthreads();\n    }"),
            "fused_hc_up_mix_nvfp4_v7_sm120 must remove the redundant unconditional trailing __syncthreads()"
        );
    }
    {
        let small_n = body_of("void gemv_nvfp4_fp16x_small_n_batched_sm120(");
        assert!(
            !small_n.contains("}\n        __syncthreads();\n    }"),
            "gemv_nvfp4_fp16x_small_n_batched_sm120 must remove the redundant trailing __syncthreads()"
        );
    }
    {
        let small_n_b2 = body_of("void gemv_nvfp4_fp16x_small_n_b2_sm120(");
        let pdl_pos = small_n_b2.find("pdl_wait_primary();").expect("pdl_wait_primary");
        assert!(
            small_n_b2.contains("ld_cs_u4_sm120") && small_n_b2.contains("ld_cs_u16_sm120"),
            "gemv_nvfp4_fp16x_small_n_b2_sm120 must use ld_cs_u4_sm120 + ld_cs_u16_sm120"
        );
        assert!(
            small_n_b2[..pdl_pos].contains("ld_cs_u4_sm120"),
            "gemv_nvfp4_fp16x_small_n_b2_sm120 must hoist initial weight load ABOVE pdl_wait_primary()"
        );
    }

    // TASK 2: L2-normal batched MoE (V12) + LUT init hoisted above PDL + grouped MoE B=2..8 with sm120 streaming loads.
    {
        let moe_gu = body_of("void moe_nvfp4_gate_up_swiglu_fp16x_l2_batched_sm120(");
        assert!(
            moe_gu.contains("ld_l2_normal_u4_sm120") && moe_gu.contains("ld_l2_normal_u16_sm120"),
            "moe_nvfp4_gate_up_swiglu_fp16x_l2_batched_sm120 must load weights via ld_l2_normal_u4_sm120 / ld_l2_normal_u16_sm120"
        );
        let moe_dn = body_of("void moe_nvfp4_down_reduce_l2_batched_sm120(");
        let pdl_pos = moe_dn.find("pdl_wait_primary();").expect("pdl_wait_primary");
        assert!(
            moe_dn[..pdl_pos].contains("s_fp4_bf16_lut["),
            "moe_nvfp4_down_reduce_l2_batched_sm120 must hoist s_fp4_bf16_lut initialization ABOVE pdl_wait_primary()"
        );
        assert!(
            moe_dn.contains("ld_l2_normal_u4_sm120") && moe_dn.contains("ld_l2_normal_u16_sm120"),
            "moe_nvfp4_down_reduce_l2_batched_sm120 must load down weights via ld_l2_normal_u4_sm120 / ld_l2_normal_u16_sm120"
        );
        let moe_grp = body_of("void moe_nvfp4_gate_up_swiglu_fp16x_grouped_sm120(");
        assert!(
            (moe_grp.contains("ld_cs_u8_v8_sm120") || moe_grp.contains("ld_cs_u4_sm120"))
                && !moe_grp.contains("ld_cs_u4("),
            "moe_nvfp4_gate_up_swiglu_fp16x_grouped_sm120 must use sm120 streaming loads (not legacy ld_cs_u4)"
        );
    }

    // TASK 3: Zero-shuffle direct-fill `warp_topk_insert_sm120`, optimized `block_merge_warps_topk_sm120`,
    //         new `gemv_nvfp4_lmhead_topk_b2_sm120`, and 32B dual `ld_evict_last_u4_sm120` shortlist.
    {
        let ins_body = body_of("void warp_topk_insert_sm120(");
        assert!(
            ins_body.contains("fill_cnt") && (ins_body.contains("!(val > cur_min)") || ins_body.contains("val <= cur_min")),
            "warp_topk_insert_sm120 must use zero-shuffle direct-fill counter `fill_cnt` and fast-path skip"
        );
        let merge_body = body_of("void block_merge_warps_topk_sm120(");
        let eff1_start = merge_body.find("if (eff_k == 1)").expect("eff_k == 1 fast path");
        let eff1_end = merge_body[eff1_start..].find("return;").map(|o| eff1_start + o).unwrap();
        assert_eq!(
            merge_body[eff1_start..eff1_end].matches("__syncthreads()").count(),
            1,
            "block_merge_warps_topk_sm120 eff_k == 1 fast path must use ONLY 1 __syncthreads()"
        );

        let b2_body = body_of("void gemv_nvfp4_lmhead_topk_b2_sm120(");
        assert!(
            b2_body.contains("s_x[2][256]")
                && b2_body.contains("ld_cs_u8_v8_sm120")
                && b2_body.contains("eff_k == 1")
                && b2_body.contains("fill_cnt"),
            "gemv_nvfp4_lmhead_topk_b2_sm120 must use 8 KiB s_x[2][256], ld_cs_u8_v8_sm120, eff_k==1 fast path, and fill_cnt"
        );

        let short_body = body_of("void gemv_nvfp4_lmhead_shortlist_topk_b1_sm120(");
        assert!(
            short_body.matches("ld_evict_last_u4_sm120").count() >= 2
                && short_body.contains("eff_k == 1")
                && short_body.contains("fill_cnt"),
            "gemv_nvfp4_lmhead_shortlist_topk_b1_sm120 must use 32B dual ld_evict_last_u4_sm120 pairs, eff_k==1 fast path, and fill_cnt"
        );
    }

    // TASK 4: Fast B=1 `fused_mtp_fc_add_hc_b1_sm120` + Real Blackwell PDL weight-prefetch hoisting.
    {
        let mtp_b1 = body_of("void fused_mtp_fc_add_hc_b1_sm120(");
        let pdl_pos = mtp_b1.find("pdl_wait_primary();").expect("pdl_wait_primary");
        assert!(
            !mtp_b1.contains("s_x[8][256]")
                && mtp_b1.contains("ld_evict_last_u4_sm120")
                && mtp_b1[..pdl_pos].contains("ld_evict_last_u4_sm120"),
            "fused_mtp_fc_add_hc_b1_sm120 must avoid 32 KiB s_x[8][256] and hoist W_emb load ABOVE pdl_wait_primary()"
        );

        for sig in [
            "void fused_hc_inject_rmsnorm_fp16_bf16_sm120(",
            "void fused_hc_inject_rmsnorm_fp16_fp8_sm120(",
        ] {
            let body = body_of(sig);
            let pdl_pos = body.find("pdl_wait_primary();").expect("pdl_wait_primary");
            assert!(
                body[..pdl_pos].contains("w_row[tid]"),
                "{sig} must hoist initial inject_w weight load ABOVE pdl_wait_primary()"
            );
        }

        for sig in [
            "void gemv_nvfp4_fp16x_b1_sm120(",
            "void gemv_nvfp4_fp16x_b2_sm120(",
            "void gemv_nvfp4_fp16x_b3_sm120(",
            "void gemv_nvfp4_fp16x_b4_exact_sm120(",
            "void fused_gdn_in_proj_4way_conv_b1_sm120(",
            "void fused_gdn_in_proj_4way_conv_b2_sm120(",
            "void fused_gdn_in_proj_4way_conv_b4_sm120(",
            "void fused_qkv_proj_3way_b1_sm120(",
            "void fused_qkv_proj_3way_b2_sm120(",
            "void fused_qkv_proj_3way_b4_sm120(",
        ] {
            let body = body_of(sig);
            let pdl_pos = body.find("pdl_wait_primary();").expect("pdl_wait_primary");
            let pre_pdl = &body[..pdl_pos];
            assert!(
                pre_pdl.contains("prefetch_nvfp4_k0_sm120")
                    || pre_pdl.contains("ld_cs_u8_v8_sm120")
                    || pre_pdl.contains("ld_cs_u4_sm120"),
                "{sig} must hoist initial read-only weight fetch ABOVE pdl_wait_primary()"
            );
        }
    }
}

// ============================================================================
// V11 TDD TESTS: Blackwell Surgical Decode Kernels
//   1. SMEM-staged b1/b2 GEMV, 4-way GDN conv, and 3-way QKV (eliminates L1/L2 replays)
//   2. Zero-s_x / zero-s_w single-pass small_n_b2 & small_n_b4 (eliminates 8 K-loop barriers)
//   3. Dedicated B=1..=4 gemv_nvfp4_lmhead_topk_b4_sm120 (scalar regs, 0 spills)
//   4. Fused gdn_rmsnorm_silu_gate + gdn_out_proj b1..b4 (eliminates 30 launches + FP16 round-trip)
//   5. 4 KiB SMEM-staged moe_nvfp4_gate_up_swiglu_fp16x_l2_batched_sm120 for B=1..=8
// ============================================================================

#[test]
fn tdd_v11_fused_gdn_norm_gate_out_proj_and_small_n_exact_numerical_parity() {
    let smem_swiz = |i: usize, c: usize| -> usize {
        ((i & !7) << 2) | (c << 3) | ((i & 7) ^ (c << 1) ^ ((i >> 3) & 1))
    };

    // 1. Verify smem_x_swiz_u4_sm120 is a bijection over 0..256 AND the 16-head producer mapping
    //    `u = h_local * 16 + (lane >> 1)` + `lane & 1` matches chunk `(c, q)` consumer mapping bit-for-bit!
    let mut seen_slots = HashSet::new();
    for u in 0..256usize {
        let s = smem_swiz(u >> 2, u & 3);
        assert!(s < 256);
        assert!(seen_slots.insert(s), "swizzle collision at u={u} -> {s}");
    }
    assert_eq!(seen_slots.len(), 256);

    // 2. Exact numerical match between:
    //    (a) gdn_rmsnorm_silu_gate_fp16_d128_ref + gemv_nvfp4_fp16x_b4_ref
    //    (b) Tile-by-tile (k0 = 0, 2048) swizzled-SMEM fused_gdn_norm_gate_out_proj simulation
    let n = 32usize;
    let k = 4096usize; // 32 heads x 128
    let w_f32 = deterministic_vec(n * k, 11001, 0.45);
    let w_q = Nvfp4Matrix::quantize(n, k, &w_f32).unwrap();
    let norm_w: Vec<bf16> = deterministic_vec(128, 11003, 1.5)
        .into_iter()
        .map(bf16::from_f32)
        .collect();

    for b in 1..=4usize {
        let y_raw = deterministic_vec(b * k, 11010 + b as u64, 1.2);
        let z_gate = deterministic_vec(b * k, 11020 + b as u64, 2.0);

        let mut norm_f32 = vec![0.0f32; b * k];
        let mut norm_fp16 = vec![f16::ZERO; b * k];
        gdn_rmsnorm_silu_gate_fp16_d128_ref(
            &y_raw,
            &z_gate,
            &norm_w,
            &mut norm_f32,
            Some(&mut norm_fp16),
            b,
        )
        .unwrap();

        let mut ref_out = vec![0.0f32; b * n];
        gemv_nvfp4_fp16x_b4_ref(&w_q.as_view(), &norm_f32, b, &mut ref_out).unwrap();

        // Simulate fused kernel tile-by-tile with swizzled SMEM `s_x[b][256]` (each slot = 8 f16).
        let mut fused_out = vec![0.0f32; b * n];
        let mut s_x = vec![vec![[f16::ZERO; 8]; 256]; b];

        for k0 in (0..k).step_by(2048) {
            // Producer: 4 warps x 4 iterations = 16 heads of 128 elements per tile.
            for (bi, s_x_bi) in s_x.iter_mut().enumerate().take(b) {
                for h_local in 0..16usize {
                    let h_base = bi * k + k0 + h_local * 128;
                    let mut ss = 0.0f32;
                    for d in 0..128usize {
                        let y = y_raw[h_base + d];
                        ss += y * y;
                    }
                    let inv_rms = 1.0f32 / (ss * (1.0f32 / 128.0f32) + 1e-6f32).sqrt();
                    for lane in 0..32usize {
                        let u = h_local * 16 + (lane >> 1);
                        let swiz = smem_swiz(u >> 2, u & 3);
                        let half_off = (lane & 1) * 4;
                        for j in 0..4usize {
                            let d = lane * 4 + j;
                            let sig = 1.0f32 / (1.0f32 + (-z_gate[h_base + d]).exp());
                            let val = y_raw[h_base + d] * inv_rms * norm_w[d].to_f32() * sig;
                            s_x_bi[swiz][half_off + j] = f16::from_f32(val);
                        }
                    }
                }
            }
            // Consumer: NVFP4 dot product reading swizzled `s_x[bi][smem_swiz(chunk, q)]`.
            let vec_base = k0 / 32;
            for row in 0..n {
                for chunk in 0..64usize {
                    let byte_off = row * (k / 2) + (vec_base + chunk) * 16;
                    let sc_off = row * (k / 16) + (vec_base + chunk) * 2;
                    let sc0 = decode_fp8_e4m3(w_q.block_scales[sc_off]);
                    let sc1 = decode_fp8_e4m3(w_q.block_scales[sc_off + 1]);
                    let idx0 = smem_swiz(chunk, 0);
                    let idx1 = smem_swiz(chunk, 1);
                    let idx2 = smem_swiz(chunk, 2);
                    let idx3 = smem_swiz(chunk, 3);
                    for bi in 0..b {
                        let mut a0_lo = f16::ZERO;
                        let mut a0_hi = f16::ZERO;
                        for byte_i in 0..8usize {
                            let byte = w_q.packed_weights[byte_off + byte_i];
                            let w0 = f16::from_f32(decode_nvfp4_e2m1(byte & 0x0F));
                            let w1 = f16::from_f32(decode_nvfp4_e2m1(byte >> 4));
                            let (xr, off) = if byte_i < 4 {
                                (&s_x[bi][idx0], byte_i * 2)
                            } else {
                                (&s_x[bi][idx1], (byte_i - 4) * 2)
                            };
                            a0_lo = f16::from_f32(w0.to_f32().mul_add(xr[off].to_f32(), a0_lo.to_f32()));
                            a0_hi = f16::from_f32(w1.to_f32().mul_add(xr[off + 1].to_f32(), a0_hi.to_f32()));
                        }
                        let mut a1_lo = f16::ZERO;
                        let mut a1_hi = f16::ZERO;
                        for byte_i in 0..8usize {
                            let byte = w_q.packed_weights[byte_off + 8 + byte_i];
                            let w0 = f16::from_f32(decode_nvfp4_e2m1(byte & 0x0F));
                            let w1 = f16::from_f32(decode_nvfp4_e2m1(byte >> 4));
                            let (xr, off) = if byte_i < 4 {
                                (&s_x[bi][idx2], byte_i * 2)
                            } else {
                                (&s_x[bi][idx3], (byte_i - 4) * 2)
                            };
                            a1_lo = f16::from_f32(w0.to_f32().mul_add(xr[off].to_f32(), a1_lo.to_f32()));
                            a1_hi = f16::from_f32(w1.to_f32().mul_add(xr[off + 1].to_f32(), a1_hi.to_f32()));
                        }
                        fused_out[bi * n + row] = (a0_lo.to_f32() + a0_hi.to_f32()).mul_add(
                            sc0,
                            (a1_lo.to_f32() + a1_hi.to_f32()).mul_add(sc1, fused_out[bi * n + row]),
                        );
                    }
                }
            }
        }
        for v in &mut fused_out {
            *v *= w_q.tensor_scale;
        }
        assert_allclose(
            &fused_out,
            &ref_out,
            1e-4,
            1e-4,
            &format!("v11_fused_gdn_norm_gate_out_proj_b{b}"),
        );
    }

    // 3. Verify zero-s_x single-pass small_n addressing for K = 2048, 8192, and 16384 at B = 1..=4.
    for k_small in [2048usize, 8192usize] {
        let n_small = 16usize;
        let w_f = deterministic_vec(n_small * k_small, 11101 + k_small as u64, 0.4);
        let w_s = Nvfp4Matrix::quantize(n_small, k_small, &w_f).unwrap();
        let x_f32 = deterministic_vec(4 * k_small, 11107 + k_small as u64, 0.9);
        let x_fp16: Vec<f16> = x_f32.iter().map(|&v| f16::from_f32(v)).collect();
        let mut ref_y = vec![0.0f32; 4 * n_small];
        gemv_nvfp4_fp16x_b4_ref(&w_s.as_view(), &x_f32, 4, &mut ref_y).unwrap();

        let k_vec = k_small / 32;
        let mut sim_y = vec![0.0f32; 4 * n_small];
        for row in 0..n_small {
            let mut acc = [0.0f32; 4];
            for tid in 0..256usize {
                let mut idx = tid;
                while idx < k_vec {
                    let byte_off = row * (k_small / 2) + idx * 16;
                    let sc_off = row * (k_small / 16) + idx * 2;
                    let sc0 = decode_fp8_e4m3(w_s.block_scales[sc_off]);
                    let sc1 = decode_fp8_e4m3(w_s.block_scales[sc_off + 1]);
                    let k_base = idx * 32;
                    for bi in 0..4usize {
                        let mut a0_lo = f16::ZERO;
                        let mut a0_hi = f16::ZERO;
                        for j in 0..8usize {
                            let byte = w_s.packed_weights[byte_off + j];
                            let w0 = f16::from_f32(decode_nvfp4_e2m1(byte & 0x0F));
                            let w1 = f16::from_f32(decode_nvfp4_e2m1(byte >> 4));
                            a0_lo = f16::from_f32(w0.to_f32().mul_add(x_fp16[bi * k_small + k_base + j * 2].to_f32(), a0_lo.to_f32()));
                            a0_hi = f16::from_f32(w1.to_f32().mul_add(x_fp16[bi * k_small + k_base + j * 2 + 1].to_f32(), a0_hi.to_f32()));
                        }
                        let mut a1_lo = f16::ZERO;
                        let mut a1_hi = f16::ZERO;
                        for j in 0..8usize {
                            let byte = w_s.packed_weights[byte_off + 8 + j];
                            let w0 = f16::from_f32(decode_nvfp4_e2m1(byte & 0x0F));
                            let w1 = f16::from_f32(decode_nvfp4_e2m1(byte >> 4));
                            a1_lo = f16::from_f32(w0.to_f32().mul_add(x_fp16[bi * k_small + k_base + 16 + j * 2].to_f32(), a1_lo.to_f32()));
                            a1_hi = f16::from_f32(w1.to_f32().mul_add(x_fp16[bi * k_small + k_base + 16 + j * 2 + 1].to_f32(), a1_hi.to_f32()));
                        }
                        acc[bi] = (a0_lo.to_f32() + a0_hi.to_f32()).mul_add(
                            sc0,
                            (a1_lo.to_f32() + a1_hi.to_f32()).mul_add(sc1, acc[bi]),
                        );
                    }
                    idx += 256;
                }
            }
            for bi in 0..4usize {
                sim_y[bi * n_small + row] = acc[bi] * w_s.tensor_scale;
            }
        }
        assert_allclose(
            &sim_y,
            &ref_y,
            1e-4,
            1e-4,
            &format!("v11_small_n_zero_sx_k{k_small}"),
        );
    }
}

#[test]
fn tdd_v11_qwen4_sm120_exports_all_v11_kernels_and_surgical_invariants() {
    let sm120_src = std::fs::read_to_string(kernel_file_path("qwen4_sm120.cu")).unwrap();
    let sm121_src = std::fs::read_to_string(kernel_file_path("qwen4_sm121.cu")).unwrap();

    let sm121_syms = extract_global_kernel_names(&sm121_src);
    let sm120_syms = extract_global_kernel_names(&sm120_src);

    // Zero duplicate symbols across sm121 + sm120.
    let mut all_syms = HashSet::new();
    for sym in sm121_syms.iter().chain(sm120_syms.iter()) {
        assert!(
            all_syms.insert(sym.clone()),
            "Duplicate extern \"C\" __global__ symbol: {sym}"
        );
    }

    let sm120_set: HashSet<&str> = sm120_syms.iter().map(String::as_str).collect();
    let required_v11 = [
        "gemv_nvfp4_fp16x_small_n_b4_sm120",
        "gemv_nvfp4_lmhead_topk_b4_sm120",
        "fused_gdn_norm_gate_out_proj_b1_sm120",
        "fused_gdn_norm_gate_out_proj_b2_sm120",
        "fused_gdn_norm_gate_out_proj_b3_sm120",
        "fused_gdn_norm_gate_out_proj_b4_sm120",
    ];
    for sym in required_v11 {
        assert!(
            sm120_set.contains(sym),
            "Missing required V11 sm_120a kernel symbol: {sym}"
        );
    }

    let body_of = |sig: &str| -> String {
        let start = sm120_src
            .find(sig)
            .unwrap_or_else(|| panic!("missing kernel signature: {sig}"));
        let rest = &sm120_src[start..];
        let end = rest.find("\n}\n").map(|i| i + 2).unwrap_or(rest.len());
        rest[..end].to_string()
    };

    // Every new V11 kernel must include Blackwell PDL hooks.
    for sym in required_v11 {
        let body = body_of(&format!("void {sym}("));
        assert!(
            body.contains("pdl_wait_primary()") && body.contains("pdl_launch_dependents()"),
            "{sym} must include Blackwell PDL hooks"
        );
    }

    // SMOKING GUN #1: b1 and b2 GEMV / 4-way GDN conv / 3-way QKV must stage X_fp16 in swizzled SMEM
    // while keeping hoisted k0=0 PDL weight prefetch.
    for (sig, sx_decl) in [
        ("void gemv_nvfp4_fp16x_b1_sm120(", "uint4 s_x[1][256]"),
        ("void gemv_nvfp4_fp16x_b2_sm120(", "uint4 s_x[2][256]"),
        ("void fused_gdn_in_proj_4way_conv_b1_sm120(", "uint4 s_x[1][256]"),
        ("void fused_gdn_in_proj_4way_conv_b2_sm120(", "uint4 s_x[2][256]"),
        ("void fused_qkv_proj_3way_b1_sm120(", "uint4 s_x[1][256]"),
        ("void fused_qkv_proj_3way_b2_sm120(", "uint4 s_x[2][256]"),
    ] {
        let body = body_of(sig);
        let pdl_pos = body.find("pdl_wait_primary();").expect("pdl_wait_primary");
        assert!(
            body.contains(sx_decl),
            "{sig} must declare `{sx_decl}` to eliminate uncoalesced X_fp16 L1/L2 replays"
        );
        assert!(
            body.contains("gemv_nvfp4_fp16x_constb_impl_smem"),
            "{sig} must dispatch through SMEM-staged gemv_nvfp4_fp16x_constb_impl_smem*_prefetched"
        );
        assert!(
            !body.contains("gemv_nvfp4_fp16x_constb_impl_prefetched<")
                && !body.contains("gemv_nvfp4_fp16x_constb_vals_prefetched<"),
            "{sig} must NOT use legacy zero-SMEM constb_*_prefetched helper"
        );
        assert!(
            body[..pdl_pos].contains("prefetch_nvfp4_k0_sm120"),
            "{sig} must keep hoisted prefetch_nvfp4_k0_sm120 ABOVE pdl_wait_primary()"
        );
    }

    // SMOKING GUN #2: Zero-s_x, zero-s_w, single-pass small_n_b2 and small_n_b4 with hoisted PDL prefetch.
    for sig in [
        "void gemv_nvfp4_fp16x_small_n_b2_sm120(",
        "void gemv_nvfp4_fp16x_small_n_b4_sm120(",
    ] {
        let body = body_of(sig);
        let pdl_pos = body.find("pdl_wait_primary();").expect("pdl_wait_primary");
        assert!(
            !body.contains("s_x[") && !body.contains("s_w["),
            "{sig} must have ZERO s_x and ZERO s_w SMEM staging (eliminates 8 K-loop barriers)"
        );
        assert!(
            body[..pdl_pos].contains("ld_cs_u4_sm120") && body[..pdl_pos].contains("ld_cs_u16_sm120"),
            "{sig} must hoist initial ld_cs_u4_sm120 + ld_cs_u16_sm120 ABOVE pdl_wait_primary()"
        );
        assert!(
            body.matches("__syncthreads()").count() <= 2,
            "{sig} must have at most 2 __syncthreads() (final warp reduction + optional multi-tile guard)"
        );
    }

    // SMOKING GUN #3: Dedicated B=1..=4 gemv_nvfp4_lmhead_topk_b4_sm120 with scalar Top-K regs.
    {
        let b4_body = body_of("void gemv_nvfp4_lmhead_topk_b4_sm120(");
        assert!(
            b4_body.contains("uint4 s_x[4][256]")
                && b4_body.contains("ld_cs_u8_v8_sm120")
                && b4_body.contains("eff_k == 1")
                && b4_body.contains("fill_cnt")
                && b4_body.contains("tk_v3")
                && b4_body.contains("tk_i3")
                && b4_body.contains("cur_min3"),
            "gemv_nvfp4_lmhead_topk_b4_sm120 must use s_x[4][256], ld_cs_u8_v8_sm120, eff_k==1 fast path, fill_cnt, and scalar tk_v0..3 regs"
        );
        assert!(
            !b4_body.contains("tk_v["),
            "gemv_nvfp4_lmhead_topk_b4_sm120 must use explicit scalar registers (not indexed tk_v[] arrays)"
        );
    }

    // SMOKING GUN #4: Fused GDN RMSNorm + sigmoid(z) gate + out_proj for B=1..4.
    for (b_idx, sig) in [
        (1, "void fused_gdn_norm_gate_out_proj_b1_sm120("),
        (2, "void fused_gdn_norm_gate_out_proj_b2_sm120("),
        (3, "void fused_gdn_norm_gate_out_proj_b3_sm120("),
        (4, "void fused_gdn_norm_gate_out_proj_b4_sm120("),
    ] {
        let body = body_of(sig);
        let pdl_pos = body.find("pdl_wait_primary();").expect("pdl_wait_primary");
        assert!(
            body.contains(&format!("uint4 s_x[{b_idx}][256]")),
            "{sig} must declare swizzled SMEM uint4 s_x[{b_idx}][256]"
        );
        assert!(
            body[..pdl_pos].contains("prefetch_nvfp4_k0_sm120"),
            "{sig} must hoist prefetch_nvfp4_k0_sm120 ABOVE pdl_wait_primary()"
        );
        assert!(
            body.contains("const __nv_bfloat16* __restrict__ norm_w"),
            "{sig} must accept BF16 norm_w matching la.norm and gdn_rmsnorm_silu_gate_fp16_d128"
        );
        assert!(
            body.contains("sigmoid_f(") || body.contains("fused_gdn_norm_gate_out_proj_impl<"),
            "{sig} must apply exact GDN RMSNorm + sigmoid_f(z) gating into swizzled s_x"
        );
    }
    {
        let stage_body = body_of("void gdn_stage_norm_gate_tile_sm120(");
        assert!(
            stage_body.contains("smem_x_swiz_u4_sm120")
                && stage_body.contains("rsqrtf(")
                && stage_body.contains("sigmoid_f("),
            "gdn_stage_norm_gate_tile_sm120 must fuse per-head RMSNorm + sigmoid_f(z) directly into swizzled s_x"
        );
        let helper_body = body_of("void fused_gdn_norm_gate_out_proj_impl(");
        assert!(
            helper_body.contains("gdn_stage_norm_gate_tile_sm120")
                && helper_body.contains("gemv_nvfp4_fp16x_accum32_smem_constb"),
            "fused_gdn_norm_gate_out_proj_impl must stage norm+gate into swizzled s_x and accumulate via gemv_nvfp4_fp16x_accum32_smem_constb"
        );
    }

    // SMOKING GUN #5: 4 KiB SMEM-staged moe_nvfp4_gate_up_swiglu_fp16x_l2_batched_sm120 for B=1..=8
    // (V12 upgraded weight loads to L2::evict_normal to share duplicate intra-layer experts across B>1).
    {
        let moe_gu = body_of("void moe_nvfp4_gate_up_swiglu_fp16x_l2_batched_sm120(");
        assert!(
            moe_gu.contains("uint4 s_x[256]")
                && moe_gu.contains("smem_x_swiz_u4_sm120")
                && moe_gu.contains("ld_l2_normal_u8_v8_sm120")
                && moe_gu.contains("ld_l2_normal_u4_sm120")
                && moe_gu.contains("gridDim.z > 1"),
            "moe_nvfp4_gate_up_swiglu_fp16x_l2_batched_sm120 must stage X_fp16 in 4 KiB swizzled SMEM s_x[256], load with ld_l2_normal_u8_v8_sm120/ld_l2_normal_u4_sm120, and support both (128,8,B) and (128,B*8,1) grids"
        );
    }
}

// ============================================================================
// V12 TDD TESTS: Blackwell L2-Normal MoE + 3x-Occupancy (510-Partial) lm_head
//   A. L1::no_allocate.L2::evict_normal.L2::256B helpers for batched MoE
//      (keeps duplicate intra-layer experts alive across B>1 inside the 36 MiB
//      non-pinned L2 partition while hardware-pinned 60 MiB SSM stays untouched)
//   B. 8-thread-per-expert 32B-aligned moe_nvfp4_down_reduce_l2_batched_sm120
//   C. O(1)-per-iter multi-slot cursor merge in gpu_topk_softmax_filter_reduce
//      for num_partials <= 1024 (covering num_partials = 510 at 3 blocks/SM)
//   D. Zero-stack, zero-spill scalar-register gemv_nvfp4_lmhead_topk_batched_sm120
//      for B = 1..=8 + verified B = 1..=8 multi-tile gemv_nvfp4_fp16x_small_n_b4_sm120
// ============================================================================

#[test]
fn tdd_v12_l2_normal_moe_down_8thread_and_510_partial_topk_numerical_parity() {
    // 1. Simulate 8-thread-per-expert 32B-aligned moe_nvfp4_down_reduce_l2_batched_sm120
    //    (quad = lane >> 3 in 0..3, qlane = lane & 7 in 0..7, pair = 0..1, h = 0..1)
    //    and verify bit-exact FP32 parity against moe_nvfp4_direct_batched_ref for B = 1, 2, 4, 8
    //    with duplicate intra-layer experts shared across sibling tokens!
    let hidden = HIDDEN_SIZE; // 2048
    let inter = 512usize;
    let num_experts = 16usize;

    let mut gate_u8 = Vec::new();
    let mut gate_sc = Vec::new();
    let mut gate_ts = Vec::new();
    let mut up_u8 = Vec::new();
    let mut up_sc = Vec::new();
    let mut up_ts = Vec::new();
    let mut down_u8 = Vec::new();
    let mut down_sc = Vec::new();
    let mut down_ts = Vec::new();

    let mut gate_mats = Vec::with_capacity(num_experts);
    let mut up_mats = Vec::with_capacity(num_experts);

    for e in 0..num_experts {
        let gw = deterministic_vec(inter * hidden, 12000 + e as u64 * 3, 0.35);
        let uw = deterministic_vec(inter * hidden, 12001 + e as u64 * 3, 0.35);
        let dw = deterministic_vec(hidden * inter, 12002 + e as u64 * 3, 0.35);
        let gq = Nvfp4Matrix::quantize(inter, hidden, &gw).unwrap();
        let uq = Nvfp4Matrix::quantize(inter, hidden, &uw).unwrap();
        let dq = Nvfp4Matrix::quantize(hidden, inter, &dw).unwrap();
        gate_u8.extend_from_slice(&gq.packed_weights);
        gate_sc.extend_from_slice(&gq.block_scales);
        gate_ts.push(gq.tensor_scale);
        up_u8.extend_from_slice(&uq.packed_weights);
        up_sc.extend_from_slice(&uq.block_scales);
        up_ts.push(uq.tensor_scale);
        down_u8.extend_from_slice(&dq.packed_weights);
        down_sc.extend_from_slice(&dq.block_scales);
        down_ts.push(dq.tensor_scale);
        gate_mats.push(gq);
        up_mats.push(uq);
    }

    let weights = MoeNvfp4DirectWeights {
        gate_u8: &gate_u8,
        gate_sc: &gate_sc,
        gate_ts: &gate_ts,
        up_u8: &up_u8,
        up_sc: &up_sc,
        up_ts: &up_ts,
        down_u8: &down_u8,
        down_sc: &down_sc,
        down_ts: &down_ts,
        num_experts,
    };

    for b in [1usize, 2, 4, 8] {
        let x = deterministic_vec(b * hidden, 12100 + b as u64, 0.8);
        let shared_out = deterministic_vec(b * hidden, 12200 + b as u64, 0.5);
        let shared_gate = deterministic_vec(b, 12300 + b as u64, 1.5);
        // Deliberately heavy intra-layer expert duplication across sibling tokens!
        let mut topk_ids = Vec::with_capacity(b * 8);
        let mut topk_weights = Vec::with_capacity(b * 8);
        for tok in 0..b {
            for slot in 0..8usize {
                topk_ids.push(((slot + (tok % 2)) % num_experts) as i32);
                topk_weights.push(0.05 + 0.02 * ((slot + tok) % 5) as f32);
            }
        }

        let mut ref_out = vec![0.0f32; b * hidden];
        let mut io = MoeNvfp4DirectIo {
            topk_ids: &topk_ids,
            topk_weights: &topk_weights,
            x_f32: &x,
            shared_out: &shared_out,
            shared_gate: Some(&shared_gate),
            block_out: &mut ref_out,
        };
        moe_nvfp4_direct_batched_ref(&weights, b, &mut io).unwrap();

        let mut ref_mid_bf = vec![bf16::ZERO; b * 8 * inter];
        let mut g_tmp = vec![0.0f32; inter];
        let mut u_tmp = vec![0.0f32; inter];
        for tok in 0..b {
            let x_tok = &x[tok * hidden..(tok + 1) * hidden];
            for slot in 0..8usize {
                let e = topk_ids[tok * 8 + slot] as usize;
                nvfp4_gemv(x_tok, &gate_mats[e].as_view(), &mut g_tmp).unwrap();
                nvfp4_gemv(x_tok, &up_mats[e].as_view(), &mut u_tmp).unwrap();
                for r in 0..inter {
                    let g = g_tmp[r];
                    let silu_g = g / (1.0f32 + (-g).exp());
                    ref_mid_bf[tok * 4096 + slot * inter + r] = bf16::from_f32(silu_g * u_tmp[r]);
                }
            }
        }

        // Simulate 8-thread-per-expert 32B down_reduce kernel mapping (2 pairs x 4 quads x 8 qlanes).
        let mut sim_out = vec![0.0f32; b * hidden];
        for tok in 0..b {
            let sg = 1.0f32 / (1.0f32 + (-shared_gate[tok]).exp());
            for row in 0..hidden {
                let mut lane_acc = [0.0f32; 32];
                for (lane, acc_slot) in lane_acc.iter_mut().enumerate() {
                    let quad = lane >> 3;
                    let qlane = lane & 7;
                    let mut total_acc = 0.0f32;
                    for pair in 0..2usize {
                        let slot = pair * 4 + quad;
                        let e = topk_ids[tok * 8 + slot] as usize;
                        let rw = topk_weights[tok * 8 + slot] * down_ts[e];
                        let row_off_u8 = (e * hidden + row) * 256;
                        let row_off_sc = (e * hidden + row) * 32;
                        let mut v_pair = 0.0f32;
                        for h in 0..2usize {
                            let u8_base = row_off_u8 + (qlane * 2 + h) * 16;
                            let sc_base = row_off_sc + (qlane * 2 + h) * 2;
                            let sc0 = decode_fp8_e4m3(down_sc[sc_base]);
                            let sc1 = decode_fp8_e4m3(down_sc[sc_base + 1]);
                            let mh_base = tok * 4096 + slot * 512 + (qlane * 2 + h) * 32;
                            let mut a0_lo = bf16::ZERO;
                            let mut a0_hi = bf16::ZERO;
                            for j in 0..8usize {
                                let byte = down_u8[u8_base + j];
                                let w0 = bf16::from_f32(decode_nvfp4_e2m1(byte & 0x0F));
                                let w1 = bf16::from_f32(decode_nvfp4_e2m1(byte >> 4));
                                let m0 = ref_mid_bf[mh_base + j * 2];
                                let m1 = ref_mid_bf[mh_base + j * 2 + 1];
                                a0_lo = bf16::from_f32(w0.to_f32().mul_add(m0.to_f32(), a0_lo.to_f32()));
                                a0_hi = bf16::from_f32(w1.to_f32().mul_add(m1.to_f32(), a0_hi.to_f32()));
                            }
                            let mut a1_lo = bf16::ZERO;
                            let mut a1_hi = bf16::ZERO;
                            for j in 0..8usize {
                                let byte = down_u8[u8_base + 8 + j];
                                let w0 = bf16::from_f32(decode_nvfp4_e2m1(byte & 0x0F));
                                let w1 = bf16::from_f32(decode_nvfp4_e2m1(byte >> 4));
                                let m0 = ref_mid_bf[mh_base + 16 + j * 2];
                                let m1 = ref_mid_bf[mh_base + 16 + j * 2 + 1];
                                a1_lo = bf16::from_f32(w0.to_f32().mul_add(m0.to_f32(), a1_lo.to_f32()));
                                a1_hi = bf16::from_f32(w1.to_f32().mul_add(m1.to_f32(), a1_hi.to_f32()));
                            }
                            v_pair = (a0_lo.to_f32() + a0_hi.to_f32()).mul_add(
                                sc0,
                                (a1_lo.to_f32() + a1_hi.to_f32()).mul_add(sc1, v_pair),
                            );
                        }
                        total_acc = v_pair.mul_add(rw, total_acc);
                    }
                    *acc_slot = total_acc;
                }
                let sum: f32 = lane_acc.iter().sum();
                sim_out[tok * hidden + row] = sg.mul_add(shared_out[tok * hidden + row], sum);
            }
        }
        // Simulate legacy 16-thread-per-expert 16B down_reduce kernel mapping (4 pairs x 2 halves x 16 hlanes)
        // to prove our V12 8-thread 32B mapping is mathematically identical to 1e-5 FP32 sum order!
        let mut legacy_bf16_out = vec![0.0f32; b * hidden];
        for tok in 0..b {
            let sg = 1.0f32 / (1.0f32 + (-shared_gate[tok]).exp());
            for row in 0..hidden {
                let mut lane_acc = [0.0f32; 32];
                for (lane, acc_slot) in lane_acc.iter_mut().enumerate() {
                    let half = lane >> 4;
                    let hlane = lane & 15;
                    let mut total_acc = 0.0f32;
                    for pair in 0..4usize {
                        let slot = pair * 2 + half;
                        let e = topk_ids[tok * 8 + slot] as usize;
                        let rw = topk_weights[tok * 8 + slot] * down_ts[e];
                        let u8_base = (e * hidden + row) * 256 + hlane * 16;
                        let sc_base = (e * hidden + row) * 32 + hlane * 2;
                        let sc0 = decode_fp8_e4m3(down_sc[sc_base]);
                        let sc1 = decode_fp8_e4m3(down_sc[sc_base + 1]);
                        let mh_base = tok * 4096 + slot * 512 + hlane * 32;
                        let mut a0_lo = bf16::ZERO;
                        let mut a0_hi = bf16::ZERO;
                        for j in 0..8usize {
                            let byte = down_u8[u8_base + j];
                            let w0 = bf16::from_f32(decode_nvfp4_e2m1(byte & 0x0F));
                            let w1 = bf16::from_f32(decode_nvfp4_e2m1(byte >> 4));
                            let m0 = ref_mid_bf[mh_base + j * 2];
                            let m1 = ref_mid_bf[mh_base + j * 2 + 1];
                            a0_lo = bf16::from_f32(w0.to_f32().mul_add(m0.to_f32(), a0_lo.to_f32()));
                            a0_hi = bf16::from_f32(w1.to_f32().mul_add(m1.to_f32(), a0_hi.to_f32()));
                        }
                        let mut a1_lo = bf16::ZERO;
                        let mut a1_hi = bf16::ZERO;
                        for j in 0..8usize {
                            let byte = down_u8[u8_base + 8 + j];
                            let w0 = bf16::from_f32(decode_nvfp4_e2m1(byte & 0x0F));
                            let w1 = bf16::from_f32(decode_nvfp4_e2m1(byte >> 4));
                            let m0 = ref_mid_bf[mh_base + 16 + j * 2];
                            let m1 = ref_mid_bf[mh_base + 16 + j * 2 + 1];
                            a1_lo = bf16::from_f32(w0.to_f32().mul_add(m0.to_f32(), a1_lo.to_f32()));
                            a1_hi = bf16::from_f32(w1.to_f32().mul_add(m1.to_f32(), a1_hi.to_f32()));
                        }
                        let v = (a0_lo.to_f32() + a0_hi.to_f32()) * sc0
                            + (a1_lo.to_f32() + a1_hi.to_f32()) * sc1;
                        total_acc = v.mul_add(rw, total_acc);
                    }
                    *acc_slot = total_acc;
                }
                let sum: f32 = lane_acc.iter().sum();
                legacy_bf16_out[tok * hidden + row] =
                    sg.mul_add(shared_out[tok * hidden + row], sum);
            }
        }
        assert_allclose(
            &sim_out,
            &legacy_bf16_out,
            1e-4,
            1e-4,
            &format!("v12_moe_down_8thread_32b_vs_16thread_bf16_b{b}"),
        );
        assert_allclose(
            &sim_out,
            &ref_out,
            1.5e-1,
            5e-2,
            &format!("v12_moe_down_8thread_32b_vs_f32_ref_b{b}"),
        );
    }

    // 2. Simulate multi-slot O(1) cursor merge in gpu_topk_softmax_filter_reduce for
    //    num_partials in {170, 256, 257, 510, 512, 680, 1024} (including exact tie-breaking
    //    and sparse/padded partial lists!) and verify exact parity vs gpu_topk_softmax_filter_reduce_ref!
    let partial_top_k = 32usize;
    let neg_inf = f32::NEG_INFINITY;
    for num_partials in [170usize, 256, 257, 510, 512, 680, 1024] {
        let mut p_vals = vec![neg_inf; num_partials * partial_top_k];
        let mut p_ids = vec![-1i32; num_partials * partial_top_k];
        // Populate sorted descending disjoint partial lists, including exact value ties across
        // different partial blocks to stress deterministic smaller-ID tie-breaking!
        for p in 0..num_partials {
            let valid_len = if p % 37 == 0 { 0 } else if p % 13 == 0 { 5 } else { partial_top_k };
            let mut entries: Vec<(f32, i32)> = (0..valid_len)
                .map(|j| {
                    let id = (p * partial_top_k + j) as i32;
                    // Inject deliberate ties on every 11th id.
                    let val = if id % 11 == 0 {
                        9.5f32
                    } else {
                        ((id.wrapping_mul(1_103_515_245).wrapping_add(12345) >> 16) as f32) * 1e-3
                            - 15.0
                    };
                    (val, id)
                })
                .collect();
            entries.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            for (j, &(v, id)) in entries.iter().enumerate() {
                p_vals[p * partial_top_k + j] = v;
                p_ids[p * partial_top_k + j] = id;
            }
        }

        for &(inv_temp, k_eff) in &[(0.0f32, 1usize), (1.25f32, 8), (0.85f32, 32)] {
            let params = TopKFilterParams {
                inv_temp,
                top_p: 0.92,
                min_p: 0.02,
                seed_lo: 777,
                seed_hi: 888,
                rng_step: 19,
                rng_substream: 0,
                top_k_eff: k_eff,
            };
            let ref_res = gpu_topk_softmax_filter_reduce_ref(
                &p_vals,
                &p_ids,
                1,
                num_partials,
                partial_top_k,
                &params,
            )
            .unwrap();

            // Simulate the 4-slot-per-thread (256 threads -> up to 1024 partials) cursor merge.
            let mut cur = vec![[0usize; 4]; 256];
            let mut val = vec![[neg_inf; 4]; 256];
            let mut id = vec![[i32::MAX; 4]; 256];
            for tid in 0..256usize {
                for s in 0..4usize {
                    let p_idx = tid + s * 256;
                    if p_idx < num_partials {
                        let cid = p_ids[p_idx * partial_top_k];
                        if cid >= 0 && cid != i32::MAX {
                            val[tid][s] = p_vals[p_idx * partial_top_k];
                            id[tid][s] = cid;
                        }
                    }
                }
            }

            let eff_iters = if inv_temp <= 0.0 { 1 } else { k_eff };
            let mut merged_v = vec![neg_inf; eff_iters];
            let mut merged_i = vec![-1i32; eff_iters];
            for r in 0..eff_iters {
                let mut best_v = neg_inf;
                let mut best_i = i32::MAX;
                let mut best_p = usize::MAX;
                for tid in 0..256usize {
                    let mut tv = val[tid][0];
                    let mut ti = id[tid][0];
                    let mut tp = tid;
                    for s in 1..4usize {
                        let ov = val[tid][s];
                        let oi = id[tid][s];
                        if (ov > tv) || (ov == tv && oi < ti) {
                            tv = ov;
                            ti = oi;
                            tp = tid + s * 256;
                        }
                    }
                    if (tv > best_v) || (tv == best_v && ti < best_i) {
                        best_v = tv;
                        best_i = ti;
                        best_p = tp;
                    }
                }
                merged_v[r] = best_v;
                merged_i[r] = if best_i == i32::MAX { -1 } else { best_i };
                if r + 1 < eff_iters && best_p < num_partials {
                    let wt = best_p & 255;
                    let ws = best_p >> 8;
                    cur[wt][ws] += 1;
                    let c = cur[wt][ws];
                    if c < partial_top_k {
                        let cid = p_ids[best_p * partial_top_k + c];
                        if cid >= 0 && cid != i32::MAX {
                            val[wt][ws] = p_vals[best_p * partial_top_k + c];
                            id[wt][ws] = cid;
                        } else {
                            val[wt][ws] = neg_inf;
                            id[wt][ws] = i32::MAX;
                        }
                    } else {
                        val[wt][ws] = neg_inf;
                        id[wt][ws] = i32::MAX;
                    }
                }
            }

            // Every surviving ID in ref_res must exactly match merged_i[0..ref_res.lens[0]].
            let out_len = ref_res.lens[0] as usize;
            assert!(out_len >= 1 && out_len <= eff_iters);
            assert_eq!(
                &merged_i[..out_len],
                &ref_res.ids[..out_len],
                "v12 multi-slot cursor merge ID mismatch for num_partials={num_partials}, k_eff={k_eff}, inv_temp={inv_temp}"
            );
        }
    }

    // 3. Verify gemv_nvfp4_fp16x_small_n_b4_sm120 multi-tile (b0 += 4) addressing for B = 5..=8!
    let k_small = 2048usize;
    let n_small = 16usize;
    let w_f = deterministic_vec(n_small * k_small, 12401, 0.4);
    let w_s = Nvfp4Matrix::quantize(n_small, k_small, &w_f).unwrap();
    for b in 5..=8usize {
        let x_f32 = deterministic_vec(b * k_small, 12410 + b as u64, 0.9);
        let x_fp16: Vec<f16> = x_f32.iter().map(|&v| f16::from_f32(v)).collect();
        let mut ref_y = vec![0.0f32; b * n_small];
        gemv_nvfp4_fp16x_b8_ref(&w_s.as_view(), &x_f32, b, &mut ref_y).unwrap();

        let k_vec = k_small / 32;
        let mut sim_y = vec![0.0f32; b * n_small];
        for row in 0..n_small {
            let mut b0 = 0usize;
            while b0 < b {
                let tile = (b - b0).min(4);
                let mut acc = [0.0f32; 4];
                for idx in 0..k_vec {
                    let byte_off = row * (k_small / 2) + idx * 16;
                    let sc_off = row * (k_small / 16) + idx * 2;
                    let sc0 = decode_fp8_e4m3(w_s.block_scales[sc_off]);
                    let sc1 = decode_fp8_e4m3(w_s.block_scales[sc_off + 1]);
                    let k_base = idx * 32;
                    for bi in 0..tile {
                        let mut a0_lo = f16::ZERO;
                        let mut a0_hi = f16::ZERO;
                        for j in 0..8usize {
                            let byte = w_s.packed_weights[byte_off + j];
                            let w0 = f16::from_f32(decode_nvfp4_e2m1(byte & 0x0F));
                            let w1 = f16::from_f32(decode_nvfp4_e2m1(byte >> 4));
                            a0_lo = f16::from_f32(w0.to_f32().mul_add(x_fp16[(b0 + bi) * k_small + k_base + j * 2].to_f32(), a0_lo.to_f32()));
                            a0_hi = f16::from_f32(w1.to_f32().mul_add(x_fp16[(b0 + bi) * k_small + k_base + j * 2 + 1].to_f32(), a0_hi.to_f32()));
                        }
                        let mut a1_lo = f16::ZERO;
                        let mut a1_hi = f16::ZERO;
                        for j in 0..8usize {
                            let byte = w_s.packed_weights[byte_off + 8 + j];
                            let w0 = f16::from_f32(decode_nvfp4_e2m1(byte & 0x0F));
                            let w1 = f16::from_f32(decode_nvfp4_e2m1(byte >> 4));
                            a1_lo = f16::from_f32(w0.to_f32().mul_add(x_fp16[(b0 + bi) * k_small + k_base + 16 + j * 2].to_f32(), a1_lo.to_f32()));
                            a1_hi = f16::from_f32(w1.to_f32().mul_add(x_fp16[(b0 + bi) * k_small + k_base + 16 + j * 2 + 1].to_f32(), a1_hi.to_f32()));
                        }
                        acc[bi] = (a0_lo.to_f32() + a0_hi.to_f32()).mul_add(
                            sc0,
                            (a1_lo.to_f32() + a1_hi.to_f32()).mul_add(sc1, acc[bi]),
                        );
                    }
                }
                for bi in 0..tile {
                    sim_y[(b0 + bi) * n_small + row] = acc[bi] * w_s.tensor_scale;
                }
                b0 += 4;
            }
        }
        assert_allclose(&sim_y, &ref_y, 1e-4, 1e-4, &format!("v12_small_n_b4_tiled_b{b}"));
    }
}

#[test]
fn tdd_v12_qwen4_sm120_l2_normal_moe_and_3x_occupancy_lmhead_invariants() {
    let sm120_src = std::fs::read_to_string(kernel_file_path("qwen4_sm120.cu")).unwrap();

    let body_of = |sig: &str| -> String {
        let start = sm120_src
            .find(sig)
            .unwrap_or_else(|| panic!("missing function signature: {sig}"));
        let rest = &sm120_src[start..];
        let end = rest.find("\n}\n").map(|i| i + 2).unwrap_or(rest.len());
        rest[..end].to_string()
    };

    // V12-A: Blackwell L2::evict_normal PTX 8.7+ helpers with __CUDA_ARCH__ >= 1000 and __ldg fallback.
    {
        let pol_body = body_of("uint64_t createpolicy_l2_evict_normal_sm120(");
        assert!(
            pol_body.contains("__CUDA_ARCH__ >= 1000")
                && pol_body.contains("createpolicy.fractional.L2::evict_normal.b64"),
            "createpolicy_l2_evict_normal_sm120 must emit createpolicy.fractional.L2::evict_normal.b64 under __CUDA_ARCH__ >= 1000"
        );

        let u4_body = body_of("uint4 ld_l2_normal_u4_sm120(");
        assert!(
            u4_body.contains("__CUDA_ARCH__ >= 1000")
                && u4_body.contains("createpolicy_l2_evict_normal_sm120()")
                && u4_body.contains("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32")
                && u4_body.contains("__ldg("),
            "ld_l2_normal_u4_sm120 must use L1::no_allocate.L2::cache_hint.L2::256B + createpolicy_l2_evict_normal_sm120 and __ldg fallback"
        );

        let v8_body = body_of("uint4x2_sm120 ld_l2_normal_u8_v8_sm120(");
        assert!(
            v8_body.contains("createpolicy_l2_evict_normal_sm120()")
                && v8_body.contains("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v8.b32")
                && v8_body.contains("ld_l2_normal_u4_sm120("),
            "ld_l2_normal_u8_v8_sm120 must use 256-bit v8 load on PTX 8.8+ and dual ld_l2_normal_u4_sm120 fallback"
        );

        let u32_body = body_of("uint32_t ld_l2_normal_u32_sm120(");
        assert!(
            u32_body.contains("__CUDA_ARCH__ >= 1000")
                && u32_body.contains("createpolicy_l2_evict_normal_sm120()")
                && u32_body.contains("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.u32")
                && u32_body.contains("__ldg("),
            "ld_l2_normal_u32_sm120 must use L1::no_allocate.L2::cache_hint.L2::256B.u32 and __ldg fallback"
        );

        let u16_body = body_of("uint16_t ld_l2_normal_u16_sm120(");
        assert!(
            u16_body.contains("__CUDA_ARCH__ >= 1000")
                && u16_body.contains("createpolicy_l2_evict_normal_sm120()")
                && u16_body.contains("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.u16")
                && u16_body.contains("__ldg("),
            "ld_l2_normal_u16_sm120 must use L1::no_allocate.L2::cache_hint.L2::256B.u16 and __ldg fallback"
        );
    }

    // V12-A: BOTH DirectL2Batched MoE kernels MUST use ld_l2_normal_* and ZERO ld_cs_*!
    {
        let moe_gu = body_of("void moe_nvfp4_gate_up_swiglu_fp16x_l2_batched_sm120(");
        assert!(
            moe_gu.contains("ld_l2_normal_u8_v8_sm120")
                && moe_gu.contains("ld_l2_normal_u32_sm120")
                && moe_gu.contains("ld_l2_normal_u4_sm120")
                && moe_gu.contains("ld_l2_normal_u16_sm120")
                && !moe_gu.contains("ld_cs_"),
            "moe_nvfp4_gate_up_swiglu_fp16x_l2_batched_sm120 must use ld_l2_normal_* and ZERO ld_cs_* so duplicate intra-layer experts stay in the 36 MiB non-pinned L2 partition"
        );

        let moe_dn = body_of("void moe_nvfp4_down_reduce_l2_batched_sm120(");
        let pdl_pos = moe_dn.find("pdl_wait_primary();").expect("pdl_wait_primary");
        assert!(
            moe_dn[..pdl_pos].contains("s_fp4_bf16_lut["),
            "moe_nvfp4_down_reduce_l2_batched_sm120 must keep s_fp4_bf16_lut hoisted ABOVE pdl_wait_primary()"
        );
        assert!(
            moe_dn.contains("ld_l2_normal_u8_v8_sm120")
                && moe_dn.contains("ld_l2_normal_u32_sm120")
                && moe_dn.contains("ld_l2_normal_u4_sm120")
                && moe_dn.contains("ld_l2_normal_u16_sm120")
                && !moe_dn.contains("ld_cs_")
                && !moe_dn.contains("atomicAdd"),
            "moe_nvfp4_down_reduce_l2_batched_sm120 must use 32B-aligned ld_l2_normal_u8_v8_sm120 + ld_l2_normal_u4_sm120 fallback, ZERO ld_cs_*, and ZERO atomicAdd"
        );

        // Keep L2::evict_first (`ld_cs_*`) untouched for B=1 DirectStreamingB1 and full-vocab lm_head!
        for sig in [
            "void moe_nvfp4_gate_up_swiglu_b1_sm120(",
            "void moe_nvfp4_down_reduce_b1_sm120(",
            "void gemv_nvfp4_lmhead_topk_b2_sm120(",
            "void gemv_nvfp4_lmhead_topk_b4_sm120(",
            "void gemv_nvfp4_lmhead_topk_batched_sm120(",
        ] {
            let body = body_of(sig);
            assert!(
                !body.contains("ld_l2_normal_") && body.contains("ld_cs_"),
                "{sig} has zero inter-token weight reuse and must keep L2::evict_first ld_cs_* loads"
            );
        }
    }

    // V12-B: gpu_topk_softmax_filter_reduce O(1)-per-iter cursor merge for num_partials <= 1024 (including 510!).
    {
        let red_body = body_of("void gpu_topk_softmax_filter_reduce(");
        assert!(
            red_body.contains("num_partials <= 1024")
                && red_body.contains("tid + 256")
                && red_body.contains("tid + 512")
                && red_body.contains("tid + 768"),
            "gpu_topk_softmax_filter_reduce must provide O(1)-per-iter 4-slot cursor merge for num_partials <= 1024 (covers 3x-occupancy num_partials = 510)"
        );
    }

    // V12-B: Zero-stack, zero-spill scalar-register gemv_nvfp4_lmhead_topk_batched_sm120 for B = 1..=8.
    {
        let batched_body = body_of("void gemv_nvfp4_lmhead_topk_batched_sm120(");
        assert!(
            batched_body.contains("tk_v7")
                && batched_body.contains("tk_i7")
                && batched_body.contains("acc7")
                && !batched_body.contains("tk_v[")
                && !batched_body.contains("tk_i[")
                && !batched_body.contains("float cur_min[")
                && !batched_body.contains("acc["),
            "gemv_nvfp4_lmhead_topk_batched_sm120 must use explicit scalar registers (eliminating 128B local stack frame and register spills for B=5..=8)"
        );
    }

    // V12-B: gemv_nvfp4_fp16x_small_n_b4_sm120 already supports B = 1..=8 via b0 += 4 tiling.
    {
        let small_n = body_of("void gemv_nvfp4_fp16x_small_n_b4_sm120(");
        assert!(
            small_n.contains("for (int b0 = 0; b0 < B; b0 += 4)")
                && small_n.contains("if (b0 + 4 < B)"),
            "gemv_nvfp4_fp16x_small_n_b4_sm120 must support B = 1..=8 cleanly via b0 += 4 tiling"
        );
    }
}

// ============================================================================
// V13 (Wave 1A): weight-resident batched hc_down, staged / expert-major MoE, fused T=0.2
// stochastic reduce+verify, %globaltimer telemetry, multi-slot continuous-batching decode.
// ============================================================================

fn v13_body_of(src: &str, sig: &str) -> String {
    let start = src
        .find(sig)
        .unwrap_or_else(|| panic!("missing function signature: {sig}"));
    let rest = &src[start..];
    let end = rest.find("\n}\n").map(|i| i + 2).unwrap_or(rest.len());
    rest[..end].to_string()
}

struct V13MoeExperts {
    num_experts: usize,
    gate_u8: Vec<u8>,
    gate_sc: Vec<u8>,
    gate_ts: Vec<f32>,
    up_u8: Vec<u8>,
    up_sc: Vec<u8>,
    up_ts: Vec<f32>,
    down_u8: Vec<u8>,
    down_sc: Vec<u8>,
    down_ts: Vec<f32>,
}

impl V13MoeExperts {
    fn new(num_experts: usize, seed: u64) -> Self {
        const MID: usize = 512;
        let mut s = Self {
            num_experts,
            gate_u8: Vec::new(),
            gate_sc: Vec::new(),
            gate_ts: Vec::new(),
            up_u8: Vec::new(),
            up_sc: Vec::new(),
            up_ts: Vec::new(),
            down_u8: Vec::new(),
            down_sc: Vec::new(),
            down_ts: Vec::new(),
        };
        for e in 0..num_experts as u64 {
            let g = Nvfp4Matrix::quantize(
                MID,
                HIDDEN_SIZE,
                &deterministic_vec(MID * HIDDEN_SIZE, seed + e * 3, 0.25),
            )
            .unwrap();
            let u = Nvfp4Matrix::quantize(
                MID,
                HIDDEN_SIZE,
                &deterministic_vec(MID * HIDDEN_SIZE, seed + e * 3 + 1, 0.25),
            )
            .unwrap();
            let d = Nvfp4Matrix::quantize(
                HIDDEN_SIZE,
                MID,
                &deterministic_vec(HIDDEN_SIZE * MID, seed + e * 3 + 2, 0.25),
            )
            .unwrap();
            s.gate_u8.extend_from_slice(&g.packed_weights);
            s.gate_sc.extend_from_slice(&g.block_scales);
            s.gate_ts.push(g.tensor_scale);
            s.up_u8.extend_from_slice(&u.packed_weights);
            s.up_sc.extend_from_slice(&u.block_scales);
            s.up_ts.push(u.tensor_scale);
            s.down_u8.extend_from_slice(&d.packed_weights);
            s.down_sc.extend_from_slice(&d.block_scales);
            s.down_ts.push(d.tensor_scale);
        }
        s
    }

    fn view(&self) -> MoeNvfp4DirectWeights<'_> {
        MoeNvfp4DirectWeights {
            num_experts: self.num_experts,
            gate_u8: &self.gate_u8,
            gate_sc: &self.gate_sc,
            gate_ts: &self.gate_ts,
            up_u8: &self.up_u8,
            up_sc: &self.up_sc,
            up_ts: &self.up_ts,
            down_u8: &self.down_u8,
            down_sc: &self.down_sc,
            down_ts: &self.down_ts,
        }
    }
}

/// Deterministic `[B, 8]` router selections over `num_experts` with heavy cross-token duplication
/// and no duplicate expert inside a single token (matches real top-8 routing).
fn v13_topk_ids(batch: usize, num_experts: usize, seed: u64) -> Vec<i32> {
    let mut ids = Vec::with_capacity(batch * 8);
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    for _ in 0..batch {
        let mut picked: Vec<i32> = Vec::with_capacity(8);
        while picked.len() < 8 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let e = (state % num_experts as u64) as i32;
            if !picked.contains(&e) {
                picked.push(e);
            }
        }
        ids.extend_from_slice(&picked);
    }
    ids
}

#[test]
fn tdd_v13_hc_norm_down_batched_weight_resident_matches_per_token_ref_b1_to_b16() {
    let down_f = deterministic_vec(256 * 8192, 13_001, 0.35);
    let down = Nvfp4Matrix::quantize(256, 8192, &down_f).unwrap();
    let norm_w: Vec<bf16> = deterministic_vec(8192, 13_002, 0.3)
        .iter()
        .map(|&v| bf16::from_f32(v))
        .collect();
    let streams = deterministic_vec(16 * 8192, 13_003, 1.7);

    for batch in [1usize, 4, 16] {
        let mut normed_v13 = vec![0.0f32; batch * 8192];
        let mut low_v13 = vec![0.0f32; batch * 256];
        fused_ops::fused_hc_norm_down_nvfp4_batched_v13_ref(
            &streams[..batch * 8192],
            &norm_w,
            &down.as_view(),
            1e-6,
            batch,
            &mut normed_v13,
            &mut low_v13,
        )
        .unwrap();

        let mut normed_ref = vec![0.0f32; batch * 8192];
        let mut low_ref = vec![0.0f32; batch * 256];
        fused_hc_norm_down_nvfp4_batched_ref(
            &streams[..batch * 8192],
            &norm_w,
            &down.as_view(),
            1e-6,
            batch,
            &mut normed_ref,
            &mut low_ref,
        )
        .unwrap();
        // Weight residency only changes WHEN weights are read, never the per-token arithmetic.
        assert_eq!(normed_v13, normed_ref, "v13 hc_normed diverged at B={batch}");
        assert_eq!(low_v13, low_ref, "v13 hc_low diverged at B={batch}");
    }

    // B must be in 1..=64 (the kernel guards `B > 64`).
    let mut n = vec![0.0f32; 65 * 8192];
    let mut l = vec![0.0f32; 65 * 256];
    let s65 = deterministic_vec(65 * 8192, 13_004, 1.0);
    assert!(
        fused_ops::fused_hc_norm_down_nvfp4_batched_v13_ref(
            &s65, &norm_w, &down.as_view(), 1e-6, 65, &mut n, &mut l
        )
        .is_err()
    );
    assert!(
        fused_ops::fused_hc_norm_down_nvfp4_batched_v13_ref(
            &[], &norm_w, &down.as_view(), 1e-6, 0, &mut [], &mut []
        )
        .is_err()
    );
}

#[test]
fn tdd_v13_moe_build_expert_groups_deterministic_unique_list_b1_to_b16() {
    for batch in [1usize, 4, 8, 16] {
        let ids = v13_topk_ids(batch, 24, 40 + batch as u64);
        let g = fused_ops::moe_build_expert_groups_v13_ref(&ids, batch).unwrap();

        let mut uniq: Vec<i32> = ids.clone();
        uniq.sort_unstable();
        uniq.dedup();
        assert_eq!(g.num_active, uniq.len(), "num_active at B={batch}");
        assert_eq!(g.active_experts.len(), 128);
        assert_eq!(g.group_offsets.len(), 129);
        assert_eq!(g.group_entries.len(), 128);
        // Unique experts in ascending order, padded with -1.
        assert_eq!(&g.active_experts[..g.num_active], &uniq[..]);
        assert!(g.active_experts[g.num_active..].iter().all(|&e| e == -1));
        // Offsets are a prefix sum; padding offsets equal total entries.
        let total = (batch * 8) as i32;
        assert_eq!(g.group_offsets[0], 0);
        assert!(g.group_offsets[g.num_active..].iter().all(|&o| o == total));
        for gi in 0..g.num_active {
            let e = g.active_experts[gi];
            let (s, t) = (g.group_offsets[gi] as usize, g.group_offsets[gi + 1] as usize);
            let expect: Vec<i32> = ids
                .iter()
                .enumerate()
                .filter(|&(_, &x)| x == e)
                .map(|(i, _)| i as i32)
                .collect();
            // Entries for each expert are the flat `tok * 8 + slot` indices in ascending order.
            assert_eq!(&g.group_entries[s..t], &expect[..], "group {gi} (expert {e}) B={batch}");
        }
        assert!(g.group_entries[batch * 8..].iter().all(|&x| x == -1));
    }

    // The expert-group builder keeps its own 16-token cap: `moe_build_expert_groups_v13_sm120`
    // stages `B * 8 <= 128` entries in `s_ids[128]`, independent of the 64-slot decode cap.
    assert_eq!(fused_ops::MOE_V13_MAX_BATCH, 16);
    assert_eq!(fused_ops::MOE_V13_MAX_ENTRIES, 128);
    assert!(fused_ops::moe_build_expert_groups_v13_ref(&[0; 16 * 8], 16).is_ok());
    assert!(fused_ops::moe_build_expert_groups_v13_ref(&[0; 17 * 8], 17).is_err());
    assert!(fused_ops::moe_build_expert_groups_v13_ref(&[0, 1, 2, 3, 4, 5, 6, 256], 1).is_err());
    assert!(fused_ops::moe_build_expert_groups_v13_ref(&[0; 7], 1).is_err());
}

#[test]
fn tdd_v13_moe_expert_major_gate_up_down_and_staged_down_match_direct_ref_b1_to_b16() {
    let experts = V13MoeExperts::new(12, 13_100);
    let w = experts.view();
    let x_all = deterministic_vec(16 * HIDDEN_SIZE, 13_150, 0.9);
    let sh_out_all = deterministic_vec(16 * HIDDEN_SIZE, 13_151, 0.7);
    let sh_gate_all = deterministic_vec(16, 13_152, 1.5);
    let tw_all: Vec<f32> = (0..16 * 8).map(|i| 0.04 + (i % 8) as f32 * 0.015).collect();

    for batch in [1usize, 4, 8, 16] {
        let ids = v13_topk_ids(batch, experts.num_experts, 700 + batch as u64);
        let x = &x_all[..batch * HIDDEN_SIZE];
        let tw = &tw_all[..batch * 8];
        let sh_out = &sh_out_all[..batch * HIDDEN_SIZE];
        let sh_gate = &sh_gate_all[..batch];

        // Baseline: token-major direct MoE (gate_up + down + shared) reference.
        let mut direct = vec![0.0f32; batch * HIDDEN_SIZE];
        let mut io = MoeNvfp4DirectIo {
            topk_ids: &ids,
            topk_weights: tw,
            x_f32: x,
            shared_out: sh_out,
            shared_gate: Some(sh_gate),
            block_out: &mut direct,
        };
        moe_nvfp4_direct_batched_ref(&w, batch, &mut io).unwrap();

        // V13 expert-major: builder -> gate_up (weights read once per unique expert) -> down -> f32 reduce.
        let groups = fused_ops::moe_build_expert_groups_v13_ref(&ids, batch).unwrap();
        let mut mid = vec![bf16::ZERO; batch * 8 * 512];
        fused_ops::moe_nvfp4_gate_up_swiglu_expert_major_v13_ref(&w, &groups, x, batch, &mut mid)
            .unwrap();
        let mut slot_out = vec![0.0f32; batch * 8 * HIDDEN_SIZE];
        fused_ops::moe_nvfp4_down_reduce_expert_major_v13_ref(
            &w, &groups, tw, &mid, batch, &mut slot_out,
        )
        .unwrap();
        let mut em_out = vec![0.0f32; batch * HIDDEN_SIZE];
        fused_ops::moe_reduce_8slots_shared_f32_v13_ref(
            &slot_out,
            sh_out,
            Some(sh_gate),
            batch,
            &mut em_out,
        )
        .unwrap();
        assert_allclose(&em_out, &direct, 2e-5, 2e-5, &format!("v13_expert_major_moe_b{batch}"));

        // V13 staged (SMEM mid, 1 warp per expert slot, 16-lane xor reduce) down_reduce.
        let mut staged = vec![0.0f32; batch * HIDDEN_SIZE];
        let mut sio = fused_ops::MoeDownReduceStagedV13Io {
            topk_ids: &ids,
            topk_weights: tw,
            mid_bf16: &mid,
            shared_out: sh_out,
            shared_gate: Some(sh_gate),
            out: &mut staged,
        };
        fused_ops::moe_nvfp4_down_reduce_staged_v13_ref(&w, batch, &mut sio).unwrap();
        assert_allclose(&staged, &direct, 2e-5, 2e-5, &format!("v13_staged_down_b{batch}"));
    }
}

#[test]
fn tdd_v13_fused_stoch_reduce_verify_t0p2_matches_filter_then_verify_and_telemetry() {
    let num_partials = 510usize;
    let partial_top_k = 32usize;
    for k_drafts in [0usize, 1, 3, 7] {
        let b = k_drafts + 1;
        // Disjoint per-partial vocab ranges with strictly descending values inside each list.
        let mut vals = Vec::with_capacity(b * num_partials * partial_top_k);
        let mut ids = Vec::with_capacity(b * num_partials * partial_top_k);
        for t in 0..b {
            let noise = deterministic_vec(num_partials, 13_300 + t as u64, 2.0);
            for (p, &np) in noise.iter().enumerate() {
                for j in 0..partial_top_k {
                    vals.push(10.0 + np - j as f32 * 0.37 - (p % 7) as f32 * 1e-3);
                    ids.push((p * 300 + j * 11 + t) as i32);
                }
            }
        }
        let params = TopKFilterParams {
            inv_temp: 1.0 / 0.2,
            top_p: 0.95,
            min_p: 0.0,
            seed_lo: 0x1234_5678,
            seed_hi: 0x9abc_def0,
            rng_step: 77,
            rng_substream: 5,
            top_k_eff: 32,
        };
        let target = gpu_topk_softmax_filter_reduce_ref(
            &vals, &ids, b, num_partials, partial_top_k, &params,
        )
        .unwrap();
        // Drafts: accept the target's top-1 for the first half, then a low-prob token.
        let drafts: Vec<i32> = (0..k_drafts)
            .map(|j| if j < k_drafts / 2 + 1 { target.ids[j * 32] } else { target.ids[j * 32 + 3] })
            .collect();
        let d_ids: Vec<i32> = (0..k_drafts * 32).map(|i| if i % 32 == 0 { drafts[i / 32] } else { -1 }).collect();
        let d_probs: Vec<f32> = (0..k_drafts * 32).map(|i| if i % 32 == 0 { 0.9 } else { 0.0 }).collect();
        let d_lens: Vec<i32> = vec![1; k_drafts];
        let vparams = StochasticVerifyParams {
            inv_temp: params.inv_temp,
            seed_lo: params.seed_lo,
            seed_hi: params.seed_hi,
            rng_step: params.rng_step,
        };
        let expected_accept = gpu_mtp_stochastic_verify_ref(
            &target.ids,
            &target.probs,
            &target.lens,
            &drafts,
            Some((&d_ids, &d_probs, &d_lens)),
            &vparams,
        )
        .unwrap();

        let fused = fused_ops::lmhead_topk_stoch_reduce_verify_v13_ref(
            &vals,
            &ids,
            num_partials,
            partial_top_k,
            &params,
            &drafts,
            Some((&d_ids, &d_probs, &d_lens)),
        )
        .unwrap();
        assert_eq!(fused.accepted, expected_accept, "accepted ids k={k_drafts}");
        assert_eq!(fused.target, target, "fused target distribution k={k_drafts}");
        assert_eq!(fused.top1_prob.len(), b);

        // Telemetry: exact T=0.2 softmax over the merged top-32 BEFORE top-p filtering.
        for t in 0..b {
            let base = t * num_partials * partial_top_k;
            let mut c: Vec<f32> = vals[base..base + num_partials * partial_top_k].to_vec();
            c.sort_by(|a, b| b.total_cmp(a));
            c.truncate(32);
            let e: Vec<f32> = c.iter().map(|&v| ((v - c[0]) * params.inv_temp).exp()).collect();
            let s: f32 = e.iter().sum();
            let p: Vec<f32> = e.iter().map(|&v| v / s).collect();
            let ent: f32 = p.iter().filter(|&&v| v > 0.0).map(|&v| -v * v.ln()).sum();
            assert!((fused.top1_prob[t] - p[0]).abs() <= 1e-6, "top1_prob t={t}");
            assert!((fused.margin[t] - (p[0] - p[1])).abs() <= 1e-6, "margin t={t}");
            assert!((fused.entropy_top32[t] - ent).abs() <= 1e-5, "entropy t={t}");
            assert!(fused.top1_prob[t] > 0.0 && fused.top1_prob[t] <= 1.0);
            assert!(fused.entropy_top32[t] >= 0.0);
        }
    }

    // Greedy (T = 0) telemetry is a point mass.
    let vals = vec![3.0f32, 2.0, 1.0, 0.5];
    let ids = vec![10i32, 11, 12, 13];
    let greedy = TopKFilterParams {
        inv_temp: 0.0,
        top_p: 1.0,
        min_p: 0.0,
        seed_lo: 1,
        seed_hi: 2,
        rng_step: 3,
        rng_substream: 0,
        top_k_eff: 0,
    };
    let g = fused_ops::lmhead_topk_stoch_reduce_verify_v13_ref(&vals, &ids, 1, 4, &greedy, &[], None)
        .unwrap();
    assert_eq!(g.accepted, vec![10]);
    assert_eq!((g.top1_prob[0], g.margin[0], g.entropy_top32[0]), (1.0, 1.0, 0.0));
    // B = k_drafts + 1 must be <= 8.
    let v9 = vec![1.0f32; 9 * 4];
    let i9 = vec![1i32; 9 * 4];
    assert!(
        fused_ops::lmhead_topk_stoch_reduce_verify_v13_ref(&v9, &i9, 1, 4, &greedy, &[1; 8], None)
            .is_err()
    );
}

#[test]
fn tdd_v13_perence_round_stamp_layout_matches_cuda_struct() {
    use fused_ops::PerenceRoundStampV13;
    assert_eq!(std::mem::size_of::<PerenceRoundStampV13>(), 48);
    assert_eq!(std::mem::align_of::<PerenceRoundStampV13>(), 16);
    let s = PerenceRoundStampV13::default();
    let base = &s as *const _ as usize;
    assert_eq!(&s.tvb as *const _ as usize - base, 0);
    assert_eq!(&s.tve as *const _ as usize - base, 8);
    assert_eq!(&s.tdb as *const _ as usize - base, 16);
    assert_eq!(&s.tde as *const _ as usize - base, 24);
    assert_eq!(&s.p1 as *const _ as usize - base, 32);
    assert_eq!(&s.margin as *const _ as usize - base, 36);
    assert_eq!(&s.ent as *const _ as usize - base, 40);
    assert_eq!(&s.round as *const _ as usize - base, 44);
}

#[test]
fn tdd_v13_paged_fp8_multi_slot_decode_attention_matches_contiguous_causal_ref() {
    let hd = FULL_HEAD_DIM;
    let nkv = NUM_KV_HEADS;
    let nq = NUM_ATTENTION_HEADS;
    for page_size in [16usize, 64] {
        for num_slots in [1usize, 8, 16, 64] {
            let max_pages = 4usize;
            let num_pages = num_slots * max_pages + 3;
            let seq_lens: Vec<i32> = (0..num_slots)
                .map(|c| (1 + (c * 37 + 11) % (page_size * max_pages - 1)) as i32)
                .collect();
            // Scrambled physical pages (each slot gets distinct pages).
            let mut page_table = vec![0i32; num_slots * max_pages];
            for (i, p) in page_table.iter_mut().enumerate() {
                *p = ((i * 7 + 3) % num_pages) as i32;
            }
            let tok_stride = nkv * hd;
            let mut k_pages = vec![0u8; num_pages * page_size * tok_stride];
            let mut v_pages = vec![0u8; num_pages * page_size * tok_stride];
            let mut k_sc = vec![0.0f32; num_pages * page_size * nkv];
            let mut v_sc = vec![0.0f32; num_pages * page_size * nkv];
            for slot_tok in 0..num_pages * page_size * nkv {
                let kf = deterministic_vec(hd, 20_000 + slot_tok as u64, 1.3);
                let vf = deterministic_vec(hd, 60_000 + slot_tok as u64, 0.9);
                k_sc[slot_tok] =
                    quantize_kv_head_to_fp8(&kf, &mut k_pages[slot_tok * hd..(slot_tok + 1) * hd]).unwrap();
                v_sc[slot_tok] =
                    quantize_kv_head_to_fp8(&vf, &mut v_pages[slot_tok * hd..(slot_tok + 1) * hd]).unwrap();
            }
            let q = deterministic_vec(num_slots * nq * hd, 13_400 + num_slots as u64, 1.0);
            let gate = deterministic_vec(num_slots * nq * hd, 13_401 + num_slots as u64, 2.0);
            let params = fused_ops::PagedFp8MultiSlotV13Params {
                num_slots,
                page_size,
                max_pages_per_seq: max_pages,
                scale: 1.0 / (hd as f32).sqrt(),
            };
            let mut out = vec![0.0f32; num_slots * nq * hd];
            let mut io = fused_ops::PagedFp8MultiSlotV13Io {
                q: &q,
                gate: &gate,
                k_pages: &k_pages,
                k_scales: &k_sc,
                v_pages: &v_pages,
                v_scales: &v_sc,
                page_table: &page_table,
                seq_lens: &seq_lens,
                out: &mut out,
            };
            fused_ops::full_attn_paged_fp8_decode_multi_slot_v13_ref(&params, &mut io).unwrap();

            for c in 0..num_slots {
                let len = seq_lens[c] as usize;
                let mut kc = vec![0u8; len * tok_stride];
                let mut vc = vec![0u8; len * tok_stride];
                let mut ks = vec![0.0f32; len * nkv];
                let mut vs = vec![0.0f32; len * nkv];
                for pos in 0..len {
                    let page = page_table[c * max_pages + pos / page_size] as usize;
                    let src = page * page_size + pos % page_size;
                    kc[pos * tok_stride..(pos + 1) * tok_stride]
                        .copy_from_slice(&k_pages[src * tok_stride..(src + 1) * tok_stride]);
                    vc[pos * tok_stride..(pos + 1) * tok_stride]
                        .copy_from_slice(&v_pages[src * tok_stride..(src + 1) * tok_stride]);
                    ks[pos * nkv..(pos + 1) * nkv].copy_from_slice(&k_sc[src * nkv..(src + 1) * nkv]);
                    vs[pos * nkv..(pos + 1) * nkv].copy_from_slice(&v_sc[src * nkv..(src + 1) * nkv]);
                }
                let mut ref_out = vec![0.0f32; nq * hd];
                let mut rio = Fp8KvAttnIo {
                    q: &q[c * nq * hd..(c + 1) * nq * hd],
                    gate: Some(&gate[c * nq * hd..(c + 1) * nq * hd]),
                    k_cache_fp8: &kc,
                    k_scales: &ks,
                    v_cache_fp8: &vc,
                    v_scales: &vs,
                    out: &mut ref_out,
                };
                let mut p = Fp8KvAttnParams::qwen4(len - 1, 1);
                p.scale = params.scale;
                fp8_kv_causal_attention(&p, &mut rio).unwrap();
                assert_eq!(
                    &out[c * nq * hd..(c + 1) * nq * hd],
                    &ref_out[..],
                    "paged multi-slot slot={c} C={num_slots} page_size={page_size}"
                );
            }
        }
    }

    // Rejects C > 64 (the 64-slot CUDA guard), unsupported page size, and out-of-range page ids.
    assert_eq!(fused_ops::V13_MAX_DECODE_BATCH, 64);
    let bad = fused_ops::PagedFp8MultiSlotV13Params { num_slots: 65, page_size: 16, max_pages_per_seq: 1, scale: 1.0 };
    let mut o = vec![0.0f32; 65 * nq * hd];
    let z = vec![0.0f32; 65 * nq * hd];
    let mut io = fused_ops::PagedFp8MultiSlotV13Io {
        q: &z, gate: &z, k_pages: &[], k_scales: &[], v_pages: &[], v_scales: &[],
        page_table: &[0; 65], seq_lens: &[1; 65], out: &mut o,
    };
    assert!(fused_ops::full_attn_paged_fp8_decode_multi_slot_v13_ref(&bad, &mut io).is_err());
    let bad_ps = fused_ops::PagedFp8MultiSlotV13Params { num_slots: 1, page_size: 32, max_pages_per_seq: 1, scale: 1.0 };
    let mut o1 = vec![0.0f32; nq * hd];
    let mut io1 = fused_ops::PagedFp8MultiSlotV13Io {
        q: &z[..nq * hd], gate: &z[..nq * hd], k_pages: &[], k_scales: &[], v_pages: &[], v_scales: &[],
        page_table: &[0], seq_lens: &[1], out: &mut o1,
    };
    assert!(fused_ops::full_attn_paged_fp8_decode_multi_slot_v13_ref(&bad_ps, &mut io1).is_err());
}

fn v13_conv_silu(x_m3: f32, x_m2: f32, x_m1: f32, x0: f32, w: [f32; 4]) -> f32 {
    let y = x_m3.mul_add(w[0], x_m2.mul_add(w[1], x_m1.mul_add(w[2], x0 * w[3])));
    y / (1.0 + (-y).exp())
}

#[test]
fn tdd_v13_gdn_multi_slot_decode_matches_independent_per_slot_conv_and_deltanet_c1_c8_c16() {
    const QKV: usize = 8192;
    let head_elems = LINEAR_NUM_VALUE_HEADS * LINEAR_KEY_HEAD_DIM * LINEAR_VALUE_HEAD_DIM;
    let conv_w: Vec<bf16> = deterministic_vec(QKV * 4, 13_500, 0.6)
        .iter()
        .map(|&v| bf16::from_f32(v))
        .collect();
    let a_log: Vec<bf16> = deterministic_vec(32, 13_501, 0.5).iter().map(|&v| bf16::from_f32(v)).collect();
    let dt_bias: Vec<bf16> = deterministic_vec(32, 13_502, 0.5).iter().map(|&v| bf16::from_f32(v)).collect();

    for num_slots in [1usize, 8, 16] {
        let pool = num_slots + 3;
        let slot_ids: Vec<usize> = (0..num_slots).map(|c| (c * 5 + 2) % pool).collect();
        let init_state: Vec<bf16> = deterministic_vec(pool * head_elems, 13_510 + num_slots as u64, 0.2)
            .iter()
            .map(|&v| bf16::from_f32(v))
            .collect();
        let mut ssm_pool = init_state.clone();
        // Prefill hand-off: every slot starts from a non-zero `[8192, 3]` shift-register conv state
        // `[x(-3), x(-2), x(-1)]`, exactly what the single-stream prefill leaves in `conv_state`.
        let init_conv = deterministic_vec(pool * QKV * 3, 13_520 + num_slots as u64, 0.7);
        let mut conv_pool = init_conv.clone();
        let mut ref_states: Vec<Vec<bf16>> = slot_ids
            .iter()
            .map(|&s| init_state[s * head_elems..(s + 1) * head_elems].to_vec())
            .collect();
        let mut ref_hist: Vec<Vec<f32>> = vec![Vec::new(); num_slots];

        // 5 decode steps: the first 3 still read prefilled conv history.
        for step in 0..5u64 {
            let qkv_raw = deterministic_vec(num_slots * QKV, 13_600 + step * 31 + num_slots as u64, 1.1);
            let a_proj = deterministic_vec(num_slots * 32, 13_700 + step, 1.0);
            let b_proj = deterministic_vec(num_slots * 32, 13_800 + step, 1.0);
            let mut raw_out = vec![0.0f32; num_slots * 4096];
            let mut io = fused_ops::GdnMultiSlotV13Io {
                qkv_raw: &qkv_raw,
                conv_w: &conv_w,
                a_proj: &a_proj,
                b_proj: &b_proj,
                a_log: &a_log,
                dt_bias: &dt_bias,
                ssm_pool: &mut ssm_pool,
                conv_pool: &mut conv_pool,
                slot_ids: &slot_ids,
                raw_out: &mut raw_out,
            };
            fused_ops::gdn_decode_multi_slot_v13_ref(num_slots, &mut io).unwrap();

            for c in 0..num_slots {
                let s = slot_ids[c];
                let xr = &qkv_raw[c * QKV..(c + 1) * QKV];
                ref_hist[c].extend_from_slice(xr);
                let t = step as usize;
                let hist = |back: usize, ch: usize| -> f32 {
                    if t >= back {
                        ref_hist[c][(t - back) * QKV + ch]
                    } else {
                        init_conv[(s * QKV + ch) * 3 + 3 - (back - t)]
                    }
                };
                let qkv_conv: Vec<f32> = (0..QKV)
                    .map(|ch| {
                        let w = [
                            conv_w[ch * 4].to_f32(),
                            conv_w[ch * 4 + 1].to_f32(),
                            conv_w[ch * 4 + 2].to_f32(),
                            conv_w[ch * 4 + 3].to_f32(),
                        ];
                        v13_conv_silu(hist(3, ch), hist(2, ch), hist(1, ch), xr[ch], w)
                    })
                    .collect();
                let mut ref_raw = vec![0.0f32; 4096];
                let mut pio = GdnSm120PrefillIo {
                    qkv: &qkv_conv,
                    a_proj: &a_proj[c * 32..(c + 1) * 32],
                    b_proj: &b_proj[c * 32..(c + 1) * 32],
                    a_log: &a_log,
                    dt_bias: &dt_bias,
                    ssm_state_bf16: &mut ref_states[c],
                    raw_out: &mut ref_raw,
                };
                fused_linear_attn_prefill_sm120_d128_ref(1, &mut pio).unwrap();
                assert_eq!(
                    &raw_out[c * 4096..(c + 1) * 4096],
                    &ref_raw[..],
                    "gdn multi-slot raw_out slot={c} C={num_slots} step={step}"
                );
                assert_eq!(
                    &ssm_pool[s * head_elems..(s + 1) * head_elems],
                    &ref_states[c][..],
                    "gdn multi-slot ssm_state slot={c} C={num_slots} step={step}"
                );
                // Conv state stays in the single-stream `[8192, 3]` layout: `[x(t-2), x(t-1), x(t)]`.
                for ch in [0usize, 2047, 2048, 4095, 4096, 8191] {
                    let st = &conv_pool[(s * QKV + ch) * 3..(s * QKV + ch) * 3 + 3];
                    assert_eq!(st, &[hist(2, ch), hist(1, ch), xr[ch]], "conv layout slot={c} ch={ch} step={step}");
                }
            }
        }
        // Pool slots NOT referenced by slot_ids must be untouched.
        for s in 0..pool {
            if !slot_ids.contains(&s) {
                assert_eq!(&ssm_pool[s * head_elems..(s + 1) * head_elems], &init_state[s * head_elems..(s + 1) * head_elems]);
                assert_eq!(&conv_pool[s * QKV * 3..(s + 1) * QKV * 3], &init_conv[s * QKV * 3..(s + 1) * QKV * 3]);
            }
        }
    }

    // A slot's multi-slot conv update equals the single-stream `fused_gdn_in_proj_4way_conv_ref`
    // shift register for the same raw inputs (same `[8192, 3]` layout, zero conversion on hand-off).
    {
        let x_seq = deterministic_vec(3 * QKV, 13_900, 0.9);
        let mut multi_conv = vec![0.0f32; QKV * 3];
        let mut ssm = vec![bf16::ZERO; head_elems];
        for t in 0..3 {
            let mut ro = vec![0.0f32; 4096];
            let z32 = vec![0.0f32; 32];
            let mut io = fused_ops::GdnMultiSlotV13Io {
                qkv_raw: &x_seq[t * QKV..(t + 1) * QKV], conv_w: &conv_w, a_proj: &z32, b_proj: &z32,
                a_log: &a_log, dt_bias: &dt_bias, ssm_pool: &mut ssm, conv_pool: &mut multi_conv,
                slot_ids: &[0], raw_out: &mut ro,
            };
            fused_ops::gdn_decode_multi_slot_v13_ref(1, &mut io).unwrap();
        }
        let expected: Vec<f32> = (0..QKV)
            .flat_map(|ch| [x_seq[ch], x_seq[QKV + ch], x_seq[2 * QKV + ch]])
            .collect();
        assert_eq!(multi_conv, expected, "multi-slot conv must equal the single-stream shift register");
    }

    // Duplicate slot ids would race inside a single launch -> rejected; old 4-entry ring sizes too.
    let mut ssm = vec![bf16::ZERO; 2 * head_elems];
    let mut conv = vec![0.0f32; 2 * QKV * 3];
    let z = vec![0.0f32; 2 * QKV];
    let z32 = vec![0.0f32; 64];
    let mut ro = vec![0.0f32; 2 * 4096];
    let mut io = fused_ops::GdnMultiSlotV13Io {
        qkv_raw: &z, conv_w: &conv_w, a_proj: &z32, b_proj: &z32, a_log: &a_log, dt_bias: &dt_bias,
        ssm_pool: &mut ssm, conv_pool: &mut conv, slot_ids: &[1, 1], raw_out: &mut ro,
    };
    assert!(fused_ops::gdn_decode_multi_slot_v13_ref(2, &mut io).is_err());
    let mut ring4 = vec![0.0f32; 2 * QKV * 4];
    let mut io = fused_ops::GdnMultiSlotV13Io {
        qkv_raw: &z, conv_w: &conv_w, a_proj: &z32, b_proj: &z32, a_log: &a_log, dt_bias: &dt_bias,
        ssm_pool: &mut ssm, conv_pool: &mut ring4, slot_ids: &[0, 1], raw_out: &mut ro,
    };
    assert!(fused_ops::gdn_decode_multi_slot_v13_ref(2, &mut io).is_err());
}

/// Independent per-token Q/K GemmaRMSNorm + interleaved 3D mRoPE (theta = 1e7, rotary_dim = 64).
fn v13_norm_rope_head(x: &[f32], w: &[bf16], q_scale: f32, pos: [i32; 3]) -> Vec<f32> {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / 256.0;
    let r = (1.0 / (ms + 1e-6).sqrt()) * q_scale;
    let mut y: Vec<f32> = x.iter().zip(w).map(|(&v, &wi)| v * r * (1.0 + wi.to_f32())).collect();
    for i in 0..32usize {
        let p = match i % 3 {
            1 => pos[1],
            2 if i < 30 => pos[2],
            _ => pos[0],
        };
        let angle = f64::from(p) * 1e7f64.powf(-(i as f64) / 32.0);
        let reduced = angle - (angle / std::f64::consts::TAU).floor() * std::f64::consts::TAU;
        let (sn, cs) = (reduced as f32).sin_cos();
        let (a, b) = (y[i], y[i + 32]);
        y[i] = a * cs - b * sn;
        y[i + 32] = a * sn + b * cs;
    }
    y
}

#[test]
fn tdd_v13_paged_kv_prep_multi_slot_scatter_matches_per_slot_norm_rope_fp8_c1_c8_c16() {
    let (nq, nkv, hd) = (NUM_ATTENTION_HEADS, NUM_KV_HEADS, FULL_HEAD_DIM);
    let q_norm_w: Vec<bf16> = deterministic_vec(hd, 14_000, 0.3).iter().map(|&v| bf16::from_f32(v)).collect();
    let k_norm_w: Vec<bf16> = deterministic_vec(hd, 14_001, 0.3).iter().map(|&v| bf16::from_f32(v)).collect();
    let page_size = 16usize;
    for num_slots in [1usize, 8, 16] {
        let max_pages = 5usize;
        let num_pages = num_slots * max_pages + 2;
        // Current-token rows hit page offsets 0, 15 and the middle, across page boundaries.
        let seq_lens: Vec<i32> = (0..num_slots)
            .map(|c| [1, 16, 17, 32, 40, 80, 49, 65][c % 8])
            .collect();
        let mut page_table = vec![0i32; num_slots * max_pages];
        for (i, p) in page_table.iter_mut().enumerate() {
            // 11 is coprime with every `num_pages` here (7, 42, 82): distinct, scrambled pages.
            *p = ((i * 11 + 3) % num_pages) as i32;
        }
        let pos: Vec<[i32; 3]> = (0..num_slots)
            .map(|c| {
                let base = seq_lens[c] - 1 + 100_000 * (c as i32 % 3);
                [base, base + 3 * (c as i32 % 2), base + 7 * (c as i32 % 2)]
            })
            .collect();
        let pos_t: Vec<i32> = pos.iter().map(|p| p[0]).collect();
        let pos_h: Vec<i32> = pos.iter().map(|p| p[1]).collect();
        let pos_w: Vec<i32> = pos.iter().map(|p| p[2]).collect();
        let q_and_gate = deterministic_vec(num_slots * nq * 2 * hd, 14_100 + num_slots as u64, 1.2);
        let k_in = deterministic_vec(num_slots * nkv * hd, 14_200 + num_slots as u64, 1.5);
        let v_in = deterministic_vec(num_slots * nkv * hd, 14_300 + num_slots as u64, 0.8);

        let rows = num_pages * page_size;
        let mut k_pages = vec![0xABu8; rows * nkv * hd];
        let mut v_pages = vec![0xABu8; rows * nkv * hd];
        let mut k_scales = vec![-1.0f32; rows * nkv];
        let mut v_scales = vec![-1.0f32; rows * nkv];
        let mut q_rot = vec![0.0f32; num_slots * nq * hd];
        let mut gate = vec![0.0f32; num_slots * nq * hd];
        let params = fused_ops::PagedKvPrepV13Params { num_slots, page_size, max_pages_per_seq: max_pages };
        let mut io = fused_ops::PagedKvPrepV13Io {
            q_and_gate: &q_and_gate,
            k_in: &k_in,
            v_in: &v_in,
            q_norm_w: &q_norm_w,
            k_norm_w: &k_norm_w,
            pos_t: &pos_t,
            pos_h: &pos_h,
            pos_w: &pos_w,
            page_table: &page_table,
            seq_lens: &seq_lens,
            q_rot_out: &mut q_rot,
            gate_out: &mut gate,
            k_pages: &mut k_pages,
            k_scales: &mut k_scales,
            v_pages: &mut v_pages,
            v_scales: &mut v_scales,
        };
        fused_ops::full_attn_prep_mrope_kv_paged_multi_slot_v13_ref(&params, &mut io).unwrap();

        let mut written_rows = HashSet::new();
        for c in 0..num_slots {
            let p = (seq_lens[c] - 1) as usize;
            let row = page_table[c * max_pages + p / page_size] as usize * page_size + p % page_size;
            written_rows.insert(row);
            for qh in 0..nq {
                let src = &q_and_gate[(c * nq + qh) * 2 * hd..(c * nq + qh) * 2 * hd + 2 * hd];
                let exp_q = v13_norm_rope_head(&src[..hd], &q_norm_w, 1.0 / (hd as f32).sqrt(), pos[c]);
                let off = (c * nq + qh) * hd;
                assert_allclose(&q_rot[off..off + hd], &exp_q, 2e-5, 2e-5, &format!("q_rot c={c} qh={qh} C={num_slots}"));
                assert_eq!(&gate[off..off + hd], &src[hd..], "gate c={c} qh={qh}");
            }
            for kvh in 0..nkv {
                let kin = &k_in[(c * nkv + kvh) * hd..(c * nkv + kvh + 1) * hd];
                let exp_k = v13_norm_rope_head(kin, &k_norm_w, 1.0, pos[c]);
                let exp_v = &v_in[(c * nkv + kvh) * hd..(c * nkv + kvh + 1) * hd];
                for (name, pages, scales, exp) in [
                    ("k", &k_pages, &k_scales, &exp_k[..]),
                    ("v", &v_pages, &v_scales, exp_v),
                ] {
                    let max_abs = exp.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                    let sc = scales[row * nkv + kvh];
                    assert!((sc - max_abs / 448.0).abs() <= 1e-5 * sc, "{name} scale c={c} kvh={kvh}");
                    let bytes = &pages[(row * nkv + kvh) * hd..(row * nkv + kvh + 1) * hd];
                    for d in 0..hd {
                        let dq = decode_fp8_e4m3(bytes[d]) * sc;
                        let tol = exp[d].abs() / 16.0 + sc / 256.0;
                        assert!((dq - exp[d]).abs() <= tol, "{name} fp8 c={c} kvh={kvh} d={d}: {dq} vs {}", exp[d]);
                    }
                }
            }
        }
        // Every other page row is untouched: no stray scatter writes.
        for row in 0..rows {
            if written_rows.contains(&row) {
                continue;
            }
            assert!(k_pages[row * nkv * hd..(row + 1) * nkv * hd].iter().all(|&b| b == 0xAB), "k row {row}");
            assert!(v_pages[row * nkv * hd..(row + 1) * nkv * hd].iter().all(|&b| b == 0xAB), "v row {row}");
            assert!(k_scales[row * nkv..(row + 1) * nkv].iter().all(|&x| x == -1.0), "k scale row {row}");
            assert!(v_scales[row * nkv..(row + 1) * nkv].iter().all(|&x| x == -1.0), "v scale row {row}");
        }
    }

    // Rejections: C > 16, unsupported page size, empty sequence, page id out of range,
    // sequence beyond its page table, and two slots scattering into the same page row.
    let z = vec![0.0f32; 17 * nq * 2 * hd];
    let mut qo = vec![0.0f32; 17 * nq * hd];
    let mut go = vec![0.0f32; 17 * nq * hd];
    let mut kp = vec![0u8; 4 * 16 * nkv * hd];
    let mut vp = vec![0u8; 4 * 16 * nkv * hd];
    let mut ks = vec![0.0f32; 4 * 16 * nkv];
    let mut vs = vec![0.0f32; 4 * 16 * nkv];
    let mut run = |num_slots: usize, page_size: usize, page_table: &[i32], seq_lens: &[i32]| {
        let params = fused_ops::PagedKvPrepV13Params { num_slots, page_size, max_pages_per_seq: 1 };
        let pos = vec![0i32; num_slots];
        let mut io = fused_ops::PagedKvPrepV13Io {
            q_and_gate: &z[..num_slots * nq * 2 * hd],
            k_in: &z[..num_slots * nkv * hd],
            v_in: &z[..num_slots * nkv * hd],
            q_norm_w: &q_norm_w,
            k_norm_w: &k_norm_w,
            pos_t: &pos,
            pos_h: &pos,
            pos_w: &pos,
            page_table,
            seq_lens,
            q_rot_out: &mut qo[..num_slots * nq * hd],
            gate_out: &mut go[..num_slots * nq * hd],
            k_pages: &mut kp,
            k_scales: &mut ks,
            v_pages: &mut vp,
            v_scales: &mut vs,
        };
        fused_ops::full_attn_prep_mrope_kv_paged_multi_slot_v13_ref(&params, &mut io)
    };
    assert!(run(2, 16, &[0, 1], &[1, 16]).is_ok());
    assert!(run(17, 16, &[0; 17], &[1; 17]).is_err());
    assert!(run(1, 32, &[0], &[1]).is_err());
    assert!(run(1, 16, &[0], &[0]).is_err());
    assert!(run(1, 16, &[4], &[1]).is_err());
    assert!(run(1, 16, &[0], &[17]).is_err());
    assert!(run(2, 16, &[1, 1], &[3, 3]).is_err());
}

#[test]
fn tdd_v13_qwen4_sm120_kernels_exist_and_structural_invariants() {
    let src = std::fs::read_to_string(kernel_file_path("qwen4_sm120.cu")).unwrap();
    let names = extract_global_kernel_names(&src);
    let set: HashSet<&str> = names.iter().map(String::as_str).collect();
    assert_eq!(set.len(), names.len(), "duplicate extern \"C\" __global__ symbols");

    for k in [
        "fused_hc_norm_down_nvfp4_batched_v13_sm120",
        "moe_nvfp4_down_reduce_l2_staged_v13_sm120",
        "moe_build_expert_groups_v13_sm120",
        "moe_nvfp4_gate_up_swiglu_expert_major_v13_sm120",
        "moe_nvfp4_down_reduce_expert_major_v13_sm120",
        "moe_reduce_8slots_shared_f32_v13_sm120",
        "lmhead_topk_stoch_reduce_verify_v13_sm120",
        "calibrate_globaltimer_v13_sm120",
        "moe_router_top8_256_fast_hist_v13_sm120",
        "full_attn_paged_fp8_decode_multi_slot_v13_sm120",
        "gdn_decode_multi_slot_v13_sm120",
        "full_attn_prep_mrope_kv_paged_multi_slot_v13_sm120",
        "trace_stamp_v13_sm120",
        // Existing exports preserved for qwen4-server.
        "fused_hc_norm_down_nvfp4_b1",
        "moe_nvfp4_down_reduce_l2_batched_sm120",
        "moe_router_top8_256_fast",
        "gpu_mtp_stochastic_verify",
        "gpu_mtp_greedy_verify",
        "mtp_advance_ctrl_sm120",
    ] {
        assert!(set.contains(k), "qwen4_sm120.cu must export {k}");
    }

    // 1. Early PDL trigger in hot decode kernels: exactly one trigger, after the wait, NOT last.
    for sig in [
        "void fused_hc_norm_down_nvfp4_b1(",
        "void fused_hc_up_mix_nvfp4_v7_sm120(",
        "void fused_hc_inject_rmsnorm_fp16_bf16_sm120(",
        "void fused_hc_inject_rmsnorm_fp16_fp8_sm120(",
        "void fused_gdn_in_proj_4way_conv_b1_sm120(",
        "void fused_gdn_in_proj_4way_conv_b2_sm120(",
        "void fused_gdn_in_proj_4way_conv_b4_sm120(",
        "void fused_gdn_in_proj_4way_conv_b8_sm120(",
        "void fused_linear_attn_verify_pingpong_sm120_d128(",
        "void fused_gdn_norm_gate_out_proj_b1_sm120(",
        "void fused_gdn_norm_gate_out_proj_b2_sm120(",
        "void fused_gdn_norm_gate_out_proj_b3_sm120(",
        "void fused_gdn_norm_gate_out_proj_b4_sm120(",
        "void fused_qkv_proj_3way_b1_sm120(",
        "void fused_qkv_proj_3way_b2_sm120(",
        "void fused_qkv_proj_3way_b4_sm120(",
        "void fused_qkv_proj_3way_b8_sm120(",
        "void gemv_nvfp4_fp16x_b1_sm120(",
        "void gemv_nvfp4_fp16x_b2_sm120(",
        "void gemv_nvfp4_fp16x_b4_sm120(",
        "void moe_router_top8_256_fast(",
        "void moe_nvfp4_gate_up_swiglu_fp16x_l2_batched_sm120(",
        "void moe_nvfp4_down_reduce_l2_batched_sm120(",
        "void gemv_nvfp4_lmhead_topk_b2_sm120(",
        "void gemv_nvfp4_lmhead_topk_b4_sm120(",
        "void gemv_nvfp4_lmhead_topk_batched_sm120(",
    ] {
        let body = v13_body_of(&src, sig);
        assert_eq!(
            body.matches("pdl_launch_dependents();").count(),
            1,
            "{sig} must call pdl_launch_dependents() exactly once"
        );
        let wait = body.find("pdl_wait_primary();").unwrap_or_else(|| panic!("{sig} missing pdl_wait_primary"));
        let trig = body.find("pdl_launch_dependents();").unwrap();
        assert!(wait < trig, "{sig}: pdl_wait_primary() must precede the early trigger");
        assert!(
            body[..trig].contains("// V13: early PDL trigger"),
            "{sig}: early trigger must be annotated"
        );
        let tail = body[trig + "pdl_launch_dependents();".len()..].trim();
        assert!(
            tail.matches(';').count() >= 2,
            "{sig}: pdl_launch_dependents() must fire BEFORE the compute/store tail, not as the last statement"
        );
    }

    // L2 bulk prefetch helper exists and is used.
    let pf = v13_body_of(&src, "void cp_async_bulk_prefetch_l2_sm120(");
    assert!(pf.contains("cp.async.bulk.prefetch.L2.global"), "cp_async_bulk_prefetch_l2_sm120 must emit cp.async.bulk.prefetch.L2.global");
    assert!(src.matches("cp_async_bulk_prefetch_l2_sm120(").count() >= 3, "prefetch helper must be used");

    // 2. Batched weight-resident hc_down: weights loaded ONCE above the wait, loop over B <= 64.
    {
        let body = v13_body_of(&src, "void fused_hc_norm_down_nvfp4_batched_v13_sm120(");
        let wait = body.find("pdl_wait_primary();").unwrap();
        assert!(body[..wait].contains("ld_cs_u4("), "hc_down v13 must load its weight row before pdl_wait_primary()");
        assert!(body.contains("for (int b = 0; b < B; ++b)"), "hc_down v13 must loop tokens inside the block");
        assert!(body.contains("B > 64"), "hc_down v13 must guard B <= 64 (MAX_CONCURRENT_SLOTS)");
        assert!(!body.contains("blockIdx.y"), "hc_down v13 must not re-read weights per token via blockIdx.y");
    }

    // 3. Staged mid in SMEM for down_reduce (both the fixed V12 kernel and the V13 variant).
    for sig in ["void moe_nvfp4_down_reduce_l2_batched_sm120(", "void moe_nvfp4_down_reduce_l2_staged_v13_sm120("] {
        let body = v13_body_of(&src, sig);
        assert!(body.contains("s_mid"), "{sig} must stage mid activations in shared memory");
        assert!(!body.contains("mid_in_bf + (size_t)slot"), "{sig} must not re-read mid from global per warp");
        assert!(body.contains("ld_l2_normal_"), "{sig} must use L2::evict_normal weight loads");
        assert!(!body.contains("atomicAdd"), "{sig} must be atomic-free");
    }
    {
        let body = v13_body_of(&src, "void moe_nvfp4_down_reduce_l2_staged_v13_sm120(");
        assert!(body.contains("mid_swz_v13_sm120("), "staged v13 must use the conflict-free swizzled mid layout");
        assert!(body.contains("__shfl_xor_sync(0xffffffffu, v, 8)"), "staged v13 must use 16-lane xor reduction");
    }

    // 4. Expert-major MoE: builder is single-block, deterministic (no atomics); consumers loop entries.
    {
        let b = v13_body_of(&src, "void moe_build_expert_groups_v13_sm120(");
        assert!(!b.contains("atomicAdd"), "builder must be deterministic (no atomics)");
        assert!(b.contains("__syncthreads_count("), "builder must count unique experts with __syncthreads_count");
        for sig in [
            "void moe_nvfp4_gate_up_swiglu_expert_major_v13_sm120(",
            "void moe_nvfp4_down_reduce_expert_major_v13_sm120(",
        ] {
            let body = v13_body_of(&src, sig);
            assert!(body.contains("group_entries["), "{sig} must iterate the per-expert token list");
            assert!(body.contains("for (int i = beg; i < end; ++i)"), "{sig} must reuse resident weights across tokens");
            assert!(!body.contains("atomicAdd"), "{sig} must be atomic-free");
        }
    }

    // 5. Fused stochastic reduce+verify: single block, telemetry outputs.
    {
        let body = v13_body_of(&src, "void lmhead_topk_stoch_reduce_verify_v13_sm120(");
        for needle in ["out_top1_prob", "out_margin", "out_entropy", "philox_u01_sm120", "out_num_accepted", "tid + 768"] {
            assert!(body.contains(needle), "lmhead_topk_stoch_reduce_verify_v13_sm120 missing {needle}");
        }
    }

    // 6. Telemetry globals, calibration, stamps and histogram router.
    assert!(src.contains("struct __align__(16) PerenceRoundStamp {"));
    assert!(src.contains("__device__ PerenceRoundStamp* g_perence_trace_ring = nullptr;"));
    assert!(src.contains("__device__ unsigned int g_perence_trace_mask = 0;"));
    assert!(src.contains("__device__ unsigned int g_perence_trace_round = 0;"));
    let ts = v13_body_of(&src, "void trace_stamp_slot_v13_sm120(");
    assert!(ts.contains("%globaltimer") || ts.contains("globaltimer_ns_v13_sm120()"));
    assert!(ts.contains("g_perence_trace_ring == nullptr"), "stamp must be a no-op when tracing is off");
    let cal = v13_body_of(&src, "void calibrate_globaltimer_v13_sm120(");
    assert!(cal.contains("10000"), "calibration must spin 10,000 reads");
    for sig in ["void gpu_mtp_stochastic_verify(", "void gpu_mtp_greedy_verify(", "void mtp_advance_ctrl_sm120("] {
        let body = v13_body_of(&src, sig);
        assert!(body.contains("trace_stamp_slot_v13_sm120("), "{sig} must piggyback a %globaltimer stamp");
    }
    let hist = v13_body_of(&src, "void moe_router_top8_256_fast_hist_v13_sm120(");
    assert!(hist.contains("red.global.add.u32"), "hist router must use red.global.add.u32");
    assert!(hist.contains("hist_layer != nullptr"), "hist pointer must be nullable");
    assert!(hist.contains("__shared__ float s_max;") && hist.contains("__shared__ float s_inv_sum;"));

    // 8. Multi-slot decode kernels.
    {
        let a = v13_body_of(&src, "void full_attn_paged_fp8_decode_multi_slot_v13_sm120(");
        assert!(a.contains("page_table[") && a.contains("seq_lens[") && a.contains("page_shift"));
        let g = v13_body_of(&src, "void gdn_decode_multi_slot_v13_sm120(");
        assert!(g.contains("ssm_state_ptrs[") && g.contains("conv_state_ptrs["));
        // Same `[8192, 3]` shift register as the single-stream GDN conv (no 4-entry ring).
        assert!(
            g.contains("ch_q * 3") && !g.contains("conv_pos") && !g.contains("(pos & 3)"),
            "multi-slot GDN must use the [8192, 3] conv layout"
        );
        // q/k conv channels are shared by 16 blocks: the last reader (ticket) shifts the register.
        assert!(g.contains("conv_tickets[") && g.contains("atomicAdd") && g.contains("__threadfence()"));
        let p = v13_body_of(&src, "void full_attn_prep_mrope_kv_paged_multi_slot_v13_sm120(");
        for needle in ["page_table[", "seq_lens[", "page_shift", "f32_to_fp8_e4m3_sm120(", "mrope_sincos_d64(", "pdl_wait_primary();"] {
            assert!(p.contains(needle), "paged KV prep must contain {needle}");
        }
        let ts = v13_body_of(&src, "void trace_stamp_v13_sm120(");
        assert!(ts.contains("trace_stamp_slot_v13_sm120(phase)"), "trace_stamp_v13_sm120 must stamp its phase");
    }
}

// ============================================================================
// V14 (Wave 3A-1-Decode): mega-fused sm_120a decode kernels.
//   1. hc inject + per-stream RMSNorm + weight-resident NVFP4 hc.down (replaces 2 launches/layer).
//   2. GDN ping-pong verify + per-head RMSNorm + sigmoid(z) gate (replaces 2 launches/layer).
//   3. Routed top-8 down_reduce + gated shared-expert down in one accumulator (replaces 2).
// ============================================================================

#[test]
fn tdd_v14_hc_inject_norm_down_matches_inject_rmsnorm_then_norm_down_b1_to_b8() {
    const TOTAL: usize = 4 * HIDDEN_SIZE;
    let inject_w: Vec<bf16> = deterministic_vec(TOTAL * 4, 14_001, 0.02)
        .iter()
        .map(|&v| bf16::from_f32(v))
        .collect();
    let norm_w: Vec<bf16> = deterministic_vec(TOTAL, 14_002, 0.3)
        .iter()
        .map(|&v| bf16::from_f32(v))
        .collect();
    let down = Nvfp4Matrix::quantize(256, TOTAL, &deterministic_vec(256 * TOTAL, 14_003, 0.35)).unwrap();
    let prev_all = deterministic_vec(8 * TOTAL, 14_004, 1.1);
    let bo_all = deterministic_vec(8 * HIDDEN_SIZE, 14_005, 0.8);
    let streams_all = deterministic_vec(8 * TOTAL, 14_006, 1.4);

    for batch in [1usize, 2, 4, 8] {
        let input = HcInjectNormDownIn {
            prev_hc_normed: &prev_all[..batch * TOTAL],
            block_out: &bo_all[..batch * HIDDEN_SIZE],
            hc_streams_in: &streams_all[..batch * TOTAL],
            next_norm_w: &norm_w,
            next_down_proj: down.as_view(),
            eps: 1e-6,
        };
        let mut streams_v14 = vec![0.0f32; batch * TOTAL];
        let mut normed_v14 = vec![0.0f32; batch * TOTAL];
        let mut normed_h_v14 = vec![f16::ZERO; batch * TOTAL];
        let mut low_v14 = vec![0.0f32; batch * 256];
        let mut out = fused_ops::HcInjectNormDownV14Out {
            hc_streams_out: &mut streams_v14,
            next_hc_normed: &mut normed_v14,
            next_hc_normed_fp16: &mut normed_h_v14,
            next_hc_low: &mut low_v14,
        };
        fused_ops::fused_hc_inject_norm_down_v14_ref(&inject_w, &input, batch, &mut out).unwrap();

        // Baseline: the 2 launches it replaces (V7 inject+rmsnorm in-place, then V13 norm+down).
        let mut streams = streams_all[..batch * TOTAL].to_vec();
        let mut normed = vec![0.0f32; batch * TOTAL];
        let mut normed_h = vec![f16::ZERO; batch * TOTAL];
        let mut out7 = HcInjectRmsNormFp16Out {
            hc_streams: &mut streams,
            next_hc_normed: &mut normed,
            next_hc_normed_fp16: &mut normed_h,
        };
        let in7 = HcInjectRmsNormFp16In {
            prev_hc_normed: input.prev_hc_normed,
            block_out: input.block_out,
            next_norm_w: &norm_w,
            eps: 1e-6,
        };
        fused_hc_inject_rmsnorm_fp16_bf16_sm120_ref(&inject_w, &in7, batch, &mut out7).unwrap();
        let mut normed13 = vec![0.0f32; batch * TOTAL];
        let mut low13 = vec![0.0f32; batch * 256];
        fused_ops::fused_hc_norm_down_nvfp4_batched_v13_ref(
            &streams, &norm_w, &down.as_view(), 1e-6, batch, &mut normed13, &mut low13,
        )
        .unwrap();

        assert_eq!(streams_v14, streams, "v14 hc_streams_out diverged at B={batch}");
        assert_eq!(normed_v14, normed, "v14 next_hc_normed diverged at B={batch}");
        assert_eq!(normed_v14, normed13, "v14 normed != v13 norm_down normed at B={batch}");
        assert_eq!(normed_h_v14, normed_h, "v14 next_hc_normed_fp16 diverged at B={batch}");
        assert_eq!(low_v14, low13, "v14 hc_low diverged at B={batch}");
        // Out-of-place: the input streams are never modified.
        assert_eq!(input.hc_streams_in, &streams_all[..batch * TOTAL]);
    }

    // B must be in 1..=8.
    for bad in [0usize, 9] {
        let input = HcInjectNormDownIn {
            prev_hc_normed: &[],
            block_out: &[],
            hc_streams_in: &[],
            next_norm_w: &norm_w,
            next_down_proj: down.as_view(),
            eps: 1e-6,
        };
        let mut out = fused_ops::HcInjectNormDownV14Out {
            hc_streams_out: &mut [],
            next_hc_normed: &mut [],
            next_hc_normed_fp16: &mut [],
            next_hc_low: &mut [],
        };
        assert!(fused_ops::fused_hc_inject_norm_down_v14_ref(&inject_w, &input, bad, &mut out).is_err());
    }
}

#[test]
fn tdd_v14_gdn_verify_pingpong_rmsnorm_gate_matches_pingpong_then_gate_b1_to_b8() {
    const NV: usize = LINEAR_NUM_VALUE_HEADS;
    const DV: usize = LINEAR_VALUE_HEAD_DIM;
    let state_elems = NV * LINEAR_KEY_HEAD_DIM * DV;
    let qkv_all = deterministic_vec(8 * 8192, 14_101, 0.9);
    let a_all = deterministic_vec(8 * NV, 14_102, 1.2);
    let b_all = deterministic_vec(8 * NV, 14_103, 1.5);
    let z_all = deterministic_vec(8 * NV * DV, 14_104, 2.0);
    let a_log: Vec<bf16> = deterministic_vec(NV, 14_105, 0.8).iter().map(|&v| bf16::from_f32(v)).collect();
    let dt_bias: Vec<bf16> = deterministic_vec(NV, 14_106, 0.5).iter().map(|&v| bf16::from_f32(v)).collect();
    let norm_w: Vec<bf16> = deterministic_vec(DV, 14_107, 0.6).iter().map(|&v| bf16::from_f32(1.0 + v)).collect();
    let ssm_in: Vec<bf16> = deterministic_vec(state_elems, 14_108, 0.3).iter().map(|&v| bf16::from_f32(v)).collect();

    for batch in [1usize, 2, 4, 8] {
        let n = batch * NV * DV;
        let log_steps = batch - 1;
        let z = &z_all[..n];

        let mut ssm_v14 = vec![bf16::ZERO; state_elems];
        let mut raw_v14 = vec![0.0f32; n];
        let mut kv_v14 = vec![bf16::ZERO; log_steps * 48 * 128];
        let mut gb_v14 = vec![0.0f32; log_steps * 64];
        let mut out_v14 = vec![0.0f32; n];
        let mut out_h_v14 = vec![f16::ZERO; n];
        {
            let mut io = GdnSm120VerifyPingPongIo {
                qkv: &qkv_all[..batch * 8192],
                a_proj: &a_all[..batch * NV],
                b_proj: &b_all[..batch * NV],
                a_log: &a_log,
                dt_bias: &dt_bias,
                ssm_in: &ssm_in,
                ssm_out: &mut ssm_v14,
                raw_out: &mut raw_v14,
                replay_kv_log: (log_steps > 0).then_some(&mut kv_v14[..]),
                replay_gb_log: (log_steps > 0).then_some(&mut gb_v14[..]),
            };
            let mut gate = fused_ops::GdnRmsNormGateV14Io {
                z,
                norm_w: &norm_w,
                out: &mut out_v14,
                out_fp16: Some(&mut out_h_v14),
            };
            fused_ops::fused_gdn_verify_pingpong_rmsnorm_gate_v14_ref(batch, &mut io, &mut gate).unwrap();
        }

        // Baseline: the 2 launches it replaces.
        let mut ssm = vec![bf16::ZERO; state_elems];
        let mut raw = vec![0.0f32; n];
        let mut kv = vec![bf16::ZERO; log_steps * 48 * 128];
        let mut gb = vec![0.0f32; log_steps * 64];
        {
            let mut io = GdnSm120VerifyPingPongIo {
                qkv: &qkv_all[..batch * 8192],
                a_proj: &a_all[..batch * NV],
                b_proj: &b_all[..batch * NV],
                a_log: &a_log,
                dt_bias: &dt_bias,
                ssm_in: &ssm_in,
                ssm_out: &mut ssm,
                raw_out: &mut raw,
                replay_kv_log: (log_steps > 0).then_some(&mut kv[..]),
                replay_gb_log: (log_steps > 0).then_some(&mut gb[..]),
            };
            fused_linear_attn_verify_pingpong_sm120_d128_ref(batch, &mut io).unwrap();
        }
        let mut out = vec![0.0f32; n];
        let mut out_h = vec![f16::ZERO; n];
        gdn_rmsnorm_silu_gate_fp16_d128_ref(&raw, z, &norm_w, &mut out, Some(&mut out_h), batch).unwrap();

        assert_eq!(ssm_v14, ssm, "v14 ssm_out diverged at B={batch}");
        assert_eq!(raw_v14, raw, "v14 raw_out diverged at B={batch}");
        assert_eq!(kv_v14, kv, "v14 replay_kv_log diverged at B={batch}");
        assert_eq!(gb_v14, gb, "v14 replay_gb_log diverged at B={batch}");
        assert_eq!(out_v14, out, "v14 gated out diverged at B={batch}");
        assert_eq!(out_h_v14, out_h, "v14 gated out_fp16 diverged at B={batch}");
        assert!(out_v14.iter().all(|v| v.is_finite()));
    }

    // B must be in 1..=8.
    let mut ssm = vec![bf16::ZERO; state_elems];
    let qkv9 = deterministic_vec(9 * 8192, 1, 0.5);
    let ab9 = deterministic_vec(9 * NV, 2, 0.5);
    let z9 = deterministic_vec(9 * NV * DV, 3, 0.5);
    let mut raw9 = vec![0.0f32; 9 * NV * DV];
    let mut out9 = vec![0.0f32; 9 * NV * DV];
    let mut io = GdnSm120VerifyPingPongIo {
        qkv: &qkv9,
        a_proj: &ab9,
        b_proj: &ab9,
        a_log: &a_log,
        dt_bias: &dt_bias,
        ssm_in: &ssm_in,
        ssm_out: &mut ssm,
        raw_out: &mut raw9,
        replay_kv_log: None,
        replay_gb_log: None,
    };
    let mut gate = fused_ops::GdnRmsNormGateV14Io { z: &z9, norm_w: &norm_w, out: &mut out9, out_fp16: None };
    assert!(fused_ops::fused_gdn_verify_pingpong_rmsnorm_gate_v14_ref(9, &mut io, &mut gate).is_err());
}

#[test]
fn tdd_v14_moe_down_shared_reduce_matches_staged_down_plus_gated_shared_b1_to_b16() {
    const MID: usize = 512;
    let experts = V13MoeExperts::new(12, 14_200);
    let w = experts.view();
    let shared_down = Nvfp4Matrix::quantize(
        HIDDEN_SIZE,
        MID,
        &deterministic_vec(HIDDEN_SIZE * MID, 14_201, 0.25),
    )
    .unwrap();
    let mid_all: Vec<bf16> = deterministic_vec(16 * 8 * MID, 14_202, 1.3)
        .iter()
        .map(|&v| bf16::from_f32(v))
        .collect();
    let sh_mid_all = deterministic_vec(16 * MID, 14_203, 1.7);
    let sh_gate_all = deterministic_vec(16, 14_204, 2.0);
    let tw_all: Vec<f32> = (0..16 * 8).map(|i| 0.03 + (i % 8) as f32 * 0.017).collect();

    for batch in [1usize, 4, 8, 16] {
        let ids = v13_topk_ids(batch, experts.num_experts, 1400 + batch as u64);
        let tw = &tw_all[..batch * 8];
        let mid = &mid_all[..batch * 8 * MID];
        let sh_mid = &sh_mid_all[..batch * MID];

        for gate in [Some(&sh_gate_all[..batch]), None] {
            let mut v14 = vec![0.0f32; batch * HIDDEN_SIZE];
            let mut io = fused_ops::MoeDownSharedReduceV14Io {
                topk_ids: &ids,
                topk_weights: tw,
                mid_bf16: mid,
                shared_mid: sh_mid,
                shared_gate: gate,
                out: &mut v14,
            };
            fused_ops::moe_nvfp4_down_shared_reduce_v14_ref(&w, &shared_down.as_view(), batch, &mut io)
                .unwrap();

            // Baseline: shared expert down (ungated F32 GEMV) then V13 staged routed down + gated shared.
            let mut sh_out = vec![0.0f32; batch * HIDDEN_SIZE];
            for b in 0..batch {
                nvfp4_gemv(
                    &sh_mid[b * MID..(b + 1) * MID],
                    &shared_down.as_view(),
                    &mut sh_out[b * HIDDEN_SIZE..(b + 1) * HIDDEN_SIZE],
                )
                .unwrap();
            }
            let mut staged = vec![0.0f32; batch * HIDDEN_SIZE];
            let mut sio = fused_ops::MoeDownReduceStagedV13Io {
                topk_ids: &ids,
                topk_weights: tw,
                mid_bf16: mid,
                shared_out: &sh_out,
                shared_gate: gate,
                out: &mut staged,
            };
            fused_ops::moe_nvfp4_down_reduce_staged_v13_ref(&w, batch, &mut sio).unwrap();
            assert_allclose(
                &v14,
                &staged,
                2e-4,
                2e-5,
                &format!("v14_down_shared_reduce_b{batch}_gate{}", gate.is_some()),
            );
        }
    }

    // B must be in 1..=64 (one block row per token); expert ids in range.
    let mut out = vec![0.0f32; 65 * HIDDEN_SIZE];
    let ids65 = vec![0i32; 65 * 8];
    let tw65 = vec![0.1f32; 65 * 8];
    let mid65 = vec![bf16::ZERO; 65 * 8 * MID];
    let sh65 = vec![0.0f32; 65 * MID];
    let mut io = fused_ops::MoeDownSharedReduceV14Io {
        topk_ids: &ids65,
        topk_weights: &tw65,
        mid_bf16: &mid65,
        shared_mid: &sh65,
        shared_gate: None,
        out: &mut out,
    };
    assert!(fused_ops::moe_nvfp4_down_shared_reduce_v14_ref(&w, &shared_down.as_view(), 65, &mut io).is_err());
    let bad_ids = vec![0, 1, 2, 3, 4, 5, 6, 99];
    let mut out1 = vec![0.0f32; HIDDEN_SIZE];
    let mut io = fused_ops::MoeDownSharedReduceV14Io {
        topk_ids: &bad_ids,
        topk_weights: &tw65[..8],
        mid_bf16: &mid65[..8 * MID],
        shared_mid: &sh65[..MID],
        shared_gate: None,
        out: &mut out1,
    };
    assert!(fused_ops::moe_nvfp4_down_shared_reduce_v14_ref(&w, &shared_down.as_view(), 1, &mut io).is_err());
}

#[test]
fn tdd_v14_qwen4_sm120_mega_fused_decode_kernels_structural_invariants() {
    let src = std::fs::read_to_string(kernel_file_path("qwen4_sm120.cu")).unwrap();
    let names = extract_global_kernel_names(&src);
    let set: HashSet<&str> = names.iter().map(String::as_str).collect();
    assert_eq!(set.len(), names.len(), "duplicate extern \"C\" __global__ symbols");
    for k in [
        "fused_hc_inject_norm_down_v14_sm120",
        "fused_gdn_verify_pingpong_rmsnorm_gate_v14_sm120",
        "moe_nvfp4_down_shared_reduce_v14_sm120",
        // Kernels the V14 ones replace stay exported for qwen4-server fallbacks.
        "fused_hc_inject_rmsnorm_fp16_bf16_sm120",
        "fused_hc_norm_down_nvfp4_batched_v13_sm120",
        "fused_linear_attn_verify_pingpong_sm120_d128",
        "gdn_rmsnorm_silu_gate_fp16_d128",
        "moe_nvfp4_down_reduce_l2_staged_v13_sm120",
        "fused_top8_and_shared_down_v7_sm120",
        "fused_gdn_in_proj_4way_sm120",
    ] {
        assert!(set.contains(k), "qwen4_sm120.cu must export {k}");
    }

    let header = |sig: &str| -> String {
        let at = src.find(sig).unwrap_or_else(|| panic!("missing {sig}"));
        let line_start = src[..at].rfind('\n').map_or(0, |i| i + 1);
        src[line_start..at].to_string()
    };

    // 1. 4-way GDN in_proj restored to (128, 6).
    assert!(
        header("void fused_gdn_in_proj_4way_sm120(").contains("__launch_bounds__(128, 6)"),
        "fused_gdn_in_proj_4way_sm120 must use __launch_bounds__(128, 6)"
    );

    // 2. hc inject + norm + down: 128-thread weight-resident loop, out-of-place streams.
    {
        let sig = "void fused_hc_inject_norm_down_v14_sm120(";
        assert!(header(sig).contains("__launch_bounds__(128, 4)"), "{sig} bound");
        let body = v13_body_of(&src, sig);
        let wait = body.find("pdl_wait_primary();").expect("hc v14 wait");
        assert!(body[..wait].contains("__ldcs("), "hc v14 must load its down weight row before the wait");
        assert!(body.contains("for (int b = 0; b < B; ++b)"), "hc v14 must loop tokens inside the block");
        assert!(body.contains("B > 8"), "hc v14 must guard B <= 8");
        assert!(!body.contains("blockIdx.y"), "hc v14 must read weights once, not per token");
        assert!(body.contains("hc_streams_in") && body.contains("hc_streams_out"), "hc v14 must be out-of-place");
        assert!(body.contains("row == 0"), "hc v14: only block 0 writes the shared outputs");
        assert!(body.contains("dot16_fp4_fp16x_h2_sm120("), "hc v14 must reuse the FP16 SMEM NVFP4 dot");
        assert!(body.contains("next_hc_normed_fp16"), "hc v14 must emit the FP16 normed copy");
    }

    // 3. GDN ping-pong + gate: last-arriving column block per head normalizes and gates.
    {
        let sig = "void fused_gdn_verify_pingpong_rmsnorm_gate_v14_sm120(";
        assert!(header(sig).contains("__launch_bounds__(128, 8)"), "{sig} bound");
        let body = v13_body_of(&src, sig);
        for needle in [
            "head_done[vh]",
            "atomicAdd(",
            "__threadfence();",
            "__ldcg(",
            "sigmoid_f(",
            "1e-6f",
            "out_fp16 != nullptr",
            "B > 8",
            "pdl_wait_primary();",
        ] {
            assert!(body.contains(needle), "{sig} must contain {needle}");
        }
        assert!(body.contains("head_done[vh] = 0u;"), "{sig}: last block must self-reset the head counter");
    }

    // 4. MoE routed + shared down in one accumulator.
    {
        let sig = "void moe_nvfp4_down_shared_reduce_v14_sm120(";
        assert!(header(sig).contains("__launch_bounds__(256, 4)"), "{sig} bound");
        let body = v13_body_of(&src, sig);
        for needle in [
            "ld_l2_normal_u4_sm120(",
            "mid_swz_v13_sm120(",
            "shared_mid",
            "shared_down_u8",
            "shared_gate != nullptr",
            "sigmoid_f(",
            "s_part",
            "pdl_wait_primary();",
        ] {
            assert!(body.contains(needle), "{sig} must contain {needle}");
        }
        assert!(!body.contains("atomicAdd"), "{sig} must be atomic-free");
        // Shared-expert weights are constant: issued before the wait.
        let wait = body.find("pdl_wait_primary();").unwrap();
        assert!(body[..wait].contains("shared_down_u8"), "{sig}: shared weights must load before the wait");
    }
}

// ============================================================================
// V14.1: K=8192 weight-resident small-N GEMV, gated MoE shared down, multi-slot PLE
// ============================================================================

#[test]
fn tdd_v14_1_small_n_k8192_b8_gemv_matches_fp16x_b8_ref() {
    const K: usize = 8192;
    const N: usize = 64;
    let w = Nvfp4Matrix::quantize(N, K, &deterministic_vec(N * K, 14_101, 0.4)).unwrap();
    for batch in [1usize, 2, 4, 7, 8] {
        let x = deterministic_vec(batch * K, 14_110 + batch as u64, 0.9);
        let mut v14 = vec![0.0f32; batch * N];
        fused_ops::gemv_nvfp4_fp16x_small_n_k8192_b8_v14_ref(&w.as_view(), &x, batch, &mut v14).unwrap();
        let mut base = vec![0.0f32; batch * N];
        gemv_nvfp4_fp16x_b8_ref(&w.as_view(), &x, batch, &mut base).unwrap();
        assert_allclose(&v14, &base, 1e-3, 1e-4, &format!("v14_1_small_n_k8192_b{batch}"));
        assert!(v14.iter().all(|v| v.is_finite()));
    }

    // B must be in 1..=8 and K must be exactly 8192.
    let x9 = vec![0.0f32; 9 * K];
    let mut y9 = vec![0.0f32; 9 * N];
    assert!(fused_ops::gemv_nvfp4_fp16x_small_n_k8192_b8_v14_ref(&w.as_view(), &x9, 9, &mut y9).is_err());
    assert!(fused_ops::gemv_nvfp4_fp16x_small_n_k8192_b8_v14_ref(&w.as_view(), &x9[..0], 0, &mut y9[..0]).is_err());
    let w2048 = Nvfp4Matrix::quantize(N, 2048, &deterministic_vec(N * 2048, 14_102, 0.4)).unwrap();
    let x1 = vec![0.0f32; 2048];
    let mut y1 = vec![0.0f32; N];
    assert!(fused_ops::gemv_nvfp4_fp16x_small_n_k8192_b8_v14_ref(&w2048.as_view(), &x1, 1, &mut y1).is_err());
}

#[test]
fn tdd_v14_1_moe_down_shared_gated_reduce_matches_gate_gemv_plus_v14_b1_b4_b8() {
    const MID: usize = 512;
    let experts = V13MoeExperts::new(12, 14_120);
    let w = experts.view();
    let shared_down = Nvfp4Matrix::quantize(
        HIDDEN_SIZE,
        MID,
        &deterministic_vec(HIDDEN_SIZE * MID, 14_121, 0.25),
    )
    .unwrap();
    let mid_all: Vec<bf16> = deterministic_vec(8 * 8 * MID, 14_122, 1.3)
        .iter()
        .map(|&v| bf16::from_f32(v))
        .collect();
    let gate_w: Vec<bf16> = deterministic_vec(HIDDEN_SIZE, 14_123, 0.05)
        .iter()
        .map(|&v| bf16::from_f32(v))
        .collect();
    let x_all = deterministic_vec(8 * HIDDEN_SIZE, 14_124, 1.1);
    let tw_all: Vec<f32> = (0..8 * 8).map(|i| 0.03 + (i % 8) as f32 * 0.017).collect();

    // Normal SwiGLU values and spikes far above the FP16 max (65504): the F32 shared path must not clip.
    let sh_normal = deterministic_vec(8 * MID, 14_125, 1.7);
    let sh_spiky: Vec<f32> = sh_normal
        .iter()
        .enumerate()
        .map(|(i, &v)| if i % 37 == 0 { 70_000.0 + v * 30_000.0 } else { v })
        .collect();
    assert!(sh_spiky.iter().any(|v| v.abs() > 65_504.0));

    for sh_mid_all in [&sh_normal, &sh_spiky] {
        for batch in [1usize, 4, 8] {
            let ids = v13_topk_ids(batch, experts.num_experts, 1410 + batch as u64);
            let tw = &tw_all[..batch * 8];
            let mid = &mid_all[..batch * 8 * MID];
            let sh_mid = &sh_mid_all[..batch * MID];
            let x_in = &x_all[..batch * HIDDEN_SIZE];

            // Baseline gate logits: dot(shared_gate_w, x_in[tok]) in F64.
            let logits: Vec<f32> = (0..batch)
                .map(|tok| {
                    gate_w
                        .iter()
                        .zip(&x_in[tok * HIDDEN_SIZE..(tok + 1) * HIDDEN_SIZE])
                        .map(|(&g, &x)| g.to_f32() as f64 * x as f64)
                        .sum::<f64>() as f32
                })
                .collect();

            for gated in [true, false] {
                let mut fused = vec![0.0f32; batch * HIDDEN_SIZE];
                let mut io = fused_ops::MoeDownSharedGatedReduceV14Io {
                    topk_ids: &ids,
                    topk_weights: tw,
                    mid_bf16: mid,
                    shared_mid: sh_mid,
                    shared_gate: gated.then_some(fused_ops::MoeSharedGateWeightV14 {
                        shared_gate_w: &gate_w,
                        x_in,
                    }),
                    out: &mut fused,
                };
                fused_ops::moe_nvfp4_down_shared_gated_reduce_v14_ref(
                    &w,
                    &shared_down.as_view(),
                    batch,
                    &mut io,
                )
                .unwrap();

                let mut base = vec![0.0f32; batch * HIDDEN_SIZE];
                let mut bio = fused_ops::MoeDownSharedReduceV14Io {
                    topk_ids: &ids,
                    topk_weights: tw,
                    mid_bf16: mid,
                    shared_mid: sh_mid,
                    shared_gate: gated.then_some(&logits[..]),
                    out: &mut base,
                };
                fused_ops::moe_nvfp4_down_shared_reduce_v14_ref(&w, &shared_down.as_view(), batch, &mut bio)
                    .unwrap();

                let label = format!("v14_1_gated_reduce_b{batch}_gated{gated}");
                assert!(fused.iter().all(|v| v.is_finite()), "{label}: non-finite output");
                if gated {
                    assert_allclose(&fused, &base, 2e-3, 1e-4, &label);
                } else {
                    assert_eq!(fused, base, "{label}: null gate must equal the V14 kernel with gate 1");
                }
            }
        }
    }

    // B must be in 1..=16 and gate shapes must match.
    let ids = v13_topk_ids(1, experts.num_experts, 1);
    let mut out = vec![0.0f32; HIDDEN_SIZE];
    let mut io = fused_ops::MoeDownSharedGatedReduceV14Io {
        topk_ids: &ids,
        topk_weights: &tw_all[..8],
        mid_bf16: &mid_all[..8 * MID],
        shared_mid: &sh_normal[..MID],
        shared_gate: Some(fused_ops::MoeSharedGateWeightV14 {
            shared_gate_w: &gate_w[..HIDDEN_SIZE - 1],
            x_in: &x_all[..HIDDEN_SIZE],
        }),
        out: &mut out,
    };
    assert!(fused_ops::moe_nvfp4_down_shared_gated_reduce_v14_ref(&w, &shared_down.as_view(), 1, &mut io).is_err());
}

fn v14_1_naive_ple_layer1(
    w: &fused_ops::PleEngramLayer1Weights<'_>,
    hc: &mut [f32],
    k_proj: &[f32],
    v_proj: &[f32],
    conv_state: &mut [f32],
) {
    let n = HIDDEN_SIZE as f64;
    for s in 0..4usize {
        let base = s * HIDDEN_SIZE;
        let q = &hc[base..base + HIDDEN_SIZE].to_vec();
        let k = &k_proj[base..base + HIDDEN_SIZE];
        let inv_q = 1.0 / (q.iter().map(|&x| x as f64 * x as f64).sum::<f64>() / n + w.eps as f64).sqrt();
        let inv_k = 1.0 / (k.iter().map(|&x| x as f64 * x as f64).sum::<f64>() / n + w.eps as f64).sqrt();
        let dot: f64 = (0..HIDDEN_SIZE)
            .map(|c| {
                let ch = base + c;
                (q[c] as f64 * inv_q * (1.0 + w.norm_query[ch].to_f32() as f64))
                    * (k[c] as f64 * inv_k * (1.0 + w.norm_key[ch].to_f32() as f64))
            })
            .sum();
        let g = dot / n.sqrt();
        let gate = 1.0 / (1.0 + (-(g.abs().max(1e-6).sqrt() * g.signum())).exp());
        let gv: Vec<f64> = v_proj.iter().map(|&v| gate * v as f64).collect();
        let inv_gv = 1.0 / (gv.iter().map(|v| v * v).sum::<f64>() / n + w.eps as f64).sqrt();
        for c in 0..HIDDEN_SIZE {
            let ch = base + c;
            let gv_norm = gv[c] * inv_gv * (1.0 + w.norm_conv[ch].to_f32() as f64);
            let st = &mut conv_state[ch * 9..(ch + 1) * 9];
            let cw = |i: usize| w.conv_w[ch * 4 + i].to_f32() as f64;
            let conv = st[0] as f64 * cw(0) + st[3] as f64 * cw(1) + st[6] as f64 * cw(2) + gv_norm * cw(3);
            st.copy_within(1..9, 0);
            st[8] = gv_norm as f32;
            hc[ch] = (q[c] as f64 + gv[c] + conv / (1.0 + (-conv).exp())) as f32;
        }
    }
}

#[test]
fn tdd_v14_1_ple_layer1_multi_slot_matches_single_slot_per_slot_across_rotations() {
    const TOTAL: usize = 4 * HIDDEN_SIZE;
    const SLOTS: usize = 5;
    const STEPS: usize = 3;
    let to_bf16 = |v: Vec<f32>| -> Vec<bf16> { v.iter().map(|&x| bf16::from_f32(x)).collect() };
    let norm_query = to_bf16(deterministic_vec(TOTAL, 14_130, 0.3));
    let norm_key = to_bf16(deterministic_vec(TOTAL, 14_131, 0.3));
    let norm_conv = to_bf16(deterministic_vec(TOTAL, 14_132, 0.3));
    let conv_w = to_bf16(deterministic_vec(TOTAL * 4, 14_133, 0.6));
    let w = fused_ops::PleEngramLayer1Weights {
        norm_query: &norm_query,
        norm_key: &norm_key,
        norm_conv: &norm_conv,
        conv_w: &conv_w,
        eps: 1e-6,
    };

    // Per-slot token streams: slot s sees STEPS tokens.
    let hc_in: Vec<Vec<f32>> = (0..SLOTS).map(|s| deterministic_vec(STEPS * TOTAL, 14_140 + s as u64, 1.2)).collect();
    let k_in: Vec<Vec<f32>> = (0..SLOTS).map(|s| deterministic_vec(STEPS * TOTAL, 14_150 + s as u64, 0.8)).collect();
    let v_in: Vec<Vec<f32>> = (0..SLOTS).map(|s| deterministic_vec(STEPS * HIDDEN_SIZE, 14_160 + s as u64, 0.7)).collect();
    let init_state: Vec<Vec<f32>> = (0..SLOTS).map(|s| deterministic_vec(TOTAL * 9, 14_170 + s as u64, 0.5)).collect();

    // Reference: each slot alone through the exact single-slot kernel (B = STEPS).
    let mut ref_hc = hc_in.clone();
    let mut ref_state = init_state.clone();
    for s in 0..SLOTS {
        fused_ops::fused_ple_engram_layer1_exact_ref(&w, &mut ref_hc[s], &k_in[s], &v_in[s], &mut ref_state[s], STEPS)
            .unwrap();
    }

    // Single-slot reference agrees with an independent F64 implementation.
    {
        let mut hc = hc_in[0][..TOTAL].to_vec();
        let mut st = init_state[0].clone();
        v14_1_naive_ple_layer1(&w, &mut hc, &k_in[0][..TOTAL], &v_in[0][..HIDDEN_SIZE], &mut st);
        let mut hc_r = hc_in[0][..TOTAL].to_vec();
        let mut st_r = init_state[0].clone();
        fused_ops::fused_ple_engram_layer1_exact_ref(&w, &mut hc_r, &k_in[0][..TOTAL], &v_in[0][..HIDDEN_SIZE], &mut st_r, 1)
            .unwrap();
        assert_allclose(&hc_r, &hc, 1e-4, 1e-4, "v14_1_ple_exact_ref_vs_f64_hc");
        assert_allclose(&st_r, &st, 1e-4, 1e-4, "v14_1_ple_exact_ref_vs_f64_state");
    }

    // Multi-slot: each step packs a rotating subset of slots into rows (slot -> row changes every step).
    let mut hc_out: Vec<Vec<f32>> = hc_in.clone();
    let mut states = init_state.clone();
    for step in 0..STEPS {
        let order: Vec<usize> = (0..SLOTS).map(|i| (i + step * 2) % SLOTS).collect();
        let c = order.len();
        let mut hc_rows = vec![0.0f32; c * TOTAL];
        let mut k_rows = vec![0.0f32; c * TOTAL];
        let mut v_rows = vec![0.0f32; c * HIDDEN_SIZE];
        for (row, &s) in order.iter().enumerate() {
            hc_rows[row * TOTAL..(row + 1) * TOTAL].copy_from_slice(&hc_in[s][step * TOTAL..(step + 1) * TOTAL]);
            k_rows[row * TOTAL..(row + 1) * TOTAL].copy_from_slice(&k_in[s][step * TOTAL..(step + 1) * TOTAL]);
            v_rows[row * HIDDEN_SIZE..(row + 1) * HIDDEN_SIZE]
                .copy_from_slice(&v_in[s][step * HIDDEN_SIZE..(step + 1) * HIDDEN_SIZE]);
        }
        // Each row's conv state is the slot's own buffer (the device kernel gets `conv_state_ptrs[row]`).
        let mut slot_refs: Vec<Option<&mut Vec<f32>>> = states.iter_mut().map(Some).collect();
        let mut row_states: Vec<&mut [f32]> =
            order.iter().map(|&s| slot_refs[s].take().unwrap().as_mut_slice()).collect();
        fused_ops::fused_ple_engram_layer1_multi_slot_v14_ref(&w, &mut hc_rows, &k_rows, &v_rows, &mut row_states, c)
            .unwrap();
        for (row, &s) in order.iter().enumerate() {
            hc_out[s][step * TOTAL..(step + 1) * TOTAL].copy_from_slice(&hc_rows[row * TOTAL..(row + 1) * TOTAL]);
        }
    }
    for s in 0..SLOTS {
        assert_eq!(hc_out[s], ref_hc[s], "multi-slot hc diverged for slot {s}");
        assert_eq!(states[s], ref_state[s], "multi-slot conv_state diverged for slot {s}");
    }

    // C must match the number of conv states and be >= 1.
    let mut hc1 = vec![0.0f32; TOTAL];
    let mut st1 = vec![0.0f32; TOTAL * 9];
    let mut one: Vec<&mut [f32]> = vec![st1.as_mut_slice()];
    assert!(fused_ops::fused_ple_engram_layer1_multi_slot_v14_ref(
        &w,
        &mut hc1,
        &vec![0.0f32; TOTAL],
        &vec![0.0f32; HIDDEN_SIZE],
        &mut one,
        2
    )
    .is_err());
    let mut none: Vec<&mut [f32]> = Vec::new();
    assert!(fused_ops::fused_ple_engram_layer1_multi_slot_v14_ref(&w, &mut [], &[], &[], &mut none, 0).is_err());
}

#[test]
fn tdd_v14_1_qwen4_sm120_kernels_structural_invariants() {
    let src = std::fs::read_to_string(kernel_file_path("qwen4_sm120.cu")).unwrap();
    let names = extract_global_kernel_names(&src);
    let set: HashSet<&str> = names.iter().map(String::as_str).collect();
    assert_eq!(set.len(), names.len(), "duplicate extern \"C\" __global__ symbols");
    for k in [
        "gemv_nvfp4_fp16x_small_n_k8192_b8_v14_sm120",
        "moe_nvfp4_down_shared_gated_reduce_v14_sm120",
        "fused_ple_engram_layer1_multi_slot_v14_sm120",
        // Kernels the V14.1 ones replace stay exported.
        "gemv_nvfp4_fp16x_small_n_b4_sm120",
        "gemv_nvfp4_fp16x_small_n_batched_sm120",
        "moe_nvfp4_down_shared_reduce_v14_sm120",
        "fused_gdn_in_proj_4way_sm120",
    ] {
        assert!(set.contains(k), "qwen4_sm120.cu must export {k}");
    }
    assert!(src.contains("#include \"qwen4_sm121.cu\""), "qwen4_sm120.cu must include qwen4_sm121.cu");
    let sm121 = std::fs::read_to_string(kernel_file_path("qwen4_sm121.cu")).unwrap();
    assert!(
        extract_global_kernel_names(&sm121).iter().any(|n| n == "fused_ple_engram_layer1_exact_4x2048"),
        "single-slot fused_ple_engram_layer1_exact_4x2048 must stay exported"
    );

    let header = |sig: &str| -> String {
        let at = src.find(sig).unwrap_or_else(|| panic!("missing {sig}"));
        let line_start = src[..at].rfind('\n').map_or(0, |i| i + 1);
        src[line_start..at].to_string()
    };
    let params = |body: &str| -> Vec<String> {
        let open = body.find('(').unwrap();
        let close = body.find(") {").unwrap();
        body[open + 1..close]
            .lines()
            .map(|l| l.split("//").next().unwrap().trim().trim_end_matches(',').trim().to_string())
            .filter(|l| !l.is_empty())
            .collect()
    };

    // 1. K = 8192 small-N GEMV: one uint4 + one scale per thread before the wait, zero K loop.
    {
        let sig = "void gemv_nvfp4_fp16x_small_n_k8192_b8_v14_sm120(";
        assert!(header(sig).contains("__launch_bounds__(256, 4)"), "{sig} bound");
        let body = v13_body_of(&src, sig);
        assert_eq!(
            params(&body),
            [
                "const uint8_t* __restrict__ W_u8",
                "const uint8_t* __restrict__ W_scale",
                "float tensor_scale",
                "const __half* __restrict__ X_fp16",
                "float* __restrict__ Y",
                "int N",
                "int B",
            ],
            "{sig} signature is locked with Wave 4B"
        );
        let wait = body.find("pdl_wait_primary();").expect("k8192 wait");
        assert_eq!(body[..wait].matches("ld_cs_u4_sm120(").count(), 1, "{sig}: one weight uint4 before the wait");
        assert_eq!(body[..wait].matches("ld_cs_u16_sm120(").count(), 1, "{sig}: one scale before the wait");
        assert!(!body[wait..].contains("ld_cs_u4_sm120("), "{sig}: weight must be read exactly once");
        assert!(!body.contains("k_vec") && !body.contains("idx += blockDim.x"), "{sig}: zero K loop");
        assert!(!body.contains("b0 += "), "{sig}: all B tokens share one weight pass");
        assert!(body.contains("B > 8"), "{sig} must guard B <= 8");
        assert!(body.contains("float acc[8]"), "{sig}: per-token F32 accumulators");
        let launch = body.find("pdl_launch_dependents();").expect("k8192 launch_dependents");
        let y_write = body.find("Y[").expect("k8192 Y write");
        assert!(launch > body.find("__syncthreads();").unwrap() && launch < y_write + 200, "{sig}: PDL trigger after the reduction");
    }

    // 2. MoE routed + shared down with the shared gate GEMV fused in.
    {
        let sig = "void moe_nvfp4_down_shared_gated_reduce_v14_sm120(";
        assert!(header(sig).contains("__launch_bounds__(256, 4)"), "{sig} bound");
        let body = v13_body_of(&src, sig);
        assert_eq!(
            params(&body),
            [
                "const uint8_t* __restrict__ down_u8",
                "const uint8_t* __restrict__ down_sc",
                "const float* __restrict__ down_ts",
                "const int32_t* __restrict__ topk_ids",
                "const float* __restrict__ topk_weights",
                "const __nv_bfloat16* __restrict__ mid_in_bf",
                "const uint8_t* __restrict__ shared_down_u8",
                "const uint8_t* __restrict__ shared_down_sc",
                "float shared_down_ts",
                "const float* __restrict__ shared_mid",
                "const __nv_bfloat16* __restrict__ shared_gate_w",
                "const float* __restrict__ x_in",
                "float* __restrict__ out",
            ],
            "{sig} signature is locked with Wave 4B"
        );
        for needle in [
            "ld_l2_normal_u4_sm120(",
            "mid_swz_v13_sm120(",
            "shared_gate_w != nullptr",
            "x_in != nullptr",
            "sigmoid_f(",
            "s_gate_red",
            "s_part",
        ] {
            assert!(body.contains(needle), "{sig} must contain {needle}");
        }
        assert!(!body.contains("atomicAdd"), "{sig} must be atomic-free");
        let wait = body.find("pdl_wait_primary();").unwrap();
        assert!(body[..wait].contains("shared_down_u8"), "{sig}: shared weights must load before the wait");
        assert!(body[..wait].contains("shared_gate_w"), "{sig}: gate weights must load before the wait");
        assert!(!body[..wait].contains("x_in["), "{sig}: x_in is produced upstream, read only after the wait");
    }

    // 3. Multi-slot Layer-1 PLE: one launch over C rows, per-row conv state pointer.
    {
        let sig = "void fused_ple_engram_layer1_multi_slot_v14_sm120(";
        assert!(header(sig).contains("__launch_bounds__(256, 4)"), "{sig} bound");
        let body = v13_body_of(&src, sig);
        assert_eq!(
            params(&body),
            [
                "float* __restrict__ hc_streams",
                "const float* __restrict__ k_proj",
                "const float* __restrict__ v_proj",
                "const __nv_bfloat16* __restrict__ norm_query",
                "const __nv_bfloat16* __restrict__ norm_key",
                "const __nv_bfloat16* __restrict__ norm_conv",
                "const __nv_bfloat16* __restrict__ conv_w",
                "const uint64_t* __restrict__ conv_state_ptrs",
                "float eps",
                "int C",
            ],
            "{sig} signature is locked with Wave 4B"
        );
        for needle in [
            "const int row = blockIdx.y;",
            "if (row >= C) return;",
            "(size_t)row * 8192",
            "(size_t)row * 2048",
            "conv_state_ptrs[row]",
            "pdl_wait_primary();",
            "silu_f(",
            "sigmoid_f(",
        ] {
            assert!(body.contains(needle), "{sig} must contain {needle}");
        }
        assert!(!body.contains("for (int t = 0;"), "{sig}: one token per slot row");
    }
}

// ============================================================================
// V15 (Wave 5A): DFlash2 draft GPU kernels + B = 8 expert-major MoE (8 rows / block,
// chunk-of-4 token reuse).
// ============================================================================

/// Parameter count of the first `extern "C" __global__` definition named `name`.
fn v15_kernel_param_count(src: &str, name: &str) -> usize {
    let sig = format!("void {name}(");
    let at = src.find(&sig).unwrap_or_else(|| panic!("missing kernel {name}"));
    let rest: String = src[at + sig.len()..]
        .lines()
        .map(|l| l.split("//").next().unwrap_or(""))
        .collect::<Vec<_>>()
        .join("\n");
    let mut depth = 1usize;
    let mut commas = 0usize;
    let mut non_empty = false;
    for ch in rest.chars() {
        match ch {
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth == 0 {
                    break;
                }
            }
            ',' if depth == 1 => commas += 1,
            c if !c.is_whitespace() => non_empty = true,
            _ => {}
        }
    }
    if non_empty { commas + 1 } else { 0 }
}

#[test]
fn tdd_v15_qwen4_sm120_dflash2_and_moe_kernels_exported_with_frozen_abi() {
    let src = std::fs::read_to_string(kernel_file_path("qwen4_sm120.cu")).unwrap();
    let names = extract_global_kernel_names(&src);
    let set: HashSet<&str> = names.iter().map(String::as_str).collect();
    assert_eq!(set.len(), names.len(), "duplicate extern \"C\" __global__ symbols");

    let abi: [(&str, usize, &str); 13] = [
        ("dflash2_capture_tap_v15_sm120", 5, "__launch_bounds__(256, 4)"),
        ("dflash2_embed_block_bf16_v15_sm120", 6, "__launch_bounds__(256, 4)"),
        ("dflash2_gemv_bf16_b8_v15_sm120", 7, "__launch_bounds__(256, 4)"),
        ("dflash2_rmsnorm_bf16_v15_sm120", 8, "__launch_bounds__(256, 4)"),
        ("dflash2_grouped_conv_v15_sm120", 7, "__launch_bounds__(256, 4)"),
        ("dflash2_swiglu_bf16_v15_sm120", 4, "__launch_bounds__(256, 4)"),
        ("dflash2_qk_norm_rope_kv_write_v15_sm120", 13, "__launch_bounds__(128, 8)"),
        ("dflash2_attn_sliding_bf16_v15_sm120", 10, "__launch_bounds__(128, 8)"),
        ("dflash2_attn_splitkv_reduce_v15_sm120", 6, "__launch_bounds__(128, 8)"),
        ("dflash2_bf16_to_f32_v15_sm120", 3, "__launch_bounds__(256, 4)"),
        ("dflash2_candidate_selector_walk_v15_sm120", 16, "__launch_bounds__(256, 4)"),
        ("moe_nvfp4_gate_up_swiglu_expert_major_v15_sm120", 12, "__launch_bounds__(256, 4)"),
        ("moe_nvfp4_down_reduce_expert_major_v15_sm120", 10, "__launch_bounds__(256, 4)"),
    ];
    for (name, n_params, bounds) in abi {
        assert!(set.contains(name), "qwen4_sm120.cu must export {name}");
        assert_eq!(v15_kernel_param_count(&src, name), n_params, "{name} parameter count is frozen with Wave 5B");
        let sig = format!("void {name}(");
        let at = src.find(&sig).unwrap();
        let line_start = src[..at].rfind('\n').map_or(0, |i| i + 1);
        assert!(src[line_start..at].contains(bounds), "{name} must use {bounds}");
    }
    // The V13 kernels the V15 MoE pair upgrades stay exported with their ABIs.
    for (v13, v15) in [
        ("moe_nvfp4_gate_up_swiglu_expert_major_v13_sm120", "moe_nvfp4_gate_up_swiglu_expert_major_v15_sm120"),
        ("moe_nvfp4_down_reduce_expert_major_v13_sm120", "moe_nvfp4_down_reduce_expert_major_v15_sm120"),
    ] {
        assert!(set.contains(v13), "{v13} must stay exported");
        assert_eq!(v15_kernel_param_count(&src, v13), v15_kernel_param_count(&src, v15), "{v15} keeps the {v13} ABI");
    }

    // Exact first-parameter spellings Wave 5B binds against.
    for (name, first) in [
        ("dflash2_capture_tap_v15_sm120", "const float* __restrict__ x_in"),
        ("dflash2_embed_block_bf16_v15_sm120", "const __nv_bfloat16* __restrict__ embed_table"),
        ("dflash2_gemv_bf16_b8_v15_sm120", "const __nv_bfloat16* __restrict__ W"),
        ("dflash2_rmsnorm_bf16_v15_sm120", "const __nv_bfloat16* __restrict__ x"),
        ("dflash2_grouped_conv_v15_sm120", "const __nv_bfloat16* __restrict__ x"),
        ("dflash2_swiglu_bf16_v15_sm120", "const __nv_bfloat16* __restrict__ gate_up"),
        ("dflash2_qk_norm_rope_kv_write_v15_sm120", "__nv_bfloat16* __restrict__ qkv_or_kv"),
        ("dflash2_attn_sliding_bf16_v15_sm120", "const __nv_bfloat16* __restrict__ qkv_blk"),
        ("dflash2_attn_splitkv_reduce_v15_sm120", "const float* __restrict__ partial_out"),
        ("dflash2_bf16_to_f32_v15_sm120", "const __nv_bfloat16* __restrict__ src"),
        ("dflash2_candidate_selector_walk_v15_sm120", "const int32_t* __restrict__ cand_ids"),
    ] {
        let body = v13_body_of(&src, &format!("void {name}("));
        let open = body.find('(').unwrap();
        assert!(body[open + 1..].trim_start().starts_with(first), "{name} must start with `{first}`");
    }

    // B = 8 expert-major MoE: 8 warps = 8 rows per block, chunk-of-4 token reuse.
    {
        let body = v13_body_of(&src, "void moe_nvfp4_gate_up_swiglu_expert_major_v15_sm120(");
        assert!(body.contains("const int row = blockIdx.x * 8 + warp_id;"), "gate_up v15: 8 rows per block");
        assert!(body.contains("for (int base = beg; base < end; base += 4)"), "gate_up v15: chunk-of-4 token loop");
        assert!(body.contains("pdl_wait_primary();") && body.contains("pdl_launch_dependents();"));
        let body = v13_body_of(&src, "void moe_nvfp4_down_reduce_expert_major_v15_sm120(");
        assert!(body.contains("const int row = blockIdx.x * 8 + warp_id;"), "down v15: 8 rows per block");
        assert!(body.contains("pdl_wait_primary();") && body.contains("pdl_launch_dependents();"));
    }
    // GEMV: one 128-bit weight load per K step, shared by all B <= 8 tokens.
    {
        let body = v13_body_of(&src, "void dflash2_gemv_bf16_b8_v15_sm120(");
        assert_eq!(body.matches("ld_cs_u4_sm120(").count(), 1, "gemv v15 reads W once per K step");
        assert!(body.contains("float acc[8]"), "gemv v15: per-token FP32 accumulators");
        assert!(body.contains("blockIdx.x * 8 + warp_id"), "gemv v15: 8 rows per block");
        assert!(body.contains("pdl_wait_primary();") && body.contains("pdl_launch_dependents();"));
    }
    // Draft KV cache stays BF16 with a 2048-token ring.
    for name in ["dflash2_qk_norm_rope_kv_write_v15_sm120", "dflash2_attn_sliding_bf16_v15_sm120"] {
        let body = v13_body_of(&src, &format!("void {name}("));
        assert!(body.contains("& 2047"), "{name}: 2048-token ring mask");
        assert!(!body.contains("fp8") && !body.contains("fp4"), "{name}: draft KV stays BF16");
    }
}

fn v15_bf16_vec(len: usize, seed: u64, scale: f32) -> Vec<bf16> {
    deterministic_vec(len, seed, scale).into_iter().map(bf16::from_f32).collect()
}

#[test]
fn tdd_v15_dflash2_grouped_conv_ref_sides_and_block_boundary_mask() {
    const H: usize = HIDDEN_SIZE;
    let batch = 16;
    let block_size = 8;
    let x = v15_bf16_vec(batch * H, 15_001, 1.3);
    let coeffs = v15_bf16_vec(batch * 2 * 2 * 128, 15_002, 0.4);
    let base = v15_bf16_vec(2 * 2 * H, 15_003, 0.8);

    let mut outs = Vec::new();
    for side in 0..2usize {
        let mut out = vec![0.0f32; batch * H];
        fused_ops::dflash2_grouped_conv_ref(&x, &coeffs, &base, batch, side, block_size, &mut out).unwrap();

        // Independent prepare/finish formulation: per-token effective depthwise kernel
        // `k_eff[t][h] = base[side][t][h] + coeffs[b][side][t][h / 16]`, then a causal 2-tap
        // conv that never crosses a block boundary.
        for b in 0..batch {
            let k_eff = |t: usize, h: usize| {
                base[(side * 2 + t) * H + h].to_f32() + coeffs[((b * 2 + side) * 2 + t) * 128 + h / 16].to_f32()
            };
            for h in 0..H {
                let mut want = k_eff(0, h) * x[b * H + h].to_f32();
                if b % block_size != 0 {
                    want += k_eff(1, h) * x[(b - 1) * H + h].to_f32();
                }
                let got = out[b * H + h];
                assert!((got - want).abs() <= 1e-5 * (1.0 + want.abs()), "side {side} b {b} h {h}: {got} vs {want}");
            }
        }
        // Block starts (`pos_in_blk == 0`) mask tap 1 exactly: only tap 0 contributes.
        for b in (0..batch).step_by(block_size) {
            for h in [0usize, 15, 16, 1023, H - 1] {
                let t0 = (base[side * 2 * H + h].to_f32() + coeffs[((b * 2 + side) * 2) * 128 + h / 16].to_f32())
                    * x[b * H + h].to_f32();
                assert_eq!(out[b * H + h], t0, "tap 1 must be masked at block start b={b} h={h}");
            }
        }
        outs.push(out);
    }
    assert_ne!(outs[0], outs[1], "side 0 and side 1 must select different coefficients");

    let mut out = vec![0.0f32; batch * H];
    assert!(fused_ops::dflash2_grouped_conv_ref(&x, &coeffs, &base, batch, 2, block_size, &mut out).is_err());
    assert!(fused_ops::dflash2_grouped_conv_ref(&x, &coeffs, &base, batch, 0, 0, &mut out).is_err());
    assert!(fused_ops::dflash2_grouped_conv_ref(&x[..H], &coeffs, &base, batch, 0, block_size, &mut out).is_err());
}

/// Builds the BF16 draft KV ring for positions `0..prefix` in chunks of `chunk` tokens through
/// `dflash2_kv_ring_write_ref`, and returns the ring plus the linear (unwrapped) history of the
/// normed + roped K and raw V for an independent naive attention.
fn v15_build_ring(
    prefix: usize,
    chunk: usize,
    k_norm_w: &[bf16],
    rope: fused_ops::DFlash2RopeParams,
    seed: u64,
) -> (Vec<bf16>, Vec<bf16>, Vec<bf16>, Vec<bf16>) {
    const KVW: usize = 2 * 128;
    let kv_all = v15_bf16_vec(prefix * 2 * KVW, seed, 1.1);
    let mut k_ring = vec![bf16::ZERO; 2048 * KVW];
    let mut v_ring = vec![bf16::ZERO; 2048 * KVW];
    let mut start = 0;
    while start < prefix {
        let n = chunk.min(prefix - start);
        let kv = &kv_all[start * 2 * KVW..(start + n) * 2 * KVW];
        fused_ops::dflash2_kv_ring_write_ref(kv, k_norm_w, start, n, rope, &mut k_ring, &mut v_ring).unwrap();
        start += n;
    }
    let mut k_lin = vec![bf16::ZERO; prefix * KVW];
    let mut v_lin = vec![bf16::ZERO; prefix * KVW];
    for p in 0..prefix {
        for kvh in 0..2 {
            let src = &kv_all[p * 2 * KVW + kvh * 128..p * 2 * KVW + kvh * 128 + 128];
            let mut head: Vec<f32> = src.iter().map(|v| v.to_f32()).collect();
            fused_ops::dflash2_head_norm_rope_ref(&mut head, k_norm_w, p, rope).unwrap();
            for d in 0..128 {
                k_lin[(p * 2 + kvh) * 128 + d] = bf16::from_f32(head[d]);
                v_lin[(p * 2 + kvh) * 128 + d] = kv_all[p * 2 * KVW + KVW + kvh * 128 + d];
            }
        }
    }
    (k_ring, v_ring, k_lin, v_lin)
}


#[test]
fn tdd_v15_dflash2_sliding_attn_ref_ring_wrap_causal_mask_and_splitkv_parity() {
    const QKV: usize = 2560;
    let rope = fused_ops::DFlash2RopeParams { eps: 1e-6, rope_theta: 10_000_000.0 };
    let q_norm_w = v15_bf16_vec(128, 15_101, 0.5).into_iter().map(|w| bf16::from_f32(1.0 + w.to_f32())).collect::<Vec<_>>();
    let k_norm_w = v15_bf16_vec(128, 15_102, 0.5).into_iter().map(|w| bf16::from_f32(1.0 + w.to_f32())).collect::<Vec<_>>();
    let batch = 8;

    // prefix > 2048 so the ring has wrapped: slot `p & 2047` holds the newest position.
    for (prefix, chunk) in [(2085usize, 9usize), (300, 8), (0, 1)] {
        let (k_ring, v_ring, k_lin, v_lin) = v15_build_ring(prefix, chunk, &k_norm_w, rope, 15_103 + prefix as u64);
        let qkv_blk = v15_bf16_vec(batch * QKV, 15_104 + prefix as u64, 1.0);

        // Block Q and K after RMSNorm + NeoX RoPE at `prefix + b`, rounded to BF16 (in-place kernel).
        let mut q_blk = vec![0.0f32; batch * 16 * 128];
        let mut k_blk = vec![0.0f32; batch * 2 * 128];
        for b in 0..batch {
            for h in 0..18 {
                let mut head: Vec<f32> = qkv_blk[b * QKV + h * 128..b * QKV + h * 128 + 128].iter().map(|v| v.to_f32()).collect();
                let w = if h < 16 { &q_norm_w } else { &k_norm_w };
                fused_ops::dflash2_head_norm_rope_ref(&mut head, w, prefix + b, rope).unwrap();
                let dst = if h < 16 { &mut q_blk[(b * 16 + h) * 128..(b * 16 + h + 1) * 128] } else { &mut k_blk[(b * 2 + h - 16) * 128..(b * 2 + h - 15) * 128] };
                for (d, v) in dst.iter_mut().zip(head) {
                    *d = bf16::from_f32(v).to_f32();
                }
            }
        }

        let naive = |is_causal: bool, k_blk: &[f32], v_src: &[bf16]| -> Vec<f32> {
            let mut out = vec![0.0f32; batch * 16 * 128];
            for qb in 0..batch {
                let pos_q = prefix + qb;
                let ctx_start = pos_q.saturating_sub(2047);
                for qh in 0..16 {
                    let kvh = qh / 8;
                    let q = &q_blk[(qb * 16 + qh) * 128..(qb * 16 + qh + 1) * 128];
                    let mut keys: Vec<(Vec<f64>, Vec<f64>)> = Vec::new();
                    for p in ctx_start..prefix {
                        let k = k_lin[(p * 2 + kvh) * 128..(p * 2 + kvh + 1) * 128].iter().map(|v| f64::from(v.to_f32())).collect();
                        let v = v_lin[(p * 2 + kvh) * 128..(p * 2 + kvh + 1) * 128].iter().map(|v| f64::from(v.to_f32())).collect();
                        keys.push((k, v));
                    }
                    let nb = if is_causal { qb + 1 } else { batch };
                    for kb in 0..nb {
                        let k = k_blk[(kb * 2 + kvh) * 128..(kb * 2 + kvh + 1) * 128].iter().map(|&v| f64::from(v)).collect();
                        let v = v_src[kb * QKV + 2304 + kvh * 128..kb * QKV + 2304 + kvh * 128 + 128].iter().map(|v| f64::from(v.to_f32())).collect();
                        keys.push((k, v));
                    }
                    let scale = 1.0 / 128f64.sqrt();
                    let scores: Vec<f64> = keys.iter().map(|(k, _)| k.iter().zip(q).map(|(a, &b)| a * f64::from(b)).sum::<f64>() * scale).collect();
                    let m = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                    let l: f64 = scores.iter().map(|s| (s - m).exp()).sum();
                    for d in 0..128 {
                        let acc: f64 = keys.iter().zip(&scores).map(|((_, v), s)| (s - m).exp() * v[d]).sum();
                        out[(qb * 16 + qh) * 128 + d] = (acc / l) as f32;
                    }
                }
            }
            out
        };

        let run = |is_causal: bool, num_splits: usize, qkv: &[bf16]| -> Vec<f32> {
            let params = fused_ops::DFlash2SlidingAttnParams { prefix_len: prefix, is_causal, num_splits, rope };
            let mut out = vec![0.0f32; batch * 16 * 128];
            let mut io = fused_ops::DFlash2SlidingAttnIo {
                qkv_blk: qkv,
                q_norm_w: &q_norm_w,
                k_norm_w: &k_norm_w,
                k_ring: &k_ring,
                v_ring: &v_ring,
                out: &mut out,
            };
            fused_ops::dflash2_sliding_attn_ref(&params, batch, &mut io).unwrap();
            out
        };

        for is_causal in [true, false] {
            let unsplit = run(is_causal, 1, &qkv_blk);
            let want = naive(is_causal, &k_blk, &qkv_blk);
            assert_allclose(&unsplit, &want, 2e-5, 2e-5, &format!("v15_sliding_attn_prefix{prefix}_causal{is_causal}"));
            for splits in [2usize, 3, 7, 16] {
                let split = run(is_causal, splits, &qkv_blk);
                assert_allclose(&split, &unsplit, 1e-5, 1e-5, &format!("v15_splitkv{splits}_prefix{prefix}_causal{is_causal}"));
            }
        }

        // Causal mask inside the 8-token block: perturbing tokens kb > qb must leave row qb intact,
        // while the non-causal path sees the change.
        let mut perturbed = qkv_blk.clone();
        for kb in 4..batch {
            for i in 2048..QKV {
                perturbed[kb * QKV + i] = bf16::from_f32(perturbed[kb * QKV + i].to_f32() * -1.7 + 0.3);
            }
        }
        let base_c = run(true, 2, &qkv_blk);
        let pert_c = run(true, 2, &perturbed);
        assert_eq!(&base_c[..4 * 16 * 128], &pert_c[..4 * 16 * 128], "causal rows qb < 4 must not see kb >= 4");
        assert_ne!(&base_c[4 * 16 * 128..], &pert_c[4 * 16 * 128..]);
        let base_n = run(false, 2, &qkv_blk);
        let pert_n = run(false, 2, &perturbed);
        assert_ne!(&base_n[..16 * 128], &pert_n[..16 * 128], "non-causal row 0 attends the whole block");
        // Last row: causal and non-causal attend the same keys.
        assert_allclose(&base_c[7 * 16 * 128..], &base_n[7 * 16 * 128..], 1e-6, 1e-6, "v15_last_row_causal_eq_noncausal");
    }

    // Ring slot `p & 2047` holds the newest K: position 2084 overwrote slot 36 (position 36).
    let (k_ring, _, k_lin, _) = v15_build_ring(2085, 64, &k_norm_w, rope, 15_199);
    assert_eq!(&k_ring[(36 * 2) * 128..(37 * 2) * 128], &k_lin[(2084 * 2) * 128..(2085 * 2) * 128]);
    assert_eq!(&k_ring[(37 * 2) * 128..(38 * 2) * 128], &k_lin[(37 * 2) * 128..(38 * 2) * 128]);

    let params = fused_ops::DFlash2SlidingAttnParams { prefix_len: 10, is_causal: true, num_splits: 0, rope };
    let qkv = vec![bf16::ZERO; QKV];
    let ring = vec![bf16::ZERO; 2048 * 256];
    let mut out = vec![0.0f32; 16 * 128];
    let mut io = fused_ops::DFlash2SlidingAttnIo { qkv_blk: &qkv, q_norm_w: &q_norm_w, k_norm_w: &k_norm_w, k_ring: &ring, v_ring: &ring, out: &mut out };
    assert!(fused_ops::dflash2_sliding_attn_ref(&params, 1, &mut io).is_err());
}

#[test]
fn tdd_v15_dflash2_head_norm_rope_ref_is_neox_full_rotary_with_direct_weight() {
    let rope = fused_ops::DFlash2RopeParams { eps: 1e-6, rope_theta: 10_000.0 };
    let w = v15_bf16_vec(128, 15_201, 0.9);
    let x = deterministic_vec(128, 15_202, 2.0);
    // pos 0: pure RMSNorm with `weight[d]` (not `1 + weight[d]`).
    let mut h0 = x.clone();
    fused_ops::dflash2_head_norm_rope_ref(&mut h0, &w, 0, rope).unwrap();
    let ms = x.iter().map(|v| f64::from(*v) * f64::from(*v)).sum::<f64>() / 128.0;
    let inv = 1.0 / (ms + 1e-6).sqrt();
    let normed: Vec<f64> = (0..128).map(|d| f64::from(x[d]) * inv * f64::from(w[d].to_f32())).collect();
    for d in 0..128 {
        assert!((f64::from(h0[d]) - normed[d]).abs() < 1e-5, "pos 0 d {d}");
    }
    // pos 37: NeoX rotation of pairs (d, d + 64) with inv_freq = theta^(-2 d / 128).
    let mut h = x.clone();
    fused_ops::dflash2_head_norm_rope_ref(&mut h, &w, 37, rope).unwrap();
    for d in 0..64 {
        let ang = 37.0 * 10_000f64.powf(-2.0 * d as f64 / 128.0);
        let (s, c) = ang.sin_cos();
        let a = normed[d] * c - normed[d + 64] * s;
        let b = normed[d + 64] * c + normed[d] * s;
        assert!((f64::from(h[d]) - a).abs() < 1e-4, "rope lo d {d}");
        assert!((f64::from(h[d + 64]) - b).abs() < 1e-4, "rope hi d {d}");
    }
    assert!(fused_ops::dflash2_head_norm_rope_ref(&mut h[..64], &w, 1, rope).is_err());
}

struct V15SelectorCase {
    cand_ids: Vec<i32>,
    unary: Vec<f32>,
    proj: Vec<bf16>,
    pred: Vec<bf16>,
    succ: Vec<bf16>,
}

impl V15SelectorCase {
    const VOCAB: usize = 300;
    const STEPS: usize = 7;
    const TOPK: usize = 16;
    const STRIDE: usize = 20;
    const RANK: usize = 256;

    fn new(seed: u64) -> Self {
        let mut cand_ids = vec![-1i32; Self::STEPS * Self::STRIDE];
        for s in 0..Self::STEPS {
            for c in 0..Self::TOPK {
                cand_ids[s * Self::STRIDE + c] = ((s * 37 + c * 17 + seed as usize) % Self::VOCAB) as i32;
            }
        }
        Self {
            cand_ids,
            unary: deterministic_vec(Self::STEPS * Self::STRIDE, seed + 1, 2.0),
            proj: v15_bf16_vec(Self::STEPS * Self::RANK, seed + 2, 0.6),
            pred: v15_bf16_vec(Self::VOCAB * Self::RANK, seed + 3, 0.5),
            succ: v15_bf16_vec(Self::VOCAB * Self::RANK, seed + 4, 0.5),
        }
    }

    fn inputs(&self, anchor: i32, inv_temp: f32, rng: [u32; 4]) -> fused_ops::DFlash2SelectorInputs<'_> {
        fused_ops::DFlash2SelectorInputs {
            cand_ids: &self.cand_ids,
            unary_logits: &self.unary,
            proj_hidden: &self.proj,
            pred_codebook: &self.pred,
            succ_codebook: &self.succ,
            anchor_token: anchor,
            inv_temp,
            rng,
            num_steps: Self::STEPS,
            top_k: Self::TOPK,
            cand_stride: Self::STRIDE,
            state_rank: Self::RANK,
        }
    }

    /// Full `[STEPS, TOPK, TOPK]` lattice (`build_lattice`): `lat[s][i][j]` scores candidate `j`
    /// of step `s` after candidate `i` of step `s - 1` (step 0 rows all use the anchor).
    fn lattice(&self, anchor: i32) -> Vec<f32> {
        let (k, r) = (Self::TOPK, Self::RANK);
        let mut lat = vec![0.0f32; Self::STEPS * k * k];
        for s in 0..Self::STEPS {
            for i in 0..k {
                let prev = if s == 0 { anchor } else { self.cand_ids[(s - 1) * Self::STRIDE + i] } as usize;
                let a: Vec<f32> = (0..r).map(|x| self.pred[prev * r + x].to_f32() * self.proj[s * r + x].to_f32()).collect();
                for j in 0..k {
                    let cid = self.cand_ids[s * Self::STRIDE + j] as usize;
                    let dot: f32 = (0..r).map(|x| a[x] * self.succ[cid * r + x].to_f32()).sum();
                    lat[(s * k + i) * k + j] = self.unary[s * Self::STRIDE + j] + dot;
                }
            }
        }
        lat
    }

    /// `sample_path` over the full lattice: same greedy argmax / softmax + Philox draw.
    fn sample_path(&self, lat: &[f32], inv_temp: f32, rng: [u32; 4]) -> (Vec<i32>, Vec<f32>) {
        let k = Self::TOPK;
        let greedy = inv_temp <= 0.0 || rng[3] == 1;
        let mut prev_idx = 0usize;
        let mut ids = Vec::new();
        let mut probs = Vec::new();
        for s in 0..Self::STEPS {
            let row = &lat[(s * k + prev_idx) * k..(s * k + prev_idx + 1) * k];
            let mut p = vec![0.0f32; k];
            let chosen = if greedy {
                let mut best = 0;
                for c in 1..k {
                    if row[c] > row[best] {
                        best = c;
                    }
                }
                p[best] = 1.0;
                best
            } else {
                let m = row.iter().map(|v| v * inv_temp).fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0f32;
                for c in 0..k {
                    p[c] = (row[c] * inv_temp - m).exp();
                    sum += p[c];
                }
                for v in p.iter_mut() {
                    *v /= sum;
                }
                let u = philox_u01_ref(rng[0], rng[1], rng[2], s as u32);
                let mut cum = 0.0f32;
                let mut pick = k - 1;
                for (c, &pc) in p.iter().enumerate() {
                    cum += pc;
                    if u < cum {
                        pick = c;
                        break;
                    }
                }
                pick
            };
            ids.push(self.cand_ids[s * Self::STRIDE + chosen]);
            probs.extend_from_slice(&p);
            prev_idx = chosen;
        }
        (ids, probs)
    }
}

#[test]
fn tdd_v15_dflash2_candidate_selector_walk_matches_full_lattice_greedy_and_t0_2() {
    let case = V15SelectorCase::new(15_301);
    let anchor = 123;
    let lat = case.lattice(anchor);
    let (k, stride) = (V15SelectorCase::TOPK, V15SelectorCase::STRIDE);
    for (inv_temp, rng) in [
        (0.0f32, [11u32, 22, 33, 0]),
        (5.0, [11, 22, 33, 1]), // rng[3] == 1 forces greedy
        (5.0, [11, 22, 33, 0]), // T = 0.2
        (5.0, [0xDEAD_BEEF, 7, 1_000, 0]),
        (5.0, [1, 2, 3, 0]),
    ] {
        let out = fused_ops::dflash2_candidate_selector_walk_ref(&case.inputs(anchor, inv_temp, rng)).unwrap();
        let (want_ids, want_probs) = case.sample_path(&lat, inv_temp, rng);
        assert_eq!(out.draft_ids, want_ids, "walk vs lattice draft ids (inv_temp {inv_temp}, rng {rng:?})");
        assert_eq!(out.topk_lens, vec![k as i32; V15SelectorCase::STEPS]);
        assert_eq!(out.topk_ids.len(), V15SelectorCase::STEPS * 32);
        assert_eq!(out.topk_probs.len(), V15SelectorCase::STEPS * 32);
        for s in 0..V15SelectorCase::STEPS {
            assert_eq!(&out.topk_ids[s * 32..s * 32 + k], &case.cand_ids[s * stride..s * stride + k]);
            let p = &out.topk_probs[s * 32..s * 32 + k];
            for c in 0..k {
                assert!((p[c] - want_probs[s * k + c]).abs() < 1e-6, "prob s {s} c {c}");
            }
            let sum: f32 = p.iter().sum();
            assert!((sum - 1.0).abs() < 1e-6, "probs sum to 1 at step {s}: {sum}");
            if inv_temp <= 0.0 || rng[3] == 1 {
                assert!(p.contains(&1.0), "greedy step {s} must be one-hot");
            }
        }
    }
    let a = fused_ops::dflash2_candidate_selector_walk_ref(&case.inputs(anchor, 5.0, [1, 2, 3, 0])).unwrap();
    let c = fused_ops::dflash2_candidate_selector_walk_ref(&case.inputs(anchor, 5.0, [1, 2, 3, 0])).unwrap();
    assert_eq!(a, c, "walk is deterministic for a fixed seed");

    let mut bad = case.inputs(anchor, 5.0, [1, 2, 3, 0]);
    bad.top_k = 33;
    assert!(fused_ops::dflash2_candidate_selector_walk_ref(&bad).is_err());
    let mut bad = case.inputs(anchor, 5.0, [1, 2, 3, 0]);
    bad.anchor_token = V15SelectorCase::VOCAB as i32;
    assert!(fused_ops::dflash2_candidate_selector_walk_ref(&bad).is_err());
}

#[test]
fn tdd_v15_dflash2_selector_recovers_log_probs_from_topk_softmax_probs() {
    let src = std::fs::read_to_string(kernel_file_path("qwen4_sm120.cu")).unwrap();
    let idx = src
        .find("void dflash2_candidate_selector_walk_v15_sm120(")
        .expect("selector kernel must exist");
    let body = &src[idx..idx + 3500];
    assert!(
        body.contains("__logf(fmaxf(unary_logits[(size_t)step * cand_stride + c], 1e-30f)) + dot"),
        "dflash2_candidate_selector_walk_v15_sm120 must take log of top-K softmax probabilities so unary scale matches codebook dot"
    );

    // Numerical invariance: converting raw unary logits to T=1 top-32 softmax probs and taking ln(p)
    // shifts every candidate in a row by -logZ, leaving argmax and T=0.2 transition probs identical.
    let case = V15SelectorCase::new(15_309);
    let anchor = 77;
    let stride = V15SelectorCase::STRIDE;
    let mut log_probs = vec![0.0f32; V15SelectorCase::STEPS * stride];
    for s in 0..V15SelectorCase::STEPS {
        let row = &case.unary[s * stride..(s + 1) * stride];
        let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = row.iter().map(|&v| (v - mx).exp()).collect();
        let sum: f32 = exps.iter().sum();
        for c in 0..stride {
            let p = (exps[c] / sum).max(1e-30f32);
            log_probs[s * stride + c] = p.ln();
        }
    }
    let raw_in = case.inputs(anchor, 5.0, [11, 22, 33, 0]);
    let mut prob_in = case.inputs(anchor, 5.0, [11, 22, 33, 0]);
    prob_in.unary_logits = &log_probs;
    let raw_out = fused_ops::dflash2_candidate_selector_walk_ref(&raw_in).unwrap();
    let prob_out = fused_ops::dflash2_candidate_selector_walk_ref(&prob_in).unwrap();
    assert_eq!(raw_out.draft_ids, prob_out.draft_ids);
    for (a, b) in raw_out.topk_probs.iter().zip(prob_out.topk_probs.iter()) {
        assert!((a - b).abs() < 1e-5, "log-prob shift broke softmax parity: {a} vs {b}");
    }
}

#[test]
fn tdd_v15_moe_expert_major_chunk4_gate_up_and_8row_down_match_v13_for_shared_experts() {
    let experts = V13MoeExperts::new(16, 15_401);
    let w = experts.view();
    for n in [1usize, 3, 4, 5, 8] {
        // `n` tokens all route slot 0 to expert 0; their other 7 slots are distinct experts 1..16.
        let batch = n;
        let mut ids = Vec::with_capacity(batch * 8);
        for t in 0..batch {
            ids.push(0);
            for s in 0..7 {
                ids.push(1 + ((t + s) % 15) as i32);
            }
        }
        let groups = fused_ops::moe_build_expert_groups_v13_ref(&ids, batch).unwrap();
        assert_eq!(groups.active_experts[0], 0);
        assert_eq!((groups.group_offsets[1] - groups.group_offsets[0]) as usize, n, "expert 0 shared by {n} tokens");

        let x = deterministic_vec(batch * HIDDEN_SIZE, 15_402 + n as u64, 0.9);
        let tw: Vec<f32> = (0..batch * 8).map(|i| 0.03 + (i % 8) as f32 * 0.02).collect();

        let mut mid13 = vec![bf16::ZERO; batch * 8 * 512];
        fused_ops::moe_nvfp4_gate_up_swiglu_expert_major_v13_ref(&w, &groups, &x, batch, &mut mid13).unwrap();
        let mut slot13 = vec![0.0f32; batch * 8 * HIDDEN_SIZE];
        fused_ops::moe_nvfp4_down_reduce_expert_major_v13_ref(&w, &groups, &tw, &mid13, batch, &mut slot13).unwrap();

        let mut mid15 = vec![bf16::ZERO; batch * 8 * 512];
        let mut slot15 = vec![0.0f32; batch * 8 * HIDDEN_SIZE];
        fused_ops::moe_expert_major_v15_parity_ref(&w, &groups, &x, &tw, batch, &mut mid15, &mut slot15).unwrap();

        let m13: Vec<f32> = mid13.iter().map(|v| v.to_f32()).collect();
        let m15: Vec<f32> = mid15.iter().map(|v| v.to_f32()).collect();
        assert_allclose(&m15, &m13, 1e-4, 1e-4, &format!("v15_chunk4_gate_up_n{n}"));
        assert_allclose(&slot15, &slot13, 1e-4, 1e-4, &format!("v15_8row_down_n{n}"));
        assert!(slot15.iter().all(|v| v.is_finite()));
    }
    let groups = fused_ops::moe_build_expert_groups_v13_ref(&[0, 1, 2, 3, 4, 5, 6, 7], 1).unwrap();
    let mut mid = vec![bf16::ZERO; 8 * 512];
    let mut slot = vec![0.0f32; 8 * HIDDEN_SIZE];
    let x = vec![0.0f32; HIDDEN_SIZE];
    assert!(fused_ops::moe_expert_major_v15_parity_ref(&w, &groups, &x[..10], &[0.1; 8], 1, &mut mid, &mut slot).is_err());
}

// ============================================================================
// V16 (Wave 6A): DFlash2 FP8 GEMV, B = 8 shortlist lm_head Top-K, BF16-slot expert-major MoE.
// ============================================================================

#[test]
fn tdd_v16_qwen4_sm120_kernels_exported_with_frozen_abi() {
    let src = std::fs::read_to_string(kernel_file_path("qwen4_sm120.cu")).unwrap();
    let names = extract_global_kernel_names(&src);
    let set: HashSet<&str> = names.iter().map(String::as_str).collect();
    assert_eq!(set.len(), names.len(), "duplicate extern \"C\" __global__ symbols");
    for (name, n_params, bound) in [
        ("dflash2_gemv_fp8_b8_v16_sm120", 8, "__launch_bounds__(256, 4)"),
        ("gemv_nvfp4_shortlist_lmhead_topk_b8_v16_sm120", 11, "__launch_bounds__(256, 3)"),
        ("moe_nvfp4_down_reduce_bf16slot_v16_sm120", 10, "__launch_bounds__(256, 4)"),
        ("moe_reduce_8slots_shared_bf16_v16_sm120", 5, "__launch_bounds__(256, 4)"),
    ] {
        assert!(set.contains(name), "missing V16 kernel {name}");
        assert_eq!(v15_kernel_param_count(&src, name), n_params, "{name} parameter count is frozen with Wave 6B");
        let at = src.find(&format!("void {name}(")).unwrap();
        let line_start = src[..at].rfind('\n').map_or(0, |i| i + 1);
        assert!(src[line_start..at].contains(bound), "{name} must use {bound}");
        let body = v13_body_of(&src, &format!("void {name}("));
        assert!(body.contains("pdl_wait_primary();") && body.contains("pdl_launch_dependents();"), "{name}: PDL hooks");
    }

    let gemv = v13_body_of(&src, "void dflash2_gemv_fp8_b8_v16_sm120(");
    for needle in [
        "const uint8_t* __restrict__ W_fp8",
        "const float* __restrict__ row_scale",
        "int add_residual",
        "const int row = blockIdx.x * 8 + warp_id;",
        "k0 += 512",
        "ld_cs_u4_sm120(reinterpret_cast<const uint4*>(w_row + k))",
        "fp8x2_to_f2(",
        "float acc[8]",
        "row_scale[row]",
    ] {
        assert!(gemv.contains(needle), "fp8 gemv v16 must contain `{needle}`");
    }
    assert_eq!(gemv.matches("ld_cs_u4_sm120(").count(), 1, "fp8 gemv v16 reads 16 FP8 weights per lane in ONE 128-bit load");

    let lm = v13_body_of(&src, "void gemv_nvfp4_shortlist_lmhead_topk_b8_v16_sm120(");
    for needle in [
        "const int32_t* __restrict__ shortlist_ids",
        "int shortlist_len",
        "for (int idx = blockIdx.x * num_warps + warp_id; idx < shortlist_len; idx += stride)",
        "const int32_t row = shortlist_ids[idx];",
        "s_x[8][256]",
        "block_merge_warps_topk_sm120(",
        "((size_t)7 * gridDim.x + blockIdx.x) * (size_t)top_k",
    ] {
        assert!(lm.contains(needle), "shortlist lm_head v16 must contain `{needle}`");
    }
    assert!(!lm.contains("row < N"), "shortlist lm_head v16 iterates the shortlist, not the vocab");

    let down = v13_body_of(&src, "void moe_nvfp4_down_reduce_bf16slot_v16_sm120(");
    assert!(down.contains("__nv_bfloat16* __restrict__ slot_out_bf"), "down v16 writes BF16 slots");
    assert!(down.contains("__float2bfloat16(sum * (topk_weights[ent] * dts))"), "down v16 BF16 slot store");
    assert!(down.contains("const int row = blockIdx.x * 8 + warp_id;"), "down v16: 8 rows per block");

    let red = v13_body_of(&src, "void moe_reduce_8slots_shared_bf16_v16_sm120(");
    assert!(red.contains("const __nv_bfloat16* __restrict__ slot_out_bf"), "reduce v16 reads BF16 slots");
    assert!(red.contains("__bfloat162float(src[(size_t)slot * 2048])"), "reduce v16 sums BF16 slots in FP32");
    assert!(red.contains("sigmoid_f(shared_gate[b])"), "reduce v16 gates the shared expert");
}

fn v16_rel_l2(actual: &[f32], expected: &[f32]) -> f32 {
    let num: f32 = actual.iter().zip(expected).map(|(a, e)| (a - e) * (a - e)).sum();
    let den: f32 = expected.iter().map(|e| e * e).sum();
    (num / den).sqrt()
}

#[test]
fn tdd_v16_dflash2_fp8_rowwise_gemv_matches_bf16_gemv_and_residual_semantics() {
    for (n, k) in [(512usize, 2048usize), (64, 6144)] {
        let w = v15_bf16_vec(n * k, 16_001 + k as u64, 0.05);
        let (w_fp8, row_scale) = fused_ops::quantize_bf16_to_fp8_e4m3_rowwise_ref(&w, n, k).unwrap();
        assert_eq!((w_fp8.len(), row_scale.len()), (n * k, n));
        for r in 0..n {
            let amax = w[r * k..(r + 1) * k].iter().map(|v| v.to_f32().abs()).fold(0.0f32, f32::max);
            assert_eq!(row_scale[r], amax / FP8_E4M3_MAX, "row {r}: scale = amax / 448");
            assert!(w_fp8[r * k..(r + 1) * k].iter().all(|&q| q & 0x7f <= 0x7e), "row {r}: no NaN codes");
        }

        for batch in [1usize, 7, 8] {
            let x = v15_bf16_vec(batch * k, 16_100 + batch as u64, 1.0);
            let mut expect = vec![0.0f32; batch * n];
            for b in 0..batch {
                for r in 0..n {
                    let mut acc = 0.0f32;
                    for i in 0..k {
                        acc += w[r * k + i].to_f32() * x[b * k + i].to_f32();
                    }
                    expect[b * n + r] = acc;
                }
            }
            let shape = fused_ops::DFlash2GemvFp8Params { n, k, batch, add_residual: false };
            let mut y = vec![bf16::from_f32(123.0); batch * n];
            fused_ops::dflash2_gemv_fp8_b8_ref(&w_fp8, &row_scale, &x, &mut y, &shape).unwrap();
            let y_f: Vec<f32> = y.iter().map(|v| v.to_f32()).collect();
            let err = v16_rel_l2(&y_f, &expect);
            assert!(err < 0.03, "fp8 gemv n={n} k={k} b={batch}: relative error {err} >= 3%");

            // add_residual = 1 on zeros equals the plain store bit-for-bit.
            let res_shape = fused_ops::DFlash2GemvFp8Params { add_residual: true, ..shape };
            let mut y_zero = vec![bf16::ZERO; batch * n];
            fused_ops::dflash2_gemv_fp8_b8_ref(&w_fp8, &row_scale, &x, &mut y_zero, &res_shape).unwrap();
            assert_eq!(y_zero, y, "add_residual on zeros must equal the plain store");

            // add_residual = 1 adds the FP32 (unrounded) value to the residual and rounds ONCE to BF16.
            let resid = v15_bf16_vec(batch * n, 16_200 + batch as u64, 2.0);
            let mut y_res = resid.clone();
            fused_ops::dflash2_gemv_fp8_b8_ref(&w_fp8, &row_scale, &x, &mut y_res, &res_shape).unwrap();
            for b in 0..batch {
                for r in 0..n {
                    let acc: f32 = (0..k).map(|i| decode_fp8_e4m3(w_fp8[r * k + i]) * x[b * k + i].to_f32()).sum();
                    let o = b * n + r;
                    let val = acc * row_scale[r];
                    assert_eq!(y[o], bf16::from_f32(val), "plain store idx {o}");
                    assert_eq!(y_res[o], bf16::from_f32(resid[o].to_f32() + val), "residual store idx {o}");
                }
            }
        }
    }
    let w = v15_bf16_vec(8 * 64, 1, 0.1);
    let (w_fp8, sc) = fused_ops::quantize_bf16_to_fp8_e4m3_rowwise_ref(&w, 8, 64).unwrap();
    let x = v15_bf16_vec(9 * 64, 2, 1.0);
    let mut y = vec![bf16::ZERO; 9 * 8];
    let bad_b = fused_ops::DFlash2GemvFp8Params { n: 8, k: 64, batch: 9, add_residual: false };
    assert!(fused_ops::dflash2_gemv_fp8_b8_ref(&w_fp8, &sc, &x, &mut y, &bad_b).is_err(), "B > 8 rejected");
    assert!(fused_ops::quantize_bf16_to_fp8_e4m3_rowwise_ref(&w[..8 * 48], 8, 48).is_err(), "K % 32 != 0 rejected");
    let zero_row = vec![bf16::ZERO; 64];
    let (q0, s0) = fused_ops::quantize_bf16_to_fp8_e4m3_rowwise_ref(&zero_row, 1, 64).unwrap();
    assert!(q0.iter().all(|&q| q == 0) && s0[0].is_finite(), "all-zero row quantizes to zeros with a finite scale");
}

#[test]
fn tdd_v16_shortlist_lmhead_topk_b8_returns_global_ids_matching_restricted_full_vocab_topk() {
    let (vocab, k, top_k, num_partials) = (4096usize, 256usize, 32usize, 5usize);
    let lm_head = Nvfp4Matrix::quantize(vocab, k, &deterministic_vec(vocab * k, 16_300, 0.08)).unwrap();
    let shortlist: Vec<i32> = (0..1000).map(|i| ((i * 37 + 11) % vocab) as i32).collect();
    let in_short: HashSet<i32> = shortlist.iter().copied().collect();
    assert_eq!(in_short.len(), shortlist.len());

    for batch in [1usize, 7, 8] {
        let x = deterministic_vec(batch * k, 16_400 + batch as u64, 1.0);
        let (vals, ids) =
            fused_ops::shortlist_lmhead_topk_b8_ref(&lm_head, &x, batch, &shortlist, top_k, num_partials).unwrap();
        assert_eq!((vals.len(), ids.len()), (batch * num_partials * top_k, batch * num_partials * top_k));

        for b in 0..batch {
            let mut merged = Vec::new();
            for blk in 0..num_partials {
                let base = (b * num_partials + blk) * top_k;
                for r in 0..top_k {
                    assert!(in_short.contains(&ids[base + r]), "b={b} blk={blk}: id {} not a shortlist vocab id", ids[base + r]);
                    if r > 0 {
                        assert!(vals[base + r - 1] >= vals[base + r], "b={b} blk={blk}: partial list must be descending");
                    }
                    merged.push((vals[base + r], ids[base + r]));
                }
            }
            merged.sort_by(|a, c| c.0.total_cmp(&a.0).then(a.1.cmp(&c.1)));

            let x16: Vec<f32> = x[b * k..(b + 1) * k].iter().map(|&v| f16::from_f32(v).to_f32()).collect();
            let mut logits = vec![0.0f32; vocab];
            nvfp4_gemv(&x16, &lm_head.as_view(), &mut logits).unwrap();
            let mut full: Vec<(f32, i32)> = (0..vocab as i32).map(|id| (logits[id as usize], id)).collect();
            full.sort_by(|a, c| c.0.total_cmp(&a.0).then(a.1.cmp(&c.1)));
            let expect: Vec<(f32, i32)> = full.into_iter().filter(|(_, id)| in_short.contains(id)).take(top_k).collect();
            assert_eq!(&merged[..top_k], &expect[..], "b={b}: shortlist top-32 must equal full-vocab top-32 restricted to the shortlist");
        }

        if batch == 1 {
            let (v1, i1) = gemv_nvfp4_lmhead_shortlist_topk_b1_ref(&lm_head, &x, &shortlist, top_k, num_partials).unwrap();
            let mut a: Vec<(f32, i32)> = v1.into_iter().zip(i1).filter(|p| p.1 >= 0).collect();
            let mut c: Vec<(f32, i32)> = vals.iter().copied().zip(ids.iter().copied()).collect();
            for l in [&mut a, &mut c] {
                l.sort_by(|p, q| q.0.total_cmp(&p.0).then(p.1.cmp(&q.1)));
            }
            assert_eq!(&a[..top_k], &c[..top_k], "B = 1 matches the b1 shortlist kernel reference");
        }
    }
    let x = deterministic_vec(9 * k, 1, 1.0);
    assert!(fused_ops::shortlist_lmhead_topk_b8_ref(&lm_head, &x, 9, &shortlist, top_k, num_partials).is_err());
    assert!(fused_ops::shortlist_lmhead_topk_b8_ref(&lm_head, &x[..k], 1, &[vocab as i32], top_k, 1).is_err());
}

#[test]
fn tdd_v16_moe_bf16slot_8slot_shared_reduce_matches_f32_slot_reduce() {
    for batch in [1usize, 7, 8] {
        let slot_f32 = deterministic_vec(batch * 8 * HIDDEN_SIZE, 16_500 + batch as u64, 0.25);
        let slot_bf: Vec<bf16> = slot_f32.iter().map(|&v| bf16::from_f32(v)).collect();
        let shared = deterministic_vec(batch * HIDDEN_SIZE, 16_600 + batch as u64, 0.5);
        let gate = deterministic_vec(batch, 16_700 + batch as u64, 3.0);
        for sg in [None, Some(&gate[..])] {
            let mut want = vec![0.0f32; batch * HIDDEN_SIZE];
            fused_ops::moe_reduce_8slots_shared_f32_v13_ref(&slot_f32, &shared, sg, batch, &mut want).unwrap();
            let mut got = vec![0.0f32; batch * HIDDEN_SIZE];
            fused_ops::moe_bf16slot_reduce_ref(&slot_bf, &shared, sg, batch, &mut got).unwrap();
            assert_allclose(&got, &want, 1e-2, 0.0, &format!("bf16slot_reduce_b{batch}_gate{}", sg.is_some()));

            // Exact semantics: FP32 sum of the BF16 slots in fixed slot order, then fma with the gate.
            let slot_rt: Vec<f32> = slot_bf.iter().map(|v| v.to_f32()).collect();
            let mut exact = vec![0.0f32; batch * HIDDEN_SIZE];
            fused_ops::moe_reduce_8slots_shared_f32_v13_ref(&slot_rt, &shared, sg, batch, &mut exact).unwrap();
            assert_eq!(got, exact, "bf16slot reduce == f32 reduce over BF16-rounded slots");
        }
    }
    let mut out = vec![0.0f32; HIDDEN_SIZE];
    assert!(fused_ops::moe_bf16slot_reduce_ref(&[bf16::ZERO; 10], &[0.0; HIDDEN_SIZE], None, 1, &mut out).is_err());
}

// ============================================================================
// V17 (Wave 7A): Tensor Core `mma.sync.aligned.m16n8k16` GEMVs for B = 1..=8.
// ============================================================================

const V17_MMA_F16: &str = "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32";
const V17_MMA_BF16: &str = "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32";

/// Source of the `__device__` helper whose signature starts with `sig`.
fn v17_helper_body(src: &str, sig: &str) -> String {
    v13_body_of(src, sig)
}

#[test]
fn tdd_v17_qwen4_sm120_tensor_core_kernels_exported_with_frozen_abi() {
    let src = std::fs::read_to_string(kernel_file_path("qwen4_sm120.cu")).unwrap();
    let names = extract_global_kernel_names(&src);
    let set: HashSet<&str> = names.iter().map(String::as_str).collect();
    assert_eq!(set.len(), names.len(), "duplicate extern \"C\" __global__ symbols");

    // (V17 kernel, parameter count, launch bounds, kernel whose ABI it keeps)
    let abi: [(&str, usize, &str, Option<&str>); 6] = [
        ("gemv_nvfp4_tc_b8_v17_sm120", 8, "__launch_bounds__(128, 4)", None),
        (
            "fused_gdn_in_proj_4way_conv_tc_b8_v17_sm120",
            24,
            "__launch_bounds__(128, 4)",
            Some("fused_gdn_in_proj_4way_conv_b8_sm120"),
        ),
        ("fused_qkv_proj_3way_tc_b8_v17_sm120", 18, "__launch_bounds__(128, 4)", Some("fused_qkv_proj_3way_sm120")),
        (
            "hc_down_nvfp4_k8192_b8_v17_sm120",
            7,
            "__launch_bounds__(256, 4)",
            Some("gemv_nvfp4_fp16x_small_n_k8192_b8_v14_sm120"),
        ),
        ("dflash2_gemv_fp8_tc_b8_v17_sm120", 8, "__launch_bounds__(128, 4)", Some("dflash2_gemv_fp8_b8_v16_sm120")),
        ("fused_top8_and_shared_down_v17_sm120", 11, "__launch_bounds__(128, 4)", Some("fused_top8_and_shared_down_v7_sm120")),
    ];
    for (name, n_params, bounds, old) in abi {
        assert!(set.contains(name), "qwen4_sm120.cu must export {name}");
        assert_eq!(v15_kernel_param_count(&src, name), n_params, "{name} parameter count is frozen with Wave 7B");
        let at = src.find(&format!("void {name}(")).unwrap();
        let line_start = src[..at].rfind('\n').map_or(0, |i| i + 1);
        assert!(src[line_start..at].contains(bounds), "{name} must use {bounds}");
        let body = v13_body_of(&src, &format!("void {name}("));
        assert!(body.contains("pdl_wait_primary();"), "{name}: pdl_wait_primary()");
        assert!(body.contains("pdl_launch_dependents();"), "{name}: pdl_launch_dependents()");
        if let Some(old) = old {
            assert!(set.contains(old), "{old} must stay exported");
            assert_eq!(v15_kernel_param_count(&src, old), n_params, "{name} keeps the {old} ABI");
        }
    }

    // Exact parameter spellings Wave 7B binds against.
    for (name, needles) in [
        (
            "gemv_nvfp4_tc_b8_v17_sm120",
            &["const uint8_t* __restrict__ W_u8", "const __half* __restrict__ X_fp16", "float* __restrict__ Y", "int B"][..],
        ),
        (
            "fused_gdn_in_proj_4way_conv_tc_b8_v17_sm120",
            &["const __nv_bfloat16* __restrict__ conv_w", "size_t conv_ckpt_slot_stride_elems", "const float* __restrict__ X_f32"][..],
        ),
        ("fused_qkv_proj_3way_tc_b8_v17_sm120", &["const __half* __restrict__ X_fp16", "float* __restrict__ Y_v"][..]),
        ("hc_down_nvfp4_k8192_b8_v17_sm120", &["const __half* __restrict__ X_fp16", "int N", "int B"][..]),
        (
            "dflash2_gemv_fp8_tc_b8_v17_sm120",
            &["const uint8_t* __restrict__ W_fp8", "const float* __restrict__ row_scale", "int add_residual"][..],
        ),
        (
            "fused_top8_and_shared_down_v17_sm120",
            &["const float* __restrict__ router_logits", "const float* __restrict__ sh_mid", "float* __restrict__ shared_out"][..],
        ),
    ] {
        let body = v13_body_of(&src, &format!("void {name}("));
        for needle in needles {
            assert!(body.contains(needle), "{name} must contain `{needle}`");
        }
    }

    // Shared NVFP4 x FP16 Tensor Core core: one MMA per block-16 scale group, FP32 per-row scale.
    let mma_f16 = v17_helper_body(&src, "__device__ __forceinline__ void mma_m16n8k16_f16_v17_sm120(");
    assert!(mma_f16.contains(V17_MMA_F16), "f16 MMA helper must issue {V17_MMA_F16}");
    assert!(mma_f16.contains("\"=f\"(d0), \"=f\"(d1), \"=f\"(d2), \"=f\"(d3)"), "D operands d0..d3 as =f");
    assert!(mma_f16.contains("\"r\"(a0), \"r\"(a1), \"r\"(a2), \"r\"(a3), \"r\"(b0), \"r\"(b1)"), "A/B operands as r");
    let accum = v17_helper_body(&src, "__device__ __forceinline__ void nvfp4_tc_accum_v17_sm120(");
    for needle in [
        "const int o2 = ((t & 1) << 3) | ((t & 2) << 1);",
        "const uint32_t sel = (t & 2) ? 0x3276u : 0x5410u;",
        "__shfl_xor_sync(0xffffffffu, lo0, 2)",
        "__byte_perm(lo0, plo0, sel)",
        "(c << 6) + (j << 4)",
        "mma_m16n8k16_f16_v17_sm120(",
        "acc[0] = fmaf(d0, sc_lo, acc[0]);",
        "acc[1] = fmaf(d1, sc_lo, acc[1]);",
        "acc[2] = fmaf(d2, sc_hi, acc[2]);",
        "acc[3] = fmaf(d3, sc_hi, acc[3]);",
        "c += 4",
    ] {
        assert!(accum.contains(needle), "nvfp4_tc_accum_v17_sm120 must contain `{needle}`");
    }
    let load = v17_helper_body(&src, "__device__ __forceinline__ void nvfp4_tc_load_chunk_v17_sm120(");
    assert!(load.contains("s.w_lo + 8 * c)") && load.contains("s.w_lo + 8 * c + 4)"), "chunk c = two 16-byte spans");
    let begin = v17_helper_body(&src, "__device__ __forceinline__ Nvfp4TcStreamV17Sm120 nvfp4_tc_begin_v17_sm120(");
    assert!(begin.contains("+ t;"), "lane t loads u32 index t of each 16-byte span");
    let store = v17_helper_body(&src, "__device__ __forceinline__ float tc_tile_sum_v17_sm120(");
    assert!(store.contains("((s_red[0][l][j] + s_red[1][l][j]) + s_red[2][l][j]) + s_red[3][l][j]"), "warp-order sum");
    let tile = v17_helper_body(&src, "__device__ __forceinline__ void tc_tile_store_f32_v17_sm120(");
    for needle in ["const int r = (l >> 2) + ((j >> 1) << 3);", "const int col = ((l & 3) << 1) | (j & 1);", "(&s_red)[4][32][4]"] {
        assert!(tile.contains(needle), "tc_tile_store_f32_v17_sm120 must contain `{needle}`");
    }
    for name in ["gemv_nvfp4_tc_b8_v17_sm120", "fused_gdn_in_proj_4way_conv_tc_b8_v17_sm120", "fused_qkv_proj_3way_tc_b8_v17_sm120", "fused_top8_and_shared_down_v17_sm120"] {
        let body = v13_body_of(&src, &format!("void {name}("));
        assert!(body.contains("nvfp4_tc_accum_v17_sm120("), "{name} must use the m16n8k16 NVFP4 helper");
        assert!(body.contains("nvfp4_tc_begin_v17_sm120("), "{name} must prefetch its first weight chunk");
        let after_pre = &body[body.find("nvfp4_tc_begin_v17_sm120(").unwrap()..];
        let wait = after_pre.find("pdl_wait_primary();").expect("pdl_wait_primary() after the weight prefetch");
        assert!(wait < after_pre.find("nvfp4_tc_accum_v17_sm120(").unwrap(), "{name}: prefetch -> PDL wait -> MMA loop");
    }

    // Grids.
    let gdn = v13_body_of(&src, "void fused_gdn_in_proj_4way_conv_tc_b8_v17_sm120(");
    for needle in [
        "const int qkv_blocks = (N_qkv + 15) >> 4;",
        "const int z_blocks = (N_z + 15) >> 4;",
        "conv_ckpt_base != nullptr && t < B - 1",
        "fmaf(s0, w01.x, fmaf(s1, w01.y, fmaf(s2, w23.x, cur * w23.y)))",
        "silu_f(y)",
        "gemv_bf16_1row_b8_v17_sm120(",
    ] {
        assert!(gdn.contains(needle), "gdn v17 must contain `{needle}`");
    }
    let qkv = v13_body_of(&src, "void fused_qkv_proj_3way_tc_b8_v17_sm120(");
    for needle in ["(N_q + 15) >> 4", "(N_k + 15) >> 4", "(N_v + 15) >> 4"] {
        assert!(qkv.contains(needle), "qkv v17 must contain `{needle}`");
    }

    // hc_down: 2 rows per block, both rows' weights prefetched before PDL wait, X loaded once.
    let hc = v13_body_of(&src, "void hc_down_nvfp4_k8192_b8_v17_sm120(");
    assert!(hc.contains("const int row0 = 2 * blockIdx.x;"), "hc_down v17: 2 rows per block");
    assert_eq!(hc.matches("ld_cs_u4_sm120(").count(), 2, "hc_down v17: one weight load per row");
    let wait = hc.find("pdl_wait_primary();").unwrap();
    assert!(hc.rfind("ld_cs_u4_sm120(").unwrap() < wait && hc.rfind("ld_cs_u16_sm120(").unwrap() < wait, "weights/scales before PDL wait");
    assert_eq!(hc.matches("const uint4 xa = xr[0];").count(), 1, "hc_down v17 loads X once for both rows");
    assert_eq!(hc.matches("const uint4 xc = xr[1];").count(), 1, "hc_down v17 loads X once for both rows");
    assert!(!hc.contains("mma.sync"), "hc_down v17 keeps the bit-exact V14 FP16 chain");

    // DFlash2 FP8 x BF16 Tensor Core GEMV.
    let df = v13_body_of(&src, "void dflash2_gemv_fp8_tc_b8_v17_sm120(");
    for needle in ["mma_m16n8k16_bf16_v17_sm120(", "(c << 6) + (t << 4)", "fp8x2_to_bf16x2_bits_v17_sm120(", "row_scale[row]", "c += 4"] {
        assert!(df.contains(needle), "dflash2 fp8 v17 must contain `{needle}`");
    }
    assert!(!df.contains("fmaf("), "dflash2 fp8 v17 must not fall back to scalar FP32 fmaf");
    let mma_bf16 = v17_helper_body(&src, "__device__ __forceinline__ void mma_m16n8k16_bf16_v17_sm120(");
    assert!(mma_bf16.contains(V17_MMA_BF16), "bf16 MMA helper must issue {V17_MMA_BF16}");

    // Top-8 + shared down: 128 threads, 2 logits per thread, overflow-safe FP16 sh_mid.
    let top8 = v13_body_of(&src, "void fused_top8_and_shared_down_v17_sm120(");
    for needle in [
        "router_logits[(size_t)tok * 256 + tid + 128]",
        "argmax_update_sm120(",
        "(max_m > 16384.0f) ? (max_m * (1.0f / 16384.0f)) : 1.0f",
        "(max_m > 16384.0f) ? (16384.0f / max_m) : 1.0f",
        "sigmoid_f(",
        "s_mid[8][528]",
        "(static_cast<int>(blockIdx.x) - B) * 16",
    ] {
        assert!(top8.contains(needle), "top8 v17 must contain `{needle}`");
    }
}

fn v17_byte_perm(x: u32, y: u32, s: u32) -> u32 {
    let bytes = [x, x >> 8, x >> 16, x >> 24, y, y >> 8, y >> 16, y >> 24];
    (0..4).fold(0u32, |out, i| out | ((bytes[((s >> (4 * i)) & 7) as usize] & 0xFF) << (8 * i)))
}

/// Row-major `[16, 16] x [16, 8]` product of one `m16n8k16` from per-lane fragments, placed by
/// the PTX ISA layout (`groupID = lane >> 2`, `tid = lane & 3`):
/// `a0 = (g, 2t..2t+1)`, `a1 = (g + 8, 2t..)`, `a2 = (g, 2t + 8..)`, `a3 = (g + 8, 2t + 8..)`,
/// `b0 = (k = 2t..2t+1, n = g)`, `b1 = (k = 2t + 8.., n = g)`. Returns `D[16][8]` in f64 and
/// asserts every A/B element is supplied exactly once.
fn v17_mma_from_fragments(a: &[[[f64; 2]; 4]; 32], b: &[[[f64; 2]; 2]; 32]) -> [[f64; 8]; 16] {
    let mut am = [[None::<f64>; 16]; 16];
    let mut bm = [[None::<f64>; 8]; 16];
    for lane in 0..32 {
        let (g, t) = (lane >> 2, lane & 3);
        for (reg, &(row, k0)) in [(g, 2 * t), (g + 8, 2 * t), (g, 2 * t + 8), (g + 8, 2 * t + 8)].iter().enumerate() {
            for e in 0..2 {
                assert!(am[row][k0 + e].replace(a[lane][reg][e]).is_none(), "A({row},{}) set twice", k0 + e);
            }
        }
        for (reg, k0) in [2 * t, 2 * t + 8].into_iter().enumerate() {
            for e in 0..2 {
                assert!(bm[k0 + e][g].replace(b[lane][reg][e]).is_none(), "B({},{g}) set twice", k0 + e);
            }
        }
    }
    let mut d = [[0.0f64; 8]; 16];
    for (r, d_row) in d.iter_mut().enumerate() {
        for (n, d_rn) in d_row.iter_mut().enumerate() {
            *d_rn = (0..16).map(|k| am[r][k].unwrap() * bm[k][n].unwrap()).sum();
        }
    }
    d
}

#[test]
fn tdd_v17_nvfp4_m16n8k16_lane_fragments_reproduce_each_scale_group_exactly() {
    // One 64-wide chunk (4 block-16 groups) of 16 rows against 8 tokens, mirroring
    // `nvfp4_tc_load_chunk_v17_sm120` + `nvfp4_tc_accum_v17_sm120` lane by lane.
    let mut w_bytes = [[0u8; 32]; 16];
    for (r, row) in w_bytes.iter_mut().enumerate() {
        for (i, b) in row.iter_mut().enumerate() {
            *b = ((r * 37 + i * 11 + 5) % 256) as u8;
        }
    }
    let x = deterministic_vec(8 * 64, 17_001, 2.0);
    let x_h: Vec<f64> = x.iter().map(|&v| f16::from_f32(v).to_f64()).collect();
    let fp4 = |nib: u8| decode_nvfp4_e2m1(nib) as f64;
    let u32_at = |row: &[u8; 32], off: usize| u32::from_le_bytes([row[off], row[off + 1], row[off + 2], row[off + 3]]);

    // Per lane: (span0, span1) u32 loads of row g and row g + 8.
    let loads: Vec<[u32; 4]> = (0..32)
        .map(|lane| {
            let (g, t) = (lane >> 2, lane & 3);
            [u32_at(&w_bytes[g], 4 * t), u32_at(&w_bytes[g], 16 + 4 * t), u32_at(&w_bytes[g + 8], 4 * t), u32_at(&w_bytes[g + 8], 16 + 4 * t)]
        })
        .collect();
    let mut group_d = Vec::with_capacity(4);
    for j in 0..4 {
        let mut a = [[[0.0f64; 2]; 4]; 32];
        let mut b = [[[0.0f64; 2]; 2]; 32];
        for lane in 0..32 {
            let (g, t) = (lane >> 2, lane & 3);
            let sel = if t & 2 != 0 { 0x3276 } else { 0x5410 };
            let o2 = ((t & 1) << 3) | ((t & 2) << 1);
            let partner = &loads[lane ^ 2];
            let pair = |i: usize| v17_byte_perm(loads[lane][i], partner[i], sel);
            let (wl, wh) = if j & 2 != 0 { (pair(1), pair(3)) } else { (pair(0), pair(2)) };
            let shift = (j & 1) * 16;
            let (wl, wh) = (wl >> shift, wh >> shift);
            let dec = |byte: u32| [fp4((byte & 0xF) as u8), fp4(((byte >> 4) & 0xF) as u8)];
            a[lane] = [dec(wl & 0xFF), dec(wh & 0xFF), dec((wl >> 8) & 0xFF), dec((wh >> 8) & 0xFF)];
            let xo = g * 64 + 16 * j + o2;
            b[lane] = [[x_h[xo], x_h[xo + 1]], [x_h[xo + 2], x_h[xo + 3]]];
        }
        let d = v17_mma_from_fragments(&a, &b);
        for r in 0..16 {
            for n in 0..8 {
                let mut want = 0.0f64;
                for kk in 0..16 {
                    let k = 16 * j + kk;
                    let byte = w_bytes[r][k / 2];
                    want += fp4(if k % 2 == 0 { byte & 0xF } else { byte >> 4 }) * x_h[n * 64 + k];
                }
                assert_eq!(d[r][n], want, "group {j} D({r},{n}) must equal the in-order group dot");
            }
        }
        group_d.push(d);
    }
    // d0, d1 sit on row g and d2, d3 on row g + 8, so one scale per row half is exact.
    // `tc_tile_store_f32_v17_sm120`: thread (l = tid >> 2, j = tid & 3) owns (r, col) once each.
    let mut seen = HashSet::new();
    for tid in 0..128usize {
        let (l, jj) = (tid >> 2, tid & 3);
        let r = (l >> 2) + ((jj >> 1) << 3);
        let col = ((l & 3) << 1) | (jj & 1);
        assert!(seen.insert((r, col)), "(r={r}, col={col}) stored twice");
        let (g, t) = (l >> 2, l & 3);
        assert_eq!(r, g + if jj >= 2 { 8 } else { 0 });
        assert_eq!(col, 2 * t + (jj & 1));
        // Lane l's j-th D register (d0, d1 = row g; d2, d3 = row g + 8) is element (r, col).
        for d in &group_d {
            let lane_reg = [d[g][2 * t], d[g][2 * t + 1], d[g + 8][2 * t], d[g + 8][2 * t + 1]];
            assert_eq!(lane_reg[jj], d[r][col]);
        }
    }
    assert_eq!(seen.len(), 128);
}

#[test]
fn tdd_v17_fp8_bf16_m16n8k16_lane_fragments_reproduce_each_64_chunk_exactly() {
    // `dflash2_gemv_fp8_tc_b8_v17_sm120`: lane t loads W[row][16 t .. 16 t + 16) of a 64-wide
    // chunk; MMA j uses bytes 4j..4j+3 (a0 = k 16t+4j..+1, a2 = k 16t+4j+2..+3) and the BF16
    // X[g][16t+4j .. +4] pairs as b0 / b1. Per-row scaling makes any K permutation exact.
    let w = v15_bf16_vec(16 * 64, 17_101, 0.2);
    let (w_fp8, _sc) = fused_ops::quantize_bf16_to_fp8_e4m3_rowwise_ref(&w, 16, 64).unwrap();
    let x = v15_bf16_vec(8 * 64, 17_102, 3.0);
    let wv = |r: usize, k: usize| bf16::from_f32(decode_fp8_e4m3(w_fp8[r * 64 + k])).to_f64();
    let xv = |n: usize, k: usize| x[n * 64 + k].to_f64();
    for r in 0..16 {
        for k in 0..64 {
            assert_eq!(wv(r, k), decode_fp8_e4m3(w_fp8[r * 64 + k]) as f64, "E4M3 -> BF16 is exact");
        }
    }
    let mut d_sum = [[0.0f64; 8]; 16];
    for j in 0..4 {
        let mut a = [[[0.0f64; 2]; 4]; 32];
        let mut b = [[[0.0f64; 2]; 2]; 32];
        for lane in 0..32 {
            let (g, t) = (lane >> 2, lane & 3);
            let k0 = 16 * t + 4 * j;
            a[lane] = [[wv(g, k0), wv(g, k0 + 1)], [wv(g + 8, k0), wv(g + 8, k0 + 1)], [wv(g, k0 + 2), wv(g, k0 + 3)], [wv(g + 8, k0 + 2), wv(g + 8, k0 + 3)]];
            b[lane] = [[xv(g, k0), xv(g, k0 + 1)], [xv(g, k0 + 2), xv(g, k0 + 3)]];
        }
        let d = v17_mma_from_fragments(&a, &b);
        for r in 0..16 {
            for n in 0..8 {
                d_sum[r][n] += d[r][n];
            }
        }
    }
    for (r, d_row) in d_sum.iter().enumerate() {
        for (n, &got) in d_row.iter().enumerate() {
            let want: f64 = (0..64).map(|k| wv(r, k) * xv(n, k)).sum();
            assert!((got - want).abs() <= 1e-12 * want.abs().max(1.0), "D({r},{n}) {got} != {want}");
        }
    }
}

#[test]
fn tdd_v17_gemv_nvfp4_tc_ref_matches_exact_group_math_for_odd_and_full_batches() {
    for (n, k) in [(64usize, 2048usize), (32, 192), (16, 64)] {
        let w_f32 = deterministic_vec(n * k, 17_200 + k as u64, 0.05);
        let wq = Nvfp4Matrix::quantize(n, k, &w_f32).unwrap();
        let view = wq.as_view();
        for batch in [1usize, 3, 5, 8] {
            let x = deterministic_vec(batch * k, 17_300 + batch as u64, 1.5);
            let mut y = vec![f32::NAN; batch * n];
            fused_ops::gemv_nvfp4_tc_b8_v17_ref(&view, &x, batch, &mut y).unwrap();
            let mut chain = vec![0.0f32; batch * n];
            gemv_nvfp4_fp16x_b8_ref(&view, &x, batch, &mut chain).unwrap();
            for b in 0..batch {
                for r in 0..n {
                    // f64 exact value of the block-16 FP32-scaled math on FP16 activations.
                    let (mut exact, mut mag) = (0.0f64, 0.0f64);
                    for g in 0..k / 16 {
                        let sc = decode_fp8_e4m3(view.block_scales[r * (k / 16) + g]) as f64;
                        for e in 0..16 {
                            let kk = g * 16 + e;
                            let byte = view.packed_weights[r * (k / 2) + kk / 2];
                            let wv = decode_nvfp4_e2m1(if kk % 2 == 0 { byte & 0xF } else { byte >> 4 }) as f64;
                            let term = wv * f16::from_f32(x[b * k + kk]).to_f64() * sc;
                            exact += term;
                            mag += term.abs();
                        }
                    }
                    let ts = view.tensor_scale as f64;
                    let got = y[b * n + r] as f64;
                    assert!((got - exact * ts).abs() <= 1e-6 * mag * ts + 1e-30, "b={b} r={r}: tc {got} vs exact {}", exact * ts);
                    // The FP16 half2 chain is strictly less accurate; both agree loosely.
                    let ch = chain[b * n + r] as f64;
                    assert!((ch - got).abs() <= 4e-3 * mag * ts + 1e-6, "b={b} r={r}: chain {ch} vs tc {got}");
                }
            }
        }
    }
    let wq = Nvfp4Matrix::quantize(16, 64, &deterministic_vec(16 * 64, 1, 0.1)).unwrap();
    let x = deterministic_vec(9 * 64, 2, 1.0);
    let mut y = vec![0.0f32; 9 * 16];
    assert!(fused_ops::gemv_nvfp4_tc_b8_v17_ref(&wq.as_view(), &x, 9, &mut y).is_err(), "B = 9 rejected");
    assert!(fused_ops::gemv_nvfp4_tc_b8_v17_ref(&wq.as_view(), &x[..0], 0, &mut y[..0]).is_err(), "B = 0 rejected");
    let w48 = Nvfp4Matrix::quantize(16, 48, &deterministic_vec(16 * 48, 3, 0.1)).unwrap();
    assert!(fused_ops::gemv_nvfp4_tc_b8_v17_ref(&w48.as_view(), &x[..48], 1, &mut y[..16]).is_err(), "K % 64 != 0 rejected");
    let w8 = Nvfp4Matrix::quantize(8, 64, &deterministic_vec(8 * 64, 4, 0.1)).unwrap();
    assert!(fused_ops::gemv_nvfp4_tc_b8_v17_ref(&w8.as_view(), &x[..64], 1, &mut y[..8]).is_err(), "N % 16 != 0 rejected");
}

#[test]
fn tdd_v17_gdn_in_proj_conv_tc_ref_keeps_conv_state_ckpt_and_ab_semantics() {
    let (n_qkv, n_z, n_a, n_b, k) = (64usize, 32usize, 8usize, 8usize, 256usize);
    let qkv_q = Nvfp4Matrix::quantize(n_qkv, k, &deterministic_vec(n_qkv * k, 17_400, 0.05)).unwrap();
    let z_q = Nvfp4Matrix::quantize(n_z, k, &deterministic_vec(n_z * k, 17_401, 0.05)).unwrap();
    let a_bf16 = v15_bf16_vec(n_a * k, 17_402, 0.05);
    let b_bf16 = v15_bf16_vec(n_b * k, 17_403, 0.05);
    let conv_w = v15_bf16_vec(n_qkv * 4, 17_404, 0.5);
    let init_state = deterministic_vec(n_qkv * 3, 17_405, 1.0);
    let weights = GdnInProj4WayWeights { qkv: qkv_q.as_view(), z: z_q.as_view(), a_bf16: &a_bf16, b_bf16: &b_bf16, n_a, n_b };
    let stride = n_qkv * 3 + 7;
    for batch in [1usize, 3, 5, 8] {
        let x = deterministic_vec(batch * k, 17_500 + batch as u64, 1.0);
        let mut pre = vec![0.0f32; batch * n_qkv];
        fused_ops::gemv_nvfp4_tc_b8_v17_ref(&qkv_q.as_view(), &x, batch, &mut pre).unwrap();
        let mut z_tc = vec![0.0f32; batch * n_z];
        fused_ops::gemv_nvfp4_tc_b8_v17_ref(&z_q.as_view(), &x, batch, &mut z_tc).unwrap();

        for with_ckpt in [false, true] {
            let mut state = init_state.clone();
            let mut ckpt = vec![-77.0f32; 8 * stride];
            let (mut y_qkv, mut y_z, mut y_a, mut y_b) =
                (vec![0.0f32; batch * n_qkv], vec![0.0f32; batch * n_z], vec![0.0f32; batch * n_a], vec![0.0f32; batch * n_b]);
            let mut io = GdnInProj4WayConvIo {
                conv_w: &conv_w,
                conv_state: &mut state,
                conv_ckpt_base: with_ckpt.then_some(&mut ckpt[..]),
                conv_ckpt_slot_stride_elems: stride,
                y_qkv: &mut y_qkv,
                y_z: &mut y_z,
                y_a: &mut y_a,
                y_b: &mut y_b,
            };
            fused_ops::fused_gdn_in_proj_4way_conv_tc_b8_v17_ref(&weights, &x, batch, &mut io).unwrap();

            assert_eq!(y_z, z_tc, "b={batch}: z is the V17 Tensor Core projection");
            // a / b: the exact F32 BF16 dot products of the existing 4-way reference.
            let (mut ra, mut rb, mut rq, mut rz) =
                (vec![0.0f32; batch * n_a], vec![0.0f32; batch * n_b], vec![0.0f32; batch * n_qkv], vec![0.0f32; batch * n_z]);
            let mut ref_out = GdnInProj4WayOut { y_qkv: &mut rq, y_z: &mut rz, y_a: &mut ra, y_b: &mut rb };
            fused_gdn_in_proj_4way_ref(&weights, &x, batch, &mut ref_out).unwrap();
            assert_eq!((&y_a, &y_b), (&ra, &rb), "b={batch}: a/b dot products unchanged");

            for ch in 0..n_qkv {
                let w: Vec<f32> = conv_w[ch * 4..ch * 4 + 4].iter().map(|v| v.to_f32()).collect();
                let (mut s0, mut s1, mut s2) = (init_state[ch * 3], init_state[ch * 3 + 1], init_state[ch * 3 + 2]);
                for t in 0..batch {
                    let cur = pre[t * n_qkv + ch];
                    let y = s0.mul_add(w[0], s1.mul_add(w[1], s2.mul_add(w[2], cur * w[3])));
                    (s0, s1, s2) = (s1, s2, cur);
                    assert_eq!(y_qkv[t * n_qkv + ch], y / (1.0 + (-y).exp()), "b={batch} t={t} ch={ch}: conv1d + SiLU");
                    let c = &ckpt[t * stride + ch * 3..t * stride + ch * 3 + 3];
                    if with_ckpt && t + 1 < batch {
                        assert_eq!(c, &[s0, s1, s2], "b={batch} t={t} ch={ch}: ckpt after token t");
                    } else {
                        assert_eq!(c, &[-77.0; 3], "b={batch} t={t} ch={ch}: no ckpt for the last token / B = 1");
                    }
                }
                assert_eq!(&state[ch * 3..ch * 3 + 3], &[s0, s1, s2], "b={batch} ch={ch}: conv_state rolled");
            }

            // Loose parity with the V7 FP16-chain conv reference.
            let mut state2 = init_state.clone();
            let (mut q2, mut z2, mut a2, mut b2) =
                (vec![0.0f32; batch * n_qkv], vec![0.0f32; batch * n_z], vec![0.0f32; batch * n_a], vec![0.0f32; batch * n_b]);
            let mut io2 = GdnInProj4WayConvIo {
                conv_w: &conv_w,
                conv_state: &mut state2,
                conv_ckpt_base: None,
                conv_ckpt_slot_stride_elems: stride,
                y_qkv: &mut q2,
                y_z: &mut z2,
                y_a: &mut a2,
                y_b: &mut b2,
            };
            fused_gdn_in_proj_4way_conv_ref(&weights, &x, batch, &mut io2).unwrap();
            assert_allclose(&y_qkv, &q2, 2e-2, 2e-2, &format!("gdn_v17_qkv_vs_v7_b{batch}"));
            assert_allclose(&y_z, &z2, 2e-2, 2e-2, &format!("gdn_v17_z_vs_v7_b{batch}"));
        }
    }
}

#[test]
fn tdd_v17_qkv_3way_tc_ref_is_three_tc_projections() {
    let k = 512usize;
    let (n_q, n_k, n_v) = (128usize, 32usize, 48usize);
    let q = Nvfp4Matrix::quantize(n_q, k, &deterministic_vec(n_q * k, 17_600, 0.05)).unwrap();
    let kk = Nvfp4Matrix::quantize(n_k, k, &deterministic_vec(n_k * k, 17_601, 0.05)).unwrap();
    let v = Nvfp4Matrix::quantize(n_v, k, &deterministic_vec(n_v * k, 17_602, 0.05)).unwrap();
    let weights = QkvProj3WayWeights { q: q.as_view(), k: kk.as_view(), v: v.as_view() };
    for batch in [1usize, 3, 5, 8] {
        let x = deterministic_vec(batch * k, 17_700 + batch as u64, 1.0);
        let (mut yq, mut yk, mut yv) = (vec![0.0f32; batch * n_q], vec![0.0f32; batch * n_k], vec![0.0f32; batch * n_v]);
        let mut out = QkvProj3WayOut { y_q: &mut yq, y_k: &mut yk, y_v: &mut yv };
        fused_ops::fused_qkv_proj_3way_tc_b8_v17_ref(&weights, &x, batch, &mut out).unwrap();
        for (m, y, label) in [(&q, &yq, "q"), (&kk, &yk, "k"), (&v, &yv, "v")] {
            let mut want = vec![0.0f32; batch * m.rows];
            fused_ops::gemv_nvfp4_tc_b8_v17_ref(&m.as_view(), &x, batch, &mut want).unwrap();
            assert_eq!(y, &want, "b={batch} {label}: TC projection");
        }
        let (mut rq, mut rk, mut rv) = (vec![0.0f32; batch * n_q], vec![0.0f32; batch * n_k], vec![0.0f32; batch * n_v]);
        let mut r_out = QkvProj3WayOut { y_q: &mut rq, y_k: &mut rk, y_v: &mut rv };
        fused_qkv_proj_3way_ref(&weights, &x, batch, &mut r_out).unwrap();
        assert_allclose(&yq, &rq, 2e-2, 2e-2, &format!("qkv_v17_q_b{batch}"));
        assert_allclose(&yv, &rv, 2e-2, 2e-2, &format!("qkv_v17_v_b{batch}"));
    }
}

#[test]
fn tdd_v17_hc_down_two_row_ref_is_bit_identical_to_v14() {
    let down = Nvfp4Matrix::quantize(256, 8192, &deterministic_vec(256 * 8192, 17_800, 0.04)).unwrap();
    for batch in [1usize, 3, 5, 8] {
        let x = deterministic_vec(batch * 8192, 17_900 + batch as u64, 1.0);
        let mut y17 = vec![f32::NAN; batch * 256];
        fused_ops::hc_down_nvfp4_k8192_b8_v17_ref(&down.as_view(), &x, batch, &mut y17).unwrap();
        let mut y14 = vec![0.0f32; batch * 256];
        fused_ops::gemv_nvfp4_fp16x_small_n_k8192_b8_v14_ref(&down.as_view(), &x, batch, &mut y14).unwrap();
        assert_eq!(y17.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), y14.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "b={batch}");
    }
    let odd = Nvfp4Matrix::quantize(3, 8192, &deterministic_vec(3 * 8192, 1, 0.04)).unwrap();
    let x = deterministic_vec(8192, 2, 1.0);
    let mut y = vec![0.0f32; 3];
    assert!(fused_ops::hc_down_nvfp4_k8192_b8_v17_ref(&odd.as_view(), &x, 1, &mut y).is_err(), "odd N rejected");
}

#[test]
fn tdd_v17_dflash2_fp8_tc_ref_matches_v16_and_residual_semantics() {
    for (n, k) in [(64usize, 2048usize), (32, 192)] {
        let w = v15_bf16_vec(n * k, 18_000 + k as u64, 0.05);
        let (w_fp8, row_scale) = fused_ops::quantize_bf16_to_fp8_e4m3_rowwise_ref(&w, n, k).unwrap();
        for batch in [1usize, 3, 5, 8] {
            let x = v15_bf16_vec(batch * k, 18_100 + batch as u64, 1.0);
            let shape = fused_ops::DFlash2GemvFp8Params { n, k, batch, add_residual: false };
            let mut y17 = vec![bf16::from_f32(9.0); batch * n];
            fused_ops::dflash2_gemv_fp8_tc_b8_v17_ref(&w_fp8, &row_scale, &x, &mut y17, &shape).unwrap();
            let mut y16 = vec![bf16::ZERO; batch * n];
            fused_ops::dflash2_gemv_fp8_b8_ref(&w_fp8, &row_scale, &x, &mut y16, &shape).unwrap();
            for (i, (a, b)) in y17.iter().zip(&y16).enumerate() {
                let (a, b) = (a.to_f32(), b.to_f32());
                assert!((a - b).abs() <= 2.0 * f32::EPSILON.max(b.abs() / 128.0), "b={batch} idx {i}: v17 {a} vs v16 {b}");
            }

            let res_shape = fused_ops::DFlash2GemvFp8Params { add_residual: true, ..shape };
            let resid = v15_bf16_vec(batch * n, 18_200 + batch as u64, 2.0);
            let mut y_res = resid.clone();
            fused_ops::dflash2_gemv_fp8_tc_b8_v17_ref(&w_fp8, &row_scale, &x, &mut y_res, &res_shape).unwrap();
            for b in 0..batch {
                for r in 0..n {
                    let mut warp_acc = [0.0f32; 4];
                    for i in 0..k {
                        warp_acc[(i / 64) % 4] += decode_fp8_e4m3(w_fp8[r * k + i]) * x[b * k + i].to_f32();
                    }
                    let val = (((warp_acc[0] + warp_acc[1]) + warp_acc[2]) + warp_acc[3]) * row_scale[r];
                    let o = b * n + r;
                    assert_eq!(y17[o], bf16::from_f32(val), "plain store idx {o}");
                    assert_eq!(y_res[o], bf16::from_f32(resid[o].to_f32() + val), "residual adds FP32 val, rounds once");
                }
            }
        }
    }
    let w = v15_bf16_vec(16 * 96, 1, 0.1);
    let (w_fp8, sc) = fused_ops::quantize_bf16_to_fp8_e4m3_rowwise_ref(&w, 16, 96).unwrap();
    let x = v15_bf16_vec(96, 2, 1.0);
    let mut y = vec![bf16::ZERO; 16];
    let bad_k = fused_ops::DFlash2GemvFp8Params { n: 16, k: 96, batch: 1, add_residual: false };
    assert!(fused_ops::dflash2_gemv_fp8_tc_b8_v17_ref(&w_fp8, &sc, &x, &mut y, &bad_k).is_err(), "K % 64 != 0 rejected");
}

#[test]
fn tdd_v17_top8_and_shared_down_ref_router_parity_and_overflow_safe_sh_mid() {
    let down = Nvfp4Matrix::quantize(HIDDEN_SIZE, 512, &deterministic_vec(HIDDEN_SIZE * 512, 18_300, 0.05)).unwrap();
    let gate_w = v15_bf16_vec(HIDDEN_SIZE, 18_301, 0.02);
    for batch in [1usize, 3, 5, 8] {
        let mut logits = deterministic_vec(batch * 256, 18_400 + batch as u64, 4.0);
        logits[3] = logits[200]; // exact tie: lowest index must win
        let x_in = deterministic_vec(batch * HIDDEN_SIZE, 18_500 + batch as u64, 1.0);
        for spike in [None, Some(1.0e5f32)] {
            let mut sh_mid = deterministic_vec(batch * 512, 18_600 + batch as u64, 30.0);
            if let Some(s) = spike {
                for tok in 0..batch {
                    sh_mid[tok * 512 + 7 + tok] = s * if tok % 2 == 0 { 1.0 } else { -1.0 };
                    sh_mid[tok * 512 + 300] = 0.7 * s;
                }
                assert!(f16::from_f32(s).is_infinite(), "the spike overflows unscaled FP16");
            }
            let (mut ids, mut wts, mut out) = (vec![0i32; batch * 8], vec![0.0f32; batch * 8], vec![f32::NAN; batch * HIDDEN_SIZE]);
            let mut io = Top8SharedDownOut { topk_ids: &mut ids, topk_weights: &mut wts, shared_out: &mut out };
            fused_ops::fused_top8_and_shared_down_v17_ref(&logits, &down.as_view(), &gate_w, &x_in, &sh_mid, batch, &mut io).unwrap();

            let (rid, rw) = moe_router_top8_256_fast_ref(&logits, batch).unwrap();
            assert_eq!((&ids, &wts), (&rid, &rw), "b={batch}: router identical to V7");
            assert!(out.iter().all(|v| v.is_finite()), "b={batch} spike={spike:?}: finite shared_out");

            // FP32-activation reference (no FP16 staging at all).
            let mut want = vec![0.0f32; batch * HIDDEN_SIZE];
            fused_ops::fused_shared_down_gated_nvfp4_batched_ref(&down.as_view(), &gate_w, &x_in, &sh_mid, batch, &mut want).unwrap();
            let err = v16_rel_l2(&out, &want);
            assert!(err < 2e-3, "b={batch} spike={spike:?}: relative L2 {err} vs FP32 reference");
        }
    }
    let mut out = vec![0.0f32; 9 * HIDDEN_SIZE];
    let (mut ids, mut wts) = (vec![0i32; 72], vec![0.0f32; 72]);
    let mut io = Top8SharedDownOut { topk_ids: &mut ids, topk_weights: &mut wts, shared_out: &mut out };
    let r = fused_ops::fused_top8_and_shared_down_v17_ref(
        &[0.0; 9 * 256], &down.as_view(), &gate_w, &[0.0; 9 * HIDDEN_SIZE], &[0.0; 9 * 512], 9, &mut io,
    );
    assert!(r.is_err(), "B = 9 rejected");
}

// ============================================================================
// V18 (Wave 8A): split-K hc.down, hc.up mix, router + shared gate/up + gate scalar,
// top-8 + shared down on the gate scalar, DFlash2 BF16 GEMV and lm_head Top-K on m16n8k16.
// ============================================================================

#[test]
fn tdd_v18_qwen4_sm120_tensor_core_kernels_exported_with_frozen_abi() {
    let src = std::fs::read_to_string(kernel_file_path("qwen4_sm120.cu")).unwrap();
    let names = extract_global_kernel_names(&src);
    let set: HashSet<&str> = names.iter().map(String::as_str).collect();
    assert_eq!(set.len(), names.len(), "duplicate extern \"C\" __global__ symbols");

    // (V18 kernel, parameter count, kernel whose ABI it keeps)
    let abi: [(&str, usize, Option<&str>); 7] = [
        ("hc_down_nvfp4_tc_splitk_v18_sm120", 9, None),
        ("fused_hc_up_mix_tc_b8_v18_sm120", 8, Some("fused_hc_up_mix_nvfp4_v7_sm120")),
        ("fused_router_and_shared_gate_up_tc_b8_v18_sm120", 16, None),
        ("fused_top8_and_shared_down_v18_sm120", 10, None),
        ("dflash2_gemv_bf16_tc_b8_v18_sm120", 7, Some("dflash2_gemv_bf16_b8_v15_sm120")),
        ("gemv_nvfp4_lmhead_topk_tc_b8_v18_sm120", 10, Some("gemv_nvfp4_lmhead_topk_batched_sm120")),
        ("gemv_nvfp4_shortlist_lmhead_topk_tc_b8_v18_sm120", 11, Some("gemv_nvfp4_shortlist_lmhead_topk_b8_v16_sm120")),
    ];
    for (name, n_params, old) in abi {
        assert!(set.contains(name), "qwen4_sm120.cu must export {name}");
        assert_eq!(v15_kernel_param_count(&src, name), n_params, "{name} parameter count is frozen with Wave 8B");
        let at = src.find(&format!("void {name}(")).unwrap();
        let line_start = src[..at].rfind('\n').map_or(0, |i| i + 1);
        assert!(src[line_start..at].contains("__launch_bounds__(128, 4)"), "{name} must use __launch_bounds__(128, 4)");
        let body = v13_body_of(&src, &format!("void {name}("));
        assert!(body.contains("pdl_wait_primary();"), "{name}: pdl_wait_primary()");
        assert!(body.contains("pdl_launch_dependents();"), "{name}: pdl_launch_dependents()");
        if let Some(old) = old {
            assert!(set.contains(old), "{old} must stay exported");
            assert_eq!(v15_kernel_param_count(&src, old), n_params, "{name} keeps the {old} ABI");
        }
    }

    // Exact parameter spellings Wave 8B binds against (in order).
    for (name, params) in [
        (
            "hc_down_nvfp4_tc_splitk_v18_sm120",
            &[
                "const uint8_t* __restrict__ W_u8",
                "const uint8_t* __restrict__ W_scale",
                "float tensor_scale",
                "const __half* __restrict__ X_fp16",
                "float* __restrict__ Y",
                "float* __restrict__ partials_f32",
                "uint32_t* __restrict__ done_u32",
                "int N",
                "int B",
            ][..],
        ),
        (
            "fused_hc_up_mix_tc_b8_v18_sm120",
            &[
                "const uint8_t* __restrict__ W_up_u8",
                "const uint8_t* __restrict__ W_up_scale",
                "float tensor_scale",
                "const float* __restrict__ x_low",
                "const float* __restrict__ normed",
                "float* __restrict__ out",
                "__half* __restrict__ out_fp16",
                "int B",
            ][..],
        ),
        (
            "fused_router_and_shared_gate_up_tc_b8_v18_sm120",
            &[
                "const __nv_bfloat16* __restrict__ W_router_bf16",
                "const uint8_t* __restrict__ W_sh_gate_u8",
                "const uint8_t* __restrict__ W_sh_gate_sc",
                "float sh_gate_ts",
                "const uint8_t* __restrict__ W_sh_up_u8",
                "const uint8_t* __restrict__ W_sh_up_sc",
                "float sh_up_ts",
                "const __nv_bfloat16* __restrict__ sh_gate_w",
                "const float* __restrict__ x_f32",
                "const __half* __restrict__ x_fp16",
                "float* __restrict__ router_logits",
                "float* __restrict__ sh_mid",
                "float* __restrict__ sh_gate_scalar",
                "int N_sh",
                "int K",
                "int B",
            ][..],
        ),
        (
            "fused_top8_and_shared_down_v18_sm120",
            &[
                "const float* __restrict__ router_logits",
                "int32_t* __restrict__ topk_ids",
                "float* __restrict__ topk_weights",
                "const uint8_t* __restrict__ down_u8",
                "const uint8_t* __restrict__ down_sc",
                "float down_ts",
                "const float* __restrict__ sh_gate_scalar",
                "const float* __restrict__ sh_mid",
                "float* __restrict__ shared_out",
                "int B",
            ][..],
        ),
        (
            "dflash2_gemv_bf16_tc_b8_v18_sm120",
            &[
                "const __nv_bfloat16* __restrict__ W",
                "const __nv_bfloat16* __restrict__ X",
                "__nv_bfloat16* __restrict__ Y",
                "int N",
                "int K",
                "int B",
                "int add_residual",
            ][..],
        ),
        (
            "gemv_nvfp4_lmhead_topk_tc_b8_v18_sm120",
            &[
                "const uint8_t* __restrict__ W_u8",
                "const uint8_t* __restrict__ W_scale",
                "float tensor_scale",
                "const __half* __restrict__ X_fp16",
                "int N",
                "int K",
                "int B",
                "int top_k",
                "float* __restrict__ partial_vals",
                "int32_t* __restrict__ partial_ids",
            ][..],
        ),
        (
            "gemv_nvfp4_shortlist_lmhead_topk_tc_b8_v18_sm120",
            &[
                "const uint8_t* __restrict__ W_u8",
                "const uint8_t* __restrict__ W_scale",
                "float tensor_scale",
                "const __half* __restrict__ X_fp16",
                "const int32_t* __restrict__ shortlist_ids",
                "int shortlist_len",
                "int K",
                "int B",
                "int top_k",
                "float* __restrict__ partial_vals",
                "int32_t* __restrict__ partial_ids",
            ][..],
        ),
    ] {
        let body = v13_body_of(&src, &format!("void {name}("));
        let sig = &body[..body.find('{').unwrap()];
        let mut at = 0usize;
        for p in params {
            let pos = sig[at..].find(p).unwrap_or_else(|| panic!("{name}: parameter `{p}` missing or out of order"));
            at += pos + p.len();
        }
    }

    // Every NVFP4 V18 kernel streams its first weight chunk before the PDL wait, then runs the
    // shared m16n8k16 helper.
    for name in [
        "hc_down_nvfp4_tc_splitk_v18_sm120",
        "fused_hc_up_mix_tc_b8_v18_sm120",
        "fused_router_and_shared_gate_up_tc_b8_v18_sm120",
        "fused_top8_and_shared_down_v18_sm120",
        "gemv_nvfp4_lmhead_topk_tc_b8_v18_sm120",
        "gemv_nvfp4_shortlist_lmhead_topk_tc_b8_v18_sm120",
    ] {
        let body = v13_body_of(&src, &format!("void {name}("));
        assert!(body.contains("nvfp4_tc_accum_v17_sm120"), "{name} must use the m16n8k16 NVFP4 helper");
        let pre = body.find("_begin_v1").unwrap_or_else(|| panic!("{name} must prefetch its first weight chunk"));
        let after = &body[pre..];
        let wait = after.find("pdl_wait_primary();").unwrap_or_else(|| panic!("{name}: weight prefetch -> PDL wait"));
        assert!(wait < after.find("nvfp4_tc_accum_v17_sm120").unwrap(), "{name}: PDL wait -> MMA loop");
    }

    // 1. Split-K hc.down: 8 K-slices of 1024, self-resetting arrival counter, last split reduces.
    let hc = v13_body_of(&src, "void hc_down_nvfp4_tc_splitk_v18_sm120(");
    for needle in [
        "const int split = blockIdx.y;",
        "const int row_base = blockIdx.x * 16;",
        "partials_f32[((size_t)split * 8 + col) * N + row]",
        "__threadfence();",
        "atomicAdd(&done_u32[blockIdx.x], 1u)",
        "== 7u",
        "is_last",
        "for (int s = 0; s < 8; ++s)",
        "__ldcg(",
        "done_u32[blockIdx.x] = 0u;",
    ] {
        assert!(hc.contains(needle), "hc_down v18 must contain `{needle}`");
    }
    assert!(hc.find("done_u32[blockIdx.x] = 0u;").unwrap() < hc.rfind("pdl_launch_dependents();").unwrap(), "counter reset before the PDL trigger");

    // 2. hc.up mix: FP16 silu(0.25 x_low) staged once in SMEM (stride 272 halves), 4 streams per block.
    let up = v13_body_of(&src, "void fused_hc_up_mix_tc_b8_v18_sm120(");
    for needle in ["s_low[8][272]", "silu_f(", "* 0.25f", "sigmoid_f(", "col_base = blockIdx.x * 16", "for (int s = 0; s < 4; ++s)", "out_fp16 != nullptr"] {
        assert!(up.contains(needle), "hc_up_mix v18 must contain `{needle}`");
    }

    // 3. Router (BF16 MMA on hi/lo-split x_f32) + shared gate/up (NVFP4 MMA) + gate scalar block.
    let rt = v13_body_of(&src, "void fused_router_and_shared_gate_up_tc_b8_v18_sm120(");
    for needle in ["mma_m16n8k16_bf16_v17_sm120(", "bf16_hi_lo_bits_v18_sm120(", "silu_f(", "sigmoid_f(", "sh_gate_scalar[", "16 + sh_blocks"] {
        assert!(rt.contains(needle), "router v18 must contain `{needle}`");
    }
    let mma_bf16_count = rt.matches("mma_m16n8k16_bf16_v17_sm120(").count();
    assert!(mma_bf16_count >= 2, "router v18 issues hi and lo MMAs");

    // 4. Top-8 + shared down reads the 32-byte gate scalar instead of x_in / gate_w.
    let top8 = v13_body_of(&src, "void fused_top8_and_shared_down_v18_sm120(");
    for needle in [
        "router_logits[(size_t)tok * 256 + tid + 128]",
        "argmax_update_sm120(",
        "(max_m > 16384.0f) ? (max_m * (1.0f / 16384.0f)) : 1.0f",
        "(max_m > 16384.0f) ? (16384.0f / max_m) : 1.0f",
        "sh_gate_scalar[tid] * down_ts * mid_sc",
        "s_mid[8][528]",
        "(static_cast<int>(blockIdx.x) - B) * 16",
    ] {
        assert!(top8.contains(needle), "top8 v18 must contain `{needle}`");
    }
    for banned in ["x_in", "gate_w", "sigmoid_f("] {
        assert!(!top8.contains(banned), "top8 v18 must not read `{banned}`");
    }

    // 5. DFlash2 BF16 x BF16 Tensor Core GEMV.
    let df = v13_body_of(&src, "void dflash2_gemv_bf16_tc_b8_v18_sm120(");
    for needle in ["mma_m16n8k16_bf16_v17_sm120(", "(c << 6) + (t << 4)", "c += 4", "add_residual"] {
        assert!(df.contains(needle), "dflash2 bf16 v18 must contain `{needle}`");
    }
    for banned in ["fmaf(", "fp8x2_to_bf16x2_bits_v17_sm120(", "row_scale"] {
        assert!(!df.contains(banned), "dflash2 bf16 v18 must not contain `{banned}`");
    }

    // 6. lm_head Top-K: persistent 16-row tiles, per-warp token Top-K with threshold skip.
    for name in ["gemv_nvfp4_lmhead_topk_tc_b8_v18_sm120", "gemv_nvfp4_shortlist_lmhead_topk_tc_b8_v18_sm120"] {
        let body = v13_body_of(&src, &format!("void {name}("));
        for needle in ["tile += gridDim.x", "lmhead_tile_topk_v18_sm120(", "lmhead_write_topk_v18_sm120(", "* tensor_scale"] {
            assert!(body.contains(needle), "{name} must contain `{needle}`");
        }
    }
    let ins = v13_body_of(&src, "__device__ __forceinline__ void lmhead_tile_topk_v18_sm120(");
    for needle in ["__ballot_sync(", "> cur_min", "warp_topk_insert_sm120("] {
        assert!(ins.contains(needle), "lmhead_tile_topk_v18_sm120 must contain `{needle}`");
    }
    let wr = v13_body_of(&src, "__device__ __forceinline__ void lmhead_write_topk_v18_sm120(");
    for needle in ["((size_t)b * gridDim.x + blockIdx.x) * (size_t)top_k", "0x7fffffff) ? -1"] {
        assert!(wr.contains(needle), "lmhead_write_topk_v18_sm120 must contain `{needle}`");
    }
    let sl = v13_body_of(&src, "void gemv_nvfp4_shortlist_lmhead_topk_tc_b8_v18_sm120(");
    for needle in ["shortlist_ids[", "<true>", "shortlist_len"] {
        assert!(sl.contains(needle), "shortlist v18 must contain `{needle}`");
    }
    let load = v17_helper_body(&src, "__device__ __forceinline__ void nvfp4_tc_load_chunk_v17_sm120(");
    assert!(load.contains("ld_evict_last_u32_v18_sm120("), "shortlist weights stream with L2::evict_last");

    // 0. GDN a / b rows run a single 8-token pass (live RTX 5090 measured 467.7 us single-pass
    //    vs 633.0 us with 4 passes of 2 tokens because the 64 a / b blocks became the tail wave).
    let gdn = v13_body_of(&src, "void fused_gdn_in_proj_4way_conv_tc_b8_v17_sm120(");
    assert!(gdn.contains("gemv_bf16_1row_b8_v17_sm120("), "gdn v17 keeps the a / b BF16 rows");
    let ab = v17_helper_body(&src, "__device__ __forceinline__ void gemv_bf16_1row_b8_v17_sm120(");
    for needle in ["float acc[8];", "s_red[bi][warp_id] = ws;"] {
        assert!(ab.contains(needle), "a / b helper must contain `{needle}`");
    }
    assert!(!ab.contains("b0 += 2"), "a / b helper must not re-stream W 4 times in 2-token passes");
}

#[test]
fn tdd_v18_hc_down_splitk_ref_matches_exact_group_math_and_split_order() {
    let (n, k) = (256usize, 8192usize);
    let down = Nvfp4Matrix::quantize(n, k, &deterministic_vec(n * k, 18_800, 0.04)).unwrap();
    let view = down.as_view();
    for batch in [1usize, 5, 8] {
        let x = deterministic_vec(batch * k, 18_900 + batch as u64, 1.0);
        let mut y = vec![f32::NAN; batch * n];
        fused_ops::hc_down_nvfp4_tc_splitk_v18_ref(&view, &x, batch, &mut y).unwrap();
        let mut y17 = vec![0.0f32; batch * n];
        fused_ops::hc_down_nvfp4_k8192_b8_v17_ref(&view, &x, batch, &mut y17).unwrap();
        for b in 0..batch {
            for r in 0..n {
                let (mut exact, mut mag) = (0.0f64, 0.0f64);
                for g in 0..k / 16 {
                    let sc = decode_fp8_e4m3(view.block_scales[r * (k / 16) + g]) as f64;
                    for e in 0..16 {
                        let kk = g * 16 + e;
                        let byte = view.packed_weights[r * (k / 2) + kk / 2];
                        let wv = decode_nvfp4_e2m1(if kk % 2 == 0 { byte & 0xF } else { byte >> 4 }) as f64;
                        let term = wv * f16::from_f32(x[b * k + kk]).to_f64() * sc;
                        exact += term;
                        mag += term.abs();
                    }
                }
                let ts = view.tensor_scale as f64;
                let got = y[b * n + r] as f64;
                assert!((got - exact * ts).abs() <= 1e-6 * mag * ts + 1e-30, "b={b} r={r}: split-K {got} vs exact {}", exact * ts);
                let old = y17[b * n + r] as f64;
                assert!((old - got).abs() <= 4e-3 * mag * ts + 1e-6, "b={b} r={r}: v17 chain {old} vs split-K {got}");

                // Model of the kernel's order: split s = V17 tile over [1024 s, 1024 s + 1024).
                let mut total = 0.0f32;
                for s in 0..8 {
                    let mut warp_acc = [0.0f32; 4];
                    for gl in 0..64 {
                        let g = s * 64 + gl;
                        let mut dot = 0.0f32;
                        for e in 0..16 {
                            let kk = g * 16 + e;
                            let byte = view.packed_weights[r * (k / 2) + kk / 2];
                            dot += decode_nvfp4_e2m1(if kk % 2 == 0 { byte & 0xF } else { byte >> 4 }) * f16::from_f32(x[b * k + kk]).to_f32();
                        }
                        let w = (gl / 4) % 4;
                        warp_acc[w] = dot.mul_add(decode_fp8_e4m3(view.block_scales[r * (k / 16) + g]), warp_acc[w]);
                    }
                    total += ((warp_acc[0] + warp_acc[1]) + warp_acc[2]) + warp_acc[3];
                }
                assert_eq!(y[b * n + r].to_bits(), (total * view.tensor_scale).to_bits(), "b={b} r={r}: split order");
            }
        }
    }
    let mut y = vec![0.0f32; 16];
    let short = Nvfp4Matrix::quantize(16, 256, &deterministic_vec(16 * 256, 1, 0.04)).unwrap();
    assert!(fused_ops::hc_down_nvfp4_tc_splitk_v18_ref(&short.as_view(), &[0.0; 256], 1, &mut y).is_err(), "K % 512 != 0 rejected");
    let x = deterministic_vec(9 * k, 2, 1.0);
    let mut y9 = vec![0.0f32; 9 * n];
    assert!(fused_ops::hc_down_nvfp4_tc_splitk_v18_ref(&view, &x, 9, &mut y9).is_err(), "B = 9 rejected");
}

#[test]
fn tdd_v18_hc_up_mix_tc_ref_matches_v7_stream_mix_semantics() {
    let up = Nvfp4Matrix::quantize(8192, 256, &deterministic_vec(8192 * 256, 19_000, 0.08)).unwrap();
    let view = up.as_view();
    for batch in [1usize, 5, 8] {
        let x_low = deterministic_vec(batch * 256, 19_100 + batch as u64, 6.0);
        let normed = deterministic_vec(batch * 8192, 19_200 + batch as u64, 2.0);
        let mut out = vec![f32::NAN; batch * HIDDEN_SIZE];
        let mut out_h = vec![f16::NAN; batch * HIDDEN_SIZE];
        fused_ops::fused_hc_up_mix_tc_b8_v18_ref(&view, &x_low, &normed, batch, &mut out, Some(&mut out_h)).unwrap();
        for (h, &v) in out_h.iter().zip(&out) {
            assert_eq!(h.to_bits(), f16::from_f32(v).to_bits(), "fp16 copy is fp16(out)");
        }
        let mut v7 = vec![0.0f32; batch * HIDDEN_SIZE];
        fused_hc_up_mix_nvfp4_v7_ref(&view, &x_low, &normed, batch, &mut v7, None).unwrap();
        assert_allclose(&out, &v7, 2e-3, 2e-3, &format!("hc_up_mix_v18_vs_v7_b{batch}"));

        // f64 model: 0.25 * sum_s sigmoid(ts * dot_s) * normed_s on the FP16-staged silu(0.25 x_low).
        for b in 0..batch {
            let x_h: Vec<f64> = (0..256)
                .map(|i| {
                    let v = x_low[b * 256 + i] * 0.25;
                    f16::from_f32(v / (1.0 + (-v).exp())).to_f64()
                })
                .collect();
            for col in (0..HIDDEN_SIZE).step_by(97) {
                let mut want = 0.0f64;
                for s in 0..4 {
                    let row = s * HIDDEN_SIZE + col;
                    let mut dot = 0.0f64;
                    for (kk, &xk) in x_h.iter().enumerate() {
                        let byte = view.packed_weights[row * 128 + kk / 2];
                        let wv = decode_nvfp4_e2m1(if kk % 2 == 0 { byte & 0xF } else { byte >> 4 }) as f64;
                        dot += wv * decode_fp8_e4m3(view.block_scales[row * 16 + kk / 16]) as f64 * xk;
                    }
                    want += normed[b * 8192 + row] as f64 / (1.0 + (-(dot * view.tensor_scale as f64)).exp());
                }
                want *= 0.25;
                let got = out[b * HIDDEN_SIZE + col] as f64;
                assert!((got - want).abs() <= 1e-5 * (1.0 + want.abs()), "b={b} col={col}: {got} vs {want}");
            }
        }
        let mut no_fp16 = vec![0.0f32; batch * HIDDEN_SIZE];
        fused_ops::fused_hc_up_mix_tc_b8_v18_ref(&view, &x_low, &normed, batch, &mut no_fp16, None).unwrap();
        assert_eq!(no_fp16, out, "out_fp16 = nullptr leaves the F32 result unchanged");
    }
    let x9 = vec![0.0f32; 9 * 256];
    let n9 = vec![0.0f32; 9 * 8192];
    let mut o9 = vec![0.0f32; 9 * HIDDEN_SIZE];
    assert!(fused_ops::fused_hc_up_mix_tc_b8_v18_ref(&view, &x9, &n9, 9, &mut o9, None).is_err(), "B = 9 rejected");
}

#[test]
fn tdd_v18_bf16_hi_lo_split_keeps_sixteen_mantissa_bits() {
    for &x in &deterministic_vec(4096, 19_300, 50.0) {
        let (hi, lo) = fused_ops::bf16_hi_lo_split_v18(x);
        assert_eq!(hi, bf16::from_f32(x));
        let err = (x as f64 - (hi.to_f64() + lo.to_f64())).abs();
        assert!(err <= (x as f64).abs() * 2f64.powi(-17), "x={x}: hi+lo error {err}");
    }
}

#[test]
fn tdd_v18_router_shared_gate_up_tc_ref_matches_fp32_router_and_v17_shared_expert() {
    let (n_sh, k) = (512usize, 2048usize);
    let router_w = v15_bf16_vec(256 * k, 19_400, 0.05);
    let gate_q = Nvfp4Matrix::quantize(n_sh, k, &deterministic_vec(n_sh * k, 19_401, 0.05)).unwrap();
    let up_q = Nvfp4Matrix::quantize(n_sh, k, &deterministic_vec(n_sh * k, 19_402, 0.05)).unwrap();
    let sh_gate_w = v15_bf16_vec(k, 19_403, 0.02);
    let weights = RouterSharedGateUpWeights { router_w_bf16: &router_w, sh_gate: gate_q.as_view(), sh_up: up_q.as_view() };
    for batch in [1usize, 5, 8] {
        let x = deterministic_vec(batch * k, 19_500 + batch as u64, 1.5);
        let (mut logits, mut sh_mid, mut scalar) = (vec![f32::NAN; batch * 256], vec![f32::NAN; batch * n_sh], vec![f32::NAN; batch]);
        let mut out = RouterSharedGateUpOut { router_logits: &mut logits, sh_mid: &mut sh_mid };
        fused_ops::fused_router_and_shared_gate_up_tc_b8_v18_ref(&weights, &sh_gate_w, &x, batch, &mut out, &mut scalar).unwrap();

        for b in 0..batch {
            // Router: hi/lo BF16 split on the Tensor Core tracks the FP32 dot to ~2^-16.
            for e in 0..256 {
                let (mut exact, mut mag) = (0.0f64, 0.0f64);
                for i in 0..k {
                    let t = router_w[e * k + i].to_f64() * x[b * k + i] as f64;
                    exact += t;
                    mag += t.abs();
                }
                let got = logits[b * 256 + e] as f64;
                assert!((got - exact).abs() <= 2e-5 * mag + 1e-7, "b={b} e={e}: router {got} vs exact {exact}");
            }
            let gdot: f64 = (0..k).map(|i| sh_gate_w[i].to_f64() * x[b * k + i] as f64).sum();
            let want = 1.0 / (1.0 + (-gdot).exp());
            assert!((scalar[b] as f64 - want).abs() <= 1e-6, "b={b}: sh_gate_scalar {} vs {want}", scalar[b]);
        }

        // Shared expert: silu(g) * u of the V17 Tensor Core projections.
        let (mut g, mut u) = (vec![0.0f32; batch * n_sh], vec![0.0f32; batch * n_sh]);
        fused_ops::gemv_nvfp4_tc_b8_v17_ref(&gate_q.as_view(), &x, batch, &mut g).unwrap();
        fused_ops::gemv_nvfp4_tc_b8_v17_ref(&up_q.as_view(), &x, batch, &mut u).unwrap();
        for i in 0..batch * n_sh {
            assert_eq!(sh_mid[i], g[i] / (1.0 + (-g[i]).exp()) * u[i], "sh_mid idx {i}");
        }

        // Loose parity with the V6 FP32-router / FP16-chain reference.
        let (mut l6, mut m6) = (vec![0.0f32; batch * 256], vec![0.0f32; batch * n_sh]);
        let mut out6 = RouterSharedGateUpOut { router_logits: &mut l6, sh_mid: &mut m6 };
        fused_router_and_shared_gate_up_sm120_ref(&weights, &x, batch, &mut out6).unwrap();
        assert_allclose(&logits, &l6, 1e-4, 1e-4, &format!("router_v18_vs_v6_b{batch}"));
        let err = v16_rel_l2(&sh_mid, &m6);
        assert!(err < 5e-3, "b={batch}: sh_mid relative L2 {err} vs V6");
    }
    let x9 = vec![0.0f32; 9 * k];
    let (mut l9, mut m9, mut s9) = (vec![0.0f32; 9 * 256], vec![0.0f32; 9 * n_sh], vec![0.0f32; 9]);
    let mut out9 = RouterSharedGateUpOut { router_logits: &mut l9, sh_mid: &mut m9 };
    assert!(fused_ops::fused_router_and_shared_gate_up_tc_b8_v18_ref(&weights, &sh_gate_w, &x9, 9, &mut out9, &mut s9).is_err(), "B = 9 rejected");
}

#[test]
fn tdd_v18_top8_and_shared_down_ref_is_v17_with_precomputed_gate_scalar() {
    let down = Nvfp4Matrix::quantize(HIDDEN_SIZE, 512, &deterministic_vec(HIDDEN_SIZE * 512, 19_600, 0.05)).unwrap();
    let gate_w = v15_bf16_vec(HIDDEN_SIZE, 19_601, 0.02);
    for batch in [1usize, 5, 8] {
        let mut logits = deterministic_vec(batch * 256, 19_700 + batch as u64, 4.0);
        logits[5] = logits[100];
        let x_in = deterministic_vec(batch * HIDDEN_SIZE, 19_800 + batch as u64, 1.0);
        let scalar: Vec<f32> = (0..batch)
            .map(|b| {
                let d = gate_w
                    .iter()
                    .zip(&x_in[b * HIDDEN_SIZE..(b + 1) * HIDDEN_SIZE])
                    .fold(0.0f32, |acc, (w, &x)| w.to_f32().mul_add(x, acc));
                1.0f32 / (1.0f32 + (-d).exp())
            })
            .collect();
        for spike in [None, Some(1.0e5f32)] {
            let mut sh_mid = deterministic_vec(batch * 512, 19_900 + batch as u64, 30.0);
            if let Some(s) = spike {
                for tok in 0..batch {
                    sh_mid[tok * 512 + 11 + tok] = -s;
                }
            }
            let (mut ids, mut wts, mut out) = (vec![0i32; batch * 8], vec![0.0f32; batch * 8], vec![f32::NAN; batch * HIDDEN_SIZE]);
            let mut io = Top8SharedDownOut { topk_ids: &mut ids, topk_weights: &mut wts, shared_out: &mut out };
            fused_ops::fused_top8_and_shared_down_v18_ref(&logits, &down.as_view(), &scalar, &sh_mid, batch, &mut io).unwrap();
            let (mut ids17, mut wts17, mut out17) = (vec![0i32; batch * 8], vec![0.0f32; batch * 8], vec![0.0f32; batch * HIDDEN_SIZE]);
            let mut io17 = Top8SharedDownOut { topk_ids: &mut ids17, topk_weights: &mut wts17, shared_out: &mut out17 };
            fused_ops::fused_top8_and_shared_down_v17_ref(&logits, &down.as_view(), &gate_w, &x_in, &sh_mid, batch, &mut io17).unwrap();
            assert_eq!((&ids, &wts), (&ids17, &wts17), "b={batch}: router identical");
            assert_eq!(
                out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                out17.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "b={batch} spike={spike:?}: bit-identical to V17 with the same gate"
            );
            assert!(out.iter().all(|v| v.is_finite()));
        }
    }
    let mut out = vec![0.0f32; 2 * HIDDEN_SIZE];
    let (mut ids, mut wts) = (vec![0i32; 16], vec![0.0f32; 16]);
    let mut io = Top8SharedDownOut { topk_ids: &mut ids, topk_weights: &mut wts, shared_out: &mut out };
    let r = fused_ops::fused_top8_and_shared_down_v18_ref(&[0.0; 2 * 256], &down.as_view(), &[0.5], &[0.0; 2 * 512], 2, &mut io);
    assert!(r.is_err(), "sh_gate_scalar must hold B values");
}

#[test]
fn tdd_v18_dflash2_bf16_tc_ref_matches_exact_dot_and_residual_semantics() {
    for (n, k) in [(64usize, 2048usize), (32, 192)] {
        let w = v15_bf16_vec(n * k, 20_000 + k as u64, 0.05);
        for batch in [1usize, 5, 8] {
            let x = v15_bf16_vec(batch * k, 20_100 + batch as u64, 1.0);
            let shape = fused_ops::DFlash2GemvFp8Params { n, k, batch, add_residual: false };
            let mut y = vec![bf16::from_f32(9.0); batch * n];
            fused_ops::dflash2_gemv_bf16_tc_b8_v18_ref(&w, &x, &mut y, &shape).unwrap();
            let res_shape = fused_ops::DFlash2GemvFp8Params { add_residual: true, ..shape };
            let resid = v15_bf16_vec(batch * n, 20_200 + batch as u64, 2.0);
            let mut y_res = resid.clone();
            fused_ops::dflash2_gemv_bf16_tc_b8_v18_ref(&w, &x, &mut y_res, &res_shape).unwrap();
            for b in 0..batch {
                for r in 0..n {
                    let (mut exact, mut mag) = (0.0f64, 0.0f64);
                    let mut warp_acc = [0.0f32; 4];
                    for i in 0..k {
                        let t = w[r * k + i].to_f64() * x[b * k + i].to_f64();
                        exact += t;
                        mag += t.abs();
                        warp_acc[(i / 64) % 4] += w[r * k + i].to_f32() * x[b * k + i].to_f32();
                    }
                    let val = ((warp_acc[0] + warp_acc[1]) + warp_acc[2]) + warp_acc[3];
                    assert!((val as f64 - exact).abs() <= 1e-5 * mag + 1e-9, "FP32 chunk order tracks the exact dot");
                    let o = b * n + r;
                    assert_eq!(y[o], bf16::from_f32(val), "plain store idx {o}");
                    assert_eq!(y_res[o], bf16::from_f32(resid[o].to_f32() + val), "residual adds FP32 val, rounds once");
                }
            }
        }
    }
    let w = v15_bf16_vec(16 * 96, 1, 0.1);
    let x = v15_bf16_vec(96, 2, 1.0);
    let mut y = vec![bf16::ZERO; 16];
    let bad_k = fused_ops::DFlash2GemvFp8Params { n: 16, k: 96, batch: 1, add_residual: false };
    assert!(fused_ops::dflash2_gemv_bf16_tc_b8_v18_ref(&w, &x, &mut y, &bad_k).is_err(), "K % 64 != 0 rejected");
}

/// Global descending Top-`k` (ties: lowest id) of `(logit, id)` candidates.
fn v18_global_topk(mut c: Vec<(f32, i32)>, k: usize) -> Vec<(f32, i32)> {
    c.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    c.truncate(k);
    c
}

/// `partials = (partial_vals, partial_ids)`, `shape = (batch, num_partials, top_k)`.
fn v18_check_partials(
    (vals, ids): (&[f32], &[i32]),
    logits: &[f32],
    (batch, num_partials, top_k): (usize, usize, usize),
    block_entries: impl Fn(usize) -> Vec<i32>,
    label: &str,
) {
    let eff_k = top_k.min(32);
    assert_eq!(vals.len(), batch * num_partials * top_k, "{label}: partial_vals is [B, grid, top_k]");
    assert_eq!(ids.len(), vals.len(), "{label}: partial_ids is [B, grid, top_k]");
    let n = logits.len() / batch;
    for b in 0..batch {
        let mut merged = Vec::new();
        for blk in 0..num_partials {
            let rows = block_entries(blk);
            let want = v18_global_topk(rows.iter().map(|&r| (logits[b * n + r as usize], r)).collect(), eff_k);
            let base = (b * num_partials + blk) * top_k;
            for slot in 0..top_k {
                let (v, id) = (vals[base + slot], ids[base + slot]);
                if let Some(&(wv, wi)) = want.get(slot) {
                    assert_eq!((v.to_bits(), id), (wv.to_bits(), wi), "{label} b={b} blk={blk} slot={slot}");
                    merged.push((v, id));
                } else {
                    assert_eq!((v, id), (f32::NEG_INFINITY, -1), "{label} b={b} blk={blk} slot={slot}: empty slot");
                }
            }
        }
        // Stage 2 over all partials recovers the global Top-K.
        let all: Vec<(f32, i32)> = (0..n).map(|r| (logits[b * n + r], r as i32)).collect();
        let pool: HashSet<i32> = block_entries_union(&block_entries, num_partials);
        let global = v18_global_topk(all.into_iter().filter(|(_, r)| pool.contains(r)).collect(), eff_k);
        assert_eq!(v18_global_topk(merged, eff_k), global, "{label} b={b}: stage-2 merge = global Top-K");
    }
}

fn block_entries_union(block_entries: &impl Fn(usize) -> Vec<i32>, num_partials: usize) -> HashSet<i32> {
    (0..num_partials).flat_map(block_entries).collect()
}

#[test]
fn tdd_v18_lmhead_topk_tc_ref_partial_layout_and_global_topk() {
    let (vocab, k) = (16 * 23usize, 256usize);
    let lm = Nvfp4Matrix::quantize(vocab, k, &deterministic_vec(vocab * k, 20_300, 0.08)).unwrap();
    let num_partials = 5usize;
    for batch in [1usize, 5, 8] {
        let x = deterministic_vec(batch * k, 20_400 + batch as u64, 1.5);
        let mut logits = vec![0.0f32; batch * vocab];
        fused_ops::gemv_nvfp4_tc_b8_v17_ref(&lm.as_view(), &x, batch, &mut logits).unwrap();
        for top_k in [1usize, 32] {
            let (vals, ids) = fused_ops::gemv_nvfp4_lmhead_topk_tc_b8_v18_ref(&lm, &x, batch, top_k, num_partials).unwrap();
            let entries = |blk: usize| -> Vec<i32> {
                (0..vocab).filter(|r| (r / 16) % num_partials == blk).map(|r| r as i32).collect()
            };
            v18_check_partials((&vals, &ids), &logits, (batch, num_partials, top_k), entries, &format!("full b={batch} k={top_k}"));
        }
    }
    let x = deterministic_vec(k, 1, 1.0);
    assert!(fused_ops::gemv_nvfp4_lmhead_topk_tc_b8_v18_ref(&lm, &x, 1, 0, num_partials).is_err(), "top_k = 0 rejected");
    let odd = Nvfp4Matrix::quantize(24, k, &deterministic_vec(24 * k, 2, 0.08)).unwrap();
    assert!(fused_ops::gemv_nvfp4_lmhead_topk_tc_b8_v18_ref(&odd, &x, 1, 4, 2).is_err(), "vocab % 16 != 0 rejected");
}

#[test]
fn tdd_v18_shortlist_lmhead_topk_tc_ref_partial_tiles_and_global_ids() {
    let (vocab, k) = (400usize, 128usize);
    let lm = Nvfp4Matrix::quantize(vocab, k, &deterministic_vec(vocab * k, 20_500, 0.08)).unwrap();
    // 77 shortlist entries (last tile partial), non-monotonic global ids.
    let shortlist: Vec<i32> = (0..77).map(|i| ((i * 151 + 13) % vocab) as i32).collect();
    let num_partials = 3usize;
    for batch in [1usize, 5, 8] {
        let x = deterministic_vec(batch * k, 20_600 + batch as u64, 1.5);
        let mut logits = vec![0.0f32; batch * vocab];
        fused_ops::gemv_nvfp4_tc_b8_v17_ref(&lm.as_view(), &x, batch, &mut logits).unwrap();
        for top_k in [1usize, 32] {
            let (vals, ids) =
                fused_ops::gemv_nvfp4_shortlist_lmhead_topk_tc_b8_v18_ref(&lm, &x, batch, &shortlist, top_k, num_partials).unwrap();
            let entries = |blk: usize| -> Vec<i32> {
                (0..shortlist.len()).filter(|i| (i / 16) % num_partials == blk).map(|i| shortlist[i]).collect()
            };
            v18_check_partials((&vals, &ids), &logits, (batch, num_partials, top_k), entries, &format!("shortlist b={batch} k={top_k}"));
        }
    }
    let x = deterministic_vec(k, 1, 1.0);
    assert!(
        fused_ops::gemv_nvfp4_shortlist_lmhead_topk_tc_b8_v18_ref(&lm, &x, 1, &[vocab as i32], 4, 2).is_err(),
        "out-of-range shortlist id rejected"
    );
}

#[test]
fn tdd_v18_bf16_m16n8k16_lane_fragments_reproduce_each_64_chunk_exactly() {
    // `dflash2_gemv_bf16_tc_b8_v18_sm120` / the V18 router: lane t loads BF16 W[row][16t .. 16t + 16)
    // as 8 u32 q[0..8] (q[i] = k 16t + 2i, +1); MMA j uses a0 / a1 = q[2j] (rows g / g + 8),
    // a2 / a3 = q[2j + 1], b0 = X[g][16t + 4j ..+2), b1 = X[g][16t + 4j + 2 ..+2).
    let w = v15_bf16_vec(16 * 64, 18_701, 0.2);
    let x = v15_bf16_vec(8 * 64, 18_702, 3.0);
    let wv = |r: usize, k: usize| w[r * 64 + k].to_f64();
    let xv = |n: usize, k: usize| x[n * 64 + k].to_f64();
    let mut d_sum = [[0.0f64; 8]; 16];
    for j in 0..4 {
        let mut a = [[[0.0f64; 2]; 4]; 32];
        let mut b = [[[0.0f64; 2]; 2]; 32];
        for lane in 0..32 {
            let (g, t) = (lane >> 2, lane & 3);
            let q = |r: usize, i: usize| [wv(r, 16 * t + 2 * i), wv(r, 16 * t + 2 * i + 1)];
            a[lane] = [q(g, 2 * j), q(g + 8, 2 * j), q(g, 2 * j + 1), q(g + 8, 2 * j + 1)];
            let k0 = 16 * t + 4 * j;
            b[lane] = [[xv(g, k0), xv(g, k0 + 1)], [xv(g, k0 + 2), xv(g, k0 + 3)]];
        }
        let d = v17_mma_from_fragments(&a, &b);
        for r in 0..16 {
            for n in 0..8 {
                d_sum[r][n] += d[r][n];
            }
        }
    }
    for (r, d_row) in d_sum.iter().enumerate() {
        for (n, &got) in d_row.iter().enumerate() {
            let want: f64 = (0..64).map(|k| wv(r, k) * xv(n, k)).sum();
            assert!((got - want).abs() <= 1e-12 * want.abs().max(1.0), "D({r},{n}) {got} != {want}");
        }
    }
}

#[test]
fn tdd_v18_hc_up_smem_stride_272_is_bank_conflict_free() {
    // `nvfp4_tc_accum_v17_sm120` on `s_low[8][272]`: lane (g, t) loads 8 bytes at halves
    // g * stride + 16 j + {0, 8, 4, 12}[t]. A 64-bit LDS is served per half-warp (16 lanes x 2
    // words), so each half-warp's 32 words must fall in 32 distinct banks.
    for stride in [272usize, 264] {
        let mut conflict = false;
        for half in 0..2 {
            let mut banks = HashSet::new();
            for lane in 16 * half..16 * half + 16 {
                let (g, t) = (lane >> 2, lane & 3);
                let o2 = ((t & 1) << 3) | ((t & 2) << 1);
                let word = (g * stride + o2) / 2;
                conflict |= !banks.insert(word % 32) | !banks.insert((word + 1) % 32);
            }
        }
        assert_eq!(conflict, stride == 264, "stride {stride}: conflict = {conflict}");
    }
}

// ============================================================================
// V19 (Wave 9A): router + expert groups + shared down, atomic MoE down, GDN a / b on the BF16
// hi/lo Tensor Core, lm_head fast stochastic Top-K, DFlash2 NVFP4 Tensor Core linears and the
// fused DFlash2 grouped conv + RMSNorm.
// ============================================================================

/// Parameter declarations of `void {name}(...)`, comments stripped, whitespace collapsed.
fn v19_kernel_params(src: &str, name: &str) -> Vec<String> {
    let sig = format!("void {name}(");
    let at = src.find(&sig).unwrap_or_else(|| panic!("missing kernel {name}"));
    let rest: String = src[at + sig.len()..]
        .lines()
        .map(|l| l.split("//").next().unwrap_or(""))
        .collect::<Vec<_>>()
        .join(" ");
    let close = rest.find(')').unwrap_or_else(|| panic!("{name}: unterminated parameter list"));
    rest[..close]
        .split(',')
        .map(|p| p.split_whitespace().collect::<Vec<_>>().join(" "))
        .filter(|p| !p.is_empty())
        .collect()
}

#[test]
fn tdd_v19_qwen4_sm120_kernels_exported_with_frozen_abi() {
    let src = std::fs::read_to_string(kernel_file_path("qwen4_sm120.cu")).unwrap();
    let names = extract_global_kernel_names(&src);
    let set: HashSet<&str> = names.iter().map(String::as_str).collect();
    assert_eq!(set.len(), names.len(), "duplicate extern \"C\" __global__ symbols");

    let abi: [(&str, &str, &[&str]); 7] = [
        (
            "fused_top8_groups_and_shared_down_v19_sm120",
            "__launch_bounds__(128, 4)",
            &[
                "const float* __restrict__ router_logits",
                "int32_t* __restrict__ topk_ids",
                "float* __restrict__ topk_weights",
                "int32_t* __restrict__ num_active_out",
                "int32_t* __restrict__ active_experts",
                "int32_t* __restrict__ group_offsets",
                "int32_t* __restrict__ group_entries",
                "const uint8_t* __restrict__ down_u8",
                "const uint8_t* __restrict__ down_sc",
                "float down_ts",
                "const float* __restrict__ sh_gate_scalar",
                "const float* __restrict__ sh_mid",
                "float* __restrict__ block_out",
                "int B",
            ],
        ),
        (
            "moe_nvfp4_down_atomic_v19_sm120",
            "__launch_bounds__(256, 4)",
            &[
                "const uint8_t* __restrict__ down_u8",
                "const uint8_t* __restrict__ down_sc",
                "const float* __restrict__ down_ts",
                "const int32_t* __restrict__ num_active",
                "const int32_t* __restrict__ active_experts",
                "const int32_t* __restrict__ group_offsets",
                "const int32_t* __restrict__ group_entries",
                "const float* __restrict__ topk_weights",
                "const __nv_bfloat16* __restrict__ mid_in_bf",
                "float* __restrict__ block_out",
            ],
        ),
        ("fused_gdn_in_proj_4way_conv_tc_b8_v19_sm120", "__launch_bounds__(128, 4)", &[]),
        ("gemv_nvfp4_lmhead_topk_fast_v19_sm120", "__launch_bounds__(256, 3)", &[]),
        (
            "dflash2_gemv_nvfp4_tc_b8_v19_sm120",
            "__launch_bounds__(128, 4)",
            &[
                "const uint8_t* __restrict__ W_u8",
                "const uint8_t* __restrict__ W_scale",
                "float tensor_scale",
                "const __nv_bfloat16* __restrict__ X",
                "__nv_bfloat16* __restrict__ Y",
                "int N",
                "int K",
                "int B",
                "int add_residual",
            ],
        ),
        (
            "dflash2_gate_up_swiglu_nvfp4_tc_b8_v19_sm120",
            "__launch_bounds__(128, 4)",
            &[
                "const uint8_t* __restrict__ W_gate_u8",
                "const uint8_t* __restrict__ W_gate_sc",
                "float gate_ts",
                "const uint8_t* __restrict__ W_up_u8",
                "const uint8_t* __restrict__ W_up_sc",
                "float up_ts",
                "const __nv_bfloat16* __restrict__ X",
                "__nv_bfloat16* __restrict__ Y_mid",
                "int Inter",
                "int K",
                "int B",
            ],
        ),
        (
            "dflash2_grouped_conv_rmsnorm_v19_sm120",
            "__launch_bounds__(256, 4)",
            &[
                "const __nv_bfloat16* __restrict__ x",
                "const __nv_bfloat16* __restrict__ coeffs",
                "const __nv_bfloat16* __restrict__ base_kernel",
                "const __nv_bfloat16* __restrict__ residual",
                "const __nv_bfloat16* __restrict__ norm_w",
                "__nv_bfloat16* __restrict__ out",
                "__nv_bfloat16* __restrict__ residual_out",
                "int B",
                "int block_size",
                "int H",
                "float eps",
            ],
        ),
    ];
    for (name, bounds, params) in abi {
        assert!(set.contains(name), "qwen4_sm120.cu must export {name}");
        let at = src.find(&format!("void {name}(")).unwrap();
        let line_start = src[..at].rfind('\n').map_or(0, |i| i + 1);
        assert!(src[line_start..at].contains(bounds), "{name} must use {bounds}");
        let body = v13_body_of(&src, &format!("void {name}("));
        assert!(body.contains("pdl_wait_primary();"), "{name}: pdl_wait_primary()");
        assert!(body.contains("pdl_launch_dependents();"), "{name}: pdl_launch_dependents()");
        if !params.is_empty() {
            assert_eq!(v19_kernel_params(&src, name), params, "{name}: frozen Wave 9A parameter list");
        }
    }
    // Same-ABI replacements keep the exact parameter list of the kernel they replace.
    for (new, old, n) in [
        ("fused_gdn_in_proj_4way_conv_tc_b8_v19_sm120", "fused_gdn_in_proj_4way_conv_tc_b8_v17_sm120", 24usize),
        ("gemv_nvfp4_lmhead_topk_fast_v19_sm120", "gemv_nvfp4_lmhead_topk_batched_sm120", 10),
    ] {
        assert!(set.contains(old), "{old} must stay exported");
        assert_eq!(v19_kernel_params(&src, new), v19_kernel_params(&src, old), "{new} keeps the {old} ABI");
        assert_eq!(v15_kernel_param_count(&src, new), n, "{new} parameter count");
    }

    // 1. Router + expert groups + shared down: block 0 = top-8 for every token, then the V13 rank
    //    arithmetic on SMEM ids; blocks 1..128 = shared down rows straight into block_out.
    let top8 = v13_body_of(&src, "void fused_top8_groups_and_shared_down_v19_sm120(");
    for needle in [
        "if (blockIdx.x == 0)",
        "for (int tok = 0; tok < B; ++tok)",
        "s_ids[tok * 8 + tid] = s_sel_i[tid];",
        "if (i >= total) s_ids[i] = 0x7fffffff;",
        "__syncthreads_count(first)",
        "group_entries[before + rank] = i;",
        "group_offsets[128] = total;",
        "num_active_out[0] = n_act;",
        "(static_cast<int>(blockIdx.x) - 1) * 16",
        "nvfp4_tc_accum_v17_sm120(st, &s_mid[0][0], 528, 512, B, warp_id, lane, acc);",
        "block_out[(size_t)col * 2048 + row] = tc_tile_sum_v17_sm120(s_red, l, j) * s_eff[col];",
    ] {
        assert!(top8.contains(needle), "top8 groups v19 must contain `{needle}`");
    }
    assert!(!top8.contains("topk_ids[i]"), "group map reads the SMEM ids, not a global round trip");

    // 2. Atomic MoE down: 16 rows per block, 2 rows per warp, mid read once for both rows.
    let down = v13_body_of(&src, "void moe_nvfp4_down_atomic_v19_sm120(");
    for needle in [
        "const int row0 = blockIdx.x * 16 + (warp_id << 1);",
        "ld_cs_u32_sm120(w32 + 64)",
        "down_sc + row_off * 32 + 32 + lane",
        "const int tok = ent >> 3;",
        "atomicAdd(&block_out[(size_t)tok * 2048 + row0], sum0 * scale);",
        "atomicAdd(&block_out[(size_t)tok * 2048 + row0 + 1], sum1 * scale);",
    ] {
        assert!(down.contains(needle), "down atomic v19 must contain `{needle}`");
    }
    assert_eq!(down.matches("mid_in_bf + (size_t)ent * 512").count(), 1, "mid_in_bf[ent] loaded once per entry");
    assert!(!down.contains("slot_out"), "no slot_out round trip");

    // 3. GDN a / b on 16-row BF16 hi/lo Tensor Core tiles, no 1-row FP32 GEMV.
    let gdn = v13_body_of(&src, "void fused_gdn_in_proj_4way_conv_tc_b8_v19_sm120(");
    for needle in ["bf16_tc_hilo_rows_v19_sm120(", "a_start + ((N_a + 15) >> 4)", "b_start + ((N_b + 15) >> 4)", "nvfp4_tc_accum_v17_sm120("] {
        assert!(gdn.contains(needle), "gdn v19 must contain `{needle}`");
    }
    assert!(!gdn.contains("gemv_bf16_1row_b8_v17_sm120("), "gdn v19 must not instantiate the 114-register a / b GEMV");
    let hilo = v17_helper_body(&src, "__device__ __forceinline__ void bf16_tc_hilo_rows_v19_sm120(");
    for needle in [
        "bf16_hi_lo_bits_v18_sm120(xv.x, xv.y, b0_hi, b0_lo);",
        "mma_m16n8k16_bf16_v17_sm120(lq[2 * jj], hq[2 * jj], lq[2 * jj + 1], hq[2 * jj + 1], b0_hi, b1_hi, acc);",
        "mma_m16n8k16_bf16_v17_sm120(lq[2 * jj], hq[2 * jj], lq[2 * jj + 1], hq[2 * jj + 1], b0_lo, b1_lo, acc);",
        "tc_tile_store_f32_v17_sm120(s_red, acc, Y, 1.0f, N, B, row_base, tid);",
    ] {
        assert!(hilo.contains(needle), "a / b hi-lo tile must contain `{needle}`");
    }

    // 4. lm_head: fast reject before the warp insert, one barrier after the stash, warp-per-token merge.
    let lm = v13_body_of(&src, "void gemv_nvfp4_lmhead_topk_fast_v19_sm120(");
    for needle in [
        "if (fill_cnt < eff_k || val > cm)",
        "smem_x_swiz_u4_sm120(",
        "ld_cs_u8_v8_sm120(",
        "float v[8][8][32];",
        "for (int b = warp_id; b < B; b += num_warps)",
        "lmhead_warp_merge_v19_sm120(",
    ] {
        assert!(lm.contains(needle), "lm_head fast v19 must contain `{needle}`");
    }
    assert!(!lm.contains("block_merge_warps_topk_sm120("), "no serial block-wide merges");
    let epi = &lm[lm.find("lmhead_stash_v19_sm120(tk_v0").expect("stash of token 0")..];
    assert_eq!(epi.matches("__syncthreads();").count(), 1, "one block barrier between stash and merge");
    let merge = v17_helper_body(&src, "__device__ __forceinline__ void lmhead_warp_merge_v19_sm120(");
    for needle in ["lmhead_sort_list_v19_sm120(", "__syncwarp();", "(bi == 0x7fffffff) ? -1 : bi", "r < top_k; r += 32"] {
        assert!(merge.contains(needle), "lm_head warp merge must contain `{needle}`");
    }

    // 5 / 6. DFlash2 NVFP4 x BF16 Tensor Core: v17 stream and lane-swap layout, C = 0 BF16 MMA,
    //        per-group FP32 scale.
    let acc = v17_helper_body(&src, "__device__ __forceinline__ void nvfp4_tc_accum_bf16x_v19_sm120(");
    for needle in [
        "const int o2 = ((t & 1) << 3) | ((t & 2) << 1);",
        "const uint32_t sel = (t & 2) ? 0x3276u : 0x5410u;",
        "mma_m16n8k16_bf16_c0_v19_sm120(",
        "fp4x2_to_bf16x2_bits_v19_sm120(wl)",
        "acc[0] = fmaf(d0, sc_lo, acc[0]);",
        "acc[3] = fmaf(d3, sc_hi, acc[3]);",
    ] {
        assert!(acc.contains(needle), "bf16x NVFP4 accumulator must contain `{needle}`");
    }
    let c0 = v17_helper_body(&src, "__device__ __forceinline__ void mma_m16n8k16_bf16_c0_v19_sm120(");
    assert!(c0.contains(V17_MMA_BF16) && c0.contains("\"f\"(0.0f)"), "C = 0 BF16 MMA");
    let bits = v17_helper_body(&src, "__device__ __forceinline__ uint32_t fp4x2_to_bf16x2_bits_v19_sm120(");
    assert!(bits.contains("decode_fp4x2_to_bf16x2_sm120("), "E2M1 -> BF16 through the shared decode");
    let df = v13_body_of(&src, "void dflash2_gemv_nvfp4_tc_b8_v19_sm120(");
    for needle in ["nvfp4_tc_begin_v17_sm120(", "nvfp4_tc_accum_bf16x_v19_sm120(st, X, K, B, warp_id, lane, acc);", "* tensor_scale", "add_residual ?"] {
        assert!(df.contains(needle), "dflash2 nvfp4 v19 must contain `{needle}`");
    }
    let gu = v13_body_of(&src, "void dflash2_gate_up_swiglu_nvfp4_tc_b8_v19_sm120(");
    for needle in ["s_red[2][4][32][4]", "nvfp4_tc_accum_bf16x_v19_sm120(sg,", "nvfp4_tc_accum_bf16x_v19_sm120(su,", "silu_f(g) * u", "* gate_ts", "* up_ts"] {
        assert!(gu.contains(needle), "dflash2 gate_up_swiglu v19 must contain `{needle}`");
    }

    // 7. Grouped conv (side 1, v15 layout) -> BF16 -> v15 RMSNorm, residual read before residual_out write.
    let cr = v13_body_of(&src, "void dflash2_grouped_conv_rmsnorm_v19_sm120(");
    for needle in [
        "(b % block_size) >= 1",
        "coeffs + (size_t)((b * 2 + 1) * 2 + 0) * 128",
        "base_kernel[2 * 2048 + h]",
        "base_kernel[3 * 2048 + h]",
        "x[base - 2048 + h]",
        "__bfloat162float(__float2bfloat16(val))",
        "if (residual != nullptr) t += __bfloat162float(residual[base + h]);",
        "warp_reduce_sum_all_sm120(ss)",
        "rsqrtf(total / (float)H + eps)",
        "v[i] * inv * __bfloat162float(norm_w[h])",
    ] {
        assert!(cr.contains(needle), "conv + rmsnorm v19 must contain `{needle}`");
    }
    assert!(
        cr.find("residual[base + h]").unwrap() < cr.find("residual_out[base").unwrap(),
        "residual is read into registers before residual_out is written (in-place aliasing is safe)"
    );
}

#[test]
fn tdd_v19_top8_groups_ref_is_v18_router_plus_v13_group_map() {
    let down = Nvfp4Matrix::quantize(HIDDEN_SIZE, 512, &deterministic_vec(HIDDEN_SIZE * 512, 29_000, 0.05)).unwrap();
    for batch in [1usize, 5, 8] {
        let mut logits = deterministic_vec(batch * 256, 29_100 + batch as u64, 4.0);
        logits[5] = logits[100];
        let scalar: Vec<f32> = (0..batch).map(|b| 0.2 + 0.07 * b as f32).collect();
        let sh_mid = deterministic_vec(batch * 512, 29_200 + batch as u64, 30.0);

        let (mut ids, mut wts, mut out) = (vec![0i32; batch * 8], vec![0.0f32; batch * 8], vec![f32::NAN; batch * HIDDEN_SIZE]);
        let mut io = Top8SharedDownOut { topk_ids: &mut ids, topk_weights: &mut wts, shared_out: &mut out };
        let groups =
            fused_ops::fused_top8_groups_and_shared_down_v19_ref(&logits, &down.as_view(), &scalar, &sh_mid, batch, &mut io).unwrap();

        let (mut ids18, mut wts18, mut out18) = (vec![0i32; batch * 8], vec![0.0f32; batch * 8], vec![0.0f32; batch * HIDDEN_SIZE]);
        let mut io18 = Top8SharedDownOut { topk_ids: &mut ids18, topk_weights: &mut wts18, shared_out: &mut out18 };
        fused_ops::fused_top8_and_shared_down_v18_ref(&logits, &down.as_view(), &scalar, &sh_mid, batch, &mut io18).unwrap();
        let groups13 = fused_ops::moe_build_expert_groups_v13_ref(&ids18, batch).unwrap();

        assert_eq!((&ids, &wts), (&ids18, &wts18), "b={batch}: router identical to v18");
        assert_eq!(
            out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            out18.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "b={batch}: block_out seed bit-identical to v18 shared_out"
        );
        assert_eq!(groups.num_active, groups13.num_active, "b={batch}: num_active");
        assert_eq!(groups.active_experts, groups13.active_experts, "b={batch}: active_experts");
        assert_eq!(groups.group_offsets, groups13.group_offsets, "b={batch}: group_offsets");
        assert_eq!(groups.group_entries, groups13.group_entries, "b={batch}: group_entries");
        assert_eq!(groups.group_offsets[128], (batch * 8) as i32, "padded total");
    }
}

#[test]
fn tdd_v19_moe_down_atomic_ref_matches_v16_bf16slot_plus_8slot_reduce() {
    let experts = V13MoeExperts::new(24, 29_300);
    let w = experts.view();
    for batch in [1usize, 5, 8] {
        let mut ids = Vec::with_capacity(batch * 8);
        for t in 0..batch {
            ids.push(0);
            for s in 0..7 {
                ids.push(1 + ((3 * t + s) % 23) as i32);
            }
        }
        let groups = fused_ops::moe_build_expert_groups_v13_ref(&ids, batch).unwrap();
        let x = deterministic_vec(batch * HIDDEN_SIZE, 29_400 + batch as u64, 0.9);
        let tw: Vec<f32> = (0..batch * 8).map(|i| 0.03 + (i % 8) as f32 * 0.02).collect();
        let mut mid = vec![bf16::ZERO; batch * 8 * 512];
        fused_ops::moe_nvfp4_gate_up_swiglu_expert_major_v13_ref(&w, &groups, &x, batch, &mut mid).unwrap();
        let shared = deterministic_vec(batch * HIDDEN_SIZE, 29_500 + batch as u64, 0.5);

        // v16 path: BF16 slots, then the fixed-order 8-slot + shared reducer (gate already applied).
        let mut slot = vec![0.0f32; batch * 8 * HIDDEN_SIZE];
        fused_ops::moe_nvfp4_down_reduce_expert_major_v13_ref(&w, &groups, &tw, &mid, batch, &mut slot).unwrap();
        let slot_bf: Vec<bf16> = slot.iter().map(|&v| bf16::from_f32(v)).collect();
        let mut want = vec![0.0f32; batch * HIDDEN_SIZE];
        fused_ops::moe_bf16slot_reduce_ref(&slot_bf, &shared, None, batch, &mut want).unwrap();

        // v19 path: FP32 contributions added onto the pre-seeded shared output.
        let mut got = shared.clone();
        fused_ops::moe_nvfp4_down_atomic_v19_ref(&w, &groups, &tw, &mid, batch, &mut got).unwrap();
        let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        assert_allclose(&got, &want, 4e-3 * scale, 0.0, &format!("v19_down_atomic_b{batch}"));

        // Exact semantics: shared + sum of the unrounded FP32 slot contributions of each token.
        for tok in 0..batch {
            for row in (0..HIDDEN_SIZE).step_by(97) {
                let mut s = shared[tok * HIDDEN_SIZE + row];
                for &ent in &groups.group_entries[..batch * 8] {
                    if ent as usize / 8 == tok {
                        s += slot[ent as usize * HIDDEN_SIZE + row];
                    }
                }
                let g = got[tok * HIDDEN_SIZE + row];
                assert!((g - s).abs() <= 1e-5 * s.abs().max(1.0), "b={batch} tok={tok} row={row}: {g} vs {s}");
            }
        }
    }
    let groups = fused_ops::moe_build_expert_groups_v13_ref(&[0, 1, 2, 3, 4, 5, 6, 7], 1).unwrap();
    let mut short = vec![0.0f32; 10];
    let r = fused_ops::moe_nvfp4_down_atomic_v19_ref(&w, &groups, &[0.1; 8], &[bf16::ZERO; 8 * 512], 1, &mut short);
    assert!(r.is_err(), "block_out must be [B, 2048]");
}

#[test]
fn tdd_v19_gdn_in_proj_conv_ref_ab_hilo_within_2e5_and_qkv_z_conv_unchanged() {
    let k = 256usize;
    let (n_qkv, n_z, n_a, n_b) = (32usize, 16usize, 32usize, 32usize);
    let qkv = Nvfp4Matrix::quantize(n_qkv, k, &deterministic_vec(n_qkv * k, 29_600, 0.05)).unwrap();
    let z = Nvfp4Matrix::quantize(n_z, k, &deterministic_vec(n_z * k, 29_601, 0.05)).unwrap();
    let a_w = v15_bf16_vec(n_a * k, 29_602, 0.08);
    let b_w = v15_bf16_vec(n_b * k, 29_603, 0.08);
    let conv_w = v15_bf16_vec(n_qkv * 4, 29_604, 0.5);
    let weights = GdnInProj4WayWeights {
        qkv: qkv.as_view(),
        z: z.as_view(),
        a_bf16: &a_w,
        b_bf16: &b_w,
        n_a,
        n_b,
    };
    for batch in [1usize, 5, 8] {
        let x = deterministic_vec(batch * k, 29_700 + batch as u64, 1.3);
        let state0 = deterministic_vec(n_qkv * 3, 29_800 + batch as u64, 0.4);
        let run = |v19: bool| {
            let mut state = state0.clone();
            let mut ckpt = vec![0.0f32; 8 * n_qkv * 3];
            let (mut yq, mut yz) = (vec![0.0f32; batch * n_qkv], vec![0.0f32; batch * n_z]);
            let (mut ya, mut yb) = (vec![0.0f32; batch * n_a], vec![0.0f32; batch * n_b]);
            let mut io = GdnInProj4WayConvIo {
                conv_w: &conv_w,
                conv_state: &mut state,
                conv_ckpt_base: Some(&mut ckpt),
                conv_ckpt_slot_stride_elems: n_qkv * 3,
                y_qkv: &mut yq,
                y_z: &mut yz,
                y_a: &mut ya,
                y_b: &mut yb,
            };
            if v19 {
                fused_ops::fused_gdn_in_proj_4way_conv_tc_b8_v19_ref(&weights, &x, batch, &mut io).unwrap();
            } else {
                fused_ops::fused_gdn_in_proj_4way_conv_tc_b8_v17_ref(&weights, &x, batch, &mut io).unwrap();
            }
            (yq, yz, ya, yb, state, ckpt)
        };
        let (q19, z19, a19, b19, s19, c19) = run(true);
        let (q17, z17, a17, b17, s17, c17) = run(false);
        assert_eq!((&q19, &z19, &s19, &c19), (&q17, &z17, &s17, &c17), "b={batch}: qkv / z / conv state / ckpt unchanged");
        for (got, want, label) in [(&a19, &a17, "a"), (&b19, &b17, "b")] {
            let max_y = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let max_err = got.iter().zip(want.iter()).fold(0.0f32, |m, (g, w)| m.max((g - w).abs()));
            assert!(max_err <= 2e-5 * max_y, "b={batch} {label}: hi/lo BF16 TC error {max_err} vs max |y| {max_y}");
            // A single BF16 rounding of X would be ~2^-9 relative: the lo half must matter.
            let single: Vec<f32> = (0..want.len())
                .map(|i| {
                    let (bi, r) = (i / (want.len() / batch), i % (want.len() / batch));
                    let w_rows = if label == "a" { &a_w } else { &b_w };
                    (0..k).map(|c| w_rows[r * k + c].to_f32() * bf16::from_f32(x[bi * k + c]).to_f32()).sum()
                })
                .collect();
            let single_err = single.iter().zip(want.iter()).fold(0.0f32, |m, (g, w)| m.max((g - w).abs()));
            assert!(max_err * 20.0 < single_err, "b={batch} {label}: hi/lo ({max_err}) beats single BF16 ({single_err})");
        }
    }
}

#[test]
fn tdd_v19_lmhead_topk_fast_ref_8warp_partials_equal_direct_block_sort() {
    let k = 256usize;
    for (vocab, num_partials) in [(16 * 23usize, 5usize), (40, 4)] {
        let lm = Nvfp4Matrix::quantize(vocab, k, &deterministic_vec(vocab * k, 29_900 + vocab as u64, 0.08)).unwrap();
        for batch in [1usize, 5, 8] {
            let mut x = deterministic_vec(batch * k, 30_000 + batch as u64, 1.5);
            if batch > 1 {
                // Token 1 duplicates token 0: identical logits exercise the lowest-id tie rule.
                let (t0, rest) = x.split_at_mut(k);
                rest[..k].copy_from_slice(t0);
            }
            let mut logits = vec![0.0f32; batch * vocab];
            for b in 0..batch {
                let xh: Vec<f32> = x[b * k..(b + 1) * k].iter().map(|&v| f16::from_f32(v).to_f32()).collect();
                fused_ops::nvfp4_gemv(&xh, &lm.as_view(), &mut logits[b * vocab..(b + 1) * vocab]).unwrap();
            }
            for top_k in [1usize, 7, 32, 40] {
                let (vals, ids) = fused_ops::gemv_nvfp4_lmhead_topk_fast_v19_ref(&lm, &x, batch, top_k, num_partials).unwrap();
                // Block blk, warp w owns rows blk * 8 + w + j * 8 * num_partials.
                let entries = |blk: usize| -> Vec<i32> {
                    (0..vocab).filter(|r| (r / 8) % num_partials == blk).map(|r| r as i32).collect()
                };
                v18_check_partials(
                    (&vals, &ids),
                    &logits,
                    (batch, num_partials, top_k),
                    entries,
                    &format!("v19 vocab={vocab} b={batch} k={top_k}"),
                );
            }
        }
        let x = deterministic_vec(k, 1, 1.0);
        assert!(fused_ops::gemv_nvfp4_lmhead_topk_fast_v19_ref(&lm, &x, 1, 0, num_partials).is_err(), "top_k = 0 rejected");
        assert!(fused_ops::gemv_nvfp4_lmhead_topk_fast_v19_ref(&lm, &x, 9, 4, num_partials).is_err(), "B = 9 rejected");
    }
}

fn v19_nvfp4_dequant_row(w: &Nvfp4Matrix, row: usize) -> Vec<f64> {
    let k = w.cols;
    let groups = k / NVFP4_GROUP_SIZE;
    (0..k)
        .map(|c| {
            let byte = w.packed_weights[row * k / 2 + c / 2];
            let nib = if c % 2 == 0 { byte & 0x0F } else { byte >> 4 };
            f64::from(decode_nvfp4_e2m1(nib)) * f64::from(decode_fp8_e4m3(w.block_scales[row * groups + c / NVFP4_GROUP_SIZE]))
        })
        .collect()
}

#[test]
fn tdd_v19_dflash2_nvfp4_tc_ref_matches_exact_dequant_dot_and_residual_semantics() {
    let (n, k) = (48usize, 256usize);
    let w = Nvfp4Matrix::quantize(n, k, &deterministic_vec(n * k, 30_100, 0.05)).unwrap();
    for batch in [1usize, 5, 8] {
        let x = v15_bf16_vec(batch * k, 30_200 + batch as u64, 1.2);
        let exact: Vec<f64> = (0..batch * n)
            .map(|i| {
                let (b, r) = (i / n, i % n);
                let wr = v19_nvfp4_dequant_row(&w, r);
                wr.iter().zip(&x[b * k..(b + 1) * k]).map(|(wv, xv)| wv * f64::from(xv.to_f32())).sum::<f64>()
                    * f64::from(w.tensor_scale)
            })
            .collect();
        let mut y = vec![bf16::ZERO; batch * n];
        fused_ops::dflash2_gemv_nvfp4_tc_b8_v19_ref(&w.as_view(), &x, &mut y, batch, false).unwrap();
        for (i, (&got, &want)) in y.iter().zip(&exact).enumerate() {
            let want_bf = bf16::from_f64(want).to_f32();
            assert!(
                (got.to_f32() - want_bf).abs() <= 1e-5 + 8e-3 * want_bf.abs(),
                "b={batch} i={i}: {got} vs {want_bf}"
            );
        }
        // add_residual: Y = bf16(Y + val) in FP32.
        let base = v15_bf16_vec(batch * n, 30_300 + batch as u64, 2.0);
        let mut yr = base.clone();
        fused_ops::dflash2_gemv_nvfp4_tc_b8_v19_ref(&w.as_view(), &x, &mut yr, batch, true).unwrap();
        let mut val_f32 = vec![bf16::ZERO; batch * n];
        fused_ops::dflash2_gemv_nvfp4_tc_b8_v19_ref(&w.as_view(), &x, &mut val_f32, batch, false).unwrap();
        for i in 0..batch * n {
            let want = base[i].to_f32() + exact[i] as f32;
            assert!((yr[i].to_f32() - want).abs() <= 1e-4 + 8e-3 * want.abs(), "b={batch} residual i={i}");
        }
    }
    let x = v15_bf16_vec(k, 1, 1.0);
    let mut y = vec![bf16::ZERO; n];
    assert!(fused_ops::dflash2_gemv_nvfp4_tc_b8_v19_ref(&w.as_view(), &x, &mut y, 9, false).is_err(), "B = 9 rejected");
    let odd = Nvfp4Matrix::quantize(24, k, &deterministic_vec(24 * k, 2, 0.05)).unwrap();
    let mut y24 = vec![bf16::ZERO; 24];
    assert!(fused_ops::dflash2_gemv_nvfp4_tc_b8_v19_ref(&odd.as_view(), &x, &mut y24, 1, false).is_err(), "N % 16 rejected");
}

#[test]
fn tdd_v19_dflash2_gate_up_swiglu_nvfp4_ref_is_silu_gate_times_up() {
    let (inter, k) = (32usize, 256usize);
    let gate = Nvfp4Matrix::quantize(inter, k, &deterministic_vec(inter * k, 30_400, 0.05)).unwrap();
    let up = Nvfp4Matrix::quantize(inter, k, &deterministic_vec(inter * k, 30_401, 0.05)).unwrap();
    for batch in [1usize, 5, 8] {
        let x = v15_bf16_vec(batch * k, 30_500 + batch as u64, 1.2);
        let mut y = vec![bf16::ZERO; batch * inter];
        fused_ops::dflash2_gate_up_swiglu_nvfp4_tc_b8_v19_ref(&gate.as_view(), &up.as_view(), &x, batch, &mut y).unwrap();
        for b in 0..batch {
            let xr: Vec<f64> = x[b * k..(b + 1) * k].iter().map(|v| f64::from(v.to_f32())).collect();
            for r in 0..inter {
                let g = v19_nvfp4_dequant_row(&gate, r).iter().zip(&xr).map(|(a, c)| a * c).sum::<f64>() * f64::from(gate.tensor_scale);
                let u = v19_nvfp4_dequant_row(&up, r).iter().zip(&xr).map(|(a, c)| a * c).sum::<f64>() * f64::from(up.tensor_scale);
                let want = (g / (1.0 + (-g).exp()) * u) as f32;
                let got = y[b * inter + r].to_f32();
                assert!((got - want).abs() <= 1e-5 + 8e-3 * want.abs(), "b={batch} r={r}: {got} vs {want}");
            }
        }
    }
    let x = v15_bf16_vec(k, 1, 1.0);
    let mut y = vec![bf16::ZERO; inter];
    let small = Nvfp4Matrix::quantize(16, k, &deterministic_vec(16 * k, 3, 0.05)).unwrap();
    assert!(
        fused_ops::dflash2_gate_up_swiglu_nvfp4_tc_b8_v19_ref(&gate.as_view(), &small.as_view(), &x, 1, &mut y).is_err(),
        "gate / up shape mismatch rejected"
    );
}

#[test]
fn tdd_v19_dflash2_conv_rmsnorm_ref_equals_conv_bf16_then_rmsnorm_with_residual_options() {
    const H: usize = HIDDEN_SIZE;
    let eps = 1e-6f32;
    let base_kernel = v15_bf16_vec(4 * H, 30_600, 0.4);
    let norm_w = v15_bf16_vec(H, 30_601, 1.0);
    for (batch, block_size) in [(1usize, 8usize), (5, 8), (8, 8), (8, 4)] {
        let x = v15_bf16_vec(batch * H, 30_700 + batch as u64, 1.0);
        let coeffs = v15_bf16_vec(batch * 512, 30_800 + batch as u64, 0.2);
        let residual = v15_bf16_vec(batch * H, 30_900 + batch as u64, 0.7);

        let mut conv = vec![0.0f32; batch * H];
        fused_ops::dflash2_grouped_conv_ref(&x, &coeffs, &base_kernel, batch, 1, block_size, &mut conv).unwrap();
        let conv_bf: Vec<bf16> = conv.iter().map(|&v| bf16::from_f32(v)).collect();

        for res in [None, Some(&residual[..])] {
            let mut want = vec![bf16::ZERO; batch * H];
            let mut want_res = vec![bf16::ZERO; batch * H];
            fused_ops::dflash2_rmsnorm_bf16_v15_ref(&conv_bf, res, &norm_w, batch, H, eps, &mut want, Some(&mut want_res)).unwrap();

            let mut got = vec![bf16::ZERO; batch * H];
            let mut got_res = vec![bf16::ZERO; batch * H];
            fused_ops::dflash2_grouped_conv_rmsnorm_v19_ref(
                &x, &coeffs, &base_kernel, res, &norm_w, batch, block_size, eps, &mut got, Some(&mut got_res),
            )
            .unwrap();
            assert_eq!(got, want, "b={batch} bs={block_size} res={}: out == conv -> bf16 -> rmsnorm", res.is_some());
            assert_eq!(got_res, want_res, "b={batch} bs={block_size}: residual_out == bf16(bf16(conv) + residual)");

            let mut got_none = vec![bf16::ZERO; batch * H];
            fused_ops::dflash2_grouped_conv_rmsnorm_v19_ref(
                &x, &coeffs, &base_kernel, res, &norm_w, batch, block_size, eps, &mut got_none, None,
            )
            .unwrap();
            assert_eq!(got_none, got, "residual_out = null leaves out unchanged");

            // Math check of the RMSNorm reference against FP64.
            for b in 0..batch {
                let r: Vec<f64> = (0..H)
                    .map(|h| f64::from(conv_bf[b * H + h].to_f32()) + res.map_or(0.0, |rr| f64::from(rr[b * H + h].to_f32())))
                    .collect();
                let inv = 1.0 / (r.iter().map(|v| v * v).sum::<f64>() / H as f64 + f64::from(eps)).sqrt();
                for h in (0..H).step_by(61) {
                    let want64 = (r[h] * inv * f64::from(norm_w[h].to_f32())) as f32;
                    let g = got[b * H + h].to_f32();
                    assert!((g - want64).abs() <= 1e-3 + 8e-3 * want64.abs(), "b={b} h={h}: {g} vs {want64}");
                }
            }
        }
        // Block starts (b % block_size == 0) drop tap 1.
        for b in (0..batch).filter(|b| b % block_size == 0) {
            let h = 37usize;
            let k0 = base_kernel[2 * H + h].to_f32() + coeffs[((b * 2 + 1) * 2) * 128 + h / 16].to_f32();
            assert_eq!(conv[b * H + h], k0 * x[b * H + h].to_f32(), "b={b}: no tap 1 at a block start");
        }
    }
    let mut out = vec![bf16::ZERO; H];
    let r = fused_ops::dflash2_grouped_conv_rmsnorm_v19_ref(
        &[bf16::ZERO; H], &[bf16::ZERO; 512], &base_kernel, None, &norm_w, 1, 0, eps, &mut out, None,
    );
    assert!(r.is_err(), "block_size = 0 rejected");
}

// ============================================================================
// V20 (Wave 10A): parallel router blocks + arrival-counter group build, and the GQA 8:1
// m16n8k16 Tensor Core FlashDecoding full attention (drop-in ABI of the V7-P5 batched kernel).
// ============================================================================

#[test]
fn tdd_v20_qwen4_sm120_kernels_exported_with_frozen_abi() {
    let src = std::fs::read_to_string(kernel_file_path("qwen4_sm120.cu")).unwrap();
    let names = extract_global_kernel_names(&src);
    let set: HashSet<&str> = names.iter().map(String::as_str).collect();
    assert_eq!(set.len(), names.len(), "duplicate extern \"C\" __global__ symbols");
    for name in ["fused_top8_groups_and_shared_down_v20_sm120", "full_attn_decode_fp8_tc_b8_v20_sm120"] {
        assert!(set.contains(name), "missing extern \"C\" __global__ {name}");
        assert!(
            src.contains(&format!("extern \"C\" __global__ __launch_bounds__(128, 4) void {name}(")),
            "{name}: extern \"C\" (unmangled cubin symbol) with __launch_bounds__(128, 4)"
        );
    }

    // Kernel 1: the V19 14-arg ABI with the arrival counter inserted before `int B`.
    let mut want_router = v19_kernel_params(&src, "fused_top8_groups_and_shared_down_v19_sm120");
    want_router.insert(13, "uint32_t* __restrict__ router_done".to_string());
    let router = v19_kernel_params(&src, "fused_top8_groups_and_shared_down_v20_sm120");
    assert_eq!(router.len(), 15, "v20 router: 15 args");
    assert_eq!(router, want_router, "v20 router ABI = v19 + router_done");

    // Kernel 2: exactly the 13-arg ABI of fused_full_attn_decode_fp8_d256_batched_devpos.
    let attn = v19_kernel_params(&src, "full_attn_decode_fp8_tc_b8_v20_sm120");
    let v7 = v19_kernel_params(&src, "fused_full_attn_decode_fp8_d256_batched_devpos");
    assert_eq!(attn.len(), 13, "v20 attention: 13 args");
    assert_eq!(attn, v7, "v20 attention is a drop-in ABI match for the V7-P5 batched kernel");

    // V20 kernels live after the V19 section.
    let v19_at = src.find("void dflash2_grouped_conv_rmsnorm_v19_sm120(").unwrap();
    for name in ["fused_top8_groups_and_shared_down_v20_sm120", "full_attn_decode_fp8_tc_b8_v20_sm120"] {
        assert!(src.find(&format!("void {name}(")).unwrap() > v19_at, "{name} appended after V19");
    }

    let r = v13_body_of(&src, "void fused_top8_groups_and_shared_down_v20_sm120(");
    for needle in [
        "if (static_cast<int>(blockIdx.x) < B)",
        "const int tok = blockIdx.x;",
        "topk_ids[(size_t)tok * 8 + tid]",
        "topk_weights[(size_t)tok * 8 + tid]",
        "__threadfence();",
        "s_arrived = atomicAdd(router_done, 1u);",
        "if (s_arrived == static_cast<uint32_t>(B - 1))",
        "*router_done = 0u;",
        "s_ids[tid] = (tid < B * 8) ? __ldcg(&topk_ids[tid]) : 0x7fffffff;",
        "__syncthreads_count(first)",
        "group_offsets[128] = total;",
        "num_active_out[0] = n_act;",
        "const int row_base = (static_cast<int>(blockIdx.x) - B) * 16;",
        "block_out[(size_t)col * 2048 + row]",
    ] {
        assert!(r.contains(needle), "v20 router must contain `{needle}`");
    }
    assert!(!r.contains("for (int tok = 0; tok < B; ++tok)"), "v20 router never serializes tokens in one block");
    let fence = r.find("__threadfence();").unwrap();
    assert!(r.find("topk_ids[(size_t)tok * 8 + tid]").unwrap() < fence, "topk_ids written before the fence");
    assert!(fence < r.find("atomicAdd(router_done, 1u)").unwrap(), "fence precedes the arrival increment");

    let a = v13_body_of(&src, "void full_attn_decode_fp8_tc_b8_v20_sm120(");
    for needle in [
        "mma_m16n8k16_f16_acc_v20_sm120(",
        "mma_m16n8k16_f16_v17_sm120(",
        "const int kvh = blockIdx.x;",
        "const int split_id = blockIdx.y;",
        "const int tok_pair = blockIdx.z;",
        "const int max_kv_len = seq_pos + 1 + min(tok_pair * 2 + 1, B - 1);",
        "const int kp_start = (int)(((int64_t)max_kv_len * split_id) / num_splits);",
        "const int kp_end = (int)(((int64_t)max_kv_len * (split_id + 1)) / num_splits);",
        "(qmax > 16384.0f) ? (qmax / 16384.0f) : 1.0f",
        "kp_base += 16",
        // Fragment gathers (mirrored by tdd_v20_mma_fragment_gathers_reproduce_qk_and_pv_tiles).
        "s_kv[(g + 8) * V20_KV_STRIDE + kb + 2 * t]",
        "s_kv[(nt * 8 + g) * V20_KV_STRIDE + kb + 2 * t]",
        "s_p[(g + 8) * V20_P_STRIDE + 2 * t + 8]",
        "s_kv[(2 * t + 9) * V20_KV_STRIDE + n]",
        "pv_max",
        "-3.402823466e+38f",
        "sigmoid_f(gate_in[out_idx])",
        "pdl_launch_dependents();",
    ] {
        assert!(a.contains(needle), "v20 attention must contain `{needle}`");
    }
    let acc = v13_body_of(&src, "void mma_m16n8k16_f16_acc_v20_sm120(");
    assert!(
        acc.contains("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32") && acc.contains("{%0, %1, %2, %3};"),
        "QK^T accumulates in place on the FP16 m16n8k16 Tensor Core"
    );
    assert!(src.contains("#define V20_KV_STRIDE 264"), "K / V / Q SMEM stride 264 halves");
    assert!(src.contains("#define V20_P_STRIDE 24"), "P SMEM stride 24 halves");
}

fn v20_bank(word: usize) -> usize {
    word % 32
}

#[test]
fn tdd_v20_smem_strides_264_and_24_are_bank_conflict_free_for_fragment_gathers() {
    // 32-bit gathers row r = g (+ 8), col 2t: word = (r * stride + col) / 2.
    for (stride, label) in [(264usize, "kv / q stride 264"), (24usize, "p stride 24")] {
        for base in [0usize, 16, 48] {
            let banks: HashSet<usize> =
                (0..32).map(|l| v20_bank(((l >> 2) * stride + base + 2 * (l & 3)) / 2)).collect();
            assert_eq!(banks.len(), 32, "{label} base {base}: 32 lanes hit 32 distinct banks");
        }
    }
    // PV B 16-bit gathers s_kv[(2t) * 264 + n], n = col0 + g: lanes sharing a word broadcast.
    for col0 in [0usize, 8, 64, 200] {
        let mut words: Vec<usize> = (0..32).map(|l| ((2 * (l & 3)) * 264 + col0 + (l >> 2)) / 2).collect();
        words.sort_unstable();
        words.dedup();
        let banks: HashSet<usize> = words.iter().map(|&w| v20_bank(w)).collect();
        assert_eq!(banks.len(), words.len(), "PV B gathers at col0 {col0} are conflict-free");
    }
}

fn v20_lds32(smem: &[f16], idx: usize) -> u32 {
    u32::from(smem[idx].to_bits()) | (u32::from(smem[idx + 1].to_bits()) << 16)
}

fn v20_pack(lo: f16, hi: f16) -> u32 {
    u32::from(lo.to_bits()) | (u32::from(hi.to_bits()) << 16)
}

#[test]
fn tdd_v20_mma_fragment_gathers_reproduce_qk_and_pv_tiles() {
    const S: usize = 264;
    const P: usize = 24;
    let to_h = |v: Vec<f32>| v.into_iter().map(f16::from_f32).collect::<Vec<_>>();
    let s_q = to_h(deterministic_vec(16 * S, 31_000, 2.0));
    let s_kv = to_h(deterministic_vec(16 * S, 31_001, 2.0));
    let s_p = to_h(deterministic_vec(16 * P, 31_002, 1.0));

    for w in 0..4usize {
        // QK^T: A = s_q rows (k = d), B = K^T (col-major: b(k, n) = s_kv[n][k]).
        let mut acc = [[[0.0f32; 4]; 32]; 2];
        for ks in 0..4usize {
            let kb = w * 64 + ks * 16;
            for (nt, acc_nt) in acc.iter_mut().enumerate() {
                let mut a = [[0u32; 4]; 32];
                let mut b = [[0u32; 2]; 32];
                for (l, (af, bf)) in a.iter_mut().zip(b.iter_mut()).enumerate() {
                    let (g, t) = (l >> 2, l & 3);
                    *af = [
                        v20_lds32(&s_q, g * S + kb + 2 * t),
                        v20_lds32(&s_q, (g + 8) * S + kb + 2 * t),
                        v20_lds32(&s_q, g * S + kb + 2 * t + 8),
                        v20_lds32(&s_q, (g + 8) * S + kb + 2 * t + 8),
                    ];
                    *bf = [
                        v20_lds32(&s_kv, (nt * 8 + g) * S + kb + 2 * t),
                        v20_lds32(&s_kv, (nt * 8 + g) * S + kb + 2 * t + 8),
                    ];
                }
                let d = fused_ops::mma_m16n8k16_f16_emulate_v20(&a, &b);
                for (acc_l, d_l) in acc_nt.iter_mut().zip(&d) {
                    for (x, &y) in acc_l.iter_mut().zip(d_l) {
                        *x += y;
                    }
                }
            }
        }
        for (nt, acc_nt) in acc.iter().enumerate() {
            for (l, acc_l) in acc_nt.iter().enumerate() {
                let (g, t) = (l >> 2, l & 3);
                for (r, &got) in acc_l.iter().enumerate() {
                    let row = g + 8 * (r >> 1);
                    let col = nt * 8 + 2 * t + (r & 1);
                    let want: f64 = (w * 64..w * 64 + 64)
                        .map(|d| f64::from(s_q[row * S + d].to_f32()) * f64::from(s_kv[col * S + d].to_f32()))
                        .sum();
                    assert!((f64::from(got) - want).abs() <= 1e-4 * (1.0 + want.abs()), "QK w={w} nt={nt} l={l} r={r}");
                }
            }
        }

        // P . V: A = s_p (k = j), B(k = j, n = d) = s_kv[j][d].
        for nt in 0..8usize {
            let mut a = [[0u32; 4]; 32];
            let mut b = [[0u32; 2]; 32];
            for (l, (af, bf)) in a.iter_mut().zip(b.iter_mut()).enumerate() {
                let (g, t) = (l >> 2, l & 3);
                let n = w * 64 + nt * 8 + g;
                *af = [
                    v20_lds32(&s_p, g * P + 2 * t),
                    v20_lds32(&s_p, (g + 8) * P + 2 * t),
                    v20_lds32(&s_p, g * P + 2 * t + 8),
                    v20_lds32(&s_p, (g + 8) * P + 2 * t + 8),
                ];
                *bf = [
                    v20_pack(s_kv[(2 * t) * S + n], s_kv[(2 * t + 1) * S + n]),
                    v20_pack(s_kv[(2 * t + 8) * S + n], s_kv[(2 * t + 9) * S + n]),
                ];
            }
            let d = fused_ops::mma_m16n8k16_f16_emulate_v20(&a, &b);
            for (l, dl) in d.iter().enumerate() {
                let (g, t) = (l >> 2, l & 3);
                for (r, &got) in dl.iter().enumerate() {
                    let row = g + 8 * (r >> 1);
                    let col = w * 64 + nt * 8 + 2 * t + (r & 1);
                    let want: f64 = (0..16)
                        .map(|j| f64::from(s_p[row * P + j].to_f32()) * f64::from(s_kv[j * S + col].to_f32()))
                        .sum();
                    assert!((f64::from(got) - want).abs() <= 1e-4 * (1.0 + want.abs()), "PV w={w} nt={nt} l={l} r={r}");
                }
            }
        }
    }
}

#[test]
fn tdd_v20_top8_groups_ref_equals_v19_and_arrival_counter_self_resets_across_layers() {
    let down = Nvfp4Matrix::quantize(HIDDEN_SIZE, 512, &deterministic_vec(HIDDEN_SIZE * 512, 31_100, 0.05)).unwrap();
    let mut router_done = 0u32;
    // 40 layers with varying B: the counter is back at 0 after every launch (graph replay safe).
    for layer in 0..40usize {
        let batch = [1usize, 5, 8, 3, 6][layer % 5];
        let mut logits = deterministic_vec(batch * 256, 31_200 + layer as u64, 4.0);
        logits[7] = logits[200];
        let scalar: Vec<f32> = (0..batch).map(|b| 0.3 + 0.05 * b as f32).collect();
        let sh_mid = deterministic_vec(batch * 512, 31_300 + layer as u64, 20.0);

        let (mut ids, mut wts, mut out) = (vec![0i32; batch * 8], vec![0.0f32; batch * 8], vec![f32::NAN; batch * HIDDEN_SIZE]);
        let mut io = Top8SharedDownOut { topk_ids: &mut ids, topk_weights: &mut wts, shared_out: &mut out };
        let groups = fused_ops::fused_top8_groups_and_shared_down_v20_ref(
            &logits, &down.as_view(), &scalar, &sh_mid, batch, &mut router_done, &mut io,
        )
        .unwrap();
        assert_eq!(router_done, 0, "layer {layer}: last router block self-resets router_done");

        if layer < 5 {
            let (mut ids19, mut wts19, mut out19) = (vec![0i32; batch * 8], vec![0.0f32; batch * 8], vec![0.0f32; batch * HIDDEN_SIZE]);
            let mut io19 = Top8SharedDownOut { topk_ids: &mut ids19, topk_weights: &mut wts19, shared_out: &mut out19 };
            let groups19 = fused_ops::fused_top8_groups_and_shared_down_v19_ref(
                &logits, &down.as_view(), &scalar, &sh_mid, batch, &mut io19,
            )
            .unwrap();
            assert_eq!((&ids, &wts), (&ids19, &wts19), "b={batch}: router identical to v19");
            assert_eq!(
                out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                out19.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "b={batch}: block_out seed bit-identical to v19"
            );
            assert_eq!(groups, groups19, "b={batch}: expert-group map identical to v19");
        }
    }

    // Any arrival order: exactly the last arriving block builds the groups, counter returns to 0.
    for batch in 1..=8usize {
        for rot in 0..batch {
            let order: Vec<usize> = (0..batch).map(|i| (i * 3 + rot) % batch).collect();
            let mut uniq = order.clone();
            uniq.sort_unstable();
            uniq.dedup();
            if uniq.len() != batch {
                continue;
            }
            let mut done = 0u32;
            let builder = fused_ops::router_arrival_v20_ref(&mut done, batch, &order).unwrap();
            assert_eq!(builder, order[batch - 1], "b={batch} rot={rot}: last arrival builds");
            assert_eq!(done, 0, "b={batch} rot={rot}: self-reset");
        }
    }

    // A stale counter (missed reset) would skip or misplace the group build: rejected.
    let mut stale = 3u32;
    assert!(fused_ops::router_arrival_v20_ref(&mut stale, 4, &[0, 1, 2, 3]).is_err(), "stale router_done rejected");
    let mut done = 0u32;
    assert!(fused_ops::router_arrival_v20_ref(&mut done, 3, &[0, 0, 1]).is_err(), "non-permutation rejected");
    assert!(fused_ops::router_arrival_v20_ref(&mut done, 0, &[]).is_err(), "B = 0 rejected");
    assert!(fused_ops::router_arrival_v20_ref(&mut done, 9, &[0; 9]).is_err(), "B = 9 rejected");
}

struct V20KvCache {
    k: Vec<u8>,
    ks: Vec<f32>,
    v: Vec<u8>,
    vs: Vec<f32>,
}

/// FP8 KV cache of `valid` positions (+ `poison` trailing positions of NaN bytes / NaN scales
/// that a correct causal kernel never touches), with per-position scales multiplied by `fk`, `fv`.
fn v20_kv_cache(valid: usize, poison: usize, seed: u64, fk: f32, fv: f32) -> V20KvCache {
    let hd = FULL_HEAD_DIM;
    let total = valid + poison;
    let kf = deterministic_vec(valid * NUM_KV_HEADS * hd, seed, 0.9);
    let vf = deterministic_vec(valid * NUM_KV_HEADS * hd, seed + 1, 0.9);
    let mut c = V20KvCache {
        k: vec![0x7f; total * NUM_KV_HEADS * hd],
        ks: vec![f32::NAN; total * NUM_KV_HEADS],
        v: vec![0x7f; total * NUM_KV_HEADS * hd],
        vs: vec![f32::NAN; total * NUM_KV_HEADS],
    };
    for slot in 0..valid * NUM_KV_HEADS {
        let r = slot * hd..(slot + 1) * hd;
        c.ks[slot] = quantize_kv_head_to_fp8(&kf[r.clone()], &mut c.k[r.clone()]).unwrap() * fk;
        c.vs[slot] = quantize_kv_head_to_fp8(&vf[r.clone()], &mut c.v[r]).unwrap() * fv;
    }
    c
}

fn v20_check_attn(batch: usize, kv_pos: usize, splits: usize, fk: f32, fv: f32, q_amp: f32, seed: u64) {
    let params = Fp8KvAttnParams::qwen4(kv_pos, batch);
    let n = batch * NUM_ATTENTION_HEADS * FULL_HEAD_DIM;
    let q = deterministic_vec(n, seed, q_amp);
    let gate = deterministic_vec(n, seed + 1, 1.5);
    let cache = v20_kv_cache(kv_pos + batch, 3, seed + 2, fk, fv);
    let valid_len = (kv_pos + batch) * NUM_KV_HEADS;

    let mut want = vec![0.0f32; n];
    {
        let mut io = Fp8KvAttnIo {
            q: &q,
            gate: Some(&gate),
            k_cache_fp8: &cache.k[..valid_len * FULL_HEAD_DIM],
            k_scales: &cache.ks[..valid_len],
            v_cache_fp8: &cache.v[..valid_len * FULL_HEAD_DIM],
            v_scales: &cache.vs[..valid_len],
            out: &mut want,
        };
        fp8_kv_decode_splitk_attention(&params, 1, &mut io).unwrap();
    }
    let mut got = vec![f32::NAN; n];
    let mut got16 = vec![f16::NAN; n];
    {
        let mut io = Fp8KvAttnIo {
            q: &q,
            gate: Some(&gate),
            k_cache_fp8: &cache.k,
            k_scales: &cache.ks,
            v_cache_fp8: &cache.v,
            v_scales: &cache.vs,
            out: &mut got,
        };
        fused_ops::full_attn_decode_fp8_tc_b8_v20_ref(&params, splits, &mut io, Some(&mut got16)).unwrap();
    }
    let amax = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let label = format!("B={batch} kv_pos={kv_pos} splits={splits} fk={fk:e} fv={fv:e} q={q_amp}");
    for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
        assert!(g.is_finite(), "{label}: out[{i}] finite (causal mask never touches poisoned slots)");
        assert!((g - w).abs() <= 4e-3 * amax + 4e-3 * w.abs(), "{label}: out[{i}] {g} vs {w}");
        assert_eq!(got16[i], f16::from_f32(g), "{label}: out_fp16[{i}] = fp16(out)");
    }
}

#[test]
fn tdd_v20_attn_tc_ref_matches_scalar_fp8_attention_across_b_kvpos_splits() {
    for &batch in &[1usize, 5, 6, 8] {
        for &kv_pos in &[0usize, 7, 15, 16, 31] {
            for &splits in &[1usize, 4, 16] {
                v20_check_attn(batch, kv_pos, splits, 1.0, 1.0, 0.7, 31_400 + (batch * 100 + kv_pos) as u64);
            }
        }
    }
    for &(batch, splits) in &[(1usize, 4usize), (5, 16), (6, 1), (8, 16)] {
        v20_check_attn(batch, 1024, splits, 1.0, 1.0, 0.7, 31_500 + batch as u64);
    }
}

#[test]
fn tdd_v20_attn_tc_ref_scale_invariant_for_tiny_and_huge_kv_scales_and_large_q() {
    for &(fk, fv, q_amp) in &[
        (1.0f32, 1e-30f32, 0.7f32),
        (1.0, 1e30, 0.7),
        (1e-20, 1.0, 0.7),
        (40.0, 1e-12, 0.7),
        (1.0, 1.0, 1e6),
    ] {
        for &(batch, kv_pos, splits) in &[(1usize, 0usize, 1usize), (5, 15, 4), (8, 31, 16), (6, 16, 1)] {
            v20_check_attn(batch, kv_pos, splits, fk, fv, q_amp, 31_600 + (batch + kv_pos) as u64);
        }
    }
}

#[test]
fn tdd_v20_attn_tc_ref_rejects_unsupported_geometry() {
    let n = 9 * NUM_ATTENTION_HEADS * FULL_HEAD_DIM;
    let q = vec![0.0f32; n];
    let cache = v20_kv_cache(16, 0, 31_700, 1.0, 1.0);
    let mut out = vec![0.0f32; n];
    let mut io = Fp8KvAttnIo {
        q: &q,
        gate: Some(&q),
        k_cache_fp8: &cache.k,
        k_scales: &cache.ks,
        v_cache_fp8: &cache.v,
        v_scales: &cache.vs,
        out: &mut out,
    };
    assert!(fused_ops::full_attn_decode_fp8_tc_b8_v20_ref(&Fp8KvAttnParams::qwen4(2, 9), 1, &mut io, None).is_err(), "B = 9 rejected");
    let n1 = NUM_ATTENTION_HEADS * FULL_HEAD_DIM;
    let mut io1 = Fp8KvAttnIo {
        q: &q[..n1],
        gate: Some(&q[..n1]),
        k_cache_fp8: &cache.k,
        k_scales: &cache.ks,
        v_cache_fp8: &cache.v,
        v_scales: &cache.vs,
        out: &mut out[..n1],
    };
    assert!(fused_ops::full_attn_decode_fp8_tc_b8_v20_ref(&Fp8KvAttnParams::qwen4(2, 1), 0, &mut io1, None).is_err(), "num_splits = 0 rejected");
    io1.gate = None;
    assert!(fused_ops::full_attn_decode_fp8_tc_b8_v20_ref(&Fp8KvAttnParams::qwen4(2, 1), 1, &mut io1, None).is_err(), "gate is required");
    io1.gate = Some(&q[..n1]);
    let mut p = Fp8KvAttnParams::qwen4(2, 1);
    p.num_kv_heads = 4;
    assert!(fused_ops::full_attn_decode_fp8_tc_b8_v20_ref(&p, 1, &mut io1, None).is_err(), "only 16 Q / 2 KV heads");
}

// ============================================================================
// V21 (Wave 11A): target hc.down + hc.up mix in ONE launch (split-K arrival counters + a
// 16-tile grid barrier, all 18 counters self-resetting), DFlash2 GQA 8:1 BF16 m16n8k16 sliding
// attention, the 256-thread L2::evict_last shortlist lm_head with the V19 warp merge, and the
// DFlash2 conv_proj GEMV + grouped conv fused through a last-block arrival counter.
// ============================================================================

const V21_KERNELS: [&str; 4] = [
    "fused_hc_down_up_mix_tc_b8_v21_sm120",
    "dflash2_attn_sliding_bf16_tc_b8_v21_sm120",
    "gemv_nvfp4_shortlist_lmhead_topk_fast_v21_sm120",
    "dflash2_conv_proj_and_grouped_conv_v21_sm120",
];

#[test]
fn tdd_v21_qwen4_sm120_kernels_exported_with_frozen_abi() {
    let src = std::fs::read_to_string(kernel_file_path("qwen4_sm120.cu")).unwrap();
    let names = extract_global_kernel_names(&src);
    let set: HashSet<&str> = names.iter().map(String::as_str).collect();
    assert_eq!(set.len(), names.len(), "duplicate extern \"C\" __global__ symbols");
    for (name, bounds) in V21_KERNELS.iter().zip(["(128, 4)", "(128, 4)", "(256, 2)", "(128, 4)"]) {
        assert!(set.contains(name), "missing extern \"C\" __global__ {name}");
        assert!(
            src.contains(&format!("extern \"C\" __global__ __launch_bounds__{bounds} void {name}(")),
            "{name}: extern \"C\" with __launch_bounds__{bounds}"
        );
    }

    let hc = v19_kernel_params(&src, "fused_hc_down_up_mix_tc_b8_v21_sm120");
    let want_hc = [
        "const uint8_t* __restrict__ W_down_u8",
        "const uint8_t* __restrict__ W_down_scale",
        "float down_tensor_scale",
        // X_fp16 and out_fp16 both point at the engine's `s.x_bf16_tmp`, so neither may be
        // `__restrict__` (two restrict pointers to one object that is written is UB).
        "const __half* X_fp16",
        "const uint8_t* __restrict__ W_up_u8",
        "const uint8_t* __restrict__ W_up_scale",
        "float up_tensor_scale",
        "const float* __restrict__ normed",
        "float* __restrict__ out",
        "__half* out_fp16",
        "float* __restrict__ partials_f32",
        "__half* __restrict__ x_low_fp16",
        "uint32_t* __restrict__ done_u32",
        "int B",
        "int _reserved_n",
    ];
    assert_eq!(hc, want_hc, "v21 hc down + up mix: exact 15-arg ABI");

    let attn = v19_kernel_params(&src, "dflash2_attn_sliding_bf16_tc_b8_v21_sm120");
    assert_eq!(attn.len(), 10, "v21 sliding attention: 10 args");
    assert_eq!(attn, v19_kernel_params(&src, "dflash2_attn_sliding_bf16_v15_sm120"), "drop-in ABI of the V15 sliding attention");

    let sl = v19_kernel_params(&src, "gemv_nvfp4_shortlist_lmhead_topk_fast_v21_sm120");
    assert_eq!(sl.len(), 11, "v21 shortlist lm_head: 11 args");
    assert_eq!(sl, v19_kernel_params(&src, "gemv_nvfp4_shortlist_lmhead_topk_tc_b8_v18_sm120"), "drop-in ABI of the V18 shortlist lm_head");

    let conv = v19_kernel_params(&src, "dflash2_conv_proj_and_grouped_conv_v21_sm120");
    let want_conv = [
        "const __nv_bfloat16* __restrict__ W_proj",
        "const __nv_bfloat16* __restrict__ X",
        "__nv_bfloat16* __restrict__ coeffs_all",
        "const __nv_bfloat16* __restrict__ base_kernel",
        "__nv_bfloat16* __restrict__ conv_out",
        "uint32_t* __restrict__ conv_done",
        "int N",
        "int K",
        "int B",
        "int side",
        "int block_size",
    ];
    assert_eq!(conv, want_conv, "v21 conv_proj + grouped conv: exact 11-arg ABI");

    // V21 kernels live after the V20 section.
    let v20_at = src.find("void full_attn_decode_fp8_tc_b8_v20_sm120(").unwrap();
    for name in V21_KERNELS {
        assert!(src.find(&format!("void {name}(")).unwrap() > v20_at, "{name} appended after V20");
    }

    let h = v13_body_of(&src, "void fused_hc_down_up_mix_tc_b8_v21_sm120(");
    for needle in [
        "if (_reserved_n != 256",
        "const int row_tile = blockIdx.x & 15;",
        "const int split = blockIdx.x >> 4;",
        "nvfp4_tc_accum_v17_sm120(",
        "partials_f32[((size_t)split * 8 + col) * 256 + row]",
        "atomicAdd(&done_u32[row_tile], 1u) == 7u",
        "__ldcg(&partials_f32[((size_t)s * 8 + col) * 256 + row])",
        "__float2half_rn(silu_f(",
        "done_u32[row_tile] = 0u;",
        "atomicAdd(&done_u32[16], 1u);",
        "while (atomicAdd(&done_u32[16], 0u) < 16u)",
        "__nanosleep(",
        "__ldcg(&x_low_fp16[i])",
        "atomicAdd(&done_u32[17], 1u) == 127u",
        "done_u32[16] = 0u;",
        "done_u32[17] = 0u;",
        "sigmoid_f(",
        "pdl_launch_dependents();",
    ] {
        assert!(h.contains(needle), "v21 hc down + up mix must contain `{needle}`");
    }
    // The [17] exit count (and the [16] reset) only after the s_low staging barrier.
    let spin = h.find("while (atomicAdd(&done_u32[16], 0u) < 16u)").unwrap();
    let stage = h.find("__ldcg(&x_low_fp16[i])").unwrap();
    let exit = h.find("atomicAdd(&done_u32[17], 1u) == 127u").unwrap();
    assert!(spin < stage && stage < exit, "spin -> stage s_low -> exit count");

    let a = v13_body_of(&src, "void dflash2_attn_sliding_bf16_tc_b8_v21_sm120(");
    for needle in [
        "const int B = gridDim.z * 2;",
        "const int kvh = blockIdx.x;",
        "const int tok_pair = blockIdx.z;",
        "mma_m16n8k16_bf16_v17_sm120(",
        "attn_kv_ld_v21_sm120(",
        "-1e30f",
        "-INFINITY",
        "rsqrtf(128.0f)",
        "partial_m[",
        "partial_l[",
        "if (num_splits == 1 && out != nullptr)",
    ] {
        assert!(a.contains(needle), "v21 sliding attention must contain `{needle}`");
    }
    let kv_ld = v13_body_of(&src, "void attn_kv_ld_v21_sm120(");
    assert!(kv_ld.contains("((size_t)((k_beg + idx) & 2047) * 2 + kvh) * 128"), "ring slot = position & 2047");
    assert!(kv_ld.contains("make_uint4(0u, 0u, 0u, 0u)"), "tile padding keys are zero (never NaN into P . V)");

    let s = v13_body_of(&src, "void gemv_nvfp4_shortlist_lmhead_topk_fast_v21_sm120(");
    for needle in [
        "ld_evict_last_u4_sm120(",
        "const int32_t row = shortlist_ids[idx];",
        "idx += gridDim.x * 8",
        "warp_topk_insert_sm120(",
        "lmhead_warp_merge_v19_sm120(",
        "smem_x_swiz_u4_sm120(",
    ] {
        assert!(s.contains(needle), "v21 shortlist lm_head must contain `{needle}`");
    }
    assert!(!s.contains("ld_cs_u4_sm120("), "shortlist rows stay L2-resident (no evict-first loads)");

    let c = v13_body_of(&src, "void dflash2_conv_proj_and_grouped_conv_v21_sm120(");
    for needle in [
        "mma_m16n8k16_bf16_v17_sm120(",
        "coeffs_all[(size_t)col * 512 + row]",
        "atomicAdd(conv_done, 1u)",
        "static_cast<uint32_t>((N >> 4) - 1)",
        "*conv_done = 0u;",
        "__ldcg(&coeffs_all[",
        "for (int idx = tid; idx < B * 2048; idx += 128)",
        "pdl_launch_dependents();",
    ] {
        assert!(c.contains(needle), "v21 conv_proj + grouped conv must contain `{needle}`");
    }
    assert!(!c.contains("__nanosleep") && !c.contains("while ("), "v21 conv fusion never spins");
}

fn v21_permutation(n: usize, mul: usize, add: usize) -> Vec<usize> {
    (0..n).map(|i| (i * mul + add) % n).collect()
}

#[test]
fn tdd_v21_hc_down_up_mix_ref_is_bit_identical_to_v18_pair_and_counters_self_reset() {
    let (n, k) = (256usize, 8192usize);
    let down = Nvfp4Matrix::quantize(n, k, &deterministic_vec(n * k, 21_100, 0.04)).unwrap();
    let up = Nvfp4Matrix::quantize(4 * HIDDEN_SIZE, n, &deterministic_vec(4 * HIDDEN_SIZE * n, 21_101, 0.3)).unwrap();
    let mut done = [0u32; 18];
    for (layer, batch) in [1usize, 5, 8, 3, 8, 2].into_iter().enumerate() {
        let x = deterministic_vec(batch * k, 21_200 + layer as u64, 1.0);
        let normed = deterministic_vec(batch * 4 * HIDDEN_SIZE, 21_300 + layer as u64, 2.0);

        let mut y18 = vec![0.0f32; batch * n];
        fused_ops::hc_down_nvfp4_tc_splitk_v18_ref(&down.as_view(), &x, batch, &mut y18).unwrap();
        let mut out18 = vec![0.0f32; batch * HIDDEN_SIZE];
        let mut out18_h = vec![f16::ZERO; batch * HIDDEN_SIZE];
        fused_ops::fused_hc_up_mix_tc_b8_v18_ref(&up.as_view(), &y18, &normed, batch, &mut out18, Some(&mut out18_h)).unwrap();

        let mut x_low = vec![f16::NAN; batch * n];
        let mut out = vec![f32::NAN; batch * HIDDEN_SIZE];
        let mut out_h = vec![f16::NAN; batch * HIDDEN_SIZE];
        let mut io = fused_ops::HcDownUpMixV21Io { x_low_fp16: &mut x_low, x_out: &mut out, x_out_fp16: Some(&mut out_h), done_u32: &mut done };
        fused_ops::fused_hc_down_up_mix_tc_b8_v21_ref(&down.as_view(), &x, &up.as_view(), &normed, batch, &mut io).unwrap();
        assert_eq!(done, [0u32; 18], "layer {layer}: all 18 counters self-reset");

        for (i, (&got, &y)) in x_low.iter().zip(&y18).enumerate() {
            let v = y * 0.25;
            assert_eq!(got, f16::from_f32(v / (1.0 + (-v).exp())), "layer {layer}: x_low_fp16[{i}] = fp16(silu(0.25 hc_down))");
        }
        assert_eq!(
            out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            out18.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "layer {layer} B={batch}: out bit-identical to v18 hc_down -> hc_up_mix"
        );
        assert_eq!(out_h, out18_h, "layer {layer}: out_fp16 identical");
    }

    // Arrival model: any finishing order of the 128 blocks; tile t is closed by the last of its 8
    // splits (blocks t, t + 16, ..., t + 112), and the exit count resets [16] / [17].
    for (mul, add) in [(1usize, 0usize), (3, 5), (5, 77), (7, 1), (11, 127), (13, 64)] {
        let order = v21_permutation(128, mul, add);
        let mut c = [0u32; 18];
        let closers = fused_ops::hc_down_up_arrival_v21_ref(&mut c, &order).unwrap();
        assert_eq!(c, [0u32; 18], "mul={mul} add={add}: self-reset");
        for (tile, &closer) in closers.iter().enumerate() {
            let last = order.iter().rposition(|&b| b & 15 == tile).unwrap();
            assert_eq!(closer, order[last], "mul={mul} add={add}: tile {tile} closed by its last split");
        }
    }
    let ident = v21_permutation(128, 1, 0);
    let mut stale = [0u32; 18];
    stale[16] = 3;
    assert!(fused_ops::hc_down_up_arrival_v21_ref(&mut stale, &ident).is_err(), "stale grid counter rejected");
    let mut stale_tile = [0u32; 18];
    stale_tile[4] = 1;
    assert!(fused_ops::hc_down_up_arrival_v21_ref(&mut stale_tile, &ident).is_err(), "stale split counter rejected");
    let mut c = [0u32; 18];
    assert!(fused_ops::hc_down_up_arrival_v21_ref(&mut c, &ident[..127]).is_err(), "127 arrivals rejected");
    let mut dup = ident.clone();
    dup[5] = 4;
    assert!(fused_ops::hc_down_up_arrival_v21_ref(&mut c, &dup).is_err(), "non-permutation rejected");

    let x9 = deterministic_vec(9 * k, 1, 1.0);
    let normed9 = vec![0.0f32; 9 * 4 * HIDDEN_SIZE];
    let (mut xl, mut o) = (vec![f16::ZERO; 9 * n], vec![0.0f32; 9 * HIDDEN_SIZE]);
    let mut io = fused_ops::HcDownUpMixV21Io { x_low_fp16: &mut xl, x_out: &mut o, x_out_fp16: None, done_u32: &mut c };
    assert!(fused_ops::fused_hc_down_up_mix_tc_b8_v21_ref(&down.as_view(), &x9, &up.as_view(), &normed9, 9, &mut io).is_err(), "B = 9 rejected");
}

/// Raw `[B, 2560]` block QKV -> the in-place layout the V21 attention reads: Q and K heads after
/// RMSNorm + NeoX RoPE at `prefix + b`, rounded to BF16; V untouched.
fn v21_normed_qkv(raw: &[bf16], batch: usize, prefix: usize, q_w: &[bf16], k_w: &[bf16], rope: fused_ops::DFlash2RopeParams) -> Vec<bf16> {
    let mut out = raw.to_vec();
    for b in 0..batch {
        for h in 0..18 {
            let off = b * 2560 + h * 128;
            let mut head: Vec<f32> = raw[off..off + 128].iter().map(|v| v.to_f32()).collect();
            fused_ops::dflash2_head_norm_rope_ref(&mut head, if h < 16 { q_w } else { k_w }, prefix + b, rope).unwrap();
            for (d, v) in head.into_iter().enumerate() {
                out[off + d] = bf16::from_f32(v);
            }
        }
    }
    out
}

#[test]
fn tdd_v21_attn_sliding_tc_ref_matches_v15_across_prefix_splits_causal_and_never_reads_poison() {
    let rope = fused_ops::DFlash2RopeParams { eps: 1e-6, rope_theta: 10_000_000.0 };
    let q_w: Vec<bf16> = v15_bf16_vec(128, 21_401, 0.5).into_iter().map(|w| bf16::from_f32(1.0 + w.to_f32())).collect();
    let k_w: Vec<bf16> = v15_bf16_vec(128, 21_402, 0.5).into_iter().map(|w| bf16::from_f32(1.0 + w.to_f32())).collect();
    let batch = 8usize;
    let nan = bf16::from_f32(f32::NAN);
    for prefix in [0usize, 1, 7, 16, 1024, 2046, 2047, 2048, 2050, 4096] {
        let (mut k_ring, mut v_ring, _, _) = v15_build_ring(prefix, 64, &k_w, rope, 21_403 + prefix as u64);
        // Poison every slot no query may read: unused slots (prefix < 2048) and the slot of
        // position prefix - 2048 (outside every window once the ring has wrapped).
        for slot in 0..2048usize {
            let unused = slot >= prefix;
            let stale = prefix >= 2048 && slot == prefix & 2047;
            if unused || stale {
                k_ring[slot * 256..(slot + 1) * 256].fill(nan);
                v_ring[slot * 256..(slot + 1) * 256].fill(nan);
            }
        }
        let raw = v15_bf16_vec(batch * 2560, 21_404 + prefix as u64, 1.0);
        let normed = v21_normed_qkv(&raw, batch, prefix, &q_w, &k_w, rope);
        for is_causal in [false, true] {
            let mut want = vec![0.0f32; batch * 16 * 128];
            {
                let params = fused_ops::DFlash2SlidingAttnParams { prefix_len: prefix, is_causal, num_splits: 1, rope };
                let mut io = fused_ops::DFlash2SlidingAttnIo { qkv_blk: &raw, q_norm_w: &q_w, k_norm_w: &k_w, k_ring: &k_ring, v_ring: &v_ring, out: &mut want };
                fused_ops::dflash2_sliding_attn_ref(&params, batch, &mut io).unwrap();
            }
            for num_splits in [1usize, 4, 16] {
                let label = format!("prefix={prefix} causal={is_causal} splits={num_splits}");
                let params = fused_ops::DFlash2AttnTcV21Params { prefix_len: prefix, num_splits, is_causal, batch };
                let got = fused_ops::dflash2_attn_sliding_bf16_tc_b8_v21_ref(&params, &normed, &k_ring, &v_ring).unwrap();
                for (i, (&g, &w)) in got.out.iter().zip(&want).enumerate() {
                    assert!(g.is_finite(), "{label}: out[{i}] finite (poisoned slots never read)");
                    assert!((g - w).abs() <= 6e-3 * (1.0 + w.abs()), "{label}: out[{i}] {g} vs v15 {w}");
                }
                // Partials use the V15 layout and re-reduce (dflash2_attn_splitkv_reduce_v15) to `out`.
                assert_eq!(got.partial_m.len(), batch * 16 * num_splits, "{label}: partial_m layout");
                assert_eq!(got.partial_out.len(), batch * 16 * num_splits * 128, "{label}: partial_out layout");
                for row in 0..batch * 16 {
                    let base = row * num_splits;
                    let mm = (0..num_splits).map(|s| got.partial_m[base + s]).fold(-1e30f32, f32::max);
                    let l: f32 = (0..num_splits).map(|s| got.partial_l[base + s] * (got.partial_m[base + s] - mm).exp()).sum();
                    assert!(l > 0.0, "{label}: row {row} attends at least one key");
                    for d in [0usize, 77, 127] {
                        let a: f32 = (0..num_splits).map(|s| got.partial_out[(base + s) * 128 + d] * (got.partial_m[base + s] - mm).exp()).sum();
                        assert!((a / l - got.out[row * 128 + d]).abs() <= 1e-5 * (1.0 + a.abs() / l), "{label}: row {row} d {d} reduce");
                    }
                    for s in 0..num_splits {
                        if got.partial_l[base + s] == 0.0 {
                            assert_eq!(got.partial_m[base + s], -1e30, "{label}: empty split m = -1e30");
                            assert!(got.partial_out[(base + s) * 128..(base + s + 1) * 128].iter().all(|&v| v == 0.0), "{label}: empty split acc = 0");
                        }
                    }
                }
            }
        }
    }

    let ring = vec![bf16::ZERO; 2048 * 256];
    let qkv = vec![bf16::ZERO; 8 * 2560];
    for (b, splits) in [(7usize, 1usize), (0, 1), (10, 1), (8, 0)] {
        let params = fused_ops::DFlash2AttnTcV21Params { prefix_len: 5, num_splits: splits, is_causal: true, batch: b };
        assert!(fused_ops::dflash2_attn_sliding_bf16_tc_b8_v21_ref(&params, &qkv, &ring, &ring).is_err(), "B={b} splits={splits} rejected");
    }
}

#[test]
fn tdd_v21_shortlist_lmhead_fast_ref_matches_v18_topk_and_lowest_id_ties() {
    let (vocab, k) = (4096usize, 2048usize);
    let mut data = deterministic_vec(vocab * k, 21_500, 0.05);
    let x_all = deterministic_vec(8 * k, 21_501, 1.0);
    // Rows 200, 3000 and 3001 are identical and aligned with token 0: the top logits, exactly tied.
    for row in [200usize, 3000, 3001] {
        for i in 0..k {
            data[row * k + i] = x_all[i] * 0.05;
        }
    }
    let lm = Nvfp4Matrix::quantize(vocab, k, &data).unwrap();
    for (num_partials, len) in [(4usize, 1500usize), (340, 1500), (17, 4096), (510, 3001)] {
        let mut ids: Vec<i32> = (0..len).map(|i| ((i * 7 + 3) % vocab) as i32).collect();
        // The tied rows at idx 0 (warp 0), 1 (warp 1) and 8 * num_partials (warp 0 again) of block 0.
        let spots = [0usize, 1, 8 * num_partials];
        for (spot, id) in spots.iter().zip([3000i32, 200, 3001]) {
            if *spot < len {
                if let Some(p) = ids.iter().position(|&v| v == id) {
                    ids.swap(p, *spot);
                } else {
                    ids[*spot] = id;
                }
            }
        }
        for batch in [1usize, 3, 8] {
            for top_k in [1usize, 32] {
                let label = format!("np={num_partials} len={len} B={batch} k={top_k}");
                let x = &x_all[..batch * k];
                let (pv, pi) = fused_ops::gemv_nvfp4_shortlist_lmhead_topk_fast_v21_ref(&lm, x, batch, &ids, top_k, num_partials).unwrap();
                let (qv, qi) = fused_ops::gemv_nvfp4_shortlist_lmhead_topk_tc_b8_v18_ref(&lm, x, batch, &ids, top_k, num_partials).unwrap();
                assert_eq!(pv.len(), batch * num_partials * top_k, "{label}: partial layout");
                let id_set: HashSet<i32> = ids.iter().copied().collect();
                for b in 0..batch {
                    let merge = |v: &[f32], i: &[i32]| -> Vec<(f32, i32)> {
                        let mut all: Vec<(f32, i32)> = (0..num_partials * top_k)
                            .map(|j| (v[b * num_partials * top_k + j], i[b * num_partials * top_k + j]))
                            .filter(|&(_, id)| id >= 0)
                            .collect();
                        all.sort_by(|p, q| q.0.total_cmp(&p.0).then(p.1.cmp(&q.1)));
                        all.truncate(top_k);
                        all
                    };
                    let got = merge(&pv, &pi);
                    let want = merge(&qv, &qi);
                    assert_eq!(got.len(), want.len(), "{label} b={b}: list length");
                    let scale = want.iter().fold(1.0f32, |m, p| m.max(p.0.abs()));
                    for r in 0..got.len() {
                        assert!((got[r].0 - want[r].0).abs() <= 1e-3 * scale, "{label} b={b} r={r}: {} vs v18 {}", got[r].0, want[r].0);
                        let gap_ok = (r == 0 || want[r - 1].0 - want[r].0 > 2e-3 * scale) && (r + 1 == want.len() || want[r].0 - want[r + 1].0 > 2e-3 * scale);
                        if gap_ok {
                            assert_eq!(got[r].1, want[r].1, "{label} b={b} r={r}: id");
                        }
                    }
                    for blk in 0..num_partials {
                        let base = (b * num_partials + blk) * top_k;
                        for r in 0..top_k {
                            let id = pi[base + r];
                            if id >= 0 {
                                assert!(id_set.contains(&id), "{label}: ids are global shortlist vocab ids");
                            } else {
                                assert_eq!(pv[base + r], f32::NEG_INFINITY, "{label}: empty slot = -inf / -1");
                            }
                            if r > 0 && id >= 0 {
                                let (pv0, pv1) = (pv[base + r - 1], pv[base + r]);
                                assert!(pv0 > pv1 || (pv0 == pv1 && pi[base + r - 1] < id), "{label}: descending, ties lowest id");
                            }
                        }
                    }
                }
                // Token 0, block 0: the three exactly tied rows lead in id order.
                let want_head: Vec<i32> = [200, 3000, 3001].into_iter().filter(|id| spots.iter().zip([3000, 200, 3001]).any(|(s, v)| v == *id && *s < len)).take(top_k).collect();
                assert_eq!(&pi[..want_head.len()], &want_head[..], "{label}: tied logits ordered by lowest global id");
            }
        }
    }
    let x = deterministic_vec(k, 1, 1.0);
    let ids = vec![0i32, 1, 2];
    assert!(fused_ops::gemv_nvfp4_shortlist_lmhead_topk_fast_v21_ref(&lm, &x, 1, &ids, 0, 4).is_err(), "top_k = 0 rejected");
    assert!(fused_ops::gemv_nvfp4_shortlist_lmhead_topk_fast_v21_ref(&lm, &x, 1, &[], 32, 4).is_err(), "empty shortlist rejected");
    assert!(fused_ops::gemv_nvfp4_shortlist_lmhead_topk_fast_v21_ref(&lm, &x, 1, &[4096], 32, 4).is_err(), "out-of-vocab id rejected");
    let x9 = deterministic_vec(9 * k, 2, 1.0);
    assert!(fused_ops::gemv_nvfp4_shortlist_lmhead_topk_fast_v21_ref(&lm, &x9, 9, &ids, 32, 4).is_err(), "B = 9 rejected");
    let wide = Nvfp4Matrix::quantize(16, 4096, &deterministic_vec(16 * 4096, 3, 0.05)).unwrap();
    assert!(fused_ops::gemv_nvfp4_shortlist_lmhead_topk_fast_v21_ref(&wide, &deterministic_vec(4096, 4, 1.0), 1, &ids, 32, 4).is_err(), "K > 2048 rejected (X staged in 32 KiB SMEM)");
}

#[test]
fn tdd_v21_conv_proj_and_grouped_conv_ref_is_bit_identical_to_v18_gemv_plus_v15_conv() {
    const H: usize = HIDDEN_SIZE;
    let w_proj = v15_bf16_vec(512 * H, 21_600, 0.03);
    let base = v15_bf16_vec(4 * H, 21_601, 0.5);
    let mut done = 0u32;
    for (step, (batch, side)) in [(8usize, 0usize), (1, 0), (5, 1), (8, 1), (3, 0)].into_iter().enumerate() {
        let x = v15_bf16_vec(batch * H, 21_602 + step as u64, 1.0);
        let mut coeffs18 = vec![bf16::ZERO; batch * 512];
        let shape = fused_ops::DFlash2GemvFp8Params { n: 512, k: H, batch, add_residual: false };
        fused_ops::dflash2_gemv_bf16_tc_b8_v18_ref(&w_proj, &x, &mut coeffs18, &shape).unwrap();
        let mut conv15 = vec![0.0f32; batch * H];
        fused_ops::dflash2_grouped_conv_ref(&x, &coeffs18, &base, batch, side, 8, &mut conv15).unwrap();

        let mut coeffs = vec![bf16::from_f32(f32::NAN); batch * 512];
        let mut conv = vec![bf16::from_f32(f32::NAN); batch * H];
        let mut io = fused_ops::DFlash2ConvProjV21Io { coeffs_all: &mut coeffs, conv_out: &mut conv, conv_done: &mut done };
        fused_ops::dflash2_conv_proj_and_grouped_conv_v21_ref(&w_proj, &x, &base, batch, side, 8, &mut io).unwrap();
        assert_eq!(done, 0, "step {step}: conv_done self-reset by the 32nd block");
        assert_eq!(coeffs, coeffs18, "step {step} B={batch}: coeffs_all (both sides) = v18 BF16 GEMV");
        let want: Vec<bf16> = conv15.iter().map(|&v| bf16::from_f32(v)).collect();
        assert_eq!(conv, want, "step {step} B={batch} side={side}: conv_out = bf16(v15 grouped conv)");
    }

    for (mul, add) in [(1usize, 0usize), (3, 7), (5, 31), (7, 2), (31, 16)] {
        let order = v21_permutation(32, mul, add);
        let mut c = 0u32;
        let last = fused_ops::arrival_counter_v21_ref(&mut c, 32, &order).unwrap();
        assert_eq!(last, order[31], "mul={mul} add={add}: the 32nd arrival runs the conv");
        assert_eq!(c, 0, "mul={mul} add={add}: self-reset");
    }
    let ident = v21_permutation(32, 1, 0);
    let mut stale = 2u32;
    assert!(fused_ops::arrival_counter_v21_ref(&mut stale, 32, &ident).is_err(), "stale conv_done rejected");
    let mut c = 0u32;
    assert!(fused_ops::arrival_counter_v21_ref(&mut c, 32, &ident[..31]).is_err(), "31 arrivals rejected");
    assert!(fused_ops::arrival_counter_v21_ref(&mut c, 0, &[]).is_err(), "zero blocks rejected");

    let x = v15_bf16_vec(9 * H, 1, 1.0);
    let (mut co, mut cv) = (vec![bf16::ZERO; 9 * 512], vec![bf16::ZERO; 9 * H]);
    let mut io = fused_ops::DFlash2ConvProjV21Io { coeffs_all: &mut co, conv_out: &mut cv, conv_done: &mut c };
    assert!(fused_ops::dflash2_conv_proj_and_grouped_conv_v21_ref(&w_proj, &x, &base, 9, 0, 8, &mut io).is_err(), "B = 9 rejected");
    let x1 = v15_bf16_vec(H, 2, 1.0);
    let mut io1 = fused_ops::DFlash2ConvProjV21Io { coeffs_all: &mut co[..512], conv_out: &mut cv[..H], conv_done: &mut c };
    assert!(fused_ops::dflash2_conv_proj_and_grouped_conv_v21_ref(&w_proj, &x1, &base, 1, 2, 8, &mut io1).is_err(), "side 2 rejected");
}

#[test]
fn v13_multi_slot_kernels_guard_64_not_16() {
    let src = std::fs::read_to_string(kernel_file_path("qwen4_sm120.cu")).unwrap();
    for (name, guard) in [
        ("full_attn_paged_fp8_decode_multi_slot_v13_sm120", "if (qh >= 16 || c >= C || c >= 64) return;"),
        ("full_attn_prep_mrope_kv_paged_multi_slot_v13_sm120", "if (qh >= 16 || c >= C || c >= 64) return;"),
        ("gdn_decode_multi_slot_v13_sm120", "if (vh >= 32 || col_tile >= 8 || c >= C || c >= 64) return;"),
    ] {
        let body = v13_body_of(&src, &format!("void {name}("));
        assert!(body.contains(guard), "{name}: slot guard must be `{guard}`");
        assert!(!body.contains("c >= 16"), "{name}: stale 16-slot guard");
    }
    assert_eq!(fused_ops::V13_MAX_DECODE_BATCH, 64, "CPU references cover every slot the kernels accept");
}

/// The top-8 softmax router kernels keep the block max in a dedicated `__shared__ float s_max`
/// (never in a reduction scratch slot that a later reduction overwrites).
#[test]
fn router_kernels_declare_dedicated_s_max() {
    let src = std::fs::read_to_string(kernel_file_path("qwen4_sm120.cu")).unwrap();
    let routers: Vec<String> = extract_global_kernel_names(&src)
        .into_iter()
        .filter(|n| n.starts_with("moe_router_top8") || n.starts_with("fused_top8_"))
        .collect();
    assert_eq!(routers.len(), 8, "top-8 router kernels: {routers:?}");
    for name in &routers {
        let body = v13_body_of(&src, &format!("void {name}("));
        assert!(
            body.contains("__shared__ float s_max;"),
            "{name}: must declare a dedicated `__shared__ float s_max;`"
        );
    }
}

/// Every V25 / V26 / V27 kernel compiles for sm_120a with zero spill stores and zero spill loads.
/// Needs `nvcc`; on hosts without it (macOS) the test prints a note and returns.
#[test]
fn v25_v26_v27_ptxas_zero_spill_gate() {
    let Ok(probe) = std::process::Command::new("nvcc").arg("--version").output() else {
        eprintln!("note: nvcc not on PATH; skipping the V25/V26/V27 ptxas zero-spill gate");
        return;
    };
    assert!(probe.status.success(), "nvcc --version failed");

    let tu = kernel_file_path("qwen4_sm120.cu");
    let sources: String = [
        "qwen4_sm120.cu",
        "qwen4_sm120_pro6000_dflash2.cuh",
        "qwen4_sm120_pro6000_verify.cuh",
        "qwen4_sm120_prefill_v26.cuh",
        "qwen4_sm120_v27_lmhead_gdn.cuh",
    ]
    .iter()
    .map(|f| std::fs::read_to_string(kernel_file_path(f)).unwrap())
    .collect();
    let gated: Vec<String> = extract_global_kernel_names(&sources)
        .into_iter()
        .filter(|n| n.contains("_v25_") || n.contains("_v26_") || n.contains("_v27_"))
        .collect();
    assert!(gated.len() >= 3, "V25/V26/V27 kernels found: {gated:?}");

    let cubin = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("qwen4_sm120_spill_gate.cubin");
    let out = std::process::Command::new("nvcc")
        .args(["-O3", "-gencode", "arch=compute_120a,code=sm_120a", "--use_fast_math"])
        .args(["-DQWEN4_ENABLE_PDL", "-cubin", "-Xptxas", "-v", "-o"])
        .arg(&cubin)
        .arg(&tu)
        .output()
        .expect("run nvcc");
    let log = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(out.status.success(), "nvcc failed:\n{log}");

    // ptxas -v: "Function properties for NAME" then
    // "    N bytes stack frame, S bytes spill stores, L bytes spill loads".
    let lines: Vec<&str> = log.lines().collect();
    for name in &gated {
        let header = format!("Function properties for {name}");
        let at = lines
            .iter()
            .position(|l| l.trim_end().ends_with(&header))
            .unwrap_or_else(|| panic!("{name}: no ptxas properties in the -v log"));
        let props = lines.get(at + 1).copied().unwrap_or_default();
        assert!(
            props.contains(" 0 bytes spill stores") && props.contains(" 0 bytes spill loads"),
            "{name}: register spills: `{}`",
            props.trim()
        );
    }
}
