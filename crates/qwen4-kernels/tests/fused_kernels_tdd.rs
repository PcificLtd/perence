use std::collections::HashSet;

use half::bf16;
use qwen4_core::{
    DEFAULT_PAGE_SIZE, FULL_HEAD_DIM, GB10_MAX_PERSISTING_L2_BYTES, GB10_SHARED_MEM_PER_SM_BYTES,
    HC_COUNT, HIDDEN_SIZE, INDEXER_BUDGET, INDEXER_COMPRESS_RATIO, INDEXER_HEAD_DIM,
    INDEXER_N_HEADS, LINEAR_KEY_HEAD_DIM, LINEAR_VALUE_HEAD_DIM, MOE_INTERMEDIATE_SIZE,
    NUM_ATTENTION_HEADS, NUM_KV_HEADS, NVFP4_GROUP_SIZE,
};
use qwen4_kernels::{
    CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION, ComputeBackend, CpuBackend,
    L2CachePolicy, L2PersistenceWindow, LinearAttnBf16Io, LinearAttnIo, LinearAttnParams,
    Nvfp4Matrix, PLE_CLAMP_EPS, PartialRopeKvIo, PartialRopeKvParams, PdlConfig, PdlLaunchAttrs,
    PleGateParams, QsaSparseAttnIo, QsaSparseAttnParams, RmsNormHcMixParams, all_kernel_specs,
    clamp_l2_window_bytes, decode_fp8_e4m3, decode_nvfp4_e2m1, encode_fp8_e4m3, encode_nvfp4_e2m1,
    fused_linear_attn_step, fused_linear_attn_step_bf16_state, fused_partial_rope_kv_scatter,
    fused_ple_gate_value, fused_rmsnorm_hc_mix, fused_swiglu_nvfp4_gemv, pdl_enabled_ptx,
    qsa_select_top_k_blocks, qsa_sparse_attention, recommended_swizzle_group_m, swizzle_cta_id,
    unswizzle_cta_id,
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

#[test]
fn tdd_fused_rmsnorm_hc_mix_matches_unfused_reference_at_h2048() {
    let num_tokens = 3;
    let params = RmsNormHcMixParams::qwen4(num_tokens);
    assert_eq!(params.hidden_size, HIDDEN_SIZE);
    assert_eq!(params.hidden_size, 2048);
    assert_eq!(params.hc_count, HC_COUNT);
    assert_eq!(params.hc_count, 4);

    let streams = deterministic_vec(num_tokens * HC_COUNT * HIDDEN_SIZE, 11, 1.5);
    let hc_weights = deterministic_vec(num_tokens * HC_COUNT, 17, 0.8);
    let norm_weight = deterministic_vec(HIDDEN_SIZE, 23, 1.2);

    // Naive unfused reference: step 1 materialize mixed, step 2 compute RMS, step 3 scale.
    let mut expected = vec![0.0f32; num_tokens * HIDDEN_SIZE];
    for t in 0..num_tokens {
        let mut mixed = vec![0.0f32; HIDDEN_SIZE];
        for s in 0..HC_COUNT {
            let w = hc_weights[t * HC_COUNT + s];
            let base = (t * HC_COUNT + s) * HIDDEN_SIZE;
            for d in 0..HIDDEN_SIZE {
                mixed[d] += w * streams[base + d];
            }
        }
        let sum_sq: f64 = mixed.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        let inv_rms = (1.0 / ((sum_sq / (HIDDEN_SIZE as f64)) + f64::from(params.eps)).sqrt()) as f32;
        for d in 0..HIDDEN_SIZE {
            expected[t * HIDDEN_SIZE + d] = mixed[d] * inv_rms * norm_weight[d];
        }
    }

    let mut actual = vec![0.0f32; num_tokens * HIDDEN_SIZE];
    fused_rmsnorm_hc_mix(&params, &streams, &hc_weights, &norm_weight, &mut actual).unwrap();
    assert_allclose(&actual, &expected, 1e-5, 1e-5, "fused_rmsnorm_hc_mix");

    // Verify ComputeBackend dispatch on CpuBackend produces identical output.
    let backend = CpuBackend;
    let mut backend_out = vec![0.0f32; num_tokens * HIDDEN_SIZE];
    backend
        .fused_rmsnorm_hc_mix(&params, &streams, &hc_weights, &norm_weight, &mut backend_out)
        .unwrap();
    assert_eq!(backend_out, actual);
}

#[test]
fn tdd_fused_ple_gate_value_matches_unfused_reference_at_h2048() {
    let num_tokens = 2;
    let params = PleGateParams::qwen4(num_tokens);
    assert_eq!(params.hidden_size, 2048);
    assert_ne!(params.hidden_size, 2560);

    let mut gate = deterministic_vec(num_tokens * HIDDEN_SIZE, 31, 4.0);
    // Explicitly test edge values: zero, tiny positive/negative below clamp(1e-6), large values.
    gate[0] = 0.0;
    gate[1] = 1e-9;
    gate[2] = -1e-9;
    gate[3] = 1e-6;
    gate[4] = -1e-6;
    gate[5] = 9.0;
    gate[6] = -9.0;
    let value = deterministic_vec(num_tokens * HIDDEN_SIZE, 37, 2.0);

    let expected: Vec<f32> = gate
        .iter()
        .zip(value.iter())
        .map(|(&g, &v)| {
            let clamped = g.abs().max(PLE_CLAMP_EPS);
            let rooted = clamped.sqrt();
            let signed = if g > 0.0 {
                rooted
            } else if g < 0.0 {
                -rooted
            } else {
                0.0
            };
            let sig = 1.0 / (1.0 + (-signed).exp());
            sig * v
        })
        .collect();

    let mut actual = vec![0.0f32; num_tokens * HIDDEN_SIZE];
    fused_ple_gate_value(&params, &gate, &value, &mut actual).unwrap();
    assert_allclose(&actual, &expected, 1e-6, 1e-6, "fused_ple_gate_value");

    // Zero gate must give sigmoid(0.0) = 0.5 * value[0].
    assert!((actual[0] - 0.5 * value[0]).abs() < 1e-6);
}

#[test]
fn tdd_fused_partial_rope_kv_scatter_rotates_64_of_256_and_scatters_bf16() {
    let num_tokens = 4;
    let params = PartialRopeKvParams::qwen4(num_tokens);
    assert_eq!(params.head_dim, FULL_HEAD_DIM);
    assert_eq!(params.head_dim, 256);
    assert_eq!(params.rotary_dim, 64);
    assert_eq!(params.num_q_heads, NUM_ATTENTION_HEADS);
    assert_eq!(params.num_kv_heads, NUM_KV_HEADS);

    let q_init = deterministic_vec(num_tokens * NUM_ATTENTION_HEADS * FULL_HEAD_DIM, 41, 1.5);
    let k_init = deterministic_vec(num_tokens * NUM_KV_HEADS * FULL_HEAD_DIM, 43, 1.5);
    let v = deterministic_vec(num_tokens * NUM_KV_HEADS * FULL_HEAD_DIM, 47, 1.5);
    let positions = vec![0u32, 7, 129, 4096];
    let total_slots = 2 * DEFAULT_PAGE_SIZE;
    let slot_mapping = vec![3usize, DEFAULT_PAGE_SIZE + 3, 12, total_slots - 4];

    // Naive unfused reference RoPE on first 64 dims only.
    let mut expected_q = q_init.clone();
    let mut expected_k = k_init.clone();
    let half = params.rotary_dim / 2;
    for (t, &pos_u32) in positions.iter().enumerate() {
        let pos = f64::from(pos_u32);
        for i in 0..half {
            let inv_freq = 1.0 / params.rope_theta.powf((2 * i) as f64 / (params.rotary_dim as f64));
            let angle = pos * inv_freq;
            let cos = angle.cos() as f32;
            let sin = angle.sin() as f32;

            for qh in 0..NUM_ATTENTION_HEADS {
                let base = (t * NUM_ATTENTION_HEADS + qh) * FULL_HEAD_DIM;
                let x0 = expected_q[base + i];
                let x1 = expected_q[base + i + half];
                expected_q[base + i] = x0 * cos - x1 * sin;
                expected_q[base + i + half] = x1 * cos + x0 * sin;
            }
            for kvh in 0..NUM_KV_HEADS {
                let base = (t * NUM_KV_HEADS + kvh) * FULL_HEAD_DIM;
                let x0 = expected_k[base + i];
                let x1 = expected_k[base + i + half];
                expected_k[base + i] = x0 * cos - x1 * sin;
                expected_k[base + i + half] = x1 * cos + x0 * sin;
            }
        }
    }

    let mut q = q_init.clone();
    let mut k = k_init.clone();
    let mut k_cache = vec![bf16::ZERO; total_slots * NUM_KV_HEADS * FULL_HEAD_DIM];
    let mut v_cache = vec![bf16::ZERO; total_slots * NUM_KV_HEADS * FULL_HEAD_DIM];

    let mut io = PartialRopeKvIo {
        q: &mut q,
        k: &mut k,
        v: &v,
        positions: &positions,
        slot_mapping: &slot_mapping,
        k_cache: &mut k_cache,
        v_cache: &mut v_cache,
    };
    fused_partial_rope_kv_scatter(&params, &mut io).unwrap();

    assert_allclose(&q, &expected_q, 1e-5, 1e-5, "partial_rope_q");
    assert_allclose(&k, &expected_k, 1e-5, 1e-5, "partial_rope_k");

    // Trailing 192 dimensions (64..256) must be bit-identical to inputs.
    for (t, &slot) in slot_mapping.iter().enumerate() {
        for qh in 0..NUM_ATTENTION_HEADS {
            let base = (t * NUM_ATTENTION_HEADS + qh) * FULL_HEAD_DIM;
            assert_eq!(
                &q[base + 64..base + 256],
                &q_init[base + 64..base + 256],
                "unrotated Q dims must be untouched"
            );
        }
        // Check BF16 paged KV scatter slots.
        for kvh in 0..NUM_KV_HEADS {
            let src = (t * NUM_KV_HEADS + kvh) * FULL_HEAD_DIM;
            let dst = (slot * NUM_KV_HEADS + kvh) * FULL_HEAD_DIM;
            for d in 0..FULL_HEAD_DIM {
                assert_eq!(k_cache[dst + d], bf16::from_f32(expected_k[src + d]));
                assert_eq!(v_cache[dst + d], bf16::from_f32(v[src + d]));
            }
        }
    }
}

#[test]
fn tdd_nvfp4_e2m1_and_fp8_e4m3_codecs_and_fused_swiglu_gemv() {
    // Verify all 16 NVFP4 E2M1 codes.
    let expected_lut = [
        0.0f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];
    for (nibble, &val) in expected_lut.iter().enumerate() {
        let decoded = decode_nvfp4_e2m1(nibble as u8);
        assert_eq!(decoded.to_bits(), val.to_bits(), "nibble {nibble}");
        if val != 0.0 {
            assert_eq!(encode_nvfp4_e2m1(val), nibble as u8);
        }
    }

    // Verify FP8 E4M3 exact round-trip for key scale values.
    for &s in &[0.25f32, 0.5, 1.0, 1.5, 2.0, 4.0, 16.0, 448.0] {
        let bits = encode_fp8_e4m3(s);
        let decoded = decode_fp8_e4m3(bits);
        assert!((decoded - s).abs() < 1e-6, "fp8 e4m3 roundtrip failed for {s}: got {decoded}");
    }

    // Test fused SwiGLU NVFP4 GEMV at real MoE expert dimensions: [512 x 2048].
    let rows = MOE_INTERMEDIATE_SIZE;
    let cols = HIDDEN_SIZE;
    assert_eq!(rows, 512);
    assert_eq!(cols, 2048);

    let x = deterministic_vec(cols, 53, 0.5);
    let gate_raw = deterministic_vec(rows * cols, 59, 1.2);
    let up_raw = deterministic_vec(rows * cols, 61, 1.2);

    let gate_q = Nvfp4Matrix::quantize(rows, cols, &gate_raw).unwrap();
    let up_q = Nvfp4Matrix::quantize(rows, cols, &up_raw).unwrap();

    // Naive unfused dequantize -> two GEMVs -> silu(gate) * up.
    let dequant_row = |mat: &Nvfp4Matrix, r: usize| -> Vec<f32> {
        let mut row = vec![0.0f32; mat.cols];
        let groups = mat.cols / NVFP4_GROUP_SIZE;
        let packed_row = &mat.packed_weights[r * (mat.cols / 2)..(r + 1) * (mat.cols / 2)];
        let scale_row = &mat.block_scales[r * groups..(r + 1) * groups];
        for (g, &scale_bits) in scale_row.iter().enumerate() {
            let block_scale = decode_fp8_e4m3(scale_bits) * mat.tensor_scale;
            for j in 0..NVFP4_GROUP_SIZE {
                let c = g * NVFP4_GROUP_SIZE + j;
                let byte = packed_row[c / 2];
                let nibble = if c.is_multiple_of(2) {
                    byte & 0x0F
                } else {
                    (byte >> 4) & 0x0F
                };
                row[c] = decode_nvfp4_e2m1(nibble) * block_scale;
            }
        }
        row
    };

    let mut expected = vec![0.0f32; rows];
    for (r, exp_slot) in expected.iter_mut().enumerate() {
        let gw = dequant_row(&gate_q, r);
        let uw = dequant_row(&up_q, r);
        let g_dot: f32 = gw.iter().zip(x.iter()).map(|(&w, &xv)| w * xv).sum();
        let u_dot: f32 = uw.iter().zip(x.iter()).map(|(&w, &xv)| w * xv).sum();
        let silu = g_dot / (1.0 + (-g_dot).exp());
        *exp_slot = silu * u_dot;
    }

    let mut actual = vec![0.0f32; rows];
    fused_swiglu_nvfp4_gemv(&x, &gate_q.as_view(), &up_q.as_view(), &mut actual).unwrap();
    assert_allclose(&actual, &expected, 1e-4, 1e-4, "fused_swiglu_nvfp4_gemv");
}

#[test]
fn tdd_fused_linear_attn_8_token_matches_8_sequential_1_token_steps() {
    // Use real 128x128 head state (32 KiB/head in BF16), 2 k-heads -> 4 v-heads for fast exact test.
    let num_tokens = 8usize;
    let num_k_heads = 2usize;
    let num_v_heads = 4usize;
    let key_dim = LINEAR_KEY_HEAD_DIM;
    let val_dim = LINEAR_VALUE_HEAD_DIM;
    assert_eq!(key_dim, 128);
    assert_eq!(val_dim, 128);

    let params_8 = LinearAttnParams {
        num_tokens,
        num_k_heads,
        num_v_heads,
        key_dim,
        val_dim,
        scale: 1.0 / (key_dim as f32).sqrt(),
    };
    assert_eq!(params_8.bf16_state_bytes_per_head(), 32 * 1024);

    let q = deterministic_vec(num_tokens * num_k_heads * key_dim, 71, 0.25);
    let k = deterministic_vec(num_tokens * num_k_heads * key_dim, 73, 0.25);
    let v = deterministic_vec(num_tokens * num_v_heads * val_dim, 79, 0.5);
    // Decay alpha in (0.7, 0.99), beta in (0.1, 0.9).
    let decay: Vec<f32> = deterministic_vec(num_tokens * num_v_heads, 83, 0.14)
        .into_iter()
        .map(|x| 0.85 + x)
        .collect();
    let beta: Vec<f32> = deterministic_vec(num_tokens * num_v_heads, 89, 0.35)
        .into_iter()
        .map(|x| 0.5 + x)
        .collect();
    let initial_state = deterministic_vec(num_v_heads * key_dim * val_dim, 97, 0.2);

    // 1) Run 8 sequential 1-token steps.
    let mut seq_state = initial_state.clone();
    let mut seq_out = vec![0.0f32; num_tokens * num_v_heads * val_dim];
    let params_1 = LinearAttnParams {
        num_tokens: 1,
        ..params_8
    };
    for t in 0..num_tokens {
        let mut step_io = LinearAttnIo {
            q: &q[t * num_k_heads * key_dim..(t + 1) * num_k_heads * key_dim],
            k: &k[t * num_k_heads * key_dim..(t + 1) * num_k_heads * key_dim],
            v: &v[t * num_v_heads * val_dim..(t + 1) * num_v_heads * val_dim],
            decay: &decay[t * num_v_heads..(t + 1) * num_v_heads],
            beta: &beta[t * num_v_heads..(t + 1) * num_v_heads],
            state: &mut seq_state,
            out: &mut seq_out[t * num_v_heads * val_dim..(t + 1) * num_v_heads * val_dim],
        };
        fused_linear_attn_step(&params_1, &mut step_io).unwrap();
    }

    // 2) Run fused 8-token DFlash2 verify pass in one state-resident call.
    let mut fused_state = initial_state.clone();
    let mut fused_out = vec![0.0f32; num_tokens * num_v_heads * val_dim];
    let mut fused_io = LinearAttnIo {
        q: &q,
        k: &k,
        v: &v,
        decay: &decay,
        beta: &beta,
        state: &mut fused_state,
        out: &mut fused_out,
    };
    fused_linear_attn_step(&params_8, &mut fused_io).unwrap();

    assert_allclose(&fused_out, &seq_out, 1e-6, 1e-6, "linear_attn_8tok_out");
    assert_allclose(&fused_state, &seq_state, 1e-6, 1e-6, "linear_attn_8tok_state");

    // 3) Verify BF16 persistent state pass (32 KiB/head) stays within BF16 tolerance.
    let mut state_bf16: Vec<bf16> = initial_state.iter().map(|&x| bf16::from_f32(x)).collect();
    let mut bf16_out = vec![0.0f32; num_tokens * num_v_heads * val_dim];
    let mut bf16_io = LinearAttnBf16Io {
        q: &q,
        k: &k,
        v: &v,
        decay: &decay,
        beta: &beta,
        state_bf16: &mut state_bf16,
        out: &mut bf16_out,
    };
    fused_linear_attn_step_bf16_state(&params_8, &mut bf16_io).unwrap();
    assert_allclose(&bf16_out, &seq_out, 2e-2, 2e-2, "linear_attn_bf16_state_out");
}

#[test]
fn tdd_qsa_sparse_attention_selects_top_2048_and_matches_unfused_softmax() {
    // Sequence longer than INDEXER_BUDGET (2048): 2,600 tokens = 650 micro-blocks > 512 budget blocks.
    let seq_len = 2600usize;
    let params = QsaSparseAttnParams::qwen4(seq_len);
    assert_eq!(params.indexer_budget, INDEXER_BUDGET);
    assert_eq!(params.indexer_budget, 2048);
    assert_eq!(params.indexer_compress_ratio, INDEXER_COMPRESS_RATIO);
    assert_eq!(params.indexer_n_heads, INDEXER_N_HEADS);
    assert_eq!(params.indexer_head_dim, INDEXER_HEAD_DIM);
    assert_eq!(params.page_size, DEFAULT_PAGE_SIZE);

    let num_blocks = seq_len.div_ceil(INDEXER_COMPRESS_RATIO);
    assert_eq!(num_blocks, 650);

    let num_logical_pages = seq_len.div_ceil(DEFAULT_PAGE_SIZE);
    let num_phys_pages = num_logical_pages + 4;
    // Reverse + permute page table to ensure paged lookup actually uses page_table indirection.
    let page_table: Vec<usize> = (0..num_logical_pages)
        .map(|p| num_phys_pages - 1 - p)
        .collect();

    let q = deterministic_vec(NUM_ATTENTION_HEADS * FULL_HEAD_DIM, 101, 0.5);
    let indexer_q = deterministic_vec(INDEXER_N_HEADS * INDEXER_HEAD_DIM, 103, 0.6);
    let indexer_weights = vec![0.4f32, 0.3, 0.2, 0.1];

    let raw_idx_k = deterministic_vec(num_blocks * INDEXER_HEAD_DIM, 107, 1.0);
    let indexer_k_fp8: Vec<u8> = raw_idx_k.iter().map(|&v| encode_fp8_e4m3(v)).collect();
    let indexer_k_scales = vec![1.0f32; num_blocks];

    let cache_elems = num_phys_pages * DEFAULT_PAGE_SIZE * NUM_KV_HEADS * FULL_HEAD_DIM;
    let k_cache: Vec<bf16> = deterministic_vec(cache_elems, 109, 0.6)
        .into_iter()
        .map(bf16::from_f32)
        .collect();
    let v_cache: Vec<bf16> = deterministic_vec(cache_elems, 113, 0.6)
        .into_iter()
        .map(bf16::from_f32)
        .collect();

    // Naive unfused indexer scoring and top-k selection.
    let mut block_scores: Vec<(usize, f32)> = (0..num_blocks)
        .map(|b| {
            let mut score = 0.0f32;
            for h in 0..INDEXER_N_HEADS {
                let mut dot = 0.0f32;
                for d in 0..INDEXER_HEAD_DIM {
                    let qv = indexer_q[h * INDEXER_HEAD_DIM + d];
                    let kv = decode_fp8_e4m3(indexer_k_fp8[b * INDEXER_HEAD_DIM + d])
                        * indexer_k_scales[b];
                    dot += qv * kv;
                }
                score += indexer_weights[h] * dot.max(0.0);
            }
            (b, score)
        })
        .collect();
    block_scores.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let budget_blocks = INDEXER_BUDGET.div_ceil(INDEXER_COMPRESS_RATIO);
    let mut expected_blocks: Vec<usize> = block_scores
        .iter()
        .take(budget_blocks)
        .map(|&(b, _)| b)
        .collect();
    expected_blocks.sort_unstable();

    let actual_blocks = qsa_select_top_k_blocks(
        &params,
        &indexer_q,
        &indexer_weights,
        &indexer_k_fp8,
        &indexer_k_scales,
    )
    .unwrap();
    assert_eq!(actual_blocks, expected_blocks);

    let mut expected_tokens = Vec::with_capacity(INDEXER_BUDGET);
    for &b in &expected_blocks {
        let start = b * INDEXER_COMPRESS_RATIO;
        let end = (start + INDEXER_COMPRESS_RATIO).min(seq_len);
        for pos in start..end {
            if expected_tokens.len() < INDEXER_BUDGET {
                expected_tokens.push(pos);
            }
        }
    }
    assert_eq!(expected_tokens.len(), INDEXER_BUDGET);

    // Naive unfused full softmax over the selected BF16 KV tokens.
    let gqa_group = NUM_ATTENTION_HEADS / NUM_KV_HEADS;
    let mut expected_out = vec![0.0f32; NUM_ATTENTION_HEADS * FULL_HEAD_DIM];
    for qh in 0..NUM_ATTENTION_HEADS {
        let kvh = qh / gqa_group;
        let q_head = &q[qh * FULL_HEAD_DIM..(qh + 1) * FULL_HEAD_DIM];
        let mut logits = Vec::with_capacity(expected_tokens.len());
        let mut max_logit = f32::NEG_INFINITY;
        for &pos in &expected_tokens {
            let phys_page = page_table[pos / DEFAULT_PAGE_SIZE];
            let slot = phys_page * DEFAULT_PAGE_SIZE + (pos % DEFAULT_PAGE_SIZE);
            let k_base = (slot * NUM_KV_HEADS + kvh) * FULL_HEAD_DIM;
            let mut dot = 0.0f32;
            for d in 0..FULL_HEAD_DIM {
                dot += q_head[d] * k_cache[k_base + d].to_f32();
            }
            let s = dot * params.scale;
            if s > max_logit {
                max_logit = s;
            }
            logits.push(s);
        }
        let exps: Vec<f32> = logits.iter().map(|&s| (s - max_logit).exp()).collect();
        let sum_exp: f32 = exps.iter().sum();
        for (&pos, &p) in expected_tokens.iter().zip(exps.iter()) {
            let w = p / sum_exp;
            let phys_page = page_table[pos / DEFAULT_PAGE_SIZE];
            let slot = phys_page * DEFAULT_PAGE_SIZE + (pos % DEFAULT_PAGE_SIZE);
            let v_base = (slot * NUM_KV_HEADS + kvh) * FULL_HEAD_DIM;
            for d in 0..FULL_HEAD_DIM {
                expected_out[qh * FULL_HEAD_DIM + d] += w * v_cache[v_base + d].to_f32();
            }
        }
    }

    let mut actual_out = vec![0.0f32; NUM_ATTENTION_HEADS * FULL_HEAD_DIM];
    let mut io = QsaSparseAttnIo {
        q: &q,
        indexer_q: &indexer_q,
        indexer_weights: &indexer_weights,
        indexer_k_fp8: &indexer_k_fp8,
        indexer_k_scales: &indexer_k_scales,
        k_cache: &k_cache,
        v_cache: &v_cache,
        page_table: &page_table,
        out: &mut actual_out,
    };
    let selected_tokens = qsa_sparse_attention(&params, &mut io).unwrap();
    assert_eq!(selected_tokens, expected_tokens);
    assert_allclose(&actual_out, &expected_out, 1e-4, 1e-4, "qsa_sparse_attention");
}

#[test]
fn tdd_ptx_kernels_target_sm121_h2048_and_swizzle_is_bijection() {
    let specs = all_kernel_specs();
    assert_eq!(specs.len(), 6);
    for spec in specs {
        assert_eq!(spec.target_arch, "sm_121");
        assert_eq!(spec.hidden_size, 2048);
        assert!(
            spec.shared_mem_bytes <= GB10_SHARED_MEM_PER_SM_BYTES,
            "{} exceeds GB10 100 KiB SMEM limit: {}",
            spec.entry_name,
            spec.shared_mem_bytes
        );
        assert!(
            spec.ptx_source.contains(".target sm_121"),
            "{} missing .target sm_121",
            spec.entry_name
        );
        assert!(
            spec.ptx_source.contains(&format!(".visible .entry {}", spec.entry_name)),
            "{} missing entry point",
            spec.entry_name
        );
        assert!(
            !spec.ptx_source.contains("2560"),
            "{} must not hardcode SGLang's 2560 hidden size",
            spec.entry_name
        );
    }

    // Verify swizzle_cta_id is a bijection across divisible and non-divisible grids.
    let cases = [
        (1u32, 1u32, 1u32),
        (4, 6, 2),
        (7, 5, 3),
        (16, 12, 8),
        (25, 19, 6),
        (48, 8, 8),
    ];
    for (grid_m, grid_n, group_m) in cases {
        let total = grid_m * grid_n;
        let mut seen = HashSet::with_capacity(total as usize);
        for cta_id in 0..total {
            let (pm, pn) = swizzle_cta_id(cta_id, grid_m, grid_n, group_m);
            assert!(pm < grid_m, "pid_m out of bounds for ({grid_m},{grid_n},{group_m})");
            assert!(pn < grid_n, "pid_n out of bounds for ({grid_m},{grid_n},{group_m})");
            assert!(
                seen.insert((pm, pn)),
                "duplicate ({pm},{pn}) for cta_id={cta_id} in ({grid_m},{grid_n},{group_m})"
            );
            let inv = unswizzle_cta_id(pm, pn, grid_m, grid_n, group_m);
            assert_eq!(inv, cta_id, "inverse swizzle mismatch");
        }
        assert_eq!(seen.len(), total as usize);
        let rec = recommended_swizzle_group_m(grid_m, grid_n);
        assert!(rec >= 1 && rec <= grid_m);
    }
}

#[test]
fn tdd_gb10_l2_persistence_window_clamping_and_evict_first_policy() {
    assert_eq!(clamp_l2_window_bytes(0), 0);
    assert_eq!(clamp_l2_window_bytes(8 * 1024 * 1024), 8 * 1024 * 1024);
    assert_eq!(
        clamp_l2_window_bytes(GB10_MAX_PERSISTING_L2_BYTES),
        18 * 1024 * 1024
    );
    assert_eq!(
        clamp_l2_window_bytes(64 * 1024 * 1024),
        GB10_MAX_PERSISTING_L2_BYTES
    );

    let win = L2PersistenceWindow::for_gb10(0x7000_0000, 32 * 1024 * 1024, 1.5);
    assert_eq!(win.base_ptr, 0x7000_0000);
    assert_eq!(win.num_bytes, GB10_MAX_PERSISTING_L2_BYTES);
    assert_eq!(win.hit_ratio, 1.0);
    assert_eq!(win.hit_prop, L2CachePolicy::Persisting);
    assert_eq!(win.miss_prop, L2CachePolicy::Normal);

    let win_neg = L2PersistenceWindow::for_gb10(0x1000, 4096, -0.5);
    assert_eq!(win_neg.num_bytes, 4096);
    assert_eq!(win_neg.hit_ratio, 0.0);

    let backend = CpuBackend;
    assert_eq!(backend.name(), "cpu-reference");
    assert!(!backend.is_cuda());
    let applied = backend
        .configure_l2_persistence(L2PersistenceWindow {
            base_ptr: 0xDEAD_BEEF,
            num_bytes: 24 * 1024 * 1024,
            hit_ratio: 1.0,
            hit_prop: L2CachePolicy::Persisting,
            miss_prop: L2CachePolicy::Normal,
        })
        .unwrap();
    assert_eq!(applied.num_bytes, GB10_MAX_PERSISTING_L2_BYTES);
    let props = backend.device_properties();
    assert_eq!(props.sm_major, 12);
    assert_eq!(props.sm_minor, 1);
    assert_eq!(props.max_persisting_l2_bytes, GB10_MAX_PERSISTING_L2_BYTES);
}

#[test]
fn tdd_shape_and_bounds_validation_returns_typed_errors() {
    let params = RmsNormHcMixParams::qwen4(1);
    let mut out = vec![0.0f32; HIDDEN_SIZE];
    let err = fused_rmsnorm_hc_mix(&params, &[0.0; 10], &[0.0; 4], &[1.0; HIDDEN_SIZE], &mut out)
        .unwrap_err();
    assert!(matches!(
        err,
        qwen4_kernels::KernelError::ShapeMismatch {
            name: "streams",
            ..
        }
    ));

    let rope_params = PartialRopeKvParams::qwen4(1);
    let mut q = vec![0.0f32; NUM_ATTENTION_HEADS * FULL_HEAD_DIM];
    let mut k = vec![0.0f32; NUM_KV_HEADS * FULL_HEAD_DIM];
    let v = vec![0.0f32; NUM_KV_HEADS * FULL_HEAD_DIM];
    let mut k_cache = vec![bf16::ZERO; 2 * NUM_KV_HEADS * FULL_HEAD_DIM];
    let mut v_cache = vec![bf16::ZERO; 2 * NUM_KV_HEADS * FULL_HEAD_DIM];
    let mut io = PartialRopeKvIo {
        q: &mut q,
        k: &mut k,
        v: &v,
        positions: &[0],
        slot_mapping: &[99],
        k_cache: &mut k_cache,
        v_cache: &mut v_cache,
    };
    let err = fused_partial_rope_kv_scatter(&rope_params, &mut io).unwrap_err();
    assert!(matches!(
        err,
        qwen4_kernels::KernelError::OutOfBounds {
            name: "slot_mapping",
            ..
        }
    ));
}

#[cfg(feature = "cuda")]
#[test]
fn tdd_cuda_backend_reports_unavailable_cleanly_without_driver() {
    // On hosts without libcuda.so (such as local macOS), CudaBackend::new must fail gracefully
    // with CudaUnavailable rather than failing to link or panicking.
    let res = qwen4_kernels::CudaBackend::new(0);
    if let Err(err) = res {
        assert!(
            matches!(err, qwen4_kernels::KernelError::CudaUnavailable(_)),
            "unexpected CUDA init error: {err:?}"
        );
    }
}

#[test]
fn tdd_pdl_ptx_emission_inserts_wait_before_launch_dependents_and_ret() {
    for spec in all_kernel_specs() {
        // Base PTX constants must stay completely untouched.
        assert!(
            !spec.ptx_source.contains("griddepcontrol"),
            "base PTX constant for {} must remain clean",
            spec.entry_name
        );

        let full = spec.with_pdl(PdlConfig::full_overlap());
        assert!(full.contains(".target sm_121"));
        assert!(full.contains("griddepcontrol.wait;"));
        assert!(full.contains("griddepcontrol.launch_dependents;"));

        let wait_pos = full
            .find("griddepcontrol.wait;")
            .expect("missing griddepcontrol.wait");
        let last_param_pos = full
            .rfind("ld.param.")
            .expect("kernel should have ld.param preamble");
        assert!(
            wait_pos > last_param_pos,
            "{}: griddepcontrol.wait must come after ld.param preamble",
            spec.entry_name
        );
        if let Some(first_global_load) = full.find("ld.global.") {
            assert!(
                wait_pos < first_global_load,
                "{}: griddepcontrol.wait must precede global memory reads",
                spec.entry_name
            );
        }

        // Every `ret;` exit must be preceded by `griddepcontrol.launch_dependents;`,
        // and `wait` must precede the first `launch_dependents`.
        let first_launch_pos = full
            .find("griddepcontrol.launch_dependents;")
            .expect("missing griddepcontrol.launch_dependents");
        assert!(
            wait_pos < first_launch_pos,
            "{}: wait must precede launch_dependents",
            spec.entry_name
        );
        let ret_count = full.matches("\n    ret;").count();
        let launch_count = full.matches("griddepcontrol.launch_dependents;").count();
        assert!(ret_count >= 1);
        assert_eq!(
            launch_count, ret_count,
            "{}: every ret; exit must signal launch_dependents",
            spec.entry_name
        );

        // Producer-only mode emits only launch_dependents (no wait).
        let prod = pdl_enabled_ptx(spec.ptx_source, PdlConfig::producer_only());
        assert!(!prod.contains("griddepcontrol.wait;"));
        assert!(prod.contains("griddepcontrol.launch_dependents;"));

        // Consumer-only mode emits only wait (no launch_dependents).
        let cons = pdl_enabled_ptx(spec.ptx_source, PdlConfig::consumer_only());
        assert!(cons.contains("griddepcontrol.wait;"));
        assert!(!cons.contains("griddepcontrol.launch_dependents;"));
    }
}

#[test]
fn tdd_pdl_disabled_leaves_base_ptx_identical_and_clean() {
    for spec in all_kernel_specs() {
        let disabled = pdl_enabled_ptx(spec.ptx_source, PdlConfig::disabled());
        assert_eq!(disabled, spec.ptx_source);
        assert!(!disabled.contains("griddepcontrol"));

        // Enabled=true with both flags false also leaves PTX untouched.
        let noop = pdl_enabled_ptx(
            spec.ptx_source,
            PdlConfig {
                enabled: true,
                wait_on_primary: false,
                launch_dependents: false,
            },
        );
        assert_eq!(noop, spec.ptx_source);
    }
}

#[test]
fn tdd_pdl_launch_attrs_and_cuda_attribute_id() {
    // CUDA 12/13 Driver API cuda.h: CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION = 6
    // (0x08 is CU_LAUNCH_ATTRIBUTE_PRIORITY).
    assert_eq!(
        CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION,
        0x0000_0006
    );

    let enabled = PdlLaunchAttrs::enabled();
    assert_eq!(enabled.attribute_id, 0x0000_0006);
    assert!(enabled.is_enabled());
    assert_eq!(enabled.raw_value(), 1);

    let disabled = PdlLaunchAttrs::disabled();
    assert_eq!(disabled.attribute_id, 0x0000_0006);
    assert!(!disabled.is_enabled());
    assert_eq!(disabled.raw_value(), 0);

    assert_eq!(
        PdlLaunchAttrs::from_config(PdlConfig::full_overlap()),
        enabled
    );
    assert_eq!(PdlLaunchAttrs::from_config(PdlConfig::disabled()), disabled);
}

#[test]
fn tdd_partial_rope_ptx_synchronizes_cta_between_partner_load_and_inplace_store() {
    let ptx = qwen4_kernels::PTX_FUSED_PARTIAL_ROPE_KV_SCATTER;
    let partner_load = ptx
        .find("partner k[d ^ 32]")
        .expect("missing partner k load in partial RoPE PTX");
    let bar_sync = ptx
        .find("bar.sync 0;")
        .expect("missing bar.sync 0 between partner load and in-place global K store");
    let inplace_store = ptx
        .find("st.global.f32")
        .expect("missing in-place st.global.f32 in partial RoPE PTX");
    assert!(
        partner_load < bar_sync && bar_sync < inplace_store,
        "bar.sync 0 must sit strictly between partner load and in-place K write to prevent warp 0/1 data race"
    );
    // Ensure threads >= 64 do not branch past bar.sync 0 (which would deadlock the CTA).
    assert!(
        !ptx[..bar_sync].contains("bra L_SCATTER_BF16"),
        "threads >= 64 must not branch past bar.sync 0 before reaching the CTA barrier"
    );
}

#[cfg(feature = "cuda")]
#[test]
fn tdd_cuda_pdl_launch_attribute_abi_layout() {
    use std::mem::size_of;

    assert_eq!(size_of::<qwen4_kernels::CudaLaunchAttribute>(), 72);

    let attr_on = PdlLaunchAttrs::enabled().to_cuda_launch_attribute();
    assert_eq!(attr_on.id(), 0x0000_0006);
    assert_eq!(attr_on.programmatic_stream_serialization_allowed(), 1);

    let attr_off = PdlLaunchAttrs::disabled().to_cuda_launch_attribute();
    assert_eq!(attr_off.id(), 0x0000_0006);
    assert_eq!(attr_off.programmatic_stream_serialization_allowed(), 0);
}
