use super::*;

fn small_engine() -> InklingGpuEngine {
    let cfg = EngineConfig::new(Inkling2Config::inkling2_mini());
    let weights = CpuWeights::synthetic(CpuRefConfig::small(), 99);
    InklingGpuEngine::new_cpu_fallback(cfg, weights).unwrap()
}

#[test]
fn tracker_requires_all_49_kernels() {
    assert_eq!(INKLING_KERNEL_NAMES.len(), 49);
    let mut t = KernelCoverageTracker::new();
    assert_eq!(t.missing().len(), 49);
    assert!(t.validate_strict().is_err());
    for name in INKLING_KERNEL_NAMES {
        t.mark_loaded(name);
    }
    assert!(t.validate_strict().is_ok());
    assert_eq!(t.coverage_ratio(), 1.0);
    t.record_launch("inkling_rmsnorm_bf16", 3);
    assert_eq!(t.launch_count("inkling_rmsnorm_bf16"), 3);
}

#[test]
fn green_ladder_splits_and_gate() {
    assert_eq!(GreenRuntime::new(Gb10GreenCtxLadder::FULL_GPU).sm_split(), (48, 0));
    assert_eq!(
        GreenRuntime::new(Gb10GreenCtxLadder::LIGHT_MIXED).sm_split(),
        (32, 16)
    );
    assert_eq!(
        GreenRuntime::new(Gb10GreenCtxLadder::HEAVY_MIXED).sm_split(),
        (40, 8)
    );
    assert_eq!(
        GreenRuntime::new(Gb10GreenCtxLadder::LONG_CTX_FALLBACK).sm_split(),
        (24, 24)
    );
    assert!(!GreenRuntime::new(Gb10GreenCtxLadder::FULL_GPU).gate_enabled());
    assert!(GreenRuntime::new(Gb10GreenCtxLadder::HEAVY_MIXED).gate_enabled());
    assert_eq!(
        GreenRuntime::new(Gb10GreenCtxLadder::HEAVY_MIXED).streaming_window_bytes(),
        16 * 1024 * 1024
    );
    let planned = GreenRuntime::plan(8192, 0, false, true);
    assert_eq!(planned.ladder, Gb10GreenCtxLadder::HEAVY_MIXED);
    let vision = GreenRuntime::plan(10, 0, true, true);
    assert_eq!(vision.ladder, Gb10GreenCtxLadder::HEAVY_MIXED);
}

#[test]
fn speculative_controller_adapts_and_shuts_off() {
    let mut c = SpeculativeController::new(Some(DrafterKind::DFlash2));
    assert!(c.is_active());
    assert_eq!(c.next_width(), 4);
    for _ in 0..40 {
        c.record(0, 4);
    }
    assert!(!c.is_active(), "low acceptance must shut off drafting");
    let mut off = SpeculativeController::new(None);
    assert_eq!(off.next_width(), 0);
    off.record(4, 4);
    assert_eq!(off.next_width(), 0);
    let mut good = SpeculativeController::new(Some(DrafterKind::DSpark));
    for _ in 0..5 {
        good.record(4, 4);
    }
    assert!(good.is_active());
    assert!(good.next_width() >= 4);
}

#[test]
fn cpu_fallback_prefill_decode_consistency() {
    let mut engine = small_engine();
    let pre = engine
        .prefill_chunk(PrefillRequest {
            slot: 0,
            tokens: vec![3, 7],
            image_features: Vec::new(),
        })
        .unwrap();
    assert_eq!(pre.len(), 1);
    let mut e2 = small_engine();
    let first = e2
        .prefill_chunk(PrefillRequest {
            slot: 0,
            tokens: vec![3],
            image_features: Vec::new(),
        })
        .unwrap();
    assert_eq!(first.len(), 1);
    let dec = e2
        .decode_step(DecodeRequest {
            slots: vec![0],
            tokens: vec![7],
        })
        .unwrap();
    for (a, b) in pre[0].iter().zip(&dec.logits[0]) {
        assert!((a - b).abs() < 1e-5);
    }
    assert_eq!(dec.next_tokens.len(), 1);
    let mut e3 = small_engine();
    let batched = e3
        .decode_step(DecodeRequest {
            slots: vec![0, 1],
            tokens: vec![1, 2],
        })
        .unwrap();
    assert_eq!(batched.next_tokens.len(), 2);
    assert_eq!(batched.logits.len(), 2);
    assert!(e3
        .decode_step(DecodeRequest {
            slots: vec![0; 65],
            tokens: vec![0; 65],
        })
        .is_err());
}

#[test]
fn vision_injection_changes_logits() {
    let mut plain = small_engine();
    let a = plain
        .prefill_chunk(PrefillRequest {
            slot: 0,
            tokens: vec![200_054],
            image_features: Vec::new(),
        })
        .unwrap();
    let mut injected = small_engine();
    let emb = vec![0.25f32; CpuRefConfig::small().hidden];
    let b = injected
        .prefill_chunk(PrefillRequest {
            slot: 0,
            tokens: vec![200_054],
            image_features: vec![(0, emb)],
        })
        .unwrap();
    let diff = a[0]
        .iter()
        .zip(&b[0])
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    assert!(diff > 1e-6, "image injection must change logits (diff {diff})");
}

#[test]
fn speculate_zero_weight_acceptance() {
    let cfg = EngineConfig::new(Inkling2Config::inkling2_mini());
    let weights = CpuWeights::zeros(CpuRefConfig::small());
    let mut engine = InklingGpuEngine::new_cpu_fallback(cfg, weights).unwrap();
    engine.set_drafter(Some(DrafterKind::DFlash2));
    let out = engine.speculate_and_verify(0, 5, &[0, 0, 0]).unwrap();
    assert_eq!(out.accepted, 3);
    assert_eq!(out.tokens.len(), 4);
    let out2 = engine.speculate_and_verify(0, 5, &[1, 0]).unwrap();
    assert_eq!(out2.accepted, 0);
    assert_eq!(out2.tokens, vec![0]);
}

#[test]
fn encode_vision_shape_and_ladder_errors() {
    let mut engine = small_engine();
    let patches = vec![0.5f32; 4 * 1024];
    let out = engine.encode_vision(&patches, 1024, 2, 2).unwrap();
    assert_eq!(out.len(), 4 * 2304);
    assert!(engine.encode_vision(&[1.0], 1024, 2, 2).is_err());
    let mut e2 = small_engine();
    e2.apply_green_ladder(Gb10GreenCtxLadder::HEAVY_MIXED).unwrap();
    assert_eq!(e2.green.sm_split(), (40, 8));
}

#[test]
fn bf16_twin_quantization_bounds() {
    let data: Vec<half::bf16> = (0..64).map(|i| half::bf16::from_f32(i as f32 * 0.01 - 0.3)).collect();
    let q = quantize_bf16_twin(&data, 4, 16).unwrap();
    let back = q.dequantize_f32();
    for (i, &orig) in data.iter().enumerate() {
        assert!((orig.to_f32() - back[i]).abs() < 0.35, "i={i}");
    }
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_kernel_names_match_cubin_entries() {
    fn assert_names(names: &[&str; 49]) {
        assert_eq!(names.len(), 49);
    }
    assert_names(&INKLING_KERNEL_NAMES);
}

fn det_fill(n: usize, seed: u32, scale: f32) -> Vec<f32> {
    let mut s = seed.max(1);
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((s >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0) * scale
        })
        .collect()
}

fn tiny_dflash2_draft() -> CpuDflash2Draft {
    let (h, inter, q_dim, kv_dim, rank, cand) = (16usize, 32usize, 16usize, 8usize, 8usize, 32usize);
    let layer = |seed: u32| crate::cpu_ref::Dflash2LayerWeights {
        input_norm: vec![1.0; h],
        post_norm: vec![1.0; h],
        attn_conv_base: det_fill(8, seed, 0.1),
        attn_conv_proj: det_fill(8 * h, seed ^ 1, 0.1),
        mlp_conv_base: det_fill(8, seed ^ 2, 0.1),
        mlp_conv_proj: det_fill(8 * h, seed ^ 3, 0.1),
        wq: det_fill(q_dim * h, seed ^ 4, 0.1),
        wk: det_fill(kv_dim * h, seed ^ 5, 0.1),
        wv: det_fill(kv_dim * h, seed ^ 6, 0.1),
        wo: det_fill(h * q_dim, seed ^ 7, 0.1),
        q_norm: vec![1.0; 4],
        k_norm: vec![1.0; 4],
        gate: det_fill(inter * h, seed ^ 8, 0.1),
        up: det_fill(inter * h, seed ^ 9, 0.1),
        down: det_fill(h * inter, seed ^ 10, 0.1),
    };
    CpuDflash2Draft {
        weights: crate::cpu_ref::Dflash2Weights {
            fc: det_fill(h * 4 * h, 42, 0.1),
            hidden_norm: vec![1.0; h],
            norm: vec![1.0; h],
            layers: vec![layer(100), layer(200)],
        },
        dims: crate::cpu_ref::Dflash2Dims {
            hidden: h,
            nq: 4,
            nkv: 2,
            head_dim: 4,
            intermediate: inter,
            group_size: 4,
        },
        selector_hidden: det_fill(rank * h, 300, 0.1),
        pred: det_fill(cand * rank, 400, 0.3),
        succ: det_fill(cand * rank, 500, 0.3),
    }
}

fn tiny_dspark() -> (crate::cpu_ref::DsparkWeights, crate::cpu_ref::DsparkDims) {
    let (h, inter, q_dim, kv_dim) = (16usize, 32usize, 16usize, 8usize);
    let layer = |seed: u32| crate::cpu_ref::DsparkLayerWeights {
        dflare_norm: vec![1.0; h],
        input_norm: vec![1.0; h],
        post_norm: vec![1.0; h],
        wq: det_fill(q_dim * h, seed, 0.1),
        wk: det_fill(kv_dim * h, seed ^ 1, 0.1),
        wv: det_fill(kv_dim * h, seed ^ 2, 0.1),
        wo: det_fill(h * q_dim, seed ^ 3, 0.1),
        q_norm: vec![1.0; 4],
        k_norm: vec![1.0; 4],
        gate: det_fill(inter * h, seed ^ 4, 0.1),
        up: det_fill(inter * h, seed ^ 5, 0.1),
        down: det_fill(h * inter, seed ^ 6, 0.1),
    };
    (
        crate::cpu_ref::DsparkWeights {
            norm: vec![1.0; h],
            layers: vec![layer(11), layer(22), layer(33)],
        },
        crate::cpu_ref::DsparkDims {
            hidden: h,
            nq: 4,
            nkv: 2,
            head_dim: 4,
            intermediate: inter,
            sliding_window: 8,
            local_layers: vec![0, 2],
        },
    )
}

#[test]
fn reset_slot_restores_fresh_engine_logits() {
    let mut engine = small_engine();
    engine
        .prefill_chunk(PrefillRequest {
            slot: 0,
            tokens: vec![3, 7],
            image_features: Vec::new(),
        })
        .unwrap();
    engine
        .decode_step(DecodeRequest {
            slots: vec![0],
            tokens: vec![9],
        })
        .unwrap();
    assert_eq!(engine.seq_len(0), 3);
    engine.reset_slot(0);
    assert_eq!(engine.seq_len(0), 0);
    let after = engine
        .prefill_chunk(PrefillRequest {
            slot: 0,
            tokens: vec![3],
            image_features: Vec::new(),
        })
        .unwrap();
    let mut fresh = small_engine();
    let want = fresh
        .prefill_chunk(PrefillRequest {
            slot: 0,
            tokens: vec![3],
            image_features: Vec::new(),
        })
        .unwrap();
    for (a, b) in after[0].iter().zip(&want[0]) {
        assert!((a - b).abs() < 1e-6, "reset slot must match fresh engine");
    }
    engine.reset_slot(63);
    assert_eq!(engine.seq_len(63), 0);
}

#[test]
fn propose_dflash2_cpu_path_and_twin_bytes() {
    let mut engine = small_engine();
    engine.set_drafter(Some(DrafterKind::DFlash2));
    assert!(engine.propose_draft_tokens(0, 7, 4).unwrap().is_empty());
    let draft = tiny_dflash2_draft();
    let elems: usize = draft.weights.fc.len()
        + draft
            .weights
            .layers
            .iter()
            .map(|l| l.wq.len() + l.wk.len() + l.wv.len() + l.wo.len() + l.gate.len() + l.up.len() + l.down.len())
            .sum::<usize>()
        + draft.selector_hidden.len();
    engine.set_cpu_dflash2(draft).unwrap();
    let twin_bytes = engine.drafter_twin_storage_bytes();
    assert_eq!(twin_bytes * 16, elems * 9, "twin storage ratio {twin_bytes}/{elems}");
    assert!(twin_bytes * 2 < elems * 2, "twins must be smaller than BF16");
    engine
        .prefill_chunk(PrefillRequest {
            slot: 0,
            tokens: vec![3, 7],
            image_features: Vec::new(),
        })
        .unwrap();
    let full = engine.propose_draft_tokens(0, 7, 4).unwrap();
    assert_eq!(full.len(), 4);
    assert!(full.iter().all(|&t| t < 32), "selector ids are codebook rows: {full:?}");
    assert_eq!(engine.propose_draft_tokens(0, 7, 4).unwrap(), full);
    assert_eq!(engine.propose_draft_tokens(0, 7, 2).unwrap(), full[..2]);
    assert!(engine.propose_draft_tokens(0, 7, 0).unwrap().is_empty());
    for _ in 0..40 {
        engine.speculative.record(0, 4);
    }
    assert!(!engine.speculative.is_active());
    assert!(engine.propose_draft_tokens(0, 7, 4).unwrap().is_empty());
}

#[test]
fn propose_dspark_cpu_path_and_reset_clears_taps() {
    let mut engine = small_engine();
    engine.set_drafter(Some(DrafterKind::DSpark));
    let (weights, dims) = tiny_dspark();
    engine.set_cpu_dspark(weights, dims);
    engine
        .prefill_chunk(PrefillRequest {
            slot: 0,
            tokens: vec![3, 7],
            image_features: Vec::new(),
        })
        .unwrap();
    let out = engine.propose_draft_tokens(0, 7, 4).unwrap();
    assert_eq!(out.len(), 1, "CPU DSpark drafts one LM-head token");
    assert!(out[0] < CpuRefConfig::small().vocab_unpadded as u32);
    engine.reset_slot(0);
    assert!(engine.propose_draft_tokens(0, 7, 4).unwrap().is_empty());
}

#[test]
fn propose_without_drafter_is_empty() {
    let mut engine = small_engine();
    engine
        .prefill_chunk(PrefillRequest {
            slot: 0,
            tokens: vec![3],
            image_features: Vec::new(),
        })
        .unwrap();
    assert!(engine.propose_draft_tokens(0, 3, 4).unwrap().is_empty());
}

#[test]
fn every_kernel_has_a_launch_site() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut blob = String::new();
    for rel in [
        "src/gpu_engine.rs",
        "src/gpu_engine/cuda.rs",
        "src/gpu_engine/cublaslt.rs",
        "src/gpu_engine/forward.rs",
        "src/gpu_engine/vision.rs",
        "src/gpu_engine/drafter.rs",
    ] {
        let text = std::fs::read_to_string(root.join(rel))
            .unwrap_or_else(|e| panic!("read {rel}: {e}"));
        blob.push_str(&text);
        blob.push('\n');
    }
    let start = blob
        .find("pub const INKLING_KERNEL_NAMES")
        .expect("name table present");
    let end = blob[start..]
        .find("];")
        .map(|i| start + i + 2)
        .expect("name table terminator");
    let rest = format!("{}{}", &blob[..start], &blob[end..]);
    for name in INKLING_KERNEL_NAMES {
        let quoted = format!("\"{name}\"");
        assert!(
            rest.contains(&quoted),
            "kernel {name} has no launch site outside the name table"
        );
    }
}
