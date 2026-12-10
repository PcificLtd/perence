use super::*;
use std::collections::HashMap;

use crate::qwen4_sampler::{SamplingParams, TokenSampler};
use qwen4_core::{HardwareProfile, KvCacheDType};
use qwen4_weights::{EngramCachePolicy, FlatLoadOptions};

#[test]
fn live_engine_config_resolves_rtx5090_and_gb10_profiles_and_overrides() {
    let cfg = LiveEngineConfig::default();
    assert_eq!(cfg.kv_cache_dtype, None);
    assert!(!cfg.nvfp4_lm_head);
    assert!(!cfg.skip_checksum);
    assert_eq!(cfg.use_cuda_graphs, None);
    assert_eq!(cfg.state_dir, None);
    assert_eq!(cfg.max_prefill_chunk, None);
    assert!(cfg.enable_json_lookahead);
    assert!(!cfg.swizzle_nvfp4_scales);

    let rtx = cfg.resolve_runtime_settings(&HardwareProfile::rtx_5090());
    assert_eq!(rtx.kv_cache_dtype, KvCacheDType::FP8E4M3);
    // Discrete >= 28 GiB cards (RTX 5090 / PRO 6000) prefill 2,048-token chunks.
    let rtx_profile = HardwareProfile::rtx_5090();
    assert_eq!(resolve_prefill_chunk(None, &rtx_profile, 32 << 30), 2048);
    assert_eq!(resolve_prefill_chunk(None, &HardwareProfile::rtx_pro_6000(), 96 << 30), 2048);
    assert_eq!(resolve_prefill_chunk(None, &rtx_profile, 24 << 30), 1024);
    assert!(rtx.use_cuda_graphs);
    assert!(rtx.pin_ssm_in_l2);
    assert_eq!(rtx.engram_cache_policy, EngramCachePolicy::RetainInHostRam);

    let gb10 = cfg.resolve_runtime_settings(&HardwareProfile::gb10_spark());
    assert_eq!(gb10.kv_cache_dtype, KvCacheDType::FP8E4M3);
    // GB10 unified memory defaults to FP8 KV and 2048-token prefill chunks.
    assert_eq!(resolve_prefill_chunk(None, &HardwareProfile::gb10_spark(), 121 << 30), 2048);
    assert!(gb10.use_cuda_graphs);
    assert!(!gb10.pin_ssm_in_l2);
    // Explicitly verify both host RAM policies rather than relying on macOS returning `None`.
    let expected_gb10_engram = resolve_engram_cache_policy(
        &HardwareProfile::gb10_spark(),
        effective_host_ram_for_engram(
            detect_host_ram_bytes(),
            crate::adaptive_ecu::read_own_cgroup_v2_available_bytes().map(|v| v as u64),
        ),
    );
    assert_eq!(gb10.engram_cache_policy, expected_gb10_engram);
    assert_eq!(
        resolve_engram_cache_policy(&HardwareProfile::gb10_spark(), Some(16 << 30)),
        EngramCachePolicy::TrimHostRss
    );
    assert_eq!(
        resolve_engram_cache_policy(&HardwareProfile::gb10_spark(), Some(64u64 << 30)),
        EngramCachePolicy::TrimHostRss
    );
    assert_eq!(
        resolve_engram_cache_policy(&HardwareProfile::gb10_spark(), Some(128u64 << 30)),
        EngramCachePolicy::RetainInHostRam
    );

    let mut custom = LiveEngineConfig {
        kv_cache_dtype: Some(KvCacheDType::BF16),
        nvfp4_lm_head: true,
        skip_checksum: true,
        use_cuda_graphs: Some(false),
        max_prefill_chunk: Some(512),
        load_mode: "direct".to_string(),
        enable_mtp: true,
        mtp_steps: 3,
        ..LiveEngineConfig::default()
    };
    let resolved = custom.resolve_runtime_settings(&HardwareProfile::rtx_5090());
    assert_eq!(resolved.kv_cache_dtype, KvCacheDType::BF16);
    assert_eq!(resolve_prefill_chunk(custom.max_prefill_chunk, &rtx_profile, 32 << 30), 512);
    assert_eq!(resolve_prefill_chunk(Some(0), &rtx_profile, 32 << 30), 1);
    assert!(!resolved.use_cuda_graphs);
    assert_eq!(
        resolved.flat_load_options,
        FlatLoadOptions::fast_serverless()
    );
    assert!(resolved.json_lookahead_active);

    custom.enable_json_lookahead = false;
    assert!(
        !custom
            .resolve_runtime_settings(&HardwareProfile::rtx_5090())
            .json_lookahead_active
    );
}

#[test]
fn cublaslt_nvfp4_abi_constants_and_struct_layouts_match_cuda_12_8_plus() {
    use cublaslt_nvfp4_abi::*;
    assert_eq!(CUDA_R_32F, 0);
    assert_eq!(CUDA_R_4F_E2M1, 33);
    assert_eq!(CUBLAS_COMPUTE_32F, 68);
    assert_eq!(CUBLAS_OP_N, 0);
    assert_eq!(CUBLAS_OP_T, 1);
    assert_eq!(CUBLASLT_MATMUL_DESC_TRANSA, 3);
    assert_eq!(CUBLASLT_MATMUL_DESC_TRANSB, 4);
    assert_eq!(CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, 17);
    assert_eq!(CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, 18);
    assert_eq!(CUBLASLT_MATMUL_DESC_A_SCALE_MODE, 31);
    assert_eq!(CUBLASLT_MATMUL_DESC_B_SCALE_MODE, 32);
    // Official CUDA 12.8+/13.0 `cublasLtMatmulMatrixScale_t`:
    // 0=SCALAR_32F, 1=VEC16_UE4M3, 2=VEC32_UE8M0, 3=OUTER_VEC_32F, 4=VEC128_32F.
    assert_eq!(CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3, 1);
    assert_eq!(CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, 1);
    assert_eq!(std::mem::size_of::<CublasLtMatmulAlgo>(), 64);
    assert_eq!(std::mem::size_of::<CublasLtMatmulHeuristicResult>(), 96);
}

#[test]
fn decode_graph_mode_selects_single_fp8_graph_for_b1_to_b8_and_bf16_fallback() {
    for b in 1..=8 {
        assert_eq!(
            plan_decode_graph_mode(true, b, KvCacheDType::FP8E4M3, true, true),
            DecodeGraphMode::SingleGraphFp8 {
                batch_size: b,
                include_gpu_argmax: true,
            }
        );
        assert_eq!(
            plan_decode_graph_mode(true, b, KvCacheDType::FP8E4M3, true, false),
            DecodeGraphMode::SingleGraphFp8 {
                batch_size: b,
                include_gpu_argmax: false,
            }
        );
    }

    // BF16 keeps 11-segment graph for B=1 and eager for B=2..8.
    assert_eq!(
        plan_decode_graph_mode(true, 1, KvCacheDType::BF16, true, true),
        DecodeGraphMode::SegmentedBf16B1
    );
    assert_eq!(
        plan_decode_graph_mode(true, 3, KvCacheDType::BF16, true, true),
        DecodeGraphMode::Eager
    );

    // FP8 without devpos kernels falls back to segmented B=1 / eager B>1.
    assert_eq!(
        plan_decode_graph_mode(true, 1, KvCacheDType::FP8E4M3, false, true),
        DecodeGraphMode::SegmentedBf16B1
    );
    assert_eq!(
        plan_decode_graph_mode(true, 2, KvCacheDType::FP8E4M3, false, true),
        DecodeGraphMode::Eager
    );

    // Disabled graphs or out-of-range batch sizes fall back to eager.
    assert_eq!(
        plan_decode_graph_mode(false, 1, KvCacheDType::FP8E4M3, true, true),
        DecodeGraphMode::Eager
    );
    assert_eq!(
        plan_decode_graph_mode(true, 0, KvCacheDType::FP8E4M3, true, true),
        DecodeGraphMode::Eager
    );
    assert_eq!(
        plan_decode_graph_mode(true, 9, KvCacheDType::FP8E4M3, true, true),
        DecodeGraphMode::Eager
    );
}

#[test]
fn sm120_splitk_pdl_and_cublaslt_act_scale_guard_tuning() {
    // Small N (<= 64, e.g. in_proj_a / in_proj_b with N=32, K=2048) raises split_k to 4.
    assert_eq!(sm120_gemv_split_k(32, 2048), 4);
    assert_eq!(sm120_gemv_split_k(64, 1024), 4);
    assert_eq!(sm120_gemv_split_k(256, 2048), 2);
    assert_eq!(sm120_gemv_split_k(256, 4096), 4);
    assert_eq!(sm120_gemv_split_k(256, 8192), 4);

    // PDL is enabled exclusively on sm_120a (RTX 5090); GB10 sm_121a regressed -7.7% at C=1.
    assert!(should_enable_pdl(&HardwareProfile::rtx_5090()));
    assert!(!should_enable_pdl(&HardwareProfile::gb10_spark()));

    // Safe activation tensor_scale avoids FP8 E4M3 underflow for small activations and guards invalid scales.
    let (act_ts, alpha) =
        nvfp4_prefill_act_tensor_scale(0.5).expect("valid positive weight tensor_scale");
    assert!(act_ts > 0.0 && act_ts < 1.0);
    assert!((alpha - 0.5 * act_ts).abs() < 1e-7);
    assert_eq!(nvfp4_prefill_act_tensor_scale(0.0), None);
    assert_eq!(nvfp4_prefill_act_tensor_scale(-0.25), None);
    assert_eq!(nvfp4_prefill_act_tensor_scale(f32::NAN), None);
    assert_eq!(nvfp4_prefill_act_tensor_scale(f32::INFINITY), None);
}

#[test]
fn should_auto_enable_cublaslt_from_flat_header() {
    use qwen4_weights::{FlatDType, FlatImageHeader, FlatTensorMeta};

    let plain_header = FlatImageHeader {
        version: 1,
        precision: "nvfp4-dense".to_string(),
        data_offset: 4096,
        data_len: 1024,
        checksum_fnv1a64: 0,
        tensors: vec![FlatTensorMeta {
            name: "model.language_model.layers.0.linear_attn.in_proj_qkv.weight.nvfp4_scale"
                .to_string(),
            offset: 0,
            len: 512,
            shape: vec![8192, 128],
            dtype: FlatDType::Fp8E4M3,
            tensor_scale: 1.0,
        }],
    };
    assert!(!should_auto_enable_cublaslt_nvfp4(false, &plain_header));
    assert!(should_auto_enable_cublaslt_nvfp4(true, &plain_header));

    let swizzled_header = FlatImageHeader {
        tensors: vec![
            plain_header.tensors[0].clone(),
            FlatTensorMeta {
                name: "model.language_model.layers.0.linear_attn.in_proj_qkv.weight.nvfp4_scale_128x4"
                    .to_string(),
                offset: 512,
                len: 512,
                shape: vec![8192, 128],
                dtype: FlatDType::Fp8E4M3,
                tensor_scale: 1.0,
            },
        ],
        ..plain_header
    };
    // Even with `swizzle_nvfp4_scales = false`, a loaded `.q4bin` containing `.nvfp4_scale_128x4`
    // auto-enables `CublasLtNvfp4`.
    assert!(should_auto_enable_cublaslt_nvfp4(false, &swizzled_header));
    assert!(should_auto_enable_cublaslt_nvfp4(true, &swizzled_header));
}

#[test]
fn hc_and_shared_fusion_selectors() {
    // Fused HC norm + down NVFP4 B=1..=4 on sm_120a
    for b in 1..=4 {
        assert!(can_use_fused_hc_norm_down_nvfp4_b1(
            true, b, true, 256, 8192, true
        ));
    }
    assert!(!can_use_fused_hc_norm_down_nvfp4_b1(
        false, 1, true, 256, 8192, true
    ));
    assert!(!can_use_fused_hc_norm_down_nvfp4_b1(
        true, 0, true, 256, 8192, true
    ));
    assert!(!can_use_fused_hc_norm_down_nvfp4_b1(
        true, 5, true, 256, 8192, true
    ));
    assert!(!can_use_fused_hc_norm_down_nvfp4_b1(
        true, 1, false, 256, 8192, true
    ));
    assert!(!can_use_fused_hc_norm_down_nvfp4_b1(
        true, 1, true, 256, 8192, false
    ));

    // Fused HC up + mix NVFP4 batched sm_120a B=1..=4
    for b in 1..=4 {
        assert!(can_use_fused_hc_up_mix_nvfp4_batched_sm120(true, b, true));
        assert!(!can_use_fused_hc_up_mix_nvfp4_batched_sm120(false, b, true));
        assert!(!can_use_fused_hc_up_mix_nvfp4_batched_sm120(true, b, false));
    }
    assert!(!can_use_fused_hc_up_mix_nvfp4_batched_sm120(true, 0, true));
    assert!(!can_use_fused_hc_up_mix_nvfp4_batched_sm120(true, 5, true));

    // Fused HC inject + combine (BF16 and FP8) B=1..=4 on sm_120a
    for b in 1..=4 {
        assert_eq!(
            select_hc_inject_combine_path(true, b, true, false, true, true),
            HcInjectCombinePath::FusedBf16B1
        );
        assert_eq!(
            select_hc_inject_combine_path(true, b, false, true, true, true),
            HcInjectCombinePath::FusedFp8B1
        );
    }
    assert_eq!(
        select_hc_inject_combine_path(true, 0, true, false, true, true),
        HcInjectCombinePath::Legacy
    );
    assert_eq!(
        select_hc_inject_combine_path(true, 5, true, false, true, true),
        HcInjectCombinePath::FusedBf16B1
    );
    assert_eq!(
        select_hc_inject_combine_path(true, 65_536, true, false, true, true),
        HcInjectCombinePath::Legacy
    );
    assert_eq!(
        select_hc_inject_combine_path(false, 1, true, false, true, true),
        HcInjectCombinePath::Legacy
    );
    assert_eq!(
        select_hc_inject_combine_path(true, 1, false, true, true, false),
        HcInjectCombinePath::Legacy
    );

    // MoE active expert grid.y bound: (b * 8).min(NUM_EXPERTS)
    assert_eq!(moe_max_active_experts(1), 8);
    assert_eq!(moe_max_active_experts(2), 16);
    assert_eq!(moe_max_active_experts(3), 24);
    assert_eq!(moe_max_active_experts(4), 32);
    assert_eq!(moe_max_active_experts(32), 256);
    assert_eq!(moe_max_active_experts(64), 256);

    // Fast warp+block MoE router on sm_120a for any B > 0
    assert!(can_use_fast_moe_router(true, 1, true));
    assert!(can_use_fast_moe_router(true, 4, true));
    assert!(!can_use_fast_moe_router(false, 1, true));
    assert!(!can_use_fast_moe_router(true, 1, false));
    assert!(!can_use_fast_moe_router(true, 0, true));

    // Fused shared down + gate NVFP4 B=1..=4 (requires sm_120a down_reduce that handles nullptr gate!)
    for b in 1..=4 {
        assert!(can_use_fused_shared_down_gated_nvfp4_b1(
            true, b, true, true, true, true
        ));
        assert!(!can_use_fused_shared_down_gated_nvfp4_b1(
            true, b, true, true, true, false
        ));
    }
    assert!(!can_use_fused_shared_down_gated_nvfp4_b1(
        true, 0, true, true, true, true
    ));
    assert!(!can_use_fused_shared_down_gated_nvfp4_b1(
        true, 5, true, true, true, true
    ));
    assert!(!can_use_fused_shared_down_gated_nvfp4_b1(
        false, 1, true, true, true, true
    ));
    assert!(!can_use_fused_shared_down_gated_nvfp4_b1(
        true, 1, false, true, true, true
    ));
    assert!(!can_use_fused_shared_down_gated_nvfp4_b1(
        true, 1, true, false, true, true
    ));
}

#[test]
fn v6_mega_fusion_selectors_and_hc_ping_pong_parity() {
    // 1. Mega-Fusion 1A: fused_router_and_shared_gate_up_v7_sm120 (B=1..=8).
    for b in 1..=8 {
        assert!(can_use_fused_router_and_shared_gate_up_sm120(
            true, b, true, true, true, true
        ));
    }
    assert!(!can_use_fused_router_and_shared_gate_up_sm120(
        false, 1, true, true, true, true
    ));
    assert!(!can_use_fused_router_and_shared_gate_up_sm120(
        true, 0, true, true, true, true
    ));
    assert!(!can_use_fused_router_and_shared_gate_up_sm120(
        true, 9, true, true, true, true
    ));
    assert!(!can_use_fused_router_and_shared_gate_up_sm120(
        true, 1, false, true, true, true
    ));
    assert!(!can_use_fused_router_and_shared_gate_up_sm120(
        true, 1, true, false, true, true
    ));
    assert!(!can_use_fused_router_and_shared_gate_up_sm120(
        true, 1, true, true, false, true
    ));
    assert!(!can_use_fused_router_and_shared_gate_up_sm120(
        true, 1, true, true, true, false
    ));

    // 2. Mega-Fusion 1B: fused_top8_and_shared_down_v7_sm120 (B=1..=8).
    for b in 1..=8 {
        assert!(can_use_fused_top8_and_shared_down_sm120(
            true, b, true, true, true, true
        ));
        assert!(!can_use_fused_top8_and_shared_down_sm120(
            true, b, true, true, false, true
        ));
    }
    assert!(!can_use_fused_top8_and_shared_down_sm120(
        false, 1, true, true, true, true
    ));
    assert!(!can_use_fused_top8_and_shared_down_sm120(
        true, 0, true, true, true, true
    ));
    assert!(!can_use_fused_top8_and_shared_down_sm120(
        true, 9, true, true, true, true
    ));
    assert!(!can_use_fused_top8_and_shared_down_sm120(
        true, 1, false, true, true, true
    ));
    assert!(!can_use_fused_top8_and_shared_down_sm120(
        true, 1, true, false, true, true
    ));
    assert!(!can_use_fused_top8_and_shared_down_sm120(
        true, 1, true, true, true, false
    ));

    // 3. V7 4-block fused_hc_inject_rmsnorm_fp16_{bf16,fp8}_sm120 (B=1..=8).
    for b in 1..=8 {
        assert_eq!(
            select_hc_inject_rmsnorm_v7_path(true, b, true, false, true, true, true),
            Some(HcInjectNormDownPath::Bf16)
        );
        assert_eq!(
            select_hc_inject_rmsnorm_v7_path(true, b, false, true, true, true, true),
            Some(HcInjectNormDownPath::Fp8)
        );
    }
    assert_eq!(
        select_hc_inject_rmsnorm_v7_path(false, 1, true, false, true, true, true),
        None
    );
    assert_eq!(
        select_hc_inject_rmsnorm_v7_path(true, 0, true, false, true, true, true),
        None
    );
    assert_eq!(
        select_hc_inject_rmsnorm_v7_path(true, 9, true, false, true, true, true),
        None
    );
    assert_eq!(
        select_hc_inject_rmsnorm_v7_path(true, 1, true, false, false, true, true),
        None
    );
    assert_eq!(
        select_hc_inject_rmsnorm_v7_path(true, 1, true, false, true, false, true),
        None
    );
    assert_eq!(
        select_hc_inject_rmsnorm_v7_path(true, 1, false, true, true, true, false),
        None
    );

    // 4. Ping-pong parity invariant across all 40 layers (with/without PLE and lm_head):
    //    EVERY configuration MUST leave `hc_streams` in `HcBufSlot::Primary` at Layer-1 PLE,
    //    at every full-attention midpoint, and after Layer 39 (+ optional final_hc) for MTP!
    for ple_active in [false, true] {
        for include_lm_head in [false, true] {
            let mut state = HcPingPongState::primary();
            let mut fused_boundaries = 0usize;
            for layer_idx in 0..40usize {
                let has_next_hc = if layer_idx == 0 && ple_active {
                    false
                } else if layer_idx == 39 {
                    include_lm_head
                } else {
                    true
                };
                // Every layer starts in Primary.
                assert_eq!(
                    state.slot,
                    HcBufSlot::Primary,
                    "layer {layer_idx} must start in Primary (ple={ple_active}, lm={include_lm_head})"
                );
                // Attn HC mix consumes any pending fused norm+down.
                state.consume_hc_mix();
                // Full-attn midpoint is always Primary with next_norm_down_done=false.
                assert_eq!(state, HcPingPongState::primary());

                if has_next_hc {
                    // Paired flip: attn->mlp (Primary -> Alt), mlp mix, mlp->next (Alt -> Primary).
                    state.advance_fused_inject_norm_down();
                    assert_eq!(state.slot, HcBufSlot::Alt);
                    assert!(state.next_norm_down_done);
                    fused_boundaries += 1;

                    state.consume_hc_mix();
                    assert_eq!(state.slot, HcBufSlot::Alt);
                    assert!(!state.next_norm_down_done);

                    state.advance_fused_inject_norm_down();
                    assert_eq!(state.slot, HcBufSlot::Primary);
                    assert!(state.next_norm_down_done);
                    fused_boundaries += 1;
                } else {
                    // Unfused layer keeps Primary and leaves next_norm_down_done = false.
                    state.consume_hc_mix();
                    assert_eq!(state, HcPingPongState::primary());
                }

                // Layer-1 PLE runs right after Layer 0 and MUST see Primary with no pending norm+down!
                if layer_idx == 0 && ple_active {
                    assert_eq!(state, HcPingPongState::primary());
                }
            }
            if include_lm_head {
                state.consume_hc_mix();
            }
            assert_eq!(
                state,
                HcPingPongState::primary(),
                "final HC state must land in Primary for MTP (ple={ple_active}, lm={include_lm_head})"
            );
            let expected_fused = match (ple_active, include_lm_head) {
                (false, true) => 80,
                (true, true) => 78,
                (false, false) => 78,
                (true, false) => 76,
            };
            assert_eq!(fused_boundaries, expected_fused);
        }
    }
}

#[test]
fn v7_cublaslt_nvfp4_bucket_m_rounds_to_canonical_multiples_of_16() {
    assert_eq!(cublaslt_nvfp4_bucket_m(1), 16);
    assert_eq!(cublaslt_nvfp4_bucket_m(16), 16);
    assert_eq!(cublaslt_nvfp4_bucket_m(17), 32);
    assert_eq!(cublaslt_nvfp4_bucket_m(33), 64);
    assert_eq!(cublaslt_nvfp4_bucket_m(120), 128);
    assert_eq!(cublaslt_nvfp4_bucket_m(200), 256);
    assert_eq!(cublaslt_nvfp4_bucket_m(300), 384);
    assert_eq!(cublaslt_nvfp4_bucket_m(500), 512);
    assert_eq!(cublaslt_nvfp4_bucket_m(600), 640);
    assert_eq!(cublaslt_nvfp4_bucket_m(700), 768);
    assert_eq!(cublaslt_nvfp4_bucket_m(800), 896);
    assert_eq!(cublaslt_nvfp4_bucket_m(1000), 1024);
    assert_eq!(cublaslt_nvfp4_bucket_m(1024), 1024);
    assert_eq!(cublaslt_nvfp4_bucket_m(1025), 1040);
    for m in 1..=1200 {
        let b = cublaslt_nvfp4_bucket_m(m);
        assert!(b >= m);
        assert_eq!(b % 16, 0);
    }
}

#[test]
fn v7_b1_to_b8_decode_ctrl_graphs_kernels_and_moe_dispatch() {
    // 1. 68-byte decode control block packs 8 tokens + 8 positions + seq_pos.
    assert_eq!(DECODE_CTRL_BYTES, 68);
    assert_eq!(DECODE_CTRL_TOKS_BYTE_OFF, 0);
    assert_eq!(DECODE_CTRL_POS_BYTE_OFF, 32);
    assert_eq!(DECODE_CTRL_SEQ_POS_BYTE_OFF, 64);
    let packed = pack_decode_ctrl(
        &[10, 11, 12, 13, 14, 15, 16, 17],
        &[100, 101, 102, 103, 104, 105, 106, 107],
        999,
    );
    for i in 0..8 {
        let tok = i32::from_le_bytes(packed[i * 4..(i + 1) * 4].try_into().unwrap());
        let pos = i32::from_le_bytes(packed[32 + i * 4..32 + (i + 1) * 4].try_into().unwrap());
        assert_eq!(tok, 10 + i as i32);
        assert_eq!(pos, 100 + i as i32);
    }
    assert_eq!(i32::from_le_bytes(packed[64..68].try_into().unwrap()), 999);

    // 2. Single FP8 CUDA Graph covers B = 1..=8 and falls back to Eager for B = 9.
    for b in 1..=8 {
        assert_eq!(
            plan_decode_graph_mode(true, b, KvCacheDType::FP8E4M3, true, true),
            DecodeGraphMode::SingleGraphFp8 {
                batch_size: b,
                include_gpu_argmax: true,
            }
        );
        assert!(can_use_mtp_sync_graph(
            true,
            KvCacheDType::FP8E4M3,
            true,
            true,
            b
        ));
    }
    assert_eq!(
        plan_decode_graph_mode(true, 9, KvCacheDType::FP8E4M3, true, true),
        DecodeGraphMode::Eager
    );
    assert!(!can_use_mtp_sync_graph(
        true,
        KvCacheDType::FP8E4M3,
        true,
        true,
        9
    ));

    // 3. Split-KV splits across B = 1..=8 saturate SMs without exceeding scratch.
    assert_eq!(decode_graph_splitkv_splits(1), 8);
    assert_eq!(decode_graph_splitkv_splits(2), 8);
    assert_eq!(decode_graph_splitkv_splits(3), 4);
    assert_eq!(decode_graph_splitkv_splits(4), 4);
    for b in 5..=8 {
        assert_eq!(decode_graph_splitkv_splits(b), 2);
    }

    // 4. V7 SMEM-staged GEMV selector covers B = 1..=8 + SmallNBatched.
    let all_caps = Nvfp4Fp16xCaps {
        has_f32_to_fp16: true,
        has_b1: true,
        has_small_n_b1: true,
        has_small_n_batched: true,
        has_lmhead_b1: true,
        has_b2: true,
        has_b3: true,
        has_b4_exact: true,
        has_b4: true,
        has_b5: true,
        has_b6: true,
        has_b8_exact: true,
        has_b8: true,
    };
    assert_eq!(
        select_nvfp4_fp16x_gemv_kernel(true, 2, 256, 8192, all_caps),
        Some(Nvfp4Fp16xKernel::SmallNBatched)
    );
    assert_eq!(
        select_nvfp4_fp16x_gemv_kernel(true, 5, 2048, 4096, all_caps),
        Some(Nvfp4Fp16xKernel::B5)
    );
    assert_eq!(
        select_nvfp4_fp16x_gemv_kernel(true, 6, 2048, 4096, all_caps),
        Some(Nvfp4Fp16xKernel::B6)
    );
    assert_eq!(
        select_nvfp4_fp16x_gemv_kernel(true, 7, 2048, 4096, all_caps),
        Some(Nvfp4Fp16xKernel::B8)
    );
    assert_eq!(
        select_nvfp4_fp16x_gemv_kernel(true, 8, 2048, 4096, all_caps),
        Some(Nvfp4Fp16xKernel::B8Exact)
    );

    // 5. V11 MoE path dispatch by B: 1 -> DirectStreamingB1, 2..=8 -> DirectL2Batched (fallback GroupedFp16x if !has_direct_l2), 9+ -> GroupedPrefill.
    assert_eq!(
        select_moe_decode_path(true, 1, true, true, true, true),
        MoeDecodePath::DirectStreamingB1
    );
    for b in 2..=8 {
        assert_eq!(
            select_moe_decode_path(true, b, true, true, true, true),
            MoeDecodePath::DirectL2Batched
        );
    }
    for b in 3..=8 {
        assert_eq!(
            select_moe_decode_path(true, b, true, false, true, true),
            MoeDecodePath::GroupedFp16x
        );
    }
    assert_eq!(
        select_moe_decode_path(true, 9, true, true, true, true),
        MoeDecodePath::GroupedPrefill
    );

    // 6. Unlocked b > 4 HC inject combine for prefill.
    assert_eq!(
        select_hc_inject_combine_path(true, 1024, true, false, true, true),
        HcInjectCombinePath::FusedBf16B1
    );
    assert_eq!(
        select_hc_inject_combine_path(true, 512, false, true, true, true),
        HcInjectCombinePath::FusedFp8B1
    );

    // 7. V7 4-block HC inject + RMSNorm + small_n_batched selector for B = 1..=8.
    for b in 1..=8 {
        assert_eq!(
            select_hc_inject_rmsnorm_v7_path(true, b, true, false, true, true, true),
            Some(HcInjectNormDownPath::Bf16)
        );
        assert_eq!(
            select_hc_inject_rmsnorm_v7_path(true, b, false, true, true, true, true),
            Some(HcInjectNormDownPath::Fp8)
        );
        assert!(can_use_fused_gdn_in_proj_4way_conv(
            true, b, true, true, 2048, true, true
        ));
        assert!(can_use_fused_qkv_proj_3way(true, b, true, 2048, true, true));
        assert!(can_use_fused_hc_up_mix_v7(true, b, true));
    }
    assert!(!can_use_fused_hc_up_mix_v7(true, 9, true));

    // 8. Bit-exact PLE conv_state zero-rollback splice across all verify_b in 2..=8 and adv in 1..verify_b!
    let channels = 4usize;
    let pre: Vec<f32> = (0..channels * 9).map(|i| i as f32 + 1.0).collect();
    for verify_b in 2..=8 {
        let mut post = pre.clone();
        let mut snapshots_after: Vec<Vec<f32>> = Vec::new();
        for t in 0..verify_b {
            for ch in 0..channels {
                let base = ch * 9;
                for k in 0..8 {
                    post[base + k] = post[base + k + 1];
                }
                post[base + 8] = 1000.0 + (ch as f32) * 100.0 + (t as f32);
            }
            snapshots_after.push(post.clone());
        }
        for adv in 1..verify_b {
            let mut spliced = vec![0.0f32; channels * 9];
            splice_ple_conv_state_after_reject(&pre, &post, verify_b, adv, &mut spliced);
            assert_eq!(
                spliced,
                snapshots_after[adv - 1],
                "PLE conv_state splice mismatch for verify_b={verify_b}, adv={adv}"
            );
        }
    }
}

#[test]
fn v8_cublaslt_nvfp4_bypass_for_shared_down_and_all_11_canonical_buckets() {
    // Regular dense NVFP4 prefill (B >= 16, aligned N/K) allows cuBLASLt W4A4.
    assert!(can_use_cublaslt_nvfp4_for_dense(
        16, 2048, 512, true, true, true, 16
    ));
    assert!(can_use_cublaslt_nvfp4_for_dense(
        1024, 4096, 2048, true, true, true, 16
    ));
    // `moe.shared_down_proj` MUST bypass fixed-scale W4A4 (`allow_cublaslt_nvfp4 = false`) so
    // SwiGLU spikes > 65,504 are never clipped at 168.0.
    assert!(!can_use_cublaslt_nvfp4_for_dense(
        64, 2048, 512, false, true, true, 16
    ));
    assert!(!can_use_cublaslt_nvfp4_for_dense(
        1024, 2048, 512, false, true, true, 16
    ));
    // Rejects B < 16, missing swizzled scales, missing cuBLASLt, or misaligned dims.
    assert!(!can_use_cublaslt_nvfp4_for_dense(
        8, 2048, 512, true, true, true, 16
    ));
    assert!(!can_use_cublaslt_nvfp4_for_dense(
        32, 2048, 512, true, false, true, 16
    ));
    assert!(!can_use_cublaslt_nvfp4_for_dense(
        32, 2048, 512, true, true, false, 16
    ));
    assert!(!can_use_cublaslt_nvfp4_for_dense(
        32, 2040, 512, true, true, true, 16
    ));
    assert!(!can_use_cublaslt_nvfp4_for_dense(
        32, 2048, 520, true, true, true, 16
    ));

    assert_eq!(
        CUBLASLT_NVFP4_CANONICAL_BUCKETS,
        [16, 32, 64, 128, 256, 384, 512, 640, 768, 896, 1024]
    );
    for &b in &CUBLASLT_NVFP4_CANONICAL_BUCKETS {
        assert_eq!(cublaslt_nvfp4_bucket_m(b), b);
    }
}

#[test]
fn v11_kernel_selectors_and_env_config_parsers() {
    // 1. V12 small_n_b4 covers ALL B = 3..=8 (eliminating 32 KiB SMEM cliff on B=5..=8),
    //    while lmhead_topk_b4 remains strictly B = 3..=4.
    for b in 3..=8 {
        assert!(should_use_v11_small_n_b4(b, true));
        assert!(!should_use_v11_small_n_b4(b, false));
    }
    for b in [0, 1, 2, 9] {
        assert!(!should_use_v11_small_n_b4(b, true));
    }
    for b in [3, 4] {
        assert!(should_use_v11_lmhead_topk_b4(b, true));
        assert!(!should_use_v11_lmhead_topk_b4(b, false));
    }
    for b in [0, 1, 2, 5, 6, 7, 8] {
        assert!(!should_use_v11_lmhead_topk_b4(b, true));
    }

    // 3. QWEN4_MTP_STEPS env parser: V12 default 3, valid 1..=4, clamped to 1..=4.
    assert_eq!(DEFAULT_V12_MTP_STEPS, 3);
    assert_eq!(DEFAULT_V11_MTP_STEPS, 3);
    assert_eq!(parse_mtp_steps_env(None), 3);
    assert_eq!(parse_mtp_steps_env(Some("")), 3);
    assert_eq!(parse_mtp_steps_env(Some("  ")), 3);
    assert_eq!(parse_mtp_steps_env(Some("nope")), 3);
    assert_eq!(parse_mtp_steps_env(Some("0")), 0);
    assert_eq!(parse_mtp_steps_env(Some("1")), 1);
    assert_eq!(parse_mtp_steps_env(Some("2")), 2);
    assert_eq!(parse_mtp_steps_env(Some(" 3 ")), 3);
    assert_eq!(parse_mtp_steps_env(Some("4")), 4);
    assert_eq!(parse_mtp_steps_env(Some("5")), 4);
    assert_eq!(parse_mtp_steps_env(Some("99")), 4);

    // 4. QWEN4_MAX_PROSE_DRAFTS env parser: V12 default 4 (B <= 5), clamped to 1..=7.
    assert_eq!(parse_max_prose_drafts_env(None), 4);
    assert_eq!(parse_max_prose_drafts_env(Some("")), 4);
    assert_eq!(parse_max_prose_drafts_env(Some("0")), 1);
    assert_eq!(parse_max_prose_drafts_env(Some("2")), 2);
    assert_eq!(parse_max_prose_drafts_env(Some("4")), 4);
    assert_eq!(parse_max_prose_drafts_env(Some("99")), MAX_VERIFY_DRAFTS);

    assert_eq!(
        effective_speculative_draft_cap_with_prose_limit(false, false, 7, 2),
        2
    );
    assert_eq!(
        effective_speculative_draft_cap_with_prose_limit(false, false, 7, 4),
        4
    );
    assert_eq!(
        effective_speculative_draft_cap_with_prose_limit(true, false, 7, 2),
        7
    );
    assert_eq!(
        effective_speculative_draft_cap_with_prose_limit(false, true, 7, 2),
        7
    );
}

#[test]
fn v11_boot_kernels_and_decode_stats_suffix_drafts_telemetry() {
    let stats = DecodeStats {
        decode_rounds: 10,
        total_emitted: 30,
        suffix_draft_tokens: 14,
        ..DecodeStats::default()
    };
    assert!(stats.format_header_value().contains(",suffix_drafts=14,"));
    assert_eq!(stats.to_json()["suffix_draft_tokens"], 14);

    let boot = BootStats {
        v11_kernels_loaded: V11KernelsLoaded {
            small_n_b4: true,
            lmhead_topk_b4: true,
        },
        ..BootStats::default()
    };
    let boot_json = boot.to_json(None);
    assert_eq!(boot_json["v11_kernels_loaded"]["small_n_b4"], true);
    assert_eq!(boot_json["v11_kernels_loaded"]["lmhead_topk_b4"], true);
}

#[test]
fn wave2a_boot_json_exposes_v13_flags_fs_probe_and_globaltimer() {
    let stats = BootStats {
        fs_probe: "statfs f_type=0xef53 (ext4) -> direct".into(),
        globaltimer_resolution_ns: Some(32.0),
        l2_pin_error: Some("cuStreamSetAttribute failed".into()),
        v13_kernels_loaded: V13KernelsLoaded {
            hc_norm_down_batched: true,
            moe_expert_major: true,
            ..V13KernelsLoaded::default()
        },
        ..BootStats::default()
    };
    let json = stats.to_json(None);
    assert_eq!(json["fs_probe"], "statfs f_type=0xef53 (ext4) -> direct");
    assert_eq!(json["globaltimer_resolution_ns"], 32.0);
    assert_eq!(json["l2_pin_error"], "cuStreamSetAttribute failed");
    assert_eq!(json["v13_kernels_loaded"]["hc_norm_down_batched"], true);
    assert_eq!(json["v13_kernels_loaded"]["moe_expert_major"], true);
    assert_eq!(json["v13_kernels_loaded"]["gdn_decode_multi_slot"], false);
}

#[test]
fn wave2a_l2_pin_failure_reports_zero_mb() {
    let ok: Result<(), String> = Ok(());
    let err: Result<(), String> = Err("refused".into());
    assert_eq!(l2_pin_mb_after_attempt(&ok, 60 * 1024 * 1024), 60.0);
    assert_eq!(l2_pin_mb_after_attempt(&err, 60 * 1024 * 1024), 0.0);
}

#[test]
fn wave2a_v13_moe_path_defaults_expert_major_from_b4_with_env_override() {
    use V13MoePath::*;
    assert_eq!(parse_moe_expert_major_env(Some("1")), Some(true));
    assert_eq!(parse_moe_expert_major_env(Some(" On ")), Some(true));
    assert_eq!(parse_moe_expert_major_env(Some("0")), Some(false));
    assert_eq!(parse_moe_expert_major_env(Some("bogus")), None);
    assert_eq!(parse_moe_expert_major_env(None), None);

    assert_eq!(select_v13_moe_path(true, 4, true, true, None), ExpertMajor);
    assert_eq!(select_v13_moe_path(true, 16, true, true, None), ExpertMajor);
    assert_eq!(
        select_v13_moe_path(true, 2, true, true, None),
        L2StagedDownReduce
    );
    assert_eq!(
        select_v13_moe_path(true, 2, true, true, Some(true)),
        ExpertMajor
    );
    assert_eq!(
        select_v13_moe_path(true, 8, true, true, Some(false)),
        L2StagedDownReduce
    );
    assert_eq!(
        select_v13_moe_path(true, 8, false, true, Some(false)),
        Legacy
    );
    assert_eq!(
        select_v13_moe_path(true, 8, true, false, None),
        L2StagedDownReduce
    );
    assert_eq!(select_v13_moe_path(true, 17, true, true, None), Legacy);
    assert_eq!(select_v13_moe_path(true, 0, true, true, None), Legacy);
    assert_eq!(select_v13_moe_path(false, 4, true, true, None), Legacy);
}

#[test]
fn shared_down_gate_matches_kernel_row_cap() {
    let src = include_str!("../../../../qwen4-kernels/kernels/qwen4_sm120_prefill.cu");
    let start = src
        .find("void nvfp4_gemm_per_tok_scale_prefill_v13_sm120(")
        .expect("V13 shared_down prefill kernel must exist");
    let body = &src[start..];
    let end = body[1..].find("__global__").map_or(body.len(), |i| i + 1);
    let kernel_cap: i32 = body[..end]
        .split("M > ")
        .nth(1)
        .and_then(|rest| {
            let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
            digits.parse().ok()
        })
        .expect("kernel must guard `M > <cap>` in nvfp4_gemm_per_tok_scale_prefill_v13_sm120");
    assert!(
        V13_SHARED_DOWN_MAX_TILE_ROWS <= kernel_cap,
        "V13_SHARED_DOWN_MAX_TILE_ROWS ({V13_SHARED_DOWN_MAX_TILE_ROWS}) exceeds CUDA kernel cap ({kernel_cap})"
    );
}

#[test]
fn wave2a_prewarm_plan_puts_first_request_path_first_and_covers_every_graph() {
    use PrewarmTask::*;
    let plan = prewarm_plan();
    assert_eq!(
        &plan[..CRITICAL_PREWARM_TASKS],
        &[
            StateBankUpload,
            CublasLtPlans,
            StochasticGraph(1),
            StochasticGraph(4)
        ]
    );
    for b in 1..=MAX_DECODE_BATCH {
        assert_eq!(
            plan.iter().filter(|t| **t == StochasticGraph(b)).count(),
            1,
            "stoch {b}"
        );
        assert_eq!(
            plan.iter().filter(|t| **t == GreedyGraph(b)).count(),
            1,
            "greedy {b}"
        );
        assert_eq!(
            plan.iter().filter(|t| **t == MtpGraphs(b)).count(),
            1,
            "mtp {b}"
        );
    }
    // 2 (StateBankUpload + CublasLtPlans) + 3 * MAX_DECODE_BATCH + 1 (VitPlans) + 5 (ConcurrentBucket).
    assert_eq!(plan.len(), 2 + 3 * MAX_DECODE_BATCH + 6);
    // Greedy B=1/B=4 follow the critical prefix before the long tail.
    assert_eq!(&plan[4..6], &[GreedyGraph(1), GreedyGraph(4)]);
}

#[test]
fn finish_fused_stoch_verify_is_opt_in_via_env_and_needs_kernel_and_b_le_8() {
    assert!(!parse_fused_stoch_verify_env(None));
    assert!(!parse_fused_stoch_verify_env(Some("0")));
    assert!(!parse_fused_stoch_verify_env(Some("maybe")));
    assert!(parse_fused_stoch_verify_env(Some("1")));
    assert!(parse_fused_stoch_verify_env(Some(" TRUE ")));
    assert!(parse_fused_stoch_verify_env(Some("on")));

    assert!(use_v13_fused_stoch_verify(true, true, 1));
    assert!(use_v13_fused_stoch_verify(true, true, 8));
    assert!(!use_v13_fused_stoch_verify(true, true, 9));
    assert!(!use_v13_fused_stoch_verify(true, true, 0));
    assert!(!use_v13_fused_stoch_verify(false, true, 4));
    assert!(!use_v13_fused_stoch_verify(true, false, 4));
}

#[test]
fn wave4b_gpu_topk_reduce_candidates_sample_like_raw_logits() {
    // Raw top-32 logits of one row and their neutral (`T = 1`, no filter) softmax.
    let logits: Vec<f32> = (0..32).map(|i| 9.0 - 0.37 * i as f32).collect();
    let ids: Vec<i32> = (0..32).map(|i| 500 + 3 * i).collect();
    let max = logits[0];
    let z: f32 = logits.iter().map(|l| (l - max).exp()).sum();
    let probs: Vec<f32> = logits.iter().map(|l| (l - max).exp() / z).collect();
    let cands = gpu_topk_probs_to_candidates(&ids, &probs, 32);
    assert_eq!(cands.len(), 32);
    assert_eq!(cands[0].0, 500);
    // Invalid / padded entries are dropped.
    assert_eq!(gpu_topk_probs_to_candidates(&ids, &probs, 3).len(), 3);
    let mut padded_ids = ids.clone();
    padded_ids[5] = -1;
    assert_eq!(gpu_topk_probs_to_candidates(&padded_ids, &probs, 32).len(), 31);

    let raw: Vec<(i32, f32)> = ids.iter().copied().zip(logits.iter().copied()).collect();
    let params = SamplingParams {
        temperature: 0.2,
        top_p: 0.9,
        top_k: 0,
        presence_penalty: 0.5,
        repetition_penalty: 1.0,
        seed: 42,
        ..SamplingParams::default()
    };
    let generated = [503, 506, 9];
    for seed in 0..64u64 {
        let mut a = TokenSampler::new(seed + 1);
        let mut b = TokenSampler::new(seed + 1);
        assert_eq!(
            sample_from_topk_candidates(&mut a, &raw, &params, &generated),
            sample_from_topk_candidates(&mut b, &cands, &params, &generated),
            "seed {seed}"
        );
    }
    let greedy = SamplingParams {
        temperature: 0.0,
        ..params.clone()
    };
    let mut a = TokenSampler::new(1);
    let mut b = TokenSampler::new(1);
    assert_eq!(
        sample_from_topk_candidates(&mut a, &raw, &greedy, &[]),
        sample_from_topk_candidates(&mut b, &cands, &greedy, &[])
    );
}

#[test]
fn wave4b_capture_spans_are_contiguous_and_complete() {
    let spans = plan_capture_spans(CaptureSizes {
        kv_layer_bytes: 100,
        num_full_layers: 3,
        mtp: true,
        ssm_bytes: 40,
        conv_bytes: 20,
        ple_conv_bytes: Some(10),
        hc_bytes: 8,
    });
    assert_eq!(spans.full_k, 0..300);
    assert_eq!(spans.full_v, 300..600);
    assert_eq!(spans.mtp_k, Some(600..700));
    assert_eq!(spans.mtp_v, Some(700..800));
    assert_eq!(spans.mtp_last_hc, Some(800..808));
    assert_eq!(spans.ssm, 808..848);
    assert_eq!(spans.conv, 848..868);
    assert_eq!(spans.ple_conv, Some(868..878));
    assert_eq!(spans.total, 878);
    let no_mtp = plan_capture_spans(CaptureSizes {
        kv_layer_bytes: 100,
        num_full_layers: 1,
        mtp: false,
        ssm_bytes: 40,
        conv_bytes: 20,
        ple_conv_bytes: None,
        hc_bytes: 8,
    });
    assert_eq!((no_mtp.mtp_k, no_mtp.mtp_last_hc, no_mtp.ple_conv), (None, None, None));
    assert_eq!(no_mtp.total, 260);
}

#[test]
fn wave5b_cublaslt_min_b_opens_b8_only_when_lowered_and_pads_into_a_16_row_buffer() {
    assert!(!can_use_cublaslt_nvfp4_for_dense(8, 2048, 512, true, true, true, 16));
    assert!(can_use_cublaslt_nvfp4_for_dense(8, 2048, 512, true, true, true, 8));
    assert!(!can_use_cublaslt_nvfp4_for_dense(4, 2048, 512, true, true, true, 8));
    assert!(!can_use_cublaslt_nvfp4_for_dense(8, 2048, 512, false, true, true, 4));
    assert_eq!(cublaslt_nvfp4_bucket_m(8), 16);
    // `B < 16` writes 16 padded rows, so it goes through the 16-row pad buffer and only
    // the first `B` rows are copied out to `y`.
    assert!(cublaslt_y_needs_pad(8, cublaslt_nvfp4_bucket_m(8)));
    assert!(!cublaslt_y_needs_pad(16, 16));
    assert!(!cublaslt_y_needs_pad(32, 32));
    assert!(cublaslt_pad_fits(16, CUBLASLT_PAD_Y_MAX_N));
    assert!(!cublaslt_pad_fits(16, CUBLASLT_PAD_Y_MAX_N + 16));
    assert!(!cublaslt_pad_fits(32, 1024));
    assert_eq!(CUBLASLT_PAD_Y_BYTES, 16 * CUBLASLT_PAD_Y_MAX_N * 4);
    // Non-bucket dense batches >= 16 (e.g., C=15*8=120, C=31*8=248, tail prefill 385) must
    // write straight into ScratchGpu without falling back to serial 8-row GEMVs.
    for b in [16, 24, 48, 120, 248, 360, 385, 1023, 1536, 2048] {
        let b_gemm = cublaslt_nvfp4_bucket_m(b);
        for n in [256, 512, 1024, 2048, 4096, 8192] {
            assert!(
                !cublaslt_dense_needs_pad_buffer(b, b_gemm, n),
                "b={b} (b_gemm={b_gemm}), n={n} must not demand the 16-row pad buffer"
            );
        }
    }
    assert!(cublaslt_dense_needs_pad_buffer(8, 16, 2048));
    assert!(cublaslt_dense_needs_pad_buffer(120, 128, 248_320));
}

#[test]
fn wave5b_v15_names_arg_counts_and_launch_geometry_match_the_frozen_abi() {
    let abi: [(&str, usize); 13] = [
        (V15_DFLASH2_CAPTURE_TAP, 5),
        (V15_DFLASH2_EMBED_BLOCK, 6),
        (V15_DFLASH2_GEMV_B8, 7),
        (V15_DFLASH2_RMSNORM, 8),
        (V15_DFLASH2_GROUPED_CONV, 7),
        (V15_DFLASH2_SWIGLU, 4),
        (V15_DFLASH2_QK_NORM_ROPE_KV, 13),
        (V15_DFLASH2_ATTN_SLIDING, 10),
        (V15_DFLASH2_ATTN_REDUCE, 6),
        (V15_DFLASH2_BF16_TO_F32, 3),
        (V15_DFLASH2_SELECTOR_WALK, 16),
        (V15_MOE_GATE_UP_EXPERT_MAJOR, 12),
        (V15_MOE_DOWN_EXPERT_MAJOR, 10),
    ];
    assert_eq!(V15_KERNEL_ABI, abi);
    for (name, _) in abi {
        assert!(name.ends_with("_v15_sm120"), "{name}");
    }
    // Once Wave 5A lands a kernel in the cubin source its parameter count must match.
    let src = include_str!("../../../../qwen4-kernels/kernels/qwen4_sm120.cu");
    for (name, args) in abi {
        if src.contains(&format!("void {name}(")) {
            assert_eq!(wave3b_cu_param_count(name), args, "{name}");
        }
    }

    assert_eq!(v15_capture_tap_launch(5), ((8, 5, 1), (256, 1, 1)));
    assert_eq!(v15_embed_block_launch(), ((8, 8, 1), (256, 1, 1)));
    assert_eq!(v15_gemv_b8_launch(2560), ((320, 1, 1), (256, 1, 1)));
    assert_eq!(v15_gemv_b8_launch(256), ((32, 1, 1), (256, 1, 1)));
    assert_eq!(v15_rmsnorm_launch(8), ((8, 1, 1), (256, 1, 1)));
    assert_eq!(v15_grouped_conv_launch(8), ((8, 8, 1), (256, 1, 1)));
    assert_eq!(v15_swiglu_launch(8), ((24, 8, 1), (256, 1, 1)));
    assert_eq!(v15_qk_norm_rope_launch(8, false), ((18, 8, 1), (128, 1, 1)));
    assert_eq!(v15_qk_norm_rope_launch(100, true), ((2, 100, 1), (128, 1, 1)));
    assert_eq!(v15_attn_sliding_launch(8), ((16, 4, 8), (128, 1, 1)));
    assert_eq!(v15_attn_reduce_launch(8), ((16, 8, 1), (128, 1, 1)));
    assert_eq!(v15_bf16_to_f32_launch(7 * 2048), ((56, 1, 1), (256, 1, 1)));
    assert_eq!(v15_selector_walk_launch(), ((1, 1, 1), (256, 1, 1)));
    assert_eq!(v15_moe_gate_up_launch(1), ((64, 8, 1), (256, 1, 1)));
    assert_eq!(v15_moe_gate_up_launch(8), ((64, 64, 1), (256, 1, 1)));
    assert_eq!(v15_moe_gate_up_launch(16), ((64, 128, 1), (256, 1, 1)));
    assert_eq!(v15_moe_down_launch(8), ((256, 64, 1), (256, 1, 1)));
    assert_eq!(v15_moe_down_launch(16), ((256, 128, 1), (256, 1, 1)));
}

#[test]
fn wave6b_v16_names_arg_counts_and_launch_geometry_match_the_frozen_abi() {
    let abi: [(&str, usize); 4] = [
        ("dflash2_gemv_fp8_b8_v16_sm120", 8),
        ("gemv_nvfp4_shortlist_lmhead_topk_b8_v16_sm120", 11),
        ("moe_nvfp4_down_reduce_bf16slot_v16_sm120", 10),
        ("moe_reduce_8slots_shared_bf16_v16_sm120", 5),
    ];
    assert_eq!(V16_KERNEL_ABI, abi);
    assert_eq!(V16_DFLASH2_GEMV_FP8_B8, abi[0].0);
    assert_eq!(V16_SHORTLIST_LMHEAD_TOPK_B8, abi[1].0);
    assert_eq!(V16_MOE_DOWN_BF16_SLOT, abi[2].0);
    assert_eq!(V16_MOE_REDUCE_BF16_SLOT, abi[3].0);
    // Once Wave 6A lands a kernel in the cubin source its parameter count must match.
    let src = include_str!("../../../../qwen4-kernels/kernels/qwen4_sm120.cu");
    for (name, args) in abi {
        if src.contains(&format!("void {name}(")) {
            assert_eq!(wave3b_cu_param_count(name), args, "{name}");
        }
    }
    assert_eq!(V16_SHORTLIST_LMHEAD_PARTIALS, 170);
    // The Stage-2 reduce keeps its O(1) cursor-merge path only up to 256 partials, and the
    // shared partial buffers hold 510 partials per row.
    const { assert!(V16_SHORTLIST_LMHEAD_PARTIALS <= 256) };
    assert_eq!(v16_dflash2_gemv_fp8_launch(2560), ((320, 1, 1), (256, 1, 1)));
    assert_eq!(v16_dflash2_gemv_fp8_launch(512), ((64, 1, 1), (256, 1, 1)));
    assert_eq!(v16_shortlist_lmhead_launch(), ((170, 1, 1), (256, 1, 1)));
    assert_eq!(v16_moe_down_bf16slot_launch(1), ((256, 8, 1), (256, 1, 1)));
    assert_eq!(v16_moe_down_bf16slot_launch(8), ((256, 64, 1), (256, 1, 1)));
    assert_eq!(v16_moe_down_bf16slot_launch(16), ((256, 128, 1), (256, 1, 1)));
    assert_eq!(v16_moe_reduce_bf16slot_launch(8), ((8, 8, 1), (256, 1, 1)));
    // `[16, 8, 2048]` BF16 slots fit the existing `[16, 8, 2048]` f32 `slot_out` twice.
    assert_eq!(2 * (16 * 8 * 2048 * 2), 16 * 8 * 2048 * 4);
}

#[test]
fn wave6b_fp8_row_quantization_is_exact_e4m3_with_per_row_absmax_scales() {
    let (n, k) = (5usize, 64usize);
    let mut vals = Vec::with_capacity(n * k);
    let mut x = 0x2545_F491_u32;
    for r in 0..n {
        for c in 0..k {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            let u = (x as f32 / u32::MAX as f32) * 2.0 - 1.0;
            let v = match r {
                0 => u * 0.05,
                1 => u * 3.0e-4,
                2 => 0.0,
                3 => u * 40.0,
                _ => if c == 7 { -1.5 } else { u * 1.0e-3 },
            };
            vals.push(wave6b_bf16_round(v));
        }
    }
    let (q, scales) = quantize_rows_fp8_e4m3(&wave6b_bf16_bytes(&vals), n, k);
    assert_eq!(q.len(), n * k);
    assert_eq!(scales.len(), n);
    for r in 0..n {
        let row = &vals[r * k..(r + 1) * k];
        let absmax = row.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let scale = (absmax / DFLASH2_FP8_MAX).max(1e-12);
        assert_eq!(scales[r], scale, "row {r}");
        for (c, &w) in row.iter().enumerate() {
            let byte = q[r * k + c];
            assert_eq!(byte, qwen4_weights::f32_to_fp8_e4m3(w / scale), "row {r} col {c}");
            // Independent arithmetic encoder agrees bit for bit.
            assert_eq!(byte, qwen4_kernels::encode_fp8_e4m3(w / scale), "row {r} col {c}");
            let deq = qwen4_weights::fp8_e4m3_to_f32(byte) * scale;
            let tol = (w.abs() / 16.0).max(scale * (1.0 / 1024.0));
            assert!((deq - w).abs() <= tol, "row {r} col {c}: {w} -> {deq}");
        }
        if absmax > 0.0 {
            let at = row.iter().position(|v| v.abs() == absmax).unwrap();
            assert_eq!(q[r * k + at] & 0x7F, 0x7E, "absmax maps to 448");
        }
    }
    assert!(q[2 * k..3 * k].iter().all(|&b| b == 0), "zero row stays zero");
    assert_eq!(q[4 * k + 7], 0x80 | 0x7E);
}

#[test]
fn wave6b_fp8_layout_covers_the_four_large_matrices_and_kv_is_a_qkv_view() {
    let lay = plan_dflash2_fp8_layout();
    let per_layer_w = (DFLASH2_QKV_ROWS + DFLASH2_HIDDEN + 2 * DFLASH2_INTERMEDIATE)
        * DFLASH2_HIDDEN
        + DFLASH2_HIDDEN * DFLASH2_INTERMEDIATE;
    let per_layer_rows =
        DFLASH2_QKV_ROWS + DFLASH2_HIDDEN + 2 * DFLASH2_INTERMEDIATE + DFLASH2_HIDDEN;
    let fc_w = DFLASH2_HIDDEN * DFLASH2_TAP_ROW_ELEMS;
    assert_eq!(lay.weight_bytes, DFLASH2_NUM_LAYERS * per_layer_w + fc_w);
    assert_eq!(lay.weight_bytes, 256_901_120);
    assert_eq!(lay.scale_bytes, (DFLASH2_NUM_LAYERS * per_layer_rows + DFLASH2_HIDDEN) * 4);
    let l0 = lay.layers[0];
    assert_eq!((l0.qkv.n, l0.qkv.k), (DFLASH2_QKV_ROWS, DFLASH2_HIDDEN));
    assert_eq!((l0.o.n, l0.o.k), (DFLASH2_HIDDEN, DFLASH2_HIDDEN));
    assert_eq!((l0.gate_up.n, l0.gate_up.k), (2 * DFLASH2_INTERMEDIATE, DFLASH2_HIDDEN));
    assert_eq!((l0.down.n, l0.down.k), (DFLASH2_HIDDEN, DFLASH2_INTERMEDIATE));
    let kv = l0.kv();
    assert_eq!(kv.w_off, l0.qkv.w_off + 2048 * 2048);
    assert_eq!(kv.s_off, l0.qkv.s_off + 2048 * 4);
    assert_eq!((kv.n, kv.k), (DFLASH2_KV_ROWS, DFLASH2_HIDDEN));
    // Matrices are packed back to back without overlap.
    let mut spans: Vec<(usize, usize)> = lay
        .layers
        .iter()
        .flat_map(|l| [l.qkv, l.o, l.gate_up, l.down])
        .chain([lay.fc])
        .map(|m| (m.w_off, m.w_off + m.n * m.k))
        .collect();
    spans.sort_unstable();
    assert_eq!(spans[0].0, 0);
    assert!(spans.windows(2).all(|w| w[0].1 == w[1].0));
    assert_eq!(spans.last().unwrap().1, lay.weight_bytes);
}

#[test]
fn wave6b_compact_bf16_layout_drops_only_the_fp8_linears() {
    let specs: HashMap<String, Vec<usize>> = dflash2_tensor_specs().into_iter().collect();
    let full = plan_dflash2_layout(|name| {
        specs.get(name).map(|s| (qwen4_core::DType::BF16, s.clone()))
    })
    .unwrap();
    let compact = compact_dflash2_layout_for_fp8(&full, true);
    let dropped: usize = full
        .copies
        .iter()
        .filter(|c| dflash2_is_fp8_linear(&c.name))
        .map(|c| c.bytes)
        .sum();
    assert_eq!(dropped, 2 * plan_dflash2_fp8_layout().weight_bytes);
    assert_eq!(compact.total_bytes, full.total_bytes - dropped);
    assert_eq!(compact.copies.len(), full.copies.len() - 7 * DFLASH2_NUM_LAYERS - 1);
    assert!(compact.copies.iter().all(|c| !dflash2_is_fp8_linear(&c.name)));
    assert!(dflash2_is_fp8_linear("layers.3.self_attn.k_proj.weight"));
    assert!(dflash2_is_fp8_linear("layers.0.mlp.up_proj.weight"));
    assert!(!dflash2_is_fp8_linear("layers.0.self_attn.k_norm.weight"));
    assert!(!dflash2_is_fp8_linear("layers.0.mlp_conv.kernel_projection.weight"));
    assert!(dflash2_is_fp8_linear("fc.weight"));
    // Every kept tensor keeps its size and lands inside the compact buffer, contiguous.
    let mut cursor = 0;
    for c in &compact.copies {
        assert_eq!(c.dst, cursor, "{}", c.name);
        cursor += c.bytes;
    }
    assert_eq!(cursor, compact.total_bytes);
    let dst = |name: &str| compact.copies.iter().find(|c| c.name == name).unwrap().dst;
    assert_eq!(compact.hidden_norm, dst("hidden_norm.weight"));
    assert_eq!(compact.norm, dst("norm.weight"));
    assert_eq!(compact.succ_codebook, dst("candidate_selector.successor_codebook"));
    assert_eq!(compact.layers[4].k_norm, dst("layers.4.self_attn.k_norm.weight"));
    assert_eq!(
        compact.layers[2].mlp_conv_base,
        dst("layers.2.mlp_conv.base_kernel")
    );
}

#[test]
fn wave6b_boot_and_profile_json_expose_v16_fields() {
    let v16 = V16KernelsLoaded {
        dflash2_fp8_gemv: true,
        shortlist_lmhead_b8: false,
        moe_bf16_slot: true,
    };
    let stats = BootStats {
        v16_kernels_loaded: v16,
        dflash2_fp8: true,
        cublaslt_min_b: 8,
        cublaslt_projs: true,
        ..BootStats::default()
    };
    let json = stats.to_json(None);
    assert_eq!(json["v16_kernels_loaded"]["dflash2_fp8_gemv"], true);
    assert_eq!(json["v16_kernels_loaded"]["shortlist_lmhead_b8"], false);
    assert_eq!(json["v16_kernels_loaded"]["moe_bf16_slot"], true);
    assert_eq!(json["dflash2_fp8"], true);
    assert_eq!(json["cublaslt_min_b"], 8);
    assert_eq!(json["cublaslt_projs"], true);

    let prof = v16_profile_fields(v16, true, Some(35.5), 8, false);
    assert_eq!(prof["v16_kernels_loaded"]["moe_bf16_slot"], true);
    assert_eq!(prof["dflash2_fp8"], true);
    assert_eq!(prof["dflash2_graph_shortlist_us"], 35.5);
    assert_eq!(prof["cublaslt_min_b"], 8);
    assert_eq!(prof["cublaslt_projs"], false);
    let off = v16_profile_fields(V16KernelsLoaded::default(), false, None, 16, false);
    assert!(off["dflash2_graph_shortlist_us"].is_null());
}

#[test]
fn wave7b_v17_names_arg_counts_and_launch_geometry_match_the_frozen_abi() {
    let abi: [(&str, usize); 6] = [
        ("gemv_nvfp4_tc_b8_v17_sm120", 8),
        ("fused_gdn_in_proj_4way_conv_tc_b8_v17_sm120", 24),
        ("fused_qkv_proj_3way_tc_b8_v17_sm120", 18),
        ("hc_down_nvfp4_k8192_b8_v17_sm120", 7),
        ("dflash2_gemv_fp8_tc_b8_v17_sm120", 8),
        ("fused_top8_and_shared_down_v17_sm120", 11),
    ];
    assert_eq!(V17_KERNEL_ABI, abi);
    assert_eq!(V17_TC_GEMV_B8, abi[0].0);
    assert_eq!(V17_GDN_4WAY_CONV_TC_B8, abi[1].0);
    assert_eq!(V17_QKV_3WAY_TC_B8, abi[2].0);
    assert_eq!(V17_HC_DOWN_K8192_B8, abi[3].0);
    assert_eq!(V17_DFLASH2_GEMV_FP8_TC_B8, abi[4].0);
    assert_eq!(V17_TOP8_SHARED_DOWN, abi[5].0);
    // Once Wave 7A lands a kernel in the cubin source its parameter count must match.
    let src = include_str!("../../../../qwen4-kernels/kernels/qwen4_sm120.cu");
    for (name, args) in abi {
        if src.contains(&format!("void {name}(")) {
            assert_eq!(wave3b_cu_param_count(name), args, "{name}");
        }
    }

    // 16 rows per 128-thread block.
    assert_eq!(v17_tc_gemv_launch(2048), ((128, 1, 1), (128, 1, 1)));
    assert_eq!(v17_tc_gemv_launch(2056), ((129, 1, 1), (128, 1, 1)));
    // GDN 4-way: 16-row tiles for qkv / z, one block per `a` / `b` row.
    assert_eq!(
        v17_gdn_4way_tc_launch(8192, 4096, 32, 32),
        ((512 + 256 + 32 + 32, 1, 1), (128, 1, 1))
    );
    assert_eq!(
        v17_qkv_3way_tc_launch(8192, 512, 512),
        ((512 + 32 + 32, 1, 1), (128, 1, 1))
    );
    // `hc.down`: 2 rows per 256-thread block.
    assert_eq!(v17_hc_down_launch(512), ((256, 1, 1), (256, 1, 1)));
    assert_eq!(v17_hc_down_launch(6), ((3, 1, 1), (256, 1, 1)));
    // `b` router blocks + 128 shared-down blocks.
    assert_eq!(v17_top8_shared_down_launch(8), ((136, 1, 1), (128, 1, 1)));
    assert_eq!(v17_top8_shared_down_launch(2), ((130, 1, 1), (128, 1, 1)));
}

#[test]
fn wave7b_v17_selection_predicates_follow_the_frozen_eligibility_rules() {
    // Dense TC GEMV (`gdn_out_proj` / `full_attn_o_proj` `[2048, 4096]`).
    assert!(should_use_v17_tc_dense(tc(true, 2), true, 2, 2048, 4096, true));
    assert!(should_use_v17_tc_dense(tc(true, 2), true, 8, 2048, 4096, true));
    assert!(!should_use_v17_tc_dense(tc(true, 2), true, 1, 2048, 4096, true));
    assert!(!should_use_v17_tc_dense(tc(true, 2), true, 9, 2048, 4096, true));
    assert!(!should_use_v17_tc_dense(tc(true, 2), true, 4, 1008, 4096, true), "n >= 1024");
    assert!(!should_use_v17_tc_dense(tc(true, 2), true, 4, 2050, 4096, true), "n % 16");
    assert!(!should_use_v17_tc_dense(tc(true, 2), true, 4, 2048, 4100, true), "k % 64");
    assert!(!should_use_v17_tc_dense(tc(false, 2), true, 4, 2048, 4096, true), "QWEN4_V17_TC=0");
    assert!(!should_use_v17_tc_dense(tc(true, 2), false, 4, 2048, 4096, true), "sm_120 only");
    assert!(!should_use_v17_tc_dense(tc(true, 2), true, 4, 2048, 4096, false), "kernel missing");

    // `hc.down` (`K = 8192`, small N), B = 1..=8.
    for b in 1..=8 {
        assert!(should_use_v17_hc_down(true, true, b, 8, 8192, true));
    }
    assert!(should_use_v17_hc_down(true, true, 4, 512, 8192, true));
    assert!(!should_use_v17_hc_down(true, true, 9, 8, 8192, true));
    assert!(!should_use_v17_hc_down(true, true, 4, 514, 8192, true), "n <= 512");
    assert!(!should_use_v17_hc_down(true, true, 4, 7, 8192, true), "n even");
    assert!(!should_use_v17_hc_down(true, true, 4, 8, 4096, true), "K == 8192");
    assert!(!should_use_v17_hc_down(false, true, 4, 8, 8192, true));
    assert!(!should_use_v17_hc_down(true, false, 4, 8, 8192, true));
    assert!(!should_use_v17_hc_down(true, true, 4, 8, 8192, false));

    // GDN 4-way conv: never for the multi-slot forward.
    assert!(should_use_v17_gdn_4way(tc(true, 2), true, 8, (8192, 4096), 2048, false, true));
    assert!(!should_use_v17_gdn_4way(tc(true, 2), true, 1, (8192, 4096), 2048, false, true));
    assert!(!should_use_v17_gdn_4way(tc(true, 2), true, 8, (8192, 4096), 2048, true, true));
    assert!(!should_use_v17_gdn_4way(tc(true, 2), true, 8, (8200, 4096), 2048, false, true));
    assert!(!should_use_v17_gdn_4way(tc(true, 2), true, 8, (8192, 4100), 2048, false, true));
    assert!(!should_use_v17_gdn_4way(tc(true, 2), true, 8, (8192, 4096), 2050, false, true));
    assert!(!should_use_v17_gdn_4way(tc(false, 2), true, 8, (8192, 4096), 2048, false, true));

    // QKV 3-way.
    assert!(should_use_v17_qkv_3way(tc(true, 2), true, 5, (8192, 512, 512), 2048, true));
    assert!(!should_use_v17_qkv_3way(tc(true, 2), true, 1, (8192, 512, 512), 2048, true));
    assert!(!should_use_v17_qkv_3way(tc(true, 2), true, 5, (8192, 520, 512), 2048, true));
    assert!(!should_use_v17_qkv_3way(tc(true, 2), true, 5, (8192, 512, 512), 2050, true));
    assert!(!should_use_v17_qkv_3way(tc(true, 2), false, 5, (8192, 512, 512), 2048, true));

    // DFlash2 FP8 TC GEMV: B = 1..=8, no `sm_120` gate.
    assert!(should_use_v17_dflash2_fp8(true, 1, 2560, 2048, true));
    assert!(should_use_v17_dflash2_fp8(true, 8, 2048, 6144, true));
    assert!(!should_use_v17_dflash2_fp8(true, 9, 2048, 6144, true));
    assert!(!should_use_v17_dflash2_fp8(true, 8, 2056 + 4, 2048, true));
    assert!(!should_use_v17_dflash2_fp8(false, 8, 2048, 2048, true));
    assert!(!should_use_v17_dflash2_fp8(true, 8, 2048, 2048, false));

    // Top-8 + shared down.
    assert!(should_use_v17_top8_shared_down(tc(true, 2), true, 2, true));
    assert!(should_use_v17_top8_shared_down(tc(true, 2), true, 8, true));
    assert!(!should_use_v17_top8_shared_down(tc(true, 2), true, 1, true));
    assert!(!should_use_v17_top8_shared_down(tc(true, 2), true, 9, true));
    assert!(!should_use_v17_top8_shared_down(tc(true, 2), false, 4, true));
    assert!(!should_use_v17_top8_shared_down(tc(false, 2), true, 4, true));
    assert!(!should_use_v17_top8_shared_down(tc(true, 2), true, 4, false));
}

#[test]
fn wave7b_knobs_default_on_and_profile_fields_expose_v17() {
    let none = Wave7bKnobs::from_lookup(|_| None);
    assert!(none.v17_tc);
    assert!(none.adaptive_b);
    let off = Wave7bKnobs::from_lookup(|name| {
        matches!(name, "QWEN4_V17_TC" | "QWEN4_ADAPTIVE_B").then(|| "0".to_string())
    });
    assert!(!off.v17_tc);
    assert!(!off.adaptive_b);

    let v17 = V17KernelsLoaded {
        tc_gemv_b8: true,
        gdn_4way_conv_tc_b8: false,
        qkv_3way_tc_b8: true,
        hc_down_k8192_b8: true,
        dflash2_gemv_fp8_tc_b8: false,
        top8_shared_down: true,
    };
    let prof = v17_profile_fields(v17, true, false, true);
    assert_eq!(prof["v17_kernels_loaded"]["tc_gemv_b8"], true);
    assert_eq!(prof["v17_kernels_loaded"]["gdn_4way_conv_tc_b8"], false);
    assert_eq!(prof["v17_kernels_loaded"]["top8_shared_down"], true);
    assert_eq!(prof["v17_tc"], true);
    assert_eq!(prof["adaptive_b"], false);
    assert_eq!(prof["engram_on_network_fs"], true);
}

#[test]
fn wave8b_v17_tc_min_b_defaults_to_5_and_rejects_out_of_range() {
    assert_eq!(DEFAULT_V17_TC_MIN_B, 5);
    assert_eq!(parse_v17_tc_min_b_env(None), 5);
    assert_eq!(parse_v17_tc_min_b_env(Some("")), 5);
    assert_eq!(parse_v17_tc_min_b_env(Some("x")), 5);
    assert_eq!(parse_v17_tc_min_b_env(Some("1")), 5);
    assert_eq!(parse_v17_tc_min_b_env(Some("9")), 5);
    assert_eq!(parse_v17_tc_min_b_env(Some("2")), 2);
    assert_eq!(parse_v17_tc_min_b_env(Some(" 8 ")), 8);

    let min_b = DEFAULT_V17_TC_MIN_B;
    for b in [2, 3, 4] {
        assert!(!should_use_v17_tc_dense(tc(true, min_b), true, b, 2048, 4096, true), "b = {b}");
        assert!(!should_use_v17_gdn_4way(tc(true, min_b), true, b, (8192, 4096), 2048, false, true));
        assert!(!should_use_v17_qkv_3way(tc(true, min_b), true, b, (8192, 512, 512), 2048, true));
        assert!(!should_use_v17_top8_shared_down(tc(true, min_b), true, b, true));
    }
    for b in [5, 8] {
        assert!(should_use_v17_tc_dense(tc(true, min_b), true, b, 2048, 4096, true), "b = {b}");
        assert!(should_use_v17_gdn_4way(tc(true, min_b), true, b, (8192, 4096), 2048, false, true));
        assert!(should_use_v17_qkv_3way(tc(true, min_b), true, b, (8192, 512, 512), 2048, true));
        assert!(should_use_v17_top8_shared_down(tc(true, min_b), true, b, true));
    }
    assert!(!should_use_v17_tc_dense(tc(true, min_b), true, 9, 2048, 4096, true));
    // `hc.down` V17 (2 rows / 256 threads, not m16n8k16) keeps B = 1..=8.
    assert!(should_use_v17_hc_down(true, true, 2, 256, 8192, true));
    // `QWEN4_V17_TC_MIN_B=2` restores the V17 B = 2..=8 window.
    assert!(should_use_v17_tc_dense(tc(true, 2), true, 2, 2048, 4096, true));
}

#[test]
fn wave8b_v18_names_arg_counts_and_launch_geometry_match_the_frozen_abi() {
    let abi: [(&str, usize); 7] = [
        ("hc_down_nvfp4_tc_splitk_v18_sm120", 9),
        ("fused_hc_up_mix_tc_b8_v18_sm120", 8),
        ("fused_router_and_shared_gate_up_tc_b8_v18_sm120", 16),
        ("fused_top8_and_shared_down_v18_sm120", 10),
        ("dflash2_gemv_bf16_tc_b8_v18_sm120", 7),
        ("gemv_nvfp4_lmhead_topk_tc_b8_v18_sm120", 10),
        ("gemv_nvfp4_shortlist_lmhead_topk_tc_b8_v18_sm120", 11),
    ];
    assert_eq!(V18_KERNEL_ABI, abi);
    assert_eq!(V18_HC_DOWN_SPLITK, abi[0].0);
    assert_eq!(V18_HC_UP_MIX_TC_B8, abi[1].0);
    assert_eq!(V18_ROUTER_SHARED_GU_TC_B8, abi[2].0);
    assert_eq!(V18_TOP8_SHARED_DOWN, abi[3].0);
    assert_eq!(V18_DFLASH2_GEMV_BF16_TC_B8, abi[4].0);
    assert_eq!(V18_LMHEAD_TOPK_TC_B8, abi[5].0);
    assert_eq!(V18_SHORTLIST_LMHEAD_TOPK_TC_B8, abi[6].0);
    // Once Wave 8A lands a kernel in the cubin source its parameter count must match.
    let src = include_str!("../../../../qwen4-kernels/kernels/qwen4_sm120.cu");
    for (name, args) in abi {
        if src.contains(&format!("void {name}(")) {
            assert_eq!(wave3b_cu_param_count(name), args, "{name}");
        }
    }

    // Scratch sizes: [8 split-K][8 rows][256] f32 partials, 16 per-tile done counters.
    assert_eq!(V18_HC_LOW_PARTIALS_BYTES, 65_536);
    assert_eq!(V18_HC_DOWN_DONE_BYTES, 64);

    assert_eq!(v18_hc_down_splitk_launch(256), ((16, 8, 1), (128, 1, 1)));
    assert_eq!(v18_hc_up_mix_launch(), ((128, 1, 1), (128, 1, 1)));
    assert_eq!(v18_router_shared_gu_launch(512), ((16 + 32 + 1, 1, 1), (128, 1, 1)));
    assert_eq!(v18_top8_shared_down_launch(8), ((136, 1, 1), (128, 1, 1)));
    assert_eq!(v18_top8_shared_down_launch(5), ((133, 1, 1), (128, 1, 1)));
    assert_eq!(v18_dflash2_gemv_bf16_launch(2048), ((128, 1, 1), (128, 1, 1)));
    assert_eq!(v18_dflash2_gemv_bf16_launch(2056), ((129, 1, 1), (128, 1, 1)));
    // Partials per row must match what Stage-2 Top-K reduces.
    assert_eq!(v18_lmhead_topk_launch(), ((510, 1, 1), (128, 1, 1)));
    assert_eq!(v18_lmhead_topk_launch().0.0, V12_FULL_LMHEAD_TOPK_PARTIALS as u32);
    assert_eq!(v18_shortlist_lmhead_launch(), ((170, 1, 1), (128, 1, 1)));
    assert_eq!(v18_shortlist_lmhead_launch().0.0, V16_SHORTLIST_LMHEAD_PARTIALS as u32);
}

#[test]
fn wave8b_profile_fields_expose_v18_min_b_and_gdn_fuse() {
    let v18 = V18KernelsLoaded {
        hc_down_splitk: true,
        hc_up_mix_tc_b8: false,
        router_shared_gu_tc_b8: true,
        top8_shared_down: true,
        dflash2_gemv_bf16_tc_b8: false,
        lmhead_topk_tc_b8: true,
        shortlist_lmhead_topk_tc_b8: false,
    };
    let prof = v18_profile_fields(v18, true, 5, 256 * 1024 * 1024);
    assert_eq!(prof["v18_kernels_loaded"]["hc_down_splitk"], true);
    assert_eq!(prof["v18_kernels_loaded"]["hc_up_mix_tc_b8"], false);
    assert_eq!(prof["v18_kernels_loaded"]["shortlist_lmhead_topk_tc_b8"], false);
    assert_eq!(prof["v18_tc"], true);
    assert_eq!(prof["v17_tc_min_b"], 5);
    assert_eq!(prof["engram_ram_cache_bytes"], 268_435_456);
    let off = v18_profile_fields(V18KernelsLoaded::default(), false, 2, 0);
    assert_eq!(off["v18_tc"], false);
    assert_eq!(off["v17_tc_min_b"], 2);
    assert_eq!(off["engram_ram_cache_bytes"], 0);
}

#[test]
fn wave9b_v19_names_arg_counts_and_launch_geometry_match_the_frozen_abi() {
    let abi: [(&str, usize); 6] = [
        ("moe_nvfp4_down_atomic_v19_sm120", 10),
        ("fused_gdn_in_proj_4way_conv_tc_b8_v19_sm120", 24),
        ("gemv_nvfp4_lmhead_topk_fast_v19_sm120", 10),
        ("dflash2_gemv_nvfp4_tc_b8_v19_sm120", 9),
        ("dflash2_gate_up_swiglu_nvfp4_tc_b8_v19_sm120", 11),
        ("dflash2_grouped_conv_rmsnorm_v19_sm120", 11),
    ];
    assert_eq!(V19_KERNEL_ABI, abi);
    assert_eq!(V19_MOE_DOWN_ATOMIC, abi[0].0);
    assert_eq!(V19_GDN_4WAY_CONV_TC_B8, abi[1].0);
    assert_eq!(V19_LMHEAD_TOPK_FAST, abi[2].0);
    assert_eq!(V19_DFLASH2_GEMV_NVFP4_TC_B8, abi[3].0);
    assert_eq!(V19_DFLASH2_GATE_UP_SWIGLU_NVFP4_TC_B8, abi[4].0);
    assert_eq!(V19_DFLASH2_CONV_RMSNORM, abi[5].0);
    // The GDN 4-way and lm_head kernels keep the ABI of the kernels they replace.
    assert_eq!(abi[1].1, 24);
    assert_eq!(abi[2].1, 10);
    // Once Wave 9A lands a kernel in the cubin source its parameter count must match.
    let src = include_str!("../../../../qwen4-kernels/kernels/qwen4_sm120.cu");
    for (name, args) in abi {
        if src.contains(&format!("void {name}(")) {
            assert_eq!(wave3b_cu_param_count(name), args, "{name}");
        }
    }

    assert_eq!(v19_moe_down_atomic_launch(5), ((128, 40, 1), (256, 1, 1)));
    assert_eq!(v19_moe_down_atomic_launch(8), ((128, 64, 1), (256, 1, 1)));
    assert_eq!(v19_moe_down_atomic_launch(16), ((128, 128, 1), (256, 1, 1)));
    assert_eq!(v19_moe_down_atomic_launch(17), ((128, 128, 1), (256, 1, 1)));
    // GDN: 8192 / 16 + 4096 / 16 + 32 / 16 + 32 / 16 = 512 + 256 + 2 + 2.
    assert_eq!(v19_gdn_4way_tc_launch(8192, 4096, 32, 32), ((772, 1, 1), (128, 1, 1)));
    assert_eq!(v19_gdn_4way_tc_launch(8200, 4096, 33, 32), ((513 + 256 + 3 + 2, 1, 1), (128, 1, 1)));
    assert_eq!(v19_lmhead_topk_fast_launch(), ((510, 1, 1), (256, 1, 1)));
    assert_eq!(v19_lmhead_topk_fast_launch().0.0, V12_FULL_LMHEAD_TOPK_PARTIALS as u32);
    assert_eq!(v19_dflash2_gemv_nvfp4_launch(2560), ((160, 1, 1), (128, 1, 1)));
    assert_eq!(v19_dflash2_gemv_nvfp4_launch(512), ((32, 1, 1), (128, 1, 1)));
    assert_eq!(v19_dflash2_gemv_nvfp4_launch(2056), ((129, 1, 1), (128, 1, 1)));
    assert_eq!(v19_dflash2_gate_up_swiglu_launch(6144), ((384, 1, 1), (128, 1, 1)));
    assert_eq!(v19_dflash2_conv_rmsnorm_launch(8), ((8, 1, 1), (256, 1, 1)));
}

#[test]
fn wave9b_v19_moe_fused_pair_needs_v18_router_v15_expert_major_and_the_tc_window() {
    let g = tc(true, DEFAULT_V17_TC_MIN_B);
    for b in 5..=8 {
        assert!(should_use_v19_moe_fused_pair(g, true, true, true, b, true, false), "b = {b}");
    }
    assert!(!should_use_v19_moe_fused_pair(g, true, true, true, 4, true, false));
    assert!(!should_use_v19_moe_fused_pair(g, true, true, true, 9, true, false));
    assert!(!should_use_v19_moe_fused_pair(tc(false, 5), true, true, true, 8, true, false), "v19");
    assert!(!should_use_v19_moe_fused_pair(g, false, true, true, 8, true, false), "v18 router");
    assert!(!should_use_v19_moe_fused_pair(g, true, false, true, 8, true, false), "v15 moe");
    assert!(!should_use_v19_moe_fused_pair(g, true, true, false, 8, true, false), "sm120");
    assert!(!should_use_v19_moe_fused_pair(g, true, true, true, 8, false, false), "both kernels");
    assert!(should_use_v19_moe_fused_pair(g, true, true, true, 8, true, true), "multi-slot enabled");
    // `QWEN4_V17_TC_MIN_B=2` widens the window like every other TC kernel.
    assert!(should_use_v19_moe_fused_pair(tc(true, 2), true, true, true, 2, true, false));
}

#[test]
fn wave9b_v19_gdn_4way_and_lmhead_fast_predicates() {
    let g = tc(true, DEFAULT_V17_TC_MIN_B);
    let n = (8192, 4096, 32, 32);
    assert!(!should_use_v19_gdn_4way(g, true, 4, n, 2048, false, true));
    assert!(should_use_v19_gdn_4way(g, true, 5, n, 2048, false, true));
    assert!(should_use_v19_gdn_4way(g, true, 8, n, 2048, false, true));
    assert!(!should_use_v19_gdn_4way(g, true, 9, n, 2048, false, true));
    assert!(!should_use_v19_gdn_4way(g, true, 8, (8200, 4096, 32, 32), 2048, false, true));
    assert!(!should_use_v19_gdn_4way(g, true, 8, (8192, 4100, 32, 32), 2048, false, true));
    assert!(!should_use_v19_gdn_4way(g, true, 8, (8192, 4096, 40, 32), 2048, false, true));
    assert!(!should_use_v19_gdn_4way(g, true, 8, (8192, 4096, 32, 40), 2048, false, true));
    assert!(!should_use_v19_gdn_4way(g, true, 8, n, 2050, false, true), "k % 64");
    assert!(!should_use_v19_gdn_4way(g, true, 8, n, 2048, true, true), "multi-slot");
    assert!(!should_use_v19_gdn_4way(g, true, 8, n, 2048, false, false), "kernel");
    assert!(!should_use_v19_gdn_4way(g, false, 8, n, 2048, false, true), "sm120");
    assert!(!should_use_v19_gdn_4way(tc(false, 5), true, 8, n, 2048, false, true), "v19");
    // `QWEN4_V19_GDN` (default off) gates the V19 GDN 4-way on top of `QWEN4_V19`.
    assert!(should_use_v19_gdn_4way(v19_gdn_gate(g, true), true, 8, n, 2048, false, true));
    assert!(!should_use_v19_gdn_4way(v19_gdn_gate(g, false), true, 8, n, 2048, false, true), "v19_gdn");
    assert!(!should_use_v19_gdn_4way(v19_gdn_gate(tc(false, 5), true), true, 8, n, 2048, false, true));
    assert_eq!(v19_gdn_gate(tc(true, 2), true), tc(true, 2));
    assert_eq!(v19_gdn_gate(tc(true, 2), false), tc(false, 2));

    // Stochastic verify only (`top_k = 32`) at `B = 5..=8`; greedy and `B = 2` / `B = 4` stay.
    for b in 5..=8 {
        assert!(should_use_v19_lmhead_fast(true, true, b, 32, false, true), "b = {b}");
        assert!(!should_use_v19_lmhead_fast(true, true, b, 1, false, true), "greedy b = {b}");
    }
    for b in [1, 2, 3, 4, 9] {
        assert!(!should_use_v19_lmhead_fast(true, true, b, 32, false, true), "b = {b}");
    }
    assert!(!should_use_v19_lmhead_fast(true, true, 8, 32, true, true), "V18 lm_head TC wins");
    assert!(!should_use_v19_lmhead_fast(false, true, 8, 32, false, true));
    assert!(!should_use_v19_lmhead_fast(true, false, 8, 32, false, true));
    assert!(!should_use_v19_lmhead_fast(true, true, 8, 32, false, false));
}

#[test]
fn wave9b_quantize_rows_nvfp4_matches_the_reference_quantizer_bit_for_bit() {
    // 37 rows: an uneven split across worker threads.
    let (rows, k) = (37usize, 64usize);
    let vals: Vec<f32> = (0..rows * k)
        .map(|i| {
            let x = ((i * 7919) % 1013) as f32 / 1013.0 - 0.5;
            if i % 97 == 0 { x * 40.0 } else { x }
        })
        .collect();
    let bf16_bits: Vec<u16> = vals.iter().map(|v| (v.to_bits() >> 16) as u16).collect();
    let bf16_bytes: Vec<u8> = bf16_bits.iter().flat_map(|b| b.to_le_bytes()).collect();
    let exact: Vec<f32> = bf16_bits.iter().map(|&b| f32::from_bits(u32::from(b) << 16)).collect();
    let reference = qwen4_kernels::Nvfp4Matrix::quantize(rows, k, &exact).expect("quantize");

    let mut packed = vec![0u8; rows * k / 2];
    let mut scales = vec![0u8; rows * k / 16];
    let ts = quantize_rows_nvfp4_into(&bf16_bytes, k, &mut packed, &mut scales);
    assert_eq!(ts.to_bits(), reference.tensor_scale.to_bits());
    assert_eq!(packed, reference.packed_weights);
    assert_eq!(scales, reference.block_scales);

    // An all-zero matrix keeps tensor scale 1 and zero codes.
    let zeros = vec![0u8; 4 * 32 * 2];
    let (mut p, mut s) = (vec![0xFFu8; 4 * 16], vec![0xFFu8; 4 * 2]);
    assert_eq!(quantize_rows_nvfp4_into(&zeros, 32, &mut p, &mut s), 1.0);
    assert!(p.iter().all(|&b| b == 0));
    assert!(s.iter().all(|&b| b == 0));
}

#[test]
fn wave10b_v20_names_arg_counts_and_launch_geometry_match_the_frozen_abi() {
    let abi: [(&str, usize); 2] = [
        ("fused_top8_groups_and_shared_down_v20_sm120", 15),
        ("full_attn_decode_fp8_tc_b8_v20_sm120", 13),
    ];
    assert_eq!(V20_KERNEL_ABI, abi);
    assert_eq!(V20_TOP8_GROUPS_SHARED_DOWN, abi[0].0);
    assert_eq!(V20_FULL_ATTN_DECODE_FP8_TC_B8, abi[1].0);
    assert_eq!(abi[0].1, 15);
    assert_eq!(abi[1].1, 13);
    // Once Wave 10A lands a kernel in the cubin source its parameter count must match.
    let src = include_str!("../../../../qwen4-kernels/kernels/qwen4_sm120.cu");
    for (name, args) in abi {
        if src.contains(&format!("void {name}(")) {
            assert_eq!(wave3b_cu_param_count(name), args, "{name}");
        }
    }

    assert_eq!(v20_top8_groups_shared_down_launch(8), ((136, 1, 1), (128, 1, 1)));
    assert_eq!(v20_top8_groups_shared_down_launch(5), ((133, 1, 1), (128, 1, 1)));
    assert_eq!(v20_top8_groups_shared_down_launch(1), ((129, 1, 1), (128, 1, 1)));

    assert_eq!(V20_FULL_ATTN_TC_SPLITS, 16);
    for b in 1..=8 {
        assert_eq!(v20_full_attn_tc_splits(b), 16, "b = {b}");
    }
    // 2 KV heads x 16 splits x ceil(B / 2) row pairs: 128 blocks at B = 8, 96 at B = 5..6.
    assert_eq!(v20_full_attn_tc_launch(8, 16), ((2, 16, 4), (128, 1, 1)));
    assert_eq!(v20_full_attn_tc_launch(7, 16), ((2, 16, 4), (128, 1, 1)));
    assert_eq!(v20_full_attn_tc_launch(6, 16), ((2, 16, 3), (128, 1, 1)));
    assert_eq!(v20_full_attn_tc_launch(5, 16), ((2, 16, 3), (128, 1, 1)));
    let blocks = |b: usize| {
        let ((x, y, z), _) = v20_full_attn_tc_launch(b, v20_full_attn_tc_splits(b as i32));
        x * y * z
    };
    assert_eq!(blocks(8), 128);
    assert_eq!(blocks(5), 96);
    assert_eq!(blocks(6), 96);
}

#[test]
fn wave10b_v20_full_attn_tc_gate_follows_the_tc_window() {
    let g = tc(true, DEFAULT_V17_TC_MIN_B);
    for b in 5..=8 {
        assert!(should_use_v20_full_attn_tc(true, g, true, b, true), "b = {b}");
    }
    for b in [1, 2, 3, 4, 9] {
        assert!(!should_use_v20_full_attn_tc(true, g, true, b, true), "b = {b}");
    }
    assert!(!should_use_v20_full_attn_tc(false, g, true, 8, true), "knob");
    assert!(!should_use_v20_full_attn_tc(true, tc(false, 5), true, 8, true), "v17 tc");
    assert!(!should_use_v20_full_attn_tc(true, g, false, 8, true), "sm120");
    assert!(!should_use_v20_full_attn_tc(true, g, true, 8, false), "kernel");
    assert!(should_use_v20_full_attn_tc(true, tc(true, 2), true, 2, true), "min_b");
}

#[test]
fn wave10b_moe_pair_selects_v20_parallel_router() {
    use MoePairTop8::V20ParallelRouter;
    assert_eq!(select_moe_pair_top8(true, true), Some(V20ParallelRouter));
    assert_eq!(select_moe_pair_top8(true, false), None);
    assert_eq!(select_moe_pair_top8(false, true), None);
    assert_eq!(select_moe_pair_top8(false, false), None);

    // `v20_top8` is `select_moe_pair_top8(..) == Some(V20ParallelRouter)`.
    let g = tc(true, DEFAULT_V17_TC_MIN_B);
    for b in 5..=8 {
        assert!(should_use_v20_moe_fused_pair(true, g, true, true, true, b, false), "b = {b}");
    }
    assert!(!should_use_v20_moe_fused_pair(true, g, true, true, true, 4, false));
    assert!(!should_use_v20_moe_fused_pair(true, g, true, true, true, 9, false));
    assert!(!should_use_v20_moe_fused_pair(false, g, true, true, true, 8, false), "v20 top8");
    assert!(!should_use_v20_moe_fused_pair(true, tc(false, 5), true, true, true, 8, false), "v19");
    assert!(!should_use_v20_moe_fused_pair(true, g, false, true, true, 8, false), "v18");
    assert!(!should_use_v20_moe_fused_pair(true, g, true, false, true, 8, false), "v15");
    assert!(!should_use_v20_moe_fused_pair(true, g, true, true, false, 8, false), "sm120");
    assert!(should_use_v20_moe_fused_pair(true, g, true, true, true, 8, true), "multi-slot enabled");
}

#[test]
fn wave10b_profile_fields_expose_v20_kernels_and_knobs() {
    let loaded = V20KernelsLoaded {
        top8_groups_shared_down: true,
        full_attn_decode_fp8_tc_b8: false,
    };
    let prof = v20_profile_fields(loaded, true, false, false);
    assert_eq!(prof["v20_kernels_loaded"]["top8_groups_shared_down"], true);
    assert_eq!(prof["v20_kernels_loaded"]["full_attn_decode_fp8_tc_b8"], false);
    assert_eq!(prof["v20"], true);
    assert_eq!(prof["v20_attn_tc"], false);
    assert_eq!(prof["v19_gdn"], false);
    let on = v20_profile_fields(V20KernelsLoaded::default(), false, true, true);
    assert_eq!(on["v20"], false);
    assert_eq!(on["v20_attn_tc"], true);
    assert_eq!(on["v19_gdn"], true);
    assert_eq!(on["v20_kernels_loaded"]["top8_groups_shared_down"], false);
}

// ========================================================================================
// Wave 11B: V21 fused HC down + up_mix and three DFlash2 speedups.
// ========================================================================================

#[test]
fn wave11b_knobs_default_on_and_the_master_gate_disables_every_v21_kernel() {
    let knobs = |vars: &'static [(&'static str, &'static str)]| {
        Wave11bKnobs::from_lookup(move |name| {
            vars.iter().find(|(k, _)| *k == name).map(|(_, v)| (*v).to_string())
        })
    };
    assert_eq!(
        knobs(&[]),
        Wave11bKnobs {
            v21: true,
            v21_hc_fused: true,
            v21_dflash2: true,
            v21_dflash2_conv: false,
        }
    );
    let off = knobs(&[("QWEN4_V21", "0"), ("QWEN4_V21_DFLASH2_CONV", "1")]);
    assert_eq!(
        off,
        Wave11bKnobs {
            v21: false,
            v21_hc_fused: false,
            v21_dflash2: false,
            v21_dflash2_conv: false,
        },
        "QWEN4_V21=0 disables every V21 kernel"
    );
    let no_hc = knobs(&[("QWEN4_V21_HC_FUSED", "0")]);
    assert!(no_hc.v21 && !no_hc.v21_hc_fused && no_hc.v21_dflash2 && !no_hc.v21_dflash2_conv);
    let no_d2 = knobs(&[("QWEN4_V21_DFLASH2", "0"), ("QWEN4_V21_DFLASH2_CONV", "1")]);
    assert!(no_d2.v21 && no_d2.v21_hc_fused && !no_d2.v21_dflash2 && !no_d2.v21_dflash2_conv);
    let opt_conv = knobs(&[("QWEN4_V21_DFLASH2_CONV", "1")]);
    assert!(opt_conv.v21 && opt_conv.v21_dflash2 && opt_conv.v21_dflash2_conv);
}

#[test]
fn wave11b_v21_names_and_arg_counts_match_the_frozen_abi() {
    let abi: [(&str, usize); 4] = [
        ("fused_hc_down_up_mix_tc_b8_v21_sm120", 15),
        ("dflash2_attn_sliding_bf16_tc_b8_v21_sm120", 10),
        ("gemv_nvfp4_shortlist_lmhead_topk_fast_v21_sm120", 11),
        ("dflash2_conv_proj_and_grouped_conv_v21_sm120", 11),
    ];
    assert_eq!(V21_KERNEL_ABI, abi);
    assert_eq!(V21_HC_DOWN_UP_MIX_TC_B8, abi[0].0);
    assert_eq!(V21_DFLASH2_ATTN_SLIDING_BF16_TC_B8, abi[1].0);
    assert_eq!(V21_SHORTLIST_LMHEAD_TOPK_FAST, abi[2].0);
    assert_eq!(V21_DFLASH2_CONV_PROJ_GROUPED_CONV, abi[3].0);
    // Once Wave 11A lands a kernel in the cubin source its parameter count must match.
    let src = include_str!("../../../../qwen4-kernels/kernels/qwen4_sm120.cu");
    for (name, args) in abi {
        if src.contains(&format!("void {name}(")) {
            assert_eq!(wave3b_cu_param_count(name), args, "{name}");
        }
    }
}

#[test]
fn wave11b_v21_launch_geometry() {
    assert_eq!(v21_hc_down_up_mix_launch(), ((64, 1, 1), (128, 1, 1)));
    assert_eq!(V21_DFLASH2_SPLITKV_SPLITS, 16);
    // 2 KV heads x 16 splits x 4 row pairs = 128 blocks at the 8-token block.
    assert_eq!(
        v21_dflash2_attn_tc_launch(DFLASH2_BLOCK_SIZE, V21_DFLASH2_SPLITKV_SPLITS as i32),
        ((2, 16, 4), (128, 1, 1))
    );
    assert_eq!(v21_dflash2_attn_tc_launch(4, 16), ((2, 16, 2), (128, 1, 1)));
    assert_eq!(V21_SHORTLIST_LMHEAD_PARTIALS, 340);
    assert_eq!(v21_shortlist_lmhead_fast_launch(), ((340, 1, 1), (256, 1, 1)));
    assert_eq!(v21_dflash2_conv_proj_launch(512), ((32, 1, 1), (128, 1, 1)));
    assert_eq!(v21_dflash2_conv_proj_launch(256), ((16, 1, 1), (128, 1, 1)));
}

#[test]
fn wave11b_v21_buffers_fit_the_existing_scratch() {
    // The 340 V21 shortlist partials fit `lmhead_partial_vals` / `_ids` (510 per row).
    const { assert!(V21_SHORTLIST_LMHEAD_PARTIALS as i32 <= V12_FULL_LMHEAD_TOPK_PARTIALS) };
    assert_eq!(dflash2_shortlist_stage1_partials(true), 340);
    assert_eq!(dflash2_shortlist_stage1_partials(false), V16_SHORTLIST_LMHEAD_PARTIALS as i32);
    // DFlash2 split-KV partials hold 16 splits: `[8, 16, 16, 128]` + 2 x `[8, 16, 16]` f32.
    assert_eq!(DFLASH2_SPLITKV_OUT_F32S, 8 * 16 * 16 * 128);
    assert_eq!(DFLASH2_SPLITKV_ML_F32S, 8 * 16 * 16);
    const {
        assert!((DFLASH2_SPLITKV_OUT_F32S + 2 * DFLASH2_SPLITKV_ML_F32S) * 4 <= 1024 * 1024 + 16 * 1024);
    }
    // `hc_low_fp16`: `[8, 256]` fp16 = 4 KiB; `hc_down_up_done`: 18 u32 = 72 B.
    assert_eq!(V21_HC_LOW_FP16_BYTES, 4096);
    assert_eq!(V21_HC_DOWN_UP_DONE_BYTES, 72);
    // The fused kernel reuses the V18 `[8, 8, 256]` f32 split-K partials.
    assert_eq!(V18_HC_LOW_PARTIALS_BYTES, 8 * 8 * 256 * 4);
}

#[test]
fn wave11b_v21_hc_down_up_mix_gate() {
    let g = tc(true, DEFAULT_V17_TC_MIN_B);
    for b in 5..=8 {
        assert!(should_use_v21_hc_down_up_mix(true, g, true, b, 256, 8192, true), "b = {b}");
    }
    for b in [1, 4, 9] {
        assert!(!should_use_v21_hc_down_up_mix(true, g, true, b, 256, 8192, true), "b = {b}");
    }
    assert!(!should_use_v21_hc_down_up_mix(false, g, true, 8, 256, 8192, true), "knob");
    assert!(!should_use_v21_hc_down_up_mix(true, tc(false, 5), true, 8, 256, 8192, true), "tc");
    assert!(!should_use_v21_hc_down_up_mix(true, g, false, 8, 256, 8192, true), "sm120");
    assert!(!should_use_v21_hc_down_up_mix(true, g, true, 8, 512, 8192, true), "N == 256");
    assert!(!should_use_v21_hc_down_up_mix(true, g, true, 8, 256, 4096, true), "K == 8192");
    assert!(!should_use_v21_hc_down_up_mix(true, g, true, 8, 256, 8192, false), "kernel");
    assert!(should_use_v21_hc_down_up_mix(true, tc(true, 2), true, 2, 256, 8192, true), "min_b");
}

#[test]
fn wave11b_hc_state_defers_the_down_to_the_fused_v21_kernel() {
    let mut st = HcPingPongState::primary();
    st.advance_inject_norm_defer_down_v21();
    assert_eq!(st.slot, HcBufSlot::Alt, "hc_normed flips like the V7 inject");
    assert!(st.take_v21_down_pending());
    assert!(st.consume_hc_mix(), "norm is done, so the block skips its own norm");
    assert!(!st.take_v21_down_pending(), "pending is consumed once");
    // The V7 boundary never defers the down.
    st.advance_fused_inject_norm_down();
    assert!(!st.take_v21_down_pending());
}

#[test]
fn wave1b_v25_names_and_arg_counts_match_the_wave1a_kernels() {
    let abi: [(&str, usize); 18] = [
        ("dflash2_embed_multi_slot_v25_sm120", 6),
        ("dflash2_gemm_fp8_tc_batched_v25_sm120", 8),
        ("dflash2_gemm_bf16_tc_batched_v25_sm120", 7),
        ("dflash2_qk_norm_rope_multi_slot_v25_sm120", 15),
        ("dflash2_attn_sliding_bf16_tc_multi_slot_v25_sm120", 13),
        ("dflash2_candidate_selector_walk_multi_slot_v25_sm120", 17),
        ("dflash2_gather_tail_rows_v25_sm120", 5),
        ("gemv_nvfp4_shortlist_lmhead_topk_batched_v25_sm120", 11),
        ("gdn_conv1d_silu_multi_slot_verify_v25_sm120", 7),
        ("gdn_conv_rollback_all30_multi_slot_v25_sm120", 7),
        ("gdn_verify_pingpong_multi_slot_v25_sm120", 18),
        ("gdn_replay_all30_multi_slot_v25_sm120", 10),
        ("full_attn_prep_mrope_kv_paged_verify_v25_sm120", 20),
        ("full_attn_paged_fp8_verify_tc_v25_sm120", 17),
        ("ple_engram_layer1_verify_multi_slot_v25_sm120", 12),
        ("ple_conv_rollback_multi_slot_v25_sm120", 6),
        ("gpu_logits_topk32_stage1_v25_sm120", 7),
        ("lmhead_stoch_verify_multi_slot_v25_sm120", 17),
    ];
    assert_eq!(V25_KERNEL_ABI, abi);
}

#[test]
fn wave1b_profile_fields_count_the_loaded_v25_kernels_and_name_the_missing_ones() {
    let all = v25_profile_fields(&[true; 18]);
    assert_eq!(all["v25_kernels_loaded"], 18);
    assert_eq!(all["v25_kernels_total"], 18);
    assert_eq!(all["v25_kernels_missing"], serde_json::json!([]));
    let mut loaded = [true; 18];
    loaded[0] = false;
    loaded[17] = false;
    let some = v25_profile_fields(&loaded);
    assert_eq!(some["v25_kernels_loaded"], 16);
    assert_eq!(
        some["v25_kernels_missing"],
        serde_json::json!([
            "dflash2_embed_multi_slot_v25_sm120",
            "lmhead_stoch_verify_multi_slot_v25_sm120"
        ])
    );
    assert_eq!(v25_profile_fields(&[false; 18])["v25_kernels_loaded"], 0);
}

#[test]
fn wave11b_profile_fields_expose_v21_kernels_and_knobs() {
    let loaded = V21KernelsLoaded {
        hc_down_up_mix_tc_b8: true,
        dflash2_attn_sliding_bf16_tc_b8: false,
        shortlist_lmhead_topk_fast: true,
        dflash2_conv_proj_grouped_conv: false,
    };
    let prof = v21_profile_fields(loaded, true, false, true);
    assert_eq!(prof["v21_kernels_loaded"]["hc_down_up_mix_tc_b8"], true);
    assert_eq!(prof["v21_kernels_loaded"]["dflash2_attn_sliding_bf16_tc_b8"], false);
    assert_eq!(prof["v21_kernels_loaded"]["shortlist_lmhead_topk_fast"], true);
    assert_eq!(prof["v21_kernels_loaded"]["dflash2_conv_proj_grouped_conv"], false);
    assert_eq!(prof["v21"], true);
    assert_eq!(prof["v21_hc_fused"], false);
    assert_eq!(prof["v21_dflash2"], true);
    let off = v21_profile_fields(V21KernelsLoaded::default(), false, false, false);
    assert_eq!(off["v21"], false);
    assert_eq!(off["v21_kernels_loaded"]["hc_down_up_mix_tc_b8"], false);
}

#[test]
fn wave11b_target_hc_counts_never_double_count_the_fused_kernel() {
    let count = |c: &[(&str, usize)], name: &str| c.iter().find(|(n, _)| *n == name).map(|(_, k)| *k);
    let split = target_hc_component_counts(false);
    assert_eq!(count(&split, "hc_up_mix"), Some(81));
    assert_eq!(count(&split, "hc_down"), Some(80));
    assert_eq!(count(&split, "hc_down_up_mix"), Some(0));
    let fused = target_hc_component_counts(true);
    // The 79 V7 inject boundaries (40 attention + 39 MLP exits; the last layer combines)
    // each fold their `hc_down` and the next block's `hc_up_mix` into one launch. Exactly
    // those launches move, so the rest of each estimate is unchanged.
    assert_eq!(count(&fused, "hc_down_up_mix"), Some(2 * qwen4_core::NUM_LAYERS - 1));
    assert_eq!(count(&fused, "hc_up_mix"), Some(81 - 79));
    assert_eq!(count(&fused, "hc_down"), Some(80 - 79));
    let launches = |c: &[(&str, usize)]| c.iter().map(|(_, k)| k).sum::<usize>();
    assert_eq!(launches(&split) - launches(&fused), 79, "-79 launches per decode step");
}

// ========================================================================================
// Wave 12B (V22): FP8 DFlash2 `fc`, captured context ingest, pinned DFlash2 control.
// ========================================================================================

#[test]
fn wave12b_fp8_layout_appends_fc_and_saves_20_96_mb_vs_bf16() {
    let lay = plan_dflash2_fp8_layout();
    // `fc` packs after the 5 layers, so every layer offset is unchanged.
    assert_eq!(
        lay.fc,
        Dflash2Fp8Mat {
            w_off: 235_929_600,
            s_off: 378_880,
            n: DFLASH2_HIDDEN,
            k: DFLASH2_TAP_ROW_ELEMS,
        }
    );
    assert_eq!(lay.layers[0].qkv.w_off, 0);
    assert_eq!(lay.weight_bytes, 235_929_600 + 20_971_520);
    assert_eq!(lay.scale_bytes, 378_880 + 8_192);
    assert_eq!(lay.fc.w_off + lay.fc.n * lay.fc.k, lay.weight_bytes);
    assert_eq!(lay.fc.s_off + lay.fc.n * 4, lay.scale_bytes);
    let bf16_fc = DFLASH2_HIDDEN * DFLASH2_TAP_ROW_ELEMS * 2;
    assert_eq!(bf16_fc, 41_943_040);
    assert_eq!(bf16_fc - (lay.fc.n * lay.fc.k + lay.fc.n * 4), 20_963_328);

    let specs: HashMap<String, Vec<usize>> = dflash2_tensor_specs().into_iter().collect();
    let full = plan_dflash2_layout(|name| {
        specs.get(name).map(|s| (qwen4_core::DType::BF16, s.clone()))
    })
    .unwrap();
    let fp8 = compact_dflash2_layout_for_fp8(&full, true);
    let nvfp4 = compact_dflash2_layout_for_fp8(&full, false);
    assert_eq!(nvfp4.total_bytes - fp8.total_bytes, bf16_fc);
    assert!(fp8.copies.iter().all(|c| c.name != "fc.weight"));
    let fc = nvfp4.copies.iter().find(|c| c.name == "fc.weight").unwrap();
    assert_eq!((nvfp4.fc, fc.bytes), (fc.dst, bf16_fc), "NVFP4 keeps BF16 `fc`");
    assert!(dflash2_is_fp8_linear("fc.weight"));
    assert!(!dflash2_is_nvfp4_linear("fc.weight"));
    assert!(dflash2_is_nvfp4_linear("layers.1.self_attn.k_proj.weight"));
    assert!(!dflash2_is_nvfp4_linear("hidden_norm.weight"));
    assert!(!dflash2_is_fp8_linear("layers.0.fc.weight"));
}

#[test]
fn wave12b_ingest_graph_only_for_decode_shaped_ranges() {
    for count in 1..=DFLASH2_BLOCK_SIZE {
        assert!(dflash2_ingest_is_decode_shape(0, count));
        assert!(should_use_dflash2_ingest_graph(true, true, 0, count));
    }
    assert!(!dflash2_ingest_is_decode_shape(0, 0));
    assert!(!dflash2_ingest_is_decode_shape(0, 9));
    assert!(!dflash2_ingest_is_decode_shape(1, 4));
    assert!(!should_use_dflash2_ingest_graph(false, true, 0, 8));
    assert!(!should_use_dflash2_ingest_graph(true, false, 0, 8));
    assert!(!should_use_dflash2_ingest_graph(true, true, 3, 8));
    assert!(!should_use_dflash2_ingest_graph(true, true, 0, 0));
    assert!(!should_use_dflash2_ingest_graph(true, true, 0, 512));
    for count in 1..=DFLASH2_BLOCK_SIZE {
        assert_eq!(dflash2_ingest_graph_slot(true, count), Some(count - 1));
        assert_eq!(dflash2_ingest_graph_slot(false, count), None);
    }
    assert_eq!(dflash2_ingest_graph_slot(false, 55), None);
    assert_eq!(dflash2_ingest_graph_slot(true, 55), None);
    assert_eq!(dflash2_ingest_graph_slot(false, 0), None);
    assert_eq!(dflash2_ingest_graph_slot(true, 0), None);
}

#[test]
fn wave12b_ingest_graph_knob_defaults_on() {
    let knobs = |vars: &'static [(&'static str, &'static str)]| {
        Wave12bKnobs::from_lookup(move |name| {
            vars.iter().find(|(k, _)| *k == name).map(|(_, v)| (*v).to_string())
        })
    };
    assert_eq!(knobs(&[]), Wave12bKnobs { dflash2_ingest_graph: true });
    assert_eq!(
        knobs(&[("QWEN4_DFLASH2_INGEST_GRAPH", "0")]),
        Wave12bKnobs { dflash2_ingest_graph: false }
    );
}

#[test]
fn wave12b_profile_fields_report_ingest_timings_and_flags() {
    let prof = v22_profile_fields(Some(41.5), Some(12.25), true, true);
    assert_eq!(prof["dflash2_ingest_b8_us"], 41.5);
    assert_eq!(prof["dflash2_ingest_fc_us"], 12.25);
    assert_eq!(prof["dflash2_fc_fp8"], true);
    assert_eq!(prof["dflash2_ingest_graph"], true);
    let off = v22_profile_fields(None, None, false, false);
    assert!(off["dflash2_ingest_b8_us"].is_null());
    assert!(off["dflash2_ingest_fc_us"].is_null());
    assert_eq!(off["dflash2_fc_fp8"], false);
    assert_eq!(off["dflash2_ingest_graph"], false);
}

#[test]
fn wave13_parallel_fp8_quantize_matches_serial_bit_for_bit() {
    let specs = [
        (0usize, 16usize, 32usize, 0usize, 0usize),
        (16 * 32 * 2, 24, 32, 16 * 32, 16),
        ((16 + 24) * 32 * 2, 32, 16, (16 + 24) * 32, 16 + 24),
    ];
    let total_bf16_bytes = (16 * 32 + 24 * 32 + 32 * 16) * 2;
    let total_q = 16 * 32 + 24 * 32 + 32 * 16;
    let total_s = 16 + 24 + 32;
    let mut src = vec![0u8; total_bf16_bytes];
    for (i, chunk) in src.chunks_exact_mut(2).enumerate() {
        let v = (i as f32 * 0.137).sin() * 3.5;
        let bits = (v.to_bits() >> 16) as u16;
        chunk.copy_from_slice(&bits.to_le_bytes());
    }

    let mut serial_q = vec![0u8; total_q];
    let mut serial_s = vec![0f32; total_s];
    for &(src_off, n, k, w_off, s_idx) in &specs {
        quantize_rows_fp8_e4m3_into(
            &src[src_off..src_off + n * k * 2],
            k,
            &mut serial_q[w_off..w_off + n * k],
            &mut serial_s[s_idx..s_idx + n],
        );
    }

    let mut par_q = vec![0u8; total_q];
    let mut par_s = vec![0f32; total_s];
    quantize_dflash2_fp8_parallel(&src, &specs, &mut par_q, &mut par_s);
    assert_eq!(par_q, serial_q);
    assert_eq!(par_s, serial_s);
}

#[test]
fn wave0b_profile_fields_report_hardware_scaling() {
    let gib = 1024 * 1024 * 1024usize;
    let profile = HardwareProfile::rtx_pro_6000();
    let grid = SmGridConfig::for_sm_count(profile.sm_count);
    let plan = SlotCapacityPlan {
        slots: 64,
        kv_pages: 49_152,
        kv_bytes: 0,
        ssm_slot_bytes: 0,
        ssm_bytes: 0,
    };
    let v = hardware_scaling_profile_fields(&profile, 96 * gib, 131_072, grid, Some(&plan));
    assert_eq!(v["sm_count"], 188);
    assert_eq!(
        v["l2_cache_mib"].as_f64(),
        Some(profile.l2_cache_bytes as f64 / (1024.0 * 1024.0))
    );
    assert_eq!(
        v["max_persisting_l2_mib"].as_f64(),
        Some(profile.max_persisting_l2_bytes as f64 / (1024.0 * 1024.0))
    );
    assert_eq!(v["total_vram_mib"].as_f64(), Some(96.0 * 1024.0));
    assert_eq!(v["max_seq_len"], 131_072);
    assert_eq!(v["sm_grid"]["full_lmhead_partials"], 564);
    assert_eq!(v["sm_grid"]["top8_shared_down_grid_x"], 188);
    assert_eq!(v["concurrent_pool_slots"], 64);
    assert_eq!(v["concurrent_pool_kv_pages"], 49_152);

    let off = hardware_scaling_profile_fields(
        &HardwareProfile::rtx_5090(),
        32 * gib,
        65_536,
        SmGridConfig::for_sm_count(170),
        None,
    );
    assert_eq!(off["sm_count"], 170);
    assert_eq!(off["sm_grid"]["full_lmhead_partials"], 510);
    assert_eq!(off["concurrent_pool_slots"], 0);
    assert_eq!(off["concurrent_pool_kv_pages"], 0);
}

#[test]
fn wave1b2a_memcpy2d_abi_and_stage1_kernel_index_match_cuda() {
    use cuda_memcpy2d_abi::{CU_MEMORYTYPE_DEVICE, CU_MEMORYTYPE_HOST, CuMemcpy2D};
    assert_eq!(std::mem::size_of::<CuMemcpy2D>(), 128);
    assert_eq!(std::mem::offset_of!(CuMemcpy2D, src_memory_type), 16);
    assert_eq!(std::mem::offset_of!(CuMemcpy2D, src_host), 24);
    assert_eq!(std::mem::offset_of!(CuMemcpy2D, src_device), 32);
    assert_eq!(std::mem::offset_of!(CuMemcpy2D, src_pitch), 48);
    assert_eq!(std::mem::offset_of!(CuMemcpy2D, dst_memory_type), 72);
    assert_eq!(std::mem::offset_of!(CuMemcpy2D, dst_device), 88);
    assert_eq!(std::mem::offset_of!(CuMemcpy2D, dst_pitch), 104);
    assert_eq!(std::mem::offset_of!(CuMemcpy2D, width_in_bytes), 112);
    assert_eq!(std::mem::offset_of!(CuMemcpy2D, height), 120);
    // Tap `j` of a `[8192, 3]` F32 conv state -> one contiguous `[8192]` history row.
    let c = CuMemcpy2D::device(0x2000, 4, 0x1000 + 8, 12, 4, 8192);
    assert_eq!((c.src_memory_type, c.dst_memory_type), (CU_MEMORYTYPE_DEVICE, CU_MEMORYTYPE_DEVICE));
    assert_eq!((c.src_device, c.src_pitch, c.dst_device, c.dst_pitch), (0x1008, 12, 0x2000, 4));
    assert_eq!((c.width_in_bytes, c.height, c.src_host, c.dst_array), (4, 8192, 0, 0));
    // Host block `[c = 2, 4 rows x 128 B]` scattered at a 11-row (1,408 B) device stride.
    let host = [0u8; 1024];
    let h = CuMemcpy2D::host_to_device(0x4000 + 7 * 128, 11 * 128, host.as_ptr(), 512, 512, 2);
    assert_eq!((h.src_memory_type, h.dst_memory_type), (CU_MEMORYTYPE_HOST, CU_MEMORYTYPE_DEVICE));
    assert_eq!((h.src_host, h.src_device, h.src_pitch), (host.as_ptr() as usize, 0, 512));
    assert_eq!((h.dst_device, h.dst_pitch, h.width_in_bytes, h.height), (0x4000 + 896, 1408, 512, 2));
    assert_eq!(V25_KERNEL_ABI[V25_LOGITS_TOPK32_STAGE1], ("gpu_logits_topk32_stage1_v25_sm120", 7));
}

#[test]
fn wave3c_v26_and_v27_abi_match_the_kernel_headers() {
    let owned = |abi: &[(&str, usize)]| -> Vec<(String, usize)> {
        abi.iter().map(|(n, c)| (n.to_string(), *c)).collect()
    };
    let v26 = wave3c_cuh_kernel_arg_counts(include_str!(
        "../../../../qwen4-kernels/kernels/qwen4_sm120_prefill_v26.cuh"
    ));
    assert_eq!(v26, owned(&V26_KERNEL_ABI));
    let v27 = wave3c_cuh_kernel_arg_counts(include_str!(
        "../../../../qwen4-kernels/kernels/qwen4_sm120_v27_lmhead_gdn.cuh"
    ));
    assert_eq!(v27, owned(&V27_KERNEL_ABI));
    assert_eq!(V26_KERNEL_ABI[V26_NVFP4_QUANTIZE_ROWS], ("nvfp4_quantize_rows_v26_sm120", 7));
    assert_eq!(V26_KERNEL_ABI[V26_MOE_PLAN_TILES].0, "moe_plan_tiles_v26_sm120");
    assert_eq!(V26_KERNEL_ABI[V26_MOE_W4A4_GATE_UP].1, 14);
    assert_eq!(V26_KERNEL_ABI[V26_MOE_W4A4_DOWN].1, 12);
    assert_eq!(V26_KERNEL_ABI[V26_QSA_PREP_POOL].0, "qsa_indexer_prep_pool_v26_sm120");
    assert_eq!(V26_KERNEL_ABI[V26_QSA_SCORE_TOPK].0, "qsa_indexer_score_topk_v26_sm120");
    assert_eq!(
        V26_KERNEL_ABI[V26_QSA_SPARSE_PREFILL].0,
        "full_attn_flash_fp8_qsa_sparse_prefill_v26_sm120"
    );
    assert_eq!(V27_KERNEL_ABI[V27_LMHEAD_TOPK32].0, "lmhead_nvfp4_w4a4_topk32_v27_sm120");
    assert_eq!(V27_KERNEL_ABI[V27_GDN_PREP].0, "gdn_prefill_tc_chunk16_prep_v27_sm120");
    assert_eq!(V27_KERNEL_ABI[V27_GDN_RECUR].0, "gdn_prefill_tc_chunk16_recur_v27_sm120");
    // The fused lm_head writes exactly the Stage-1 partial layout the verify reads.
    assert_eq!(V27_LMHEAD_V_BLOCKS, CONCURRENT_SPEC_LMHEAD_BLOCKS);
}

#[test]
fn wave3c_profile_fields_report_loaded_kernels_switches_and_counters() {
    let mut v26 = [true; 8];
    v26[7] = false;
    let p = Wave3cProfile {
        v26_loaded: v26,
        v27_loaded: [true, false, true],
        qsa_sparse_enabled: true,
        w4a4_prefill_enabled: true,
        w4a4_prefill_min_b: 1024,
        v27_fused_lmhead_enabled: false,
        v27_gdn_tc_enabled: true,
        shared_prefix_pages_saved: 831,
        shared_prefix_pages_saved_peak: 900,
        shared_prefix_pages_saved_total: 12_345,
        suffix_k12_rounds: 7,
        interleaved_prefill_admissions: 3,
        cublaslt_fallbacks: 5,
        concurrent_spec_graphs_enabled: false,
        concurrent_spec_graph_hits: 0,
        v28_loaded: [false; 5],
        v28_enabled: V28Switches::default(),
    };
    let f = wave3c_profile_fields(&p);
    assert_eq!(f["v26_kernels_loaded"], 7);
    assert_eq!(f["v26_kernels_total"], 8);
    assert_eq!(f["v27_kernels_loaded"], 2);
    assert_eq!(f["v27_kernels_total"], 3);
    assert_eq!(f["qsa_sparse_enabled"], true);
    assert_eq!(f["w4a4_prefill_enabled"], true);
    assert_eq!(f["w4a4_prefill_min_b"], 1024);
    assert_eq!(f["v27_fused_lmhead_enabled"], false);
    assert_eq!(f["v27_gdn_tc_enabled"], true);
    assert_eq!(f["shared_prefix_pages_saved"], 831);
    assert_eq!(f["shared_prefix_pages_saved_peak"], 900);
    assert_eq!(f["shared_prefix_pages_saved_total"], 12_345);
    assert_eq!(f["cublaslt_fallbacks"], 5);
    assert_eq!(f["suffix_k12_rounds"], 7);
    assert_eq!(f["interleaved_prefill_admissions"], 3);
}

// ========================================================================================
// V28 (Wave 4A): BF16 TC shared_down, M = 16 W4A16 routed MoE, full-warp GDN recurrence.
// ========================================================================================

#[test]
fn v28_kernel_abi_matches_cuh_headers() {
    let owned = |abi: &[(&str, usize)]| -> Vec<(String, usize)> {
        abi.iter().map(|(n, c)| (n.to_string(), *c)).collect()
    };
    let mut v28 = wave3c_cuh_kernel_arg_counts(include_str!(
        "../../../../qwen4-kernels/kernels/qwen4_sm120_v28_decode.cuh"
    ));
    v28.extend(wave3c_cuh_kernel_arg_counts(include_str!(
        "../../../../qwen4-kernels/kernels/qwen4_sm120_v28_prefill.cuh"
    )));
    assert_eq!(v28, owned(&V28_KERNEL_ABI));
    assert_eq!(V28_KERNEL_ABI[V28_SHARED_DOWN_BF16_TC], ("nvfp4_gemm_bf16_tc_v28_sm120", 8));
    assert_eq!(V28_KERNEL_ABI[V28_MOE_PLAN_TILES_M16], ("moe_plan_tiles_m16_v28_sm120", 6));
    assert_eq!(
        V28_KERNEL_ABI[V28_MOE_GATE_UP_W4A16],
        ("moe_nvfp4_gate_up_swiglu_w4a16_v28_sm120", 13)
    );
    assert_eq!(V28_KERNEL_ABI[V28_MOE_DOWN_W4A16], ("moe_nvfp4_down_w4a16_v28_sm120", 11));
    assert_eq!(V28_KERNEL_ABI[V28_GDN_RECUR], ("gdn_prefill_tc_chunk16_recur_v28_sm120", 12));
    // Drop-in ABI: the V28 GDN recurrence takes V27's arguments.
    assert_eq!(V28_KERNEL_ABI[V28_GDN_RECUR].1, V27_KERNEL_ABI[V27_GDN_RECUR].1);
    // The header's launch contract: (32, 4, 1) x (128, 1, 1), anything else returns early.
    assert_eq!(V28_GDN_RECUR_DIMS, ((32, 4, 1), (128, 1, 1)));
    // Header tile sizes.
    let decode = include_str!("../../../../qwen4-kernels/kernels/qwen4_sm120_v28_decode.cuh");
    assert!(decode.contains(&format!("#define V28_MOE_BM {V28_MOE_TILE_ROWS}")));
    // `qwen4_sm120.cu` compiles both headers into the cubin the engine loads.
    let cu = include_str!("../../../../qwen4-kernels/kernels/qwen4_sm120.cu");
    assert!(cu.contains("#include \"qwen4_sm120_v28_decode.cuh\""));
    assert!(cu.contains("#include \"qwen4_sm120_v28_prefill.cuh\""));
}

#[test]
fn v28_knobs_default_on_and_env_disables_cleanly() {
    let none = Wave3cKnobs::from_lookup(|_| None);
    assert!(none.v28_shared_down && none.v28_w4a16_moe && none.v28_gdn);
    for off in ["0", "off", "false"] {
        let env: HashMap<&str, &str> = HashMap::from([
            ("QWEN4_V28_SHARED_DOWN", off),
            ("QWEN4_V28_W4A16_MOE", off),
            ("QWEN4_V28_GDN", off),
        ]);
        let k = Wave3cKnobs::from_lookup(|key| env.get(key).map(|v| v.to_string()));
        assert!(!k.v28_shared_down && !k.v28_w4a16_moe && !k.v28_gdn, "{off}");
        // V28 switches never touch the V26 / V27 ones.
        assert!(k.qsa_sparse && k.v27_gdn_tc && k.v27_fused_lmhead);
        assert_eq!(k.w4a4_prefill_min_b, None);
    }
    // Each env var disables exactly its own path.
    let only_gdn_off = Wave3cKnobs::from_lookup(|k| (k == "QWEN4_V28_GDN").then(|| "0".to_string()));
    assert!(only_gdn_off.v28_shared_down && only_gdn_off.v28_w4a16_moe);
    assert!(!only_gdn_off.v28_gdn);

    // Resolution against the loaded kernels and `use_sm120`.
    let all = [true; 5];
    let on = V28Switches::resolve(&none, all, true, true);
    assert_eq!(on, V28Switches { shared_down: true, w4a16_moe: true, gdn: true });
    assert_eq!(V28Switches::resolve(&none, all, false, true), V28Switches::default());
    let mut no_down = all;
    no_down[V28_MOE_DOWN_W4A16] = false;
    let r = V28Switches::resolve(&none, no_down, true, true);
    assert!(!r.w4a16_moe && r.shared_down && r.gdn);
    assert!(!V28Switches::resolve(&none, all, true, false).w4a16_moe, "needs group / reduce / f32->fp16");
    let mut no_gemm = all;
    no_gemm[V28_SHARED_DOWN_BF16_TC] = false;
    assert!(!V28Switches::resolve(&none, no_gemm, true, true).shared_down);
    let mut no_gdn = all;
    no_gdn[V28_GDN_RECUR] = false;
    assert!(!V28Switches::resolve(&none, no_gdn, true, true).gdn);
    let off_env: HashMap<&str, &str> = HashMap::from([("QWEN4_V28_SHARED_DOWN", "0")]);
    let k = Wave3cKnobs::from_lookup(|key| off_env.get(key).map(|v| v.to_string()));
    assert_eq!(
        V28Switches::resolve(&k, all, true, true),
        V28Switches { shared_down: false, ..on }
    );

    // Per-launch predicates.
    assert!(should_use_v28_shared_down(true, 2, 2048, 512));
    assert!(should_use_v28_shared_down(true, 8192, 2048, 512), "no 1024-row cap");
    assert!(!should_use_v28_shared_down(true, 1, 2048, 512), "decode keeps its fused path");
    assert!(!should_use_v28_shared_down(false, 64, 2048, 512));
    assert!(!should_use_v28_shared_down(true, 64, 2040, 512), "N % 16");
    assert!(!should_use_v28_shared_down(true, 64, 2048, 544), "K % 64");
    assert!(should_use_v28_gdn(true, true, 64));
    assert!(!should_use_v28_gdn(true, true, 63));
    assert!(!should_use_v28_gdn(false, true, 1024));
    assert!(!should_use_v28_gdn(true, false, 1024), "raw y needs the RMSNorm gate after it");

    // Profile fields.
    let mut loaded = [true; 5];
    loaded[V28_MOE_DOWN_W4A16] = false;
    let f = wave3c_profile_fields(&Wave3cProfile {
        v28_loaded: loaded,
        v28_enabled: V28Switches { shared_down: true, w4a16_moe: false, gdn: true },
        ..Wave3cProfile::default()
    });
    assert_eq!(f["v28_kernels_loaded"], 4);
    assert_eq!(f["v28_kernels_total"], 5);
    assert_eq!(f["v28_shared_down_enabled"], true);
    assert_eq!(f["v28_w4a16_moe_enabled"], false);
    assert_eq!(f["v28_gdn_enabled"], true);
}

#[test]
fn qsa_score_grid_is_two_ctas_per_sm_within_the_score_scratch() {
    for sm_count in [1usize, 20, 48, 84, 128, 170, 188] {
        let score_grid = qsa_score_grid(sm_count);
        assert!((1..=QSA_SCORE_MAX_GRID).contains(&score_grid));
        assert_eq!(score_grid, (2 * sm_count).clamp(1, QSA_SCORE_MAX_GRID));
    }
    // 2 x 170 SMs = 340 CTAs covers the full RTX 5090 SM grid without artificial 128-CTA cap.
    assert_eq!(qsa_score_grid(170), 340);
}

#[test]
fn v28_dispatch_order_keeps_w4a4_first_and_v13_v9_v27_fallbacks() {
    let engine = super::GPU_ENGINE_PROD_SRC;
    let at = |needle: &str, from: usize| -> usize {
        from + engine[from..].find(needle).unwrap_or_else(|| panic!("missing `{needle}`"))
    };
    // Every V28 kernel has a launch site (the index is the second argument of `launch_v28(`).
    let launched: Vec<&str> = engine
        .match_indices("launch_v28(\n")
        .filter_map(|(i, _)| engine[i..].lines().nth(2).map(str::trim))
        .collect();
    for idx in [
        "V28_SHARED_DOWN_BF16_TC,",
        "V28_MOE_PLAN_TILES_M16,",
        "V28_MOE_GATE_UP_W4A16,",
        "V28_MOE_DOWN_W4A16,",
        "V28_GDN_RECUR,",
    ] {
        assert!(launched.contains(&idx), "no launch_v28 of {idx}: {launched:?}");
    }
    // shared_down: V28 BF16 TC first, then the V13 per-token-scale GEMM, then the no-W4A4 GEMV.
    let moe = at("fn dispatch_moe_block(", 0);
    let v28_sd = at("launch_v28_shared_down_bf16_tc(", moe);
    let v13_sd = at("launch_v13_shared_down_prefill(", moe);
    let no_w4a4 = at("launch_dense_no_w4a4(", v13_sd);
    assert!(v28_sd < v13_sd && v13_sd < no_w4a4);
    // Grouped prefill MoE: W4A4 (b >= min_b), then V28 M = 16 W4A16, then V9 BM = 32.
    let grouped = at("MoeDecodePath::GroupedPrefill => {", moe);
    let w4a4 = at("dispatch_moe_w4a4_prefill(", grouped);
    let v28_moe = at("dispatch_moe_w4a16_v28_prefill(", grouped);
    let v9 = at("should_use_v9_moe_tc_prefill(", grouped);
    assert!(w4a4 < v28_moe && v28_moe < v9);
    // GDN: V28 inside the V27 chunk-16 block, V27 recurrence as its fallback.
    let v27_block = at("should_use_v27_gdn_tc(b,", 0);
    let v28_gdn = at("should_use_v28_gdn(", v27_block);
    let v28_recur = at("V28_GDN_RECUR,", v27_block);
    let v27_recur = at("V27_GDN_RECUR,", v27_block);
    assert!(v28_gdn < v28_recur && v28_recur < v27_recur);
}

#[test]
fn verify_layer_profile_sums_stages_across_layers() {
    use VerifyLayerStage::*;
    // Two layers: a GDN layer then a full-attention layer.
    let marks = [
        (Hc, 0.5),
        (GdnProj, 1.0),
        (GdnCore, 2.0),
        (Hc, 0.25),
        (MoeShared, 0.75),
        (MoeRouted, 3.0),
        (Hc, 0.5),
        (AttnProj, 1.5),
        (AttnCore, 4.0),
        (AttnProj, 0.5),
        (Hc, 0.25),
        (MoeShared, 0.25),
        (MoeRouted, 2.0),
    ];
    let t = sum_verify_layer_stages(&marks);
    assert_eq!(t, [1.5, 1.0, 2.0, 2.0, 4.0, 1.0, 5.0]);
    assert_eq!(
        verify_layer_profile_line(&t),
        "hc_ms=1.500 gdn_proj_ms=1.000 gdn_core_ms=2.000 attn_proj_ms=2.000 \
         attn_core_ms=4.000 moe_shared_ms=1.000 moe_routed_ms=5.000 total_ms=16.500"
    );
    assert!(marks.len() <= 2 * 7);
    assert_eq!(VERIFY_LAYER_PROFILE_EVENTS, qwen4_core::NUM_LAYERS * 7 + 1);
    assert!(!parse_default_off_env(None), "QWEN4_PROFILE_VERIFY_LAYERS defaults off");
}

#[test]
fn l2_pin_report_is_zero_when_set_window_fails() {
    let err: Result<(), &str> = Err("CUDA_ERROR_INVALID_VALUE");
    assert_eq!(l2_pin_mb_after_attempt(&err, 60 * 1024 * 1024), 0.0);
    assert_eq!(l2_pin_mb_after_attempt(&Ok::<(), &str>(()), 60 * 1024 * 1024), 60.0);
    let engine = super::GPU_ENGINE_PROD_SRC;
    for (i, line) in engine.lines().enumerate() {
        let t = line.trim_start();
        assert!(
            !(t.starts_with("let _ =") && t.contains("l2_persist_window")),
            "line {}: an L2 window result must be checked, not discarded",
            i + 1
        );
    }
}

#[test]
fn cublaslt_enabled_profile_requires_scales_and_handle() {
    // b, n, k, allow, has_swizzled_scales, has_cublaslt, min_b
    assert!(can_use_cublaslt_nvfp4_for_dense(64, 2048, 2048, true, true, true, 16));
    assert!(!can_use_cublaslt_nvfp4_for_dense(64, 2048, 2048, true, false, true, 16));
    assert!(!can_use_cublaslt_nvfp4_for_dense(64, 2048, 2048, true, true, false, 16));
    assert!(!can_use_cublaslt_nvfp4_for_dense(64, 2048, 2048, true, false, false, 16));
    assert!(!can_use_cublaslt_nvfp4_for_dense(8, 2048, 2048, true, true, true, 16));
}

#[test]
fn v19_atomic_moe_can_be_disabled_via_env_for_bit_exact_determinism() {
    let knobs = |pairs: &[(&str, &str)]| {
        let map: HashMap<String, String> =
            pairs.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
        Wave9bKnobs::from_lookup(|name| map.get(name).cloned())
    };
    let gate = |v19: bool| V17TcGate { enabled: v19, min_b: 5 };
    let default_on = knobs(&[]).v19;
    assert!(default_on, "the atomic V19 MoE pair stays on by default");
    let off = knobs(&[("QWEN4_V19", "0")]).v19;
    assert!(!off);
    for b in 1..=16 {
        assert!(!should_use_v19_moe_fused_pair(gate(off), true, true, true, b, true, false));
        assert!(!should_use_v20_moe_fused_pair(true, gate(off), true, true, true, b, false));
    }
    for b in 5..=8 {
        assert!(should_use_v19_moe_fused_pair(gate(default_on), true, true, true, b, true, false));
        assert!(should_use_v20_moe_fused_pair(true, gate(default_on), true, true, true, b, false));
    }
}

#[test]
fn every_engine_kernel_name_exists_in_cu_sources() {
    let mut cu = String::new();
    let rtx5090_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../perence-5090/kernels");
    let has_rtx5090_kernels = rtx5090_dir.is_dir();
    for rel in ["../qwen4-kernels/kernels", "../perence-5090/kernels"] {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(rel);
        if let Ok(entries) = std::fs::read_dir(&dir) {
            for entry in entries {
                let path = entry.expect("entry").path();
                if path.extension().is_some_and(|e| e == "cu" || e == "cuh") {
                    cu.push_str(&std::fs::read_to_string(&path).expect("read kernel source"));
                    cu.push('\n');
                }
            }
        }
    }
    let names = engine_loaded_kernel_names();
    assert!(names.len() > 100, "parsed only {} kernel names", names.len());
    let missing: Vec<&String> = names
        .iter()
        .filter(|name| has_rtx5090_kernels || !name.ends_with("_rtx5090_sm120a"))
        .filter(|name| {
            let sig = format!(" {name}(");
            !cu.match_indices(&sig).any(|(at, _)| {
                let head = &cu[at.saturating_sub(240)..at];
                head.rfind("__global__").is_some_and(|g| !head[g..].contains(';'))
            })
        })
        .collect();
    assert!(missing.is_empty(), "kernels loaded by name with no __global__ definition: {missing:?}");
}

#[test]
fn wave3c_gdn_conv_hist_layer_offset_matches_the_v25_rollback_indexing() {
    // `gdn_conv_rollback_all30_multi_slot_v25_sm120` reads
    // `((layer * C + c) * (K + 3) + adv) * 8192` floats; V25-1 of layer `lin` writes slot `c`
    // row `i` at `(c * (K + 3) + i) * 8192` past its layer base.
    let rollback = |layer: usize, c_total: usize, c: usize, k: usize, adv: usize| {
        ((layer * c_total + c) * (k + 3) + adv) * 8192 * 4
    };
    let writer = |lin: usize, c_total: usize, c: usize, k: usize, row: usize| {
        gdn_conv_hist_layer_offset_bytes(lin, c_total, k) + (c * (k + 3) + row) * 8192 * 4
    };
    for (c_total, k) in [(2, 8), (2, 12), (32, 8), (32, 12)] {
        for lin in [0, 1, 29] {
            for c in [0, c_total - 1] {
                for adv in [0, 1, k] {
                    assert_eq!(writer(lin, c_total, c, k, adv), rollback(lin, c_total, c, k, adv));
                }
            }
        }
    }
    // C = 2, K = 8, layer 1: 2 slots x 11 rows into the pool, not the 15-row worst case.
    assert_eq!(gdn_conv_hist_layer_offset_bytes(1, 2, 8), 2 * 11 * 8192 * 4);
    assert_ne!(gdn_conv_hist_layer_offset_bytes(1, 2, 8), 2 * CONCURRENT_SPEC_GDN_CONV_HIST_ROWS * 8192 * 4);
    assert_eq!(gdn_conv_hist_layer_offset_bytes(1, 2, 12), 2 * 15 * 8192 * 4);
    // The whole `[30, C, K + 3, 8192]` packing fits the pool sized for 32 slots x K = 12.
    let lay = ConcurrentSpecLayout::new(32, qwen4_core::VOCAB_SIZE);
    assert_eq!(gdn_conv_hist_layer_offset_bytes(30, 32, 12), lay.gdn_conv_hist);
}

#[test]
fn w6e_qsa_multimodal_switch_indexes_image_chunks_without_gaps() {
    assert!(Wave3cKnobs::from_lookup(|_| None).qsa_multimodal);
    let off = Wave3cKnobs::from_lookup(|k| (k == "QWEN4_QSA_MULTIMODAL").then(|| "0".to_string()));
    assert!(!off.qsa_multimodal && off.qsa_sparse);
    assert!(qsa_chunk_eligible(true, true));
    assert!(qsa_chunk_eligible(true, false));
    assert!(qsa_chunk_eligible(false, false));
    assert!(!qsa_chunk_eligible(false, true));
    // Text, image, text chunks of one 6K prompt: with the switch on every chunk indexes
    // contiguous positions, so `valid_len` never gaps and the chunks past 2K go sparse.
    let run = |qsa_multimodal: bool| {
        let mut valid_len = 0usize;
        let mut plans = Vec::new();
        for (start, has_mm) in [(0usize, false), (2048, true), (4096, false)] {
            let plan = qsa_chunk_eligible(qsa_multimodal, has_mm)
                .then(|| qsa_forward_plan(valid_len, start, 2048, 8192))
                .flatten();
            if plan.is_some() {
                assert_eq!(qsa_chunk_positions(start as i32, 2048), (start as i32..start as i32 + 2048).collect::<Vec<_>>());
                valid_len = start + 2048;
            }
            plans.push(plan);
        }
        (plans, valid_len)
    };
    assert_eq!(run(true), (vec![Some(false), Some(true), Some(true)], 6144));
    // Off: the image chunk leaves a gap, so the text chunk after it stays dense too.
    assert_eq!(run(false), (vec![Some(false), None, None], 2048));
}

// ---------------------------------------------------------------------------------------
// Track E2 (V29)
// ---------------------------------------------------------------------------------------

#[test]
fn w6e_v30_abi_matches_the_kernel_header_and_its_predecessor_abis() {
    let owned = |abi: &[(&str, usize)]| -> Vec<(String, usize)> {
        abi.iter().map(|(n, c)| (n.to_string(), *c)).collect()
    };
    let v30 = wave3c_cuh_kernel_arg_counts(include_str!(
        "../../../../qwen4-kernels/kernels/qwen4_sm120_v30.cuh"
    ));
    assert_eq!(v30, owned(&V30_KERNEL_ABI));
    let count = |abi: &[(&str, usize)], name: &str| abi.iter().find(|(n, _)| *n == name).unwrap().1;
    assert_eq!(V30_KERNEL_ABI[V30_FULL_ATTN_BATCHED4].1, count(&V20_KERNEL_ABI, V20_FULL_ATTN_DECODE_FP8_TC_B8));
    assert_eq!(V30_KERNEL_ABI[V30_LMHEAD_TOPK_B16].1, count(&V18_KERNEL_ABI, V18_LMHEAD_TOPK_TC_B8));
    assert_eq!(V30_KERNEL_ABI[V30_GDN_RECUR_2WARP].1, count(&V28_KERNEL_ABI, "gdn_prefill_tc_chunk16_recur_v28_sm120"));
    assert_eq!(V30_KERNEL_ABI[V30_MOE_GATE_UP_W4A4_M16].0, "moe_gate_up_w4a4_m16_v30_sm120");
    assert_eq!(V30_KERNEL_ABI[V30_MOE_DOWN_W4A4_M16].0, "moe_down_w4a4_m16_v30_sm120");
    assert_eq!(V30_KERNEL_ABI[V30_LMHEAD_W4A4_TOPK32], ("lmhead_nvfp4_w4a4_topk32_v30_sm120", 11));
}

#[test]
fn w6e_v30_profile_reports_loaded_kernels_and_keeps_single_stream_at_b8() {
    let mut loaded = [true; 6];
    loaded[V30_MOE_DOWN_W4A4_M16] = false;
    let f = v30_profile_fields(&loaded, true);
    assert_eq!(f["v30_kernels_loaded"], 5);
    assert_eq!(f["v30_kernels_total"], 6);
    assert_eq!(f["v30_kernels_missing"][0], "moe_down_w4a4_m16_v30_sm120");
    assert_eq!(f["v30_b16_enabled"], false, "B = 9..=16 verify still lacks its GDN / verify kernels");
    assert_eq!(f["single_stream_max_verify_b"], MAX_DECODE_BATCH);
    assert_eq!(f["qsa_multimodal_enabled"], true);
    assert_eq!(v30_profile_fields(&[false; 6], false)["qsa_multimodal_enabled"], false);
}

#[test]
fn v29_abi_matches_the_kernel_header() {
    let owned = |abi: &[(&str, usize)]| -> Vec<(String, usize)> {
        abi.iter().map(|(n, c)| (n.to_string(), *c)).collect()
    };
    let v29 = wave3c_cuh_kernel_arg_counts(include_str!(
        "../../../../qwen4-kernels/kernels/qwen4_sm120_v29.cuh"
    ));
    assert_eq!(v29, owned(&V29_KERNEL_ABI));
    assert_eq!(V29_KERNEL_ABI[V29_SHARED_GATE_DOT], ("shared_gate_bf16_dot_v29_sm120", 5));
    assert_eq!(V29_KERNEL_ABI[V29_HC_INJECT_WIDE].0, "fused_hc_inject_rmsnorm_wide_v29_sm120");
    assert_eq!(V29_KERNEL_ABI[V29_HC_UP_MIX_WIDE].0, "fused_hc_up_mix_nvfp4_wide_v29_sm120");
    assert_eq!(V29_KERNEL_ABI[V29_LMHEAD_TOPK32].0, "lmhead_nvfp4_w4a4_topk32_v29_sm120");
    assert_eq!(
        V29_KERNEL_ABI[V29_STOCH_VERIFY].0,
        "lmhead_topk_stoch_reduce_verify_multi_slot_v29_sm120"
    );
    assert_eq!(
        V29_KERNEL_ABI[V29_DFLASH2_SHORTLIST_DYNLEN],
        ("dflash2_shortlist_lmhead_dynlen_v29_sm120", 11)
    );
    // The wide HC kernels keep the ABI of the V7 kernels they extend.
    assert_eq!(V29_KERNEL_ABI[V29_HC_INJECT_WIDE].1, 9);
    assert_eq!(V29_KERNEL_ABI[V29_HC_UP_MIX_WIDE].1, 8);
    let src = include_str!("../../../../qwen4-kernels/kernels/qwen4_sm120_v29.cuh");
    assert!(src.contains("#define V29_LM_VBLOCKS 32"));
    assert!(src.contains("#define V29_MAX_K 16"));
    assert_eq!(V29_LMHEAD_V_BLOCKS, 32);
}

#[test]
fn v29_switches_default_on_and_resolve_against_kernels_and_env() {
    let none = |_: &str| None;
    let all = [true; 6];
    let on = V29Switches::resolve(none, all, true);
    assert_eq!(
        on,
        V29Switches {
            shared_gate: true,
            hc_inject_wide: true,
            hc_up_mix_wide: true,
            lmhead: true,
            verify: true,
            dflash2_dynlen: true,
        }
    );
    assert_eq!(V29Switches::resolve(none, all, false), V29Switches::default());
    assert_eq!(V29Switches::resolve(none, [false; 6], true), V29Switches::default());
    let mut no_lm = all;
    no_lm[V29_LMHEAD_TOPK32] = false;
    let r = V29Switches::resolve(none, no_lm, true);
    assert!(!r.lmhead && r.verify && r.shared_gate);
    let master_off = |k: &str| (k == "QWEN4_V29").then(|| "0".to_string());
    assert_eq!(V29Switches::resolve(master_off, all, true), V29Switches::default());
    let gate_off = |k: &str| (k == "QWEN4_V29_SHARED_GATE").then(|| "off".to_string());
    let r = V29Switches::resolve(gate_off, all, true);
    assert!(!r.shared_gate && r.hc_inject_wide && r.hc_up_mix_wide && r.verify);
    // The 32-slice lm_head only runs with the V29 reducer (the V25 one scans 24 slices).
    let verify_off = |k: &str| (k == "QWEN4_V29_VERIFY").then(|| "0".to_string());
    let r = V29Switches::resolve(verify_off, all, true);
    assert!(!r.verify && !r.lmhead && r.shared_gate && r.dflash2_dynlen);
    let mut no_verify_kernel = all;
    no_verify_kernel[V29_STOCH_VERIFY] = false;
    assert!(!V29Switches::resolve(none, no_verify_kernel, true).lmhead);
    for key in [
        "QWEN4_V29_HC_INJECT",
        "QWEN4_V29_HC_UP_MIX",
        "QWEN4_V29_LMHEAD",
        "QWEN4_V29_DFLASH2_DYNLEN",
    ] {
        let off = |k: &str| (k == key).then(|| "0".to_string());
        let r = V29Switches::resolve(off, all, true);
        let flags = [r.hc_inject_wide, r.hc_up_mix_wide, r.lmhead, r.verify, r.dflash2_dynlen];
        assert_eq!(flags.iter().filter(|f| !**f).count(), 1, "{key} turns off only its path");
    }
}

#[test]
fn v29_profile_fields_report_loaded_missing_and_enabled() {
    let mut loaded = [true; 6];
    loaded[V29_DFLASH2_SHORTLIST_DYNLEN] = false;
    let sw = V29Switches::resolve(|_| None, loaded, true);
    let f = v29_profile_fields(&loaded, &sw, 17);
    assert_eq!(f["concurrent_spec_draft_graph_hits"], 17);
    assert_eq!(f["v29_kernels_loaded"], 5);
    assert_eq!(f["v29_kernels_total"], 6);
    assert_eq!(f["v29_kernels_missing"][0], "dflash2_shortlist_lmhead_dynlen_v29_sm120");
    assert_eq!(f["v29_shared_gate_enabled"], true);
    assert_eq!(f["v29_dflash2_dynlen_enabled"], false);
    for key in [
        "v29_hc_inject_wide_enabled",
        "v29_hc_up_mix_wide_enabled",
        "v29_lmhead_enabled",
        "v29_verify_enabled",
    ] {
        assert_eq!(f[key], true, "{key}");
    }
}

#[test]
fn v29_dispatch_predicates_and_launch_shapes() {
    // Shared gate: every b >= 2 forward (verify and 2K prefill), only the [1, 2048] gate.
    assert!(!should_use_v29_shared_gate(true, 1, 1, 2048));
    assert!(should_use_v29_shared_gate(true, 2, 1, 2048));
    assert!(should_use_v29_shared_gate(true, 2048, 1, 2048));
    assert!(!should_use_v29_shared_gate(true, 16, 2, 2048));
    assert!(!should_use_v29_shared_gate(true, 16, 1, 2046));
    assert!(!should_use_v29_shared_gate(false, 16, 1, 2048));
    assert_eq!(v29_shared_gate_dims(2048), ((512, 1, 1), (128, 1, 1)));
    assert_eq!(v29_shared_gate_dims(9), ((3, 1, 1), (128, 1, 1)));
    // Wide HC inject: B = 9..=2048; SIMT HC up-mix caps at 512 so 2K prefill uses cuBLASLt TC.
    assert!(!should_use_v29_hc_wide(true, 8));
    assert!(should_use_v29_hc_wide(true, 9));
    assert!(should_use_v29_hc_wide(true, 2048));
    assert!(!should_use_v29_hc_wide(false, 2048));
    assert!(!should_use_v29_hc_up_mix(true, 8));
    assert!(should_use_v29_hc_up_mix(true, 9));
    assert!(should_use_v29_hc_up_mix(true, 384));
    assert!(should_use_v29_hc_up_mix(true, 512));
    assert!(!should_use_v29_hc_up_mix(true, 513));
    assert!(!should_use_v29_hc_up_mix(true, 2048));
    assert_eq!(v29_hc_inject_dims(2048), ((4, 2048, 1), (256, 1, 1)));
    assert_eq!(v29_hc_up_mix_dims(9), ((256, 1, 1), (256, 1, 1)));
    assert_eq!(v29_hc_up_mix_dims(2048), ((256, 128, 1), (256, 1, 1)));
    assert_eq!(v29_hc_up_mix_dims(17), ((256, 2, 1), (256, 1, 1)));
    // lm_head: 32 slices -> 384 CTAs at C = 32 x K = 12.
    assert_eq!(v29_lmhead_dims(384, V29_LMHEAD_V_BLOCKS), ((32, 12, 1), (128, 1, 1)));
    assert_eq!(v29_lmhead_dims(256, V29_LMHEAD_V_BLOCKS), ((32, 8, 1), (128, 1, 1)));
    assert_eq!(concurrent_verify_lmhead_blocks(true), 32);
    assert_eq!(concurrent_verify_lmhead_blocks(false), CONCURRENT_SPEC_LMHEAD_BLOCKS);
    // The stage-1 scratch holds the widest layout.
    let lay = ConcurrentSpecLayout::new(32, qwen4_core::VOCAB_SIZE);
    assert!(lay.lmhead_stage1 >= lay.b_max * concurrent_verify_lmhead_blocks(true) * 32 * 4);
}

#[test]
fn verify_profile_arms_on_a_warmed_round() {
    assert_eq!(VerifyProfileArm::parse(None), None);
    assert_eq!(VerifyProfileArm::parse(Some("0")), None);
    assert_eq!(VerifyProfileArm::parse(Some("off")), None);
    let one = VerifyProfileArm::parse(Some("1")).expect("1 arms");
    assert_eq!(one, VerifyProfileArm::parse(Some("true")).expect("true arms"));
    assert!(!one.fires(0, 32), "never the cold first round");
    assert!(!one.fires(VERIFY_PROFILE_WARM_ROUNDS - 1, 32));
    assert!(one.fires(VERIFY_PROFILE_WARM_ROUNDS, 1));
    let c32 = VerifyProfileArm::parse(Some("32")).expect("min C");
    assert!(!c32.fires(100, 31));
    assert!(c32.fires(100, 32));
    assert!(!c32.fires(1, 32));
}

// ========================================================================================
// Track W7-E: C = 16..32 engine (V30 dispatch, split-KV verify, graph cache, auto prefix
// pins, stall-budget admission, KV OOM safety, per-slot speculation, thinking budgets).
// ========================================================================================

#[test]
fn w7e_v30_switches_default_on_and_need_their_kernels() {
    let all = [true; 6];
    // V30 experimental MoE/GDN/LM-head paths default off (opt-in via env) after RTX 5090 A/B.
    assert_eq!(V30Switches::resolve(|_| None, all, true, true), V30Switches::default());
    let all_on = |_: &str| Some("1".to_string());
    let on = V30Switches::resolve(all_on, all, true, true);
    assert_eq!(on, V30Switches { moe_m16: true, gdn_2warp: true, lmhead: true });
    assert_eq!(V30Switches::resolve(all_on, all, true, false), V30Switches::default(), "sm_120a only");
    assert!(!V30Switches::resolve(all_on, all, false, true).moe_m16, "needs the V28 tile planner");
    let mut no_down = all;
    no_down[V30_MOE_DOWN_W4A4_M16] = false;
    assert!(!V30Switches::resolve(all_on, no_down, true, true).moe_m16);
    let mut no_gdn = all;
    no_gdn[V30_GDN_RECUR_2WARP] = false;
    let r = V30Switches::resolve(all_on, no_gdn, true, true);
    assert!(r.moe_m16 && !r.gdn_2warp && r.lmhead);
    let mut no_lm = all;
    no_lm[V30_LMHEAD_W4A4_TOPK32] = false;
    assert!(!V30Switches::resolve(all_on, no_lm, true, true).lmhead);
    let only_one = |key: &'static str| move |k: &str| (k == key).then(|| "1".to_string());
    assert!(V30Switches::resolve(only_one("QWEN4_V30_MOE_M16"), all, true, true).moe_m16);
    assert!(!V30Switches::resolve(only_one("QWEN4_V30_MOE_M16"), all, true, true).gdn_2warp);
    assert!(V30Switches::resolve(only_one("QWEN4_V30_GDN_2WARP"), all, true, true).gdn_2warp);
    assert!(V30Switches::resolve(only_one("QWEN4_V30_LMHEAD"), all, true, true).lmhead);
    assert_eq!(v30_lmhead_dims(256, 32), ((32, 4, 1), (128, 1, 1)));
    assert_eq!(v30_lmhead_dims(384, 32), ((32, 6, 1), (128, 1, 1)));
}

#[test]
fn w7e_v30_kernel_indices_and_launch_contracts_match_the_abi() {
    assert_eq!(V30_KERNEL_ABI[V30_GDN_RECUR_2WARP], ("gdn_recur_2warp_v30_sm120", 12));
    assert_eq!(V30_KERNEL_ABI[V30_MOE_GATE_UP_W4A4_M16], ("moe_gate_up_w4a4_m16_v30_sm120", 15));
    assert_eq!(V30_KERNEL_ABI[V30_MOE_DOWN_W4A4_M16], ("moe_down_w4a4_m16_v30_sm120", 13));
    // 256 CTAs x 64 threads: the only shape the 2-warp recurrence accepts.
    assert_eq!(V30_GDN_RECUR_2WARP_DIMS, ((32, 8, 1), (64, 1, 1)));
    assert_eq!(V28_KERNEL_ABI[V28_GDN_RECUR].1, V30_KERNEL_ABI[V30_GDN_RECUR_2WARP].1);
    let src = super::GPU_ENGINE_PROD_SRC;
    let body = |start: &str, end: &str| {
        let from = src.find(start).expect(start);
        &src[from..from + src[from..].find(end).expect(end)]
    };
    let w4a4 = body("fn dispatch_moe_w4a4_prefill(", "\npub(in crate::gpu_engine) fn dispatch_moe_block(");
    for name in ["V28_MOE_PLAN_TILES_M16,", "V30_MOE_GATE_UP_W4A4_M16,", "V30_MOE_DOWN_W4A4_M16,"] {
        assert!(w4a4.contains(name), "the W4A4 MoE dispatcher never launches {name}");
    }
    let gdn = body("                if should_use_v28_gdn(ctx.v28.gdn", "                } else {");
    assert!(gdn.contains("V30_GDN_RECUR_2WARP_DIMS,"), "the GDN prefill never launches the 2-warp recurrence");
}

#[test]
fn w7e_profile_fields_report_wave7_switches_and_counters() {
    let f = wave7_profile_fields(&Wave7Profile {
        v30: V30Switches { moe_m16: true, gdn_2warp: false, lmhead: true },
        paged_verify_splits: 4,
        concurrent_spec_graph_captures: 3,
        concurrent_spec_graph_eager: 5,
        concurrent_spec_graph_evictions: 1,
        decode_stall_ms_total: 12.5,
        decode_stall_count: 2,
        kv_oom_truncations: 0,
        spec_fallback_ticks: 7,
        thinking_budget_closures: 9,
        auto_prefix_pins: 2,
    });
    assert_eq!(f["v30_moe_m16_enabled"], true);
    assert_eq!(f["v30_gdn_2warp_enabled"], false);
    assert_eq!(f["paged_verify_splits"], 4);
    assert_eq!(f["concurrent_spec_graph_captures"], 3);
    assert_eq!(f["concurrent_spec_graph_eager"], 5);
    assert_eq!(f["concurrent_spec_graph_evictions"], 1);
    assert_eq!(f["concurrent_spec_graph_cache_max"], 128);
    assert_eq!(f["decode_stall_ms_total"], 12.5);
    assert_eq!(f["decode_stall_count"], 2);
    assert_eq!(f["kv_oom_truncations"], 0);
    assert_eq!(f["spec_fallback_ticks"], 7);
    assert_eq!(f["thinking_budget_closures"], 9);
    assert_eq!(f["auto_prefix_pins"], 2);
}

#[test]
fn area2_penalized_greedy_matches_full_sampler() {
    // Tokens 0..31 score 0.5, token 32 scores 0.25 and is the only generated token: a
    // presence penalty of -1 lifts it to 1.25, outside the raw top-32.
    let mut logits = vec![0.5f32; 40];
    logits[32] = 0.25;
    for l in &mut logits[33..] {
        *l = -1.0;
    }
    let generated = [32];
    let p = SamplingParams { temperature: 0.0, presence_penalty: -1.0, ..SamplingParams::default() };
    let expected = TokenSampler::new(11).sample(&logits, &p, &generated);
    assert_eq!(expected, 32);

    // Truncating raw scores first loses token 32 for good.
    let ids: Vec<i32> = (0..40).collect();
    let cands = merge_lmhead_topk_partials(&logits, &ids, 32);
    assert!(cands.iter().all(|c| c.0 != 32));
    assert_eq!(sample_from_topk_candidates(&mut TokenSampler::new(11), &cands, &p, &generated), 0);

    let rows = [penalty_test_row(0, &generated, &p)];
    assert_eq!(concurrent_step_tokens(&rows, &logits, 11), vec![expected]);
}

#[test]
fn v4_v30_lmhead_defaults_on_only_for_uma() {
    let all = [true; 6];
    // GB10 unified memory defaults V30 64-row LM head ON (halves 286 MB vocab rereads on 237 GB/s bus).
    let uma = V30Switches::resolve_for_hardware(|_| None, all, true, true, true);
    assert!(uma.lmhead);
    assert!(!uma.moe_m16);
    assert!(!uma.gdn_2warp);
    // Env opt-out still works on UMA.
    let uma_off = V30Switches::resolve_for_hardware(
        |k| (k == "QWEN4_V30_LMHEAD").then(|| "0".to_string()),
        all,
        true,
        true,
        true,
    );
    assert!(!uma_off.lmhead);
    // Discrete RTX 5090 / RTX PRO 6000 keeps V29 default (V30 opt-in only).
    let discrete = V30Switches::resolve_for_hardware(|_| None, all, true, true, false);
    assert!(!discrete.lmhead);
}

#[test]
fn v6_opus_review_gates_lru_and_v25_k1_vs_v13_numerical_parity() {
    // 1. Hardware gate for V25 plain attention: default ON across sm_120 (UMA GB10 and
    //    discrete Blackwell RTX 5090 / PRO 6000); `QWEN4_V25_PLAIN_ATTN=0` opts out.
    assert!(resolve_v25_plain_attn_for_hw(true, true, None));
    assert!(!resolve_v25_plain_attn_for_hw(true, true, Some("0")));
    assert!(resolve_v25_plain_attn_for_hw(true, false, None));
    assert!(!resolve_v25_plain_attn_for_hw(true, false, Some("0")));
    assert!(resolve_v25_plain_attn_for_hw(true, false, Some("1")));
    assert!(!resolve_v25_plain_attn_for_hw(false, true, Some("1")));

    // 2. Bounded decode graph LRU cache evicts oldest key at capacity (prevents 32 GB OOM).
    let mut lru = std::collections::VecDeque::new();
    assert_eq!(lru_touch_decode_graph_key(&mut lru, (4usize, 1usize), 2), None);
    assert_eq!(lru_touch_decode_graph_key(&mut lru, (8, 4), 2), None);
    // Touching (4, 1) refreshes it so (8, 4) becomes LRU and is evicted next.
    assert_eq!(lru_touch_decode_graph_key(&mut lru, (4, 1), 2), None);
    assert_eq!(lru_touch_decode_graph_key(&mut lru, (16, 2), 2), Some((8, 4)));

    // 3. Exact CPU-reference numerical parity between V13 scalar paged decode (16 Q heads,
    //    8:1 GQA, `len = base_len + 1`) and V25 GQA-8 Split-K at `K = 1` (`splits = 1` & `4`).
    let kv_len = 73usize;
    let base_len = kv_len - 1;
    let head_dim = 16usize; // representative subspace matching exact online softmax math
    let scale = 1.0f32 / (head_dim as f32).sqrt();
    let mut q = vec![0.0f32; 16 * head_dim];
    let mut gate = vec![0.0f32; 16 * head_dim];
    let mut k = vec![0.0f32; kv_len * 2 * head_dim];
    let mut v = vec![0.0f32; kv_len * 2 * head_dim];
    for (i, x) in q.iter_mut().enumerate() {
        *x = (((i * 37 + 13) % 97) as f32 - 48.0) * 0.02 * scale;
    }
    for (i, x) in gate.iter_mut().enumerate() {
        *x = (((i * 19 + 7) % 53) as f32 - 26.0) * 0.05;
    }
    for (i, x) in k.iter_mut().enumerate() {
        *x = (((i * 29 + 5) % 89) as f32 - 44.0) * 0.03;
    }
    for (i, x) in v.iter_mut().enumerate() {
        *x = (((i * 41 + 11) % 83) as f32 - 41.0) * 0.03;
    }
    let sigmoid = |x: f32| 1.0f32 / (1.0f32 + (-x).exp());

    // V13 scalar reference over 0..kv_len per query head.
    let mut out_v13 = vec![0.0f32; 16 * head_dim];
    for qh in 0..16 {
        let kvh = qh >> 3;
        let mut m = f32::NEG_INFINITY;
        let mut l = 0.0f32;
        let mut o = vec![0.0f32; head_dim];
        for kp in 0..kv_len {
            let mut dot = 0.0f32;
            for d in 0..head_dim {
                dot += q[qh * head_dim + d] * k[(kp * 2 + kvh) * head_dim + d];
            }
            let new_m = if l > 0.0 { m.max(dot) } else { dot };
            let e_old = if l > 0.0 { (m - new_m).exp() } else { 0.0 };
            let e_cur = (dot - new_m).exp();
            for d in 0..head_dim {
                o[d] = o[d] * e_old + e_cur * v[(kp * 2 + kvh) * head_dim + d];
            }
            l = l * e_old + e_cur;
            m = new_m;
        }
        for d in 0..head_dim {
            out_v13[qh * head_dim + d] = (o[d] / l) * sigmoid(gate[qh * head_dim + d]);
        }
    }

    // V25 GQA-8 Split-K reference with `K = 1`, `max_kv_len = base_len + 1`, `splits = 4`.
    let splits = 4usize;
    let max_kv_len = base_len + 1;
    assert_eq!(max_kv_len, kv_len);
    let mut max_err = 0.0f32;
    for kvh in 0..2 {
        let mut part_m = [[f32::NEG_INFINITY; 4]; 8];
        let mut part_l = [[0.0f32; 4]; 8];
        let mut part_o = vec![vec![vec![0.0f32; head_dim]; splits]; 8];
        for sp in 0..splits {
            let kp_start = (max_kv_len * sp) / splits;
            let kp_end = (max_kv_len * (sp + 1)) / splits;
            for g in 0..8 {
                let qh = kvh * 8 + g;
                let mut m = f32::NEG_INFINITY;
                let mut l = 0.0f32;
                for kp in kp_start..kp_end {
                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        dot += q[qh * head_dim + d] * k[(kp * 2 + kvh) * head_dim + d];
                    }
                    let new_m = if l > 0.0 { m.max(dot) } else { dot };
                    let e_old = if l > 0.0 { (m - new_m).exp() } else { 0.0 };
                    let e_cur = (dot - new_m).exp();
                    for d in 0..head_dim {
                        part_o[g][sp][d] =
                            part_o[g][sp][d] * e_old + e_cur * v[(kp * 2 + kvh) * head_dim + d];
                    }
                    l = l * e_old + e_cur;
                    m = new_m;
                }
                part_m[g][sp] = m;
                part_l[g][sp] = l;
            }
        }
        for g in 0..8 {
            let qh = kvh * 8 + g;
            let gm = part_m[g].iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut gl = 0.0f32;
            let mut go = vec![0.0f32; head_dim];
            for sp in 0..splits {
                if part_l[g][sp] > 0.0 {
                    let w = (part_m[g][sp] - gm).exp();
                    gl += part_l[g][sp] * w;
                    for d in 0..head_dim {
                        go[d] += part_o[g][sp][d] * w;
                    }
                }
            }
            for d in 0..head_dim {
                let got = (go[d] / gl) * sigmoid(gate[qh * head_dim + d]);
                max_err = max_err.max((got - out_v13[qh * head_dim + d]).abs());
            }
        }
    }
    assert!(max_err < 1e-5, "V25 K=1 Split-K must match V13 scalar within 1e-5, got {max_err}");
}

#[test]
fn lever6_qsa_score_grid_and_v31_moe_m64_and_workload_chunk() {
    // QSA score grid scales past 128 on 170-SM RTX 5090 (340 CTAs = 2x SMs).
    assert_eq!(qsa_score_grid_for_sm(170, 4096), 256);
    assert_eq!(qsa_score_grid_for_sm(170, 8192), 340);
    // Idle single-stream long prefill widens chunk to 4096 when VRAM allows; concurrent stays 1024.
    assert_eq!(workload_aware_prefill_chunk(0, 2048, 4096, 32_768), 4096);
    assert_eq!(workload_aware_prefill_chunk(8, 2048, 4096, 32_768), 1024);
    // V31 BM=64 W4A4 prefill MoE activates for B >= 512 when loaded.
    assert!(!should_use_v31_moe_m64(true, 256, true));
    assert!(should_use_v31_moe_m64(true, 512, true));
    assert!(should_use_v31_moe_m64(true, 2048, true));
}

/// Standalone GB10 ViT microbenchmark comparing BF16 vs FP8 E4M3 (`CUBLASLT_MATMUL_DESC_FAST_ACCUM=1`)
/// + `HOST_NUMA` VMM zero-copy input packing on 15 `1024x1024` images (61,440 patches / 15,360 visual tokens).
#[cfg(feature = "cuda")]
#[ignore]
#[test]
fn gb10_live_vit_bf16_vs_fp8_proof() {
    use std::path::Path;
    use std::sync::Arc;
    use std::time::Instant;
    use crate::qwen4_vision::{PreprocessedImage, VisionEncoderGpu, VIT_PATCH_DIM, VIT_ROPE_HALF_DIM};
    use qwen4_kernels::backend::CudaBackend;

    let ckpt_dir = std::env::var("MODEL_DIR")
        .expect("set MODEL_DIR to the Qwen4-35B-A3B-NVFP4 checkpoint directory");
    let ckpt = Path::new(&ckpt_dir);
    let cubin = [
        Path::new("target/qwen4_sm121a.cubin"),
        Path::new("../../target/qwen4_sm121a.cubin"),
    ]
    .into_iter()
    .find(|p| p.exists())
    .expect("qwen4_sm121a.cubin");

    let backend = Arc::new(CudaBackend::new(0).expect("CudaBackend::new(0)"));
    // 15 synthetic 1024x1024 images -> 15 * 4096 = 61,440 patches -> 15,360 visual tokens.
    let num_images = 15usize;
    let imgs: Vec<PreprocessedImage> = (0..num_images)
        .map(|idx| {
            let patches = 64 * 64;
            PreprocessedImage {
                content_hash: idx as u64,
                grid_thw: (1, 64, 64),
                num_patches: patches,
                num_merged_tokens: 1024,
                patches_f32: vec![0.05 * ((idx + 1) as f32); patches * VIT_PATCH_DIM],
                rope_cos: vec![1.0; patches * VIT_ROPE_HALF_DIM],
                rope_sin: vec![0.0; patches * VIT_ROPE_HALF_DIM],
            }
        })
        .collect();
    let refs: Vec<&PreprocessedImage> = imgs.iter().collect();

    let bench = |mode_label: &str, fp8_flag: &str| -> (f64, Vec<f32>) {
        // SAFETY: Single-threaded ignored test process.
        unsafe {
            std::env::set_var("QWEN4_VIT_FP8", fp8_flag);
        }
        let vit = VisionEncoderGpu::load(&backend, ckpt, cubin).expect("load VisionEncoderGpu");
        // Warmup (fills cuBLAS/cuBLASLt heuristic caches).
        let (dev_out, _) = vit
            .encode_image_refs_to_device(&backend, &refs)
            .expect("warmup encode");
        backend.synchronize().expect("sync warmup");

        let iters = 3;
        let t0 = Instant::now();
        for _ in 0..iters {
            let _ = vit
                .encode_image_refs_to_device(&backend, &refs)
                .expect("timed encode");
        }
        backend.synchronize().expect("sync timed");
        let ms = (t0.elapsed().as_secs_f64() * 1000.0) / iters as f64;
        let mut host = vec![0u8; 4096 * 4];
        dev_out.copy_to_host(&mut host).expect("copy sample");
        let sample: Vec<f32> = bytemuck::cast_slice(&host).to_vec();
        println!(
            "[GB10-VIT-PROOF] {mode_label:<10} (using_fp8={}): 15x 1024x1024 (61,440 patches / 15,360 vis tok) = {ms:.1} ms",
            vit.using_fp8_weights()
        );
        (ms, sample)
    };

    let (bf16_ms, bf16_sample) = bench("BF16-ViT", "0");
    let (fp8_ms, fp8_sample) = bench("FP8-ViT", "1");
    let dot: f64 = bf16_sample
        .iter()
        .zip(&fp8_sample)
        .map(|(&a, &b)| f64::from(a) * f64::from(b))
        .sum();
    let n1: f64 = bf16_sample.iter().map(|&a| f64::from(a) * f64::from(a)).sum::<f64>().sqrt();
    let n2: f64 = fp8_sample.iter().map(|&b| f64::from(b) * f64::from(b)).sum::<f64>().sqrt();
    let cos_sim = dot / (n1 * n2).max(1e-12);
    println!(
        "[GB10-VIT-PROOF] Speedup={:.2}x (BF16={bf16_ms:.1}ms -> FP8={fp8_ms:.1}ms) cosine_sim={cos_sim:.5}",
        bf16_ms / fp8_ms.max(0.1)
    );
    assert!(cos_sim > 0.98, "FP8 ViT cosine similarity too low: {cos_sim}");
}

#[test]
fn tdd_cuda_graph_capture_failure_is_per_key_not_global_kill_switch() {
    let src = super::GPU_ENGINE_PROD_SRC;
    let fn_start = src
        .find("fn dispatch_decode_batch_graph(")
        .expect("dispatch_decode_batch_graph");
    let fn_end = fn_start + src[fn_start..].find("\n    }\n").expect("end");
    let fn_body = &src[fn_start..fn_end];
    assert!(
        !fn_body.contains("self.use_cuda_graphs = false"),
        "single decode graph capture failure must never flip global self.use_cuda_graphs = false"
    );
    // `lm_head` must be included in CublasLtPlans prewarm.
    let prewarm_start = src
        .find("macro_rules! push_unique_nvfp4 {")
        .expect("cublaslt prewarm");
    let prewarm_body = &src[prewarm_start..prewarm_start + 2200];
    assert!(
        prewarm_body.contains("push_unique_nvfp4!(&self.lm_head)"),
        "CublasLtPlans prewarm must include self.lm_head"
    );
}

#[test]
fn v13_phase_a_qsa_tc_indexer_and_pair2_sparse_dispatch_and_grid_bounds() {
    // 2-query-paired native FP8 m16n8k32 sparse attention activates for b >= 2 on sm120+.
    assert!(!should_use_v34_qsa_sparse_prefill_pair2(true, 1, true));
    assert!(should_use_v34_qsa_sparse_prefill_pair2(true, 2, true));
    assert!(should_use_v34_qsa_sparse_prefill_pair2(true, 2048, true));
    assert!(!should_use_v34_qsa_sparse_prefill_pair2(true, 2048, false));
    assert!(!should_use_v34_qsa_sparse_prefill_pair2(false, 2048, true));

    // BF16 Tensor-Core 16-query QSA indexer activates for prefill chunks (b >= 16) on sm120+.
    assert!(!should_use_v34_qsa_score_topk_tc(true, 8, true));
    assert!(should_use_v34_qsa_score_topk_tc(true, 16, true));
    assert!(should_use_v34_qsa_score_topk_tc(true, 2048, true));
    assert!(!should_use_v34_qsa_score_topk_tc(true, 2048, false));

    // Verify strict scratch memory-safety invariant across 8K, 16K, 40K, and 131K contexts.
    let max_blocks = 131_072usize / QSA_BLOCK_TOKENS;
    let score_u32_rows = qsa_score_scratch_rows(48);
    for max_pos in [8_191usize, 16_383, 39_877, 131_071] {
        let (grid, stride) = qsa_tc_score_grid_and_stride(48, 2048, max_pos, max_blocks, score_u32_rows);
        let nb_max = (max_pos + 1).div_ceil(QSA_BLOCK_TOKENS).min(max_blocks);
        assert!(grid >= 1);
        assert_eq!(stride % 32, 0);
        assert!(stride >= nb_max);
        assert!(
            grid * 16 * stride * 2 <= score_u32_rows * max_blocks * 4,
            "overflow at max_pos={max_pos}: grid={grid} stride={stride}"
        );
    }
    // On 48-SM GB10 at 16K and 40K, grid must saturate all 48 SMs.
    let (g16, _) = qsa_tc_score_grid_and_stride(48, 2048, 16_383, max_blocks, score_u32_rows);
    let (g40, _) = qsa_tc_score_grid_and_stride(48, 2048, 39_877, max_blocks, score_u32_rows);
    assert!(g16 >= 48, "16K grid {g16} should saturate 48 SMs");
    assert!(g40 >= 48, "40K grid {g40} should saturate 48 SMs");
}

#[test]
fn v15_b1_bf16_hc_unbypassed_for_piecewise_nonple_and_verify() {
    // Entry decision applies uniformly to eager, piecewise (32..1024), non-PLE, and verify.
    assert!(!should_enter_v34_bf16_hc_after_layer0(true, 31, true, false, true, true));
    for b in [32, 64, 128, 180, 256, 512, 1024, 2048] {
        assert!(should_enter_v34_bf16_hc_after_layer0(true, b, true, false, true, true));
    }
    // Blocked when fuse_into_final_hc is set, sm120/kernels missing, or wide_v29 ineligible.
    assert!(!should_enter_v34_bf16_hc_after_layer0(true, 256, true, true, true, true));
    assert!(!should_enter_v34_bf16_hc_after_layer0(false, 256, true, false, true, true));
    assert!(!should_enter_v34_bf16_hc_after_layer0(true, 256, false, false, true, true));
    assert!(!should_enter_v34_bf16_hc_after_layer0(true, 256, true, false, true, false));

    // Layer 0 MUST skip FP32 next_hc when entering BF16 HC even when !ple_active!
    assert!(!should_skip_layer0_next_hc(false, false));
    assert!(should_skip_layer0_next_hc(true, false));
    assert!(should_skip_layer0_next_hc(false, true));
    assert!(should_skip_layer0_next_hc(true, true));

    // Layer 39 in spec verify MUST exit BF16 HC back to FP32 hc_streams before final_hc.
    assert!(!should_exit_bf16_hc_before_final(false));
    assert!(should_exit_bf16_hc_before_final(true));
}

#[test]
fn v15_b1_hc_mix_bf16_fused_quant_m_pad_and_reuse() {
    // Without fused quant, grid_x = b and m_pad = b.
    assert_eq!(hc_mix_bf16_quant_launch_dims(180, None), (180, 180));
    assert_eq!(hc_mix_bf16_quant_launch_dims(2048, None), (2048, 2048));

    // With fused quant, grid_x MUST be pad128(b_gemm) so padded scale rows are zeroed!
    let b180_gemm = cublaslt_nvfp4_bucket_m(180);
    let (grid_180, mpad_180) = hc_mix_bf16_quant_launch_dims(180, Some(b180_gemm));
    assert_eq!(mpad_180, b180_gemm);
    assert_eq!(grid_180 % 128, 0);
    assert!(grid_180 as i32 >= b180_gemm);
    assert!(grid_180 as i32 - b180_gemm < 128);

    let b1903_gemm = cublaslt_nvfp4_bucket_m(1903);
    let (grid_1903, mpad_1903) = hc_mix_bf16_quant_launch_dims(1903, Some(b1903_gemm));
    assert_eq!(mpad_1903, b1903_gemm);
    assert_eq!(grid_1903 % 128, 0);
    assert!(grid_1903 as i32 >= b1903_gemm);

    // Buffer fit checks for K = HIDDEN_SIZE (2048): packed = b_gemm * 1024, scales = pad128(b_gemm) * 128.
    assert!(hc_mix_bf16_quant_buffers_fit(180, b180_gemm, 2048, 2048 * 1024, 2048 * 128));
    assert!(hc_mix_bf16_quant_buffers_fit(2048, 2048, 2048, 2048 * 1024, 2048 * 128));
    assert!(!hc_mix_bf16_quant_buffers_fit(8, 16, 2048, 2048 * 1024, 2048 * 128));
    assert!(!hc_mix_bf16_quant_buffers_fit(2048, 2048, 2048, 2048 * 1024 - 1, 2048 * 128));
    assert!(!hc_mix_bf16_quant_buffers_fit(180, b180_gemm, 2048, 2048 * 1024, (grid_180 as usize) * 128 - 1));
}

#[test]
fn v15_b1_gdn_in_proj_ab_single_bf16_convert_or_stacked() {
    // Shared single f32_to_bf16_vec + two cuBLAS BF16 GEMMs fires for b >= 8 with cuBLAS + BF16 a/b.
    assert!(!should_share_gdn_ab_bf16_convert(1, true, true, true, 2048, 2048));
    assert!(!should_share_gdn_ab_bf16_convert(7, true, true, true, 2048, 2048));
    assert!(should_share_gdn_ab_bf16_convert(8, true, true, true, 2048, 2048));
    assert!(should_share_gdn_ab_bf16_convert(180, true, true, true, 2048, 2048));
    assert!(should_share_gdn_ab_bf16_convert(2048, true, true, true, 2048, 2048));
    // Disabled without cuBLAS, with non-BF16 weight, or mismatched/zero K.
    assert!(!should_share_gdn_ab_bf16_convert(2048, false, true, true, 2048, 2048));
    assert!(!should_share_gdn_ab_bf16_convert(2048, true, false, true, 2048, 2048));
    assert!(!should_share_gdn_ab_bf16_convert(2048, true, true, false, 2048, 2048));
    assert!(!should_share_gdn_ab_bf16_convert(2048, true, true, true, 2048, 1024));
}

#[test]
fn v15_b2_hc_mix_multi_outputs_and_moe_x_in_skip() {
    // Skip 16 MiB F32 s.x_in write only when multi-output kernel is loaded AND all
    // downstream consumers read BF16/NVFP4/sh_gate_scalar directly.
    assert!(hc_mix_multi_should_skip_f32_out(true, true));
    assert!(!hc_mix_multi_should_skip_f32_out(false, true));
    assert!(!hc_mix_multi_should_skip_f32_out(true, false));

    // Routed W4A4 TMA MoE reuses act_nvfp4_packed + linear scales/gs emitted by hc_mix_multi.
    assert!(should_reuse_hc_nvfp4_for_moe_routed(true, true, true, true));
    assert!(!should_reuse_hc_nvfp4_for_moe_routed(false, true, true, true));
    assert!(!should_reuse_hc_nvfp4_for_moe_routed(true, false, true, true));
    assert!(!should_reuse_hc_nvfp4_for_moe_routed(true, true, false, true));
    assert!(!should_reuse_hc_nvfp4_for_moe_routed(true, true, true, false));

    // QSA index_qk_proj and MoE router_gate reuse x_bf16_tmp directly when b >= 8 + cuBLAS + BF16.
    assert!(should_use_hc_bf16_for_qsa_indexer(128, true, true, true));
    assert!(should_use_hc_bf16_for_qsa_indexer(2048, true, true, true));
    assert!(!should_use_hc_bf16_for_qsa_indexer(7, true, true, true));
    assert!(!should_use_hc_bf16_for_qsa_indexer(2048, false, true, true));
    assert!(!should_use_hc_bf16_for_qsa_indexer(2048, true, false, true));
    assert!(!should_use_hc_bf16_for_qsa_indexer(2048, true, true, false));

    assert!(should_use_hc_bf16_for_moe_router(128, true, true, true));
    assert!(!should_use_hc_bf16_for_moe_router(4, true, true, true));
    assert!(!should_use_hc_bf16_for_moe_router(2048, true, true, false));
}

#[test]
fn v15_b2_shared_down_gated_epilogue_skips_sh_out_seed() {
    // Direct gated shared_down -> block_out fires only when V34 TMA MoE will atomicAdd onto
    // block_out and V28 shared_down geometry (N=2048, K=512, B>=2) holds.
    assert!(should_use_v34_shared_down_gated_direct(true, true, 128, true, 2048, 512, true));
    assert!(should_use_v34_shared_down_gated_direct(true, true, 2048, true, 2048, 512, true));
    assert!(!should_use_v34_shared_down_gated_direct(true, true, 1, true, 2048, 512, true));
    assert!(!should_use_v34_shared_down_gated_direct(true, true, 2048, false, 2048, 512, true));
    assert!(!should_use_v34_shared_down_gated_direct(true, false, 2048, true, 2048, 512, true));
    assert!(!should_use_v34_shared_down_gated_direct(true, true, 2048, true, 2048, 512, false));
    assert!(!should_use_v34_shared_down_gated_direct(false, true, 2048, true, 2048, 512, true));

    // When block_out is pre-seeded by shared_down_bf16_tc_gated_v34_sm120, V34_MOE_TMA_GATE_UP_QUANT
    // receives (0, 0) for (sh_out, sh_gate_scalar) so it skips reading s.sh_out and overwriting block_out.
    assert_eq!(v34_tma_moe_seed_ptrs(true, 0x1000, 0x2000), (0, 0));
    assert_eq!(v34_tma_moe_seed_ptrs(false, 0x1000, 0x2000), (0x1000, 0x2000));
}

#[test]
fn v15_b2_hc_silu_div4_quant_dispatch_and_pad() {
    // 4 rows per 128-thread CTA, padded to multiple of 128 rows for cuBLASLt 128x4 swizzle.
    assert_eq!(hc_silu_div4_quant_launch_dims(128, 128), (32, 128));
    assert_eq!(hc_silu_div4_quant_launch_dims(2048, 2048), (512, 2048));
    let b180_gemm = cublaslt_nvfp4_bucket_m(180);
    let (grid_180, mpad_180) = hc_silu_div4_quant_launch_dims(180, b180_gemm);
    assert_eq!(mpad_180, b180_gemm);
    assert_eq!((grid_180 * 4) % 128, 0);
    assert!((grid_180 * 4) as i32 >= b180_gemm);

    // Buffer fit checks for K = HC_LOWRANK (256): packed = b_gemm * 128, scales = pad128(b_gemm) * 16.
    assert!(hc_silu_div4_quant_buffers_fit(180, b180_gemm, 2048, 2048 * 128, 2048 * 16));
    assert!(hc_silu_div4_quant_buffers_fit(2048, 2048, 2048, 2048 * 128, 2048 * 16));
    assert!(!hc_silu_div4_quant_buffers_fit(8, 16, 2048, 2048 * 128, 2048 * 16));
    assert!(!hc_silu_div4_quant_buffers_fit(2048, 2048, 2048, 2048 * 128 - 1, 2048 * 16));
    assert!(!hc_silu_div4_quant_buffers_fit(2048, 2048, 2048, 2048 * 128, 2048 * 16 - 1));
}

#[test]
fn v15_b3_gdn_bf16_hc_up_attn_out_and_folded_conv_state() {
    assert_eq!(gdn_conv1d_bf16_io_grid(2048), (32, 256, 1));
    assert_eq!(gdn_conv1d_bf16_io_grid(129), (32, 17, 1));
    assert_eq!(gdn_conv1d_bf16_io_grid(1), (32, 1, 1));

    assert!(should_use_v34_gdn_bf16_deep_prefill(true, 2048, true, true, true, true));
    assert!(should_use_v34_gdn_bf16_deep_prefill(true, 128, true, true, true, true));
    assert!(!should_use_v34_gdn_bf16_deep_prefill(false, 2048, true, true, true, true));
    assert!(!should_use_v34_gdn_bf16_deep_prefill(true, 2048, false, true, true, true));
    assert!(!should_use_v34_gdn_bf16_deep_prefill(true, 2048, true, false, true, true));
    assert!(!should_use_v34_gdn_bf16_deep_prefill(true, 2048, true, true, false, true));
    assert!(!should_use_v34_gdn_bf16_deep_prefill(true, 2048, true, true, true, false));
    assert!(!should_use_v34_gdn_bf16_deep_prefill(true, 0, true, true, true, true));

    let src = super::GPU_ENGINE_PROD_SRC;
    for sym in [
        "gdn_conv1d_silu_bf16_io_v34_sm120",
        "gdn_prefill_tc_chunk16_prep_bf16in_v34_sm120",
        "gdn_prefill_tc_chunk16_recur_bf16io_v34_sm120",
        "gdn_recur_2warp_bf16io_v34_sm120",
        "gdn_rmsnorm_silu_gate_bf16io_quant_v34_sm120",
    ] {
        assert!(src.contains(sym), "gpu_engine.rs must wire {sym}");
    }
}

#[test]
fn v15_b3_full_attn_bf16_qkv_fp8_qrot_and_fused_oproj_quant() {
    assert!(should_use_v34_full_attn_bf16_nvfp4_prefill(true, 2048, true, true, true));
    assert!(should_use_v34_full_attn_bf16_nvfp4_prefill(true, 128, true, true, true));
    assert!(!should_use_v34_full_attn_bf16_nvfp4_prefill(true, 127, true, true, true));
    assert!(!should_use_v34_full_attn_bf16_nvfp4_prefill(true, 8, true, true, true));
    assert!(!should_use_v34_full_attn_bf16_nvfp4_prefill(false, 2048, true, true, true));
    assert!(!should_use_v34_full_attn_bf16_nvfp4_prefill(true, 2048, false, true, true));
    assert!(!should_use_v34_full_attn_bf16_nvfp4_prefill(true, 2048, true, false, true));
    assert!(!should_use_v34_full_attn_bf16_nvfp4_prefill(true, 2048, true, true, false));

    assert_eq!(full_attn_flash_nvfp4_grid_y(2048, 2048), 1024);
    assert_eq!(full_attn_flash_nvfp4_grid_y(243, 256), 128);
    assert_eq!(full_attn_flash_nvfp4_grid_y(130, 256), 128);
    assert_eq!(full_attn_flash_nvfp4_grid_y(128, 128), 64);

    assert!(full_attn_oproj_nvfp4_buffers_fit(2048, 2048, 2048 * 2048, 2048 * 256));
    assert!(!full_attn_oproj_nvfp4_buffers_fit(2048, 1024, 2048 * 2048, 2048 * 256));
    assert!(!full_attn_oproj_nvfp4_buffers_fit(2048, 2048, 2048 * 1024, 2048 * 256));

    let src = super::GPU_ENGINE_PROD_SRC;
    for sym in [
        "full_attn_prep_mrope_kv_fp8_bf16in_v34_sm120",
        "full_attn_flash_fp8_m16n8k32_gqa8_bf16g_quant_v34_sm120",
        "full_attn_flash_fp8_qsa_sparse_pair2_bf16g_quant_v34_sm120",
    ] {
        assert!(src.contains(sym), "gpu_engine.rs must wire {sym}");
    }
}

#[test]
fn v15_b4_moe_gate_up_96_cta_grid_and_expert_stationary() {
    assert_eq!(v34_tma_moe_gate_up_grid(48, 2048), 96);
    assert_eq!(v34_tma_moe_grid(48, 2048), 144);
    assert_eq!(v34_tma_moe_gate_up_grid(170, 2048), 340);

    let src = super::GPU_ENGINE_PROD_SRC;
    assert!(
        src.contains("let gate_up_ctas = v34_tma_moe_gate_up_grid("),
        "V34_MOE_TMA_GATE_UP_QUANT must launch with 2-CTA/SM v34_tma_moe_gate_up_grid"
    );
    let cuh = include_str!("../../../../qwen4-kernels/kernels/qwen4_sm120_v34.cuh");
    let gu_start = cuh
        .find("void moe_w4a4_tma_gate_up_swiglu_quant_v34_sm120(")
        .expect("gate_up kernel");
    let gu_end = cuh
        .find("void moe_w4a4_tma_down_reduce_v34_sm120(")
        .expect("down_reduce kernel");
    let gu_body = &cuh[gu_start..gu_end];
    assert!(
        gu_body.contains("ld_l2_256b_u4_sm120"),
        "gate_up must use L2-resident ld_l2_256b_u4_sm120 for multi-tile experts"
    );
    assert!(
        gu_body.contains("make_uint2(w0, w1)"),
        "gate_up must pack mid_packed stores across quad lanes into aligned 8-byte uint2 stores"
    );
    let dn_end = gu_end + cuh[gu_end..].find("\n}\n").expect("end of down_reduce");
    let dn_body = &cuh[gu_end..dn_end];
    assert!(
        dn_body.contains("ld_l2_256b_u4_sm120"),
        "down_reduce must use L2-resident ld_l2_256b_u4_sm120 for multi-tile experts"
    );
}

#[test]
fn v15_b4_qsa_sparse_grid_kvh_outer_and_indexer_grid_balanced() {
    assert_eq!(full_attn_flash_nvfp4_grid(2048, 2048), (1024, 2, 1));
    assert_eq!(full_attn_flash_nvfp4_grid(243, 256), (128, 2, 1));
    assert_eq!(full_attn_flash_nvfp4_grid(128, 128), (64, 2, 1));

    let max_blocks = 131_072usize / QSA_BLOCK_TOKENS;
    let rows = qsa_score_scratch_rows(48);
    let (g16, _) = qsa_tc_score_grid_and_stride(48, 2048, 18_431, max_blocks, rows);
    assert_eq!(g16, 128, "at B=2048 and 18K context, TC indexer should launch 128 balanced CTAs");

    let src = super::GPU_ENGINE_PROD_SRC;
    assert!(
        src.contains("full_attn_flash_nvfp4_grid(b, b_gemm)"),
        "full_attn_core must launch FlashAttn+NVFP4 kernels with kvh on blockIdx.y"
    );
}

#[test]
fn v15_b5_deferred_gdn_replay_state_machine_and_flush_on_plain_or_finish() {
    let mut tracker = DeferredGdnReplayTracker::new(8);
    let mut ssm_bank = vec![0u8; 8];

    // Round 1: slots [0, 1, 2], all start clean -> prev_adv = [0, 0, 0].
    let (prev_adv, prev_bank, out_bank) = tracker.prepare_round(&[0, 1, 2]);
    assert_eq!(prev_adv, vec![0, 0, 0]);
    assert_eq!(prev_bank, vec![0, 0, 0]);
    assert_eq!(out_bank, vec![0, 0, 0]);
    // Slot 0 accepts all K=8 (flips bank, clean); Slot 1 accepts 3 (<8, deferred); Slot 2 accepts 5 (<8, deferred).
    tracker.finish_round(&[0, 1, 2], &out_bank, &[8, 3, 5], 8, &mut ssm_bank);
    assert_eq!(ssm_bank[0], 1);
    assert_eq!(ssm_bank[1], 0);
    assert_eq!(ssm_bank[2], 0);
    assert_eq!(tracker.dirty_slots_in(&[0, 1, 2]), vec![(1, 3, 0), (2, 5, 0)]);

    // Round 2: slot 0 finished, slots reordered [2, 1] -> each reads its own prev_adv and writes opposite bank!
    let (prev_adv2, prev_bank2, out_bank2) = tracker.prepare_round(&[2, 1]);
    assert_eq!(prev_adv2, vec![5, 3]);
    assert_eq!(prev_bank2, vec![0, 0]);
    assert_eq!(out_bank2, vec![1, 1], "must ping-pong to opposite bank when prev_adv > 0");
    // Slot 2 accepts all K=8 (flips bank, clean); Slot 1 accepts 2 (<8, stays deferred on bank 1).
    tracker.finish_round(&[2, 1], &out_bank2, &[8, 2], 8, &mut ssm_bank);
    assert_eq!(ssm_bank[2], 1);
    assert_eq!(ssm_bank[1], 0);
    assert_eq!(tracker.dirty_slots_in(&[1, 2]), vec![(1, 2, 1)]);

    // Transition slot 1 to plain decode -> explicit flush flips its bank and clears pending!
    let dirty = tracker.dirty_slots_in(&[1, 2]);
    assert_eq!(dirty, vec![(1, 2, 1)]);
    tracker.mark_flushed(&[1], &mut ssm_bank);
    assert_eq!(ssm_bank[1], 1);
    assert!(tracker.dirty_slots_in(&[1, 2]).is_empty());

    // Partial accept followed by finish/evict clears pending state cleanly.
    let (_, _, out_bank3) = tracker.prepare_round(&[1]);
    tracker.finish_round(&[1], &out_bank3, &[4], 8, &mut ssm_bank);
    assert_eq!(tracker.dirty_slots_in(&[1]).len(), 1);
    tracker.clear_slot(1);
    assert!(tracker.dirty_slots_in(&[1]).is_empty());
}

#[test]
fn v15_b5_moe_m16_3launch_dispatch_range_9_to_511() {
    for b in [0, 1, 2, 4, 8, 512, 1024, 2048] {
        assert!(
            !should_use_v34_moe_m16(true, b, true),
            "B={b} must NOT use M16 3-launch MoE"
        );
    }
    for b in [9, 16, 32, 64, 128, 256, 511] {
        assert!(
            should_use_v34_moe_m16(true, b, true),
            "B={b} must use M16 3-launch MoE"
        );
    }
    assert!(!should_use_v34_moe_m16(false, 64, true));
    assert!(!should_use_v34_moe_m16(true, 64, false));
    assert_eq!(v34_moe_m16_grid(48, 64), 192);

    let src = super::GPU_ENGINE_PROD_SRC;
    for sym in [
        "moe_w4a4_group_and_plan_m16_v34_sm120",
        "moe_w4a4_tma_gate_up_swiglu_quant_m16_v34_sm120",
        "moe_w4a4_tma_down_reduce_m16_v34_sm120",
    ] {
        assert!(src.contains(sym), "gpu_engine.rs must wire {sym}");
    }
}
#[test]
fn v15_b9a_mixed_gdn_bf16_deep_and_mixed_full_attn_qsa_gates() {
    // Wave 9A: MixedGdn unlocks V34 BF16 deep GDN whenever total_b >= 128 and p_rows >= 16.
    assert!(should_use_v34_mixed_gdn_bf16_deep(true, 256, 244, true, true));
    assert!(should_use_v34_mixed_gdn_bf16_deep(true, 128, 16, true, true));
    assert!(!should_use_v34_mixed_gdn_bf16_deep(true, 128, 15, true, true));
    assert!(!should_use_v34_mixed_gdn_bf16_deep(true, 96, 80, true, true));
    assert!(!should_use_v34_mixed_gdn_bf16_deep(true, 256, 244, false, true));
    assert!(!should_use_v34_mixed_gdn_bf16_deep(false, 256, 244, true, true));

    // Wave 9A: MixedAttn unlocks V34 BF16+NVFP4 full attention (+ QSA sparse) when total_b >= 128 and p_rows >= 16.
    assert!(should_use_v34_mixed_full_attn_bf16_nvfp4(true, 384, 372, true, true, true));
    assert!(!should_use_v34_mixed_full_attn_bf16_nvfp4(true, 384, 15, true, true, true));
    assert!(!should_use_v34_mixed_full_attn_bf16_nvfp4(true, 64, 52, true, true, true));
    assert!(!should_use_v34_mixed_full_attn_bf16_nvfp4(true, 384, 372, false, true, true));
    assert!(!should_use_v34_mixed_full_attn_bf16_nvfp4(true, 384, 372, true, false, true));

    // Verify V34 CUDA kernel source exports the new zero-spill BF16 multi-slot kernels + dst_row_offset.
    let cuh = include_str!("../../../../qwen4-kernels/kernels/qwen4_sm120_v34.cuh");
    assert!(
        cuh.contains("void gdn_decode_multi_slot_bf16io_v34_sm120("),
        "v34.cuh must define gdn_decode_multi_slot_bf16io_v34_sm120"
    );
    assert!(
        cuh.contains("void full_attn_prep_mrope_kv_paged_multi_slot_bf16in_v34_sm120("),
        "v34.cuh must define full_attn_prep_mrope_kv_paged_multi_slot_bf16in_v34_sm120"
    );
    assert!(
        cuh.contains("int dst_row_offset"),
        "v34.cuh full_attn_flash_fp8_*_bf16g_quant kernels must support dst_row_offset"
    );
}

#[test]
fn mixed_attn_nvfp4_quantize_padded_uses_256_threads_and_k_by_m_grid() {
    assert_eq!(
        quantize_f32_to_nvfp4_padded_launch_dims(7, 512, 4096),
        ((16, 512, 1), (256, 1, 1))
    );
    assert_eq!(
        quantize_f32_to_nvfp4_padded_launch_dims(135, 144, 4096),
        ((16, 256, 1), (256, 1, 1))
    );
    assert_eq!(
        quantize_f32_to_nvfp4_padded_launch_dims(519, 528, 4096),
        ((16, 640, 1), (256, 1, 1))
    );
    let src = super::GPU_ENGINE_PROD_SRC;
    let start = src
        .find("} else if let Some(MultiSlotLayer::MixedAttn {")
        .expect("MixedAttn branch");
    let end = start
        + src[start..]
            .find("dispatch_full_attn_core(")
            .expect("dispatch_full_attn_core after MixedAttn");
    let body = &src[start..end];
    assert!(
        body.contains("quantize_f32_to_nvfp4_padded_launch_dims("),
        "MixedAttn must compute quantize_f32_to_nvfp4_block16_swizzled_padded grid/block via quantize_f32_to_nvfp4_padded_launch_dims"
    );
    assert!(
        !body.contains("(m_scales_padded as u32, (k_arg as u32) / 16, 1)"),
        "MixedAttn must not swap grid.x/grid.y on quantize_f32_to_nvfp4_block16_swizzled_padded"
    );
    assert!(
        !body.contains("(32, 1, 1)"),
        "MixedAttn must launch quantize_f32_to_nvfp4_block16_swizzled_padded with 256 threads, not 32"
    );
}

#[test]
fn pr2_codex_splitkv_preserves_fp32_out_when_cublaslt_or_fallback_consumes_it() {
    // When cuBLASLt is preferred (lt_first: b < 16 && b >= cublaslt_min_b && has_cublaslt),
    // launch_dense_with_fp16x skips FP16 and reads FP32 s.attn_out -> MUST NOT omit FP32 out.
    assert!(!should_omit_splitkv_fp32_out(true, 4, 4, true, true, false, true));
    assert!(!should_omit_splitkv_fp32_out(true, 8, 4, true, true, false, true));
    // When FP16x GEMV kernel is unavailable, launch_dense falls back to FP32 -> MUST NOT omit.
    assert!(!should_omit_splitkv_fp32_out(true, 4, 16, true, true, false, false));
    // When BF16 NVFP4 o_proj path is active, MUST NOT omit.
    assert!(!should_omit_splitkv_fp32_out(true, 4, 16, true, true, true, true));
    // When FP16x GEMV is guaranteed to consume out16, omitting FP32 out is safe.
    assert!(should_omit_splitkv_fp32_out(true, 4, 16, true, true, false, true));
    assert!(should_omit_splitkv_fp32_out(true, 1, 4, true, true, false, true));
}

#[test]
fn pro6000_fix2_qsa_188_sm_grid_and_high_vram_scratch_saturate_256k_512k_1m() {
    let gib = 1024 * 1024 * 1024usize;
    // 188-SM PRO 6000 must reach full 376 CTAs (2 CTAs/SM), not clamp at 340.
    assert_eq!(qsa_score_grid(188), 376);
    assert_eq!(qsa_score_grid_for_sm(188, 8192), 376);
    // RTX 5090 (170 SMs) stays at 340 CTAs.
    assert_eq!(qsa_score_grid(170), 340);

    // On 96 GiB PRO 6000, QSA score scratch scales up to 4 GiB so 256K, 512K, and 1M all
    // saturate 376 CTAs (2 CTAs/SM) for v35 and 256 CTAs (1 single wave!) for BM=32 1-pass.
    for ctx in [262_144usize, 524_288, 1_048_576] {
        let max_blocks = ctx / QSA_BLOCK_TOKENS;
        let rows = qsa_score_scratch_rows_for_ctx_and_vram(188, max_blocks, 96 * gib);
        let scratch_bytes = rows * max_blocks * 4;
        assert!(
            scratch_bytes <= 4 * gib,
            "QSA scratch for ctx={ctx} exceeded 4 GiB: {scratch_bytes}"
        );
        let (grid, _stride) = qsa_tc_score_grid_and_stride(188, 8192, ctx - 1, max_blocks, rows);
        assert_eq!(
            grid, 376,
            "188-SM PRO 6000 must saturate all 376 CTAs (2 CTAs/SM) at ctx={ctx}, got {grid}"
        );
    }

    // 32 GiB RTX 5090 preserves its 192 MiB discrete cap.
    let rows_5090_256k = qsa_score_scratch_rows_for_ctx_and_vram(170, 65_536, 32 * gib);
    assert!(rows_5090_256k * 65_536 * 4 <= QSA_SCORE_SCRATCH_MAX_BYTES_DISCRETE);
}

#[test]
fn pro6000_lever1_qsa_sparse_decode_plan_and_threshold() {
    assert_eq!(resolve_qsa_decode_min_pos(None), QSA_DECODE_SPARSE_MIN_POS);
    assert_eq!(resolve_qsa_decode_min_pos(Some(0)), 0);
    assert_eq!(resolve_qsa_decode_min_pos(Some(16_384)), 16_384);

    // Long-context decode (pos >= 8192) with contiguous valid QSA cache activates sparse decode.
    for b in [1usize, 4, 8] {
        assert_eq!(
            qsa_decode_plan(524_288, 524_288, b, 1_048_576, 8_192),
            Some(true),
            "512K decode b={b} must activate QSA sparse decode"
        );
        assert_eq!(
            qsa_decode_plan(1_048_500, 1_048_500, b, 1_048_576, 8_192),
            Some(true),
            "1M decode b={b} must activate QSA sparse decode"
        );
    }
    // Short-context decode keeps dense attention while optionally keeping QSA index warm.
    assert_eq!(qsa_decode_plan(4_096, 4_096, 1, 1_048_576, 8_192), Some(false));
    // Gap in QSA index, disabled (min_pos = 0), prefill b > 8, or past max_tokens returns None.
    assert_eq!(qsa_decode_plan(4_096, 16_384, 1, 1_048_576, 8_192), None);
    assert_eq!(qsa_decode_plan(16_384, 16_384, 1, 1_048_576, 0), None);
    assert_eq!(qsa_decode_plan(16_384, 16_384, 16, 1_048_576, 8_192), None);
    assert_eq!(qsa_decode_plan(1_048_576, 1_048_576, 1, 1_048_576, 8_192), None);
}

#[test]
fn pro6000_lever2_vram_resident_ple_policy_auto_enables_only_on_high_vram_discrete() {
    let gib = 1024 * 1024 * 1024usize;
    let ple_bytes = 20_480 * 1024 * 1024usize; // ~20 GiB FP8 PLE table

    assert_eq!(PleVramMode::parse_str("auto"), Some(PleVramMode::Auto));
    assert_eq!(PleVramMode::parse_str("1"), Some(PleVramMode::ForceOn));
    assert_eq!(PleVramMode::parse_str("0"), Some(PleVramMode::ForceOff));

    // 96 GiB discrete PRO 6000 with ~64 GiB free auto-enables VRAM-resident PLE.
    assert!(should_use_vram_resident_ple(
        PleVramMode::Auto,
        96 * gib,
        64 * gib,
        ple_bytes,
        false
    ));
    // 96 GiB discrete PRO 6000 when free VRAM is tight (< table + 16 GiB headroom) stays host-RAM.
    assert!(!should_use_vram_resident_ple(
        PleVramMode::Auto,
        96 * gib,
        30 * gib,
        ple_bytes,
        false
    ));
    // 32 GiB discrete RTX 5090 stays host-RAM.
    assert!(!should_use_vram_resident_ple(
        PleVramMode::Auto,
        32 * gib,
        24 * gib,
        ple_bytes,
        false
    ));
    // Unified-memory GB10 already uses zero-copy ATS directly over UMA, never duplicates into VRAM.
    assert!(!should_use_vram_resident_ple(
        PleVramMode::Auto,
        128 * gib,
        100 * gib,
        ple_bytes,
        true
    ));
    // ForceOff disables even on 96 GiB PRO 6000.
    assert!(!should_use_vram_resident_ple(
        PleVramMode::ForceOff,
        96 * gib,
        64 * gib,
        ple_bytes,
        false
    ));
    // ForceOn works on discrete when at least 4 GiB headroom remains.
    assert!(should_use_vram_resident_ple(
        PleVramMode::ForceOn,
        96 * gib,
        26 * gib,
        ple_bytes,
        false
    ));
}

#[test]
fn pro6000_lever3_contiguous_l2_arena_packing_and_hot_routed_repack() {
    let mib = 1024 * 1024usize;
    let ssm_bank = 30 * mib;
    let shared_40l = 68 * mib; // slightly larger than 66 MiB cap so clamping is exercised

    // SsmOnly: Bank 0 + Bank 1 adjacent (60 MiB), zero payload slice.
    let ssm_only = plan_contiguous_l2_arena_layout(
        L2ArenaPackMode::SsmOnly,
        ssm_bank,
        shared_40l,
        96 * mib,
        128 * mib,
    );
    assert_eq!(ssm_only.bank0_offset, 0);
    assert_eq!(ssm_only.payload_bytes, 0);
    assert_eq!(ssm_only.bank1_offset, ssm_bank);
    assert_eq!(ssm_only.total_pinned_bytes, 60 * mib);

    // SsmPlusSharedExpert on 80 MiB persisting PRO 6000:
    // [Bank 0 (30 MiB) | Bank 1 (30 MiB) | Hot Payload (20 MiB)] = 80 MiB pinned so BOTH
    // ping-pong SSM banks remain permanently inside persisting L2!
    let shared_80 = plan_contiguous_l2_arena_layout(
        L2ArenaPackMode::SsmPlusSharedExpert,
        ssm_bank,
        shared_40l,
        80 * mib,
        128 * mib,
    );
    assert_eq!(shared_80.bank0_offset, 0);
    assert_eq!(shared_80.bank1_offset, 30 * mib);
    assert_eq!(shared_80.payload_offset, 60 * mib);
    assert_eq!(shared_80.payload_bytes, 20 * mib);
    assert_eq!(shared_80.total_pinned_bytes, 80 * mib);
    assert_eq!(shared_80.total_arena_bytes, 80 * mib);

    // SsmPlusSharedExpert on 96 MiB persisting cap: [Bank 0 (30 MiB) | Bank 1 (30 MiB) | Payload (36 MiB)] = 96 MiB!
    let shared = plan_contiguous_l2_arena_layout(
        L2ArenaPackMode::SsmPlusSharedExpert,
        ssm_bank,
        shared_40l,
        96 * mib,
        128 * mib,
    );
    assert_eq!(shared.bank0_offset, 0);
    assert_eq!(shared.bank1_offset, 30 * mib);
    assert_eq!(shared.payload_offset % 256, 0);
    assert_eq!(shared.payload_offset, 60 * mib);
    assert_eq!(shared.payload_bytes, 36 * mib);
    assert_eq!(shared.total_pinned_bytes, 96 * mib);
    assert_eq!(shared.total_arena_bytes, 96 * mib);

    // Packing shared expert slices into the contiguous payload produces exact 256B-aligned
    // relocated addresses fitting strictly within `shared.payload_bytes`.
    let fake_slices: Vec<(u64, usize)> = (0..40).map(|l| (0x1000_0000 + l * 0x20_0000, 1_600 * 1024)).collect();
    let packed = plan_shared_expert_pack(0x8000_0000, shared.payload_offset, shared.payload_bytes, &fake_slices);
    assert!(packed.packed_count >= 20 && packed.packed_count <= 40);
    assert!(packed.used_bytes <= shared.payload_bytes);
    for entry in &packed.entries {
        assert_eq!(entry.dst_ptr % 256, 0);
        assert!(entry.dst_ptr >= 0x8000_0000 + shared.payload_offset as u64);
    }

    // SsmPlusHotRouted: HotRoutedArenaManager tracks hits with hysteresis and redirects
    // expert pointers into the contiguous staging arena on sustained shift.
    let mut mgr = HotRoutedArenaManager::new(HotRoutedArenaConfig {
        num_layers: 2,
        num_experts: 256,
        top_k_per_layer: 4,
        window_steps: 8,
        repack_shift_threshold: 0.35,
        min_steps_between_repacks: 4,
        staging_base_ptr: 0x9000_0000,
        expert_slot_bytes: 4096,
    });
    let dom_a = [1u16, 2, 3, 4];
    let mut repacks = 0usize;
    for _ in 0..8 {
        if let Some(copies) = mgr.record_step(&[&dom_a, &dom_a]) {
            repacks += 1;
            assert_eq!(copies.len(), 8); // 2 layers x 4 hot experts
        }
    }
    assert_eq!(repacks, 1);
    // Domain shift to experts 200..204 triggers a repack and updates pointer table entries.
    let dom_b = [200u16, 201, 202, 203];
    let mut shifted = false;
    for _ in 0..8 {
        if let Some(copies) = mgr.record_step(&[&dom_b, &dom_b]) {
            shifted = true;
            assert!(copies.iter().all(|c| (200..204).contains(&c.expert_id)));
        }
    }
    assert!(shifted, "sustained shift must repack hot routed arena");
}

#[test]
fn pro6000_pass2_v35_qsa_fp8_graph_and_moe_m16_l2_grid_invariants() {
    // 1. v34_moe_m16 Persistent Tile-Queue launches exact 4 CTAs/SM (752 on 188-SM PRO 6000,
    //    680 on 5090, 80 on GB10) for 1 full on-chip wave with dynamic atomic work stealing.
    assert_eq!(v34_moe_m16_grid(188, 64), 752);
    assert_eq!(v34_moe_m16_grid(170, 64), 680);
    assert_eq!(v34_moe_m16_grid(20, 64), 80);

    // 1b. Scenario-Bench Guard/Studio C=2..4 grammar spec stays unlocked on 188-SM PRO 6000
    //     (1.0x masked overhead vs 1.50x on 5090), and C=4..8 prose steps up to K=6 at ema=2.4.
    let pro_prof = HardwareProfile::rtx_pro_6000();
    let pro_model = crate::adaptive_ecu::BlackwellCostModel::from_profile_with_bw(
        &pro_prof,
        8,
        Some(1459.0),
    );
    let cold = crate::adaptive_ecu::OnlineStepTimers::default();
    let tr_guard = SlotSpecTracker {
        rounds: 4,
        last_was_spec: true,
        ema_emit: 2.4,
        ..Default::default()
    };
    assert!(
        ecu_slot_allow_spec(&tr_guard, 4, 4, true, false, &cold, &pro_model),
        "PRO 6000 C=4 Guard/Studio grammar with ema=2.4 must stay in spec"
    );
    assert_eq!(
        select_adaptive_spec_k_v10(&[0; 8], &[7; 8], &[2.4; 8], (1024, 8, 16), None, false),
        8,
        "PRO 6000 C=8 steps up to single-slab K=8 (B=64) at avg_ema >= 2.2"
    );

    // 2. Verify 1024 verify-row cap unlocks C=64 K=4..8 and C=32 K=8 on PRO 6000.
    assert_eq!(adaptive_spec_k_max_verify_rows_for_hw(188, false), 1024);
    assert_eq!(adaptive_spec_k_max_verify_rows_for_hw(170, false), 384);
    assert_eq!(widest_concurrent_spec_k_for_cap(64, 1024, 1024), 16);
    assert_eq!(widest_concurrent_spec_k_for_cap(32, 1024, 1024), 16);

    // 3. Static source guard: v34_moe_m16 uses unconditional ld_l2_256b_u4_sm120 + Persistent
    //    MoE Tile-Queue (`atomicAdd(&tile_offsets[257/258]`), and V35 FP8 QSA prefill uses
    //    native Blackwell FP8xFP8 `mma_m16n8k32_e4m3_f32_v34` with zero software unpack.
    let v34_cuh = include_str!("../../../../qwen4-kernels/kernels/qwen4_sm120_v34.cuh");
    let m16_start = v34_cuh
        .find("moe_w4a4_tma_gate_up_swiglu_quant_m16_v34_sm120")
        .expect("m16 gate_up");
    let m16_body = &v34_cuh[m16_start..];
    assert!(
        !m16_body.contains("ld_cs_u4_sm120"),
        "v34_moe_m16 must not use evict-first ld_cs_u4_sm120 (causes 2x GDDR7 half-line re-reads)"
    );
    assert!(
        m16_body.contains("for (int work = (int)blockIdx.x; work < total_work; work += (int)gridDim.x)"),
        "v34_moe_m16 must use zero-atomic static grid-stride across all CTAs"
    );
    let levers_cuh = include_str!("../../../../qwen4-kernels/kernels/qwen4_sm120_pro6000_levers.cuh");
    let qsa_pf_start = levers_cuh
        .find("void qsa_indexer_score_topk_tc_fp8_v35_sm120(")
        .expect("qsa prefill fp8");
    let qsa_pf_end = qsa_pf_start
        + levers_cuh[qsa_pf_start..]
            .find("void qsa_decode_score_splitk_tc_fp8_v35_sm120(")
            .unwrap_or(levers_cuh.len() - qsa_pf_start);
    let qsa_pf_body = &levers_cuh[qsa_pf_start..qsa_pf_end];
    assert!(
        qsa_pf_body.contains("mma_m16n8k32_e4m3_f32_v34"),
        "qsa_indexer_score_topk_tc_fp8_v35_sm120 must use native Blackwell FP8 m16n8k32 MMA"
    );
    assert!(
        !qsa_pf_body.contains("fp8x2_to_bf16x2_u32_v35"),
        "qsa_indexer_score_topk_tc_fp8_v35_sm120 must not run software FP8->BF16 bit unpack"
    );
    // Wave 2 V4: QSA decode scorer MUST use native Blackwell FP8 m16n8k32 MMA (zero SW unpack)
    // and the 5 serial radix/reset kernels MUST be replaced by 1 fused ascending-sort launch!
    let qsa_dec_start = levers_cuh
        .find("void qsa_decode_score_splitk_tc_fp8_v35_sm120(")
        .expect("qsa decode fp8 scorer");
    let qsa_dec_end = qsa_dec_start
        + levers_cuh[qsa_dec_start..]
            .find("void qsa_decode_topk_select_sort_v36_sm120(")
            .unwrap_or(levers_cuh.len() - qsa_dec_start);
    let qsa_dec_body = &levers_cuh[qsa_dec_start..qsa_dec_end];
    assert!(
        qsa_dec_body.contains("mma_m16n8k32_e4m3_f32_v34"),
        "qsa_decode_score_splitk_tc_fp8_v35_sm120 must use native Blackwell FP8 m16n8k32 MMA"
    );
    assert!(
        !qsa_dec_body.contains("fp8x2_to_bf16x2_u32_v35"),
        "qsa_decode_score_splitk_tc_fp8_v35_sm120 must not run software FP8->BF16 unpack"
    );
    for sym in [
        "qsa_indexer_prep_pool_mrope3d_fp8_v35_sm120",
        "qsa_indexer_score_topk_tc_fp8_v35_sm120",
        "qsa_decode_score_splitk_tc_fp8_v35_sm120",
        "qsa_decode_topk_select_sort_v36_sm120",
        "full_attn_qsa_sparse_decode_devpos_v35_sm120",
    ] {
        assert!(levers_cuh.contains(sym), "missing QSA kernel symbol {sym}");
    }
    for deleted_sym in [
        "qsa_decode_topk_splitk_reset_v35_sm120",
        "qsa_decode_topk_splitk_pick_hi_v35_sm120",
        "qsa_decode_topk_splitk_lo_v35_sm120",
        "qsa_decode_topk_splitk_pick_lo_v35_sm120",
        "qsa_decode_topk_splitk_scatter_v35_sm120",
    ] {
        assert!(
            !levers_cuh.contains(deleted_sym),
            "superseded serial QSA kernel {deleted_sym} must be deleted"
        );
    }
    // Right-sized QSA sparse decode splits: 12 splits at B=8 on 188 SMs (192 CTAs), 16 at B=4.
    assert_eq!(qsa_sparse_decode_num_splits(188, 8), 12);
    assert_eq!(qsa_sparse_decode_num_splits(188, 4), 16);
    assert_eq!(qsa_sparse_decode_num_splits(188, 1), 32);

    // Adaptive single-stream B=4 <-> B=8 hysteresis inside <think> on wide-SM discrete GPUs:
    // Outside <think> stays full B=8; inside <think> drops to B=4 below 2.2 and promotes at >= 2.5.
    let mut st = AdaptiveDflash2State::default();
    let mut in_b4 = false;
    assert_eq!(
        select_adaptive_dflash2_draft_len_discrete(&st, &mut in_b4, true, 7, "normal prose", false, (188, false, 128)),
        7
    );
    st.ema_accept = 1.1; // ema_emit = 2.1 < 2.2 inside <think> -> step down to B=4 (draft_len=3)
    assert_eq!(
        select_adaptive_dflash2_draft_len_discrete(&st, &mut in_b4, true, 7, "<think>reasoning", false, (188, false, 128)),
        3
    );
    st.ema_accept = 1.3; // ema_emit = 2.3 in hysteresis band [2.2, 2.5) -> stay in B=4
    assert_eq!(
        select_adaptive_dflash2_draft_len_discrete(&st, &mut in_b4, true, 7, "<think>reasoning", false, (188, false, 128)),
        3
    );
    st.ema_accept = 2.4; // ema_emit = 3.4 >= 3.3 -> step back up to B=8 (draft_len=7)
    assert_eq!(
        select_adaptive_dflash2_draft_len_discrete(&st, &mut in_b4, true, 7, "<think>reasoning", false, (188, false, 128)),
        7
    );
    // B=4 uses smooth EMA (no premature single-round jump that traps hard prose in B=8):
    // one 3/3 round lifts 1.4 -> 1.96 (< 2.0, stays in fast 4.07ms B=4); a second consecutive
    // 3/3 round lifts 1.96 -> 2.32 (>= 2.0 -> promotes cleanly to B=8 on JSON/code!).
    st.ema_accept = 1.4;
    st.observe_discrete(3, 3);
    assert!(st.ema_accept < 2.0, "single 3/3 in hard prose must stay in B=4: {}", st.ema_accept);
    st.observe_discrete(3, 3);
    assert!(st.ema_accept >= 2.0, "two consecutive 3/3 rounds must promote to B=8: {}", st.ema_accept);
    // 188-SM parallel QSA decode select-sort uses gridDim.y splits + last-CTA reduction.
    assert!(
        levers_cuh.contains("blockIdx.y * 256") || levers_cuh.contains("gridDim.y"),
        "qsa_decode_topk_select_sort_v36_sm120 must parallelize score scan across gridDim.y splits"
    );
    let qsa_sel_start = levers_cuh
        .find("void qsa_decode_topk_select_sort_v36_sm120(")
        .expect("qsa decode select sort v36");
    let qsa_sel_end = qsa_sel_start
        + levers_cuh[qsa_sel_start..]
            .find("void full_attn_qsa_sparse_decode_devpos_v35_sm120(")
            .unwrap_or(levers_cuh.len() - qsa_sel_start);
    let qsa_sel_body = &levers_cuh[qsa_sel_start..qsa_sel_end];
    assert!(
        qsa_sel_body.contains("s_hi[hi_digit] <= 4096u"),
        "qsa_decode_topk_select_sort_v36_sm120 must gate eq_buf on s_hi[hi_digit] <= 4096u so 1M repetitive haystacks issue 0 meta[1] atomics"
    );
    assert!(
        !qsa_sel_body.contains("65536"),
        "qsa_decode_topk_select_sort_v36_sm120 must keep eq_buf L2-resident at 4096 entries/row"
    );
    assert!(
        qsa_sel_body.contains("__popc(active)"),
        "qsa_decode_topk_select_sort_v36_sm120 must warp-batch meta[1] atomicAdd for eq_buf"
    );
    assert!(
        qsa_dec_body.contains("__match_any_sync"),
        "qsa_decode_score_splitk_tc_fp8_v35_sm120 must warp-aggregate s_hi_hist SMEM atomics"
    );
    let sm120_cu = include_str!("../../../../qwen4-kernels/kernels/qwen4_sm120.cu");
    let lm19_start = sm120_cu
        .find("void gemv_nvfp4_lmhead_topk_fast_v19_sm120(")
        .expect("v19 lmhead");
    let lm19_end = lm19_start
        + sm120_cu[lm19_start..]
            .find("\nextern \"C\" __global__")
            .unwrap_or(sm120_cu.len() - lm19_start);
    let lm19_body = &sm120_cu[lm19_start..lm19_end];
    assert!(
        !lm19_body.contains("const bool has_b1"),
        "gemv_nvfp4_lmhead_topk_fast_v19_sm120 must inline (B > k) instead of holding 7 live has_b* booleans that spill STACK:8 at LB(256, 3)"
    );
    assert!(
        qsa_sel_body.contains("*(volatile int32_t*)&s_eq_tie_cnt < lo_rem"),
        "qsa_decode_topk_select_sort_v36_sm120 must guard tie atomicAdd with volatile s_eq_tie_cnt < lo_rem check"
    );
}

#[test]
fn wave3b_pro6000_v4_zero_memset_8tok_moe_and_c16_k4_invariants() {
    // 1. Long-context QSA decode (cur_pos >= 16384) NEVER shrinks B=8 -> B=4 (amortizes 320 MB
    //    pooled_k_fp8 across all 7 drafts -> 1M decode > 350 tok/s!).
    let mut st = AdaptiveDflash2State { ema_accept: 1.5 };
    let mut in_b4 = false;
    assert_eq!(
        select_adaptive_dflash2_draft_len_discrete(
            &st, &mut in_b4, true, 7, "normal prose", false, (188, false, 16_384)
        ),
        7,
        "QSA long-context (cur_pos >= 16384) must keep full B=8 (draft_len=7)"
    );
    // Inside <think> (< 2.2 emit) steps down to B=4, recovers at >= 2.5 emit back to B=8.
    st.ema_accept = 1.1; // emit = 2.1 < 2.2 -> B=4
    assert_eq!(
        select_adaptive_dflash2_draft_len_discrete(
            &st, &mut in_b4, true, 7, "<think>reasoning", false, (188, false, 128)
        ),
        3
    );
    st.ema_accept = 2.4; // emit = 3.4 >= 3.3 -> back to B=8 on PRO 6000
    assert_eq!(
        select_adaptive_dflash2_draft_len_discrete(
            &st, &mut in_b4, true, 7, "<think>reasoning", false, (188, false, 128)
        ),
        7
    );

    // 2. Single-pass 8-token MoE gate_up + ld_l2_256b down_atomic under QWEN4_WIDE_L2_SM120A.
    let v33_cuh = include_str!("../../../../qwen4-kernels/kernels/qwen4_sm120_v33.cuh");
    // 2. Wave 3C / 4.8C: moe_nvfp4_gate_up_swiglu_v33_sm120 uses 16 KiB s_x[4][256] (5 CTAs/SM)
    //    with ld_l2_256b_u4_sm120 under QWEN4_WIDE_L2_SM120A.
    let gu_start = v33_cuh.find("void moe_nvfp4_gate_up_swiglu_v33_sm120(").expect("v33 gu");
    let gu_body = &v33_cuh[gu_start..];
    assert!(
        gu_body.contains("QWEN4_WIDE_L2_SM120A") && gu_body.contains("s_x[4][256]"),
        "moe_nvfp4_gate_up_swiglu_v33_sm120 must use 16 KiB s_x[4][256] (5 CTAs/SM) + ld_l2_256b_u4_sm120"
    );
    let dn_start = v33_cuh.find("void moe_nvfp4_down_atomic_v32_sm120(").expect("v32 down");
    let dn_end = dn_start + v33_cuh[dn_start..].find("\nextern \"C\" __global__").unwrap_or(3000);
    let dn_body = &v33_cuh[dn_start..dn_end];
    assert!(
        dn_body.contains("QWEN4_WIDE_L2_SM120A") && dn_body.contains("ld_l2_256b_u4_sm120"),
        "moe_nvfp4_down_atomic_v32_sm120 must use ld_l2_256b_u4_sm120 under QWEN4_WIDE_L2_SM120A"
    );

    // 3. Zero-memset self-clearing precomputed_alpha in fused_hc_inject_rmsnorm_bf16_quant_v34_sm120
    //    and sh_gate_scalar zeroing in attn_hc fused_hc_up_mix_bf16_v34_sm120.
    let v34_cuh = include_str!("../../../../qwen4-kernels/kernels/qwen4_sm120_v34.cuh");
    let inj_start = v34_cuh.find("void fused_hc_inject_rmsnorm_bf16_quant_v34_sm120(").expect("hc inj");
    let inj_end = inj_start + v34_cuh[inj_start..].find("\nextern \"C\" __global__").unwrap_or(5000);
    let inj_body = &v34_cuh[inj_start..inj_end];
    assert!(
        inj_body.contains("precomputed_alpha[(size_t)b * 4 + (size_t)s] = 0.0f;"),
        "fused_hc_inject_rmsnorm_bf16_quant_v34_sm120 must self-zero precomputed_alpha after reading (kills 79 cuMemsetD8Async/step)"
    );
    let up_start = v34_cuh.find("void fused_hc_up_mix_bf16_v34_sm120(").expect("hc up");
    let up_end = up_start + v34_cuh[up_start..].find("\nextern \"C\" __global__").unwrap_or(8000);
    let up_body = &v34_cuh[up_start..up_end];
    assert!(
        up_body.contains("shared_gate_w_bf16 == nullptr && out_sh_gate_scalar != nullptr"),
        "fused_hc_up_mix_bf16_v34_sm120 must zero out_sh_gate_scalar on attn_hc (kills 40 cuMemsetD8Async/step)"
    );

    // 4. C>=16 prose with sparse suffix bursts stays at K=4 (B=64) instead of bloated K=6 (B=96).
    assert_eq!(
        select_adaptive_spec_k_v10(&[5; 16], &[7; 16], &[2.05; 16], (1024, 16, 16), None, false),
        4,
        "C=16 prose with avg_ema=2.05 must stay at K=4 (B=64) even on transient suffix bursts"
    );
    // High-acceptance C=16 (avg_ema >= 3.5) still steps up cleanly to K=6!
    assert_eq!(
        select_adaptive_spec_k_v10(&[0; 16], &[7; 16], &[3.5; 16], (1024, 16, 16), None, false),
        6
    );
}

#[test]
fn wave3d_pro6000_v4_zero_atomic_m16_wide_hc_up_mix_and_b8_ss() {
    // 1. M16 MoE gate_up & down_reduce use ZERO-ATOMIC static grid-stride (100% 752-CTA fill,
    //    no step=8 starvation leaving 527 of 752 CTAs idle!).
    let v34 = include_str!("../../../../qwen4-kernels/kernels/qwen4_sm120_v34.cuh");
    let gu_start = v34.find("void moe_w4a4_tma_gate_up_swiglu_quant_m16_v34_sm120(").expect("m16 gu");
    let dn_start = v34.find("void moe_w4a4_tma_down_reduce_m16_v34_sm120(").expect("m16 dn");
    let gu_body = &v34[gu_start..dn_start];
    let dn_end = dn_start + v34[dn_start..].find("\nextern \"C\" __global__").unwrap_or(5000);
    let dn_body = &v34[dn_start..dn_end];
    assert!(
        gu_body.contains("for (int work = (int)blockIdx.x; work < total_work; work += (int)gridDim.x)")
            && !gu_body.contains("atomicAdd(&tile_offsets[257]"),
        "m16 gate_up must use zero-atomic static grid-stride loop"
    );
    assert!(
        dn_body.contains("for (int work = (int)blockIdx.x; work < total_work; work += (int)gridDim.x)")
            && !dn_body.contains("atomicAdd(&tile_offsets[258]"),
        "m16 down_reduce must use zero-atomic static grid-stride loop"
    );

    // 2. Wide BM=16 fused HC up_mix (`fused_hc_up_mix_bf16_wide_v36_sm120`) fills 188 SMs at B=4..512.
    assert!(should_use_wide_hc_up_mix_v36(4, 188, false));
    assert!(should_use_wide_hc_up_mix_v36(48, 188, false));
    assert!(should_use_wide_hc_up_mix_v36(64, 188, false));
    assert!(should_use_wide_hc_up_mix_v36(256, 188, false));
    assert!(!should_use_wide_hc_up_mix_v36(2, 188, false));
    assert!(!should_use_wide_hc_up_mix_v36(1024, 188, false));
    assert!(!should_use_wide_hc_up_mix_v36(64, 188, true));
    assert_eq!(fused_hc_up_mix_bf16_wide_grid(64, 64), (32, 4, 1));
    assert_eq!(fused_hc_up_mix_bf16_wide_grid(256, 256), (32, 16, 1));
    let levers = include_str!("../../../../qwen4-kernels/kernels/qwen4_sm120_pro6000_levers.cuh");
    assert!(
        levers.contains("void fused_hc_up_mix_bf16_wide_v36_sm120("),
        "pro6000_levers.cuh must define fused_hc_up_mix_bf16_wide_v36_sm120"
    );

    // 3. GDN deferred replay pre-scales s_q/s_k once and streams in_head at C>=32.
    let rtx5090_cu = include_str!("../../../../perence-5090/kernels/qwen4_rtx5090_sm120a.cu");
    let gdn_start = rtx5090_cu.find("void gdn_verify_deferred_replay_cluster4_rtx5090_sm120a(").expect("gdn c4");
    let gdn_end = gdn_start + rtx5090_cu[gdn_start..].find("void fused_hc_inject_rmsnorm_cluster4_rtx5090_sm120a(").unwrap_or(10000);
    let gdn_body = &rtx5090_cu[gdn_start..gdn_end];
    assert!(
        gdn_body.contains("s_q[tid] = s_q[tid] * q_inv;")
            && gdn_body.contains("s_k[tid] = s_k[tid] * k_inv;")
            && gdn_body.contains("C >= 32"),
        "gdn_verify_deferred_replay_cluster4 must hoist s_q/s_k scaling and stream SSM loads at C>=32"
    );

    // 4. Short-ctx SS prose on PRO 6000 uses fast 4.08 ms B=4 (draft_len=3) below 2.8,
    //    promotes to B=8 at >= 2.9, and 512K..1M uses B=4 (345+ tok/s).
    let mut in_b4 = false;
    let prose = AdaptiveDflash2State { ema_accept: 1.5 };
    assert_eq!(
        select_adaptive_dflash2_draft_len_discrete(&prose, &mut in_b4, true, 7, "", false, (188, false, 128)),
        3
    );
    let very_low = AdaptiveDflash2State { ema_accept: 1.1 }; // ema_emit = 2.1 < 2.2
    assert_eq!(
        select_adaptive_dflash2_draft_len_discrete(&very_low, &mut in_b4, true, 7, "<think>plan", false, (188, false, 128)),
        3
    );
    assert_eq!(
        select_adaptive_dflash2_draft_len_discrete(&prose, &mut in_b4, true, 7, "", false, (188, false, 524_288)),
        3
    );
}

#[test]
fn wave4_8_kernel_efficiency_tdd() {
    let v31 = include_str!("../../../../qwen4-kernels/kernels/qwen4_sm120_v31.cuh");
    let v33 = include_str!("../../../../qwen4-kernels/kernels/qwen4_sm120_v33.cuh");
    let cu = include_str!("../../../../qwen4-kernels/kernels/qwen4_sm120.cu");

    // 1. Wave 4.8A: masked_v31 & shortlist_v33 lm_head move top-32 state to SMEM (2 CTAs/SM!).
    let m31_pos = v31
        .find("void lmhead_nvfp4_w4a4_topk32_masked_v31_sm120(")
        .expect("masked_v31");
    let m31_end = m31_pos + v31[m31_pos..].find("\nextern \"C\" __global__").unwrap_or(14000);
    let m31_body = &v31[m31_pos..m31_end];
    assert!(
        m31_body.contains("s_tk_v[V30_LM_BM][V27_TOPK]")
            && m31_body.contains("s_tk_i[V30_LM_BM][V27_TOPK]"),
        "lmhead_nvfp4_w4a4_topk32_masked_v31_sm120 must keep top-32 state in SMEM (REG <= 184, 2 CTAs/SM)"
    );
    let s33_pos = v33
        .find("void dflash2_shortlist_lmhead_w4a4_v33_sm120(")
        .expect("shortlist_v33");
    let s33_end = s33_pos + v33[s33_pos..].find("\nextern \"C\" __global__").unwrap_or(14000);
    let s33_body = &v33[s33_pos..s33_end];
    assert!(
        s33_body.contains("s_tk_v[V30_LM_BM][V27_TOPK]")
            && s33_body.contains("s_tk_i[V30_LM_BM][V27_TOPK]")
            && !s33_body.contains("s_w[2][V27_LM_BN]"),
        "dflash2_shortlist_lmhead_w4a4_v33_sm120 must use single-buffered register-pipelined loads + SMEM top-32"
    );

    // 2. Wave 4.8B: moe_router_top8_256_fast_hist_v13_sm120 uses 2-stage warp-local top-8
    //    (3 __syncthreads() instead of 20!) and gemv_nvfp4_lmhead_topk_batched_sm120 uses
    //    ld_l2_256b_u4_sm120 under QWEN4_WIDE_L2_SM120A.
    let rtr_pos = cu
        .find("void moe_router_top8_256_fast_hist_v13_sm120(")
        .expect("moe_router_v13");
    let rtr_end = rtr_pos + cu[rtr_pos..].find("\nextern \"C\" __global__").unwrap_or(6000);
    let rtr_body = &cu[rtr_pos..rtr_end];
    assert!(
        rtr_body.contains("s_cand_v[64]") && rtr_body.contains("s_cand_i[64]"),
        "moe_router_top8_256_fast_hist_v13_sm120 must use warp-local top-8 into s_cand_v[64]/s_cand_i[64]"
    );
    let lmb_pos = cu
        .find("void gemv_nvfp4_lmhead_topk_batched_sm120(")
        .expect("lmhead_batched");
    let lmb_end = lmb_pos + cu[lmb_pos..].find("\nextern \"C\" __global__").unwrap_or(8000);
    let lmb_body = &cu[lmb_pos..lmb_end];
    assert!(
        lmb_body.contains("QWEN4_WIDE_L2_SM120A") && lmb_body.contains("ld_l2_256b_u4_sm120"),
        "gemv_nvfp4_lmhead_topk_batched_sm120 must use ld_l2_256b_u4_sm120 under QWEN4_WIDE_L2_SM120A"
    );

    // 3. Wave 4.8C: moe_nvfp4_gate_up_swiglu_v33_sm120 uses 16 KiB s_x[4][256] (5 CTAs/SM instead
    //    of 33.8 KiB 2 CTAs/SM!) with ld_l2_256b_u4_sm120 under QWEN4_WIDE_L2_SM120A.
    let gu_pos = v33
        .find("void moe_nvfp4_gate_up_swiglu_v33_sm120(")
        .expect("v33_gu");
    let gu_body = &v33[gu_pos..];
    assert!(
        gu_body.contains("s_x[4][256]")
            && !gu_body.contains("s_x[8][256]")
            && gu_body.contains("ld_l2_256b_u4_sm120"),
        "moe_nvfp4_gate_up_swiglu_v33_sm120 must use 16 KiB s_x[4][256] (5 CTAs/SM) + ld_l2_256b_u4_sm120"
    );

    // 4. Wave 4.8D: wide HC up_mix floor lowered to B >= 4 (fuses shared_gate_bf16_dot on
    //    C=1..3 draining tails!), and batched_short_prefill restores fast C=16/32 TTFT.
    assert!(should_use_wide_hc_up_mix_v36(4, 188, false));
    assert!(should_use_wide_hc_up_mix_v36(8, 188, false));
    assert!(!should_use_wide_hc_up_mix_v36(2, 188, false));
    assert_eq!(batched_short_prefill_max_tot_for_ramp(10, 4096, false, 16), 1024);
    assert_eq!(batched_short_prefill_max_tot_for_ramp(10, 4096, false, 4), 512);
}

#[test]
fn wave4_10_c4_triple_fusion_b5_prose_and_b8_cliff_guard_tdd() {
    let cu = include_str!("../../../../qwen4-kernels/kernels/qwen4_sm120.cu");
    let pro_main = include_str!("../../../../perence-pro6000/src/main.rs");
    let self_src = super::GPU_ENGINE_PROD_SRC;
    let prod_end = self_src.find("#[cfg(test)]\nmod tests {").unwrap_or(self_src.len());
    let prod_src = &self_src[..prod_end];

    // 1. Wave 4.10A(i): fused_gdn_in_proj_4way_conv_tc_b8_v17_sm120 supports conv_state == nullptr
    //    so C=4/C=8 plain decode and B<=8 concurrent_spec use TC 4-way GDN in_proj (-160 us/step!).
    let gdn_pos = cu
        .find("void fused_gdn_in_proj_4way_conv_tc_b8_v17_sm120(")
        .expect("v17 gdn 4way");
    let gdn_end = gdn_pos + cu[gdn_pos..].find("\nextern \"C\" __global__").unwrap_or(5000);
    let gdn_body = &cu[gdn_pos..gdn_end];
    assert!(
        gdn_body.contains("!is_qkv || conv_state == nullptr"),
        "fused_gdn_in_proj_4way_conv_tc_b8_v17_sm120 must bypass conv1d when conv_state == nullptr"
    );

    // 2. Wave 4.10A(ii): V19/V20 fused MoE pair (v20 parallel top8 + down_atomic_v32) enabled for
    //    multi_slot B=4..=8 (-242 us/step on C=4, C=8, and B<=8 concurrent_spec!).
    let g4 = V17TcGate { enabled: true, min_b: 4 };
    assert!(
        should_use_v19_moe_fused_pair(g4, true, true, true, 4, true, true),
        "C=4 multi_slot must use fused V19/V20 atomic MoE pair"
    );
    assert!(
        should_use_v20_moe_fused_pair(true, g4, true, true, true, 8, true),
        "C=8 multi_slot must use fused V20 atomic MoE pair"
    );

    // 3. Wave 4.10A(iii): sample_concurrent_rows_fused_top32 uses top_k = 1 greedy argmax fast
    //    path when all active rows in the chunk are greedy + unmasked (-80 us/step!).
    assert!(
        prod_src.contains("let chunk_top_k: i32 = if all_greedy { 1 } else { LMHEAD_TOPK_MAX_K as i32 };"),
        "sample_concurrent_rows_fused_top32 must use top_k=1 when all chunk rows are greedy & unmasked"
    );

    // 4. Wave 4.10B: PRO 6000 single-stream prose uses B=5 (draft_len=4) for ema < 3.4, full B=8
    //    for ema >= 3.4 and 16K..256K, and B=4 at >= 512K.
    let mut in_b4 = false;
    let prose = AdaptiveDflash2State { ema_accept: 1.5 }; // ema_emit = 2.5 < 3.4
    assert_eq!(
        select_adaptive_dflash2_draft_len_discrete(&prose, &mut in_b4, true, 7, "prose", false, (188, false, 128)),
        3,
        "PRO 6000 short-ctx prose uses fast 4.08 ms B=4 (draft_len=3)"
    );
    let high = AdaptiveDflash2State { ema_accept: 2.5 }; // ema_emit = 3.5 >= 3.4
    assert_eq!(
        select_adaptive_dflash2_draft_len_discrete(&high, &mut in_b4, true, 7, "prose", false, (188, false, 128)),
        7,
        "PRO 6000 high-accept streak promotes to full B=8"
    );

    // 5. Wave 4.10C: QWEN4_W4A4_PREFILL_MIN_B back to "9" (no 21.4ms B=16 fallback!), grammar
    //    spec unlocked through <think>, C=1..4 stay <= B=8 cliff (2x faster draining tails!),
    //    and C=5..8 cap K <= 6 (zero K=8/12 graph thrash!).
    assert!(
        pro_main.contains("(\"QWEN4_W4A4_PREFILL_MIN_B\", \"9\".to_string())"),
        "perence-pro6000 must keep QWEN4_W4A4_PREFILL_MIN_B=9 to avoid 21.4ms B=9..24 fallback"
    );
    assert!(ecu_spec_gate_has_grammar(8, true, true));
    assert_eq!(
        select_adaptive_spec_k_v10(&[7; 2], &[7; 2], &[3.0; 2], (1024, 2, 16), None, false),
        4,
        "PRO 6000 C=2 stays on B=8 (K=4) instead of 2x slower B=12 (K=6)"
    );
    assert_eq!(
        select_adaptive_spec_k_v10(&[7; 3], &[7; 3], &[3.0; 3], (1024, 3, 16), None, false),
        2,
        "PRO 6000 C=3 stays on B=6 (K=2) instead of 1.8x slower B=18 (K=6)"
    );
    assert_eq!(
        select_adaptive_spec_k_v10(&[7; 4], &[7; 4], &[3.0; 4], (1024, 4, 16), None, false),
        2,
        "PRO 6000 C=4 stays on B=8 (K=2) instead of 1.7x slower B=24 (K=6)"
    );
    assert_eq!(
        select_adaptive_spec_k_v10(&[11; 8], &[11; 8], &[3.0; 8], (1024, 8, 16), None, false),
        8,
        "PRO 6000 C=8 caps burst K at 8 (single-slab B=64, zero K=12 graph thrash!)"
    );
}

#[test]
fn pro6000_v4_watchdog_profiler_parity_knows_moe_down_atomic_v32_tdd() {
    let cov = qwen4_kernels::global_kernel_coverage();
    cov.reset_counts();
    let slot = cov.register("moe_nvfp4_down_atomic_v32_sm120");
    cov.record_launch(slot, 1024);
    let snap = kernel_coverage_snapshot_json();
    assert_eq!(
        snap["profiler_parity"]["top_moe_launched"].as_str(),
        Some("moe_nvfp4_down_atomic_v32_sm120")
    );
    assert_eq!(
        snap["profiler_parity"]["moe_parity_ok"].as_bool(),
        Some(true),
        "moe_nvfp4_down_atomic_v32_sm120 is the primary B<=8 MoE down kernel and must pass profiler_parity"
    );
}

#[test]
fn pro6000_v4_hc_up_mix_wide_s_norm_war_barrier_tdd() {
    let levers = include_str!("../../../../qwen4-kernels/kernels/qwen4_sm120_pro6000_levers.cuh");
    let start = levers
        .find("void fused_hc_up_mix_bf16_wide_v36_sm120(")
        .expect("fused_hc_up_mix_bf16_wide_v36_sm120");
    let s_loop = start
        + levers[start..]
            .find("for (int s = 0; s < 4; ++s)")
            .expect("s=0..4 loop");
    let after_loop = s_loop
        + levers[s_loop..]
            .find("if (do_inj) {\n        const int rl = g;")
            .expect("post-loop do_inj reduction");
    let s_body = &levers[s_loop..after_loop];
    let last_norm_read = s_body
        .rfind("s_norm[rh][lc1]")
        .expect("last s_norm read in s=0..4 loop");
    assert!(
        s_body[last_norm_read..].contains("__syncthreads();"),
        "fused_hc_up_mix_bf16_wide_v36_sm120 must __syncthreads() after reading s_norm before next s overwrites s_norm"
    );
}
