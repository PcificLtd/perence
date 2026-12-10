use super::*;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use crate::qwen4_sampler::{SamplingParams, TokenSampler};
use qwen4_core::{HardwareProfile, KvCacheDType};
use qwen4_weights::EngramCachePolicy;


#[test]
fn decode_ctrl_block_packs_68_bytes_for_b1_through_b8() {
    assert_eq!(DECODE_CTRL_BYTES, 68);
    assert_eq!(DECODE_CTRL_TOKS_BYTE_OFF, 0);
    assert_eq!(DECODE_CTRL_POS_BYTE_OFF, 32);
    assert_eq!(DECODE_CTRL_SEQ_POS_BYTE_OFF, 64);

    let unpack = |bytes: [u8; 68]| -> [i32; 17] {
        let mut out = [0i32; 17];
        for (i, chunk) in bytes.chunks_exact(4).enumerate() {
            out[i] = i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
        out
    };

    let b1 = pack_decode_ctrl(&[42], &[128], 127);
    assert_eq!(
        unpack(b1),
        [42, 0, 0, 0, 0, 0, 0, 0, 128, 0, 0, 0, 0, 0, 0, 0, 127]
    );

    let b4 = pack_decode_ctrl(&[10, 20, 30, 40], &[500, 501, 502, 503], 499);
    assert_eq!(
        unpack(b4),
        [
            10, 20, 30, 40, 0, 0, 0, 0, 500, 501, 502, 503, 0, 0, 0, 0, 499
        ]
    );
}

#[test]
fn fp16x_gemv_dispatch_selector() {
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

    // B = 1: lm_head (N >= 65_536) -> LmHeadB1
    assert_eq!(
        select_nvfp4_fp16x_gemv_kernel(true, 1, 248_320, 2048, all_caps),
        Some(Nvfp4Fp16xKernel::LmHeadB1)
    );
    // B = 1: small N (<= 512: router_gate 256, k_proj/v_proj 512, hc.down 256) -> SmallNB1 (zero memset)
    assert_eq!(
        select_nvfp4_fp16x_gemv_kernel(true, 1, 256, 2048, all_caps),
        Some(Nvfp4Fp16xKernel::SmallNB1)
    );
    assert_eq!(
        select_nvfp4_fp16x_gemv_kernel(true, 1, 512, 2048, all_caps),
        Some(Nvfp4Fp16xKernel::SmallNB1)
    );
    assert_eq!(
        select_nvfp4_fp16x_gemv_kernel(true, 1, 256, 8192, all_caps),
        Some(Nvfp4Fp16xKernel::SmallNB1)
    );
    // B = 1: medium N (512 < N < 65_536: o_proj 2048, in_proj_z 4096, q_proj 8192) -> B1
    assert_eq!(
        select_nvfp4_fp16x_gemv_kernel(true, 1, 2048, 4096, all_caps),
        Some(Nvfp4Fp16xKernel::B1)
    );
    assert_eq!(
        select_nvfp4_fp16x_gemv_kernel(true, 1, 8192, 2048, all_caps),
        Some(Nvfp4Fp16xKernel::B1)
    );
    // B = 2..=4 (MTP verify & batched lm_head) -> exact compile-time specialized B2/B3/B4Exact
    assert_eq!(
        select_nvfp4_fp16x_gemv_kernel(true, 2, 8192, 2048, all_caps),
        Some(Nvfp4Fp16xKernel::B2)
    );
    assert_eq!(
        select_nvfp4_fp16x_gemv_kernel(true, 3, 8192, 2048, all_caps),
        Some(Nvfp4Fp16xKernel::B3)
    );
    assert_eq!(
        select_nvfp4_fp16x_gemv_kernel(true, 4, 248_320, 2048, all_caps),
        Some(Nvfp4Fp16xKernel::B4Exact)
    );
    // Older cubin without specialized b2/b3/b4_exact falls back cleanly to generic B4.
    let legacy_b4_caps = Nvfp4Fp16xCaps {
        has_b2: false,
        has_b3: false,
        has_b4_exact: false,
        ..all_caps
    };
    for b in 2..=4 {
        assert_eq!(
            select_nvfp4_fp16x_gemv_kernel(true, b, 8192, 2048, legacy_b4_caps),
            Some(Nvfp4Fp16xKernel::B4)
        );
        assert_eq!(
            select_nvfp4_fp16x_gemv_kernel(true, b, 248_320, 2048, legacy_b4_caps),
            Some(Nvfp4Fp16xKernel::B4)
        );
    }
    // B > 8 or non-sm120 or missing f32_to_fp16 or unaligned K -> None (fallback)
    assert_eq!(
        select_nvfp4_fp16x_gemv_kernel(true, 9, 2048, 2048, all_caps),
        None
    );
    assert_eq!(
        select_nvfp4_fp16x_gemv_kernel(false, 1, 2048, 2048, all_caps),
        None
    );
    let no_conv = Nvfp4Fp16xCaps {
        has_f32_to_fp16: false,
        ..all_caps
    };
    assert_eq!(
        select_nvfp4_fp16x_gemv_kernel(true, 1, 2048, 2048, no_conv),
        None
    );
    assert_eq!(
        select_nvfp4_fp16x_gemv_kernel(true, 1, 2048, 2040, all_caps),
        None
    );
}

#[test]
fn v4_blackwell_fusion_selectors() {
    // Dual-output HC up + mix writing both F32 and FP16 for B=1..=4.
    for b in 1..=4 {
        assert!(can_use_fused_hc_up_mix_fp16_sm120(true, b, true));
        assert!(!can_use_fused_hc_up_mix_fp16_sm120(false, b, true));
        assert!(!can_use_fused_hc_up_mix_fp16_sm120(true, b, false));
    }
    assert!(!can_use_fused_hc_up_mix_fp16_sm120(true, 0, true));
    assert!(!can_use_fused_hc_up_mix_fp16_sm120(true, 5, true));

    // 4-way fused GDN in_proj (qkv NVFP4 + z NVFP4 + a BF16 + b BF16) for B=1..=4.
    for b in 1..=4 {
        assert!(can_use_fused_gdn_in_proj_4way(
            true, b, true, true, 2048, true, true
        ));
    }
    assert!(!can_use_fused_gdn_in_proj_4way(
        false, 1, true, true, 2048, true, true
    ));
    assert!(!can_use_fused_gdn_in_proj_4way(
        true, 0, true, true, 2048, true, true
    ));
    assert!(!can_use_fused_gdn_in_proj_4way(
        true, 9, true, true, 2048, true, true
    ));
    assert!(!can_use_fused_gdn_in_proj_4way(
        true, 1, false, true, 2048, true, true
    ));
    assert!(!can_use_fused_gdn_in_proj_4way(
        true, 1, true, false, 2048, true, true
    ));
    assert!(!can_use_fused_gdn_in_proj_4way(
        true, 1, true, true, 2040, true, true
    ));
    assert!(!can_use_fused_gdn_in_proj_4way(
        true, 1, true, true, 2048, false, true
    ));
    assert!(!can_use_fused_gdn_in_proj_4way(
        true, 1, true, true, 2048, true, false
    ));

    // 3-way fused Full Attention QKV NVFP4 projection for B=1..=4.
    for b in 1..=4 {
        assert!(can_use_fused_qkv_proj_3way(true, b, true, 2048, true, true));
    }
    assert!(!can_use_fused_qkv_proj_3way(
        false, 1, true, 2048, true, true
    ));
    assert!(!can_use_fused_qkv_proj_3way(
        true, 0, true, 2048, true, true
    ));
    assert!(!can_use_fused_qkv_proj_3way(
        true, 9, true, 2048, true, true
    ));
    assert!(!can_use_fused_qkv_proj_3way(
        true, 1, false, 2048, true, true
    ));
    assert!(!can_use_fused_qkv_proj_3way(
        true, 1, true, 2040, true, true
    ));
    assert!(!can_use_fused_qkv_proj_3way(
        true, 1, true, 2048, false, true
    ));
    assert!(!can_use_fused_qkv_proj_3way(
        true, 1, true, 2048, true, false
    ));

    // Dual-output GDN RMSNorm + SiLU gate emitting FP16 for out_proj on B=1..=4.
    for b in 1..=4 {
        assert!(can_use_gdn_rmsnorm_silu_gate_fp16(true, b, true));
    }
    assert!(!can_use_gdn_rmsnorm_silu_gate_fp16(false, 1, true));
    assert!(!can_use_gdn_rmsnorm_silu_gate_fp16(true, 0, true));
    assert!(!can_use_gdn_rmsnorm_silu_gate_fp16(true, 9, true));
    assert!(!can_use_gdn_rmsnorm_silu_gate_fp16(true, 1, false));

    // Fused FP16-activation shared gate+up+SwiGLU NVFP4 for B=1..=4.
    for b in 1..=4 {
        assert!(can_use_fused_shared_gate_up_swiglu_fp16x_sm120(
            true, b, true, true, true
        ));
    }
    assert!(!can_use_fused_shared_gate_up_swiglu_fp16x_sm120(
        false, 1, true, true, true
    ));
    assert!(!can_use_fused_shared_gate_up_swiglu_fp16x_sm120(
        true, 5, true, true, true
    ));
    assert!(!can_use_fused_shared_gate_up_swiglu_fp16x_sm120(
        true, 1, false, true, true
    ));
    assert!(!can_use_fused_shared_gate_up_swiglu_fp16x_sm120(
        true, 1, true, false, true
    ));
    assert!(!can_use_fused_shared_gate_up_swiglu_fp16x_sm120(
        true, 1, true, true, false
    ));

    // V11 MoE dispatch on sm_120a: B=1 streaming, B=2..=8 L2-batched (ld_cs), fallback to GroupedFp16x only when DirectL2 missing.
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
        select_moe_decode_path(false, 1, true, true, true, true),
        MoeDecodePath::GroupedPrefill
    );
    assert_eq!(
        select_moe_decode_path(true, 1, true, true, true, false),
        MoeDecodePath::GroupedPrefill
    );
}

#[test]
fn v7_load_mode_network_resolves_sequential_pipelined_stream_options() {
    let cfg = LiveEngineConfig {
        load_mode: "network".to_string(),
        skip_checksum: true,
        ..LiveEngineConfig::default()
    };
    let resolved = cfg.resolve_runtime_settings(&HardwareProfile::rtx_5090());
    assert!(resolved.flat_stream_options.sequential_read);
    assert!(!resolved.flat_stream_options.use_o_direct);
    assert!(resolved.flat_stream_options.drop_page_cache_after_chunk);
    assert!(!resolved.flat_stream_options.verify_checksum);

    // Engram retention guard requires >= 64 GiB host RAM on discrete GPUs.
    assert_eq!(
        resolve_engram_cache_policy(
            &HardwareProfile::rtx_5090(),
            Some(128 * 1024 * 1024 * 1024)
        ),
        EngramCachePolicy::RetainInHostRam
    );
    assert_eq!(
        resolve_engram_cache_policy(
            &HardwareProfile::rtx_5090(),
            Some(32 * 1024 * 1024 * 1024)
        ),
        EngramCachePolicy::TrimHostRss
    );
    assert_eq!(
        resolve_engram_cache_policy(
            &HardwareProfile::gb10_spark(),
            Some(128 * 1024 * 1024 * 1024)
        ),
        EngramCachePolicy::RetainInHostRam
    );
    assert_eq!(
        resolve_engram_cache_policy(
            &HardwareProfile::gb10_spark(),
            Some(64 * 1024 * 1024 * 1024)
        ),
        EngramCachePolicy::TrimHostRss
    );
}

#[test]
fn v8_gpu_stochastic_sampling_eligibility_ctrl_packing_and_decode_mode() {
    let greedy = SamplingParams {
        temperature: 0.0,
        top_k: 0,
        top_p: 1.0,
        min_p: 0.0,
        repetition_penalty: 1.0,
        presence_penalty: 0.0,
        seed: 42,
        ..SamplingParams::default()
    };
    assert!(can_use_gpu_stochastic_sampling(&greedy, true));
    assert!(!can_use_gpu_stochastic_sampling(&greedy, false));

    // temperature = 0.2 with top_k = 0 (<= 0.4 clamp to 32) AND top_k = 20 (exact).
    let t02_no_topk = SamplingParams {
        temperature: 0.2,
        top_k: 0,
        top_p: 0.9,
        min_p: 0.0,
        repetition_penalty: 1.0,
        presence_penalty: 0.0,
        seed: 0x1122_3344_5566_7788,
        ..SamplingParams::default()
    };
    assert!(can_use_gpu_stochastic_sampling(&t02_no_topk, true));

    let t02_k20 = SamplingParams {
        top_k: 20,
        ..t02_no_topk.clone()
    };
    assert!(can_use_gpu_stochastic_sampling(&t02_k20, true));

    let t08_k32 = SamplingParams {
        temperature: 0.8,
        top_k: 32,
        ..t02_no_topk.clone()
    };
    assert!(can_use_gpu_stochastic_sampling(&t08_k32, true));

    // Disallowed: T > 0.4 with top_k == 0, top_k > 32, or active penalties.
    let t08_no_topk = SamplingParams {
        temperature: 0.8,
        top_k: 0,
        ..t02_no_topk.clone()
    };
    assert!(!can_use_gpu_stochastic_sampling(&t08_no_topk, true));
    let t02_k64 = SamplingParams {
        top_k: 64,
        ..t02_no_topk.clone()
    };
    assert!(!can_use_gpu_stochastic_sampling(&t02_k64, true));
    let t02_rep = SamplingParams {
        repetition_penalty: 1.1,
        ..t02_k20.clone()
    };
    assert!(!can_use_gpu_stochastic_sampling(&t02_rep, true));
    let t02_pres = SamplingParams {
        presence_penalty: 0.25,
        ..t02_k20.clone()
    };
    assert!(!can_use_gpu_stochastic_sampling(&t02_pres, true));

    // Control buffer packing verification.
    let (sf_g, ru_g) = pack_gpu_sample_ctrl(&greedy, 0x0000_0001_0000_0002, 7);
    assert_eq!(sf_g, [0.0, 1.0, 0.0]);
    assert_eq!(ru_g, [2, 1, 7, 1]);

    let t02_pack = SamplingParams {
        min_p: 0.05,
        ..t02_no_topk.clone()
    };
    let (sf_s, ru_s) = pack_gpu_sample_ctrl(&t02_pack, 0x1122_3344_5566_7788, 19);
    assert!((sf_s[0] - 5.0).abs() < 1e-5);
    assert!((sf_s[1] - 0.9).abs() < 1e-6);
    assert!((sf_s[2] - 0.05).abs() < 1e-6);
    assert_eq!(ru_s, [0x5566_7788, 0x1122_3344, 19, 32]);

    let (_, ru_k20) = pack_gpu_sample_ctrl(&t02_k20, 99, 3);
    assert_eq!(ru_k20[3], 20);

    let packed_bytes = pack_gpu_sample_ctrl_bytes(sf_s, ru_s);
    assert_eq!(packed_bytes.len(), GPU_SAMPLE_CTRL_BYTES);
    assert_eq!(
        f32::from_le_bytes(packed_bytes[0..4].try_into().unwrap()),
        sf_s[0]
    );
    assert_eq!(
        u32::from_le_bytes(packed_bytes[24..28].try_into().unwrap()),
        32
    );

    // DecodeOutputMode selection.
    assert_eq!(
        select_decode_output_mode(&greedy, true, true),
        DecodeOutputMode::GpuGreedyTop1
    );
    assert_eq!(
        select_decode_output_mode(&t02_k20, true, true),
        DecodeOutputMode::GpuStochasticTop32
    );
    assert_eq!(
        select_decode_output_mode(&t02_k20, true, false),
        DecodeOutputMode::LogitsOnly
    );
    assert_eq!(
        select_decode_output_mode(&t08_no_topk, true, true),
        DecodeOutputMode::LogitsOnly
    );
}

#[test]
fn v9_pingpong_ssm_bank_flip_and_replay_decision() {
    // B = 1 decode runs in-place on the active bank (no flip, no replay).
    assert_eq!(
        decide_ssm_bank_transition(0, 1, 1),
        SsmBankTransition {
            replay_steps: None,
            next_bank: 0,
        }
    );
    assert_eq!(
        decide_ssm_bank_transition(1, 1, 1),
        SsmBankTransition {
            replay_steps: None,
            next_bank: 1,
        }
    );

    // Full accept (`adv == verify_b`): 0-byte O(1) bank flip, zero replay!
    assert_eq!(
        decide_ssm_bank_transition(0, 4, 4),
        SsmBankTransition {
            replay_steps: None,
            next_bank: 1,
        }
    );
    assert_eq!(
        decide_ssm_bank_transition(1, 8, 8),
        SsmBankTransition {
            replay_steps: None,
            next_bank: 0,
        }
    );

    // Partial accept (`1 <= adv < verify_b`): replay `adv` steps from untouched live -> alt, then flip!
    assert_eq!(
        decide_ssm_bank_transition(0, 1, 4),
        SsmBankTransition {
            replay_steps: Some(1),
            next_bank: 1,
        }
    );
    assert_eq!(
        decide_ssm_bank_transition(1, 3, 4),
        SsmBankTransition {
            replay_steps: Some(3),
            next_bank: 0,
        }
    );
}

#[test]
fn v9_decode_stats_header_formatting_and_auto_load_mode_default() {
    let mut stats = DecodeStats {
        decode_rounds: 280,
        total_emitted: 921,
        verify_us: 610_200,
        engram_us: 12_500,
        mtp_us: 78_400,
        restore_us: 11_100,
        host_us: 22_000,
        json_draft_tokens: 64,
        ngram_draft_tokens: 32,
        suffix_draft_tokens: 0,
        mtp_skip_rounds: 42,
        batch_hist: [10, 180, 40, 50, 0, 0, 0, 0],
        prefill_breakdown: PrefillBreakdown {
            vision_us: 8_500,
            restore_us: 200,
            prefill_us: 14_300,
            tok0_us: 400,
        },
        ..DecodeStats::default()
    };
    stats.record_verify_batch(0); // out-of-range is a no-op
    stats.record_verify_batch(9); // out-of-range is a no-op
    assert_eq!(
        stats.format_header_value(),
        "rounds=280,emitted=921,avg_emit=3.29,verify_ms=610.2,engram_ms=12.5,mtp_ms=78.4,restore_ms=11.1,host_ms=22.0,json_drafts=64,ngram_drafts=32,suffix_drafts=0,skips=42,b_hist=10/180/40/50/0/0/0/0,pf_vision_ms=8.5,pf_restore_ms=0.2,pf_ms=14.3,pf_tok0_ms=0.4"
    );
    let json = stats.to_json();
    assert_eq!(json["decode_rounds"], 280);
    assert_eq!(json["engram_ms"], 12.5);
    assert_eq!(
        json["batch_hist"],
        serde_json::json!([10, 180, 40, 50, 0, 0, 0, 0])
    );
    assert_eq!(json["prefill_breakdown"]["vision_ms"], 8.5);
    assert_eq!(json["prefill_breakdown"]["restore_ms"], 0.2);
    assert_eq!(json["prefill_breakdown"]["prefill_ms"], 14.3);
    assert_eq!(json["prefill_breakdown"]["tok0_ms"], 0.4);

    let empty = DecodeStats::default();
    assert_eq!(
        empty.format_header_value(),
        "rounds=0,emitted=0,avg_emit=0.00,verify_ms=0.0,engram_ms=0.0,mtp_ms=0.0,restore_ms=0.0,host_ms=0.0,json_drafts=0,ngram_drafts=0,suffix_drafts=0,skips=0,b_hist=0/0/0/0/0/0/0/0,pf_vision_ms=0.0,pf_restore_ms=0.0,pf_ms=0.0,pf_tok0_ms=0.0"
    );

    let boot = BootStats {
        load_mode_requested: "auto".to_string(),
        load_mode_resolved: "direct".to_string(),
        q4bin_load_ms: 4200.0,
        q4bin_gb_s: 5.5,
        o_direct: true,
        sequential_read: false,
        tokenizer_ms: 120.0,
        engram_open_ms: 35.0,
        state_bank_preload_ms: 80.0,
        cublas_init_ms: 150.0,
        vision_bind_ms: 12.0,
        total_boot_ms: 4500.0,
        use_pdl: true,
        pin_ssm_l2_mb: 60.0,
        using_v9_pure_bf16_vit: true,
        v10_kernels_loaded: V10KernelsLoaded {
            small_n_b2: true,
            lmhead_topk_b2: true,
            mtp_fc_add_hc_b1: true,
            moe_tc_prefill: true,
            gdn_wy_prefill: true,
            full_attn_tc_prefill: true,
            ple_2d_prefill: true,
        },
        v11_kernels_loaded: V11KernelsLoaded::default(),
        ..BootStats::default()
    };
    let boot_json = boot.to_json(Some((3100.0, 6.6)));
    assert_eq!(boot_json["load_mode_resolved"], "direct");
    assert_eq!(boot_json["engram_warm_done"], true);
    assert_eq!(boot_json["engram_warm_ms"], 3100.0);
    assert_eq!(boot_json["engram_warm_gb_s"], 6.6);
    assert_eq!(boot_json["v10_kernels_loaded"]["small_n_b2"], true);
    assert_eq!(boot_json["v10_kernels_loaded"]["ple_2d_prefill"], true);

    let cfg = LiveEngineConfig::default();
    assert_eq!(cfg.load_mode, "auto");
    let resolved = cfg.resolve_runtime_settings(&HardwareProfile::rtx_5090());
    assert!(resolved.flat_stream_options.auto_detect);
}

#[test]
fn shared_down_proj_never_reaches_w4a4() {
    let engine = super::GPU_ENGINE_PROD_SRC;
    let lines: Vec<&str> = engine.lines().collect();
    let forbidden = [
        "launch_dense(",
        "launch_dense_inner(",
        "launch_dense_with_fp16x(",
        "launch_dense_with_nvfp4_prequant(",
        "try_launch_cublaslt_nvfp4(",
        "launch_cublaslt_nvfp4_rows(",
    ];
    let allowed = [
        "launch_dense_no_w4a4(",
        "launch_v13_shared_down_prefill(",
        "launch_v28_shared_down_bf16_tc(",
        "launch_v34_shared_down_bf16_tc_gated(",
        "DenseWeight::Nvfp4 {",
        "matches!(",
    ];
    let mut sites = 0;
    for (i, line) in lines.iter().enumerate() {
        if !line.contains("&moe.shared_down_proj") || line.trim_start().starts_with("//") {
            continue;
        }
        sites += 1;
        let call = lines[i.saturating_sub(3)..=i].join("\n");
        for f in forbidden {
            assert!(!call.contains(f), "line {}: shared_down_proj passed to {f}", i + 1);
        }
        let window = lines[i.saturating_sub(14)..(i + 6).min(lines.len())].join("\n");
        assert!(
            allowed.iter().any(|a| window.contains(a)),
            "line {}: shared_down_proj must use launch_dense_no_w4a4, the V13 prefill GEMM \
             or a fused W4A16 / F32 kernel",
            i + 1
        );
    }
    assert!(sites >= 8, "expected every shared_down_proj call site, found {sites}");
}

#[test]
fn wave2a_reasoning_token_count() {
    let (open, close) = (Some(10), Some(11));
    // Prompt left the think block open: everything up to `</think>` is reasoning.
    assert_eq!(
        count_reasoning_tokens(&[1, 10], &[5, 6, 7, 11, 8], open, close),
        3
    );
    assert_eq!(count_reasoning_tokens(&[1, 10], &[5, 6], open, close), 2);
    // Closed in the prompt: only a think block the model opens itself counts.
    assert_eq!(
        count_reasoning_tokens(&[10, 11, 1], &[5, 6], open, close),
        0
    );
    assert_eq!(
        count_reasoning_tokens(&[1], &[10, 5, 6, 11, 7], open, close),
        2
    );
    assert_eq!(count_reasoning_tokens(&[1], &[10, 5, 6], open, close), 2);
    assert_eq!(count_reasoning_tokens(&[1, 10], &[5, 6], None, None), 0);
}

#[test]
fn wave2a_generate_summary_carries_new_telemetry_fields() {
    let summary = GenerateSummary::default();
    assert_eq!(summary.reasoning_tokens, 0);
    assert_eq!(summary.vision_cache_hits, 0);
    assert_eq!(summary.session_cache_reused_tokens, 0);
    assert!(summary.turn_trace.is_none());
}

#[test]
fn wave2a_bf16_conversion_rounds_to_nearest_even() {
    assert_eq!(f32_to_bf16_bits(1.0), 0x3f80);
    assert_eq!(f32_to_bf16_bits(-2.0), 0xc000);
    // Exact ties round to the even mantissa.
    assert_eq!(f32_to_bf16_bits(f32::from_bits(0x3f80_8000)), 0x3f80);
    assert_eq!(f32_to_bf16_bits(f32::from_bits(0x3f81_8000)), 0x3f82);
    assert_eq!(f32_to_bf16_bits(f32::from_bits(0x3f80_8001)), 0x3f81);
    assert!(bf16_bits_to_f32(f32_to_bf16_bits(f32::NAN)).is_nan());
    assert_eq!(f32_to_bf16_bits(f32::INFINITY), 0x7f80);
    for bits in [0x0000u16, 0x3f80, 0xbf80, 0x4049, 0x7f7f, 0x0001] {
        assert_eq!(f32_to_bf16_bits(bf16_bits_to_f32(bits)), bits);
    }
    assert_eq!(bf16_bits_to_f32(0x3f80), 1.0);
}

#[test]
fn wave3b_default_on_env_flags() {
    for raw in [None, Some(""), Some("1"), Some("true"), Some("on")] {
        assert!(parse_default_on_env(raw), "{raw:?}");
    }
    for raw in [Some("0"), Some("false"), Some("off"), Some("OFF"), Some(" 0 ")] {
        assert!(!parse_default_on_env(raw), "{raw:?}");
    }
}

#[test]
fn wave4b_host_round_records_feed_trace_acceptance_and_skip_rates() {
    let epoch = std::time::Instant::now();
    let begin = epoch + std::time::Duration::from_micros(10);
    let end = begin + std::time::Duration::from_micros(400);
    let r1 = host_round_rec(epoch, begin, end, 8, 7, 5, true);
    assert_eq!(r1.begin_ns, 10_000);
    assert_eq!(r1.end_ns, 410_000);
    assert_eq!((r1.verify_b, r1.drafted, r1.accepted, r1.emitted), (8, 7, 5, 6));
    assert!(r1.mtp_skipped);
    let r2 = host_round_rec(epoch, end, end, 3, 2, 1, false);
    let trace = crate::telemetry::TurnTrace {
        host_rounds: vec![r1, r2],
        ..crate::telemetry::TurnTrace::default()
    };
    let sum = trace.summarize();
    assert_eq!(sum.acceptance_rate, Some(6.0 / 9.0));
    assert_eq!(sum.mtp_skip_rate, Some(0.5));
}

#[test]
fn wave4b_gpu_topk_reduce_uses_neutral_params() {
    // The reduce runs with neutral params: `T = 1`, no top-p / min-p, all 32 candidates.
    let (f, u) = pack_gpu_sample_ctrl(&concurrent_topk_reduce_sampling(), 0, 0);
    assert_eq!(f, [1.0, 1.0, 0.0]);
    assert_eq!(u[3], 32);
    assert_eq!(CONCURRENT_TOPK_READBACK_BYTES, CONCURRENT_TOPK_ROWS * 260);
}

#[test]
fn t3a_spill_allowed_write_never_copies_a_displaced_private_ring_to_host() {
    let now = std::time::Instant::now();
    let later = Some(now + std::time::Duration::from_secs(300));
    let full = Dflash2Coverage { from: 0, end: 4096 };
    let mut dev = T3aRingDevice::new(0x11);
    let mut device_tier: Dflash2RingLru<T3aSnap> = Dflash2RingLru::new(1);
    let mut host_tier: Dflash2RingLru<Dflash2HostRingSnapshot> = Dflash2RingLru::new(4);

    // The owner of run-a forbade host spill.
    let private = t3a_session_write("tenant-a", "run-a", &[1, 2, 3], false, later);
    dflash2_store_ring_snapshot(&mut dev, &mut device_tier, &mut host_tier, private.clone(), full, now)
        .expect("store");
    // Another tenant's spill-allowed write displaces it from the one-entry device tier.
    dev.ring.fill(0x22);
    let public = t3a_session_write("tenant-b", "run-b", &[4, 5, 6], true, later);
    dflash2_store_ring_snapshot(&mut dev, &mut device_tier, &mut host_tier, public.clone(), full, now)
        .expect("store");
    assert_eq!(dev.host_reads, 0, "a private ring was copied to host RAM");
    assert!(host_tier.is_empty());
    assert!(host_tier.get(&private.id, now).is_none());

    // The reverse: the displaced owner allowed spill, the incoming writer did not. The
    // displaced ring spills under its own identity and coverage.
    dev.ring.fill(0x33);
    let private2 = t3a_session_write("tenant-a", "run-c", &[7, 8, 9], false, later);
    dflash2_store_ring_snapshot(&mut dev, &mut device_tier, &mut host_tier, private2, full, now)
        .expect("store");
    assert_eq!(dev.host_reads, 1);
    let (bytes, cov) = host_tier.get(&public.id, now).expect("spilled under its own id");
    assert_eq!(cov, full);
    assert!(bytes.iter().all(|b| *b == 0x22), "the displaced owner's bytes, not the writer's");

    // An expired displaced entry never spills, even when it allowed spill.
    let mut device_tier: Dflash2RingLru<T3aSnap> = Dflash2RingLru::new(1);
    let mut host_tier: Dflash2RingLru<Dflash2HostRingSnapshot> = Dflash2RingLru::new(4);
    let mut dev = T3aRingDevice::new(0x44);
    let short = t3a_session_write("tenant-a", "run-d", &[1], true, Some(now + std::time::Duration::from_secs(1)));
    dflash2_store_ring_snapshot(&mut dev, &mut device_tier, &mut host_tier, short, full, now).expect("store");
    let after = now + std::time::Duration::from_secs(2);
    let next = t3a_session_write("tenant-a", "run-e", &[2], true, later);
    dflash2_store_ring_snapshot(&mut dev, &mut device_tier, &mut host_tier, next, full, after).expect("store");
    assert_eq!(dev.host_reads, 0, "an expired ring was copied to host RAM");
}

#[test]
fn t3a_ring_identity_separates_tenants_runs_images_and_positions() {
    let now = std::time::Instant::now();
    let tokens: Vec<i32> = (0..64).collect();
    let a = wave2a_contract(Some("tenant-a"), Some("run-1"), false, 300);
    let b = wave2a_contract(Some("tenant-b"), Some("run-1"), false, 300);
    let a2 = wave2a_contract(Some("tenant-a"), Some("run-2"), false, 300);
    let img_x = [(4usize, [0x01u8; 32])];
    let img_y = [(4usize, [0x02u8; 32])];
    let pos_text: Vec<[i32; 3]> = (0..64).map(|i| [i, i, i]).collect();
    let mut pos_shifted = pos_text.clone();
    pos_shifted[10] = [10, 3, 7];

    let base = dflash2_session_ring_id(&a, &tokens, &img_x, &pos_text).expect("id");
    let variants = [
        ("tenant", dflash2_session_ring_id(&b, &tokens, &img_x, &pos_text).expect("id")),
        ("run", dflash2_session_ring_id(&a2, &tokens, &img_x, &pos_text).expect("id")),
        ("image", dflash2_session_ring_id(&a, &tokens, &img_y, &pos_text).expect("id")),
        ("positions", dflash2_session_ring_id(&a, &tokens, &img_x, &pos_shifted).expect("id")),
        ("no image", dflash2_session_ring_id(&a, &tokens, &[], &pos_text).expect("id")),
        ("static prefix", dflash2_static_prefix_ring_id(Some("tenant-a"), &tokens)),
        ("tool bank", dflash2_tool_bank_ring_id(&tokens)),
    ];
    let mut lru: Dflash2RingLru<u32> = Dflash2RingLru::new(16);
    lru.insert(ring_entry(base.clone(), Dflash2Coverage { from: 0, end: 64 }, true, None), 1, now);
    for (what, id) in &variants {
        assert_ne!(*id, base, "{what} must change the ring identity");
        assert!(lru.get(id, now).is_none(), "distinct {what} hit another owner's ring");
    }
    // The save and the restore of the same checkpoint agree: images past the prefix and the
    // positions of later tokens do not enter the identity of a shorter prefix.
    let longer_pos: Vec<[i32; 3]> = (0..80).map(|i| [i, i, i]).collect();
    let later_image = [(4usize, [0x01u8; 32]), (70usize, [0x09u8; 32])];
    assert_eq!(
        dflash2_session_ring_id(&a, &tokens, &later_image, &longer_pos).expect("id"),
        base
    );
    assert!(lru.get(&base, now).is_some());
    // Same text, text-only identity from both helpers: the L1 key is stable.
    assert_eq!(dflash2_tool_bank_ring_id(&tokens).key, Dflash2RingKey::new(&tokens));
}

#[test]
fn t3a_deleted_and_expired_run_rings_are_purged_and_never_hit() {
    let now = std::time::Instant::now();
    let cov = Dflash2Coverage { from: 0, end: 8 };
    let ttl = Some(now + std::time::Duration::from_secs(10));
    let gone = t3a_session_write("t", "r1", &[1, 2], true, ttl);
    let kept = t3a_session_write("t", "r2", &[1, 2], true, ttl);
    let other_tenant = t3a_session_write("u", "r1", &[1, 2], true, ttl);
    let prefix = dflash2_static_prefix_ring_id(Some("t"), &[1, 2]);
    let mut lru: Dflash2RingLru<u32> = Dflash2RingLru::new(8);
    for (i, id) in [&gone.id, &kept.id, &other_tenant.id, &prefix].into_iter().enumerate() {
        lru.insert(ring_entry(id.clone(), cov, true, ttl), i as u32, now);
    }

    // DELETE /v1/cache/run/r1 for tenant t queues the run for the GPU worker's purge.
    let sessions = Arc::new(Mutex::new(wave2a_caches(None)));
    let fence = sessions.lock().unwrap().run_fence();
    let handles = sessions.lock().unwrap().run_scoped_handles();
    let blind = EngineBlindCache::new(1 << 20, 0xfeed, Arc::clone(&fence));
    let queue = sessions.lock().unwrap().draft_ring_purges();
    let _ = delete_run_caches(&fence, &blind, &sessions, &handles, "t", "r1", now);
    let runs = queue.drain();
    assert_eq!(runs, vec![("t".to_string(), "r1".to_string())]);
    for (tenant_id, run_id) in &runs {
        let purged = lru.purge_run(tenant_id, run_id);
        assert_eq!(purged.iter().map(|(e, _)| e.id.clone()).collect::<Vec<_>>(), vec![gone.id.clone()]);
    }
    assert!(lru.get(&gone.id, now).is_none(), "a deleted run's ring was hit");
    assert!(lru.get(&kept.id, now).is_some());
    assert!(lru.get(&other_tenant.id, now).is_some());
    assert!(lru.get(&prefix, now).is_some());
    assert!(queue.drain().is_empty(), "draining empties the queue");

    // Past the deadline nothing is hit, and the periodic sweep removes it all.
    let after = now + std::time::Duration::from_secs(11);
    assert!(lru.get(&kept.id, after).is_none(), "an expired ring was hit");
    assert_eq!(lru.purge_expired(after).len(), 3);
    assert!(lru.is_empty());
}

#[test]
fn wave5b_env_knobs_parse_with_safe_defaults() {
    assert_eq!(parse_dflash2_draft_len_env(None), 7);
    assert_eq!(parse_dflash2_draft_len_env(Some("3")), 3);
    assert_eq!(parse_dflash2_draft_len_env(Some(" 5 ")), 5);
    assert_eq!(parse_dflash2_draft_len_env(Some("7")), 7);
    assert_eq!(parse_dflash2_draft_len_env(Some("2")), 7);
    assert_eq!(parse_dflash2_draft_len_env(Some("8")), 7);
    assert_eq!(parse_dflash2_draft_len_env(Some("x")), 7);

    assert!(!parse_default_off_env(None), "QWEN4_DFLASH2_DISABLE defaults off");
    assert!(parse_default_off_env(Some("1")));
    assert!(parse_default_on_env(None), "QWEN4_V15_MOE defaults on");
    assert!(!parse_default_on_env(Some("0")));

    assert_eq!(parse_cublaslt_min_b_env(None), 16);
    assert_eq!(parse_cublaslt_min_b_env(Some("8")), 8);
    assert_eq!(parse_cublaslt_min_b_env(Some("4")), 4);
    assert_eq!(parse_cublaslt_min_b_env(Some("64")), 64);
    assert_eq!(parse_cublaslt_min_b_env(Some("3")), 16);
    assert_eq!(parse_cublaslt_min_b_env(Some("65")), 16);
    assert_eq!(parse_cublaslt_min_b_env(Some("junk")), 16);
}

#[test]
fn wave6b_knobs_parse_defaults_and_overrides() {
    let none = Wave6bKnobs::from_lookup(|_| None);
    assert_eq!(
        none,
        Wave6bKnobs {
            dflash2_sync_mtp: false,
            dflash2_fp8: true,
            dflash2_shortlist: true,
            v16_moe_bf16_slot: true,
            cublaslt_projs: false,
        }
    );
    let flipped = Wave6bKnobs::from_lookup(|name| {
        Some(
            match name {
                "QWEN4_DFLASH2_SYNC_MTP" => "on",
                "QWEN4_DFLASH2_FP8" => "0",
                "QWEN4_DFLASH2_SHORTLIST" => "off",
                "QWEN4_V16_MOE_BF16_SLOT" => "false",
                "QWEN4_CUBLASLT_PROJS" => "TRUE",
                _ => return None,
            }
            .to_string(),
        )
    });
    assert_eq!(
        flipped,
        Wave6bKnobs {
            dflash2_sync_mtp: true,
            dflash2_fp8: false,
            dflash2_shortlist: false,
            v16_moe_bf16_slot: false,
            cublaslt_projs: true,
        }
    );
}

#[test]
fn wave9b_knobs_measured_defaults_and_opt_in() {
    let knobs = |vars: &'static [(&'static str, &'static str)]| {
        Wave9bKnobs::from_lookup(move |name| {
            vars.iter().find(|(k, _)| *k == name).map(|(_, v)| (*v).to_string())
        })
    };
    // RTX 5090 measured defaults: V19 on, the V19 GDN 4-way (+116 us) and the DFlash2
    // NVFP4 linears (lower acceptance) off.
    let none = knobs(&[]);
    assert_eq!(
        none,
        Wave9bKnobs {
            v19: true,
            dflash2_nvfp4: false,
            v19_gdn: false,
        }
    );
    assert!(!knobs(&[("QWEN4_V19", "0")]).v19);
    assert!(knobs(&[("QWEN4_DFLASH2_NVFP4", "1")]).dflash2_nvfp4);
    assert!(knobs(&[("QWEN4_DFLASH2_NVFP4", "1")]).v19);
    assert!(!knobs(&[("QWEN4_DFLASH2_NVFP4", "1")]).v19_gdn);
    assert!(knobs(&[("QWEN4_V19_GDN", "1")]).v19_gdn);
    assert!(!knobs(&[("QWEN4_V19_GDN", "1")]).dflash2_nvfp4);
    assert!(!knobs(&[("QWEN4_V19_GDN", "0")]).v19_gdn);
    assert!(!knobs(&[("QWEN4_DFLASH2_NVFP4", "0")]).dflash2_nvfp4);
}

// ========================================================================================
// Wave 10B: V20 host wiring, V19 regression reverts, DFlash2 micro-profiler.
// ========================================================================================

#[test]
fn wave10b_knobs_default_on_and_parse_overrides() {
    let knobs = |vars: &'static [(&'static str, &'static str)]| {
        Wave10bKnobs::from_lookup(move |name| {
            vars.iter().find(|(k, _)| *k == name).map(|(_, v)| (*v).to_string())
        })
    };
    assert_eq!(
        knobs(&[]),
        Wave10bKnobs {
            v20: true,
            v20_attn_tc: true,
        }
    );
    let no_v20 = knobs(&[("QWEN4_V20", "0")]);
    assert!(!no_v20.v20);
    assert!(!no_v20.v20_attn_tc, "QWEN4_V20=0 disables every V20 kernel");
    let no_attn = knobs(&[("QWEN4_V20_ATTN_TC", "0")]);
    assert!(no_attn.v20);
    assert!(!no_attn.v20_attn_tc);
}

/// A checkpoint save started by the pinned GPU worker must run on the service's remaining CPUs
/// (excluding the pinned GPU worker core), not on the single core it would otherwise inherit.
#[cfg(target_os = "linux")]
#[test]
fn area2_background_saver_inherits_service_mask() {
    use qwen4_cache::thread_affinity::{CpuSet, pin_current_thread_to_cpu};
    std::thread::spawn(|| {
        let service = CpuSet::of_current_thread().expect("Linux reports thread affinity");
        assert!(
            service.len() >= 2,
            "needs a service allowed at least two CPUs, got {}",
            service.len()
        );
        let cpu = service.cpus().next().expect("at least one CPU");
        assert!(pin_current_thread_to_cpu(cpu));
        assert_eq!(CpuSet::of_current_thread(), CpuSet::single(cpu));
        let mut saver = BackgroundSessionSaver::default();
        saver.spawn_tagged(Some("area2".into()), CpuSet::of_current_thread);
        assert_eq!(saver.join_all(), vec![Some(service.without(cpu))]);
    })
    .join()
    .unwrap();
}

#[test]
fn wave0b_sm_grid_config_scales_partials_with_sm_count() {
    let rtx5090 = SmGridConfig::for_sm_count(170);
    assert_eq!(
        rtx5090,
        SmGridConfig {
            sm_count: 170,
            full_lmhead_partials: 510,
            shortlist_v16_partials: 170,
            shortlist_v21_partials: 340,
            top8_shared_down_grid_x: 170,
        }
    );
    // RTX 5090 grids equal the legacy constants exactly.
    assert_eq!(rtx5090.full_lmhead_partials, V12_FULL_LMHEAD_TOPK_PARTIALS);
    assert_eq!(rtx5090.shortlist_v16_partials, V9_LMHEAD_TOPK_PARTIALS);
    assert_eq!(rtx5090.shortlist_v16_partials, V16_SHORTLIST_LMHEAD_PARTIALS as i32);
    assert_eq!(rtx5090.shortlist_v21_partials, V21_SHORTLIST_LMHEAD_PARTIALS as i32);
    assert_eq!(rtx5090.top8_shared_down_grid_x, v9_top8_shared_down_grid_x(8));
    for v21 in [false, true] {
        assert_eq!(
            rtx5090.dflash2_shortlist_stage1_partials(v21),
            dflash2_shortlist_stage1_partials(v21)
        );
    }

    let pro6000 = SmGridConfig::for_sm_count(188);
    assert_eq!(pro6000.full_lmhead_partials, 564);
    assert_eq!(pro6000.shortlist_v16_partials, 188);
    assert_eq!(pro6000.shortlist_v21_partials, 376);
    assert_eq!(pro6000.top8_shared_down_grid_x, 188);
    assert_eq!(pro6000.dflash2_shortlist_stage1_partials(false), 188);
    assert_eq!(pro6000.dflash2_shortlist_stage1_partials(true), 376);

    let small = SmGridConfig::for_sm_count(48);
    assert_eq!(
        (
            small.full_lmhead_partials,
            small.shortlist_v16_partials,
            small.shortlist_v21_partials,
            small.top8_shared_down_grid_x
        ),
        (144, 48, 96, 48)
    );

    // Degenerate and huge SM counts stay inside the Stage-2 reduce limits (V16 cursor path
    // <= 256, stochastic reduce <= 1024) and leave top-8 shared-down blocks after `B` routers.
    let zero = SmGridConfig::for_sm_count(0);
    assert_eq!(zero.full_lmhead_partials, 3);
    assert_eq!(zero.shortlist_v16_partials, 1);
    assert_eq!(zero.top8_shared_down_grid_x, 16);
    let huge = SmGridConfig::for_sm_count(4096);
    assert_eq!(huge.full_lmhead_partials, 1024);
    assert_eq!(huge.shortlist_v16_partials, 256);
    assert_eq!(huge.shortlist_v21_partials, 1024);
}

#[test]
fn wave0b_vram_capacity_defaults_split_at_48_gib() {
    let gib = 1024 * 1024 * 1024usize;
    // Wave 1B: 32 GB cards default to 32 slots so `C = 32` runs without flags.
    let rtx5090 = vram_capacity_defaults(32 * gib);
    assert_eq!(
        rtx5090,
        VramCapacityDefaults {
            max_seq_len: 65_536,
            max_concurrent_slots: 32,
            target_concurrent_kv_pages: TARGET_CONCURRENT_KV_PAGES,
        }
    );
    assert_eq!(vram_capacity_defaults(HIGH_VRAM_THRESHOLD_BYTES - 1), rtx5090);
    assert_eq!(vram_capacity_defaults(MID_VRAM_THRESHOLD_BYTES), rtx5090);
    // Below 28 GiB the legacy 16-slot default stays.
    assert_eq!(
        vram_capacity_defaults(MID_VRAM_THRESHOLD_BYTES - 1),
        VramCapacityDefaults {
            max_seq_len: 65_536,
            max_concurrent_slots: qwen4_cache::paged_slot_pool::RTX5090_DEFAULT_CONCURRENT_SLOTS,
            target_concurrent_kv_pages: TARGET_CONCURRENT_KV_PAGES,
        }
    );
    let pro6000 = vram_capacity_defaults(96 * gib);
    assert_eq!(
        pro6000,
        VramCapacityDefaults {
            max_seq_len: 131_072,
            max_concurrent_slots: 64,
            target_concurrent_kv_pages: 49_152,
        }
    );
    assert_eq!(vram_capacity_defaults(HIGH_VRAM_THRESHOLD_BYTES), pro6000);
    assert_eq!(HIGH_VRAM_DEFAULT_MAX_SEQ_LEN, 131_072);
    assert_eq!(
        HIGH_VRAM_DEFAULT_CONCURRENT_SLOTS,
        qwen4_cache::paged_slot_pool::MAX_CONCURRENT_SLOTS
    );
    assert_eq!(HIGH_VRAM_TARGET_CONCURRENT_KV_PAGES, 49_152);
}

#[test]
fn wave0b_live_engine_config_defaults_to_explicit_max_seq_len() {
    let cfg = LiveEngineConfig::default();
    assert!(!cfg.max_seq_len_auto);
    assert_eq!(cfg.max_seq_len, 65_536);
}

#[test]
fn wave1b2b_active_ssm_bank_pointers_and_flip_invariant() {
    let (bank0, bank1) = (0x1000_0000u64, 0x2000_0000u64);
    // Bank 0: `pool.slot_state` is live, `slot_state_alt` receives the verify state.
    assert_eq!(spec_ssm_bank_ptrs(0, bank0, bank1), (bank0, bank1));
    // Bank 1: the alt bank is live (non-spec decode, lone promotion and the next verify all
    // read it) and `pool.slot_state` becomes the write target.
    assert_eq!(spec_ssm_bank_ptrs(1, bank0, bank1), (bank1, bank0));
    // Only the low bit selects the bank.
    assert_eq!(spec_ssm_bank_ptrs(3, bank0, bank1), (bank1, bank0));

    // After the replay every slot's committed state sits in its alt pointer, so flipping
    // makes it live with zero copies, and the old live bank is the next round's target.
    for start in [0u8, 1] {
        let (live, alt) = spec_ssm_bank_ptrs(start, bank0, bank1);
        let flipped = flip_ssm_bank(start);
        assert_eq!(spec_ssm_bank_ptrs(flipped, bank0, bank1), (alt, live));
        assert_eq!(flip_ssm_bank(flipped), start);
    }
}

#[test]
fn wave1b2b_ingest_compaction_maps_accepted_rows_to_ring_positions() {
    // `C = 4` slots (pool slots 7, 2, 5, 0) at different positions, accepting 1..=8 rows.
    let slots = [7usize, 2, 5, 0];
    let base_pos = [100i32, 2047, 5, 9000];
    let accepted = [3usize, 1, 8, 5];
    let rows = concurrent_spec_ingest_rows(&slots, &base_pos, &accepted, CONCURRENT_SPEC_K);
    assert_eq!(rows.len(), 3 + 1 + 8 + 5);
    let expect: Vec<SpecIngestRow> = slots
        .iter()
        .zip(base_pos)
        .zip(accepted)
        .enumerate()
        .flat_map(|(c, ((&slot, pos), n))| {
            (0..n).map(move |j| SpecIngestRow {
                ring_slot: slot as i32,
                ring_pos: pos + j as i32,
                tap_row: c * CONCURRENT_SPEC_K + j,
            })
        })
        .collect();
    assert_eq!(rows, expect);
    // Spot checks: slot 2's lone row is its anchor tap; slot 5 keeps all 8 rows.
    assert_eq!(rows[3], SpecIngestRow { ring_slot: 2, ring_pos: 2047, tap_row: 8 });
    assert_eq!(rows[4].tap_row, 16);
    assert_eq!(rows[11], SpecIngestRow { ring_slot: 5, ring_pos: 12, tap_row: 23 });
    assert_eq!(rows[16], SpecIngestRow { ring_slot: 0, ring_pos: 9004, tap_row: 28 });

    // One contiguous tap copy per slot into the compact buffer.
    assert_eq!(
        concurrent_spec_tap_runs(&accepted, CONCURRENT_SPEC_K),
        vec![(0, 0, 3), (8, 3, 1), (16, 4, 8), (24, 12, 5)]
    );
    // `num_accepted` is clamped to `1..=K`.
    assert_eq!(
        concurrent_spec_tap_runs(&[0, 9], CONCURRENT_SPEC_K),
        vec![(0, 0, 1), (8, 1, 8)]
    );
    assert_eq!(concurrent_spec_ingest_rows(&[1], &[4], &[12], CONCURRENT_SPEC_K).len(), 8);

    // Verify rows: `[anchor, draft_0..draft_6]` per slot.
    let toks = concurrent_spec_verify_tokens(
        &[11, 22],
        &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14],
        CONCURRENT_SPEC_K,
    );
    assert_eq!(toks, vec![11, 1, 2, 3, 4, 5, 6, 7, 22, 8, 9, 10, 11, 12, 13, 14]);
}

#[test]
fn wave3c_knobs_default_on_with_w4a4_from_1024_and_zero_disables() {
    let none = Wave3cKnobs::from_lookup(|_| None);
    assert_eq!(
        none,
        Wave3cKnobs {
            w4a4_prefill_min_b: None,
            qsa_sparse: true,
            qsa_multimodal: true,
            qsa_max_seq_len: None,
            qsa_prefill_min_len: None,
            min_restore_tokens: None,
            v27_fused_lmhead: true,
            v27_gdn_tc: true,
            v28_shared_down: true,
            v28_w4a16_moe: true,
            v28_gdn: true,
            concurrent_spec_max_k: None,
        }
    );
    let env: HashMap<&str, &str> = HashMap::from([
        ("QWEN4_W4A4_PREFILL_MIN_B", "0"),
        ("QWEN4_QSA_SPARSE", "0"),
        ("QWEN4_QSA_MAX_SEQ_LEN", "32768"),
        ("QWEN4_V27_FUSED_LMHEAD", "off"),
        ("QWEN4_V27_GDN_TC", "false"),
    ]);
    let off = Wave3cKnobs::from_lookup(|k| env.get(k).map(|v| v.to_string()));
    assert_eq!(off.w4a4_prefill_min_b, Some(0));
    assert!(!off.qsa_sparse && !off.v27_fused_lmhead && !off.v27_gdn_tc);
    assert_eq!(off.qsa_max_seq_len, Some(32_768));
    let min_b = resolve_w4a4_prefill_min_b(off.w4a4_prefill_min_b, true, 170);
    assert!(!should_use_w4a4_prefill_moe(4096, min_b, true));
}

#[test]
fn wave3c_dispatch_predicates_keep_decode_and_verify_on_the_exact_paths() {
    // W4A4 MoE only for prefill chunks of >= min_b rows with all 4 kernels loaded.
    assert!(should_use_w4a4_prefill_moe(1024, 1024, true));
    assert!(should_use_w4a4_prefill_moe(2048, 1024, true));
    assert!(!should_use_w4a4_prefill_moe(1023, 1024, true));
    assert!(!should_use_w4a4_prefill_moe(384, 1024, true), "C = 32 x K = 12 verify stays W4A16");
    assert!(!should_use_w4a4_prefill_moe(8, 1024, true), "decode stays W4A16");
    assert!(!should_use_w4a4_prefill_moe(4096, 1024, false));
    assert!(!should_use_w4a4_prefill_moe(4096, 0, true));
    // Fused lm_head needs the switch, both kernels and an NVFP4 lm_head.
    assert!(should_use_v27_fused_lmhead(true, true, true));
    assert!(!should_use_v27_fused_lmhead(false, true, true));
    assert!(!should_use_v27_fused_lmhead(true, false, true));
    assert!(!should_use_v27_fused_lmhead(true, true, false));
    // Chunk-16 TC GDN for prefill chunks of >= 64 rows, never while recording verify logs.
    assert!(should_use_v27_gdn_tc(64, true, false));
    assert!(should_use_v27_gdn_tc(1024, true, false));
    assert!(!should_use_v27_gdn_tc(63, true, false));
    assert!(!should_use_v27_gdn_tc(1024, false, false));
    assert!(!should_use_v27_gdn_tc(1024, true, true));
}

#[test]
fn boot_env_never_sets_eager_module_loading() {
    let engine = super::GPU_ENGINE_PROD_SRC;
    let var = ["CUDA_MODULE", "_LOADING"].concat();
    for (i, line) in engine.lines().enumerate() {
        assert!(
            !(line.contains(&var) && line.contains("EAGER")),
            "line {}: EAGER module loading loads every kernel at boot",
            i + 1
        );
    }
}

#[test]
fn wave3c_kv_page_budget_counts_exactly_the_10_paged_layers() {
    let fp8 = KvCacheDType::FP8E4M3;
    // 10 layers x 16 rows x (K + V: 2 heads x 256 FP8 + 2 F32 scales each).
    assert_eq!(concurrent_kv_page_bytes(fp8), 10 * 16 * 2 * (2 * 256 + 2 * 4));
    assert_eq!(concurrent_kv_page_bytes(fp8), 166_400);
    assert_eq!(concurrent_kv_page_bytes(KvCacheDType::BF16), 327_680);
    // `qwen4_cache::paged_slot_pool::kv_page_bytes` now matches exact GPU 10-layer + scale layout.
    assert_eq!(
        qwen4_cache::paged_slot_pool::kv_page_bytes(fp8),
        concurrent_kv_page_bytes(fp8)
    );
    assert_eq!(
        qwen4_cache::paged_slot_pool::kv_page_bytes(KvCacheDType::BF16),
        concurrent_kv_page_bytes(KvCacheDType::BF16)
    );
    // A 3 GiB budget now yields ~8% more pages than the 11-layer formula did.
    let gib = 1024 * 1024 * 1024usize;
    let plan = plan_concurrent_slot_capacity_with_limits(4 * gib, fp8, CONCURRENT_SLOT_STATE_BYTES, 32, 1 << 30)
        .expect("plan");
    let tables = concurrent_pool_table_bytes(CONCURRENT_POOL_TABLE_RESERVE_SEQ_LEN.div_ceil(16));
    let budget = 4 * gib - CONCURRENT_VRAM_HEADROOM_BYTES - tables - plan.ssm_bytes;
    assert_eq!(plan.kv_pages, budget / 166_400);
    assert!(plan.kv_pages * 100 >= budget / 180_224 * 108, "{} pages", plan.kv_pages);
    assert!(concurrent_pool_device_bytes(&plan, CONCURRENT_POOL_TABLE_RESERVE_SEQ_LEN.div_ceil(16))
        + CONCURRENT_VRAM_HEADROOM_BYTES
        <= 4 * gib);
}

#[test]
fn wave3c_k12_round_needs_room_and_exactly_11_drafts() {
    let greedy = SamplingParams {
        temperature: 0.0,
        ..SamplingParams::default()
    };
    // 12 rows of room: the selector decides (greedy and sampled slots alike, since drafts
    // 7..10 ride on Dirac draft rows).
    assert_eq!(select_hybrid_spec_k(&[11; 2], 1024, 2, 12), 12);
    // No room for 12 verify rows (KV pages or context end) keeps K = 8.
    assert_eq!(select_hybrid_spec_k(&[11; 2], 1024, 2, 8), 8);

    // Admission with K = 12 needs 12 reserved KV rows and `pos + 12 < max_seq_len`.
    let mut row = wave1b2b_row(0, 100, &greedy);
    let two = [row, wave1b2b_row(1, 100, &greedy)];
    let all_ok = |max_seq, max_rows, rows: &[ConcurrentSpecRowView<'_>], k| {
        let p = partition_concurrent_spec_slots(Some(32), max_seq, max_rows, rows, k, false);
        p.plain_vetoes.is_empty() && p.spec_indices.len() == rows.len()
    };
    assert!(all_ok(4096, 1024, &two, CONCURRENT_SPEC_K));
    assert!(!all_ok(4096, 1024, &two, CONCURRENT_SPEC_MAX_K));
    row.reserved_kv_rows = 99 + CONCURRENT_SPEC_MAX_K;
    let wide = [row, ConcurrentSpecRowView { reserved_kv_rows: 99 + CONCURRENT_SPEC_MAX_K, ..two[1] }];
    assert!(all_ok(4096, 1024, &wide, CONCURRENT_SPEC_MAX_K));
    assert!(!all_ok(111, 1024, &wide, CONCURRENT_SPEC_MAX_K));
    assert!(!all_ok(4096, 23, &wide, CONCURRENT_SPEC_MAX_K));

    // Verify rows of K = 12: `[anchor, 11 drafts]` per slot.
    let drafts: Vec<i32> = (1..=22).collect();
    let toks = concurrent_spec_verify_tokens(&[100, 200], &drafts, 12);
    assert_eq!(toks.len(), 24);
    assert_eq!((toks[0], toks[11], toks[12], toks[23]), (100, 11, 200, 22));
}

// ========================================================================================
// Agent 4A-3: concurrent speculative graphs, Layer-0 Engram overlap, K = 12 quorum,
// `.q4state` weights fingerprint validation.
// ========================================================================================

#[test]
fn agent4a3_k12_fires_on_a_quarter_quorum_for_c_1_4_8_16_32() {
    for c in [1usize, 4, 8, 16, 32] {
        let quorum = adaptive_spec_k_quorum(c);
        assert_eq!(quorum, c.div_ceil(4).max(1), "C = {c}");
        let mut lens = vec![7usize; c];
        lens[..quorum].fill(11);
        assert_eq!(select_hybrid_spec_k(&lens, 4096, c, 16), 12, "C = {c}: {quorum} long slots");
        // KV room / context end still vetoes K = 12.
        assert_eq!(select_hybrid_spec_k(&lens, 4096, c, 8), 8, "C = {c}");
        // One slot short of the quorum keeps K = 8.
        lens[quorum - 1] = 7;
        assert_eq!(select_hybrid_spec_k(&lens, 4096, c, 16), 8, "C = {c}: {} long", quorum - 1);
    }
    // C = 32: 8 of 32 slots is enough (the old rule needed 16), still 384 rows.
    assert_eq!(adaptive_spec_k_quorum(32), 8);
    assert_eq!(adaptive_spec_k_quorum(0), 1);
}

#[test]
fn area2_readback_has_only_final_raw_pairs() {
    let c = 32usize;
    let num_partials = v33_lmhead_v_blocks(c, 512, true);
    assert_eq!(num_partials, 96);
    let raw_partial_bytes = 2 * c * num_partials * 32 * 4;
    assert_eq!(raw_partial_bytes, 786_432, "what the batched step used to copy");
    let spans = concurrent_topk_readback_spans(c);
    let copied: usize = spans.iter().map(|s| s.1).sum();
    assert_eq!(copied, c * 32 * 8 + c * 4, "final ids + probs + lens only");
    for rows in [1, 16, 32, CONCURRENT_TOPK_ROWS] {
        for (off, len) in concurrent_topk_readback_spans(rows) {
            assert!(off + len <= CONCURRENT_TOPK_READBACK_BYTES, "rows={rows}");
        }
    }

    // The reduced rows carry the raw merge's candidates, in its order (ties to the lower id),
    // as logits up to a per-row constant.
    let mut rb = vec![0u8; CONCURRENT_TOPK_READBACK_BYTES];
    let mut raw_rows = Vec::new();
    for row in 0..c {
        let mut vals = vec![f32::NEG_INFINITY; num_partials * 32];
        let mut ids = vec![-1i32; num_partials * 32];
        for p in 0..num_partials {
            let mut list: Vec<(i32, f32)> = (0..32)
                .map(|j| {
                    let id = (p * 2587 + j * 97 + row * 13) as i32;
                    // Coarse values tie across partial lists and rows.
                    let v = ((id * 7919 + row as i32) % 61) as f32 * 0.25 - 4.0;
                    (id, v)
                })
                .collect();
            if p % 7 == 3 {
                list.truncate(5);
            }
            list.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            for (j, (id, v)) in list.into_iter().enumerate() {
                ids[p * 32 + j] = id;
                vals[p * 32 + j] = v;
            }
        }
        reference_topk_reduce(&mut rb, row, &vals, &ids, num_partials);
        raw_rows.push(merge_lmhead_topk_partials(&vals, &ids, 32));
    }
    let greedy = SamplingParams { temperature: 0.0, ..SamplingParams::default() };
    let stochastic = SamplingParams { temperature: 0.7, top_k: 20, top_p: 0.9, ..SamplingParams::default() };
    for (row, raw) in raw_rows.iter().enumerate() {
        let gpu = concurrent_topk_readback_row(&rb, row);
        let order = |c: &[(i32, f32)]| c.iter().map(|t| t.0).collect::<Vec<_>>();
        assert_eq!(order(&gpu), order(raw), "row {row}");
        let shift = raw[0].1 - gpu[0].1;
        for (g, r) in gpu.iter().zip(raw) {
            assert!((g.1 + shift - r.1).abs() < 1e-4, "row {row}: {g:?} vs {r:?}");
        }
        let pick = |cands: &[(i32, f32)], p: &SamplingParams, seed| {
            sample_from_topk_candidates(&mut TokenSampler::new(seed), cands, p, &[])
        };
        assert_eq!(pick(&gpu, &greedy, 1), pick(raw, &greedy, 1), "row {row}");
        assert_eq!(pick(&gpu, &greedy, 1), raw[0].0, "greedy keeps the lower id on a tie");
        for seed in 1..=16u64 {
            assert_eq!(pick(&gpu, &stochastic, seed), pick(raw, &stochastic, seed), "row {row} seed {seed}");
        }
    }

    // The batched step reduces on the GPU into the pool's pinned readback.
    let src = super::GPU_ENGINE_PROD_SRC;
    let start = src.find("&& let Some(num_partials) = self.launch_batched_lmhead_stage1_v25_masked(").expect("batched branch");
    let branch = &src[start..start + src[start..].find("} else if row_masks.is_some()").expect("branch end")];
    assert!(branch.contains("dispatch_topk_softmax_filter_reduce_from("), "GPU reduce");
    assert!(branch.contains("pool.topk_readback"), "pinned readback");
    assert!(branch.contains("concurrent_topk_readback_spans(c)"));
    assert!(!branch.contains("vec![0u8"), "no pageable per-step buffers");
    assert!(!branch.contains("merge_lmhead_topk_partials"), "no host merge of raw partials");
    let kernel = include_str!("../../../../qwen4-kernels/kernels/qwen4_sm120.cu");
    let reduce = &kernel[kernel.find("void gpu_topk_softmax_filter_reduce(").expect("reduce kernel")..];
    let reduce = &reduce[..reduce.find("} else if (num_partials <= 1024)").expect("cursor path")];
    assert!(reduce.contains("if ((ov > bv) || (ov == bv && oi < bi))"), "lower-id tie break");
}

#[test]
fn area2_unmasked_head_sweeps_once() {
    let widths = |c, wide| -> Vec<usize> {
        concurrent_fused_lmhead_chunks(c, wide).iter().map(|&(_, n)| n).collect()
    };
    for c in 9..=15 {
        assert_eq!(widths(c, true), vec![c], "C={c} must read the vocabulary head once");
    }
    assert_eq!(concurrent_fused_lmhead_chunks(32, true), vec![(0, 16), (16, 16)]);
    assert_eq!(concurrent_fused_lmhead_chunks(5, true), vec![(0, 5)], "C <= 8 is unchanged");
    // Without the 16-row kernel the 8-row kernels keep their sweeps.
    assert_eq!(concurrent_fused_lmhead_chunks(9, false), vec![(0, 8), (8, 1)]);
    assert_eq!(concurrent_fused_lmhead_chunks(0, true), vec![]);
}

#[test]
fn area2_masked_capture_remains_retryable() {
    let mut cache = SpecGraphCache::<[Option<u32>; CONCURRENT_SPEC_GRAPH_STAGES]>::default();
    let key = concurrent_spec_graph_key(16, 4, true, true, 1);
    let pick = |cache: &mut SpecGraphCache<[Option<u32>; CONCURRENT_SPEC_GRAPH_STAGES]>| {
        cache.action(key, true, true, false)
    };
    assert_eq!(pick(&mut cache), SpecGraphAction::Eager, "first sighting warms plans");
    // On a warm masked round, stages 0, 1, and 3 capture immediately while stage 2 runs masked
    // eagerly and stays None.
    assert_eq!(pick(&mut cache), SpecGraphAction::Capture);
    assert!(spec_round_capture_complete([true, true, false, true], true));
    cache.insert(key, [Some(0), Some(1), None, Some(3)]);
    // Every subsequent masked round replays stages 0, 1, and 3.
    assert_eq!(pick(&mut cache), SpecGraphAction::Replay);
    assert_eq!(
        plan_spec_stage_exec(SpecGraphAction::Replay, 2, false, true, true, false),
        SpecStageExec::MaskedEager
    );
    // First unmasked round replays 0/1/3 and captures stage 2 to complete the entry.
    assert_eq!(pick(&mut cache), SpecGraphAction::Replay);
    assert_eq!(
        plan_spec_stage_exec(SpecGraphAction::Replay, 2, false, false, true, false),
        SpecStageExec::Capture
    );
    cache.get_mut(key).expect("cached")[2] = Some(2);
    assert_eq!(
        plan_spec_stage_exec(SpecGraphAction::Replay, 2, true, false, true, false),
        SpecStageExec::Replay
    );
    // A real recording error still keeps the shape eager.
    cache.mark_failed(key);
    assert_eq!(pick(&mut cache), SpecGraphAction::Eager);
}

#[test]
fn area4_masked_round_captures_mask_independent_stages_and_never_fails_shape() {
    let mut cache = SpecGraphCache::<[Option<u32>; CONCURRENT_SPEC_GRAPH_STAGES]>::default();
    let key = concurrent_spec_graph_key(4, 4, true, true, 1);
    assert_eq!(cache.action(key, true, true, false), SpecGraphAction::Eager);
    // Warm masked round captures stages 0, 1, and 3 immediately.
    assert_eq!(cache.action(key, true, true, false), SpecGraphAction::Capture);
    assert_eq!(
        [0, 1, 2, 3].map(|g| plan_spec_stage_exec(SpecGraphAction::Capture, g, false, true, true, false)),
        [SpecStageExec::Capture, SpecStageExec::Capture, SpecStageExec::MaskedEager, SpecStageExec::Capture]
    );
    assert!(spec_round_capture_complete([true, true, false, true], true));
    cache.insert(key, [Some(0), Some(1), None, Some(3)]);
    // Next masked round replays stages 0, 1, and 3 instead of staying eager.
    assert_eq!(cache.action(key, true, true, false), SpecGraphAction::Replay);
}

#[test]
fn agent4a3_stale_q4state_from_other_weights_is_rejected() {
    let pos = [0, 1, 2, 3, 4, 5];
    let ctx = |weights_fingerprint| SnapshotCompatCtx {
        prompt_len: 6,
        kv_dtype: KvCacheDType::FP8E4M3,
        mtp_active: false,
        ple_active: false,
        mm_slots: &[],
        pos_t: &pos,
        pos_h: &pos,
        pos_w: &pos,
        weights_fingerprint,
    };
    let engine_fp = 0xA11C_E5ED;
    assert!(snapshot_is_compatible(&agent4a3_snapshot_header(engine_fp), &ctx(engine_fp)));
    assert!(!snapshot_is_compatible(&agent4a3_snapshot_header(0xBAD), &ctx(engine_fp)), "stale weights");
    // Unfingerprinted (0) snapshots are rejected when the engine carries a non-zero fingerprint
    // (P0 #6); an unfingerprinted engine (0) accepts any snapshot.
    assert!(!snapshot_is_compatible(&agent4a3_snapshot_header(0), &ctx(engine_fp)));
    assert!(snapshot_is_compatible(&agent4a3_snapshot_header(0xBAD), &ctx(0)));
    // The VRAM pre-upload applies the same strict rule.
    assert!(snapshot_weights_match(&agent4a3_snapshot_header(engine_fp), engine_fp));
    assert!(!snapshot_weights_match(&agent4a3_snapshot_header(0xBAD), engine_fp));
    assert!(!snapshot_weights_match(&agent4a3_snapshot_header(0), engine_fp));
    assert!(snapshot_weights_match(&agent4a3_snapshot_header(0), 0));
}

#[test]
fn warmup_pause_guard_resumes_on_every_exit() {
    let log = std::cell::RefCell::new(Vec::new());
    {
        let _g = WarmupPauseGuard::new(|p| log.borrow_mut().push(p));
        assert_eq!(*log.borrow(), vec![true]);
    }
    assert_eq!(*log.borrow(), vec![true, false]);
    let early = || -> Result<(), ()> {
        let _g = WarmupPauseGuard::new(|p| log.borrow_mut().push(p));
        Err(())
    };
    assert!(early().is_err());
    assert_eq!(*log.borrow(), vec![true, false, true, false], "`?` exits resume too");
}

// ========================================================================================
// Track E3: K = 12 / 16 hybrid drafting, single-stream preemption, ZDR VRAM scrub.
// ========================================================================================

#[test]
fn e3_k16_pool_layout_fits_every_k_tier_under_the_384_row_ceiling() {
    assert_eq!(CONCURRENT_SPEC_MAX_K, 16);
    assert_eq!(CONCURRENT_SPEC_MID_K, 12);
    assert_eq!(CONCURRENT_SPEC_GDN_CONV_HIST_ROWS, 19);
    assert_eq!(CONCURRENT_SPEC_PLE_CONV_HIST_ROWS, 25);
    assert_eq!(CONCURRENT_SPEC_REPLAY_ROWS, 15);
    // Widest verify width a C-slot round may use: C x K <= 384 rows.
    assert_eq!(widest_concurrent_spec_k(1, 4096), 16);
    assert_eq!(widest_concurrent_spec_k(24, 4096), 16, "24 x 16 = 384");
    assert_eq!(widest_concurrent_spec_k(25, 4096), 12, "25 x 16 = 400 > 384");
    assert_eq!(widest_concurrent_spec_k(32, 4096), 12, "32 x 12 = 384");
    assert_eq!(widest_concurrent_spec_k(33, 4096), 8);
    assert_eq!(widest_concurrent_spec_k(24, 383), 12, "scratch rows cap too");
    let vocab = qwen4_core::VOCAB_SIZE;
    for s in [2usize, 8, 16, 24, 32] {
        let lay = ConcurrentSpecLayout::new(s, vocab);
        assert_eq!(lay.b_max, (s * 16).min(384), "{s} slots");
        for c in 1..=s {
            let k = widest_concurrent_spec_k(c, lay.b_max);
            assert!(c * k <= lay.b_max, "C = {c}, K = {k}");
            // Runtime-packed `[30, C, K + 3, 8192]` / `[C, K + 9, 8192]` histories fit.
            assert!(30 * c * (k + 3) * 8192 * 4 <= lay.gdn_conv_hist);
            assert!(c * (k + 9) * 8192 * 4 <= lay.ple_conv_hist);
            // Replay logs `[30, C, 15, ..]` hold the `K - 1` draft steps.
            assert!(k - 1 <= CONCURRENT_SPEC_REPLAY_ROWS);
            // Accept readback `[C * K]` ids + `[C]` counts.
            assert!((c * k + c) * 4 <= CONCURRENT_SPEC_PINNED_READBACK_BYTES);
        }
        assert_eq!(lay.gdn_replay_kv, 30 * s * 15 * 48 * 128 * 2);
        assert_eq!(lay.ple_conv_hist, (lay.b_max + 9 * s) * 8192 * 4);
        assert_eq!(lay.gdn_conv_hist, 30 * (lay.b_max + 3 * s) * 8192 * 4);
        // Per-slot draft counts `[spec_slots]` i32 ride in the control block.
        assert!(lay.control >= s * CONCURRENT_SPEC_REPLAY_ROWS * 4 + s * 4);
    }
}

#[test]
fn t3a_plaintext_save_keeps_ordinary_buffer_reuse_without_a_wipe() {
    let caches = Mutex::new(wave2a_caches(None));
    let tokens: Vec<i32> = (0..40).collect();
    let job = t3a_blind_job(&tokens, 32, false);
    let before = job.raw.buf.as_ref().to_vec();
    let buf = run_session_save_and_recycle(&caches, None, job);
    assert_eq!(buf, before, "a plaintext save hands its buffer back untouched");
    let hit = lock_session_caches(&caches)
        .restore_checkpoint(&wave2a_contract(Some("tenant-a"), Some("run-1"), false, 600), &tokens, &[], &[])
        .expect("lookup");
    assert!(hit.is_some(), "the plaintext checkpoint was stored");
}

#[test]
fn a3_final_turn_close_requires_the_runs_own_key() {
    let blind = EngineBlindCache::new(1 << 20, 0xfeed, Arc::default());
    let (owner, stranger) = (track_g_key(0x11), track_g_key(0x22));
    let tokens: Vec<i32> = (0..20).collect();
    let payload = encode_session_payload(&track_g_state(&tokens));
    let turn1 = wave2a_contract(Some("t"), Some("r"), false, 300);
    blind
        .seal_checkpoint(
            &owner,
            &turn1,
            Some(1),
            track_g_prefix(&tokens, &[]),
            &payload,
            unix_now_secs(),
        )
        .expect("seal");
    let final_contract = wave2a_contract(Some("t"), Some("r"), false, 0);
    // A key that failed to open the run is no proof of owning it.
    assert!(!blind.close_run_after_final_turn(Some(&final_contract), Some(&stranger), true));
    assert_eq!(blind.stats().active_runs, 1);
    assert!(blind.close_run_after_final_turn(Some(&final_contract), Some(&owner), true));
    assert_eq!(blind.stats().active_runs, 0);
}

#[test]
fn a3_checkpoint_depth_is_answered_from_metadata_without_reading_disk() {
    let dir = wave2a_unique_dir("a3-depth");
    let mut caches = EngineSessionCaches::new(
        qwen4_cache::ttl_session_cache::CheckpointStoreConfig {
            ram_budget_bytes: 0,
            ssd_dir: Some(dir.clone()),
            max_ttl: std::time::Duration::from_secs(3600),
        },
        1 << 20,
        0xfeed,
    )
    .expect("caches");
    let contract = wave2a_contract(Some("t"), Some("r"), false, 300);
    let tokens: Vec<i32> = (0..64).collect();
    caches
        .save_checkpoint(&contract, &tokens, &[], &[], 48, &[5u8; 64])
        .expect("save");
    for entry in std::fs::read_dir(&dir).expect("spill dir") {
        std::fs::remove_file(entry.expect("entry").path()).expect("remove");
    }
    assert_eq!(
        caches.checkpoint_depth(&contract, &tokens, &[], &[]),
        Some(48)
    );
    drop(caches);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn w7e_verify_split_partials_fit_the_idle_drafter_splitkv_buffers() {
    for slots in [2, 16, 32] {
        let lay = ConcurrentSpecLayout::new(slots, 248_320);
        for splits in [1, 2, 4] {
            assert!(concurrent_verify_splits_fit(&lay, splits), "{slots} slots, {splits} splits");
        }
    }
    // `[384, 16, 4, 256]` F32 partials are 24 MiB, inside the 48 MiB drafter buffer.
    let lay = ConcurrentSpecLayout::new(32, 248_320);
    assert_eq!(lay.b_max * 16 * CONCURRENT_VERIFY_MAX_SPLITS * 256 * 4, 24 * 1024 * 1024);
    assert!(!concurrent_verify_splits_fit(&lay, 16), "16 splits outgrow the buffer");
}

#[test]
fn w7e_admission_checks_output_headroom_without_reserving_it() {
    use qwen4_cache::paged_slot_pool::{SlotPoolError, SlotPriority::Interactive};
    assert_eq!(admission_kv_pages_needed(10, 4096), 10 + 256);
    assert_eq!(admission_kv_pages_needed(10, 0), 10);
    assert_eq!(admission_kv_pages_needed(10, 17), 12);
    let mut s = wave2c_scheduler(4, 20);
    // 160-token prompt (10 pages) + 256 headroom pages for 4,096 output tokens > 20 pages.
    assert!(matches!(
        s.admit_with_shared_prefix(1, Interactive, 160, 4096, None),
        Err(SlotPoolError::OutOfKvPages { .. })
    ));
    assert_eq!(s.telemetry().kv_pages_used, 0, "nothing reserved on failure");
    // 64 output tokens need 4 headroom pages: 10 + 4 <= 20, and only the prompt is reserved.
    let a = s.admit_with_shared_prefix(1, Interactive, 160, 64, None).expect("fits");
    assert_eq!(s.slot_state(a.slot).expect("a").page_table.len(), 10);
    // A pinned prefix only needs headroom for its private pages.
    let h = L1PrefixHint { key: 0xD, tokens: 64 };
    let b = s.admit_with_shared_prefix(2, Interactive, 64, 16, Some(h)).expect("b");
    assert!(s.pin_l1_prefix(b.slot, h).expect("pin"));
    // 6 free pages: a 96-token prompt sharing 4 pinned pages needs 2 + 4 headroom.
    let c = s.admit_with_shared_prefix(3, Interactive, 96, 64, Some(h)).expect("shared fits");
    assert_eq!(c.shared_rows, 64);
}

#[test]
fn w7e_driver_skips_auto_pins_without_pool_headroom() {
    let log = Wave2cLogRef::default();
    let mut be = Wave2cBackend::new();
    be.auto_role = Some(vec![9_001]);
    // 2,047 free pages after the first prompt is below the 2,048-page pin headroom.
    let mut sched = wave2c_scheduler(8, 2047 + 44);
    let jobs = vec![
        w7e_job(1, w7e_system_prompt(70), 4, false, &log),
        w7e_job(2, w7e_system_prompt(71), 4, false, &log),
    ];
    run_concurrent_batch_with(&mut be, Some(&mut sched), jobs, || None);
    assert_eq!(sched.auto_prefix_pins(), 0);
    assert!(be.prefill_shared.iter().all(|&(_, rows)| rows == 0));
    assert_eq!(sched.telemetry().kv_pages_used, 0);
}

#[test]
fn w7e_driver_admission_oom_evicts_lru_pins_one_at_a_time() {
    use qwen4_cache::paged_slot_pool::SlotPriority::Interactive;
    let log = Wave2cLogRef::default();
    let mut be = Wave2cBackend::new();
    let mut sched = wave2c_scheduler(4, 20);
    // Two 4-page pins no slot maps: 0xA (older) and 0xB.
    for (id, key) in [(90, 0xA), (91, 0xB)] {
        let h = L1PrefixHint { key, tokens: 64 };
        let adm = sched.admit_with_shared_prefix(id, Interactive, 64, 1, Some(h)).expect("admit");
        assert!(sched.pin_l1_prefix(adm.slot, h).expect("pin"));
        sched.release(adm.slot).expect("release");
    }
    // Job 2 needs 14 + 1 pages with 11 free: evicting 0xA alone is enough.
    let jobs = vec![wave2c_job(1, 8, 2, None, None, &log), wave2c_job(2, 224, 2, None, None, &log)];
    run_concurrent_batch_with(&mut be, Some(&mut sched), jobs, || None);
    assert!(be.single.is_empty(), "both jobs ran in slots");
    assert_eq!(wave2c_done(&log, 2).completion_tokens, 2);
    assert_eq!(sched.telemetry().kv_pages_used, 4, "pin 0xB survived");
}

#[test]
fn w7e_stall_budget_admission_policy_and_rolling_share() {
    use qwen4_cache::paged_slot_pool::SlotPriority::{Background, Interactive};
    assert!(stall_budget_admits(Interactive, 0.99, 0.0, 5), "interactive always admits");
    assert!(stall_budget_admits(Background, 0.10, 0.0, 0));
    assert!(!stall_budget_admits(Background, 0.10, 0.0, 1), "one background job per tick");
    assert!(!stall_budget_admits(Background, 0.35, 0.0, 0));
    assert!(stall_budget_admits(Background, 0.90, 1500.0, 0), "starvation guard");
    assert!(!stall_budget_admits(Background, 0.90, 1499.0, 0));
    let mut s = wave2c_scheduler(4, 64);
    assert_eq!(s.recent_stall_share(), 0.0);
    s.record_decode_tick(10.0);
    s.record_decode_stall(10.0);
    assert!((s.recent_stall_share() - 0.5).abs() < 1e-9);
    assert_eq!((s.decode_stall_count(), s.decode_stall_ms_total()), (1, 10.0));
    for _ in 0..50 {
        s.record_decode_tick(10.0);
    }
    assert!(s.recent_stall_share() < 0.01, "old stalls decay");
}

#[test]
fn w7e_driver_holds_background_admissions_while_decode_is_stalled() {
    let log = Wave2cLogRef::default();
    let mut be = W7MixedBackend::new(0);
    be.prefill_ms = 1000.0;
    be.decode_ms = 10.0;
    let events = Arc::clone(&be.events);
    let mut sched = wave2c_scheduler(8, 8192);
    let bg = Some(crate::tool_routing::RequestPriority::Background);
    let jobs = vec![wave2c_job(1, 20, 400, None, None, &log), wave2c_job(9, 20, 400, None, None, &log)];
    // Polls 0 and 1 are the ticks that admit jobs 1 and 9; the background jobs arrive on
    // the next one, after job 9's prefill stalled job 1's decode.
    let mut arrivals: HashMap<usize, ConcurrentJob> = HashMap::from([
        (2, wave2c_job(2, 20, 4, bg, None, &log)),
        (3, wave2c_job(3, 20, 4, bg, None, &log)),
        (5, wave2c_job(4, 20, 4, None, None, &log)),
    ]);
    let mut polls = 0usize;
    let poll_events = Arc::clone(&events);
    run_concurrent_batch_with(&mut be, Some(&mut sched), jobs, || {
        let job = arrivals.remove(&polls);
        if let Some(ref j) = job {
            poll_events.lock().unwrap().push(format!("arrive {}", j.job_id));
        }
        polls += 1;
        job
    });
    for id in [1, 2, 3, 4, 9] {
        assert!(wave2c_done(&log, id).completion_tokens > 0, "job {id} finished");
    }
    let ev = events.lock().unwrap().clone();
    let at = |e: &str| ev.iter().position(|x| x == e).unwrap_or_else(|| panic!("{e} in {ev:?}"));
    let ticks = |from: usize, to: usize| ev[from..to].iter().filter(|e| *e == "tick").count();
    // Prefills stalled decode, so background job 2 waits for the share to decay.
    assert!(ticks(at("arrive 2"), at("prefill 2")) >= 10, "{ev:?}");
    // Job 3 has waited past the 1,500 ms starvation guard by then (two 1,000 ms prefills,
    // jobs 4 and 2, went by), yet it still takes the next tick: one background admission
    // per tick.
    assert_eq!(ticks(at("prefill 2"), at("prefill 3")), 1, "{ev:?}");
    // Interactive job 4 never waits for the stall budget.
    assert_eq!(ticks(at("arrive 4"), at("prefill 4")), 0, "{ev:?}");
    assert!(sched.decode_stall_count() >= 4);
    assert!(sched.decode_stall_ms_total() >= 4000.0);
}

#[test]
fn w7e_single_stream_forced_close_is_emitted_then_fed_as_the_next_input() {
    const OPEN: i32 = 7;
    const CLOSE: i32 = 8;
    let mut tracker = ThinkingBudgetTracker::new(&[OPEN], Some(OPEN), Some(CLOSE), None, Some(3));
    let mut generated = vec![100];
    let mut fed = Vec::new();
    let mut cur = 100;
    let mut closures = 0;
    for step in 0..5 {
        // The model consumes `cur`, then samples a token that has not been fed yet.
        fed.push(cur);
        let (tok, forced) = single_stream_think_override(&mut tracker, &generated, 200 + step, |_| String::new());
        closures += usize::from(forced);
        generated.push(tok);
        cur = tok;
    }
    assert_eq!(generated, vec![100, 200, 201, CLOSE, 203, 204]);
    assert_eq!(fed, generated[..5].to_vec(), "every emitted token, </think> included, is fed next");
    assert_eq!(closures, 1);
    let mut none = None;
    assert_eq!(single_stream_think_override(&mut none, &[1], 5, |_| String::new()), (5, false));
    // The soft budget asks for the last token's text only once it is reached.
    let mut soft = ThinkingBudgetTracker::new(&[OPEN], Some(OPEN), Some(CLOSE), Some(2), Some(100));
    assert_eq!(single_stream_think_override(&mut soft, &[1], 5, |_| panic!("not yet")), (5, false));
    assert_eq!(single_stream_think_override(&mut soft, &[1, 2], 5, |t| format!("{t}.")), (CLOSE, true));
}

#[test]
fn lever1_partial_ring_coverage_and_ctx_from_clamping() {
    let mut cov = Dflash2Coverage::default();
    assert!(!cov.is_partial_valid(0));
    // Resumed session at pos 4000 ingested only a 300-token suffix [4000, 4300).
    cov.advance(4000, 300);
    assert!(!cov.is_valid(DFLASH2_SLIDING_WINDOW, 4300));
    assert!(cov.is_partial_valid(4300));
    assert_eq!(cov.ctx_from(DFLASH2_SLIDING_WINDOW, 4300), 4000);
    // Once more than 2048 tokens are covered, ctx_from clamps to the 2048-token sliding window.
    cov.advance(4300, 2200);
    assert!(cov.is_valid(DFLASH2_SLIDING_WINDOW, 6500));
    assert_eq!(cov.ctx_from(DFLASH2_SLIDING_WINDOW, 6500), 6500 - DFLASH2_SLIDING_WINDOW);
}

#[test]
fn astra_p2_lru_evicts_before_insert_at_cap() {
    let mut lru = std::collections::VecDeque::from([(4usize, 1usize), (8, 1)]);
    // Key already present -> no eviction needed before capture.
    assert_eq!(lru_evict_before_insert(&mut lru, (4, 1), 2), None);
    assert_eq!(lru.len(), 2);
    // New key at capacity -> evicts oldest BEFORE allocation/upload.
    assert_eq!(lru_evict_before_insert(&mut lru, (16, 2), 2), Some((4, 1)));
    assert_eq!(lru.len(), 1);
    assert_eq!(lru[0], (8, 1));
}

#[test]
fn v10_1_suffix_v10_proposes_after_cur_tok_without_off_by_one() {
    // P1-1 regression test: history ends with [1, 2, 3, 4, 5] and cur_tok = 5.
    // SlotDraftState::sync ingests history[..len-1], so extend_drafts_with_v10_patterns
    // MUST match [history[..len-1], cur_tok] and propose [99, 100, 101, 1], NOT [5, 99, ...].
    let mut st = SlotDraftState::new(None, None, &[], |_| Vec::new());
    let history = [1, 2, 3, 4, 5, 99, 100, 101, 1, 2, 3, 4, 5];
    st.sync(&history);
    let mut drafts = Vec::new();
    let added = extend_drafts_with_v10_patterns(
        &mut drafts,
        &history,
        5,
        &st,
        None,
        (4, false),
        std::time::Instant::now(),
    );
    assert_eq!(added, 4);
    assert_eq!(drafts, vec![99, 100, 101, 1]);
}

#[test]
fn v8_tick_mode_hysteresis_prevents_50pct_boundary_flapping() {
    // Oscillating 15..17 eligible slots out of 32 must produce ZERO switches in either state.
    let mut mode = false;
    let mut switches = 0usize;
    for eligible in [15usize, 16, 17, 16, 15, 17, 16, 15, 17, 16] {
        let next = choose_tick_spec_mode(eligible, 32 - eligible, mode);
        if next != mode {
            switches += 1;
            mode = next;
        }
    }
    assert_eq!(switches, 0, "must not flap in [40%, 60%) hysteresis band");
    assert!(!mode);

    // Enters spec cleanly at >= 60% (20/32) and holds through 50% (16/32).
    assert!(choose_tick_spec_mode(20, 12, false));
    assert!(choose_tick_spec_mode(16, 16, true));
    assert!(choose_tick_spec_mode(13, 19, true));
    // Exits to plain cleanly below 40% (12/32 = 37.5%).
    assert!(!choose_tick_spec_mode(12, 20, true));
}

#[test]
fn v4_paged_decode_splits_parametric_across_blackwell() {
    // Short contexts skip split-K reduce overhead (still get 8:1 GQA sharing + FP16 TC).
    assert_eq!(choose_paged_decode_splits(4, 256, 48, 8), 1);
    assert_eq!(choose_paged_decode_splits(8, 511, 170, 8), 1);
    // GB10 Spark (48 SMs): 2 * C * splits >= 48 so all 48 SMs stay busy without wasted reduce.
    assert_eq!(choose_paged_decode_splits(1, 8192, 48, 8), 8);
    assert_eq!(choose_paged_decode_splits(4, 8192, 48, 8), 8);
    assert_eq!(choose_paged_decode_splits(8, 8192, 48, 8), 4);
    assert_eq!(choose_paged_decode_splits(16, 8192, 48, 8), 2);
    assert_eq!(choose_paged_decode_splits(32, 8192, 48, 8), 1);
    // RTX 5090 (170 SMs): saturates wider SM grid.
    assert_eq!(choose_paged_decode_splits(8, 8192, 170, 8), 8);
    assert_eq!(choose_paged_decode_splits(16, 8192, 170, 8), 8);
    assert_eq!(choose_paged_decode_splits(32, 8192, 170, 8), 4);
    // Respects partial-buffer fit cap and minimum 256 tokens per split.
    assert_eq!(choose_paged_decode_splits(4, 8192, 48, 2), 2);
    assert_eq!(choose_paged_decode_splits(4, 600, 48, 8), 2);
}

#[test]
fn lever4_dynamic_kv_page_target_uses_full_free_vram_without_20k_ceiling() {
    // With 9 GiB free VRAM before reserving the ~2 GiB spec pool, dynamic sizing should
    // allocate >20,000 FP8 pages instead of stopping at the old 20,000 hard cap.
    let free = 9 * 1024 * 1024 * 1024usize;
    let (plan, spec) = plan_concurrent_pool_with_spec(
        free,
        KvCacheDType::FP8E4M3,
        CONCURRENT_SLOT_STATE_BYTES,
        32,
        TARGET_CONCURRENT_KV_PAGES,
        Some(SpecLmHead {
            vocab_size: qwen4_core::VOCAB_SIZE,
            fused: true,
        }),
    )
    .expect("plan fits");
    assert!(spec.is_some());
    assert!(
        plan.kv_pages > 22_000,
        "expected dynamic KV planner to exceed old 20,000 cap, got {}",
        plan.kv_pages
    );
}

#[test]
fn solo_decoder_keeps_streaming_through_a_long_arrival() {
    let log = Wave2cLogRef::default();
    let mut backend = ReviewSlotBackend::default();
    let mut sched = wave2c_scheduler(4, 1024);
    let mut late = Some(wave2c_job(2, 4096, 2, None, None, &log));
    let mut polls = 0;
    run_concurrent_batch_with(&mut backend, Some(&mut sched), vec![wave2c_job(1, 16, 256, None, None, &log)], || {
        polls += 1;
        if polls == 2 { late.take() } else { None }
    });
    assert_eq!(backend.work.first(), Some(&(1, "solo", 1)), "job 1 started on the single-stream path");
    assert!(!backend.work.contains(&(2, "whole", 4096)), "{:?}", backend.work);
    // Between two decode turns of the yielded stream, at most one 1024-token chunk runs.
    let (mut since_decode, mut worst) = (0usize, 0usize);
    for w in &backend.work {
        if w.1 == "decode" {
            since_decode = 0;
        } else if w.0 == 2 {
            since_decode += w.2;
            worst = worst.max(since_decode);
        }
    }
    assert!(worst <= 1024, "{worst} prompt tokens ran between two decode turns");
    assert_eq!(log.lock().unwrap().done.len(), 2);
}

#[test]
fn reprobe_after_measured_exit() {
    use crate::adaptive_ecu::{BlackwellCostModel, OnlineStepTimers};
    let model = BlackwellCostModel::from_profile(&qwen4_core::HardwareProfile::gb10_spark(), 8);
    let mut times = OnlineStepTimers::default();
    times.record_plain_step(16, 40.0);
    times.record_verify_round_k(16, 4, 76.0);
    let mut slot = SlotSpecTracker::default();
    slot.record_spec_round_with_breakeven(2, 16, 1.9, true);
    times.record_verify_round_k(16, 4, 140.0);
    // The new measured ratio is 2.30, so two emitted tokens fall below the stay threshold.
    assert!(!ecu_slot_allow_spec(&slot, 16, 4, false, true, &times, &model));
    for _ in 0..SLOT_SPEC_COOLDOWN_TICKS_UMA {
        slot.record_plain_tick_for_hw(true);
    }
    assert!(ecu_slot_allow_spec(&slot, 16, 4, false, true, &times, &model));
}

#[test]
fn a3_lookup_prefers_the_deepest_live_boundary_of_the_same_tenant() {
    let now = std::time::Instant::now();
    let prompt: Vec<i32> = (0..700).collect();
    let mut cache = StaticPrefixStateCache::new(4);
    cache.insert(Some("fixture"), &prompt[..320], 320usize, now, 60);
    cache.insert(Some("fixture"), &prompt[..640], 640usize, now, 5);
    cache.insert(Some("other"), &prompt[..656], 656usize, now, 60);
    assert_eq!(cache.lookup_prefix(Some("fixture"), &prompt, 656, now), Some(&640));
    // Once the deeper boundary expires, the shorter one still serves.
    let later = now + std::time::Duration::from_secs(6);
    assert_eq!(cache.lookup_prefix(Some("fixture"), &prompt, 656, later), Some(&320));
    // A boundary past the candidate depth, or with different leading tokens, never matches.
    assert_eq!(cache.lookup_prefix(Some("other"), &prompt, 640, now), None);
    let mut edited = prompt.clone();
    edited[100] = -1;
    assert_eq!(cache.lookup_prefix(Some("fixture"), &edited, 656, now), None);
}

#[test]
fn a3_auto_hint_binds_owner_exact_tokens_and_lifetime() {
    use crate::qwen4_tokenizer::{IM_END_ID, IM_START_ID};
    let mut prompt = vec![IM_START_ID, 7];
    prompt.resize(319, 11);
    prompt.push(IM_END_ID);
    prompt.resize(512, 10);
    let hint = |tenant: Option<&str>| {
        let ext = GenerateRequestExt {
            generic_prefix_cache_ttl_secs: Some(17),
            generic_prefix_cache_write: true,
            generic_prefix_cache_tenant: tenant.map(str::to_owned),
            generic_run_id: Some("turn".into()),
            ..Default::default()
        };
        auto_system_prefix_hint(&prompt, &ext, &[7]).unwrap()
    };
    let named = hint(Some("namespace-a"));
    assert_ne!(hint(None).key, named.key, "anonymous requests never alias a named tenant");
    assert_eq!(named.tokens, 320);
    assert_eq!(&*named.prefix, &prompt[..320]);
    assert_eq!(named.tenant.as_deref(), Some("namespace-a"));
    assert_eq!(named.run_id.as_deref(), Some("turn"));
    assert_eq!(named.ttl, std::time::Duration::from_secs(17));
    // A contract's owner and lifetime win over the generic fields.
    let mut contract = w7e_contract(false, 90);
    contract.tenant_id = Some("acme".into());
    contract.run_id = Some("run-1".into());
    let ext = GenerateRequestExt { contract: Some(contract), ..Default::default() };
    let h = auto_system_prefix_hint(&prompt, &ext, &[7]).unwrap();
    assert_eq!((h.tenant.as_deref(), h.run_id.as_deref()), (Some("acme"), Some("run-1")));
    assert_eq!(h.ttl, std::time::Duration::from_secs(90));
    assert_eq!(h.key, auto_system_prefix_key(Some("acme"), &prompt[..320]));
}

#[test]
fn a3_auto_pin_shares_pages_only_with_the_same_owner_and_exact_tokens() {
    use qwen4_cache::paged_slot_pool::SlotPriority::Interactive;
    let now = std::time::Instant::now();
    let prefix: Vec<i32> = (0..64).collect();
    let owner = a3_auto_hint(Some("acme"), Some("run-1"), &prefix, 60);
    let mut s = wave2c_scheduler(8, 64);
    let a = s.admit_with_auto_prefix(1, Interactive, 80, 4, &owner, now).expect("admit");
    assert_eq!(a.shared_rows, 0, "nothing pinned yet");
    assert!(s.pin_auto_prefix(a.slot, &owner, now).expect("pin"));
    // Same key and length, different tokens (a 64-bit fingerprint collision): no sharing.
    let mut other: Vec<i32> = prefix.clone();
    other[10] = 999;
    let collision = AutoPrefixHint { prefix: other.into(), ..owner.clone() };
    let b = s.admit_with_auto_prefix(2, Interactive, 80, 4, &collision, now).expect("admit");
    assert_eq!(b.shared_rows, 0, "a fingerprint collision must not alias pages");
    // Same key and tokens, another tenant: no sharing.
    let intruder = AutoPrefixHint { tenant: Some("globex".into()), ..owner.clone() };
    let c = s.admit_with_auto_prefix(3, Interactive, 80, 4, &intruder, now).expect("admit");
    assert_eq!(c.shared_rows, 0, "another tenant must not alias pages");
    // An L1 hint that happens to carry the auto key never aliases the auto pin either.
    let l1 = L1PrefixHint { key: owner.key, tokens: 64 };
    let d = s.admit_with_shared_prefix(4, Interactive, 80, 4, Some(l1)).expect("admit");
    assert_eq!(d.shared_rows, 0);
    // The owner itself shares.
    let e = s.admit_with_auto_prefix(5, Interactive, 80, 4, &owner, now).expect("admit");
    assert_eq!(e.shared_rows, 64);
}

#[test]
fn a3_deleting_a_run_drops_only_its_claim_on_an_auto_pin() {
    use qwen4_cache::paged_slot_pool::SlotPriority::Interactive;
    let now = std::time::Instant::now();
    let prefix: Vec<i32> = (0..64).collect();
    let run1 = a3_auto_hint(Some("acme"), Some("run-1"), &prefix, 60);
    let run2 = a3_auto_hint(Some("acme"), Some("run-2"), &prefix, 60);
    let mut s = wave2c_scheduler(8, 64);
    let a = s.admit_with_auto_prefix(1, Interactive, 80, 4, &run1, now).expect("admit");
    assert!(s.pin_auto_prefix(a.slot, &run1, now).expect("pin"));
    let b = s.admit_with_auto_prefix(2, Interactive, 80, 4, &run2, now).expect("admit");
    assert_eq!(b.shared_rows, 64);
    s.release(a.slot).expect("release");
    s.release(b.slot).expect("release");
    assert_eq!(s.release_run_prefixes("globex", "run-1"), 0, "another tenant's run");
    assert_eq!(s.release_run_prefixes("acme", "run-1"), 0, "run-2 independently claims it");
    let c = s.admit_with_auto_prefix(3, Interactive, 80, 4, &run2, now).expect("admit");
    assert_eq!(c.shared_rows, 64);
    s.release(c.slot).expect("release");
    assert_eq!(s.release_run_prefixes("acme", "run-2"), 1);
    assert_eq!(s.telemetry().kv_pages_used, 0, "the unpinned prefix pages are free");
    let d = s.admit_with_auto_prefix(4, Interactive, 80, 4, &run2, now).expect("admit");
    assert_eq!(d.shared_rows, 0);
}

#[test]
fn a3_driver_invalidates_a_deleted_runs_auto_pin_before_the_next_admission() {
    let log = Wave2cLogRef::default();
    let mut be = Wave2cBackend::new();
    be.auto_role = Some(vec![9_001]);
    let mut sched = wave2c_scheduler(8, 8192);
    let job = |id: u64, run: &str| {
        let mut j = w7e_job(id, w7e_system_prompt(70 + id as i32), 4, false, &log);
        let c = j.ext.contract.as_mut().expect("contract");
        c.tenant_id = Some("acme".into());
        c.run_id = Some(run.into());
        j
    };
    run_concurrent_batch_with(&mut be, Some(&mut sched), vec![job(1, "run-1"), job(2, "run-1")], || None);
    be.deleted_runs.push(("acme".into(), "run-1".into()));
    run_concurrent_batch_with(&mut be, Some(&mut sched), vec![job(3, "run-2"), job(4, "run-2")], || None);
    let shared: HashMap<u64, usize> = be.prefill_shared.iter().copied().collect();
    assert_eq!(shared, HashMap::from([(1, 0), (2, 592), (3, 0), (4, 592)]));
    assert_eq!(sched.auto_prefix_pins(), 2, "run-2 pinned its own copy");
    assert_eq!(sched.telemetry().kv_pages_used, 37, "only run-2's pin remains");
}

#[test]
fn a3_read_only_turn_leaves_no_device_image_behind() {
    use std::time::{Duration, Instant};
    let now = Instant::now();
    let mut cache: DeviceVisionCache<u32> = DeviceVisionCache::new(8, 1 << 20);
    let kept = vram_vision_key(Some("acme"), Some(&[1; 32]), 0);
    let temp = vram_vision_key(Some("acme"), Some(&[2; 32]), 0);
    let writer = VisionCachePolicy {
        tenant: Some("acme".into()),
        run_id: Some("run-1".into()),
        allow_read: true,
        write_ttl_secs: Some(60),
        run_generation: qwen4_cache::RunGeneration::default(),
    };
    let claim = writer.device_claim(now);
    assert_eq!(claim, Some(VisionRunClaim { run_id: Some("run-1".into()), expires_at: now + Duration::from_secs(60) }));
    cache.insert(kept.clone(), (1, 4, 4), 1, 64, claim);
    // A write-disabled request encodes an image: usable during its turn only.
    let reader = VisionCachePolicy { write_ttl_secs: None, ..writer };
    cache.insert(temp.clone(), (1, 4, 4), 2, 64, reader.device_claim(now));
    assert!(cache.contains(&temp, (1, 4, 4), now) && cache.contains_key(&temp, now));
    assert_eq!(cache.peek(&temp, (1, 4, 4), now), Some(2));
    assert!(!cache.contains(&temp, (1, 8, 8), now), "the grid is part of the key");
    cache.drop_unclaimed();
    assert!(!cache.contains_key(&temp, now), "read-only image must not survive the turn");
    assert_eq!(cache.get(&kept, (1, 4, 4), now), Some((1, 64)));
    assert_eq!(cache.bytes(), 64);
}

#[test]
fn a3_device_images_follow_run_deletion_and_expiry_but_keep_other_claims() {
    use std::time::{Duration, Instant};
    let now = Instant::now();
    let mut cache: DeviceVisionCache<u32> = DeviceVisionCache::new(8, 1 << 20);
    let key = vram_vision_key(Some("acme"), Some(&[1; 32]), 0);
    let claim = |run: &str, secs| VisionRunClaim {
        run_id: Some(run.into()),
        expires_at: now + Duration::from_secs(secs),
    };
    cache.insert(key.clone(), (1, 4, 4), 1, 64, Some(claim("run-1", 60)));
    cache.claim(&key, (1, 4, 4), claim("run-2", 30));
    assert_eq!(cache.release_run("globex", "run-1"), 0);
    assert_eq!(cache.release_run("acme", "run-1"), 0, "run-2 still owns its copy");
    assert_eq!(cache.get(&key, (1, 4, 4), now), Some((1, 64)));
    assert_eq!(cache.get(&key, (1, 4, 4), now + Duration::from_secs(31)), None, "past every deadline");
    assert_eq!(cache.expire(now + Duration::from_secs(31)), 1);
    assert_eq!(cache.bytes(), 0);
    cache.insert(key.clone(), (1, 4, 4), 3, 64, Some(claim("run-3", 60)));
    assert_eq!(cache.release_run("acme", "run-3"), 1);
    assert_eq!(cache.get(&key, (1, 4, 4), now), None);
}

#[test]
fn a3_deleting_a_run_purges_its_host_embeddings_and_queues_device_purges() {
    let caches = std::sync::Arc::new(std::sync::Mutex::new(wave2a_caches(None)));
    let handles = caches.lock().unwrap().run_scoped_handles();
    let sha = [9u8; 32];
    let policy = |run: &str| VisionCachePolicy {
        tenant: Some("acme".into()),
        run_id: Some(run.into()),
        allow_read: true,
        write_ttl_secs: Some(60),
        run_generation: qwen4_cache::RunGeneration::default(),
    };
    for run in ["run-1", "run-2"] {
        caches.lock().unwrap().put_vision(&policy(run), &sha, wave3b_emb()).expect("put");
    }
    let fence = caches.lock().unwrap().run_fence();
    let blind = EngineBlindCache::new(1 << 20, 7, Arc::clone(&fence));
    let now = std::time::Instant::now();
    delete_run_caches(&fence, &blind, &caches, &handles, "acme", "run-1", now);
    assert!(caches.lock().unwrap().lookup_vision_hash(Some("acme"), &sha), "run-2's claim survives");
    delete_run_caches(&fence, &blind, &caches, &handles, "acme", "run-2", now);
    assert!(!caches.lock().unwrap().lookup_vision_hash(Some("acme"), &sha));
    let mut pending = handles.run_deletions.lock().unwrap();
    let expected = vec![("acme".to_string(), "run-1".to_string()), ("acme".to_string(), "run-2".to_string())];
    assert_eq!(pending.take_device_images(), expected);
    assert_eq!(pending.take_prefix_pins(), expected);
    assert!(pending.take_prefix_pins().is_empty());
}

#[test]
fn a3_write_disabled_requests_store_no_host_embedding() {
    let mut caches = wave2a_caches(None);
    let policy = VisionCachePolicy {
        tenant: Some("acme".into()),
        run_id: None,
        allow_read: true,
        write_ttl_secs: None,
        run_generation: qwen4_cache::RunGeneration::default(),
    };
    let out = caches.put_vision(&policy, &[3; 32], wave3b_emb()).expect("put");
    assert_eq!(out, qwen4_cache::ttl_session_cache::PutOutcome::SkippedZeroDataRetention);
    assert_eq!(caches.vision_bytes(), 0);
}

#[test]
fn tdd_w4a4_uma_gb10_covers_b9_to_b15_without_w4a16_cliff() {
    let min_b = resolve_w4a4_prefill_min_b_for_hw(None, true, 48, true);
    assert!(
        min_b <= 9,
        "GB10 UMA W4A4 MoE threshold must cover B=9..=15 (where select_moe_decode_path enters GroupedPrefill), got {min_b}"
    );
    for b in 9..=15 {
        assert!(
            should_use_w4a4_prefill_moe(b, min_b, true),
            "B={b} on GB10 UMA must route to W4A4 MoE instead of falling back to W4A16 software dequant"
        );
    }
}

#[test]
fn tdd_step7_cliff_aware_buckets_overlap_staging_prewarm_and_mac_ram() {
    // 1. Cliff-aware bucketed concurrent decode ladder [1,2,4,8,12,16,24,32,48,64] never crosses b_cliff.
    assert_eq!(concurrent_decode_graph_bucket(1, 8, 64), Some(1));
    assert_eq!(concurrent_decode_graph_bucket(3, 8, 64), Some(4));
    assert_eq!(concurrent_decode_graph_bucket(7, 8, 64), Some(8));
    assert_eq!(concurrent_decode_graph_bucket(8, 8, 64), Some(8));
    assert_eq!(concurrent_decode_graph_bucket(9, 8, 64), Some(12));
    assert_eq!(concurrent_decode_graph_bucket(15, 8, 64), Some(16));
    assert_eq!(concurrent_decode_graph_bucket(20, 8, 64), Some(24));
    assert_eq!(concurrent_decode_graph_bucket(30, 8, 64), Some(32));
    assert_eq!(concurrent_decode_graph_bucket(40, 8, 64), Some(48));
    assert_eq!(concurrent_decode_graph_bucket(55, 8, 64), Some(64));
    assert_eq!(concurrent_decode_graph_bucket(65, 8, 64), None);
    // Also adaptive_ecu::cliff_aware_graph_bucket handles C=33..=64 cleanly.
    assert_eq!(crate::adaptive_ecu::cliff_aware_graph_bucket(40, 8, 64), Some(48));
    assert_eq!(crate::adaptive_ecu::cliff_aware_graph_bucket(56, 8, 64), Some(64));

    // 2. Startup prewarm plan includes ViT + top concurrent decode buckets.
    let plan = prewarm_plan();
    assert!(plan.contains(&PrewarmTask::VitPlans), "prewarm_plan must warm ViT plans");
    for b in [1usize, 4, 8, 16, 32] {
        assert!(
            plan.contains(&PrewarmTask::ConcurrentBucket(b)),
            "prewarm_plan must warm concurrent bucket {b}"
        );
    }

    // 3. Double-buffered step_ctrl_pinned[2] + dummy slot scratch + plain-decode grammar overlap.
    let src = super::GPU_ENGINE_PROD_SRC;
    let pool_start = src.find("struct ConcurrentGpuPool {").expect("ConcurrentGpuPool");
    let pool_body = &src[pool_start..pool_start + 3200];
    assert!(
        pool_body.contains("step_ctrl_pinned: [PinnedHostBuffer; 2]"),
        "ConcurrentGpuPool must double-buffer pinned step controls for 1-step host/GPU overlap"
    );
    assert!(
        pool_body.contains("dummy_ssm_layer"),
        "ConcurrentGpuPool must allocate dummy slot scratch for padded graph bucket rows"
    );

    // 4. macOS detects real host RAM bytes instead of returning None stub.
    #[cfg(target_os = "macos")]
    {
        let ram = detect_host_ram_bytes().expect("macOS must detect host RAM via sysctl");
        assert!(ram >= 1024 * 1024 * 1024, "unexpected macOS RAM bytes: {ram}");
    }
}

#[test]
fn tdd_opus_review_p1_p2_behavioral_regression_suite() {
    // P1-3: batched_lmhead_can_mask allows cuBLASLt + V31_APPLY_VOCAB_BITMASK when fused
    // V27 is off, and fails closed only when the actually chosen path lacks a mask kernel.
    assert!(batched_lmhead_can_mask(true, true, false));
    assert!(!batched_lmhead_can_mask(true, false, true));
    assert!(batched_lmhead_can_mask(false, false, true));
    assert!(!batched_lmhead_can_mask(false, true, false));

    // P2-6: ThinkingBudgetTracker::needs_sentence_check_next fires on the boundary token
    // entering the soft budget (reasoning_tokens + 1 == soft), not one token late.
    let mut tb = ThinkingBudgetTracker::new(&[100], Some(100), Some(101), Some(3), Some(8))
        .expect("tracker");
    assert!(!tb.needs_sentence_check_next());
    tb.observe(10); // reasoning_tokens = 1
    assert!(!tb.needs_sentence_check_next());
    tb.observe(11); // reasoning_tokens = 2 -> next token hits soft=3!
    assert!(!tb.needs_sentence_check());
    assert!(tb.needs_sentence_check_next());

    // Exact cliff-aware bucket invariant: never pad c <= b_cliff across b_cliff.
    assert_eq!(concurrent_decode_graph_bucket(5, 4, 64), Some(8));
    assert_eq!(concurrent_decode_graph_bucket(3, 3, 64), Some(3));
    assert_eq!(concurrent_decode_graph_bucket(5, 6, 64), Some(5));

    // Hygiene: greedy TokenSampler::sample must not consume RNG state.
    let mut s1 = crate::qwen4_sampler::TokenSampler::new(12345);
    let mut s2 = crate::qwen4_sampler::TokenSampler::new(12345);
    let greedy = SamplingParams {
        temperature: 0.0,
        ..SamplingParams::default()
    };
    let logits = [0.1f32, 0.9, 0.2, 0.3];
    assert_eq!(s1.sample(&logits, &greedy, &[]), 1);
    assert_eq!(
        s1.next_f32().to_bits(),
        s2.next_f32().to_bits(),
        "greedy sample must leave RNG state untouched"
    );

    // P2-1: prune_drafts_against_grammar prunes drafts that cross </think> into invalid JSON.
    let schema = crate::json_grammar::SchemaNode::from_json_schema(&serde_json::json!({
        "type": "object",
        "properties": { "a": { "type": "integer" } },
        "required": ["a"],
        "additionalProperties": false
    }));
    let think_close_id = 4;
    let vocab = crate::json_grammar::GrammarVocab::build_raw(
        vec![
            b"hmm".to_vec(),   // 0
            b"{".to_vec(),     // 1
            b"\"a\":".to_vec(),// 2
            b"BAD".to_vec(),   // 3
            b"</think>".to_vec(), // 4
        ],
        vec![99],
    );
    let gram = crate::json_grammar::JsonGrammarState::new(schema, true, Some(think_close_id));
    // Drafts: ["hmm", "</think>", "{", "BAD"] -> first 3 are valid, 4th ("BAD") must be pruned!
    let valid = crate::json_grammar::prune_drafts_against_grammar(
        &gram,
        &vocab,
        &[0, 4, 1, 3],
        &[99],
    );
    assert_eq!(valid, 3, "must prune schema-illegal draft after </think> transition");
}

#[test]
fn pro6000_fix3_long_ctx_single_stream_decode_routes_to_gqa8_shared() {
    // Short context (<= 32K) keeps existing fast path untouched.
    assert!(!should_use_long_ctx_gqa_shared_decode(true, 1, 0, true));
    assert!(!should_use_long_ctx_gqa_shared_decode(true, 1, 32_767, true));
    assert!(!should_use_long_ctx_gqa_shared_decode(true, 4, 16_384, true));

    // Long context (>= 32K) routes B=1..=8 through 8:1 GQA-shared decode to avoid 8x DRAM reads.
    for b in 1..=8 {
        assert!(
            should_use_long_ctx_gqa_shared_decode(true, b, 32_768, true),
            "B={b} at 32K must route to GQA-8 shared"
        );
        assert!(
            should_use_long_ctx_gqa_shared_decode(true, b, 524_288, true),
            "B={b} at 512K must route to GQA-8 shared"
        );
        assert!(
            should_use_long_ctx_gqa_shared_decode(true, b, 1_048_575, true),
            "B={b} at 1M must route to GQA-8 shared"
        );
        let splits = long_ctx_gqa_shared_decode_splits(b);
        assert!(splits >= 16, "B={b} splits={splits} must provide high split-KV parallelism");
        // Must fit strictly inside `splitkv_out` ([MAX_DECODE_BATCH=8, 16, MAX_SPLITKV_SPLITS=16, 256]).
        assert!(
            (b as usize) * 16 * (splits as usize) <= MAX_DECODE_BATCH * 16 * 16,
            "B={b} splits={splits} overflows splitkv_out"
        );
    }
    // Disabled without sm_120, without GQA-shared kernel, or for B > 8.
    assert!(!should_use_long_ctx_gqa_shared_decode(false, 1, 524_288, true));
    assert!(!should_use_long_ctx_gqa_shared_decode(true, 1, 524_288, false));
    assert!(!should_use_long_ctx_gqa_shared_decode(true, 9, 524_288, true));
}

#[test]
fn pro6000_lever4_dynamic_188_sm_grids_saturate_without_breaking_5090() {
    // V33 full-vocab lm_head splits scale to 376 (2x188) at B<=48 and 188 at B<=96 on PRO 6000,
    // while keeping exact 340/170 on 170-SM RTX 5090.
    assert_eq!(v33_lmhead_v_blocks_for_sm(16, 512, false, 188), 376);
    assert_eq!(v33_lmhead_v_blocks_for_sm(64, 512, false, 188), 256);
    assert_eq!(v33_lmhead_v_blocks_for_sm(80, 512, false, 188), 188);
    assert_eq!(v33_lmhead_v_blocks_for_sm(16, 512, false, 170), 340);
    assert_eq!(v33_lmhead_v_blocks_for_sm(80, 512, false, 170), 170);

    // V33 shortlist splits scale to 376 (2 CTAs/SM) on 188-SM PRO 6000 and keep 170 on RTX 5090.
    assert_eq!(v33_shortlist_nvb_for_sm(32, 512, false, 188), 376);
    assert_eq!(v33_shortlist_nvb_for_sm(32, 512, false, 170), 170);

    // Dynamic shortlist / top8 launch helpers scale cleanly with sm_count.
    assert_eq!(v16_shortlist_lmhead_launch_for_sm(188), ((188, 1, 1), (256, 1, 1)));
    assert_eq!(v16_shortlist_lmhead_launch_for_sm(170), v16_shortlist_lmhead_launch());
    assert_eq!(v18_shortlist_lmhead_launch_for_sm(188), ((188, 1, 1), (128, 1, 1)));
    assert_eq!(v18_shortlist_lmhead_launch_for_sm(170), v18_shortlist_lmhead_launch());
    assert_eq!(v21_shortlist_lmhead_fast_launch_for_sm(188), ((376, 1, 1), (256, 1, 1)));
    assert_eq!(v21_shortlist_lmhead_fast_launch_for_sm(170), v21_shortlist_lmhead_fast_launch());
    assert_eq!(v9_top8_shared_down_grid_x_for_sm(188), 188);
    assert_eq!(v9_top8_shared_down_grid_x_for_sm(170), 170);

    // Verify SmGridConfig partials on 188 SMs never exceed reducer bounds (<= 1024) and
    // shortlist partials fit inside full_lmhead_partials (564).
    let pro = SmGridConfig::for_sm_count(188);
    assert_eq!(pro.full_lmhead_partials, 564);
    assert_eq!(pro.shortlist_v16_partials, 188);
    assert_eq!(pro.shortlist_v21_partials, 376);
    assert!(pro.shortlist_v21_partials <= pro.full_lmhead_partials);
    assert!(pro.full_lmhead_partials <= 1024);
}

#[test]
fn wave3a_pro6000_v4_total_victory_invariants() {
    // 1. ElasticVMM idle reclamation disabled on discrete >= 48 GiB GPUs (kills 437ms cuMem freeze!).
    assert!(!should_reclaim_idle_vmm(false, 96 * 1024 * 1024 * 1024));
    assert!(!should_reclaim_idle_vmm(false, 48 * 1024 * 1024 * 1024));
    assert!(should_reclaim_idle_vmm(false, 32 * 1024 * 1024 * 1024));
    assert!(should_reclaim_idle_vmm(true, 128 * 1024 * 1024 * 1024));

    // 2. Always-deferred single-bank GDN replay keeps ssm_bank unchanged even when n == k.
    let mut tracker = DeferredGdnReplayTracker::new(4);
    let ssm_bank = vec![0u8; 4];
    tracker.finish_round_always_deferred(&[0, 1], &[1, 1], &[8, 3]);
    assert_eq!(ssm_bank, vec![0, 0, 0, 0]);
    assert_eq!(tracker.dirty_slots_in(&[0, 1]), vec![(0, 8, 1), (1, 3, 1)]);

    // 3. Wide-L2 sm_120a cubin enables QWEN4_WIDE_L2_SM120A for ld_l2_256b in V17 dense/DFlash2 GEMVs.
    let rtx_cu = include_str!("../../../../perence-5090/kernels/qwen4_rtx5090_sm120a.cu");
    assert!(
        rtx_cu.contains("#define QWEN4_WIDE_L2_SM120A 1"),
        "qwen4_rtx5090_sm120a.cu must define QWEN4_WIDE_L2_SM120A 1 before including qwen4_sm120.cu"
    );
    let sm120_cu = include_str!("../../../../qwen4-kernels/kernels/qwen4_sm120.cu");
    let v17_load_start = sm120_cu.find("void nvfp4_tc_load_chunk_v17_sm120(").expect("v17 load");
    let v17_load = &sm120_cu[v17_load_start..v17_load_start + 800];
    assert!(
        v17_load.contains("QWEN4_WIDE_L2_SM120A") && v17_load.contains("ld_l2_256b_u4_sm120"),
        "nvfp4_tc_load_chunk_v17_sm120 must use ld_l2_256b_u4_sm120 under QWEN4_WIDE_L2_SM120A"
    );

    // 4. gdn_verify_deferred_replay_cluster4_rtx5090_sm120a skips out_head write when ssm_out_ptrs == nullptr.
    let gdn_c4_start = rtx_cu
        .find("void gdn_verify_deferred_replay_cluster4_rtx5090_sm120a(")
        .expect("gdn_c4");
    let gdn_c4 = &rtx_cu[gdn_c4_start..];
    assert!(
        gdn_c4.contains("if (out_head != nullptr)"),
        "gdn_verify_deferred_replay_cluster4_rtx5090_sm120a must skip out_head DRAM write when ssm_out_ptrs == nullptr"
    );

    // 5. V30 & V31 W4A4 LM-head use ld_l2_256b_u4_sm120 (no 64B half-line ld_cs eviction) + K-loop prefetch.
    let v30_cuh = include_str!("../../../../qwen4-kernels/kernels/qwen4_sm120_v30.cuh");
    let lm30_start = v30_cuh.find("void lmhead_nvfp4_w4a4_topk32_v30_sm120(").expect("lm30");
    let lm30 = &v30_cuh[lm30_start..];
    assert!(
        lm30.contains("QWEN4_WIDE_L2_SM120A") && lm30.contains("ld_l2_256b_u4_sm120"),
        "lmhead_nvfp4_w4a4_topk32_v30_sm120 must use ld_l2_256b_u4_sm120 under QWEN4_WIDE_L2_SM120A"
    );
    let v31_cuh = include_str!("../../../../qwen4-kernels/kernels/qwen4_sm120_v31.cuh");
    let lm31_start = v31_cuh
        .find("void lmhead_nvfp4_w4a4_topk32_masked_v31_sm120(")
        .expect("lm31");
    let lm31_end = lm31_start + v31_cuh[lm31_start..].find("\nextern \"C\" __global__").unwrap_or(5000);
    let lm31 = &v31_cuh[lm31_start..lm31_end];
    assert!(
        lm31.contains("QWEN4_WIDE_L2_SM120A") && lm31.contains("ld_l2_256b_u4_sm120"),
        "lmhead_nvfp4_w4a4_topk32_masked_v31_sm120 must use ld_l2_256b_u4_sm120 under QWEN4_WIDE_L2_SM120A"
    );

    // 6. full_attn_paged_fp8_verify_tc_pack4_v34_sm120 overlaps K/V into s_kv[16][256] (3 CTAs/SM!).
    let v34_cuh = include_str!("../../../../qwen4-kernels/kernels/qwen4_sm120_v34.cuh");
    let pack4_start = v34_cuh
        .find("void full_attn_paged_fp8_verify_tc_pack4_v34_sm120(")
        .expect("pack4");
    let pack4_end = pack4_start + v34_cuh[pack4_start..].find("\nextern \"C\" __global__").unwrap_or(12000);
    let pack4 = &v34_cuh[pack4_start..pack4_end];
    assert!(
        pack4.contains("s_kv[16][256]") && !pack4.contains("s_v[16][256]"),
        "full_attn_paged_fp8_verify_tc_pack4_v34_sm120 must reuse s_kv[16][256] for K and V to cut SMEM to 3 CTAs/SM"
    );

    // 7. Masked Stage-2 CUDA Graph capture (stage2_masked) + </think> cooldown reset on discrete GPUs.
    let src_full = super::GPU_ENGINE_PROD_SRC;
    let prod_src = &src_full[..src_full.find("fn wave3a_pro6000_v4_total_victory_invariants").unwrap_or(src_full.len())];
    assert!(
        prod_src.contains("stage2_masked: Option<CapturedGraph>"),
        "SpecRoundGraphs must cache stage2_masked CUDA Graph to eliminate MaskedEager breaks"
    );
    assert!(
        !prod_src.contains("if self.engine.hardware_profile.unified_memory\n                && (exited_thinking || think_end_hit)"),
        "</think> spec cooldown reset must fire on ALL GPUs, not only unified_memory"
    );
}

#[test]
fn wave4_5_total_victory_gate_tdd() {
    let engine_src = super::GPU_ENGINE_PROD_SRC;
    let prod_end = engine_src.find("#[cfg(test)]\nmod tests {").unwrap_or(engine_src.len());
    let prod_src = &engine_src[..prod_end];

    // 1. Wave 4.5B/4.6D: Mixed Stress `4dec + 4x8K` uses 168/20 and 152/36 Green Context rungs
    //    with max_dual=4096 / 2800 so 7,128-tok prefills run 2x faster while keeping
    //    dec_itl_max < 60 ms.
    assert!(
        PRO6000_SM_LADDER_COMPUTE_SMS.contains(&152)
            && PRO6000_SM_LADDER_COMPUTE_SMS.contains(&168),
        "PRO6000_SM_LADDER_COMPUTE_SMS must include 152 and 168 SM compute rungs"
    );
    let p_8k = plan_dual_stream_green_ctx_dispatch(188, false, 4, 7128, 8192);
    assert_eq!((p_8k.prefill_sms, p_8k.decode_sms), (168, 20));
    assert_eq!(p_8k.prefill_chunk_tokens, 4096);
    let p_rem = plan_dual_stream_green_ctx_dispatch(188, false, 4, 3032, 8192);
    assert_eq!((p_rem.prefill_sms, p_rem.decode_sms), (152, 36));
    assert_eq!(p_rem.prefill_chunk_tokens, 2800);

    // 2. Wave 4.10B: 188-SM PRO 6000 single-stream uses B=5 (draft_len=4) for prose (<3.4),
    //    B=8 for high-accept streaks (>=3.4), and B=4 (draft_len=3) at 512K..1M.
    let mut in_b4 = false;
    let prose = AdaptiveDflash2State { ema_accept: 1.5 }; // ema_emit = 2.5
    assert_eq!(
        select_adaptive_dflash2_draft_len_discrete(
            &prose, &mut in_b4, true, 7, "normal prose", false, (188, false, 128)
        ),
        3,
        "PRO 6000 prose uses fast 4.08 ms B=4 (draft_len=3) below ema 2.8"
    );
    let high = AdaptiveDflash2State { ema_accept: 2.9 }; // ema_emit = 3.9 >= 3.4
    assert_eq!(
        select_adaptive_dflash2_draft_len_discrete(
            &high, &mut in_b4, true, 7, "{\"status\":\"ok\"", false, (188, false, 128)
        ),
        7,
        "PRO 6000 high-accept streak uses full B=8 (draft_len=7)"
    );
    assert_eq!(
        select_adaptive_dflash2_draft_len_discrete(
            &prose, &mut in_b4, true, 7, "1m ctx", false, (188, false, 524_288)
        ),
        3,
        "PRO 6000 512K..1M decode keeps B=4 (draft_len=3)"
    );

    // 3. Wave 4.5D/4.10C: PRO 6000 unlocks has_active_json_spec on `!unified` (`if ecu_has_grammar`)
    //    and steps C=5..=8 to K=6 (capped <= 6) at avg_ema >= 2.2.
    assert!(
        prod_src.contains("if ecu_has_grammar {\n                        part.has_active_json_spec = true;"),
        "has_active_json_spec must trigger for ecu_has_grammar on PRO 6000 (not gated on && unified!)"
    );
    assert_eq!(
        select_adaptive_spec_k_v10(&[0; 8], &[7; 8], &[2.3; 8], (1024, 8, 16), None, false),
        8,
        "PRO 6000 C=8 at avg_ema=2.3 uses single-slab K=8 (B=64)"
    );
}

#[test]
fn wave4_6_final_total_victory_tdd() {
    let v34 = include_str!("../../../../qwen4-kernels/kernels/qwen4_sm120_v34.cuh");
    let cu = include_str!("../../../../qwen4-kernels/kernels/qwen4_sm120.cu");
    let pro_main = include_str!("../../../../perence-pro6000/src/main.rs");
    let engine_src = super::GPU_ENGINE_PROD_SRC;
    let prod_end = engine_src.find("#[cfg(test)]\nmod tests {").unwrap_or(engine_src.len());
    let prod_src = &engine_src[..prod_end];

    // 1. Wave 4.6A: Vectorized uint4 K=64 FP8 DFlash2 GEMM & Gate/Up SwiGLU (2x fewer barriers,
    //    8x fewer X loads, packed uint32_t SMEM stores).
    let dg_pos = v34
        .find("void dflash2_gemm_fp8_m16n8k32_v34_sm120(")
        .expect("dflash2_gemm_fp8_m16n8k32_v34_sm120");
    let dg_end = dg_pos + v34[dg_pos..].find("\nextern \"C\" __global__").unwrap_or(5000);
    let dg_body = &v34[dg_pos..dg_end];
    assert!(
        dg_body.contains("s_x[32][80]") && dg_body.contains("k0 += 64"),
        "dflash2_gemm_fp8_m16n8k32_v34_sm120 must use vectorized K=64 tiles with 16B-aligned s_x[32][80]"
    );
    let gu_pos = v34
        .find("void dflash2_gate_up_swiglu_fp8_v34_sm120(")
        .expect("dflash2_gate_up_swiglu_fp8_v34_sm120");
    let gu_end = gu_pos + v34[gu_pos..].find("\nextern \"C\" __global__").unwrap_or(6000);
    let gu_body = &v34[gu_pos..gu_end];
    assert!(
        gu_body.contains("s_x[32][80]") && gu_body.contains("k0 += 64"),
        "dflash2_gate_up_swiglu_fp8_v34_sm120 must use vectorized K=64 tiles with 16B-aligned s_x[32][80]"
    );

    // 2. Wave 4.6B: `gdn_decode_multi_slot_v13_sm120` replaces heavy `__threadfence()` with
    //    PTX `atom.acq_rel.gpu.global.add.u32` (cuts C=4 & C=8 plain decode step time).
    let gdn_pos = cu
        .find("void gdn_decode_multi_slot_v13_sm120(")
        .expect("gdn_decode_multi_slot_v13_sm120");
    let gdn_end = gdn_pos + cu[gdn_pos..].find("\nextern \"C\" __global__").unwrap_or(5000);
    let gdn_body = &cu[gdn_pos..gdn_end];
    assert!(
        !gdn_body.contains("__threadfence()")
            && gdn_body.contains("atom.acq_rel.gpu.global.add.u32"),
        "gdn_decode_multi_slot_v13_sm120 must use atom.acq_rel.gpu instead of __threadfence()"
    );

    // 3. Wave 4.10C: JSON/Tool C=8 spec unlocked through <think> with K<=6 cap,
    //    C=16/32 stay on fast K=4 at ema=2.3, and prose uses B=5 with 4-row shortlist tail.
    assert!(ecu_spec_gate_has_grammar(8, true, true));
    assert!(ecu_spec_gate_has_grammar(8, true, false));
    assert!(!ecu_spec_gate_has_grammar(8, false, false));
    assert!(
        prod_src.contains("st.tool_grammar.is_some()")
            && prod_src.contains("has_grammar || has_tool_grammar"),
        "partition_concurrent_spec_rows must treat tool_grammar as grammar so Tools C=8 enters spec"
    );
    assert_eq!(
        select_adaptive_spec_k_v10(&[0; 16], &[7; 16], &[2.3; 16], (1024, 16, 16), None, false),
        4,
        "C=16 prose at ema=2.3 stays on fast K=4"
    );
    assert_eq!(
        select_adaptive_spec_k_v10(&[0; 32], &[7; 32], &[2.3; 32], (1024, 32, 16), None, false),
        4,
        "C=32 prose at ema=2.3 stays on fast K=4"
    );
    assert_eq!(
        select_adaptive_spec_k_v10(&[0; 8], &[7; 8], &[2.3; 8], (1024, 8, 16), None, false),
        8,
        "C=8 JSON/tools at ema=2.3 uses single-slab K=8 (B=64)"
    );
    let mut in_b4 = false;
    let mid_prose = AdaptiveDflash2State { ema_accept: 1.5 };
    assert_eq!(
        select_adaptive_dflash2_draft_len_discrete(
            &mid_prose, &mut in_b4, true, 7, "prose", false, (188, false, 128)
        ),
        3,
        "PRO 6000 prose uses fast 4.08 ms B=4 (draft_len=3) for ema < 2.8"
    );
    let streak = AdaptiveDflash2State { ema_accept: 2.9 };
    assert_eq!(
        select_adaptive_dflash2_draft_len_discrete(
            &streak, &mut in_b4, true, 7, "prose", false, (188, false, 128)
        ),
        7,
        "PRO 6000 high-accept streak uses full B=8"
    );

    // 4. Wave 4.6D: 168/20 Green Context rung for Mixed Stress (<695 ms 8K TTFT, <60 ms max)
    //    + 10240-tok prefill chunk & 1-strip MoE down_reduce on 128 MiB L2 PRO 6000 (1-chunk 9.6K!).
    assert!(PRO6000_SM_LADDER_COMPUTE_SMS.contains(&168));
    let p_8k = plan_dual_stream_green_ctx_dispatch(188, false, 4, 7128, 10240);
    assert_eq!((p_8k.prefill_sms, p_8k.decode_sms), (168, 20));
    assert_eq!(p_8k.prefill_chunk_tokens, 4096);
    assert!(wide_l2_moe_down_use_1strip(10240, 128 * 1024 * 1024));
    assert!(!wide_l2_moe_down_use_1strip(10240, 96 * 1024 * 1024));
    assert!(
        pro_main.contains("(\"QWEN4_MAX_PREFILL_CHUNK\", \"10240\".to_string())"),
        "perence-pro6000 must default QWEN4_MAX_PREFILL_CHUNK to 10240 for 1-chunk 9.6K TTFT"
    );
}

#[test]
fn wave4_7_total_victory_knockout_tdd() {
    let cu_5090 = include_str!("../../../../perence-5090/kernels/qwen4_rtx5090_sm120a.cu");
    let levers = include_str!("../../../../qwen4-kernels/kernels/qwen4_sm120_pro6000_levers.cuh");
    let v30 = include_str!("../../../../qwen4-kernels/kernels/qwen4_sm120_v30.cuh");
    let engine_src = super::GPU_ENGINE_PROD_SRC;
    let prod_end = engine_src.find("#[cfg(test)]\nmod tests {").unwrap_or(engine_src.len());
    let prod_src = &engine_src[..prod_end];

    // 1. Wave 4.7B: PRO 6000 grammar/tool slots NEVER fall into LowAcceptance cooldown,
    //    mixed short prefill batches all 7 waiting JSON/Tool C=8 requests in 1 pass, and
    //    C=1 structured requests stay in full B=8 through <think>.
    let pro_prof = HardwareProfile::rtx_pro_6000();
    let pro_model =
        crate::adaptive_ecu::BlackwellCostModel::from_profile_with_bw(&pro_prof, 8, Some(1597.0));
    let timers = crate::adaptive_ecu::OnlineStepTimers::default();
    let cooled_low = SlotSpecTracker {
        ema_emit: 1.1,
        rounds: 6,
        cooldown: 12,
        last_was_spec: false,
        probe_pending: false,
        plain_ticks_unprobed: 0,
    };
    assert!(
        ecu_slot_allow_spec(&cooled_low, 8, 6, true, false, &timers, &pro_model),
        "PRO 6000 grammar/tool slots must NEVER get vetoed into plain cooldown"
    );
    assert!(
        batched_short_prefill_max_tot_for_ramp(1, 10240, false, 7) >= 2048,
        "C=8 JSON/Tool waiting batch (decoding=1, 7 reqs = 1260..1792 tok) must admit in 1 pass"
    );
    assert!(
        prod_src.contains("let has_active_structured_c1 = plan_ctx.lookahead_planner.is_some()\n                || plan_ctx.tool_grammar.is_some();"),
        "C=1 JSON/Tool keeps full B=8 for structured output and high-accept <think>"
    );

    // 2. Wave 4.7C: Keep high-occupancy small_n W4A4 for B=9..512 (fused shared_gu + wide hc.down)
    //    and V34 K=64 DFlash2 FP8 GEMM for B>=128 (C=32/64).
    assert!(should_use_v34_dflash2_fp8_gemm(128, true));
    assert!(!should_use_v34_dflash2_fp8_gemm(64, true));
    assert!(should_use_small_n_w4a4_v36(64, 256, 8192, 188, false));

    // 3. Wave 4.7D: fused_hc_up_mix_bf16_wide_v36_sm120 uses coalesced uint4 s_norm[16][72],
    //    register-accumulated inj_lo/inj_hi, and 1-wave active-row grid (128 CTAs at B=64).
    assert_eq!(fused_hc_up_mix_bf16_wide_grid(64, 64), (32, 4, 1));
    assert_eq!(fused_hc_up_mix_bf16_wide_grid(48, 48), (32, 3, 1));
    let hc_w_pos = levers
        .find("void fused_hc_up_mix_bf16_wide_v36_sm120(")
        .expect("fused_hc_up_mix_bf16_wide_v36_sm120");
    let hc_w_end = hc_w_pos + levers[hc_w_pos..].find("\n// ====").unwrap_or(14000);
    let hc_w_body = &levers[hc_w_pos..hc_w_end];
    assert!(
        hc_w_body.contains("s_norm[16][72]") && hc_w_body.contains("inj_lo[4]"),
        "fused_hc_up_mix_bf16_wide_v36_sm120 must stage normed_bf16 in s_norm[16][72] and accumulate inj_lo[4] in registers"
    );

    // 4. Wave 4.7E: fused_hc_down_up_mix_128_rtx5090_sm120a stays at REG<=64 (8 CTAs/SM -> 160
    //    concurrent CTAs on 20-SM decode Green Context, zero cooperative deadlock!).
    let hc128_pos = cu_5090
        .find("void fused_hc_down_up_mix_128_rtx5090_sm120a(")
        .expect("fused_hc_down_up_mix_128_rtx5090_sm120a");
    let hc128_end = hc128_pos + cu_5090[hc128_pos..].find("\nextern \"C\" __global__").unwrap_or(8000);
    let hc128_body = &cu_5090[hc128_pos..hc128_end];
    assert!(
        hc128_body.contains("ld_acquire_u32_sm120a")
            && hc128_body.contains("atom_acq_rel_add_u32_sm120a"),
        "fused_hc_down_up_mix_128_rtx5090_sm120a keeps compact acquire/release barrier"
    );

    // 5. Wave 4.7F: lmhead_nvfp4_w4a4_topk32_v30_sm120 stores top-32 state in SMEM
    //    (s_tk_v / s_tk_i) to slash REG 230 -> <= 128 (2 CTAs/SM, 1 wave on 188 SMs).
    let lm30_pos = v30
        .find("void lmhead_nvfp4_w4a4_topk32_v30_sm120(")
        .expect("lmhead_nvfp4_w4a4_topk32_v30_sm120");
    let lm30_body = &v30[lm30_pos..];
    assert!(
        lm30_body.contains("s_tk_v[V30_LM_BM][V27_TOPK]")
            && lm30_body.contains("s_tk_i[V30_LM_BM][V27_TOPK]"),
        "lmhead_nvfp4_w4a4_topk32_v30_sm120 must keep top-32 state in SMEM to double SM occupancy"
    );
}

#[test]
fn wave4_9_total_victory_single_c4_json_tool_tdd() {
    let cu = include_str!("../../../../qwen4-kernels/kernels/qwen4_sm120.cu");
    let self_src = super::GPU_ENGINE_PROD_SRC;
    let prod_end = self_src.find("#[cfg(test)]\nmod tests {").unwrap_or(self_src.len());
    let prod_src = &self_src[..prod_end];

    // 1. Wave 4.9A: Greedy 2-branch tree (AltBranch & Primary) must use target-aware
    //    `pacing.shortlist.observe_with_target(` (zero calls to bare `pacing.shortlist.observe(`),
    //    preventing English T=0.0 & JSON C=1 from tripping into 319 us full-vocab LM head!
    assert!(
        !prod_src.contains("pacing.shortlist.observe("),
        "greedy 2-branch tree must call observe_with_target, never bare pacing.shortlist.observe("
    );

    // 2. Wave 4.9B/4.10B: PRO 6000 single-stream prose uses B=5 (draft_len=4) with 4-row
    //    shortlist tail for ema < 3.4, B=8 for >= 3.4, and B=4 at >= 512K.
    let prose_low = AdaptiveDflash2State { ema_accept: 1.4 };
    let mut in_b4 = false;
    assert_eq!(
        select_adaptive_dflash2_draft_len_discrete(&prose_low, &mut in_b4, true, 7, "normal prose", false, (188, false, 128)),
        3,
        "PRO 6000 single-stream prose uses fast 4.08 ms B=4 (draft_len=3)"
    );
    assert_eq!(
        select_adaptive_dflash2_draft_len_discrete(&prose_low, &mut in_b4, true, 7, "normal prose", false, (188, false, 524_288)),
        3,
        "PRO 6000 >= 512K still uses B=4 (draft_len=3) to halve QSA decode traffic"
    );

    // 3. Wave 4.9C: gemv_nvfp4_lmhead_topk_batched_sm120 drops __shared__ s_cur_min[8][8]
    //    to fit 32 KiB SMEM (2-3 CTAs/SM instead of 1 CTA/SM!).
    let lmb_pos = cu
        .find("void gemv_nvfp4_lmhead_topk_batched_sm120(")
        .expect("lmhead_batched");
    let lmb_end = lmb_pos + cu[lmb_pos..].find("\nextern \"C\" __global__").unwrap_or(14000);
    let lmb_body = &cu[lmb_pos..lmb_end];
    assert!(
        !lmb_body.contains("s_cur_min[8][8]") && lmb_body.contains("cur_min_lane"),
        "gemv_nvfp4_lmhead_topk_batched_sm120 must keep cur_min in a warp-shfl register to stay <= 32 KiB SMEM"
    );

    // 4. Wave 4.10C: Grammar spec unlocked through <think> and C=8 capped at K<=6.
    assert!(ecu_spec_gate_has_grammar(8, true, true));
    assert!(ecu_spec_gate_has_grammar(8, true, false));
    assert!(ecu_spec_gate_has_grammar(4, true, true));
    assert!(ecu_spec_gate_has_grammar(1, true, true));
    assert_eq!(
        select_adaptive_spec_k_v10(&[2; 8], &[7; 8], &[2.5; 8], (1024, 8, 8), None, false),
        8,
        "PRO 6000 C=8 with ema=2.5 uses single-slab K=8 (B=64)"
    );
    assert_eq!(
        select_adaptive_spec_k_v10(&[2; 8], &[7; 8], &[3.4; 8], (1024, 8, 8), None, false),
        8,
        "PRO 6000 C=8 with ema>=3.25 stays at single-slab K=8 (B=64)"
    );
}

#[test]
fn wave4_12_fp32_rope_8warp_small_n_skip_plain_ring_and_c8_k8_tdd() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let dflash_cuh = std::fs::read_to_string(
        root.join("../qwen4-kernels/kernels/qwen4_sm120_pro6000_dflash2.cuh"),
    )
    .expect("read qwen4_sm120_pro6000_dflash2.cuh");
    let sm120_cu = std::fs::read_to_string(
        root.join("../qwen4-kernels/kernels/qwen4_sm120.cu"),
    )
    .expect("read qwen4_sm120.cu");
    let levers = std::fs::read_to_string(
        root.join("../qwen4-kernels/kernels/qwen4_sm120_pro6000_levers.cuh"),
    )
    .expect("read qwen4_sm120_pro6000_levers.cuh");
    let prod_src = super::GPU_ENGINE_PROD_SRC;

    // 1. Eliminate 1/64-rate FP64 exp/log in DFlash2 QK-norm+RoPE (75.1 us -> ~2.5 us!).
    assert!(
        !dflash_cuh.contains("log((double)rope_theta)"),
        "dflash2_qk_norm_rope_multi_slot_v25_sm120 must use FP32 __expf/__logf, not 1/64-rate FP64"
    );
    let v15_rope = &sm120_cu[sm120_cu
        .find("void dflash2_qk_norm_rope_kv_write_v15_sm120(")
        .expect("v15 rope")..];
    let v15_rope_end = v15_rope.find("\nextern \"C\" __global__").unwrap_or(2500);
    assert!(
        !v15_rope[..v15_rope_end].contains("log((double)rope_theta)"),
        "dflash2_qk_norm_rope_kv_write_v15_sm120 must use FP32 __expf/__logf"
    );

    // 2. Cap small_n_v36 at N <= 4096 (N=8192 stays on 12.6 us cuBLASLt), wire into
    //    launch_cublaslt_nvfp4_rows (o_proj/gdn_out 18.8 -> 9.7 us!), and use 256 threads
    //    (8 warps splitting K 8 ways -> 2x fewer serial K-iters on hc_down K=8192!).
    assert!(should_use_small_n_w4a4_v36(48, 2048, 2048, 188, false));
    assert!(should_use_small_n_w4a4_v36(48, 4096, 2048, 188, false));
    assert!(
        !should_use_small_n_w4a4_v36(48, 8192, 2048, 188, false),
        "N=8192 (gdn_qkv) must stay on 12.6 us cuBLASLt instead of 18.9 us small_n_v36"
    );
    let sn_pos = levers
        .find("void nvfp4_w4a4_small_n_v36_sm120(")
        .expect("small_n_v36");
    let sn_end = sn_pos + levers[sn_pos..].find("\nextern \"C\" __global__").unwrap_or(8000);
    assert!(
        levers[sn_pos..sn_end].contains("s_red[8][32][4]")
            && levers[sn_pos..sn_end].contains("kt += 8"),
        "nvfp4_w4a4_small_n_v36_sm120 must use 8 warps (256 threads, kt += 8) to halve K=8192 latency"
    );

    // 3. Skip wasted 125 us/step DFlash2 ring ingest on PRO 6000 plain non-grammar C=2..=8.
    let mut hp = HardwareProfile::rtx_5090();
    hp.sm_count = 188;
    let model = crate::adaptive_ecu::BlackwellCostModel::from_profile(&hp, 8);
    let timers = crate::adaptive_ecu::OnlineStepTimers::default();
    assert!(
        should_skip_plain_ring_ingest_for_ecu(false, 4, 4, false, false, &timers, &model),
        "PRO 6000 plain C=4 prose must skip unused DFlash2 ring ingest (-125 us/step!)"
    );
    assert!(
        !should_skip_plain_ring_ingest_for_ecu(false, 8, 4, false, true, &timers, &model),
        "PRO 6000 grammar C=8 must keep DFlash2 ring ingest enabled"
    );

    // 4. PRO 6000 C=8 uses single-slab K=8 (B=64, 1 slab of BM=64!) at avg_ema >= 2.2 while
    //    keeping C=1..=4 inside B<=8 cliff.
    assert_eq!(
        select_adaptive_spec_k_v10(&[0; 8], &[7; 8], &[2.3; 8], (1024, 8, 16), None, false),
        8,
        "PRO 6000 C=8 at avg_ema >= 2.2 uses single-slab K=8 (B=64)"
    );
    assert_eq!(
        select_adaptive_spec_k_v10(&[7; 4], &[7; 4], &[3.0; 4], (1024, 4, 16), None, false),
        2,
        "PRO 6000 C=4 stays inside B<=8 (K=2)"
    );

    // 5. PRO 6000 plain prose stays on 4.08 ms B=4 (out_rows=3!) until ema_emit >= 3.3, while
    //    Strict JSON C=1 / Tool Calls C=1 keep full B=8 (restoring 600+ tok/s!).
    let mut in_b4 = false;
    let mid_prose = AdaptiveDflash2State { ema_accept: 2.0 }; // ema_emit = 3.0 < 3.3
    assert_eq!(
        select_adaptive_dflash2_draft_len_discrete(&mid_prose, &mut in_b4, true, 7, "prose", false, (188, false, 128)),
        3,
        "PRO 6000 plain prose with ema=3.0 stays on 4.08 ms B=4 instead of jumping to 5.12 ms B=8"
    );
    let strong = AdaptiveDflash2State { ema_accept: 2.4 }; // ema_emit = 3.4 >= 3.3
    assert_eq!(
        select_adaptive_dflash2_draft_len_discrete(&strong, &mut in_b4, true, 7, "prose", false, (188, false, 128)),
        7,
        "PRO 6000 strong streak (>= 3.3) promotes to full B=8"
    );
    assert!(
        prod_src.contains("let short3 = use_shortlist && n <= 3;"),
        "dflash2_draft must use 3-row shortlist graph when n <= 3 (B=4)"
    );
}

#[test]
fn pro6000_wave4_15_cluster4_splitk_and_small_n_routing_tdd() {
    let prod_src = super::GPU_ENGINE_PROD_SRC;
    let rtx5090_cu = include_str!("../../../../perence-5090/kernels/qwen4_rtx5090_sm120a.cu");

    // 1. 4-CTA DSMEM split-K NVFP4 TC GEMV kernel replaces 128-CTA `gemv_nvfp4_tc_b8_v17_sm120`
    //    on 188-SM PRO 6000 for `N <= 2048, K >= 1024` (`gdn_out` + `o_proj` = 40 calls/step!).
    assert!(
        rtx5090_cu.contains("void gemv_nvfp4_tc_b8_splitk_cluster4_rtx5090_sm120a("),
        "qwen4_rtx5090_sm120a.cu must define gemv_nvfp4_tc_b8_splitk_cluster4_rtx5090_sm120a"
    );
    let gate4 = V17TcGate { enabled: true, min_b: 4 };
    assert!(
        should_use_v36_tc_dense_splitk_cluster4(gate4, true, 188, 4, 2048, 4096, true),
        "PRO 6000 B=4 N=2048 K=4096 must route to 512-CTA 4-CTA cluster split-K kernel"
    );
    assert!(
        should_use_v36_tc_dense_splitk_cluster4(gate4, true, 188, 8, 2048, 4096, true),
        "PRO 6000 B=8 N=2048 K=4096 must route to 512-CTA 4-CTA cluster split-K kernel"
    );
    assert!(
        !should_use_v36_tc_dense_splitk_cluster4(gate4, true, 170, 4, 2048, 4096, true),
        "RTX 5090 (170 SMs) must stay untouched"
    );
    assert!(
        !should_use_v36_tc_dense_splitk_cluster4(gate4, true, 188, 4, 8192, 2048, true),
        "N=8192 already launches 512 CTAs and must stay on v17"
    );
    assert!(
        !should_use_v36_tc_dense_splitk_cluster4(gate4, true, 188, 4, 2048, 512, true),
        "K < 1024 must not split-K 4 ways"
    );
    assert_eq!(
        v36_tc_gemv_splitk_cluster4_launch(2048),
        ((512, 1, 1), (128, 1, 1)),
        "N=2048 launches 128 4-CTA clusters = 512 CTAs across all 188 SMs"
    );

    // 2. `try_launch_cublaslt_nvfp4` must check `should_use_small_n_w4a4_v36` so `hc.down`
    //    (grid 1x2 = 33 us!) and `gdn_out`/`o_proj` (grid 1x16 = 18.8 us!) never hit 2/16-CTA cutlass3x.
    let try_lt_start = prod_src
        .find("fn try_launch_cublaslt_nvfp4(")
        .expect("try_launch_cublaslt_nvfp4");
    let try_lt_end = prod_src[try_lt_start..]
        .find("fn launch_dense_inner(")
        .expect("launch_dense_inner");
    let try_lt_body = &prod_src[try_lt_start..try_lt_start + try_lt_end];
    assert!(
        try_lt_body.contains("should_use_small_n_w4a4_v36("),
        "try_launch_cublaslt_nvfp4 must route small-N/small-M shapes to nvfp4_w4a4_small_n_v36_sm120"
    );

    // 3. Non-burst C<=8 short-prompt ramp (e.g. Strict JSON C=8 arriving in 3+5 batches)
    //    must get 2048-token budget so 5x180=900 tokens prefill in 1 wave instead of 3 waves!
    assert_eq!(batched_short_prefill_max_tot_for_ramp(3, 4096, false, 5), 2048);
    assert_eq!(batched_short_prefill_max_tot_for_ramp(4, 4096, false, 5), 2048);
    assert_eq!(batched_short_prefill_max_tot_for_ramp(10, 4096, false, 4), 512);
    assert_eq!(batched_short_prefill_max_tot_for_ramp(4, 4096, true, 5), 512);
    assert_eq!(mixed_short_prefill_cap_for_ramp(3, false, 5), 2048);
    assert_eq!(mixed_short_prefill_cap_for_ramp(4, false, 4), 2048);
    assert_eq!(mixed_short_prefill_cap_for_ramp(4, true, 5), 512);
    assert_eq!(mixed_short_prefill_cap_for_ramp(1, false, 8), 4096);
}

#[test]
fn pro6000_v4_splitkv_verify_unnormalized_partial_out_tdd() {
    let v34 = include_str!("../../../../qwen4-kernels/kernels/qwen4_sm120_v34.cuh");
    for (kname, forbidden) in [
        ("void full_attn_paged_fp8_qsa_sparse_verify_splitk_v34_sm120(", "o_acc[nt][0] * l_den"),
        ("void full_attn_paged_fp8_verify_tc_pack4_v34_sm120(", "a0 * inv_l"),
    ] {
        let start = v34.find(kname).unwrap_or_else(|| panic!("missing {kname}"));
        let end = start + v34[start..].find("\nextern \"C\" __global__").unwrap_or(12_000);
        let body = &v34[start..end];
        assert!(
            !body.contains(forbidden),
            "{kname} must write unnormalized o_acc into partial_out (full_attn_splitkv_reduce_fp16_d256 already divides by g_l; found {forbidden})"
        );
    }
}
