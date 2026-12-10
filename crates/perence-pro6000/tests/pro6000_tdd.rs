// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Pcific Marketplaces Ltd

//! Comprehensive TDD suite for the dedicated `perence-pro6000` crate targeting NVIDIA RTX PRO
//! 6000 Blackwell Server Edition (`sm_120a`, 188 SMs, 128 MiB L2, 96 GB GDDR7 ECC, 1,597 GB/s
//! Server Edition bandwidth, PCIe Gen5 x16, configurable 400 W - 600 W passive TDP).

use perence_pro6000::{
    PRO6000_VISION_1080P_MAX_PIXELS, RTX_PRO_6000_DEFAULT_PERSISTING_L2_BYTES,
    RTX_PRO_6000_DEFAULT_POWER_LIMIT_W, RTX_PRO_6000_L2_BYTES, RTX_PRO_6000_MIN_POWER_LIMIT_W,
    RTX_PRO_6000_PCIE5_D2H_GBPS, RTX_PRO_6000_PCIE5_H2D_GBPS, RTX_PRO_6000_SERVER_BANDWIDTH_GBPS,
    RTX_PRO_6000_SM_COUNT, RTX_PRO_6000_TOTAL_VRAM_BYTES,
    green_ctx_scheduler::{
        GreenCtxSchedulerBank, MEGA_PREFILL_THRESHOLD_TOKENS, MixedDispatchMode,
        OverlapDecisionInputs, SmPartitionProfile,
    },
    kernel_tuning::{MoeKernelPath, Pro6000KernelTuning},
    l2_arena::{
        ColdWeightCachePolicy, HotExpertTracker, L2ArenaConfig, L2ArenaMode, L2ResidencyDirective,
        PRO6000_MIN_UNPINNED_GEMM_HEADROOM_BYTES, PRO6000_SHARED_EXPERT_40L_NVFP4_BYTES,
        plan_pro6000_l2_residency, pro6000_gdn_l2_subtile_max_b, pro6000_moe_down_reduce_strips,
    },
    shm_telemetry::{
        ENGINE_NAME, LiveLogTelemetry, build_shm_metrics_from_live_state,
        build_shm_metrics_from_profile, update_from_server_log_line,
    },
    telemetry_ecu::{Pro6000TelemetryEcu, ServerEcuRegime, ServerGpuSample},
    vram_planner::{
        ContextPreset, DFLASH2_RING_BYTES_PER_SLOT, MAX_CONTEXT_TOKENS, MIN_CONTEXT_TOKENS,
        Pro6000VramRequest, VISION_1080P_SCRATCH_BYTES, VramPlanError, build_elastic_vmm_plan,
        kv_bytes_per_token, kv_page_bytes, plan_pro6000_vram, qsa_indexer_cache_bytes,
        qsa_score_scratch_bytes, should_swap_kv_instead_of_recompute,
    },
};
use qwen4_core::{KvCacheDType, NUM_FULL_ATTENTION_LAYERS, Qwen4Config};
use qwen4_server::gpu_engine::LiveEngineShmSnapshot;

const MIB: usize = 1024 * 1024;
const GIB: usize = 1024 * 1024 * 1024;

// ============================================================================
// 1. Silicon Constants
// ============================================================================

#[test]
fn silicon_constants_match_rtx_pro_6000_blackwell_server_edition() {
    assert_eq!(RTX_PRO_6000_SM_COUNT, 188);
    assert_eq!(RTX_PRO_6000_L2_BYTES, 128 * MIB);
    assert_eq!(RTX_PRO_6000_DEFAULT_PERSISTING_L2_BYTES, 96 * MIB);
    assert_eq!(RTX_PRO_6000_TOTAL_VRAM_BYTES, 96 * GIB);
    assert!((RTX_PRO_6000_SERVER_BANDWIDTH_GBPS - 1_597.0).abs() < 1e-6);
    assert!((55.0..=64.0).contains(&RTX_PRO_6000_PCIE5_H2D_GBPS));
    assert!((55.0..=64.0).contains(&RTX_PRO_6000_PCIE5_D2H_GBPS));
    assert!((RTX_PRO_6000_DEFAULT_POWER_LIMIT_W - 600.0).abs() < 1e-6);
    assert!((RTX_PRO_6000_MIN_POWER_LIMIT_W - 400.0).abs() < 1e-6);
    // Native 1080p aligned to 32px merge factor = 1920 * 1088 = 2,088,960 (2,040 LLM visual tokens).
    assert_eq!(PRO6000_VISION_1080P_MAX_PIXELS, 2_088_960);
    assert_eq!(PRO6000_VISION_1080P_MAX_PIXELS / (32 * 32), 2_040);
}

// ============================================================================
// 2. 96 GB 1M-Context VRAM Planner
// ============================================================================

#[test]
fn vram_planner_context_presets_and_bounds() {
    assert_eq!(MIN_CONTEXT_TOKENS, 4_096);
    assert_eq!(MAX_CONTEXT_TOKENS, 1_048_576);
    assert_eq!(ContextPreset::Ctx256K.tokens(), 262_144);
    assert_eq!(ContextPreset::Ctx512K.tokens(), 524_288);
    assert_eq!(ContextPreset::Ctx1M.tokens(), 1_048_576);
    assert_eq!(ContextPreset::parse_str("256k"), Some(ContextPreset::Ctx256K));
    assert_eq!(ContextPreset::parse_str("512K"), Some(ContextPreset::Ctx512K));
    assert_eq!(ContextPreset::parse_str("1m"), Some(ContextPreset::Ctx1M));
    assert_eq!(ContextPreset::parse_str("1024k"), Some(ContextPreset::Ctx1M));
    assert_eq!(ContextPreset::parse_str("2m"), None);

    let too_small = Pro6000VramRequest {
        max_seq_len: 2_048,
        ..Pro6000VramRequest::default()
    };
    assert_eq!(
        plan_pro6000_vram(too_small),
        Err(VramPlanError::UnsupportedContext(2_048))
    );

    let too_big = Pro6000VramRequest {
        max_seq_len: 2_097_152,
        ..Pro6000VramRequest::default()
    };
    assert_eq!(
        plan_pro6000_vram(too_big),
        Err(VramPlanError::UnsupportedContext(2_097_152))
    );

    let zero_slots = Pro6000VramRequest {
        max_concurrent_slots: 0,
        ..Pro6000VramRequest::default()
    };
    assert_eq!(
        plan_pro6000_vram(zero_slots),
        Err(VramPlanError::UnsupportedSlots(0))
    );

    let too_many_slots = Pro6000VramRequest {
        max_concurrent_slots: 65,
        ..Pro6000VramRequest::default()
    };
    assert_eq!(
        plan_pro6000_vram(too_many_slots),
        Err(VramPlanError::UnsupportedSlots(65))
    );
}

#[test]
fn vram_planner_exact_fp8_and_bf16_kv_math_and_1m_budget_with_ecc() {
    // FP8 E4M3: 10 layers * 2 (K+V) * 2 KV heads * 256 head_dim * 16 tokens * 1B = 163,840 B
    //         + 10 layers * 2 * 2 * 16 * 4B scales = 2,560 B => 166,400 B / page (10,400 B / tok).
    assert_eq!(kv_page_bytes(KvCacheDType::FP8E4M3), 166_400);
    assert_eq!(kv_bytes_per_token(KvCacheDType::FP8E4M3), 10_400);
    // BF16: 10 * 2 * 2 * 256 * 16 * 2B = 327,680 B / page (20,480 B / tok).
    assert_eq!(kv_page_bytes(KvCacheDType::BF16), 327_680);
    assert_eq!(kv_bytes_per_token(KvCacheDType::BF16), 20_480);

    // ECC-trimmed live Server Edition VRAM (~95.5 GiB = 97,887 MiB).
    let ecc_vram = 97_887 * MIB;
    for preset in [ContextPreset::Ctx256K, ContextPreset::Ctx512K, ContextPreset::Ctx1M] {
        let ctx = preset.tokens();
        let req = Pro6000VramRequest {
            total_vram_bytes: ecc_vram,
            max_seq_len: ctx,
            max_concurrent_slots: 64,
            kv_dtype: KvCacheDType::FP8E4M3,
            ..Pro6000VramRequest::default()
        };
        let plan = plan_pro6000_vram(req).expect("96 GB ECC PRO 6000 fits 256K/512K/1M FP8");
        assert!(plan.unified_paged_kv_only);
        assert_eq!(plan.duplicate_single_stream_kv_bytes, 0);
        assert_eq!(plan.max_concurrent_slots, 64);
        assert_eq!(plan.qsa_covered_tokens, ctx, "no 64K QSA clamp on 96 GB PRO 6000");
        assert_eq!(plan.qsa_indexer_bytes, qsa_indexer_cache_bytes(ctx, true));
        assert_eq!(
            plan.qsa_score_scratch_bytes,
            qsa_score_scratch_bytes(RTX_PRO_6000_SM_COUNT, ctx)
        );
        assert_eq!(plan.dflash2_ring_pool_bytes, 64 * DFLASH2_RING_BYTES_PER_SLOT);
        assert_eq!(plan.vision_max_pixels, PRO6000_VISION_1080P_MAX_PIXELS);
        assert_eq!(plan.vision_scratch_bytes, VISION_1080P_SCRATCH_BYTES);
        assert!(
            plan.kv_pages >= ctx / 16,
            "must hold at least one full {ctx}-token stream in paged KV"
        );
        // At 1M on 96 GB ECC, FP8 KV holds >= 3M+ tokens total across concurrent slots!
        assert!(
            plan.total_committed_bytes + plan.headroom_bytes <= ecc_vram,
            "committed + headroom must fit inside ECC-trimmed live VRAM"
        );
        assert_eq!(plan.kv_pool_bytes % plan.elastic_vmm_granularity_bytes, 0);

        let vmm = build_elastic_vmm_plan(&plan);
        assert!(vmm.total_chunks * vmm.granularity >= plan.kv_pool_bytes);
        assert_eq!(vmm.pinned_tail_chunks, 1);
    }

    // QSA score scratch allocates ~1.5 GiB at 512K and ~3.0 GiB at 1M for full 376-CTA occupancy.
    let s512 = qsa_score_scratch_bytes(RTX_PRO_6000_SM_COUNT, 524_288);
    let s1m = qsa_score_scratch_bytes(RTX_PRO_6000_SM_COUNT, 1_048_576);
    assert!((1_400 * MIB..=1_600 * MIB).contains(&s512), "512K scratch={s512}");
    assert!((2_800 * MIB..=3 * GIB).contains(&s1m), "1M scratch={s1m}");

    // BF16 opt-in also fits 1M context cleanly on 96 GB PRO 6000!
    let bf16_1m = plan_pro6000_vram(Pro6000VramRequest {
        total_vram_bytes: ecc_vram,
        max_seq_len: 1_048_576,
        kv_dtype: KvCacheDType::BF16,
        ..Pro6000VramRequest::default()
    })
    .expect("1M BF16 must fit on 96 GB PRO 6000");
    assert_eq!(bf16_1m.kv_dtype, KvCacheDType::BF16);
    assert!(bf16_1m.kv_pages >= 65_536);

    // PCIe Gen5 x16 swap-vs-recompute decision works cleanly when enabled.
    let swap_plan = plan_pro6000_vram(Pro6000VramRequest {
        enable_host_swap: true,
        pcie_gen: 5,
        ..Pro6000VramRequest::default()
    })
    .unwrap();
    assert!(swap_plan.host_swap.enabled);
    assert!((swap_plan.host_swap.pcie_h2d_gbps - RTX_PRO_6000_PCIE5_H2D_GBPS).abs() < 1e-6);
    assert!(should_swap_kv_instead_of_recompute(
        &swap_plan.host_swap,
        65_536,
        KvCacheDType::FP8E4M3,
        60_000.0
    ));
}

// ============================================================================
// 3. 128 MiB L2 Residency Arena & Trick 2 HotExpertTracker
// ============================================================================

#[test]
fn l2_arena_all_three_modes_headroom_and_live_hw_clamp() {
    let ssm_slot = Qwen4Config::qwen4_35b_a3b().ssm_state_bytes_per_slot();
    assert!((29 * MIB..=34 * MIB).contains(&ssm_slot));

    // Default config: 128 MiB L2, 96 MiB persisting cap, 32 MiB unpinned GEMM headroom.
    let base = L2ArenaConfig::default();
    assert_eq!(base.total_l2_bytes, 128 * MIB);
    assert_eq!(base.min_unpinned_gemm_headroom_bytes, PRO6000_MIN_UNPINNED_GEMM_HEADROOM_BYTES);
    assert_eq!(base.effective_persisting_cap_bytes(), 96 * MIB);

    // Live hardware clamp: if CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE reports 64 MiB,
    // effective cap must never exceed 64 MiB.
    let clamped = base.with_live_hw_cap(64 * MIB);
    assert_eq!(clamped.effective_persisting_cap_bytes(), 64 * MIB);

    // Mode 1: SsmOnly pins 1..=3 slots (30..90 MiB, clamped to cap), EvictFirst cold experts.
    for slots in 1..=3 {
        let dir = plan_pro6000_l2_residency(&base, slots, ssm_slot, 0);
        match dir {
            L2ResidencyDirective::PinSsmOnly {
                ssm_bytes,
                pinned_slots,
                cold_experts,
            } => {
                assert_eq!(pinned_slots, slots);
                assert_eq!(ssm_bytes, (slots * ssm_slot).min(base.effective_persisting_cap_bytes()));
                assert_eq!(cold_experts, ColdWeightCachePolicy::EvictFirst);
            }
            other => panic!("expected PinSsmOnly for slots={slots}, got {other:?}"),
        }
    }

    // Mode 2: SsmPlusSharedExpert pins 30 MiB SSM + 40-layer shared expert slice up to cap.
    let shared_cfg = L2ArenaConfig {
        mode: L2ArenaMode::SsmPlusSharedExpert,
        ..base
    };
    match plan_pro6000_l2_residency(&shared_cfg, 1, ssm_slot, 0) {
        L2ResidencyDirective::PinSsmPlusSharedExpert {
            ssm_bytes,
            shared_expert_bytes,
            total_pinned_bytes,
            cold_experts,
        } => {
            assert_eq!(ssm_bytes, ssm_slot);
            assert!(shared_expert_bytes > 0);
            assert!(shared_expert_bytes <= PRO6000_SHARED_EXPERT_40L_NVFP4_BYTES);
            assert_eq!(total_pinned_bytes, ssm_bytes + shared_expert_bytes);
            assert!(total_pinned_bytes <= shared_cfg.effective_persisting_cap_bytes());
            assert_eq!(cold_experts, ColdWeightCachePolicy::EvictFirst);
        }
        other => panic!("expected PinSsmPlusSharedExpert, got {other:?}"),
    }

    // Mode 3: SsmPlusHotRouted pins 30 MiB SSM + hot routed expert staging arena up to cap.
    let hot_cfg = L2ArenaConfig {
        mode: L2ArenaMode::SsmPlusHotRouted,
        ..base
    };
    match plan_pro6000_l2_residency(&hot_cfg, 1, ssm_slot, 0) {
        L2ResidencyDirective::PinSsmPlusHotRouted {
            ssm_bytes,
            hot_routed_bytes,
            total_pinned_bytes,
            cold_experts,
        } => {
            assert_eq!(ssm_bytes, ssm_slot);
            assert!(hot_routed_bytes >= 32 * MIB);
            assert_eq!(total_pinned_bytes, ssm_bytes + hot_routed_bytes);
            assert!(total_pinned_bytes <= hot_cfg.effective_persisting_cap_bytes());
            assert_eq!(cold_experts, ColdWeightCachePolicy::EvictFirst);
        }
        other => panic!("expected PinSsmPlusHotRouted, got {other:?}"),
    }

    // High concurrency C >= 3 with shared prefix KV pins up to cap across all 10 full-attn layers.
    match plan_pro6000_l2_residency(&base, 8, ssm_slot, 120 * MIB) {
        L2ResidencyDirective::PinSharedPrefixKv {
            bytes,
            num_layers_contiguous,
            cold_experts,
        } => {
            assert_eq!(bytes, 96 * MIB);
            assert_eq!(num_layers_contiguous, NUM_FULL_ATTENTION_LAYERS);
            assert_eq!(cold_experts, ColdWeightCachePolicy::EvictFirst);
        }
        other => panic!("expected PinSharedPrefixKv at C=8, got {other:?}"),
    }

    // Parse & format modes cleanly.
    assert_eq!(L2ArenaMode::parse_str("ssm-only"), Some(L2ArenaMode::SsmOnly));
    assert_eq!(
        L2ArenaMode::parse_str("ssm-shared"),
        Some(L2ArenaMode::SsmPlusSharedExpert)
    );
    assert_eq!(
        L2ArenaMode::parse_str("ssm-hot-routed"),
        Some(L2ArenaMode::SsmPlusHotRouted)
    );
    assert_eq!(L2ArenaMode::SsmOnly.as_str(), "ssm-only");
    assert_eq!(L2ArenaMode::SsmPlusSharedExpert.as_str(), "ssm-shared");
    assert_eq!(L2ArenaMode::SsmPlusHotRouted.as_str(), "ssm-hot-routed");

    // 128 MiB wide-L2 GDN sub-tile and single-strip MoE down-reduce.
    assert_eq!(pro6000_gdn_l2_subtile_max_b(RTX_PRO_6000_L2_BYTES, false), 10_240);
    assert_eq!(pro6000_gdn_l2_subtile_max_b(RTX_PRO_6000_L2_BYTES, true), 10_240);
    assert_eq!(pro6000_moe_down_reduce_strips(RTX_PRO_6000_L2_BYTES, 4_096), 1);
    assert_eq!(pro6000_moe_down_reduce_strips(RTX_PRO_6000_L2_BYTES, 8_192), 1);
    assert_eq!(pro6000_moe_down_reduce_strips(RTX_PRO_6000_L2_BYTES, 16_384), 2);
}

#[test]
fn hot_expert_tracker_hysteresis_ignores_jitter_and_repacks_on_domain_shift() {
    let mut tracker = HotExpertTracker::new(4, 256, 8, 32, 0.35, 16);

    // Phase 1: "coding" domain hits experts 0..8 across all 4 layers.
    let coding: [u16; 8] = [0, 1, 2, 3, 4, 5, 6, 7];
    let coding_refs: [&[u16]; 4] = [&coding, &coding, &coding, &coding];
    let mut initial_repacks = 0usize;
    for _ in 0..32 {
        if let Some(plan) = tracker.record_step(&coding_refs) {
            initial_repacks += 1;
            assert_eq!(plan.hot_experts_per_layer.len(), 4);
            for layer in &plan.hot_experts_per_layer {
                assert_eq!(layer.len(), 8);
            }
        }
    }
    assert_eq!(initial_repacks, 1, "initial warmup should pack once, not thrash");
    assert_eq!(tracker.repack_count(), 1);

    // Phase 2: minor jitter (1 out of 8 experts changes = 12.5% < 35% threshold) -> ZERO repacks!
    let jitter: [u16; 8] = [0, 1, 2, 3, 4, 5, 6, 99];
    let jitter_refs: [&[u16]; 4] = [&jitter, &jitter, &jitter, &jitter];
    for _ in 0..40 {
        assert!(
            tracker.record_step(&jitter_refs).is_none(),
            "minor 12.5% jitter must not trigger arena repack"
        );
    }
    assert_eq!(tracker.repack_count(), 1);

    // Phase 3: sustained domain shift ("biology" hits experts 200..208 -> 100% shift) triggers repack!
    let biology: [u16; 8] = [200, 201, 202, 203, 204, 205, 206, 207];
    let bio_refs: [&[u16]; 4] = [&biology, &biology, &biology, &biology];
    let mut bio_plan = None;
    for _ in 0..32 {
        if let Some(plan) = tracker.record_step(&bio_refs) {
            bio_plan = Some(plan);
        }
    }
    let plan = bio_plan.expect("sustained coding -> biology shift must trigger repack");
    assert!(plan.shift_fraction >= 0.35);
    assert_eq!(tracker.repack_count(), 2);
    for layer in tracker.active_hot_set() {
        assert!(
            layer.iter().all(|&e| (200..208).contains(&e)),
            "active hot set must converge to biology experts: {layer:?}"
        );
    }
}

// ============================================================================
// 4. 188-SM Green Context Partition Bank
// ============================================================================

#[test]
fn green_ctx_bank_188_sms_exact_profiles_and_safety_gates() {
    let mut bank = GreenCtxSchedulerBank::preallocate_for_sm_count(RTX_PRO_6000_SM_COUNT);

    let full = bank.slot(SmPartitionProfile::FullGpu);
    let light = bank.slot(SmPartitionProfile::LightMixed);
    let heavy = bank.slot(SmPartitionProfile::HeavyMixed);
    let mega = bank.slot(SmPartitionProfile::MegaPrefillMixed);

    assert_eq!((full.compute_sms, full.decode_sms), (188, 0));
    assert_eq!((light.compute_sms, light.decode_sms), (48, 140));
    assert_eq!((heavy.compute_sms, heavy.decode_sms), (80, 108));
    assert_eq!((mega.compute_sms, mega.decode_sms), (96, 92));

    // All non-FullGpu compute partitions are 8-SM aligned and sum to 188 SMs.
    for slot in [light, heavy, mega] {
        assert_eq!(slot.compute_sms % 8, 0);
        assert_eq!(slot.compute_sms + slot.decode_sms, 188);
        assert!(slot.partition_plan.is_some());
    }

    // Solo decode -> FullGpuSolo
    assert_eq!(
        bank.decide_dispatch(OverlapDecisionInputs {
            active_decode_slots: 4,
            prefill_tokens: 0,
            has_vision_vit: false,
            is_bw_bound_prefill_moe: false,
            kernel_has_spinlock: false,
        }),
        MixedDispatchMode::FullGpuSolo
    );

    // Short prompt (<= 512) -> RaggedInline
    assert_eq!(
        bank.decide_dispatch(OverlapDecisionInputs {
            active_decode_slots: 4,
            prefill_tokens: 256,
            has_vision_vit: false,
            is_bw_bound_prefill_moe: false,
            kernel_has_spinlock: false,
        }),
        MixedDispatchMode::RaggedInline
    );

    // Medium prompt (2K) -> LightMixed (48/140)
    assert_eq!(
        bank.decide_dispatch(OverlapDecisionInputs {
            active_decode_slots: 4,
            prefill_tokens: 2_048,
            has_vision_vit: false,
            is_bw_bound_prefill_moe: false,
            kernel_has_spinlock: false,
        }),
        MixedDispatchMode::GreenContextOverlap(SmPartitionProfile::LightMixed)
    );

    // Long prompt (16K) or Vision ViT -> HeavyMixed (80/108)
    assert_eq!(
        bank.decide_dispatch(OverlapDecisionInputs {
            active_decode_slots: 4,
            prefill_tokens: 16_384,
            has_vision_vit: false,
            is_bw_bound_prefill_moe: false,
            kernel_has_spinlock: false,
        }),
        MixedDispatchMode::GreenContextOverlap(SmPartitionProfile::HeavyMixed)
    );
    assert_eq!(
        bank.decide_dispatch(OverlapDecisionInputs {
            active_decode_slots: 2,
            prefill_tokens: 128,
            has_vision_vit: true,
            is_bw_bound_prefill_moe: false,
            kernel_has_spinlock: false,
        }),
        MixedDispatchMode::GreenContextOverlap(SmPartitionProfile::HeavyMixed)
    );

    // Giant 64K..1M prefill -> MegaPrefillMixed (96/92)
    assert_eq!(
        bank.decide_dispatch(OverlapDecisionInputs {
            active_decode_slots: 2,
            prefill_tokens: MEGA_PREFILL_THRESHOLD_TOKENS,
            has_vision_vit: false,
            is_bw_bound_prefill_moe: false,
            kernel_has_spinlock: false,
        }),
        MixedDispatchMode::GreenContextOverlap(SmPartitionProfile::MegaPrefillMixed)
    );

    // Spinlock & BW+BW prefill MoE safety gates force SerializedChunked.
    assert_eq!(
        bank.decide_dispatch(OverlapDecisionInputs {
            active_decode_slots: 4,
            prefill_tokens: 131_072,
            has_vision_vit: false,
            is_bw_bound_prefill_moe: true,
            kernel_has_spinlock: false,
        }),
        MixedDispatchMode::SerializedChunked
    );

    // Full 8-SM pre-allocated ladder (`16/172` through `128/60`) sums to 188 SMs on every rung.
    let expected_rungs = [
        (16, 172),
        (32, 156),
        (48, 140),
        (64, 124),
        (80, 108),
        (96, 92),
        (112, 76),
        (128, 60),
    ];
    for (idx, &(exp_c, exp_d)) in expected_rungs.iter().enumerate() {
        let s = bank.ladder[idx];
        assert_eq!((s.compute_sms, s.decode_sms), (exp_c, exp_d));
        assert_eq!(s.compute_sms % 8, 0);
        assert_eq!(s.compute_sms + s.decode_sms, 188);
        assert!(s.partition_plan.is_some());
    }
    assert_eq!(
        bank.decide_dispatch_ladder(OverlapDecisionInputs {
            active_decode_slots: 4,
            prefill_tokens: 8_192,
            has_vision_vit: false,
            is_bw_bound_prefill_moe: false,
            kernel_has_spinlock: false,
        }),
        MixedDispatchMode::GreenContextOverlap(SmPartitionProfile::Ladder(128))
    );
    assert_eq!(
        bank.decide_dispatch_ladder(OverlapDecisionInputs {
            active_decode_slots: 48,
            prefill_tokens: 2_048,
            has_vision_vit: false,
            is_bw_bound_prefill_moe: false,
            kernel_has_spinlock: false,
        }),
        MixedDispatchMode::GreenContextOverlap(SmPartitionProfile::Ladder(16))
    );
    assert_eq!(
        bank.decide_dispatch(OverlapDecisionInputs {
            active_decode_slots: 4,
            prefill_tokens: 131_072,
            has_vision_vit: false,
            is_bw_bound_prefill_moe: false,
            kernel_has_spinlock: true,
        }),
        MixedDispatchMode::SerializedChunked
    );
}

// ============================================================================
// 5. 188-SM Kernel Tuning
// ============================================================================

#[test]
fn kernel_tuning_188_sm_compute_to_bw_ratio_and_1024_row_verify() {
    let tuning = Pro6000KernelTuning::for_pro6000();
    assert_eq!(tuning.sm_count, 188);
    assert!((tuning.server_bandwidth_gbps - 1_597.0).abs() < 1e-6);
    assert_eq!(tuning.max_verify_rows, 1_024);

    // 188 SMs / 1.597 TB/s ≈ 117.72 SMs per TB/s (+24% vs RTX 5090's ~94.9 SMs per TB/s).
    let ratio = tuning.compute_to_bw_ratio_sms_per_tbps();
    assert!(ratio > 115.0 && ratio < 120.0, "ratio={ratio}");

    assert_eq!(tuning.select_moe_path(1), MoeKernelPath::W4A16Direct);
    assert_eq!(tuning.select_moe_path(64), MoeKernelPath::W4A16GroupedM16);
    assert_eq!(tuning.select_moe_path(256), MoeKernelPath::W4A4FusedM16);
    assert_eq!(tuning.select_moe_path(512), MoeKernelPath::W4A4TmaM64WideL2);

    // Single-stream DFlash2 uses real 8-position draft block (dead 16-token cap removed).
    assert_eq!(tuning.max_spec_k_single_stream, 8);
    assert_eq!(tuning.recommended_spec_k(1, 1_024), 8);
    assert_eq!(tuning.recommended_spec_k(32, 1_024), 16);
    assert_eq!(tuning.recommended_spec_k(64, 1_024), 16);
    assert_eq!(tuning.recommended_spec_k(64, 512), 8);
    // 1-strip wide-L2 MoE down-reduce covers B<=10240 on 128 MiB L2 PRO 6000 (80 MiB block_out),
    // while keeping B<=4096 on 96 MiB L2 RTX 5090.
    assert!(qwen4_server::gpu_engine::wide_l2_moe_down_use_1strip(10240, 128 * 1024 * 1024));
    assert!(!qwen4_server::gpu_engine::wide_l2_moe_down_use_1strip(10241, 128 * 1024 * 1024));
    assert!(qwen4_server::gpu_engine::wide_l2_moe_down_use_1strip(4096, 96 * 1024 * 1024));
    assert!(!qwen4_server::gpu_engine::wide_l2_moe_down_use_1strip(8192, 96 * 1024 * 1024));

    assert!(!tuning.pdl_chained_boundaries().is_empty());
}

// ============================================================================
// 6. Server Edition Passive-Cooled NVML ECU (400 W - 600 W)
// ============================================================================

#[test]
fn server_ecu_adapts_cleanly_across_400w_450w_500w_600w_envelopes() {
    let ecu = Pro6000TelemetryEcu::default();
    assert!((ecu.default_power_limit_w - 600.0).abs() < 1e-6);

    // Parses live nvidia-smi CSV including live power.limit and ECC memory.total.
    let parsed = Pro6000TelemetryEcu::parse_nvidia_smi_csv(
        "62, 340.5, 450.0, 97887, 2610, 14001, 5, 16",
    )
    .expect("valid nvidia-smi CSV");
    assert_eq!(parsed.die_temp_c, 62);
    assert!((parsed.power_limit_w - 450.0).abs() < 1e-6);
    assert_eq!(parsed.total_vram_bytes, 97_887 * MIB);
    assert_eq!(parsed.pcie_gen, 5);
    assert_eq!(parsed.pcie_width, 16);

    // Works cleanly across 400 W, 450 W, 500 W, and 600 W server chassis power caps.
    for limit_w in [400.0f64, 450.0, 500.0, 600.0] {
        let cool = ServerGpuSample {
            die_temp_c: 58,
            mem_temp_c: 68,
            power_draw_w: limit_w * 0.75,
            power_limit_w: limit_w,
            total_vram_bytes: 97_887 * MIB,
            sm_clock_mhz: 2_600,
            mem_clock_mhz: 14_001,
            pcie_gen: 5,
            pcie_width: 16,
            thermal_throttle_active: false,
            power_cap_throttle_active: false,
        };
        let d_cool = ecu.evaluate(&cool, 16);
        assert_eq!(d_cool.regime, ServerEcuRegime::FullPerformance);
        assert_eq!(d_cool.effective_power_limit_w, limit_w as u16);
        assert!(!d_cool.trim_host_engram_page_cache);

        let near_cap = ServerGpuSample {
            power_draw_w: limit_w * 0.98,
            power_cap_throttle_active: true,
            ..cool
        };
        let d_cap = ecu.evaluate(&near_cap, 16);
        assert_eq!(d_cap.regime, ServerEcuRegime::PowerCapTrim);
        assert!(d_cap.max_spec_k <= 12);
        assert!(!d_cap.trim_host_engram_page_cache);

        let hot = ServerGpuSample {
            die_temp_c: 86,
            thermal_throttle_active: true,
            ..cool
        };
        let d_hot = ecu.evaluate(&hot, 16);
        assert_eq!(d_hot.regime, ServerEcuRegime::ThermalProtect);
        assert!(d_hot.max_spec_k <= 8);
        assert!(!d_hot.trim_host_engram_page_cache);
    }
}

// ============================================================================
// 7. 5 Hz PerenceUI SHM Telemetry Publisher
// ============================================================================

#[test]
fn shm_telemetry_reports_perence_pro6000_128m_l2_and_mega_prefill_split() {
    let plan = plan_pro6000_vram(Pro6000VramRequest {
        max_seq_len: 1_048_576,
        ..Pro6000VramRequest::default()
    })
    .unwrap();
    let l2_cfg = L2ArenaConfig {
        mode: L2ArenaMode::SsmPlusSharedExpert,
        ..L2ArenaConfig::default()
    };
    let bank = GreenCtxSchedulerBank::preallocate_for_sm_count(RTX_PRO_6000_SM_COUNT);

    let m = build_shm_metrics_from_profile(
        None,
        &plan,
        &l2_cfg,
        &bank,
        SmPartitionProfile::MegaPrefillMixed,
    );
    assert_eq!(m.engine, ENGINE_NAME);
    assert_eq!(m.engine, "perence-pro6000");
    assert_eq!(m.decode_sms, 92);
    assert_eq!(m.prefill_sms, 96);
    assert!(m.l2_pinned_bytes > 30 * MIB as u64 && m.l2_pinned_bytes <= 96 * MIB as u64);
    assert!(m.l2_owner.contains("Shared Expert"));

    // Live log parser + live engine snapshot conversion.
    let mut log = LiveLogTelemetry::default();
    assert!(update_from_server_log_line(
        &mut log,
        "INFO completed generation prompt_tokens=131072, prefix_reused_tokens=65536, completion_tokens=128, ttft_ms=820.5, decode_tps=195.4, pf_ms=790.0, verify_ms=650.0, rounds=32, b_hist=1/4/12/15"
    ));
    assert_eq!(log.last_prompt_tokens, 131_072);
    assert_eq!(log.last_cached_tokens, 65_536);

    let snap = LiveEngineShmSnapshot {
        l2_pinned_bytes: 96 * MIB as u64,
        l2_owner_code: 2,
        active_kernel_code: 3,
        kv_used_pages: 65_536,
        kv_total_pages: plan.kv_pages as u32,
        active_batch: 8,
        decode_sms: 108,
        prefill_sms: 80,
        decode_step_ms: 4.8,
        prefill_step_ms: 420.0,
        prefill_tok_per_s: 120_000.0,
        decode_tok_per_s: 1_520.0,
        prefill_tokens_in_flight: 131_072,
    };
    let live = build_shm_metrics_from_live_state(ENGINE_NAME, &snap, &plan);
    assert_eq!(live.engine, "perence-pro6000");
    assert_eq!(live.kv_used_pages, 65_536);
    assert_eq!(live.decode_sms, 108);
    assert_eq!(live.prefill_sms, 80);

    // SHM v2 CUDA Graph telemetry counters propagate from global_kernel_coverage() through SHM.
    let cov = qwen4_kernels::global_kernel_coverage();
    cov.reset_counts();
    cov.record_cuda_graph_recapture();
    cov.record_decode_step(true);
    cov.record_decode_step(true);
    let live_clean = build_shm_metrics_from_live_state(ENGINE_NAME, &snap, &plan);
    assert_eq!(live_clean.cuda_graph_hits, 2);
    assert_eq!(live_clean.cuda_graph_breaks, 0);
    assert_eq!(live_clean.cuda_graph_recaptures, 1);
    assert!(live_clean.cuda_graph_break_reason.is_empty());

    cov.record_decode_step_with_reason(false, qwen4_kernels::backend::GRAPH_BREAK_MASKED_VERIFY);
    let live_break = build_shm_metrics_from_live_state(ENGINE_NAME, &snap, &plan);
    assert_eq!(live_break.cuda_graph_hits, 2);
    assert_eq!(live_break.cuda_graph_breaks, 1);
    assert_eq!(live_break.cuda_graph_recaptures, 1);
    assert_eq!(live_break.cuda_graph_break_reason, "masked_verify");
    let dir = std::env::temp_dir().join(format!("perence_pro6000_shm_v2_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let shm_path = dir.join("perence_telemetry.shm");
    let writer = perence_probe::shm::ShmTelemetryWriter::create(&shm_path).unwrap();
    writer.write(&live_break).unwrap();
    let loaded_v2 = perence_probe::shm::read_shm_telemetry(&shm_path).unwrap().unwrap();
    assert_eq!(loaded_v2.cuda_graph_hits, 2);
    assert_eq!(loaded_v2.cuda_graph_breaks, 1);
    assert_eq!(loaded_v2.cuda_graph_recaptures, 1);
    assert_eq!(loaded_v2.cuda_graph_break_reason, "masked_verify");
    let _ = std::fs::remove_dir_all(&dir);

    // MaskedEager steps must be counted separately from graphed_decode_steps.
    cov.reset_counts();
    cov.record_decode_step(true);
    cov.record_masked_eager_decode_step();
    let health = cov.health_snapshot();
    assert_eq!(health.graphed_decode_steps, 1);
    assert_eq!(health.masked_eager_decode_steps, 1);
    assert_eq!(health.eager_decode_steps, 0);
    cov.reset_counts();
}
