// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Pcific Marketplaces Ltd

use perence_5090::{
    RTX5090_HW_MAX_PERSISTING_L2_BYTES, RTX5090_L2_BYTES, RTX5090_SM_COUNT,
    RTX5090_TOTAL_VRAM_BYTES,
    green_ctx_scheduler::{GreenCtxSchedulerBank, MixedDispatchMode, OverlapDecisionInputs, SmPartitionProfile},
    kernel_tuning::{MoeKernelPath, Rtx5090KernelTuning},
    l2_arena::{
        ColdWeightCachePolicy, L2ArenaConfig, L2ResidencyDirective, plan_rtx5090_l2_residency,
        rtx5090_gdn_l2_subtile_max_b, rtx5090_moe_down_reduce_strips,
    },
    telemetry_ecu::{DiscreteEcuRegime, DiscreteGpuSample, Rtx5090TelemetryEcu},
    vram_planner::{
        QsaIndexerMode, Rtx5090VramRequest, build_elastic_vmm_plan, plan_rtx5090_vram,
        should_swap_kv_instead_of_recompute,
    },
};
use qwen4_core::KvCacheDType;

#[test]
fn vram_planner_64k_default_is_unified_32_slots_and_fits_32gib() {
    let plan = plan_rtx5090_vram(Rtx5090VramRequest::default()).expect("64K plan must succeed");
    assert_eq!(plan.max_seq_len, 65_536);
    assert_eq!(plan.kv_dtype, KvCacheDType::FP8E4M3);
    assert!(plan.unified_paged_kv_only);
    assert_eq!(
        plan.duplicate_single_stream_kv_bytes, 0,
        "must eliminate duplicate single-stream KV buffer"
    );
    assert_eq!(plan.max_concurrent_slots, 32);
    assert!(plan.kv_pages >= 20_000, "64K pool must hold >= 320K tokens");
    assert!(plan.headroom_bytes >= 1536 * 1024 * 1024);
    assert!(plan.total_committed_bytes + plan.headroom_bytes <= RTX5090_TOTAL_VRAM_BYTES);

    let vmm = build_elastic_vmm_plan(&plan);
    assert_eq!(vmm.granularity, 2 * 1024 * 1024);
    assert_eq!(vmm.pinned_tail_chunks, 1, "must reserve pinned dummy tail for CUDA Graphs");
    assert!(vmm.reserved_bytes() >= plan.kv_pool_bytes);
}

#[test]
fn vram_planner_256k_expands_cleanly_to_16_slots_compact_qsa_and_optional_swap() {
    let req = Rtx5090VramRequest {
        max_seq_len: 262_144,
        enable_host_swap: true,
        pcie_gen: 4,
        ..Rtx5090VramRequest::default()
    };
    let plan = plan_rtx5090_vram(req).expect("256K plan must fit in 32 GiB");
    assert_eq!(plan.max_seq_len, 262_144);
    assert_eq!(plan.max_concurrent_slots, 16);
    assert_eq!(plan.qsa_indexer_mode, QsaIndexerMode::CompactPaged);
    assert!(
        plan.qsa_indexer_bytes <= 256 * 1024 * 1024,
        "compact/paged QSA indexer must stay <= 256 MiB at 256K"
    );
    assert!(plan.kv_pages * 16 >= 262_144, "pool must back at least one full 256K stream");
    assert!(plan.total_committed_bytes + plan.headroom_bytes <= RTX5090_TOTAL_VRAM_BYTES);
    assert!(plan.host_swap.enabled);
    assert!(should_swap_kv_instead_of_recompute(
        &plan.host_swap,
        16_384,
        KvCacheDType::FP8E4M3,
        32_000.0
    ));
    assert!(!should_swap_kv_instead_of_recompute(
        &plan.host_swap,
        128,
        KvCacheDType::FP8E4M3,
        32_000.0
    ));
}

#[test]
fn green_ctx_scheduler_preallocates_5090_bank_and_enforces_safety_gates() {
    let mut bank = GreenCtxSchedulerBank::preallocate_for_sm_count(RTX5090_SM_COUNT);
    assert_eq!(bank.total_sms, 170);

    let full = bank.slot(SmPartitionProfile::FullGpu);
    assert_eq!((full.compute_sms, full.decode_sms), (170, 0));
    let light = bank.slot(SmPartitionProfile::LightMixed);
    assert_eq!(light.compute_sms + light.decode_sms, 170);
    assert!(light.decode_sms >= 128, "decode must retain >= 128 SMs for 1.73 TB/s GDDR7");
    let heavy = bank.slot(SmPartitionProfile::HeavyMixed);
    assert_eq!(heavy.compute_sms + heavy.decode_sms, 170);
    assert!(heavy.decode_sms >= 96, "heavy split decode must retain >= 96 SMs for 1.73 TB/s");

    // Short prompt (<= 512 tokens) -> V15 ragged inline mixing, no Green Context split
    assert_eq!(
        bank.decide_dispatch(OverlapDecisionInputs {
            active_decode_slots: 4,
            prefill_tokens: 384,
            has_vision_vit: false,
            is_bw_bound_prefill_moe: false,
            kernel_has_spinlock: false,
        }),
        MixedDispatchMode::RaggedInline
    );

    // Long compute-bound prefill while decoding -> Green Context spatial overlap
    assert_eq!(
        bank.decide_dispatch(OverlapDecisionInputs {
            active_decode_slots: 4,
            prefill_tokens: 4096,
            has_vision_vit: false,
            is_bw_bound_prefill_moe: false,
            kernel_has_spinlock: false,
        }),
        MixedDispatchMode::GreenContextOverlap(SmPartitionProfile::LightMixed)
    );

    // Very long prefill or ViT while decoding -> HeavyMixed (72/98)
    assert_eq!(
        bank.decide_dispatch(OverlapDecisionInputs {
            active_decode_slots: 2,
            prefill_tokens: 16_384,
            has_vision_vit: true,
            is_bw_bound_prefill_moe: false,
            kernel_has_spinlock: false,
        }),
        MixedDispatchMode::GreenContextOverlap(SmPartitionProfile::HeavyMixed)
    );

    // BW+BW contention gate: NEVER overlap BW-bound prefill MoE with decode
    assert_eq!(
        bank.decide_dispatch(OverlapDecisionInputs {
            active_decode_slots: 4,
            prefill_tokens: 4096,
            has_vision_vit: false,
            is_bw_bound_prefill_moe: true,
            kernel_has_spinlock: false,
        }),
        MixedDispatchMode::SerializedChunked
    );

    // Spinlock safety gate: NEVER overlap kernels with spinlocks
    assert_eq!(
        bank.decide_dispatch(OverlapDecisionInputs {
            active_decode_slots: 4,
            prefill_tokens: 4096,
            has_vision_vit: false,
            is_bw_bound_prefill_moe: false,
            kernel_has_spinlock: true,
        }),
        MixedDispatchMode::SerializedChunked
    );
}

#[test]
fn l2_arena_respects_60mib_hw_cap_pins_ssm_and_prefix_kv_and_widens_tiles() {
    let cfg = L2ArenaConfig::default();
    assert_eq!(cfg.total_l2_bytes, RTX5090_L2_BYTES);
    assert_eq!(cfg.hw_max_persisting_l2_bytes, RTX5090_HW_MAX_PERSISTING_L2_BYTES);

    let ssm_per_slot = 30 * 1024 * 1024;
    // C=1 pins full 30 MiB SSM + evict_first on cold experts
    assert_eq!(
        plan_rtx5090_l2_residency(&cfg, 1, ssm_per_slot, 0),
        L2ResidencyDirective::PinSsm {
            bytes: 30 * 1024 * 1024,
            cold_experts: ColdWeightCachePolicy::EvictFirst,
        }
    );
    // C=2 pins full 60 MiB SSM capped cleanly at 60 MiB hardware ceiling
    assert_eq!(
        plan_rtx5090_l2_residency(&cfg, 2, ssm_per_slot, 0),
        L2ResidencyDirective::PinSsm {
            bytes: 60 * 1024 * 1024,
            cold_experts: ColdWeightCachePolicy::EvictFirst,
        }
    );
    // C>=3 with shared prefix KV pins all-10-layer contiguous arena up to 60 MiB cap
    match plan_rtx5090_l2_residency(&cfg, 8, ssm_per_slot, 80 * 1024 * 1024) {
        L2ResidencyDirective::PinSharedPrefixKv {
            bytes,
            num_layers_contiguous,
            cold_experts,
        } => {
            assert!(bytes <= RTX5090_HW_MAX_PERSISTING_L2_BYTES);
            assert!(bytes >= 48 * 1024 * 1024);
            assert_eq!(num_layers_contiguous, 10);
            assert_eq!(cold_experts, ColdWeightCachePolicy::EvictFirst);
        }
        other => panic!("expected PinSharedPrefixKv, got {other:?}"),
    }

    // Wider 96 MiB L2 kernel tiles vs 24 MiB GB10
    assert!(rtx5090_gdn_l2_subtile_max_b(RTX5090_L2_BYTES, true) >= 4096);
    assert_eq!(rtx5090_gdn_l2_subtile_max_b(24 * 1024 * 1024, true), 2048);
    assert_eq!(rtx5090_moe_down_reduce_strips(RTX5090_L2_BYTES, 2048), 1);
    assert_eq!(rtx5090_moe_down_reduce_strips(RTX5090_L2_BYTES, 8192), 2);
    assert_eq!(rtx5090_moe_down_reduce_strips(24 * 1024 * 1024, 2048), 8);
}

#[test]
fn kernel_tuning_calibrates_b_cliff_pdl_and_deep_speculation() {
    let tuning = Rtx5090KernelTuning::for_rtx5090();
    assert_eq!(tuning.sm_count, 170);
    assert!(tuning.enable_pdl_graph_chaining);
    assert!(tuning.max_spec_k_single_stream >= 12);
    assert!(tuning.dflash2_tree_width >= 16);

    assert_eq!(tuning.select_moe_path(1), MoeKernelPath::W4A16Direct);
    assert_eq!(tuning.select_moe_path(8), MoeKernelPath::W4A16Direct);
    assert_eq!(tuning.select_moe_path(32), MoeKernelPath::W4A16GroupedM16);
    assert_eq!(tuning.select_moe_path(256), MoeKernelPath::W4A4FusedM16);
    assert_eq!(tuning.select_moe_path(1024), MoeKernelPath::W4A4TmaM64WideL2);

    assert!(tuning.recommended_spec_k(1, 512) >= 12);
    assert!(tuning.recommended_spec_k(16, 512) >= 8);
    assert!(!tuning.pdl_chained_boundaries().is_empty());
}

#[test]
fn discrete_ecu_handles_575w_and_never_enables_uma_page_trim() {
    let ecu = Rtx5090TelemetryEcu::default();
    let cool = DiscreteGpuSample {
        die_temp_c: 64,
        mem_temp_c: 72,
        power_draw_w: 440.0,
        power_limit_w: 575.0,
        sm_clock_mhz: 2950,
        mem_clock_mhz: 14001,
        pcie_gen: 4,
        pcie_width: 16,
        thermal_throttle_active: false,
        power_cap_throttle_active: false,
    };
    let dec = ecu.evaluate(&cool, 16);
    assert_eq!(dec.regime, DiscreteEcuRegime::FullPerformance);
    assert_eq!(dec.max_spec_k, 16);
    assert!(!dec.trim_host_engram_page_cache);

    let hot = DiscreteGpuSample {
        die_temp_c: 86,
        thermal_throttle_active: true,
        ..cool
    };
    let dec_hot = ecu.evaluate(&hot, 16);
    assert_eq!(dec_hot.regime, DiscreteEcuRegime::ThermalProtect);
    assert!(dec_hot.max_spec_k < 16);
    assert!(!dec_hot.trim_host_engram_page_cache);
}

#[test]
fn engine_hooks_wide_l2_gdn_and_dynamic_l2_pin_and_kernel_overlay() {
    use qwen4_core::HardwareProfile;
    use qwen4_server::gpu_engine::{
        DynamicL2PinPlan, gdn_prefill_subtile_slices_with_cap, plan_dynamic_l2_pin,
        v27_gdn_workspace_chunks16_with_cap,
    };

    // Wide-L2 GDN sub-tiling runs 4096 tokens in a single pass on RTX 5090 96 MiB L2.
    assert_eq!(v27_gdn_workspace_chunks16_with_cap(4096, 4096), 256);
    assert_eq!(gdn_prefill_subtile_slices_with_cap(4096, 4096), vec![(0, 4096)]);
    // GB10 2048-token cap remains intact.
    assert_eq!(v27_gdn_workspace_chunks16_with_cap(4096, 2048), 128);
    assert_eq!(
        gdn_prefill_subtile_slices_with_cap(4096, 2048),
        vec![(0, 2048), (2048, 2048)]
    );

    // Dynamic L2 pin honours RTX 5090 60 MiB hardware cap for C=1..2 SSM and C>=4 shared prefix KV.
    let rtx = HardwareProfile::rtx_5090();
    assert_eq!(rtx.max_persisting_l2_bytes, RTX5090_HW_MAX_PERSISTING_L2_BYTES);
    assert_eq!(
        plan_dynamic_l2_pin(&rtx, 2, 60 * 1024 * 1024, false, 0),
        DynamicL2PinPlan::PinSsm {
            bytes: 60 * 1024 * 1024
        }
    );
    assert_eq!(
        plan_dynamic_l2_pin(&rtx, 8, 60 * 1024 * 1024, true, 80 * 1024 * 1024),
        DynamicL2PinPlan::PinSharedPrefixKv {
            bytes: 60 * 1024 * 1024
        }
    );
    // GB10 remains capped to 16 MiB shared prefix KV and Unpin at C<=2.
    let gb10 = HardwareProfile::gb10_spark();
    assert_eq!(
        plan_dynamic_l2_pin(&gb10, 4, 30 * 1024 * 1024, true, 80 * 1024 * 1024),
        DynamicL2PinPlan::PinSharedPrefixKv {
            bytes: 16 * 1024 * 1024
        }
    );

    // Kernel overlay layers cleanly on qwen4_sm120.cu and exports both wide-L2 down-reduce symbols.
    let manifest = include_str!("../kernels/qwen4_rtx5090_sm120a.cu");
    assert!(manifest.contains("#include \"../../qwen4-kernels/kernels/qwen4_sm120.cu\""));
    assert!(manifest.contains("#include \"wide_sm120a.cuh\""));
    let cu = include_str!("../kernels/wide_sm120a.cuh");
    assert!(cu.contains("void moe_w4a4_tma_down_reduce_rtx5090_sm120a("));
    assert!(cu.contains("void moe_w4a4_tma_down_reduce_2strip_rtx5090_sm120a("));
    assert!(cu.contains("ld_cs_u4_sm120"));
    assert!(cu.contains("pdl_wait_primary"));
}

#[test]
fn shm_telemetry_round_trips_all_5090_fields_via_perence_probe_writer() {
    use perence_5090::shm_telemetry::build_shm_metrics_from_profile;
    use perence_probe::shm::{ShmTelemetryWriter, read_shm_telemetry};

    let plan = plan_rtx5090_vram(Rtx5090VramRequest {
        enable_host_swap: true,
        ..Rtx5090VramRequest::default()
    })
    .unwrap();
    let l2_cfg = L2ArenaConfig::default();
    let bank = GreenCtxSchedulerBank::preallocate_for_sm_count(RTX5090_SM_COUNT);
    let sample_profile = serde_json::json!({
        "kv_pos": 1024,
        "concurrent_pool_kv_pages": 40000,
        "boot": { "pin_ssm_l2_mb": 60.0 },
        "concurrent_spec": { "device_mib": 790.5 },
        "last_request": {
            "ttft_ms": 42.5,
            "decode_tps": 500.0,
            "prompt_tokens": 1024,
            "cached_tokens": 768,
            "completion_tokens": 128,
            "dflash2_accept_hist": [12, 18, 25, 40, 32, 15, 8, 4]
        }
    });

    let metrics = build_shm_metrics_from_profile(
        Some(&sample_profile),
        &plan,
        &l2_cfg,
        &bank,
        SmPartitionProfile::LightMixed,
    );
    assert_eq!(metrics.engine, "perence-5090");
    assert_eq!(metrics.l2_pinned_bytes, 60 * 1024 * 1024);
    assert!(!metrics.l2_owner.is_empty());
    assert_eq!(metrics.kv_used_pages, 64);
    assert_eq!(metrics.kv_total_pages, 40_000);
    assert!(metrics.prefix_hit_pct > 70.0);
    assert!(metrics.gdn_slab_mib > 900.0);
    assert!((metrics.spec_slab_mib - 790.5).abs() < 0.1);
    assert_eq!(metrics.decode_sms, 130);
    assert_eq!(metrics.prefill_sms, 40);
    assert!(metrics.decode_step_ms > 0.0);
    assert!(metrics.prefill_step_ms > 0.0);
    assert_eq!(metrics.layer_timings_ms.len(), 40);
    assert_eq!(metrics.dflash_accept_hist.len(), 8);

    let tmp = std::env::temp_dir().join(format!("perence_5090_shm_tdd_{}.shm", std::process::id()));
    let writer = ShmTelemetryWriter::create(&tmp).expect("create SHM");
    writer.write(&metrics).expect("write SHM");
    let read_back = read_shm_telemetry(&tmp)
        .expect("read SHM")
        .expect("SHM must contain valid record");
    let _ = std::fs::remove_file(&tmp);

    assert_eq!(read_back.engine, "perence-5090");
    assert_eq!(read_back.l2_pinned_bytes, 60 * 1024 * 1024);
    assert_eq!(read_back.decode_sms, 130);
    assert_eq!(read_back.prefill_sms, 40);
    assert_eq!(read_back.kv_used_pages, 64);
    assert_eq!(read_back.kv_total_pages, 40_000);
    assert!(read_back.prefill_tok_per_s > 20_000.0);
    assert!((read_back.decode_tok_per_s - 500.0).abs() < 1.0);
    assert_eq!(read_back.prefill_tokens_in_flight, 1024);
    assert_eq!(read_back.active_kernel, "moe_w4a4_tma_down_reduce_rtx5090_sm120a");
}

#[test]
fn dual_stream_green_ctx_planner_enforces_3state_sm_split_compute_bw_chunks_and_live_shm() {
    use perence_5090::shm_telemetry::build_shm_metrics_from_live_state;
    use qwen4_server::gpu_engine::{
        DualStreamSmMode, dual_stream_decode_scratch_budget_bytes,
        plan_dual_stream_green_ctx_dispatch, publish_live_engine_shm_snapshot,
        read_live_engine_shm_snapshot, LiveEngineShmSnapshot,
    };

    // 1. GB10 Spark (unified memory, 48 SMs) keeps short prefills (< 1024) on FullGpu
    //    and uses its dedicated 32/16 LightMixed split for 4K+ concurrent prefills (exp-036).
    let gb10_short = plan_dual_stream_green_ctx_dispatch(48, true, 4, 512, 4096);
    assert_eq!(gb10_short.mode, DualStreamSmMode::FullGpu);
    assert_eq!((gb10_short.decode_sms, gb10_short.prefill_sms), (48, 0));
    assert!(!gb10_short.use_dual_stream);
    let gb10 = plan_dual_stream_green_ctx_dispatch(48, true, 4, 4096, 4096);
    assert_eq!(gb10.mode, DualStreamSmMode::LightMixed);
    assert_eq!((gb10.decode_sms, gb10.prefill_sms), (16, 32));
    assert!(gb10.use_dual_stream);

    // 2. RTX 5090 solo decode or solo prefill -> FullGpu (170/0).
    let solo_dec = plan_dual_stream_green_ctx_dispatch(170, false, 8, 0, 4096);
    assert_eq!(solo_dec.mode, DualStreamSmMode::FullGpu);
    assert_eq!((solo_dec.decode_sms, solo_dec.prefill_sms), (170, 0));
    assert!(!solo_dec.use_dual_stream);

    let solo_pf = plan_dual_stream_green_ctx_dispatch(170, false, 0, 8192, 4096);
    assert_eq!(solo_pf.mode, DualStreamSmMode::FullGpu);
    assert_eq!((solo_pf.decode_sms, solo_pf.prefill_sms), (170, 0));
    assert!(!solo_pf.use_dual_stream);

    // 3. BW+BW contention gate: short prefill (< 512 tokens) stays off dual-stream (uses V15 inline).
    let bw_gate = plan_dual_stream_green_ctx_dispatch(170, false, 4, 384, 4096);
    assert_eq!(bw_gate.mode, DualStreamSmMode::FullGpu);
    assert!(!bw_gate.use_dual_stream);

    // 4. Light mixed (1..=4 active decode + prefill >= 512) -> LightMixed (40 prefill / 130 decode)
    //    with Compute+BW chunk sizing and L2 cache isolation.
    let light = plan_dual_stream_green_ctx_dispatch(170, false, 4, 8192, 4096);
    assert_eq!(light.mode, DualStreamSmMode::LightMixed);
    assert!(light.use_dual_stream);
    assert_eq!((light.prefill_sms, light.decode_sms), (40, 130));
    assert!((512..=1024).contains(&light.prefill_chunk_tokens));
    assert!(light.prefill_l2_streaming);
    assert!(light.decode_l2_persist);

    // 5. Heavy mixed (>= 5 active decode + prefill >= 512) -> HeavyMixed (72 prefill / 98 decode).
    let heavy = plan_dual_stream_green_ctx_dispatch(170, false, 8, 8192, 4096);
    assert_eq!(heavy.mode, DualStreamSmMode::HeavyMixed);
    assert!(heavy.use_dual_stream);
    assert_eq!((heavy.prefill_sms, heavy.decode_sms), (72, 98));
    assert!((1024..=2048).contains(&heavy.prefill_chunk_tokens));
    assert!(heavy.prefill_l2_streaming);
    assert!(heavy.decode_l2_persist);

    // 6. Second decode activation scratch lane budget stays compact (< 400 MiB, inside 1.69 GiB ElasticVMM savings).
    let scratch_bytes = dual_stream_decode_scratch_budget_bytes(512);
    assert!((100 * 1024 * 1024..=400 * 1024 * 1024).contains(&scratch_bytes));

    // 7. Live lock-free atomic telemetry propagates exact ground-truth SM split & L2 pin to SHM.
    publish_live_engine_shm_snapshot(LiveEngineShmSnapshot {
        decode_sms: 98,
        prefill_sms: 72,
        l2_pinned_bytes: 60 * 1024 * 1024,
        l2_owner_code: 2,
        active_batch: 8,
        prefill_tokens_in_flight: 1024,
        kv_used_pages: 512,
        kv_total_pages: 11_455,
        decode_step_ms: 2.4,
        prefill_step_ms: 36.0,
        decode_tok_per_s: 1240.0,
        prefill_tok_per_s: 28_444.0,
        active_kernel_code: 3,
    });
    let snap = read_live_engine_shm_snapshot().expect("live SHM snapshot must be populated");
    assert_eq!((snap.decode_sms, snap.prefill_sms), (98, 72));
    assert_eq!(snap.prefill_tokens_in_flight, 1024);

    let plan = plan_rtx5090_vram(Rtx5090VramRequest::default()).unwrap();
    let shm = build_shm_metrics_from_live_state("perence-5090", &snap, &plan);
    assert_eq!((shm.decode_sms, shm.prefill_sms), (98, 72));
    assert_eq!(shm.l2_pinned_bytes, 60 * 1024 * 1024);
    assert_eq!(shm.prefill_tokens_in_flight, 1024);
    assert_eq!(shm.active_batch, 8);
    assert!((shm.decode_tok_per_s - 1240.0).abs() < 1.0);
    assert!((shm.prefill_tok_per_s - 28_444.0).abs() < 2.0);
}

#[test]
fn batch1_l2_residency_lmhead_grids_moe_reuse_and_gdn_tiles() {
    use qwen4_core::HardwareProfile;
    use qwen4_server::gpu_engine::{
        DynamicL2PinPlan, plan_concurrent_l2_pin_safe, plan_single_stream_l2_pin_for_batch,
        resolve_qsa_prefill_min_len, v27_gdn_recur_dv_tiles, v33_lmhead_v_blocks_for_sm,
        v33_shortlist_nvb_for_sm,
    };

    let rtx = HardwareProfile::rtx_5090();
    let gb10 = HardwareProfile::gb10_spark();

    // 1. Dynamic L2 pinning:
    //    - Prefill (b >= 64) unpins SSM so 40K prefill gets the full 96 MiB L2 (40.5 MiB GDN WS + 32 MiB MoE).
    //    - Single-stream decode (b <= 8) pins ONLY Bank 0 (30 MiB) so 66 MiB stays free for 36 MiB shortlist + ring KV.
    //    - Concurrent layer-0-only PinSharedPrefixKv is disabled on RTX 5090 until 10-layer contiguous KV arena exists.
    assert_eq!(
        plan_single_stream_l2_pin_for_batch(&rtx, 4096, 30 * 1024 * 1024),
        DynamicL2PinPlan::Unpin
    );
    assert_eq!(
        plan_single_stream_l2_pin_for_batch(&rtx, 1, 30 * 1024 * 1024),
        DynamicL2PinPlan::PinSsm {
            bytes: 30 * 1024 * 1024
        }
    );
    assert_eq!(
        plan_single_stream_l2_pin_for_batch(&gb10, 1, 30 * 1024 * 1024),
        DynamicL2PinPlan::Unpin
    );
    assert_eq!(
        plan_concurrent_l2_pin_safe(&rtx, 8, 60 * 1024 * 1024, true, 80 * 1024 * 1024),
        DynamicL2PinPlan::Unpin
    );

    // 2. LM Head & Shortlist SM-scaled grid unstarvation (170/340 CTAs on RTX 5090 vs 96/48 on GB10).
    assert_eq!(v33_lmhead_v_blocks_for_sm(8, 512, false, 170), 340);
    assert_eq!(v33_lmhead_v_blocks_for_sm(64, 512, false, 170), 256);
    assert_eq!(v33_lmhead_v_blocks_for_sm(64, 512, true, 48), 96);
    assert_eq!(v33_shortlist_nvb_for_sm(8, 512, false, 170), 170);
    assert_eq!(v33_shortlist_nvb_for_sm(64, 512, false, 170), 170);
    assert_eq!(v33_shortlist_nvb_for_sm(64, 512, true, 48), 48);

    // 3. GDN recurrence dv_tiles = 8 (256 CTAs) on RTX 5090 (>= 120 SMs), preserving GB10 = 2.
    assert_eq!(v27_gdn_recur_dv_tiles(170, 256), 8);
    assert_eq!(v27_gdn_recur_dv_tiles(48, 2048), 2);

    // 4. Discrete QSA prefill cutoff lowered to 4096 (matches GB10 4096 after pair2 FP8 QSA).
    assert_eq!(resolve_qsa_prefill_min_len(false, None), 4_096);
    assert_eq!(resolve_qsa_prefill_min_len(true, None), 4_096);

    // 5. Kernel source invariants for Batch 1 (V30_LM_MAX_SPLITS=340, v31 w_scales ld_cs,
    //    v33 s_mid[4][64] & multi-chunk L2 reuse, 5090 cubin cache_w = e_cnt > 64).
    let common = include_str!("../../qwen4-kernels/kernels/sm120/common.cuh");
    assert!(common.contains("#define V30_LM_MAX_SPLITS 340"));
    let lmhead = include_str!("../../qwen4-kernels/kernels/sm120/lmhead.cuh");
    assert!(lmhead.contains("ld_cs_u2_sm120"));
    let moe = include_str!("../../qwen4-kernels/kernels/sm120/moe.cuh");
    assert!(moe.contains("uint4 s_mid[4][64]"));
    assert!(moe.contains("more_chunks"));
    let rtx_cu = include_str!("../kernels/wide_sm120a.cuh");
    assert!(rtx_cu.contains("cache_w"));
}

#[test]
fn batch2_decode_fusions_hc128_gdn_cluster4_dflash2_conv_and_full_attn_32splits() {
    use qwen4_server::gpu_engine::decode_full_attn_tc_splits_for_hw;

    // 1. Adaptive Full-Attn splits: 32 splits on RTX 5090 (sm_count >= 120, batched4, b <= 4),
    //    preserving GB10 = 24 and non-batched / b > 4 = 16.
    assert_eq!(decode_full_attn_tc_splits_for_hw(1, 170, false, true), 32);
    assert_eq!(decode_full_attn_tc_splits_for_hw(4, 170, false, true), 32);
    assert_eq!(decode_full_attn_tc_splits_for_hw(8, 170, false, true), 16);
    assert_eq!(decode_full_attn_tc_splits_for_hw(4, 48, true, true), 24);

    // 2. Kernel source invariants for Batch 2:
    //    - Full-attn splitkv_reduce guards nullable FP32 `out` write
    //    - DFlash2 fused conv_proj+grouped_conv is group-local parallel (no single-CTA conv_done spin)
    //    - RTX 5090 overlay exports 4-CTA cluster GDN verify (DSMEM, 64B full-sector, zero threadfence)
    //      and 128-CTA single-launch fused HC down+up_mix (B=1..=8, zero dead x_low_fp16 write).
    let attn = include_str!("../../qwen4-kernels/kernels/sm120/attention.cuh");
    let dflash2 = include_str!("../../qwen4-kernels/kernels/sm120/dflash2.cuh");
    assert!(attn.contains("if (out != nullptr) {\n        out[out_idx] = val;\n    }"));
    assert!(dflash2.contains("s_coeff[8][2][8]"), "DFlash2 fused conv must use group-local SMEM");
    let rtx_cu = include_str!("../kernels/wide_sm120a.cuh");
    assert!(rtx_cu.contains("void fused_gdn_verify_pingpong_cluster4_rtx5090_sm120a("));
    assert!(rtx_cu.contains("__cluster_dims__(1, 4, 1)"));
    assert!(rtx_cu.contains("void fused_hc_down_up_mix_128_rtx5090_sm120a("));
}

#[test]
fn batch3_v17_u4_load_router_cluster4_coalesced_conv_and_profile_moe_parity() {
    // 1. V17 NVFP4 Tensor Core loader uses 128-bit uint4 streaming/evict-last loads + warp-broadcast
    //    scales (4x fewer weight & scale LDGs) + shared 4-shuffle unpack helper across v17/v19/v30.
    let common = include_str!("../../qwen4-kernels/kernels/sm120/common.cuh");
    assert!(
        common.contains("nvfp4_tc_unpack_chunk_v17_sm120"),
        "V17 NVFP4 loader must use 128-bit uint4 + 4-shuffle unpack helper"
    );
    assert!(
        common.contains("ld_evict_last_u4_v18_sm120"),
        "V17 NVFP4 evict-last path must use 128-bit uint4 loads"
    );
    assert!(
        common.contains("nvfp4_tc_accum_b16_v30_sm120"),
        "V30 b16 accumulator must live in sm120/common.cuh and reuse nvfp4_tc_unpack_chunk_v17_sm120"
    );

    // 2. Coalesced SMEM-staged conv_state & conv_ckpt stores in GDN 4-way conv.
    let gdn = include_str!("../../qwen4-kernels/kernels/sm120/gdn.cuh");
    assert!(
        gdn.contains("float s_conv[48]"),
        "GDN 4-way conv must stage 48-float conv_state/ckpt through coalesced SMEM"
    );

    // 3. RTX 5090 4-CTA cluster router + shared gate/up kernel (196 CTAs = 49 x 4-CTA clusters,
    //    4x parallelism on router and parallel gate+up via Blackwell DSMEM).
    let rtx_cu = include_str!("../kernels/wide_sm120a.cuh");
    assert!(
        rtx_cu.contains("void fused_router_and_shared_gate_up_cluster4_rtx5090_sm120a("),
        "RTX 5090 overlay must export 4-CTA cluster router+shared_gu kernel"
    );

    // 4. `/debug/profile` MoE parity: times live expert-major v33/v15 gate_up when v19_moe is active.
    let gpu_engine = read_gpu_engine_sources();
    assert!(
        gpu_engine.contains("fused_router_and_shared_gate_up_cluster4_rtx5090_sm120a"),
        "gpu_engine must load and dispatch 4-CTA cluster router+shared_gu on RTX 5090"
    );
    assert!(
        gpu_engine.contains("launch_v19_moe_gate_up_profile_parity"),
        "/debug/profile must time live v33/v15 expert-major gate_up when v19_moe is active"
    );
}

fn read_gpu_engine_sources() -> String {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../qwen4-server/src/gpu_engine");
    let mut files: Vec<_> = std::fs::read_dir(&dir)
        .expect("read gpu_engine dir")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("rs"))
        .collect();
    files.sort();
    files
        .iter()
        .map(|p| std::fs::read_to_string(p).expect("read gpu_engine submodule"))
        .collect::<Vec<_>>()
        .join("\n")
}

#[test]
fn batch4_c16_lmhead_unstarve_discrete_ecu_single_probe_plain_ingest_skip_and_compact_k4() {
    use qwen4_server::gpu_engine::{
        CONCURRENT_BATCHED_LMHEAD_MIN_C, SLOT_SPEC_COOLDOWN_TICKS, SlotSpecTracker,
        select_adaptive_spec_k_v10, should_skip_plain_ring_ingest, should_use_v34_bf16_hc_prefill,
        v33_lmhead_v_blocks_for_sm, v33_shortlist_nvb_for_sm,
    };

    // 1. Plain C=1..=16 stays on the 510-CTA V30_LMHEAD_TOPK_B16 kernel (only C>=17 uses batched).
    assert_eq!(CONCURRENT_BATCHED_LMHEAD_MIN_C, 17);
    assert!(v33_lmhead_v_blocks_for_sm(64, 512, false, 170) >= 170);
    assert!(v33_lmhead_v_blocks_for_sm(128, 512, false, 170) >= 128);
    assert!(v33_lmhead_v_blocks_for_sm(256, 512, false, 170) >= 64);
    assert_eq!(v33_shortlist_nvb_for_sm(64, 512, false, 170), 170);
    assert!(v33_shortlist_nvb_for_sm(128, 512, false, 170) >= 85);

    // 2. Discrete RTX 5090 skips wasted 5-layer DFlash2 ring ingest during plain cooldown ticks.
    assert!(should_skip_plain_ring_ingest(false, true));
    assert!(!should_skip_plain_ring_ingest(false, false));

    // 3. Discrete GPU re-probe storm fixed: single-shot probe without resetting EMA to 4.0,
    //    longer cooldown (>= 32 ticks), and immediate re-cooldown on a single failed probe.
    const { assert!(SLOT_SPEC_COOLDOWN_TICKS >= 32) };
    let mut tr = SlotSpecTracker::default();
    for _ in 0..3 {
        tr.record_spec_round_with_breakeven(1, 8, 2.5, false);
    }
    assert_eq!(tr.cooldown, SLOT_SPEC_COOLDOWN_TICKS);
    for _ in 0..SLOT_SPEC_COOLDOWN_TICKS {
        tr.record_plain_tick_for_hw(false);
    }
    assert_eq!(tr.cooldown, 0);
    assert!(tr.probe_pending, "discrete GPU must arm a single-shot probe");
    assert!(tr.ema_emit < 3.0, "discrete GPU must NOT reset EMA back to 4.0");
    // Single failed probe re-enters cooldown immediately (no 3-round spike storm!).
    tr.record_spec_round_with_breakeven(1, 8, 2.5, false);
    assert_eq!(tr.cooldown, SLOT_SPEC_COOLDOWN_TICKS);

    // 4. Compact K=4 on RTX 5090 for prose at C=4, 8, 16; expands on deterministic JSON bursts.
    let prose_bursts = [0usize; 16];
    let prose_lens = [7usize; 16];
    let prose_emas = [2.4f32; 16];
    for c in [4usize, 8, 16] {
        assert_eq!(
            select_adaptive_spec_k_v10(&prose_bursts[..c], &prose_lens[..c], &prose_emas[..c], (512, c, 8), None, false),
            4,
            "RTX 5090 prose at C={c} must select compact K=4"
        );
    }
    let json_bursts = [6usize; 8];
    assert!(
        select_adaptive_spec_k_v10(&json_bursts, &prose_lens[..8], &prose_emas[..8], (512, 8, 8), None, false) >= 8,
        "RTX 5090 deterministic JSON bursts must expand K >= 8"
    );

    // 5. V34 BF16 HC prefill unlocked down to B=32 (after Batch 6 silu_f(x * 0.25f) parity fix).
    assert!(!should_use_v34_bf16_hc_prefill(true, 31, true));
    assert!(should_use_v34_bf16_hc_prefill(true, 32, true));
    assert!(should_use_v34_bf16_hc_prefill(true, 64, true));
    assert!(should_use_v34_bf16_hc_prefill(true, 128, true));

    // 6. perence-5090 default env must NOT pin QWEN4_CONCURRENT_SPEC_MAX_K (lets adaptive K=4 run).
    let main_rs = include_str!("../src/main.rs");
    assert!(
        !main_rs.contains("(\"QWEN4_CONCURRENT_SPEC_MAX_K\","),
        "perence-5090 must not hard-pin QWEN4_CONCURRENT_SPEC_MAX_K so adaptive K=4 prose works"
    );
}

#[test]
fn batch5_c16_gdn_cluster4_compact_draft_b64_hc_and_soak_ecu_dual_stream_fixes() {
    use qwen4_server::adaptive_ecu::{BlackwellCostModel, OnlineStepTimers};
    use qwen4_server::gpu_engine::{
        DualStreamSmMode, SlotSpecTracker, ecu_slot_allow_spec, mixed_prefill_t_max_for_hw,
        plan_dual_stream_green_ctx_dispatch, plan_mixed_prefill_tokens_for_hw,
        select_dflash2_draft_block_size, should_record_ecu_verify_round,
        should_skip_plain_ring_ingest_for_ecu, should_use_v34_bf16_hc_prefill,
        should_use_v34_fused_hc_up_mix, spec_graph_min_warm_rounds,
    };
    use qwen4_core::HardwareProfile;

    // 1. Discrete GPU moe_weight_bytes uses exact distinct-experts law U(B)/256 instead of 100%
    //    cliff at B > 8, while GB10 UMA keeps its full-sweep UMA law untouched.
    let rtx5090 = BlackwellCostModel::from_profile(&HardwareProfile::rtx_5090(), 8);
    let gb10 = BlackwellCostModel::from_profile(&HardwareProfile::gb10_spark(), 8);
    let bytes_16_5090 = rtx5090.moe_weight_bytes(16);
    assert!(
        bytes_16_5090 > 6.5e9 && bytes_16_5090 < 7.8e9,
        "RTX 5090 B=16 MoE bytes must follow U(16)/256 (~7.14 GB), got {bytes_16_5090}"
    );
    assert!(
        gb10.moe_weight_bytes(16) > 17.5e9,
        "GB10 UMA B=16 MoE bytes must stay on full-sweep UMA law"
    );

    // 2. Discrete GPU ECU:
    //    - Uncalibrated plain_ms[c] == 0 at c >= 4 runs 1 plain calibration step first.
    //    - Once calibrated, high breakeven (> 2.15 at C=4..8) blocks doomed rounds==0 warmup
    //      spec probes (killing 3,813 wasted soak verify rounds), while grammar and probe_pending
    //      still admit spec.
    //    - Once calibrated at C=16 with favorable breakeven (<= 2.6), fresh slots immediately spec.
    let fresh = SlotSpecTracker::default();
    let cold_timers = OnlineStepTimers::default();
    assert!(
        !ecu_slot_allow_spec(&fresh, 4, 4, false, false, &cold_timers, &rtx5090),
        "uncalibrated discrete C=4 must measure 1 plain step before speculating"
    );
    assert!(
        ecu_slot_allow_spec(&fresh, 16, 4, false, false, &cold_timers, &rtx5090),
        "discrete C=16 (past B=8 fused cliff, favorable breakeven <= 2.15) must immediately spec without plain lockout"
    );
    let noisy_cooldown = SlotSpecTracker {
        rounds: 6,
        ema_emit: 1.55,
        cooldown: 12,
        last_was_spec: false,
        ..Default::default()
    };
    assert!(
        ecu_slot_allow_spec(&noisy_cooldown, 16, 4, false, false, &cold_timers, &rtx5090),
        "discrete C=16 must not let noisy t=0.2 per-slot dips trigger 128-tick plain lockout"
    );
    assert_eq!(spec_graph_min_warm_rounds(16), 1);
    assert_eq!(spec_graph_min_warm_rounds(32), 1);
    assert_eq!(spec_graph_min_warm_rounds(8), 1);
    assert_eq!(spec_graph_min_warm_rounds(15), 4);
    assert_eq!(spec_graph_min_warm_rounds(13), 4);
    assert_eq!(spec_graph_min_warm_rounds(9), 4);

    let mut soak_timers = OnlineStepTimers::default();
    soak_timers.record_plain_step(4, 4.4);
    soak_timers.record_verify_round_k(4, 4, 12.8); // breakeven = 2.91 > 2.15
    assert!(
        !ecu_slot_allow_spec(&fresh, 4, 4, false, false, &soak_timers, &rtx5090),
        "calibrated discrete C=4 with breakeven > 2.15 must block doomed warmup spec rounds"
    );
    assert!(
        !ecu_slot_allow_spec(&fresh, 4, 4, true, false, &soak_timers, &rtx5090),
        "discrete RTX 5090 grammar slots with breakeven > 2.15 stay plain instead of forcing slow spec"
    );
    soak_timers.record_plain_step(8, 5.65);
    soak_timers.record_verify_round_k(8, 4, 17.6); // breakeven = 3.12 > 2.15
    assert!(
        !ecu_slot_allow_spec(&fresh, 8, 4, true, false, &soak_timers, &rtx5090),
        "discrete RTX 5090 C=8 grammar slots with breakeven > 2.15 stay plain instead of forcing slow spec"
    );
    assert!(
        ecu_slot_allow_spec(&fresh, 4, 4, true, true, &soak_timers, &gb10),
        "UMA GB10 grammar-constrained slots still enter spec (2.2 cap)"
    );
    let probe_slot = SlotSpecTracker {
        probe_pending: true,
        ..Default::default()
    };
    assert!(
        ecu_slot_allow_spec(&probe_slot, 4, 4, false, false, &soak_timers, &rtx5090),
        "probe_pending slots must still get their single-shot probe"
    );
    assert!(
        should_skip_plain_ring_ingest_for_ecu(false, 4, 4, false, false, &soak_timers, &rtx5090),
        "high-breakeven discrete C=4 plain soak ticks must skip wasted DFlash2 ring ingest"
    );
    assert!(
        should_skip_plain_ring_ingest_for_ecu(false, 3, 4, false, false, &soak_timers, &rtx5090),
        "high-breakeven discrete C=3 plain soak ticks (while 1 worker prefills) must skip ring ingest"
    );
    assert!(
        !should_skip_plain_ring_ingest_for_ecu(false, 16, 4, true, false, &soak_timers, &rtx5090),
        "C=16 must NEVER skip plain ring ingest (prevents MissingRingAnchor ring_coverage poison)"
    );
    assert!(
        !should_skip_plain_ring_ingest_for_ecu(false, 4, 4, false, true, &soak_timers, &rtx5090),
        "grammar-active batch must keep DFlash2 ring ingest"
    );
    assert!(
        !ecu_slot_allow_spec(&fresh, 3, 4, false, false, &cold_timers, &rtx5090),
        "uncalibrated discrete C=3 must measure 1 plain step before speculating"
    );

    let mut c16_timers = OnlineStepTimers::default();
    c16_timers.record_plain_step(16, 13.9);
    c16_timers.record_verify_round_k(16, 4, 16.5); // breakeven = 1.19 <= 2.6
    assert!(
        ecu_slot_allow_spec(&fresh, 16, 4, false, false, &c16_timers, &rtx5090),
        "calibrated discrete C=16 with breakeven 1.19 must immediately allow spec"
    );

    // 2b. ECU verify timer recording must IGNORE Eager warmup and Capture graph-instantiation
    //     rounds (which cost 35-65 ms and poison verify_ms[16][4]), recording only steady-state
    //     replayed rounds (or all rounds when CUDA graphs are disabled).
    assert!(!should_record_ecu_verify_round(true, true, false, false));
    assert!(should_record_ecu_verify_round(true, true, true, false));
    assert!(!should_record_ecu_verify_round(true, true, true, true));
    assert!(should_record_ecu_verify_round(false, true, false, false));
    assert!(should_record_ecu_verify_round(true, false, false, false));

    let c16_prior = cold_timers.online_breakeven_emit(16, 4, &rtx5090);
    let c4_prior = cold_timers.online_breakeven_emit(4, 4, &rtx5090);
    assert!(c4_prior > 2.15, "RTX 5090 C=4 cold prior must protect plain decode (>2.15), got {c4_prior}");
    assert!(c16_prior <= 2.6, "RTX 5090 C=16 cold prior must allow spec (<=2.6), got {c16_prior}");
    assert_eq!(mixed_prefill_t_max_for_hw(4096, false, false), 2048);
    assert_eq!(mixed_prefill_t_max_for_hw(4096, true, false), 1024);
    assert_eq!(mixed_prefill_t_max_for_hw(4096, false, true), 2048);
    assert_eq!(plan_mixed_prefill_tokens_for_hw(3, 1887, 4096, 2048, false, false), 1887);
    assert_eq!(plan_mixed_prefill_tokens_for_hw(3, 1887, 4096, 512, false, true), 509);

    // 3. Dual-stream Green Context: keep 1K-2.4K soak prompts on fast 170-SM full-GPU chunked
    //    prefill (no eager ungraphed decode slowdown / 89ms preemption freeze), while 4K-8K+
    //    prompts (Mixed 4-dec + 4x 8K) still run simultaneous 40/130 and 72/98 SM splitting!
    let soak_2k = plan_dual_stream_green_ctx_dispatch(170, false, 4, 2400, 4096);
    assert_eq!(soak_2k.mode, DualStreamSmMode::FullGpu);
    assert!(!soak_2k.use_dual_stream);
    let mixed_8k = plan_dual_stream_green_ctx_dispatch(170, false, 4, 8192, 4096);
    assert_eq!(mixed_8k.mode, DualStreamSmMode::LightMixed);
    assert!(mixed_8k.use_dual_stream);

    // 4. Compact BLK=4 DFlash2 draft when initial_target_k <= 4 (cuts C=16 shortlist from 112 -> 48
    //    rows = 1 single 64-row slab!) + V34 BF16 HC unlocked at B >= 64 (C=16 K=4).
    assert_eq!(select_dflash2_draft_block_size(4, false), 4);
    assert_eq!(select_dflash2_draft_block_size(8, false), 8);
    assert_eq!(select_dflash2_draft_block_size(4, true), 8);
    assert!(should_use_v34_bf16_hc_prefill(true, 64, true));
    assert!(should_use_v34_bf16_hc_prefill(true, 32, true));
    assert!(!should_use_v34_bf16_hc_prefill(true, 31, true));
    assert!(should_use_v34_fused_hc_up_mix(true, 64, true));
    assert!(!should_use_v34_fused_hc_up_mix(true, 32, true));

    // 5. RTX 5090 overlay exports 4-CTA Blackwell cluster deferred-replay GDN verify kernel
    //    (64B full-sector coalesced loads/stores, DSMEM RMSNorm, zero threadfence/atomicAdd).
    let rtx_cu = include_str!("../kernels/wide_sm120a.cuh");
    assert!(
        rtx_cu.contains("void gdn_verify_deferred_replay_cluster4_rtx5090_sm120a("),
        "RTX 5090 overlay must export 4-CTA cluster deferred-replay GDN verify kernel"
    );
    let gpu_engine = read_gpu_engine_sources();
    assert!(
        gpu_engine.contains("gdn_verify_deferred_replay_cluster4_rtx5090_sm120a"),
        "gpu_engine must load and dispatch 4-CTA cluster deferred-replay GDN verify on RTX 5090"
    );
    let main_rs = include_str!("../src/main.rs");
    assert!(
        main_rs.contains("(\"QWEN4_SCHED_MODE\", \"ecu-adaptive\""),
        "perence-5090 must enable SchedMode::EcuAdaptive by default so live ECU timers & gating execute"
    );
}

#[test]
fn watchdog_layer1_static_and_layer2_kernel_coverage_tdd() {
    use qwen4_kernels::{KernelCoverageTable, global_kernel_coverage};

    // 1. Layer 1 static watchdog passes cleanly on the workspace.
    let repo_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap();
    let out = std::process::Command::new("python3")
        .arg(repo_root.join("scripts/watchdog_static.py"))
        .arg("--root")
        .arg(repo_root)
        .output()
        .expect("run scripts/watchdog_static.py");
    assert!(
        out.status.success(),
        "watchdog_static.py failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );

    // 2. Layer 2 lock-free KernelCoverageTable tracks registered 0-hit kernels, launch counts,
    //    min/max grid CTAs, batch graph replays, health counters, and clean reset.
    let tbl = KernelCoverageTable::new();
    let s0 = tbl.register("moe_w4a4_tma_down_reduce_rtx5090_sm120a");
    let s1 = tbl.register("unused_fallback_kernel_sm120");
    assert_eq!(tbl.register("moe_w4a4_tma_down_reduce_rtx5090_sm120a"), s0);
    tbl.record_launch(s0, 510);
    tbl.record_launch_n(s0, 340, 39);
    tbl.record_decode_step(true);
    tbl.record_decode_step(true);
    tbl.record_decode_step(false);
    tbl.record_cu_ctx_set_limit();
    tbl.record_l2_persist_prefill_b64(0);
    tbl.record_l2_persist_c1_decode(60 * 1024 * 1024);
    tbl.record_l2_persist_release();
    tbl.record_l2_persist_restore();
    tbl.set_idle_hygiene(0, 0, 0);

    let snap = tbl.snapshot();
    assert_eq!(snap.len(), 2);
    let e0 = snap.iter().find(|e| e.name == "moe_w4a4_tma_down_reduce_rtx5090_sm120a").unwrap();
    let e1 = snap.iter().find(|e| e.name == "unused_fallback_kernel_sm120").unwrap();
    assert_eq!(e0.launches, 40);
    assert_eq!(e0.min_grid_ctas, 340);
    assert_eq!(e0.max_grid_ctas, 510);
    assert_eq!(e1.launches, 0);
    assert_eq!(e1.min_grid_ctas, 0);
    assert_eq!(e1.max_grid_ctas, 0);

    let h = tbl.health_snapshot();
    assert_eq!(h.graphed_decode_steps, 2);
    assert_eq!(h.eager_decode_steps, 1);
    assert_eq!(h.cu_ctx_set_limit_calls, 1);
    assert_eq!(h.l2_persist_bytes_during_prefill_b64, 0);
    assert_eq!(h.l2_persist_bytes_during_c1_decode, 60 * 1024 * 1024);
    assert_eq!(h.l2_persist_releases, 1);
    assert_eq!(h.l2_persist_restores, 1);
    assert_eq!(h.active_kv_pages, 0);
    assert_eq!(h.zdr_unscrubbed_exits, 0);

    tbl.reset_counts();
    let after_reset = tbl.snapshot();
    assert_eq!(after_reset.len(), 2, "reset keeps registered symbols so 0-hit kernels stay visible");
    assert!(after_reset.iter().all(|e| e.launches == 0));
    assert_eq!(tbl.health_snapshot().graphed_decode_steps, 0);
    assert_eq!(s1, 1);
    let g = global_kernel_coverage();
    let gs = g.register("moe_w4a4_tma_down_reduce_rtx5090_sm120a");
    g.record_launch(gs, 510);
    let js = qwen4_server::gpu_engine::kernel_coverage_snapshot_json();
    assert!(js["summary"]["loaded"].as_u64().unwrap_or(0) >= 1);
    assert_eq!(js["profiler_parity"]["moe_parity_ok"], true);
    assert!(js["health"]["eager_decode_ratio"].is_f64());
    let live_rs = include_str!("../../qwen4-server/src/live_server.rs");
    assert!(live_rs.contains("(\"GET\", \"/debug/kernel-coverage\")"));
    assert!(live_rs.contains("(\"POST\", \"/debug/kernel-coverage/reset\")"));
}

#[test]
fn watchdog_live_bugfixes_pdl_l2_idle_hygiene_and_moe_parity_tdd() {
    // 1. Live B=2..8 BF16-slot MoE down-reduce kernel must pass profiler parity self-check.
    let g = qwen4_kernels::global_kernel_coverage();
    g.reset_counts();
    let s_bf16 = g.register("moe_nvfp4_down_reduce_bf16slot_v32_sm120");
    for _ in 0..10 {
        g.record_launch(s_bf16, 1024);
    }
    let js = qwen4_server::gpu_engine::kernel_coverage_snapshot_json();
    assert_eq!(
        js["profiler_parity"]["top_moe_launched"],
        "moe_nvfp4_down_reduce_bf16slot_v32_sm120"
    );
    assert_eq!(
        js["profiler_parity"]["moe_parity_ok"], true,
        "live B=2..8 BF16-slot MoE down-reduce kernel must be recognized by profiler_parity"
    );
    g.reset_counts();

    // 2. All 4 custom RTX 5090 kernels must invoke `pdl_launch_dependents()` AFTER global output
    //    stores (and after `done_u32` self-reset in `fused_hc_down_up_mix_128_rtx5090_sm120a`).
    let cu = include_str!("../kernels/wide_sm120a.cuh");
    for (fn_name, must_precede) in [
        (
            "void fused_gdn_verify_pingpong_cluster4_rtx5090_sm120a(",
            "out_fp16[idx] = __float2half_rn(res);",
        ),
        (
            "void fused_hc_down_up_mix_128_rtx5090_sm120a(",
            "rtx5090::st_release_u32_sm120a(&done_u32[17], 0u);",
        ),
        (
            "void fused_hc_down_up_mix_128_rtx5090_sm120a(",
            "out_fp16[idx] = __float2half_rn(val);",
        ),
        (
            "void fused_router_and_shared_gate_up_cluster4_rtx5090_sm120a(",
            "router_logits[(size_t)col * 256 + row_base + local_row] = sum;",
        ),
        (
            "void gdn_verify_deferred_replay_cluster4_rtx5090_sm120a(",
            "out_fp16[idx] = __float2half_rn(gated);",
        ),
    ] {
        let start = cu.find(fn_name).expect(fn_name);
        let next_fn = cu[start + fn_name.len()..]
            .find("extern \"C\" __global__")
            .map(|o| start + fn_name.len() + o)
            .unwrap_or(cu.len());
        let body = &cu[start..next_fn];
        let store_pos = body.find(must_precede).expect(must_precede);
        let pdl_pos = body
            .rfind("pdl_launch_dependents();")
            .expect("pdl_launch_dependents");
        assert!(
            pdl_pos > store_pos,
            "{fn_name} must call pdl_launch_dependents() AFTER `{must_precede}`"
        );
    }

    // 3. Single-stream graphed decode must restore L2 persistence (after b>=64 prefill unpin)
    //    and record `record_l2_persist_c1_decode`, and concurrent loop exit must publish idle `0`.
    let engine_rs = read_gpu_engine_sources();
    let graph_launch_site = engine_rs
        .find(".expect(\"single graph captured above\")")
        .expect("single_decode_graphs launch");
    let before_graph = &engine_rs[graph_launch_site.saturating_sub(900)..graph_launch_site];
    assert!(
        before_graph.contains("restore_single_stream_l2_persist")
            && before_graph.contains("record_l2_persist_c1_decode"),
        "single_decode_graphs must restore L2 persist and record C=1 L2 bytes before replay"
    );
    let idle_exit = engine_rs
        .find("if live.is_empty() {")
        .expect("run_concurrent_batch_with idle exit");
    let after_idle = &engine_rs[idle_exit..(idle_exit + 400).min(engine_rs.len())];
    assert!(
        after_idle.contains("publish_loop_shm_state(0,"),
        "concurrent batch loop must publish active_decode=0 on idle exit"
    );
}

#[test]
fn batch6_wide_hc_inject_f32_to_fp16_green_ctx_graphs_and_l2_balance_tdd() {
    // 1. Wide-SM 4-CTA cluster `fused_hc_inject_rmsnorm_cluster4_rtx5090_sm120a` scales from
    //    (4, B) to (16, B) CTAs (64 CTAs at B=4, 128 CTAs at B=8) with DSMEM reductions and
    //    `pdl_launch_dependents()` strictly AFTER all global output stores.
    let cu = include_str!("../kernels/wide_sm120a.cuh");
    let fn_sig = "void fused_hc_inject_rmsnorm_cluster4_rtx5090_sm120a(";
    let start = cu.find(fn_sig).expect("fused_hc_inject_rmsnorm_cluster4_rtx5090_sm120a present");
    let header = &cu[start.saturating_sub(100)..start + fn_sig.len()];
    assert!(header.contains("__cluster_dims__(4, 1, 1)"));
    let body = &cu[start..];
    assert!(body.contains("ld_dsmem_f32_sm120"));
    let store_pos = body
        .find("next_hc_normed_fp16 + stream_off")
        .expect("fp16 store present");
    let pdl_pos = body
        .rfind("pdl_launch_dependents();")
        .expect("pdl_launch_dependents present");
    assert!(
        pdl_pos > store_pos,
        "fused_hc_inject_rmsnorm_cluster4_rtx5090_sm120a must call pdl_launch_dependents() AFTER global stores"
    );

    // 2. Numerical parity of 4-way cluster split dot + 4-way split RMSNorm vs monolithic formula.
    let n_dot = 8192usize;
    let n_stream = 2048usize;
    let eps = 1e-6_f32;
    let w_inj: Vec<f32> = (0..n_dot).map(|i| ((i % 19) as f32 - 9.0) * 0.015).collect();
    let prev: Vec<f32> = (0..n_dot).map(|i| ((i % 23) as f32 - 11.0) * 0.03).collect();
    let bo: Vec<f32> = (0..n_stream).map(|i| ((i % 17) as f32 - 8.0) * 0.05).collect();
    let hc_init: Vec<f32> = (0..n_stream).map(|i| ((i % 13) as f32 - 6.0) * 0.04).collect();
    let norm_w: Vec<f32> = (0..n_stream).map(|i| ((i % 11) as f32 - 5.0) * 0.02).collect();

    let mono_dot: f32 = w_inj.iter().zip(&prev).map(|(w, x)| w * x).sum();
    let split_dot: f32 = (0..4)
        .map(|r| {
            w_inj[r * 2048..(r + 1) * 2048]
                .iter()
                .zip(&prev[r * 2048..(r + 1) * 2048])
                .map(|(w, x)| w * x)
                .sum::<f32>()
        })
        .sum();
    let alpha_mono = 2.0 / (1.0 + (-(mono_dot * 0.25)).exp());
    let alpha_split = 2.0 / (1.0 + (-(split_dot * 0.25)).exp());
    assert!((alpha_mono - alpha_split).abs() < 1e-6);

    let hc_mono: Vec<f32> = hc_init.iter().zip(&bo).map(|(h, b)| h + alpha_mono * b).collect();
    let hc_split: Vec<f32> = hc_init.iter().zip(&bo).map(|(h, b)| h + alpha_split * b).collect();
    let mono_sq: f32 = hc_mono.iter().map(|v| v * v).sum();
    let split_sq: f32 = (0..4)
        .map(|r| hc_split[r * 512..(r + 1) * 512].iter().map(|v| v * v).sum::<f32>())
        .sum();
    let inv_mono = 1.0 / (mono_sq / 2048.0 + eps).sqrt();
    let inv_split = 1.0 / (split_sq / 2048.0 + eps).sqrt();
    for i in 0..n_stream {
        let y_mono = hc_mono[i] * inv_mono * (norm_w[i] + 1.0);
        let y_split = hc_split[i] * inv_split * (norm_w[i] + 1.0);
        assert!((y_mono - y_split).abs() < 1e-5);
    }

    // 3. Widened `f32_to_fp16_vec` grid on discrete 170-SM RTX 5090 (64 threads/CTA for small
    //    vectors so B=8 hits 64 CTAs and B=16 hits 128 CTAs; GB10 UMA unchanged at 256 threads).
    assert_eq!(
        qwen4_server::gpu_engine::f32_to_fp16_launch_dims(16_384, 170, false),
        ((64, 1, 1), (64, 1, 1))
    );
    assert_eq!(
        qwen4_server::gpu_engine::f32_to_fp16_launch_dims(32_768, 170, false),
        ((128, 1, 1), (64, 1, 1))
    );
    assert_eq!(
        qwen4_server::gpu_engine::f32_to_fp16_launch_dims(16_384, 48, true),
        ((16, 1, 1), (256, 1, 1))
    );

    // 4. `CudaBackend` graph capture/replay honors `raw_stream()` (Green Context decode stream)
    //    and `decode_concurrent_step_on_green_ctx` uses per-tier graph caches + preserves primary
    //    stream L2 tracking state without setting `self.use_cuda_graphs = false`.
    let backend_rs = include_str!("../../qwen4-kernels/src/backend.rs");
    let bgc = backend_rs
        .find("pub fn begin_graph_capture(&self)")
        .expect("begin_graph_capture");
    let bgc_body = &backend_rs[bgc..(bgc + 1200).min(backend_rs.len())];
    assert!(
        bgc_body.contains("self.raw_stream()"),
        "begin_graph_capture/end_graph_capture must use self.raw_stream() for Green Context graphs"
    );
    let lon = backend_rs
        .find("pub fn launch_on(&self, backend: &CudaBackend)")
        .expect("CapturedGraph::launch_on");
    let lon_body = &backend_rs[lon..(lon + 500).min(backend_rs.len())];
    assert!(
        lon_body.contains("backend.raw_stream()"),
        "CapturedGraph::launch_on must replay on backend.raw_stream()"
    );

    let engine_rs = read_gpu_engine_sources();
    let gc_fn = engine_rs
        .find("fn decode_concurrent_step_on_green_ctx(")
        .expect("decode_concurrent_step_on_green_ctx");
    let gc_body = &engine_rs[gc_fn..(gc_fn + 4200).min(engine_rs.len())];
    assert!(
        !gc_body.contains("self.use_cuda_graphs = false;"),
        "Green Context decode must capture/replay per-tier CUDA Graphs instead of disabling graphs"
    );
    assert!(
        gc_body.contains("saved_l2_active"),
        "Green Context decode must save/restore primary-stream l2_persist_active so release/restore stays 1:1"
    );
}
