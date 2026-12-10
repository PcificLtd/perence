use super::*;
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};

use crate::qwen4_sampler::SamplingParams;
use qwen4_core::{HardwareProfile, KvCacheDType};
use qwen4_weights::EngramCachePolicy;


#[test]
fn kv_snapshot_byte_layout_handles_bf16_and_fp8_scales() {
    // 100 tokens: BF16 = 100 * 512 * 2 = 102,400 bytes, 0 scale bytes.
    assert_eq!(
        kv_layer_data_and_scale_bytes(100, KvCacheDType::BF16),
        (102_400, 0)
    );
    assert_eq!(kv_layer_snapshot_bytes(100, KvCacheDType::BF16), 102_400);

    // 100 tokens: FP8E4M3 = 100 * 512 * 1 = 51,200 data bytes + 100 * 2 * 4 = 800 scale bytes.
    assert_eq!(
        kv_layer_data_and_scale_bytes(100, KvCacheDType::FP8E4M3),
        (51_200, 800)
    );
    assert_eq!(kv_layer_snapshot_bytes(100, KvCacheDType::FP8E4M3), 52_000);
}

#[test]
fn snapshot_compatibility_enforces_mtp_last_hc_and_ple_conv_requirements() {
    use qwen4_cache::{SectionSpan, StateSnapshotHeader};

    let make_hdr =
        |has_mtp_kv: bool, has_ple_conv: bool, mtp_last_hc_len: usize| StateSnapshotHeader {
            version: 1,
            tool_id: "planner".to_string(),
            release: "2.0.0".to_string(),
            prompt_hash_fnv1a64: 0x1234,
            weights_fingerprint: 0,
            prompt_token_len: 4,
            next_rope_pos: 4,
            kv_dtype: KvCacheDType::FP8E4M3,
            num_full_layers: 10,
            has_mtp_kv,
            num_linear_layers: 30,
            has_ple_conv,
            full_k_bytes: SectionSpan::default(),
            full_v_bytes: SectionSpan::default(),
            mtp_k_bytes: SectionSpan::default(),
            mtp_v_bytes: SectionSpan::default(),
            mtp_last_hc_bytes: SectionSpan {
                offset: 0,
                len: mtp_last_hc_len,
            },
            ssm_bytes: SectionSpan::default(),
            conv_bytes: SectionSpan::default(),
            ple_conv_bytes: SectionSpan {
                offset: 0,
                len: if has_ple_conv { 8192 * 9 * 4 } else { 0 },
            },
            prompt_tokens_bytes: SectionSpan::default(),
            payload_checksum_fnv1a64: 0x5678,
            payload_checksum_crc32c: None,
            qsa_pooled_k_bytes: SectionSpan::default(),
            qsa_valid_len: 0,
        };

    let pos = [0, 1, 2, 3, 4, 5];
    let no_mm: &[i32] = &[];

    // Legacy snapshot missing `mtp_last_hc` must be rejected when MTP is active.
    let legacy_no_hc = make_hdr(true, true, 0);
    assert!(!snapshot_is_compatible(
        &legacy_no_hc,
        &SnapshotCompatCtx {
            prompt_len: 6,
            kv_dtype: KvCacheDType::FP8E4M3,
            mtp_active: true,
            ple_active: true,
            mm_slots: no_mm,
            pos_t: &pos,
            pos_h: &pos,
            pos_w: &pos,
            weights_fingerprint: 0,
        },
    ));
    // But accepted when MTP is disabled.
    assert!(snapshot_is_compatible(
        &legacy_no_hc,
        &SnapshotCompatCtx {
            prompt_len: 6,
            kv_dtype: KvCacheDType::FP8E4M3,
            mtp_active: false,
            ple_active: true,
            mm_slots: no_mm,
            pos_t: &pos,
            pos_h: &pos,
            pos_w: &pos,
            weights_fingerprint: 0,
        },
    ));

    // Full snapshot with 32 KiB `mtp_last_hc` and PLE conv is accepted when both are active.
    let full_hdr = make_hdr(true, true, 4 * 2048 * 4);
    assert!(snapshot_is_compatible(
        &full_hdr,
        &SnapshotCompatCtx {
            prompt_len: 6,
            kv_dtype: KvCacheDType::FP8E4M3,
            mtp_active: true,
            ple_active: true,
            mm_slots: no_mm,
            pos_t: &pos,
            pos_h: &pos,
            pos_w: &pos,
            weights_fingerprint: 0,
        },
    ));

    // Missing PLE conv must be rejected when Layer-1 PLE is active.
    let no_ple = make_hdr(true, false, 4 * 2048 * 4);
    assert!(!snapshot_is_compatible(
        &no_ple,
        &SnapshotCompatCtx {
            prompt_len: 6,
            kv_dtype: KvCacheDType::FP8E4M3,
            mtp_active: true,
            ple_active: true,
            mm_slots: no_mm,
            pos_t: &pos,
            pos_h: &pos,
            pos_w: &pos,
            weights_fingerprint: 0,
        },
    ));

    // Image slot inside frozen prefix must be rejected.
    let mm_in_prefix = [-1, -1, 0, -1, -1, -1];
    assert!(!snapshot_is_compatible(
        &full_hdr,
        &SnapshotCompatCtx {
            prompt_len: 6,
            kv_dtype: KvCacheDType::FP8E4M3,
            mtp_active: true,
            ple_active: true,
            mm_slots: &mm_in_prefix,
            pos_t: &pos,
            pos_h: &pos,
            pos_w: &pos,
            weights_fingerprint: 0,
        },
    ));
}

#[test]
fn tool_restore_planner_reuses_immutable_kv_prefix_on_warm_same_tool_requests() {
    use qwen4_cache::ToolStateKey;

    let planner_v2 = VramKvPrefixSig {
        key: ToolStateKey::new("planner", "2.0.0"),
        prompt_hash_fnv1a64: 0xaaaa,
        prompt_token_len: 1500,
        payload_checksum_fnv1a64: 0xbbbb,
    };
    let spark_v2 = VramKvPrefixSig {
        key: ToolStateKey::new("spark", "2.0.0"),
        prompt_hash_fnv1a64: 0xcccc,
        prompt_token_len: 900,
        payload_checksum_fnv1a64: 0xdddd,
    };

    // Cold VRAM -> full upload.
    assert_eq!(
        plan_tool_restore(None, &planner_v2, false),
        ToolRestoreMode::FullUpload
    );
    // Same tool & checksum already in VRAM, but missing recurrent backup -> full upload.
    assert_eq!(
        plan_tool_restore(Some(&planner_v2), &planner_v2, false),
        ToolRestoreMode::FullUpload
    );
    // Same tool & checksum already in VRAM + clean recurrent backup -> fast DtoD recurrent-only!
    assert_eq!(
        plan_tool_restore(Some(&planner_v2), &planner_v2, true),
        ToolRestoreMode::RecurrentOnlyDtod
    );
    // Different tool -> full upload.
    assert_eq!(
        plan_tool_restore(Some(&planner_v2), &spark_v2, true),
        ToolRestoreMode::FullUpload
    );
}

#[test]
fn vision_batch_planner_batches_all_cache_misses_and_preserves_image_order() {
    let keys = vec![
        (101u64, (1, 16, 16)),
        (202u64, (1, 16, 16)),
        (303u64, (1, 24, 24)),
        (202u64, (1, 16, 16)), // duplicate miss within same request
        (404u64, (1, 16, 16)),
    ];
    let cached = [(101u64, (1, 16, 16)), (404u64, (1, 16, 16))];

    // Misses are indices 1, 2, 3 (only unique uncached keys 202 and 303 need ViT encoding!).
    let plan = plan_vision_batch(&keys, |k| cached.contains(&k));
    assert_eq!(plan.unique_miss_indices, vec![1, 2]);
    assert_eq!(plan.slot_sources.len(), 5);
    assert_eq!(plan.slot_sources[0], VisionSlotSource::CacheHit(0));
    assert_eq!(plan.slot_sources[1], VisionSlotSource::EncodedMiss(0));
    assert_eq!(plan.slot_sources[2], VisionSlotSource::EncodedMiss(1));
    assert_eq!(plan.slot_sources[3], VisionSlotSource::EncodedMiss(0));
    assert_eq!(plan.slot_sources[4], VisionSlotSource::CacheHit(1));
}

#[test]
fn v7_vram_tool_bank_lru_tracks_multi_tool_hits_and_evicts_over_budget() {
    let mut lru = VramToolBankLru::new(150);
    assert_eq!(lru.budget_bytes(), 150);
    assert_eq!(DEFAULT_VRAM_TOOL_BANK_BYTES, 512 * 1024 * 1024);
    let k_planner = qwen4_cache::ToolStateKey::new("planner", "2.0.0");
    let k_safe = qwen4_cache::ToolStateKey::new("reviewer", "2.0.0");
    let k_ask = qwen4_cache::ToolStateKey::new("chat-assistant", "2.0.0");
    let k_extra = qwen4_cache::ToolStateKey::new("custom", "2.0.0");

    // All 3 PERENCE tools (43 MiB each = 129 MiB <= 150 MiB) fit simultaneously!
    assert!(lru.insert(k_planner.clone(), 43).is_empty());
    assert!(lru.insert(k_safe.clone(), 43).is_empty());
    assert!(lru.insert(k_ask.clone(), 43).is_empty());
    assert_eq!(lru.used_bytes(), 129);
    assert!(lru.touch(&k_planner)); // Planner becomes MRU; Reviewer is now LRU.
    assert!(lru.touch(&k_ask)); // Ask becomes MRU; Reviewer stays LRU.

    // Inserting a 4th tool (40 MiB -> 169 > 150) evicts Reviewer (LRU) while keeping Planner & Ask!
    let evicted = lru.insert(k_extra.clone(), 40);
    assert_eq!(evicted, vec![k_safe.clone()]);
    assert_eq!(lru.used_bytes(), 126);
    assert!(lru.contains(&k_planner));
    assert!(lru.contains(&k_ask));
    assert!(lru.contains(&k_extra));
    assert!(!lru.contains(&k_safe));
}

#[test]
fn v10_dual_bank_60mib_ssm_pool_and_engram_prefetch_policy() {
    let ssm_layer_bytes = 32 * 128 * 128 * 2; // 1 MiB per linear layer
    let num_linear_layers = 30;
    assert_eq!(
        v10_ssm_dual_pool_total_bytes(num_linear_layers, ssm_layer_bytes),
        60 * 1024 * 1024
    );
    assert_eq!(
        v10_ssm_dual_bank_span(0, num_linear_layers, ssm_layer_bytes),
        (0, 30 * 1024 * 1024)
    );
    assert_eq!(
        v10_ssm_dual_bank_span(1, num_linear_layers, ssm_layer_bytes),
        (30 * 1024 * 1024, 30 * 1024 * 1024)
    );
    // Bank index wraps modulo 2.
    assert_eq!(
        v10_ssm_dual_bank_span(2, num_linear_layers, ssm_layer_bytes),
        (0, 30 * 1024 * 1024)
    );
    assert_eq!(
        v10_ssm_dual_bank_span(3, num_linear_layers, ssm_layer_bytes),
        (30 * 1024 * 1024, 30 * 1024 * 1024)
    );

    // Skip per-step `posix_fadvise` when Engram table is retained in host DDR5 RAM.
    assert!(!should_prefetch_engram_tokens_on_fs(
        EngramCachePolicy::RetainInHostRam,
        false
    ));
    assert!(should_prefetch_engram_tokens_on_fs(
        EngramCachePolicy::TrimHostRss,
        false
    ));
}

#[test]
fn tdd_serverless_prefill_ready_prewarm_and_host_ram_static_prefix_capacity() {
    use PrewarmTask::*;
    let plan = prewarm_plan();
    assert_eq!(PREFILL_READY_PREWARM_TASKS, 2);
    assert_eq!(
        &plan[..PREFILL_READY_PREWARM_TASKS],
        &[StateBankUpload, CublasLtPlans]
    );
    assert_eq!(
        &plan[PREFILL_READY_PREWARM_TASKS..CRITICAL_PREWARM_TASKS],
        &[StochasticGraph(1), StochasticGraph(4)]
    );

    let gib = 1024 * 1024 * 1024u64;
    // Discrete GPU with >= 64 GiB host RAM scales static prefix cache to 16 entries.
    assert_eq!(
        static_prefix_cache_capacity_for_host_ram(false, Some(32 * gib), Some(64 * gib)),
        16
    );
    assert_eq!(
        static_prefix_cache_capacity_for_host_ram(false, Some(32 * gib), Some(32 * gib)),
        8
    );
    assert_eq!(
        static_prefix_cache_capacity_for_host_ram(false, Some(32 * gib), Some(16 * gib)),
        4
    );
    assert_eq!(
        static_prefix_cache_capacity_for_host_ram(true, Some(128 * gib), Some(128 * gib)),
        16
    );
}

#[test]
fn tdd_multi_tenant_draft_resident_pool_isolates_tenants_and_evicts_lru_without_wiping_active_sessions() {
    let now = std::time::Instant::now();
    let mut pool = DraftResidentPool::<String>::new(2);

    // Tenant A and Tenant B type concurrently using the same local session_id ("ses_1").
    assert!(
        pool.upsert(
            Some("tenant-a"),
            "ses_1",
            &[10, 20, 30, 40],
            "state-a-v1".to_string(),
            now,
            300,
        )
        .is_none()
    );
    assert!(
        pool.upsert(
            Some("tenant-b"),
            "ses_1",
            &[10, 20, 30, 40],
            "state-b-v1".to_string(),
            now,
            300,
        )
        .is_none()
    );
    assert_eq!(pool.len(), 2);

    // Strict tenant isolation: Tenant A gets state-a-v1, Tenant B gets state-b-v1, None gets None.
    assert_eq!(
        pool.lookup_longest_prefix(Some("tenant-a"), "ses_1", &[10, 20, 30, 40, 50], now),
        Some((4, &"state-a-v1".to_string()))
    );
    assert_eq!(
        pool.lookup_longest_prefix(Some("tenant-b"), "ses_1", &[10, 20, 30, 40, 99], now),
        Some((4, &"state-b-v1".to_string()))
    );
    assert_eq!(
        pool.lookup_longest_prefix(None, "ses_1", &[10, 20, 30, 40, 50], now),
        None
    );

    // Updating Tenant A in place does not evict Tenant B and refreshes Tenant A's LRU tick.
    assert!(
        pool.upsert(
            Some("tenant-a"),
            "ses_1",
            &[10, 20, 30, 40, 50, 60],
            "state-a-v2".to_string(),
            now,
            300,
        )
        .is_none()
    );
    assert_eq!(pool.len(), 2);

    // Adding a 3rd session evicts LRU (Tenant B), returning it so the caller can spill it.
    let evicted = pool.upsert(
        Some("tenant-c"),
        "ses_2",
        &[1, 2, 3],
        "state-c-v1".to_string(),
        now,
        300,
    );
    assert_eq!(evicted.as_deref(), Some("state-b-v1"));
    assert_eq!(pool.len(), 2);

    // Promoting Tenant A on commit returns state-a-v2 and frees the slot.
    let promoted = pool.promote_and_take(
        Some("tenant-a"),
        "ses_1",
        &[10, 20, 30, 40, 50, 60, 70],
        now,
    );
    assert_eq!(promoted.as_deref(), Some("state-a-v2"));
    assert_eq!(pool.len(), 1);

    // Verify page-aligned draft checkpoint threshold is 16 tokens (1 KV page), not 64.
    assert_eq!(WS_DRAFT_RADIX_CHECKPOINT_MIN_TOKENS, qwen4_core::DEFAULT_PAGE_SIZE);
}

#[test]
fn tdd_ws_prefill_multitenant_snapshots_compatible_under_dflash2_and_lookup_on_commit() {
    let now = std::time::Instant::now();
    let mut pool: DraftResidentPool<String> = DraftResidentPool::new(4);
    pool.upsert(
        Some("tenant-a"),
        "sess_a",
        &[10, 20, 30, 40, 50],
        "draft-a-5".to_string(),
        now,
        300,
    );
    pool.upsert(
        Some("tenant-b"),
        "sess_b",
        &[10, 20, 30, 40, 50, 60],
        "draft-b-6".to_string(),
        now,
        300,
    );

    // Tenant-scoped commit lookup must return the longest strict prefix for that tenant only
    // and must never bleed across tenants even when another tenant has a longer matching prefix.
    assert_eq!(
        pool.lookup_longest_for_tenant(Some("tenant-a"), &[10, 20, 30, 40, 50, 60, 70], now),
        Some((5, &"draft-a-5".to_string()))
    );
    assert_eq!(
        pool.lookup_longest_for_tenant(Some("tenant-b"), &[10, 20, 30, 40, 50, 60, 70], now),
        Some((6, &"draft-b-6".to_string()))
    );
    // Exact-length match is not a strict prefix (commit needs >= 1 trailing token).
    assert_eq!(
        pool.lookup_longest_for_tenant(Some("tenant-a"), &[10, 20, 30, 40, 50], now),
        None
    );

    // Regression guard for live RTX 5090 multi-tenant bug: `prefill_prefix_only_ext` must check
    // `snapshot_requires_mtp_kv(...)`, NOT raw `self.mtp.is_some() && self.config.mtp_steps > 0`,
    // otherwise every WS snapshot captured without MTP KV is rejected whenever `MTP_STEPS > 0`
    // alongside DFlash2.
    let src = super::GPU_ENGINE_PROD_SRC;
    let pf_start = src
        .find("pub fn prefill_prefix_only_ext(")
        .expect("prefill_prefix_only_ext");
    let pf_body = &src[pf_start..pf_start + 5500];
    assert!(
        !pf_body.contains("mtp_active: self.mtp.is_some() && self.config.mtp_steps > 0,"),
        "prefill_prefix_only_ext must use snapshot_requires_mtp_kv, not raw mtp_steps > 0"
    );
    assert!(
        pf_body.contains("super::snapshot_requires_mtp_kv("),
        "prefill_prefix_only_ext must compute compat_ctx.mtp_active via snapshot_requires_mtp_kv"
    );
}

#[test]
fn tdd_hibernate_persists_shared_tenant_prefixes_skips_run_scoped_and_reloads_cold() {
    use qwen4_cache::state_snapshot::{FrozenToolState, FrozenToolStateInput, ToolStateBank};
    use qwen4_core::KvCacheDType;

    let tmp = std::env::temp_dir().join(format!(
        "perence_hibernate_tdd_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    let make_state = |tokens: &[i32]| {
        FrozenToolState::build(FrozenToolStateInput {
            tool_id: "ws_prefill".to_string(),
            release: "runtime".to_string(),
            prompt_tokens: tokens,
            next_rope_pos: tokens.len() as i32,
            kv_dtype: KvCacheDType::FP8E4M3,
            num_full_layers: 1,
            num_linear_layers: 1,
            full_k: &[1u8; 64],
            full_v: &[2u8; 64],
            mtp_k: None,
            mtp_v: None,
            mtp_last_hc: None,
            ssm: &[3u8; 64],
            conv: &[4u8; 64],
            ple_conv: None,
        })
        .expect("build state")
        .with_weights_fingerprint(0xCAFE_BABE_1234_5678)
    };

    let now = std::time::Instant::now();
    let shared_tokens: Vec<i32> = (100..132).collect();
    let secret_run_tokens: Vec<i32> = (200..232).collect();

    let mut cache = StaticPrefixStateCache::new(8);
    cache.insert(
        Some("pcific"),
        &shared_tokens,
        std::sync::Arc::new(make_state(&shared_tokens)),
        now,
        600,
    );
    // Run-scoped entry MUST NOT be persisted by hibernation!
    cache.insert_with_run(
        Some("pcific"),
        Some("run-ephemeral-1"),
        &secret_run_tokens,
        std::sync::Arc::new(make_state(&secret_run_tokens)),
        now,
        600,
    );

    let mut bank = ToolStateBank::open(&tmp, 64 * 1024 * 1024).expect("open bank");
    let stats = hibernate_static_cache_to_bank(&cache, &mut bank, now);
    assert_eq!(stats.persisted_states, 1);
    assert_eq!(stats.failed_states, 0);
    drop(bank);

    // Simulate scale-to-zero cold boot: brand new ToolStateBank on the mounted volume.
    let mut cold_bank = ToolStateBank::open(&tmp, 64 * 1024 * 1024).expect("reopen bank");
    assert_eq!(cold_bank.preload_all(true).expect("preload"), 1);

    let pcific_tool = hibernate_tool_id_for_tenant(Some("pcific"));
    let hit = cold_bank
        .resolve_for_request(Some(&pcific_tool), None, &shared_tokens)
        .expect("pcific hibernated state must reload on cold boot");
    assert_eq!(hit.header().weights_fingerprint, 0xCAFE_BABE_1234_5678);
    assert_eq!(hit.header().prompt_token_len, shared_tokens.len());

    // Strict tenant isolation: a different tenant tool ID cannot match pcific's snapshot when
    // looked up via `resolve_exact_tool`, and secret run-scoped tokens were never written.
    let other_tool = hibernate_tool_id_for_tenant(Some("other-tenant"));
    assert_ne!(pcific_tool, other_tool);
    assert!(
        cold_bank
            .resolve_exact_tool(&other_tool, None, &shared_tokens)
            .is_none()
    );
    assert!(
        cold_bank
            .resolve_exact_tool(&pcific_tool, None, &secret_run_tokens)
            .is_none()
    );
    assert_eq!(
        parse_ws_contract_pair("pcific-listing:2.1.0"),
        Some(("pcific-listing", Some("2.1.0")))
    );
    assert_eq!(
        parse_ws_contract_pair("pcific-listing"),
        Some(("pcific-listing", None))
    );

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn wave2a_zdr_session_checkpoint_writes_zero_bytes_anywhere() {
    let dir = wave2a_unique_dir("zdr");
    let mut caches = wave2a_caches(Some(dir.clone()));
    let zdr = wave2a_contract(Some("tenant"), Some("run"), true, 3600);
    let tokens: Vec<i32> = (0..64).collect();
    let out = caches
        .save_checkpoint(&zdr, &tokens, &[], &[], 64, &[7u8; 4096])
        .expect("save");
    assert_eq!(
        out,
        Some(qwen4_cache::ttl_session_cache::PutOutcome::SkippedZeroDataRetention)
    );
    assert_eq!(caches.checkpoint_count(), 0);
    assert_eq!(caches.checkpoint_ram_bytes(), 0);
    assert_eq!(caches.checkpoint_ssd_bytes(), 0);
    assert_eq!(std::fs::read_dir(&dir).expect("dir").count(), 0);
    assert!(
        caches
            .restore_checkpoint(&zdr, &tokens, &[], &[])
            .expect("restore")
            .is_none()
    );

    // ZDR also blocks the vision cache.
    let emb = qwen4_cache::ttl_session_cache::VisionEmbedding {
        grid_thw: [1, 2, 2],
        num_tokens: 1,
        bf16_embeddings: vec![1, 2, 3, 4],
    };
    let out = caches.put_vision(&VisionCachePolicy::for_prewarm(Some(&zdr)), &[9u8; 32], emb).expect("put");
    assert_eq!(
        out,
        qwen4_cache::ttl_session_cache::PutOutcome::SkippedZeroDataRetention
    );
    assert_eq!(caches.vision_bytes(), 0);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn wave2a_session_checkpoint_ttl_round_trip_and_tenant_isolation() {
    use qwen4_cache::ttl_session_cache::{CacheRetentionPolicy, PutOutcome, Tier};
    let mut caches = wave2a_caches(None);
    let a = wave2a_contract(Some("tenant-a"), Some("run-1"), false, 600);
    let tokens: Vec<i32> = (0..100).collect();
    assert_eq!(
        EngineSessionCaches::retention_policy(&a),
        CacheRetentionPolicy::EphemeralTtl(std::time::Duration::from_secs(600))
    );
    let out = caches
        .save_checkpoint(&a, &tokens, &[], &[], 64, &[3u8; 256])
        .expect("save");
    assert_eq!(out, Some(PutOutcome::Stored(Tier::HostRam)));
    assert_eq!(caches.checkpoint_ram_bytes(), 256);

    // Same conversation continued: the 64-token checkpoint is reused.
    let mut longer = tokens.clone();
    longer.extend(100..140);
    let hit = caches
        .restore_checkpoint(&a, &longer, &[], &[])
        .expect("restore")
        .expect("hit");
    assert_eq!(hit.depth, 64);
    assert_eq!(&*hit.payload, &[3u8; 256][..]);

    // Another tenant with the same run id and prompt never sees it.
    let b = wave2a_contract(Some("tenant-b"), Some("run-1"), false, 600);
    assert!(
        caches
            .restore_checkpoint(&b, &longer, &[], &[])
            .expect("restore")
            .is_none()
    );
    // An edit before the checkpoint depth misses.
    let mut edited = longer.clone();
    edited[3] = 999;
    assert!(
        caches
            .restore_checkpoint(&a, &edited, &[], &[])
            .expect("restore")
            .is_none()
    );
    // No run id or tenant: nothing to key a checkpoint on.
    let anon = wave2a_contract(None, None, false, 600);
    assert_eq!(
        caches
            .save_checkpoint(&anon, &tokens, &[], &[], 64, &[1])
            .expect("save"),
        None
    );
    // TTL 0 retains nothing.
    let zero = wave2a_contract(Some("tenant-a"), Some("run-2"), false, 0);
    assert_eq!(
        caches
            .save_checkpoint(&zero, &tokens, &[], &[], 64, &[1])
            .expect("save"),
        Some(PutOutcome::SkippedZeroDataRetention)
    );
    assert_eq!(caches.checkpoint_count(), 1);
}

#[test]
fn wave2a_vision_hash_lookup_is_scoped_per_tenant() {
    use qwen4_cache::ttl_session_cache::{PutOutcome, Tier, VisionEmbedding};
    let mut caches = wave2a_caches(None);
    let sha = [5u8; 32];
    let a = wave2a_contract(Some("tenant-a"), None, false, 300);
    let emb = VisionEmbedding {
        grid_thw: [1, 4, 4],
        num_tokens: 4,
        bf16_embeddings: vec![0; 16],
    };
    assert_eq!(
        caches.put_vision(&VisionCachePolicy::for_prewarm(Some(&a)), &sha, emb.clone()).expect("put"),
        PutOutcome::Stored(Tier::HostRam)
    );
    assert!(caches.lookup_vision_hash(Some("tenant-a"), &sha));
    assert!(!caches.lookup_vision_hash(Some("tenant-b"), &sha));
    // Anonymous requests use the shared scope, which tenants never probe.
    assert!(!caches.lookup_vision_hash(None, &sha));
    assert_eq!(
        caches.put_vision(&VisionCachePolicy::for_prewarm(None), &sha, emb).expect("put"),
        PutOutcome::Stored(Tier::HostRam)
    );
    assert!(caches.lookup_vision_hash(None, &sha));
    assert!(!caches.lookup_vision_hash(Some("tenant-b"), &sha));
    assert_eq!(
        caches
            .lookup_vision(Some("tenant-a"), &sha)
            .map(|e| e.grid_thw),
        Some([1, 4, 4])
    );
    assert_eq!(caches.evict_expired().expect("evict"), 0);
}

#[test]
fn wave2a_vision_embedding_from_f32_packs_bf16_and_checks_shape() {
    let img = crate::qwen4_vision::PreprocessedImage {
        content_hash: 1,
        grid_thw: (1, 4, 2),
        num_patches: 8,
        num_merged_tokens: 2,
        patches_f32: Vec::new(),
        rope_cos: Vec::new(),
        rope_sin: Vec::new(),
    };
    let embeds = vec![1.0f32; 2 * qwen4_core::HIDDEN_SIZE];
    let emb = vision_embedding_from_f32(&img, &embeds).expect("pack");
    assert_eq!(emb.grid_thw, [1, 4, 2]);
    assert_eq!(emb.num_tokens, 2);
    assert_eq!(emb.bf16_embeddings.len(), 2 * qwen4_core::HIDDEN_SIZE);
    assert!(emb.bf16_embeddings.iter().all(|&h| h == 0x3f80));
    assert!(vision_embedding_from_f32(&img, &embeds[1..]).is_err());
}

#[test]
fn finish_session_key_inputs_mark_image_spans_and_mrope_positions() {
    const PAD: i32 = 248_056;
    let h1 = [1u8; 32];
    let h2 = [2u8; 32];
    let prompt = [5, PAD, PAD, 6, 7, PAD, 8];
    assert_eq!(
        image_hash_positions(&prompt, PAD, &[h1, h2]),
        Some(vec![(1, h1), (5, h2)])
    );
    assert_eq!(image_hash_positions(&[1, 2, 3], PAD, &[]), Some(Vec::new()));
    // Hash count must match the number of `<|image_pad|>` spans or the prompt is not keyed.
    assert_eq!(image_hash_positions(&prompt, PAD, &[h1]), None);
    assert_eq!(image_hash_positions(&[1, 2], PAD, &[h1]), None);

    assert_eq!(
        mrope_positions(&[0, 1, 1], &[0, 1, 2], &[0, 2, 1]),
        vec![[0, 0, 0], [1, 1, 2], [1, 2, 1]]
    );
}

#[test]
fn finish_session_save_policy_enforces_zdr_zero_ttl_and_ids() {
    let ok = wave2a_contract(Some("t"), Some("r"), false, 3600);
    assert!(should_save_session_checkpoint(Some(&ok)));
    assert!(!should_save_session_checkpoint(None));
    assert!(!should_save_session_checkpoint(Some(&wave2a_contract(
        Some("t"),
        Some("r"),
        true,
        3600
    ))));
    assert!(!should_save_session_checkpoint(Some(&wave2a_contract(
        Some("t"),
        Some("r"),
        false,
        0
    ))));
    assert!(!should_save_session_checkpoint(Some(&wave2a_contract(
        None,
        Some("r"),
        false,
        3600
    ))));
    assert!(!should_save_session_checkpoint(Some(&wave2a_contract(
        Some("t"),
        None,
        false,
        3600
    ))));
}

#[test]
fn finish_prefix_source_picks_whichever_reuses_more_tokens() {
    assert_eq!(select_prefix_source(None, None, 100), PrefixSource::None);
    assert_eq!(select_prefix_source(Some(40), None, 100), PrefixSource::ToolBank(40));
    assert_eq!(select_prefix_source(None, Some(90), 100), PrefixSource::Session(90));
    assert_eq!(select_prefix_source(Some(40), Some(90), 100), PrefixSource::Session(90));
    assert_eq!(select_prefix_source(Some(40), Some(30), 100), PrefixSource::ToolBank(40));
    // Ties keep the L1 bank (VRAM DtoD restore beats an H2D upload).
    assert_eq!(select_prefix_source(Some(40), Some(40), 100), PrefixSource::ToolBank(40));
    // At least one prompt token must be prefilled to produce the first logits.
    assert_eq!(select_prefix_source(None, Some(100), 100), PrefixSource::None);
    assert_eq!(select_prefix_source(Some(10), Some(120), 100), PrefixSource::ToolBank(10));
    assert_eq!(select_prefix_source(None, Some(0), 100), PrefixSource::None);
}

#[test]
fn finish_session_payload_round_trips_live_state_bit_exactly() {
    let tokens: Vec<i32> = (0..24).map(|t| t * 7 + 1).collect();
    let full_k: Vec<u8> = (0..512u32).map(|v| (v % 251) as u8).collect();
    let full_v: Vec<u8> = (0..512u32).map(|v| (v % 13) as u8).collect();
    let ssm = vec![0xa5u8; 1024];
    let conv = vec![0x3cu8; 96];
    let ple = vec![0x11u8; 64];
    let hc = vec![0x22u8; 32];
    let mk = vec![1u8; 48];
    let mv = vec![2u8; 48];
    let with_mtp = qwen4_cache::FrozenToolState::build(qwen4_cache::FrozenToolStateInput {
        tool_id: SESSION_SNAPSHOT_TOOL_ID.to_string(),
        release: "run-1".to_string(),
        prompt_tokens: &tokens,
        next_rope_pos: 30,
        kv_dtype: KvCacheDType::FP8E4M3,
        num_full_layers: 10,
        num_linear_layers: 30,
        full_k: &full_k,
        full_v: &full_v,
        mtp_k: Some(&mk),
        mtp_v: Some(&mv),
        mtp_last_hc: Some(&hc),
        ssm: &ssm,
        conv: &conv,
        ple_conv: Some(&ple),
    })
    .expect("build")
    .with_weights_fingerprint(0xdead_beef);
    let bytes = encode_session_payload(&with_mtp);
    let back = decode_session_payload(&bytes).expect("decode");
    assert_eq!(back, with_mtp);
    assert_eq!(back.header().next_rope_pos, 30);

    let bare = qwen4_cache::FrozenToolState::build(qwen4_cache::FrozenToolStateInput {
        tool_id: SESSION_SNAPSHOT_TOOL_ID.to_string(),
        release: "run-2".to_string(),
        prompt_tokens: &tokens,
        next_rope_pos: 24,
        kv_dtype: KvCacheDType::BF16,
        num_full_layers: 10,
        num_linear_layers: 30,
        full_k: &full_k,
        full_v: &full_v,
        mtp_k: None,
        mtp_v: None,
        mtp_last_hc: None,
        ssm: &ssm,
        conv: &conv,
        ple_conv: None,
    })
    .expect("build");
    assert_eq!(
        decode_session_payload(&encode_session_payload(&bare)).expect("decode"),
        bare
    );

    // Truncated or foreign bytes are rejected instead of uploading garbage to the GPU.
    assert!(decode_session_payload(&bytes[..bytes.len() - 1]).is_err());
    assert!(decode_session_payload(b"not a session payload").is_err());
    let mut tampered = bytes.clone();
    tampered.push(0);
    assert!(decode_session_payload(&tampered).is_err());
}

#[test]
fn finish_session_checkpoint_key_covers_images_and_mrope_positions() {
    let mut caches = wave2a_caches(None);
    let a = wave2a_contract(Some("tenant-a"), Some("run-1"), false, 600);
    let tokens: Vec<i32> = (0..80).collect();
    let imgs = [(3usize, [7u8; 32])];
    let mrope: Vec<[i32; 3]> = (0..80).map(|i| [i, i / 2, i % 5]).collect();
    caches
        .save_checkpoint(&a, &tokens, &imgs, &mrope, 64, &[1u8; 128])
        .expect("save");
    let hit = caches
        .restore_checkpoint(&a, &tokens, &imgs, &mrope)
        .expect("restore")
        .expect("hit");
    assert_eq!(hit.depth, 64);
    // A different image or different M-RoPE positions is a different prefix.
    assert!(
        caches
            .restore_checkpoint(&a, &tokens, &[(3, [8u8; 32])], &mrope)
            .expect("restore")
            .is_none()
    );
    let text_only: Vec<[i32; 3]> = (0..80).map(|i| [i, i, i]).collect();
    assert!(
        caches
            .restore_checkpoint(&a, &tokens, &imgs, &text_only)
            .expect("restore")
            .is_none()
    );
}

#[test]
fn finish_session_snapshot_compat_allows_images_but_enforces_state_layout() {
    use qwen4_cache::{SectionSpan, StateSnapshotHeader};
    let hdr = |kv_dtype: KvCacheDType, has_ple_conv: bool| StateSnapshotHeader {
        version: 1,
        tool_id: SESSION_SNAPSHOT_TOOL_ID.to_string(),
        release: "run".to_string(),
        prompt_hash_fnv1a64: 0,
        weights_fingerprint: 0,
        prompt_token_len: 4,
        next_rope_pos: 9,
        kv_dtype,
        num_full_layers: 10,
        has_mtp_kv: false,
        num_linear_layers: 30,
        has_ple_conv,
        full_k_bytes: SectionSpan::default(),
        full_v_bytes: SectionSpan::default(),
        mtp_k_bytes: SectionSpan::default(),
        mtp_v_bytes: SectionSpan::default(),
        mtp_last_hc_bytes: SectionSpan::default(),
        ssm_bytes: SectionSpan::default(),
        conv_bytes: SectionSpan::default(),
        ple_conv_bytes: SectionSpan {
            offset: 0,
            len: if has_ple_conv { 8192 * 9 * 4 } else { 0 },
        },
        prompt_tokens_bytes: SectionSpan::default(),
        payload_checksum_fnv1a64: 0,
        payload_checksum_crc32c: None,
        qsa_pooled_k_bytes: SectionSpan::default(),
        qsa_valid_len: 0,
    };
    // An image inside the prefix with 3D M-RoPE positions: L1 tool snapshots refuse it, but
    // an L2 checkpoint's prefix key already covers the image hash and positions.
    let mm = [-1, 0, 1, -1, -1, -1];
    let pos_t = [0, 1, 1, 3, 4, 5];
    let pos_h = [0, 1, 2, 3, 4, 5];
    let ctx = |kv_dtype, ple_active, mtp_active| SnapshotCompatCtx {
        prompt_len: 6,
        kv_dtype,
        mtp_active,
        ple_active,
        mm_slots: &mm,
        pos_t: &pos_t,
        pos_h: &pos_h,
        pos_w: &pos_h,
        weights_fingerprint: 0,
    };
    let good = hdr(KvCacheDType::FP8E4M3, true);
    assert!(!snapshot_is_compatible(&good, &ctx(KvCacheDType::FP8E4M3, true, false)));
    assert!(snapshot_state_is_compatible(&good, &ctx(KvCacheDType::FP8E4M3, true, false)));
    // KV dtype, PLE conv, and MTP boundary requirements still apply.
    assert!(!snapshot_state_is_compatible(&good, &ctx(KvCacheDType::BF16, true, false)));
    assert!(!snapshot_state_is_compatible(
        &hdr(KvCacheDType::FP8E4M3, false),
        &ctx(KvCacheDType::FP8E4M3, true, false)
    ));
    assert!(!snapshot_state_is_compatible(&good, &ctx(KvCacheDType::FP8E4M3, true, true)));
}

#[test]
fn wave3b_vram_vision_cache_is_tenant_scoped_and_writes_through_to_l3() {
    let mut caches = wave2a_caches(None);
    let mut vram: HashSet<VramVisionKey> = HashSet::new();
    let sha = [0x5a; 32];
    let content_hash = 0xfeed_beef_u64;
    let b = wave2a_contract(Some("tenant-b"), None, false, 300);

    // Anonymous trip 1: ViT runs, shared L3 scope populated.
    let (hit, writes) = wave3b_vision_trip(&mut vram, &mut caches, None, sha, content_hash);
    assert!(!hit);
    assert_eq!(writes, 1);
    assert!(caches.lookup_vision_hash(None, &sha));
    assert!(!caches.lookup_vision_hash(Some("tenant-b"), &sha));

    // Tenant B trip 1 with the exact same image: no VRAM leak from the shared scope, and its
    // own L3 scope gets the embedding.
    assert_ne!(
        vram_vision_key(None, Some(&sha), content_hash),
        vram_vision_key(Some("tenant-b"), Some(&sha), content_hash)
    );
    let (hit, writes) = wave3b_vision_trip(&mut vram, &mut caches, Some(&b), sha, content_hash);
    assert!(!hit, "tenant B must never hit the anonymous VRAM entry");
    assert_eq!(writes, 1);
    // Trip 2 `perence-sha256:` ref: resolvable, so no false 409.
    assert!(caches.lookup_vision_hash(Some("tenant-b"), &sha));
    assert!(!caches.lookup_vision_hash(Some("tenant-c"), &sha));

    // A VRAM hit whose L3 entry is gone (e.g. evicted) is written through again.
    let mut fresh_l3 = wave2a_caches(None);
    let (hit, writes) =
        wave3b_vision_trip(&mut vram, &mut fresh_l3, Some(&b), sha, content_hash);
    assert!(hit);
    assert_eq!(writes, 1, "VRAM hit must still populate the request's L3 scope");
    assert!(fresh_l3.lookup_vision_hash(Some("tenant-b"), &sha));

    // Already in L3 for this scope: nothing to write.
    let (_, writes) =
        wave3b_vision_trip(&mut vram, &mut fresh_l3, Some(&b), sha, content_hash);
    assert_eq!(writes, 0);
}

#[test]
fn wave3b_zdr_vision_writes_zero_l3_bytes_and_drops_its_vram_entry() {
    let mut caches = wave2a_caches(None);
    let mut vram: HashSet<VramVisionKey> = HashSet::new();
    let zdr = wave2a_contract(Some("tenant-z"), None, true, 3600);
    let (_, writes) = wave3b_vision_trip(&mut vram, &mut caches, Some(&zdr), [3; 32], 9);
    assert_eq!(writes, 0);
    assert_eq!(caches.vision_bytes(), 0);
    assert!(vram.is_empty(), "ZDR request must not leave a VRAM embedding behind");
}

#[test]
fn wave3b_vram_vision_key_falls_back_to_content_hash_without_sha() {
    let k = vram_vision_key(None, None, 0x0102_0304_0506_0708);
    assert_eq!(k.0, None);
    assert_eq!(&k.1[..8], &0x0102_0304_0506_0708u64.to_le_bytes());
    assert!(k.1[8..].iter().all(|&b| b == 0));
    let sha = [9u8; 32];
    assert_eq!(vram_vision_key(Some("t"), Some(&sha), 1), (Some("t".to_string()), sha));
    // Duplicate images in one request are written once.
    let key = vram_vision_key(None, Some(&sha), 1);
    let plan = plan_vision_l3_write_through(
        true,
        &[sha, sha],
        &[key.clone(), key],
        |_| true,
        |_| false,
    );
    assert_eq!(plan, vec![0]);
}

#[test]
fn wave3b_l1_bake_plan_requires_retainable_contract_bank_and_fitting_prompt() {
    let c = wave2a_contract(Some("t"), None, false, 300);
    let zdr = wave2a_contract(Some("t"), None, true, 300);
    assert_eq!(
        plan_l1_bake(Some(&c), true, 100, 4096),
        L1BakePlan::Bake(qwen4_cache::ToolStateKey::new("tool-a", "2.0.1"))
    );
    assert_eq!(plan_l1_bake(None, true, 100, 4096), L1BakePlan::Skip("no PERENCE tool contract"));
    assert_eq!(
        plan_l1_bake(Some(&zdr), true, 100, 4096),
        L1BakePlan::Skip("zero data retention")
    );
    assert_eq!(
        plan_l1_bake(Some(&c), false, 100, 4096),
        L1BakePlan::Skip("no tool state bank (state_dir unset)")
    );
    assert_eq!(plan_l1_bake(Some(&c), true, 0, 4096), L1BakePlan::Skip("empty prompt"));
    assert_eq!(
        plan_l1_bake(Some(&c), true, 4096, 4096),
        L1BakePlan::Skip("prompt reaches max_seq_len")
    );
}

#[test]
fn wave3b_l1_exact_hit_needs_same_length_tokens_dtype_and_weights() {
    let tokens: Vec<i32> = (0..32).collect();
    let hdr = |len: usize, fp: u64, dtype: KvCacheDType| L1StateFacts {
        prompt_token_len: len,
        matches_prefix: true,
        kv_dtype: dtype,
        weights_fingerprint: fp,
    };
    assert!(is_exact_l1_hit(&hdr(32, 7, KvCacheDType::FP8E4M3), &tokens, KvCacheDType::FP8E4M3, 7));
    assert!(!is_exact_l1_hit(&hdr(16, 7, KvCacheDType::FP8E4M3), &tokens, KvCacheDType::FP8E4M3, 7));
    assert!(!is_exact_l1_hit(&hdr(32, 8, KvCacheDType::FP8E4M3), &tokens, KvCacheDType::FP8E4M3, 7));
    assert!(!is_exact_l1_hit(&hdr(32, 7, KvCacheDType::BF16), &tokens, KvCacheDType::FP8E4M3, 7));
    let mut stale = hdr(32, 7, KvCacheDType::FP8E4M3);
    stale.matches_prefix = false;
    assert!(!is_exact_l1_hit(&stale, &tokens, KvCacheDType::FP8E4M3, 7));
}

#[test]
fn wave3b_concurrent_telemetry_falls_back_to_snapshot_while_pool_is_taken() {
    use qwen4_cache::paged_slot_pool::PoolTelemetry;
    let snap = PoolTelemetry {
        active_slots: 3,
        kv_pages_used: 40,
        kv_pages_total: 1000,
        kv_bytes_used: 0,
        kv_bytes_total: 0,
        ssm_slots_used: 3,
        ssm_slots_total: 16,
    };
    let live = PoolTelemetry {
        active_slots: 5,
        ..snap
    };
    assert_eq!(concurrent_pool_view(None, Some(snap)), Some(snap));
    assert_eq!(concurrent_pool_view(Some(live), Some(snap)), Some(live));
    assert_eq!(concurrent_pool_view(None, None), None);
    let cache = cache_snap_with_pool(crate::telemetry::CacheSnap::default(), Some(snap));
    assert_eq!((cache.kv_pages_total, cache.kv_pages_used, cache.active_slots), (1000, 40, 3));
}

#[test]
fn wave4b_background_session_save_is_visible_to_the_next_lookup() {
    let caches = Arc::new(Mutex::new(wave2a_caches(None)));
    let contract = wave2a_contract(Some("tenant-a"), Some("run-1"), false, 600);
    let tokens: Vec<i32> = (0..40).collect();
    let raw = wave4b_raw_state(&tokens);
    let expected = raw.build_state().expect("state");

    let mut saver: BackgroundSessionSaver<Vec<u8>> = BackgroundSessionSaver::default();
    let job = SessionSaveJob {
        raw,
        contract: contract.clone(),
        image_hashes: Vec::new(),
        mrope: Vec::new(),
    };
    let shared = Arc::clone(&caches);
    assert!(saver
        .spawn(move || {
            // Slow worker: the next lookup must still wait for it.
            std::thread::sleep(std::time::Duration::from_millis(50));
            run_session_save_job(&shared, &job).expect("save");
            job.raw.buf
        })
        .is_none());
    assert!(saver.is_pending());

    // What `lookup_session_state` does first: join, then read.
    let buf = saver.join().expect("worker returns the capture buffer");
    assert!(!saver.is_pending());
    assert_eq!(buf.len(), wave4b_raw_state(&tokens).spans.total, "buffer handed back intact");
    let hit = caches
        .lock()
        .unwrap()
        .restore_checkpoint(&contract, &tokens, &[], &[])
        .expect("lookup")
        .expect("checkpoint visible right after the join");
    assert_eq!(hit.depth, tokens.len());
    let state = decode_session_payload(&hit.payload).expect("decode");
    assert_eq!(state.payload(), expected.payload());
    assert_eq!(state.prompt_tokens(), tokens.as_slice());

    // A second save joins the first before starting; dropping the saver joins the last.
    let job2 = SessionSaveJob {
        raw: wave4b_raw_state(&tokens[..20]),
        contract: contract.clone(),
        image_hashes: Vec::new(),
        mrope: Vec::new(),
    };
    let shared = Arc::clone(&caches);
    saver.spawn(move || {
        run_session_save_job(&shared, &job2).expect("save");
        job2.raw.buf
    });
    drop(saver);
    let hit = caches
        .lock()
        .unwrap()
        .restore_checkpoint(&contract, &tokens[..20], &[], &[])
        .expect("lookup")
        .expect("dropped saver joined its worker");
    assert_eq!(hit.depth, 20);
}

#[test]
fn wave4b_zdr_background_save_writes_nothing() {
    let caches = Arc::new(Mutex::new(wave2a_caches(None)));
    let contract = wave2a_contract(Some("tenant-a"), Some("run-1"), true, 600);
    let tokens: Vec<i32> = (0..10).collect();
    let job = SessionSaveJob {
        raw: wave4b_raw_state(&tokens),
        contract: contract.clone(),
        image_hashes: Vec::new(),
        mrope: Vec::new(),
    };
    let outcome = run_session_save_job(&caches, &job).expect("save");
    assert_eq!(
        outcome,
        Some(qwen4_cache::ttl_session_cache::PutOutcome::SkippedZeroDataRetention)
    );
}

#[test]
fn t3a_blind_and_zdr_runs_store_no_shared_draft_ring() {
    let now = std::time::Instant::now();
    let tokens: Vec<i32> = (0..32).collect();
    let plain = wave2a_contract(Some("t"), Some("r"), false, 300);
    let zdr = wave2a_contract(Some("t"), Some("r"), true, 300);
    let no_ttl = wave2a_contract(Some("t"), Some("r"), false, 0);
    let fence = qwen4_cache::RunDeletionFence::default();
    assert!(dflash2_session_ring_write(&fence, &plain, true, &tokens, &[], &[], now).is_none(), "blind");
    assert!(dflash2_session_ring_write(&fence, &zdr, false, &tokens, &[], &[], now).is_none(), "ZDR");
    assert!(dflash2_session_ring_write(&fence, &no_ttl, false, &tokens, &[], &[], now).is_none(), "TTL 0");
    let write = dflash2_session_ring_write(&fence, &plain, false, &tokens, &[], &[], now).expect("plain run");
    assert!(write.allow_host_spill);
    assert_eq!(write.expires_at, Some(now + std::time::Duration::from_secs(300)));
    assert_eq!(write.id.scope.owner_tenant(), Some("t"));
    assert_eq!(write.id.scope.owner_run(), Some("r"));
    // A run deleted after admission must never snapshot a new session ring.
    let generation = match fence.admit("t", "r", now) {
        qwen4_cache::RunAdmission::Live(g) => g,
        qwen4_cache::RunAdmission::Deleted => panic!("live"),
    };
    let fenced_plain = crate::tool_routing::RequestContract { run_generation: generation, ..plain };
    fence.delete("t", "r", now);
    assert!(
        dflash2_session_ring_write(&fence, &fenced_plain, false, &tokens, &[], &[], now).is_none(),
        "deleted run must not snapshot a session draft ring"
    );
}

#[test]
fn t3a_ring_snapshot_keeps_only_covered_rows() {
    let now = std::time::Instant::now();
    let row = DFLASH2_RING_ROW_BYTES;
    assert_eq!(row * DFLASH2_SLIDING_WINDOW, DFLASH2_RING_KV_LAYER_BYTES);
    // A short prompt (positions 100..300) and one that wraps the ring (2000..2100).
    for (cov, covered) in [
        (Dflash2Coverage { from: 100, end: 300 }, [(100, 300), (0, 0)]),
        (Dflash2Coverage { from: 2000, end: 2100 }, [(2000, 2048), (0, 52)]),
    ] {
        let mut dev = T3aRingDevice::new(0x5a);
        let mut device_tier: Dflash2RingLru<T3aSnap> = Dflash2RingLru::new(1);
        let mut host_tier: Dflash2RingLru<Dflash2HostRingSnapshot> = Dflash2RingLru::new(1);
        let write = t3a_session_write("t", "r", &[1], false, None);
        dflash2_store_ring_snapshot(&mut dev, &mut device_tier, &mut host_tier, write.clone(), cov, now)
            .expect("store");
        let (snap, got) = device_tier.get(&write.id, now).expect("stored");
        assert_eq!(got, cov);
        let snap = snap.borrow();
        for region in 0..2 * DFLASH2_NUM_LAYERS {
            for slot in 0..DFLASH2_SLIDING_WINDOW {
                let at = region * DFLASH2_RING_KV_LAYER_BYTES + slot * row;
                let want = if covered.iter().any(|&(lo, hi)| (lo..hi).contains(&slot)) { 0x5a } else { 0 };
                assert!(
                    snap[at..at + row].iter().all(|b| *b == want),
                    "{cov:?}: region {region} slot {slot} should hold {want:#x}"
                );
            }
        }
    }
    // A ring covering the whole window is one plain copy.
    let plan = dflash2_ring_copy_plan(Dflash2Coverage { from: 0, end: 5000 });
    assert!(!plan.zero_first);
    assert_eq!(plan.copies.len(), 1);
    assert_eq!(plan.copies[0], 0..dflash2_ring_kv_bytes());
}

#[test]
fn wave5b_dflash2_ring_snapshots_restore_only_the_exact_token_prefix() {
    let now = std::time::Instant::now();
    let toks: Vec<i32> = (0..300).collect();
    let id = |t: &[i32]| dflash2_tool_bank_ring_id(t);
    let mut lru: Dflash2RingLru<u32> = Dflash2RingLru::new(2);
    let key_a = id(&toks[..100]);
    lru.insert(ring_entry(key_a.clone(), Dflash2Coverage { from: 0, end: 100 }, false, None), 7, now);
    assert_eq!(lru.get(&id(&toks[..100]), now).map(|(v, c)| (*v, c)), Some((7, Dflash2Coverage { from: 0, end: 100 })));
    // Same length, different tokens => miss.
    let mut other = toks[..100].to_vec();
    other[50] = -1;
    assert!(lru.get(&id(&other), now).is_none());
    // Different length => miss.
    assert!(lru.get(&id(&toks[..99]), now).is_none());
    // Capacity 2 evicts the least recently used entry.
    lru.insert(ring_entry(id(&toks[..200]), Dflash2Coverage { from: 0, end: 200 }, false, None), 8, now);
    let _ = lru.get(&key_a, now);
    lru.insert(ring_entry(id(&toks[..300]), Dflash2Coverage { from: 0, end: 300 }, false, None), 9, now);
    assert!(lru.get(&key_a, now).is_some());
    assert!(lru.get(&id(&toks[..200]), now).is_none());
    assert_eq!(lru.len(), 2);
    // Re-inserting a key replaces its payload without growing.
    lru.insert(ring_entry(key_a.clone(), Dflash2Coverage { from: 0, end: 100 }, false, None), 70, now);
    assert_eq!(lru.len(), 2);
    assert_eq!(lru.get(&key_a, now).map(|(v, _)| *v), Some(70));
    // A recycled payload is handed back on eviction so VRAM is reused, not reallocated.
    let mut lru1: Dflash2RingLru<u32> = Dflash2RingLru::new(1);
    assert!(lru1.insert(ring_entry(key_a.clone(), Dflash2Coverage::default(), false, None), 1, now).is_none());
    let evicted = lru1.insert(ring_entry(id(&toks[..5]), Dflash2Coverage::default(), false, None), 2, now);
    assert_eq!(evicted.map(|(e, v)| (e.id, v)), Some((key_a.clone(), 1)));
    // `take_for_overwrite` hands back the victim (with its own metadata) before the refill.
    assert_eq!(lru1.take_for_overwrite(&key_a, now).map(|(e, v)| (e.id, v)), Some((id(&toks[..5]), 2)));
    assert!(lru1.is_empty());
    assert!(lru1.take_for_overwrite(&key_a, now).is_none());
}

#[test]
fn wave6b_ring_snapshot_lru_keeps_three_l1_prefixes_next_to_thirteen_l2_sessions() {
    assert_eq!(DFLASH2_RING_SNAPSHOTS, 16);
    assert_eq!(DFLASH2_RING_SNAPSHOTS * dflash2_ring_kv_bytes(), 160 * 1024 * 1024);
    let now = std::time::Instant::now();
    let mut lru: Dflash2RingLru<u32> = Dflash2RingLru::new(DFLASH2_RING_SNAPSHOTS);
    let cov = Dflash2Coverage { from: 0, end: 10 };
    let l1: Vec<Vec<i32>> = (0..3).map(|t| vec![t, 1, 2]).collect();
    for (i, toks) in l1.iter().enumerate() {
        lru.insert(ring_entry(dflash2_tool_bank_ring_id(toks), cov, false, None), i as u32, now);
    }
    let contract = wave2a_contract(Some("t"), Some("run"), false, 300);
    for s in 0..13 {
        let id = dflash2_session_ring_id(&contract, &[100 + s, 7], &[], &[]).expect("id");
        lru.insert(ring_entry(id, cov, true, None), 10 + s as u32, now);
    }
    for toks in &l1 {
        assert!(lru.get(&dflash2_tool_bank_ring_id(toks), now).is_some(), "{toks:?} evicted");
    }
}

#[test]
fn wave7b_engram_prefetch_always_runs_on_network_filesystems() {
    assert!(should_prefetch_engram_tokens_on_fs(EngramCachePolicy::RetainInHostRam, true));
    assert!(!should_prefetch_engram_tokens_on_fs(EngramCachePolicy::RetainInHostRam, false));
    assert!(should_prefetch_engram_tokens_on_fs(EngramCachePolicy::TrimHostRss, false));
    assert!(should_prefetch_engram_tokens_on_fs(EngramCachePolicy::TrimHostRss, true));
    // Parallel per-token lookups only pay off on a cold network filesystem.
    assert!(should_parallelize_engram_lookups(true, 2));
    assert!(should_parallelize_engram_lookups(true, 8));
    assert!(!should_parallelize_engram_lookups(true, 1));
    assert!(!should_parallelize_engram_lookups(false, 8));
}

#[test]
fn wave1b_engram_lookups_skip_fuse_io_once_warmup_holds_the_table_in_ram() {
    let retain = EngramCachePolicy::RetainInHostRam;
    // Cold network filesystem: WILLNEED hints plus one thread per row overlap the faults.
    assert_eq!(engram_lookup_io(retain, true, false, 8), (true, true));
    // Warmup done: rows come from RAM, so no `posix_fadvise` and no thread spawns.
    assert_eq!(engram_lookup_io(retain, true, true, 8), (false, false));
    assert_eq!(engram_lookup_io(retain, true, true, 1024), (false, false));
    // Local storage never spawns; `TrimHostRss` keeps its WILLNEED path (no warmup runs).
    assert_eq!(engram_lookup_io(retain, false, false, 8), (false, false));
    let trim = EngramCachePolicy::TrimHostRss;
    assert_eq!(engram_lookup_io(trim, false, false, 8), (true, false));
    assert_eq!(engram_lookup_io(trim, true, false, 1), (true, false));
}

#[test]
fn wave8b_ngram_key_matches_the_engram_runtime_bit_for_bit() {
    let eos = qwen4_weights::ssd_engram_runtime::PLE_DEFAULT_EOS_TOKEN_ID;
    assert_eq!(normalized_ngram_key_v18(&[]), [eos, eos, eos]);
    assert_eq!(normalized_ngram_key_v18(&[7]), [eos, eos, 7]);
    assert_eq!(normalized_ngram_key_v18(&[6, 7]), [eos, 6, 7]);
    assert_eq!(normalized_ngram_key_v18(&[5, 6, 7]), [5, 6, 7]);
    assert_eq!(normalized_ngram_key_v18(&[1, 2, 5, 6, 7]), [5, 6, 7]);
    // EOS boundaries: `prev1 == eos` also masks `prev2`; `prev2 == eos` stays eos.
    assert_eq!(normalized_ngram_key_v18(&[5, eos, 7]), [eos, eos, 7]);
    assert_eq!(normalized_ngram_key_v18(&[eos, 6, 7]), [eos, 6, 7]);
    for h in [
        &[][..],
        &[3][..],
        &[3, 4][..],
        &[3, 4, 5][..],
        &[1, 2, 3, 4, 5][..],
        &[1, eos, 3][..],
        &[eos, 2, 3, 4][..],
        &[-1, 0, i32::MAX][..],
    ] {
        assert_eq!(normalized_ngram_key_v18(h), wave8b_reference_ngram_key(h, eos), "{h:?}");
    }
}

#[test]
fn wave8b_hot_engram_cache_hits_misses_rejects_collisions_and_overwrites() {
    let row = |v: u8| vec![v; 16];
    let mut c = HotEngramFp8Cache::new(4, 16);
    assert_eq!(c.capacity(), 4);
    assert_eq!(c.bytes(), 4 * 16);
    assert!(c.get([1, 2, 3]).is_none());
    c.insert([1, 2, 3], &row(9));
    assert_eq!(c.get([1, 2, 3]), Some(&row(9)[..]));
    // Overwrite in place.
    c.insert([1, 2, 3], &row(4));
    assert_eq!(c.get([1, 2, 3]), Some(&row(4)[..]));

    // Two keys sharing a slot: the tag check rejects the other key, the newest one wins.
    let a = [10, 20, 30];
    let idx = HotEngramFp8Cache::mix_key(a) & 3;
    let b = (0..10_000)
        .map(|i| [i, 20, 30])
        .find(|k| *k != a && HotEngramFp8Cache::mix_key(*k) & 3 == idx)
        .expect("collision in 4 slots");
    let mut c = HotEngramFp8Cache::new(4, 16);
    c.insert(a, &row(1));
    assert!(c.get(b).is_none(), "same slot, different tag");
    c.insert(b, &row(2));
    assert_eq!(c.get(b), Some(&row(2)[..]));
    assert!(c.get(a).is_none(), "evicted by the colliding key");

    // A zeroed key is not a hit just because the slot data is zero.
    let c = HotEngramFp8Cache::new(4, 16);
    assert!(c.get([0, 0, 0]).is_none());

    assert_eq!(HOT_ENGRAM_CACHE_SLOTS, 131_072);
    assert_eq!(HOT_ENGRAM_CACHE_SLOTS * qwen4_core::HIDDEN_SIZE, 256 * 1024 * 1024);
}

#[test]
fn wave8b_hot_engram_fill_copies_hits_and_returns_only_misses() {
    let mut c = HotEngramFp8Cache::new(1024, 4);
    let slot = |k| HotEngramFp8Cache::mix_key(k) & 1023;
    assert_ne!(slot([0, 0, 1]), slot([0, 0, 3]), "the two cached keys keep their own slots");
    c.insert([0, 0, 1], &[1, 1, 1, 1]);
    c.insert([0, 0, 3], &[3, 3, 3, 3]);
    let keys = [[0, 0, 1], [0, 0, 2], [0, 0, 3], [0, 0, 4]];
    let mut out = vec![0xEEu8; 4 * 4];
    let misses = fill_hits_from_hot_engram_cache(&c, &keys, &mut out);
    assert_eq!(misses, vec![(1, [0, 0, 2]), (3, [0, 0, 4])]);
    assert_eq!(&out[0..4], &[1, 1, 1, 1]);
    assert_eq!(&out[4..8], &[0xEE; 4], "misses are left for the lookup");
    assert_eq!(&out[8..12], &[3, 3, 3, 3]);
    // All warm: no misses.
    let misses = fill_hits_from_hot_engram_cache(&c, &keys[..1], &mut out);
    assert!(misses.is_empty());
}

#[test]
fn w6e_hot_engram_cache_on_network_fs_or_retain_in_host_ram_unless_overridden() {
    use EngramCachePolicy::*;
    assert!(should_alloc_hot_engram_cache(None, true, RetainInHostRam));
    assert!(should_alloc_hot_engram_cache(None, false, RetainInHostRam), "local SSD, RAM retained");
    assert!(should_alloc_hot_engram_cache(None, true, TrimHostRss), "network FS");
    assert!(!should_alloc_hot_engram_cache(None, false, TrimHostRss), "GB10 local NVMe");
    assert!(!should_alloc_hot_engram_cache(Some(false), true, RetainInHostRam), "env off");
    assert!(should_alloc_hot_engram_cache(Some(true), false, TrimHostRss), "env on");
}

#[test]
fn w6e_engram_fs_probe_path_follows_symlinked_model_views() {
    let root = wave2a_unique_dir("w6e-engram");
    let volume = root.join("volume");
    let view = root.join("view");
    std::fs::create_dir_all(&volume).unwrap();
    std::fs::create_dir_all(&view).unwrap();
    std::fs::write(volume.join("model-00007-of-00011.safetensors"), b"x").unwrap();
    std::fs::write(view.join("config.json"), b"{}").unwrap();
    std::os::unix::fs::symlink(
        volume.join("model-00007-of-00011.safetensors"),
        view.join("model-00007-of-00011.safetensors"),
    )
    .unwrap();
    let real = std::fs::canonicalize(volume.join("model-00007-of-00011.safetensors")).unwrap();
    assert_eq!(engram_fs_probe_path(&view), real);
    // No shard file: the canonical checkpoint directory.
    assert_eq!(engram_fs_probe_path(&volume.join("..").join("volume")), std::fs::canonicalize(&volume).unwrap().join("model-00007-of-00011.safetensors"));
    let empty = root.join("empty");
    std::fs::create_dir_all(&empty).unwrap();
    assert_eq!(engram_fs_probe_path(&empty), std::fs::canonicalize(&empty).unwrap());
    // Missing directory: the path as given.
    assert_eq!(engram_fs_probe_path(&root.join("missing")), root.join("missing"));
    std::fs::remove_dir_all(&root).unwrap();
}

#[test]
fn wave8b_knobs_parse_v18_and_engram_defaults() {
    let knobs = |vars: &'static [(&'static str, &'static str)]| {
        Wave8bKnobs::from_lookup(move |name| {
            vars.iter().find(|(k, _)| *k == name).map(|(_, v)| (*v).to_string())
        })
    };
    let none = knobs(&[]);
    assert!(!none.v18_lmhead_tc);
    assert!(none.v18_tc);
    assert_eq!(none.engram_ram_cache, None);
    assert_eq!(none.v17_tc_min_b, 5);
    assert!(knobs(&[("QWEN4_V18_LMHEAD_TC", "1")]).v18_lmhead_tc);
    assert!(!knobs(&[("QWEN4_V18_TC", "0")]).v18_tc);
    assert_eq!(knobs(&[("QWEN4_ENGRAM_RAM_CACHE", "off")]).engram_ram_cache, Some(false));
    assert_eq!(knobs(&[("QWEN4_ENGRAM_RAM_CACHE", "1")]).engram_ram_cache, Some(true));
    assert_eq!(knobs(&[("QWEN4_V17_TC_MIN_B", "3")]).v17_tc_min_b, 3);
    // Once background Engram warmup has populated Linux RAM, skip FUSE fadvise/thread spawns.
    assert!(need_network_engram_io(true, false));
    assert!(!need_network_engram_io(true, true));
    assert!(!need_network_engram_io(false, false));
    assert!(!need_network_engram_io(false, true));
}

#[test]
fn wave13_dflash2_fp8_cache_roundtrip_and_invalidation() {
    let dir = std::env::temp_dir().join(format!(
        "qwen4_wave13_df2_cache_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(DFLASH2_FP8_CACHE_FILENAME);
    let cfg = Dflash2Config {
        target_layer_ids: DFLASH2_TARGET_LAYER_IDS,
        mask_token_id: DFLASH2_MASK_TOKEN_ID,
        block_size: DFLASH2_BLOCK_SIZE,
        rms_norm_eps: 1e-6,
        rope_theta: 1e7,
    };
    let compact_bf16 = vec![0x3Cu8, 0x00, 0x3D, 0x11, 0x40, 0x22, 0x41, 0x33];
    let fp8_weights = vec![0x12u8, 0x34, 0x56, 0x78, 0x9A, 0xBC];
    let fp8_scales = vec![0.125f32, 0.25, 0.5];
    let fp = 0xDEAD_BEEF_CAFE_BABEu64;

    write_dflash2_fp8_cache(
        &path,
        fp,
        &cfg,
        &compact_bf16,
        &fp8_weights,
        &fp8_scales,
    )
    .expect("write cache");

    let hit = read_dflash2_fp8_cache(
        &path,
        fp,
        &cfg,
        compact_bf16.len(),
        fp8_weights.len(),
        fp8_scales.len(),
    )
    .expect("read valid cache")
    .expect("expected cache hit");
    assert_eq!(hit.compact_bf16, compact_bf16);
    assert_eq!(hit.fp8_weights, fp8_weights);
    assert_eq!(hit.fp8_scales, fp8_scales);

    // Wrong source fingerprint -> cache miss (not an error).
    assert!(
        read_dflash2_fp8_cache(
            &path,
            fp ^ 1,
            &cfg,
            compact_bf16.len(),
            fp8_weights.len(),
            fp8_scales.len(),
        )
        .expect("mismatch read")
        .is_none()
    );
    // Wrong expected weight size -> cache miss.
    assert!(
        read_dflash2_fp8_cache(
            &path,
            fp,
            &cfg,
            compact_bf16.len(),
            fp8_weights.len() + 1,
            fp8_scales.len(),
        )
        .expect("size mismatch read")
        .is_none()
    );
    // Truncated file -> cache miss.
    std::fs::write(&path, b"Q4DF2FP8short").unwrap();
    assert!(
        read_dflash2_fp8_cache(
            &path,
            fp,
            &cfg,
            compact_bf16.len(),
            fp8_weights.len(),
            fp8_scales.len(),
        )
        .expect("truncated read")
        .is_none()
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn wave13_background_session_saver_tagged_avoids_cross_run_stall() {
    use std::sync::mpsc;
    let mut saver: BackgroundSessionSaver<u32> = BackgroundSessionSaver::default();
    let (tx, rx) = mpsc::channel::<()>();
    let (done_tx, done_rx) = mpsc::channel::<()>();

    // "run-a" stays blocked until we release `tx`.
    let reclaimed = saver.spawn_tagged(Some("run-a".to_string()), move || {
        let _ = rx.recv();
        101
    });
    assert!(reclaimed.is_empty());

    // "run-b" finishes right away.
    let reclaimed = saver.spawn_tagged(Some("run-b".to_string()), move || {
        let _ = done_tx.send(());
        202
    });
    assert!(reclaimed.is_empty());
    done_rx.recv().unwrap();

    // Joining an unrelated run_id ("run-c") must NOT block on "run-a"!
    let t0 = std::time::Instant::now();
    let got_c = saver.join_for_run_id(Some("run-c"));
    assert!(t0.elapsed() < std::time::Duration::from_millis(200));
    // "run-b" was already finished and may be reclaimed opportunistically, never "run-a".
    assert!(!got_c.contains(&101));

    // Reclaim finished or wait for "run-a" after releasing it.
    tx.send(()).unwrap();
    let mut all = got_c;
    all.extend(saver.join_for_run_id(Some("run-a")));
    all.extend(saver.join_all());
    all.sort_unstable();
    assert_eq!(all, vec![101, 202]);
    assert!(!saver.is_pending());
}

#[test]
fn wave13_boot_stats_json_includes_dflash2_prepare_and_cache_hit() {
    let stats = BootStats {
        dflash2_load_ms: 22.5,
        dflash2_prepare_ms: 310.0,
        dflash2_fp8_cache_hit: true,
        ..BootStats::default()
    };
    let j = stats.to_json(None);
    assert_eq!(j["dflash2_load_ms"], 22.5);
    assert_eq!(j["dflash2_prepare_ms"], 310.0);
    assert_eq!(j["dflash2_fp8_cache_hit"], true);
}

#[test]
fn wave14_session_saver_allows_full_c16_burst_and_caps_idle_pinned_pool() {
    assert_eq!(SESSION_SAVER_MAX_INFLIGHT, qwen4_cache::paged_slot_pool::MAX_CONCURRENT_SLOTS);
    let mut pool: Vec<u32> = Vec::new();
    for i in 0..10u32 {
        push_pinned_buf_capped(&mut pool, i, SESSION_PINNED_POOL_MAX_IDLE);
    }
    assert_eq!(pool.len(), SESSION_PINNED_POOL_MAX_IDLE);
    assert_eq!(pool, vec![0, 1, 2, 3]);
}

#[test]
fn need_network_engram_io_truth_table() {
    assert!(need_network_engram_io(true, false));
    assert!(!need_network_engram_io(true, true));
    assert!(!need_network_engram_io(false, false));
    assert!(!need_network_engram_io(false, true));
}

#[test]
fn wave3c_shortlist_updates_batch_into_one_rebuild_and_engram_windows_keep_3_tokens() {
    let base: Vec<i32> = (0..10).collect();
    let mut batched = DynamicShortlistAppendix::new(&base);
    let mut serial = DynamicShortlistAppendix::new(&base);
    for slot in 0..4 {
        batched.register_slot(slot, &[100 + slot as i32]);
        serial.register_slot(slot, &[100 + slot as i32]);
    }
    assert!(batched.take_dirty() && serial.take_dirty());
    // One batch over every slot equals the per-slot updates and flags one upload.
    let accepted: Vec<Vec<i32>> = (0..4).map(|s| vec![200 + s, 300 + s, 5]).collect();
    batched.add_tokens_for_slots((0..4).map(|s| (s, accepted[s].as_slice())));
    for (s, toks) in accepted.iter().enumerate() {
        serial.add_tokens_for_slots([(s, toks.as_slice())]);
    }
    assert_eq!(batched.tokens(), serial.tokens());
    assert!(batched.take_dirty());
    assert!(!batched.take_dirty(), "one upload per round");
    // Next round's anchors are the last accepted tokens: nothing changes, nothing to upload.
    batched.add_tokens_for_slots((0..4).map(|s| (s, &accepted[s][1..2])));
    assert!(!batched.take_dirty());
    // A base-shortlist anchor never dirties the table either.
    batched.add_tokens_for_slots([(0, &[5][..])]);
    assert!(!batched.take_dirty());

    // Engram windows: last 3 history tokens (ending with the anchor) + drafts, per row.
    let long: Vec<i32> = (0..50_000).collect();
    let short = [7, 8];
    let histories: Vec<&[i32]> = vec![&long, &short];
    let drafts: Vec<i32> = (1000..1022).collect();
    let mut buf = Vec::new();
    let ranges = engram_verify_windows(&histories, &drafts, 12, &mut buf);
    assert_eq!(ranges.len(), 24);
    assert_eq!(buf.len(), 3 + 11 + 2 + 11, "never the whole 50K history");
    // Row 0 of slot 0 is the anchor; row j ends with draft j - 1.
    assert_eq!(&buf[ranges[0].clone()], &[49_997, 49_998, 49_999]);
    assert_eq!(&buf[ranges[3].clone()], &[49_997, 49_998, 49_999, 1000, 1001, 1002]);
    assert_eq!(&buf[ranges[12].clone()], &[7, 8]);
    assert_eq!(*buf[ranges[23].clone()].last().expect("row"), 1021);
    // The lookup only hashes the last 3 tokens, so each window matches the full history.
    for (ci, history) in histories.iter().enumerate() {
        for j in 0..12 {
            let full = [*history, &drafts[ci * 11..ci * 11 + j]].concat();
            let w = &buf[ranges[ci * 12 + j].clone()];
            let tail = |v: &[i32]| v[v.len().saturating_sub(3)..].to_vec();
            assert_eq!(tail(w), tail(&full), "slot {ci} row {j}");
        }
    }
}

#[test]
fn l1_cow_fresh_run_id_without_l2_checkpoint_is_eligible() {
    // Non-ZDR request with a run ID but no L2 checkpoint yet: the L1 prefix is shared.
    assert_eq!(l1_cow_prefix_tokens(Some(102_591), None, 110_000, false), Some(102_591));
    // A shallower L2 checkpoint (or a tie) loses to L1, so sharing still applies.
    assert_eq!(l1_cow_prefix_tokens(Some(4096), Some(2048), 8192, false), Some(4096));
    assert_eq!(l1_cow_prefix_tokens(Some(4096), Some(4096), 8192, false), Some(4096));
}

#[test]
fn l1_cow_skipped_when_longer_l2_checkpoint_hits_or_images_present() {
    assert_eq!(l1_cow_prefix_tokens(Some(4096), Some(6000), 8192, false), None);
    assert_eq!(l1_cow_prefix_tokens(Some(4096), None, 8192, true), None);
    assert_eq!(l1_cow_prefix_tokens(None, None, 8192, false), None);
    // A prefix must leave at least one prompt token to prefill.
    assert_eq!(l1_cow_prefix_tokens(Some(8192), None, 8192, false), None);
}

#[test]
fn l1_cow_zdr_request_writes_zero_session_bytes() {
    // ZDR never reaches the L2 store, so its L1 eligibility sees no checkpoint depth.
    let mut caches = wave2a_caches(None);
    let zdr = wave2a_contract(Some("tenant"), Some("run"), true, 3600);
    let tokens: Vec<i32> = (0..64).collect();
    assert!(!should_save_session_checkpoint(Some(&zdr)));
    let depth = caches
        .restore_checkpoint(&zdr, &tokens, &[], &[])
        .expect("lookup")
        .map(|hit| hit.depth);
    assert_eq!(depth, None);
    assert_eq!(l1_cow_prefix_tokens(Some(48), depth, 64, false), Some(48));
    assert_eq!(caches.checkpoint_count(), 0);
    assert_eq!(caches.checkpoint_ram_bytes(), 0);
    assert_eq!(caches.checkpoint_ssd_bytes(), 0);
}

#[test]
fn shared_prefix_peak_and_total_survive_slot_release() {
    use qwen4_cache::paged_slot_pool::SlotPriority;
    let mut s = wave2c_scheduler(8, 1024);
    let hint = L1PrefixHint { key: 0xC3, tokens: 64 };
    let a = s
        .admit_with_shared_prefix(1, SlotPriority::Interactive, 100, 8, Some(hint))
        .expect("admit a");
    assert!(s.pin_l1_prefix(a.slot, hint).expect("pin"));
    assert_eq!(s.shared_prefix_pages_saved_total(), 0, "first admission copies");
    let b = s
        .admit_with_shared_prefix(2, SlotPriority::Interactive, 90, 8, Some(hint))
        .expect("admit b");
    let c = s
        .admit_with_shared_prefix(3, SlotPriority::Interactive, 80, 8, Some(hint))
        .expect("admit c");
    assert_eq!(s.shared_prefix_pages_saved(), 8);
    for slot in [a.slot, b.slot, c.slot] {
        s.release(slot).expect("release");
    }
    assert_eq!(s.shared_prefix_pages_saved(), 0, "live gauge drops to zero");
    assert_eq!(s.shared_prefix_pages_saved_peak(), 8);
    assert_eq!(s.shared_prefix_pages_saved_total(), 8);
    let d = s
        .admit_with_shared_prefix(4, SlotPriority::Interactive, 70, 8, Some(hint))
        .expect("admit d");
    s.release(d.slot).expect("release d");
    assert_eq!(s.shared_prefix_pages_saved_peak(), 8);
    assert_eq!(s.shared_prefix_pages_saved_total(), 12);
}

#[test]
fn wave3c_l1_prefix_alignment_and_pad_hint() {
    assert!(!l1_prefix_is_page_aligned(0));
    assert!(l1_prefix_is_page_aligned(16));
    assert!(l1_prefix_is_page_aligned(4096));
    assert!(!l1_prefix_is_page_aligned(4100));
    assert_eq!(pad_l1_prompt_hint(4096), 0);
    assert_eq!(pad_l1_prompt_hint(4100), 12);
    assert_eq!(pad_l1_prompt_hint(1), 15);
}

#[test]
fn wave3c_scheduler_shares_pinned_l1_prefix_pages_aligned_and_unaligned() {
    use qwen4_cache::paged_slot_pool::SlotPriority;
    let mut s = wave2c_scheduler(8, 1024);
    let aligned = L1PrefixHint { key: 0xA1, tokens: 64 };
    // First request: nothing pinned yet, so private pages; then its prefix gets pinned.
    let a = s
        .admit_with_shared_prefix(1, SlotPriority::Interactive, 100, 8, Some(aligned))
        .expect("admit a");
    assert_eq!((a.shared_rows, a.boundary_copy), (0, None));
    assert!(s.pin_l1_prefix(a.slot, aligned).expect("pin"));
    assert!(!s.pin_l1_prefix(a.slot, aligned).expect("pin twice"), "already pinned");
    let a_pages = s.slot_state(a.slot).expect("a").page_table.clone();
    // Second request: 16-token aligned zero-copy admission over all 4 prefix pages.
    let b = s
        .admit_with_shared_prefix(2, SlotPriority::Interactive, 90, 8, Some(aligned))
        .expect("admit b");
    assert_eq!((b.shared_rows, b.boundary_copy), (64, None));
    let b_pages = s.slot_state(b.slot).expect("b").page_table.clone();
    assert_eq!(b_pages.len(), 90usize.div_ceil(16));
    assert_eq!(b_pages[..4], a_pages[..4]);
    assert!(b_pages[4..].iter().all(|p| !a_pages.contains(p)));
    assert_eq!(s.shared_prefix_pages_saved(), 4);

    // Unaligned 70-token prefix: 4 shared pages + one private tail page with a 6-row copy.
    let unaligned = L1PrefixHint { key: 0xB2, tokens: 70 };
    let c = s
        .admit_with_shared_prefix(3, SlotPriority::Interactive, 120, 8, Some(unaligned))
        .expect("admit c");
    assert!(s.pin_l1_prefix(c.slot, unaligned).expect("pin unaligned"));
    let c_pages = s.slot_state(c.slot).expect("c").page_table.clone();
    let d = s
        .admit_with_shared_prefix(4, SlotPriority::Interactive, 75, 8, Some(unaligned))
        .expect("admit d");
    assert_eq!(d.shared_rows, 64);
    let copy = d.boundary_copy.expect("tail copy");
    assert_eq!((copy.src_page, copy.copy_tokens), (c_pages[4], 6));
    let d_pages = s.slot_state(d.slot).expect("d").page_table.clone();
    assert_eq!(d_pages[..4], c_pages[..4]);
    assert_eq!(d_pages[4], copy.dst_page);
    assert_ne!(d_pages[4], c_pages[4]);
    assert_eq!(s.shared_prefix_pages_saved(), 8);

    // A prefix longer than the prompt or a different snapshot length is never shared.
    let e = s
        .admit_with_shared_prefix(5, SlotPriority::Interactive, 40, 8, Some(aligned))
        .expect("admit e");
    assert_eq!(e.shared_rows, 0);
    let f = s
        .admit_with_shared_prefix(6, SlotPriority::Interactive, 100, 8, Some(L1PrefixHint { key: 0xA1, tokens: 48 }))
        .expect("admit f");
    assert_eq!(f.shared_rows, 0);

    // Releasing every slot keeps only the pinned pages; eviction returns them all.
    for slot in [a.slot, b.slot, c.slot, d.slot, e.slot, f.slot] {
        s.release(slot).expect("release");
    }
    assert_eq!(s.telemetry().kv_pages_used, 4 + 5, "pins hold 4 + ceil(70 / 16) pages");
    assert!(s.evict_lru_shared_prefix() && s.evict_lru_shared_prefix());
    assert!(!s.evict_lru_shared_prefix());
    assert_eq!(s.telemetry().kv_pages_used, 0);
}

#[test]
fn wave3c_driver_shares_l1_prefix_pages_and_interleaves_short_prompts() {
    let log = Wave2cLogRef::default();
    let mut be = Wave2cBackend::new();
    let hint = L1PrefixHint { key: 0x7001, tokens: 32 };
    for id in 1..=6u64 {
        be.l1_hints.insert(id, hint);
    }
    let mut sched = wave2c_scheduler(8, 4096);
    // Two jobs start; four short ones arrive while they decode.
    let jobs = vec![wave2c_job(1, 40, 6, None, None, &log), wave2c_job(2, 40, 6, None, None, &log)];
    let mut arrivals: Vec<_> = (3..=6u64).rev().map(|id| wave2c_job(id, 40, 4, None, None, &log)).collect();
    run_concurrent_batch_with(&mut be, Some(&mut sched), jobs, || arrivals.pop());

    assert!(be.single.is_empty());
    for id in 1..=6u64 {
        assert!(wave2c_done(&log, id).completion_tokens > 0, "job {id} finished");
    }
    // Job 1 pinned the prefix; every later job aliased its 2 pages.
    assert_eq!(be.prefills.len(), 6);
    assert_eq!(be.prefill_shared[0], (1, 0));
    assert!(be.prefill_shared[1..].iter().all(|&(_, rows)| rows == 32), "{:?}", be.prefill_shared);
    assert!(sched.interleaved_prefill_admissions() >= 1, "arrivals were admitted mid-decode");
    // Only the pin outlives the requests, and eviction frees it.
    assert_eq!(sched.telemetry().kv_pages_used, 2);
    assert!(sched.evict_lru_shared_prefix());
    assert!(!sched.evict_lru_shared_prefix());
    assert_eq!(sched.telemetry().kv_pages_used, 0);
}

#[test]
fn wave3c_shared_prefix_rows_are_never_copied_and_the_key_tracks_the_snapshot() {
    let pt = [7u32, 3, 9, 4];
    let all = kv_page_copy_plan(&pt, 60);
    assert_eq!(kv_page_copy_plan_after_shared(&pt, 60, 0), all);
    // Two whole shared pages: only the private pages 9 and 4 are written.
    let tail = kv_page_copy_plan_after_shared(&pt, 60, 32);
    assert_eq!(
        tail,
        vec![
            KvPageCopy { src_row: 32, dst_row: 9 * 16, rows: 16 },
            KvPageCopy { src_row: 48, dst_row: 4 * 16, rows: 12 },
        ]
    );
    assert!(kv_page_copy_plan_after_shared(&pt, 60, 64).is_empty());

    use qwen4_cache::SectionSpan;
    let mut hdr = qwen4_cache::StateSnapshotHeader {
        version: 1,
        tool_id: "grep".into(),
        release: "r1".into(),
        prompt_hash_fnv1a64: 11,
        weights_fingerprint: 0,
        prompt_token_len: 40,
        next_rope_pos: 40,
        kv_dtype: KvCacheDType::FP8E4M3,
        num_full_layers: 10,
        has_mtp_kv: false,
        num_linear_layers: 30,
        has_ple_conv: false,
        full_k_bytes: SectionSpan::default(),
        full_v_bytes: SectionSpan::default(),
        mtp_k_bytes: SectionSpan::default(),
        mtp_v_bytes: SectionSpan::default(),
        mtp_last_hc_bytes: SectionSpan::default(),
        ssm_bytes: SectionSpan::default(),
        conv_bytes: SectionSpan::default(),
        ple_conv_bytes: SectionSpan::default(),
        prompt_tokens_bytes: SectionSpan::default(),
        payload_checksum_fnv1a64: 22,
        payload_checksum_crc32c: None,
        qsa_pooled_k_bytes: SectionSpan::default(),
        qsa_valid_len: 0,
    };
    let key = l1_prefix_key(&hdr);
    assert_eq!(key, l1_prefix_key(&hdr.clone()));
    hdr.payload_checksum_fnv1a64 = 23;
    assert_ne!(key, l1_prefix_key(&hdr));
    hdr.payload_checksum_fnv1a64 = 22;
    hdr.release = "r2".into();
    assert_ne!(key, l1_prefix_key(&hdr));
}

#[test]
fn agent4a3_spec_graph_cache_warms_then_captures_then_replays_and_stays_bounded() {
    let mut cache: SpecGraphCache<u32> = SpecGraphCache::default();
    let key = concurrent_spec_graph_key(8, 8, true, false, 1);
    let on = |cache: &mut SpecGraphCache<u32>, key| cache.action(key, true, true, false);
    assert_eq!(on(&mut cache, key), SpecGraphAction::Eager, "1st round warms plans eagerly");
    assert_eq!(on(&mut cache, key), SpecGraphAction::Capture, "2nd round captures");
    cache.insert(key, 7);
    assert_eq!(on(&mut cache, key), SpecGraphAction::Replay);
    assert_eq!(cache.get(key), Some(&7));
    // Profiling and disabled rounds bypass a captured graph.
    assert_eq!(cache.action(key, true, true, true), SpecGraphAction::Eager);
    assert_eq!(cache.action(key, false, true, false), SpecGraphAction::Eager);
    assert_eq!(cache.action(key, true, false, false), SpecGraphAction::Eager);
    // A failed capture keeps that key eager for good.
    let bad = concurrent_spec_graph_key(16, 12, true, false, 1);
    assert_eq!(on(&mut cache, bad), SpecGraphAction::Eager);
    assert_eq!(on(&mut cache, bad), SpecGraphAction::Capture);
    cache.mark_failed(bad);
    assert_eq!(on(&mut cache, bad), SpecGraphAction::Eager);
    assert_eq!(on(&mut cache, bad), SpecGraphAction::Eager);
    // Bounded: the least recently replayed key is evicted past the cap.
    for c in 2..2 + CONCURRENT_SPEC_GRAPH_CACHE_MAX {
        let k2 = concurrent_spec_graph_key(c, 12, false, false, 1);
        cache.insert(k2, c as u32);
        assert!(cache.len() <= CONCURRENT_SPEC_GRAPH_CACHE_MAX);
        // Keep `key` hot.
        assert_eq!(on(&mut cache, key), SpecGraphAction::Replay);
    }
    assert_eq!(cache.len(), CONCURRENT_SPEC_GRAPH_CACHE_MAX);
    assert_eq!(cache.get(key), Some(&7), "hot key survives");
    assert_eq!(cache.get(concurrent_spec_graph_key(2, 12, false, false, 1)), None, "LRU evicted");
}

#[test]
fn agent4a3_verify_plan_overlaps_engram_upload_with_layer0() {
    use SpecVerifyStage as S;
    let pos = |plan: &[S], s: S| plan.iter().position(|&x| x == s);
    let overlap = concurrent_spec_verify_plan(true, true);
    assert_eq!(
        overlap,
        vec![
            S::RecordBeforeVerify,
            S::VerifyLayer0,
            S::EngramUploadSide,
            S::WaitEngram,
            S::VerifyRest,
            S::RecordAfterForward,
            S::LmHeadVerify,
            S::RecordAfterLmhead,
            S::Rollback,
            S::RecordAfterRollback,
        ]
    );
    // No second stream: the upload stays on the main stream, still after Layer 0 (which never
    // reads the Engram rows) and before the PLE that does.
    let sync = concurrent_spec_verify_plan(true, false);
    assert!(pos(&sync, S::VerifyLayer0) < pos(&sync, S::EngramUploadMain));
    assert!(pos(&sync, S::EngramUploadMain) < pos(&sync, S::VerifyRest));
    assert_eq!(pos(&sync, S::WaitEngram), None);
    assert_eq!(pos(&sync, S::EngramUploadSide), None);
    // No PLE: no Engram work at all.
    for side in [true, false] {
        let plan = concurrent_spec_verify_plan(false, side);
        assert!(!plan.iter().any(|s| matches!(s, S::EngramUploadMain | S::EngramUploadSide | S::WaitEngram)));
        assert_eq!(plan.len(), 8);
    }
    // Every graphed stage sits between the GPU timing events that bracket it.
    for plan in [overlap, sync] {
        assert!(pos(&plan, S::RecordBeforeVerify) < pos(&plan, S::VerifyLayer0));
        assert!(pos(&plan, S::VerifyRest) < pos(&plan, S::RecordAfterForward));
        assert!(pos(&plan, S::RecordAfterForward) < pos(&plan, S::LmHeadVerify));
        assert!(pos(&plan, S::LmHeadVerify) < pos(&plan, S::RecordAfterLmhead));
        assert!(pos(&plan, S::RecordAfterLmhead) < pos(&plan, S::Rollback));
        assert!(pos(&plan, S::Rollback) < pos(&plan, S::RecordAfterRollback));
    }
    assert_eq!(SpecVerifyStage::VerifyLayer0.graph_stage(), Some(0));
    assert_eq!(SpecVerifyStage::VerifyRest.graph_stage(), Some(1));
    assert_eq!(SpecVerifyStage::LmHeadVerify.graph_stage(), Some(2));
    assert_eq!(SpecVerifyStage::Rollback.graph_stage(), Some(3));
    assert_eq!(SpecVerifyStage::WaitEngram.graph_stage(), None);
}

#[test]
fn agent4a3_engram_rows_buffer_is_disjoint_from_layer0_inputs() {
    let src = super::GPU_ENGINE_PROD_SRC;
    let body = |name: &str| -> &str {
        // The definition: the first match preceded only by indentation / visibility modifier.
        let (start, line) = src
            .match_indices(name)
            .map(|(i, _)| (i, src[..i].rfind('\n').map_or(0, |n| n + 1)))
            .find(|&(i, line)| {
                let pre = src[line..i].trim_start();
                pre.is_empty() || pre == "pub(in crate::gpu_engine) "
            })
            .unwrap_or_else(|| panic!("missing {name}"));
        let indent_len = src[line..start].len() - src[line..start].trim_start().len();
        let end = format!("\n{}}}\n", &src[line..line + indent_len]);
        let rest = &src[start..];
        &rest[..rest.find(end.as_str()).expect("fn end")]
    };
    // The only reader of the F32 Engram rows is the PLE projection.
    let reader = ["s.ple_engram", "_in.device_ptr()"].concat();
    assert_eq!(src.matches(reader.as_str()).count(), 1);
    assert!(body("fn launch_ple_projections(").contains(reader.as_str()));
    // Layer dispatch and the verify's embed + Layer-0 stage never touch Engram or PLE.
    let engram = ["ple_", "engram"].concat();
    let ple = ["launch_ple", "_projections"].concat();
    for f in ["fn dispatch_layer(", "fn launch_spec_verify_layer0("] {
        let b = body(f);
        assert!(!b.contains(engram.as_str()), "{f} reads Engram rows");
        assert!(!b.contains(ple.as_str()), "{f} runs the PLE");
    }
    assert!(body("fn launch_spec_verify_rest(").contains(ple.as_str()));
    // The upload writes only the Engram buffers.
    let up = body("fn upload_engram_rows_on_stream(");
    assert!(up.contains("ple_engram_fp8") && up.contains("ple_engram_in"));
    assert!(!up.contains("hc_streams") && !up.contains("qkv_buf") && !up.contains("d_tokens"));
}

#[test]
fn l1_prefix_sharing_only_checks_the_prefix_for_images() {
    let pad = 151_655;
    let prompt = [1, 2, 3, 4, pad, pad, 9];
    assert!(l1_prefix_is_text_only(&prompt, 4, pad), "image after the L1 prefix still shares");
    assert!(!l1_prefix_is_text_only(&prompt, 5, pad));
    assert!(l1_prefix_is_text_only(&prompt, 0, pad));
    assert!(!l1_prefix_is_text_only(&prompt, 99, pad), "clamped to the prompt");
}

#[test]
fn w6e_mrope_next_pos_of_a_checkpoint_prefix_ignores_the_rows_behind_it() {
    // Text rows 0..3, a 2x2 image at t = 3 (h / w up to 4), text resumes at 5.
    let t = [0, 1, 2, 3, 3, 3, 3, 5, 6];
    let h = [0, 1, 2, 3, 3, 4, 4, 5, 6];
    let w = [0, 1, 2, 3, 4, 3, 4, 5, 6];
    assert_eq!(mrope_next_pos(&t, &h, &w), 7);
    assert_eq!(mrope_next_pos(&t[..7], &h[..7], &w[..7]), 5);
    assert_eq!(mrope_next_pos(&[], &[], &[]), 0);
}

#[test]
fn w6e_safe_session_checkpoint_depth_ends_at_the_last_turn_boundary() {
    use crate::qwen4_tokenizer::IM_END_ID;
    let user1: Vec<i32> = (5_000..5_100).collect();
    let user2: Vec<i32> = (6_000..6_020).collect();
    // `enable_thinking: false` multi-turn: turn 1 seals before its generation cue, and turn
    // 2 (which renders turn 1's reply without the cue's think block) shares every token of
    // that checkpoint.
    let t1 = w6e_chat(true, &[("user", &user1)]);
    let d1 = safe_session_checkpoint_depth(&t1).expect("turn boundary");
    assert_eq!(t1[d1 - 1], IM_END_ID);
    assert_eq!(t1.len() - d1, 8, "newline + `<|im_start|>assistant\n<think>\n\n</think>\n`");
    let t2 = w6e_chat(true, &[("user", &user1), ("assistant", &[7_000]), ("user", &user2)]);
    assert_eq!(&t2[..d1], &t1[..d1], "turn 2 extends turn 1's checkpoint");
    let full_len_shared = t1.iter().zip(&t2).take_while(|(a, b)| a == b).count();
    assert!(full_len_shared < t1.len(), "a full-prompt checkpoint would miss");
    let d2 = safe_session_checkpoint_depth(&t2).unwrap();
    assert!(d2 > d1 && t2[d2 - 1] == IM_END_ID);
    // Thinking on: same boundary rule, the cue is one token shorter.
    let t1_on = w6e_chat(false, &[("user", &user1)]);
    let d1_on = safe_session_checkpoint_depth(&t1_on).unwrap();
    assert_eq!(t1_on.len() - d1_on, 5);
    let t2_on = w6e_chat(false, &[("user", &user1), ("assistant", &[7_000]), ("user", &user2)]);
    assert_eq!(&t2_on[..d1_on], &t1_on[..d1_on]);
    // `reasoning_effort` flips change only what follows the boundary when the system turn
    // is the same (`enable_thinking: false` and `reasoning_effort: "none"` both render
    // effort off), so the cue difference never breaks the hit.
    assert_eq!(&t1[..d1], &w6e_chat(true, &[("user", &user1)])[..d1]);
    // A `low` <-> `none` flip rewrites the system turn ("Reasoning effort is set to ..."),
    // so the two prompts diverge before any turn boundary: no checkpoint depth can hit.
    let diverge = t1.iter().zip(&t1_on).take_while(|(a, b)| a == b).count();
    assert!(diverge < d1.min(d1_on));
    // `None`: no `<|im_end|>`, a boundary at the very end, or a checkpoint too short.
    assert_eq!(safe_session_checkpoint_depth(&[1, 2, 3]), None);
    assert_eq!(safe_session_checkpoint_depth(&t1[..d1]), None);
    let short = [1, IM_END_ID, 198, 5];
    assert_eq!(safe_session_checkpoint_depth(&short), None);
    assert!(MIN_SESSION_CHECKPOINT_TOKENS > short.len());
}

#[test]
fn e3_released_slots_are_scrubbed_before_their_pages_return_with_the_zdr_flag() {
    let log = Wave2cLogRef::default();
    let mut be = e3_backend();
    let mut sched = wave2c_scheduler(4, 4096);
    // `wave2c_job` with a priority builds a ZDR contract.
    let jobs = vec![
        wave2c_job(1, 20, 5, Some(crate::tool_routing::RequestPriority::Interactive), None, &log),
        wave2c_job(2, 40, 5, None, None, &log),
    ];
    run_concurrent_batch_with(&mut be, Some(&mut sched), jobs, || None);
    assert_eq!(be.scrubs.len(), 2);
    let zdr: Vec<bool> = be.scrubs.iter().map(|s| s.2).collect();
    assert!(zdr.contains(&true) && zdr.contains(&false));
    for (_, pages, _) in &be.scrubs {
        assert!(!pages.is_empty(), "every private page is scrubbed");
    }
    // 20 + 5 rows -> 2 pages, 40 + 5 -> 3 pages (tok0 + 4 decoded each).
    let mut counts: Vec<usize> = be.scrubs.iter().map(|s| s.1.len()).collect();
    counts.sort_unstable();
    assert_eq!(counts, vec![2, 3]);
    assert_eq!(sched.telemetry().kv_pages_used, 0);
}

#[test]
fn t3a_yielded_zdr_job_scrubs_the_global_copy_on_handoff_and_on_failure() {
    use crate::tool_routing::RequestPriority::Interactive;
    for fail_handoff in [false, true] {
        let log = Wave2cLogRef::default();
        let mut be = e3_backend();
        be.fail_handoff = fail_handoff;
        let mut sched = wave2c_scheduler(4, 4096);
        // The arrival is not ZDR, so every global scrub belongs to the yielding ZDR job.
        let mut arrival = Some(wave2c_job(2, 30, 6, None, None, &log));
        let mut polls = 0;
        run_concurrent_batch_with(&mut be, Some(&mut sched), vec![wave2c_job(1, 20, 12, Some(Interactive), None, &log)], || {
            polls += 1;
            if polls == 2 { arrival.take() } else { None }
        });
        assert_eq!(be.yields, vec![(1, 2)]);
        assert_eq!(be.global_scrubs, 1, "fail_handoff={fail_handoff}: the yielded ZDR state stayed in the global copy");
        assert_eq!(sched.telemetry().kv_pages_used, 0);
    }
}

#[test]
fn t3a_zdr_completion_scrubs_each_slot_and_each_global_copy() {
    use crate::tool_routing::RequestPriority::Interactive;
    let log = Wave2cLogRef::default();
    let mut be = T3aScrubBackend::new();
    let mut sched = wave2c_scheduler(4, 4096);
    let jobs = vec![
        wave2c_job(1, 20, 3, Some(Interactive), None, &log),
        wave2c_job(2, 20, 3, Some(Interactive), None, &log),
    ];
    run_concurrent_batch_with(&mut be, Some(&mut sched), jobs, || None);
    assert_eq!(be.slot_scrubs.len(), 2);
    assert!(be.slot_scrubs.iter().all(|s| s.2));
    assert_eq!((t3a_count(&be.global_scrubs, 1), t3a_count(&be.global_scrubs, 2)), (1, 1));
    be.assert_no_protected_global();
}

#[test]
fn t3a_promoted_zdr_straggler_scrubs_slot_and_global_on_every_exit() {
    use crate::tool_routing::RequestPriority::Interactive;
    // Completion on the promoted path.
    let log = Wave2cLogRef::default();
    let mut be = T3aScrubBackend::new();
    be.promo = Some(T3aPromo::Finish);
    let mut sched = wave2c_scheduler(16, 4096);
    let jobs = vec![
        wave2c_job(1, 16, 3, Some(Interactive), None, &log),
        wave2c_job(2, 16, 20, Some(Interactive), None, &log),
    ];
    run_concurrent_batch_with(&mut be, Some(&mut sched), jobs, || None);
    assert_eq!(be.promotions, 1);
    assert_eq!(wave2c_done(&log, 2).completion_tokens, 20);
    assert_eq!(be.slot_scrubs.len(), 2, "both slots scrubbed");
    assert_eq!(t3a_count(&be.global_scrubs, 2), 2, "prefill and promotion copies both scrubbed");
    be.assert_no_protected_global();
    assert_eq!(sched.telemetry().kv_pages_used, 0);

    // Preemption back to the slot, then a second promotion to completion.
    let log = Wave2cLogRef::default();
    let mut be = T3aScrubBackend::new();
    be.promo = Some(T3aPromo::PreemptAfter(3));
    let mut sched = wave2c_scheduler(16, 4096);
    let jobs = vec![
        wave2c_job(1, 16, 2, Some(Interactive), None, &log),
        wave2c_job(2, 16, 25, Some(Interactive), None, &log),
    ];
    let mut late = Some(wave2c_job(3, 16, 4, Some(Interactive), None, &log));
    let mut poll = 0usize;
    run_concurrent_batch_with(&mut be, Some(&mut sched), jobs, || {
        poll += 1;
        if poll == 3 { late.take() } else { None }
    });
    assert_eq!(be.preemptions, 1);
    assert!(be.promotions >= 2);
    assert_eq!(wave2c_done(&log, 2).completion_tokens, 25);
    assert_eq!(wave2c_done(&log, 3).completion_tokens, 4);
    assert_eq!(
        t3a_count(&be.global_scrubs, 2),
        1 + be.promotions,
        "the preempted promotion's global copy was not scrubbed"
    );
    assert_eq!(be.slot_scrubs.len(), 3);
    be.assert_no_protected_global();

    // A failed copy onto the global buffers.
    let log = Wave2cLogRef::default();
    let mut be = T3aScrubBackend::new();
    be.promo = Some(T3aPromo::FailCopy);
    let mut sched = wave2c_scheduler(16, 4096);
    let jobs = vec![
        wave2c_job(1, 16, 2, Some(Interactive), None, &log),
        wave2c_job(2, 16, 20, Some(Interactive), None, &log),
    ];
    run_concurrent_batch_with(&mut be, Some(&mut sched), jobs, || None);
    assert_eq!(be.promotions, 1);
    assert!(log.lock().unwrap().done.iter().any(|(j, r)| *j == 2 && r.is_err()));
    assert_eq!(be.slot_scrubs.len(), 2);
    assert_eq!(t3a_count(&be.global_scrubs, 2), 2, "the failed promotion's global copy was not scrubbed");
    be.assert_no_protected_global();
    assert_eq!(sched.telemetry().kv_pages_used, 0);
}

#[test]
fn t3a_scrub_all_setting_scrubs_global_copies_of_ordinary_requests() {
    for scrub_all in [true, false] {
        let log = Wave2cLogRef::default();
        let mut be = T3aScrubBackend::new();
        be.scrub_all = scrub_all;
        be.promo = Some(T3aPromo::Finish);
        let mut sched = wave2c_scheduler(16, 4096);
        // Not ZDR: only the administrator's setting asks for scrubs.
        let jobs = vec![wave2c_job(1, 16, 3, None, None, &log), wave2c_job(2, 16, 20, None, None, &log)];
        run_concurrent_batch_with(&mut be, Some(&mut sched), jobs, || None);
        assert_eq!(be.promotions, 1);
        if scrub_all {
            assert_eq!(t3a_count(&be.global_scrubs, 1), 1);
            assert_eq!(t3a_count(&be.global_scrubs, 2), 2, "prefill and promoted copies");
            be.assert_no_protected_global();
        } else {
            assert!(be.global_scrubs.is_empty(), "ordinary requests keep their state for reuse");
        }
        assert_eq!(be.slot_scrubs.len(), 2, "slot scrubs are always offered, with the ZDR flag");
        assert!(be.slot_scrubs.iter().all(|s| !s.2));
    }
}

#[test]
fn t3a_chunked_prefill_scrubs_the_global_copy_when_it_finishes_or_fails() {
    use crate::tool_routing::RequestPriority::Background;
    for fail_chunk in [false, true] {
        let log = Wave2cLogRef::default();
        let mut be = T3aScrubBackend::new();
        be.chunked = true;
        be.fail_chunk = fail_chunk;
        let mut sched = wave2c_scheduler(4, 1024);
        let jobs = vec![wave2c_job(1, 4096, 2, Some(Background), None, &log)];
        run_concurrent_batch_with(&mut be, Some(&mut sched), jobs, || None);
        assert_eq!(log.lock().unwrap().done[0].1.is_err(), fail_chunk);
        assert_eq!(be.global_scrubs, [1], "fail_chunk={fail_chunk}: the chunked global copy was not scrubbed");
        assert_eq!(be.slot_scrubs.len(), 1);
        be.assert_no_protected_global();
        assert_eq!(sched.telemetry().kv_pages_used, 0);
    }
}

#[test]
fn e3_vram_scrub_policy_and_page_runs() {
    assert!(should_scrub_slot_vram(true, false));
    assert!(should_scrub_slot_vram(false, true));
    assert!(!should_scrub_slot_vram(false, false));
    assert!(parse_scrub_vram_env(Some("1")));
    assert!(parse_scrub_vram_env(Some("true")));
    assert!(!parse_scrub_vram_env(Some("0")));
    assert!(!parse_scrub_vram_env(None));
    assert_eq!(coalesce_page_runs(&[4, 5, 6, 9, 10, 2]), vec![(4, 3), (9, 2), (2, 1)]);
    assert!(coalesce_page_runs(&[]).is_empty());
}

#[test]
fn e3_final_turn_and_no_cache_write_requests_save_no_l2_checkpoint() {
    let ok = wave2a_contract(Some("t"), Some("r"), false, 300);
    assert!(should_save_session_checkpoint(Some(&ok)));
    let privacy = |cache_write: bool, final_turn: bool| crate::tool_routing::PrivacyPolicy {
        zdr: false,
        cache_ttl_secs: 300,
        cache_write,
        final_turn,
        priority: None,
        cache_key: None,
        cache_key_rejected: false,
        cache_turn: None,
    };
    assert!(should_save_session_checkpoint_with_privacy(Some(&ok), Some(&privacy(true, false))));
    assert!(should_save_session_checkpoint_with_privacy(Some(&ok), None));
    // `doc-summary`, `tool-faq`, `tool-eval` final turns: 0 checkpoints.
    assert!(!should_save_session_checkpoint_with_privacy(Some(&ok), Some(&privacy(true, true))));
    assert!(!should_save_session_checkpoint_with_privacy(Some(&ok), Some(&privacy(false, false))));
    let zdr = wave2a_contract(Some("t"), Some("r"), true, 300);
    assert!(!should_save_session_checkpoint_with_privacy(Some(&zdr), Some(&privacy(true, false))));
}

#[test]
fn track_g_blind_l2_seal_open_round_trip_and_fail_closed() {
    use qwen4_cache::{BlindCacheError, SealOutcome};
    let blind = EngineBlindCache::new(1 << 20, 0xfeed, Arc::default());
    let contract = wave2a_contract(Some("tenant-a"), Some("run-1"), false, 300);
    let (key_a, key_b) = (track_g_key(0x11), track_g_key(0x22));
    let tokens: Vec<i32> = (0..24).map(|t| t * 3 + 1).collect();
    let state = track_g_state(&tokens);
    let payload = encode_session_payload(&state);

    let sealed = blind
        .seal_checkpoint(&key_a, &contract, Some(1), track_g_prefix(&tokens, &[]), &payload, TRACK_G_T0)
        .expect("seal");
    assert!(matches!(sealed, SealOutcome::Sealed { .. }), "{sealed:?}");
    let stats = blind.stats();
    assert_eq!((stats.active_runs, stats.seals, stats.hits), (1, 1, 0));
    assert!(stats.bytes >= payload.len(), "only ciphertext + tags are counted");

    // The next turn extends the prompt; the checkpoint covers its first 24 tokens.
    let mut next_turn = tokens.clone();
    next_turn.extend([900, 901, 902]);
    let opened = blind
        .open_checkpoint(&key_a, &contract, Some(2), track_g_prefix(&next_turn, &[]), TRACK_G_T0 + 1)
        .expect("matching key opens");
    assert_eq!(opened, state);
    assert_eq!(blind.stats().hits, 1);

    // Wrong key, another tenant, and an edited prefix all fail closed with no bytes.
    assert_eq!(
        blind
            .open_checkpoint(&key_b, &contract, Some(2), track_g_prefix(&next_turn, &[]), TRACK_G_T0 + 1)
            .unwrap_err(),
        BlindCacheError::WrongKey
    );
    // Another tenant's run of the same name is a separate run, which it does not have.
    let other_tenant = wave2a_contract(Some("tenant-b"), Some("run-1"), false, 300);
    assert_eq!(
        blind
            .open_checkpoint(&key_a, &other_tenant, Some(2), track_g_prefix(&next_turn, &[]), TRACK_G_T0 + 1)
            .unwrap_err(),
        BlindCacheError::NotFound
    );
    let mut edited = next_turn.clone();
    edited[0] += 1;
    assert_eq!(
        blind
            .open_checkpoint(&key_a, &contract, Some(2), track_g_prefix(&edited, &[]), TRACK_G_T0 + 1)
            .unwrap_err(),
        BlindCacheError::NotFound
    );
    assert_eq!(blind.stats().hits, 1);

    // Another tenant cannot delete the run; its owner shreds it at once.
    assert!(!blind.delete_run("tenant-b", "run-1"));
    assert!(blind.delete_run("tenant-a", "run-1"));
    let stats = blind.stats();
    assert_eq!((stats.active_runs, stats.bytes, stats.deletes), (0, 0, 1));
    assert_eq!(
        blind
            .open_checkpoint(&key_a, &contract, Some(2), track_g_prefix(&next_turn, &[]), TRACK_G_T0 + 2)
            .unwrap_err(),
        BlindCacheError::RunClosed
    );
    // A late save cannot resurrect a deleted run.
    assert_eq!(
        blind
            .seal_checkpoint(&key_a, &contract, Some(3), track_g_prefix(&tokens, &[]), &payload, TRACK_G_T0 + 2)
            .unwrap_err(),
        BlindCacheError::RunClosed
    );

    // ZDR and zero TTL seal nothing.
    let zdr = wave2a_contract(Some("tenant-a"), Some("run-2"), true, 300);
    let no_ttl = wave2a_contract(Some("tenant-a"), Some("run-3"), false, 0);
    for c in [&zdr, &no_ttl] {
        assert_eq!(
            blind.seal_checkpoint(&key_a, c, None, track_g_prefix(&tokens, &[]), &payload, TRACK_G_T0),
            Ok(SealOutcome::SkippedZeroTtl)
        );
    }
    assert_eq!(blind.stats().active_runs, 0);
}

#[test]
fn track_g_blind_l2_checkpoint_is_bound_to_image_hashes() {
    let blind = EngineBlindCache::new(1 << 20, 0xfeed, Arc::default());
    let contract = wave2a_contract(Some("t"), Some("r"), false, 300);
    let key = track_g_key(0x33);
    let tokens: Vec<i32> = (0..16).collect();
    let payload = encode_session_payload(&track_g_state(&tokens));
    let image = [(4usize, [0xcdu8; 32])];
    blind
        .seal_checkpoint(&key, &contract, None, track_g_prefix(&tokens, &image), &payload, TRACK_G_T0)
        .expect("seal");
    assert!(
        blind
            .open_checkpoint(&key, &contract, None, track_g_prefix(&tokens, &image), TRACK_G_T0)
            .is_ok()
    );
    // Same tokens, different photo behind the same `<|image_pad|>` span: a miss.
    let other = [(4usize, [0xefu8; 32])];
    assert_eq!(
        blind
            .open_checkpoint(&key, &contract, None, track_g_prefix(&tokens, &other), TRACK_G_T0)
            .unwrap_err(),
        qwen4_cache::BlindCacheError::NotFound
    );
}

#[test]
fn track_g_delete_run_caches_shreds_blind_run_and_evicts_plaintext_checkpoints() {
    let sessions = Arc::new(Mutex::new(wave2a_caches(None)));
    let fence = sessions.lock().unwrap().run_fence();
    let blind = EngineBlindCache::new(1 << 20, 0xfeed, Arc::clone(&fence));
    let key = track_g_key(0x44);
    let tokens: Vec<i32> = (0..12).collect();
    let payload = encode_session_payload(&track_g_state(&tokens));
    for run in ["r1", "r2"] {
        let c = wave2a_contract(Some("t"), Some(run), false, 300);
        sessions
            .lock()
            .unwrap()
            .save_checkpoint(&c, &tokens, &[], &[], tokens.len(), &payload)
            .expect("save");
        blind
            .seal_checkpoint(&key, &c, None, track_g_prefix(&tokens, &[]), &payload, TRACK_G_T0)
            .expect("seal");
    }

    let handles = sessions.lock().unwrap().run_scoped_handles();
    let deletion = delete_run_caches(
        &fence,
        &blind,
        &sessions,
        &handles,
        "t",
        "r1",
        std::time::Instant::now(),
    );
    assert!(deletion.blind_erased);
    assert!(matches!(deletion.checkpoints, CheckpointEviction::Evicted(1)));
    assert_eq!(sessions.lock().unwrap().checkpoint_count(), 1);
    assert_eq!(blind.stats().active_runs, 1);

    // A busy plaintext store never delays the blind shred; its eviction runs once free.
    let held = sessions.lock().unwrap();
    let deletion = delete_run_caches(
        &fence,
        &blind,
        &sessions,
        &handles,
        "t",
        "r2",
        std::time::Instant::now(),
    );
    assert!(deletion.blind_erased);
    assert_eq!(blind.stats().active_runs, 0);
    let CheckpointEviction::Deferred(cleanup) = deletion.checkpoints else {
        panic!("store was locked, eviction must be deferred");
    };
    drop(held);
    cleanup.join().expect("deferred eviction");
    assert_eq!(sessions.lock().unwrap().checkpoint_count(), 0);
}

#[test]
fn track_g_final_turn_reads_blind_checkpoint_seals_nothing_and_closes_run() {
    let blind = EngineBlindCache::new(1 << 20, 0xfeed, Arc::default());
    let key = track_g_key(0x55);
    let tokens: Vec<i32> = (0..20).collect();
    let state = track_g_state(&tokens);
    let payload = encode_session_payload(&state);
    let turn1 = wave2a_contract(Some("t"), Some("r"), false, 300);
    blind
        .seal_checkpoint(&key, &turn1, Some(1), track_g_prefix(&tokens, &[]), &payload, TRACK_G_T0)
        .expect("seal");

    // What the server admits on `x-perence-final-turn: true`: no cache write, TTL 0.
    let final_ext = GenerateRequestExt {
        contract: Some(wave2a_contract(Some("t"), Some("r"), false, 0)),
        blind_cache_key: Some(key.clone()),
        cache_turn: Some(2),
        final_turn: true,
        ..GenerateRequestExt::default()
    };
    assert!(!session_checkpoint_save_allowed(&final_ext));
    let contract = final_ext.contract.as_ref().unwrap();
    let opened = blind
        .open_checkpoint(&key, contract, final_ext.cache_turn, track_g_prefix(&tokens, &[]), TRACK_G_T0 + 1)
        .expect("final turn may read");
    assert_eq!(opened, state);
    assert_eq!(blind.stats().seals, 1, "the final turn sealed nothing new");

    assert!(blind.close_run_after_final_turn(
        final_ext.contract.as_ref(),
        final_ext.blind_cache_key.as_ref(),
        final_ext.final_turn,
    ));
    assert_eq!(blind.stats().active_runs, 0);
    assert_eq!(
        blind
            .open_checkpoint(&key, contract, Some(3), track_g_prefix(&tokens, &[]), TRACK_G_T0 + 2)
            .unwrap_err(),
        qwen4_cache::BlindCacheError::RunClosed
    );

    // Non-final turns keep saving and keep the run open.
    let mid_ext = GenerateRequestExt {
        contract: Some(turn1.clone()),
        blind_cache_key: Some(key.clone()),
        ..GenerateRequestExt::default()
    };
    assert!(session_checkpoint_save_allowed(&mid_ext));
    assert!(!blind.close_run_after_final_turn(mid_ext.contract.as_ref(), Some(&key), false));
}

#[test]
fn track_g_plaintext_restore_falls_back_to_the_tenant_static_prefix() {
    use qwen4_cache::ttl_session_cache::TENANT_STATIC_PREFIX_RUN_ID;
    let mut caches = wave2a_caches(None);
    let tokens: Vec<i32> = (0..16).collect();
    let shared = wave2a_contract(Some("t"), Some(TENANT_STATIC_PREFIX_RUN_ID), false, 300);
    caches
        .save_checkpoint(&shared, &tokens, &[], &[], 10, b"tenant-prefix")
        .expect("save");
    let fresh_run = wave2a_contract(Some("t"), Some("brand-new-run"), false, 300);
    let hit = caches
        .restore_checkpoint(&fresh_run, &tokens, &[], &[])
        .expect("lookup")
        .expect("tenant prefix hit");
    assert_eq!((hit.depth, &*hit.payload), (10, &b"tenant-prefix"[..]));
    let other_tenant = wave2a_contract(Some("u"), Some("brand-new-run"), false, 300);
    assert!(caches.restore_checkpoint(&other_tenant, &tokens, &[], &[]).expect("lookup").is_none());
}

#[test]
fn track_g_blind_background_save_seals_ciphertext_and_skips_the_plaintext_store() {
    let blind = EngineBlindCache::new(1 << 20, 0xfeed, Arc::default());
    let key = track_g_key(0x66);
    let contract = wave2a_contract(Some("tenant-a"), Some("run-1"), false, 600);
    let tokens: Vec<i32> = (0..40).collect();
    let raw = wave4b_raw_state(&tokens);
    let expected = raw.build_state().expect("state");
    let job = SessionSaveJob {
        raw,
        contract: contract.clone(),
        image_hashes: Vec::new(),
        mrope: Vec::new(),
    };
    let outcome = run_blind_session_save_job(&blind, &key, Some(1), &job).expect("seal");
    assert!(matches!(outcome, qwen4_cache::SealOutcome::Sealed { .. }), "{outcome:?}");
    let state = blind
        .open_checkpoint(&key, &contract, Some(2), track_g_prefix(&tokens, &[]), unix_now_secs())
        .expect("open");
    assert_eq!(state.payload(), expected.payload());
    assert_eq!(state.prompt_tokens(), tokens.as_slice());
}

#[test]
fn t3a_blind_save_returns_a_fully_zeroized_capture_buffer_to_the_pool() {
    let caches = Mutex::new(wave2a_caches(None));
    let blind = EngineBlindCache::new(1 << 20, 0xfeed, Arc::default());
    let key = track_g_key(0x66);
    let tokens: Vec<i32> = (0..40).collect();

    // A larger pooled buffer first, then a smaller one: both come back zero in full.
    for (turn, extra) in [(1u64, 4096usize), (2, 64)] {
        let job = t3a_blind_job(&tokens[..40 - turn as usize * 8], extra, true);
        let total = job.raw.buf.as_ref().len();
        let buf = run_session_save_and_recycle(&caches, Some((&blind, &key, Some(turn))), job);
        assert_eq!(buf.len(), total, "the pool gets the same allocation back");
        assert!(buf.iter().all(|b| *b == 0), "turn {turn}: plaintext survived in the pooled buffer");
    }
    assert_eq!(blind.stats().seals, 2, "the checkpoints were still sealed");
    let mut plain = lock_session_caches(&caches);
    assert!(plain.restore_checkpoint(&wave2a_contract(Some("tenant-a"), Some("run-1"), false, 600), &tokens, &[], &[])
        .expect("lookup")
        .is_none(), "a blind save never reaches the plaintext store");
}

#[test]
fn t3a_failed_blind_save_still_zeroizes_the_capture_buffer() {
    let caches = Mutex::new(wave2a_caches(None));
    let blind = EngineBlindCache::new(1 << 20, 0xfeed, Arc::default());
    let key = track_g_key(0x66);
    // No tenant: sealing fails after the state was built from the plaintext capture.
    let mut job = t3a_blind_job(&(0..24).collect::<Vec<i32>>(), 512, true);
    job.contract = wave2a_contract(None, Some("run-1"), false, 600);
    let buf = run_session_save_and_recycle(&caches, Some((&blind, &key, Some(1))), job);
    assert_eq!(blind.stats().seals, 0);
    assert!(buf.iter().all(|b| *b == 0), "an error exit returned plaintext to the pool");
}

#[test]
fn t3a_panicking_blind_save_zeroizes_the_capture_buffer_before_freeing_it() {
    let zero_at_free = Arc::new(Mutex::new(None));
    let raw = wave4b_raw_state(&(0..16).collect::<Vec<i32>>());
    let mut spans = raw.spans.clone();
    spans.ssm = spans.total..spans.total + 1; // out of range: building the state panics
    let probe = T3aDropProbe {
        bytes: raw.buf.clone(),
        zero_at_free: Arc::clone(&zero_at_free),
    };
    let job = SessionSaveJob {
        raw: RawCapturedSessionState {
            buf: SanitizingCaptureBuf::new(probe, true),
            spans,
            tool_id: raw.tool_id.clone(),
            release: raw.release.clone(),
            prompt_tokens: raw.prompt_tokens.clone(),
            next_rope_pos: raw.next_rope_pos,
            kv_dtype: raw.kv_dtype,
            num_full_layers: raw.num_full_layers,
            num_linear_layers: raw.num_linear_layers,
            weights_fingerprint: raw.weights_fingerprint,
        },
        contract: wave2a_contract(Some("tenant-a"), Some("run-1"), false, 600),
        image_hashes: Vec::new(),
        mrope: Vec::new(),
    };
    let mut saver: BackgroundSessionSaver<T3aDropProbe> = BackgroundSessionSaver::default();
    assert!(saver
        .spawn(move || {
            let caches = Mutex::new(wave2a_caches(None));
            let blind = EngineBlindCache::new(1 << 20, 0xfeed, Arc::default());
            let key = track_g_key(0x66);
            run_session_save_and_recycle(&caches, Some((&blind, &key, Some(1))), job)
        })
        .is_none());
    assert!(saver.join().is_none(), "the worker panicked, so nothing returns to the pool");
    assert_eq!(*zero_at_free.lock().unwrap(), Some(true), "the buffer was freed holding plaintext");
}

#[test]
fn t3a_blind_restore_staging_is_zeroized_in_full_after_every_upload() {
    let mut staging = vec![T3A_SENTINEL; 256];
    let large: Vec<u8> = (0..200u8).map(|b| b | 1).collect();
    let small = vec![0x5au8; 48];

    // A larger restore followed by a smaller one: the tail of the first never survives.
    for payload in [&large, &small] {
        let mut seen = Vec::new();
        upload_via_staging(&mut staging, payload, true, |bytes| {
            seen = bytes.to_vec();
            Ok(())
        })
        .expect("upload");
        assert_eq!(&seen, payload, "the upload saw exactly the payload");
        assert!(staging.iter().all(|b| *b == 0), "plaintext survived in the staging buffer");
    }

    // A failed upload wipes too.
    let err = upload_via_staging(&mut staging, &large, true, |_| -> anyhow::Result<()> {
        anyhow::bail!("injected H2D failure")
    });
    assert!(err.is_err());
    assert!(staging.iter().all(|b| *b == 0), "an error exit left plaintext in staging");

    // A panicking upload wipes during unwinding.
    let mut staging = vec![T3A_SENTINEL; 64];
    let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = upload_via_staging(&mut staging, &small, true, |_| -> anyhow::Result<()> {
            panic!("injected panic mid-upload")
        });
    }));
    assert!(unwound.is_err());
    assert!(staging.iter().all(|b| *b == 0), "a panic left plaintext in staging");

    // Plaintext checkpoints keep ordinary reuse: nothing is wiped.
    let mut staging = vec![T3A_SENTINEL; 64];
    upload_via_staging(&mut staging, &small, false, |_| Ok(())).expect("upload");
    assert_eq!(&staging[..48], small.as_slice());
    assert!(staging[48..].iter().all(|b| *b == T3A_SENTINEL));
}

#[test]
fn t3a_opened_blind_checkpoint_zeroizes_on_drop_and_plaintext_ones_do_not() {
    let blind = EngineBlindCache::new(1 << 20, 0xfeed, Arc::default());
    let key = track_g_key(0x66);
    let contract = wave2a_contract(Some("tenant-a"), Some("run-1"), false, 600);
    let tokens: Vec<i32> = (0..24).collect();
    let state = track_g_state(&tokens);
    let payload = encode_session_payload(&state);
    blind
        .seal_checkpoint(&key, &contract, Some(1), track_g_prefix(&tokens, &[]), &payload, unix_now_secs())
        .expect("seal");
    let opened = blind
        .open_checkpoint(&key, &contract, Some(2), track_g_prefix(&tokens, &[]), unix_now_secs())
        .expect("open");
    assert!(opened.zeroizes_on_drop(), "decrypted blind state must wipe itself");
    assert!(!decode_session_payload(&payload).expect("decode").zeroizes_on_drop());
}

#[test]
fn a3_blind_first_seal_admitted_before_delete_is_discarded() {
    let caches = wave2a_caches(None);
    let fence = caches.run_fence();
    let sessions = Arc::new(Mutex::new(caches));
    let blind = EngineBlindCache::new(1 << 20, 0xfeed, Arc::clone(&fence));
    let key = track_g_key(0x77);
    let tokens: Vec<i32> = (0..40).collect();
    let admitted = a3_live_ticket(&fence, "tenant-a", "run-1");
    let job = SessionSaveJob {
        raw: wave4b_raw_state(&tokens),
        contract: crate::tool_routing::RequestContract {
            run_generation: admitted,
            ..wave2a_contract(Some("tenant-a"), Some("run-1"), false, 300)
        },
        image_hashes: Vec::new(),
        mrope: Vec::new(),
    };
    let handles = sessions.lock().unwrap().run_scoped_handles();
    let deletion = delete_run_caches(
        &fence,
        &blind,
        &sessions,
        &handles,
        "tenant-a",
        "run-1",
        std::time::Instant::now(),
    );
    assert!(!deletion.blind_erased, "no run existed yet");
    let err = run_blind_session_save_job(&blind, &key, Some(1), &job).unwrap_err();
    assert!(err.to_string().contains("deleted"), "{err}");
    assert_eq!(blind.stats().active_runs, 0);
}

#[test]
fn a3_final_turn_finalizer_closes_on_every_exit_and_shuts_a_ttl_zero_pattern_ring() {
    let caches = wave2a_caches(None);
    let patterns = caches.session_patterns();
    let blind = Arc::new(EngineBlindCache::new(1 << 20, 0xfeed, caches.run_fence()));
    let key = track_g_key(0x31);
    let tokens: Vec<i32> = (0..20).collect();
    let payload = encode_session_payload(&track_g_state(&tokens));
    blind
        .seal_checkpoint(
            &key,
            &wave2a_contract(Some("t"), Some("r"), false, 300),
            Some(1),
            track_g_prefix(&tokens, &[]),
            &payload,
            unix_now_secs(),
        )
        .expect("seal");
    {
        let mut store = patterns.lock().unwrap();
        let k = store.derive_key(Some("t"), "r");
        store.begin_turn(
            k,
            Some(std::time::Duration::from_secs(300)),
            false,
            std::time::Instant::now(),
        );
        store.ingest(k, &[1, 2, 3, 4, 5], std::time::Instant::now());
        store.end_turn(k, false);
        assert_eq!(store.session_count(), 1);
    }

    // What admission hands the engine for `x-perence-final-turn: true`: TTL 0, no writes.
    let final_contract = wave2a_contract(Some("t"), Some("r"), false, 0);
    assert!(
        FinalTurnFinalizer::arm(&blind, &patterns, Some(&final_contract), Some(&key), false)
            .is_none()
    );
    let guard =
        FinalTurnFinalizer::arm(&blind, &patterns, Some(&final_contract), Some(&key), true)
            .expect("declared final turn arms the guard");
    assert_eq!(
        blind.stats().active_runs,
        1,
        "nothing closes before the request exits"
    );
    // Dropping the guard stands in for completion, a client disconnect or a worker error.
    drop(guard);
    assert_eq!(blind.stats().active_runs, 0);
    assert_eq!(patterns.lock().unwrap().session_count(), 0);
}

#[test]
fn track_g_blind_cache_budget_reads_qwen4_blind_cache_mib() {
    assert_eq!(blind_cache_bytes_from_env(None), DEFAULT_BLIND_CACHE_BYTES);
    assert_eq!(blind_cache_bytes_from_env(Some("64")), 64 << 20);
    assert_eq!(blind_cache_bytes_from_env(Some("junk")), DEFAULT_BLIND_CACHE_BYTES);
    let stats = EngineBlindCache::new(1 << 20, 0, Arc::default()).stats();
    let json = stats.to_json();
    for field in [
        "blind_cache_active_runs",
        "blind_cache_bytes",
        "blind_cache_hits",
        "blind_cache_seals",
        "blind_cache_deletes",
    ] {
        assert_eq!(json[field], 0, "{field}");
    }
}

#[test]
fn w7e_graph_key_carries_the_split_count_and_the_cache_holds_64_shapes() {
    assert_eq!(CONCURRENT_SPEC_GRAPH_CACHE_MAX, 128);
    assert_ne!(
        concurrent_spec_graph_key(32, 12, true, false, 1),
        concurrent_spec_graph_key(32, 12, true, false, 4),
        "a round never replays a graph captured at another split count"
    );
    let mut cache = SpecGraphCache::<u32>::default();
    let mut evictions = 0;
    for splits in [1usize, 4] {
        for c in 1..=32 {
            for k in [8, 12] {
                evictions += usize::from(cache.insert(
                    concurrent_spec_graph_key(c, k, false, false, splits),
                    c as u32,
                ));
            }
        }
    }
    assert_eq!((cache.len(), evictions), (128, 0), "C = 1..=32 x K = 8/12 x splits = 1/4 never thrashes");
    let extra = concurrent_spec_graph_key(1, 16, false, false, 1);
    assert!(cache.insert(extra, 0), "the 129th shape evicts the LRU one");
    assert!(!cache.insert(extra, 1), "re-inserting a cached shape evicts nothing");
    assert_eq!(cache.len(), 128);
}

#[test]
fn w7e_lru_eviction_unpins_only_the_least_recently_used_prefix() {
    use qwen4_cache::paged_slot_pool::SlotPriority::Interactive;
    let mut s = wave2c_scheduler(8, 1024);
    let a = L1PrefixHint { key: 0xA, tokens: 32 };
    let b = L1PrefixHint { key: 0xB, tokens: 48 };
    for (id, h) in [(1, a), (2, b)] {
        let adm = s.admit_with_shared_prefix(id, Interactive, 64, 4, Some(h)).expect("admit");
        assert!(s.pin_l1_prefix(adm.slot, h).expect("pin"));
        s.release(adm.slot).expect("release");
    }
    // A hit on `a` leaves `b` least recently used.
    let hit = s.admit_with_shared_prefix(3, Interactive, 64, 4, Some(a)).expect("hit a");
    assert_eq!(hit.shared_rows, 32);
    s.release(hit.slot).expect("release");
    assert_eq!(s.telemetry().kv_pages_used, 2 + 3);
    assert!(s.evict_lru_shared_prefix());
    assert_eq!(s.telemetry().kv_pages_used, 2, "only `b` went");
    let miss = s.admit_with_shared_prefix(4, Interactive, 64, 4, Some(b)).expect("b gone");
    assert_eq!(miss.shared_rows, 0);
    s.release(miss.slot).expect("release");
    let still = s.admit_with_shared_prefix(5, Interactive, 64, 4, Some(a)).expect("a kept");
    assert_eq!(still.shared_rows, 32);
    s.release(still.slot).expect("release");
    assert!(s.evict_lru_shared_prefix());
    assert!(!s.evict_lru_shared_prefix(), "nothing left to evict");
    assert_eq!(s.telemetry().kv_pages_used, 0);
}

#[test]
fn w7e_decode_growth_evicts_an_lru_prefix_before_truncating() {
    use qwen4_cache::paged_slot_pool::SlotPriority::Interactive;
    let mut s = wave2c_scheduler(4, 6);
    let h = L1PrefixHint { key: 0xC, tokens: 32 };
    let p = s.admit_with_shared_prefix(1, Interactive, 32, 1, Some(h)).expect("admit");
    assert!(s.pin_l1_prefix(p.slot, h).expect("pin"));
    s.release(p.slot).expect("release");
    // The 2-page pin plus a 64-row slot fill all 6 pages.
    let a = s.admit(2, Interactive, 64, 64).expect("admit a");
    s.complete_prefill(a, 64).expect("prefill");
    assert!(!s.record_decoded(a, 1).expect("row 65 evicts the pin"));
    assert_eq!(s.kv_oom_truncations(), 0);
    for n in 2..=32 {
        assert!(!s.record_decoded(a, 1).expect("rows up to 96 fit"), "token {n}");
    }
    assert!(s.record_decoded(a, 1).is_err(), "row 97 needs a 7th page");
    assert_eq!(s.kv_oom_truncations(), 1);
}

#[test]
fn w7e_auto_system_prefix_is_the_page_aligned_leading_system_block() {
    use crate::qwen4_tokenizer::{IMAGE_PAD_ID, IM_END_ID, IM_START_ID};
    const SYS: i32 = 9_001;
    const USER: i32 = 9_002;
    let role = [SYS];
    let prompt = |role_tok: i32, sys_len: usize, total: usize| -> Vec<i32> {
        let mut p = vec![IM_START_ID, role_tok];
        p.extend((0..sys_len).map(|i| 1000 + i as i32));
        p.push(IM_END_ID);
        let n = p.len();
        p.extend((n..total).map(|i| 50_000 + i as i32));
        p
    };
    // `<|im_start|>system` + 600 tokens + `<|im_end|>` = 603 tokens, page-aligned down to 592.
    assert_eq!(auto_system_prefix_tokens(&prompt(SYS, 600, 1200), &role), Some(592));
    // A 257-token block (first `<|im_end|>` at index 256) still qualifies.
    assert_eq!(auto_system_prefix_tokens(&prompt(SYS, 254, 600), &role), Some(256));
    assert_eq!(auto_system_prefix_tokens(&prompt(SYS, 100, 1200), &role), None, "system block < 256");
    assert_eq!(auto_system_prefix_tokens(&prompt(SYS, 300, 511), &role), None, "prompt < 512");
    assert_eq!(auto_system_prefix_tokens(&prompt(USER, 600, 1200), &role), None, "first block is a user turn");
    let mut no_end = prompt(SYS, 600, 1200);
    no_end.retain(|&t| t != IM_END_ID);
    assert_eq!(auto_system_prefix_tokens(&no_end, &role), None);
    let mut image = prompt(SYS, 600, 1200);
    image[40] = IMAGE_PAD_ID;
    assert_eq!(auto_system_prefix_tokens(&image, &role), None, "text-only prefixes");
    assert_eq!(auto_system_prefix_tokens(&prompt(SYS, 600, 1200), &[]), None, "no role tokens");
    // The key is a function of the exact prefix tokens.
    let p = prompt(SYS, 600, 1200);
    let q = prompt(SYS, 600, 900);
    assert_eq!(auto_system_prefix_key(None, &p[..592]), auto_system_prefix_key(None, &q[..592]));
    assert_ne!(auto_system_prefix_key(None, &p[..592]), auto_system_prefix_key(None, &p[..576]));
    let mut r = p.clone();
    r[100] += 1;
    assert_ne!(auto_system_prefix_key(None, &p[..592]), auto_system_prefix_key(None, &r[..592]));
    // Two consecutive leading system turns (Qwen4 reasoning-effort header + real system block).
    let mut two_sys = vec![IM_START_ID, SYS, 11, 12, 13, IM_END_ID, 198, IM_START_ID, SYS];
    two_sys.extend((0..500).map(|i| 2000 + i));
    two_sys.push(IM_END_ID);
    two_sys.push(198);
    two_sys.push(IM_START_ID);
    two_sys.push(USER);
    two_sys.extend((0..100).map(|i| 3000 + i));
    two_sys.push(IM_END_ID);
    // Combined system turns end at index 7 + 2 + 500 + 1 = 510 -> rounded down to 496.
    assert_eq!(auto_system_prefix_tokens(&two_sys, &role), Some(496));
}

#[test]
fn w7e_auto_prefix_pins_never_touch_zdr_or_no_write_requests() {
    let ext = |contract, final_turn| GenerateRequestExt {
        contract,
        final_turn,
        ..GenerateRequestExt::default()
    };
    assert!(auto_prefix_pin_allowed(&ext(Some(w7e_contract(false, 3600)), false)));
    assert!(!auto_prefix_pin_allowed(&ext(Some(w7e_contract(true, 3600)), false)), "ZDR");
    assert!(!auto_prefix_pin_allowed(&ext(Some(w7e_contract(false, 0)), false)), "no cache TTL");
    assert!(!auto_prefix_pin_allowed(&ext(Some(w7e_contract(false, 3600)), true)), "final turn");
    assert!(!auto_prefix_pin_allowed(&ext(None, false)), "no privacy contract");
}

#[test]
fn w7e_driver_auto_pins_the_system_prefix_on_request_one_and_shares_it() {
    let log = Wave2cLogRef::default();
    let mut be = Wave2cBackend::new();
    be.auto_role = Some(vec![9_001]);
    let mut sched = wave2c_scheduler(8, 8192);
    let jobs = vec![
        w7e_job(1, w7e_system_prompt(70), 4, false, &log),
        w7e_job(2, w7e_system_prompt(71), 4, false, &log),
    ];
    let mut arrivals = vec![
        w7e_job(4, w7e_system_prompt(73), 4, true, &log),
        w7e_job(3, w7e_system_prompt(72), 4, false, &log),
    ];
    run_concurrent_batch_with(&mut be, Some(&mut sched), jobs, || arrivals.pop());
    for id in 1..=4 {
        assert_eq!(wave2c_done(&log, id).completion_tokens, 4, "job {id}");
    }
    // Job 1 pinned its 592-row system prefix; jobs 2 and 3 aliased it; ZDR job 4 never did.
    let shared: HashMap<u64, usize> = be.prefill_shared.iter().copied().collect();
    assert_eq!(shared, HashMap::from([(1, 0), (2, 592), (3, 592), (4, 0)]));
    assert_eq!(sched.auto_prefix_pins(), 1);
    assert_eq!(sched.shared_prefix_pages_saved_total(), 2 * 37);
    assert_eq!(sched.telemetry().kv_pages_used, 37, "only the pin outlives the requests");
}

#[test]
fn spark_rank1_uma_effective_free_vram_recovers_reclaimable_page_cache() {
    let gib = 1024 * 1024 * 1024usize;
    // Discrete GPU ignores host MemAvailable and trusts cuMemGetInfo.
    assert_eq!(
        uma_effective_free_vram_bytes(false, 2 * gib, Some(90 * gib), None),
        2 * gib
    );
    // Unified-memory Spark recovers MemAvailable minus 8 GiB OS reserve when page cache
    // depresses cuMemGetInfo below 3 GiB (the live GB10 49,152 -> 2,225 collapse).
    assert_eq!(
        uma_effective_free_vram_bytes(true, 2 * gib, Some(80 * gib), None),
        72 * gib
    );
    // Respects finite cgroup v2 memory limit when tighter than host MemAvailable.
    assert_eq!(
        uma_effective_free_vram_bytes(true, 2 * gib, Some(80 * gib), Some(40 * gib)),
        32 * gib
    );
    // Never drops below cuda_free when OS reserve exceeds MemAvailable (no cgroup cap).
    assert_eq!(
        uma_effective_free_vram_bytes(true, 5 * gib, Some(6 * gib), None),
        5 * gib
    );
    // Astra P1 #2: finite cgroup v2 cap MUST hard-clamp even when cuda_free is larger!
    assert_eq!(
        uma_effective_free_vram_bytes(true, 40 * gib, Some(80 * gib), Some(12 * gib)),
        4 * gib
    );
    // And Engram retention must respect finite cgroup headroom so a 12 GiB container never
    // retains the 20.48 GB Engram table in RAM.
    let gib_u64 = 1024 * 1024 * 1024u64;
    assert_eq!(
        effective_host_ram_for_engram(Some(128 * gib_u64), Some(12 * gib_u64)),
        Some(12 * gib_u64)
    );
    assert_eq!(
        resolve_engram_cache_policy(
            &qwen4_core::HardwareProfile::gb10_spark(),
            effective_host_ram_for_engram(Some(128 * gib_u64), Some(12 * gib_u64)),
        ),
        qwen4_weights::EngramCachePolicy::TrimHostRss
    );
}

#[test]
fn v10_1_delete_run_and_evict_expired_wipe_session_patterns() {
    let dir = std::env::temp_dir().join(format!(
        "qwen4_v10_1_pat_evict_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    let cfg = qwen4_cache::ttl_session_cache::CheckpointStoreConfig {
        ram_budget_bytes: 1024 * 1024,
        ssd_dir: Some(dir.clone()),
        max_ttl: std::time::Duration::from_secs(60),
    };
    let caches = EngineSessionCaches::new(cfg, 1024 * 1024, 0x1234).expect("caches");
    let pat_arc = caches.session_patterns();
    let fence = caches.run_fence();
    let sessions = std::sync::Arc::new(std::sync::Mutex::new(caches));
    let blind = EngineBlindCache::new(1024 * 1024, 0x1234, std::sync::Arc::clone(&fence));

    let now = std::time::Instant::now();
    let k1 = {
        let mut s = pat_arc.lock().unwrap();
        let k = s.derive_key(Some("acme"), "run-del");
        s.begin_turn(k, Some(std::time::Duration::from_secs(60)), false, now);
        s.ingest(k, &[1, 2, 3, 4, 5, 6], now);
        s.end_turn(k, false);
        assert_eq!(s.session_count(), 1);
        k
    };
    let handles = sessions.lock().unwrap().run_scoped_handles();
    let _ = delete_run_caches(&fence, &blind, &sessions, &handles, "acme", "run-del", now);
    assert_eq!(
        pat_arc.lock().unwrap().session_count(),
        0,
        "DELETE /v1/cache/run must immediately wipe SessionPatternStore"
    );
    assert!(pat_arc.lock().unwrap().propose(k1, &[1, 2, 3], 2, now).tokens.is_empty());

    // Expired session pattern ring is wiped by EngineSessionCaches::evict_expired().
    {
        let mut s = pat_arc.lock().unwrap();
        let k2 = s.derive_key(Some("acme"), "run-exp");
        s.begin_turn(k2, Some(std::time::Duration::ZERO), false, now);
        s.ingest(k2, &[7, 8, 9, 10, 11], now);
        s.end_turn(k2, false);
        assert_eq!(s.session_count(), 1);
    }
    let evicted = sessions.lock().unwrap().evict_expired().expect("evict_expired");
    assert!(evicted >= 1);
    assert_eq!(pat_arc.lock().unwrap().session_count(), 0);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn v10_1_generic_prefix_cache_honors_tenant_header_isolation() {
    let tenant_a = GenerateRequestExt {
        generic_prefix_cache_ttl_secs: Some(1800),
        generic_prefix_cache_write: true,
        generic_prefix_cache_tenant: Some("tenant-a".to_string()),
        ..Default::default()
    };
    let tenant_b = GenerateRequestExt {
        generic_prefix_cache_ttl_secs: Some(1800),
        generic_prefix_cache_write: true,
        generic_prefix_cache_tenant: Some("tenant-b".to_string()),
        ..Default::default()
    };
    assert_eq!(
        resolve_static_prefix_policy(&tenant_a),
        Some((Some("tenant-a"), 1800, true))
    );
    assert_eq!(
        resolve_static_prefix_policy(&tenant_b),
        Some((Some("tenant-b"), 1800, true))
    );
}

#[test]
fn v10_slot_draft_state_extends_with_suffix_v10_and_session_patterns_and_wipes_zdr() {
    let mut store = qwen4_cache::SessionPatternStore::default();
    let now = std::time::Instant::now();
    let key = store.derive_key(Some("acme"), "session-1");
    store.begin_turn(key, None, false, now);
    store.ingest(key, &[10, 20, 30, 40, 50, 60, 70, 80], now);
    store.end_turn(key, false);

    let mut st = SlotDraftState::new(None, None, &[], |_| Vec::new());
    st.attach_session_pattern(key, false);
    let history = [10, 20, 30, 40];
    st.sync(&history);

    let mut drafts = Vec::new();
    let added = extend_drafts_with_v10_patterns(
        &mut drafts,
        &history,
        40,
        &st,
        Some(&store),
        (4, false),
        now,
    );
    assert_eq!(added, 4);
    assert_eq!(drafts, vec![50, 60, 70, 80]);

    // Wipe clears both committed text and suffix_v10 cleanly.
    st.wipe();
    assert!(st.suffix_v10().is_empty());
}

#[test]
fn v8_generic_non_zdr_prefix_cache_enabled_and_zdr_strictly_blocked() {
    let generic_ok = GenerateRequestExt {
        generic_prefix_cache_ttl_secs: Some(1800),
        generic_prefix_cache_write: true,
        ..Default::default()
    };
    assert!(auto_prefix_pin_allowed(&generic_ok));
    assert_eq!(
        resolve_static_prefix_policy(&generic_ok),
        Some((None, 1800, true))
    );
    // Generic request without contract MUST stay Interactive (never demoted to Background).
    let generic_job = ConcurrentJob {
        job_id: 1,
        input: GenerateInput {
            prompt_tokens: vec![1, 2],
            pos_t: vec![0, 1],
            pos_h: vec![0, 1],
            pos_w: vec![0, 1],
            images: Vec::new(),
            max_tokens: 4,
            sampling: SamplingParams::default(),
            json_lookahead: None,
            json_schema: None,
            tool_hint: None,
        },
        ext: generic_ok.clone(),
        on_token: Box::new(|_, _| true),
        on_done: Box::new(|_| {}),
        stop_flag: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
        enqueued_at: std::time::Instant::now(),
        needs_worker_detok: false,
    };
    assert_eq!(
        concurrent_job_priority(&generic_job),
        qwen4_cache::paged_slot_pool::SlotPriority::Interactive
    );

    // ZDR / no-cache generic request strictly blocked.
    let generic_zdr = GenerateRequestExt::default();
    assert!(!auto_prefix_pin_allowed(&generic_zdr));
    assert_eq!(resolve_static_prefix_policy(&generic_zdr), None);

    // Final turn allows cache read, never writes/pins.
    let generic_final = GenerateRequestExt {
        generic_prefix_cache_ttl_secs: Some(1800),
        generic_prefix_cache_write: true,
        final_turn: true,
        ..Default::default()
    };
    assert!(!auto_prefix_pin_allowed(&generic_final));
    assert_eq!(
        resolve_static_prefix_policy(&generic_final),
        Some((None, 1800, false))
    );

    // UMA >= 64 GiB scales static prefix cache to 16 entries and VRAM vision cache to 256 / 512 MiB.
    let gib = 1024 * 1024 * 1024u64;
    assert_eq!(static_prefix_cache_capacity_for_hw(true, Some(128 * gib)), 16);
    assert_eq!(static_prefix_cache_capacity_for_hw(true, Some(32 * gib)), 4);
    assert_eq!(static_prefix_cache_capacity_for_hw(false, Some(128 * gib)), 4);
    assert_eq!(vision_vram_cache_limits(true), (256, 512 * 1024 * 1024));
    assert_eq!(vision_vram_cache_limits(false), (64, 192 * 1024 * 1024));
}

#[test]
fn lever4_static_system_prefix_state_cache_matches_exact_non_secret_prefix() {
    let mut cache: StaticPrefixStateCache<u32> = StaticPrefixStateCache::new(4);
    let now = std::time::Instant::now();
    let sys_prefix: Vec<i32> = (100..260).collect();
    cache.insert(Some("tenant-a"), &sys_prefix, 42, now, 60);
    let mut req_tokens = sys_prefix.clone();
    req_tokens.extend_from_slice(&[999, 1000, 1001]);
    // Exact same-tenant prefix match within TTL skips prefill.
    assert_eq!(
        cache.lookup_prefix(Some("tenant-a"), &req_tokens, sys_prefix.len(), now),
        Some(&42)
    );
    // Cross-tenant isolation: tenant-b MUST miss!
    assert_eq!(
        cache.lookup_prefix(Some("tenant-b"), &req_tokens, sys_prefix.len(), now),
        None
    );
    // Zero-TTL is never cached, and expired entries are evicted.
    assert_eq!(
        cache.lookup_prefix(
            Some("tenant-a"),
            &req_tokens,
            sys_prefix.len(),
            now + std::time::Duration::from_secs(61)
        ),
        None
    );
    assert!(cache.is_empty());
    // Mutating one token inside the prefix forces a miss (zero stale reuse).
    cache.insert(Some("tenant-a"), &sys_prefix, 42, now, 60);
    let mut bad = req_tokens.clone();
    bad[50] ^= 1;
    assert_eq!(
        cache.lookup_prefix(Some("tenant-a"), &bad, sys_prefix.len(), now),
        None
    );
}

#[test]
fn a3_lookup_finds_the_still_valid_shorter_system_prefix() {
    use crate::qwen4_tokenizer::{IM_END_ID, IM_START_ID};
    let block = |fill| {
        let mut tokens = vec![IM_START_ID, 7];
        tokens.resize(319, fill);
        tokens.push(IM_END_ID);
        tokens
    };
    let mut prompt = block(11);
    let now = std::time::Instant::now();
    let mut cache = StaticPrefixStateCache::new(2);
    cache.insert(Some("fixture"), &prompt, 320usize, now, 60);
    prompt.extend(block(12));
    prompt.extend([IM_START_ID, 8, 10, IM_END_ID]);
    let candidate = auto_system_prefix_tokens(&prompt, &[7]).unwrap();
    assert_eq!(cache.lookup_prefix(Some("fixture"), &prompt, candidate, now), Some(&320));
}

#[test]
fn a3_vision_policy_resolves_scope_and_write_permission_for_every_tier() {
    // A named generic tenant keeps its own scope and run, with its own lifetime.
    let generic = GenerateRequestExt {
        generic_prefix_cache_ttl_secs: Some(40),
        generic_prefix_cache_write: true,
        generic_prefix_cache_tenant: Some("acme".into()),
        generic_run_id: Some("run-1".into()),
        ..Default::default()
    };
    assert_eq!(
        VisionCachePolicy::for_request(&generic),
        VisionCachePolicy {
            tenant: Some("acme".into()),
            run_id: Some("run-1".into()),
            allow_read: true,
            write_ttl_secs: Some(40),
            run_generation: qwen4_cache::RunGeneration::default(),
        }
    );
    // Read-only generic request: same scope, nothing written.
    let read_only = GenerateRequestExt { generic_prefix_cache_write: false, ..generic.clone() };
    assert_eq!(VisionCachePolicy::for_request(&read_only).write_ttl_secs, None);
    // Write-disabled request admitted with a synthesised zero-TTL contract.
    let synth = a3_ext(Some(wave2a_contract(Some("acme"), Some("run-1"), false, 0)));
    let p = VisionCachePolicy::for_request(&synth);
    assert_eq!((p.tenant.as_deref(), p.write_ttl_secs), (Some("acme"), None));
    assert_eq!(VisionCachePolicy::for_request(&a3_ext(Some(wave2a_contract(Some("acme"), None, true, 60)))).write_ttl_secs, None, "ZDR");
    let ok = a3_ext(Some(wave2a_contract(Some("acme"), Some("run-1"), false, 60)));
    assert_eq!(VisionCachePolicy::for_request(&ok).write_ttl_secs, Some(60));
    let final_turn = GenerateRequestExt { final_turn: true, ..ok.clone() };
    assert_eq!(VisionCachePolicy::for_request(&final_turn).write_ttl_secs, None, "final turn");
    let blind = GenerateRequestExt {
        blind_cache_key: crate::tool_routing::BlindCacheKey::parse("AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA="),
        ..ok
    };
    assert_eq!(VisionCachePolicy::for_request(&blind).write_ttl_secs, None, "blind run");
    // No policy at all writes nothing to the shared scope.
    assert_eq!(VisionCachePolicy::for_request(&GenerateRequestExt::default()).write_ttl_secs, None);
}

#[test]
fn a3_vision_keys_take_the_resolved_generic_tenant() {
    let sha = [4u8; 32];
    let ext = GenerateRequestExt {
        generic_prefix_cache_tenant: Some("acme".into()),
        vision_inputs: Some(vec![crate::qwen4_vision::VisionImageInput::HashRef(sha)]),
        ..Default::default()
    };
    let policy = VisionCachePolicy::for_request(&ext);
    assert_eq!(vram_vision_key(policy.tenant.as_deref(), Some(&sha), 0), (Some("acme".into()), sha));
}

#[test]
fn p1_put_vision_fences_deleted_runs_under_lock() {
    let mut caches = wave2a_caches(None);
    let fence = caches.run_fence();
    let now = std::time::Instant::now();
    let admitted = a3_live_ticket(&fence, "acme", "run-del");
    // DELETE arrives after admission, before prewarm/post-turn `put_vision` runs.
    fence.delete("acme", "run-del", now);
    let policy = VisionCachePolicy {
        tenant: Some("acme".into()),
        run_id: Some("run-del".into()),
        allow_read: true,
        write_ttl_secs: Some(60),
        run_generation: admitted,
    };
    assert!(
        policy.fenced_device_claim(&fence, now).is_none(),
        "device vision claim must also be fenced after DELETE"
    );
    let out = caches.put_vision(&policy, &[4; 32], wave3b_emb()).expect("put");
    assert_eq!(
        out,
        qwen4_cache::ttl_session_cache::PutOutcome::SkippedDeletedRun,
        "put_vision must reject a run deleted after admission"
    );
    assert_eq!(caches.vision_bytes(), 0);
}

#[test]
fn f9_stage2_capture_failure_preserves_cached_stages_0_1_3_and_counts_completion() {
    let mut cache = SpecGraphCache::<[Option<u32>; CONCURRENT_SPEC_GRAPH_STAGES]>::default();
    let key = concurrent_spec_graph_key(16, 4, true, true, 1);
    // Warmup -> masked capture caches stages 0, 1, 3 with stage 2 missing.
    assert_eq!(cache.action(key, true, true, false), SpecGraphAction::Eager);
    assert_eq!(cache.action(key, true, true, false), SpecGraphAction::Capture);
    cache.insert(key, [Some(0), Some(1), None, Some(3)]);

    // First unmasked round attempts stage 2 capture, which fails -> mark_stage2_failed only!
    assert_eq!(cache.action(key, true, true, false), SpecGraphAction::Replay);
    let cached = *cache.get(key).expect("partial entry cached");
    assert_eq!(
        [0, 1, 2, 3].map(|g| plan_spec_stage_exec(
            SpecGraphAction::Replay,
            g,
            cached[g].is_some(),
            false,
            true,
            cache.is_stage2_failed(key),
        )),
        [SpecStageExec::Replay, SpecStageExec::Replay, SpecStageExec::Capture, SpecStageExec::Replay]
    );
    cache.mark_stage2_failed(key);
    assert!(cache.is_stage2_failed(key));

    // Subsequent unmasked rounds keep replaying stages 0, 1, 3 and run stage 2 Eager (no retry).
    assert_eq!(
        cache.action(key, true, true, false),
        SpecGraphAction::Replay,
        "stage-2 failure must keep the shape in Replay mode for stages 0/1/3"
    );
    let still_cached = *cache.get(key).expect("stages 0/1/3 must stay cached");
    assert_eq!(still_cached, [Some(0), Some(1), None, Some(3)]);
    assert_eq!(
        [0, 1, 2, 3].map(|g| plan_spec_stage_exec(
            SpecGraphAction::Replay,
            g,
            still_cached[g].is_some(),
            false,
            true,
            cache.is_stage2_failed(key),
        )),
        [SpecStageExec::Replay, SpecStageExec::Replay, SpecStageExec::Eager, SpecStageExec::Replay]
    );
    // Subsequent masked rounds also keep replaying stages 0, 1, 3 with MaskedEager stage 2.
    assert_eq!(
        [0, 1, 2, 3].map(|g| plan_spec_stage_exec(
            SpecGraphAction::Replay,
            g,
            still_cached[g].is_some(),
            true,
            true,
            cache.is_stage2_failed(key),
        )),
        [SpecStageExec::Replay, SpecStageExec::Replay, SpecStageExec::MaskedEager, SpecStageExec::Replay]
    );

    let src = super::GPU_ENGINE_PROD_SRC;
    let start = src.find("fn decode_concurrent_spec_step(").expect("spec step");
    let body = &src[start..start + src[start..].find("fn decode_concurrent_step(").expect("end")];
    let replay_arm = &body[body.find("SpecGraphAction::Replay => {").expect("replay arm")..];
    let replay_arm = &replay_arm[..replay_arm.find("SpecGraphAction::Capture => {").expect("capture arm")];
    assert!(
        !replay_arm.contains("mark_failed(graph_key)"),
        "stage-2 failure on an already-captured partial entry must NOT destroy stages 0/1/3 via mark_failed"
    );
    assert!(
        replay_arm.contains("mark_stage2_failed(graph_key)"),
        "stage-2 failure must isolate failure via mark_stage2_failed"
    );
    assert!(
        replay_arm.contains("concurrent_spec_graph_captures += 1"),
        "completing stage 2 into an existing partial entry must increment concurrent_spec_graph_captures"
    );
}

#[test]
fn f14_partial_ring_reanchors_after_cooldown_skip_ingest_or_prefix_miss() {
    // Case 1: slot's ring fell behind `pos` after cooldown skip-ingest (e.g. end=500, pos=548).
    let mut stale = Dflash2Coverage { from: 0, end: 500 };
    assert!(
        should_ingest_concurrent_ring_row(0, 32, Some(stale), 548, true),
        "V31 partial-ring mode must re-anchor a stale ring on the next ingested plain step"
    );
    assert!(
        !should_ingest_concurrent_ring_row(0, 32, Some(stale), 548, false),
        "legacy full-window mode must not ingest a gapped ring"
    );
    // After ingesting pos=548, coverage advances to [548, 549), which is immediately valid
    // for partial-ring speculation on the next tick (cur_pos = 549, kv_len = 550).
    stale.advance(548, 1);
    assert_eq!(stale, Dflash2Coverage { from: 548, end: 549 });
    assert!(stale.is_partial_valid(549));
    assert_eq!(stale.ctx_from(DFLASH2_SLIDING_WINDOW, 549), 548);

    // Case 2: prefix-restored slot with an empty ring (from=0, end=0) at pos=5120.
    let mut empty = Dflash2Coverage::default();
    assert!(
        should_ingest_concurrent_ring_row(3, 32, Some(empty), 5120, true),
        "V31 partial-ring mode must seed an empty prefix-restored ring on its first plain step"
    );
    empty.advance(5120, 1);
    assert!(empty.is_partial_valid(5121));
    assert_eq!(empty.ctx_from(DFLASH2_SLIDING_WINDOW, 5121), 5120);

    // Case 3: out-of-range slot or missing coverage entry is never ingested.
    assert!(!should_ingest_concurrent_ring_row(32, 32, Some(empty), 5121, true));
    assert!(!should_ingest_concurrent_ring_row(0, 32, None, 5121, true));

    // Verify `ingest_concurrent_ring_rows` actually uses `should_ingest_concurrent_ring_row`
    // with `dflash2_attn_partial_v31.is_some()` instead of permanently skipping `end != pos`.
    let src = super::GPU_ENGINE_PROD_SRC;
    let start = src.find("fn ingest_concurrent_ring_rows(").expect("ingest fn");
    let body = &src[start..start + src[start..].find("fn decode_concurrent_step(").expect("end")];
    assert!(
        body.contains("should_ingest_concurrent_ring_row("),
        "ingest_concurrent_ring_rows must delegate to should_ingest_concurrent_ring_row"
    );
    assert!(
        body.contains("V34_DFLASH2_ATTN_SLIDING_1X_QKT"),
        "ingest_concurrent_ring_rows must pass allow_partial_ring from V34_DFLASH2_ATTN_SLIDING_1X_QKT"
    );
}

#[test]
fn cache_mem_vision_slab_alloc_free_coalesce_and_drop() {
    let slab = std::sync::Arc::new(std::sync::Mutex::new(VisionSlabAllocator::new(32 * 1024)));
    let base = 0x1000_0000u64;
    let a = VisionSlabAllocation::allocate(&slab, base, 6000).expect("alloc a (8 KiB aligned)");
    let b = VisionSlabAllocation::allocate(&slab, base, 12000).expect("alloc b (12 KiB)");
    let c = VisionSlabAllocation::allocate(&slab, base, 12000).expect("alloc c (12 KiB)");
    assert_eq!(a.bytes(), 6000);
    assert_eq!(a.device_ptr(), base);
    assert_eq!(b.device_ptr(), base + 8192);
    assert_eq!(c.device_ptr(), base + 20480);
    assert_eq!(slab.lock().unwrap().allocated_bytes(), 32 * 1024);
    assert!(
        VisionSlabAllocation::allocate(&slab, base, 4096).is_none(),
        "exhausted slab returns None"
    );
    // Dropping middle + ends must coalesce back to full 32 KiB contiguous range.
    drop(b);
    drop(a);
    drop(c);
    assert_eq!(slab.lock().unwrap().allocated_bytes(), 0);
    let full = VisionSlabAllocation::allocate(&slab, base, 32 * 1024)
        .expect("coalesced slab supports full allocation");
    assert_eq!(full.device_ptr(), base);
}

#[test]
fn cache_mem_device_vision_cache_dedup_expired_eviction_and_claim_max() {
    use std::time::{Duration, Instant};

    let now = Instant::now();
    let mut cache: DeviceVisionCache<u64> = DeviceVisionCache::new(2, 200);
    let k1: VramVisionKey = (Some("t1".into()), [1u8; 32]);
    let k2: VramVisionKey = (Some("t1".into()), [2u8; 32]);
    let k3: VramVisionKey = (Some("t1".into()), [3u8; 32]);

    // Inserting duplicate (key, grid_thw) must replace rather than double-count `bytes`.
    cache.insert(
        k1.clone(),
        (1, 2, 2),
        10,
        100,
        Some(VisionRunClaim {
            run_id: Some("r1".into()),
            expires_at: now + Duration::from_secs(10),
        }),
    );
    cache.insert(
        k1.clone(),
        (1, 2, 2),
        11,
        100,
        Some(VisionRunClaim {
            run_id: Some("r1".into()),
            expires_at: now + Duration::from_secs(60),
        }),
    );
    assert_eq!(cache.bytes(), 100, "duplicate insert must not double-count bytes");

    // Shorter claim must NOT shrink an existing longer deadline.
    cache.claim(
        &k1,
        (1, 2, 2),
        VisionRunClaim {
            run_id: Some("r1".into()),
            expires_at: now + Duration::from_secs(5),
        },
    );
    assert!(cache.contains(&k1, (1, 2, 2), now + Duration::from_secs(30)));

    // Insert an expired entry, then a 3rd entry: expired entry must be evicted before live k1.
    cache.insert(
        k2.clone(),
        (1, 2, 2),
        20,
        100,
        Some(VisionRunClaim {
            run_id: Some("r2".into()),
            expires_at: now.checked_sub(Duration::from_secs(1)).unwrap_or(now),
        }),
    );
    cache.insert(
        k3.clone(),
        (1, 2, 2),
        30,
        100,
        Some(VisionRunClaim {
            run_id: Some("r3".into()),
            expires_at: now + Duration::from_secs(60),
        }),
    );
    assert!(
        cache.contains(&k1, (1, 2, 2), now),
        "live entry k1 must survive when expired entry k2 can be evicted"
    );
    assert!(cache.contains(&k3, (1, 2, 2), now));
    assert!(!cache.contains(&k2, (1, 2, 2), now));
}

#[test]
fn cache_mem_vision_policy_isolates_zdr_blind_and_scopes_prewarm() {
    let ext = GenerateRequestExt {
        generic_prefix_cache_tenant: Some("acme".into()),
        generic_prefix_cache_ttl_secs: Some(60),
        generic_prefix_cache_write: true,
        ..Default::default()
    };

    // Plain generic request gets tenant scope and read+write.
    let p_plain = VisionCachePolicy::for_request(&ext);
    assert!(p_plain.allow_read);
    assert_eq!(p_plain.tenant.as_deref(), Some("acme"));
    assert_eq!(p_plain.write_ttl_secs, Some(60));

    // Blind-key request must NEVER read or write plaintext vision caches.
    let mut blind_ext = ext.clone();
    blind_ext.blind_cache_key = Some(
        crate::tool_routing::BlindCacheKey::parse(
            "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=",
        )
        .unwrap(),
    );
    let p_blind = VisionCachePolicy::for_request(&blind_ext);
    assert!(!p_blind.allow_read);
    assert_eq!(p_blind.write_ttl_secs, None);
    assert_eq!(p_blind.tenant, None);

    // ZDR contract must NEVER read or write vision caches.
    let zdr_ext = GenerateRequestExt {
        contract: Some(crate::tool_routing::RequestContract {
            tool: crate::tool_routing::ToolId::new("chat"),
            release: "1".into(),
            run_id: Some("r1".into()),
            tenant_id: Some("acme".into()),
            priority: crate::tool_routing::RequestPriority::Interactive,
            zdr: true,
            cache_ttl_secs: 0,
            schema_hints: None,
            run_generation: qwen4_cache::RunGeneration::default(),
        }),
        ..Default::default()
    };
    let p_zdr = VisionCachePolicy::for_request(&zdr_ext);
    assert!(!p_zdr.allow_read);
    assert_eq!(p_zdr.write_ttl_secs, None);

    // Generic prewarm preserves explicit tenant scope (never stores under shared None).
    let p_prewarm = VisionCachePolicy::for_prewarm_scoped(
        None,
        Some("acme"),
        Some("run-9"),
        Some(120),
        qwen4_cache::RunGeneration::default(),
        false,
    );
    assert!(p_prewarm.allow_read);
    assert_eq!(p_prewarm.tenant.as_deref(), Some("acme"));
    assert_eq!(p_prewarm.run_id.as_deref(), Some("run-9"));
    assert_eq!(p_prewarm.write_ttl_secs, Some(120));

    // Blind prewarm is blocked from plaintext vision caches.
    let p_prewarm_blind = VisionCachePolicy::for_prewarm_scoped(
        None,
        Some("acme"),
        Some("run-9"),
        Some(120),
        qwen4_cache::RunGeneration::default(),
        true,
    );
    assert!(!p_prewarm_blind.allow_read);
    assert_eq!(p_prewarm_blind.write_ttl_secs, None);
}

#[test]
fn cache_mem_static_prefix_and_auto_hint_separate_read_from_write() {
    let mut ext = GenerateRequestExt {
        contract: Some(crate::tool_routing::RequestContract {
            tool: crate::tool_routing::ToolId::new("chat"),
            release: "1".into(),
            run_id: Some("run-1".into()),
            tenant_id: Some("acme".into()),
            priority: crate::tool_routing::RequestPriority::Interactive,
            zdr: false,
            cache_ttl_secs: 0, // x-perence-cache-write: false
            schema_hints: None,
            run_generation: qwen4_cache::RunGeneration::default(),
        }),
        ..Default::default()
    };
    // Read-only request must keep Auto-L1 read access (`Some((_, 0, false))`) instead of `None`.
    let pol = resolve_static_prefix_policy(&ext);
    assert_eq!(pol, Some((Some("acme"), 0, false)));

    // Final turn with positive TTL must also keep read access while disabling writes.
    ext.contract.as_mut().unwrap().cache_ttl_secs = 3600;
    ext.final_turn = true;
    assert_eq!(resolve_static_prefix_policy(&ext), Some((Some("acme"), 3600, false)));

    // Writable turn enables both read and write with full 3600s TTL.
    ext.final_turn = false;
    assert_eq!(resolve_static_prefix_policy(&ext), Some((Some("acme"), 3600, true)));
}

#[test]
fn cache_mem_static_prefix_and_dflash2_ring_purge_deleted_runs() {
    use std::time::{Duration, Instant};

    let now = Instant::now();
    let mut sp = StaticPrefixStateCache::new(8);
    let prefix: Vec<i32> = (0..64).collect();
    let mut prompt = prefix.clone();
    prompt.push(999);
    sp.insert_with_run(Some("acme"), Some("run-A"), &prefix, 42u32, now, 60);
    assert!(sp.lookup_prefix(Some("acme"), &prompt, 64, now).is_some());
    // Deleting run-A purges the static prefix entry immediately.
    assert_eq!(sp.release_run("acme", "run-A"), 1);
    assert!(sp.lookup_prefix(Some("acme"), &prompt, 64, now).is_none());

    // Idle expiry sweep removes expired entries.
    sp.insert_with_run(Some("acme"), Some("run-B"), &prefix, 99u32, now, 10);
    assert_eq!(sp.prune_expired(now + Duration::from_secs(11)), 1);

    // StaticPrefix DFlash2 ring with run claims is purged on DELETE /v1/cache/run/{id}.
    let mut lru: Dflash2RingLru<u32> = Dflash2RingLru::new(4);
    let id = dflash2_static_prefix_ring_id(Some("acme"), &prefix);
    let entry = Dflash2RingEntry {
        id: id.clone(),
        coverage: Dflash2Coverage { from: 0, end: 64 },
        allow_host_spill: true,
        expires_at: Some(now + Duration::from_secs(60)),
        run_claims: vec!["run-A".into()],
    };
    let _ = lru.insert(entry, 7u32, now);
    let purged = lru.purge_run("acme", "run-A");
    assert_eq!(purged.len(), 1);
    assert_eq!(purged[0].0.id, id);
}

#[test]
fn tdd_codex_2_ws_prefix_checkpoint_retains_run_claims_and_fences_deleted_runs() {
    use std::time::{Duration, Instant};

    let now = Instant::now();
    let tokens: Vec<i32> = (10..42).collect();

    // 1. DraftResidentPool must retain run claims and purge them on DELETE /v1/cache/run/{id}.
    let mut drafts: DraftResidentPool<u32> = DraftResidentPool::new(4);
    drafts.upsert_with_run((Some("acme"), Some("run-1"), "ses-a"), &tokens, 11, now, 60);
    drafts.upsert_with_run((Some("acme"), Some("run-2"), "ses-b"), &tokens, 22, now, 60);
    drafts.upsert_with_run((Some("other"), Some("run-1"), "ses-c"), &tokens, 33, now, 60);
    assert_eq!(drafts.release_run("acme", "run-1"), 1);
    assert!(drafts.lookup_longest_prefix(Some("acme"), "ses-a", &tokens, now).is_none());
    assert!(drafts.lookup_longest_prefix(Some("acme"), "ses-b", &tokens, now).is_some());
    assert!(drafts.lookup_longest_prefix(Some("other"), "ses-c", &tokens, now).is_some());

    // 2. Run deletion fence blocks deleted runs from writing new WS prefix checkpoints.
    let fence = qwen4_cache::RunDeletionFence::default();
    let run_gen = match fence.admit("acme", "run-1", now) {
        qwen4_cache::RunAdmission::Live(g) => g,
        qwen4_cache::RunAdmission::Deleted => panic!("fresh run must admit"),
    };
    assert!(ws_checkpoint_run_admitted(&fence, Some("acme"), Some("run-1"), run_gen));
    fence.delete("acme", "run-1", now + Duration::from_millis(1));
    assert!(!ws_checkpoint_run_admitted(&fence, Some("acme"), Some("run-1"), run_gen));
    // Unscoped/shared prefix (no run_id) remains admissible.
    assert!(ws_checkpoint_run_admitted(&fence, Some("acme"), None, run_gen));

    // 3. Run-scoped StaticPrefixStateCache entry must NOT be returned by iter_unexpired_shared
    //    (so hibernate_static_cache_to_bank can never persist private run history to disk).
    let mut sp: StaticPrefixStateCache<u32> = StaticPrefixStateCache::new(4);
    sp.insert_with_run(Some("acme"), Some("run-1"), &tokens, 77, now, 60);
    assert_eq!(sp.iter_unexpired_shared(now).count(), 0);
    assert_eq!(sp.release_run("acme", "run-1"), 1);

    // 4. Static audit: capture_ws_prefix_checkpoint must not suppress clippy, must check
    //    ws_checkpoint_run_admitted, and must pass spec.run_id into all retained caches.
    let src = include_str!("../prefix_and_caches.rs");
    let fn_start = src
        .find("fn capture_ws_prefix_checkpoint(")
        .expect("capture_ws_prefix_checkpoint");
    let fn_header = &src[fn_start.saturating_sub(120)..fn_start];
    assert!(
        !fn_header.contains("allow(clippy::"),
        "capture_ws_prefix_checkpoint must not suppress clippy::too_many_arguments"
    );
    let fn_end = fn_start + src[fn_start..].find("pub fn hibernate_caches(").unwrap_or(4000);
    let body = &src[fn_start..fn_end];
    assert!(body.contains("ws_checkpoint_run_admitted"));
    assert!(body.contains("insert_with_run(\n                            spec.tenant_id,\n                            spec.run_id,") || body.contains("insert_with_run(spec.tenant_id, spec.run_id"));
    assert!(body.contains("upsert_with_run("));
    assert!(body.contains("(spec.tenant_id, spec.run_id)"));
}

#[test]
fn cache_mem_blind_cache_keeps_two_slots_and_skips_post_tok0_overwrite() {
    assert!(!should_skip_post_tok0_l2_save(Some(100), 0, false));
    assert!(should_skip_post_tok0_l2_save(Some(100), 0, true));
    assert!(
        should_skip_post_tok0_l2_save(Some(100), 100, false),
        "restored at safe_depth must skip post-tok0 overwrite with generation cue"
    );
    assert!(should_skip_post_tok0_l2_save(Some(100), 120, false));
    assert!(!should_skip_post_tok0_l2_save(None, 50, false));
    assert_eq!(BLIND_CHECKPOINT_SLOTS.len(), 2);
}

#[test]
fn cache_mem_unified_prefix_radix_cache_hits_isolates_and_evicts() {
    use std::time::{Duration, Instant};

    let now = Instant::now();
    let mut radix: UnifiedPrefixRadixCache<u64> = UnifiedPrefixRadixCache::new(16, 64, 2);
    let p1: Vec<i32> = (0..32).collect();
    let p2: Vec<i32> = (100..132).collect();
    let p3: Vec<i32> = (200..232).collect();

    assert!(radix.insert((Some("t1"), Some("r1")), &p1, vec![0, 1], 111, now, 60).is_none());
    let mut query = p1.clone();
    query.push(999);
    let hit = radix.lookup_longest(Some("t1"), &query, now).expect("t1 radix hit");
    assert_eq!(hit.matched_tokens, 32);
    assert_eq!(*hit.ssm_slot_data, 111);
    // Tenant isolation: t2 must not see t1's prefix.
    assert!(radix.lookup_longest(Some("t2"), &query, now).is_none());

    // LRU eviction when max_ssm_checkpoints=2 is exceeded.
    assert!(radix.insert((Some("t1"), Some("r2")), &p2, vec![2, 3], 222, now, 60).is_none());
    // Touch p1 so p2 becomes LRU.
    let _ = radix.lookup_longest(Some("t1"), &query, now);
    let evicted = radix.insert((Some("t1"), Some("r3")), &p3, vec![4, 5], 333, now, 60);
    assert_eq!(evicted.map(|(_, c)| c.ssm_slot_data), Some(222));

    // Run deletion removes only matching run.
    let removed = radix.release_run("t1", "r1");
    assert_eq!(removed.len(), 1);
    assert_eq!(removed[0].1.ssm_slot_data, 111);

    // TTL expiry prunes remaining entry.
    let expired = radix.prune_expired(now + Duration::from_secs(61));
    assert_eq!(expired.len(), 1);
    assert!(radix.is_empty());
}

#[test]
fn cache_mem_dynamic_l2_pin_selects_ssm_c1_and_shared_kv_c4() {
    let gb10 = qwen4_core::HardwareProfile::gb10_spark();
    let rtx5090 = qwen4_core::HardwareProfile::rtx_5090();
    let ssm_bytes = 60 * 1024 * 1024;
    let kv_bytes = 64 * 1024 * 1024;

    // GB10 (24 MiB L2, pin_ssm_in_l2=false): C=1 stays unpinned so full 24 MiB L2 serves
    // prefill GEMMs and decode weights (never pins unused 8 MiB hc_streams, never EvictFirst).
    assert_eq!(
        plan_dynamic_l2_pin(&gb10, 1, ssm_bytes, false, 0),
        DynamicL2PinPlan::Unpin
    );
    // GB10 C=2..3 unpins.
    assert_eq!(
        plan_dynamic_l2_pin(&gb10, 2, ssm_bytes, true, kv_bytes),
        DynamicL2PinPlan::Unpin
    );
    // GB10 C>=4 with shared prefix KV pins 16 MiB shared prefix KV.
    assert_eq!(
        plan_dynamic_l2_pin(&gb10, 4, ssm_bytes, true, kv_bytes),
        DynamicL2PinPlan::PinSharedPrefixKv {
            bytes: 16 * 1024 * 1024
        }
    );
    // Discrete RTX 5090 (96 MiB L2, pin_ssm_in_l2=true): C=1 pins full 60 MiB dual-bank SSM.
    assert_eq!(
        plan_dynamic_l2_pin(&rtx5090, 1, ssm_bytes, false, 0),
        DynamicL2PinPlan::PinSsm { bytes: ssm_bytes }
    );
}

#[test]
fn cache_mem_mapped_slice_packer_and_kv_16row_descs() {
    let mut arena = vec![0u8; 4096];
    let mut packer = MappedSlicePacker::new();
    assert!(packer.push(&mut arena, 0xAAAA_0000, &[1, 2, 3, 4]));
    assert!(packer.push(&mut arena, 0xBBBB_0000, &[5, 6, 7, 8, 9]));
    packer.write_headers(&mut arena);
    assert_eq!(packer.len(), 2);
    let slices: Vec<_> = packer.slices().collect();
    assert_eq!(slices[0].0, 0xAAAA_0000);
    assert_eq!(slices[0].1 % 16, 0);
    assert_eq!(&arena[slices[0].1..slices[0].1 + slices[0].2], &[1, 2, 3, 4]);
    assert_eq!(slices[1].0, 0xBBBB_0000);
    assert_eq!(slices[1].1 % 16, 0);
    assert_eq!(&arena[slices[1].1..slices[1].1 + slices[1].2], &[5, 6, 7, 8, 9]);

    let copies = vec![KvPageCopy {
        src_row: 16,
        dst_row: 64,
        rows: 40,
    }];
    let descs = expand_kv_copy_descs_16row(&copies);
    assert_eq!(
        descs,
        vec![[16, 64, 16, 0], [32, 80, 16, 0], [48, 96, 8, 0]]
    );
}

#[test]
fn cache_mem_qsa_pooled_k_session_payload_roundtrip_and_spans() {
    let sizes = CaptureSizes {
        kv_layer_bytes: 32,
        num_full_layers: 10,
        mtp: false,
        ssm_bytes: 64,
        conv_bytes: 32,
        ple_conv_bytes: None,
        hc_bytes: 16,
    };
    let qsa_bytes = 10 * 4 * QSA_HEAD_DIM * 2; // 16 tokens = 4 blocks = 10 KiB
    let spans = plan_capture_spans_with_qsa(sizes, Some(qsa_bytes), 16);
    assert_eq!(spans.qsa_valid_len, 16);
    assert_eq!(spans.qsa_pooled_k.as_ref().map(|r| r.len()), Some(qsa_bytes));

    let raw_buf = vec![0x5Au8; spans.total];
    let state = RawCapturedSessionState {
        buf: raw_buf,
        spans,
        tool_id: "sess".into(),
        release: "r1".into(),
        prompt_tokens: (0..16).collect(),
        next_rope_pos: 16,
        kv_dtype: KvCacheDType::FP8E4M3,
        num_full_layers: 10,
        num_linear_layers: 30,
        weights_fingerprint: 0xDEAD_BEEF_CAFE_BABEu64,
    }
    .build_state()
    .expect("build state with QSA");
    assert_eq!(state.qsa_valid_len(), 16);
    assert_eq!(state.qsa_pooled_k().len(), qsa_bytes);
    assert!(snapshot_weights_match(
        state.header(),
        0xDEAD_BEEF_CAFE_BABEu64
    ));

    let encoded = encode_session_payload(&state);
    let decoded = decode_session_payload(&encoded).expect("decode state with QSA");
    assert_eq!(decoded.qsa_valid_len(), 16);
    assert_eq!(decoded.qsa_pooled_k(), state.qsa_pooled_k());
    assert!(snapshot_weights_match(
        decoded.header(),
        0xDEAD_BEEF_CAFE_BABEu64
    ));
}

#[test]
fn cache_mem_vram_tool_bank_lru_remove_reclaims_bytes() {
    let mut lru = VramToolBankLru::new(1024);
    let k1 = qwen4_cache::ToolStateKey::new("t1", "1");
    let k2 = qwen4_cache::ToolStateKey::new("t2", "1");
    assert!(lru.insert(k1.clone(), 400).is_empty());
    assert!(lru.insert(k2.clone(), 400).is_empty());
    assert_eq!(lru.used_bytes, 800);
    assert!(lru.remove(&k1));
    assert_eq!(lru.used_bytes, 400);
    assert!(!lru.remove(&k1));
}

#[test]
fn cache_mem_cuda_engine_invariants_source_check() {
    let src = super::GPU_ENGINE_PROD_SRC;

    // F (P0): resume_bg_prefill_from_slot must invalidate QSA indexer cache.
    let r_start = src
        .find("fn resume_bg_prefill_from_slot(\n        &mut self,\n        pool: &ConcurrentGpuPool,")
        .expect("resume fn");
    let r_body = &src[r_start..r_start + 1200];
    assert!(r_body.contains("self.invalidate_qsa();"));
    assert!(r_body.contains("self.mtp_kv_valid_len = 0;"));

    // P0 #6: bake_tool_state must stamp weights_fingerprint.
    let b_start = src.find("pub fn bake_tool_state(").expect("bake fn");
    let b_body = &src[b_start..b_start + 500];
    assert!(b_body.contains(".with_weights_fingerprint(self.weights_fingerprint)"));

    // P0 #3: capture_decode_graphs takes ssm_bank and captures tail_no_lmhead.
    let g_start = src.find("fn capture_decode_graphs(&mut self, ssm_bank: usize)").expect("graph fn");
    let g_end = src[g_start..]
        .find("fn ensure_decode_step_pinned(")
        .expect("graph fn end");
    let g_body = &src[g_start..g_start + g_end];
    assert!(g_body.contains("self.linear_ckpt_ctx("));
    assert!(g_body.contains("tail_no_lmhead"));

    // P1 #15: engine vision methods lock run_scoped.vision, not session_caches.
    let v_start = src.find("pub fn lookup_vision_cache_hash(").expect("vision fn");
    let v_end = src[v_start..].find("pub fn reset_request_state(").expect("vision end");
    let v_body = &src[v_start..v_start + v_end];
    assert!(
        !v_body.contains("lock_session_caches("),
        "engine vision methods must lock run_scoped.vision directly, never session_caches"
    );

    // Item B: boot L2 pin runs strictly AFTER DFlash2 graph capture.
    let df_pos = src.find("engine.ensure_dflash2_graph(false);").expect("dflash2 capture");
    let pin_pos = src.find("engine.apply_boot_l2_pin();").expect("boot l2 pin");
    assert!(pin_pos > df_pos, "L2 pinning must occur after DFlash2 graph capture");

    // P2 #19: capture_live_state uses reaped capped pool push, not uncapped push.
    let c_start = src.find("fn capture_live_state(").expect("capture fn");
    let c_body = &src[c_start..c_start + 1200];
    assert!(c_body.contains("push_pinned_buf_reaped("));

    // Opus P1 #1: try_launch_kv_ssm_transfer_fused synchronizes and records kv_transfer_done.
    let kv_start = src
        .find("fn try_launch_kv_ssm_transfer_fused(")
        .expect("kv transfer fn");
    let kv_end = src[kv_start..]
        .find("fn copy_prefill_state_to_slot(")
        .expect("kv transfer end");
    let kv_body = &src[kv_start..kv_start + kv_end];
    assert!(kv_body.contains("self.kv_transfer_in_flight"));
    assert!(kv_body.contains("ev.synchronize()?"));
    assert!(kv_body.contains("ev.record_on_raw(stream)"));

    // Opus P1 #2: stage_concurrent_slot_tables validates all page tables before queueing and
    // commits pool.row_slots only after flush_mapped_ctrl_slices succeeds.
    let st_start = src
        .find("fn stage_concurrent_slot_tables(")
        .expect("stage fn");
    let st_end = src[st_start..]
        .find("fn partition_concurrent_spec_rows(")
        .expect("stage end");
    let st_body = &src[st_start..st_start + st_end];
    let val_pos = st_body.find("r.page_table.len() > pool.max_pages_per_seq").expect("pre-validate");
    let push_pos = st_body.find("push_mapped_ctrl_slice(").expect("push");
    let flush_pos = st_body.find("flush_mapped_ctrl_slices(stream)").expect("flush");
    let commit_pos = st_body.find("pool.row_slots = slots;").expect("commit");
    assert!(val_pos < push_pos && push_pos < flush_pos && flush_pos < commit_pos);

    // Opus P1 #4: restore_single_stream_l2_persist releases GB10 C>=4 KV pin when returning to C=1.
    let l2_start = src
        .find("fn restore_single_stream_l2_persist(")
        .expect("restore l2 fn");
    let l2_end = src[l2_start..].find("fn invalidate_qsa(").expect("restore l2 end");
    let l2_body = &src[l2_start..l2_start + l2_end];
    assert!(l2_body.contains("if desired == super::DynamicL2PinPlan::Unpin"));
    assert!(l2_body.contains("self.release_single_stream_l2_persist();"));
}

#[test]
fn opus_p1_3_blind_cache_slot_alternation_is_per_run_isolated() {
    let blind = EngineBlindCache::new(16 * 1024 * 1024, 0xABCD, Arc::default());
    let key_a = track_g_key(0x11);
    let key_b = track_g_key(0x22);
    let contract_a = wave2a_contract(Some("tenant-a"), Some("run-a"), false, 300);
    let contract_b = wave2a_contract(Some("tenant-b"), Some("run-b"), false, 300);

    let toks_a1: Vec<i32> = (0..16).collect();
    let toks_a2: Vec<i32> = (0..24).collect();
    let toks_b1: Vec<i32> = (100..116).collect();
    let p_a1 = encode_session_payload(&wave4b_raw_state(&toks_a1).build_state().unwrap());
    let p_a2 = encode_session_payload(&wave4b_raw_state(&toks_a2).build_state().unwrap());
    let p_b1 = encode_session_payload(&wave4b_raw_state(&toks_b1).build_state().unwrap());

    // Seal run-A slot 0, interleave run-B (must NOT shift run-A's counter!), then seal run-A slot 1.
    blind
        .seal_checkpoint(
            &key_a,
            &contract_a,
            Some(1),
            BlindPrefix {
                tokens: &toks_a1,
                image_hashes: &[],
                mrope_positions: &[],
            },
            &p_a1,
            1000,
        )
        .unwrap();
    blind
        .seal_checkpoint(
            &key_b,
            &contract_b,
            Some(1),
            BlindPrefix {
                tokens: &toks_b1,
                image_hashes: &[],
                mrope_positions: &[],
            },
            &p_b1,
            1001,
        )
        .unwrap();
    blind
        .seal_checkpoint(
            &key_a,
            &contract_a,
            Some(1),
            BlindPrefix {
                tokens: &toks_a2,
                image_hashes: &[],
                mrope_positions: &[],
            },
            &p_a2,
            1002,
        )
        .unwrap();

    // Both run-A checkpoints must coexist: query matching only toks_a1 (diverging at tok 16)
    // still recovers slot 0, while query matching toks_a2 recovers slot 1!
    let mut diverged = toks_a1.clone();
    diverged.extend_from_slice(&[999, 998, 997]);
    let hit_a1 = blind
        .open_checkpoint(
            &key_a,
            &contract_a,
            Some(1),
            BlindPrefix {
                tokens: &diverged,
                image_hashes: &[],
                mrope_positions: &[],
            },
            1003,
        )
        .expect("interleaved run-B must not cause run-A seal 2 to overwrite run-A slot 0");
    assert_eq!(hit_a1.header().prompt_token_len, 16);

    let mut extended = toks_a2.clone();
    extended.push(555);
    let hit_a2 = blind
        .open_checkpoint(
            &key_a,
            &contract_a,
            Some(1),
            BlindPrefix {
                tokens: &extended,
                image_hashes: &[],
                mrope_positions: &[],
            },
            1003,
        )
        .expect("run-A slot 1 must also exist");
    assert_eq!(hit_a2.header().prompt_token_len, 24);
}

#[test]
fn tdd_multimodal_chunked_prefill_and_async_vision_l3() {
    let src = super::GPU_ENGINE_PROD_SRC;
    // 1. supports_chunked_bg_prefill must NOT block multimodal requests (`images.is_empty()`).
    let sup_start = src
        .find("fn supports_chunked_bg_prefill(&self, job: &ConcurrentJob) -> bool {")
        .expect("supports_chunked_bg_prefill");
    let sup_body = &src[sup_start..sup_start + 300];
    assert!(
        sup_body.contains("self.engine.vision.is_some()")
            && !sup_body.contains("&& job.input.images.is_empty()"),
        "multimodal prompts must enter chunked background prefill whenever vision encoder is present"
    );
    // 2. BgPrefillCursor must hold vision embedding state across chunks.
    let cur_start = src.find("struct BgPrefillCursor {").expect("BgPrefillCursor");
    let cur_end = cur_start + src[cur_start..].find("\n    }").expect("BgPrefillCursor end");
    let cur_body = &src[cur_start..cur_end];
    assert!(
        cur_body.contains("mm_embeds_ptr") && cur_body.contains("mm_slots_all"),
        "BgPrefillCursor must keep VRAM vision embeddings and mm_slots across chunks"
    );
    // 3. store_new_vision_embeddings must NOT block the GPU worker thread with backend.synchronize().
    let vis_start = src
        .find("fn store_new_vision_embeddings(")
        .expect("store_new_vision_embeddings");
    let vis_body = &src[vis_start..vis_start + 1500];
    assert!(
        !vis_body.contains("self.backend.synchronize()?;"),
        "store_new_vision_embeddings must copy asynchronously on a DMA stream off the TTFT/worker path"
    );
}

#[test]
fn tdd_stage2_dflash2_snapshot_compat_and_prefill_chunk_guards() {
    // 0. Pure truth table for snapshot_requires_mtp_kv.
    assert!(!snapshot_requires_mtp_kv(false, false, false));
    assert!(!snapshot_requires_mtp_kv(true, true, false));
    assert!(snapshot_requires_mtp_kv(true, false, false));
    assert!(snapshot_requires_mtp_kv(true, true, true));

    // 1. When DFlash2 is loaded without `dflash2_sync_mtp`, MTP prefill is skipped so live
    //    snapshots have `has_mtp_kv = false`. Snapshot compatibility must NOT reject them!
    let src = super::GPU_ENGINE_PROD_SRC;
    let bg_start = src
        .find("fn step_bg_prefill_chunk(")
        .expect("step_bg_prefill_chunk");
    let bg_end = bg_start + 3500;
    let bg_body = &src[bg_start..bg_end];
    assert!(
        !bg_body.contains("let mtp_active = self.mtp.is_some() && self.config.mtp_steps > 0;"),
        "step_bg_prefill_chunk must not require has_mtp_kv when concurrent decode skips MTP prefill"
    );

    let l1_start = src
        .find("fn l1_prefix_hint(&mut self, job: &ConcurrentJob)")
        .expect("l1_prefix_hint");
    let l1_body = &src[l1_start..l1_start + 700];
    assert!(
        !l1_body.contains("mtp_active: engine.mtp.is_some() && engine.config.mtp_steps > 0,"),
        "l1_prefix_hint must check snapshot_requires_mtp_kv, not raw mtp_steps > 0"
    );

    // 2. active_prefill_chunk must NOT shrink below base (256 on GB10 UMA) via ecu_model,
    //    otherwise 181-token short JSON prompts get shunted into serial 20-tick bg_prefill!
    let ap_start = src
        .find("fn active_prefill_chunk(&self, decoding: usize, base_chunk: usize) -> usize {")
        .expect("active_prefill_chunk");
    let ap_body = &src[ap_start..ap_start + 900];
    assert!(
        !ap_body.contains("plan_prefill_chunk("),
        "active_prefill_chunk must not shrink short-prompt threshold below base via plan_prefill_chunk"
    );

    // 3. Mixed prefill+decode uses `plan_mixed_prefill_tokens` (capped to 384 tokens in burst
    //    mode so active decode streams advance on every pass instead of stalling ~496 ms).
    let mix_start = src
        .find("let piggyback_p = plan_mixed_prefill_tokens_for_hw(")
        .expect("piggyback_p");
    let mix_body = &src[mix_start..mix_start + 220];
    assert!(
        mix_body.contains("bg.burst_mode"),
        "mixed prefill must pass bg.burst_mode to plan_mixed_prefill_tokens"
    );
}

#[test]
fn v13_p0_generic_session_save_tag_isolates_unrelated_prompts_but_joins_same_conversation() {
    let turn1: Vec<i32> = (100..500).collect();
    let mut turn2 = turn1.clone();
    turn2.extend(900..950);
    let unrelated: Vec<i32> = (5000..5400).collect();

    let tag_t1 = session_save_tag("__generic_turns__", &turn1);
    let tag_t2 = session_save_tag("__generic_turns__", &turn2);
    let tag_other = session_save_tag("__generic_turns__", &unrelated);
    assert_eq!(tag_t1, tag_t2, "multi-turn continuation must share tag to join Turn 1 save");
    assert_ne!(tag_t1, tag_other, "unrelated generic prompts must never block each other");
    // Explicit contract run_ids keep exact tag.
    assert_eq!(session_save_tag("explicit-run-42", &turn1), "explicit-run-42");
}

#[test]
fn v14_u3_live_single_prefix_match_invariants_and_isolation() {
    let mut ext = GenerateRequestExt {
        generic_prefix_cache_ttl_secs: Some(300),
        generic_prefix_cache_write: true,
        ..GenerateRequestExt::default()
    };
    assert!(can_read_live_single_prefix(&ext, false, false));
    assert_eq!(
        live_single_prefix_write_ttl(&ext, false, false),
        Some(std::time::Duration::from_secs(300))
    );
    assert!(!can_read_live_single_prefix(&ext, true, false));
    assert_eq!(live_single_prefix_write_ttl(&ext, true, false), None);
    assert!(!can_read_live_single_prefix(&ext, false, true));
    assert_eq!(live_single_prefix_write_ttl(&ext, false, true), None);

    // Cache-write disabled or final_turn allows read-only hits while forbidding retention.
    ext.generic_prefix_cache_write = false;
    assert!(can_read_live_single_prefix(&ext, false, false));
    assert_eq!(live_single_prefix_write_ttl(&ext, false, false), None);
    ext.generic_prefix_cache_write = true;
    ext.final_turn = true;
    assert!(can_read_live_single_prefix(&ext, false, false));
    assert_eq!(live_single_prefix_write_ttl(&ext, false, false), None);
    ext.final_turn = false;

    // Zero generic TTL blocks both read and write retention.
    ext.generic_prefix_cache_ttl_secs = Some(0);
    assert!(!can_read_live_single_prefix(&ext, false, false));
    assert_eq!(live_single_prefix_write_ttl(&ext, false, false), None);
    ext.generic_prefix_cache_ttl_secs = Some(300);

    ext.blind_cache_key = Some(track_g_key(0x07));
    assert!(!can_read_live_single_prefix(&ext, false, false));
    assert_eq!(live_single_prefix_write_ttl(&ext, false, false), None);
    ext.blind_cache_key = None;

    // ZDR contract blocks both read and write; TTL=0 contract blocks write; positive TTL allows both.
    ext.contract = Some(wave2a_contract(Some("tenant-a"), Some("run-1"), true, 300));
    assert!(!can_read_live_single_prefix(&ext, false, false));
    assert_eq!(live_single_prefix_write_ttl(&ext, false, false), None);
    ext.contract = Some(wave2a_contract(Some("tenant-a"), Some("run-1"), false, 0));
    assert!(can_read_live_single_prefix(&ext, false, false));
    assert_eq!(live_single_prefix_write_ttl(&ext, false, false), None);
    ext.contract = Some(wave2a_contract(Some("tenant-a"), Some("run-1"), false, 300));
    assert!(can_read_live_single_prefix(&ext, false, false));
    assert_eq!(
        live_single_prefix_write_ttl(&ext, false, false),
        Some(std::time::Duration::from_secs(300))
    );
    assert_eq!(live_single_prefix_tenant_scope(&ext).as_deref(), Some("tenant-a"));

    let now = std::time::Instant::now();
    let live = LiveSinglePrefix {
        tokens: vec![10, 20, 30, 40, 50],
        next_rope_pos: 5,
        tenant_scope: Some("tenant-a".to_string()),
        run_id: None,
        weights_fingerprint: 0xDEAD_BEEF,
        expires_at: Some(now + std::time::Duration::from_secs(60)),
    };
    let next_prompt = vec![10, 20, 30, 40, 50, 60, 70];

    // Exact prefix match beats equal or smaller L2 snapshot depth (0 ms VRAM vs HostRam copy).
    assert_eq!(
        match_live_single_prefix(Some(&live), &next_prompt, Some("tenant-a"), 0xDEAD_BEEF, 5, 4, now),
        Some(5)
    );
    assert_eq!(
        match_live_single_prefix(Some(&live), &next_prompt, Some("tenant-a"), 0xDEAD_BEEF, 5, 5, now),
        Some(5)
    );
    // Expired prefix must never be reused.
    assert_eq!(
        match_live_single_prefix(
            Some(&live),
            &next_prompt,
            Some("tenant-a"),
            0xDEAD_BEEF,
            5,
            0,
            now + std::time::Duration::from_secs(60),
        ),
        None
    );
    // If an external snapshot is strictly deeper, defer to the deeper snapshot.
    assert_eq!(
        match_live_single_prefix(Some(&live), &next_prompt, Some("tenant-a"), 0xDEAD_BEEF, 5, 6, now),
        None
    );
    // Strict tenant isolation.
    assert_eq!(
        match_live_single_prefix(Some(&live), &next_prompt, Some("tenant-b"), 0xDEAD_BEEF, 5, 0, now),
        None
    );
    assert_eq!(
        match_live_single_prefix(Some(&live), &next_prompt, None, 0xDEAD_BEEF, 5, 0, now),
        None
    );
    // Weights fingerprint and cur_pos parity required.
    assert_eq!(
        match_live_single_prefix(Some(&live), &next_prompt, Some("tenant-a"), 0x1234, 5, 0, now),
        None
    );
    assert_eq!(
        match_live_single_prefix(Some(&live), &next_prompt, Some("tenant-a"), 0xDEAD_BEEF, 4, 0, now),
        None
    );
    // Strict prefix required (`live.len() < prompt.len()`) so tok0 logits are always computed.
    assert_eq!(
        match_live_single_prefix(Some(&live), &[10, 20, 30, 40, 50], Some("tenant-a"), 0xDEAD_BEEF, 5, 0, now),
        None
    );
    // Token mismatch rejects reuse.
    assert_eq!(
        match_live_single_prefix(Some(&live), &[10, 20, 99, 40, 50, 60], Some("tenant-a"), 0xDEAD_BEEF, 5, 0, now),
        None
    );

    // Speculative early-stop commit count:
    // - EOS draft at j=2 (`accepted = 3`, `verify_b = 8`): commit `[cur_tok, d0, d1]` (`adv = 3`), excluding EOS.
    assert_eq!(spec_early_stop_commit_adv(3, true, 8), Some(3));
    // - EOS draft at j=0 (`accepted = 1`, `verify_b = 8`): commit `[cur_tok]` (`adv = 1`).
    assert_eq!(spec_early_stop_commit_adv(1, true, 8), Some(1));
    // - Non-EOS stop (`max_tokens` or `corr == EOS`) with `accepted = 2`, `verify_b = 8`: commit `[cur_tok, d0, d1]` (`adv = 3`).
    assert_eq!(spec_early_stop_commit_adv(2, false, 8), Some(3));
    // - Non-EOS stop on final draft `j = k - 1` (`accepted = 7`, `verify_b = 8`): commit all `8` (`adv = 8`).
    assert_eq!(spec_early_stop_commit_adv(7, false, 8), Some(8));
    // - Out-of-bounds rejected safely.
    assert_eq!(spec_early_stop_commit_adv(8, false, 8), None);
    assert_eq!(spec_early_stop_commit_adv(0, true, 8), None);
}

#[test]
fn v15_b3_qsa_indexer_bf16_cache_bytes_and_dispatch() {
    let mib = 1024 * 1024;
    assert_eq!(qsa_indexer_cache_bytes_bf16(131_072), 400 * mib);
    assert_eq!(qsa_indexer_cache_bytes_bf16(32_768), 100 * mib);
    assert_eq!(qsa_indexer_cache_bytes_bf16(32_768) * 2, qsa_indexer_cache_bytes(32_768));

    assert!(should_use_v34_qsa_bf16_cache(true, true, true));
    assert!(!should_use_v34_qsa_bf16_cache(false, true, true));
    assert!(!should_use_v34_qsa_bf16_cache(true, false, true));
    assert!(!should_use_v34_qsa_bf16_cache(true, true, false));

    let src = super::GPU_ENGINE_PROD_SRC;
    for sym in [
        "qsa_indexer_prep_pool_mrope3d_fp8_v35_sm120",
        "qsa_indexer_score_topk_tc_fp8_v35_sm120",
        "qsa_indexer_score_topk_tc_fp8_bm32_1pass_v36_sm120",
    ] {
        assert!(src.contains(sym), "gpu_engine.rs must wire {sym}");
    }
}

#[test]
fn v15_b5_decode_splitkv_48sm_and_uma_zero_copy_engram() {
    // 48-SM GB10 UMA with batched4 (B <= 4): 24 splits lights up 2*24 = 48 CTAs (100% SMs)
    // while staying inside existing splitkv_out capacity (4*16*24 = 1536 <= 8*16*16 = 2048).
    for b in 1..=4 {
        assert_eq!(decode_full_attn_tc_splits_for_hw(b, 48, true, true), 24);
    }
    for b in 5..=8 {
        assert_eq!(decode_full_attn_tc_splits_for_hw(b, 48, true, true), 16);
    }
    // Discrete RTX 5090 (170 SMs): 32 splits for b <= 4 (64 CTAs, 2x KV-scan bandwidth),
    // keeping 16 splits for b = 5..=8 so splitkv_out stays within [8, 16, 16, 256] capacity.
    for b in 1..=4 {
        assert_eq!(decode_full_attn_tc_splits_for_hw(b, 170, false, true), 32);
    }
    for b in 5..=8 {
        assert_eq!(decode_full_attn_tc_splits_for_hw(b, 170, false, true), 16);
    }
    // Zero-copy HostNumaVmmBuffer Engram only on unified memory when supported.
    assert!(should_use_uma_zero_copy_engram(true, true));
    assert!(!should_use_uma_zero_copy_engram(true, false));
    assert!(!should_use_uma_zero_copy_engram(false, true));
    // Multi-slot paged attention emits p_out16 directly on sm120.
    assert!(should_use_paged_multi_slot_out16(true));
    assert!(!should_use_paged_multi_slot_out16(false));
}

#[test]
fn wave4_11_total_victory_icache_router_shared_down_c4_and_ss_tdd() {
    let v33 = super::SM120_ALL_CUDA_SRC;
    let v31 = super::SM120_ALL_CUDA_SRC;
    let v30 = super::SM120_ALL_CUDA_SRC;
    let levers = super::SM120_ALL_CUDA_SRC;
    let prod_src = super::GPU_ENGINE_PROD_SRC;

    // 1. V33/V31/V30 LM-head top-32 epilogue loops must use `#pragma unroll 1` to eliminate
    //    the 35,416-instruction (566 KiB) L1 I-cache thrash (`597 us -> ~80 us` on v33,
    //    `921 us -> ~260 us` on v31/v30).
    for (name, src, anchor) in [
        ("v33", &v33, "void dflash2_shortlist_lmhead_w4a4_v33_sm120("),
        ("v31", &v31, "void lmhead_nvfp4_w4a4_topk32_masked_v31_sm120("),
        ("v30", &v30, "void lmhead_nvfp4_w4a4_topk32_v30_sm120("),
    ] {
        let fn_body = &src[src.find(anchor).expect("lmhead anchor")..];
        let fn_end = fn_body.find("pdl_launch_dependents();\n}").unwrap_or(fn_body.len());
        let body = &fn_body[..fn_end];
        assert!(
            body.contains("#pragma unroll 1\n                for (int r = 0; r < WARP_ROWS; ++r)")
                || body.contains("#pragma unroll 1\n        for (int r = 0; r < WARP_ROWS; ++r)"),
            "{name} must use `#pragma unroll 1` on WARP_ROWS top-32 epilogue loop"
        );
        assert!(
            !body.contains("#pragma unroll\n                for (int r = 0; r < WARP_ROWS; ++r)"),
            "{name} must not fully unroll WARP_ROWS top-32 epilogue loop"
        );
        assert!(
            !body.contains("#pragma unroll\n        for (int r = 0; r < WARP_ROWS; ++r)"),
            "{name} must not fully unroll WARP_ROWS final sort loop"
        );
    }

    // 2. Zero-barrier warp-per-token MoE router covers B >= 9 (eliminating 39.6 us * 40 =
    //    1.58 ms/round fast_hist_v13 + PDL stall on B = 9..63!).
    assert!(should_use_prefill_warp_moe_router(true, 9, true));
    assert!(should_use_prefill_warp_moe_router(true, 48, true));
    assert!(!should_use_prefill_warp_moe_router(true, 8, true));

    // 3. Hardware W4A4 `shared_down_w4a4_gated_v36_sm120` + BM<=64 single-pass `nvfp4_w4a4_small_n_v36_sm120`
    //    covering N <= 8192 at B = 9..64 (replaces 16-CTA cuBLASLt 128x128 & 36 us BF16 shared_down).
    assert!(
        levers.contains("void shared_down_w4a4_gated_v36_sm120("),
        "pro6000 levers must define hardware W4A4 shared_down_w4a4_gated_v36_sm120"
    );
    assert!(
        should_use_small_n_w4a4_v36(48, 2048, 2048, 188, false),
        "PRO 6000 B=48 N=2048 must use single-pass BM<=64 W4A4 instead of 16-CTA cuBLASLt 128x128"
    );
    assert!(
        should_use_small_n_w4a4_v36(48, 4096, 2048, 188, false),
        "PRO 6000 B=48 N=4096 must use single-pass BM<=64 W4A4 instead of 32-CTA cuBLASLt 128x128"
    );
    assert!(
        !should_use_small_n_w4a4_v36(128, 2048, 2048, 188, false),
        "B >= 65 N >= 1024 stays on cuBLASLt W4A4"
    );

    // 4. Plain prose C=4 with K=2 never enters spec (keeps C=4 plain at ~870 tok/s & Mixed Stress
    //    < 45 ms max pause), while grammar/tool C=4 still specs inside B<=8!
    let mut hp = HardwareProfile::rtx_5090();
    hp.sm_count = 188;
    let model = crate::adaptive_ecu::BlackwellCostModel::from_profile(&hp, 8);
    let mut timers = crate::adaptive_ecu::OnlineStepTimers::default();
    timers.record_plain_step(4, 4.45);
    timers.record_verify_round_k(4, 2, 7.3);
    let tr_cold = SlotSpecTracker::default();
    let ctx_plain = EcuSpecGateCtx {
        active_c: 4,
        k: 2,
        has_grammar: false,
        unified: false,
        timers: &timers,
        model: &model,
        energy_multiplier: 1.0,
    };
    assert!(
        !ecu_slot_allow_spec_with_energy(&tr_cold, &ctx_plain),
        "PRO 6000 plain C=4 with K=2 must stay on fast fused plain B=4 instead of slower K=2 spec"
    );
    let ctx_gram = EcuSpecGateCtx { has_grammar: true, ..ctx_plain };
    assert!(
        ecu_slot_allow_spec_with_energy(&tr_cold, &ctx_gram),
        "PRO 6000 grammar/tool C=4 with K=2 still uses B<=8 spec"
    );

    // 5. Strict JSON C=1 keeps fast B=4 inside <think> and promotes to full B=8 outside <think>.
    assert!(
        prod_src.contains("!is_in_think_prose(plan_ctx.lookahead_text, self.dflash2_pacing.think_open_at_start)"),
        "has_active_structured_c1 must exclude <think> prose so JSON C=1 uses fast B=4 during thinking"
    );

    // 6. PRO 6000 single-stream prose uses fast B=4 (4.08 ms) when ema_emit < 2.8 and steps up to
    //    full B=8 at ema_emit >= 2.9!
    let mut in_b4 = false;
    let prose = AdaptiveDflash2State { ema_accept: 1.4 }; // ema_emit = 2.4 < 2.8
    assert_eq!(
        select_adaptive_dflash2_draft_len_discrete(&prose, &mut in_b4, true, 7, "prose", false, (188, false, 128)),
        3,
        "PRO 6000 short-ctx prose with ema < 2.8 uses 4.08 ms B=4 (draft_len=3)"
    );
    let high = AdaptiveDflash2State { ema_accept: 2.4 }; // ema_emit = 3.4 >= 3.3
    assert_eq!(
        select_adaptive_dflash2_draft_len_discrete(&high, &mut in_b4, true, 7, "prose", false, (188, false, 128)),
        7,
        "PRO 6000 high-accept streak (>= 3.3) promotes to full B=8"
    );
}

#[test]
fn pro6000_wave4_13_bitonic_topk_grammar_drain_c4_engram_and_zero_sync_tdd() {
    let prod_src = super::GPU_ENGINE_PROD_SRC;
    let v27 = super::SM120_ALL_CUDA_SRC;
    let v30 = super::SM120_ALL_CUDA_SRC;
    let v31 = super::SM120_ALL_CUDA_SRC;
    let v33 = super::SM120_ALL_CUDA_SRC;
    let levers = super::SM120_ALL_CUDA_SRC;

    // 1. Parallel 32-lane Batcher bitonic top-32 merge replaces serial warp_topk_insert_sm120
    //    in v33 shortlist lm_head, v31 masked lm_head, and v30 lm_head (-1.1 ms/round!).
    assert!(
        v27.contains("warp_topk32_merge_chunk_v36("),
        "qwen4_sm120_v27_lmhead_gdn.cuh must define warp_topk32_merge_chunk_v36"
    );
    for (name, file, marker) in [
        ("v30", v30, "void lmhead_nvfp4_w4a4_topk32_v30_sm120("),
        ("v31", v31, "void lmhead_nvfp4_w4a4_topk32_masked_v31_sm120("),
        ("v33", v33, "void dflash2_shortlist_lmhead_w4a4_v33_sm120("),
    ] {
        let pos = file.find(marker).unwrap_or_else(|| panic!("{name} marker"));
        let end = pos + file[pos..].find("\nextern \"C\" __global__").unwrap_or(file.len() - pos);
        let body = &file[pos..end];
        assert!(
            body.contains("warp_topk32_merge_chunk_v36(") && !body.contains("warp_topk_insert_sm120("),
            "{name} must use parallel warp_topk32_merge_chunk_v36 instead of serial warp_topk_insert_sm120"
        );
    }

    // Exact CPU mirror verification of Batcher bitonic top-32 merge (val desc, id asc),
    // covering ties, NaN, -inf, and sparse masked chunks (< 32 valid tokens).
    let better = |av: f32, ai: i32, bv: f32, bi: i32| -> bool {
        av > bv || (av == bv && ai < bi)
    };
    let bitonic_merge_32 = |rv: &mut [f32; 32], ri: &mut [i32; 32], cv_in: &[f32; 32], ci_in: &[i32; 32]| {
        let mut cv = *cv_in;
        let mut ci = *ci_in;
        // Sort incoming chunk ascending (lane 0 worst .. lane 31 best).
        let mut k = 2usize;
        while k <= 32 {
            let mut j = k >> 1;
            while j > 0 {
                let prev_v = cv;
                let prev_i = ci;
                for lane in 0..32 {
                    let partner = lane ^ j;
                    let dir_asc = (lane & k) == 0;
                    let lane_is_lo = (lane & j) == 0;
                    let ov = prev_v[partner];
                    let oi = prev_i[partner];
                    let other_better = better(ov, oi, prev_v[lane], prev_i[lane]);
                    let want_better = lane_is_lo != dir_asc;
                    if if want_better { other_better } else { !other_better && (ov != prev_v[lane] || oi != prev_i[lane]) } {
                        cv[lane] = ov;
                        ci[lane] = oi;
                    }
                }
                j >>= 1;
            }
            k <<= 1;
        }
        // Compare-take-max lane-by-lane -> 32-element bitonic top half.
        for lane in 0..32 {
            if better(cv[lane], ci[lane], rv[lane], ri[lane]) {
                rv[lane] = cv[lane];
                ri[lane] = ci[lane];
            }
        }
        // 5-stage bitonic merge descending (lane 0 best .. lane 31 worst).
        let mut j = 16usize;
        while j > 0 {
            let prev_v = *rv;
            let prev_i = *ri;
            for lane in 0..32 {
                let partner = lane ^ j;
                let lane_is_lo = (lane & j) == 0;
                let ov = prev_v[partner];
                let oi = prev_i[partner];
                let other_better = better(ov, oi, prev_v[lane], prev_i[lane]);
                if if lane_is_lo { other_better } else { !other_better && (ov != prev_v[lane] || oi != prev_i[lane]) } {
                    rv[lane] = ov;
                    ri[lane] = oi;
                }
            }
            j >>= 1;
        }
    };
    let mut rv = [f32::NEG_INFINITY; 32];
    let mut ri = [i32::MAX; 32];
    let mut all_valid = Vec::new();
    for chunk in 0..6usize {
        let mut cv = [f32::NEG_INFINITY; 32];
        let mut ci = [i32::MAX; 32];
        for lane in 0..32 {
            let vid = (chunk * 32 + lane) as i32;
            // Mix of masked (-inf), NaN, ties (same score), and normal values.
            let allowed = (vid % 3 != 0) && (vid < 180);
            let raw = if vid == 17 { f32::NAN } else { ((vid * 37) % 23) as f32 - 10.0 };
            if allowed && !raw.is_nan() {
                cv[lane] = raw;
                ci[lane] = vid;
                all_valid.push((raw, vid));
            }
        }
        bitonic_merge_32(&mut rv, &mut ri, &cv, &ci);
    }
    all_valid.sort_by(|a, b| {
        b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1))
    });
    for rank in 0..32 {
        assert_eq!((rv[rank], ri[rank]), all_valid[rank], "bitonic rank {rank} must match exact top-32");
    }

    // 2. PRO 6000 draining batches C=2..=4 stay inside B<=8 cliff (`C=2: 4, C=3..4: 2`)
    //    so Tool C=8 and Strict JSON C=8 drains run at 7 ms/rd instead of 17 ms/rd.
    assert_eq!(
        select_adaptive_spec_k_v10(&[0; 4], &[7; 4], &[2.6; 4], (1024, 4, 16), None, false),
        2,
        "PRO 6000 C=4 drain stays inside B<=8 cliff (K=2)"
    );
    assert_eq!(
        select_adaptive_spec_k_v10(&[0; 2], &[7; 2], &[2.6; 2], (1024, 2, 16), None, false),
        4,
        "PRO 6000 C=2 drain stays inside B<=8 cliff (K=4)"
    );

    // 3. Concurrent plain C=4 runs VRAM-resident engram_gather INSIDE ConcurrentDecodeGraph
    //    and stages d_ngrams in step_ctrl_pinned (eliminating 116.8 us/step gap!).
    let lcf_pos = prod_src.find("fn launch_concurrent_forward(").expect("launch_concurrent_forward");
    let lcf_body = &prod_src[lcf_pos..lcf_pos + 3500];
    assert!(
        lcf_body.contains("launch_engram_gpu_gather_on_stream("),
        "launch_concurrent_forward must capture VRAM-resident engram_gather inside ConcurrentDecodeGraph"
    );
    assert!(
        prod_src.contains("ENGRAM_OFF"),
        "decode_concurrent_step must stage d_ngrams via pinned step_ctrl_pinned (ENGRAM_OFF)"
    );

    // 4. Zero-sync single-stream GPU draft -> verify (`pack_dflash2_verify_ctrl_v36_sm120`) +
    //    skip redundant greedy T=0.0 sample_ctrl uploads.
    assert!(
        levers.contains("void pack_dflash2_verify_ctrl_v36_sm120("),
        "qwen4_sm120_pro6000_levers.cuh must define pack_dflash2_verify_ctrl_v36_sm120"
    );
    assert!(
        can_use_zero_sync_dflash2_verify((true, true, true, true), (false, false, true, true)),
        "plain single-stream VRAM-PLE captured graph with pack kernel must use zero-sync draft->verify"
    );
    assert!(
        !can_use_zero_sync_dflash2_verify((true, true, true, true), (true, false, true, true)),
        "grammar request must NOT bypass CPU grammar check via zero-sync verify"
    );
    assert!(
        !can_use_zero_sync_dflash2_verify((true, true, true, true), (false, false, false, true)),
        "deterministic suffix/grammar burst must NOT bypass hybrid draft packing"
    );
    assert!(
        should_skip_greedy_sample_ctrl_upload(0.0, true),
        "T=0.0 greedy must skip redundant sample_ctrl H2D after initial upload"
    );
    assert!(
        !should_skip_greedy_sample_ctrl_upload(0.2, true),
        "T=0.2 stochastic must keep updating RNG step counter"
    );
}

#[test]
fn pro6000_wave4_14_schema_hash_splits_and_pinned_engram_tdd() {
    let prod_src = super::GPU_ENGINE_PROD_SRC;

    // 1. SchemaNode::content_hash() yields identical hashes for independently parsed Arcs
    //    of the same schema (fixing 0% cross-request hit rate from Arc::as_ptr(schema)!).
    let raw_a = serde_json::json!({
        "type": "object",
        "properties": {
            "order_id": {"type": "string"},
            "status": {"type": "string", "enum": ["approved", "flagged"]},
            "total_usd": {"type": "number"}
        },
        "required": ["order_id", "status", "total_usd"],
        "additionalProperties": false
    });
    let raw_b = raw_a.clone();
    let raw_c = serde_json::json!({
        "type": "object",
        "properties": {
            "order_id": {"type": "string"},
            "status": {"type": "string", "enum": ["approved", "rejected"]},
            "total_usd": {"type": "number"}
        },
        "required": ["order_id", "status", "total_usd"],
        "additionalProperties": false
    });
    let sa = std::sync::Arc::new(crate::json_grammar::SchemaNode::from_json_schema(&raw_a));
    let sb = std::sync::Arc::new(crate::json_grammar::SchemaNode::from_json_schema(&raw_b));
    let sc = std::sync::Arc::new(crate::json_grammar::SchemaNode::from_json_schema(&raw_c));
    assert_ne!(std::sync::Arc::as_ptr(&sa), std::sync::Arc::as_ptr(&sb));
    assert_eq!(sa.content_hash(), sb.content_hash(), "identical schemas must share MaskCache key");
    assert_ne!(sa.content_hash(), sc.content_hash(), "different enum schemas must have distinct keys");
    assert!(
        !prod_src.contains("Arc::as_ptr(schema)"),
        "schema_mask_caches must key by schema.content_hash(), never heap pointer Arc::as_ptr(schema)"
    );

    // 2. 188-SM PRO 6000 verify split-KV saturates SMs at max_kv_len >= 128 (`splits = 4`),
    //    preserving exact GB10/RTX 5090 thresholds.
    assert_eq!(choose_paged_verify_splits_for_sm(256, 188, None), 4);
    assert_eq!(choose_paged_verify_splits_for_sm(64, 188, None), 1);
    assert_eq!(choose_paged_verify_splits_for_sm(256, 170, None), 1);
    assert_eq!(choose_paged_verify_splits_for_sm(256, 48, None), 1);
    assert_eq!(choose_paged_verify_splits_for_sm(256, 188, Some("1")), 1);

    // 3. Dedicated pinned host staging for VRAM-resident `d_ngrams` in `upload_engram_rows_on_stream`
    //    (no extra `copy_mapped_slices` launch!) + 64 MiB/layer initial ElasticVMM KV pre-map
    //    on high-VRAM discrete cards (eliminating mid-run 396 us `cuMemMap` stalls).
    assert!(
        prod_src.contains("engram_ngrams_pinned"),
        "upload_engram_rows_on_stream must use dedicated pinned staging instead of extra ctrl_packer flush"
    );
    assert_eq!(
        concurrent_kv_initial_resident_bytes(544 * 1024 * 1024),
        64 * 1024 * 1024,
        "96 GB PRO 6000 (544 MiB/layer) must pre-map 64 MiB/layer (1.28 GiB total) to kill 396 us cuMemMap stalls"
    );
    assert_eq!(
        concurrent_kv_initial_resident_bytes(64 * 1024 * 1024),
        8 * 1024 * 1024,
        "smaller VRAM pools keep 8 MiB/layer initial ElasticVMM mapping"
    );
}
