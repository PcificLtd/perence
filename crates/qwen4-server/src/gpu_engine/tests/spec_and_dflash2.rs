use super::*;
use std::collections::HashSet;
use std::path::PathBuf;

use crate::qwen4_sampler::{SamplingParams, TokenDistribution};
use crate::tool_routing::{JsonSchemaLookahead, RequestToolHint, ToolId};
use qwen4_core::{HardwareProfile, KvCacheDType};
use qwen4_weights::EngramCachePolicy;


#[test]
fn json_lookahead_point_mass_drafts_are_lossless_and_override_only_on_structural_match() {
    let lookahead = JsonSchemaLookahead::from_property_names(["status", "price"]);
    let mtp_toks = vec![10, 20];
    let mtp_dists = vec![
        TokenDistribution {
            entries: vec![(10, 0.7), (11, 0.3)],
        },
        TokenDistribution {
            entries: vec![(20, 0.9), (21, 0.1)],
        },
    ];

    // At structural position (`""` -> `{\n  "status": `), lookahead injects point-mass drafts.
    let (toks, dists) = merge_json_lookahead_drafts(
        Some(&lookahead),
        "",
        4,
        |lit| lit.bytes().map(i32::from).collect(),
        &mtp_toks,
        &mtp_dists,
    );
    assert_eq!(
        toks,
        vec![b'{' as i32, b'\n' as i32, b' ' as i32, b' ' as i32]
    );
    assert_eq!(dists.len(), 4);
    for (tok, dist) in toks.iter().zip(dists.iter()) {
        assert_eq!(dist.prob(*tok), 1.0);
        assert_eq!(dist.prob(tok + 1), 0.0);
    }

    // Inside a free-form string value (`{"status": "ok`), lookahead returns None -> keeps MTP drafts.
    let (kept_toks, kept_dists) = merge_json_lookahead_drafts(
        Some(&lookahead),
        r#"{"status": "ok"#,
        3,
        |lit| lit.bytes().map(i32::from).collect(),
        &mtp_toks,
        &mtp_dists,
    );
    assert_eq!(kept_toks, mtp_toks);
    assert_eq!(kept_dists.len(), 2);
    assert!((kept_dists[0].prob(10) - 0.7).abs() < 1e-6);

    // Verify GenerateInput and GenerateSummary expose the new routing & telemetry fields.
    let input = GenerateInput {
        prompt_tokens: vec![1, 2, 3],
        pos_t: vec![0, 1, 2],
        pos_h: vec![0, 1, 2],
        pos_w: vec![0, 1, 2],
        images: Vec::new(),
        sampling: SamplingParams::default(),
        max_tokens: 16,
        tool_hint: Some(RequestToolHint::new(ToolId::new("tool-a"), "2.0.0")),
        json_lookahead: Some(lookahead),
        json_schema: None,
    };
    assert_eq!(
        input.tool_hint.as_ref().map(|h| h.tool.as_tool_id()),
        Some("tool-a")
    );
    assert!(input.json_lookahead.is_some());

    let summary = GenerateSummary {
        state_restore_ms: 1.4,
        prefix_reused_tokens: 1200,
        ..GenerateSummary::default()
    };
    assert!((summary.state_restore_ms - 1.4).abs() < 1e-6);
    assert_eq!(summary.prefix_reused_tokens, 1200);
}

#[test]
fn gpu_greedy_argmax_and_mtp_verify_planner_handles_greedy_penalties_and_fallback() {
    let greedy = SamplingParams {
        temperature: 0.0,
        ..SamplingParams::default()
    };
    assert!(can_use_gpu_greedy_argmax(&greedy, true));
    assert!(!can_use_gpu_greedy_argmax(&greedy, false));
    assert!(can_use_gpu_mtp_greedy_verify(&greedy, true, true));
    assert!(!can_use_gpu_mtp_greedy_verify(&greedy, true, false));
    assert!(!can_use_gpu_mtp_greedy_verify(&greedy, false, true));

    // top_k == 1 is also deterministic greedy when no penalties are active.
    let top1 = SamplingParams {
        temperature: 0.8,
        top_k: 1,
        ..SamplingParams::default()
    };
    assert!(can_use_gpu_greedy_argmax(&top1, true));

    // Non-greedy stochastic sampling must stay on CPU sampler fallback.
    let stochastic = SamplingParams {
        temperature: 0.7,
        top_p: 0.9,
        top_k: 20,
        ..SamplingParams::default()
    };
    assert!(!can_use_gpu_greedy_argmax(&stochastic, true));
    assert!(!can_use_gpu_mtp_greedy_verify(&stochastic, true, true));

    // Active repetition or presence penalties require CPU penalty pass for bit-exact losslessness.
    let greedy_rep = SamplingParams {
        temperature: 0.0,
        repetition_penalty: 1.1,
        ..SamplingParams::default()
    };
    assert!(!can_use_gpu_greedy_argmax(&greedy_rep, true));

    let greedy_pres = SamplingParams {
        temperature: 0.0,
        presence_penalty: 0.5,
        ..SamplingParams::default()
    };
    assert!(!can_use_gpu_greedy_argmax(&greedy_pres, true));
}

#[test]
fn mtp_ctrl_block_packs_12_bytes_cleanly() {
    assert_eq!(MTP_CTRL_BYTES, 12);
    assert_eq!(MTP_CTRL_TOK_BYTE_OFF, 0);
    assert_eq!(MTP_CTRL_ROPE_POS_BYTE_OFF, 4);
    assert_eq!(MTP_CTRL_KV_POS_BYTE_OFF, 8);

    let packed = pack_mtp_ctrl(151_645, 512, 511);
    assert_eq!(
        i32::from_le_bytes([packed[0], packed[1], packed[2], packed[3]]),
        151_645
    );
    assert_eq!(
        i32::from_le_bytes([packed[4], packed[5], packed[6], packed[7]]),
        512
    );
    assert_eq!(
        i32::from_le_bytes([packed[8], packed[9], packed[10], packed[11]]),
        511
    );

    assert!(can_use_mtp_draft_graph(
        true,
        KvCacheDType::FP8E4M3,
        true,
        true
    ));
    assert!(!can_use_mtp_draft_graph(
        false,
        KvCacheDType::FP8E4M3,
        true,
        true
    ));
    assert!(!can_use_mtp_draft_graph(
        true,
        KvCacheDType::BF16,
        true,
        true
    ));
    assert!(!can_use_mtp_draft_graph(
        true,
        KvCacheDType::FP8E4M3,
        false,
        true
    ));
    assert!(!can_use_mtp_draft_graph(
        true,
        KvCacheDType::FP8E4M3,
        true,
        false
    ));
}

#[test]
fn can_use_mtp_sync_graph_selector() {
    for sync_b in 1..=4 {
        assert!(can_use_mtp_sync_graph(
            true,
            KvCacheDType::FP8E4M3,
            true,
            true,
            sync_b
        ));
        assert!(!can_use_mtp_sync_graph(
            false,
            KvCacheDType::FP8E4M3,
            true,
            true,
            sync_b
        ));
        assert!(!can_use_mtp_sync_graph(
            true,
            KvCacheDType::BF16,
            true,
            true,
            sync_b
        ));
        assert!(!can_use_mtp_sync_graph(
            true,
            KvCacheDType::FP8E4M3,
            false,
            true,
            sync_b
        ));
        assert!(!can_use_mtp_sync_graph(
            true,
            KvCacheDType::FP8E4M3,
            true,
            false,
            sync_b
        ));
    }
    assert!(!can_use_mtp_sync_graph(
        true,
        KvCacheDType::FP8E4M3,
        true,
        true,
        0
    ));
    assert!(!can_use_mtp_sync_graph(
        true,
        KvCacheDType::FP8E4M3,
        true,
        true,
        9
    ));
}

#[test]
fn prompt_ngram_extension_matches_most_recent_3gram_and_respects_cap() {
    // Quoted seller text + repeated JSON key pattern: most recent 3-gram occurrence wins!
    let history = vec![
        10, 20, 30, 99, 98, 97, // older occurrence of [10, 20, 30] -> [99, 98, 97]
        50, 60, 10, 20, 30, 41, 42, 43, // more recent occurrence -> [41, 42, 43]
        70, 80, 10, // tail ends with 10; cur_tok = 20, existing_draft = [30]
    ];
    // existing_drafts len = 1 -> needle is [history[n-1]=10, cur_tok=20, draft0=30] -> appends [41, 42] (cap=3).
    assert_eq!(
        extend_drafts_with_prompt_ngram(&history, 20, &[30], 3),
        vec![30, 41, 42]
    );
    // With max_total_drafts = 5 (V7 cap = 7), appends up to 4 continuation tokens!
    assert_eq!(
        extend_drafts_with_prompt_ngram(&history, 20, &[30], 5),
        vec![30, 41, 42, 43, 70]
    );
    // Smaller max_total_drafts = 2 appends only 1 token.
    assert_eq!(
        extend_drafts_with_prompt_ngram(&history, 20, &[30], 2),
        vec![30, 41]
    );
    // existing_drafts len = 2 -> needle is [cur_tok=10, draft0=20, draft1=30] -> appends [41] (cap=3).
    assert_eq!(
        extend_drafts_with_prompt_ngram(&history, 10, &[20, 30], 3),
        vec![20, 30, 41]
    );
    // existing_drafts len = 0 -> needle is [history[n-2], history[n-1], cur_tok].
    let json_key_history = vec![1, 2, 3, 4, 5, 6, 7, 1, 2];
    assert_eq!(
        extend_drafts_with_prompt_ngram(&json_key_history, 3, &[], 3),
        vec![4, 5, 6]
    );
    // No 4/3/2-gram match leaves existing drafts completely untouched.
    assert_eq!(
        extend_drafts_with_prompt_ngram(&history, 999, &[30], 3),
        vec![30]
    );
    // Existing drafts already at cap (3) returns unchanged.
    assert_eq!(
        extend_drafts_with_prompt_ngram(&history, 10, &[20, 30, 41], 3),
        vec![20, 30, 41]
    );
    // Short history (< 3 tokens) returns existing drafts unchanged without panicking.
    assert_eq!(
        extend_drafts_with_prompt_ngram(&[10, 20], 20, &[30], 3),
        vec![30]
    );
    assert_eq!(extend_drafts_with_prompt_ngram(&[], 20, &[30], 3), vec![30]);
    // Match right at the end (`idx == n - 4`) safely returns the 1 available continuation token.
    let tail_history = vec![5, 6, 7, 8];
    assert_eq!(
        extend_drafts_with_prompt_ngram(&tail_history, 6, &[7], 3),
        vec![7, 8]
    );
    let tail_match_history = vec![1, 5, 6, 7, 8, 5];
    assert_eq!(
        extend_drafts_with_prompt_ngram(&tail_match_history, 6, &[7], 3),
        vec![7, 8, 5]
    );
    let one_cont_history = vec![100, 5, 6, 7, 88];
    assert_eq!(
        extend_drafts_with_prompt_ngram(&one_cont_history, 5, &[6, 7], 3),
        vec![6, 7, 88]
    );
}

#[test]
fn v7_multi_order_ngram_and_post_mtp_lookahead_extend_up_to_cap_7() {
    // 4-gram takes precedence over an even more recent 2-gram or 3-gram match.
    let history = vec![
        1, 2, 3, 4, 100, 101, 102, 103, 104, 105, 106, // 4-gram [1,2,3,4] -> [100..106]
        9, 2, 3, 4, 200, 201, // more recent 3-gram [2,3,4] -> [200, 201]
        8, 8, 3, 4, 300, 301, // most recent 2-gram [3,4] -> [300, 301]
        1, 2, 3, // tail ends with [1,2,3]; cur_tok = 4
    ];
    assert_eq!(
        extend_drafts_with_prompt_ngram(&history, 4, &[], 7),
        vec![100, 101, 102, 103, 104, 105, 106]
    );
    // Strictly capped at 7 even if max_total_drafts > 7 (verify_b = 1 + 7 <= 8).
    assert_eq!(
        extend_drafts_with_prompt_ngram(&history, 4, &[], 12).len(),
        7
    );

    // When no 4-gram matches, falls back cleanly to most-recent 3-gram (and continues up to cap=7).
    let h3 = vec![9, 2, 3, 4, 200, 201, 202, 8, 8, 3, 4, 300, 301, 7, 2, 3];
    assert_eq!(
        extend_drafts_with_prompt_ngram(&h3, 4, &[], 3),
        vec![200, 201, 202]
    );
    assert_eq!(
        extend_drafts_with_prompt_ngram(&h3, 4, &[], 7),
        vec![200, 201, 202, 8, 8, 3, 4]
    );

    // When neither 4-gram nor 3-gram matches, falls back cleanly to most-recent 2-gram.
    let h2 = vec![8, 8, 3, 4, 300, 301, 302, 7, 7, 3];
    assert_eq!(
        extend_drafts_with_prompt_ngram(&h2, 4, &[], 3),
        vec![300, 301, 302]
    );

    // Post-MTP candidate lookahead appends recursive schema literal up to cap = 7.
    let schema = serde_json::json!({
        "type": "object",
        "required": ["item", "price"],
        "properties": {
            "item": {"type": "string"},
            "price": {"type": "number"}
        }
    });
    let planner = JsonSchemaLookahead::from_json_schema(&schema).expect("schema");
    let extended = extend_drafts_with_post_mtp_lookahead(
        Some(&planner),
        "{\"item\": \"iPhone",
        &[42],
        7,
        |_toks| "\"".to_string(),
        |lit| {
            assert_eq!(lit, ", \"price\": ");
            vec![501, 502, 503, 504, 505, 506, 507, 508]
        },
    );
    assert_eq!(extended, vec![42, 501, 502, 503, 504, 505, 506]);
}

#[test]
fn v7_zero_draft_mtp_skip_and_shortlist_eligibility_guards() {
    // V10: ONLY skip MTP when high-confidence JSON schema literal (`has_pre_json`) OR
    // `order >= 3` N-gram supplies `>= 3` draft tokens (NEVER skip on noisy 2-gram!).
    assert!(!should_skip_mtp_lm_head(0, true, 4, true));
    assert!(!should_skip_mtp_lm_head(2, true, 4, true));
    assert!(should_skip_mtp_lm_head(3, true, 0, true));
    assert!(should_skip_mtp_lm_head(7, true, 0, true));
    assert!(should_skip_mtp_lm_head(3, false, 3, true));
    assert!(should_skip_mtp_lm_head(4, false, 4, true));
    assert!(!should_skip_mtp_lm_head(3, false, 2, true));
    assert!(!should_skip_mtp_lm_head(7, false, 2, true));
    assert!(!should_skip_mtp_lm_head(3, false, 0, true));
    assert!(!should_skip_mtp_lm_head(5, true, 4, false));

    assert!(should_use_mtp_shortlist(0.75, true));
    assert!(should_use_mtp_shortlist(0.95, true));
    assert!(should_use_mtp_shortlist(1.0, true));
    assert!(!should_use_mtp_shortlist(0.749, true));
    assert!(!should_use_mtp_shortlist(1.0, false));
}

#[test]
fn v9_170sm_lmhead_grid_24k_shortlist_and_balanced_layer_grids() {
    assert_eq!(V9_LMHEAD_TOPK_PARTIALS, 170);
    assert_eq!(V9_LMHEAD_TOPK_BLOCK_THREADS, 256);
    assert_eq!(V10_SHORTLIST_MAX_TOKENS, 32_768);
    assert_eq!(
        V10_SHORTLIST_MAX_TOKENS,
        crate::qwen4_tokenizer::EXTENDED_SHORTLIST_MAX_TOKENS
    );
    assert_eq!(V9_DMA_RING_SLOTS, 12);
    assert_eq!(V9_DMA_RING_SLOT_BYTES, 16 * 1024 * 1024);
    assert_eq!(
        V9_DMA_RING_SLOTS * V9_DMA_RING_SLOT_BYTES,
        192 * 1024 * 1024
    );

    // V9 balanced router + shared gate/up grid: 128 + (N_sh + 3) / 4 = 256 for N_sh = 512.
    assert_eq!(v9_router_shared_grid_x(512), 256);
    // V10 exact 170-SM (1.00-wave) top8 + shared down grid: 170 total blocks (zero Wave-2 cliff!).
    for b in 1..=8 {
        assert_eq!(v9_top8_shared_down_grid_x(b), 170);
    }
}

#[test]
fn v10_ngram_order_tracking_and_high_confidence_extension_guard() {
    // 4-gram match returns max_order == 4.
    let h4 = vec![1, 2, 3, 4, 100, 101, 102, 1, 2, 3];
    assert_eq!(
        extend_drafts_with_prompt_ngram_with_order(&h4, 4, &[], 3),
        NgramExtension {
            tokens: vec![100, 101, 102],
            max_order: 4,
        }
    );

    // 3-gram match returns max_order == 3.
    let h3 = vec![9, 2, 3, 4, 200, 201, 202, 7, 2, 3];
    assert_eq!(
        extend_drafts_with_prompt_ngram_with_order(&h3, 4, &[], 3),
        NgramExtension {
            tokens: vec![200, 201, 202],
            max_order: 3,
        }
    );

    // Noisy 2-gram match returns max_order == 2 so callers can reject skipping MTP or bloating B=2 prose!
    let h2 = vec![8, 8, 3, 4, 300, 301, 302, 7, 7, 3];
    assert_eq!(
        extend_drafts_with_prompt_ngram_with_order(&h2, 4, &[], 3),
        NgramExtension {
            tokens: vec![300, 301, 302],
            max_order: 2,
        }
    );

    // No match or short history returns max_order == 0.
    assert_eq!(
        extend_drafts_with_prompt_ngram_with_order(&h2, 999, &[42], 3),
        NgramExtension {
            tokens: vec![42],
            max_order: 0,
        }
    );
    assert_eq!(
        extend_drafts_with_prompt_ngram_with_order(&[1, 2], 3, &[], 3),
        NgramExtension {
            tokens: vec![],
            max_order: 0,
        }
    );

    assert!(!should_accept_ngram_extension(0));
    assert!(!should_accept_ngram_extension(1));
    assert!(!should_accept_ngram_extension(2));
    assert!(should_accept_ngram_extension(3));
    assert!(should_accept_ngram_extension(4));
}

#[test]
fn v10_specialized_b1_b2_kernel_selectors_with_fallback() {
    // small_n_b2 & lmhead_topk_b2 fire for B <= 2 when kernel symbol is present, fallback otherwise.
    for b in [1, 2] {
        assert!(should_use_v10_small_n_b2(b, true));
        assert!(!should_use_v10_small_n_b2(b, false));
        assert!(should_use_v10_lmhead_topk_b2(b, true));
        assert!(!should_use_v10_lmhead_topk_b2(b, false));
    }
    for b in [0, 3, 4, 5, 6, 7, 8] {
        assert!(!should_use_v10_small_n_b2(b, true));
        assert!(!should_use_v10_lmhead_topk_b2(b, true));
    }

    // fused_mtp_fc_add_hc_b1 fires ONLY when sync_b == 1 and symbol is present.
    assert!(should_use_v10_mtp_fc_add_hc_b1(1, true));
    assert!(!should_use_v10_mtp_fc_add_hc_b1(1, false));
    for sync_b in [0, 2, 3, 4, 5, 6, 7, 8] {
        assert!(!should_use_v10_mtp_fc_add_hc_b1(sync_b, true));
    }
}

#[test]
fn gb10_profile_cubin_probe_bf16_warning_and_dflash2_without_mtp() {
    // 1. Live SM cubin probing prioritizes sm_{maj}{min}a.cubin first.
    let gb10_cands = candidate_cubin_names(12, 1);
    assert_eq!(
        gb10_cands,
        vec![
            "qwen4_sm121a.cubin",
            "qwen4_sm121.cubin",
            "qwen4_sm120a.cubin",
            "qwen4_sm120.cubin",
        ]
    );
    let rtx_cands = candidate_cubin_names(12, 0);
    assert_eq!(
        rtx_cands,
        vec![
            "qwen4_sm120a.cubin",
            "qwen4_sm120.cubin",
            "qwen4_sm121a.cubin",
            "qwen4_sm121.cubin",
        ]
    );
    // On GB10 with both sm120 and sm121a present, sm121a wins.
    let picked = resolve_cubin_path_for_sm_with(
        std::path::Path::new("target/qwen4_sm120.cubin"),
        false,
        12,
        1,
        None,
        |p| {
            p == std::path::Path::new("target/qwen4_sm120.cubin")
                || p == std::path::Path::new("target/qwen4_sm121a.cubin")
        },
    );
    assert_eq!(picked, PathBuf::from("target/qwen4_sm121a.cubin"));
    // Explicit `--cubin` / `CUBIN_PATH` is never overridden.
    let explicit = resolve_cubin_path_for_sm_with(
        std::path::Path::new("/custom/my.cubin"),
        true,
        12,
        1,
        None,
        |_| true,
    );
    assert_eq!(explicit, PathBuf::from("/custom/my.cubin"));

    // 2. BF16 KV on Blackwell emits a loud degradation warning; FP8 does not.
    assert!(bf16_kv_degradation_warning(KvCacheDType::BF16, &HardwareProfile::gb10_spark()).is_some());
    assert!(bf16_kv_degradation_warning(KvCacheDType::FP8E4M3, &HardwareProfile::gb10_spark()).is_none());

    // 3. DFlash2 + recurrent checkpoint bank stay enabled even when QWEN4_MTP_STEPS=0 (mtp_loaded=false).
    assert!(should_load_dflash2_spec(true, false, true, true));
    assert!(!should_load_dflash2_spec(true, true, true, true));
    assert!(should_alloc_recurrent_ckpt_bank(false, true));
    assert!(should_alloc_recurrent_ckpt_bank(true, false));
    assert!(!should_alloc_recurrent_ckpt_bank(false, false));

    // 4. Hard <32 GiB SSD Engram rule & strict >=96 GiB ATS guard.
    assert_eq!(
        resolve_engram_cache_policy(&HardwareProfile::rtx_5090(), Some(16 << 30)),
        EngramCachePolicy::TrimHostRss
    );
    assert_eq!(
        resolve_engram_cache_policy(&HardwareProfile::rtx_5090(), Some(31 << 30)),
        EngramCachePolicy::TrimHostRss
    );
    assert_eq!(
        resolve_engram_cache_policy(&HardwareProfile::gb10_spark(), Some(31 << 30)),
        EngramCachePolicy::TrimHostRss
    );
    assert_eq!(
        resolve_engram_cache_policy(&HardwareProfile::gb10_spark(), Some(128 << 30)),
        EngramCachePolicy::RetainInHostRam
    );
    // ATS requires UsesHostPageTables=1 && engram_warm_done && RetainInHostRam && >=96 GiB.
    assert!(should_use_gpu_ats_engram(
        true,
        true,
        EngramCachePolicy::RetainInHostRam,
        Some(128 << 30),
    ));
    assert!(!should_use_gpu_ats_engram(
        false,
        true,
        EngramCachePolicy::RetainInHostRam,
        Some(128 << 30),
    ));
    assert!(!should_use_gpu_ats_engram(
        true,
        false,
        EngramCachePolicy::RetainInHostRam,
        Some(128 << 30),
    ));
    assert!(!should_use_gpu_ats_engram(
        true,
        true,
        EngramCachePolicy::TrimHostRss,
        Some(128 << 30),
    ));
    assert!(!should_use_gpu_ats_engram(
        true,
        true,
        EngramCachePolicy::RetainInHostRam,
        Some(32 << 30),
    ));

    // 5. Ring-ingest row coalescing collapses contiguous rows into a single DtoD run.
    assert_eq!(coalesce_spec_ingest_runs(&[]), vec![]);
    assert_eq!(coalesce_spec_ingest_runs(&[0, 1, 2, 3, 4, 5, 6, 7]), vec![(0, 0, 8)]);
    assert_eq!(
        coalesce_spec_ingest_runs(&[0, 1, 2, 5, 6, 10]),
        vec![(0, 0, 3), (5, 3, 2), (10, 5, 1)]
    );
}

#[test]
fn v12_510_partial_lmhead_and_dynamic_adaptive_mtp_steps() {
    // 1. V12-2: Full-vocab lm_head launches 510 partials (3 blocks/SM on 170-SM RTX 5090),
    //    while shortlist MTP stays at 170 partials.
    assert_eq!(V12_FULL_LMHEAD_TOPK_PARTIALS, 510);
    assert_eq!(V12_FULL_LMHEAD_TOPK_PARTIALS, 3 * V9_LMHEAD_TOPK_PARTIALS);

    // 2. Adaptive MTP depth: covered by `wave4b_adaptive_mtp_depth_moves_between_2_and_base`.
}

#[test]
fn wave2a_tool_grammar_drives_structural_literal_inside_tool_call() {
    let ext = GenerateRequestExt {
        tools_json: Some(wave2a_tools_json()),
        ..GenerateRequestExt::default()
    };
    let drafter = build_tool_call_drafter(&ext).expect("drafter");
    let json = JsonSchemaLookahead::from_property_names(["title", "price"]);

    let in_call = "<think>\nok\n</think>\n<tool_call>\n<function=sub";
    let lit = propose_structural_literal(Some(&drafter), Some(&json), in_call).expect("lit");
    assert!(lit.from_tool_call);
    assert_eq!(Some(lit.text.clone()), drafter.propose_next_literal(in_call));
    assert!(lit.text.starts_with("mit_check>"));
    // Outside a tool call the JSON planner sees only the text after `</think>`.
    let in_json = "<think>\n{\"x\"\n</think>\n{";
    let lit = propose_structural_literal(Some(&drafter), Some(&json), in_json);
    assert_eq!(lit.as_ref().map(|l| l.from_tool_call), Some(false));
    assert_eq!(lit.map(|l| l.text), json.next_literal("\n{"));
    assert_eq!(propose_structural_literal(None, None, in_call), None);

    // Bad or empty tools never build a drafter.
    let bad = GenerateRequestExt {
        tools_json: Some("not json".into()),
        ..GenerateRequestExt::default()
    };
    assert!(build_tool_call_drafter(&bad).is_none());
    assert!(build_tool_call_drafter(&GenerateRequestExt::default()).is_none());
}

#[test]
fn wave2a_tool_grammar_applies_contract_schema_hints() {
    let mut contract = wave2a_contract(Some("t"), Some("r"), false, 300);
    contract.schema_hints = Some(crate::tool_routing::SchemaHints {
        expected_tool: Some("web_search".into()),
        ..Default::default()
    });
    let ext = GenerateRequestExt {
        contract: Some(contract),
        tools_json: Some(wave2a_tools_json()),
        ..GenerateRequestExt::default()
    };
    let drafter = build_tool_call_drafter(&ext).expect("drafter");
    assert!(
        drafter
            .propose_next_literal("<tool_call>")
            .is_some_and(|lit| lit.starts_with("\n<function=web_search>"))
    );
}

#[test]
fn wave3b_boot_json_exposes_v14_kernels() {
    let stats = BootStats {
        v14_kernels_loaded: V14KernelsLoaded {
            moe_down_shared_reduce: true,
            ..V14KernelsLoaded::default()
        },
        ..BootStats::default()
    };
    let json = stats.to_json(None);
    assert_eq!(json["v14_kernels_loaded"]["moe_down_shared_reduce"], true);
}

#[test]
fn wave3b_v14_launch_arg_counts_and_grids_match_the_cu_signatures() {
    assert_eq!(wave3b_cu_param_count(V14_MOE_DOWN_SHARED_REDUCE), V14_MOE_DOWN_SHARED_REDUCE_ARGS);
    assert_eq!(V14_GDN_VERIFY_NORM_GATE_ARGS, 16);
    assert_eq!(V14_MOE_DOWN_SHARED_REDUCE_ARGS, 12);
    assert_eq!(v14_gdn_verify_norm_gate_launch(), ((32, 16, 1), (128, 1, 1)));
    assert_eq!(v14_moe_down_shared_reduce_launch(5), ((256, 5, 1), (256, 1, 1)));
    // 32 `u32` arrival counters, zeroed once, self-reset by the kernel.
    assert_eq!(V14_GDN_HEAD_DONE_BYTES, 128);
}

#[test]
fn wave3b_v14_gdn_and_moe_selection() {
    // MoE: only on the staged routed path, and only when shared down was not already fused
    // into the prelude (otherwise V14 would add router-only + gate launches).
    assert!(select_v14_moe_down_shared(true, true, 4, true, true, false, true));
    assert!(select_v14_moe_down_shared(true, true, 8, true, true, false, true));
    assert!(!select_v14_moe_down_shared(true, true, 17, true, true, false, true));
    assert!(!select_v14_moe_down_shared(true, true, 4, true, false, false, true));
    assert!(!select_v14_moe_down_shared(true, true, 4, true, true, true, true));
    assert!(!select_v14_moe_down_shared(true, true, 4, true, true, false, false));
    assert!(!select_v14_moe_down_shared(false, true, 4, true, true, false, true));
}

#[test]
fn wave3b_v14_chained_plan_skips_mtp_with_three_or_more_ready_tokens() {
    // History "10..19, 10, 11, 12" + cur_tok 13 (order 4): the suffix copies 14..19 (6 tokens).
    let mut hist: Vec<i32> = (10..20).collect();
    hist.extend([10, 11, 12]);
    let matcher = wave3b_matcher(&hist);
    let plan = crate::tool_routing::plan_v14_chained_drafts(
        "",
        13,
        None,
        None,
        Some(&matcher),
        |_| Vec::new(),
    );
    assert!(plan.draft_tokens.len() >= 4, "{plan:?}");
    let round = v14_round_from_plan(&plan, MAX_VERIFY_DRAFTS, 4);
    assert!(round.skip_mtp);
    assert_eq!(round.mtp_steps, 0);
    assert_eq!(round.deterministic, plan.draft_tokens);
    assert_eq!(round.deterministic.len() + 1, plan.target_batch_b);
    assert!(round.deterministic.len() <= 7);
}

#[test]
fn wave3b_v14_chained_plan_keeps_open_prose_at_b3() {
    let matcher = wave3b_matcher(&[1, 2, 3, 4]);
    let plan = crate::tool_routing::plan_v14_chained_drafts(
        "Once upon a time",
        99,
        None,
        None,
        Some(&matcher),
        |_| Vec::new(),
    );
    assert!(plan.draft_tokens.is_empty());
    let round = v14_round_from_plan(&plan, MAX_VERIFY_DRAFTS, 2);
    assert!(!round.skip_mtp);
    assert_eq!(round.mtp_steps, 2);
    assert_eq!(round.max_drafts, 2, "open prose at adaptive depth 2 verifies at B = 3");
    // Caps: the adaptive cap and the engine's MTP step limit both bound the MTP run.
    assert_eq!(v14_round_from_plan(&plan, 1, 4).mtp_steps, 1);
    assert_eq!(v14_round_from_plan(&plan, MAX_VERIFY_DRAFTS, 1).mtp_steps, 1);
}

#[test]
fn wave3b_v14_combine_keeps_mtp_only_where_position_consistent() {
    // Prose: MTP drafts as-is, capped.
    assert_eq!(combine_v14_drafts(&[], &[5, 6, 7], 2), vec![5, 6]);
    // MTP agrees on the deterministic prefix: its continuation sits at the right positions.
    assert_eq!(combine_v14_drafts(&[5], &[5, 6, 7], 7), vec![5, 6, 7]);
    // MTP disagrees: its later drafts are conditioned on a different token, so only the
    // deterministic tokens are verified.
    assert_eq!(combine_v14_drafts(&[5], &[4, 6, 7], 7), vec![5]);
    assert_eq!(combine_v14_drafts(&[5, 6, 7], &[5, 6], 7), vec![5, 6, 7]);
    assert_eq!(combine_v14_drafts(&[1, 2, 3, 4, 5, 6, 7], &[], 7).len(), 7);
}

#[test]
fn wave3b_mtp_verify_readback_is_one_36_byte_copy() {
    assert_eq!(MTP_NUM_ACCEPTED_BYTE_OFF, MAX_DECODE_BATCH * 4);
    assert_eq!(MTP_VERIFY_READBACK_BYTES, (MAX_DECODE_BATCH + 1) * 4);
    assert_eq!(MTP_VERIFY_READBACK_BYTES, 36);
    let mut raw = [0u8; MTP_VERIFY_READBACK_BYTES];
    for i in 0..MAX_DECODE_BATCH {
        raw[i * 4..i * 4 + 4].copy_from_slice(&(100 + i as i32).to_le_bytes());
    }
    raw[32..36].copy_from_slice(&3i32.to_le_bytes());
    let (ids, n) = parse_mtp_verify_readback(&raw, 4);
    assert_eq!(n, 3);
    assert_eq!(&ids[..5], &[100, 101, 102, 103, 104]);
    assert_eq!(&ids[5..], &[0, 0, 0], "only k_drafts + 1 ids are read");
    raw[32..36].copy_from_slice(&0i32.to_le_bytes());
    assert_eq!(parse_mtp_verify_readback(&raw, 4).1, 1);
    raw[32..36].copy_from_slice(&99i32.to_le_bytes());
    assert_eq!(parse_mtp_verify_readback(&raw, 7).1, 8);
}

// ---------------------------------------------------------------------------------------
// Wave 4B: V14.1 regressions + decode/concurrency throughput.
// ---------------------------------------------------------------------------------------

#[test]
fn wave4b_v14_hc_fusion_is_opt_in() {
    assert!(!parse_default_off_env(None));
    assert!(!parse_default_off_env(Some("")));
    assert!(!parse_default_off_env(Some("0")));
    assert!(!parse_default_off_env(Some("maybe")));
    assert!(parse_default_off_env(Some("1")));
    assert!(parse_default_off_env(Some(" TRUE ")));
    assert!(parse_default_off_env(Some("on")));
    // `QWEN4_V14_MEGA_FUSION` stays default-on for the GDN + MoE kernels.
    assert!(parse_default_on_env(None));
}

#[test]
fn wave4b_small_n_k8192_b8_v14_covers_b3_to_b8_only() {
    for b in 3..=8 {
        assert!(should_use_v14_small_n_k8192_b8(true, 8192, b, true), "b = {b}");
    }
    // B = 2 keeps `small_n_b2` (2.66 us at 6 blocks/SM).
    assert!(!should_use_v14_small_n_k8192_b8(true, 8192, 2, true));
    assert!(!should_use_v14_small_n_k8192_b8(true, 8192, 1, true));
    assert!(!should_use_v14_small_n_k8192_b8(true, 8192, 9, true));
    assert!(!should_use_v14_small_n_k8192_b8(true, 2048, 4, true));
    assert!(!should_use_v14_small_n_k8192_b8(true, 8192, 4, false));
    assert!(!should_use_v14_small_n_k8192_b8(false, 8192, 4, true));
}

#[test]
fn wave4b_v14_gated_moe_down_selection() {
    assert!(select_v14_moe_down_shared_gated(true, true, 1, true, true, true, true));
    assert!(select_v14_moe_down_shared_gated(true, true, 16, true, true, true, true));
    assert!(!select_v14_moe_down_shared_gated(true, true, 17, true, true, true, true));
    assert!(!select_v14_moe_down_shared_gated(true, true, 0, true, true, true, true));
    assert!(!select_v14_moe_down_shared_gated(false, true, 4, true, true, true, true));
    assert!(!select_v14_moe_down_shared_gated(true, false, 4, true, true, true, true));
    assert!(!select_v14_moe_down_shared_gated(true, true, 4, false, true, true, true));
    assert!(!select_v14_moe_down_shared_gated(true, true, 4, true, false, true, true));
    assert!(!select_v14_moe_down_shared_gated(true, true, 4, true, true, false, true));
    assert!(!select_v14_moe_down_shared_gated(true, true, 4, true, true, true, false));
    assert_eq!(V14_MOE_DOWN_SHARED_GATED_REDUCE_ARGS, 13);
    assert_eq!(V14_MOE_DOWN_SHARED_GATED_REDUCE, "moe_nvfp4_down_shared_gated_reduce_v14_sm120");
    assert_eq!(V14_SMALL_N_K8192_B8, "gemv_nvfp4_fp16x_small_n_k8192_b8_v14_sm120");
    assert_eq!(V14_PLE_MULTI_SLOT, "fused_ple_engram_layer1_multi_slot_v14_sm120");
    assert_eq!(v14_ple_multi_slot_launch(5), ((4, 5, 1), (256, 1, 1)));
}

#[test]
fn wave4b_boot_json_exposes_v14_1_kernels() {
    let stats = BootStats {
        v14_kernels_loaded: V14KernelsLoaded {
            small_n_k8192_b8: true,
            moe_down_shared_gated_reduce: true,
            ple_engram_multi_slot: false,
            ..V14KernelsLoaded::default()
        },
        ..BootStats::default()
    };
    let json = stats.to_json(None);
    assert_eq!(json["v14_kernels_loaded"]["small_n_k8192_b8"], true);
    assert_eq!(json["v14_kernels_loaded"]["moe_down_shared_gated_reduce"], true);
    assert_eq!(json["v14_kernels_loaded"]["ple_engram_multi_slot"], false);
}

#[test]
fn wave4b_point_mass_mask_covers_pre_and_post_mtp_deterministic_positions() {
    // 2 deterministic, MTP at 2..4, post-MTP grammar/suffix at 4..7.
    assert_eq!(v14_point_mass_mask(2, 4, 7), 0b111_0011);
    // Pure MTP prose without extension: nothing is a point mass.
    assert_eq!(v14_point_mass_mask(0, 3, 3), 0);
    // Pure MTP + post-MTP suffix.
    assert_eq!(v14_point_mass_mask(0, 2, 5), 0b1_1100);
    // Skipped MTP: every draft is deterministic.
    assert_eq!(v14_point_mass_mask(3, 3, 7), 0b111_1111);
    assert_eq!(v14_point_mass_mask(0, 0, 0), 0);
}

#[test]
fn wave4b_v14_prose_round_follows_adaptive_mtp_depth() {
    let matcher = wave3b_matcher(&[1, 2, 3, 4]);
    let plan = crate::tool_routing::plan_v14_chained_drafts(
        "Once upon a time",
        99,
        None,
        None,
        Some(&matcher),
        |_| Vec::new(),
    );
    for k in 2..=4 {
        let round = v14_round_from_plan(&plan, MAX_VERIFY_DRAFTS, k);
        assert_eq!((round.mtp_steps, round.max_drafts), (k, k), "B = {}", k + 1);
    }
    assert_eq!(v14_round_from_plan(&plan, 1, 4).mtp_steps, 1);
}

#[test]
fn wave4b_adaptive_mtp_depth_moves_between_2_and_base() {
    assert_eq!(initial_adaptive_mtp_steps(4), 3);
    assert_eq!(initial_adaptive_mtp_steps(3), 3);
    assert_eq!(initial_adaptive_mtp_steps(2), 2);
    assert_eq!(initial_adaptive_mtp_steps(1), 1);
    // Full accept (`emitted == verify_b`): +1 up to the base.
    assert_eq!(next_adaptive_mtp_steps(4, 3, 4, 4, true), 4);
    assert_eq!(next_adaptive_mtp_steps(4, 4, 5, 5, true), 4);
    assert_eq!(next_adaptive_mtp_steps(3, 3, 4, 4, true), 3);
    // Zero accept (only the correction emitted): -1 down to 2.
    assert_eq!(next_adaptive_mtp_steps(4, 4, 1, 5, true), 3);
    assert_eq!(next_adaptive_mtp_steps(4, 3, 1, 4, true), 2);
    assert_eq!(next_adaptive_mtp_steps(4, 2, 1, 3, true), 2);
    // Partial accept and MTP-skipped rounds keep the depth.
    assert_eq!(next_adaptive_mtp_steps(4, 3, 2, 4, true), 3);
    assert_eq!(next_adaptive_mtp_steps(4, 3, 8, 8, false), 3);
    // Fixed depth 1 never moves.
    assert_eq!(next_adaptive_mtp_steps(1, 1, 2, 2, true), 1);
    assert_eq!(next_adaptive_mtp_steps(1, 1, 1, 2, true), 1);
}

#[test]
fn wave5b_dflash2_is_off_by_default() {
    assert_eq!(LiveEngineConfig::default().dflash2_dir, None);
}

#[test]
fn power_mode_shapes_spec_breakeven_and_decode_workload_regime() {
    use crate::adaptive_ecu::{BlackwellCostModel, OnlineStepTimers, PowerMode, WorkloadRegime};
    assert_eq!(LiveEngineConfig::default().power_mode, PowerMode::Auto);

    assert_eq!(classify_decode_workload_regime(0), WorkloadRegime::Idle);
    assert_eq!(
        classify_decode_workload_regime(1),
        WorkloadRegime::MemBoundDecode
    );
    assert_eq!(
        classify_decode_workload_regime(8),
        WorkloadRegime::MemBoundDecode
    );
    assert_eq!(
        classify_decode_workload_regime(16),
        WorkloadRegime::HighBatchDecode
    );

    let gb10 = BlackwellCostModel::from_profile(&HardwareProfile::gb10_spark(), 8);
    let mut timers = OnlineStepTimers::default();
    timers.record_plain_step(8, 25.0);
    timers.record_verify_round_k(8, 8, 50.0); // raw breakeven e* = 2.0
    let tr = SlotSpecTracker {
        rounds: 5,
        last_was_spec: false,
        ema_emit: 2.4,
        ..SlotSpecTracker::default()
    }; // clears 2.0 * 1.1 = 2.2 in Full/Auto, but fails 2.0 * 1.35 * 1.1 = 2.97 in Eco!

    assert!(ecu_slot_allow_spec_with_energy(
        &tr,
        &EcuSpecGateCtx {
            active_c: 8,
            k: 8,
            has_grammar: false,
            unified: true,
            timers: &timers,
            model: &gb10,
            energy_multiplier: 1.0,
        },
    ));
    assert!(!ecu_slot_allow_spec_with_energy(
        &tr,
        &EcuSpecGateCtx {
            active_c: 8,
            k: 8,
            has_grammar: false,
            unified: true,
            timers: &timers,
            model: &gb10,
            energy_multiplier: 1.35,
        },
    ));
}

#[test]
fn wave5b_dflash2_config_parses_the_checkpoint_config_and_rejects_every_mismatch() {
    let cfg = Dflash2Config::from_json_str(&wave5b_dflash2_config_json().to_string())
        .expect("canonical DFlash2 config");
    assert_eq!(cfg.target_layer_ids, [19, 23, 27, 31, 35]);
    assert_eq!(cfg.mask_token_id, 248_077);
    assert_eq!(cfg.block_size, 8);
    assert!((cfg.rms_norm_eps - 1e-6).abs() < 1e-12);
    assert!((cfg.rope_theta - 1e7).abs() < 1e-3);

    // Missing optional eps / theta fall back to the SGLang defaults.
    let mut minimal = wave5b_dflash2_config_json();
    minimal.as_object_mut().unwrap().remove("rms_norm_eps");
    minimal.as_object_mut().unwrap().remove("rope_theta");
    let cfg = Dflash2Config::from_json_str(&minimal.to_string()).expect("defaults");
    assert!((cfg.rms_norm_eps - 1e-6).abs() < 1e-12);
    assert!((cfg.rope_theta - 1e7).abs() < 1e-3);

    let mismatches: [(&str, serde_json::Value); 13] = [
        ("/num_hidden_layers", serde_json::json!(4)),
        ("/hidden_size", serde_json::json!(4096)),
        ("/intermediate_size", serde_json::json!(8192)),
        ("/num_attention_heads", serde_json::json!(32)),
        ("/num_key_value_heads", serde_json::json!(4)),
        ("/head_dim", serde_json::json!(256)),
        ("/sliding_window", serde_json::json!(4096)),
        ("/is_causal", serde_json::json!(false)),
        ("/dflash_config/block_size", serde_json::json!(16)),
        ("/dflash_config/mask_token_id", serde_json::json!(151_643)),
        ("/dflash_config/target_layer_ids", serde_json::json!([1, 2, 3, 4, 5])),
        ("/dflash_config/selector_rank", serde_json::json!(128)),
        ("/dflash_config/selector_top_k", serde_json::json!(32)),
    ];
    for (ptr, bad) in mismatches {
        let mut v = wave5b_dflash2_config_json();
        *v.pointer_mut(ptr).unwrap() = bad;
        let err = Dflash2Config::from_json_str(&v.to_string())
            .expect_err(&format!("{ptr} mismatch must be rejected"))
            .to_string();
        let field = ptr.rsplit('/').next().unwrap();
        assert!(err.contains(field), "{ptr}: error `{err}` must name the field");
    }
    let mut missing = wave5b_dflash2_config_json();
    missing.as_object_mut().unwrap().remove("dflash_config");
    assert!(Dflash2Config::from_json_str(&missing.to_string()).is_err());
    assert!(Dflash2Config::from_json_str("not json").is_err());
}

#[test]
fn wave5b_dflash2_taps_are_the_attention_inputs_of_target_layer_plus_one() {
    assert_eq!(dflash2_tap_index_for_layer(20), Some(0));
    assert_eq!(dflash2_tap_index_for_layer(24), Some(1));
    assert_eq!(dflash2_tap_index_for_layer(28), Some(2));
    assert_eq!(dflash2_tap_index_for_layer(32), Some(3));
    assert_eq!(dflash2_tap_index_for_layer(36), Some(4));
    assert_eq!(dflash2_tap_index_for_layer(19), None);
    assert_eq!(dflash2_tap_index_for_layer(35), None);
    let taps: Vec<usize> = (0..qwen4_core::NUM_LAYERS)
        .filter_map(dflash2_tap_index_for_layer)
        .collect();
    assert_eq!(taps, vec![0, 1, 2, 3, 4]);
    // All five capture layers are linear-attention (GDN) layers.
    for l in [20usize, 24, 28, 32, 36] {
        assert!(!(l + 1).is_multiple_of(qwen4_core::FULL_ATTENTION_INTERVAL));
    }
    assert_eq!(DFLASH2_TAP_ROW_ELEMS, 5 * 2048);
}

#[test]
fn wave5b_dflash2_checkpoint_has_81_bf16_tensors_and_fuses_qkv_and_gate_up() {
    let specs = dflash2_tensor_specs();
    assert_eq!(specs.len(), 81);
    let names: HashSet<&str> = specs.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(names.len(), 81, "tensor names must be unique");
    for must in [
        "fc.weight",
        "hidden_norm.weight",
        "norm.weight",
        "candidate_selector.hidden_projection.weight",
        "candidate_selector.predecessor_codebook",
        "candidate_selector.successor_codebook",
        "layers.4.self_attn.k_proj.weight",
        "layers.0.attention_conv.base_kernel",
        "layers.3.mlp_conv.kernel_projection.weight",
    ] {
        assert!(names.contains(must), "missing {must}");
    }
    let total: usize = specs
        .iter()
        .map(|(_, s)| s.iter().product::<usize>() * 2)
        .sum();
    // ~754 MiB of BF16 weights.
    assert_eq!(total, 790_317_568);
    assert_eq!(total / (1024 * 1024), 753);

    let layout = plan_dflash2_layout(wave5b_meta).expect("layout");
    assert_eq!(layout.total_bytes, total);
    for l in 0..DFLASH2_NUM_LAYERS {
        let ly = &layout.layers[l];
        // `[q; k; v]` contiguous: `kv_proj` is a zero-copy view at `+2048 * 2048 * 2`.
        assert_eq!(ly.kv_proj, ly.qkv_proj + 2048 * 2048 * 2);
        assert_eq!(ly.kv_proj, ly.qkv_proj + DFLASH2_KV_PROJ_BYTE_OFF);
        assert_eq!(
            layout.copies.iter().find(|c| c.name == format!("layers.{l}.self_attn.v_proj.weight")).unwrap().dst,
            ly.qkv_proj + (2048 + 256) * 2048 * 2
        );
        // `[gate; up]` contiguous.
        assert_eq!(
            layout.copies.iter().find(|c| c.name == format!("layers.{l}.mlp.up_proj.weight")).unwrap().dst,
            ly.gate_up_proj + 6144 * 2048 * 2
        );
    }
    // Every tensor lands in a disjoint range covering the whole buffer.
    let mut ranges: Vec<(usize, usize)> =
        layout.copies.iter().map(|c| (c.dst, c.dst + c.bytes)).collect();
    ranges.sort_unstable();
    assert_eq!(ranges[0].0, 0);
    for w in ranges.windows(2) {
        assert_eq!(w[0].1, w[1].0, "ranges must tile the buffer");
    }
    assert_eq!(ranges.last().unwrap().1, total);

    // Wrong shape, wrong dtype, and missing tensors are rejected by name.
    let err = plan_dflash2_layout(|n| {
        if n == "fc.weight" {
            Some((qwen4_core::DType::BF16, vec![2048, 8192]))
        } else {
            wave5b_meta(n)
        }
    })
    .unwrap_err()
    .to_string();
    assert!(err.contains("fc.weight"), "{err}");
    let err = plan_dflash2_layout(|n| {
        if n == "norm.weight" {
            Some((qwen4_core::DType::F32, vec![2048]))
        } else {
            wave5b_meta(n)
        }
    })
    .unwrap_err()
    .to_string();
    assert!(err.contains("norm.weight"), "{err}");
    let err = plan_dflash2_layout(|n| {
        if n == "layers.2.mlp.down_proj.weight" {
            None
        } else {
            wave5b_meta(n)
        }
    })
    .unwrap_err()
    .to_string();
    assert!(err.contains("layers.2.mlp.down_proj.weight"), "{err}");
}

#[test]
fn wave5b_dflash2_state_is_a_10_mib_bf16_ring_plus_chunk_sized_taps() {
    assert_eq!(dflash2_ring_kv_bytes(), 5 * 2 * 2048 * 2 * 128 * 2);
    assert_eq!(dflash2_ring_kv_bytes(), 10 * 1024 * 1024);
    // One layer's K (or V) ring: `[2048, 2, 128]` BF16 = 1 MiB.
    assert_eq!(DFLASH2_RING_KV_LAYER_BYTES, 1024 * 1024);
    assert_eq!(dflash2_taps_bytes(1024), 20 * 1024 * 1024);
    assert_eq!(dflash2_taps_bytes(256), 5 * 1024 * 1024);
    // Taps always cover at least one 8-row verify batch.
    assert_eq!(dflash2_taps_bytes(1), 8 * 5 * 2048 * 2);
    assert_eq!(DFLASH2_SPLITKV_SPLITS, 4);
    assert_eq!(DFLASH2_SPLITKV_OUT_F32S, 8 * 16 * V21_DFLASH2_SPLITKV_SPLITS * 128);
    assert_eq!(DFLASH2_SPLITKV_ML_F32S, 8 * 16 * V21_DFLASH2_SPLITKV_SPLITS);
}

#[test]
fn wave5b_dflash2_context_ingest_keeps_only_the_trailing_window_in_chunks_of_8() {
    // A 30K prompt projects only its last 2048 tokens.
    let plan = dflash2_ingest_range(0, 30_000, 30_000, DFLASH2_SLIDING_WINDOW);
    assert_eq!(plan, Some(Dflash2IngestRange { row_offset: 27_952, start_pos: 27_952, count: 2048 }));
    // A chunk that ends before the window is skipped entirely.
    assert_eq!(dflash2_ingest_range(0, 1024, 30_000, 2048), None);
    // A chunk straddling the window start ingests only its tail.
    assert_eq!(
        dflash2_ingest_range(27_648, 1024, 30_000, 2048),
        Some(Dflash2IngestRange { row_offset: 304, start_pos: 27_952, count: 720 })
    );
    // Short prompts and decode rounds ingest everything.
    assert_eq!(
        dflash2_ingest_range(0, 100, 100, 2048),
        Some(Dflash2IngestRange { row_offset: 0, start_pos: 0, count: 100 })
    );
    assert_eq!(
        dflash2_ingest_range(500, 8, 508, 2048),
        Some(Dflash2IngestRange { row_offset: 0, start_pos: 500, count: 8 })
    );
    assert_eq!(dflash2_ingest_range(10, 0, 10, 2048), None);

    let chunks: Vec<(usize, usize)> = dflash2_gemv_chunks(20).collect();
    assert_eq!(chunks, vec![(0, 8), (8, 8), (16, 4)]);
    assert_eq!(dflash2_gemv_chunks(2048).count(), 256);
    assert!(dflash2_gemv_chunks(2048).all(|(_, n)| n == 8));
    assert_eq!(dflash2_gemv_chunks(0).count(), 0);
}

#[test]
fn wave5b_dflash2_ring_is_valid_only_when_the_whole_window_was_ingested() {
    let mut cov = Dflash2Coverage::default();
    assert!(cov.is_valid(2048, 0));
    // Fresh 30K prefill: only `[27952, 30000)` is projected and that is the full window.
    cov.advance(27_952, 2048);
    assert_eq!(cov, Dflash2Coverage { from: 27_952, end: 30_000 });
    assert!(cov.is_valid(2048, 30_000));
    // Out of sync with the target sequence position.
    assert!(!cov.is_valid(2048, 30_001));
    // Decode rounds append contiguously.
    cov.advance(30_000, 8);
    assert!(cov.is_valid(2048, 30_008));

    // A restored 5K prefix without a ring snapshot leaves a gap: invalid until 2048 new
    // tokens refill the window, then drafting resumes on its own.
    let mut cov = Dflash2Coverage::default();
    cov.advance(5_000, 100);
    assert_eq!(cov, Dflash2Coverage { from: 5_000, end: 5_100 });
    assert!(!cov.is_valid(2048, 5_100));
    cov.advance(5_100, 1_948);
    assert!(cov.is_valid(2048, 7_048));

    cov.reset();
    assert_eq!(cov, Dflash2Coverage::default());
}

#[test]
fn wave5b_dflash2_round_prefers_deterministic_drafts_then_dflash2_then_legacy() {
    use Dflash2RoundKind::*;
    assert_eq!(select_dflash2_round(false, true, 0), Legacy);
    assert_eq!(select_dflash2_round(true, false, 0), Legacy);
    assert_eq!(select_dflash2_round(true, true, 0), Dflash2);
    assert_eq!(select_dflash2_round(true, true, 3), Dflash2);
    assert_eq!(select_dflash2_round(true, true, 4), Deterministic);
    assert_eq!(select_dflash2_round(true, true, 7), Deterministic);
    // Verify width follows the configured draft length and the remaining budget.
    assert_eq!(dflash2_draft_count(7, 7), 7);
    assert_eq!(dflash2_draft_count(5, 7), 5);
    assert_eq!(dflash2_draft_count(7, 2), 2);
    assert_eq!(dflash2_draft_count(7, 0), 0);
}

#[test]
fn wave5b_boot_json_exposes_v15_kernels_and_dflash2() {
    let stats = BootStats {
        v15_kernels_loaded: V15KernelsLoaded {
            moe_expert_major_v15: true,
            dflash2_suite: false,
        },
        dflash2_loaded: true,
        dflash2_load_ms: 812.5,
        ..BootStats::default()
    };
    let json = stats.to_json(None);
    assert_eq!(json["v15_kernels_loaded"]["moe_expert_major_v15"], true);
    assert_eq!(json["v15_kernels_loaded"]["dflash2_suite"], false);
    assert_eq!(json["dflash2_loaded"], true);
    assert_eq!(json["dflash2_load_ms"], 812.5);
}

#[test]
fn wave5b_profile_json_carries_dflash2_and_v15_fields() {
    let v15 = V15KernelsLoaded {
        moe_expert_major_v15: true,
        dflash2_suite: true,
    };
    let json = dflash2_profile_fields(true, Some(412.25), v15);
    assert_eq!(json["dflash2_loaded"], true);
    assert_eq!(json["dflash2_graph_us"], 412.25);
    assert_eq!(json["v15_kernels_loaded"]["moe_expert_major_v15"], true);
    assert_eq!(json["v15_kernels_loaded"]["dflash2_suite"], true);
    let off = dflash2_profile_fields(false, None, V15KernelsLoaded::default());
    assert_eq!(off["dflash2_loaded"], false);
    assert!(off["dflash2_graph_us"].is_null());
    // `components_us` gains a `b8` entry next to `b2` / `b4`.
    assert_eq!(PROFILE_COMPONENT_BATCHES, [2, 4, 8]);
}

#[test]
fn wave5b_decode_stats_count_dflash2_rounds() {
    let mut stats = DecodeStats::default();
    stats.dflash2_rounds += 2;
    stats.dflash2_draft_tokens += 14;
    stats.dflash2_us += 900;
    let json = stats.to_json();
    assert_eq!(json["dflash2_rounds"], 2);
    assert_eq!(json["dflash2_draft_tokens"], 14);
    assert_eq!(json["dflash2_us"], 900);
}

#[test]
fn wave6b_mtp_kv_sync_runs_only_when_dflash2_does_not_own_the_round() {
    use Dflash2RoundKind::*;
    assert!(should_run_mtp_kv_sync(false, Legacy));
    assert!(!should_run_mtp_kv_sync(false, Dflash2));
    assert!(!should_run_mtp_kv_sync(false, Deterministic));
    assert!(should_run_mtp_kv_sync(true, Dflash2));
    assert!(should_run_mtp_kv_sync(true, Deterministic));
}

#[test]
fn wave6b_dflash2_lmhead_uses_the_shortlist_only_when_every_piece_is_present() {
    assert!(select_dflash2_lmhead_shortlist(true, true, true, true));
    assert!(!select_dflash2_lmhead_shortlist(false, true, true, true));
    assert!(!select_dflash2_lmhead_shortlist(true, false, true, true));
    assert!(!select_dflash2_lmhead_shortlist(true, true, false, true));
    assert!(!select_dflash2_lmhead_shortlist(true, true, true, false));
}

#[test]
fn wave7b_think_prose_phase_detection() {
    // The prompt leaves `<think>` open, so the committed text starts inside it.
    assert!(is_in_think_prose("Let me check the photos", true));
    assert!(!is_in_think_prose("Let me check</think>\n\n{", true));
    assert!(!is_in_think_prose("plain answer", false));
    // An explicit `<think>` in the output opens prose, its close ends it.
    assert!(is_in_think_prose("<think>\nhmm", false));
    assert!(!is_in_think_prose("<think>\nhmm</think>\nAnswer", false));
    assert!(is_in_think_prose("<think>a</think>b<think>\nagain", false));
    // A tool call is never prose.
    assert!(!is_in_think_prose("checking<tool_call>\n<function=", true));
}

#[test]
fn w6e_wide_gpus_shrink_think_drafts_only_below_ema_1_4() {
    assert_eq!(DEFAULT_THINK_SHRINK_EMA, 2.8);
    assert_eq!(adaptive_think_shrink_ema(170), 1.4, "RTX 5090");
    assert_eq!(adaptive_think_shrink_ema(188), 1.4, "RTX PRO 6000");
    assert_eq!(adaptive_think_shrink_ema(48), DEFAULT_THINK_SHRINK_EMA, "GB10");
    let think = "Let me reconsider the boundary";
    let at = |ema: f32, sms: usize| {
        select_adaptive_dflash2_draft_len(
            &AdaptiveDflash2State { ema_accept: ema },
            true,
            7,
            think,
            true,
            adaptive_think_shrink_ema(sms),
        )
    };
    assert_eq!(at(2.0, 170), 7, "B = 8 costs only +23% over B = 4 on RTX 5090");
    assert_eq!(at(1.39, 170), 3);
    assert_eq!(at(1.4, 170), 7);
    assert_eq!(at(2.0, 48), 3);
}

#[test]
fn w6e_shortlist_pacing_counts_only_verified_dflash2_rows() {
    // 3 DFlash2 rows + 4 suffix rows verified, 1 accepted: not a full DFlash2 round.
    assert_eq!(dflash2_pacing_sample(3, 7, 1), (3, 1));
    let mut g = Dflash2ShortlistGuard::new(true);
    for _ in 0..8 {
        let (rows, acc) = dflash2_pacing_sample(3, 7, 1);
        g.observe(rows, acc, false);
    }
    assert!(g.use_shortlist(), "suffix-extended short rounds never trip the guard");
    // A full 7-row DFlash2 round extended to 15 rows: acceptance counts DFlash2 rows only.
    assert_eq!(dflash2_pacing_sample(7, 15, 12), (7, 7));
    assert_eq!(dflash2_pacing_sample(7, 15, 1), (7, 1));
    // Grammar prefix owned the round (no DFlash2 rows), or the verify was shorter.
    assert_eq!(dflash2_pacing_sample(0, 6, 6), (0, 0));
    assert_eq!(dflash2_pacing_sample(7, 4, 2), (4, 2));
    let mut g = Dflash2ShortlistGuard::new(true);
    for _ in 0..4 {
        let (rows, acc) = dflash2_pacing_sample(7, 15, 1);
        g.observe(rows, acc, false);
    }
    assert!(!g.use_shortlist());
}

#[test]
fn w6e_mtp_saved_hc_copy_only_when_an_mtp_head_can_read_it() {
    assert!(should_save_mtp_verify_hc(true));
    assert!(!should_save_mtp_verify_hc(false));
}

#[test]
fn wave7b_adaptive_dflash2_draft_len_shrinks_only_inside_think_prose() {
    let think = "Checking the seller's photos";
    let json = "ok</think>\n\n{\n  \"category\": \"";
    let mut st = AdaptiveDflash2State::default();
    assert_eq!(st.ema_accept, 5.0);
    // Fresh state: full depth everywhere.
    assert_eq!(select_adaptive_dflash2_draft_len(&st, true, 7, think, true, DEFAULT_THINK_SHRINK_EMA), 7);

    // Low acceptance in think prose: ema 5.0 -> 3.6 -> 2.69 -> 2.1. Only `B = 4` (3 drafts)
    // and `B = 8` (7 drafts) remain: `B = 5` was strictly dominated (Wave 9B).
    st.observe(7, 1);
    assert!((st.ema_accept - 3.6).abs() < 1e-4);
    assert_eq!(select_adaptive_dflash2_draft_len(&st, true, 7, think, true, DEFAULT_THINK_SHRINK_EMA), 7);
    st.observe(7, 1);
    assert!((st.ema_accept - 2.69).abs() < 1e-4);
    assert_eq!(select_adaptive_dflash2_draft_len(&st, true, 7, think, true, DEFAULT_THINK_SHRINK_EMA), 3);
    st.observe(7, 1);
    assert!(st.ema_accept < 2.6);
    assert_eq!(select_adaptive_dflash2_draft_len(&st, true, 7, think, true, DEFAULT_THINK_SHRINK_EMA), 3);
    // Outside think (JSON / tool call / answer) always uses the full depth.
    assert_eq!(select_adaptive_dflash2_draft_len(&st, true, 7, json, true, DEFAULT_THINK_SHRINK_EMA), 7);
    // Disabled knob or a non-default draft length never changes depth.
    assert_eq!(select_adaptive_dflash2_draft_len(&st, false, 7, think, true, DEFAULT_THINK_SHRINK_EMA), 7);
    assert_eq!(select_adaptive_dflash2_draft_len(&st, true, 5, think, true, DEFAULT_THINK_SHRINK_EMA), 5);

    // A fully accepted round promotes straight back to `B = 8`.
    st.observe(3, 3);
    assert_eq!(st.ema_accept, 5.5);
    assert_eq!(select_adaptive_dflash2_draft_len(&st, true, 7, think, true, DEFAULT_THINK_SHRINK_EMA), 7);
    // Zero drafts verified is not a full accept.
    let mut z = AdaptiveDflash2State { ema_accept: 2.0 };
    z.observe(0, 0);
    assert!(z.ema_accept < 2.0);
}

#[test]
fn wave7b_grammar_backed_rounds_become_deterministic() {
    use Dflash2RoundKind::*;
    assert_eq!(select_dflash2_round_v17(true, true, 3, 3), Deterministic);
    assert_eq!(select_dflash2_round_v17(true, true, 7, 5), Deterministic);
    assert_eq!(select_dflash2_round_v17(true, true, 2, 2), Dflash2);
    assert_eq!(select_dflash2_round_v17(true, true, 3, 0), Dflash2, "3 suffix tokens");
    assert_eq!(select_dflash2_round_v17(true, true, 4, 0), Deterministic, "suffix >= 4");
    assert_eq!(select_dflash2_round_v17(true, true, 0, 0), Dflash2);
    assert_eq!(select_dflash2_round_v17(false, true, 4, 4), Legacy);
    assert_eq!(select_dflash2_round_v17(true, false, 4, 4), Legacy);
}

#[test]
fn wave7b_shortlist_guard_drops_the_shortlist_after_sustained_misses() {
    // 3 consecutive full rounds accepting <= 1 outside think prose.
    let mut g = Dflash2ShortlistGuard::new(true);
    g.observe(7, 1, false);
    g.observe(7, 0, false);
    assert!(g.use_shortlist());
    g.observe(7, 1, false);
    assert!(!g.use_shortlist());
    // Stays off for the rest of the request.
    g.observe(7, 7, false);
    assert!(!g.use_shortlist());

    // Normal acceptance resets the streak.
    let mut g = Dflash2ShortlistGuard::new(true);
    for _ in 0..10 {
        g.observe(7, 1, false);
        g.observe(7, 1, false);
        g.observe(7, 4, false);
    }
    assert!(g.use_shortlist());

    // Inside think prose it takes 4 consecutive misses.
    let mut g = Dflash2ShortlistGuard::new(true);
    for _ in 0..3 {
        g.observe(7, 1, true);
    }
    assert!(g.use_shortlist());
    g.observe(7, 0, true);
    assert!(!g.use_shortlist());

    // Shallow (adaptive `B < 8`) rounds neither count nor reset.
    let mut g = Dflash2ShortlistGuard::new(true);
    g.observe(7, 1, false);
    g.observe(3, 0, false);
    g.observe(7, 1, false);
    g.observe(4, 4, false);
    g.observe(7, 0, false);
    assert!(!g.use_shortlist());

    // A request that starts off the shortlist never turns it on.
    let mut g = Dflash2ShortlistGuard::new(false);
    g.observe(7, 7, false);
    assert!(!g.use_shortlist());
}

#[test]
fn wave9b_adaptive_dflash2_draft_len_drops_the_dominated_b5_tier() {
    let think = "Let me reconsider the boundary";
    let at = |ema: f32| {
        select_adaptive_dflash2_draft_len(&AdaptiveDflash2State { ema_accept: ema }, true, 7, think, true, DEFAULT_THINK_SHRINK_EMA)
    };
    assert_eq!(at(0.0), 3);
    assert_eq!(at(2.79), 3);
    assert_eq!(at(2.8), 7);
    assert_eq!(at(3.5), 7);
    assert_eq!(at(5.5), 7);
    // No acceptance estimate ever selects the dominated `B = 5` (4 drafts).
    for i in 0..=600 {
        let n = at(i as f32 / 100.0);
        assert!(n == 3 || n == 7, "ema {} -> {n}", i as f32 / 100.0);
    }
}

#[test]
fn wave9b_dflash2_nvfp4_needs_knob_and_both_kernels() {
    assert!(should_use_v19_dflash2_nvfp4(true, true, true));
    assert!(!should_use_v19_dflash2_nvfp4(false, true, true));
    assert!(!should_use_v19_dflash2_nvfp4(true, false, true));
    assert!(!should_use_v19_dflash2_nvfp4(true, true, false));
}

#[test]
fn wave9b_dflash2_nvfp4_layout_offsets_kv_slice_and_vram_savings() {
    let lay = plan_dflash2_nvfp4_layout();
    let l0 = lay.layers[0];
    assert_eq!((l0.qkv.w_off, l0.qkv.s_off, l0.qkv.ts, l0.qkv.n, l0.qkv.k), (0, 0, 0, 2560, 2048));
    assert_eq!((l0.o.w_off, l0.o.s_off, l0.o.ts, l0.o.n, l0.o.k), (2_621_440, 327_680, 1, 2048, 2048));
    assert_eq!((l0.gate.w_off, l0.gate.s_off, l0.gate.ts), (4_718_592, 589_824, 2));
    assert_eq!((l0.gate.n, l0.gate.k), (6144, 2048));
    assert_eq!((l0.up.w_off, l0.up.s_off, l0.up.ts), (11_010_048, 1_376_256, 3));
    assert_eq!((l0.up.n, l0.up.k), (6144, 2048));
    assert_eq!((l0.down.w_off, l0.down.s_off, l0.down.ts), (17_301_504, 2_162_688, 4));
    assert_eq!((l0.down.n, l0.down.k), (2048, 6144));
    assert_eq!((lay.layers[1].qkv.w_off, lay.layers[1].qkv.s_off, lay.layers[1].qkv.ts), (23_592_960, 2_949_120, 5));

    // `kv` is the `[512, 2048]` tail of `qkv`, sharing its tensor scale and ending at `o`.
    let kv = l0.kv();
    assert_eq!((kv.w_off, kv.s_off, kv.ts, kv.n, kv.k), (2_097_152, 262_144, 0, 512, 2048));
    assert_eq!(kv.w_off + kv.n * kv.k / 2, l0.o.w_off);
    assert_eq!(kv.s_off + kv.n * kv.k / 16, l0.o.s_off);
    for (l, ly) in lay.layers.iter().enumerate() {
        assert_eq!(ly.kv().ts, ly.qkv.ts, "layer {l}");
        for m in [ly.qkv, ly.kv(), ly.o, ly.gate, ly.up, ly.down] {
            assert_eq!(m.w_off % 16, 0, "layer {l} weights 16-byte aligned");
            assert_eq!(m.s_off % 16, 0, "layer {l} scales 16-byte aligned");
        }
    }

    // 236M weights: 118 MB of nibbles + 14.7 MB of block scales, 25 tensor scales.
    assert_eq!(lay.weight_bytes, 117_964_800);
    assert_eq!(lay.scale_bytes, 14_745_600);
    assert_eq!(lay.tensor_scales, 25);
    let last = lay.layers[DFLASH2_NUM_LAYERS - 1].down;
    assert_eq!(last.w_off + last.n * last.k / 2, lay.weight_bytes);
    assert_eq!(last.s_off + last.n * last.k / 16, lay.scale_bytes);
    let fp8 = plan_dflash2_fp8_layout();
    // Like for like: the 5 layers' linears (FP8 also holds `fc`, NVFP4 keeps it BF16).
    let fp8_total = fp8.weight_bytes + fp8.scale_bytes - (fp8.fc.n * fp8.fc.k + fp8.fc.n * 4);
    let nvfp4_total = lay.weight_bytes + lay.scale_bytes;
    assert_eq!(fp8_total, 236_308_480);
    assert_eq!(nvfp4_total, 132_710_400);
    // -44% bytes streamed per draft vs FP8.
    assert_eq!(100 - nvfp4_total * 100 / fp8_total, 44);
}

#[test]
fn wave9b_profile_fields_expose_v19_kernels_and_dflash2_nvfp4() {
    let v19 = V19KernelsLoaded {
        moe_down_atomic: true,
        gdn_4way_conv_tc_b8: false,
        lmhead_topk_fast: true,
        dflash2_gemv_nvfp4_tc_b8: true,
        dflash2_gate_up_swiglu_nvfp4_tc_b8: false,
        dflash2_conv_rmsnorm: true,
    };
    let prof = v19_profile_fields(v19, true, true, Some(31.25));
    assert_eq!(prof["v19_kernels_loaded"]["moe_down_atomic"], true);
    assert_eq!(prof["v19_kernels_loaded"]["gdn_4way_conv_tc_b8"], false);
    assert_eq!(prof["v19_kernels_loaded"]["dflash2_gate_up_swiglu_nvfp4_tc_b8"], false);
    assert_eq!(prof["v19_kernels_loaded"]["dflash2_conv_rmsnorm"], true);
    assert_eq!(prof["v19"], true);
    assert_eq!(prof["dflash2_nvfp4"], true);
    assert_eq!(prof["dflash2_graph_shortlist_us"], 31.25);
    let off = v19_profile_fields(V19KernelsLoaded::default(), false, false, None);
    assert_eq!(off["v19"], false);
    assert_eq!(off["dflash2_nvfp4"], false);
    assert!(off["dflash2_graph_shortlist_us"].is_null());
    assert_eq!(off["v19_kernels_loaded"]["moe_down_atomic"], false);
}

#[test]
fn wave10b_dflash2_component_counts_match_the_draft_pass() {
    let fused = dflash2_component_counts(true, false);
    let names: Vec<&str> = fused.iter().map(|(n, _)| *n).collect();
    assert_eq!(
        names,
        [
            "embed",
            "rmsnorm",
            "conv_proj",
            "grouped_conv_pre",
            "qkv",
            "qk_norm_rope",
            "attn_sliding",
            "attn_reduce",
            "o_proj",
            "post_conv_rmsnorm",
            "mlp_gate_up",
            "mlp_down",
            "hidden_proj",
            "bf16_to_f32",
            "shortlist_lmhead",
            "topk_reduce",
            "selector_walk",
        ]
    );
    let count = |c: &[(&str, usize)], name: &str| c.iter().find(|(n, _)| *n == name).map(|(_, k)| *k);
    assert_eq!(count(&fused, "rmsnorm"), Some(1));
    assert_eq!(count(&fused, "post_conv_rmsnorm"), Some(2 * DFLASH2_NUM_LAYERS));
    assert_eq!(count(&fused, "conv_proj"), Some(10));
    assert_eq!(count(&fused, "grouped_conv_pre"), Some(10));
    for name in ["qkv", "qk_norm_rope", "attn_sliding", "attn_reduce", "o_proj", "mlp_gate_up", "mlp_down"] {
        assert_eq!(count(&fused, name), Some(5), "{name}");
    }
    for name in ["embed", "hidden_proj", "bf16_to_f32", "shortlist_lmhead", "topk_reduce", "selector_walk"] {
        assert_eq!(count(&fused, name), Some(1), "{name}");
    }
    // V19 conv + RMSNorm folds the 10 post-block RMSNorms into the 10 post convs: 82 -> 72.
    let split = dflash2_component_counts(false, false);
    assert_eq!(count(&split, "rmsnorm"), Some(11));
    assert_eq!(count(&split, "grouped_conv_post"), Some(10));
    assert_eq!(count(&split, "post_conv_rmsnorm"), None);
    assert_eq!(fused.iter().map(|(_, k)| k).sum::<usize>(), 72);
    assert_eq!(split.iter().map(|(_, k)| k).sum::<usize>(), 82);
}

#[test]
fn wave10b_dflash2_components_us_scales_sums_and_reports_the_graph_gap() {
    let comps = [
        ("embed", 1.5, 1),
        ("qkv", 10.25, 5),
        ("attn_sliding", 3.333, 5),
    ];
    let v = dflash2_components_us(&comps, Some(100.0));
    assert_eq!(v["embed"]["per_launch_us"], 1.5);
    assert_eq!(v["embed"]["count"], 1);
    assert_eq!(v["embed"]["total_us"], 1.5);
    assert_eq!(v["qkv"]["total_us"], 51.25);
    // 3.333 * 5 = 16.665 -> 16.67 (two decimals, like every other component).
    assert_eq!(v["attn_sliding"]["total_us"], 16.67);
    assert_eq!(v["sum_us"], 69.42);
    assert_eq!(v["gap_us"], 30.58);
    assert_eq!(v["graph_us"], 100.0);
    let no_graph = dflash2_components_us(&comps, None);
    assert_eq!(no_graph["sum_us"], 69.42);
    assert!(no_graph["gap_us"].is_null());
    assert!(no_graph["graph_us"].is_null());
}

#[test]
fn wave11b_v21_dflash2_gates_and_split_counts() {
    assert!(should_use_v21_dflash2_attn(true, 8, true));
    assert!(!should_use_v21_dflash2_attn(true, 7, true), "row pairs");
    assert!(!should_use_v21_dflash2_attn(false, 8, true), "knob");
    assert!(!should_use_v21_dflash2_attn(true, 8, false), "kernel");
    assert_eq!(dflash2_attn_splits(true), 16);
    assert_eq!(dflash2_attn_splits(false), DFLASH2_SPLITKV_SPLITS as i32);
    assert_eq!(DFLASH2_SPLITKV_SPLITS, 4);

    assert!(should_use_v21_dflash2_shortlist(true, true));
    assert!(!should_use_v21_dflash2_shortlist(false, true));
    assert!(!should_use_v21_dflash2_shortlist(true, false));

    assert!(should_use_v21_dflash2_conv_proj(true, true));
    assert!(!should_use_v21_dflash2_conv_proj(false, true));
    assert!(!should_use_v21_dflash2_conv_proj(true, false));
}

#[test]
fn wave11b_dflash2_component_counts_fold_conv_proj_into_the_v21_conv() {
    let count = |c: &[(&str, usize)], name: &str| c.iter().find(|(n, _)| *n == name).map(|(_, k)| *k);
    let fused = dflash2_component_counts(true, true);
    assert_eq!(count(&fused, "conv_proj_grouped_conv"), Some(2 * DFLASH2_NUM_LAYERS));
    assert_eq!(count(&fused, "conv_proj"), None);
    assert_eq!(count(&fused, "grouped_conv_pre"), None);
    assert_eq!(fused[2].0, "conv_proj_grouped_conv", "same stage order as the draft pass");
    // V21 conv + proj folds the 10 pre-block conv projections: 72 -> 62 launches.
    assert_eq!(fused.iter().map(|(_, k)| k).sum::<usize>(), 62);
    let v19_only = dflash2_component_counts(true, false);
    assert_eq!(count(&v19_only, "conv_proj"), Some(10));
    assert_eq!(count(&v19_only, "grouped_conv_pre"), Some(10));
    assert_eq!(count(&v19_only, "conv_proj_grouped_conv"), None);
    assert_eq!(v19_only.iter().map(|(_, k)| k).sum::<usize>(), 72);
    let none = dflash2_component_counts(false, true);
    assert_eq!(none.iter().map(|(_, k)| k).sum::<usize>(), 72);
    // The profiler sums the fused stage exactly once.
    let comps = [("conv_proj_grouped_conv", 2.5, 10), ("attn_sliding", 4.0, 5)];
    let v = dflash2_components_us(&comps, Some(50.0));
    assert_eq!(v["conv_proj_grouped_conv"]["total_us"], 25.0);
    assert_eq!(v["sum_us"], 45.0);
    assert_eq!(v["gap_us"], 5.0);
}

#[test]
fn wave12b_decode_stats_header_prints_dflash2_ms_after_mtp_ms() {
    let stats = DecodeStats {
        decode_rounds: 48,
        total_emitted: 288,
        mtp_us: 1_000,
        dflash2_us: 35_600,
        dflash2_rounds: 42,
        ..DecodeStats::default()
    };
    let header = stats.format_header_value();
    assert!(header.contains(",mtp_ms=1.0,dflash2_ms=35.6,restore_ms=0.0,"), "{header}");
    // Requests without DFlash2 rounds keep the pre-V22 header byte for byte.
    assert!(!DecodeStats::default().format_header_value().contains("dflash2_ms"));
}

#[test]
fn wave1b2a_dynamic_shortlist_appendix_dedups_caps_and_wipes_on_release() {
    let base: Vec<i32> = (0..100).collect();
    let mut app = DynamicShortlistAppendix::new(&base);
    assert_eq!(app.base_len(), 100);
    assert!(app.tokens().is_empty());

    // Base-shortlist tokens and duplicates are dropped; latest tokens come first.
    app.register_slot(3, &[5, 500, 501, 500, 99, 502]);
    assert_eq!(app.tokens(), &[502, 500, 501]);
    assert!(app.take_dirty());
    assert!(!app.take_dirty());

    // Another slot sharing a token keeps it unique in the table.
    app.register_slot(7, &[600, 501, 601]);
    let t: std::collections::HashSet<i32> = app.tokens().iter().copied().collect();
    assert_eq!(t.len(), app.tokens().len(), "unique");
    assert_eq!(t, [500, 501, 502, 600, 601].into_iter().collect());

    // Anchor tokens extend a slot's contribution.
    app.add_tokens_for_slots([(7, &[700, 42][..])]);
    assert!(app.tokens().contains(&700));
    assert!(!app.tokens().contains(&42));

    // Releasing slot 3 drops 500 / 502 but 501 survives via slot 7.
    app.release_slot(3);
    let t: std::collections::HashSet<i32> = app.tokens().iter().copied().collect();
    assert_eq!(t, [501, 600, 601, 700].into_iter().collect());
    assert!(app.take_dirty());

    // Cap at 1,024 entries across slots.
    let many: Vec<i32> = (10_000..12_000).collect();
    app.register_slot(1, &many);
    app.register_slot(2, &(20_000..21_000).collect::<Vec<_>>());
    assert_eq!(app.tokens().len(), DFLASH2_CTX_SHORTLIST_CAP);
    let t: std::collections::HashSet<i32> = app.tokens().iter().copied().collect();
    assert_eq!(t.len(), DFLASH2_CTX_SHORTLIST_CAP);
    assert!(t.iter().all(|id| *id >= 100));
    // Round-robin keeps every slot represented.
    assert!(t.iter().any(|id| (20_000..21_000).contains(id)));
    assert!(t.iter().any(|id| (10_000..12_000).contains(id)));

    // Device payload is always the full capacity, zero-padded past the live entries.
    let payload = app.device_payload();
    assert_eq!(payload.len(), DFLASH2_CTX_SHORTLIST_CAP);

    // Strict ZDR: once every slot is released nothing survives, host or device payload.
    for slot in [1, 2, 7] {
        app.release_slot(slot);
    }
    assert!(app.tokens().is_empty());
    assert!(app.device_payload().iter().all(|&id| id == 0));
    assert_eq!(app.active_slots(), 0);
}

#[test]
fn resolve_use_sm120_respects_force_override() {
    // unified_memory, sm_count, force
    assert!(resolve_use_sm120(false, 170, false), "RTX 5090");
    assert!(resolve_use_sm120(false, 188, false), "RTX PRO 6000");
    assert!(resolve_use_sm120(false, 96, false));
    assert!(!resolve_use_sm120(false, 95, false));
    assert!(resolve_use_sm120(true, 48, false), "GB10 Spark (48 SMs) auto-enables sm_120/121 kernels");
    assert!(!resolve_use_sm120(true, 24, false), "small unified iGPU stays off without force");
    assert!(resolve_use_sm120(true, 170, false), "large unified GPU auto-enables");
    assert!(resolve_use_sm120(true, 24, true), "QWEN4_FORCE_SM120=1 forces it");
    assert!(resolve_use_sm120(false, 20, true));
}

#[test]
fn wave3c_spec_pool_is_sized_for_k12_and_the_fused_lmhead_drops_the_logits_buffer() {
    let vocab = qwen4_core::VOCAB_SIZE;
    let lay = ConcurrentSpecLayout::new(32, vocab);
    assert_eq!(lay.b_max, 384, "32 slots: the 384-row verify ceiling");
    assert_eq!(lay.verify_taps, 384 * 5 * 2048 * 4);
    // Sized for the 32 vocab slices of the V29 `lm_head` (V27 / V25 write 16).
    assert_eq!(lay.lmhead_stage1, 384 * V29_LMHEAD_V_BLOCKS * 32 * 4);
    assert_eq!(lay.gdn_conv_hist, 30 * 32 * 15 * 8192 * 4);
    assert_eq!(lay.gdn_replay_kv, 30 * 32 * 15 * 48 * 128 * 2);
    assert_eq!(lay.ple_conv_hist, 32 * 21 * 8192 * 4);
    assert_eq!(lay.multi_slot_logits, 128 * vocab * 4);
    let fused = ConcurrentSpecLayout::with_lmhead(32, vocab, true);
    assert_eq!(fused.multi_slot_logits, 0);
    let saved = lay.total_bytes() - fused.total_bytes();
    assert_eq!(saved, 128 * vocab * 4);
    assert!(saved > 121 * 1024 * 1024, "fused lm_head saves {saved} bytes");
    const { assert!(CONCURRENT_SPEC_PINNED_READBACK_BYTES >= 32 * 12 * 4 + 32 * 4) };
}

#[test]
fn wave3c_dirac_rows_keep_k12_suffix_drafts_lossless_at_t0_and_t02() {
    let (ids, probs, lens) = dirac_draft_rows(&[42, 7, 9]);
    assert_eq!((ids.len(), probs.len(), lens), (3 * 32, 3 * 32, vec![1, 1, 1]));
    for (i, s) in [42, 7, 9].into_iter().enumerate() {
        assert_eq!(ids[i * 32], s);
        assert_eq!(probs[i * 32], 1.0);
        assert!(ids[i * 32 + 1..(i + 1) * 32].iter().all(|&x| x == 0));
        assert!(probs[i * 32 + 1..(i + 1) * 32].iter().all(|&x| x == 0.0));
    }

    // Softmax of the same logits at T = 0.2 (sharp) and T = 1: a point-mass draft on any
    // token reproduces the target exactly. T = 0 is the argmax chain, which needs no q.
    let logits = [2.0f64, 1.5, 0.3, -1.0, 0.9];
    for t in [0.2f64, 1.0] {
        let e: Vec<f64> = logits.iter().map(|l| (l / t).exp()).collect();
        let z: f64 = e.iter().sum();
        let p: Vec<f64> = e.iter().map(|x| x / z).collect();
        for s in 0..p.len() {
            let mut q = vec![0.0; p.len()];
            q[s] = 1.0;
            let out = wave3c_spec_step_output(&p, &q);
            for (o, pi) in out.iter().zip(&p) {
                assert!((o - pi).abs() < 1e-12, "T = {t}, draft {s}: {out:?} vs {p:?}");
            }
        }
    }

    // K = 12 needs C * 12 <= 384 rows (MoE tile cliff) on top of the scratch rows.
    assert_eq!(select_hybrid_spec_k(&[11; 32], 4096, 32, 16), 12, "32 x 12 = 384");
    assert_eq!(select_hybrid_spec_k(&[11; 32], 383, 32, 16), 8);
    assert_eq!(select_hybrid_spec_k(&[11; 33], 4096, 33, 16), 8, "33 x 12 = 396 > 384");
    assert_eq!(ADAPTIVE_SPEC_K_MAX_VERIFY_ROWS, 384);
}

#[test]
fn masked_spec_round_never_fails_capture_on_masked_stage2() {
    let src = super::GPU_ENGINE_PROD_SRC;
    let start = src.find("fn decode_concurrent_spec_step(").expect("spec step");
    let body = &src[start..start + src[start..].find("fn decode_concurrent_step(").expect("end")];
    let decide = body.find("spec.spec_graphs.action(").expect("graph decision");
    let gate = body.find("let has_active_grammar").expect("grammar gate");
    assert!(gate < decide, "the grammar gate must be computed before the verify stage loop");
    let bypass = &body[body.find("SpecStageExec::MaskedEager => {").expect("masked stage 2")..];
    let bypass = &bypass[..bypass.find("continue;").expect("bypass end")];
    assert!(!bypass.contains("capture_ok = false"), "a masked stage 2 must not fail a capture");
}

#[test]
fn mtp_embed_gather_is_one_2d_copy_of_stream0_rows() {
    let copy = hc_stream0_gather_2d(0x1000, 0x2000_0000, 2048);
    assert_eq!(copy.width_in_bytes, qwen4_core::HIDDEN_SIZE * 4);
    assert_eq!(copy.width_in_bytes, 8192);
    assert_eq!(copy.dst_pitch, 8192);
    assert_eq!(copy.src_pitch, qwen4_core::HC_COUNT * qwen4_core::HIDDEN_SIZE * 4);
    assert_eq!(copy.height, 2048);
    assert_eq!((copy.dst_device, copy.src_device), (0x1000, 0x2000_0000));
    assert_eq!(copy.src_memory_type, cuda_memcpy2d_abi::CU_MEMORYTYPE_DEVICE);
    assert_eq!(copy.dst_memory_type, cuda_memcpy2d_abi::CU_MEMORYTYPE_DEVICE);
}

#[test]
fn w6e_grammar_rows_are_dirac_regardless_of_the_dflash2_sample() {
    // Target and DFlash2 both put 0.5 on the grammar token 0. Choosing the proposal by
    // whether DFlash2's sample matched emitted token 0 with probability 0.75.
    let (p, q) = ([0.5, 0.5], [0.5, 0.5]);
    assert!((w6e_emit_prob(&p, &q, 0, 0) - 0.5).abs() < 1e-12);
    assert!((w6e_emit_prob(&p, &q, 0, 1) - 0.5).abs() < 1e-12);
    // Any other target / drafter pair also reproduces the target exactly.
    let (p, q) = ([0.2, 0.3, 0.5], [0.6, 0.1, 0.3]);
    for tok in 0..3 {
        assert!((w6e_emit_prob(&p, &q, 2, tok) - p[tok]).abs() < 1e-12);
    }
    // A matching DFlash2 sample still stages the grammar prefix on Dirac rows and drops the
    // DFlash2 rows behind it (they were conditioned on DFlash2's own prefix).
    let burst = HybridBurst { tokens: vec![10, 11], grammar: 2 };
    let plan = hybrid_slot_drafts(Some(&[10, 11, 12, 13]), &burst, 15, |base| {
        assert_eq!(base, &[10, 11]);
        (vec![40, 41], 1)
    });
    assert_eq!((plan.drafts, plan.dirac_from, plan.grammar, plan.suffix), (vec![10, 11, 40, 41], 0, 3, 1));
    // Without a grammar prefix DFlash2's rows and distributions stay untouched.
    let none = HybridBurst { tokens: Vec::new(), grammar: 0 };
    let plan = hybrid_slot_drafts(Some(&[10, 11]), &none, 15, |_| (vec![7], 0));
    assert_eq!(hybrid_point_mass_mask(&plan), 0b100);
    assert_eq!((plan.drafts, plan.dirac_from, plan.suffix), (vec![10, 11, 7], 2, 1));
    // The grammar prefix is capped at `cap`.
    let long = HybridBurst { tokens: vec![1, 2, 3], grammar: 3 };
    let plan = hybrid_slot_drafts(Some(&[9]), &long, 2, |_| unreachable!());
    assert_eq!((plan.drafts, plan.dirac_from, plan.grammar), (vec![1, 2], 0, 2));
}

#[test]
fn w7e_thinking_budget_tracker_counts_reasoning_and_closes_at_budget() {
    const OPEN: i32 = 7;
    const CLOSE: i32 = 8;
    assert!(ThinkingBudgetTracker::new(&[1, OPEN], None, Some(CLOSE), Some(2), Some(4)).is_none());
    assert!(ThinkingBudgetTracker::new(&[1, OPEN], Some(OPEN), Some(CLOSE), None, None).is_none());
    let mut t = ThinkingBudgetTracker::new(&[1, OPEN, 10], Some(OPEN), Some(CLOSE), Some(2), Some(4)).expect("t");
    assert!(t.in_think(), "the prompt left <think> open");
    t.observe(20);
    assert_eq!(t.reasoning_tokens(), 1);
    assert!(!t.should_close_think(true), "below the soft budget");
    t.observe(21);
    assert!(!t.should_close_think(false), "the soft budget waits for a sentence end");
    assert!(t.should_close_think(true));
    t.observe(22);
    t.observe(23);
    assert!(t.should_close_think(false), "the hard budget ignores sentence ends");
    t.observe(CLOSE);
    assert!(!t.in_think());
    assert_eq!(t.reasoning_tokens(), 4, "</think> itself is not reasoning");
    assert!(!t.should_close_think(true));
    t.observe(30);
    assert_eq!(t.reasoning_tokens(), 4);
    // A think the prompt already closed stays closed until the model opens another.
    let mut t = ThinkingBudgetTracker::new(&[OPEN, 5, CLOSE, 9], Some(OPEN), Some(CLOSE), None, Some(1)).expect("t");
    assert!(!t.in_think());
    t.observe(OPEN);
    t.observe(40);
    assert!(t.should_close_think(false));
    // `sync` consumes only tokens it has not seen.
    let mut t = ThinkingBudgetTracker::new(&[OPEN], Some(OPEN), Some(CLOSE), None, Some(3)).expect("t");
    t.sync(&[1, 2]);
    t.sync(&[1, 2, 3]);
    assert_eq!(t.reasoning_tokens(), 3);
    assert!(text_ends_sentence("done.") && text_ends_sentence("ok!\n") && text_ends_sentence("?"));
    assert!(text_ends_sentence("a\n") && text_ends_sentence("end. "));
    assert!(!text_ends_sentence("word") && !text_ends_sentence(""));
}

#[test]
fn w7e_driver_forces_think_close_on_the_unfed_token_of_a_block() {
    const OPEN: i32 = 7;
    const CLOSE: i32 = 8;
    let log = Wave2cLogRef::default();
    let mut be = W7MixedBackend::new(4);
    be.think = (Some(OPEN), Some(CLOSE));
    let mut sched = wave2c_scheduler(4, 4096);
    let mut thinking = wave2c_job(1, 20, 12, None, None, &log);
    thinking.input.prompt_tokens.push(OPEN);
    let n = thinking.input.prompt_tokens.len() as i32;
    thinking.input.pos_t = (0..n).collect();
    thinking.input.pos_h = (0..n).collect();
    thinking.input.pos_w = (0..n).collect();
    thinking.ext.thinking_budget_hard = Some(5);
    let jobs = vec![thinking, wave2c_job(2, 20, 12, None, None, &log)];
    run_concurrent_batch_with(&mut be, Some(&mut sched), jobs, || None);
    // tok0 + 4 tokens reach 5 reasoning tokens; the next block's last token (index 8) is
    // replaced by `</think>`.
    let toks = wave2c_tokens(&log, 1);
    assert_eq!(toks[..9], [1000, 1001, 1002, 1003, 1004, 1005, 1006, 1007, CLOSE]);
    assert_eq!(toks.len(), 12);
    assert!(toks[9..].iter().all(|&t| t != CLOSE), "closed once");
    // The forced `</think>` is the slot's next fed token: KV / SSM see what the client saw.
    let slot = be.inner.prefills.iter().find(|p| p.1 == 1).expect("job 1").0;
    assert!(be.fed.contains(&(slot, CLOSE)));
    assert_eq!(wave2c_tokens(&log, 2), (0..12).map(|k| 2000 + k).collect::<Vec<_>>(), "no budget, no change");
    assert_eq!(sched.thinking_budget_closures(), 1);
    assert_eq!(wave2c_done(&log, 1).reasoning_tokens, 8);
}

#[test]
fn v7_compact_spec_k_for_unified_memory_and_discrete_untouched() {
    // Discrete GPUs (RTX 5090 / PRO 6000) stay 100% unchanged: K=8 for C>=8, K=16 for C<8.
    assert_eq!(select_adaptive_spec_k_for_hw(&[15; 4], 4096, 4, 16, None, false), 16);
    assert_eq!(select_adaptive_spec_k_for_hw(&[11; 8], 4096, 8, 16, None, false), 8);
    assert_eq!(select_adaptive_spec_k_for_hw(&[11; 32], 4096, 32, 16, None, false), 8);

    // Unified memory (GB10 Spark): compact K=4 at C>=4 keeps C*K >= 16 (W4A4 V31 M64 active)
    // while avoiding B=128/256 verify bloat; C<4 preserves select_hybrid_spec_k widening.
    assert_eq!(select_adaptive_spec_k_for_hw(&[7; 2], 4096, 2, 16, None, true), 8);
    assert_eq!(select_adaptive_spec_k_for_hw(&[15; 2], 4096, 2, 16, None, true), 16);
    assert_eq!(select_adaptive_spec_k_for_hw(&[7; 4], 4096, 4, 16, None, true), 4);
    assert_eq!(select_adaptive_spec_k_for_hw(&[7; 8], 4096, 8, 16, None, true), 4);
    assert_eq!(select_adaptive_spec_k_for_hw(&[7; 16], 4096, 16, 16, None, true), 4);
    assert_eq!(select_adaptive_spec_k_for_hw(&[7; 32], 4096, 32, 16, None, true), 4);
    // Explicit override always wins on both topologies.
    assert_eq!(select_adaptive_spec_k_for_hw(&[7; 32], 4096, 32, 16, Some(3), true), 3);
    assert_eq!(select_adaptive_spec_k_for_hw(&[7; 16], 4096, 16, 16, Some(8), true), 8);
}

#[test]
fn v33_lmhead_and_shortlist_split_sizing_fills_48_sms_within_stage1_buffer() {
    // GB10 48-SM UMA: B=64 -> 96x1=96 CTAs (2.0 CTAs/SM); B=128 -> 48x2=96 CTAs (zero tail).
    assert_eq!(v33_lmhead_v_blocks(64, 512, true), 96);
    assert_eq!(v33_lmhead_v_blocks(128, 512, true), 48);
    assert_eq!(v33_lmhead_v_blocks(256, 512, true), 48);
    assert_eq!(v33_lmhead_v_blocks(384, 512, true), 32);
    // Fits inside b_max * 32 buffer; falls back to 32 when b_max is small.
    assert_eq!(v33_lmhead_v_blocks(64, 64, true), 32);
    // Discrete GPU untouched.
    assert_eq!(v33_lmhead_v_blocks(64, 512, false), 32);

    // Shortlist W4A4: 48x2=96 CTAs at C=16 (B=112), 24x4=96 CTAs at C=32 (B=224).
    assert_eq!(v33_shortlist_nvb(112, 512, true), 48);
    assert_eq!(v33_shortlist_nvb(224, 512, true), 24);
    assert_eq!(v33_shortlist_nvb(112, 512, false), CONCURRENT_SPEC_LMHEAD_BLOCKS);
}

#[test]
fn v10_hybrid_all_covered_for_k_skips_dflash2_at_k4_with_3_forced_tokens() {
    assert!(hybrid_all_covered_for_k(&[3, 4, 3], 4));
    assert!(!hybrid_all_covered_for_k(&[3, 2, 3], 4));
    assert!(!hybrid_all_covered_for_k(&[5, 5], 8));
    assert!(hybrid_all_covered_for_k(&[6, 7], 8));
    assert!(!hybrid_all_covered_for_k(&[], 4));
}

#[test]
fn lever1_adaptive_spec_k_respects_override_and_concurrency_cap() {
    // Default C>=8 cap keeps verify rows compact (K=8) when max_k_override is None.
    assert_eq!(select_adaptive_spec_k_for_hw(&[11; 32], 4096, 32, 16, None, false), 8);
    assert_eq!(select_adaptive_spec_k_for_hw(&[11; 8], 4096, 8, 16, None, false), 8);
    // Low concurrency C<8 still allows wider hybrid bursts up to 16.
    assert_eq!(select_adaptive_spec_k_for_hw(&[15; 4], 4096, 4, 16, None, false), 16);
    // Explicit override lets benchmarks A/B K=12 at C=32 and compact K=2..7 verify rounds.
    assert_eq!(select_adaptive_spec_k_for_hw(&[11; 32], 4096, 32, 16, Some(12), false), 12);
    assert_eq!(select_adaptive_spec_k_for_hw(&[7; 32], 4096, 32, 16, Some(4), false), 4);
    assert_eq!(select_adaptive_spec_k_for_hw(&[7; 4], 4096, 4, 16, Some(3), false), 3);
    assert_eq!(select_adaptive_spec_k_for_hw(&[7; 4], 4096, 4, 16, Some(2), false), 2);
}

#[test]
fn spec_stays_inside_hysteresis_band() {
    use crate::adaptive_ecu::{BlackwellCostModel, OnlineStepTimers};
    let model = BlackwellCostModel::from_profile(&qwen4_core::HardwareProfile::gb10_spark(), 8);
    let mut times = OnlineStepTimers::default();
    times.record_plain_step(16, 40.0);
    times.record_verify_round_k(16, 4, 84.0);
    let mut slot = SlotSpecTracker::default();
    let threshold = times.online_breakeven_emit(16, 4, &model);
    for _ in 0..2 {
        slot.record_spec_round_with_breakeven(2, 16, threshold, true);
    }
    assert!(times.schmitt_allow_spec(16, 4, slot.ema_emit, true, &model));
    assert!(ecu_slot_allow_spec(&slot, 16, 4, false, true, &times, &model));
    // The legacy fixed-threshold policy still exits below its table breakeven itself: 3
    // tokens at C = 16 is inside 90% of 3.5 yet cools down.
    let mut legacy = SlotSpecTracker::default();
    for _ in 0..2 {
        legacy.record_spec_round_for_hw(3, 16, true);
    }
    assert_eq!(legacy.cooldown, SLOT_SPEC_COOLDOWN_TICKS_UMA);
}

#[test]
fn a3_auto_hint_respects_the_namespace_of_its_policy() {
    use crate::qwen4_tokenizer::{IM_END_ID, IM_START_ID};
    let mut prompt = vec![IM_START_ID, 7];
    prompt.resize(319, 11);
    prompt.push(IM_END_ID);
    prompt.resize(512, 10);
    let key = |name: &str| {
        let ext = GenerateRequestExt {
            generic_prefix_cache_ttl_secs: Some(17),
            generic_prefix_cache_write: true,
            generic_prefix_cache_tenant: Some(name.to_owned()),
            ..Default::default()
        };
        auto_system_prefix_hint(&prompt, &ext, &[7]).unwrap().key
    };
    assert_ne!(key("namespace-a"), key("namespace-b"));
}

#[test]
fn f6_plain_thinking_grammars_skip_gpu_masks() {
    use crate::json_grammar::{JsonGrammarState, SchemaNode};
    let schema = SchemaNode::from_json_schema(&serde_json::json!({"type": "object"}));
    let mut g_thinking = JsonGrammarState::new(schema.clone(), true, Some(151668));
    assert!(g_thinking.is_in_thinking());
    let slots = [Some(g_thinking.clone()), None];
    assert!(
        !rows_need_grammar_masks([0, 1], &slots),
        "thinking-only grammars must not force masked_v31 GPU bitmasks in plain decode"
    );
    assert!(g_thinking.advance_bytes(151668, b"</think>", false));
    assert!(!g_thinking.is_in_thinking());
    let slots_after = [Some(g_thinking), None];
    assert!(
        rows_need_grammar_masks([0, 1], &slots_after),
        "leaving </think> must enable GPU grammar bitmasks"
    );

    // Host-side EOS filtering on the unmasked top-32 path drops EOS and selects the next token.
    let mut sampler = crate::qwen4_sampler::TokenSampler::new(42);
    let greedy = SamplingParams { temperature: 0.0, top_k: 32, ..Default::default() };
    let eos_ids = [151643usize, 151645usize];
    let cands = [(151645i32, 10.0f32), (151643, 9.0), (42, 5.0), (99, 1.0)];
    assert_eq!(
        sample_from_topk_candidates_forbid_ids(&mut sampler, &cands, &greedy, &[], &eos_ids),
        Some(42)
    );
    // Negative sentinel IDs are filtered out consistently with sample_from_topk_candidates_masked.
    let with_neg = [(-1i32, 100.0f32), (151645, 10.0), (42, 5.0)];
    assert_eq!(
        sample_from_topk_candidates_forbid_ids(&mut sampler, &with_neg, &greedy, &[], &eos_ids),
        Some(42)
    );
    let only_neg_and_eos = [(-1i32, 100.0f32), (151645, 10.0)];
    assert_eq!(
        sample_from_topk_candidates_forbid_ids(
            &mut sampler,
            &only_neg_and_eos,
            &greedy,
            &[],
            &eos_ids,
        ),
        None
    );
    // Degenerate case: all candidates are EOS -> returns None to trigger full-logits fallback.
    let all_eos = [(151645i32, 10.0f32), (151643, 9.0)];
    assert_eq!(
        sample_from_topk_candidates_forbid_ids(&mut sampler, &all_eos, &greedy, &[], &eos_ids),
        None
    );

    // Full-logits thinking EOS masking forbids EOS and falls back to </think> if all non-EOS are -inf.
    let mut logits = vec![-10.0f32; 8];
    logits[0] = 50.0; // EOS
    logits[1] = 40.0; // EOS
    logits[3] = 5.0; // valid thinking token
    assert_eq!(
        sample_thinking_non_eos_logits(&mut sampler, &mut logits, &greedy, &[], &[0, 1], Some(2)),
        3
    );
    let mut deg_logits = vec![f32::NEG_INFINITY; 8];
    deg_logits[0] = 10.0;
    assert_eq!(
        sample_thinking_non_eos_logits(&mut sampler, &mut deg_logits, &greedy, &[], &[0, 1], Some(2)),
        2,
        "degenerate all-EOS logits must fall back to think_close_id instead of EOS"
    );
}

#[test]
fn f6_spec_verify_skips_gpu_masks_until_close_or_eos_and_recovers_bonus_eos() {
    use crate::json_grammar::{JsonGrammarState, SchemaNode};
    let schema = SchemaNode::from_json_schema(&serde_json::json!({"type": "object"}));
    let think_close = 151668i32;
    let eos_ids = [151643usize, 151645usize];
    let g_thinking = JsonGrammarState::new(schema.clone(), true, Some(think_close));
    let mut g_json = JsonGrammarState::new(schema, true, Some(think_close));
    assert!(g_json.advance_bytes(think_close, b"</think>", false));

    // Slot 0 thinking, slot 1 no grammar, k = 4 (3 drafts per slot).
    let slots_think = [Some(g_thinking.clone()), None];
    let clean_drafts = [10, 11, 12, 20, 21, 22];
    assert!(
        !spec_rows_need_grammar_masks(&[0, 1], &clean_drafts, 4, &slots_think, &eos_ids),
        "all-thinking drafts without </think> or EOS must stay on fast unmasked verify"
    );
    // Draft crossing </think> in slot 0 triggers GPU masks.
    let close_drafts = [10, think_close, 12, 20, 21, 22];
    assert!(spec_rows_need_grammar_masks(&[0, 1], &close_drafts, 4, &slots_think, &eos_ids));
    // Draft containing EOS in slot 0 triggers GPU masks.
    let eos_drafts = [10, 11, 151645, 20, 21, 22];
    assert!(spec_rows_need_grammar_masks(&[0, 1], &eos_drafts, 4, &slots_think, &eos_ids));
    // Draft containing </think> or EOS in non-grammar slot 1 does NOT trigger GPU masks.
    let non_gram_drafts = [10, 11, 12, think_close, 151645, 22];
    assert!(!spec_rows_need_grammar_masks(&[0, 1], &non_gram_drafts, 4, &slots_think, &eos_ids));
    // Slot already outside <think> always triggers GPU masks.
    let slots_json = [Some(g_thinking), Some(g_json)];
    assert!(spec_rows_need_grammar_masks(&[0, 1], &clean_drafts, 4, &slots_json, &eos_ids));

    // Unmasked verify EOS recovery: detects when a thinking-grammar slot's final unconsumed
    // bonus/correction token is EOS and maps it to its exact row in scratch.x_in.
    let accepted = vec![vec![10, 11, 151645], vec![20, 151645]];
    assert_eq!(
        spec_thinking_eos_rows(&[0, 1], &accepted, 4, &slots_think, &eos_ids),
        vec![(0, 2)],
        "only thinking-grammar slot 0 emitting EOS at block index 2 needs resampling"
    );
    // No recovery needed when slot 0 emits </think> (valid transition) or ordinary token.
    let accepted_ok = vec![vec![10, think_close], vec![20, 151645]];
    assert!(spec_thinking_eos_rows(&[0, 1], &accepted_ok, 4, &slots_think, &eos_ids).is_empty());
}

#[test]
fn f9_masked_spec_shape_captures_immediately_after_warmup() {
    let mut cache = SpecGraphCache::<[Option<u32>; CONCURRENT_SPEC_GRAPH_STAGES]>::default();
    let key = concurrent_spec_graph_key(16, 4, true, true, 1);
    // 1st round (masked) warms cuBLASLt plans eagerly.
    assert_eq!(cache.action(key, true, true, false), SpecGraphAction::Eager);
    // 2nd round (masked) captures stages 0, 1, 3 immediately while stage 2 runs MaskedEager.
    assert_eq!(
        cache.action(key, true, true, false),
        SpecGraphAction::Capture,
        "a warm masked shape must capture stages 0/1/3 immediately instead of staying eager forever"
    );
    assert_eq!(
        [0, 1, 2, 3].map(|g| plan_spec_stage_exec(SpecGraphAction::Capture, g, false, true, true, false)),
        [SpecStageExec::Capture, SpecStageExec::Capture, SpecStageExec::MaskedEager, SpecStageExec::Capture]
    );
    assert!(spec_round_capture_complete([true, true, false, true], true));
    assert!(!spec_round_capture_complete([true, true, false, true], false));
    cache.insert(key, [Some(0), Some(1), None, Some(3)]);

    // 3rd round (still masked): replays stages 0, 1, 3 and runs only stage 2 MaskedEager.
    assert_eq!(cache.action(key, true, true, false), SpecGraphAction::Replay);
    let cached = *cache.get(key).expect("cached");
    assert_eq!(
        [0, 1, 2, 3].map(|g| plan_spec_stage_exec(
            SpecGraphAction::Replay,
            g,
            cached[g].is_some(),
            true,
            true,
            cache.is_stage2_failed(key),
        )),
        [SpecStageExec::Replay, SpecStageExec::Replay, SpecStageExec::MaskedEager, SpecStageExec::Replay]
    );

    // 4th round (first unmasked round): replays 0/1/3 and captures stage 2 to complete the entry.
    assert_eq!(cache.action(key, true, true, false), SpecGraphAction::Replay);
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
    cache.get_mut(key).expect("cached")[2] = Some(2);

    // 5th round (unmasked): replays all 4 stages.
    let full = cache.get(key).expect("cached");
    assert_eq!(
        [0, 1, 2, 3].map(|g| plan_spec_stage_exec(
            SpecGraphAction::Replay,
            g,
            full[g].is_some(),
            false,
            true,
            cache.is_stage2_failed(key),
        )),
        [SpecStageExec::Replay, SpecStageExec::Replay, SpecStageExec::Replay, SpecStageExec::Replay]
    );

    // Genuine capture error marks the shape failed and keeps it eager.
    cache.mark_failed(key);
    assert_eq!(cache.action(key, true, true, false), SpecGraphAction::Eager);
}

#[test]
fn tdd_single_stream_k0_tail_enforces_thinking_budget() {
    let src = super::GPU_ENGINE_PROD_SRC;
    let k0_start = src
        .find("if k == 0 {\n                        full_history.push(cur_tok);")
        .expect("single-stream k == 0 branch");
    let k0_end = k0_start + src[k0_start..].find("let t_round_start = Instant::now();").expect("end of k == 0");
    let k0_body = &src[k0_start..k0_end];
    assert!(
        k0_body.contains("self.single_stream_think("),
        "single-stream k == 0 speculative tail must enforce thinking budget via self.single_stream_think"
    );
}

#[test]
fn tdd_grammar_off_critical_path_c1_json_spec_and_sampling_policy() {
    let src = super::GPU_ENGINE_PROD_SRC;
    // 1. upload_grammar_masks must memcpy u32 slice, not loop byte-by-byte with to_le_bytes().
    let up_start = src.find("fn upload_grammar_masks(").expect("upload_grammar_masks");
    let up_body = &src[up_start..up_start + 1200];
    assert!(
        !up_body.contains("to_le_bytes()"),
        "upload_grammar_masks must memcpy the u32 slice directly instead of byte-by-byte to_le_bytes()"
    );
    // 2. V31_LMHEAD_MASKED must use v33_lmhead_v_blocks (nvb=96 on GB10) instead of clamping to 32.
    let lm_start = src
        .find("fn launch_batched_lmhead_stage1_v25_masked(")
        .expect("launch_batched_lmhead_stage1_v25_masked");
    let lm_body = &src[lm_start..lm_start + 1600];
    assert!(
        !lm_body.contains("self.wave3c.v30.lmhead && vocab_mask.is_none()"),
        "V31_LMHEAD_MASKED must allow v33_lmhead_v_blocks (nvb=96 on GB10)"
    );
    // 3. Single-stream JSON Schema must NOT unconditionally disable speculation.
    let spec_start = src
        .find("let spec_active = single_stream_spec_active(")
        .expect("single_stream_spec_active");
    let spec_body = &src[spec_start.saturating_sub(200)..spec_start + 300];
    assert!(
        !spec_body.contains("!single_has_grammar && single_stream_spec_active"),
        "single-stream JSON Schema must run optimistic lazy grammar verification with DFlash2 speculation"
    );
    // 4. GPU sampling gate must reject min_p + top_p mismatch, frequency_penalty, and logit_bias.
    let minp_topp = SamplingParams {
        temperature: 0.7,
        top_k: 20,
        top_p: 0.9,
        min_p: 0.05,
        ..SamplingParams::default()
    };
    assert!(
        !can_use_gpu_stochastic_sampling(&minp_topp, true),
        "GPU top-32 sampler must not run when both min_p and top_p are active (renorm mismatch)"
    );
    let freq = SamplingParams {
        temperature: 0.2,
        top_k: 20,
        frequency_penalty: 0.3,
        ..SamplingParams::default()
    };
    assert!(!can_use_gpu_stochastic_sampling(&freq, true));
    let bias = SamplingParams {
        temperature: 0.0,
        logit_bias: vec![(10, 2.0)],
        ..SamplingParams::default()
    };
    assert!(!can_use_gpu_greedy_argmax(&bias, true));
}

#[test]
fn tdd_spark_post_proof_fixes_grammar_commit_draft_cap_and_logits_only_dflash2() {
    // 1. accept_concurrent_token with needs_worker_detok = false MUST still call
    //    on_token_committed(slot, tok) (advancing slot_grammars + slot_drafts) WITHOUT calling
    //    token_text(slot, tok) (no double UTF-8 detokenization).
    struct CommitTrackBackend {
        text_calls: Vec<(usize, i32)>,
        commit_calls: Vec<(usize, i32)>,
    }
    impl ConcurrentSlotBackend for CommitTrackBackend {
        fn serve_single(&mut self, _: ConcurrentJob) {}
        fn max_seq_len(&self) -> usize {
            1024
        }
        fn prefill_slot(
            &mut self,
            _: usize,
            _: &[u32],
            _: usize,
            _: &mut ConcurrentJob,
        ) -> anyhow::Result<SlotPrefillOutcome> {
            Ok(SlotPrefillOutcome {
                tok0: Some(10),
                summary: GenerateSummary::default(),
                rope_pos: 4,
            })
        }
        fn decode_step(&mut self, rows: &[DecodeRow<'_>]) -> anyhow::Result<Vec<i32>> {
            Ok(vec![11; rows.len()])
        }
        fn token_text(&mut self, slot: usize, token: i32) -> String {
            self.text_calls.push((slot, token));
            format!("t{token}")
        }
        fn on_token_committed(&mut self, slot: usize, token: i32) {
            self.commit_calls.push((slot, token));
        }
        fn release_slot(&mut self, _: usize) {}
        fn think_ids(&self) -> (Option<i32>, Option<i32>) {
            (None, None)
        }
        fn record_turn_trace(
            &mut self,
            _: std::sync::Arc<crate::telemetry::TurnTrace>,
            _: bool,
        ) {
        }
    }

    let mut backend = CommitTrackBackend {
        text_calls: Vec::new(),
        commit_calls: Vec::new(),
    };
    let plan = SlotCapacityPlan {
        slots: 4,
        kv_pages: 64,
        kv_bytes: 0,
        ssm_slot_bytes: 0,
        ssm_bytes: 0,
    };
    let mut sched = ConcurrentScheduler::new(&plan, KvCacheDType::FP8E4M3, 512).unwrap();
    let job = ConcurrentJob {
        job_id: 1,
        input: GenerateInput {
            prompt_tokens: vec![1, 2, 3, 4],
            pos_t: vec![0, 1, 2, 3],
            pos_h: vec![0, 1, 2, 3],
            pos_w: vec![0, 1, 2, 3],
            images: Vec::new(),
            max_tokens: 4,
            sampling: SamplingParams::default(),
            tool_hint: None,
            json_lookahead: None,
            json_schema: None,
        },
        ext: GenerateRequestExt::default(),
        on_token: Box::new(|_, _| true),
        on_done: Box::new(|_| {}),
        stop_flag: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
        enqueued_at: std::time::Instant::now(),
        needs_worker_detok: false,
    };
    let slot = sched
        .admit(
            1,
            qwen4_cache::paged_slot_pool::SlotPriority::Interactive,
            job.input.prompt_tokens.len(),
            4,
        )
        .unwrap();
    sched.complete_prefill(slot, 4).unwrap();
    let mut ls = LiveConcurrentSlot::admitted(job, 4, GenerateSummary::default(), (None, None));
    assert!(accept_concurrent_token(&mut backend, &mut sched, slot, &mut ls, 42).is_none());
    assert!(
        backend.text_calls.is_empty(),
        "needs_worker_detok=false must not run worker UTF-8 detokenization"
    );
    assert_eq!(
        backend.commit_calls,
        vec![(slot, 42)],
        "needs_worker_detok=false MUST still notify backend on_token_committed to advance JSON grammar & drafts"
    );

    // 2. allocate_per_slot_draft_cap never starves healthy slots below DFLASH2_MAX_DRAFTS (7)
    //    and caps low-EMA slots at 3 (not 1) so they cannot spiral into permanent LowAcceptance.
    assert_eq!(allocate_per_slot_draft_cap(2.0, 5, 0, 7), 7);
    assert_eq!(allocate_per_slot_draft_cap(3.0, 5, 0, 7), 7);
    assert_eq!(allocate_per_slot_draft_cap(1.2, 5, 0, 7), 3);
    assert_eq!(allocate_per_slot_draft_cap(1.2, 5, 6, 7), 6);
    assert_eq!(allocate_per_slot_draft_cap(2.0, 5, 0, 15), 7);
    assert_eq!(allocate_per_slot_draft_cap(5.0, 5, 0, 15), 7);
    assert_eq!(allocate_per_slot_draft_cap(5.0, 5, 11, 15), 11);

    // 3. C=1 LogitsOnly DFlash2 caps draft_len to 3 (B=4 instead of B=8) and skips host
    //    draft_topk DtoH readback + extra synchronize when temperature <= 0.0 (greedy).
    assert_eq!(dflash2_effective_draft_len(7, true), 7);
    assert_eq!(dflash2_effective_draft_len(7, false), 3);
    assert_eq!(dflash2_effective_draft_len(2, false), 2);
    assert!(!dflash2_needs_host_draft_dists(false, 0.0, 3));
    assert!(dflash2_needs_host_draft_dists(false, 0.7, 3));
    assert!(!dflash2_needs_host_draft_dists(true, 0.7, 3));
}

#[test]
fn tdd_stage1_always_spec_ignores_cooldown_and_gates_regressive_gb10_paths() {
    // 1. GPU-direct ATS Engram is opt-in (default OFF) because random 4 KiB file-mmap ATS walks
    //    stall GB10 for 4.33-46.47 ms per launch (12.7% GPU time vs <0.08 ms CPU gather).
    assert!(!gpu_ats_engram_enabled_from_env(None));
    assert!(!gpu_ats_engram_enabled_from_env(Some("0")));
    assert!(gpu_ats_engram_enabled_from_env(Some("1")));
    assert!(gpu_ats_engram_enabled_from_env(Some("true")));

    // 3. V34 FP8 DFlash2 GEMMs are slower than V25 BF16-act streaming GEMMs at B < 128;
    //    gate them to high-batch compute-bound regimes (`b >= 128`).
    assert!(!should_use_v34_dflash2_fp8_gemm(32, true));
    assert!(!should_use_v34_dflash2_fp8_gemm(64, true));
    assert!(should_use_v34_dflash2_fp8_gemm(128, true));
    assert!(!should_use_v34_dflash2_fp8_gemm(128, false));

    // 4. V34 pack-4 paged verify halves CTA parallelism at K=4 (8 CTAs on 48 SMs -> 1.62x
    //    slower than V25); require K >= 8 where quads >= 2 keeps SMs busy.
    assert!(!should_use_v34_paged_verify_pack4(4, true));
    assert!(!should_use_v34_paged_verify_pack4(6, true));
    assert!(should_use_v34_paged_verify_pack4(8, true));
    assert!(!should_use_v34_paged_verify_pack4(8, false));

    // 5. Concurrent GDN rollback uses 16-tile gridDim.y (642 us vs 965 us 8-tile regression).
    assert_eq!(concurrent_gdn_replay_col_tiles(), 16);

    // 6. Stage-A concurrent spec metadata (`d_row_pos`, `d_row_slots`, etc.) must be uploaded
    //    stream-ordered via `push_mapped_ctrl_slice`, never via unsynchronized host `copy_from_slice`
    //    into `uma_ctrl_slab` while prior-round async `launch_spec_ingest` is still reading them!
    let src = super::GPU_ENGINE_PROD_SRC;
    let start = src
        .find("fn decode_concurrent_spec_step(")
        .expect("decode_concurrent_spec_step");
    let end = start + src[start..].find("fn decode_concurrent_step(").expect("end");
    let body = &src[start..end];
    assert!(
        !body.contains("slot_buf.write(spec.uma_ctrl_slab"),
        "Stage-A spec metadata must not be written unsynchronized into uma_ctrl_slab while async launch_spec_ingest reads d_row_pos/d_row_slots"
    );
    assert!(
        body.contains("self.push_mapped_ctrl_slice(slot_buf.device_ptr(), bytes, stream)?"),
        "Stage-A spec metadata must be uploaded stream-ordered via push_mapped_ctrl_slice"
    );
}

#[test]
fn v13_p0_strict_json_exit_thinking_resets_ecu_spec_cooldown() {
    let mut tr = SlotSpecTracker {
        cooldown: SLOT_SPEC_COOLDOWN_TICKS_UMA,
        plain_ticks_unprobed: 17,
        probe_pending: false,
        ..Default::default()
    };
    // Still thinking -> do not reset.
    reset_spec_cooldown_on_json_entry(&mut tr, true, true);
    assert_eq!(tr.cooldown, SLOT_SPEC_COOLDOWN_TICKS_UMA);
    // Transition out of </think> into JSON -> immediately wake up spec probe.
    reset_spec_cooldown_on_json_entry(&mut tr, true, false);
    assert_eq!(tr.cooldown, 0);
    assert_eq!(tr.plain_ticks_unprobed, 0);
    assert!(tr.probe_pending);
}


#[test]
fn v15_b3_single_stream_k0_grammar_prune_continues_not_breaks() {
    assert!(should_continue_after_single_stream_k0_step(10, 64, 216, 131_072));
    assert!(should_continue_after_single_stream_k0_step(63, 64, 131_071, 131_072));
    assert!(!should_continue_after_single_stream_k0_step(64, 64, 270, 131_072));
    assert!(!should_continue_after_single_stream_k0_step(10, 64, 131_072, 131_072));

    let src = super::GPU_ENGINE_PROD_SRC;
    let k0_start = src.find("if k == 0 {").expect("k == 0 branch");
    let k0_end = k0_start + src[k0_start..].find("// V9 ping-pong pre-verify prep:").expect("after k == 0");
    let k0_body = &src[k0_start..k0_end];
    assert!(
        k0_body.contains("should_continue_after_single_stream_k0_step("),
        "k == 0 branch must check continuation budget instead of unconditionally breaking"
    );
    assert!(
        k0_body.contains("plan_next_speculative_drafts_inner("),
        "k == 0 branch must re-plan next drafts before continuing"
    );
    assert!(
        k0_body.contains("continue;"),
        "k == 0 branch must continue the decode loop when budget remains"
    );
}

#[test]
fn v15_b4_gdn_recur_grid_8x32_and_bf16_ws_fits_24m_l2() {
    let ws_bytes = gdn_bf16_ws_bytes(2048);
    assert_eq!(ws_bytes, 21_233_664); // 20.25 MiB
    assert!(ws_bytes < 24 * 1024 * 1024, "BF16 GDN workspace must fit inside 24 MiB L2");
    assert_eq!(gdn_recur_2warp_bf16ws_dims(), ((8, 32, 1), (64, 1, 1)));
    assert_eq!(gdn_prep_bf16ws_grid(128), (128, 16, 1));

    let src = super::GPU_ENGINE_PROD_SRC;
    for sym in [
        "gdn_prefill_tc_chunk16_prep_bf16ws_v34_sm120",
        "gdn_recur_2warp_bf16ws_v34_sm120",
    ] {
        assert!(src.contains(sym), "gpu_engine.rs must wire {sym}");
    }
}

#[test]
fn v15_b7_dflash2_tree_plan_and_lossless_verify_greedy_and_stochastic() {
    // 1. Candidate selection: confident stochastic fork stays linear (None); uncertain fork picks #2 alt.
    assert_eq!(
        select_dflash2_tree_alt_candidate(10, &[10, 20, 30], &[0.92, 0.05, 0.03], false, &[999]),
        None
    );
    assert_eq!(
        select_dflash2_tree_alt_candidate(10, &[10, 20, 30], &[0.55, 0.30, 0.15], false, &[999]),
        Some(20)
    );
    // EOS candidate is skipped in favor of next valid runner-up.
    assert_eq!(
        select_dflash2_tree_alt_candidate(10, &[10, 999, 30], &[0.50, 0.30, 0.20], false, &[999]),
        Some(30)
    );
    // Greedy picks top runner-up != primary_d0.
    assert_eq!(
        select_dflash2_tree_alt_candidate(10, &[10, 25, 30], &[1.0, 0.0, 0.0], true, &[999]),
        Some(25)
    );

    // 2. Plan packs 1 anchor + 6 primary drafts + 1 alt fork at row 7 with RoPE pos r+1.
    let plan = build_dflash2_tree_plan(100, &[10, 11, 12, 13, 14, 15, 16], 20, 50);
    assert_eq!(plan.verify_tokens, [100, 10, 11, 12, 13, 14, 15, 20]);
    assert_eq!(plan.verify_pos, [50, 51, 52, 53, 54, 55, 56, 51]);
    assert_eq!(plan.alt_token, 20);
    assert_eq!(plan.primary_len, 6);

    // 3. Engram history for row 7 must fork directly from `[..., anchor, alt_d0]`, never primary drafts.
    let win = engram_tree_verify_windows(&[7, 8], &plan.verify_tokens);
    assert_eq!(win[0], vec![7, 8, 100]);
    assert_eq!(win[1], vec![8, 100, 10]);
    assert_eq!(win[6], vec![13, 14, 15]);
    assert_eq!(win[7], vec![8, 100, 20]);

    // 4. Lossless greedy verification:
    // Case A: row 0 matches primary d0_a (10), row 1 matches d1_a (11), row 2 rejects -> [10, 11, 77]
    let out_a = verify_dflash2_tree_greedy(&plan, &[10, 11, 77, 13, 14, 15, 16, 88]);
    assert_eq!(out_a, Dflash2TreeOutcome::Primary(vec![10, 11, 77]));
    // Case B: row 0 rejects d0_a (10) AND hits alt_d0 (20) -> AltBranch([20, 88])!
    let out_b = verify_dflash2_tree_greedy(&plan, &[20, 11, 12, 13, 14, 15, 16, 88]);
    assert_eq!(out_b, Dflash2TreeOutcome::AltBranch([20, 88]));
    // Case C: row 0 rejects both d0_a and alt_d0 -> Primary([55])
    let out_c = verify_dflash2_tree_greedy(&plan, &[55, 11, 12, 13, 14, 15, 16, 88]);
    assert_eq!(out_c, Dflash2TreeOutcome::Primary(vec![55]));

    // 5. Lossless stochastic verification: empirical joint distribution matches exact p_target!
    let p0 = [(10, 0.45f32), (20, 0.35), (30, 0.20)];
    let q0 = [(10, 0.60f32), (20, 0.25), (30, 0.15)];
    let p_alt = [(88, 0.70f32), (89, 0.30)];
    let mut counts = std::collections::HashMap::<(i32, Option<i32>), usize>::new();
    let mut rng = 0x1234_5678_9abc_def0u64;
    let next_u01 = |s: &mut u64| -> f32 {
        *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*s >> 40) as f32) / ((1u64 << 24) as f32)
    };
    let trials = 20_000usize;
    for _ in 0..trials {
        let u_draft = next_u01(&mut rng);
        let d0_a = if u_draft < 0.60 {
            10
        } else if u_draft < 0.85 {
            20
        } else {
            30
        };
        let alt_d0 = if d0_a == 20 { 10 } else { 20 };
        let u_acc = next_u01(&mut rng);
        let u_res = next_u01(&mut rng);
        let u_alt = next_u01(&mut rng);
        let res = verify_dflash2_tree_row0_stochastic(
            (d0_a, alt_d0),
            &p0,
            &q0,
            &p_alt,
            [u_acc, u_res, u_alt],
        );
        *counts.entry(res).or_insert(0) += 1;
    }
    let freq = |k: (i32, Option<i32>)| *counts.get(&k).unwrap_or(&0) as f32 / trials as f32;
    let marginal = |tok: i32| -> f32 {
        counts
            .iter()
            .filter(|&(&(t0, _), _)| t0 == tok)
            .map(|(_, &c)| c)
            .sum::<usize>() as f32
            / trials as f32
    };
    assert!((marginal(10) - 0.45).abs() < 0.02, "marginal p(10) must match 0.45");
    assert!((marginal(20) - 0.35).abs() < 0.02, "marginal p(20) must match 0.35");
    assert!((marginal(30) - 0.20).abs() < 0.02, "marginal p(30) must match 0.20");
    assert!((freq((20, Some(88))) - 0.10 * 0.70).abs() < 0.015, "residual alt p(20, 88) must match 0.07");
    assert!((freq((20, Some(89))) - 0.10 * 0.30).abs() < 0.015, "residual alt p(20, 89) must match 0.03");
}

#[test]
fn wave3c_pro6000_v4_1m_b4_dflash2_short_block_and_small_n_w4a4() {
    // 1. Adaptive single-stream DFlash2 on 188-SM discrete PRO 6000:
    //    - cur_pos >= 524_288 (512K..1M) uses B=4 (draft_len=3) to halve QSA score/scan traffic.
    //    - Outside <think> (< 512K) keeps full B=8 (draft_len=7) for peak SS + 16K..256K decode.
    //    - Inside <think> (< 16K) drops to B=4 below 2.2 and steps back up at >= 2.5.
    let mut in_b4 = false;
    let low_acc = AdaptiveDflash2State { ema_accept: 1.1 }; // ema_emit = 2.1 < 2.2
    assert_eq!(
        select_adaptive_dflash2_draft_len_discrete(&low_acc, &mut in_b4, true, 7, "<think>plan", false, (188, false, 128)),
        3,
        "inside <think> (ema_emit=2.1 < 2.2) must use fast B=4"
    );
    assert!(in_b4);
    let mid_acc = AdaptiveDflash2State { ema_accept: 1.3 }; // ema_emit = 2.3 < 2.5
    assert_eq!(
        select_adaptive_dflash2_draft_len_discrete(&mid_acc, &mut in_b4, true, 7, "<think>plan", false, (188, false, 128)),
        3,
        "hysteresis keeps B=4 inside <think> until ema_emit >= 2.5"
    );
    let high_acc = AdaptiveDflash2State { ema_accept: 2.4 }; // ema_emit = 3.4 >= 3.3
    assert_eq!(
        select_adaptive_dflash2_draft_len_discrete(&high_acc, &mut in_b4, true, 7, "<think>plan", false, (188, false, 128)),
        7,
        "high acceptance inside <think> (ema_emit >= 3.3) promotes cleanly back to B=8"
    );
    assert!(!in_b4);
    assert_eq!(
        select_adaptive_dflash2_draft_len_discrete(&low_acc, &mut in_b4, true, 7, "", false, (188, false, 262_144)),
        7,
        "256K QSA decode keeps B=8 (425+ tok/s)"
    );
    assert_eq!(
        select_adaptive_dflash2_draft_len_discrete(&high_acc, &mut in_b4, true, 7, "", false, (188, false, 524_288)),
        3,
        "512K..1M QSA decode uses B=4 (halves QSA score_scratch + select_sort traffic)"
    );
    assert_eq!(
        select_adaptive_dflash2_draft_len_discrete(&high_acc, &mut in_b4, true, 7, "", false, (188, false, 1_048_576)),
        3
    );

    // 2. Cold SlotSpecTracker EMA prior for adaptive K + PRO 6000 C=4..8 calibration.
    let fresh = SlotSpecTracker::default();
    assert_eq!(effective_slot_ema_for_adaptive_k(&fresh), 2.5);
    let warm = SlotSpecTracker {
        rounds: 2,
        ema_emit: 3.8,
        ..SlotSpecTracker::default()
    };
    assert_eq!(effective_slot_ema_for_adaptive_k(&warm), 3.8);

    let pro_prof = HardwareProfile::rtx_pro_6000();
    let model_pro6000 = crate::adaptive_ecu::BlackwellCostModel::from_profile_with_bw(
        &pro_prof,
        8,
        Some(1459.0),
    );
    let timers_cold = crate::adaptive_ecu::OnlineStepTimers::default();
    assert!(
        !ecu_slot_allow_spec(&fresh, 4, 4, false, false, &timers_cold, &model_pro6000),
        "PRO 6000 C=4 cold prose must run 1 plain calibration step before considering spec"
    );
    assert!(
        ecu_slot_allow_spec(&fresh, 4, 4, true, false, &timers_cold, &model_pro6000),
        "PRO 6000 C=4 active JSON still enters spec immediately"
    );
    assert!(
        ecu_slot_allow_spec(&fresh, 8, 6, true, false, &timers_cold, &model_pro6000),
        "PRO 6000 C=8 active JSON still enters spec immediately"
    );

    // 4. 188-SM Small-N W4A4 kernels (hc.down [256, 8192] + fused shared_gate_up_swiglu [512, 2048]).
    assert!(should_use_small_n_w4a4_v36(64, 256, 8192, 188, false));
    assert!(should_use_small_n_w4a4_v36(96, 512, 2048, 188, false));
    assert!(should_use_small_n_w4a4_v36(256, 256, 8192, 188, false));
    assert!(should_use_small_n_w4a4_v36(64, 2048, 2048, 188, false));
    assert!(!should_use_small_n_w4a4_v36(128, 2048, 2048, 188, false));
    assert!(!should_use_small_n_w4a4_v36(8, 256, 8192, 188, false));
    assert!(!should_use_small_n_w4a4_v36(1024, 256, 8192, 188, false));
    assert!(!should_use_small_n_w4a4_v36(64, 256, 8192, 188, true));

    let levers = include_str!("../../../../qwen4-kernels/kernels/qwen4_sm120_pro6000_levers.cuh");
    assert!(
        levers.contains("void nvfp4_w4a4_small_n_v36_sm120(")
            && levers.contains("void fused_shared_gu_swiglu_w4a4_v36_sm120("),
        "pro6000_levers.cuh must define both 188-SM small-N W4A4 V36 kernels"
    );
}

#[test]
fn wave3e_pro6000_v4_full_blk8_dflash2_and_active_json_thinking_gate() {
    // 1. DFlash2 ALWAYS drafts full block_size=8 (no broken blk=4 draft graph that cuts acceptance).
    let engine_src = super::GPU_ENGINE_PROD_SRC;
    let prod_end = engine_src.find("#[cfg(test)]\nmod tests {").unwrap_or(engine_src.len());
    let prod_src = &engine_src[..prod_end];
    assert!(
        !prod_src.contains("graph_shortlist_b4"),
        "Dead blk=4 DFlash2 draft graph must be deleted so DFlash2 always drafts full blk=8"
    );

    // 2. Single-stream outside <think> uses B=5 (draft_len=4) for prose (<3.2 ema) and B=8
    //    (draft_len=7) for high-accept JSON/multi-turn (>=3.2 ema), dropping to B=4 inside
    //    <think> (<2.2) or at >= 512K (1M).
    let mut in_b4 = false;
    let low = AdaptiveDflash2State { ema_accept: 1.0 }; // ema_emit = 2.0
    assert_eq!(
        select_adaptive_dflash2_draft_len_discrete(&low, &mut in_b4, true, 7, "normal prose", false, (188, false, 128)),
        3,
        "short-ctx prose outside <think> uses 4.08 ms B=4 on PRO 6000 below ema 2.8"
    );
    assert_eq!(
        select_adaptive_dflash2_draft_len_discrete(&low, &mut in_b4, true, 7, "<think>reasoning", false, (188, false, 128)),
        3,
        "inside <think> with low acceptance (< 2.2) drops cleanly to B=4"
    );
    assert_eq!(
        select_adaptive_dflash2_draft_len_discrete(&low, &mut in_b4, true, 7, "normal prose", false, (188, false, 524_288)),
        3,
        "512K..1M QSA decode uses B=4 verify over full blk=8 drafts"
    );

    // 3. Active-JSON thinking gate: C>=8 JSON <think> uses ultra-fast plain calibration,
    //    then immediately switches to JSON spec on </think>, while C<=4 (Scenario-Bench Guard)
    //    speculates through <think> to preserve 100% JSON & low E2E latency.
    assert!(
        prod_src.contains("ecu_spec_gate_has_grammar("),
        "partition_concurrent_spec_rows must use ecu_spec_gate_has_grammar(active_c, has_grammar, in_thinking)"
    );
    let pro_prof = HardwareProfile::rtx_pro_6000();
    let pro_model = crate::adaptive_ecu::BlackwellCostModel::from_profile_with_bw(
        &pro_prof,
        8,
        Some(1459.0),
    );
    let fresh = SlotSpecTracker::default();
    let cold = crate::adaptive_ecu::OnlineStepTimers::default();
    assert!(
        !ecu_slot_allow_spec(&fresh, 8, 6, false, false, &cold, &pro_model),
        "PRO 6000 C=8 non-grammar / <think> must calibrate B=8 plain first before considering spec"
    );
    assert!(
        ecu_slot_allow_spec(&fresh, 8, 6, true, false, &cold, &pro_model),
        "PRO 6000 C=8 active JSON (!is_in_thinking) still enters spec immediately"
    );
}
