use std::fs::File;
use std::io::Write;
use std::time::{SystemTime, UNIX_EPOCH};

use qwen4_cache::draft_cache::DFlash2StreamCache;
use qwen4_cache::kv_pool::{KvPageId, KvPoolConfig};
use qwen4_cache::ssm_pool::{SsmPoolConfig, SsmStatePool};
use qwen4_core::{DFlash2Config, EngineRole, KvCacheDType, Qwen4Config};
use qwen4_model::{
    AdaptiveDraftController, DEFAULT_GRAPH_BUDGET_BYTES, DFlash2DraftModel, GraphCapturePlan,
    KvCacheStorage, ModelGeometrySummary, PromptLookupDrafter, Qwen4Model, VerifyPools,
};
use qwen4_weights::EngramTable;

fn tiny_qwen4_config() -> Qwen4Config {
    Qwen4Config {
        hidden_size: 32,
        num_hidden_layers: 8,
        full_attention_interval: 4,
        hc_count: 4,
        hc_lowrank: 8,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 8,
        partial_rotary_factor: 0.25,
        rope_theta: 10_000.0,
        rms_norm_eps: 1e-6,
        indexer_budget: 64,
        indexer_compress_ratio: 4,
        indexer_head_dim: 8,
        indexer_n_heads: 2,
        indexer_kv_heads: 1,
        linear_num_key_heads: 2,
        linear_key_head_dim: 8,
        linear_num_value_heads: 4,
        linear_value_head_dim: 8,
        linear_conv_kernel_dim: 4,
        num_experts: 8,
        num_experts_per_tok: 2,
        moe_intermediate_size: 16,
        shared_expert_intermediate_size: 16,
        vocab_size: 260,
        ple_layer_ids: vec![2],
        ple_embed_dim: 32,
        ple_conv_kernel_size: 4,
        ngram_size: 3,
        heads_per_ngram: 2,
        max_context_tokens: 256,
        kv_cache_dtype: KvCacheDType::BF16,
    }
}

fn tiny_dflash2_config(target_cfg: &Qwen4Config) -> DFlash2Config {
    DFlash2Config {
        hidden_size: target_cfg.hidden_size,
        num_hidden_layers: 5,
        intermediate_size: 64,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 8,
        sliding_window: 2048,
        block_size: 8,
        mask_token_id: (target_cfg.vocab_size - 1) as u32,
        target_layer_ids: vec![1, 3, 4, 6, 7],
        selector_rank: 16,
        selector_top_k: 4,
    }
}

fn make_temp_engram_table(num_rows: usize, row_bytes: usize) -> (std::path::PathBuf, EngramTable) {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let path = std::env::temp_dir().join(format!(
        "qwen4_model_tdd_engram_{}_{}.bin",
        std::process::id(),
        stamp
    ));
    let mut file = File::create(&path).unwrap();
    let mut data = vec![0u8; num_rows * row_bytes];
    for (i, b) in data.iter_mut().enumerate() {
        let code = ((i * 37 + 11) % 32) as u8;
        *b = if i % 2 == 0 { 0x20 | code } else { 0xA0 | code };
    }
    file.write_all(&data).unwrap();
    file.flush().unwrap();
    let table = EngramTable::open(&path, row_bytes).unwrap();
    (path, table)
}

#[test]
fn full_hybrid_layers_produce_finite_logits_and_fire_kv_callbacks_in_exact_order() {
    let cfg = tiny_qwen4_config();
    let (engram_path, engram_table) = make_temp_engram_table(64, cfg.ple_embed_dim);
    let model = Qwen4Model::new_synthetic(cfg.clone(), 42)
        .unwrap()
        .with_engram_table(engram_table)
        .unwrap();

    let kv_cfg = KvPoolConfig::from_qwen4_config_with_page_size(&cfg, 8).unwrap();
    let mut kv_storage = KvCacheStorage::new(kv_cfg).unwrap();
    let ssm_cfg = SsmPoolConfig::from_qwen4_config(&cfg, 4).unwrap();
    let mut ssm_pool = SsmStatePool::new(ssm_cfg).unwrap();

    let mut seq = model
        .allocate_sequence(&mut kv_storage, &mut ssm_pool)
        .unwrap();
    let prompt = vec![5, 12, 33, 44, 55, 66, 77, 88, 99, 101];
    let tap_layers = vec![1, 3, 4, 6, 7];

    let mut callback_order: Vec<(usize, Vec<KvPageId>)> = Vec::new();
    let out = model
        .prefill_tokens(
            &prompt,
            &mut seq,
            &mut kv_storage,
            &mut ssm_pool,
            &tap_layers,
            |layer_idx, pages| {
                callback_order.push((layer_idx, pages.to_vec()));
            },
        )
        .unwrap();

    let fired_layers: Vec<usize> = callback_order.iter().map(|(l, _)| *l).collect();
    assert_eq!(fired_layers, vec![3, 7]);
    assert_eq!(out.kv_layers_completed, vec![3, 7]);
    for (_, pages) in &callback_order {
        assert_eq!(pages.len(), 2);
    }

    assert_eq!(out.final_logits.len(), cfg.vocab_size);
    assert!(out.final_logits.iter().all(|v| v.is_finite()));
    assert!(
        out.final_logits.iter().any(|v| v.abs() > 1e-6),
        "expected non-zero logits"
    );
    assert!(out.first_token < cfg.vocab_size as u32);
    assert_eq!(out.first_token, Qwen4Model::argmax_token(&out.final_logits));
    assert_eq!(out.tapped_hidden_states.len(), tap_layers.len());
    for h in &out.tapped_hidden_states {
        assert_eq!(h.len(), cfg.hidden_size);
        assert!(h.iter().all(|v| v.is_finite()));
    }

    let _ = std::fs::remove_file(engram_path);
}

#[test]
fn qwen4_35b_a3b_40_layer_geometry_and_cuda_graph_plan_under_1gb() {
    let full_cfg = Qwen4Config::qwen4_35b_a3b();
    let summary = ModelGeometrySummary::from_config(&full_cfg).unwrap();
    assert_eq!(summary.num_layers, 40);
    assert_eq!(summary.num_linear_layers, 30);
    assert_eq!(summary.num_full_layers, 10);
    assert_eq!(
        summary.full_attention_layer_ids,
        vec![3, 7, 11, 15, 19, 23, 27, 31, 35, 39]
    );
    assert_eq!(summary.ple_layer_ids, vec![1]);
    assert_eq!(summary.hc_count, 4);
    assert_eq!(summary.hc_lowrank, 256);
    assert_eq!(summary.num_experts, 256);
    assert_eq!(summary.num_experts_per_tok, 8);

    let decode_plan = GraphCapturePlan::for_role(EngineRole::Decode, &full_cfg);
    assert_eq!(decode_plan.decode_batch_sizes(), &[1, 2, 4, 8, 12, 16]);
    assert!(decode_plan.prefill_chunk_sizes().is_empty());
    assert_eq!(decode_plan.select_decode_graph(1), Some(1));
    assert_eq!(decode_plan.select_decode_graph(3), Some(4));
    assert_eq!(decode_plan.select_decode_graph(10), Some(12));
    assert_eq!(decode_plan.select_decode_graph(16), Some(16));
    assert_eq!(decode_plan.select_decode_graph(17), None);
    decode_plan
        .verify_under_budget(DEFAULT_GRAPH_BUDGET_BYTES)
        .unwrap();
    assert!(
        decode_plan.estimated_memory_bytes() < DEFAULT_GRAPH_BUDGET_BYTES,
        "decode CUDA graph plan must stay under 1 GiB, got {} bytes",
        decode_plan.estimated_memory_bytes()
    );

    let prefill_plan = GraphCapturePlan::for_role(EngineRole::Prefill, &full_cfg);
    assert!(prefill_plan.decode_batch_sizes().is_empty());
    assert_eq!(prefill_plan.prefill_chunk_sizes(), &[2048, 4096, 8192]);
    assert_eq!(prefill_plan.select_prefill_chunk_graph(1500), Some(2048));
    assert_eq!(prefill_plan.select_prefill_chunk_graph(4096), Some(4096));
    assert_eq!(prefill_plan.select_prefill_chunk_graph(7000), Some(8192));
    prefill_plan
        .verify_under_budget(DEFAULT_GRAPH_BUDGET_BYTES)
        .unwrap();
    assert!(prefill_plan.estimated_memory_bytes() < DEFAULT_GRAPH_BUDGET_BYTES);
}

#[test]
fn prefill_12_tokens_matches_prefill_8_plus_4_decode_steps_tightly() {
    let cfg = tiny_qwen4_config();
    let (engram_path, engram_table) = make_temp_engram_table(64, cfg.ple_embed_dim);
    let model = Qwen4Model::new_synthetic(cfg.clone(), 1337)
        .unwrap()
        .with_engram_table(engram_table)
        .unwrap();

    let tokens: Vec<u32> = vec![7, 19, 42, 8, 121, 63, 14, 200, 91, 37, 155, 11];
    assert_eq!(tokens.len(), 12);

    let kv_cfg = KvPoolConfig::from_qwen4_config_with_page_size(&cfg, 4).unwrap();
    let ssm_cfg = SsmPoolConfig::from_qwen4_config(&cfg, 4).unwrap();
    let mut kv_a = KvCacheStorage::new(kv_cfg.clone()).unwrap();
    let mut ssm_a = SsmStatePool::new(ssm_cfg.clone()).unwrap();
    let mut seq_a = model.allocate_sequence(&mut kv_a, &mut ssm_a).unwrap();

    let out_a = model
        .prefill_tokens(&tokens, &mut seq_a, &mut kv_a, &mut ssm_a, &[], |_, _| {})
        .unwrap();

    let mut kv_b = KvCacheStorage::new(kv_cfg).unwrap();
    let mut ssm_b = SsmStatePool::new(ssm_cfg).unwrap();
    let mut seq_b = model.allocate_sequence(&mut kv_b, &mut ssm_b).unwrap();

    model
        .prefill_tokens(
            &tokens[..8],
            &mut seq_b,
            &mut kv_b,
            &mut ssm_b,
            &[],
            |_, _| {},
        )
        .unwrap();

    let mut final_logits_b = Vec::new();
    for &tok in &tokens[8..12] {
        let step = model
            .decode_verify_block(&[tok], &mut seq_b, &mut kv_b, &mut ssm_b, &[])
            .unwrap();
        assert_eq!(step.token_logits.len(), 1);
        final_logits_b = step.token_logits.into_iter().next().unwrap();
    }

    assert_eq!(out_a.final_logits.len(), final_logits_b.len());
    let max_abs_diff = out_a
        .final_logits
        .iter()
        .zip(final_logits_b.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);

    eprintln!("prefill(12) vs prefill(8)+4*decode(1) max_abs_diff = {max_abs_diff:.6e}");
    assert!(
        max_abs_diff < 5e-3,
        "prefill(12) vs prefill(8)+4*decode(1) max_abs_diff={max_abs_diff} exceeded 5e-3"
    );
    assert_eq!(
        Qwen4Model::argmax_token(&out_a.final_logits),
        Qwen4Model::argmax_token(&final_logits_b),
        "argmax token diverged between prefill(12) and prefill(8)+4*decode(1) (max_abs_diff={max_abs_diff})"
    );

    let _ = std::fs::remove_file(engram_path);
}

#[test]
fn dflash2_verify_3_matching_1_mismatch_accepts_4_rolls_back_and_matches_unspeculated() {
    let cfg = tiny_qwen4_config();
    let draft_cfg = tiny_dflash2_config(&cfg);
    let model = Qwen4Model::new_synthetic(cfg.clone(), 2026).unwrap();
    let draft_model = DFlash2DraftModel::new_synthetic(draft_cfg.clone(), cfg.vocab_size, 99).unwrap();

    let prompt = vec![10, 20, 30, 40, 50, 60];
    let kv_cfg = KvPoolConfig::from_qwen4_config_with_page_size(&cfg, 4).unwrap();
    let ssm_cfg = SsmPoolConfig::from_qwen4_config(&cfg, 8).unwrap();

    let mut kv_ref = KvCacheStorage::new(kv_cfg.clone()).unwrap();
    let mut ssm_ref = SsmStatePool::new(ssm_cfg.clone()).unwrap();
    let mut seq_ref = model.allocate_sequence(&mut kv_ref, &mut ssm_ref).unwrap();

    let prefill_ref = model
        .prefill_tokens(
            &prompt,
            &mut seq_ref,
            &mut kv_ref,
            &mut ssm_ref,
            &draft_cfg.target_layer_ids,
            |_, _| {},
        )
        .unwrap();

    let mut ref_tokens = vec![prefill_ref.first_token];
    let mut cur_tok = prefill_ref.first_token;
    let mut ref_logits_after_step5 = Vec::new();
    for step_idx in 0..6 {
        let out = model
            .decode_verify_block(&[cur_tok], &mut seq_ref, &mut kv_ref, &mut ssm_ref, &[])
            .unwrap();
        let next_tok = Qwen4Model::argmax_token(&out.token_logits[0]);
        if step_idx == 5 {
            ref_logits_after_step5 = out.token_logits[0].clone();
        }
        ref_tokens.push(next_tok);
        cur_tok = next_tok;
    }

    let mut kv_spec = KvCacheStorage::new(kv_cfg).unwrap();
    let mut ssm_spec = SsmStatePool::new(ssm_cfg).unwrap();
    let mut seq_spec = model.allocate_sequence(&mut kv_spec, &mut ssm_spec).unwrap();
    let mut draft_cache = DFlash2StreamCache::new(draft_cfg.clone()).unwrap();

    let prefill_spec = model
        .prefill_tokens(
            &prompt,
            &mut seq_spec,
            &mut kv_spec,
            &mut ssm_spec,
            &draft_cfg.target_layer_ids,
            |_, _| {},
        )
        .unwrap();
    assert_eq!(prefill_spec.first_token, ref_tokens[0]);
    draft_cache.append_tokens(&prompt);

    let proposed = draft_model
        .propose_block(
            prefill_spec.first_token,
            &prefill_spec.tapped_hidden_states,
            &mut draft_cache,
        )
        .unwrap();
    assert_eq!(proposed.len(), draft_cfg.block_size);
    assert!(proposed.iter().all(|&t| (t as usize) < cfg.vocab_size));
    draft_cache.rollback_to(prompt.len()).unwrap();

    let wrong_tok = (ref_tokens[4] + 1) % (cfg.vocab_size as u32);
    let controlled_draft = vec![
        ref_tokens[1],
        ref_tokens[2],
        ref_tokens[3],
        wrong_tok,
        1,
        2,
        3,
        4,
    ];
    let ssm_used_before = ssm_spec.used_slots();

    let mut pools = VerifyPools {
        kv_storage: &mut kv_spec,
        ssm_pool: &mut ssm_spec,
        draft_cache: &mut draft_cache,
    };
    let verified = draft_model
        .verify_and_accept_block(
            &model,
            prefill_spec.first_token,
            &controlled_draft,
            &mut seq_spec,
            &mut pools,
        )
        .unwrap();

    assert_eq!(verified.matched_draft_count, 3);
    assert_eq!(verified.rejected_draft_count, 5);
    assert_eq!(verified.bonus_token, ref_tokens[4]);
    assert_eq!(verified.accepted_tokens, vec![ref_tokens[1], ref_tokens[2], ref_tokens[3], ref_tokens[4]]);

    assert_eq!(ssm_spec.used_slots(), ssm_used_before);
    assert_eq!(seq_spec.seq_len, prompt.len() + 4);
    assert_eq!(draft_cache.total_tokens_seen(), prompt.len() + 4);

    let step4 = model
        .decode_verify_block(
            &[verified.bonus_token],
            &mut seq_spec,
            &mut kv_spec,
            &mut ssm_spec,
            &[],
        )
        .unwrap();
    let spec_t5 = Qwen4Model::argmax_token(&step4.token_logits[0]);
    assert_eq!(spec_t5, ref_tokens[5]);

    let step5 = model
        .decode_verify_block(&[spec_t5], &mut seq_spec, &mut kv_spec, &mut ssm_spec, &[])
        .unwrap();
    let spec_t6 = Qwen4Model::argmax_token(&step5.token_logits[0]);
    assert_eq!(spec_t6, ref_tokens[6]);

    let post_rollback_diff = step5.token_logits[0]
        .iter()
        .zip(ref_logits_after_step5.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    eprintln!("dflash2 post-rollback vs unspeculated max_abs_diff = {post_rollback_diff:.6e}");
    assert!(
        post_rollback_diff < 1e-6,
        "post-rollback logits diverged from unspeculated decode: max_abs_diff={post_rollback_diff}"
    );
}

#[test]
fn hack2_prompt_lookup_drafter_extracts_verbatim_multi_token_suffix_match_on_repeated_code() {
    let drafter = PromptLookupDrafter::new(3, 8);

    let snippet: Vec<u32> = vec![
        10, 20, 30, 40, 50, 60, 70, 80, 90, 100,
        200, 201, 202,
        10, 20,
    ];
    let anchor_token = 30;

    let draft = drafter
        .propose_from_history(&snippet, anchor_token, 6)
        .expect("should match 3-gram [10, 20, 30] in earlier history");
    assert_eq!(draft, vec![40, 50, 60, 70, 80, 90]);

    let no_match = drafter.propose_from_history(&snippet, 250, 6);
    assert_eq!(no_match, None);

    let multi_history: Vec<u32> = vec![
        1, 2, 3, 11, 12, 13, 14,
        99, 1, 2, 3, 21, 22, 23, 24,
        88, 1, 2,
    ];
    let recent_draft = drafter
        .propose_from_history(&multi_history, 3, 4)
        .expect("should match most recent 3-gram [1, 2, 3]");
    assert_eq!(recent_draft, vec![21, 22, 23, 24]);
}

#[test]
fn hack3_adaptive_draft_controller_scales_depth_8_to_2_to_0_by_confidence_and_acceptance() {
    let mut ctrl = AdaptiveDraftController::default();

    assert_eq!(ctrl.recommend_draft_len(0.85), 8);

    ctrl.record_verification(6, 8);
    ctrl.record_verification(7, 8);
    assert!(ctrl.rolling_acceptance_rate() > 0.75);
    assert_eq!(ctrl.recommend_draft_len(0.80), 8);
    assert_eq!(ctrl.recommend_draft_len(0.45), 2);

    assert_eq!(ctrl.recommend_draft_len(0.15), 0);

    let mut low_ctrl = AdaptiveDraftController::default();
    low_ctrl.record_verification(0, 8);
    low_ctrl.record_verification(1, 8);
    low_ctrl.record_verification(0, 8);
    assert!(low_ctrl.rolling_acceptance_rate() < 0.10);
    assert_eq!(low_ctrl.recommend_draft_len(0.45), 0);
    assert_eq!(low_ctrl.recommend_draft_len(0.85), 2);
}

#[test]
fn hack6_prefill_slices_last_token_lm_head_and_dflash2_shortlists_vocab_candidates() {
    let cfg = tiny_qwen4_config();
    let draft_cfg = tiny_dflash2_config(&cfg);
    let model = Qwen4Model::new_synthetic(cfg.clone(), 606).unwrap();
    let draft_model =
        DFlash2DraftModel::new_synthetic(draft_cfg.clone(), cfg.vocab_size, 707).unwrap();

    let kv_cfg = KvPoolConfig::from_qwen4_config_with_page_size(&cfg, 8).unwrap();
    let ssm_cfg = SsmPoolConfig::from_qwen4_config(&cfg, 4).unwrap();
    let mut kv_storage = KvCacheStorage::new(kv_cfg).unwrap();
    let mut ssm_pool = SsmStatePool::new(ssm_cfg).unwrap();
    let mut seq = model
        .allocate_sequence(&mut kv_storage, &mut ssm_pool)
        .unwrap();

    let prompt: Vec<u32> = (10..22).collect();
    let before = model.lm_head_invocation_count();
    let prefill_out = model
        .prefill_tokens(
            &prompt,
            &mut seq,
            &mut kv_storage,
            &mut ssm_pool,
            &draft_cfg.target_layer_ids,
            |_, _| {},
        )
        .unwrap();
    let after = model.lm_head_invocation_count();
    assert_eq!(
        after - before,
        1,
        "prefill of 12 tokens must invoke lm_head strictly once for the final token"
    );
    assert_eq!(prefill_out.lm_head_invocations, 1);

    let mut draft_cache = DFlash2StreamCache::new(draft_cfg.clone()).unwrap();
    draft_cache.append_tokens(&prompt);
    let proposal = draft_model
        .propose_block_detailed(
            prefill_out.first_token,
            &prefill_out.tapped_hidden_states,
            &mut draft_cache,
            draft_cfg.block_size,
        )
        .unwrap();

    assert_eq!(proposal.tokens.len(), draft_cfg.block_size);
    assert_eq!(proposal.slot_shortlists.len(), draft_cfg.block_size);
    assert!(proposal.top1_confidence > 0.0 && proposal.top1_confidence <= 1.0);
    assert_eq!(
        proposal.lm_head_rows_evaluated,
        draft_cfg.block_size * draft_cfg.selector_top_k
    );
    assert!(
        proposal.lm_head_rows_evaluated < draft_cfg.block_size * cfg.vocab_size,
        "draft shortlisting must evaluate far fewer rows than full vocab"
    );
    for (tok, shortlist) in proposal
        .tokens
        .iter()
        .zip(proposal.slot_shortlists.iter())
    {
        assert_eq!(shortlist.len(), draft_cfg.selector_top_k);
        assert!(
            shortlist.contains(tok),
            "selected draft token {tok} must come from its selector shortlist {shortlist:?}"
        );
    }
}

#[test]
fn dflash2_zero_match_and_all_eight_match_across_page_boundary_have_exact_state_and_zero_leaks() {
    let cfg = tiny_qwen4_config();
    let draft_cfg = tiny_dflash2_config(&cfg);
    let (engram_path, engram_table) = make_temp_engram_table(64, cfg.ple_embed_dim);
    let model = Qwen4Model::new_synthetic(cfg.clone(), 4040)
        .unwrap()
        .with_engram_table(engram_table)
        .unwrap();
    let draft_model =
        DFlash2DraftModel::new_synthetic(draft_cfg.clone(), cfg.vocab_size, 5050).unwrap();

    let prompt = vec![11u32, 22, 33];
    let kv_cfg = KvPoolConfig::from_qwen4_config_with_page_size(&cfg, 4).unwrap();
    let ssm_cfg = SsmPoolConfig::from_qwen4_config(&cfg, 8).unwrap();

    let mut kv_ref = KvCacheStorage::new(kv_cfg.clone()).unwrap();
    let mut ssm_ref = SsmStatePool::new(ssm_cfg.clone()).unwrap();
    let mut seq_ref = model.allocate_sequence(&mut kv_ref, &mut ssm_ref).unwrap();
    let pre_ref = model
        .prefill_tokens(&prompt, &mut seq_ref, &mut kv_ref, &mut ssm_ref, &[], |_, _| {})
        .unwrap();
    let mut ref_tokens = vec![pre_ref.first_token];
    let mut cur = pre_ref.first_token;
    for _ in 0..10 {
        let step = model
            .decode_verify_block(&[cur], &mut seq_ref, &mut kv_ref, &mut ssm_ref, &[])
            .unwrap();
        let next = Qwen4Model::argmax_token(&step.token_logits[0]);
        ref_tokens.push(next);
        cur = next;
    }

    {
        let mut kv_a = KvCacheStorage::new(kv_cfg.clone()).unwrap();
        let mut ssm_a = SsmStatePool::new(ssm_cfg.clone()).unwrap();
        let mut seq_a = model.allocate_sequence(&mut kv_a, &mut ssm_a).unwrap();
        let mut dc_a = DFlash2StreamCache::new(draft_cfg.clone()).unwrap();

        let pre_a = model
            .prefill_tokens(&prompt, &mut seq_a, &mut kv_a, &mut ssm_a, &[], |_, _| {})
            .unwrap();
        dc_a.append_tokens(&prompt);
        assert_eq!(seq_a.kv_pages.len(), 1);
        assert_eq!(kv_a.pool.used_pages(), 1);

        let wrong_first = (ref_tokens[1] + 1) % (cfg.vocab_size as u32);
        let bad_draft = vec![wrong_first, 1, 2, 3, 4, 5, 6, 7];
        let mut pools = VerifyPools {
            kv_storage: &mut kv_a,
            ssm_pool: &mut ssm_a,
            draft_cache: &mut dc_a,
        };
        let res = draft_model
            .verify_and_accept_block(&model, pre_a.first_token, &bad_draft, &mut seq_a, &mut pools)
            .unwrap();

        assert_eq!(res.matched_draft_count, 0);
        assert_eq!(res.rejected_draft_count, 8);
        assert_eq!(res.accepted_tokens, vec![ref_tokens[1]]);
        assert_eq!(seq_a.seq_len, prompt.len() + 1);
        assert_eq!(
            seq_a.kv_pages.len(),
            1,
            "speculatively allocated KV pages past rollback length must be truncated"
        );
        assert_eq!(
            kv_a.pool.used_pages(),
            1,
            "speculatively allocated KV pages must be released back to KvPagePool on rollback"
        );
        assert_eq!(ssm_a.used_slots(), 1);
        assert_eq!(dc_a.total_tokens_seen(), prompt.len() + 1);

        let next_step = model
            .decode_verify_block(&[res.bonus_token], &mut seq_a, &mut kv_a, &mut ssm_a, &[])
            .unwrap();
        assert_eq!(Qwen4Model::argmax_token(&next_step.token_logits[0]), ref_tokens[2]);
    }

    {
        let mut kv_b = KvCacheStorage::new(kv_cfg.clone()).unwrap();
        let mut ssm_b = SsmStatePool::new(ssm_cfg.clone()).unwrap();
        let mut seq_b = model.allocate_sequence(&mut kv_b, &mut ssm_b).unwrap();
        let mut dc_b = DFlash2StreamCache::new(draft_cfg.clone()).unwrap();

        let pre_b = model
            .prefill_tokens(&prompt, &mut seq_b, &mut kv_b, &mut ssm_b, &[], |_, _| {})
            .unwrap();
        dc_b.append_tokens(&prompt);

        let perfect_draft = ref_tokens[1..9].to_vec();
        let mut pools = VerifyPools {
            kv_storage: &mut kv_b,
            ssm_pool: &mut ssm_b,
            draft_cache: &mut dc_b,
        };
        let res = draft_model
            .verify_and_accept_block(
                &model,
                pre_b.first_token,
                &perfect_draft,
                &mut seq_b,
                &mut pools,
            )
            .unwrap();

        assert_eq!(res.matched_draft_count, 8);
        assert_eq!(res.rejected_draft_count, 0);
        assert_eq!(res.bonus_token, ref_tokens[9]);
        assert_eq!(res.accepted_tokens, ref_tokens[1..10].to_vec());
        assert_eq!(seq_b.seq_len, prompt.len() + 9);
        assert_eq!(kv_b.pool.used_pages(), 3);
        assert_eq!(ssm_b.used_slots(), 1);

        let next_step = model
            .decode_verify_block(&[res.bonus_token], &mut seq_b, &mut kv_b, &mut ssm_b, &[])
            .unwrap();
        assert_eq!(Qwen4Model::argmax_token(&next_step.token_logits[0]), ref_tokens[10]);
    }

    {
        let mut tiny_kv_cfg = kv_cfg;
        tiny_kv_cfg.capacity_tokens = 4;
        let mut kv_c = KvCacheStorage::new(tiny_kv_cfg).unwrap();
        let mut ssm_c = SsmStatePool::new(ssm_cfg).unwrap();
        let mut seq_c = model.allocate_sequence(&mut kv_c, &mut ssm_c).unwrap();
        let mut dc_c = DFlash2StreamCache::new(draft_cfg).unwrap();

        let pre_c = model
            .prefill_tokens(&prompt, &mut seq_c, &mut kv_c, &mut ssm_c, &[], |_, _| {})
            .unwrap();
        dc_c.append_tokens(&prompt);
        let pre_dc_len = dc_c.total_tokens_seen();

        let mut pools = VerifyPools {
            kv_storage: &mut kv_c,
            ssm_pool: &mut ssm_c,
            draft_cache: &mut dc_c,
        };
        let err = draft_model.verify_and_accept_block(
            &model,
            pre_c.first_token,
            &[1, 2, 3, 4, 5, 6, 7, 8],
            &mut seq_c,
            &mut pools,
        );
        assert!(err.is_err(), "expected OutOfKvPages error");
        assert_eq!(
            ssm_c.used_slots(),
            1,
            "SSM rollback snapshot slot must not leak when verify fails"
        );
        assert_eq!(
            dc_c.total_tokens_seen(),
            pre_dc_len,
            "draft_cache must be rolled back when verify fails"
        );
    }

    let _ = std::fs::remove_file(engram_path);
}

#[test]
fn allocate_page_avoiding_does_not_leak_skipped_pages_on_oom() {
    let mut cfg = tiny_qwen4_config();
    cfg.max_context_tokens = 8;
    let kv_cfg = KvPoolConfig::from_qwen4_config_with_page_size(&cfg, 4).unwrap();
    let mut kv = KvCacheStorage::new(kv_cfg).unwrap();

    let res = kv.allocate_page_avoiding(&[KvPageId(0), KvPageId(1)]);
    assert!(res.is_err());
    assert_eq!(
        kv.pool.free_pages(),
        2,
        "skipped pages must be released back to KvPagePool when OOM occurs"
    );
}

#[test]
fn from_safetensors_dir_hydrates_language_model_prefixed_and_tied_embeddings() {
    let cfg = tiny_qwen4_config();
    let dir = std::env::temp_dir().join(format!(
        "qwen4_model_st_lm_prefix_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let emb_vals: Vec<f32> = (0..(cfg.vocab_size * cfg.hidden_size))
        .map(|i| ((i % 19) as f32 - 9.0) * 0.05)
        .collect();
    let emb_bytes: Vec<u8> = emb_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let norm_vals = vec![1.25f32; cfg.hidden_size];
    let norm_bytes: Vec<u8> = norm_vals.iter().flat_map(|v| v.to_le_bytes()).collect();

    let shard = dir.join("model-00001-of-00001.safetensors");
    qwen4_weights::write_safetensors_file(
        &shard,
        &[
            (
                "model.language_model.embed_tokens.weight",
                qwen4_core::DType::F32,
                &[cfg.vocab_size, cfg.hidden_size],
                &emb_bytes,
            ),
            (
                "model.language_model.norm.weight",
                qwen4_core::DType::F32,
                &[cfg.hidden_size],
                &norm_bytes,
            ),
            (
                "model.visual.patch_embed.weight",
                qwen4_core::DType::F32,
                &[4],
                &[0u8; 16],
            ),
        ],
    )
    .unwrap();

    let loaded = Qwen4Model::from_safetensors_dir(&dir, cfg, None).unwrap();
    assert_eq!(loaded.embed_tokens.as_ref(), emb_vals.as_slice());
    assert_eq!(loaded.final_norm_weight, norm_vals);
    assert_eq!(loaded.lm_head.as_ref(), emb_vals.as_slice());
    assert!(
        std::sync::Arc::ptr_eq(&loaded.embed_tokens, &loaded.lm_head),
        "tied lm_head must share embed_tokens allocation instead of cloning"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn dflash2_select_shortlist_matches_full_sort_and_handles_edge_k() {
    let cfg = tiny_qwen4_config();
    let mut draft_cfg = tiny_dflash2_config(&cfg);
    draft_cfg.selector_top_k = 7;
    let draft = DFlash2DraftModel::new_synthetic(draft_cfg.clone(), cfg.vocab_size, 9091).unwrap();
    let query: Vec<f32> = (0..cfg.hidden_size)
        .map(|i| ((i as f32) * 0.37).sin())
        .collect();
    let shortlist = draft.select_shortlist(&query);
    assert_eq!(shortlist.len(), 7);

    let mut full_cfg = draft_cfg.clone();
    full_cfg.selector_top_k = cfg.vocab_size;
    let full_draft =
        DFlash2DraftModel::new_synthetic(full_cfg, cfg.vocab_size, 9091).unwrap();
    let full_order = full_draft.select_shortlist(&query);
    assert_eq!(full_order.len(), cfg.vocab_size);
    assert_eq!(shortlist, full_order[..7]);

    let mut zero_cfg = draft_cfg;
    zero_cfg.selector_top_k = 0;
    assert!(DFlash2DraftModel::new_synthetic(zero_cfg, cfg.vocab_size, 9091).is_err());
}

#[test]
fn dflash2_partial_rejection_replays_accepted_prefix_in_one_lm_head_pass() {
    let cfg = tiny_qwen4_config();
    let draft_cfg = tiny_dflash2_config(&cfg);
    let model = Qwen4Model::new_synthetic(cfg.clone(), 4242).unwrap();
    let draft_model =
        DFlash2DraftModel::new_synthetic(draft_cfg.clone(), cfg.vocab_size, 5252).unwrap();

    let prompt = vec![5u32, 9, 13];
    let kv_cfg = KvPoolConfig::from_qwen4_config_with_page_size(&cfg, 4).unwrap();
    let ssm_cfg = SsmPoolConfig::from_qwen4_config(&cfg, 8).unwrap();

    let mut kv_ref = KvCacheStorage::new(kv_cfg.clone()).unwrap();
    let mut ssm_ref = SsmStatePool::new(ssm_cfg.clone()).unwrap();
    let mut seq_ref = model.allocate_sequence(&mut kv_ref, &mut ssm_ref).unwrap();
    let pre_ref = model
        .prefill_tokens(&prompt, &mut seq_ref, &mut kv_ref, &mut ssm_ref, &[], |_, _| {})
        .unwrap();
    let mut ref_tokens = vec![pre_ref.first_token];
    let mut cur = pre_ref.first_token;
    for _ in 0..10 {
        let step = model
            .decode_verify_block(&[cur], &mut seq_ref, &mut kv_ref, &mut ssm_ref, &[])
            .unwrap();
        let next = Qwen4Model::argmax_token(&step.token_logits[0]);
        ref_tokens.push(next);
        cur = next;
    }

    let mut kv = KvCacheStorage::new(kv_cfg).unwrap();
    let mut ssm = SsmStatePool::new(ssm_cfg).unwrap();
    let mut seq = model.allocate_sequence(&mut kv, &mut ssm).unwrap();
    let mut dc = DFlash2StreamCache::new(draft_cfg).unwrap();
    let pre = model
        .prefill_tokens(&prompt, &mut seq, &mut kv, &mut ssm, &[], |_, _| {})
        .unwrap();
    dc.append_tokens(&prompt);

    let wrong = (ref_tokens[4] + 1) % (cfg.vocab_size as u32);
    let draft = vec![
        ref_tokens[1],
        ref_tokens[2],
        ref_tokens[3],
        wrong,
        1,
        2,
        3,
        4,
    ];
    let before_lm = model.lm_head_invocation_count();
    let mut pools = VerifyPools {
        kv_storage: &mut kv,
        ssm_pool: &mut ssm,
        draft_cache: &mut dc,
    };
    let res = draft_model
        .verify_and_accept_block(&model, pre.first_token, &draft, &mut seq, &mut pools)
        .unwrap();
    let lm_delta = model.lm_head_invocation_count() - before_lm;

    assert_eq!(res.matched_draft_count, 3);
    assert_eq!(res.rejected_draft_count, 5);
    assert_eq!(res.accepted_tokens, ref_tokens[1..=4]);
    assert_eq!(
        lm_delta,
        (1 + draft.len()) + 1,
        "partial rejection must replay accepted_prefix in one pass with only_last_token_logits"
    );
    assert_eq!(seq.seq_len, prompt.len() + 4);
    assert_eq!(ssm.used_slots(), 1);
    assert_eq!(dc.total_tokens_seen(), prompt.len() + 4);

    let next_step = model
        .decode_verify_block(&[res.bonus_token], &mut seq, &mut kv, &mut ssm, &[])
        .unwrap();
    assert_eq!(Qwen4Model::argmax_token(&next_step.token_logits[0]), ref_tokens[5]);
}

#[test]
fn qsa_full_attention_prefill_matches_token_by_token_with_cached_indexer() {
    let mut cfg = tiny_qwen4_config();
    cfg.indexer_compress_ratio = 4;
    cfg.indexer_budget = 8;
    let model = Qwen4Model::new_synthetic(cfg.clone(), 7777).unwrap();
    let full = model
        .layers
        .iter()
        .find_map(|l| match &l.attention {
            qwen4_model::layers::AttentionSublayer::Full(f) => Some(f),
            _ => None,
        })
        .expect("tiny config has a full-attention layer");

    let page_size = 4usize;
    let kv_cfg = KvPoolConfig::from_qwen4_config_with_page_size(&cfg, page_size).unwrap();
    let num_tokens = 10usize;
    let page_table = vec![0usize, 1, 2];
    let kv_pages = vec![
        KvPageId(0),
        KvPageId(1),
        KvPageId(2),
    ];
    let x: Vec<f32> = (0..(num_tokens * cfg.hidden_size))
        .map(|i| ((i as f32) * 0.13).cos())
        .collect();
    let positions: Vec<u32> = (0..num_tokens as u32).collect();

    let mut kv_batch = KvCacheStorage::new(kv_cfg.clone()).unwrap();
    let (k_b, v_b) = kv_batch.layer_kv_mut(full.full_slot_idx).unwrap();
    let mut ctx_b = qwen4_model::FullAttnContext {
        positions: &positions,
        page_table: &page_table,
        kv_pages: &kv_pages,
        page_size,
        kv_dtype: kv_cfg.kv_dtype,
        k_cache: k_b,
        v_cache: v_b,
    };
    let out_batch = full.forward(&x, &mut ctx_b, &mut |_, _| {}).unwrap();

    let mut kv_seq = KvCacheStorage::new(kv_cfg.clone()).unwrap();
    let (k_s, v_s) = kv_seq.layer_kv_mut(full.full_slot_idx).unwrap();
    let mut out_seq = Vec::with_capacity(out_batch.len());
    for t in 0..num_tokens {
        let mut ctx_s = qwen4_model::FullAttnContext {
            positions: &positions[t..t + 1],
            page_table: &page_table,
            kv_pages: &kv_pages,
            page_size,
            kv_dtype: kv_cfg.kv_dtype,
            k_cache: k_s,
            v_cache: v_s,
        };
        let step = full
            .forward(
                &x[t * cfg.hidden_size..(t + 1) * cfg.hidden_size],
                &mut ctx_s,
                &mut |_, _| {},
            )
            .unwrap();
        out_seq.extend_from_slice(&step);
    }

    assert_eq!(out_batch.len(), out_seq.len());
    for (i, (a, b)) in out_batch.iter().zip(out_seq.iter()).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "QSA output mismatch at index {i}: {a} vs {b}");
    }
}
