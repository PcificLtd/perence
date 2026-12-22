use mistral_5_flash_2x_h200::model_config::*;

#[test]
fn canonical_checkpoint_constants_are_exact() {
    assert_eq!(NUM_SUBLAYERS, 92);
    assert_eq!(NUM_BLOCKS, 56);
    assert_eq!(NUM_MIXERS, 52);
    assert_eq!(NUM_GDP_LAYERS, 40);
    assert_eq!(NUM_SPARSE_MQA_LAYERS, 12);
    assert_eq!(
        SPARSE_MQA_SUBLAYER_INDICES,
        [5, 12, 19, 26, 33, 40, 47, 56, 63, 70, 77, 84]
    );
    assert_eq!(NUM_MOE_LAYERS, 36);
    assert_eq!(NUM_DENSE_FFN_LAYERS, 4);
    assert_eq!(NUM_NO_FFN_BLOCKS, 16);
    assert_eq!(HIDDEN, 5632);
    assert_eq!(DENSE_INTER, 22528);
    assert_eq!(VOCAB, 262_144);
    assert_eq!(MAX_POS, 1_048_576);
    assert_eq!(NUM_WIDE_RESIDUAL_STREAMS, 3);
    assert_eq!(WIDE_RESIDUAL_RETENTION_MAX_FORGET, 0.1);
    assert_eq!((NUM_Q_HEADS, NUM_KV_HEADS, HEAD_DIM), (32, 1, 256));
    assert_eq!((SPARSE_TOPK, INDEXER_HEADS, INDEXER_DIM), (2048, 8, 128));
    assert_eq!((GDP_QK_HEADS, GDP_V_HEADS), (40, 40));
    assert_eq!((GDP_QK_DIM, GDP_V_DIM, GDP_CONV_KERNEL), (128, 64, 4));
    assert_eq!(GDP_HOUSEHOLDER_RANK, 3);
    assert_eq!(GDP_DECAY_LOWER_BOUND, -20.0);
    assert_eq!((NUM_ROUTED_EXPERTS, MOE_TOP_K), (512, 10));
    assert_eq!((MOE_LATENT, MOE_INTER), (1536, 7168));
    assert_eq!((ROUTED_SCALE, SQ_RELU_CLAMP), (3.16, 16.0));
    assert_eq!(MTP_DEPTH, 3);
    assert_eq!(MAX_MTP_DEPTH, 5);
    assert_eq!(MAX_VERIFY_TOKENS, 6);
    assert_eq!(VISION_LAYERS, 30);
    assert_eq!(
        (VISION_HIDDEN, VISION_HEADS, VISION_HEAD_DIM),
        (2048, 16, 128)
    );
    assert_eq!(
        (VISION_INTER, VISION_PATCH, VISION_MAX_SIZE, VISION_MERGE),
        (6144, 14, 1540, 2)
    );
    assert_eq!(PAGE_TOKENS, 64);
    assert_eq!(MAX_SLOTS, 128);
    assert_eq!(DEFAULT_MAX_VIRTUAL_SLOTS, 256);
}

#[test]
fn all_47_families_reconcile_to_the_checkpoint() {
    assert_eq!(FAMILY_ACCOUNTING.len(), 47);
    assert_eq!(TOTAL_TENSORS, 77_432);
    assert_eq!(TOTAL_PAYLOAD_BYTES, 258_257_436_246);
    assert_eq!(
        FAMILY_ACCOUNTING.iter().map(|row| row.tensors).sum::<u64>(),
        TOTAL_TENSORS
    );
    assert_eq!(
        FAMILY_ACCOUNTING.iter().map(|row| row.bytes).sum::<u64>(),
        TOTAL_PAYLOAD_BYTES
    );
    assert_eq!(
        family_bytes(TensorFamily::MainRoutedValues),
        202_937_204_736
    );
    assert_eq!(family_bytes(TensorFamily::MainRoutedScales), 12_683_575_296);
    assert_eq!(family_bytes(TensorFamily::MtpRoutedValues), 5_637_144_576);
    assert_eq!(family_bytes(TensorFamily::MtpRoutedScales), 352_321_536);
    assert_eq!(group_bytes(TensorGroup::Vision), 3_394_281_472);
    assert_eq!(group_bytes(TensorGroup::Mtp), 6_521_661_952);
}

#[test]
fn precision_budgets_include_fp8_scales() {
    assert_eq!(
        weight_lower_bound_bytes_per_rank(PrecisionProfile::Baseline),
        130_060_345_814
    );
    assert_eq!(
        weight_lower_bound_bytes_per_rank(PrecisionProfile::S1),
        123_762_598_358 + 5_447_680
    );
    assert!(
        weight_lower_bound_bytes_per_rank(PrecisionProfile::TierB)
            < weight_lower_bound_bytes_per_rank(PrecisionProfile::TierA2)
    );
    assert!(
        weight_lower_bound_bytes_per_rank(PrecisionProfile::TierA2)
            < weight_lower_bound_bytes_per_rank(PrecisionProfile::Baseline)
    );
}

#[test]
fn cache_rates_cover_fp8_and_bf16_drafts_for_tp_and_dcp() {
    let tp = VramBudget::new(PrecisionProfile::S1, ParallelMode::Tp2);
    assert_eq!(tp.main_attention_bytes_per_token(), 6_336);
    assert_eq!(tp.main_indexer_bytes_per_token(), 1_584);
    assert_eq!(tp.main_bytes_per_token(), 7_920);
    assert_eq!(tp.draft_bytes_per_token(), 660);
    assert_eq!(tp.total_bytes_per_token(), 8_580);
    assert_eq!(tp.token_page_bytes(), 549_120);

    let dcp = VramBudget::new(PrecisionProfile::S1, ParallelMode::Dcp2);
    assert_eq!(dcp.main_bytes_per_token(), 3_960);
    assert_eq!(dcp.draft_bytes_per_token(), 330);
    assert_eq!(dcp.total_bytes_per_token(), 4_290);
    assert_eq!(dcp.token_page_bytes(), 274_560);

    let bf16_draft = tp.with_draft_kv_precision(DraftKvPrecision::Bf16);
    assert_eq!(bf16_draft.draft_bytes_per_token(), 1_156);
    assert_eq!(bf16_draft.total_bytes_per_token(), 9_076);

    let bf16_main = tp.with_kv_dtype(KvDtype::Bf16);
    assert_eq!(bf16_main.main_attention_bytes_per_token(), 12_288);
    assert_eq!(bf16_main.main_bytes_per_token(), 13_872);
}

#[test]
fn gdp_state_and_rollback_support_depth_five_without_clamping() {
    let budget = VramBudget::new(PrecisionProfile::S1, ParallelMode::Tp2);
    assert_eq!(budget.gdp_recurrent_bytes_per_slot(), 26_214_400);
    assert_eq!(budget.gdp_conv_bytes_per_slot(3).unwrap(), 6_758_400);
    assert_eq!(budget.gdp_slot_bytes(3).unwrap(), 32_972_800);
    assert_eq!(budget.gdp_slot_bytes(0).unwrap(), 29_593_600);
    assert_eq!(budget.gdp_conv_bytes_per_slot(5).unwrap(), 9_011_200);
    assert_eq!(budget.gdp_slot_bytes(5).unwrap(), 35_225_600);
    assert_eq!(budget.max_verify_tokens(5).unwrap(), 6);
    assert!(budget.gdp_slot_bytes(6).is_err());
    assert_eq!(
        budget.resident_gdp_state_bytes(128, 3).unwrap(),
        4_220_518_400
    );
    assert_eq!(budget.mtp_rollback_scratch_bytes(1, 3).unwrap(), 98_918_400);
    assert_eq!(budget.mtp_rollback_scratch_bytes(128, 0).unwrap(), 0);
    assert_eq!(
        budget.paused_host_state_bytes(256, 128, 3).unwrap(),
        4_220_518_400
    );
    assert!(budget.paused_host_state_bytes(128, 256, 3).is_err());
    assert_eq!(
        budget.active_sequence_bytes(MAX_POS as u64, 3).unwrap(),
        9_029_754_880
    );
    let dcp = VramBudget::new(PrecisionProfile::S1, ParallelMode::Dcp2);
    assert_eq!(
        dcp.active_sequence_bytes(MAX_POS as u64, 3).unwrap(),
        4_531_363_840
    );
}

#[test]
fn workspace_context_and_slot_budgets_are_explicit() {
    assert_eq!(DEFAULT_WORKSPACE_BYTES, 256 * 1024 * 1024);
    assert_eq!(STOCK_WORKSPACE_BYTES_AT_MAX, 2_214_592_512);
    assert_eq!(
        stock_workspace_bytes(MAX_POS as u64),
        STOCK_WORKSPACE_BYTES_AT_MAX
    );

    let budget = VramBudget::new(PrecisionProfile::S1, ParallelMode::Tp2)
        .with_draft_kv_precision(DraftKvPrecision::Fp8)
        .with_runtime_reserve_bytes(8 * 1024 * 1024 * 1024);
    assert_eq!(budget.max_context_with_stock_workspace(3).unwrap(), 805_185);
    assert_eq!(
        budget
            .max_concurrency_with_stock_workspace(65_536, 3)
            .unwrap(),
        13
    );
    assert_eq!(
        budget
            .max_concurrency_with_stock_workspace(262_144, 3)
            .unwrap(),
        3
    );

    let baseline = VramBudget::new(PrecisionProfile::Baseline, ParallelMode::Tp2)
        .with_draft_kv_precision(DraftKvPrecision::Fp8)
        .with_runtime_reserve_bytes(8 * 1024 * 1024 * 1024);
    assert_eq!(
        baseline.max_context_with_stock_workspace(0).unwrap(),
        175_767
    );
    assert_eq!(
        baseline.max_context_with_stock_workspace(3).unwrap(),
        167_153
    );

    let slots = budget.slot_budget();
    assert_eq!(slots.max_hbm_resident_slots, 128);
    assert_eq!(slots.max_virtual_slots, 256);
    let larger = budget.with_slot_limits(256, 1024).unwrap();
    assert_eq!(larger.slot_budget().max_hbm_resident_slots, 256);
    assert_eq!(larger.slot_budget().max_virtual_slots, 1024);
    assert!(budget.with_slot_limits(300, 256).is_err());
}

#[test]
fn production_budget_rejects_excess_draft_depth() {
    let budget = VramBudget::new(PrecisionProfile::TierB, ParallelMode::Tp2);
    assert!(budget.gdp_slot_bytes(MAX_MTP_DEPTH).is_ok());
    assert!(budget.gdp_slot_bytes(MAX_MTP_DEPTH + 1).is_err());
}

#[test]
fn expanded_inventory_matches_the_pinned_checkpoint() {
    use mistral_5_flash_2x_h200::packer::CensusProfile;
    use sha2::{Digest, Sha256};
    let profile = CensusProfile::official().unwrap();
    profile.validate().unwrap();
    let bytes = serde_json::to_vec(&profile).unwrap();
    assert_eq!(
        format!("{:x}", Sha256::digest(bytes)),
        "45eca58426e562cf8c4fd42cb03950a9765e21af8a37087e2ee27675546e5b93"
    );
}
