pub mod config;
pub mod gb10_planner;
pub mod schedule;

pub use config::{
    BASE_REASONING_TOKENS, CORE_END, CORE_START, ConfigError, DFLASH2_MASK_TOKEN_ID, DrafterKind,
    EOS_TOKEN_ID, GLOBAL_PHYSICAL_LAYERS, HEAD_DIM, HIDDEN_SIZE, IMAGE_TOKEN_ID, Inkling2Config,
    Inkling2DFlash2Config, Inkling2DSparkConfig, Inkling2VisionConfig, KvCacheDType,
    LOCAL_PHYSICAL_LAYERS, MODEL_MAX_LENGTH, NUM_ATTENTION_HEADS, NUM_KEY_VALUE_HEADS, NUM_PASSES,
    NUM_PHYSICAL_LAYERS, PAD_TOKEN_ID, QuantMode, ReasoningEffort, SLIDING_WINDOW_SIZE,
    UNPADDED_VOCAB_SIZE, VOCAB_SIZE, WeightQuantDtype,
};
pub use gb10_planner::{
    ActiveBytesRoofline, BwContentionGate, DEFAULT_OS_RESERVE_BYTES, DEFAULT_REQUESTED_SLOTS,
    GB10_UMA_BYTES, Gb10GreenCtxLadder, Gb10HardwareSpec, Gb10L2Policy, Gb10PlanError, Gb10UmaPlan,
    Gb10UmaRequest, HEAVY_MIXED_MIN_PREFILL_TOKENS, LIGHT_MIXED_MIN_PREFILL_TOKENS,
    LONG_CTX_FALLBACK_GLOBAL_KV_BYTES, RAGGED_INLINE_MAX_PREFILL_TOKENS,
    SOLO_DECODE_L2_ARENA_MAX_BYTES, STREAMING_WINDOW_BYTES, WeightBreakdown, plan_gb10_split,
    plan_gb10_uma_budget, weight_breakdown,
};
pub use schedule::{VisitDescriptor, VisitSchedule};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn root_reexports_plumb_config_schedule_and_planner_together() {
        let cfg = Inkling2Config::inkling2_mini();
        let schedule = VisitSchedule::new(&cfg);
        assert!(schedule.validate(&cfg).is_ok());

        let global_from_schedule = schedule.num_global_visits();
        assert_eq!(global_from_schedule, cfg.num_global_visits());
        assert_eq!(
            global_from_schedule * 2 * 8 * 128,
            cfg.global_kv_bytes_per_token(KvCacheDType::FP8E4M3)
        );
        assert_eq!(schedule.num_local_visits(), cfg.num_local_visits());

        let plan = plan_gb10_uma_budget(&cfg, &Gb10UmaRequest::default()).unwrap();
        assert_eq!(plan.global_kv_bytes_per_token, 16 * 1024);
        assert_eq!(plan.safe_slot_count, DEFAULT_REQUESTED_SLOTS);
        assert!(plan.max_global_kv_tokens > 0);
        assert_eq!(plan.used_bytes + plan.headroom_bytes, GB10_UMA_BYTES);

        assert_eq!(HIDDEN_SIZE, cfg.hidden_size);
        assert_eq!(VOCAB_SIZE, cfg.vocab_size);
        assert_eq!(NUM_PHYSICAL_LAYERS, 24);
        assert_eq!(MODEL_MAX_LENGTH, cfg.model_max_length);
        assert_eq!(GLOBAL_PHYSICAL_LAYERS, [5, 11, 17, 23]);
        assert_eq!(LOCAL_PHYSICAL_LAYERS.len(), 20);
    }

    #[test]
    fn end_to_end_hf_json_to_split_decision() {
        let json = r#"{
            "hidden_size": 2304,
            "num_hidden_layers": 24,
            "vocab_size": 201024,
            "text_config": {"core_start": 6, "core_end": 18, "num_passes": 3}
        }"#;
        let cfg = Inkling2Config::from_hf_config_json(json).unwrap();
        let schedule = VisitSchedule::new(&cfg);
        assert_eq!(schedule.len(), 48);

        let request = Gb10UmaRequest {
            quant_mode: QuantMode::SparkFullNvfp4,
            drafter: Some(DrafterKind::DSpark),
            include_vision: true,
            ..Gb10UmaRequest::default()
        };
        let plan = plan_gb10_uma_budget(&cfg, &request).unwrap();
        assert!(plan.max_global_kv_tokens > plan.global_kv_pool_bytes / 32_768);

        let ladder = plan_gb10_split(
            4096,
            plan.global_kv_pool_bytes,
            request.include_vision,
            true,
        );
        assert_eq!(ladder, Gb10GreenCtxLadder::LONG_CTX_FALLBACK);
        assert_eq!(ladder.sm_split(), (24, 24));
        assert_eq!(ladder.gate().streaming_window_bytes, STREAMING_WINDOW_BYTES);
        assert!(Gb10L2Policy::mixed().validate().is_ok());
    }

    #[test]
    fn roofline_matrix_orders_modes_and_drafters_sensibly() {
        let cfg = Inkling2Config::inkling2_mini();
        let matrix = ActiveBytesRoofline::matrix(&cfg, false);
        assert_eq!(matrix.len(), 48);

        let tok_s = |mode: QuantMode, drafter: Option<DrafterKind>, emit: usize| {
            matrix
                .iter()
                .find(|r| r.quant_mode == mode && r.drafter == drafter && r.emit == emit)
                .expect("matrix covers every combination")
                .theoretical_tok_per_sec
        };
        for emit in [1_usize, 4, 8] {
            assert!(
                tok_s(QuantMode::SparkFullNvfp4, None, emit) > tok_s(QuantMode::Strict, None, emit),
                "emit {emit}"
            );
        }
        for mode in [QuantMode::Strict, QuantMode::SparkFullNvfp4] {
            let best = [None, Some(DrafterKind::DFlash2), Some(DrafterKind::DSpark)]
                .iter()
                .map(|d| tok_s(mode, *d, 8))
                .fold(0.0_f64, f64::max);
            assert!(best > tok_s(mode, None, 1));
        }
    }

    #[test]
    fn reasoning_budget_never_exceeds_model_context() {
        let cfg = Inkling2Config::inkling2_mini();
        for effort in [
            ReasoningEffort::None,
            ReasoningEffort::Minimal,
            ReasoningEffort::Low,
            ReasoningEffort::Medium,
            ReasoningEffort::High,
            ReasoningEffort::XHigh,
            ReasoningEffort::Max,
            ReasoningEffort::Custom(100.0),
        ] {
            assert!(
                effort.token_budget_capped(cfg.model_max_length) <= cfg.model_max_length,
                "{effort:?}"
            );
        }
        assert_eq!(ReasoningEffort::Max.token_budget_capped(1024), 1024);
        assert_eq!(BASE_REASONING_TOKENS, 1024);
    }

    #[test]
    fn thresholds_match_the_specified_ladder_constants() {
        assert_eq!(RAGGED_INLINE_MAX_PREFILL_TOKENS, 512);
        assert_eq!(LIGHT_MIXED_MIN_PREFILL_TOKENS, 1024);
        assert_eq!(HEAVY_MIXED_MIN_PREFILL_TOKENS, 8192);
        assert_eq!(LONG_CTX_FALLBACK_GLOBAL_KV_BYTES, 8 * 1024 * 1024 * 1024);
        assert_eq!(STREAMING_WINDOW_BYTES, 16 * 1024 * 1024);
        assert_eq!(SOLO_DECODE_L2_ARENA_MAX_BYTES, 8 * 1024 * 1024);
        assert_eq!(DEFAULT_OS_RESERVE_BYTES, 10 * 1024 * 1024 * 1024);
        assert_eq!(DEFAULT_REQUESTED_SLOTS, 8);
        assert_eq!(CORE_START, 6);
        assert_eq!(CORE_END, 18);
        assert_eq!(NUM_PASSES, 3);
        assert_eq!(EOS_TOKEN_ID, 200_006);
        assert_eq!(PAD_TOKEN_ID, 199_999);
        assert_eq!(IMAGE_TOKEN_ID, 200_054);
        assert_eq!(DFLASH2_MASK_TOKEN_ID, 200_056);
        assert_eq!(UNPADDED_VOCAB_SIZE, 200_058);
        assert_eq!(NUM_ATTENTION_HEADS, 24);
        assert_eq!(NUM_KEY_VALUE_HEADS, 8);
        assert_eq!(HEAD_DIM, 128);
        assert_eq!(SLIDING_WINDOW_SIZE, 1024);
    }
}
