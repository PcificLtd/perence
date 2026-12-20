pub mod cpu_ref;
pub mod gpu_engine;
pub mod kv_state;

pub use cpu_ref::{
    AttentionParams, ClipParams, ControllerWeights, CpuRefConfig, CpuRefError, CpuWeights,
    ForwardOutput, GroupedConv2Params, LayerWeights, MoeDenseWeights, MoeMxfp8Buffers,
    MoeNvfp4Buffers, MoeRouterWeights, RopeDims, RopeParams, SequenceState, SconvHistory,
    VisitInfo, argmax_lowest, attention_head, controller_gate,
    cross_pass_msg_mix, cross_pass_msg_mix_n, dflash2_block_attn_head, dflash2_grouped_conv2,
    dflash2_selector,
    dspark_dflare_mix, embed_norm, forward_prefill, forward_token, markov_step, merge_2x2,
    moe_forward_dense, moe_forward_mxfp8, moe_forward_nvfp4, moe_router, moe_swiglu, qk_clip_vnorm,
    rel_bias_head, rmsnorm, rope_qk_norm, sconv4_dynamic_step, sconv4_static_step,
    softcap, tau, vit_attention_head, axial_rope_row, bilinear_grid, gelu_exact, layernorm,
    layerscale_residual, Dflash2Dims, Dflash2LayerWeights, Dflash2Weights, DsparkDims,
    DsparkLayerWeights, DsparkWeights, MarkovHeadParams, VisionDims, VisionLayerWeights,
    VisionWeights, dflash2_forward, dflash2_fuse_taps, dspark_forward, markov_head_forward,
    vision_forward,
};
pub use gpu_engine::{
    CpuDflash2Draft, DecodeOutput, DecodeRequest, EngineConfig, GpuEngineError, GreenRuntime,
    INKLING_KERNEL_NAMES, InklingGpuEngine, KernelCoverageTracker, PrefillRequest, SpeculateOutput,
    SpeculativeController, quantize_bf16_twin,
};
#[cfg(feature = "cuda")]
pub use gpu_engine::cublaslt::InklingCublasLt;
pub use kv_state::{
    BoundaryCopyPlan, DEFAULT_WINDOW_PINS, InklingKvStatePool, KvStateConfig, KvStateError,
    MAX_SLOTS, MAX_TOKENS, PAGE_SIZE, RadixPrefixCache, SconvKind, SlotCheckpoint, SwaWindowEntry,
};

#[cfg(test)]
mod tests {
    use super::*;
    use inkling2_core::{Inkling2Config, VisitSchedule};

    #[test]
    fn reexports_match_core_schedule() {
        let cfg = Inkling2Config::inkling2_mini();
        let schedule = VisitSchedule::new(&cfg);
        assert_eq!(schedule.len(), 48);
        let cpu = CpuRefConfig::full();
        assert_eq!(cpu.num_visits(), 48);
        assert_eq!(cpu.num_global_visits(), 8);
        assert_eq!(cpu.num_local_visits(), 40);
        let kv = KvStateConfig::full();
        assert_eq!(kv.global_bytes_per_token(), 16 * 1024);
        assert_eq!(kv.swa_ring_bytes_per_slot(), 80 * 1024 * 1024);
        assert_eq!(kv.sconv_bytes_per_slot(), 3_833_856);
    }

    #[test]
    fn tiny_engine_end_to_end_smoke() {
        let cfg = EngineConfig::new(Inkling2Config::inkling2_mini());
        let weights = CpuWeights::synthetic(CpuRefConfig::small(), 2026);
        let mut engine = InklingGpuEngine::new_cpu_fallback(cfg, weights).unwrap();
        let logits = engine
            .prefill_chunk(PrefillRequest {
                slot: 0,
                tokens: vec![11, 12],
                image_features: Vec::new(),
            })
            .unwrap();
        assert_eq!(logits.len(), 1);
        assert_eq!(logits[0].len(), CpuRefConfig::small().vocab_unpadded);
        let dec = engine
            .decode_step(DecodeRequest {
                slots: vec![0],
                tokens: vec![13],
            })
            .unwrap();
        assert_eq!(dec.next_tokens.len(), 1);
        assert!(dec.logits[0].iter().all(|v| v.is_finite()));
        assert!(engine.kernel_tracker().launch_count("inkling_argmax_f32") >= 1);
    }

    #[test]
    fn kv_pool_tiny_prefix_roundtrip() {
        let mut pool = InklingKvStatePool::new(KvStateConfig::small()).unwrap();
        let tokens: Vec<u32> = (0..8).collect();
        let s = pool.admit(8).unwrap();
        pool.insert_prefix(s, &tokens).unwrap();
        let (s2, _, matched) = pool.admit_with_prefix(&tokens).unwrap();
        assert_eq!(matched, 8);
        assert_eq!(pool.page_table(s2).unwrap()[..2], pool.page_table(s).unwrap()[..2]);
        pool.release(s).unwrap();
        pool.release(s2).unwrap();
        assert_eq!(pool.telemetry().pages_used, 2);
        pool.evict_prefix_cache(8);
        assert_eq!(pool.telemetry().pages_used, 0);
    }
}
