#[cfg(feature = "cuda")]
macro_rules! kernel_args {
    ($($v:ident),* $(,)?) => {
        [$(&raw mut $v as *mut std::ffi::c_void),*]
    };
}

mod config_and_types;
mod green_ctx_and_l2;
mod prefix_and_caches;
mod qsa;
mod scheduler;
mod spec_and_grammar;

#[cfg(feature = "cuda")]
mod boot_and_vmm;
#[cfg(feature = "cuda")]
mod decode_concurrent;
#[cfg(feature = "cuda")]
mod decode_single;
#[cfg(feature = "cuda")]
mod moe_and_layers;
#[cfg(feature = "cuda")]
mod prefill;

pub use config_and_types::*;
pub use green_ctx_and_l2::*;
pub use prefix_and_caches::*;
pub use qsa::*;
pub use scheduler::*;
pub use spec_and_grammar::*;

#[cfg(feature = "cuda")]
mod engine_struct {
    use std::collections::{HashMap, HashSet};

    use std::sync::{Arc, Mutex};
    use std::time::Instant;

    use qwen4_cache::{FrozenToolState, ToolStateBank, ToolStateKey};
    use qwen4_core::{HardwareProfile, KvCacheDType};
    use qwen4_kernels::backend::{
        CudaEvent, CudaStream, PinnedHostBuffer, PinnedMappedBuffer,
        UmaDeviceOrVmmBuffer,
    };
    use qwen4_kernels::{CapturedGraph, CudaBackend, DeviceBuffer};
    use qwen4_weights::{EngramCachePolicy, SsdEngramRuntime};

    use crate::qwen4_tokenizer::Qwen4Tokenizer;
    use crate::qwen4_vision::VisionEncoderGpu;

    use super::*;
    use super::boot_and_vmm::*;
    use super::config_and_types::cuda_reexports::*;
    use super::green_ctx_and_l2::cuda_reexports::*;
    use super::moe_and_layers::ExpertMajorScratch;

    use super::spec_and_grammar::cuda_reexports::*;

    pub struct LiveQwen4Engine {
        pub(in crate::gpu_engine) config: LiveEngineConfig,
        pub(in crate::gpu_engine) hardware_profile: HardwareProfile,
        pub(in crate::gpu_engine) sm_grid: SmGridConfig,
        pub(in crate::gpu_engine) total_vram_bytes: usize,
        pub(in crate::gpu_engine) kv_cache_dtype: KvCacheDType,
        pub(in crate::gpu_engine) max_prefill_chunk: usize,
        pub(in crate::gpu_engine) max_prose_drafts: usize,
        pub(in crate::gpu_engine) engram_cache_policy: EngramCachePolicy,
        pub(in crate::gpu_engine) use_cuda_graphs: bool,
        pub(in crate::gpu_engine) use_sm120: bool,
        pub(in crate::gpu_engine) use_pdl: bool,
        pub(in crate::gpu_engine) decode_graphs: [Option<DecodeGraphSet>; 2],
        pub(in crate::gpu_engine) single_decode_graphs: SingleGraphDecodeSet,
        pub(in crate::gpu_engine) single_decode_graphs_long_ctx: SingleGraphDecodeSet,
        pub(in crate::gpu_engine) single_decode_graphs_qsa: SingleGraphDecodeSet,
        pub(in crate::gpu_engine) tree_verify_graphs: [[Option<CapturedGraph>; 2]; 2],
        pub(in crate::gpu_engine) v15_dflash2_tree: bool,
        pub(in crate::gpu_engine) single_graph_failures: GraphCaptureFailureTracker<(usize, usize, DecodeOutputMode)>,
        pub(in crate::gpu_engine) segmented_graph_failures: u8,
        pub(in crate::gpu_engine) flight_recorder: crate::telemetry::FlightRecorder,
        pub(in crate::gpu_engine) schema_mask_caches: HashMap<(String, u64), crate::json_grammar::SharedMaskCache>,
        pub(in crate::gpu_engine) prefill_graphs: HashMap<(usize, bool, bool), PiecewisePrefillGraph>,
        pub(in crate::gpu_engine) prefill_graph_warmed: HashSet<(usize, bool, bool)>,
        pub(in crate::gpu_engine) prefill_graph_failures: GraphCaptureFailureTracker<(usize, bool, bool)>,
        pub(in crate::gpu_engine) vision_dma: Option<(CudaStream, CudaEvent)>,
        pub(in crate::gpu_engine) vision_saver: BackgroundSessionSaver<()>,
        pub(in crate::gpu_engine) mtp_sync_graphs_full: [Option<CapturedGraph>; MAX_DECODE_BATCH],
        pub(in crate::gpu_engine) mtp_sync_graphs_shortlist: [Option<CapturedGraph>; MAX_DECODE_BATCH],
        pub(in crate::gpu_engine) mtp_sync_graphs_full_stoch: [Option<CapturedGraph>; MAX_DECODE_BATCH],
        pub(in crate::gpu_engine) mtp_sync_graphs_shortlist_stoch: [Option<CapturedGraph>; MAX_DECODE_BATCH],
        pub(in crate::gpu_engine) mtp_kv_sync_only_graphs: [Option<CapturedGraph>; MAX_DECODE_BATCH],
        pub(in crate::gpu_engine) mtp_chained_graphs: MtpChainedGraphSet,
        pub(in crate::gpu_engine) mtp_draft_graph_failed: bool,
        pub(in crate::gpu_engine) vision: Option<VisionEncoderGpu>,
        pub(in crate::gpu_engine) backend: Arc<CudaBackend>,
        pub(in crate::gpu_engine) mem_ops: CudaMemOps,
        pub(in crate::gpu_engine) cublas: Option<CublasTensorCore>,
        pub(in crate::gpu_engine) cublaslt_nvfp4: Option<CublasLtNvfp4>,
        pub(in crate::gpu_engine) kernels: Kernels,
        pub(in crate::gpu_engine) _flat_img: DeviceFlatWeights,
        pub(in crate::gpu_engine) _conv1d_fallback_buf: Option<DeviceBuffer>,
        pub(in crate::gpu_engine) ssm_pool_dual: DeviceBuffer,
        pub(in crate::gpu_engine) ssm_bank_bytes: usize,
        pub(in crate::gpu_engine) l2_arena_layout: ContiguousL2ArenaLayout,
        pub(in crate::gpu_engine) active_ssm_bank: usize,
        pub(in crate::gpu_engine) conv_state_pool: DeviceBuffer,
        pub(in crate::gpu_engine) embed_tokens: GpuView,
        pub(in crate::gpu_engine) layers: Vec<LayerGpu>,
        pub(in crate::gpu_engine) linear_layer_indices: Vec<Option<usize>>,
        pub(in crate::gpu_engine) ple_layer1: Option<PleLayer1Gpu>,
        pub(in crate::gpu_engine) final_hc: HcWeightsGpu,
        pub(in crate::gpu_engine) lm_head: DenseWeight,
        pub(in crate::gpu_engine) lm_head_shortlist_ids: Option<DeviceBuffer>,
        pub(in crate::gpu_engine) shortlist_ids_host: Vec<i32>,
        pub(in crate::gpu_engine) shortlist_ids_bitset: Vec<u32>,
        pub(in crate::gpu_engine) mtp: Option<MtpGpu>,
        pub(in crate::gpu_engine) ckpt_bank: Option<RecurrentCheckpointBank>,
        pub(in crate::gpu_engine) tool_state_bank: Option<ToolStateBank>,
        pub(in crate::gpu_engine) extension: Arc<dyn crate::extension::RequestExtension>,
        pub(in crate::gpu_engine) vram_tool_states: HashMap<ToolStateKey, VramToolState>,
        pub(in crate::gpu_engine) vram_tool_lru: VramToolBankLru,
        pub(in crate::gpu_engine) vram_state_clean_key: Option<ToolStateKey>,
        pub(in crate::gpu_engine) live_single_prefix: Option<super::LiveSinglePrefix>,
        pub(in crate::gpu_engine) vram_kv_prefix_sig: Option<VramKvPrefixSig>,
        pub(in crate::gpu_engine) single_yield: Option<LiveSingleYield>,
        pub(in crate::gpu_engine) single_think: Option<ThinkingBudgetTracker>,
        pub(in crate::gpu_engine) single_stop: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
        pub(in crate::gpu_engine) single_thinking_closures: u64,
        pub(in crate::gpu_engine) single_greedy_ctrl_uploaded: bool,
        pub(in crate::gpu_engine) single_zero_sync_draft_k: Option<usize>,
        pub(in crate::gpu_engine) static_prefix_cache: StaticPrefixStateCache<Arc<FrozenToolState>>,
        pub(in crate::gpu_engine) unified_radix_cache: super::UnifiedPrefixRadixCache<Arc<FrozenToolState>>,
        pub(in crate::gpu_engine) recent_prefix_prompts: Vec<(Option<String>, Option<String>, Vec<i32>)>,
        pub(in crate::gpu_engine) draft_resident_pool: super::DraftResidentPool<Arc<FrozenToolState>>,
        pub(in crate::gpu_engine) mtp_kv_valid_len: usize,
        pub(in crate::gpu_engine) session_patterns: Arc<Mutex<qwen4_cache::SessionPatternStore>>,
        pub(in crate::gpu_engine) static_prefix_hits: u64,
        pub(in crate::gpu_engine) bg_prefill: Option<BgPrefillCursor>,
        pub(in crate::gpu_engine) scrub_vram_on_release: bool,
        pub(in crate::gpu_engine) restore_pinned_buf: Option<PinnedHostBuffer>,
        pub(in crate::gpu_engine) decode_step_pinned: Option<PinnedHostBuffer>,
        pub(in crate::gpu_engine) engram_ngrams_pinned: Option<PinnedHostBuffer>,
        pub(in crate::gpu_engine) decode_out_pinned: Option<PinnedHostBuffer>,
        pub(in crate::gpu_engine) ssd_engram: Option<Arc<SsdEngramRuntime>>,
        pub(in crate::gpu_engine) engram_ats_gpu: Option<EngramAtsGpuDesc>,
        pub(in crate::gpu_engine) effective_host_ram_bytes: Option<u64>,
        pub(in crate::gpu_engine) host_engram_ngrams: Vec<i32>,
        pub(in crate::gpu_engine) vision_cache: super::DeviceVisionCache<super::VisionDevBuf>,
        pub(in crate::gpu_engine) vision_slab: Option<(DeviceBuffer, Arc<Mutex<super::VisionSlabAllocator>>)>,
        pub(in crate::gpu_engine) vit_out_scratch: Option<DeviceBuffer>,
        pub(in crate::gpu_engine) kv_transfer_mapped: Option<PinnedMappedBuffer>,
        pub(in crate::gpu_engine) kv_transfer_done: Option<CudaEvent>,
        pub(in crate::gpu_engine) kv_transfer_in_flight: bool,
        pub(in crate::gpu_engine) ctrl_mapped: Option<PinnedMappedBuffer>,
        pub(in crate::gpu_engine) ctrl_packer: super::MappedSlicePacker,
        pub(in crate::gpu_engine) ctrl_ring_slot: usize,
        pub(in crate::gpu_engine) host_engram_fp8_pinned: Option<PinnedHostBuffer>,
        pub(in crate::gpu_engine) qsa_compact_scratch: Option<DeviceBuffer>,
        pub(in crate::gpu_engine) pinned_reaper: super::PinnedDropReaper,
        pub(in crate::gpu_engine) active_l2_pin: super::DynamicL2PinPlan,
        pub(in crate::gpu_engine) run_scoped: super::RunScopedCacheHandles,
        pub(in crate::gpu_engine) tokenizer: Arc<Qwen4Tokenizer>,
        pub(in crate::gpu_engine) grammar_vocab: Arc<crate::json_grammar::GrammarVocab>,
        pub(in crate::gpu_engine) d_vocab_mask: Option<DeviceBuffer>,
        pub(in crate::gpu_engine) scratch: ScratchGpu,
        pub(in crate::gpu_engine) host_engram: Vec<f32>,
        pub(in crate::gpu_engine) host_engram_fp8: Vec<u8>,
        pub(in crate::gpu_engine) host_logits: Vec<f32>,
        pub(in crate::gpu_engine) cur_pos: i32,
        pub(in crate::gpu_engine) next_rope_pos: i32,
        pub(in crate::gpu_engine) boot_stats: BootStats,
        pub(in crate::gpu_engine) engram_warm_status: Arc<Mutex<Option<(f64, f64)>>>,
        pub(in crate::gpu_engine) last_request_stats: Option<DecodeStats>,
        pub(in crate::gpu_engine) dflash2_shortlist_rounds_total: u64,
        pub(in crate::gpu_engine) dflash2_full_rounds_total: u64,
        pub(in crate::gpu_engine) grammar_mask_wait_us_total: u64,
        pub(in crate::gpu_engine) grammar_mask_steps_total: u64,
        pub(in crate::gpu_engine) moe_hist: Option<UmaDeviceOrVmmBuffer>,
        pub(in crate::gpu_engine) gpu_trace: Option<GpuTraceRing>,
        pub(in crate::gpu_engine) expert_major_scratch: Option<ExpertMajorScratch>,
        pub(in crate::gpu_engine) moe_expert_major_env: Option<bool>,
        pub(in crate::gpu_engine) session_caches: Arc<Mutex<EngineSessionCaches>>,
        pub(in crate::gpu_engine) draft_ring_purges: Arc<Dflash2RingPurgeQueue>,
        pub(in crate::gpu_engine) run_fence: Arc<qwen4_cache::RunDeletionFence>,
        pub(in crate::gpu_engine) blind_cache: SharedBlindCache,
        pub(in crate::gpu_engine) session_saver: BackgroundSessionSaver<PinnedHostBuffer>,
        pub(in crate::gpu_engine) capture_pinned_pool: Vec<PinnedHostBuffer>,
        pub(in crate::gpu_engine) trace_ring: crate::telemetry::TraceRingBuffer,
        pub(in crate::gpu_engine) nvml: crate::telemetry::NvmlPoller,
        pub(in crate::gpu_engine) concurrent: Option<ConcurrentBatching>,
        pub(in crate::gpu_engine) concurrent_telemetry_snapshot: Option<qwen4_cache::paged_slot_pool::PoolTelemetry>,
        pub(in crate::gpu_engine) v14_mega_fusion: bool,
        pub(in crate::gpu_engine) v14_chained_drafts: bool,
        pub(in crate::gpu_engine) concurrent_graphs_env: bool,
        pub(in crate::gpu_engine) concurrent_spec_graphs_env: bool,
        pub(in crate::gpu_engine) greedy_id_readback_enabled: bool,
        pub(in crate::gpu_engine) weights_fingerprint: u64,
        pub(in crate::gpu_engine) dflash2: Option<Dflash2Gpu>,
        pub(in crate::gpu_engine) cublaslt_min_b: i32,
        pub(in crate::gpu_engine) cublaslt_pad_y: Option<DeviceBuffer>,
        pub(in crate::gpu_engine) v15_moe: bool,
        pub(in crate::gpu_engine) dflash2_sync_mtp: bool,
        pub(in crate::gpu_engine) dflash2_shortlist: bool,
        pub(in crate::gpu_engine) cublaslt_projs: bool,
        pub(in crate::gpu_engine) v17_tc: bool,
        pub(in crate::gpu_engine) adaptive_b: bool,
        pub(in crate::gpu_engine) engram_on_network_fs: bool,
        pub(in crate::gpu_engine) v17_tc_min_b: i32,
        pub(in crate::gpu_engine) v18_tc: bool,
        pub(in crate::gpu_engine) v19: bool,
        pub(in crate::gpu_engine) v19_gdn: bool,
        pub(in crate::gpu_engine) v20: bool,
        pub(in crate::gpu_engine) v20_attn_tc: bool,
        pub(in crate::gpu_engine) v21: bool,
        pub(in crate::gpu_engine) v21_hc_fused: bool,
        pub(in crate::gpu_engine) v21_dflash2: bool,
        pub(in crate::gpu_engine) v21_dflash2_conv: bool,
        pub(in crate::gpu_engine) dflash2_ingest_graph: bool,
        pub(in crate::gpu_engine) engram_warm_done: Arc<std::sync::atomic::AtomicBool>,
        pub(in crate::gpu_engine) hot_engram_cache: Option<HotEngramFp8Cache>,
        pub(in crate::gpu_engine) dflash2_pacing: Dflash2Pacing,
        pub(in crate::gpu_engine) concurrent_spec_stats: ConcurrentSpecStats,
        pub(in crate::gpu_engine) spec_stage_events: TimedEvents,
        pub(in crate::gpu_engine) verify_layer_prof: Option<VerifyLayerProfiler>,
        pub(in crate::gpu_engine) verify_layer_prof_pending: Option<(VerifyLayerProfiler, VerifyProfileArm)>,
        pub(in crate::gpu_engine) spec_rounds_run: u64,
        pub(in crate::gpu_engine) prefill_layer_prof: Option<PrefillLayerProfiler>,
        pub(in crate::gpu_engine) spec_engram_overlap: Option<(CudaStream, CudaEvent)>,
        pub(in crate::gpu_engine) wave3c: Wave3cState,
        pub(in crate::gpu_engine) engram_window_tokens: Vec<i32>,
        pub(in crate::gpu_engine) ssm_l2_pinned_at_boot: bool,
        pub(in crate::gpu_engine) l2_persist_active: bool,
        pub(in crate::gpu_engine) vocab_mask_pinned: Option<PinnedHostBuffer>,
        pub(in crate::gpu_engine) sched_mode: crate::adaptive_ecu::SchedMode,
        pub(in crate::gpu_engine) ecu_model: crate::adaptive_ecu::BlackwellCostModel,
        pub(in crate::gpu_engine) ecu_timers: crate::adaptive_ecu::OnlineStepTimers,
        pub(in crate::gpu_engine) ecu_supervisor: std::sync::Arc<crate::adaptive_ecu::EcuSupervisor>,
        pub(in crate::gpu_engine) ecu_telemetry: std::sync::Arc<crate::adaptive_ecu::EcuTelemetryAtomics>,
        pub(in crate::gpu_engine) concurrent_engram_tokens_since_trim: usize,
        pub(in crate::gpu_engine) last_ecu_engram_trim: Option<Instant>,
        pub(in crate::gpu_engine) v25_plain_attn_enabled: bool,
        pub(in crate::gpu_engine) bg_prefill_chunk_env: Option<usize>,
        pub(in crate::gpu_engine) dual_stream_green_ctx: Option<DualStreamGreenCtxRuntime>,
        pub(in crate::gpu_engine) live_shm_state: super::LiveEngineShmSnapshot,
    }
}

#[cfg(feature = "cuda")]
pub use engine_struct::LiveQwen4Engine;

#[cfg(test)]
mod tests;
