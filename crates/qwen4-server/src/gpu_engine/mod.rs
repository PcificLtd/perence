//! Live 40-layer NVFP4 + Shipped MTP + SSD Engram + Vision GPU serving engine for
//! `Qwen4-35B-A3B-NVFP4` on NVIDIA GB10 (`sm_121`).
//!
//! Executes the exact 40-layer Qwen4 mathematical forward pass:
//! - Multimodal embedding splice (`embed_tokens_with_mm_to_hc4`) for ViT image tokens
//! - Layer-1 SSD-offloaded PLE/Engram (`fused_ple_engram_layer1_exact_4x2048`, `dilation=3`, `k=4`,
//!   signed-sqrt gate, pre-conv GemmaRMSNorm, overlapped NVMe prefetch during Layer 0)
//! - 30 GatedDeltaNet linear-attention layers with exact causal depthwise conv1d + SiLU
//!   (`gdn_conv1d_silu_8192`) and exact non-shifted `norm_w` (`fused_linear_attn_smem_d128`)
//! - 10 race-free full-attention QSA layers with 3D interleaved mRoPE and full context
//!   (`full_attn_prep_mrope_kv_d256` -> `full_attn_flash_d256`)
//! - 256-expert NVFP4 Top-8 MoE + shared expert + 4-stream Hyper-Connections
//! - Optional 100%-lossless shipped NVFP4 MTP speculative decoding with exact GDN/PLE state rollback.


#[cfg(feature = "cuda")]
/// Kernel-argument array from mutable locals (`&mut x as *mut T` per argument).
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


    /// Live GPU-resident 40-layer Qwen4-35B-A3B-NVFP4 inference engine (GB10 `sm_121` & RTX 5090 `sm_120a`).
    pub struct LiveQwen4Engine {
        pub(in crate::gpu_engine) config: LiveEngineConfig,
        pub(in crate::gpu_engine) hardware_profile: HardwareProfile,
        /// `lm_head` partial counts and MoE prelude grid derived from `hardware_profile.sm_count`.
        pub(in crate::gpu_engine) sm_grid: SmGridConfig,
        /// Total device VRAM (`cuMemGetInfo`), which picks the context / pool defaults.
        pub(in crate::gpu_engine) total_vram_bytes: usize,
        pub(in crate::gpu_engine) kv_cache_dtype: KvCacheDType,
        pub(in crate::gpu_engine) max_prefill_chunk: usize,
        pub(in crate::gpu_engine) max_prose_drafts: usize,
        pub(in crate::gpu_engine) engram_cache_policy: EngramCachePolicy,
        pub(in crate::gpu_engine) use_cuda_graphs: bool,
        pub(in crate::gpu_engine) use_sm120: bool,
        pub(in crate::gpu_engine) use_pdl: bool,
        /// Per-SSM-bank (`0` and `1`) segmented `B = 1` graphs so bank 1 never reads bank 0.
        pub(in crate::gpu_engine) decode_graphs: [Option<DecodeGraphSet>; 2],
        pub(in crate::gpu_engine) single_decode_graphs: SingleGraphDecodeSet,
        /// Long-context (`pos >= 32K`) single-stream FP8 decode graphs routing `B = 1..=8` through
        /// 8:1 GQA-shared attention (`v20`/`v30`) to avoid 8x redundant KV DRAM reads.
        pub(in crate::gpu_engine) single_decode_graphs_long_ctx: SingleGraphDecodeSet,
        /// Long-context QSA sparse single-stream FP8 decode graphs (`B = 1..=8`, FP8 indexer +
        /// 188-SM Split-K TC scorer + 2-stage Split-K Top-512 + `_devpos` sparse attention).
        pub(in crate::gpu_engine) single_decode_graphs_qsa: SingleGraphDecodeSet,
        /// Captured 40-layer FP8 B=8 6+1 tree verify graphs indexed by `[ssm_bank & 1][is_stoch]`.
        pub(in crate::gpu_engine) tree_verify_graphs: [[Option<CapturedGraph>; 2]; 2],
        /// Item 7D: lossless 6+1 DFlash2 top-2 tree speculation toggle (`QWEN4_V15_DFLASH2_TREE`).
        pub(in crate::gpu_engine) v15_dflash2_tree: bool,
        pub(in crate::gpu_engine) single_graph_failures: GraphCaptureFailureTracker<(usize, usize, DecodeOutputMode)>,
        pub(in crate::gpu_engine) segmented_graph_failures: u8,
        /// Flight recorder capturing every >5 ms host/GPU stall tagged by root cause.
        pub(in crate::gpu_engine) flight_recorder: crate::telemetry::FlightRecorder,
        /// Tenant-scoped schema-level grammar bitmask caches (`(tenant, Arc<SchemaNode> ptr)`)
        /// so concurrent non-ZDR requests sharing a compiled schema share 31 KiB bitmasks instead
        /// of duplicating 485-970 MiB per-request caches.
        pub(in crate::gpu_engine) schema_mask_caches: HashMap<(String, u64), crate::json_grammar::SharedMaskCache>,
        /// Piecewise prefill CUDA graphs keyed by `(chunk_bucket, ple_active, fuse_into_final_hc)`.
        pub(in crate::gpu_engine) prefill_graphs: HashMap<(usize, bool, bool), PiecewisePrefillGraph>,
        pub(in crate::gpu_engine) prefill_graph_warmed: HashSet<(usize, bool, bool)>,
        pub(in crate::gpu_engine) prefill_graph_failures: GraphCaptureFailureTracker<(usize, bool, bool)>,
        /// Dedicated non-blocking DMA stream + event for off-TTFT L3 vision embedding copies.
        pub(in crate::gpu_engine) vision_dma: Option<(CudaStream, CudaEvent)>,
        /// Background worker handles for async L3 vision embedding D2H + BF16 pack + store.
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
        pub(in crate::gpu_engine) hot_routed_arena: Option<HotRoutedArenaRuntime>,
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
        /// O(1) bitset (`VOCAB_SIZE / 32` u32s = 31 KiB) for target-aware `Dflash2ShortlistGuard`.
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
        /// Set when a preemptible single-stream decode yielded at a round boundary: where its
        /// committed state ends, for the move into a concurrent slot.
        pub(in crate::gpu_engine) single_yield: Option<LiveSingleYield>,
        /// The single-stream request's thinking budget (set per turn, `None` without one).
        pub(in crate::gpu_engine) single_think: Option<ThinkingBudgetTracker>,
        /// Stop flag of the single-stream job being prefilled or decoded. Checked between
        /// prefill chunks so a disconnected client cannot keep the GPU busy for the whole prompt.
        pub(in crate::gpu_engine) single_stop: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
        /// Thinking blocks the single-stream path closed on a thinking budget.
        pub(in crate::gpu_engine) single_thinking_closures: u64,
        /// True once greedy `T <= 0.0` `d_sample_f32` / `d_rng_u32` has been uploaded for this request.
        pub(in crate::gpu_engine) single_greedy_ctrl_uploaded: bool,
        /// Set to `Some(k)` when `dflash2_draft` launched asynchronously on GPU without CPU readback;
        /// consumed immediately by `pack_dflash2_verify_ctrl_v36_sm120` + verify graph.
        pub(in crate::gpu_engine) single_zero_sync_draft_k: Option<usize>,
        /// Auto-captured non-secret static system+tools prefix continuations (compute-skipping Auto-L1).
        pub(in crate::gpu_engine) static_prefix_cache: StaticPrefixStateCache<Arc<FrozenToolState>>,
        /// Unified 16-token-paged hybrid radix prefix cache (generic + multi-turn prefix reuse).
        pub(in crate::gpu_engine) unified_radix_cache: super::UnifiedPrefixRadixCache<Arc<FrozenToolState>>,
        /// Multi-tenant live typing draft pool so concurrent WebSocket sessions and interleaved
        /// `Generate` batches never erase an in-progress draft when `live_single_prefix` swaps.
        pub(in crate::gpu_engine) draft_resident_pool: super::DraftResidentPool<Arc<FrozenToolState>>,
        /// Prompt token length through which MTP KV cache is valid (`0` when MTP prefill skipped).
        pub(in crate::gpu_engine) mtp_kv_valid_len: usize,
        /// Strictly in-memory, ZDR-safe per-session n-gram/pattern drafter (never persisted).
        /// Shared RAM-only session pattern store (wired into `EngineSessionCaches` for explicit
        /// run deletion and periodic TTL expiry; never touched by ZDR or anonymous requests).
        pub(in crate::gpu_engine) session_patterns: Arc<Mutex<qwen4_cache::SessionPatternStore>>,
        /// Requests that skipped leading system+tools prefill via `static_prefix_cache`.
        pub(in crate::gpu_engine) static_prefix_hits: u64,
        /// Active resumable background chunked prefill cursor (Lever 3).
        pub(in crate::gpu_engine) bg_prefill: Option<BgPrefillCursor>,
        /// `QWEN4_SCRUB_VRAM_ON_RELEASE=1`: zero released slot / finished single-stream state
        /// for every request, not only ZDR ones.
        pub(in crate::gpu_engine) scrub_vram_on_release: bool,
        pub(in crate::gpu_engine) restore_pinned_buf: Option<PinnedHostBuffer>,
        pub(in crate::gpu_engine) decode_step_pinned: Option<PinnedHostBuffer>,
        pub(in crate::gpu_engine) engram_ngrams_pinned: Option<PinnedHostBuffer>,
        pub(in crate::gpu_engine) decode_out_pinned: Option<PinnedHostBuffer>,
        pub(in crate::gpu_engine) ssd_engram: Option<Arc<SsdEngramRuntime>>,
        /// Optional GPU-direct ATS Engram descriptor table (allocated only when
        /// `uses_host_page_tables && engram_cache_policy == RetainInHostRam && host_ram >= 96 GiB`).
        pub(in crate::gpu_engine) engram_ats_gpu: Option<EngramAtsGpuDesc>,
        /// Detected effective host RAM in bytes (for strict `>= 96 GiB` ATS guard).
        pub(in crate::gpu_engine) effective_host_ram_bytes: Option<u64>,
        /// Scratch buffer of packed `[B, 3]` normalized n-grams for GPU-direct ATS Engram gather.
        pub(in crate::gpu_engine) host_engram_ngrams: Vec<i32>,
        /// Device image embeddings, keyed by tenant scope + raw-image SHA-256 + grid.
        pub(in crate::gpu_engine) vision_cache: super::DeviceVisionCache<super::VisionDevBuf>,
        /// Pre-allocated GPU slab for zero-`cuMemAlloc`/`cuMemFree` vision embeddings.
        pub(in crate::gpu_engine) vision_slab: Option<(DeviceBuffer, Arc<Mutex<super::VisionSlabAllocator>>)>,
        /// Persistent ViT output scratch buffer grown geometrically (eliminates per-image frees).
        pub(in crate::gpu_engine) vit_out_scratch: Option<DeviceBuffer>,
        /// Zero-copy `PinnedMappedBuffer` + completion event for 1-launch KV/SSM transfers.
        pub(in crate::gpu_engine) kv_transfer_mapped: Option<PinnedMappedBuffer>,
        pub(in crate::gpu_engine) kv_transfer_done: Option<CudaEvent>,
        pub(in crate::gpu_engine) kv_transfer_in_flight: bool,
        /// Zero-copy `PinnedMappedBuffer` + packer + 16-frame ring slot (16 x 128 KiB = 2 MiB)
        /// for batched control/table H2D slices without host-GPU overwrite races across async launches.
        pub(in crate::gpu_engine) ctrl_mapped: Option<PinnedMappedBuffer>,
        pub(in crate::gpu_engine) ctrl_packer: super::MappedSlicePacker,
        pub(in crate::gpu_engine) ctrl_ring_slot: usize,
        /// Page-locked FP8 Engram upload staging (`scratch.max_b * HIDDEN_SIZE` bytes).
        pub(in crate::gpu_engine) host_engram_fp8_pinned: Option<PinnedHostBuffer>,
        /// Compact BF16 scratch for QSA indexer `pooled_k` snapshot pack/unpack.
        pub(in crate::gpu_engine) qsa_compact_scratch: Option<DeviceBuffer>,
        /// Background `PinnedHostBuffer` drop reaper (keeps `cuMemFreeHost` off the GPU worker).
        pub(in crate::gpu_engine) pinned_reaper: super::PinnedDropReaper,
        /// Active dynamic L2 persistence plan (`PinSsm` at C=1, `PinSharedPrefixKv` at C>=4).
        pub(in crate::gpu_engine) active_l2_pin: super::DynamicL2PinPlan,
        /// Host image store and the GPU-side run deletion queue (see [`RunScopedCacheHandles`]).
        pub(in crate::gpu_engine) run_scoped: super::RunScopedCacheHandles,
        pub(in crate::gpu_engine) tokenizer: Arc<Qwen4Tokenizer>,
        /// Pre-indexed vocabulary metadata for fast per-slot JSON Schema bitmask generation.
        pub(in crate::gpu_engine) grammar_vocab: Arc<crate::json_grammar::GrammarVocab>,
        /// Lazily allocated `[384, ceil(VOCAB_SIZE/32)]` u32 device bitmask for constrained decoding.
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
        /// Cumulative single-stream DFlash2 shortlist vs full-vocab round telemetry for `/debug/profile`.
        pub(in crate::gpu_engine) dflash2_shortlist_rounds_total: u64,
        pub(in crate::gpu_engine) dflash2_full_rounds_total: u64,
        /// Cumulative concurrent grammar bitmask wait telemetry (`h.wait()`) for `/debug/profile`.
        pub(in crate::gpu_engine) grammar_mask_wait_us_total: u64,
        pub(in crate::gpu_engine) grammar_mask_steps_total: u64,
        /// `[40, 256]` `u32` MoE routing histogram (V13 router), zeroed at the start of each turn.
        pub(in crate::gpu_engine) moe_hist: Option<UmaDeviceOrVmmBuffer>,
        /// 128 KiB `%globaltimer` round ring bound to `g_perence_trace_ring` at boot.
        pub(in crate::gpu_engine) gpu_trace: Option<GpuTraceRing>,
        pub(in crate::gpu_engine) expert_major_scratch: Option<ExpertMajorScratch>,
        pub(in crate::gpu_engine) moe_expert_major_env: Option<bool>,
        /// `QWEN4_V13_FUSED_STOCH_VERIFY=1` opt-in for the fused V13 stochastic reduce + verify.
        pub(in crate::gpu_engine) v13_fused_stoch_verify: bool,
        /// Shared with the background L2 saver thread; see [`BackgroundSessionSaver`].
        pub(in crate::gpu_engine) session_caches: Arc<Mutex<EngineSessionCaches>>,
        /// Deleted runs whose DFlash2 ring snapshots this worker must purge.
        pub(in crate::gpu_engine) draft_ring_purges: Arc<Dflash2RingPurgeQueue>,
        /// Run deletion fence shared with the HTTP task and caches.
        pub(in crate::gpu_engine) run_fence: Arc<qwen4_cache::RunDeletionFence>,
        /// Blind encrypted L2 checkpoints of `x-perence-cache-key` requests, shared with the
        /// HTTP task for run deletion and stats.
        pub(in crate::gpu_engine) blind_cache: SharedBlindCache,
        /// Bounded pool of in-flight L2 checkpoint saves (returns pinned capture buffers when done).
        pub(in crate::gpu_engine) session_saver: BackgroundSessionSaver<PinnedHostBuffer>,
        /// Reusable pool of pinned host capture buffers (up to `SESSION_SAVER_MAX_INFLIGHT + 1`)
        /// so back-to-back concurrent requests capture without blocking on an earlier save thread.
        pub(in crate::gpu_engine) capture_pinned_pool: Vec<PinnedHostBuffer>,
        pub(in crate::gpu_engine) trace_ring: crate::telemetry::TraceRingBuffer,
        pub(in crate::gpu_engine) nvml: crate::telemetry::NvmlPoller,
        pub(in crate::gpu_engine) concurrent: Option<ConcurrentBatching>,
        /// Pool telemetry captured when `run_concurrent_batch` takes `concurrent` for a batch.
        pub(in crate::gpu_engine) concurrent_telemetry_snapshot: Option<qwen4_cache::paged_slot_pool::PoolTelemetry>,
        /// `QWEN4_V14_MEGA_FUSION` (default on).
        pub(in crate::gpu_engine) v14_mega_fusion: bool,
        /// `QWEN4_V14_CHAINED_DRAFTS` (default on).
        pub(in crate::gpu_engine) v14_chained_drafts: bool,
        /// `QWEN4_CONCURRENT_GRAPHS` (default on).
        pub(in crate::gpu_engine) concurrent_graphs_env: bool,
        /// `QWEN4_CONCURRENT_SPEC_GRAPHS` (default on, needs CUDA graphs): captured verify
        /// graphs for concurrent speculative rounds.
        pub(in crate::gpu_engine) concurrent_spec_graphs_env: bool,
        /// FNV-1a of the `.q4bin` header, stamped into live-baked `.q4state` snapshots.
        pub(in crate::gpu_engine) weights_fingerprint: u64,
        /// DFlash2 drafter (`--dflash2-dir`), `None` keeps every V13 / V14.1 path unchanged.
        pub(in crate::gpu_engine) dflash2: Option<Dflash2Gpu>,
        /// `QWEN4_CUBLASLT_MIN_B` (default `16`, range `4..=64`).
        pub(in crate::gpu_engine) cublaslt_min_b: i32,
        /// 16-row `cuBLASLt` output pad, allocated only when `cublaslt_min_b < 16`.
        pub(in crate::gpu_engine) cublaslt_pad_y: Option<DeviceBuffer>,
        /// `QWEN4_V15_MOE` (default on).
        pub(in crate::gpu_engine) v15_moe: bool,
        /// `QWEN4_DFLASH2_SYNC_MTP` (default off).
        pub(in crate::gpu_engine) dflash2_sync_mtp: bool,
        /// `QWEN4_DFLASH2_SHORTLIST` (default on).
        pub(in crate::gpu_engine) dflash2_shortlist: bool,
        /// `QWEN4_V16_MOE_BF16_SLOT` (default on).
        pub(in crate::gpu_engine) v16_moe_bf16_slot: bool,
        /// `QWEN4_CUBLASLT_PROJS` (default off).
        pub(in crate::gpu_engine) cublaslt_projs: bool,
        /// `QWEN4_V17_TC` (default on).
        pub(in crate::gpu_engine) v17_tc: bool,
        /// `QWEN4_ADAPTIVE_B` (default on).
        pub(in crate::gpu_engine) adaptive_b: bool,
        /// The Engram shards sit on a network filesystem (FUSE / NFS), probed at boot.
        pub(in crate::gpu_engine) engram_on_network_fs: bool,
        /// `QWEN4_V17_TC_MIN_B` (default `5`).
        pub(in crate::gpu_engine) v17_tc_min_b: i32,
        /// `QWEN4_V18_TC` (default on).
        pub(in crate::gpu_engine) v18_tc: bool,
        /// `QWEN4_V18_LMHEAD_TC` (default off).
        pub(in crate::gpu_engine) v18_lmhead_tc: bool,
        /// `QWEN4_V19` (default on).
        pub(in crate::gpu_engine) v19: bool,
        /// `QWEN4_V19_GDN` (default off).
        pub(in crate::gpu_engine) v19_gdn: bool,
        /// `QWEN4_V20` (default on).
        pub(in crate::gpu_engine) v20: bool,
        /// `QWEN4_V20_ATTN_TC` (default on, off with `QWEN4_V20=0`).
        pub(in crate::gpu_engine) v20_attn_tc: bool,
        /// `QWEN4_V21` (default on).
        pub(in crate::gpu_engine) v21: bool,
        /// `QWEN4_V21_HC_FUSED` (default on, off with `QWEN4_V21=0`).
        pub(in crate::gpu_engine) v21_hc_fused: bool,
        /// `QWEN4_V21_DFLASH2` (default on, off with `QWEN4_V21=0`).
        pub(in crate::gpu_engine) v21_dflash2: bool,
        /// `QWEN4_V21_DFLASH2_CONV` (default off).
        pub(in crate::gpu_engine) v21_dflash2_conv: bool,
        /// `QWEN4_DFLASH2_INGEST_GRAPH` (default on).
        pub(in crate::gpu_engine) dflash2_ingest_graph: bool,
        /// Set to `true` once background Engram warmup has populated Linux RAM page cache.
        pub(in crate::gpu_engine) engram_warm_done: Arc<std::sync::atomic::AtomicBool>,
        /// In-RAM FP8 Engram rows (256 MiB), only on a network filesystem with `RetainInHostRam`.
        pub(in crate::gpu_engine) hot_engram_cache: Option<HotEngramFp8Cache>,
        /// Per-request DFlash2 verify-depth and shortlist pacing.
        pub(in crate::gpu_engine) dflash2_pacing: Dflash2Pacing,
        /// Concurrent speculative decode telemetry (`/debug/profile` `concurrent_spec`).
        pub(in crate::gpu_engine) concurrent_spec_stats: ConcurrentSpecStats,
        /// GPU timestamps bracketing every concurrent speculative round's verify forward,
        /// `lm_head` + stochastic verify and rollback (`SPEC_EV_*`).
        pub(in crate::gpu_engine) spec_stage_events: TimedEvents,
        /// The armed `QWEN4_PROFILE_VERIFY_LAYERS` profiler: profiles this round's concurrent
        /// verify forward per stage once, then drops to `None`.
        pub(in crate::gpu_engine) verify_layer_prof: Option<VerifyLayerProfiler>,
        /// `QWEN4_PROFILE_VERIFY_LAYERS` profiler waiting for its warmed round
        /// ([`VerifyProfileArm::fires`]), moved into `verify_layer_prof` when it fires.
        pub(in crate::gpu_engine) verify_layer_prof_pending: Option<(VerifyLayerProfiler, VerifyProfileArm)>,
        /// Concurrent speculative rounds run so far (the profiler's warm-up clock).
        pub(in crate::gpu_engine) spec_rounds_run: u64,
        /// `QWEN4_PROFILE_PREFILL_LAYERS=1`: per-layer GPU profile of large prefill chunks.
        pub(in crate::gpu_engine) prefill_layer_prof: Option<PrefillLayerProfiler>,
        /// Non-blocking stream + event that run a speculative round's Engram lookup upload while
        /// Layer 0 executes; `None` (creation failed) keeps the upload on the main stream.
        pub(in crate::gpu_engine) spec_engram_overlap: Option<(CudaStream, CudaEvent)>,
        /// Wave 3C (V26 / V27) switches, QSA indexer and counters.
        pub(in crate::gpu_engine) wave3c: Wave3cState,
        /// Reused token buffer of the concurrent verify's Engram n-gram windows.
        pub(in crate::gpu_engine) engram_window_tokens: Vec<i32>,
        /// `ssm_pool_dual` was pinned in the persisting L2 window at boot.
        pub(in crate::gpu_engine) ssm_l2_pinned_at_boot: bool,
        /// A single-stream persisting L2 window is currently set on the stream (released while
        /// concurrent batches run, see [`l2_persist_transition`]).
        pub(in crate::gpu_engine) l2_persist_active: bool,
        /// Reusable page-locked host staging buffer for pre-top-32 grammar vocab bitmasks.
        pub(in crate::gpu_engine) vocab_mask_pinned: Option<PinnedHostBuffer>,
        /// Active scheduling mode (`QWEN4_SCHED_MODE`: `wave9`, `plain`, `always-spec`, `ecu-adaptive`).
        pub(in crate::gpu_engine) sched_mode: crate::adaptive_ecu::SchedMode,
        /// Parametric Blackwell hardware cost model derived from `hardware_profile`.
        pub(in crate::gpu_engine) ecu_model: crate::adaptive_ecu::BlackwellCostModel,
        /// Online step-wall EWMA timers driving Schmitt-triggered speculative breakeven `e*(C)`.
        pub(in crate::gpu_engine) ecu_timers: crate::adaptive_ecu::OnlineStepTimers,
        /// Background 100 ms slow ECU supervisor publishing lock-free memory/thermal snapshots.
        pub(in crate::gpu_engine) ecu_supervisor: std::sync::Arc<crate::adaptive_ecu::EcuSupervisor>,
        /// Lock-free ECU transition and L2-window telemetry counters for `GET /debug/ecu`.
        pub(in crate::gpu_engine) ecu_telemetry: std::sync::Arc<crate::adaptive_ecu::EcuTelemetryAtomics>,
        /// Emitted concurrent tokens since the last host Engram page-cache trim.
        pub(in crate::gpu_engine) concurrent_engram_tokens_since_trim: usize,
        /// Rate-limiter for ECU pressure-triggered Engram trims (at most once every 10 s).
        pub(in crate::gpu_engine) last_ecu_engram_trim: Option<Instant>,
        /// Boot-resolved `QWEN4_V25_PLAIN_ATTN` toggle (avoids per-step env locks).
        pub(in crate::gpu_engine) v25_plain_attn_enabled: bool,
        /// Boot-resolved `QWEN4_BG_PREFILL_CHUNK` override (avoids per-tick env locks).
        pub(in crate::gpu_engine) bg_prefill_chunk_env: Option<usize>,
        /// Optional dual-stream Green Context SM-splitting runtime (RTX 5090 `40/130` & `72/98`),
        /// allocated only when `QWEN4_DUAL_STREAM_GREEN_CTX=1` on discrete Blackwell GPUs (`>= 120` SMs).
        pub(in crate::gpu_engine) dual_stream_green_ctx: Option<DualStreamGreenCtxRuntime>,
        /// Last published lock-free live SHM telemetry snapshot for 5 Hz PerenceUI streaming.
        pub(in crate::gpu_engine) live_shm_state: super::LiveEngineShmSnapshot,
    }
}

#[cfg(feature = "cuda")]
pub use engine_struct::LiveQwen4Engine;

#[cfg(test)]
mod tests;
