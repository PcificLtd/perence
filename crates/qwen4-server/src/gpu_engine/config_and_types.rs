use std::path::PathBuf;

use qwen4_core::{HardwareProfile, KvCacheDType};
use qwen4_weights::{EngramCachePolicy, FlatLoadMode, FlatLoadOptions, FlatStreamOptions};

use crate::qwen4_sampler::SamplingParams;
use crate::qwen4_vision::PreprocessedImage;
use crate::tool_routing::{JsonSchemaLookahead, RequestToolHint};
use super::scheduler::*;
use super::prefix_and_caches::*;
use super::spec_and_grammar::*;
use super::green_ctx_and_l2::*;
#[cfg(feature = "cuda")]
use super::qsa::*;

/// Maximum decode / speculative verification batch size supported by V7 kernels and CUDA Graphs.
pub const MAX_DECODE_BATCH: usize = 8;
/// Maximum speculative draft tokens verified in one step (`verify_b = 1 + MAX_VERIFY_DRAFTS = 8`).
pub const MAX_VERIFY_DRAFTS: usize = MAX_DECODE_BATCH - 1;
/// V9 170-SM uniform shortlist Top-K grid size (zero wave-2 idle SMs on RTX 5090!).
pub const V9_LMHEAD_TOPK_PARTIALS: i32 = 170;
/// V12 3x-occupancy full-vocab `lm_head` Top-K grid size (`3 * 170 = 510` = 3 blocks/SM = 24 warps/SM on RTX 5090!).
pub const V12_FULL_LMHEAD_TOPK_PARTIALS: i32 = 510;
/// V9 `lm_head` + shortlist Top-K block size (8 warps/block = 1,360 warps across 170 SMs).
pub const V9_LMHEAD_TOPK_BLOCK_THREADS: u32 = 256;
/// V10 32K (35.2 MiB) L2-resident draft shortlist size: recovers missed mid-frequency English/domain
/// BPE tokens now that streaming `ld.global.cs` MoE stops thrashing RTX 5090's 96 MiB L2 cache.
pub const V10_SHORTLIST_MAX_TOKENS: usize = crate::qwen4_tokenizer::EXTENDED_SHORTLIST_MAX_TOKENS;
/// V9 single-allocation pinned DMA ring slots (`12 * 16 MiB = 192 MiB`) for dual-CE `.q4bin` load.
pub const V9_DMA_RING_SLOTS: usize = 12;
/// V9 per-slot pinned DMA ring chunk size (`16 MiB`).
pub const V9_DMA_RING_SLOT_BYTES: usize = 16 * 1024 * 1024;
/// Default VRAM budget (`512 MiB`) for the multi-tool `.q4state` GPU residency bank.
#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) const DEFAULT_VRAM_TOOL_BANK_BYTES: usize = 512 * 1024 * 1024;

/// V9 balanced grid width for `fused_router_and_shared_gate_up_v7_sm120` (`2` router rows/block +
/// `4` shared rows/block -> `128 + ceil(N_sh / 4) = 256` for `N_sh = 512`).
#[inline]
pub fn v9_router_shared_grid_x(n_sh: i32) -> u32 {
    128 + (n_sh.max(0) as u32).div_ceil(4)
}

/// V10 exact 170-SM (1.00-wave) grid width for `fused_top8_and_shared_down_v7_sm120`
/// (`b` router blocks + `170 - b` shared-down blocks = `170` total blocks, zero Wave-2 cliff!).
#[inline]
pub fn v9_top8_shared_down_grid_x(_b: i32) -> u32 {
    170
}

/// Dynamic SM-scaled grid width for `fused_top8_and_shared_down_v7_sm120` (`188` on PRO 6000,
/// `170` on RTX 5090, `48` on GB10; clamped `>= 16`).
#[inline]
pub fn v9_top8_shared_down_grid_x_for_sm(sm_count: usize) -> u32 {
    SmGridConfig::for_sm_count(sm_count).top8_shared_down_grid_x
}

/// SM-count-derived Stage-1 `lm_head` partial counts and MoE prelude grid width. Every Stage-1
/// launch and its Stage-2 reduce / host readback read the same instance, so the partial counts
/// always match. At 170 SMs (RTX 5090) every field equals the legacy fixed constants.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub struct SmGridConfig {
    pub sm_count: usize,
    /// Full-vocab `lm_head` Top-K partials (3 blocks/SM, `<= 1024` for the Stage-2 reduces).
    pub full_lmhead_partials: i32,
    /// V9 / V16 / V18 shortlist partials (1 block/SM, `<= 256` for the O(1) cursor merge).
    pub shortlist_v16_partials: i32,
    /// V21 fast shortlist partials (2 blocks/SM, `<= 1024`).
    pub shortlist_v21_partials: i32,
    /// `fused_top8_and_shared_down_v7_sm120` grid (1 block/SM, `>= 16` so shared-down blocks
    /// remain after the `B` router blocks).
    pub top8_shared_down_grid_x: u32,
}

impl SmGridConfig {
    pub fn for_sm_count(sm_count: usize) -> Self {
        let sm = sm_count.max(1);
        Self {
            sm_count,
            full_lmhead_partials: (3 * sm).clamp(1, 1024) as i32,
            shortlist_v16_partials: sm.clamp(1, 256) as i32,
            shortlist_v21_partials: (2 * sm).clamp(1, 1024) as i32,
            top8_shared_down_grid_x: sm.max(16) as u32,
        }
    }

    /// Stage-1 partials per row the DFlash2 shortlist `lm_head` writes (V21 fast vs V16 / V18).
    pub fn dflash2_shortlist_stage1_partials(&self, v21_shortlist: bool) -> i32 {
        if v21_shortlist {
            self.shortlist_v21_partials
        } else {
            self.shortlist_v16_partials
        }
    }
}

/// Total bytes for the V10 contiguous 60 MiB dual-bank L2-pinned GDN SSM pool (`2 * 30 MiB`).
#[inline]
pub fn v10_ssm_dual_pool_total_bytes(num_linear_layers: usize, ssm_layer_bytes: usize) -> usize {
    2 * num_linear_layers * ssm_layer_bytes
}

/// Returns `(byte_offset, bank_bytes)` for bank `0` or `1` inside `ssm_pool_dual`.
#[inline]
pub fn v10_ssm_dual_bank_span(
    bank: usize,
    num_linear_layers: usize,
    ssm_layer_bytes: usize,
) -> (usize, usize) {
    let bank_bytes = num_linear_layers * ssm_layer_bytes;
    ((bank & 1) * bank_bytes, bank_bytes)
}

/// Computes `(slot_stride, ring_slots)` for the V9 single-allocation pinned DMA ring.
///
/// Sequential network streaming (`stream_flat_payload_sequential_pipelined`) allocates exactly
/// [`qwen4_weights::NetworkRingPlan::ring_slots`] staging slots (12 by default) of
/// `NetworkRingPlan::chunk_bytes` even though `stream_opts.threads == 1`, so the ring follows that
/// plan; parallel NVMe streaming uses up to `V9_DMA_RING_SLOTS` (`12`) 16 MiB slots (`192 MiB`).
#[inline]
pub fn v9_pinned_dma_ring_plan(
    data_len: usize,
    stream_opts: &qwen4_weights::FlatStreamOptions,
) -> (usize, usize) {
    let network_plan = stream_opts
        .sequential_read
        .then(|| qwen4_weights::NetworkRingPlan::resolve(data_len, stream_opts));
    let eff_chunk = match network_plan {
        Some(plan) => plan.chunk_bytes.max(4096).div_ceil(4096) * 4096,
        None => stream_opts
            .chunk_bytes
            .max(V9_DMA_RING_SLOT_BYTES)
            .div_ceil(4096)
            * 4096,
    };
    let slot_stride = data_len.min(eff_chunk).max(4096).div_ceil(4096) * 4096;
    let ring_slots = match network_plan {
        Some(plan) => plan.ring_slots.max(1),
        None => data_len
            .div_ceil(eff_chunk)
            .min(stream_opts.threads.clamp(1, V9_DMA_RING_SLOTS))
            .max(1),
    };
    (slot_stride, ring_slots)
}

/// Ping-pong `S_A / S_B` SSM bank transition decision after a decode or speculative verify step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SsmBankTransition {
    /// `None` on full accept (`0` bytes copied, `0.00 us` bank flip) or `B = 1` in-place decode;
    /// `Some(adv)` on partial accept (`1 <= adv < verify_b`) to run `gdn_replay_all30_sm120`.
    pub replay_steps: Option<usize>,
    /// Active SSM bank (`0` = `ssm_pool_a`, `1` = `ssm_pool_b`) after this step completes.
    pub next_bank: usize,
}

/// Computes the V9 ping-pong SSM bank action after verifying `verify_b` tokens and advancing by `adv`.
#[inline]
pub fn decide_ssm_bank_transition(
    active_bank: usize,
    adv: usize,
    verify_b: usize,
) -> SsmBankTransition {
    if verify_b <= 1 {
        SsmBankTransition {
            replay_steps: None,
            next_bank: active_bank & 1,
        }
    } else if adv >= verify_b {
        SsmBankTransition {
            replay_steps: None,
            next_bank: (active_bank ^ 1) & 1,
        }
    } else {
        SsmBankTransition {
            replay_steps: Some(adv),
            next_bank: (active_bank ^ 1) & 1,
        }
    }
}

/// V9 W4A16 mixed-precision TC grouped MoE prefill dispatch predicate (`B > 8` on `sm_120a`).
#[inline]
pub fn should_use_v9_moe_tc_prefill(use_sm120: bool, b: i32, has_kernels: bool) -> bool {
    use_sm120 && b > MAX_DECODE_BATCH as i32 && has_kernels
}

/// V9 2D parallel causal GDN conv1d prefill dispatch predicate (`B >= 4` on `sm_120a`).
#[inline]
pub fn should_use_v9_gdn_conv_2d(use_sm120: bool, b: i32, has_kernels: bool) -> bool {
    use_sm120 && b >= 4 && has_kernels
}

/// V9 chunkwise parallel WY GDN prefill dispatch predicate (`B >= 8` on `sm_120a`, excluding
/// speculative verify batches that must record ping-pong replay logs).
#[inline]
pub fn should_use_v9_gdn_wy_prefill(
    use_sm120: bool,
    b: i32,
    has_ckpt: bool,
    has_kernels: bool,
) -> bool {
    use_sm120 && b >= 8 && !has_ckpt && has_kernels
}

/// V9 BF16 Tensor Core FlashAttention-2 prefill dispatch predicate for 10L QSA (`B >= 8` on `sm_120a`).
#[inline]
pub fn should_use_v9_full_attn_tc_prefill(use_sm120: bool, b: i32, has_kernels: bool) -> bool {
    use_sm120 && b >= 8 && has_kernels
}

/// V9 3-stage parallel Layer-1 PLE prefill dispatch predicate (`B >= 4` on `sm_120a`).
#[inline]
pub fn should_use_v9_ple_prefill(use_sm120: bool, b: i32, has_kernels: bool) -> bool {
    use_sm120 && b >= 4 && has_kernels
}

/// Per-request prefill latency breakdown (stored in microseconds so [`DecodeStats`] stays `Copy`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PrefillBreakdown {
    pub vision_us: u64,
    pub restore_us: u64,
    pub prefill_us: u64,
    pub tok0_us: u64,
}

impl PrefillBreakdown {
    pub fn to_json(&self) -> serde_json::Value {
        serde_json::json!({
            "vision_ms": self.vision_us as f64 / 1000.0,
            "restore_ms": self.restore_us as f64 / 1000.0,
            "prefill_ms": self.prefill_us as f64 / 1000.0,
            "tok0_ms": self.tok0_us as f64 / 1000.0,
        })
    }
}

/// Per-request V9/V10 decode telemetry counters exposed via `X-Perence-Decode-Stats`,
/// SSE `usage.decode_stats`, and `GET /debug/profile` (`last_request`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DecodeStats {
    pub decode_rounds: usize,
    pub total_emitted: usize,
    pub verify_us: u64,
    pub engram_us: u64,
    pub mtp_us: u64,
    pub restore_us: u64,
    pub host_us: u64,
    pub json_draft_tokens: usize,
    pub ngram_draft_tokens: usize,
    pub suffix_draft_tokens: usize,
    pub mtp_skip_rounds: usize,
    /// Rounds whose drafts came from the DFlash2 draft graph.
    pub dflash2_rounds: usize,
    /// DFlash2 rounds that used the 32K/49K L2-resident shortlist `lm_head`.
    pub dflash2_shortlist_rounds: usize,
    /// DFlash2 rounds that fell back to the full 248K vocab `lm_head`.
    pub dflash2_full_rounds: usize,
    /// Draft tokens the DFlash2 graph proposed (sum over its rounds).
    pub dflash2_draft_tokens: usize,
    /// Host wall time of DFlash2 context ingest + draft graph + draft readback.
    pub dflash2_us: u64,
    /// Histogram of verify rounds at each `verify_b = 1..=8` (index `verify_b - 1`).
    pub batch_hist: [u32; MAX_DECODE_BATCH],
    pub prefill_breakdown: PrefillBreakdown,
}

impl DecodeStats {
    /// Records one verification round of batch size `verify_b` (`1..=MAX_DECODE_BATCH`).
    #[inline]
    pub fn record_verify_batch(&mut self, verify_b: usize) {
        if let Some(slot) = verify_b
            .checked_sub(1)
            .and_then(|i| self.batch_hist.get_mut(i))
        {
            *slot = slot.saturating_add(1);
        }
    }

    /// Formats the compact `X-Perence-Decode-Stats` HTTP header value.
    pub fn format_header_value(&self) -> String {
        let avg_emit = if self.decode_rounds > 0 {
            self.total_emitted as f64 / self.decode_rounds as f64
        } else {
            0.0
        };
        let h = &self.batch_hist;
        let pf = &self.prefill_breakdown;
        // Only requests that ran DFlash2 rounds print its time, so others keep the pre-V22 header.
        let dflash2 = if self.dflash2_rounds > 0 || self.dflash2_us > 0 {
            format!("dflash2_ms={:.1},", self.dflash2_us as f64 / 1000.0)
        } else {
            String::new()
        };
        format!(
            "rounds={},emitted={},avg_emit={avg_emit:.2},verify_ms={:.1},engram_ms={:.1},mtp_ms={:.1},{dflash2}restore_ms={:.1},host_ms={:.1},json_drafts={},ngram_drafts={},suffix_drafts={},skips={},b_hist={}/{}/{}/{}/{}/{}/{}/{},pf_vision_ms={:.1},pf_restore_ms={:.1},pf_ms={:.1},pf_tok0_ms={:.1}",
            self.decode_rounds,
            self.total_emitted,
            self.verify_us as f64 / 1000.0,
            self.engram_us as f64 / 1000.0,
            self.mtp_us as f64 / 1000.0,
            self.restore_us as f64 / 1000.0,
            self.host_us as f64 / 1000.0,
            self.json_draft_tokens,
            self.ngram_draft_tokens,
            self.suffix_draft_tokens,
            self.mtp_skip_rounds,
            h[0],
            h[1],
            h[2],
            h[3],
            h[4],
            h[5],
            h[6],
            h[7],
            pf.vision_us as f64 / 1000.0,
            pf.restore_us as f64 / 1000.0,
            pf.prefill_us as f64 / 1000.0,
            pf.tok0_us as f64 / 1000.0,
        )
    }

    /// Serializes full decode and prefill telemetry for `GET /debug/profile`.
    pub fn to_json(&self) -> serde_json::Value {
        let avg_emit = if self.decode_rounds > 0 {
            self.total_emitted as f64 / self.decode_rounds as f64
        } else {
            0.0
        };
        serde_json::json!({
            "decode_rounds": self.decode_rounds,
            "total_emitted": self.total_emitted,
            "avg_emit": avg_emit,
            "verify_ms": self.verify_us as f64 / 1000.0,
            "engram_ms": self.engram_us as f64 / 1000.0,
            "mtp_ms": self.mtp_us as f64 / 1000.0,
            "restore_ms": self.restore_us as f64 / 1000.0,
            "host_ms": self.host_us as f64 / 1000.0,
            "json_draft_tokens": self.json_draft_tokens,
            "ngram_draft_tokens": self.ngram_draft_tokens,
            "suffix_draft_tokens": self.suffix_draft_tokens,
            "mtp_skip_rounds": self.mtp_skip_rounds,
            "dflash2_rounds": self.dflash2_rounds,
            "dflash2_shortlist_rounds": self.dflash2_shortlist_rounds,
            "dflash2_full_rounds": self.dflash2_full_rounds,
            "dflash2_draft_tokens": self.dflash2_draft_tokens,
            "dflash2_us": self.dflash2_us,
            "batch_hist": self.batch_hist,
            "prefill_breakdown": self.prefill_breakdown.to_json(),
            "header_value": self.format_header_value(),
        })
    }
}

/// Presence flags for V9/V10 Blackwell `sm_120a` decode and Tensor Core prefill kernels.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize)]
pub struct V10KernelsLoaded {
    pub small_n_b2: bool,
    pub lmhead_topk_b2: bool,
    pub mtp_fc_add_hc_b1: bool,
    pub moe_tc_prefill: bool,
    pub gdn_wy_prefill: bool,
    pub full_attn_tc_prefill: bool,
    pub ple_2d_prefill: bool,
}

/// Presence flags for V11 Blackwell `sm_120a` `B = 3..=4` kernels.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize)]
pub struct V11KernelsLoaded {
    pub small_n_b4: bool,
    pub lmhead_topk_b4: bool,
}

/// One-time engine cold-boot timings and runtime capabilities recorded in [`LiveQwen4Engine::load`].
#[derive(Debug, Clone, Default)]
pub struct BootStats {
    pub load_mode_requested: String,
    pub load_mode_resolved: String,
    pub q4bin_load_ms: f64,
    pub q4bin_gb_s: f64,
    pub o_direct: bool,
    pub sequential_read: bool,
    pub tokenizer_ms: f64,
    pub engram_open_ms: f64,
    pub state_bank_preload_ms: f64,
    pub cublas_init_ms: f64,
    pub vision_bind_ms: f64,
    pub total_boot_ms: f64,
    pub use_pdl: bool,
    pub pin_ssm_l2_mb: f64,
    pub using_v9_pure_bf16_vit: bool,
    pub v10_kernels_loaded: V10KernelsLoaded,
    pub v11_kernels_loaded: V11KernelsLoaded,
    pub v13_kernels_loaded: V13KernelsLoaded,
    pub v14_kernels_loaded: V14KernelsLoaded,
    pub v15_kernels_loaded: V15KernelsLoaded,
    pub v16_kernels_loaded: V16KernelsLoaded,
    /// `true` when the DFlash2 linears run in FP8 E4M3 (`QWEN4_DFLASH2_FP8` + V16 GEMV).
    pub dflash2_fp8: bool,
    /// `QWEN4_CUBLASLT_MIN_B`.
    pub cublaslt_min_b: i32,
    /// `QWEN4_CUBLASLT_PROJS`.
    pub cublaslt_projs: bool,
    /// `true` when `--dflash2-dir` loaded the DFlash2 drafter onto the GPU.
    pub dflash2_loaded: bool,
    /// DFlash2 critical-path GPU upload + state allocation time (ms).
    pub dflash2_load_ms: f64,
    /// DFlash2 host-side read + quantization time (ms), overlapped with `.q4bin` streaming.
    pub dflash2_prepare_ms: f64,
    /// `true` when DFlash2 loaded directly from the pre-packed `dflash2_fp8.q4bin` cache.
    pub dflash2_fp8_cache_hit: bool,
    /// `statfs` probe of the `.q4bin` filesystem (magic, name, resolved load mode).
    pub fs_probe: String,
    /// Minimum non-zero `%globaltimer` step measured at boot (ns).
    pub globaltimer_resolution_ns: Option<f64>,
    /// Why the SSM L2 persisting window could not be set (then `pin_ssm_l2_mb == 0.0`).
    pub l2_pin_error: Option<String>,
}

impl BootStats {
    /// Serializes boot telemetry together with live background Engram warmup status.
    pub fn to_json(&self, engram_warm: Option<(f64, f64)>) -> serde_json::Value {
        serde_json::json!({
            "load_mode_requested": self.load_mode_requested,
            "load_mode_resolved": self.load_mode_resolved,
            "q4bin_load_ms": self.q4bin_load_ms,
            "q4bin_gb_s": self.q4bin_gb_s,
            "o_direct": self.o_direct,
            "sequential_read": self.sequential_read,
            "tokenizer_ms": self.tokenizer_ms,
            "engram_open_ms": self.engram_open_ms,
            "engram_warm_done": engram_warm.is_some(),
            "engram_warm_ms": engram_warm.map(|(ms, _)| ms),
            "engram_warm_gb_s": engram_warm.map(|(_, gbs)| gbs),
            "state_bank_preload_ms": self.state_bank_preload_ms,
            "cublas_init_ms": self.cublas_init_ms,
            "vision_bind_ms": self.vision_bind_ms,
            "total_boot_ms": self.total_boot_ms,
            "use_pdl": self.use_pdl,
            "pin_ssm_l2_mb": self.pin_ssm_l2_mb,
            "using_v9_pure_bf16_vit": self.using_v9_pure_bf16_vit,
            "v10_kernels_loaded": self.v10_kernels_loaded,
            "v11_kernels_loaded": self.v11_kernels_loaded,
            "v13_kernels_loaded": self.v13_kernels_loaded,
            "v14_kernels_loaded": self.v14_kernels_loaded,
            "v15_kernels_loaded": self.v15_kernels_loaded,
            "v16_kernels_loaded": self.v16_kernels_loaded,
            "dflash2_fp8": self.dflash2_fp8,
            "cublaslt_min_b": self.cublaslt_min_b,
            "cublaslt_projs": self.cublaslt_projs,
            "dflash2_loaded": self.dflash2_loaded,
            "dflash2_load_ms": self.dflash2_load_ms,
            "dflash2_prepare_ms": self.dflash2_prepare_ms,
            "dflash2_fp8_cache_hit": self.dflash2_fp8_cache_hit,
            "fs_probe": self.fs_probe,
            "globaltimer_resolution_ns": self.globaltimer_resolution_ns,
            "l2_pin_error": self.l2_pin_error,
        })
    }
}

/// Configuration for initializing [`LiveQwen4Engine`].
#[derive(Debug, Clone)]
pub struct LiveEngineConfig {
    pub checkpoint_dir: PathBuf,
    pub cache_image: Option<PathBuf>,
    pub cubin_path: PathBuf,
    /// `true` when the user explicitly passed `--cubin` / `CUBIN_PATH` so live SM probing does not
    /// override their chosen binary.
    pub cubin_path_explicit: bool,
    /// `"nvfp4-dense"` | `"fp8-dense"` | `"stock"`.
    pub precision: String,
    /// `"direct"` (NVMe `O_DIRECT`) | `"warm"` (OS page cache) | `"network"` (MooseFS sequential).
    pub load_mode: String,
    pub enable_mtp: bool,
    /// Number of speculative MTP draft tokens per verification step (`0`, `1`, `2`, or `3`).
    pub mtp_steps: usize,
    pub enable_ssd_engram: bool,
    pub enable_vision: bool,
    /// Maximum sequence length for KV caches across all 10 full-attention layers.
    pub max_seq_len: usize,
    /// Maximum pixel budget per image passed to the Qwen3-VL preprocessor.
    pub max_image_pixels: u64,
    /// Optional override for KV cache precision (`None` selects `profile.default_kv_dtype`:
    /// `FP8E4M3` on all Blackwell GPUs; `BF16` opt-in).
    pub kv_cache_dtype: Option<KvCacheDType>,
    /// Optional NVFP4 quantization for `lm_head.weight` (cuts per-token traffic by ~223 MB).
    pub nvfp4_lm_head: bool,
    /// When `true`, skips the post-load CPU checksum scan (`FlatLoadOptions::fast_serverless()`).
    pub skip_checksum: bool,
    /// Optional override for CUDA Graph decode replay (`None` selects `profile.use_cuda_graphs`).
    pub use_cuda_graphs: Option<bool>,
    /// Optional directory containing pre-baked `.q4state` frozen tool state snapshots.
    pub state_dir: Option<PathBuf>,
    /// Optional override for prefill chunk size (`None` selects `profile.default_prefill_chunk`:
    /// `2048` on GB10, RTX 5090, and RTX PRO 6000; `1024` on discrete GPUs < 28 GiB; `256` on smaller cards).
    pub max_prefill_chunk: Option<usize>,
    /// Enable 100%-lossless JSON schema structural lookahead when MTP is active (default `true`).
    pub enable_json_lookahead: bool,
    /// Store optional `128 x 4` swizzled NVFP4 scale factors in `.q4bin` for `cuBLASLt` FP4
    /// Tensor Core prefill.
    pub swizzle_nvfp4_scales: bool,
    /// Optional DFlash2 drafter checkpoint directory (`config.json` + `model.safetensors`).
    /// `None` keeps every V13 / V14.1 decode path unchanged.
    pub dflash2_dir: Option<PathBuf>,
    /// When `true`, `LiveQwen4Engine::load` replaces `max_seq_len` with
    /// [`vram_capacity_defaults`] of the card's total VRAM (128K on >= 48 GiB, else 64K).
    pub max_seq_len_auto: bool,
    /// Power and thermal scheduling mode (`Full`, `Auto`, or `Eco`).
    pub power_mode: crate::adaptive_ecu::PowerMode,
}

impl Default for LiveEngineConfig {
    fn default() -> Self {
        Self {
            checkpoint_dir: PathBuf::from("./models/Qwen4-35B-A3B-NVFP4"),
            cache_image: None,
            cubin_path: PathBuf::from("target/qwen4_sm121a.cubin"),
            cubin_path_explicit: false,
            precision: "nvfp4-dense".to_string(),
            load_mode: "auto".to_string(),
            enable_mtp: false,
            mtp_steps: 0,
            enable_ssd_engram: true,
            enable_vision: true,
            max_seq_len: 65_536,
            max_image_pixels: 1_048_576,
            kv_cache_dtype: None,
            nvfp4_lm_head: false,
            skip_checksum: false,
            use_cuda_graphs: None,
            state_dir: None,
            max_prefill_chunk: None,
            enable_json_lookahead: true,
            swizzle_nvfp4_scales: false,
            dflash2_dir: None,
            max_seq_len_auto: false,
            power_mode: crate::adaptive_ecu::PowerMode::default(),
        }
    }
}

/// Effective hardware-adapted runtime settings resolved from [`LiveEngineConfig`] + [`HardwareProfile`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedEngineSettings {
    pub kv_cache_dtype: KvCacheDType,
    pub use_cuda_graphs: bool,
    pub flat_load_options: FlatLoadOptions,
    pub flat_stream_options: FlatStreamOptions,
    pub engram_cache_policy: EngramCachePolicy,
    pub pin_ssm_in_l2: bool,
    pub json_lookahead_active: bool,
}

/// Uses V34 pack-4 paged verify attention only when `k_rows >= 8` (`quads >= 2`); at `K = 4`,
/// V25 pack-2 launches `2x` more CTAs on GB10's 48 SMs and is `1.62x` faster (`0.249` vs `0.403 ms`).
#[inline]
pub fn should_use_v34_paged_verify_pack4(k_rows: i32, has_kernel: bool) -> bool {
    has_kernel && k_rows >= 8
}

/// Column tiles (`gridDim.y`) for `gdn_replay_all30_multi_slot_v25_sm120`.
/// Keeps 16 tiles (`2 KiB` SMEM, 8 CTAs/SM -> `642 us` on GB10 vs `965 us` at `gridDim.y = 8`).
#[inline]
pub const fn concurrent_gdn_replay_col_tiles() -> u32 {
    16
}

#[cfg(target_os = "linux")]
pub(in crate::gpu_engine) fn detect_host_ram_bytes() -> Option<u64> {
    let raw = std::fs::read_to_string("/proc/meminfo").ok()?;
    for line in raw.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
            return kb.checked_mul(1024);
        }
    }
    None
}

#[cfg(target_os = "macos")]
pub(in crate::gpu_engine) fn detect_host_ram_bytes() -> Option<u64> {
    let out = std::process::Command::new("sysctl")
        .args(["-n", "hw.memsize"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    std::str::from_utf8(&out.stdout).ok()?.trim().parse::<u64>().ok()
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
pub(in crate::gpu_engine) fn detect_host_ram_bytes() -> Option<u64> {
    None
}

impl LiveEngineConfig {
    /// Resolves optional config overrides against a detected [`HardwareProfile`].
    pub fn resolve_runtime_settings(&self, profile: &HardwareProfile) -> ResolvedEngineSettings {
        let mode = FlatLoadMode::parse_mode(&self.load_mode).unwrap_or(FlatLoadMode::Auto);
        let flat_stream_options = FlatStreamOptions::for_mode(mode, !self.skip_checksum);
        let use_o_direct = flat_stream_options.use_o_direct;
        let flat_load_options = if self.skip_checksum && use_o_direct {
            FlatLoadOptions::fast_serverless()
        } else {
            FlatLoadOptions {
                threads: flat_stream_options.threads,
                use_o_direct,
                verify_checksum: flat_stream_options.verify_checksum,
            }
        };
        let host_ram = if profile.unified_memory {
            effective_host_ram_for_engram(
                detect_host_ram_bytes(),
                crate::adaptive_ecu::read_own_cgroup_v2_available_bytes().map(|v| v as u64),
            )
        } else {
            detect_host_ram_bytes()
        };
        ResolvedEngineSettings {
            kv_cache_dtype: self.kv_cache_dtype.unwrap_or(profile.default_kv_dtype),
            use_cuda_graphs: self.use_cuda_graphs.unwrap_or(profile.use_cuda_graphs),
            flat_load_options,
            flat_stream_options,
            engram_cache_policy: resolve_engram_cache_policy(profile, host_ram),
            pin_ssm_in_l2: profile.pin_ssm_in_l2,
            json_lookahead_active: self.enable_json_lookahead
                && self.enable_mtp
                && self.mtp_steps > 0,
        }
    }
}

/// Returns `(kv_data_bytes, kv_scale_bytes)` for one full-attention layer (`2` KV heads x `256`
/// head_dim) spanning `seq_len` tokens.
pub fn kv_layer_data_and_scale_bytes(seq_len: usize, kv_dtype: KvCacheDType) -> (usize, usize) {
    let data_bytes = seq_len * 512 * kv_dtype.bytes_per_element();
    let scale_bytes = match kv_dtype {
        KvCacheDType::BF16 => 0,
        KvCacheDType::FP8E4M3 => seq_len * 2 * 4,
    };
    (data_bytes, scale_bytes)
}

/// Total packed byte count stored per full-attention layer (`K` or `V`) inside a `.q4state` snapshot.
pub fn kv_layer_snapshot_bytes(seq_len: usize, kv_dtype: KvCacheDType) -> usize {
    let (data, scales) = kv_layer_data_and_scale_bytes(seq_len, kv_dtype);
    data + scales
}

/// Ordered `.cubin` filenames to probe for live compute capability `(sm_major, sm_minor)`.
/// Always prefers the architecture-accelerated `sm_{maj}{min}a.cubin` first (e.g., `sm_121a` on
/// DGX Spark GB10 or `sm_120a` on RTX 5090 / PRO 6000) so V7..V33 kernels are never silently
/// dropped by probing an older `sm_120.cubin` first.
pub fn candidate_cubin_names(sm_major: u32, sm_minor: u32) -> Vec<String> {
    let mut names = Vec::with_capacity(6);
    let mut push_unique = |name: String| {
        if !names.contains(&name) {
            names.push(name);
        }
    };
    if sm_major >= 9 {
        push_unique(format!("qwen4_sm{sm_major}{sm_minor}a.cubin"));
    }
    push_unique(format!("qwen4_sm{sm_major}{sm_minor}.cubin"));
    for fallback in [
        "qwen4_sm121a.cubin",
        "qwen4_sm121.cubin",
        "qwen4_sm120a.cubin",
        "qwen4_sm120.cubin",
    ] {
        push_unique(fallback.to_string());
    }
    names
}

/// Resolves the best `.cubin` path for live `(sm_major, sm_minor)` using `exists` predicate.
/// When `explicit` is `true`, returns `configured` unchanged.
pub fn resolve_cubin_path_for_sm_with<F>(
    configured: &std::path::Path,
    explicit: bool,
    sm_major: u32,
    sm_minor: u32,
    exe_dir: Option<&std::path::Path>,
    mut exists: F,
) -> PathBuf
where
    F: FnMut(&std::path::Path) -> bool,
{
    if explicit {
        return configured.to_path_buf();
    }
    let names = candidate_cubin_names(sm_major, sm_minor);
    for name in &names {
        let local = PathBuf::from("target").join(name);
        if exists(&local) {
            return local;
        }
    }
    if let Some(dir) = exe_dir {
        for name in &names {
            let beside = dir.join(name);
            if exists(&beside) {
                return beside;
            }
        }
    }
    if exists(configured) {
        return configured.to_path_buf();
    }
    PathBuf::from("target").join(&names[0])
}

/// Resolves the live `.cubin` path on disk for `(sm_major, sm_minor)`.
pub fn resolve_cubin_path_for_sm(
    configured: &std::path::Path,
    explicit: bool,
    sm_major: u32,
    sm_minor: u32,
) -> PathBuf {
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(PathBuf::from));
    resolve_cubin_path_for_sm_with(
        configured,
        explicit,
        sm_major,
        sm_minor,
        exe_dir.as_deref(),
        |p| p.exists(),
    )
}

/// Returns a loud diagnostic warning when BF16 KV cache on Blackwell (`sm_120`/`sm_121`) would
/// silently disable continuous batching (`max_concurrent_slots = 1`), CUDA decode graphs, and
/// FP8 Tensor Core QSA attention.
pub fn bf16_kv_degradation_warning(
    kv_dtype: KvCacheDType,
    profile: &HardwareProfile,
) -> Option<String> {
    if kv_dtype == KvCacheDType::BF16 && profile.target_arch.starts_with("sm_12") {
        Some(format!(
            "BF16 KV cache on {} disables continuous batching (max_concurrent_slots=1), CUDA decode graphs, and FP8 Tensor Core QSA attention; pass `--kv-dtype fp8` or omit `--kv-dtype` for FP8E4M3",
            profile.target_arch
        ))
    } else {
        None
    }
}

/// `true` when single-stream recurrent rollback checkpoints (`RecurrentCheckpointBank`) must be
/// allocated: needed whenever EITHER shipped MTP OR DFlash2 speculative verification is active.
pub fn should_alloc_recurrent_ckpt_bank(mtp_loaded: bool, dflash2_enabled: bool) -> bool {
    mtp_loaded || dflash2_enabled
}

/// Prepared prompt tokens, 3D mRoPE positions, preprocessed images, routing hints, and sampling
/// settings passed into [`LiveQwen4Engine::generate_stream`].
#[derive(Debug, Clone)]
pub struct GenerateInput {
    pub prompt_tokens: Vec<i32>,
    pub pos_t: Vec<i32>,
    pub pos_h: Vec<i32>,
    pub pos_w: Vec<i32>,
    pub images: Vec<PreprocessedImage>,
    pub sampling: SamplingParams,
    pub max_tokens: usize,
    /// Optional PERENCE tool + release hint used to select a pre-baked `.q4state` snapshot.
    pub tool_hint: Option<RequestToolHint>,
    /// Optional lossless JSON Schema structural lookahead planner for speculative verification.
    pub json_lookahead: Option<JsonSchemaLookahead>,
    /// Optional compiled JSON Schema for hard per-slot constrained decoding across all streams.
    pub json_schema: Option<std::sync::Arc<crate::json_grammar::SchemaNode>>,
}

/// Telemetry and termination summary returned by [`LiveQwen4Engine::generate_stream`].
#[derive(Debug, Clone, Default)]
pub struct GenerateSummary {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub finish_reason: &'static str,
    pub ttft_ms: f64,
    pub decode_ms: f64,
    pub decode_tps: f64,
    pub mtp_drafts: usize,
    pub mtp_accepted: usize,
    pub state_restore_ms: f64,
    pub prefix_reused_tokens: usize,
    pub decode_stats: DecodeStats,
    /// Completion tokens spent inside `<think> ... </think>`.
    pub reasoning_tokens: usize,
    /// Images served from the VRAM or L3 vision cache instead of the ViT.
    pub vision_cache_hits: usize,
    /// Prompt tokens restored from an L2 conversation checkpoint.
    pub session_cache_reused_tokens: usize,
    /// Total queue wait in microseconds from HTTP enqueue to actual GPU slot admission (including
    /// time spent waiting in `pending`).
    pub queue_wait_us: u64,
    pub turn_trace: Option<std::sync::Arc<crate::telemetry::TurnTrace>>,
    /// One record per speculative verify round (moved into [`crate::telemetry::TurnTrace`]).
    pub host_rounds: Vec<crate::telemetry::HostRoundRec>,
}

// ============================================================================================
// Wave 2A: V13 kernel selection, first-request prewarm order, 16-slot continuous batching
// planner, tool-call grammar drafting, and client-controlled TTL / ZDR session + vision caches.
// Everything here is host-only logic so it is unit-tested without a GPU.
// ============================================================================================

/// Presence flags for the V13 Blackwell `sm_120a` kernels (all optional: an older cubin simply
/// keeps the V12 paths).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize)]
pub struct V13KernelsLoaded {
    pub hc_norm_down_batched: bool,
    pub moe_down_reduce_l2_staged: bool,
    pub moe_expert_major: bool,
    pub lmhead_topk_stoch_reduce_verify: bool,
    pub nvfp4_gemm_per_tok_scale_prefill: bool,
    pub calibrate_globaltimer: bool,
    pub moe_router_fast_hist: bool,
    pub full_attn_paged_multi_slot: bool,
    pub gdn_decode_multi_slot: bool,
    pub full_attn_prep_paged_multi_slot: bool,
}

/// Presence flags for the V14 mega-fused `sm_120a` decode kernels.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize)]
pub struct V14KernelsLoaded {
    pub moe_down_shared_reduce: bool,
    /// V14.1 `gemv_nvfp4_fp16x_small_n_k8192_b8_v14_sm120` (`hc.down` at `B = 3..=8`).
    pub small_n_k8192_b8: bool,
    /// V14.1 `moe_nvfp4_down_shared_gated_reduce_v14_sm120` (shared gate fused in).
    pub moe_down_shared_gated_reduce: bool,
    /// V14.1 `fused_ple_engram_layer1_multi_slot_v14_sm120` (one launch for `C` slots).
    pub ple_engram_multi_slot: bool,
}

/// Which kernel runs the Hyper-Connections RMSNorm + NVFP4 `hc.down` for a batch of `b` tokens.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HcNormDownKernel {
    /// V13 weight-resident kernel: reads the 1 MiB `hc.down` once for all `b` tokens.
    V13Batched,
    /// V12 kernel launched with one grid row per token (re-reads the weights `b` times).
    B1,
    /// Separate RMSNorm + dense GEMV.
    Unfused,
}

/// `b1_eligible` is the V12 `can_use_fused_hc_norm_down_nvfp4_b1` verdict for this `b`;
/// `shape_ok` says `hc.down` is NVFP4 `[256, 8192]`.
pub fn select_hc_norm_down_kernel(
    use_sm120: bool,
    b: i32,
    shape_ok: bool,
    b1_eligible: bool,
    has_v13: bool,
) -> HcNormDownKernel {
    if !use_sm120 || !shape_ok {
        HcNormDownKernel::Unfused
    } else if has_v13 && (2..=64).contains(&b) {
        HcNormDownKernel::V13Batched
    } else if b1_eligible {
        HcNormDownKernel::B1
    } else {
        HcNormDownKernel::Unfused
    }
}

/// V13 routed-expert MoE decode variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum V13MoePath {
    /// Expert-major gate/up + down: each unique expert streamed once per layer for all tokens.
    ExpertMajor,
    /// Token-major gate/up with the SMEM-staged V13 down-reduce.
    L2StagedDownReduce,
    /// V12 kernels unchanged.
    Legacy,
}

/// Parses `QWEN4_MOE_EXPERT_MAJOR`: `1|true|on` forces it on, `0|false|off` off, unset or other
/// values keep the batch-size default.
pub fn parse_moe_expert_major_env(raw: Option<&str>) -> Option<bool> {
    match raw?.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "on" => Some(true),
        "0" | "false" | "off" => Some(false),
        _ => None,
    }
}

/// V13 MoE kernels cover `B = 1..=16`. Expert-major pays off once enough tokens share experts,
/// so it defaults on for `B >= 4`; the env override can force it either way.
pub fn select_v13_moe_path(
    use_sm120: bool,
    b: i32,
    has_staged: bool,
    has_expert_major: bool,
    expert_major_env: Option<bool>,
) -> V13MoePath {
    if !use_sm120 || !(1..=16).contains(&b) {
        return V13MoePath::Legacy;
    }
    if has_expert_major && expert_major_env.unwrap_or(b >= 4) {
        V13MoePath::ExpertMajor
    } else if has_staged {
        V13MoePath::L2StagedDownReduce
    } else {
        V13MoePath::Legacy
    }
}

/// Row cap of `nvfp4_gemm_per_tok_scale_prefill_v13_sm120`: the kernel returns without writing
/// when `M > 1024`, so every launch must stay at or below this many rows.
pub const V13_SHARED_DOWN_MAX_TILE_ROWS: i32 = 1024;

/// Splits `total_rows` prefill rows into contiguous `(row0, rows)` tiles of at most
/// [`V13_SHARED_DOWN_MAX_TILE_ROWS`] rows. Empty below 2 rows (decode uses the GEMV path).
pub fn v13_shared_down_tile_rows(total_rows: i32) -> Vec<(i32, i32)> {
    if total_rows < 2 {
        return Vec::new();
    }
    (0..total_rows)
        .step_by(V13_SHARED_DOWN_MAX_TILE_ROWS as usize)
        .map(|row0| (row0, (total_rows - row0).min(V13_SHARED_DOWN_MAX_TILE_ROWS)))
        .collect()
}

/// Prefill `shared_down` uses the V13 per-token-scale NVFP4 GEMM (one launch per 1,024-row tile
/// instead of the per-chunk dense loop) for any `m >= 2` tokens with `K % 512 == 0`.
pub fn should_use_v13_shared_down_prefill(use_sm120: bool, m: i32, k: i32, has: bool) -> bool {
    use_sm120 && has && m >= 2 && k > 0 && k % 512 == 0
}

/// One unit of idle warmup work.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrewarmTask {
    /// Upload preloaded `.q4state` tool snapshots into the VRAM bank.
    StateBankUpload,
    /// Resolve every canonical `cuBLASLt` NVFP4 prefill plan.
    CublasLtPlans,
    /// Capture `T > 0` (`stochastic_top32`) single-graph decode for batch `B`.
    StochasticGraph(usize),
    /// Capture greedy single-graph decode for batch `B`.
    GreedyGraph(usize),
    /// Capture MTP sync/draft graphs for `sync_b`.
    MtpGraphs(usize),
    /// Warm ViT cuBLASLt and CUDA vision kernels with a minimal 1-merged-token dummy grid.
    VitPlans,
    /// Pre-warm and pre-capture a cliff-aware concurrent plain decode graph bucket `B`.
    ConcurrentBucket(usize),
}

/// Warmup order. The first [`CRITICAL_PREWARM_TASKS`] entries are what the first PERENCE request
/// (`T = 0.2`, `B = 1` or `B = 4` verify) touches, so they run before the server reports ready.
pub fn prewarm_plan() -> Vec<PrewarmTask> {
    const FIRST: [usize; 2] = [1, 4];
    let rest = || (1..=MAX_DECODE_BATCH).filter(|b| !FIRST.contains(b));
    let mut plan = vec![
        PrewarmTask::StateBankUpload,
        PrewarmTask::CublasLtPlans,
        PrewarmTask::StochasticGraph(1),
        PrewarmTask::StochasticGraph(4),
        PrewarmTask::GreedyGraph(1),
        PrewarmTask::GreedyGraph(4),
    ];
    plan.extend(rest().map(PrewarmTask::StochasticGraph));
    plan.extend(rest().map(PrewarmTask::GreedyGraph));
    plan.extend((1..=MAX_DECODE_BATCH).map(PrewarmTask::MtpGraphs));
    plan.push(PrewarmTask::VitPlans);
    for b in [1usize, 4, 8, 16, 32] {
        plan.push(PrewarmTask::ConcurrentBucket(b));
    }
    plan
}

/// Tasks of [`prewarm_plan`] that must finish before `/ping` reports prefill-ready
/// (`StateBankUpload` + `CublasLtPlans`), allowing Wake-on-Type WebSocket prefills to start
/// ~200-300 ms earlier while decode CUDA graphs capture in idle gaps between keystrokes.
pub const PREFILL_READY_PREWARM_TASKS: usize = 2;

/// Tasks of [`prewarm_plan`] that cover both prefill and the first decode graphs (`B = 1`, `B = 4`).
pub const CRITICAL_PREWARM_TASKS: usize = 4;

/// KV pages the 16-slot pool aims for (`20,000 x 16` tokens = 320K tokens, ~3.4 GiB FP8).
pub const TARGET_CONCURRENT_KV_PAGES: usize = 20_000;
/// VRAM left free after sizing the pool (activations, graphs, allocator slack).
pub const CONCURRENT_VRAM_HEADROOM_BYTES: usize = 1536 * 1024 * 1024;
/// Smallest useful per-slot KV share (1,024 tokens).
pub const MIN_KV_PAGES_PER_SLOT: usize = 64;

/// Cards with at least this much VRAM (`48 GiB`) get the 128K / 64-slot defaults.
pub const HIGH_VRAM_THRESHOLD_BYTES: usize = 48 * 1024 * 1024 * 1024;
/// Default context window (`128K`) on high-VRAM cards.
pub const HIGH_VRAM_DEFAULT_MAX_SEQ_LEN: usize = 131_072;
/// Default continuous-batching slots on high-VRAM cards.
pub const HIGH_VRAM_DEFAULT_CONCURRENT_SLOTS: usize =
    qwen4_cache::paged_slot_pool::MAX_CONCURRENT_SLOTS;
/// KV pages the high-VRAM pool aims for (`49,152 x 16` = 786,432 tokens, ~7.6 GiB FP8).
pub const HIGH_VRAM_TARGET_CONCURRENT_KV_PAGES: usize = 49_152;
/// Cards with at least this much VRAM (`28 GiB`, the 32 GB RTX 5090) get 32 slots.
pub const MID_VRAM_THRESHOLD_BYTES: usize = 28 * 1024 * 1024 * 1024;
/// Default continuous-batching slots on 28..48 GiB cards. 32 slots of recurrent state cost
/// ~1.03 GiB, so with the 20,000-page KV target the pool still leaves over 2 GiB of the RTX
/// 5090's ~8.5 GiB free VRAM unused beyond the 1.5 GiB headroom.
pub const MID_VRAM_DEFAULT_CONCURRENT_SLOTS: usize = 32;

/// Context window and pool sizing defaults for a card's total VRAM.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VramCapacityDefaults {
    pub max_seq_len: usize,
    pub max_concurrent_slots: usize,
    pub target_concurrent_kv_pages: usize,
}

/// `>= 48 GiB` (RTX PRO 6000): 128K context, 64 slots, 49,152 pages. `28..48 GiB` (32 GB RTX
/// 5090): 64K context, 32 slots, 20,000 pages. Below: 64K context, 16 slots, 20,000 pages.
pub fn vram_capacity_defaults(total_vram_bytes: usize) -> VramCapacityDefaults {
    if total_vram_bytes >= HIGH_VRAM_THRESHOLD_BYTES {
        VramCapacityDefaults {
            max_seq_len: HIGH_VRAM_DEFAULT_MAX_SEQ_LEN,
            max_concurrent_slots: HIGH_VRAM_DEFAULT_CONCURRENT_SLOTS,
            target_concurrent_kv_pages: HIGH_VRAM_TARGET_CONCURRENT_KV_PAGES,
        }
    } else {
        VramCapacityDefaults {
            max_seq_len: 65_536,
            max_concurrent_slots: if total_vram_bytes >= MID_VRAM_THRESHOLD_BYTES {
                MID_VRAM_DEFAULT_CONCURRENT_SLOTS
            } else {
                qwen4_cache::paged_slot_pool::RTX5090_DEFAULT_CONCURRENT_SLOTS
            },
            target_concurrent_kv_pages: TARGET_CONCURRENT_KV_PAGES,
        }
    }
}

/// Scales the concurrent KV page target above [`HIGH_VRAM_TARGET_CONCURRENT_KV_PAGES`] (`49,152`)
/// when `max_seq_len > 524_288` on high-VRAM GPUs (`>= 48 GiB`) so a 1M-token (`65,536`-page)
/// request plus concurrent traffic fits on the paged pool without hitting `OutOfKvPages`.
pub fn target_concurrent_kv_pages_for_ctx(total_vram_bytes: usize, max_seq_len: usize) -> usize {
    let base = vram_capacity_defaults(total_vram_bytes).target_concurrent_kv_pages;
    if total_vram_bytes >= HIGH_VRAM_THRESHOLD_BYTES && max_seq_len > 524_288 {
        let req_pages = max_seq_len.div_ceil(qwen4_cache::paged_slot_pool::KV_PAGE_TOKENS);
        base.max(req_pages.saturating_add(4_096))
    } else {
        base
    }
}

/// Default prefill chunk on discrete GPUs with at least [`MID_VRAM_THRESHOLD_BYTES`] (RTX 5090,
/// RTX PRO 6000): half as many chunk launches per long prompt as 1,024.
pub const DISCRETE_LARGE_VRAM_PREFILL_CHUNK: usize = 2048;

/// Prefill chunk the engine boots with: an explicit `override_chunk` wins; otherwise discrete
/// GPUs with `>= 28 GiB` take [`DISCRETE_LARGE_VRAM_PREFILL_CHUNK`] and everything else (GB10
/// unified memory, smaller cards) keeps the profile default.
pub fn resolve_prefill_chunk(
    override_chunk: Option<usize>,
    profile: &HardwareProfile,
    total_vram_bytes: usize,
) -> usize {
    let resolved_override = override_chunk.or_else(|| {
        std::env::var("QWEN4_MAX_PREFILL_CHUNK")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .filter(|&n| n > 0)
    });
    match resolved_override {
        Some(n) => n.max(1),
        None if !profile.unified_memory && total_vram_bytes >= MID_VRAM_THRESHOLD_BYTES => {
            profile.default_prefill_chunk.max(DISCRETE_LARGE_VRAM_PREFILL_CHUNK)
        }
        None => profile.default_prefill_chunk.max(1),
    }
}

/// Hardware and capacity-scaling fields `/debug/profile` reports: SM count, L2 sizes, total
/// VRAM, the resolved context window, the SM grid, and the continuous-batching pool size
/// (`0` slots / pages when the pool is not allocated).
pub fn hardware_scaling_profile_fields(
    profile: &HardwareProfile,
    total_vram_bytes: usize,
    max_seq_len: usize,
    sm_grid: SmGridConfig,
    pool: Option<&SlotCapacityPlan>,
) -> serde_json::Value {
    const MIB: f64 = 1024.0 * 1024.0;
    serde_json::json!({
        "sm_count": profile.sm_count,
        "l2_cache_mib": profile.l2_cache_bytes as f64 / MIB,
        "max_persisting_l2_mib": profile.max_persisting_l2_bytes as f64 / MIB,
        "total_vram_mib": total_vram_bytes as f64 / MIB,
        "max_seq_len": max_seq_len,
        "sm_grid": sm_grid,
        "concurrent_pool_slots": pool.map_or(0, |p| p.slots),
        "concurrent_pool_kv_pages": pool.map_or(0, |p| p.kv_pages),
    })
}

/// VRAM sizing of the continuous-batching pool.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlotCapacityPlan {
    pub slots: usize,
    pub kv_pages: usize,
    pub kv_bytes: usize,
    pub ssm_slot_bytes: usize,
    pub ssm_bytes: usize,
}

/// Sizes the pool from free VRAM so it never runs the card out of memory: keeps
/// [`CONCURRENT_VRAM_HEADROOM_BYTES`] free, gives every slot its SSM/conv state, and fills the
/// rest with KV pages up to [`TARGET_CONCURRENT_KV_PAGES`]. `None` when fewer than 2 slots fit.
pub fn plan_concurrent_slot_capacity(
    free_vram_bytes: usize,
    kv_dtype: KvCacheDType,
    ssm_slot_bytes: usize,
) -> Option<SlotCapacityPlan> {
    plan_concurrent_slot_capacity_with_limits(
        free_vram_bytes,
        kv_dtype,
        ssm_slot_bytes,
        qwen4_cache::paged_slot_pool::RTX5090_DEFAULT_CONCURRENT_SLOTS,
        TARGET_CONCURRENT_KV_PAGES,
    )
}

/// [`plan_concurrent_slot_capacity`] with explicit limits: at most `max_slots` slots (clamped to
/// `2..=MAX_CONCURRENT_SLOTS`) and `target_kv_pages` KV pages.
pub fn plan_concurrent_slot_capacity_with_limits(
    free_vram_bytes: usize,
    kv_dtype: KvCacheDType,
    ssm_slot_bytes: usize,
    max_slots: usize,
    target_kv_pages: usize,
) -> Option<SlotCapacityPlan> {
    plan_concurrent_slot_capacity_for_ctx(
        free_vram_bytes,
        kv_dtype,
        ssm_slot_bytes,
        max_slots,
        target_kv_pages,
        CONCURRENT_POOL_TABLE_RESERVE_SEQ_LEN,
    )
}

/// [`plan_concurrent_slot_capacity_with_limits`] with an explicit `max_seq_len` so page-table
/// reservations scale past [`CONCURRENT_POOL_TABLE_RESERVE_SEQ_LEN`] (e.g. `1_048_576` tokens).
pub fn plan_concurrent_slot_capacity_for_ctx(
    free_vram_bytes: usize,
    kv_dtype: KvCacheDType,
    ssm_slot_bytes: usize,
    max_slots: usize,
    target_kv_pages: usize,
    max_seq_len: usize,
) -> Option<SlotCapacityPlan> {
    let reserve_seq = CONCURRENT_POOL_TABLE_RESERVE_SEQ_LEN.max(max_seq_len);
    let tables = concurrent_pool_table_bytes(
        reserve_seq.div_ceil(qwen4_cache::paged_slot_pool::KV_PAGE_TOKENS),
    );
    let budget = free_vram_bytes.checked_sub(CONCURRENT_VRAM_HEADROOM_BYTES + tables)?;
    let page_bytes = concurrent_kv_page_bytes(kv_dtype);
    let max_slots = max_slots.clamp(2, qwen4_cache::paged_slot_pool::MAX_CONCURRENT_SLOTS);
    (2..=max_slots)
        .rev()
        .find_map(|slots| {
            let ssm_bytes = slots.checked_mul(ssm_slot_bytes)?;
            let kv_pages = (budget.checked_sub(ssm_bytes)? / page_bytes).min(target_kv_pages);
            (kv_pages >= slots * MIN_KV_PAGES_PER_SLOT).then_some(SlotCapacityPlan {
                slots,
                kv_pages,
                kv_bytes: kv_pages * page_bytes,
                ssm_slot_bytes,
                ssm_bytes,
            })
        })
}

/// Resolves the background prefill chunk width in tokens: yields every 1,024 tokens while live
/// slots decode (cutting 26K prompt pauses from ~1.17 s to ~50 ms), uses full `base_chunk` when
/// no slots are actively decoding, and respects explicit `QWEN4_BG_PREFILL_CHUNK` overrides.
pub fn resolve_bg_prefill_chunk(
    active_decode_slots: usize,
    base_chunk: usize,
    env_override: Option<usize>,
) -> usize {
    resolve_active_prefill_chunk(active_decode_slots, base_chunk, false, env_override)
}

/// Hardware-gated default for routing concurrent plain decode (`K = 1`) through the `8:1`
/// GQA-shared V25 FP16 Tensor Core kernel + Split-K (`QWEN4_V25_PLAIN_ATTN`):
/// - Defaults ON across `sm_120` Blackwell GPUs (both unified-memory GB10, `+36%` to `+67%` on
///   8K long-context decode, and discrete RTX 5090 / RTX PRO 6000, `+100 tok/s` on mixed-length
///   180s soak and `+7..11 tok/s` at `C=4/8`). `QWEN4_V25_PLAIN_ATTN=0` opts out.
pub fn resolve_v25_plain_attn_for_hw(
    use_sm120: bool,
    _unified_memory: bool,
    env: Option<&str>,
) -> bool {
    if !use_sm120 {
        return false;
    }
    parse_default_on_env(env)
}

/// Maximum number of cached `(bucket, attn_splits)` concurrent plain-decode CUDA Graphs held in
/// [`ConcurrentGpuPool`] so long-running processes cannot grow unbounded graph VRAM on 32 GiB
/// discrete GPUs.
pub const MAX_CONCURRENT_DECODE_GRAPHS: usize = 64;

/// Evicts the least-recently-used key from `lru` BEFORE capturing/uploading a new graph when
/// `key` is absent and the cache is already at `cap`, so memory-constrained cards never
/// transiently hold `cap + 1` instantiated graphs.
pub fn lru_evict_before_insert<K: Copy + Eq>(
    lru: &mut std::collections::VecDeque<K>,
    key: K,
    cap: usize,
) -> Option<K> {
    if cap == 0 || lru.contains(&key) || lru.len() < cap {
        return None;
    }
    lru.pop_front()
}

/// Pure LRU helper for bounding a `(bucket, attn_splits)` decode graph key queue at `cap`.
/// Returns the evicted key (if any) when `key` is newly inserted at capacity.
pub fn lru_touch_decode_graph_key<K: Copy + Eq>(
    lru: &mut std::collections::VecDeque<K>,
    key: K,
    cap: usize,
) -> Option<K> {
    if let Some(pos) = lru.iter().position(|&k| k == key) {
        lru.remove(pos);
        lru.push_back(key);
        return None;
    }
    let evicted = if cap > 0 && lru.len() >= cap {
        lru.pop_front()
    } else {
        None
    };
    if cap > 0 {
        lru.push_back(key);
    }
    evicted
}

/// Workload-aware prefill chunk selector: uses up to 4,096 tokens when idle (`active_decode_slots
/// == 0`, halving routed-expert weight streaming on long prompts) and yields every 1,024 tokens
/// while concurrent slots are decoding.
pub fn workload_aware_prefill_chunk(
    active_decode_slots: usize,
    base_chunk: usize,
    max_scratch_b: usize,
    prompt_len: usize,
) -> usize {
    if active_decode_slots > 0 {
        return resolve_bg_prefill_chunk(active_decode_slots, base_chunk, None);
    }
    if prompt_len >= 4096 {
        max_scratch_b.min(4096).max(base_chunk)
    } else {
        base_chunk.max(64)
    }
}

/// `CUDA_MEMCPY2D` for `cuMemcpy2DAsync_v2` (driver API layout, 128 bytes on 64-bit hosts).
#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) mod cuda_memcpy2d_abi {
    /// `CU_MEMORYTYPE_HOST`.
    pub const CU_MEMORYTYPE_HOST: u32 = 1;
    /// `CU_MEMORYTYPE_DEVICE`.
    pub const CU_MEMORYTYPE_DEVICE: u32 = 2;

    #[repr(C)]
    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
    pub struct CuMemcpy2D {
        pub src_x_in_bytes: usize,
        pub src_y: usize,
        pub src_memory_type: u32,
        pub src_host: usize,
        pub src_device: u64,
        pub src_array: usize,
        pub src_pitch: usize,
        pub dst_x_in_bytes: usize,
        pub dst_y: usize,
        pub dst_memory_type: u32,
        pub dst_host: usize,
        pub dst_device: u64,
        pub dst_array: usize,
        pub dst_pitch: usize,
        pub width_in_bytes: usize,
        pub height: usize,
    }

    impl CuMemcpy2D {
        /// Device-to-device copy of `height` rows of `width` bytes; consecutive rows start
        /// `src_pitch` / `dst_pitch` bytes apart. A `width` smaller than `src_pitch` gathers one
        /// column of a row-major matrix into a contiguous row.
        pub fn device(
            dst: u64,
            dst_pitch: usize,
            src: u64,
            src_pitch: usize,
            width: usize,
            height: usize,
        ) -> Self {
            Self {
                src_memory_type: CU_MEMORYTYPE_DEVICE,
                src_device: src,
                src_pitch,
                dst_memory_type: CU_MEMORYTYPE_DEVICE,
                dst_device: dst,
                dst_pitch,
                width_in_bytes: width,
                height,
                ..Self::default()
            }
        }

        /// Host-to-device copy of `height` rows of `width` bytes from `src` (rows `src_pitch`
        /// bytes apart) into device rows `dst_pitch` bytes apart, e.g. scattering a packed
        /// `[c, rows]` host block into a `[c, stride]` device layout.
        pub fn host_to_device(
            dst: u64,
            dst_pitch: usize,
            src: *const u8,
            src_pitch: usize,
            width: usize,
            height: usize,
        ) -> Self {
            Self {
                src_memory_type: CU_MEMORYTYPE_HOST,
                src_host: src as usize,
                src_pitch,
                dst_memory_type: CU_MEMORYTYPE_DEVICE,
                dst_device: dst,
                dst_pitch,
                width_in_bytes: width,
                height,
                ..Self::default()
            }
        }
    }
}

/// Execution path for one scheduler iteration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BatchPath {
    /// Exactly one request: the single-stream path (L2-pinned SSM, grammar + suffix + MTP).
    Single,
    /// Two or more requests: iteration-level multi-slot batching.
    MultiSlot,
}

/// Tracks a request's open `<think>` block against its thinking budget. It starts open when the
/// prompt left `<think>` open (as [`count_reasoning_tokens`] decides), counts every emitted token
/// inside the block, and closes on `</think>`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ThinkingBudgetTracker {
    pub(in crate::gpu_engine) think_open: i32,
    pub(in crate::gpu_engine) think_close: i32,
    pub(in crate::gpu_engine) soft: Option<usize>,
    pub(in crate::gpu_engine) hard: Option<usize>,
    pub(in crate::gpu_engine) in_think: bool,
    pub(in crate::gpu_engine) reasoning_tokens: usize,
    /// Generated tokens consumed by [`Self::sync`].
    pub(in crate::gpu_engine) synced: usize,
}

/// Summary of a graceful hibernation flush before serverless scale-to-zero.
#[derive(Debug, Clone, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct HibernateStats {
    pub persisted_states: usize,
    pub skipped_states: usize,
    pub failed_states: usize,
    pub elapsed_ms: f64,
}

/// Deterministic tenant-scoped `.q4state` `tool_id` for hibernated shared prefixes so one tenant
/// can never resolve another tenant's persisted state on cold wake.
pub fn hibernate_tool_id_for_tenant(tenant_id: Option<&str>) -> String {
    match tenant_id.map(str::trim).filter(|s| !s.is_empty()) {
        Some(t) => format!("ws_t_{:016x}", qwen4_cache::fnv1a64_bytes(t.as_bytes())),
        None => "ws_shared".to_string(),
    }
}

/// Deterministic release tag derived from the exact token sequence and length so multiple
/// templates per tenant persist side by side in `--state-dir`.
pub fn hibernate_release_for_tokens(tokens: &[i32]) -> String {
    format!(
        "{:016x}_{}",
        qwen4_cache::state_snapshot::fnv1a64_tokens(tokens),
        tokens.len()
    )
}

/// Parses an optional `"tool:release"` contract hint (such as `"pcific-listing:2.1.0"`).
pub fn parse_ws_contract_pair(raw: &str) -> Option<(&str, Option<&str>)> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Some((tool, rel)) = trimmed.split_once(':') {
        let tool = tool.trim();
        let rel = rel.trim();
        if tool.is_empty() {
            return None;
        }
        Some((tool, (!rel.is_empty()).then_some(rel)))
    } else {
        Some((trimmed, None))
    }
}

/// Flushes every unexpired shared (non-run-scoped, non-ZDR) static prefix from `cache` into
/// `bank` (`--state-dir`) so the next cold boot reloads them in parallel with `.q4bin` DMA.
pub fn hibernate_static_cache_to_bank(
    cache: &StaticPrefixStateCache<std::sync::Arc<qwen4_cache::state_snapshot::FrozenToolState>>,
    bank: &mut qwen4_cache::state_snapshot::ToolStateBank,
    now: std::time::Instant,
) -> HibernateStats {
    let t0 = std::time::Instant::now();
    let mut stats = HibernateStats::default();
    for (tenant_id, tokens, state) in cache.iter_unexpired_shared(now) {
        if tokens.is_empty() {
            stats.skipped_states += 1;
            continue;
        }
        let tool_id = hibernate_tool_id_for_tenant(tenant_id);
        let release = hibernate_release_for_tokens(tokens);
        let tagged = state.clone_with_key(tool_id, release);
        match bank.save_or_register_in_memory(tagged) {
            (Some(_path), None) => stats.persisted_states += 1,
            (_, Some(_err)) => stats.failed_states += 1,
            (None, None) => stats.skipped_states += 1,
        }
    }
    stats.elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    stats
}

/// Extended request parameters for [`LiveQwen4Engine::prefill_prefix_only_ext`].
#[derive(Debug, Clone, Default)]
pub struct WsPrefillEngineRequest<'a> {
    pub tokens: &'a [i32],
    pub session_id: Option<&'a str>,
    pub tenant_id: Option<&'a str>,
    pub run_id: Option<&'a str>,
    pub contract: Option<&'a str>,
    pub cache_key: Option<&'a str>,
    pub no_store: bool,
    pub ttl_secs: u64,
    pub cache_snapshot: bool,
}

/// Result of [`LiveQwen4Engine::prefill_prefix_only`] (`GET /v1/ws/prefill` / `/v1/ws/session`).
#[derive(Debug, Clone, Default, PartialEq, serde::Serialize)]
pub struct PrefixPrefillStats {
    pub total_tokens: usize,
    pub reused_tokens: usize,
    pub prefilled_tokens: usize,
    pub cached_snapshot: bool,
    pub used_live_vram: bool,
    pub prefill_ms: f64,
    pub restore_ms: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_tier: Option<String>,
}

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) mod cublaslt_nvfp4_abi {
    use std::ffi::c_int;

    pub const CUDA_R_32F: c_int = 0;
    #[cfg(feature = "cuda")]
    pub const CUDA_R_16BF: c_int = 14;
    pub const CUDA_R_4F_E2M1: c_int = 33;
    pub const CUBLAS_COMPUTE_32F: c_int = 68;
    pub const CUBLAS_OP_N: c_int = 0;
    pub const CUBLAS_OP_T: c_int = 1;
    pub const CUBLASLT_MATMUL_DESC_TRANSA: c_int = 3;
    pub const CUBLASLT_MATMUL_DESC_TRANSB: c_int = 4;
    pub const CUBLASLT_MATMUL_DESC_A_SCALE_POINTER: c_int = 17;
    pub const CUBLASLT_MATMUL_DESC_B_SCALE_POINTER: c_int = 18;
    pub const CUBLASLT_MATMUL_DESC_A_SCALE_MODE: c_int = 31;
    pub const CUBLASLT_MATMUL_DESC_B_SCALE_MODE: c_int = 32;
    /// Official CUDA 12.8+/13.0 `cublasLtMatmulMatrixScale_t::CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3`.
    pub const CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3: c_int = 1;
    pub const CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES: c_int = 1;

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct CublasLtMatmulAlgo {
        pub data: [u64; 8],
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct CublasLtMatmulHeuristicResult {
        pub algo: CublasLtMatmulAlgo,
        pub workspace_size: usize,
        pub state: c_int,
        pub waves_count: f32,
        pub reserved: [c_int; 4],
    }
}

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) const SNAPSHOT_PLE_CONV_BYTES: usize = 8192 * 9 * 4;
#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) const SNAPSHOT_HC_STREAM_BYTES: usize = qwen4_core::HC_COUNT * qwen4_core::HIDDEN_SIZE * 4;

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) struct SnapshotCompatCtx<'a> {
    pub(in crate::gpu_engine) prompt_len: usize,
    pub(in crate::gpu_engine) kv_dtype: KvCacheDType,
    pub(in crate::gpu_engine) mtp_active: bool,
    pub(in crate::gpu_engine) ple_active: bool,
    pub(in crate::gpu_engine) mm_slots: &'a [i32],
    pub(in crate::gpu_engine) pos_t: &'a [i32],
    pub(in crate::gpu_engine) pos_h: &'a [i32],
    pub(in crate::gpu_engine) pos_w: &'a [i32],
    /// The engine's `.q4bin` weights fingerprint (`0` = unfingerprinted).
    pub(in crate::gpu_engine) weights_fingerprint: u64,
}

/// Full 8-SM-step Green Context ladder on 188-SM RTX PRO 6000 (`16/172` through `168/20`),
/// pre-allocated once at boot with zero runtime `cuGreenCtxCreate` / `cuGreenCtxDestroy` latency.
pub const PRO6000_SM_LADDER_COMPUTE_SMS: [u32; 11] = [16, 32, 48, 64, 80, 96, 112, 128, 152, 160, 168];

/// Returns `true` only when `dispatch_full_layer_post_attn` is guaranteed to consume the FP16
/// `out16` buffer (never falling back to FP32 `s.attn_out` via `cuBLASLt` `lt_first` or missing
/// FP16x GEMV kernels), allowing `full_attn_splitkv_reduce_fp16_d256` to skip its FP32 store.
pub fn should_omit_splitkv_fp32_out(
    use_sm120: bool,
    b: i32,
    cublaslt_min_b: i32,
    has_cublaslt_nvfp4: bool,
    has_out16: bool,
    bf16_nvfp4_ready: bool,
    fp16x_kernel_ready: bool,
) -> bool {
    let lt_first = b < 16 && b >= cublaslt_min_b && has_cublaslt_nvfp4;
    has_out16 && use_sm120 && b <= 8 && !bf16_nvfp4_ready && !lt_first && fp16x_kernel_ready
}

/// Launch `(grid, block)` dimensions for `f32_to_fp16_vec`.
/// On wide discrete Blackwell GPUs (`sm_count >= 120`, `!unified_memory`), small vectors
/// (`<= 65,536` elements, e.g. `B = 4..16` x `2048`) use 64-thread blocks (256 elems/CTA) to
/// expose 4x more parallel CTAs (`64` at `B=8`, `128` at `B=16`) instead of starving 170 SMs;
/// larger vectors and GB10 UMA keep the canonical 256-thread blocks (1,024 elems/CTA).
pub fn f32_to_fp16_launch_dims(
    total_elems: i32,
    sm_count: usize,
    unified_memory: bool,
) -> ((u32, u32, u32), (u32, u32, u32)) {
    let total = total_elems.max(1) as u32;
    if !unified_memory && sm_count >= 120 && total <= 65_536 {
        ((total.div_ceil(256).max(1), 1, 1), (64, 1, 1))
    } else {
        ((total.div_ceil(1024).max(1), 1, 1), (256, 1, 1))
    }
}

pub(in crate::gpu_engine) static LIVE_ENGINE_SHM: LiveEngineShmAtomics = LiveEngineShmAtomics {
    populated: std::sync::atomic::AtomicBool::new(false),
    decode_sms: std::sync::atomic::AtomicU32::new(0),
    prefill_sms: std::sync::atomic::AtomicU32::new(0),
    l2_pinned_bytes: std::sync::atomic::AtomicU64::new(0),
    l2_owner_code: std::sync::atomic::AtomicU32::new(0),
    active_batch: std::sync::atomic::AtomicU32::new(0),
    prefill_tokens_in_flight: std::sync::atomic::AtomicU32::new(0),
    kv_used_pages: std::sync::atomic::AtomicU32::new(0),
    kv_total_pages: std::sync::atomic::AtomicU32::new(0),
    decode_step_ms_bits: std::sync::atomic::AtomicU32::new(0),
    prefill_step_ms_bits: std::sync::atomic::AtomicU32::new(0),
    decode_tok_per_s_bits: std::sync::atomic::AtomicU32::new(0),
    prefill_tok_per_s_bits: std::sync::atomic::AtomicU32::new(0),
    active_kernel_code: std::sync::atomic::AtomicU32::new(0),
};

/// Per-slot state machine for deferred GDN verify replay (`V34_GDN_VERIFY_DEFERRED_REPLAY`).
/// Tracks pending partial-acceptance replay counts (`1..prev_k`) and which ping-pong replay bank
/// (`0` or `1`) holds each slot's deferred log so consecutive verify rounds skip standalone
/// `V25_GDN_REPLAY` and flush explicitly on plain/mixed decode, handoff, or finish/evict.
#[derive(Debug, Clone)]
pub struct DeferredGdnReplayTracker {
    pub(in crate::gpu_engine) pending_adv: Vec<i32>,
    pub(in crate::gpu_engine) pending_bank: Vec<u8>,
}

/// Returns `true` when `B = 9..=511` should dispatch through the 3-launch V34 M16 fused MoE
/// (`moe_w4a4_group_and_plan_m16_v34_sm120` + `gate_up_swiglu_quant_m16` + `down_reduce_m16`)
/// instead of the 7-launch V30/V26 fallback.
pub fn should_use_v34_moe_m16(enabled: bool, b: i32, has_kernels: bool) -> bool {
    enabled && has_kernels && (9..=511).contains(&b)
}

/// Persistent CTA count for V34 M16 fused MoE Persistent Tile-Queue (`4 CTAs/SM` = `752`
/// persistent CTAs on 188-SM PRO 6000 matching `__launch_bounds__(128, 4)` for 1 full on-chip
/// wave with zero 1.5-wave tail cliff; `680` on 170-SM RTX 5090; `80` on 20-SM GB10).
pub fn v34_moe_m16_grid(sm_count: usize, _b: i32) -> u32 {
    (sm_count.max(1) * 4) as u32
}

/// Hardware-aware split-KV partition count for single-stream TC FP8 attention (`B = 1..=8`):
/// on 48-SM GB10 UMA with 4-token-per-CTA `batched4` (`B <= 4`), uses `24` splits so
/// `2 * 24 = 48 CTAs` light up 100% of all 48 SMs (within `4 * 16 * 24 = 1536 <= 2048` slots
/// of existing `splitkv_out`). Discrete GPUs keep `16` splits untouched.
pub fn decode_full_attn_tc_splits_for_hw(
    b: i32,
    sm_count: usize,
    unified_memory: bool,
    batched4: bool,
) -> i32 {
    if !unified_memory && sm_count >= 120 && batched4 && (1..=4).contains(&b) {
        32
    } else if unified_memory && sm_count == qwen4_core::GB10_SM_COUNT && batched4 && (1..=4).contains(&b) {
        24
    } else {
        v20_full_attn_tc_splits(b)
    }
}

/// Returns `true` when multi-slot paged attention should emit `p_out16` directly for `o_proj`,
/// eliminating 10 standalone `f32_to_fp16_vec` launches per step.
pub fn should_use_paged_multi_slot_out16(use_sm120: bool) -> bool {
    use_sm120
}

/// Maximum GDN prefill tokens processed per `prep + recur` sub-tile so the BF16 chunk-16
/// workspace stays strictly inside GB10's 24 MiB L2 (`20.25 MiB` at 2,048 tokens) even when
/// idle prefill chunks run at `4,096` tokens (halving 18 GB model weight streaming across 40K).
pub const GDN_L2_SUBTILE_MAX_B: usize = 2048;

/// Runtime-overridable GDN L2 sub-tile cap: preserves [`GDN_L2_SUBTILE_MAX_B`] (`2048`) by default
/// for GB10's 24 MiB L2, and honours `QWEN4_GDN_L2_SUBTILE_MAX_B` (`2048..=8192`) on 96-128 MiB L2
/// discrete Blackwell GPUs such as RTX 5090.
pub fn resolve_gdn_l2_subtile_max_b() -> usize {
    std::env::var("QWEN4_GDN_L2_SUBTILE_MAX_B")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .map(|n| n.clamp(512, 8192))
        .unwrap_or(GDN_L2_SUBTILE_MAX_B)
}

/// Chunk-16 workspace depth allocated in `ScratchGpu::v27_ws_*`: capped to `subtile_max_b`.
pub fn v27_gdn_workspace_chunks16_with_cap(max_b: usize, subtile_max_b: usize) -> usize {
    max_b.min(subtile_max_b.max(V27_GDN_CHUNK)).div_ceil(V27_GDN_CHUNK).max(1)
}

/// Chunk-16 workspace depth allocated in `ScratchGpu::v27_ws_*`: capped to
/// [`GDN_L2_SUBTILE_MAX_B`] (`128` chunks = `20.25 MiB < 24 MiB` L2) even at `max_b = 4096`.
pub fn v27_gdn_workspace_chunks16(max_b: usize) -> usize {
    v27_gdn_workspace_chunks16_with_cap(max_b, GDN_L2_SUBTILE_MAX_B)
}

/// Sub-tiles a `b`-token GDN prefill into contiguous `(row_offset, slice_len)` slices of at most
/// [`GDN_L2_SUBTILE_MAX_B`] tokens each so `v27_ws_*` stays 100% L2-resident on GB10 while all
/// dense, HC, QKV, and MoE projections run once across all `b` tokens.
/// Returns `(qkv_row_bytes, z_row_bytes, out_row_bytes)` for GDN prefill sub-tiling:
/// BF16 deep prefill stores QKV (`8192`), Z (`4096`), and recur output (`4096`) in 2-byte BF16,
/// whereas the FP32 prefill path stores them in 4-byte FP32.
pub fn gdn_prefill_subtile_row_bytes(bf16_deep: bool) -> (usize, usize, usize) {
    let elem = if bf16_deep { 2 } else { 4 };
    (8192 * elem, 4096 * elem, 4096 * elem)
}

pub fn gdn_prefill_subtile_slices_with_cap(b: usize, subtile_max_b: usize) -> Vec<(usize, usize)> {
    if b == 0 {
        return Vec::new();
    }
    let cap = subtile_max_b.max(1);
    let mut out = Vec::with_capacity(b.div_ceil(cap));
    let mut off = 0usize;
    while off < b {
        let len = (b - off).min(cap);
        out.push((off, len));
        off += len;
    }
    out
}

pub fn gdn_prefill_subtile_slices(b: usize) -> Vec<(usize, usize)> {
    gdn_prefill_subtile_slices_with_cap(b, GDN_L2_SUBTILE_MAX_B)
}

impl MappedSlicePacker {
    /// Header bytes reserved at offset 0 of the mapped staging arena for up to 64 slice descriptors:
    /// `dst_ptrs[64]` (512B) + `src_offs[64]` (256B) + `byte_lens[64]` (256B) = 1024 bytes.
    pub const MAX_SLICES: usize = 64;
    pub const DST_PTRS_OFF: usize = 0;
    pub const SRC_OFFS_OFF: usize = Self::MAX_SLICES * 8;
    pub const BYTE_LENS_OFF: usize = Self::SRC_OFFS_OFF + Self::MAX_SLICES * 4;
    pub const PAYLOAD_BASE_OFF: usize = 1024;

    pub fn new() -> Self {
        Self {
            dst_ptrs: Vec::with_capacity(Self::MAX_SLICES),
            src_offs: Vec::with_capacity(Self::MAX_SLICES),
            byte_lens: Vec::with_capacity(Self::MAX_SLICES),
            cursor: Self::PAYLOAD_BASE_OFF,
        }
    }

    pub fn reset(&mut self) {
        self.dst_ptrs.clear();
        self.src_offs.clear();
        self.byte_lens.clear();
        self.cursor = Self::PAYLOAD_BASE_OFF;
    }

    pub fn len(&self) -> usize {
        self.dst_ptrs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.dst_ptrs.is_empty()
    }

    /// Appends one slice `(dst_dev_ptr, bytes)` into `arena` (16-byte aligned). Returns `false` if
    /// `arena` is too small or `MAX_SLICES` is exceeded.
    pub fn push(&mut self, arena: &mut [u8], dst_dev_ptr: u64, bytes: &[u8]) -> bool {
        if bytes.is_empty() {
            return true;
        }
        if self.dst_ptrs.len() >= Self::MAX_SLICES {
            return false;
        }
        let aligned_off = self.cursor.div_ceil(16) * 16;
        let Some(end) = aligned_off.checked_add(bytes.len()) else {
            return false;
        };
        if end > arena.len() || aligned_off > u32::MAX as usize || bytes.len() > u32::MAX as usize {
            return false;
        }
        arena[aligned_off..end].copy_from_slice(bytes);
        self.dst_ptrs.push(dst_dev_ptr);
        self.src_offs.push(aligned_off as u32);
        self.byte_lens.push(bytes.len() as u32);
        self.cursor = end;
        true
    }

    /// Writes the descriptor tables into `arena[0..PAYLOAD_BASE_OFF]` for `copy_mapped_slices_sm120`.
    pub fn write_headers(&self, arena: &mut [u8]) {
        for (i, &ptr) in self.dst_ptrs.iter().enumerate() {
            let at = Self::DST_PTRS_OFF + i * 8;
            arena[at..at + 8].copy_from_slice(&ptr.to_le_bytes());
        }
        for (i, &off) in self.src_offs.iter().enumerate() {
            let at = Self::SRC_OFFS_OFF + i * 4;
            arena[at..at + 4].copy_from_slice(&off.to_le_bytes());
        }
        for (i, &len) in self.byte_lens.iter().enumerate() {
            let at = Self::BYTE_LENS_OFF + i * 4;
            arena[at..at + 4].copy_from_slice(&len.to_le_bytes());
        }
    }

    pub fn slices(&self) -> impl Iterator<Item = (u64, usize, usize)> + '_ {
        self.dst_ptrs
            .iter()
            .zip(&self.src_offs)
            .zip(&self.byte_lens)
            .map(|((&dst, &off), &len)| (dst, off as usize, len as usize))
    }
}

/// Off-GPU-worker background reaper for `PinnedHostBuffer` drops so `cuMemFreeHost` (167-192 ms
/// host stalls in `nsys_e7b57e5_c16`) never blocks the GPU decode worker thread.
#[cfg(feature = "cuda")]
pub(in crate::gpu_engine) struct PinnedDropReaper {
    pub(in crate::gpu_engine) tx: std::sync::mpsc::Sender<qwen4_kernels::PinnedHostBuffer>,
}

#[cfg(feature = "cuda")]
impl PinnedDropReaper {
    pub(in crate::gpu_engine) fn spawn() -> Self {
        let (tx, rx) = std::sync::mpsc::channel::<qwen4_kernels::PinnedHostBuffer>();
        let _ = std::thread::Builder::new()
            .name("qwen4-pinned-reaper".to_string())
            .spawn(move || {
                qwen4_cache::thread_affinity::restore_service_cpus();
                while let Ok(buf) = rx.recv() {
                    drop(buf);
                }
            });
        Self { tx }
    }

    pub(in crate::gpu_engine) fn retire(&self, buf: qwen4_kernels::PinnedHostBuffer) {
        if let Err(err) = self.tx.send(buf) {
            drop(err.0);
        }
    }
}

/// Pushes a recycled pinned buffer onto `pool` while `pool.len() < cap`, deferring any excess
/// drop to `reaper` off the GPU worker thread.
#[cfg(feature = "cuda")]
pub(in crate::gpu_engine) fn push_pinned_buf_reaped(
    pool: &mut Vec<qwen4_kernels::PinnedHostBuffer>,
    buf: qwen4_kernels::PinnedHostBuffer,
    cap: usize,
    reaper: &PinnedDropReaper,
) {
    if pool.len() < cap {
        pool.push(buf);
    } else {
        reaper.retire(buf);
    }
}

/// Splits a coalesced [`KvPageCopy`] plan into fixed 16-row tile descriptors `(src_row, dst_row,
/// rows, 0)` so `kv_fp8_scatter_gather_all_layers_sm120` launches 1 CTA per 16-token page per
/// layer across all SMs at peak memory bandwidth.
pub fn expand_kv_copy_descs_16row(copies: &[KvPageCopy]) -> Vec<[u32; 4]> {
    let mut out = Vec::with_capacity(copies.len());
    for c in copies {
        let mut off = 0usize;
        while off < c.rows {
            let chunk = (c.rows - off).min(16);
            out.push([
                (c.src_row + off) as u32,
                (c.dst_row + off) as u32,
                chunk as u32,
                0,
            ]);
            off += chunk;
        }
    }
    out
}

/// Decides whether `generate_stream_inner` should skip the post-`tok0` full-prompt L2 save:
/// true whenever a turn-boundary split was already saved OR the request already restored a
/// checkpoint at or past `safe_session_checkpoint_depth` (preventing same-prompt retries / L2
/// hits from overwriting the turn-boundary checkpoint with a trailing generation cue).
pub fn should_skip_post_tok0_l2_save(
    safe_depth: Option<usize>,
    restored_start: usize,
    split_saved: bool,
) -> bool {
    split_saved || safe_depth.is_some_and(|d| restored_start >= d)
}

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn select_fused_proj_batch_variant(
    b: i32,
    has_b1: bool,
    has_b2: bool,
    has_b4: bool,
    has_b8: bool,
    has_generic: bool,
) -> Option<FusedProjBatchVariant> {
    match b {
        1 => {
            if has_b1 {
                Some(FusedProjBatchVariant::B1)
            } else if has_generic {
                Some(FusedProjBatchVariant::Generic)
            } else {
                None
            }
        }
        2 => {
            if has_b2 {
                Some(FusedProjBatchVariant::B2)
            } else if has_generic {
                Some(FusedProjBatchVariant::Generic)
            } else {
                None
            }
        }
        3 | 4 => {
            if has_b4 {
                Some(FusedProjBatchVariant::B4)
            } else if has_generic {
                Some(FusedProjBatchVariant::Generic)
            } else {
                None
            }
        }
        5..=8 => {
            if has_b8 {
                Some(FusedProjBatchVariant::B8)
            } else if has_generic {
                Some(FusedProjBatchVariant::Generic)
            } else {
                None
            }
        }
        _ => None,
    }
}

/// V8-P3 + Bug #3 fix: selects deterministic zero-`atomicAdd` `moe_nvfp4_down_reduce_l2_batched_sm120`
/// (with 1 KiB SMEM LUT and fused `shared_out` + `shared_gate`) for `B >= 2` on `sm_120a`.
#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn should_use_deterministic_moe_down_reduce(
    use_sm120: bool,
    b: i32,
    has_l2_batched_down: bool,
) -> bool {
    use_sm120 && (2..=65_535).contains(&b) && has_l2_batched_down
}

/// Chooses the Split-KV split count for `fused_full_attn_decode_fp8_d256_batched_devpos` across
/// `B = 1..=8` so `16 * num_splits * B` saturates all 170 SMs on RTX 5090 within `splitkv_out`.
#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn decode_graph_splitkv_splits(b: i32) -> i32 {
    match b {
        ..=2 => 8,
        3..=4 => 4,
        _ => 2,
    }
}

/// Returns `true` when sampling is pure lossless greedy argmax with no active repetition or
/// presence penalties and the GPU two-stage argmax kernels are loaded (reducing PCIe D2H from
/// 993 KB to 4 bytes per step).
#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn can_use_gpu_greedy_argmax(sampling: &SamplingParams, has_argmax_kernels: bool) -> bool {
    if !has_argmax_kernels {
        return false;
    }
    let is_greedy = sampling.temperature <= 1e-6 || sampling.top_k == 1;
    let has_rep = sampling.repetition_penalty.is_finite()
        && sampling.repetition_penalty > 0.0
        && (sampling.repetition_penalty - 1.0).abs() > 1e-6;
    let has_pres = sampling.presence_penalty.is_finite() && sampling.presence_penalty.abs() > 1e-6;
    let has_freq = sampling.frequency_penalty.is_finite() && sampling.frequency_penalty.abs() > 1e-6;
    let has_bias = sampling
        .logit_bias
        .iter()
        .any(|&(_, b)| b.is_finite() && b.abs() > 1e-6);
    is_greedy && !has_rep && !has_pres && !has_freq && !has_bias
}

/// Packed GPU sampling control block sizes:
/// `d_sample_f32 [3]` (`[inv_temp, top_p, min_p]`, 12 bytes) +
/// `d_rng_u32 [4]` (`[seed_lo, seed_hi, step_counter, top_k_eff]`, 16 bytes) = 28 bytes total.
#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) const GPU_SAMPLE_F32_BYTES: usize = 12;
#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) const GPU_RNG_U32_BYTES: usize = 16;
#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) const GPU_SAMPLE_CTRL_BYTES: usize = GPU_SAMPLE_F32_BYTES + GPU_RNG_U32_BYTES;

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn gpu_sampling_is_greedy(sampling: &SamplingParams) -> bool {
    sampling.temperature <= 1e-6 || sampling.top_k == 1
}

/// V8-P4: Returns `true` when `sampling` can execute 100% inside GPU Top-K CUDA Graphs (ZERO 248K
/// D2H logit copies, 36-byte verify result!):
/// - No active `repetition_penalty` or `presence_penalty`
/// - Either greedy (`temperature <= 1e-6 || top_k == 1`)
/// - Or stochastic with `1 <= top_k <= 32` (100% mathematically exact)
/// - Or stochastic with `top_k == 0 && temperature <= 0.4` (clamped to `top_k_eff = 32`, >99.99% mass).
#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn can_use_gpu_stochastic_sampling(sampling: &SamplingParams, has_topk_kernels: bool) -> bool {
    if !has_topk_kernels {
        return false;
    }
    let has_rep = sampling.repetition_penalty.is_finite()
        && sampling.repetition_penalty > 0.0
        && (sampling.repetition_penalty - 1.0).abs() > 1e-6;
    let has_pres = sampling.presence_penalty.is_finite() && sampling.presence_penalty.abs() > 1e-6;
    let has_freq = sampling.frequency_penalty.is_finite() && sampling.frequency_penalty.abs() > 1e-6;
    let has_bias = sampling
        .logit_bias
        .iter()
        .any(|&(_, b)| b.is_finite() && b.abs() > 1e-6);
    if has_rep || has_pres || has_freq || has_bias {
        return false;
    }
    if gpu_sampling_is_greedy(sampling) {
        return true;
    }
    if !sampling.temperature.is_finite() || sampling.temperature <= 1e-6 {
        return false;
    }
    // GPU top-32 kernel does not renormalize between `min_p` and `top_p`; route combined
    // `min_p + top_p` to the exact CPU sampler so GPU and CPU never diverge.
    let has_min_p = sampling.min_p.is_finite() && sampling.min_p > 0.0;
    let has_top_p = sampling.top_p.is_finite() && sampling.top_p > 0.0 && sampling.top_p < 1.0;
    if has_min_p && has_top_p {
        return false;
    }
    (1..=32).contains(&sampling.top_k)
        || (sampling.top_k == 0 && sampling.temperature <= 0.4 + 1e-6)
}

/// Packs `d_sample_f32 = [inv_temp, top_p, min_p]` and `d_rng_u32 = [seed_lo, seed_hi, step, top_k_eff]`
/// for V8 `gpu_topk_softmax_filter_reduce` and `gpu_mtp_stochastic_verify`.
#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn pack_gpu_sample_ctrl(
    sampling: &SamplingParams,
    seed: u64,
    step_counter: u32,
) -> ([f32; 3], [u32; 4]) {
    let (sample_f32, top_k_eff) = if gpu_sampling_is_greedy(sampling) {
        ([0.0f32, 1.0f32, 0.0f32], 1u32)
    } else {
        let inv_temp = 1.0f32 / sampling.temperature;
        let top_p = if sampling.top_p.is_finite() {
            sampling.top_p.clamp(1e-6, 1.0)
        } else {
            1.0
        };
        let min_p = if sampling.min_p.is_finite() {
            sampling.min_p.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let top_k_eff = if sampling.top_k == 0 {
            32u32
        } else {
            (sampling.top_k as u32).clamp(1, 32)
        };
        ([inv_temp, top_p, min_p], top_k_eff)
    };
    let rng_u32 = [seed as u32, (seed >> 32) as u32, step_counter, top_k_eff];
    (sample_f32, rng_u32)
}

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn pack_gpu_sample_ctrl_bytes(
    sample_f32: [f32; 3],
    rng_u32: [u32; 4],
) -> [u8; GPU_SAMPLE_CTRL_BYTES] {
    let mut out = [0u8; GPU_SAMPLE_CTRL_BYTES];
    for (i, &v) in sample_f32.iter().enumerate() {
        out[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
    }
    for (i, &v) in rng_u32.iter().enumerate() {
        let off = GPU_SAMPLE_F32_BYTES + i * 4;
        out[off..off + 4].copy_from_slice(&v.to_le_bytes());
    }
    out
}

/// Output stage compiled into a `B = 1..=8` single-graph decode/verify step.
#[cfg(any(feature = "cuda", test))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(in crate::gpu_engine) enum DecodeOutputMode {
    /// Emit full `[B, VOCAB_SIZE]` FP32 logits for host-side sampling/verification.
    LogitsOnly,
    /// Greedy `top_k = 1` on-GPU argmax (+ verify for `B >= 2`).
    GpuGreedyTop1,
    /// Stochastic `top_k = 32` fused `lm_head` + softmax/filter/Philox (+ lossless verify for `B >= 2`).
    GpuStochasticTop32,
}

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn select_decode_output_mode(
    sampling: &SamplingParams,
    has_greedy_argmax: bool,
    has_stochastic_topk: bool,
) -> DecodeOutputMode {
    if can_use_gpu_greedy_argmax(sampling, has_greedy_argmax || has_stochastic_topk) {
        DecodeOutputMode::GpuGreedyTop1
    } else if can_use_gpu_stochastic_sampling(sampling, has_stochastic_topk) {
        DecodeOutputMode::GpuStochasticTop32
    } else {
        DecodeOutputMode::LogitsOnly
    }
}

/// Execution strategy selected for a `B = 1..=8` decode or MTP verification step.
#[cfg(any(feature = "cuda", test))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::gpu_engine) enum DecodeGraphMode {
    /// Single unbroken 40-layer (+ optional GPU argmax) FP8 `_devpos` CUDA Graph (`B = 1..=8`).
    SingleGraphFp8 {
        batch_size: usize,
        include_gpu_argmax: bool,
    },
    /// Legacy 11-segment CUDA Graph for `B = 1` when using BF16 KV cache or non-`_devpos` cubin.
    SegmentedBf16B1,
    /// Eager stream launch (`dispatch_40_layers`).
    Eager,
}

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn plan_decode_graph_mode(
    use_cuda_graphs: bool,
    batch_size: usize,
    kv_dtype: KvCacheDType,
    has_fp8_devpos_kernels: bool,
    gpu_greedy_argmax: bool,
) -> DecodeGraphMode {
    if !use_cuda_graphs || batch_size == 0 || batch_size > MAX_DECODE_BATCH {
        return DecodeGraphMode::Eager;
    }
    if kv_dtype == KvCacheDType::FP8E4M3 && has_fp8_devpos_kernels {
        return DecodeGraphMode::SingleGraphFp8 {
            batch_size,
            include_gpu_argmax: gpu_greedy_argmax,
        };
    }
    if batch_size == 1 {
        DecodeGraphMode::SegmentedBf16B1
    } else {
        DecodeGraphMode::Eager
    }
}

/// Split-K factor for `gemv_nvfp4_b1_sm120_splitk`: uses `4` when `K >= 4096` or `N <= 64` (such
/// as `in_proj_a` / `in_proj_b` with `N = 32, K = 2048`) to saturate RTX 5090's 170 SMs.
#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn sm120_gemv_split_k(n_arg: i32, k_arg: i32) -> u32 {
    if k_arg >= 4096 || n_arg <= 64 { 4 } else { 2 }
}

/// Enables Blackwell Programmatic Dependent Launch (`cuLaunchKernelEx`) on `sm_120a` GPUs.
#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn should_enable_pdl(profile: &HardwareProfile) -> bool {
    profile.target_arch == "sm_120a"
}

/// Computes a safe power-of-two activation `tensor_scale` (`0.0625 = 1/16`) and combined cuBLASLt
/// `alpha = weight_tensor_scale * act_ts` so small FP32 activations stay in the FP8 E4M3 normal
/// range without underflowing block scales while preserving headroom up to `amax = 168.0`.
/// Returns `None` if `weight_tensor_scale` is non-positive or non-finite so the caller falls back
/// cleanly to the native PTX NVFP4 kernel.
#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn nvfp4_prefill_act_tensor_scale(weight_tensor_scale: f32) -> Option<(f32, f32)> {
    const SAFE_ACT_TENSOR_SCALE: f32 = 0.0625; // 2^-4
    if !weight_tensor_scale.is_finite() || weight_tensor_scale <= 0.0 {
        return None;
    }
    let combined_alpha = weight_tensor_scale * SAFE_ACT_TENSOR_SCALE;
    if !combined_alpha.is_finite() || combined_alpha <= 0.0 {
        return None;
    }
    Some((SAFE_ACT_TENSOR_SCALE, combined_alpha))
}

/// Returns `true` when `CublasLtNvfp4` should be initialized: either the caller explicitly
/// requested `swizzle_nvfp4_scales`, or the loaded `.q4bin` header already contains at least one
/// `.nvfp4_scale_128x4` swizzled scale tensor.
#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn should_auto_enable_cublaslt_nvfp4(
    swizzle_nvfp4_scales: bool,
    header: &qwen4_weights::FlatImageHeader,
) -> bool {
    swizzle_nvfp4_scales
        || header
            .tensors
            .iter()
            .any(|t| t.name.ends_with(".nvfp4_scale_128x4"))
}

/// Pre-converted `X_fp16` NVFP4 GEMV kernel variant selected on `sm_120a` (RTX 5090).
/// Every variant writes outputs directly with ZERO `cuMemsetD8Async` and ZERO `atomicAdd`.
#[cfg(any(feature = "cuda", test))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::gpu_engine) enum Nvfp4Fp16xKernel {
    /// `gemv_nvfp4_lmhead_fp16x_b1_sm120` (`B = 1`, `N >= 65_536`).
    LmHeadB1,
    /// `gemv_nvfp4_fp16x_small_n_b1_sm120` (`B = 1`, `N <= 512`, 1 row/block, 0 memset, 0 atomics).
    SmallNB1,
    /// `gemv_nvfp4_fp16x_small_n_batched_sm120` (`B = 2..=8`, `N <= 512`, single W read).
    SmallNBatched,
    /// `gemv_nvfp4_fp16x_b1_sm120` (`B = 1`, `512 < N < 65_536`).
    B1,
    /// `gemv_nvfp4_fp16x_b2_sm120` (compile-time `B = 2`, 7 args, 8 blocks/SM, 0 spills).
    B2,
    /// `gemv_nvfp4_fp16x_b3_sm120` (compile-time `B = 3`, 7 args, SMEM-staged, 8 blocks/SM, 0 spills).
    B3,
    /// `gemv_nvfp4_fp16x_b4_exact_sm120` (compile-time `B = 4`, 7 args, SMEM-staged, 6 blocks/SM, 0 spills).
    B4Exact,
    /// `gemv_nvfp4_fp16x_b4_sm120` (`B = 2..=4` generic fallback, 8 args with `int B`).
    B4,
    /// `gemv_nvfp4_fp16x_b5_sm120` (compile-time `B = 5`, 7 args, SMEM-staged, 0 spills).
    B5,
    /// `gemv_nvfp4_fp16x_b6_sm120` (compile-time `B = 6`, 7 args, SMEM-staged, 0 spills).
    B6,
    /// `gemv_nvfp4_fp16x_b8_exact_sm120` (compile-time `B = 8`, 7 args, SMEM-staged, 0 spills).
    B8Exact,
    /// `gemv_nvfp4_fp16x_b8_sm120` (`B = 7` or generic `1..=8` single-W-read SMEM-staged dispatcher).
    B8,
}

#[cfg(any(feature = "cuda", test))]
#[derive(Debug, Clone, Copy)]
pub(in crate::gpu_engine) struct Nvfp4Fp16xCaps {
    pub(in crate::gpu_engine) has_f32_to_fp16: bool,
    pub(in crate::gpu_engine) has_b1: bool,
    pub(in crate::gpu_engine) has_small_n_b1: bool,
    pub(in crate::gpu_engine) has_small_n_batched: bool,
    pub(in crate::gpu_engine) has_lmhead_b1: bool,
    pub(in crate::gpu_engine) has_b2: bool,
    pub(in crate::gpu_engine) has_b3: bool,
    pub(in crate::gpu_engine) has_b4_exact: bool,
    pub(in crate::gpu_engine) has_b4: bool,
    pub(in crate::gpu_engine) has_b5: bool,
    pub(in crate::gpu_engine) has_b6: bool,
    pub(in crate::gpu_engine) has_b8_exact: bool,
    pub(in crate::gpu_engine) has_b8: bool,
}

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn select_nvfp4_fp16x_gemv_kernel(
    use_sm120: bool,
    b: i32,
    n: i32,
    k: i32,
    caps: Nvfp4Fp16xCaps,
) -> Option<Nvfp4Fp16xKernel> {
    if !use_sm120 || !caps.has_f32_to_fp16 || n <= 0 || k <= 0 || k % 32 != 0 || k > 8192 {
        return None;
    }
    if (2..=8).contains(&b) && n <= 512 && caps.has_small_n_batched {
        return Some(Nvfp4Fp16xKernel::SmallNBatched);
    }
    match b {
        1 => {
            if n >= 65_536 && caps.has_lmhead_b1 {
                Some(Nvfp4Fp16xKernel::LmHeadB1)
            } else if n <= 512 && caps.has_small_n_b1 {
                Some(Nvfp4Fp16xKernel::SmallNB1)
            } else if caps.has_b1 {
                Some(Nvfp4Fp16xKernel::B1)
            } else {
                None
            }
        }
        2 => {
            if caps.has_b2 {
                Some(Nvfp4Fp16xKernel::B2)
            } else if caps.has_b4 {
                Some(Nvfp4Fp16xKernel::B4)
            } else if caps.has_b8 {
                Some(Nvfp4Fp16xKernel::B8)
            } else {
                None
            }
        }
        3 => {
            if caps.has_b3 {
                Some(Nvfp4Fp16xKernel::B3)
            } else if caps.has_b4 {
                Some(Nvfp4Fp16xKernel::B4)
            } else if caps.has_b8 {
                Some(Nvfp4Fp16xKernel::B8)
            } else {
                None
            }
        }
        4 => {
            if caps.has_b4_exact {
                Some(Nvfp4Fp16xKernel::B4Exact)
            } else if caps.has_b4 {
                Some(Nvfp4Fp16xKernel::B4)
            } else if caps.has_b8 {
                Some(Nvfp4Fp16xKernel::B8)
            } else {
                None
            }
        }
        5 => {
            if caps.has_b5 {
                Some(Nvfp4Fp16xKernel::B5)
            } else if caps.has_b8 {
                Some(Nvfp4Fp16xKernel::B8)
            } else {
                None
            }
        }
        6 => {
            if caps.has_b6 {
                Some(Nvfp4Fp16xKernel::B6)
            } else if caps.has_b8 {
                Some(Nvfp4Fp16xKernel::B8)
            } else {
                None
            }
        }
        7 => caps.has_b8.then_some(Nvfp4Fp16xKernel::B8),
        8 => {
            if caps.has_b8_exact {
                Some(Nvfp4Fp16xKernel::B8Exact)
            } else if caps.has_b8 {
                Some(Nvfp4Fp16xKernel::B8)
            } else {
                None
            }
        }
        _ => None,
    }
}

/// MoE execution path selected by batch size `B` on RTX 5090 (`sm_120a`).
#[cfg(any(feature = "cuda", test))]
#[inline]
pub(in crate::gpu_engine) fn should_use_v10_small_n_b2(b: i32, has_small_n_b2: bool) -> bool {
    (1..=2).contains(&b) && has_small_n_b2
}

#[cfg(any(feature = "cuda", test))]
#[inline]
pub(in crate::gpu_engine) fn should_use_v11_small_n_b4(b: i32, has_small_n_b4: bool) -> bool {
    (3..=8).contains(&b) && has_small_n_b4
}

#[cfg(any(feature = "cuda", test))]
#[inline]
pub(in crate::gpu_engine) fn should_use_v10_lmhead_topk_b2(b: i32, has_topk_b2: bool) -> bool {
    (1..=2).contains(&b) && has_topk_b2
}

#[cfg(any(feature = "cuda", test))]
#[inline]
pub(in crate::gpu_engine) fn should_use_v11_lmhead_topk_b4(b: i32, has_topk_b4: bool) -> bool {
    (3..=4).contains(&b) && has_topk_b4
}

#[cfg(any(feature = "cuda", test))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::gpu_engine) enum MoeDecodePath {
    /// `B == 1`: direct zero-grouping streaming MoE (`ld.global.cs`).
    DirectStreamingB1,
    /// `B = 2..=8`: direct streaming batched MoE (`ld.global.cs`, zero grouping overhead).
    DirectL2Batched,
    /// `B = 2..=8` fallback when `DirectL2Batched` is unavailable: deduplicated streaming FP16x grouped MoE.
    GroupedFp16x,
    /// `B > 8` (prefill) or fallback: BF16x2 grouped MoE.
    GroupedPrefill,
}

/// Per-key CUDA graph capture failure tracker with retry budget so a single shape-specific or
/// transient capture failure falls back to eager for THAT `(bucket, mode)` key only rather than
/// disabling CUDA graphs globally for the lifetime of the server.
#[cfg(any(feature = "cuda", test))]
#[derive(Debug, Clone)]
pub(crate) struct GraphCaptureFailureTracker<K: Eq + std::hash::Hash> {
    pub(in crate::gpu_engine) failures: std::collections::HashMap<K, u8>,
    pub(in crate::gpu_engine) max_retries: u8,
}

#[cfg(any(feature = "cuda", test))]
impl<K: Eq + std::hash::Hash> GraphCaptureFailureTracker<K> {
    pub(crate) fn new(max_retries: u8) -> Self {
        Self {
            failures: std::collections::HashMap::new(),
            max_retries: max_retries.max(1),
        }
    }

    pub(crate) fn is_disabled(&self, key: &K) -> bool {
        self.failures
            .get(key)
            .is_some_and(|&count| count >= self.max_retries)
    }

    pub(crate) fn record_failure(&mut self, key: K) -> u8 {
        let entry = self.failures.entry(key).or_insert(0);
        *entry = entry.saturating_add(1);
        *entry
    }

    pub(crate) fn record_success(&mut self, key: &K) {
        self.failures.remove(key);
    }
}

/// Decides whether concurrent plain decode may run the GPU batched Top-32 `lm_head` path.
/// Fails closed when a grammar mask is active without `V31_LMHEAD_MASKED` so grammar-constrained
/// rows NEVER fall through to an unmasked GPU `lm_head`.
#[cfg(any(feature = "cuda", test))]
pub(crate) fn should_use_batched_lmhead_concurrent(
    has_topk_reduce: bool,
    c: usize,
    lm_head_128x4: bool,
    has_gpu_mask: bool,
    has_masked_lmhead_kernel: bool,
) -> bool {
    if !has_topk_reduce {
        return false;
    }
    if has_gpu_mask {
        has_masked_lmhead_kernel
    } else {
        c >= CONCURRENT_BATCHED_LMHEAD_MIN_C && lm_head_128x4
    }
}

/// Whether `launch_batched_lmhead_stage1_v25_masked` can enforce a vocabulary grammar bitmask on
/// the path it will actually launch (either fused NVFP4 V31 masked Stage-1, or cuBLASLt/dense
/// logits followed by `V31_APPLY_VOCAB_BITMASK`).
#[cfg(any(feature = "cuda", test))]
pub(crate) fn batched_lmhead_can_mask(
    use_fused_v27: bool,
    has_v31_masked: bool,
    has_v31_apply_mask: bool,
) -> bool {
    if use_fused_v27 {
        has_v31_masked
    } else {
        has_v31_apply_mask
    }
}

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn select_moe_decode_path(
    use_sm120: bool,
    b: i32,
    has_direct_b1: bool,
    has_direct_l2: bool,
    has_grouped_fp16x: bool,
    has_fp16_input_path: bool,
) -> MoeDecodePath {
    if !use_sm120 || !has_fp16_input_path || b <= 0 {
        return MoeDecodePath::GroupedPrefill;
    }
    match b {
        1 if has_direct_b1 => MoeDecodePath::DirectStreamingB1,
        2..=8 if has_direct_l2 => MoeDecodePath::DirectL2Batched,
        2 if has_direct_b1 => MoeDecodePath::DirectStreamingB1,
        2..=8 if has_grouped_fp16x => MoeDecodePath::GroupedFp16x,
        _ => MoeDecodePath::GroupedPrefill,
    }
}

#[cfg(any(feature = "cuda", test))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::gpu_engine) enum HcInjectCombinePath {
    FusedBf16B1,
    FusedFp8B1,
    Legacy,
}

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn can_use_fused_hc_norm_down_nvfp4_b1(
    use_sm120: bool,
    b: i32,
    down_is_nvfp4: bool,
    down_n: i32,
    down_k: i32,
    has_kernel: bool,
) -> bool {
    use_sm120
        && (1..=4).contains(&b)
        && down_is_nvfp4
        && down_n == qwen4_core::HC_LOWRANK as i32
        && down_k == (qwen4_core::HC_COUNT * qwen4_core::HIDDEN_SIZE) as i32
        && has_kernel
}

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn can_use_fused_hc_up_mix_nvfp4_batched_sm120(use_sm120: bool, b: i32, has_kernel: bool) -> bool {
    use_sm120 && (1..=4).contains(&b) && has_kernel
}

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn can_use_fused_hc_up_mix_v7(use_sm120: bool, b: i32, has_kernel: bool) -> bool {
    use_sm120 && (1..=MAX_DECODE_BATCH as i32).contains(&b) && has_kernel
}

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn select_hc_inject_combine_path(
    use_sm120: bool,
    b: i32,
    inject_is_bf16: bool,
    inject_is_fp8: bool,
    has_bf16_kernel: bool,
    has_fp8_kernel: bool,
) -> HcInjectCombinePath {
    if !use_sm120 || b <= 0 || b > 65_535 {
        return HcInjectCombinePath::Legacy;
    }
    if inject_is_bf16 && has_bf16_kernel {
        HcInjectCombinePath::FusedBf16B1
    } else if inject_is_fp8 && has_fp8_kernel {
        HcInjectCombinePath::FusedFp8B1
    } else {
        HcInjectCombinePath::Legacy
    }
}

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn moe_max_active_experts(b: i32) -> u32 {
    ((b.max(0) as usize) * 8).min(qwen4_core::NUM_EXPERTS) as u32
}

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn can_use_fast_moe_router(use_sm120: bool, b: i32, has_kernel: bool) -> bool {
    use_sm120 && b > 0 && has_kernel
}

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn can_use_fused_hc_up_mix_fp16_sm120(use_sm120: bool, b: i32, has_kernel: bool) -> bool {
    use_sm120 && (1..=4).contains(&b) && has_kernel
}

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn can_use_fused_gdn_in_proj_4way(
    use_sm120: bool,
    b: i32,
    qkv_z_nvfp4: bool,
    a_b_bf16: bool,
    k: i32,
    has_x_fp16: bool,
    has_kernel: bool,
) -> bool {
    use_sm120
        && (1..=MAX_DECODE_BATCH as i32).contains(&b)
        && qkv_z_nvfp4
        && a_b_bf16
        && k > 0
        && k % 32 == 0
        && k <= 8192
        && has_x_fp16
        && has_kernel
}

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn can_use_fused_gdn_in_proj_4way_conv(
    use_sm120: bool,
    b: i32,
    qkv_z_nvfp4: bool,
    a_b_bf16: bool,
    k: i32,
    has_x_fp16: bool,
    has_kernel: bool,
) -> bool {
    can_use_fused_gdn_in_proj_4way(
        use_sm120,
        b,
        qkv_z_nvfp4,
        a_b_bf16,
        k,
        has_x_fp16,
        has_kernel,
    )
}

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn can_use_fused_qkv_proj_3way(
    use_sm120: bool,
    b: i32,
    all_nvfp4: bool,
    k: i32,
    has_x_fp16: bool,
    has_kernel: bool,
) -> bool {
    use_sm120
        && (1..=MAX_DECODE_BATCH as i32).contains(&b)
        && all_nvfp4
        && k > 0
        && k % 32 == 0
        && k <= 8192
        && has_x_fp16
        && has_kernel
}

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn can_use_gdn_rmsnorm_silu_gate_fp16(use_sm120: bool, b: i32, has_kernel: bool) -> bool {
    use_sm120 && (1..=MAX_DECODE_BATCH as i32).contains(&b) && has_kernel
}

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn can_use_fused_shared_gate_up_swiglu_fp16x_sm120(
    use_sm120: bool,
    b: i32,
    both_nvfp4_aligned: bool,
    has_x_fp16: bool,
    has_kernel: bool,
) -> bool {
    use_sm120 && (1..=4).contains(&b) && both_nvfp4_aligned && has_x_fp16 && has_kernel
}

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn can_use_fused_shared_down_gated_nvfp4_b1(
    use_sm120: bool,
    b: i32,
    down_is_nvfp4_2048x512: bool,
    gate_is_bf16_1x2048: bool,
    has_fused_shared_kernel: bool,
    has_sm120_down_reduce: bool,
) -> bool {
    use_sm120
        && (1..=4).contains(&b)
        && down_is_nvfp4_2048x512
        && gate_is_bf16_1x2048
        && has_fused_shared_kernel
        && has_sm120_down_reduce
}

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn can_use_fused_router_and_shared_gate_up_sm120(
    use_sm120: bool,
    b: i32,
    router_is_bf16_256x2048: bool,
    shared_both_nvfp4_512x2048: bool,
    has_x_fp16: bool,
    has_kernel: bool,
) -> bool {
    use_sm120
        && (1..=MAX_DECODE_BATCH as i32).contains(&b)
        && router_is_bf16_256x2048
        && shared_both_nvfp4_512x2048
        && has_x_fp16
        && has_kernel
}

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn can_use_fused_top8_and_shared_down_sm120(
    use_sm120: bool,
    b: i32,
    down_is_nvfp4_2048x512: bool,
    gate_is_bf16_1x2048: bool,
    has_sm120_down_reduce: bool,
    has_kernel: bool,
) -> bool {
    use_sm120
        && (1..=MAX_DECODE_BATCH as i32).contains(&b)
        && down_is_nvfp4_2048x512
        && gate_is_bf16_1x2048
        && has_sm120_down_reduce
        && has_kernel
}

#[cfg(any(feature = "cuda", test))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::gpu_engine) enum HcInjectNormDownPath {
    Bf16,
    Fp8,
}

/// Selects the V7 4-block `fused_hc_inject_rmsnorm_fp16_{bf16,fp8}_sm120` +
/// `gemv_nvfp4_fp16x_small_n_batched_sm120` two-launch path across `B = 1..=8`
/// (replaces V6's 256-block `fused_hc_inject_and_norm_down_*` regression!).
#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn select_hc_inject_rmsnorm_v7_path(
    use_sm120: bool,
    b: i32,
    prev_inject_is_bf16: bool,
    prev_inject_is_fp8: bool,
    next_down_is_nvfp4_256x8192: bool,
    has_bf16_kernel: bool,
    has_fp8_kernel: bool,
) -> Option<HcInjectNormDownPath> {
    if !use_sm120 || !(1..=MAX_DECODE_BATCH as i32).contains(&b) || !next_down_is_nvfp4_256x8192 {
        return None;
    }
    if prev_inject_is_bf16 && has_bf16_kernel {
        Some(HcInjectNormDownPath::Bf16)
    } else if prev_inject_is_fp8 && has_fp8_kernel {
        Some(HcInjectNormDownPath::Fp8)
    } else {
        None
    }
}

/// Ping-pong buffer selector guaranteeing race-free disjoint `prev_hc_normed` / `next_hc_normed`
/// reads/writes across `fused_hc_inject_rmsnorm_fp16_{bf16,fp8}_sm120` (`hc_streams` is updated
/// 100% in-place by its 4 disjoint stream blocks).
#[cfg(any(feature = "cuda", test))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::gpu_engine) enum HcBufSlot {
    Primary,
    Alt,
}

#[cfg(any(feature = "cuda", test))]
impl HcBufSlot {
    pub(in crate::gpu_engine) fn flipped(self) -> Self {
        match self {
            Self::Primary => Self::Alt,
            Self::Alt => Self::Primary,
        }
    }
}

/// Tracks which ping-pong slot holds live `hc_normed` and whether the upcoming HC block's
/// `norm + down` has already been fused into the preceding block's `inject + combine`.
#[cfg(any(feature = "cuda", test))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::gpu_engine) struct HcPingPongState {
    pub(in crate::gpu_engine) slot: HcBufSlot,
    pub(in crate::gpu_engine) next_norm_down_done: bool,
    /// The last inject boundary normed but skipped `hc.down`: the next block runs it inside
    /// `fused_hc_down_up_mix_tc_b8_v21_sm120`.
    pub(in crate::gpu_engine) v21_down_pending: bool,
    /// Which `hc_streams` buffer is live. Only the out-of-place V14 HC kernel moves it to `Alt`,
    /// and V14 launches come in per-layer pairs, so every layer ends back on `Primary`.
    pub(in crate::gpu_engine) streams: HcBufSlot,
    /// When `true` (Upgrade 1 prefill `b >= 128` across Layers 1..39), `hc_streams_bf16` lives
    /// in `s.hc_normed_alt` and both BF16 `hc_normed` ping-pong slots live inside `s.hc_normed`.
    pub(in crate::gpu_engine) bf16_prefill: bool,
    pub(in crate::gpu_engine) inject_alpha_ready: bool,
    pub(in crate::gpu_engine) inject_alpha_clean: bool,
    pub(in crate::gpu_engine) sh_gate_clean: bool,
}

#[cfg(any(feature = "cuda", test))]
impl HcPingPongState {
    pub(in crate::gpu_engine) fn primary() -> Self {
        Self {
            slot: HcBufSlot::Primary,
            next_norm_down_done: false,
            v21_down_pending: false,
            streams: HcBufSlot::Primary,
            bf16_prefill: false,
            inject_alpha_ready: false,
            inject_alpha_clean: false,
            sh_gate_clean: false,
        }
    }

    pub(in crate::gpu_engine) fn enter_bf16_prefill(&mut self) {
        self.slot = HcBufSlot::Primary;
        self.next_norm_down_done = true;
        self.v21_down_pending = false;
        self.streams = HcBufSlot::Primary;
        self.bf16_prefill = true;
        self.inject_alpha_ready = false;
        self.inject_alpha_clean = false;
        self.sh_gate_clean = false;
    }

    pub(in crate::gpu_engine) fn exit_bf16_prefill(&mut self) {
        self.bf16_prefill = false;
        self.next_norm_down_done = false;
        self.v21_down_pending = false;
        self.inject_alpha_ready = false;
        self.inject_alpha_clean = false;
        self.sh_gate_clean = false;
    }

    /// Consumes the pending fused `norm + down` flag when entering `launch_hc_mix`, returning
    /// `true` if `hc_normed` (in `self.slot`) and `hc_low` are already populated.
    pub(in crate::gpu_engine) fn consume_hc_mix(&mut self) -> bool {
        let already_done = self.next_norm_down_done;
        self.next_norm_down_done = false;
        already_done
    }

    /// Records a completed V7 `fused_hc_inject_rmsnorm_fp16_*` + `small_n_batched` launch,
    /// flipping the `hc_normed` ping-pong slot and marking the next HC block's `norm + down` done.
    pub(in crate::gpu_engine) fn advance_fused_inject_norm_down(&mut self) {
        self.slot = self.slot.flipped();
        self.next_norm_down_done = true;
    }

    /// Records a V7 inject + norm whose `hc.down` is deferred to the next block's V21 fused
    /// down + up_mix: `hc_normed` flips and `s.x_bf16_tmp` holds the FP16 normed streams.
    pub(in crate::gpu_engine) fn advance_inject_norm_defer_down_v21(&mut self) {
        self.advance_fused_inject_norm_down();
        self.v21_down_pending = true;
    }

    /// Consumes the deferred-down flag when entering `launch_hc_mix`.
    pub(in crate::gpu_engine) fn take_v21_down_pending(&mut self) -> bool {
        std::mem::take(&mut self.v21_down_pending)
    }
}

// ============================================================================================
// Wave 3B: tenant-scoped VRAM vision cache, live L1 bake, V14 kernel selection, chained V14
// drafts, single verify readback, bucketed concurrent decode graphs.
// ============================================================================================

/// `true` unless the variable is set to `0` / `false` / `off` (default-on switches such as
/// `QWEN4_V14_MEGA_FUSION`, `QWEN4_V14_CHAINED_DRAFTS`, `QWEN4_CONCURRENT_GRAPHS`).
pub fn parse_default_on_env(raw: Option<&str>) -> bool {
    !raw.map(str::trim)
        .is_some_and(|v| v == "0" || v.eq_ignore_ascii_case("false") || v.eq_ignore_ascii_case("off"))
}

/// Default-off boolean env var: only `1|true|on` (any case, trimmed) enables it.
pub fn parse_default_off_env(raw: Option<&str>) -> bool {
    raw.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "on"))
}

#[cfg(any(feature = "cuda", test))]
/// VRAM vision cache key: tenant scope (`None` = anonymous shared scope) plus the raw-image
/// SHA-256. Scoping VRAM like L3 means a VRAM hit can never let one tenant skip the ViT on
/// another tenant's upload, which used to leave the second tenant's L3 scope empty.
pub(crate) type VramVisionKey = (Option<String>, [u8; 32]);

#[cfg(any(feature = "cuda", test))]
/// Builds the [`VramVisionKey`]. Without a SHA-256 (requests with no hashed image inputs) the
/// 64-bit `content_hash` fills the first 8 bytes, the rest stay zero.
pub(crate) fn vram_vision_key(
    tenant: Option<&str>,
    sha256: Option<&[u8; 32]>,
    content_hash: u64,
) -> VramVisionKey {
    let digest = sha256.copied().unwrap_or_else(|| {
        let mut d = [0u8; 32];
        d[..8].copy_from_slice(&content_hash.to_le_bytes());
        d
    });
    (tenant.map(str::to_string), digest)
}

#[cfg(any(feature = "cuda", test))]
/// One owner's hold on a device image entry: the run that cached or reused it (`None` for
/// requests that name no run) and when that hold lapses.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct VisionRunClaim {
    pub run_id: Option<String>,
    pub expires_at: std::time::Instant,
}
pub const V16_MOE_DOWN_BF16_SLOT: &str = "moe_nvfp4_down_reduce_bf16slot_v16_sm120";
pub const V32_MOE_DOWN_BF16_SLOT: &str = "moe_nvfp4_down_reduce_bf16slot_v32_sm120";
pub const V32_MOE_DOWN_ATOMIC: &str = "moe_nvfp4_down_atomic_v32_sm120";
pub const V33_GDN_VERIFY: &str = "gdn_verify_pingpong_multi_slot_v33_sm120";
pub const V33_QUANTIZE_FP16: &str = "nvfp4_quantize_rows_fp16_v33_sm120";
pub const V33_HC_UP_MIX_WIDE: &str = "fused_hc_up_mix_nvfp4_wide_v33_sm120";
pub const V33_MOE_GATE_UP: &str = "moe_nvfp4_gate_up_swiglu_v33_sm120";
pub const V16_MOE_REDUCE_BF16_SLOT: &str = "moe_reduce_8slots_shared_bf16_v16_sm120";

/// Vocab split count (`nvb`) for `lmhead_nvfp4_w4a4_topk32_v30_sm120` on 48-SM GB10 UMA:
/// uses 96 splits at `B <= 64` (2.0 CTAs/SM on all 48 SMs vs 32 CTAs leaving 16 SMs idle) and
/// 48 splits at `65..=256` (exact 2.0/4.0 waves on 48 SMs, zero tail), always fitting inside the
/// existing `b_max * 32` stage-1 buffer. Discrete GPUs keep `V29_LMHEAD_V_BLOCKS` (32).
pub fn v33_lmhead_v_blocks(b: usize, b_max: usize, unified_memory: bool) -> usize {
    v33_lmhead_v_blocks_for_sm(b, b_max, unified_memory, if unified_memory { 48 } else { 32 })
}

/// SM-aware vocab split count (`nvb`) for `lmhead_nvfp4_w4a4_topk32_v30_sm120` and masked `v31`:
/// - On wide discrete Blackwell GPUs (`!unified_memory && sm_count >= 120`, e.g. 170-SM RTX 5090),
///   unstarves all 170 SMs (`340` CTAs at `b <= 48`, `170` CTAs at `b <= 96`, `128`/`64` for larger
///   batches) within `V30_LM_MAX_SPLITS = 340` and the existing `b_max * 32` stage-1 buffer.
/// - On 48-SM GB10 UMA, preserves exact `96` (`b <= 64`) / `48` (`b <= 256`) / `32` splits.
pub fn v33_lmhead_v_blocks_for_sm(
    b: usize,
    b_max: usize,
    unified_memory: bool,
    sm_count: usize,
) -> usize {
    let cap_slots = b_max.saturating_mul(V29_LMHEAD_V_BLOCKS);
    if b == 0 {
        return V29_LMHEAD_V_BLOCKS;
    }
    if !unified_memory && sm_count >= 120 {
        let two_wave = sm_count.saturating_mul(2).min(564);
        let one_wave = sm_count.min(564);
        let half_wave = (sm_count / 2).max(64);
        let candidates = if b <= 64 {
            [two_wave, 256, one_wave, 128, 64, V29_LMHEAD_V_BLOCKS]
        } else if b <= 128 {
            [one_wave, 128, half_wave, 64, V29_LMHEAD_V_BLOCKS, V29_LMHEAD_V_BLOCKS]
        } else {
            [half_wave, 64, V29_LMHEAD_V_BLOCKS, V29_LMHEAD_V_BLOCKS, V29_LMHEAD_V_BLOCKS, V29_LMHEAD_V_BLOCKS]
        };
        for target in candidates {
            if target >= V29_LMHEAD_V_BLOCKS && b.saturating_mul(target) <= cap_slots {
                return target;
            }
        }
        return V29_LMHEAD_V_BLOCKS;
    }
    if !unified_memory {
        return V29_LMHEAD_V_BLOCKS;
    }
    let target = if b <= 64 {
        96
    } else if b <= 256 {
        48
    } else {
        V29_LMHEAD_V_BLOCKS
    };
    if b.saturating_mul(target) <= cap_slots {
        target
    } else {
        V29_LMHEAD_V_BLOCKS
    }
}

/// Fails startup on GB10 (`unified_memory == true`) when the loaded cubin is missing the V33 ABI
/// (e.g. an obsolete `qwen4_sm121.cubin` compiled from `qwen4_sm121.cu` alone).
pub fn validate_gb10_v33_cubin(
    unified_memory: bool,
    v33_loaded: bool,
    cubin_path: &std::path::Path,
) -> anyhow::Result<()> {
    if unified_memory && !v33_loaded {
        anyhow::bail!(
            "GB10 startup requires V33 kernel ABI in {} (compile qwen4_sm120.cu with `-gencode arch=compute_121a,code=sm_121a -DQWEN4_ENABLE_PDL`; obsolete qwen4_sm121.cubin is not supported)",
            cubin_path.display()
        );
    }
    Ok(())
}

/// Frozen V16 kernel ABI: `(name, parameter count)`.
pub const V16_KERNEL_ABI: [(&str, usize); 4] = [
    (V16_DFLASH2_GEMV_FP8_B8, 8),
    (V16_SHORTLIST_LMHEAD_TOPK_B8, 11),
    (V16_MOE_DOWN_BF16_SLOT, 10),
    (V16_MOE_REDUCE_BF16_SLOT, 5),
];

pub fn v16_moe_down_bf16slot_launch(b: i32) -> LaunchDims {
    ((256, (8 * b.max(1) as u32).min(128), 1), (256, 1, 1))
}

/// Wave V9 (`V32`) 16-lane half-warp `uint4` + SMEM-cached MoE down_proj: 64 rows/CTA -> 32 x-tiles.
pub fn v32_moe_down_bf16slot_launch(b: i32) -> LaunchDims {
    ((32, (8 * b.max(1) as u32).min(128), 1), (256, 1, 1))
}

pub fn v16_moe_reduce_bf16slot_launch(b: i32) -> LaunchDims {
    ((8, b.max(1) as u32, 1), (256, 1, 1))
}

/// Presence flags for the V16 kernels (all optional: older cubins keep the V15 paths).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize)]
pub struct V16KernelsLoaded {
    pub dflash2_fp8_gemv: bool,
    pub shortlist_lmhead_b8: bool,
    /// Both BF16-slot MoE kernels (down + reduce).
    pub moe_bf16_slot: bool,
}

/// Wave 6B environment switches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Wave6bKnobs {
    /// `QWEN4_DFLASH2_SYNC_MTP` (default off): keep syncing the MTP KV in rounds DFlash2 owns.
    pub dflash2_sync_mtp: bool,
    /// `QWEN4_DFLASH2_FP8` (default on): FP8 E4M3 per-row DFlash2 linears.
    pub dflash2_fp8: bool,
    /// `QWEN4_DFLASH2_SHORTLIST` (default on): 32K shortlist `lm_head` in the draft graph.
    pub dflash2_shortlist: bool,
    /// `QWEN4_V16_MOE_BF16_SLOT` (default on): BF16 expert-major slot outputs.
    pub v16_moe_bf16_slot: bool,
    /// `QWEN4_CUBLASLT_PROJS` (default off): unfused `cuBLASLt` GDN / QKV projections.
    pub cublaslt_projs: bool,
}

impl Wave6bKnobs {
    pub fn from_lookup(get: impl Fn(&str) -> Option<String>) -> Self {
        let on = |name: &str| parse_default_on_env(get(name).as_deref());
        let off = |name: &str| parse_default_off_env(get(name).as_deref());
        Self {
            dflash2_sync_mtp: off("QWEN4_DFLASH2_SYNC_MTP"),
            dflash2_fp8: on("QWEN4_DFLASH2_FP8"),
            dflash2_shortlist: on("QWEN4_DFLASH2_SHORTLIST"),
            v16_moe_bf16_slot: on("QWEN4_V16_MOE_BF16_SLOT"),
            cublaslt_projs: off("QWEN4_CUBLASLT_PROJS"),
        }
    }
}

/// Quantizes `[n, k]` little-endian BF16 rows to FP8 E4M3 with one f32 scale per row
/// (`absmax / 448`, floored at `1e-12` so an all-zero row stays zero).
pub fn quantize_rows_fp8_e4m3(w_bf16: &[u8], n: usize, k: usize) -> (Vec<u8>, Vec<f32>) {
    let mut q = vec![0u8; n * k];
    let mut scales = vec![0f32; n];
    quantize_rows_fp8_e4m3_into(w_bf16, k, &mut q, &mut scales);
    (q, scales)
}

/// [`quantize_rows_fp8_e4m3`] into caller buffers (`out_scales.len()` rows), split across
/// threads by row because the 5 DFlash2 layers hold 236M weights.
pub fn quantize_rows_fp8_e4m3_into(
    w_bf16: &[u8],
    k: usize,
    out_q: &mut [u8],
    out_scales: &mut [f32],
) {
    let rows = out_scales.len();
    assert_eq!(w_bf16.len(), rows * k * 2, "BF16 source size");
    assert_eq!(out_q.len(), rows * k, "FP8 destination size");
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    let chunk_rows = rows.div_ceil(threads).max(1);
    std::thread::scope(|scope| {
        for ((src, q), sc) in w_bf16
            .chunks(chunk_rows * k * 2)
            .zip(out_q.chunks_mut(chunk_rows * k))
            .zip(out_scales.chunks_mut(chunk_rows))
        {
            scope.spawn(move || {
                for ((src_row, q_row), scale_out) in
                    src.chunks(k * 2).zip(q.chunks_mut(k)).zip(sc.iter_mut())
                {
                    let val = |c: &[u8]| f32::from_bits(u32::from(u16::from_le_bytes([c[0], c[1]])) << 16);
                    let absmax = src_row.chunks(2).fold(0.0f32, |m, c| m.max(val(c).abs()));
                    let scale = (absmax / DFLASH2_FP8_MAX).max(1e-12);
                    for (dst, c) in q_row.iter_mut().zip(src_row.chunks(2)) {
                        *dst = qwen4_weights::f32_to_fp8_e4m3(val(c) / scale);
                    }
                    *scale_out = scale;
                }
            });
        }
    });
}

impl V17TcGate {
    pub fn batch_ok(self, b: i32) -> bool {
        self.enabled && (self.min_b..=8).contains(&b)
    }
}

/// Dense NVFP4 GEMV at `B = min_b..=8` (`gdn_out_proj` / `full_attn_o_proj` `[2048, 4096]`).
pub fn should_use_v17_tc_dense(
    tc: V17TcGate,
    use_sm120: bool,
    b: i32,
    n: i32,
    k: i32,
    has_kernel: bool,
) -> bool {
    tc.batch_ok(b) && use_sm120 && has_kernel && n % 16 == 0 && k % 64 == 0 && n >= 1024
}

/// 4-CTA DSMEM split-K dense NVFP4 TC GEMV on 188-SM PRO 6000 for `N <= 2048, K >= 1024`
/// (`gdn_out` and `o_proj` `[2048, 4096]`, 40 calls/step), launching 512 CTAs instead of 128.
pub fn should_use_v36_tc_dense_splitk_cluster4(
    tc: V17TcGate,
    use_sm120: bool,
    sm_count: usize,
    b: i32,
    n: i32,
    k: i32,
    has_kernel: bool,
) -> bool {
    should_use_v17_tc_dense(tc, use_sm120, b, n, k, has_kernel)
        && sm_count >= 180
        && n <= 2048
        && k >= 1024
        && k % 256 == 0
}

/// `hc.down` (`K = 8192`, `N <= 512` even) at `B = 1..=8`.
pub fn should_use_v17_hc_down(
    v17_tc: bool,
    use_sm120: bool,
    b: i32,
    n: i32,
    k: i32,
    has_kernel: bool,
) -> bool {
    v17_tc && use_sm120 && has_kernel && (1..=8).contains(&b) && k == 8192 && n % 2 == 0 && n <= 512
}

/// GDN `in_proj` 4-way + conv at `B = min_b..=8` (never the per-slot multi-slot forward);
/// `n` is `(n_qkv, n_z)`.
pub fn should_use_v17_gdn_4way(
    tc: V17TcGate,
    use_sm120: bool,
    b: i32,
    n: (i32, i32),
    k: i32,
    multi_slot: bool,
    has_kernel: bool,
) -> bool {
    tc.batch_ok(b)
        && use_sm120
        && has_kernel
        && !multi_slot
        && n.0 % 16 == 0
        && n.1 % 16 == 0
        && k % 64 == 0
}

/// Full-attention QKV 3-way at `B = min_b..=8`; `n` is `(n_q, n_k, n_v)`.
pub fn should_use_v17_qkv_3way(
    tc: V17TcGate,
    use_sm120: bool,
    b: i32,
    n: (i32, i32, i32),
    k: i32,
    has_kernel: bool,
) -> bool {
    tc.batch_ok(b)
        && use_sm120
        && has_kernel
        && n.0 % 16 == 0
        && n.1 % 16 == 0
        && n.2 % 16 == 0
        && k % 64 == 0
}

/// MoE prelude top-8 router + shared down at `B = min_b..=8`.
pub fn should_use_v17_top8_shared_down(tc: V17TcGate, use_sm120: bool, b: i32, has_kernel: bool) -> bool {
    tc.batch_ok(b) && use_sm120 && has_kernel
}

/// Presence flags for the V17 kernels (all optional: older cubins keep the V7 / V14.1 / V16 paths).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize)]
pub struct V17KernelsLoaded {
    pub tc_gemv_b8: bool,
    pub gdn_4way_conv_tc_b8: bool,
    pub qkv_3way_tc_b8: bool,
    pub hc_down_k8192_b8: bool,
    pub dflash2_gemv_fp8_tc_b8: bool,
    pub top8_shared_down: bool,
}

/// Wave 7B environment switches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Wave7bKnobs {
    /// `QWEN4_V17_TC` (default on): V17 tensor-core decode kernels when loaded.
    pub v17_tc: bool,
    /// `QWEN4_ADAPTIVE_B` (default on): shallower DFlash2 verify inside `<think>` prose.
    pub adaptive_b: bool,
}

impl Wave7bKnobs {
    pub fn from_lookup(get: impl Fn(&str) -> Option<String>) -> Self {
        let on = |name: &str| parse_default_on_env(get(name).as_deref());
        Self {
            v17_tc: on("QWEN4_V17_TC"),
            adaptive_b: on("QWEN4_ADAPTIVE_B"),
        }
    }
}

/// Wave 7B fields `/debug/profile` adds next to the V16 fields.
pub fn v17_profile_fields(
    v17: V17KernelsLoaded,
    v17_tc: bool,
    adaptive_b: bool,
    engram_on_network_fs: bool,
) -> serde_json::Value {
    serde_json::json!({
        "v17_kernels_loaded": v17,
        "v17_tc": v17_tc,
        "adaptive_b": adaptive_b,
        "engram_on_network_fs": engram_on_network_fs,
    })
}

// ============================================================================================
// Wave 8B: warm Engram RAM cache, V17 TC minimum batch, independent V14 GDN fuse, V18 kernels.
// ============================================================================================

/// Wave 8B environment switches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Wave8bKnobs {
    /// `QWEN4_V17_TC_MIN_B` (`2..=8`, default `5`): smallest `B` the `m16n8k16` NVFP4
    /// target-decode kernels (V17 and V18) run at.
    pub v17_tc_min_b: i32,
    /// `QWEN4_V18_TC` (default on): V18 tensor-core kernels when loaded.
    pub v18_tc: bool,
    /// `QWEN4_V18_LMHEAD_TC` (default off: live RTX 5090 measured V16 batched lm_head faster at
    /// 239/339 us vs 353/371 us, while V18 shortlist lm_head stays gated by `v18_tc`).
    pub v18_lmhead_tc: bool,
    /// `QWEN4_ENGRAM_RAM_CACHE` (`None` when unset): forces the in-RAM FP8 Engram row cache on or
    /// off; unset, it follows the filesystem and policy (see [`should_alloc_hot_engram_cache`]).
    pub engram_ram_cache: Option<bool>,
}

impl Wave8bKnobs {
    pub fn from_lookup(get: impl Fn(&str) -> Option<String>) -> Self {
        let on = |name: &str| parse_default_on_env(get(name).as_deref());
        let off = |name: &str| parse_default_off_env(get(name).as_deref());
        Self {
            v17_tc_min_b: parse_v17_tc_min_b_env(get("QWEN4_V17_TC_MIN_B").as_deref()),
            v18_tc: on("QWEN4_V18_TC"),
            v18_lmhead_tc: off("QWEN4_V18_LMHEAD_TC"),
            engram_ram_cache: get("QWEN4_ENGRAM_RAM_CACHE").map(|v| parse_default_on_env(Some(&v))),
        }
    }
}

/// `true` when the engine runs the Blackwell `sm_120`/`sm_121` Tensor Core kernels:
/// discrete Blackwell GPUs with `>= 96` SMs (RTX 5090, RTX PRO 6000), unified-memory Blackwell
/// SoCs with `>= 48` SMs (GB10 DGX Spark), or explicit `QWEN4_FORCE_SM120=1` (`force`).
pub fn resolve_use_sm120(unified_memory: bool, sm_count: usize, force: bool) -> bool {
    (!unified_memory && sm_count >= 96)
        || (unified_memory && sm_count >= qwen4_core::GB10_SM_COUNT)
        || force
}

pub const V18_HC_DOWN_SPLITK: &str = "hc_down_nvfp4_tc_splitk_v18_sm120";
pub const V18_HC_UP_MIX_TC_B8: &str = "fused_hc_up_mix_tc_b8_v18_sm120";
pub const V18_ROUTER_SHARED_GU_TC_B8: &str = "fused_router_and_shared_gate_up_tc_b8_v18_sm120";
pub const V18_TOP8_SHARED_DOWN: &str = "fused_top8_and_shared_down_v18_sm120";
pub const V18_LMHEAD_TOPK_TC_B8: &str = "gemv_nvfp4_lmhead_topk_tc_b8_v18_sm120";

/// Frozen V18 kernel ABI: `(name, parameter count)`. `hc_down` adds split-K partials + per-tile
/// done counters to the V17 `hc_down` arguments; the router / top-8 pair passes the shared gate
/// as one scalar per row; the other four take exactly the arguments of the kernel they replace
/// (`fused_hc_up_mix_nvfp4_v7_sm120`, `dflash2_gemv_bf16_b8_v15_sm120`,
/// `gemv_nvfp4_lmhead_topk_batched_sm120`, `gemv_nvfp4_shortlist_lmhead_topk_b8_v16_sm120`).
pub const V18_KERNEL_ABI: [(&str, usize); 7] = [
    (V18_HC_DOWN_SPLITK, 9),
    (V18_HC_UP_MIX_TC_B8, 8),
    (V18_ROUTER_SHARED_GU_TC_B8, 16),
    (V18_TOP8_SHARED_DOWN, 10),
    (V18_DFLASH2_GEMV_BF16_TC_B8, 7),
    (V18_LMHEAD_TOPK_TC_B8, 10),
    (V18_SHORTLIST_LMHEAD_TOPK_TC_B8, 11),
];

/// Split-K slices of `hc_down_nvfp4_tc_splitk_v18_sm120` (`grid.y`).
pub(in crate::gpu_engine) const V18_HC_DOWN_SPLITS: u32 = 8;
/// `[8 split-K][8 rows][HC_LOWRANK]` f32 partials of the V18 `hc_down`.
pub const V18_HC_LOW_PARTIALS_BYTES: usize =
    V18_HC_DOWN_SPLITS as usize * MAX_DECODE_BATCH * qwen4_core::HC_LOWRANK * 4;
/// One `u32` done counter per 16-row `hc_down` tile (`HC_LOWRANK / 16`); the kernel resets it.
pub const V18_HC_DOWN_DONE_BYTES: usize = 16 * 4;

/// `hc_down_nvfp4_tc_splitk_v18_sm120`: 16-row tiles x 8 split-K slices.
pub fn v18_hc_down_splitk_launch(n: usize) -> LaunchDims {
    (((n as u32).div_ceil(V17_TC_ROWS_PER_BLOCK), V18_HC_DOWN_SPLITS, 1), (128, 1, 1))
}

/// `fused_hc_up_mix_tc_b8_v18_sm120`: 128 blocks of 128 threads.
pub fn v18_hc_up_mix_launch() -> LaunchDims {
    ((128, 1, 1), (128, 1, 1))
}

/// `fused_router_and_shared_gate_up_tc_b8_v18_sm120`: 16 router tiles + 16-row shared tiles +
/// one parallel shared-gate block (49 CTAs fit in 1.00 wave at 4 CTAs/SM = 192 slots on GB10;
/// live GB10 A/B proved 49 parallel CTAs = 12.1 us beats serializing on CTA 0 = 14.6 us).
pub fn v18_router_shared_gu_launch(n_sh: usize) -> LaunchDims {
    ((16 + (n_sh as u32).div_ceil(V17_TC_ROWS_PER_BLOCK) + 1, 1, 1), (128, 1, 1))
}

/// `fused_top8_and_shared_down_v18_sm120`: `b` router blocks + 128 shared-down blocks.
pub fn v18_top8_shared_down_launch(b: usize) -> LaunchDims {
    ((b as u32 + 128, 1, 1), (128, 1, 1))
}

/// `gemv_nvfp4_lmhead_topk_tc_b8_v18_sm120`: one block per Stage-1 partial
/// ([`V12_FULL_LMHEAD_TOPK_PARTIALS`]), so Stage 2 reduces the same partial count.
pub fn v18_lmhead_topk_launch() -> LaunchDims {
    ((V12_FULL_LMHEAD_TOPK_PARTIALS as u32, 1, 1), (128, 1, 1))
}

/// V18 split-K `hc.down` (`K = 8192`, `N = HC_LOWRANK`) at `B = min_b..=8`.
pub fn should_use_v18_hc_down(
    v18_tc: bool,
    use_sm120: bool,
    b: i32,
    min_b: i32,
    n: i32,
    k: i32,
    has_kernel: bool,
) -> bool {
    V17TcGate { enabled: v18_tc, min_b }.batch_ok(b)
        && use_sm120
        && has_kernel
        && k == 8192
        && n == qwen4_core::HC_LOWRANK as i32
}

/// V18 tensor-core HC up + mix at `B = min_b..=8`.
pub fn should_use_v18_hc_up_mix(v18_tc: bool, use_sm120: bool, b: i32, min_b: i32, has_kernel: bool) -> bool {
    V17TcGate { enabled: v18_tc, min_b }.batch_ok(b) && use_sm120 && has_kernel
}

/// V18 router + shared gate/up and its paired top-8 + shared down at `B = min_b..=8`;
/// `has_both` is both kernels loaded (one never runs without the other: they hand over
/// `sh_gate_scalar`).
pub fn should_use_v18_router_shared_pair(
    v18_tc: bool,
    use_sm120: bool,
    b: i32,
    min_b: i32,
    n_sh: i32,
    k: i32,
    has_both: bool,
) -> bool {
    V17TcGate { enabled: v18_tc, min_b }.batch_ok(b)
        && use_sm120
        && has_both
        && n_sh % 16 == 0
        && k % 64 == 0
}

/// V18 full `lm_head` + Stage-1 Top-K at `B = min_b..=8`.
pub fn should_use_v18_lmhead_topk(
    v18_tc: bool,
    use_sm120: bool,
    b: i32,
    min_b: i32,
    k: i32,
    has_kernel: bool,
) -> bool {
    V17TcGate { enabled: v18_tc, min_b }.batch_ok(b) && use_sm120 && has_kernel && k % 64 == 0
}

/// Presence flags for the V18 kernels (all optional: older cubins keep the V17 / V16 paths).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize)]
pub struct V18KernelsLoaded {
    pub hc_down_splitk: bool,
    pub hc_up_mix_tc_b8: bool,
    pub router_shared_gu_tc_b8: bool,
    pub top8_shared_down: bool,
    pub dflash2_gemv_bf16_tc_b8: bool,
    pub lmhead_topk_tc_b8: bool,
    pub shortlist_lmhead_topk_tc_b8: bool,
}

/// Wave 8B fields `/debug/profile` adds next to the V17 fields.
pub fn v18_profile_fields(
    v18: V18KernelsLoaded,
    v18_tc: bool,
    v17_tc_min_b: i32,
    engram_ram_cache_bytes: usize,
) -> serde_json::Value {
    serde_json::json!({
        "v18_kernels_loaded": v18,
        "v18_tc": v18_tc,
        "v17_tc_min_b": v17_tc_min_b,
        "engram_ram_cache_bytes": engram_ram_cache_bytes,
    })
}

// ============================================================================================
// Wave 9B: V19 MoE zero-barrier pair, V19 GDN 4-way, V19 stochastic lm_head, DFlash2 NVFP4.
// ============================================================================================

/// Wave 9B environment switches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Wave9bKnobs {
    /// `QWEN4_V19` (default on): V19 target-decode and MoE-fusion kernels when loaded.
    pub v19: bool,
    /// `QWEN4_DFLASH2_NVFP4` (default off): NVFP4 block-16 DFlash2 linears when the V19 DFlash2
    /// NVFP4 kernels are loaded (otherwise the V16 FP8 / V15 BF16 linears). Off because on
    /// RTX 5090 it lowered `math2` acceptance (`0.751 -> 0.717`) without a faster draft.
    pub dflash2_nvfp4: bool,
    /// `QWEN4_V19_GDN` (default off): the V19 GDN `in_proj` 4-way + conv. Off because on
    /// RTX 5090 it measured `581.7 us` against the V17 kernel's `465.3 us`.
    pub v19_gdn: bool,
}

impl Wave9bKnobs {
    pub fn from_lookup(get: impl Fn(&str) -> Option<String>) -> Self {
        let on = |name: &str| parse_default_on_env(get(name).as_deref());
        let off = |name: &str| parse_default_off_env(get(name).as_deref());
        Self {
            v19: on("QWEN4_V19"),
            dflash2_nvfp4: off("QWEN4_DFLASH2_NVFP4"),
            v19_gdn: off("QWEN4_V19_GDN"),
        }
    }
}

pub const V19_MOE_DOWN_ATOMIC: &str = "moe_nvfp4_down_atomic_v19_sm120";
pub const V19_GDN_4WAY_CONV_TC_B8: &str = "fused_gdn_in_proj_4way_conv_tc_b8_v19_sm120";
pub const V19_LMHEAD_TOPK_FAST: &str = "gemv_nvfp4_lmhead_topk_fast_v19_sm120";

/// Frozen V19 kernel ABI: `(name, parameter count)`.
pub const V19_KERNEL_ABI: [(&str, usize); 6] = [
    (V19_MOE_DOWN_ATOMIC, 10),
    (V19_GDN_4WAY_CONV_TC_B8, 24),
    (V19_LMHEAD_TOPK_FAST, 10),
    (V19_DFLASH2_GEMV_NVFP4_TC_B8, 9),
    (V19_DFLASH2_GATE_UP_SWIGLU_NVFP4_TC_B8, 11),
    (V19_DFLASH2_CONV_RMSNORM, 11),
];

/// `moe_nvfp4_down_atomic_v19_sm120`: 128 column tiles x one `grid.y` per active expert group.
pub fn v19_moe_down_atomic_launch(b: usize) -> LaunchDims {
    ((128, (8 * b as u32).min(128), 1), (256, 1, 1))
}

/// `fused_gdn_in_proj_4way_conv_tc_b8_v19_sm120`: 16-row tiles for each of `qkv` / `z` / `a` / `b`.
pub fn v19_gdn_4way_tc_launch(n_qkv: usize, n_z: usize, n_a: usize, n_b: usize) -> LaunchDims {
    let tiles: u32 = [n_qkv, n_z, n_a, n_b]
        .iter()
        .map(|&n| (n as u32).div_ceil(V17_TC_ROWS_PER_BLOCK))
        .sum();
    ((tiles, 1, 1), (128, 1, 1))
}

/// `gemv_nvfp4_lmhead_topk_fast_v19_sm120`: one 256-thread block per Stage-1 partial.
pub fn v19_lmhead_topk_fast_launch() -> LaunchDims {
    ((V12_FULL_LMHEAD_TOPK_PARTIALS as u32, 1, 1), (256, 1, 1))
}

/// V19 MoE zero-barrier pair (top-8 + groups + shared down, then atomic routed down) at
/// `B = min_b..=8`. It replaces the V18 Stage 2, the V13 group build and the V16 reduce of the
/// V15 expert-major path, so it needs the V18 router pair and the V15 expert-major path.
/// `v19` is `QWEN4_V19` with the `QWEN4_V17_TC_MIN_B` window.
pub fn should_use_v19_moe_fused_pair(
    v19: V17TcGate,
    v18_router_pair_used: bool,
    v15_moe_active: bool,
    use_sm120: bool,
    b: i32,
    has_both: bool,
    _multi_slot: bool,
) -> bool {
    v19.batch_ok(b) && v18_router_pair_used && v15_moe_active && use_sm120 && has_both
}

/// The V19 GDN 4-way batch window: `QWEN4_V19` and `QWEN4_V19_GDN` (default off, it measured
/// `+116.4 us` against the V17 kernel on RTX 5090) with the `QWEN4_V17_TC_MIN_B` window.
pub fn v19_gdn_gate(v19: V17TcGate, v19_gdn: bool) -> V17TcGate {
    V17TcGate {
        enabled: v19.enabled && v19_gdn,
        min_b: v19.min_b,
    }
}

/// V19 GDN `in_proj` 4-way + conv at `B = min_b..=8`; `n` is `(n_qkv, n_z, n_a, n_b)`.
/// `v19` is [`v19_gdn_gate`], so the kernel only runs with `QWEN4_V19_GDN` on.
pub fn should_use_v19_gdn_4way(
    v19: V17TcGate,
    use_sm120: bool,
    b: i32,
    n: (i32, i32, i32, i32),
    k: i32,
    multi_slot: bool,
    has_kernel: bool,
) -> bool {
    v19.batch_ok(b)
        && use_sm120
        && has_kernel
        && !multi_slot
        && n.0 % 16 == 0
        && n.1 % 16 == 0
        && n.2 % 16 == 0
        && n.3 % 16 == 0
        && k % 64 == 0
}

/// V19 fast full `lm_head` + Stage-1 Top-K for the stochastic (`top_k > 1`) verify at
/// `B = 5..=8`; greedy and the specialized `B = 2` / `B = 4` kernels stay as they are.
pub fn should_use_v19_lmhead_fast(
    v19: bool,
    use_sm120: bool,
    b: i32,
    top_k: i32,
    use_v18_lmhead_tc: bool,
    has_kernel: bool,
) -> bool {
    v19 && use_sm120 && has_kernel && top_k > 1 && (5..=8).contains(&b) && !use_v18_lmhead_tc
}

/// Presence flags for the V19 kernels (all optional: older cubins keep the V18 / V17 / V16 paths).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize)]
pub struct V19KernelsLoaded {
    pub moe_down_atomic: bool,
    pub gdn_4way_conv_tc_b8: bool,
    pub lmhead_topk_fast: bool,
    pub dflash2_gemv_nvfp4_tc_b8: bool,
    pub dflash2_gate_up_swiglu_nvfp4_tc_b8: bool,
    pub dflash2_conv_rmsnorm: bool,
}

/// Wave 9B fields `/debug/profile` adds next to the V18 fields.
pub fn v19_profile_fields(
    v19_loaded: V19KernelsLoaded,
    v19: bool,
    dflash2_nvfp4: bool,
    dflash2_graph_shortlist_us: Option<f64>,
) -> serde_json::Value {
    serde_json::json!({
        "v19_kernels_loaded": v19_loaded,
        "v19": v19,
        "dflash2_nvfp4": dflash2_nvfp4,
        "dflash2_graph_shortlist_us": dflash2_graph_shortlist_us,
    })
}

// ============================================================================================
// Wave 10B: V20 parallel-router MoE top-8, V20 GQA tensor-core FlashDecoding, DFlash2
// per-component profile.
// ============================================================================================

/// Wave 10B environment switches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Wave10bKnobs {
    /// `QWEN4_V20` (default on): every V20 kernel when loaded.
    pub v20: bool,
    /// `QWEN4_V20_ATTN_TC` (default on, and off whenever `QWEN4_V20=0`): the V20 GQA
    /// tensor-core FlashDecoding full attention when loaded.
    pub v20_attn_tc: bool,
}

impl Wave10bKnobs {
    pub fn from_lookup(get: impl Fn(&str) -> Option<String>) -> Self {
        let on = |name: &str| parse_default_on_env(get(name).as_deref());
        let v20 = on("QWEN4_V20");
        Self {
            v20,
            v20_attn_tc: v20 && on("QWEN4_V20_ATTN_TC"),
        }
    }
}

pub const V20_TOP8_GROUPS_SHARED_DOWN: &str = "fused_top8_groups_and_shared_down_v20_sm120";
pub const V20_FULL_ATTN_DECODE_FP8_TC_B8: &str = "full_attn_decode_fp8_tc_b8_v20_sm120";

/// Frozen V20 kernel ABI: `(name, parameter count)`. The top-8 kernel takes the V19 top-8
/// arguments plus the self-resetting `router_done` arrival counter before `B`; the attention
/// kernel takes exactly the arguments of `fused_full_attn_decode_fp8_d256_batched_devpos`.
pub const V20_KERNEL_ABI: [(&str, usize); 2] = [
    (V20_TOP8_GROUPS_SHARED_DOWN, 15),
    (V20_FULL_ATTN_DECODE_FP8_TC_B8, 13),
];

/// Split-KV splits of the V20 attention: the full `MAX_SPLITKV_SPLITS` of `splitkv_out`.
pub const V20_FULL_ATTN_TC_SPLITS: i32 = 16;

/// `fused_top8_groups_and_shared_down_v20_sm120`: `b` parallel router blocks + 128
/// shared-down blocks.
pub fn v20_top8_groups_shared_down_launch(b: usize) -> LaunchDims {
    ((b as u32 + 128, 1, 1), (128, 1, 1))
}

/// `full_attn_decode_fp8_tc_b8_v20_sm120`: 2 KV heads x `num_splits` x one block per pair of
/// batch rows (GQA `8:1`, so each block's tensor-core tile covers 2 rows x 8 query heads).
pub fn v20_full_attn_tc_launch(b: usize, num_splits: i32) -> LaunchDims {
    ((2, num_splits as u32, (b as u32).div_ceil(2)), (128, 1, 1))
}

/// Split count of the V20 attention at batch `b`: always [`V20_FULL_ATTN_TC_SPLITS`], so
/// `2 * 16 * ceil(b / 2)` is 128 blocks at `B = 8` and 96 at `B = 5..=6`, inside `splitkv_*`.
pub fn v20_full_attn_tc_splits(_b: i32) -> i32 {
    V20_FULL_ATTN_TC_SPLITS
}

/// Context position threshold above which single-stream FP8 full-attention decode overflows L2
/// (`32K * 2 KV heads * 256 dims * 2 (K+V) = 32 MiB/layer`, 10 layers = 320 MiB > 128 MiB L2),
/// so `grid.x = 16` (`fused_full_attn_decode_fp8_d256`) would read every KV head 8x redundantly
/// from DRAM. At `start_pos >= 32_768`, route `B = 1..=8` through an 8:1 GQA-shared kernel
/// (`full_attn_decode_fp8_batched4_v30_sm120` / `full_attn_decode_fp8_tc_b8_v20_sm120`).
pub const LONG_CTX_SINGLE_STREAM_GQA_MIN_POS: usize = 32_768;

/// Returns `true` when single-stream FP8 full-attention decode (`B = 1..=8`) at `start_pos`
/// should route through an 8:1 GQA-shared kernel instead of the 16-CTA per-Q-head kernel.
pub fn should_use_long_ctx_gqa_shared_decode(
    use_sm120: bool,
    b: i32,
    start_pos: i32,
    has_gqa_shared_kernel: bool,
) -> bool {
    use_sm120
        && has_gqa_shared_kernel
        && (1..=MAX_DECODE_BATCH as i32).contains(&b)
        && start_pos >= LONG_CTX_SINGLE_STREAM_GQA_MIN_POS as i32
}

/// Split-KV split count for long-context (`pos >= 32K`) 8:1 GQA-shared single-stream decode
/// (`B = 1..=8`), staying strictly inside `splitkv_out` (`[8, 16, 16, 256] = 2048` head-splits):
/// - `B = 1..=2`: `64` splits (`2 * 64 = 128 CTAs`, `<= 2048` slots)
/// - `B = 3..=4`: `32` splits (`<= 2048` slots)
/// - `B = 5..=8`: `16` splits (`<= 2048` slots)
pub fn long_ctx_gqa_shared_decode_splits(b: i32) -> i32 {
    match b {
        ..=2 => 64,
        3..=4 => 32,
        _ => V20_FULL_ATTN_TC_SPLITS,
    }
}

/// V20 tensor-core full attention in the V17 TC batch window (`B = 5..=8` by default).
pub fn should_use_v20_full_attn_tc(
    v20_attn_tc: bool,
    v17_tc_gate: V17TcGate,
    use_sm120: bool,
    b: i32,
    has_kernel: bool,
) -> bool {
    v20_attn_tc && v17_tc_gate.batch_ok(b) && use_sm120 && has_kernel
}

/// The top-8 kernel that feeds `moe_nvfp4_down_atomic_v19_sm120`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MoePairTop8 {
    /// `fused_top8_groups_and_shared_down_v20_sm120`: `B` parallel router blocks.
    V20ParallelRouter,
}

/// V20 parallel top-8 router whenever `QWEN4_V20` is on and it is loaded.
pub fn select_moe_pair_top8(v20: bool, has_v20_top8: bool) -> Option<MoePairTop8> {
    (v20 && has_v20_top8).then_some(MoePairTop8::V20ParallelRouter)
}

/// V20 top-8 + V19 atomic down MoE pair: `v20_top8` is
/// `select_moe_pair_top8(..) == Some(V20ParallelRouter)`; the rest is the V19 pair window
/// ([`should_use_v19_moe_fused_pair`], the atomic down being a V19 kernel).
pub fn should_use_v20_moe_fused_pair(
    v20_top8: bool,
    v19: V17TcGate,
    v18_router_pair_used: bool,
    v15_moe_active: bool,
    use_sm120: bool,
    b: i32,
    multi_slot: bool,
) -> bool {
    v20_top8
        && should_use_v19_moe_fused_pair(
            v19,
            v18_router_pair_used,
            v15_moe_active,
            use_sm120,
            b,
            true,
            multi_slot,
        )
}

/// Presence flags for the V20 kernels (all optional: older cubins keep the V19 / V7 paths).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize)]
pub struct V20KernelsLoaded {
    pub top8_groups_shared_down: bool,
    pub full_attn_decode_fp8_tc_b8: bool,
}

/// Wave 10B fields `/debug/profile` adds next to the V19 fields.
pub fn v20_profile_fields(
    v20_loaded: V20KernelsLoaded,
    v20: bool,
    v20_attn_tc: bool,
    v19_gdn: bool,
) -> serde_json::Value {
    serde_json::json!({
        "v20_kernels_loaded": v20_loaded,
        "v20": v20,
        "v20_attn_tc": v20_attn_tc,
        "v19_gdn": v19_gdn,
    })
}

// ============================================================================================
// Wave 11B: V21 fused HC down + up_mix, V21 DFlash2 tensor-core attention, fast shortlist
// lm_head, and fused conv projection + grouped conv.
// ============================================================================================

/// Wave 11B environment switches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Wave11bKnobs {
    /// `QWEN4_V21` (default on): every V21 kernel when loaded.
    pub v21: bool,
    /// `QWEN4_V21_HC_FUSED` (default on, off with `QWEN4_V21=0`): the fused HC down + up_mix.
    pub v21_hc_fused: bool,
    /// `QWEN4_V21_DFLASH2` (default on, off with `QWEN4_V21=0`): the V21 DFlash2 attention &
    /// shortlist kernels.
    pub v21_dflash2: bool,
    /// `QWEN4_V21_DFLASH2_CONV` (default off; opt-in with `=1`, also requires `v21_dflash2`):
    /// fused conv_proj + grouped_conv (measured +191.8 us slower on RTX 5090 due to serial tail).
    pub v21_dflash2_conv: bool,
}

impl Wave11bKnobs {
    pub fn from_lookup(get: impl Fn(&str) -> Option<String>) -> Self {
        let on = |name: &str| parse_default_on_env(get(name).as_deref());
        let off = |name: &str| parse_default_off_env(get(name).as_deref());
        let v21 = on("QWEN4_V21");
        let v21_dflash2 = v21 && on("QWEN4_V21_DFLASH2");
        Self {
            v21,
            v21_hc_fused: v21 && on("QWEN4_V21_HC_FUSED"),
            v21_dflash2,
            v21_dflash2_conv: v21_dflash2 && off("QWEN4_V21_DFLASH2_CONV"),
        }
    }
}

pub const V21_HC_DOWN_UP_MIX_TC_B8: &str = "fused_hc_down_up_mix_tc_b8_v21_sm120";

/// Frozen V21 kernel ABI: `(name, parameter count)`. The attention and shortlist kernels take
/// exactly the arguments of their V15 / V16 predecessors.
pub const V21_KERNEL_ABI: [(&str, usize); 4] = [
    (V21_HC_DOWN_UP_MIX_TC_B8, 15),
    (V21_DFLASH2_ATTN_SLIDING_BF16_TC_B8, 10),
    (V21_SHORTLIST_LMHEAD_TOPK_FAST, 11),
    (V21_DFLASH2_CONV_PROJ_GROUPED_CONV, 11),
];
/// `[MAX_DECODE_BATCH, 256]` fp16 low-rank HC activations of the fused HC kernel (4 KiB).
pub const V21_HC_LOW_FP16_BYTES: usize = MAX_DECODE_BATCH * qwen4_core::HC_LOWRANK * 2;
/// `[18]` u32 arrival counters of the fused HC kernel (zeroed once, self-resetting).
pub const V21_HC_DOWN_UP_DONE_BYTES: usize = 18 * 4;

/// `fused_hc_down_up_mix_tc_b8_v21_sm120`: 16 clusters of 4 CTAs = 64 blocks (1.00 wave on
/// 48-SM GB10 at 4 CTAs/SM = 192 slots, zero second-tile loop, deadlock-free DSMEM reduction).
pub fn v21_hc_down_up_mix_launch() -> LaunchDims {
    ((64, 1, 1), (128, 1, 1))
}

/// V21 fused HC down + up_mix: the V17 TC batch window on `sm_120+` for the NVFP4
/// `[256, 8192]` `hc.down` (128 blocks are resident on every Blackwell part: 48+ SMs).
pub fn should_use_v21_hc_down_up_mix(
    v21_hc_fused: bool,
    v17_tc_gate: V17TcGate,
    use_sm120: bool,
    b: i32,
    down_n: i32,
    down_k: i32,
    has_kernel: bool,
) -> bool {
    v21_hc_fused && v17_tc_gate.batch_ok(b) && use_sm120 && has_kernel && down_n == 256 && down_k == 8192
}

/// Presence flags for the V21 kernels (all optional: older cubins keep the V20 / V18 / V15 paths).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize)]
pub struct V21KernelsLoaded {
    pub hc_down_up_mix_tc_b8: bool,
    pub dflash2_attn_sliding_bf16_tc_b8: bool,
    pub shortlist_lmhead_topk_fast: bool,
    pub dflash2_conv_proj_grouped_conv: bool,
}

/// Wave 11B fields `/debug/profile` adds next to the V20 fields.
pub fn v21_profile_fields(
    v21_loaded: V21KernelsLoaded,
    v21: bool,
    v21_hc_fused: bool,
    v21_dflash2: bool,
) -> serde_json::Value {
    serde_json::json!({
        "v21_kernels_loaded": v21_loaded,
        "v21": v21,
        "v21_hc_fused": v21_hc_fused,
        "v21_dflash2": v21_dflash2,
    })
}

// ============================================================================================
// Wave 1B (V25): multi-slot DFlash2 draft + verify kernels of `qwen4_sm120_pro6000_*.cuh`.
// ============================================================================================

/// Frozen V25 kernel ABI: `(name, parameter count)`, the 8 batched DFlash2 kernels of
/// `qwen4_sm120_pro6000_dflash2.cuh` then the 10 verify / rollback kernels of
/// `qwen4_sm120_pro6000_verify.cuh`. All optional: older cubins report them missing.
pub const V25_KERNEL_ABI: [(&str, usize); 18] = [
    ("dflash2_embed_multi_slot_v25_sm120", 6),
    ("dflash2_gemm_fp8_tc_batched_v25_sm120", 8),
    ("dflash2_gemm_bf16_tc_batched_v25_sm120", 7),
    ("dflash2_qk_norm_rope_multi_slot_v25_sm120", 15),
    ("dflash2_attn_sliding_bf16_tc_multi_slot_v25_sm120", 13),
    ("dflash2_candidate_selector_walk_multi_slot_v25_sm120", 17),
    ("dflash2_gather_tail_rows_v25_sm120", 5),
    ("gemv_nvfp4_shortlist_lmhead_topk_batched_v25_sm120", 11),
    ("gdn_conv1d_silu_multi_slot_verify_v25_sm120", 7),
    ("gdn_conv_rollback_all30_multi_slot_v25_sm120", 7),
    ("gdn_verify_pingpong_multi_slot_v25_sm120", 18),
    ("gdn_replay_all30_multi_slot_v25_sm120", 10),
    ("full_attn_prep_mrope_kv_paged_verify_v25_sm120", 20),
    ("full_attn_paged_fp8_verify_tc_v25_sm120", 17),
    ("ple_engram_layer1_verify_multi_slot_v25_sm120", 12),
    ("ple_conv_rollback_multi_slot_v25_sm120", 6),
    ("gpu_logits_topk32_stage1_v25_sm120", 7),
    ("lmhead_stoch_verify_multi_slot_v25_sm120", 17),
];

/// Wave 1B fields `/debug/profile` reports: how many of the [`V25_KERNEL_ABI`] kernels the
/// cubin exports (`loaded[i]` is entry `i`) and the names of the missing ones.
pub fn v25_profile_fields(loaded: &[bool; 18]) -> serde_json::Value {
    let missing: Vec<&str> = V25_KERNEL_ABI
        .iter()
        .zip(loaded)
        .filter(|(_, ok)| !**ok)
        .map(|((name, _), _)| *name)
        .collect();
    serde_json::json!({
        "v25_kernels_loaded": V25_KERNEL_ABI.len() - missing.len(),
        "v25_kernels_total": V25_KERNEL_ABI.len(),
        "v25_kernels_missing": missing,
    })
}

// ============================================================================================
// Wave 3C (V26 + V27): W4A4 NVFP4 grouped MoE prefill, QSA sparse indexer + sparse attention,
// fused NVFP4 TC `lm_head` Top-32, chunk-16 TC GDN prefill.
// ============================================================================================

/// Frozen V26 kernel ABI of `qwen4_sm120_prefill_v26.cuh`: `(name, parameter count)`.
pub const V26_KERNEL_ABI: [(&str, usize); 8] = [
    ("nvfp4_quantize_rows_v26_sm120", 7),
    ("moe_plan_tiles_v26_sm120", 2),
    ("moe_nvfp4_w4a4_gate_up_swiglu_tc_v26_sm120", 14),
    ("moe_nvfp4_w4a4_down_tc_v26_sm120", 12),
    ("qsa_indexer_prep_pool_v26_sm120", 11),
    ("qsa_indexer_score_topk_v26_sm120", 9),
    ("full_attn_flash_fp8_qsa_sparse_prefill_v26_sm120", 11),
    ("full_attn_paged_fp8_qsa_sparse_verify_v26_sm120", 16),
];

/// Indices into [`V26_KERNEL_ABI`] (and `Kernels::v26`).
pub const V26_NVFP4_QUANTIZE_ROWS: usize = 0;
pub const V26_MOE_PLAN_TILES: usize = 1;
pub const V26_MOE_W4A4_GATE_UP: usize = 2;
pub const V26_MOE_W4A4_DOWN: usize = 3;
pub const V26_QSA_PREP_POOL: usize = 4;
pub const V26_QSA_SCORE_TOPK: usize = 5;
pub const V26_QSA_SPARSE_PREFILL: usize = 6;
pub const V26_QSA_SPARSE_VERIFY: usize = 7;

/// V34 Blackwell GB10 (`sm_121a`) architecture-fix kernel ABI (`qwen4_sm120_v34.cuh`):
/// `(name, parameter count)`.
pub const V34_KERNEL_ABI: [(&str, usize); 15] = [
    ("qsa_indexer_prep_pool_mrope3d_v34_sm120", 13),
    ("full_attn_paged_fp8_qsa_sparse_verify_splitk_v34_sm120", 20),
    ("full_attn_paged_fp8_verify_tc_pack4_v34_sm120", 17),
    ("moe_group_and_plan_tiles_v34_sm120", 7),
    ("moe_w4a4_tma_gate_up_swiglu_quant_v34_sm120", 20),
    ("moe_w4a4_tma_down_reduce_v34_sm120", 12),
    ("gemm_bf16_f32_tc_sm121_v34_sm120", 6),
    ("fused_gdn_in_proj_ab_bf16_tc_v34_sm120", 9),
    ("fused_qkv_3way_w4a4_tc_v34_sm120", 20),
    ("full_attn_flash_fp8_m16n8k32_gqa8_prefill_v34_sm120", 9),
    ("gdn_verify_deferred_replay_v34_sm120", 20),
    ("dflash2_gemm_fp8_m16n8k32_v34_sm120", 8),
    ("dflash2_gemm_nvfp4_tc_multi_slot_v34_sm120", 10),
    ("dflash2_gate_up_swiglu_fp8_v34_sm120", 7),
    ("dflash2_attn_sliding_1x_qkt_v34_sm120", 14),
];

/// Indices into [`V34_KERNEL_ABI`] (and `Kernels::v34`).
pub const V34_QSA_PREP_POOL_MROPE3D: usize = 0;
pub const V34_QSA_SPARSE_VERIFY_SPLITK: usize = 1;
pub const V34_PAGED_VERIFY_PACK4: usize = 2;
pub const V34_MOE_GROUP_AND_PLAN: usize = 3;
pub const V34_MOE_TMA_GATE_UP_QUANT: usize = 4;
pub const V34_MOE_TMA_DOWN_REDUCE: usize = 5;
pub const V34_GEMM_BF16_F32_TC: usize = 6;
pub const V34_FUSED_GDN_IN_PROJ_AB: usize = 7;
pub const V34_FUSED_QKV_3WAY_W4A4: usize = 8;
pub const V34_FULL_ATTN_FLASH_FP8_GQA8_PREFILL: usize = 9;
pub const V34_GDN_VERIFY_DEFERRED_REPLAY: usize = 10;

/// Persistent CTA count for V34 grouped MoE (`3 CTAs/SM`, i.e. 144 CTAs on 48-SM GB10,
/// matching the register-pipelined `ld_cs_u4_sm120` occupancy sweet spot proven on GB10).
/// Selects 1-strip vs 2-strip wide-L2 M64 MoE down-reduce (`block_out` is `B * 8 KiB` FP32):
/// - 128 MiB L2 (RTX PRO 6000): `B <= 10240` (`80 MiB` `block_out`, 62.5% L2) stays 1-strip!
/// - 96 MiB L2 (RTX 5090): `B <= 4096` (`32 MiB` `block_out`, 33% L2) stays 1-strip.
pub const fn wide_l2_moe_down_use_1strip(b: i32, l2_cache_bytes: usize) -> bool {
    if l2_cache_bytes >= 128 * 1024 * 1024 {
        b <= 10240
    } else {
        b <= 4096
    }
}

pub fn v34_tma_moe_grid(sm_count: usize, _b: i32) -> u32 {
    let sm = sm_count.max(1);
    let max_ctas = sm * 4;
    (sm * 3).min(max_ctas).max(48.min(max_ctas)) as u32
}

/// Persistent CTA count for `V34_MOE_TMA_GATE_UP_QUANT` (`2 CTAs/SM`, i.e. 96 CTAs on 48-SM GB10,
/// matching `REG:128` 2-CTA/SM register occupancy and eliminating Wave-2 50% idle tail).
pub fn v34_tma_moe_gate_up_grid(sm_count: usize, _b: i32) -> u32 {
    (sm_count.max(1) * 2) as u32
}

/// Frozen V27 kernel ABI of `qwen4_sm120_v27_lmhead_gdn.cuh`: `(name, parameter count)`.
pub const V27_KERNEL_ABI: [(&str, usize); 3] = [
    ("lmhead_nvfp4_w4a4_topk32_v27_sm120", 11),
    ("gdn_prefill_tc_chunk16_prep_v27_sm120", 12),
    ("gdn_prefill_tc_chunk16_recur_v27_sm120", 12),
];

/// Indices into [`V27_KERNEL_ABI`] (and `Kernels::v27`).
pub const V27_LMHEAD_TOPK32: usize = 0;
pub const V27_GDN_PREP: usize = 1;
pub const V27_GDN_RECUR: usize = 2;

/// Frozen V28 kernel ABI of `qwen4_sm120_v28_decode.cuh` then `qwen4_sm120_v28_prefill.cuh`:
/// `(name, parameter count)`.
pub const V28_KERNEL_ABI: [(&str, usize); 5] = [
    ("nvfp4_gemm_bf16_tc_v28_sm120", 8),
    ("moe_plan_tiles_m16_v28_sm120", 6),
    ("moe_nvfp4_gate_up_swiglu_w4a16_v28_sm120", 13),
    ("moe_nvfp4_down_w4a16_v28_sm120", 11),
    ("gdn_prefill_tc_chunk16_recur_v28_sm120", 12),
];

/// Indices into [`V28_KERNEL_ABI`] (and `Kernels::v28`).
pub const V28_SHARED_DOWN_BF16_TC: usize = 0;
pub const V28_MOE_PLAN_TILES_M16: usize = 1;
pub const V28_MOE_GATE_UP_W4A16: usize = 2;
pub const V28_MOE_DOWN_W4A16: usize = 3;
pub const V28_GDN_RECUR: usize = 4;

/// `QWEN4_W4A4_PREFILL_MIN_B` default: smallest prefill chunk whose routed MoE runs W4A4. Decode
/// and verify (`B < 1024`) keep W4A16 weights x 16-bit activations.
pub const DEFAULT_W4A4_PREFILL_MIN_B: usize = 1024;
/// Vocab slices of `lmhead_nvfp4_w4a4_topk32_v27_sm120`, equal to the Stage-1 blocks the
/// stochastic verify reads.
pub const V27_LMHEAD_V_BLOCKS: usize = CONCURRENT_SPEC_LMHEAD_BLOCKS;
/// Smallest prefill chunk of the chunk-16 TC GDN kernels (below it the WY / state-resident paths
/// keep their launch-count advantage).
pub const V27_GDN_TC_MIN_B: i32 = 64;
/// Tokens per chunk of the V27 TC GDN prefill.
pub const V27_GDN_CHUNK: usize = 16;

/// Wave 3C environment switches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Wave3cKnobs {
    /// `QWEN4_W4A4_PREFILL_MIN_B` (`None` when unset, see [`resolve_w4a4_prefill_min_b`];
    /// `0` disables).
    pub w4a4_prefill_min_b: Option<usize>,
    /// `QWEN4_QSA_SPARSE` (default on).
    pub qsa_sparse: bool,
    /// `QWEN4_QSA_MULTIMODAL` (default on): prefill chunks holding image tokens run the QSA
    /// indexer too, so a multimodal prompt never leaves a gap in the indexed keys.
    pub qsa_multimodal: bool,
    /// `QWEN4_QSA_MAX_SEQ_LEN` (default the engine `max_seq_len`): tokens covered by the
    /// single-stream QSA indexer cache.
    pub qsa_max_seq_len: Option<usize>,
    /// `QWEN4_QSA_PREFILL_MIN_LEN`: scheduler/ECU cutoff above which prefill switches from
    /// tiled Tensor-Core dense FlashAttention (`v34`) to QSA sparse prefill (`v26`/`v34`).
    pub qsa_prefill_min_len: Option<usize>,
    /// `QWEN4_MIN_RESTORE_TOKENS`: scheduler restore-vs-recompute threshold below which short
    /// prompts recompute fresh instead of copying a 30+ MiB SSM+KV checkpoint.
    pub min_restore_tokens: Option<usize>,
    /// `QWEN4_V27_FUSED_LMHEAD` (default on).
    pub v27_fused_lmhead: bool,
    /// `QWEN4_V27_GDN_TC` (default on).
    pub v27_gdn_tc: bool,
    /// `QWEN4_V28_SHARED_DOWN` (default on): BF16 TC prefill / verify `shared_down_proj`.
    pub v28_shared_down: bool,
    /// `QWEN4_V28_W4A16_MOE` (default on): 16-row tile W4A16 routed MoE for `B > 8`.
    pub v28_w4a16_moe: bool,
    /// `QWEN4_V28_GDN` (default on): full-warp chunk-16 GDN recurrence.
    pub v28_gdn: bool,
    /// `QWEN4_CONCURRENT_SPEC_MAX_K` (`None` = adaptive: 8 at `C >= 8`, 16 at `C < 8`).
    pub concurrent_spec_max_k: Option<usize>,
}

impl Wave3cKnobs {
    pub fn from_lookup(get: impl Fn(&str) -> Option<String>) -> Self {
        let num = |key: &str| get(key).and_then(|v| v.trim().parse::<usize>().ok());
        Self {
            w4a4_prefill_min_b: num("QWEN4_W4A4_PREFILL_MIN_B"),
            qsa_sparse: parse_default_on_env(get("QWEN4_QSA_SPARSE").as_deref()),
            qsa_multimodal: parse_default_on_env(get("QWEN4_QSA_MULTIMODAL").as_deref()),
            qsa_max_seq_len: num("QWEN4_QSA_MAX_SEQ_LEN").filter(|&n| n > 0),
            qsa_prefill_min_len: num("QWEN4_QSA_PREFILL_MIN_LEN").filter(|&n| n > 0),
            min_restore_tokens: num("QWEN4_MIN_RESTORE_TOKENS"),
            v27_fused_lmhead: parse_default_on_env(get("QWEN4_V27_FUSED_LMHEAD").as_deref()),
            v27_gdn_tc: parse_default_on_env(get("QWEN4_V27_GDN_TC").as_deref()),
            v28_shared_down: parse_default_on_env(get("QWEN4_V28_SHARED_DOWN").as_deref()),
            v28_w4a16_moe: parse_default_on_env(get("QWEN4_V28_W4A16_MOE").as_deref()),
            v28_gdn: parse_default_on_env(get("QWEN4_V28_GDN").as_deref()),
            concurrent_spec_max_k: num("QWEN4_CONCURRENT_SPEC_MAX_K")
                .filter(|&k| (2..=CONCURRENT_SPEC_MAX_K).contains(&k)),
        }
    }
}

/// Smallest SM count at which W4A4 MoE pays off from `B = 64` rows (RTX 5090 has 170 SMs,
/// RTX PRO 6000 188): enough SMs that the 16-bit activation traffic, not the tensor cores, bounds
/// a 64-row routed MoE.
pub const W4A4_WIDE_GPU_MIN_SMS: usize = 120;
/// W4A4 MoE threshold on GPUs with at least [`W4A4_WIDE_GPU_MIN_SMS`] SMs: routes `B = 9..=384`
/// verify and plain concurrent decode batches to V28's exact 16-row W4A16 MoE while large prefill
/// chunks (`B >= 512`) run native W4A4 FP4 tensor cores.
pub const W4A4_WIDE_GPU_MIN_B: usize = 512;

/// W4A4 FP4 Tensor Core MoE threshold on unified-memory Blackwell SoCs (`GB10 sm_121a`, 48 SMs):
/// W4A16 register dequantization is MIO-throttled at ~109 GB/s on 48 SMs, whereas native Blackwell
/// FP4 Tensor Cores (`V26`/`V30` for `B = 9..511`, `V31`/`V34 M64` for `B >= 512`) eliminate the
/// `B = 9..=15` cliff right where [`select_moe_decode_path`] hands off from `DirectL2Batched`
/// (`B <= 8`) to `GroupedPrefill` (`B >= 9`).
pub const W4A4_UMA_GB10_MIN_B: usize = 9;

/// `QWEN4_W4A4_PREFILL_MIN_B` when set, else [`W4A4_WIDE_GPU_MIN_B`] on `sm_120a` GPUs with at
/// least [`W4A4_WIDE_GPU_MIN_SMS`] SMs and [`DEFAULT_W4A4_PREFILL_MIN_B`] elsewhere.
pub fn resolve_w4a4_prefill_min_b(env: Option<usize>, use_sm120: bool, sm_count: usize) -> usize {
    env.unwrap_or(if use_sm120 && sm_count >= W4A4_WIDE_GPU_MIN_SMS {
        W4A4_WIDE_GPU_MIN_B
    } else {
        DEFAULT_W4A4_PREFILL_MIN_B
    })
}

/// Hardware-aware variant of [`resolve_w4a4_prefill_min_b`]: keeps discrete `sm_120a` identical
/// (`512` on `>= 120` SMs), while enabling native W4A4 FP4 Tensor Core MoE at `B >= 9`
/// ([`W4A4_UMA_GB10_MIN_B`]) on unified-memory Blackwell SoCs (`GB10 sm_121a`, `>= 48` SMs).
pub fn resolve_w4a4_prefill_min_b_for_hw(
    env: Option<usize>,
    use_sm120: bool,
    sm_count: usize,
    unified_memory: bool,
) -> usize {
    env.unwrap_or_else(|| {
        if use_sm120 && unified_memory && sm_count >= qwen4_core::GB10_SM_COUNT {
            W4A4_UMA_GB10_MIN_B
        } else {
            resolve_w4a4_prefill_min_b(None, use_sm120, sm_count)
        }
    })
}

/// `true` when the routed MoE of a `b`-row prefill chunk runs the V26 W4A4 kernels: all four
/// V26 MoE kernels are loaded, the switch is on (`min_b > 0`) and `b >= min_b`.
pub fn should_use_w4a4_prefill_moe(b: i32, min_b: usize, loaded: bool) -> bool {
    loaded && min_b > 0 && b >= 0 && b as usize >= min_b
}

/// `true` when the batched verify `lm_head` runs the fused V27 W4A4 Top-32 kernel: switch on,
/// both kernels loaded and an NVFP4 `lm_head`.
pub fn should_use_v27_fused_lmhead(enabled: bool, kernels_loaded: bool, lm_head_nvfp4: bool) -> bool {
    enabled && kernels_loaded && lm_head_nvfp4
}

/// `true` when a GDN prefill chunk of `b` rows runs the V27 chunk-16 TC kernels (never while a
/// verify records rollback logs).
pub fn should_use_v27_gdn_tc(b: i32, enabled: bool, recording_verify: bool) -> bool {
    enabled && !recording_verify && b >= V27_GDN_TC_MIN_B
}

/// `gridDim.y` of `gdn_prefill_tc_chunk16_recur_v27_sm120`: how many `D_V = 128` column tiles
/// each head's recurrence splits into. One tile is 32 blocks, which leaves most of a 170-SM
/// RTX 5090 idle on long chunks, so chunks of `>= 256` rows split into 4 tiles (128 blocks) on
/// `>= 96` SMs and 2 tiles (64 blocks) on `>= 48` SMs (GB10). Tiled launches write raw `y`
/// (`norm_w = 0`) and the RMSNorm gate runs as its own launch afterwards.
pub fn v27_gdn_recur_dv_tiles(sm_count: u32, b: i32) -> u32 {
    if b < 256 {
        1
    } else if sm_count >= 120 {
        8
    } else if sm_count >= 96 {
        4
    } else if sm_count >= 48 {
        2
    } else {
        1
    }
}

/// Right-sizes Split-KV partitions for `full_attn_qsa_sparse_decode_devpos_v35_sm120`
/// (512 selected blocks per query x 2 KV heads x `B` rows):
/// - `B == 1`: `32` splits (`64` CTAs) to keep wide SMs busy.
/// - `B >= 2`: `(sm_count.div_ceil(2 * B)).clamp(4, 16)` (`12` splits at `B=8` on 188-SM
///   PRO 6000 = `192` CTAs, `2.7x` less partial DRAM traffic than fixed `32` splits!).
pub const fn qsa_sparse_decode_num_splits(sm_count: usize, b: i32) -> i32 {
    if b <= 1 {
        32
    } else {
        let denom = 2 * (b as usize);
        let raw = sm_count.div_ceil(denom);
        if raw < 4 {
            4
        } else if raw > 16 {
            16
        } else {
            raw as i32
        }
    }
}

pub(in crate::gpu_engine) fn align_up_256(n: usize) -> usize {
    (n + 255) & !255
}

/// `true` when batched MoE routing (`b >= 9`) should use the zero-barrier, zero-atomic
/// warp-per-token kernel (`moe_router_top8_256_prefill_warp_v34_sm120`), eliminating the
/// 39.6 us/layer `fast_hist_v13` + PDL stall on `B = 9..63` concurrent spec rounds.
pub fn should_use_prefill_warp_moe_router(use_sm120: bool, b: i32, loaded: bool) -> bool {
    use_sm120 && loaded && b >= 9
}

/// Default minimum reusable prefix length on GB10 unified memory before restoring a 30+ MiB
/// L2 SSM+KV checkpoint beats recomputing the prompt fresh (~35-45 ms restore vs ~0.28 ms/tok).
pub const DEFAULT_GB10_MIN_RESTORE_TOKENS: usize = 256;

/// `true` when prefill / concurrent verify Layers 1..39 should run BF16 Hyper-Connections + fused
/// NVFP4 block-16 quantization (`b >= 32` on `sm_120+`, cutting HC DRAM traffic 2.25x after the
/// `silu_f(x * 0.25f)` parity fix).
pub fn should_use_v34_bf16_hc_prefill(use_sm120: bool, b: i32, loaded: bool) -> bool {
    use_sm120 && loaded && b >= 32
}

/// Returns `true` when V34 BF16 HC prefill should be entered right before Layer 1
/// (applies uniformly to eager prefill, piecewise prefill graphs `128..=1024`,
/// non-PLE prefill, and concurrent speculative verify with `B = C * K >= 128`).
pub fn should_enter_v34_bf16_hc_after_layer0(
    use_sm120: bool,
    b: i32,
    v34_bf16_hc_loaded: bool,
    fuse_into_final_hc: bool,
    has_layer1: bool,
    layer1_wide_v29_ok: bool,
) -> bool {
    should_use_v34_bf16_hc_prefill(use_sm120, b, v34_bf16_hc_loaded)
        && !fuse_into_final_hc
        && has_layer1
        && layer1_wide_v29_ok
}

/// Returns `true` when Layer 0 must skip pre-running FP32 `next_hc` for Layer 1:
/// either Layer-1 PLE modifies `hc_streams` before Layer 1, or V34 BF16 HC prefill
/// will enter right before Layer 1 (including when `!ple_active`).
pub fn should_skip_layer0_next_hc(ple_active: bool, enter_bf16_hc_after_l0: bool) -> bool {
    ple_active || enter_bf16_hc_after_l0
}

/// Returns `true` when Layer 39 must exit via `HcExit::Combine` (`next_hc = None`) so
/// BF16 HC restores FP32 `hc_streams` before `final_hc`.
pub fn should_exit_bf16_hc_before_final(bf16_prefill_active: bool) -> bool {
    bf16_prefill_active
}

/// Computes `(grid_x, m_pad)` for `hc_mix_reduce_bf16_quant_v34_sm120`.
/// When fused NVFP4 quantize is active (`quant_b_gemm = Some(b_gemm)`), `grid_x` MUST be
/// `pad128(b_gemm)` so padded scale rows in `act_nvfp4_scales` are zeroed when `b % 128 != 0`.
pub fn hc_mix_bf16_quant_launch_dims(b: i32, quant_b_gemm: Option<i32>) -> (u32, i32) {
    match quant_b_gemm {
        Some(b_gemm) => {
            let m_scales_padded = (b_gemm.max(b) as usize).div_ceil(128) * 128;
            (m_scales_padded as u32, b_gemm)
        }
        None => (b as u32, b),
    }
}

/// Checks whether `hc_mix_reduce_bf16_quant_v34_sm120` fused NVFP4 output fits into the
/// activation scratch buffers for `K = HIDDEN_SIZE (2048)`.
pub fn hc_mix_bf16_quant_buffers_fit(
    b: i32,
    b_gemm: i32,
    max_scratch_b: i32,
    act_nvfp4_packed_bytes: usize,
    act_nvfp4_scales_bytes: usize,
) -> bool {
    if b < 9 || b_gemm <= 0 || b_gemm > max_scratch_b {
        return false;
    }
    let k_bytes = qwen4_core::HIDDEN_SIZE / 2;
    let k_blocks_padded = (qwen4_core::HIDDEN_SIZE / 16).div_ceil(4) * 4;
    let m_scales_padded = (b_gemm as usize).div_ceil(128) * 128;
    (b_gemm as usize) * k_bytes <= act_nvfp4_packed_bytes
        && m_scales_padded * k_blocks_padded <= act_nvfp4_scales_bytes
}

/// Returns `true` when GDN `in_proj_a` + `in_proj_b` should share a single `f32_to_bf16_vec`
/// conversion into `ctx.x_bf16_tmp` followed by two direct cuBLAS BF16 GEMMs.
pub fn should_share_gdn_ab_bf16_convert(
    b: i32,
    has_cublas: bool,
    a_is_bf16: bool,
    b_is_bf16: bool,
    ka: i32,
    kb: i32,
) -> bool {
    b >= 8 && has_cublas && a_is_bf16 && b_is_bf16 && ka == kb && ka > 0
}

/// Returns `true` when `hc_mix_reduce_bf16_multi_v34_sm120` can safely pass `out_f32 = nullptr`
/// (skipping 16 MiB/layer FP32 `s.x_in` writes) because every downstream consumer reads BF16,
/// NVFP4, or fused `sh_gate_scalar` directly.
pub fn hc_mix_multi_should_skip_f32_out(
    multi_kernel_loaded: bool,
    all_consumers_use_bf16_or_nvfp4: bool,
) -> bool {
    multi_kernel_loaded && all_consumers_use_bf16_or_nvfp4
}

/// Returns `true` when routed W4A4 TMA MoE prefill can reuse `act_nvfp4_packed` + linear scales
/// + `act_gs` emitted directly by `hc_mix_reduce_bf16_multi_v34_sm120` (skipping `launch_v26_quantize_rows`).
pub fn should_reuse_hc_nvfp4_for_moe_routed(
    bf16_prefill: bool,
    multi_kernel_loaded: bool,
    w4a4_tma_moe_active: bool,
    prequant_ready: bool,
) -> bool {
    bf16_prefill && multi_kernel_loaded && w4a4_tma_moe_active && prequant_ready
}

/// Returns `true` when MoE `router_gate` can read `ctx.x_bf16_tmp` directly in cuBLAS BF16 GEMM
/// (skipping 39 `f32_to_bf16_vec` launches per prefill chunk).
pub fn should_use_hc_bf16_for_moe_router(
    b: i32,
    has_cublas: bool,
    router_weight_is_bf16: bool,
    x_bf16_ready: bool,
) -> bool {
    b >= 8 && has_cublas && router_weight_is_bf16 && x_bf16_ready
}

/// Returns `true` when `shared_down_bf16_tc_gated_v34_sm120` should fuse `sigmoid(sh_gate_scalar)`
/// and write directly to `s.block_out` so `V34_MOE_TMA_GATE_UP_QUANT` skips seeding from `s.sh_out`.
pub fn should_use_v34_shared_down_gated_direct(
    use_sm120: bool,
    v28_shared_down_enabled: bool,
    b: i32,
    w4a4_tma_moe_active: bool,
    shared_down_n: i32,
    shared_down_k: i32,
    gated_kernel_loaded: bool,
) -> bool {
    use_sm120
        && gated_kernel_loaded
        && w4a4_tma_moe_active
        && should_use_v28_shared_down(v28_shared_down_enabled, b, shared_down_n, shared_down_k)
}

/// Returns `(sh_out_ptr, sh_gate_scalar_ptr)` passed to `V34_MOE_TMA_GATE_UP_QUANT`.
/// When `block_out_pre_seeded` is `true`, passes `(0, 0)` so the TMA MoE kernel skips reading
/// `s.sh_out` and overwriting `s.block_out`.
pub fn v34_tma_moe_seed_ptrs(
    block_out_pre_seeded: bool,
    sh_out_ptr: u64,
    sh_gate_scalar_ptr: u64,
) -> (u64, u64) {
    if block_out_pre_seeded {
        (0, 0)
    } else {
        (sh_out_ptr, sh_gate_scalar_ptr)
    }
}

/// Computes `(grid_x, m_pad)` for `hc_silu_div4_quant_nvfp4_v34_sm120` (4 rows per 128-thread CTA,
/// padded to a multiple of 128 rows for cuBLASLt `128x4` scale swizzle).
pub fn hc_silu_div4_quant_launch_dims(b: i32, b_gemm: i32) -> (u32, i32) {
    let rows_padded = (b_gemm.max(b) as usize).div_ceil(128) * 128;
    ((rows_padded / 4) as u32, b_gemm)
}

/// Checks whether `hc_silu_div4_quant_nvfp4_v34_sm120` output for `K = HC_LOWRANK (256)` fits in
/// the NVFP4 activation scratch buffers.
pub fn hc_silu_div4_quant_buffers_fit(
    b: i32,
    b_gemm: i32,
    max_scratch_b: i32,
    act_nvfp4_packed_bytes: usize,
    act_nvfp4_scales_bytes: usize,
) -> bool {
    if b < 9 || b_gemm <= 0 || b_gemm > max_scratch_b {
        return false;
    }
    let k_bytes = qwen4_core::HC_LOWRANK / 2;
    let k_blocks_padded = (qwen4_core::HC_LOWRANK / 16).div_ceil(4) * 4;
    let m_scales_padded = (b_gemm as usize).div_ceil(128) * 128;
    (b_gemm as usize) * k_bytes <= act_nvfp4_packed_bytes
        && m_scales_padded * k_blocks_padded <= act_nvfp4_scales_bytes
}

/// Device pointer for one of the two `[max_b, 8192]` BF16 `hc_normed` ping-pong halves packed
/// inside the existing `[max_b, 8192]` F32 `s.hc_normed` buffer (zero extra VRAM allocation).
/// `true` when single-stream GDN prefill (`b >= 128`) should write 2-byte BF16 `qkv`/`z`
/// and fuse head-RMSNorm+sigmoid(z_bf16) directly into NVFP4 block-16 quantization for `out_proj`.
pub fn should_use_v34_gdn_bf16_prefill(
    use_sm120: bool,
    b: i32,
    is_multi_slot: bool,
    loaded: bool,
) -> bool {
    use_sm120 && loaded && !is_multi_slot && b >= 128
}

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn hc_normed_bf16_ptr(base: u64, max_b: usize, slot: HcBufSlot) -> u64 {
    match slot {
        HcBufSlot::Primary => base,
        HcBufSlot::Alt => base + (max_b * qwen4_core::HC_COUNT * qwen4_core::HIDDEN_SIZE * 2) as u64,
    }
}

/// `true` when the single-stream job's client has disconnected. The prefill loop checks this
/// between chunks so an abandoned 8K prompt stops after the current chunk instead of running the
/// whole prompt and delaying the next request by seconds.
pub fn prefill_cancelled(
    stop: Option<&std::sync::Arc<std::sync::atomic::AtomicBool>>,
) -> bool {
    stop.is_some_and(|s| s.load(std::sync::atomic::Ordering::Relaxed))
}

/// `true` when the single-stream speculative decode loop must continue after a `k == 0` step
/// (e.g. after JSON grammar pruning emptied drafts) rather than breaking early.
pub fn should_continue_after_single_stream_k0_step(
    generated_len: usize,
    max_tokens: usize,
    cur_pos: usize,
    max_seq_len: usize,
) -> bool {
    generated_len < max_tokens && cur_pos < max_seq_len
}

/// Launch grid `(32, ceil(B / 8), 1)` for `gdn_conv1d_silu_bf16_io_v34_sm120` (8 frames/CTA,
/// folded race-free `conv_state` update on `blockIdx.y == 0`).
pub fn gdn_conv1d_bf16_io_grid(b: i32) -> (u32, u32, u32) {
    (32, (b.max(1) as u32).div_ceil(8), 1)
}

/// `true` when single-stream GDN prefill can run end-to-end in BF16 (`conv1d` folded state ->
/// BF16 `hc_up` -> BF16-in prep -> BF16-io 2-warp recur -> BF16 `attn_out` -> BF16-io norm+quant).
pub fn should_use_v34_gdn_bf16_deep_prefill(
    use_sm120: bool,
    b: i32,
    gdn_bf16_in_ok: bool,
    v30_2warp_ok: bool,
    kernels_loaded: bool,
    oproj_nvfp4_ok: bool,
) -> bool {
    use_sm120 && b > 0 && gdn_bf16_in_ok && v30_2warp_ok && kernels_loaded && oproj_nvfp4_ok
}

/// `true` when full-attention prefill can keep QKV in BF16, `q_rot` in FP8, read BF16 `gate`
/// in-place, and fuse NVFP4 block-16 swizzled quantization for `o_proj` in the FlashAttn epilogue.
pub fn should_use_v34_full_attn_bf16_nvfp4_prefill(
    use_sm120: bool,
    b: i32,
    single_stream: bool,
    fp8_kv: bool,
    kernels_loaded: bool,
) -> bool {
    use_sm120 && b >= 128 && single_stream && fp8_kv && kernels_loaded
}

/// Grid Y (`pad128(max(B, b_gemm)) / 2`) for the 2-token/CTA FlashAttn + fused NVFP4 epilogue
/// kernels so every cuBLASLt 128x4 swizzled scale row up to `pad128(b_gemm)` is written or zeroed.
pub fn full_attn_flash_nvfp4_grid_y(b: i32, b_gemm: i32) -> u32 {
    let rows_padded = (b.max(b_gemm).max(1) as u32).div_ceil(128) * 128;
    rows_padded / 2
}

/// Launch grid `(pad128(max(B, b_gemm)) / 2, 2, 1)` for Batch 4C FlashAttn+NVFP4 kernels
/// (`q_pair` on `blockIdx.x`, `kvh` on `blockIdx.y` so all queries of `kvh=0` complete before `kvh=1`,
/// halving the concurrent L2 KV cache working set).
/// Grid `(32, pad128(max(b, b_gemm)) / 64, 1)` for `fused_hc_up_mix_bf16_v34_sm120`.
pub fn fused_hc_up_mix_bf16_grid(b: i32, b_gemm: i32) -> (u32, u32, u32) {
    let rows_padded = (b.max(b_gemm).max(1) as usize).div_ceil(128) * 128;
    (32, (rows_padded / 64) as u32, 1)
}

/// Grid `(32, ceil(b / 16), 1)` for `fused_hc_up_mix_bf16_wide_v36_sm120` (BM=16, 1 wave at B=64;
/// active CTAs zero-pad `dst_swz` up to `pad128(max(B, M_padded))` inline with zero extra CTAs!).
pub fn fused_hc_up_mix_bf16_wide_grid(b: i32, _b_gemm: i32) -> (u32, u32, u32) {
    (32, (b.max(1) as usize).div_ceil(16) as u32, 1)
}

pub fn should_use_wide_hc_up_mix_v36(b: i32, sm_count: usize, unified_memory: bool) -> bool {
    !unified_memory && sm_count >= W4A4_WIDE_GPU_MIN_SMS && (4..=512).contains(&b)
}

pub fn should_use_v34_fused_hc_up_mix(use_sm120: bool, b: i32, loaded: bool) -> bool {
    use_sm120 && loaded && b >= 64
}

/// Returns `true` when `MultiSlotLayer::MixedGdn` should run the V34 BF16 deep GDN path
/// (`gdn_decode_multi_slot_bf16io_v34_sm120` for decode rows `0..decode_c` + V34 BF16
/// conv1d/prep/recur for prefill rows `decode_c..b` + fused `gdn_rmsnorm_silu_gate_bf16io_quant`).
pub fn should_use_v34_mixed_gdn_bf16_deep(
    use_sm120: bool,
    total_b: i32,
    p_rows: i32,
    has_gdn_bf16_decode: bool,
    has_v34_gdn_bf16_prefill: bool,
) -> bool {
    use_sm120 && total_b >= 128 && p_rows >= 16 && has_gdn_bf16_decode && has_v34_gdn_bf16_prefill
}

/// Returns `true` when `MultiSlotLayer::MixedAttn` should run the V34 BF16+NVFP4 full-attention
/// path (`full_attn_prep_mrope_kv_paged_multi_slot_bf16in_v34_sm120` for decode rows `0..decode_c`
/// + V34 BF16 FP8 FlashAttn/QSA sparse with `dst_row_offset = decode_c` + single cuBLASLt NVFP4 `o_proj`).
pub fn should_use_v34_mixed_full_attn_bf16_nvfp4(
    use_sm120: bool,
    total_b: i32,
    p_rows: i32,
    fp8_kv: bool,
    has_paged_bf16in: bool,
    has_v34_full_attn: bool,
) -> bool {
    use_sm120
        && total_b >= 128
        && p_rows >= 16
        && fp8_kv
        && has_paged_bf16in
        && has_v34_full_attn
}

/// Grid and block dimensions for `quantize_f32_to_nvfp4_block16_swizzled_padded`:
/// `blockIdx.x` tiles 16 K-blocks per CTA (`256` threads = 16 blocks x 16 lanes),
/// and `blockIdx.y` iterates all `pad128(max(b, m_padded))` rows.
pub fn quantize_f32_to_nvfp4_padded_launch_dims(
    b: i32,
    m_padded: i32,
    k: i32,
) -> ((u32, u32, u32), (u32, u32, u32)) {
    let k_blocks = (k.max(0) as usize) / 16;
    let k_blocks_padded = k_blocks.div_ceil(4) * 4;
    let m_scales_padded = (m_padded.max(b).max(0) as usize).div_ceil(128) * 128;
    (
        ((k_blocks_padded as u32).div_ceil(16), m_scales_padded as u32, 1),
        (256, 1, 1),
    )
}

pub fn full_attn_flash_nvfp4_grid(b: i32, b_gemm: i32) -> (u32, u32, u32) {
    (full_attn_flash_nvfp4_grid_y(b, b_gemm), 2, 1)
}

/// Returns `true` when wide discrete Blackwell GPUs (`sm_count >= 120`) should dispatch the
/// Wave 4B chunk-32 GDN prefill prep + 2-warp Split-K (512-CTA) recurrence kernels (fits
/// byte-for-byte inside existing `v27_ws_*` buffers).
pub fn should_use_gdn_chunk32_v36(
    use_sm120: bool,
    sm_count: usize,
    sl_b: usize,
    max_chunks16: usize,
    loaded: bool,
) -> bool {
    use_sm120
        && loaded
        && sm_count >= W4A4_WIDE_GPU_MIN_SMS
        && sl_b >= 32
        && sl_b.div_ceil(32).saturating_mul(2) <= max_chunks16
}

/// Launch grid `(num_chunks32, 16, 1)` for `gdn_prefill_tc_chunk32_prep_bf16ws_v36_sm120`.
pub fn gdn_prep_chunk32_grid(num_chunks32: i32) -> (u32, u32, u32) {
    (num_chunks32.max(1) as u32, 16, 1)
}

/// Launch dimensions `((16, 32, 1), (64, 1, 1))` = 512 2-warp Split-K CTAs (5.45 warps/SM on 188 SMs)
/// for `gdn_recur_2warp_splitk_chunk32_bf16ws_v36_sm120`.
pub fn gdn_recur_2warp_splitk_chunk32_dims() -> LaunchDims {
    ((16, 32, 1), (64, 1, 1))
}

/// ECU `has_grammar` gate: grammar-constrained slots (JSON schema / tool-call grammar) always
/// speculate straight through `<think>` so slots exiting `<think>` never carry 1-tok plain
/// passengers at `C=8`.
pub const fn ecu_spec_gate_has_grammar(_active_c: usize, has_grammar: bool, _in_thinking: bool) -> bool {
    has_grammar
}

/// Total active bytes of the Batch 4B L2-resident BF16 GDN workspace (`ws_q`, `ws_k`, `ws_solve`,
/// `ws_mqk` in BF16 + `ws_g` in FP32): 20.25 MiB at `B = 2048` (< 24 MiB GB10 L2!).
pub fn gdn_bf16_ws_bytes(b: usize) -> usize {
    let chunks = b.div_ceil(V27_GDN_CHUNK);
    chunks * (16 * 16 * 128 * 2 + 16 * 16 * 128 * 2 + 32 * 16 * 4 + 32 * 16 * 16 * 2 + 32 * 16 * 16 * 2)
}

/// Launch dimensions for `gdn_recur_2warp_bf16ws_v34_sm120`:
/// `((8, 32, 1), (64, 1, 1))` = 256 2-warp CTAs (`v_tile` on `blockIdx.x`, `vh` on `blockIdx.y`
/// -> 16x L2 broadcast across same-wave CTAs and 4 warps/SM scheduler occupancy on RTX 5090).
pub fn gdn_recur_bf16ws_dims_for_sm(_sm_count: usize) -> LaunchDims {
    gdn_recur_2warp_bf16ws_dims()
}

/// Launch dimensions `((8, 32, 1), (64, 1, 1))` for `gdn_recur_2warp_bf16ws_v34_sm120`
/// (`v_tile` on `blockIdx.x`, `vh` on `blockIdx.y` -> 16x L2 broadcast across same-wave CTAs).
pub fn gdn_recur_2warp_bf16ws_dims() -> LaunchDims {
    ((8, 32, 1), (64, 1, 1))
}

/// Launch grid `(num_chunks, 16, 1)` for paired-`kh` `gdn_prefill_tc_chunk16_prep_bf16ws_v34_sm120`.
pub fn gdn_prep_bf16ws_grid(num_chunks: i32) -> (u32, u32, u32) {
    (num_chunks.max(1) as u32, 16, 1)
}

/// Checks whether the NVFP4 activation scratch fits `K = 4096` (`o_proj` input) at `b_gemm`.
pub fn full_attn_oproj_nvfp4_buffers_fit(
    b_gemm: i32,
    max_scratch_b: i32,
    packed_bytes: usize,
    scales_bytes: usize,
) -> bool {
    if b_gemm <= 0 || b_gemm > max_scratch_b {
        return false;
    }
    let m_scales_padded = (b_gemm as usize).div_ceil(128) * 128;
    (b_gemm as usize) * 2048 <= packed_bytes && m_scales_padded * 256 <= scales_bytes
}

/// Device bytes of the V26 activation quantization scratch: `max_b` rows at `K = 2048` (gate/up
/// input and the fused `lm_head`) plus `max_b * 8` rows at `K = 512` (down input), each packed
/// `K / 2` + scales `K / 16` + one F32 row scale, plus `tile_offsets [257]`.
pub fn v26_prefill_scratch_bytes(max_b: usize) -> usize {
    let rows = |n: usize, k: usize| n * (k / 2 + k / 16 + 4);
    rows(max_b, qwen4_core::HIDDEN_SIZE) + rows(max_b * 8, 512) + 257 * 4
}

/// Device bytes of the V27 chunk-16 GDN workspace for `max_b`-row prefill chunks:
/// `ws_q`, `ws_k [chunks, 16, 16, 128]`, `ws_g [chunks, 32, 16]`, `ws_solve`, `ws_mqk
/// [chunks, 32, 16, 16]` F32.
pub fn v27_gdn_workspace_bytes(max_b: usize) -> usize {
    let chunks = max_b.div_ceil(V27_GDN_CHUNK);
    chunks * (2 * 16 * 16 * 128 + 32 * 16 + 2 * 32 * 16 * 16) * 4
}

/// Rows per routed-MoE tile of the V28 W4A16 kernels (`V28_MOE_BM`).
pub const V28_MOE_TILE_ROWS: usize = 16;
/// Default launch shape `gdn_prefill_tc_chunk16_recur_v28_sm120` uses on >=96-SM GPUs (4
/// value-column tiles of 32 per head, 4 warps x 8 columns each).
pub const V28_GDN_RECUR_DIMS: LaunchDims = ((32, 4, 1), (128, 1, 1));

/// SM-aware launch shape for `gdn_prefill_tc_chunk16_recur_v28_sm120`: 96 CTAs `(32, 3, 1)` on
/// 48-SM GB10 (exact 1.00 wave across 96 SM slots, zero wave-2 tail) and `(32, 4, 1)` on wider GPUs.
pub fn v28_gdn_recur_dims(sm_count: usize) -> LaunchDims {
    if sm_count <= qwen4_core::GB10_SM_COUNT {
        ((32, 3, 1), (128, 1, 1))
    } else {
        V28_GDN_RECUR_DIMS
    }
}

/// V28 paths resolved against `use_sm120`, the env switches and the loaded kernels.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct V28Switches {
    pub shared_down: bool,
    pub w4a16_moe: bool,
    pub gdn: bool,
}

impl V28Switches {
    /// `moe_helpers_loaded`: `moe_group_experts_sm120`, `moe_reduce_8slots_shared_sm120` and
    /// `f32_to_fp16_vec`, which the V28 MoE shares with V9.
    pub fn resolve(knobs: &Wave3cKnobs, loaded: [bool; 5], use_sm120: bool, moe_helpers_loaded: bool) -> Self {
        let all = |idx: &[usize]| use_sm120 && idx.iter().all(|&i| loaded[i]);
        Self {
            shared_down: knobs.v28_shared_down && all(&[V28_SHARED_DOWN_BF16_TC]),
            w4a16_moe: knobs.v28_w4a16_moe
                && moe_helpers_loaded
                && all(&[V28_MOE_PLAN_TILES_M16, V28_MOE_GATE_UP_W4A16, V28_MOE_DOWN_W4A16]),
            gdn: knobs.v28_gdn && all(&[V28_GDN_RECUR]),
        }
    }
}

/// `true` when an `[m, k] x [n, k]^T` NVFP4 `shared_down_proj` runs the V28 BF16 TC GEMM: any
/// `m >= 2` (no row cap, BF16 activations never clip SwiGLU spikes), `n % 16 == 0`,
/// `k % 64 == 0`.
pub fn should_use_v28_shared_down(enabled: bool, m: i32, n: i32, k: i32) -> bool {
    enabled && m >= 2 && n > 0 && n % 16 == 0 && k > 0 && k % 64 == 0
}

/// Upper bound on the 16-row tiles of a `b`-row routed MoE (`gridDim.y` of the V28 grouped
/// GEMMs): `sum_e ceil(c_e / 16) <= (8 b + 15 A) / 16` with `A = min(256, 8 b)` active experts.
pub fn v28_moe_max_tiles(b: usize) -> usize {
    let rows = 8 * b;
    (rows + (V28_MOE_TILE_ROWS - 1) * rows.min(qwen4_core::NUM_EXPERTS)).div_ceil(V28_MOE_TILE_ROWS)
}

/// Device bytes of the V28 MoE tile plan for `max_b` rows: `tile_expert`, `tile_start`,
/// `tile_len [max_tiles]` and `num_tiles [1]` i32.
pub fn v28_moe_tile_scratch_bytes(max_b: usize) -> usize {
    (3 * v28_moe_max_tiles(max_b) + 1) * 4
}

/// `true` when a `b`-row grouped routed MoE runs the V28 16-row W4A16 kernels: `b > 8` (decode
/// keeps its fused paths) and the tile bound fits the `tile_capacity` plan buffers.
pub fn should_use_v28_w4a16_moe(enabled: bool, b: i32, tile_capacity: usize) -> bool {
    enabled && b > MAX_DECODE_BATCH as i32 && v28_moe_max_tiles(b as usize) <= tile_capacity
}

/// `true` when a chunk-16 TC GDN prefill of `b` rows runs the V28 recurrence. It writes raw `y`,
/// so a RMSNorm gate kernel must follow.
pub fn should_use_v28_gdn(enabled: bool, has_gdn_norm: bool, b: i32) -> bool {
    enabled && has_gdn_norm && b >= V27_GDN_TC_MIN_B
}

// ============================================================================================
// Track E2 (V29): wide HC verify / prefill kernels, 32-split lm_head, K <= 16 verify reducer,
// device-length DFlash2 shortlist lm_head (`qwen4_sm120_v29.cuh`).
// ============================================================================================

/// Frozen V29 kernel ABI of `qwen4_sm120_v29.cuh`: `(name, parameter count)`. All optional:
/// older cubins report them missing.
pub const V29_KERNEL_ABI: [(&str, usize); 6] = [
    ("shared_gate_bf16_dot_v29_sm120", 5),
    ("fused_hc_inject_rmsnorm_wide_v29_sm120", 9),
    ("fused_hc_up_mix_nvfp4_wide_v29_sm120", 8),
    ("lmhead_nvfp4_w4a4_topk32_v29_sm120", 11),
    ("lmhead_topk_stoch_reduce_verify_multi_slot_v29_sm120", 18),
    ("dflash2_shortlist_lmhead_dynlen_v29_sm120", 11),
];

/// Indices into [`V29_KERNEL_ABI`] (and `Kernels::v29`).
pub const V29_SHARED_GATE_DOT: usize = 0;
pub const V29_HC_INJECT_WIDE: usize = 1;
pub const V29_HC_UP_MIX_WIDE: usize = 2;
pub const V29_LMHEAD_TOPK32: usize = 3;
pub const V29_STOCH_VERIFY: usize = 4;

/// Vocab slices (partial Top-32 lists per row) of `lmhead_nvfp4_w4a4_topk32_v29_sm120`
/// (`V29_LM_VBLOCKS`): grid `(32, ceil(B / 32))` is 384 CTAs at `B = 384`, enough to fill the
/// 170 SMs x 2 CTAs of an RTX 5090, where the 16-slice V27 kernel left half of them idle.
pub const V29_LMHEAD_V_BLOCKS: usize = 32;

/// V29 paths resolved against `use_sm120`, the `QWEN4_V29*` switches and the loaded kernels.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct V29Switches {
    /// `QWEN4_V29_SHARED_GATE`: the MoE shared-expert gate logit for `B >= 2` rows.
    pub shared_gate: bool,
    /// `QWEN4_V29_HC_INJECT`: HC inject + RMSNorm for `B > 8` rows.
    pub hc_inject_wide: bool,
    /// `QWEN4_V29_HC_UP_MIX`: NVFP4 `hc.up` + 4-stream mix for `B > 8` rows.
    pub hc_up_mix_wide: bool,
    /// `QWEN4_V29_LMHEAD`: 32-slice fused W4A4 verify `lm_head` (needs the V26 row quantizer).
    /// Requires [`Self::verify`]: the V25 reducer scans only 768 of the 1,024 candidates 32
    /// slices write, so pairing it with this kernel would drop real Top-32 entries.
    pub lmhead: bool,
    /// `QWEN4_V29_VERIFY`: the K <= 16 per-slot-length stochastic verify reducer.
    pub verify: bool,
    /// `QWEN4_V29_DFLASH2_DYNLEN`: the device-length DFlash2 shortlist `lm_head`.
    pub dflash2_dynlen: bool,
}

impl V29Switches {
    /// Every path defaults on; `QWEN4_V29=0` turns all of them off, and each per-path switch
    /// turns off just its own path. A path is only enabled when `use_sm120` and its kernel is
    /// loaded.
    pub fn resolve(get: impl Fn(&str) -> Option<String>, loaded: [bool; 6], use_sm120: bool) -> Self {
        let master = parse_default_on_env(get("QWEN4_V29").as_deref());
        let on = |key: &str, idx: usize| {
            master && use_sm120 && loaded[idx] && parse_default_on_env(get(key).as_deref())
        };
        let verify = on("QWEN4_V29_VERIFY", V29_STOCH_VERIFY);
        Self {
            shared_gate: on("QWEN4_V29_SHARED_GATE", V29_SHARED_GATE_DOT),
            hc_inject_wide: on("QWEN4_V29_HC_INJECT", V29_HC_INJECT_WIDE),
            hc_up_mix_wide: on("QWEN4_V29_HC_UP_MIX", V29_HC_UP_MIX_WIDE),
            lmhead: verify && on("QWEN4_V29_LMHEAD", V29_LMHEAD_TOPK32),
            verify,
            dflash2_dynlen: on("QWEN4_V29_DFLASH2_DYNLEN", V29_DFLASH2_SHORTLIST_DYNLEN),
        }
    }
}

/// Frozen V30 kernel ABI of `qwen4_sm120_v30.cuh` (Track W6-K): `(name, parameter count)`.
/// The `b16` kernels take the same arguments as the `B <= 8` kernels they widen (V17 / V18 /
/// Frozen V30 kernel ABI of `qwen4_sm120_v30.cuh` (Wave 6E): `(name, parameter count)`.
/// All optional.
pub const V30_KERNEL_ABI: [(&str, usize); 6] = [
    ("full_attn_decode_fp8_batched4_v30_sm120", 13),
    ("lmhead_nvfp4_topk_b16_v30_sm120", 10),
    ("gdn_recur_2warp_v30_sm120", 12),
    ("moe_gate_up_w4a4_m16_v30_sm120", 15),
    ("moe_down_w4a4_m16_v30_sm120", 13),
    ("lmhead_nvfp4_w4a4_topk32_v30_sm120", 11),
];

/// V30 / Wave 6 fields of `/debug/profile`.
pub fn v30_profile_fields(loaded: &[bool; 6], qsa_multimodal: bool) -> serde_json::Value {
    let missing: Vec<&str> = V30_KERNEL_ABI
        .iter()
        .zip(loaded)
        .filter(|(_, ok)| !**ok)
        .map(|((name, _), _)| *name)
        .collect();
    serde_json::json!({
        "v30_kernels_loaded": V30_KERNEL_ABI.len() - missing.len(),
        "v30_kernels_total": V30_KERNEL_ABI.len(),
        "v30_kernels_missing": missing,
        "v30_b16_enabled": false,
        "single_stream_max_verify_b": MAX_DECODE_BATCH,
        "qsa_multimodal_enabled": qsa_multimodal,
    })
}

/// Indices into [`V30_KERNEL_ABI`] (and `Kernels::v30`) of the kernels the engine dispatches.
pub const V30_FULL_ATTN_BATCHED4: usize = 0;
/// `lmhead_nvfp4_topk_b16_v30_sm120`: the FP16-activation fused `lm_head` top-k at `B = 1..=16`.
pub const V30_LMHEAD_TOPK_B16: usize = 1;
pub const V30_GDN_RECUR_2WARP: usize = 2;
pub const V30_MOE_GATE_UP_W4A4_M16: usize = 3;
pub const V30_MOE_DOWN_W4A4_M16: usize = 4;
pub const V30_LMHEAD_W4A4_TOPK32: usize = 5;
/// The only launch shape `gdn_recur_2warp_v30_sm120` accepts: 256 CTAs (32 heads x 8 tiles of 16
/// value columns) of 2 warps, enough to cover all 170 RTX 5090 SMs where V28's 128 CTAs left 42
/// idle. Any other shape returns without writing.
pub const V30_GDN_RECUR_2WARP_DIMS: LaunchDims = ((32, 8, 1), (64, 1, 1));

/// Launch shape of `lmhead_nvfp4_w4a4_topk32_v30_sm120`: 64 rows per CTA (four 16-row slabs
/// sharing each loaded vocab weight tile, halving vocab weight rereads at `B = 256`).
pub fn v30_lmhead_dims(b: usize, nvb: usize) -> LaunchDims {
    ((nvb.max(1) as u32, (b.max(1) as u32).div_ceil(64), 1), (128, 1, 1))
}

/// V30 paths resolved against `use_sm120`, the `QWEN4_V30_*` switches and the loaded kernels.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct V30Switches {
    /// `QWEN4_V30_MOE_M16` (default on): the W4A4 routed MoE runs 16-row tiles (V28 planner + V30
    /// gate/up and down) instead of the V26 32-row tiles, so experts holding a few rows (every
    /// `C * K = 128..384` verify, most experts of a 2K prefill) waste less MMA work.
    pub moe_m16: bool,
    /// `QWEN4_V30_GDN_2WARP` (default on): the chunk-16 GDN prefill recurrence runs the 256-CTA
    /// 2-warp kernel instead of V28's 128-CTA one (bit-identical outputs).
    pub gdn_2warp: bool,
    /// `QWEN4_V30_LMHEAD` (default on): 64-row-slab retiled W4A4 verify `lm_head` (halves 286 MB
    /// vocab weight rereads at `B = 256..384` under `C = 16..32`).
    pub lmhead: bool,
}

impl V30Switches {
    /// `v28_plan_loaded`: `moe_plan_tiles_m16_v28_sm120`, which builds the 16-row tile table.
    /// Live RTX 5090 A/B proved V26 `m32` MoE, V28 4-warp GDN, and V29 32-row LM head beat these
    /// three V30 experimental kernels at `b = 2048` and `C = 8..32`, so they stay opt-in via env.
    pub fn resolve(
        get: impl Fn(&str) -> Option<String>,
        loaded: [bool; 6],
        v28_plan_loaded: bool,
        use_sm120: bool,
    ) -> Self {
        Self::resolve_for_hardware(get, loaded, v28_plan_loaded, use_sm120, false)
    }

    /// Hardware-aware V30 kernel switch resolution:
    /// - Discrete `sm_120a` GPUs (RTX 5090 / RTX PRO 6000): all three stay opt-in (`V29` wins).
    /// - Unified-memory GB10 (`unified_memory && use_sm120`): `lmhead` (64-row slab retiled W4A4)
    ///   defaults ON because halving the `286 MiB` vocab weight rereads on the `237 GB/s` bus
    ///   boosted `C=1` (`+3.8%` -> `97.2 tok/s`) and `C=16` JSON (`+7.3%`). Override via
    ///   `QWEN4_V30_LMHEAD=0|1`.
    pub fn resolve_for_hardware(
        get: impl Fn(&str) -> Option<String>,
        loaded: [bool; 6],
        v28_plan_loaded: bool,
        use_sm120: bool,
        unified_memory: bool,
    ) -> Self {
        let on = |key: &str| use_sm120 && parse_default_off_env(get(key).as_deref());
        let lmhead_on = if unified_memory {
            use_sm120 && parse_default_on_env(get("QWEN4_V30_LMHEAD").as_deref())
        } else {
            on("QWEN4_V30_LMHEAD")
        };
        Self {
            moe_m16: on("QWEN4_V30_MOE_M16")
                && v28_plan_loaded
                && loaded[V30_MOE_GATE_UP_W4A4_M16]
                && loaded[V30_MOE_DOWN_W4A4_M16],
            gdn_2warp: on("QWEN4_V30_GDN_2WARP") && loaded[V30_GDN_RECUR_2WARP],
            lmhead: lmhead_on && loaded[V30_LMHEAD_W4A4_TOPK32],
        }
    }
}

/// Frozen V31 kernel ABI of `qwen4_sm120_v31.cuh` (Wave 9): `(name, parameter count)`. All optional.
pub const V31_KERNEL_ABI: [(&str, usize); 8] = [
    ("lmhead_nvfp4_w4a4_topk32_masked_v31_sm120", 13),
    ("apply_vocab_bitmask_f32_v31_sm120", 5),
    ("moe_plan_tiles_m64_v31_sm120", 2),
    ("moe_nvfp4_w4a4_gate_up_swiglu_m64_v31_sm120", 14),
    ("moe_nvfp4_w4a4_down_m64_v31_sm120", 12),
    ("nvfp4_gemv_batched_b16_v31_sm120", 8),
    ("moe_nvfp4_gate_up_swiglu_w4a16_v31_sm120", 11),
    ("moe_nvfp4_down_w4a16_v31_sm120", 9),
];

pub const V31_LMHEAD_MASKED: usize = 0;
pub const V31_APPLY_VOCAB_BITMASK: usize = 1;
pub const V31_MOE_PLAN_M64: usize = 2;
pub const V31_MOE_GATE_UP_M64: usize = 3;
pub const V31_MOE_DOWN_M64: usize = 4;
pub const V31_NVFP4_GEMV_B16: usize = 5;
pub const V31_MOE_GATE_UP_W4A16: usize = 6;
pub const V31_MOE_DOWN_W4A16: usize = 7;

/// V31 kernel availability and switch telemetry reported in `/debug/profile`.
pub fn v31_profile_fields(
    loaded: &[bool; 8],
    v31_moe_m64_enabled: bool,
    v31_moe_w4a16_enabled: bool,
    dflash2_attn_partial_v31_loaded: bool,
) -> serde_json::Value {
    let missing: Vec<&str> = V31_KERNEL_ABI
        .iter()
        .zip(loaded)
        .filter(|(_, ok)| !**ok)
        .map(|((name, _), _)| *name)
        .collect();
    serde_json::json!({
        "v31_kernels_loaded": V31_KERNEL_ABI.len() - missing.len(),
        "v31_kernels_total": V31_KERNEL_ABI.len(),
        "v31_kernels_missing": missing,
        "v31_moe_m64_enabled": v31_moe_m64_enabled,
        "v31_moe_w4a16_enabled": v31_moe_w4a16_enabled,
        "dflash2_attn_partial_v31_loaded": dflash2_attn_partial_v31_loaded,
    })
}

/// `true` when a `b`-row W4A4 routed MoE runs the V31 64-row-tile (256-thread, 8-warp) kernel
/// (halving routed-expert weight streaming traffic on `B >= 512` prefill chunks).
pub fn should_use_v31_moe_m64(enabled: bool, b: i32, loaded: bool) -> bool {
    enabled && loaded && b >= 512
}

/// `true` when a `b`-row W4A4 routed MoE runs the V30 16-row tiles: the switch is on and the
/// [`v28_moe_max_tiles`] bound fits the `tile_capacity` plan buffers (sized for the scratch's
/// `max_b`, so `1,264` tiles at `b = 2048`).
pub fn should_use_v30_moe_m16(enabled: bool, b: i32, tile_capacity: usize) -> bool {
    enabled && b > 0 && v28_moe_max_tiles(b as usize) <= tile_capacity
}

/// Split-KV partitions the concurrent paged verify attention may use (`1`, `2` or `4`, so CUDA
/// Graph B is captured at most three times per round shape).
pub const CONCURRENT_VERIFY_MAX_SPLITS: usize = 4;

/// Split-KV partitions of a concurrent verify round whose longest slot holds `max_kv_len` rows:
/// `1` below 2,048 rows, `2` up to 6,143 and `4` from 6,144, so an `8K..24K` slot no longer runs
/// its whole KV scan in one CTA while short slots idle. `QWEN4_PAGED_VERIFY_SPLITS` pins it
/// (`1`, `2..=3` -> `2`, `>= 4` -> `4`; `0` or junk keeps the automatic choice).
pub fn choose_paged_verify_splits(max_kv_len: usize, env: Option<&str>) -> usize {
    choose_paged_verify_splits_for_sm(max_kv_len, 48, env)
}

/// SM-aware split-KV partition count for concurrent speculative verify attention.
/// On 188-SM RTX PRO 6000 (`sm_count >= 180`), splits short-to-medium KV contexts (`>= 128` tok)
/// into `4` partitions (`64` CTAs at `C=8` instead of `16`, cutting `pack4` verify from `96.6 us`
/// to `~30 us`!) while preserving GB10 (`48`) and RTX 5090 (`170`) defaults.
pub fn choose_paged_verify_splits_for_sm(
    max_kv_len: usize,
    sm_count: usize,
    env: Option<&str>,
) -> usize {
    match env.and_then(|v| v.trim().parse::<usize>().ok()) {
        Some(1) => 1,
        Some(2 | 3) => 2,
        Some(n) if n >= 4 => CONCURRENT_VERIFY_MAX_SPLITS,
        _ if sm_count >= 180 && max_kv_len >= 128 => CONCURRENT_VERIFY_MAX_SPLITS,
        _ if max_kv_len >= 6144 => 4,
        _ if max_kv_len >= 2048 => 2,
        _ => 1,
    }
}

/// Initial physical VRAM pre-mapped per ElasticVMM KV layer (`20` K/V buffers total) at boot.
/// On 96 GB discrete GPUs (`elastic_kv_layer_bytes >= 256 MiB`, e.g. `544 MiB/layer`), pre-maps
/// `64 MiB/layer` (`1.28 GiB` total = `~8,192` pages = `131K` KV tokens) in `< 20 ms` at boot so
/// mid-benchmark `C=4..64` runs never hit `396 us` synchronous `cuMemCreate`/`cuMemMap` stalls.
pub fn concurrent_kv_initial_resident_bytes(elastic_kv_layer_bytes: usize) -> usize {
    let target = if elastic_kv_layer_bytes >= 256 * 1024 * 1024 {
        64 * 1024 * 1024
    } else {
        8 * 1024 * 1024
    };
    target.min(elastic_kv_layer_bytes)
}

/// Parametric split-KV partition count for concurrent plain decode (`K = 1`) running through the
/// `8:1` GQA-shared FP16 Tensor Core kernel (`full_attn_paged_fp8_verify_tc_v25_sm120`).
/// - Short contexts (`max_kv_len < 512`): `1` split (zero reduce overhead, still `8x` less KV
///   traffic than the per-query-head scalar V13 kernel).
/// - Long contexts (`>= 512`): smallest power of two in `{1, 2, 4, 8}` satisfying
///   `2 * c * splits >= sm_count`, capped to `max_splits_fit` and `max_kv_len / 256` so every SM
///   stays saturated on both 48-SM GB10 and 170-SM RTX 5090.
pub fn choose_paged_decode_splits(
    c: usize,
    max_kv_len: usize,
    sm_count: usize,
    max_splits_fit: usize,
) -> usize {
    if c == 0 || max_kv_len < 512 || max_splits_fit <= 1 {
        return 1;
    }
    let cap = max_splits_fit
        .min(8)
        .min((max_kv_len / 256).max(1));
    let mut splits = 1usize;
    let target_ctas = sm_count.max(1);
    while splits * 2 <= cap && 2 * c * splits < target_ctas {
        splits *= 2;
    }
    splits
}

/// `true` when the `[B_max, 16, splits, 256]` F32 verify partials and their `[B_max, 16, splits]`
/// `m` / `l` fit the DFlash2 drafter's split-KV buffers. The drafter only uses them while
/// drafting, which finishes (its drafts are read back) before the verify starts, so the verify
/// borrows them instead of allocating its own 24 MiB.
pub fn concurrent_verify_splits_fit(layout: &ConcurrentSpecLayout, splits: usize) -> bool {
    verify_split_partials_fit(layout.b_max, layout.splitkv_out, layout.splitkv_ml, splits)
}

/// [`concurrent_verify_splits_fit`] for `b_max` verify rows and buffers of `out_bytes` /
/// `ml_bytes` (each of `m` and `l`).
pub fn verify_split_partials_fit(b_max: usize, out_bytes: usize, ml_bytes: usize, splits: usize) -> bool {
    let rows = b_max * 16 * splits;
    out_bytes >= rows * 256 * 4 && ml_bytes >= rows * 4
}

/// Track W7-E (`C = 16..32`) state `/debug/profile` reports.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Wave7Profile {
    pub v30: V30Switches,
    /// Split-KV partitions of the last concurrent verify round.
    pub paged_verify_splits: usize,
    pub concurrent_spec_graph_captures: u64,
    pub concurrent_spec_graph_eager: u64,
    pub concurrent_spec_graph_evictions: u64,
    pub decode_stall_ms_total: f64,
    pub decode_stall_count: u64,
    pub kv_oom_truncations: u64,
    pub spec_fallback_ticks: u64,
    pub thinking_budget_closures: u64,
    pub auto_prefix_pins: u64,
}

/// Track W7-E fields of `/debug/profile`.
pub fn wave7_profile_fields(p: &Wave7Profile) -> serde_json::Value {
    serde_json::json!({
        "v30_moe_m16_enabled": p.v30.moe_m16,
        "v30_gdn_2warp_enabled": p.v30.gdn_2warp,
        "v30_lmhead_enabled": p.v30.lmhead,
        "paged_verify_splits": p.paged_verify_splits,
        "concurrent_spec_graph_captures": p.concurrent_spec_graph_captures,
        "concurrent_spec_graph_eager": p.concurrent_spec_graph_eager,
        "concurrent_spec_graph_evictions": p.concurrent_spec_graph_evictions,
        "concurrent_spec_graph_cache_max": CONCURRENT_SPEC_GRAPH_CACHE_MAX,
        "decode_stall_ms_total": p.decode_stall_ms_total,
        "decode_stall_count": p.decode_stall_count,
        "kv_oom_truncations": p.kv_oom_truncations,
        "spec_fallback_ticks": p.spec_fallback_ticks,
        "thinking_budget_closures": p.thinking_budget_closures,
        "auto_prefix_pins": p.auto_prefix_pins,
    })
}

/// V29 fields of `/debug/profile`.
pub fn v29_profile_fields(loaded: &[bool; 6], enabled: &V29Switches, draft_graph_hits: u64) -> serde_json::Value {
    let missing: Vec<&str> = V29_KERNEL_ABI
        .iter()
        .zip(loaded)
        .filter(|(_, ok)| !**ok)
        .map(|((name, _), _)| *name)
        .collect();
    serde_json::json!({
        "v29_kernels_loaded": V29_KERNEL_ABI.len() - missing.len(),
        "v29_kernels_total": V29_KERNEL_ABI.len(),
        "v29_kernels_missing": missing,
        "v29_shared_gate_enabled": enabled.shared_gate,
        "v29_hc_inject_wide_enabled": enabled.hc_inject_wide,
        "v29_hc_up_mix_wide_enabled": enabled.hc_up_mix_wide,
        "v29_lmhead_enabled": enabled.lmhead,
        "v29_verify_enabled": enabled.verify,
        "v29_dflash2_dynlen_enabled": enabled.dflash2_dynlen,
        "concurrent_spec_draft_graph_hits": draft_graph_hits,
    })
}

/// `true` when the `[n, k]` BF16 shared-expert gate of a `b`-row forward runs
/// `shared_gate_bf16_dot_v29_sm120` instead of `f32_to_bf16_vec` + a cuBLAS `N = 1` GEMM: one
/// output column (`n == 1`), `k % 4 == 0` (each lane reads 4 consecutive elements) and `b >= 2`
/// (decode at `b = 1` keeps its fused prelude kernels).
pub fn should_use_v29_shared_gate(enabled: bool, b: i32, n: i32, k: i32) -> bool {
    enabled && b >= 2 && n == 1 && k > 0 && k % 4 == 0
}

/// `true` when a `b`-row HC boundary runs the wide V29 inject+RMSNorm kernel: `b > 8`, where the
/// V7 / V14 / V18 fused kernels stop and the old path ran unfused launches.
pub fn should_use_v29_hc_wide(enabled: bool, b: i32) -> bool {
    enabled && b > MAX_DECODE_BATCH as i32
}

/// `true` when a `b`-row NVFP4 `hc.up` + 4-stream mix runs the V29 SIMT-tiled kernel (`b = 9..=512`).
/// At `b > 512` (2K prefill chunks), `cuBLASLt` FP4 Tensor Core GEMM beats the SIMT loop by ~2x+.
pub fn should_use_v29_hc_up_mix(enabled: bool, b: i32) -> bool {
    enabled && b > MAX_DECODE_BATCH as i32 && b <= 512
}

/// `true` when `launch_hc_mix_at` may dispatch FP32 V29/V33 `hc_up_mix`: blocked whenever
/// `bf16_prefill` is active because `hc_normed` holds BF16 rather than FP32.
pub fn should_use_fp32_v29_hc_up_mix(enabled: bool, b: i32, bf16_prefill: bool) -> bool {
    !bf16_prefill && should_use_v29_hc_up_mix(enabled, b)
}

/// Launch shape of `shared_gate_bf16_dot_v29_sm120`: one warp per row, 4 rows per CTA.
pub fn v29_shared_gate_dims(b: i32) -> LaunchDims {
    (((b.max(1) as u32).div_ceil(4), 1, 1), (128, 1, 1))
}

/// Launch shape of `fused_hc_inject_rmsnorm_wide_v29_sm120`: one CTA per `(stream, row)`.
pub fn v29_hc_inject_dims(b: i32) -> LaunchDims {
    ((4, b.max(1) as u32, 1), (256, 1, 1))
}

/// Launch shape of `fused_hc_up_mix_nvfp4_wide_v29_sm120`: 256 column CTAs x 16-row tiles.
pub fn v29_hc_up_mix_dims(b: i32) -> LaunchDims {
    ((256, (b.max(1) as u32).div_ceil(16), 1), (256, 1, 1))
}

/// Launch shape of `lmhead_nvfp4_w4a4_topk32_v29_sm120` over `b` rows and `nvb` vocab slices.
pub fn v29_lmhead_dims(b: usize, nvb: usize) -> LaunchDims {
    ((nvb as u32, (b.max(1) as u32).div_ceil(32), 1), (128, 1, 1))
}

/// Partial Top-32 lists per row the concurrent verify `lm_head` writes: 32 with the V29 kernel,
/// else the 16 of the V27 kernel / the V25 Stage-1.
pub fn concurrent_verify_lmhead_blocks(v29_lmhead: bool) -> usize {
    if v29_lmhead { V29_LMHEAD_V_BLOCKS } else { CONCURRENT_SPEC_LMHEAD_BLOCKS }
}

/// `cuBLASLt` NVFP4 `M` buckets idle prewarm resolves for a `max_b`-row scratch: the canonical
/// buckets up to `max_b`, then the 2,048-row prefill chunk and, on 4,096-row scratch, 4,096
/// (both already multiples of 16, so [`cublaslt_nvfp4_bucket_m`] maps those chunks onto them).
#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn cublaslt_prewarm_buckets(max_b: i32) -> Vec<i32> {
    CUBLASLT_NVFP4_CANONICAL_BUCKETS
        .iter()
        .copied()
        .chain([2048, 4096])
        .filter(|&b| b <= max_b)
        .collect()
}

/// `true` when the first `l1_tokens` prompt tokens (the shared L1 prefix) hold no image
/// placeholder, so its KV pages can be shared copy-on-write; images later in the prompt never
/// touch the shared rows.
pub fn l1_prefix_is_text_only(prompt_tokens: &[i32], l1_tokens: usize, image_pad_id: i32) -> bool {
    !prompt_tokens[..l1_tokens.min(prompt_tokens.len())].contains(&image_pad_id)
}

/// Copy descriptor that gathers stream 0 (`HIDDEN_SIZE` F32) of each of `b` HC rows
/// (`HC_COUNT x HIDDEN_SIZE` F32 apart) into a contiguous `[b, HIDDEN_SIZE]` F32 buffer: one
/// `cuMemcpy2DAsync` instead of `b` row copies.
#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn hc_stream0_gather_2d(dst: u64, src: u64, b: usize) -> cuda_memcpy2d_abi::CuMemcpy2D {
    let row = qwen4_core::HIDDEN_SIZE * 4;
    cuda_memcpy2d_abi::CuMemcpy2D::device(dst, row, src, SNAPSHOT_HC_STREAM_BYTES, row, b)
}

/// RAII pause of background Engram warmup: calls `set(true)` on creation and `set(false)` on
/// drop, so the resume runs on every exit path of the foreground prefill it brackets.
pub struct WarmupPauseGuard<F: FnMut(bool)> {
    pub(in crate::gpu_engine) set: F,
}

impl<F: FnMut(bool)> WarmupPauseGuard<F> {
    pub fn new(mut set: F) -> Self {
        set(true);
        Self { set }
    }
}

impl<F: FnMut(bool)> Drop for WarmupPauseGuard<F> {
    fn drop(&mut self) {
        (self.set)(false);
    }
}

/// When `QWEN4_PROFILE_VERIFY_LAYERS` captures its one verify forward profile: past the cold
/// first rounds (graph capture, page faults, allocator growth) and at a batch of interest.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VerifyProfileArm {
    /// Concurrent speculative rounds to skip first.
    pub min_round: u64,
    /// Smallest `C` (active slots) of the profiled round.
    pub min_c: usize,
}

/// Warm-up rounds `QWEN4_PROFILE_VERIFY_LAYERS` skips before profiling.
pub const VERIFY_PROFILE_WARM_ROUNDS: u64 = 4;

impl VerifyProfileArm {
    /// `1|true|on` profiles the first warmed round (`round >= 4`) at any `C`; an integer `n >= 2`
    /// waits for a warmed round with `C >= n` (e.g. `32` for the `C = 32` steady state). Unset,
    /// `0` or anything else leaves profiling off.
    pub fn parse(raw: Option<&str>) -> Option<Self> {
        let raw = raw?.trim();
        let min_c = match raw.parse::<usize>() {
            Ok(0) => return None,
            Ok(n) => n,
            Err(_) if parse_default_off_env(Some(raw)) => 1,
            Err(_) => return None,
        };
        Some(Self { min_round: VERIFY_PROFILE_WARM_ROUNDS, min_c })
    }

    /// `true` for the round to profile (`round` counts rounds already run).
    pub fn fires(&self, round: u64, c: usize) -> bool {
        round >= self.min_round && c >= self.min_c
    }
}

/// Smallest prefill chunk `QWEN4_PROFILE_PREFILL_LAYERS=1` profiles.
pub const PREFILL_PROFILE_MIN_ROWS: usize = 512;

/// One-line summary of a profiled prefill chunk: embedding, Layer-1 PLE, the 7 layer stages
/// of [`sum_verify_layer_stages`] over the 40 layers, the final HC + `lm_head`, and their total.
/// The PLE runs between Layer 0 and Layer 1, inside the span the next HC mark closes, so its
/// time moves from `hc_ms` to `ple_ms`.
pub fn prefill_layer_profile_line(totals: &[f64; 7], embed_ms: f64, ple_ms: f64, lmhead_ms: f64) -> String {
    let mut stages = *totals;
    stages[VerifyLayerStage::Hc as usize] -= ple_ms;
    let mut line = vec![format!("embed_ms={embed_ms:.3}"), format!("ple_ms={ple_ms:.3}")];
    line.extend(
        VERIFY_LAYER_STAGE_FIELDS
            .iter()
            .zip(&stages)
            .map(|(field, ms)| format!("{field}={ms:.3}")),
    );
    line.push(format!("lmhead_ms={lmhead_ms:.3}"));
    let total = embed_ms + ple_ms + stages.iter().sum::<f64>() + lmhead_ms;
    line.push(format!("total_ms={total:.3}"));
    line.join(" ")
}

/// Stages of the opt-in `QWEN4_PROFILE_VERIFY_LAYERS=1` concurrent verify forward profile, in
/// log order. Each mark closes the stage it names: the GPU time since the previous mark is
/// billed to it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VerifyLayerStage {
    /// HC mix (layer entry) and HC inject / boundary (after the attention half).
    Hc,
    GdnProj,
    GdnCore,
    AttnProj,
    AttnCore,
    /// MoE router + shared expert prelude.
    MoeShared,
    MoeRouted,
}

/// Log fields of [`VerifyLayerStage`], indexed by `stage as usize`.
pub const VERIFY_LAYER_STAGE_FIELDS: [&str; 7] = [
    "hc_ms",
    "gdn_proj_ms",
    "gdn_core_ms",
    "attn_proj_ms",
    "attn_core_ms",
    "moe_shared_ms",
    "moe_routed_ms",
];

/// Most events one profiled verify forward records: the start event plus at most 7 marks per
/// layer (a full-attention layer marks HC mix, q/k/v, core, o_proj, HC boundary, MoE prelude and
/// routed MoE; a GDN layer marks 6).
pub const VERIFY_LAYER_PROFILE_EVENTS: usize = qwen4_core::NUM_LAYERS * 7 + 1;

/// Sums `(stage, gpu_ms since the previous mark)` over every layer into per-stage totals.
pub fn sum_verify_layer_stages(marks: &[(VerifyLayerStage, f32)]) -> [f64; 7] {
    let mut totals = [0.0f64; 7];
    for &(stage, ms) in marks {
        totals[stage as usize] += f64::from(ms);
    }
    totals
}

/// One-line `field=ms` summary of [`sum_verify_layer_stages`] plus their total.
pub fn verify_layer_profile_line(totals: &[f64; 7]) -> String {
    let mut line: Vec<String> = VERIFY_LAYER_STAGE_FIELDS
        .iter()
        .zip(totals)
        .map(|(field, ms)| format!("{field}={ms:.3}"))
        .collect();
    line.push(format!("total_ms={:.3}", totals.iter().sum::<f64>()));
    line.join(" ")
}

/// Dense NVFP4 projections that were eligible for `cuBLASLt` W4A4 (`b >= cublaslt_min_b` and
/// `allow_cublaslt_nvfp4`) but fell back to the GEMV path because a step declined.
pub static CUBLASLT_FALLBACKS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Wave 3C state `/debug/profile` reports.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Wave3cProfile {
    pub v26_loaded: [bool; 8],
    pub v27_loaded: [bool; 3],
    pub qsa_sparse_enabled: bool,
    pub w4a4_prefill_enabled: bool,
    pub w4a4_prefill_min_b: usize,
    pub v27_fused_lmhead_enabled: bool,
    pub v27_gdn_tc_enabled: bool,
    pub shared_prefix_pages_saved: usize,
    pub shared_prefix_pages_saved_peak: u64,
    pub shared_prefix_pages_saved_total: u64,
    pub suffix_k12_rounds: u64,
    pub interleaved_prefill_admissions: u64,
    pub cublaslt_fallbacks: u64,
    /// `QWEN4_CONCURRENT_SPEC_GRAPHS` and CUDA graphs are on.
    pub concurrent_spec_graphs_enabled: bool,
    /// Concurrent speculative rounds that replayed captured verify graphs.
    pub concurrent_spec_graph_hits: u64,
    pub v28_loaded: [bool; 5],
    pub v28_enabled: V28Switches,
}

/// Wave 3C fields of `/debug/profile`.
pub fn wave3c_profile_fields(p: &Wave3cProfile) -> serde_json::Value {
    let count = |loaded: &[bool]| loaded.iter().filter(|ok| **ok).count();
    serde_json::json!({
        "v26_kernels_loaded": count(&p.v26_loaded),
        "v26_kernels_total": V26_KERNEL_ABI.len(),
        "v27_kernels_loaded": count(&p.v27_loaded),
        "v27_kernels_total": V27_KERNEL_ABI.len(),
        "qsa_sparse_enabled": p.qsa_sparse_enabled,
        "w4a4_prefill_enabled": p.w4a4_prefill_enabled,
        "w4a4_prefill_min_b": p.w4a4_prefill_min_b,
        "v27_fused_lmhead_enabled": p.v27_fused_lmhead_enabled,
        "v27_gdn_tc_enabled": p.v27_gdn_tc_enabled,
        "shared_prefix_pages_saved": p.shared_prefix_pages_saved,
        "shared_prefix_pages_saved_peak": p.shared_prefix_pages_saved_peak,
        "shared_prefix_pages_saved_total": p.shared_prefix_pages_saved_total,
        "suffix_k12_rounds": p.suffix_k12_rounds,
        "interleaved_prefill_admissions": p.interleaved_prefill_admissions,
        "cublaslt_fallbacks": p.cublaslt_fallbacks,
        "concurrent_spec_graphs_enabled": p.concurrent_spec_graphs_enabled,
        "concurrent_spec_graph_hits": p.concurrent_spec_graph_hits,
        "v28_kernels_loaded": count(&p.v28_loaded),
        "v28_kernels_total": V28_KERNEL_ABI.len(),
        "v28_shared_down_enabled": p.v28_enabled.shared_down,
        "v28_w4a16_moe_enabled": p.v28_enabled.w4a16_moe,
        "v28_gdn_enabled": p.v28_enabled.gdn,
    })
}

/// `true` when an L1 `.q4state` prefix of `prefix_tokens` ends on a KV page boundary, so slots
/// alias every prefix page read-only with no boundary copy.
pub fn l1_prefix_is_page_aligned(prefix_tokens: usize) -> bool {
    prefix_tokens > 0 && prefix_tokens.is_multiple_of(qwen4_cache::paged_slot_pool::KV_PAGE_TOKENS)
}

/// Tokens an L1 prefix would need appended to end on a page boundary (`0` when aligned).
pub fn pad_l1_prompt_hint(prefix_tokens: usize) -> usize {
    let page = qwen4_cache::paged_slot_pool::KV_PAGE_TOKENS;
    (page - prefix_tokens % page) % page
}

/// Wave 12B environment switches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Wave12bKnobs {
    /// `QWEN4_DFLASH2_INGEST_GRAPH` (default on): replay captured context ingest graphs.
    pub dflash2_ingest_graph: bool,
}

impl Wave12bKnobs {
    pub fn from_lookup(get: impl Fn(&str) -> Option<String>) -> Self {
        Self {
            dflash2_ingest_graph: parse_default_on_env(get("QWEN4_DFLASH2_INGEST_GRAPH").as_deref()),
        }
    }
}

/// Wave 12B fields `/debug/profile` adds next to the V21 fields.
pub fn v22_profile_fields(
    dflash2_ingest_b8_us: Option<f64>,
    dflash2_ingest_fc_us: Option<f64>,
    dflash2_fc_fp8: bool,
    dflash2_ingest_graph: bool,
) -> serde_json::Value {
    serde_json::json!({
        "dflash2_ingest_b8_us": dflash2_ingest_b8_us,
        "dflash2_ingest_fc_us": dflash2_ingest_fc_us,
        "dflash2_fc_fp8": dflash2_fc_fp8,
        "dflash2_ingest_graph": dflash2_ingest_graph,
    })
}

/// `/debug/profile` launch counts of the target decode HC up / down stages per step. The V21
/// kernel replaces the `hc_down` + next `hc_up_mix` of each of the 79 V7 inject boundaries
/// (40 attention + 39 MLP exits; the last layer combines), so exactly those launches move.
pub fn target_hc_component_counts(v21_hc: bool) -> [(&'static str, usize); 3] {
    const HC_UP_MIX: usize = 81;
    const HC_DOWN: usize = 80;
    let fused = if v21_hc { 2 * qwen4_core::NUM_LAYERS - 1 } else { 0 };
    [
        ("hc_up_mix", HC_UP_MIX - fused),
        ("hc_down", HC_DOWN - fused),
        ("hc_down_up_mix", fused),
    ]
}

#[cfg(feature = "cuda")]
mod cuda_part {
    use super::*;
    use super::super::LiveQwen4Engine;
    
    
    use super::super::spec_and_grammar::cuda_reexports::*;
    
    use super::super::qsa::cuda_reexports::*;
    use super::super::boot_and_vmm::*;
    
    
    
    use super::super::moe_and_layers::*;
    use std::collections::HashMap;
    use std::ffi::{CString, c_char, c_int, c_void};
    
    use std::path::Path;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::sync::{Arc, Mutex};
    use std::time::{Instant, SystemTime, UNIX_EPOCH};

    use anyhow::{Context, Result, anyhow, bail};
    
    use qwen4_core::{
        HC_COUNT, HC_LOWRANK, HIDDEN_SIZE, HardwareProfile, KvCacheDType,
        NUM_EXPERTS, VOCAB_SIZE,
    };
    use qwen4_kernels::backend::{
        CudaEvent, PdlLaunchAttrs,
        PinnedHostBuffer, UmaDeviceOrVmmBuffer, VmmDeviceBuffer,
    };
    use qwen4_kernels::{
        CapturedGraph, CudaBackend, CudaFunction, DeviceBuffer, KernelError, PtxModule,
    };
    
    use qwen4_weights::{
        FlatDType, FlatImageHeader,
        FlatTensorMeta,
    };
    
    

    use crate::qwen4_sampler::SamplingParams;
    use crate::qwen4_tokenizer::Qwen4Tokenizer;
    
    use crate::tool_routing::SuffixDraftMatcher;
    use super::super::config_and_types::cublaslt_nvfp4_abi::*;
    use super::super::config_and_types::cuda_memcpy2d_abi::CuMemcpy2D;

    pub(in crate::gpu_engine) const GDN_CONV_WEIGHT_BYTES: usize = 8192 * 4 * 2; // [8192, 4] BF16
    pub(in crate::gpu_engine) const GDN_CONV_STATE_BYTES: usize = 8192 * 3 * 4; // [8192, 3] F32
    pub(in crate::gpu_engine) const GDN_SSM_STATE_BYTES: usize = 32 * 128 * 128 * 2; // [32, 128, 128] BF16 (1 MiB)
    pub(in crate::gpu_engine) const PLE_CONV_STATE_BYTES: usize = 8192 * 9 * 4; // [8192, 9] F32 (dilation=3, k=4)
    pub(in crate::gpu_engine) const HC_STREAM_BYTES: usize = HC_COUNT * HIDDEN_SIZE * 4; // 8192 * 4 = 32 KiB
    pub(in crate::gpu_engine) const ENGRAM_TRIM_INTERVAL: usize = 256;
    pub(in crate::gpu_engine) const MAX_SPLITKV_SPLITS: usize = 16;
    // The V20 attention writes `V20_FULL_ATTN_TC_SPLITS` partials per row into `splitkv_*`.
    const _: () = assert!(V20_FULL_ATTN_TC_SPLITS as usize == MAX_SPLITKV_SPLITS);
    pub(in crate::gpu_engine) const ARGMAX_BLOCKS_PER_ROW: i32 = 128;
    pub(in crate::gpu_engine) const SHORTLIST_ARGMAX_PARTIALS: i32 = 256;
    pub(in crate::gpu_engine) const LMHEAD_TOPK_MAX_K: usize = 32;
    pub(in crate::gpu_engine) const ARGMAX_MAX_PARTIALS: usize = 256;
    pub(in crate::gpu_engine) const REPLAY_KV_STEP_BYTES: usize = 48 * 128 * 2; // [48, 128] BF16 per layer per log step
    pub(in crate::gpu_engine) const REPLAY_GB_STEP_BYTES: usize = 64 * 4; // [64] F32 per layer per log step
    pub(in crate::gpu_engine) const CUBLASLT_WORKSPACE_BYTES: usize = 16 * 1024 * 1024;

    pub(in crate::gpu_engine) type FnCuMemsetD8Async = unsafe extern "C" fn(u64, u8, usize, *mut c_void) -> c_int;
    pub(in crate::gpu_engine) type FnCuMemcpyDtoDAsync = unsafe extern "C" fn(u64, u64, usize, *mut c_void) -> c_int;
    pub(in crate::gpu_engine) type FnCuMemcpyHtoDAsync =
        unsafe extern "C" fn(u64, *const c_void, usize, *mut c_void) -> c_int;
    pub(in crate::gpu_engine) type FnCuMemcpyDtoHAsync = unsafe extern "C" fn(*mut c_void, u64, usize, *mut c_void) -> c_int;

    pub(in crate::gpu_engine) type CublasGemmExFn = unsafe extern "C" fn(
        *mut c_void,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        *const c_void,
        *const c_void,
        c_int,
        c_int,
        *const c_void,
        c_int,
        c_int,
        *const c_void,
        *mut c_void,
        c_int,
        c_int,
        c_int,
        c_int,
    ) -> c_int;
    pub(in crate::gpu_engine) type CublasDestroyFn = unsafe extern "C" fn(*mut c_void) -> c_int;

    unsafe extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        fn dlclose(handle: *mut c_void) -> c_int;
    }

    pub(in crate::gpu_engine) const RTLD_LAZY: c_int = 1;

    /// Stream-ordered async CUDA Driver memory helpers (`cuMemsetD8Async`, `cuMemcpyDtoDAsync_v2`,
    /// `cuMemcpyHtoDAsync_v2`, `cuMemcpyDtoHAsync_v2`) loaded dynamically from `libcuda.so.1`.
    pub(in crate::gpu_engine) struct CudaMemOps {
        pub(in crate::gpu_engine) lib: *mut c_void,
        pub(in crate::gpu_engine) memset_d8_async: FnCuMemsetD8Async,
        pub(in crate::gpu_engine) memcpy_dtod_async: FnCuMemcpyDtoDAsync,
        pub(in crate::gpu_engine) memcpy_htod_async: FnCuMemcpyHtoDAsync,
        pub(in crate::gpu_engine) memcpy_dtoh_async: FnCuMemcpyDtoHAsync,
        pub(in crate::gpu_engine) memcpy_2d_async: FnCuMemcpy2DAsync,
        pub(in crate::gpu_engine) mem_get_info: Option<FnCuMemGetInfo>,
        pub(in crate::gpu_engine) event_create: FnCuEventCreate,
        pub(in crate::gpu_engine) event_record: FnCuEventRecord,
        pub(in crate::gpu_engine) event_elapsed: FnCuEventElapsedTime,
        pub(in crate::gpu_engine) event_destroy: FnCuEventDestroy,
    }

    pub(in crate::gpu_engine) type FnCuMemcpy2DAsync = unsafe extern "C" fn(*const CuMemcpy2D, *mut c_void) -> c_int;
    pub(in crate::gpu_engine) type FnCuEventCreate = unsafe extern "C" fn(*mut *mut c_void, u32) -> c_int;
    pub(in crate::gpu_engine) type FnCuEventRecord = unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int;
    pub(in crate::gpu_engine) type FnCuEventElapsedTime = unsafe extern "C" fn(*mut f32, *mut c_void, *mut c_void) -> c_int;
    pub(in crate::gpu_engine) type FnCuEventDestroy = unsafe extern "C" fn(*mut c_void) -> c_int;

    pub(in crate::gpu_engine) type FnCuMemGetInfo = unsafe extern "C" fn(*mut usize, *mut usize) -> c_int;

    impl CudaMemOps {
        pub(in crate::gpu_engine) fn load() -> Result<Self> {
            let mut lib = std::ptr::null_mut();
            for cand in ["libcuda.so.1", "libcuda.so"] {
                let c = CString::new(cand)?;
                // SAFETY: `c` is a valid NUL-terminated soname.
                lib = unsafe { dlopen(c.as_ptr(), RTLD_LAZY) };
                if !lib.is_null() {
                    break;
                }
            }
            if lib.is_null() {
                bail!("failed to dlopen libcuda.so.1 / libcuda.so");
            }
            // SAFETY: `lib` is a valid dlopen handle for the CUDA driver.
            let load_sym = |names: &[&str]| -> Option<*mut c_void> {
                for &name in names {
                    let Ok(c) = CString::new(name) else {
                        continue;
                    };
                    let ptr = unsafe { dlsym(lib, c.as_ptr()) };
                    if !ptr.is_null() {
                        return Some(ptr);
                    }
                }
                None
            };
            let p_memset = load_sym(&["cuMemsetD8Async"]);
            let p_dtod = load_sym(&["cuMemcpyDtoDAsync_v2", "cuMemcpyDtoDAsync"]);
            let p_htod = load_sym(&["cuMemcpyHtoDAsync_v2", "cuMemcpyHtoDAsync"]);
            let p_dtoh = load_sym(&["cuMemcpyDtoHAsync_v2", "cuMemcpyDtoHAsync"]);
            let p_2d = load_sym(&["cuMemcpy2DAsync_v2"]);
            let p_ev_create = load_sym(&["cuEventCreate"]);
            let p_ev_record = load_sym(&["cuEventRecord"]);
            let p_ev_elapsed = load_sym(&["cuEventElapsedTime_v2", "cuEventElapsedTime"]);
            let p_ev_destroy = load_sym(&["cuEventDestroy_v2", "cuEventDestroy"]);
            let (
                Some(p_memset),
                Some(p_dtod),
                Some(p_htod),
                Some(p_dtoh),
                Some(p_2d),
                Some(p_ev_create),
                Some(p_ev_record),
                Some(p_ev_elapsed),
                Some(p_ev_destroy),
            ) = (
                p_memset,
                p_dtod,
                p_htod,
                p_dtoh,
                p_2d,
                p_ev_create,
                p_ev_record,
                p_ev_elapsed,
                p_ev_destroy,
            )
            else {
                // SAFETY: `lib` was opened above.
                unsafe {
                    let _ = dlclose(lib);
                }
                bail!("missing required async memcpy/memset/event symbols in libcuda");
            };
            // SAFETY: Symbols match CUDA Driver API C signatures.
            unsafe {
                Ok(Self {
                    lib,
                    memset_d8_async: std::mem::transmute::<*mut c_void, FnCuMemsetD8Async>(
                        p_memset,
                    ),
                    memcpy_dtod_async: std::mem::transmute::<*mut c_void, FnCuMemcpyDtoDAsync>(
                        p_dtod,
                    ),
                    memcpy_htod_async: std::mem::transmute::<*mut c_void, FnCuMemcpyHtoDAsync>(
                        p_htod,
                    ),
                    memcpy_dtoh_async: std::mem::transmute::<*mut c_void, FnCuMemcpyDtoHAsync>(
                        p_dtoh,
                    ),
                    memcpy_2d_async: std::mem::transmute::<*mut c_void, FnCuMemcpy2DAsync>(p_2d),
                    mem_get_info: load_sym(&["cuMemGetInfo_v2", "cuMemGetInfo"])
                        .map(|p| std::mem::transmute::<*mut c_void, FnCuMemGetInfo>(p)),
                    event_create: std::mem::transmute::<*mut c_void, FnCuEventCreate>(p_ev_create),
                    event_record: std::mem::transmute::<*mut c_void, FnCuEventRecord>(p_ev_record),
                    event_elapsed: std::mem::transmute::<*mut c_void, FnCuEventElapsedTime>(
                        p_ev_elapsed,
                    ),
                    event_destroy: std::mem::transmute::<*mut c_void, FnCuEventDestroy>(
                        p_ev_destroy,
                    ),
                })
            }
        }

        /// `(free, total)` device memory of the current context.
        pub(in crate::gpu_engine) fn mem_get_info(&self) -> Result<(usize, usize)> {
            let f = self
                .mem_get_info
                .ok_or_else(|| anyhow!("cuMemGetInfo_v2 is not exported by libcuda"))?;
            let (mut free, mut total) = (0usize, 0usize);
            // SAFETY: Both out-pointers are valid stack locals; a context is current.
            let rc = unsafe { f(&mut free, &mut total) };
            if rc != 0 {
                bail!("cuMemGetInfo_v2 failed with CUDA status {rc}");
            }
            Ok((free, total))
        }

        pub(in crate::gpu_engine) fn create_timing_event(&self) -> Result<*mut c_void> {
            let mut ev: *mut c_void = std::ptr::null_mut();
            // SAFETY: `ev` is a valid stack pointer; flags = 0 enables GPU timing.
            let rc = unsafe { (self.event_create)(&mut ev, 0) };
            if rc != 0 {
                bail!("cuEventCreate failed with CUDA status {rc}");
            }
            Ok(ev)
        }

        pub(in crate::gpu_engine) fn record_event(&self, ev: *mut c_void, stream: *mut c_void) -> Result<()> {
            // SAFETY: `ev` and `stream` are valid CUDA handles.
            let rc = unsafe { (self.event_record)(ev, stream) };
            if rc != 0 {
                bail!("cuEventRecord failed with CUDA status {rc}");
            }
            Ok(())
        }

        pub(in crate::gpu_engine) fn event_elapsed_us(&self, start: *mut c_void, end: *mut c_void) -> Option<u64> {
            let mut ms = 0.0f32;
            // SAFETY: Both events have completed on the stream before elapsed query.
            let rc = unsafe { (self.event_elapsed)(&mut ms, start, end) };
            if rc == 0 && ms.is_finite() && ms >= 0.0 {
                Some((ms as f64 * 1000.0) as u64)
            } else {
                None
            }
        }

        pub(in crate::gpu_engine) fn destroy_event(&self, ev: *mut c_void) {
            if !ev.is_null() {
                // SAFETY: `ev` was created by `create_timing_event`.
                let _ = unsafe { (self.event_destroy)(ev) };
            }
        }

        pub(in crate::gpu_engine) fn memset_zero_async(&self, dst: u64, bytes: usize, stream: *mut c_void) -> Result<()> {
            if bytes == 0 {
                return Ok(());
            }
            // SAFETY: Caller passes a valid device pointer and byte count on `stream`.
            let rc = unsafe { (self.memset_d8_async)(dst, 0, bytes, stream) };
            if rc != 0 {
                bail!("cuMemsetD8Async failed with CUDA status {rc}");
            }
            Ok(())
        }

        pub(in crate::gpu_engine) fn memcpy_dtod_async(
            &self,
            dst: u64,
            src: u64,
            bytes: usize,
            stream: *mut c_void,
        ) -> Result<()> {
            if bytes == 0 {
                return Ok(());
            }
            // SAFETY: Caller passes valid device pointers and byte count on `stream`.
            let rc = unsafe { (self.memcpy_dtod_async)(dst, src, bytes, stream) };
            if rc != 0 {
                bail!("cuMemcpyDtoDAsync_v2 failed with CUDA status {rc}");
            }
            Ok(())
        }

        pub(in crate::gpu_engine) fn memcpy_htod_async(&self, dst: u64, src: &[u8], stream: *mut c_void) -> Result<()> {
            if src.is_empty() {
                return Ok(());
            }
            // SAFETY: `src` is valid readable host memory and `dst` holds at least `src.len()` bytes.
            let rc =
                unsafe { (self.memcpy_htod_async)(dst, src.as_ptr().cast(), src.len(), stream) };
            if rc != 0 {
                bail!("cuMemcpyHtoDAsync_v2 failed with CUDA status {rc}");
            }
            Ok(())
        }

        /// Stream-ordered strided device-to-device copy (see [`CuMemcpy2D::device`]).
        pub(in crate::gpu_engine) fn memcpy_dtod_2d_async(&self, copy: &CuMemcpy2D, stream: *mut c_void) -> Result<()> {
            if copy.width_in_bytes == 0 || copy.height == 0 {
                return Ok(());
            }
            // SAFETY: `copy` is a valid `CUDA_MEMCPY2D` naming device ranges the caller owns; the
            // driver reads the descriptor before returning.
            let rc = unsafe { (self.memcpy_2d_async)(copy, stream) };
            if rc != 0 {
                bail!("cuMemcpy2DAsync_v2 failed with CUDA status {rc}");
            }
            Ok(())
        }

        /// Scatters the packed host block `src` (`height` rows of `width` bytes) into device rows
        /// `dst_pitch` bytes apart starting at `dst` (see [`CuMemcpy2D::host_to_device`]).
        pub(in crate::gpu_engine) fn memcpy_htod_2d_async(
            &self,
            dst: u64,
            dst_pitch: usize,
            src: &[u8],
            (width, height): (usize, usize),
            stream: *mut c_void,
        ) -> Result<()> {
            if width == 0 || height == 0 {
                return Ok(());
            }
            if src.len() < width * height {
                bail!("2D upload of {height} x {width} bytes from a {}-byte host block", src.len());
            }
            let copy = CuMemcpy2D::host_to_device(dst, dst_pitch, src.as_ptr(), width, width, height);
            // SAFETY: `copy` reads `height * width` bytes of `src` (checked above), which outlives
            // the call; the driver stages pageable host memory before returning.
            let rc = unsafe { (self.memcpy_2d_async)(&copy, stream) };
            if rc != 0 {
                bail!("cuMemcpy2DAsync_v2 (host to device) failed with CUDA status {rc}");
            }
            Ok(())
        }

        pub(in crate::gpu_engine) fn memcpy_dtoh_async(&self, dst: &mut [u8], src: u64, stream: *mut c_void) -> Result<()> {
            if dst.is_empty() {
                return Ok(());
            }
            // SAFETY: `dst` is valid writable host memory and `src` holds at least `dst.len()` bytes.
            let rc = unsafe {
                (self.memcpy_dtoh_async)(dst.as_mut_ptr().cast(), src, dst.len(), stream)
            };
            if rc != 0 {
                bail!("cuMemcpyDtoHAsync_v2 failed with CUDA status {rc}");
            }
            Ok(())
        }
    }

    /// Launches `func` via `cuLaunchKernelEx` with Blackwell PDL attributes when `use_pdl` is
    /// enabled, falling back transparently to `cuLaunchKernel` if `cuLaunchKernelEx` is unavailable.
    ///
    /// # Safety
    /// `kernel_params` must match the exact parameter layout of `func`'s CUDA kernel signature.
    pub(in crate::gpu_engine) unsafe fn launch_pdl_if_supported(
        func: &CudaFunction,
        grid_dim: (u32, u32, u32),
        block_dim: (u32, u32, u32),
        shared_mem_bytes: u32,
        stream: *mut c_void,
        use_pdl: bool,
        kernel_params: &mut [*mut c_void],
    ) -> Result<()> {
        if use_pdl {
            // SAFETY: Caller upholds exact ABI match between `kernel_params` and `func`.
            match unsafe {
                func.launch_ex(
                    grid_dim,
                    block_dim,
                    shared_mem_bytes,
                    stream,
                    PdlLaunchAttrs::enabled(),
                    kernel_params,
                )
            } {
                Ok(()) => return Ok(()),
                Err(KernelError::CudaUnavailable(_)) => {}
                Err(err) => return Err(err.into()),
            }
        }
        // SAFETY: Caller upholds exact ABI match between `kernel_params` and `func`.
        unsafe { func.launch(grid_dim, block_dim, shared_mem_bytes, stream, kernel_params) }?;
        Ok(())
    }

    /// Timing-enabled CUDA events (`cuEventCreate` flags `0`) for stream-ordered GPU stage
    /// times. A record is about a microsecond of host time and adds no synchronization; read
    /// [`Self::elapsed_ms`] only once the stream has been synchronized past both events.
    pub(in crate::gpu_engine) struct TimedEvents {
        pub(in crate::gpu_engine) events: Vec<*mut c_void>,
        pub(in crate::gpu_engine) record_fn: FnCuEventRecord,
        pub(in crate::gpu_engine) elapsed_fn: FnCuEventElapsedTime,
        pub(in crate::gpu_engine) destroy_fn: FnCuEventDestroy,
    }

    impl TimedEvents {
        /// Creates `n` events in the current context.
        pub(in crate::gpu_engine) fn new(mem_ops: &CudaMemOps, n: usize) -> Result<Self> {
            let mut out = Self {
                events: Vec::with_capacity(n),
                record_fn: mem_ops.event_record,
                elapsed_fn: mem_ops.event_elapsed,
                destroy_fn: mem_ops.event_destroy,
            };
            for _ in 0..n {
                let mut ev = std::ptr::null_mut();
                // SAFETY: `ev` is a valid out-pointer; a context is current on this thread.
                let rc = unsafe { (mem_ops.event_create)(&mut ev, 0) };
                if rc != 0 {
                    bail!("cuEventCreate failed with CUDA status {rc}");
                }
                out.events.push(ev);
            }
            Ok(out)
        }

        pub(in crate::gpu_engine) fn len(&self) -> usize {
            self.events.len()
        }

        pub(in crate::gpu_engine) fn record(&self, i: usize, stream: *mut c_void) -> Result<()> {
            // SAFETY: `events[i]` is a live event and `stream` the engine's live stream.
            let rc = unsafe { (self.record_fn)(self.events[i], stream) };
            if rc != 0 {
                bail!("cuEventRecord failed with CUDA status {rc}");
            }
            Ok(())
        }

        /// GPU milliseconds between the recorded events `a` and `b`.
        pub(in crate::gpu_engine) fn elapsed_ms(&self, a: usize, b: usize) -> Result<f32> {
            let mut ms = 0.0f32;
            // SAFETY: Both events are live and were recorded before the last stream sync.
            let rc = unsafe { (self.elapsed_fn)(&mut ms, self.events[a], self.events[b]) };
            if rc != 0 {
                bail!("cuEventElapsedTime failed with CUDA status {rc}");
            }
            Ok(ms)
        }
    }

    impl Drop for TimedEvents {
        fn drop(&mut self) {
            for &ev in &self.events {
                // SAFETY: Each event was created by `cuEventCreate` and is destroyed once.
                unsafe {
                    (self.destroy_fn)(ev);
                }
            }
        }
    }

    /// Indices of the 4 [`TimedEvents`] bracketing a concurrent speculative round's verify
    /// forward, `lm_head` + stochastic verify, and V25 rollback.
    pub(in crate::gpu_engine) const SPEC_EV_BEFORE_VERIFY: usize = 0;
    pub(in crate::gpu_engine) const SPEC_EV_AFTER_FORWARD: usize = 1;
    pub(in crate::gpu_engine) const SPEC_EV_AFTER_LMHEAD: usize = 2;
    pub(in crate::gpu_engine) const SPEC_EV_AFTER_ROLLBACK: usize = 3;

    /// Opt-in per-stage marks across one concurrent verify forward
    /// (`QWEN4_PROFILE_VERIFY_LAYERS=1`): event 0 is recorded before layer 0, then each
    /// [`Self::mark`] records the next event and closes the named stage.
    pub(in crate::gpu_engine) struct VerifyLayerProfiler {
        pub(in crate::gpu_engine) events: TimedEvents,
        pub(in crate::gpu_engine) stages: std::cell::RefCell<Vec<VerifyLayerStage>>,
    }

    impl VerifyLayerProfiler {
        pub(in crate::gpu_engine) fn new(mem_ops: &CudaMemOps) -> Result<Self> {
            Ok(Self {
                events: TimedEvents::new(mem_ops, VERIFY_LAYER_PROFILE_EVENTS)?,
                stages: std::cell::RefCell::new(Vec::with_capacity(VERIFY_LAYER_PROFILE_EVENTS)),
            })
        }

        pub(in crate::gpu_engine) fn start(&self, stream: *mut c_void) -> Result<()> {
            self.stages.borrow_mut().clear();
            self.events.record(0, stream)
        }

        pub(in crate::gpu_engine) fn mark(&self, stage: VerifyLayerStage, stream: *mut c_void) -> Result<()> {
            let mut stages = self.stages.borrow_mut();
            let next = stages.len() + 1;
            if next >= self.events.len() {
                bail!("verify layer profile ran out of events at {next}");
            }
            self.events.record(next, stream)?;
            stages.push(stage);
            Ok(())
        }

        /// Per-stage GPU totals; call after the stream synchronized past the last mark.
        pub(in crate::gpu_engine) fn totals(&self) -> Result<[f64; 7]> {
            let stages = self.stages.borrow();
            let marks = stages
                .iter()
                .enumerate()
                .map(|(i, &stage)| Ok((stage, self.events.elapsed_ms(i, i + 1)?)))
                .collect::<Result<Vec<_>>>()?;
            Ok(sum_verify_layer_stages(&marks))
        }
    }

    /// Edge events of a `QWEN4_PROFILE_PREFILL_LAYERS` chunk (indices into
    /// `PrefillLayerProfiler::edges`).
    pub(in crate::gpu_engine) const PREFILL_EV_START: usize = 0;
    pub(in crate::gpu_engine) const PREFILL_EV_AFTER_EMBED: usize = 1;
    pub(in crate::gpu_engine) const PREFILL_EV_BEFORE_PLE: usize = 2;
    pub(in crate::gpu_engine) const PREFILL_EV_AFTER_PLE: usize = 3;
    pub(in crate::gpu_engine) const PREFILL_EV_AFTER_LAYERS: usize = 4;
    pub(in crate::gpu_engine) const PREFILL_EV_AFTER_LMHEAD: usize = 5;

    /// Opt-in (`QWEN4_PROFILE_PREFILL_LAYERS=1`) GPU profile of each prefill chunk of at least
    /// [`PREFILL_PROFILE_MIN_ROWS`] rows: the 7 per-layer stages through the same marks as the
    /// verify profile, plus edge events around the embedding, Layer-1 PLE and `lm_head`.
    pub(in crate::gpu_engine) struct PrefillLayerProfiler {
        pub(in crate::gpu_engine) layers: VerifyLayerProfiler,
        pub(in crate::gpu_engine) edges: TimedEvents,
    }

    impl PrefillLayerProfiler {
        pub(in crate::gpu_engine) fn new(mem_ops: &CudaMemOps) -> Result<Self> {
            Ok(Self {
                layers: VerifyLayerProfiler::new(mem_ops)?,
                edges: TimedEvents::new(mem_ops, PREFILL_EV_AFTER_LMHEAD + 1)?,
            })
        }

        /// The log line; call after the stream synchronized past `PREFILL_EV_AFTER_LMHEAD`.
        pub(in crate::gpu_engine) fn line(&self) -> Result<String> {
            let e = &self.edges;
            Ok(prefill_layer_profile_line(
                &self.layers.totals()?,
                f64::from(e.elapsed_ms(PREFILL_EV_START, PREFILL_EV_AFTER_EMBED)?),
                f64::from(e.elapsed_ms(PREFILL_EV_BEFORE_PLE, PREFILL_EV_AFTER_PLE)?),
                f64::from(e.elapsed_ms(PREFILL_EV_AFTER_LAYERS, PREFILL_EV_AFTER_LMHEAD)?),
            ))
        }
    }

    /// [`VerifyLayerProfiler::mark`] when the context carries a profiler.
    pub(in crate::gpu_engine) fn mark_verify_stage(ctx: &DenseCtx<'_>, stage: VerifyLayerStage) -> Result<()> {
        match ctx.layer_prof {
            Some(p) => p.mark(stage, ctx.stream),
            None => Ok(()),
        }
    }

    impl Drop for CudaMemOps {
        fn drop(&mut self) {
            if !self.lib.is_null() {
                // SAFETY: `self.lib` was opened by `dlopen`.
                unsafe {
                    let _ = dlclose(self.lib);
                }
            }
        }
    }

    /// Runtime `dlopen` wrapper for NVIDIA `libcublas.so.13` (Blackwell `sm_121` BF16 Tensor Cores).
    pub(in crate::gpu_engine) struct CublasTensorCore {
        pub(in crate::gpu_engine) lib: *mut c_void,
        pub(in crate::gpu_engine) handle: *mut c_void,
        pub(in crate::gpu_engine) set_stream_fn: unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int,
        pub(in crate::gpu_engine) gemm_ex: CublasGemmExFn,
        pub(in crate::gpu_engine) destroy: CublasDestroyFn,
    }

    // SAFETY: `CublasTensorCore` is moved once across the startup scope thread join and accessed
    // exclusively from the single owning engine thread thereafter.
    unsafe impl Send for CublasTensorCore {}

    impl CublasTensorCore {
        pub(in crate::gpu_engine) fn new(stream: *mut c_void) -> Option<Self> {
            let mut lib = std::ptr::null_mut();
            for cand in ["libcublas.so.13", "libcublas.so.12", "libcublas.so"] {
                let c = CString::new(cand).ok()?;
                // SAFETY: `c` is a valid NUL-terminated library soname.
                lib = unsafe { dlopen(c.as_ptr(), RTLD_LAZY) };
                if !lib.is_null() {
                    break;
                }
            }
            if lib.is_null() {
                return None;
            }
            // SAFETY: Symbols match NVIDIA cuBLAS C ABI.
            unsafe {
                let load = |name: &str| -> *mut c_void {
                    let c = CString::new(name).expect("valid C symbol name");
                    dlsym(lib, c.as_ptr())
                };
                let p_create = load("cublasCreate_v2");
                let p_set_stream = load("cublasSetStream_v2");
                let p_gemm_ex = load("cublasGemmEx");
                let p_destroy = load("cublasDestroy_v2");
                if p_create.is_null()
                    || p_set_stream.is_null()
                    || p_gemm_ex.is_null()
                    || p_destroy.is_null()
                {
                    let _ = dlclose(lib);
                    return None;
                }
                let create = std::mem::transmute::<
                    *mut c_void,
                    unsafe extern "C" fn(*mut *mut c_void) -> c_int,
                >(p_create);
                let set_stream = std::mem::transmute::<
                    *mut c_void,
                    unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int,
                >(p_set_stream);
                let mut handle = std::ptr::null_mut();
                if create(&mut handle) != 0 || set_stream(handle, stream) != 0 {
                    let _ = dlclose(lib);
                    return None;
                }
                Some(Self {
                    lib,
                    handle,
                    set_stream_fn: set_stream,
                    gemm_ex: std::mem::transmute::<*mut c_void, CublasGemmExFn>(p_gemm_ex),
                    destroy: std::mem::transmute::<*mut c_void, CublasDestroyFn>(p_destroy),
                })
            }
        }

        /// Re-binds this cuBLAS handle onto `stream` (e.g. a Green Context compute/decode stream).
        pub(in crate::gpu_engine) fn set_stream(&self, stream: *mut c_void) -> Result<()> {
            // SAFETY: `self.handle` is a live cuBLAS handle and `stream` is a live CUDA stream.
            let st = unsafe { (self.set_stream_fn)(self.handle, stream) };
            if st != 0 {
                bail!("cublasSetStream_v2 failed with status {st}");
            }
            Ok(())
        }

        /// Returns the raw `cublasHandle_t` so `VisionEncoderGpu` can share it without a second
        /// `cublasCreate_v2` initialization.
        pub(in crate::gpu_engine) fn raw_handle(&self) -> *mut c_void {
            self.handle
        }

        /// Computes row-major `Y[B, N] (F32) = X[B, K] (BF16) * W[N, K]^T (BF16)` on Tensor Cores.
        pub(in crate::gpu_engine) fn gemm_bf16_f32(
            &self,
            w_bf16: u64,
            x_bf16: u64,
            y_f32: u64,
            dims: (i32, i32, i32),
        ) -> Result<()> {
            const CUBLAS_OP_N: c_int = 0;
            const CUBLAS_OP_T: c_int = 1;
            const CUDA_R_32F: c_int = 0;
            const CUDA_R_16BF: c_int = 14;
            const CUBLAS_COMPUTE_32F: c_int = 68;
            const CUBLAS_GEMM_DEFAULT_TENSOR_OP: c_int = 99;
            let (n, b, k) = dims;
            let alpha: f32 = 1.0;
            let beta: f32 = 0.0;
            // SAFETY: Device pointers and dimensions match cuBLAS column-major transposed layout.
            let status = unsafe {
                (self.gemm_ex)(
                    self.handle,
                    CUBLAS_OP_T,
                    CUBLAS_OP_N,
                    n,
                    b,
                    k,
                    (&alpha as *const f32).cast(),
                    w_bf16 as *const c_void,
                    CUDA_R_16BF,
                    k,
                    x_bf16 as *const c_void,
                    CUDA_R_16BF,
                    k,
                    (&beta as *const f32).cast(),
                    y_f32 as *mut c_void,
                    CUDA_R_32F,
                    n,
                    CUBLAS_COMPUTE_32F,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP,
                )
            };
            if status != 0 {
                bail!("cublasGemmEx failed with status {status}");
            }
            Ok(())
        }
    }

    impl Drop for CublasTensorCore {
        fn drop(&mut self) {
            // SAFETY: `self.handle` and `self.lib` were initialized in `CublasTensorCore::new`.
            unsafe {
                let _ = (self.destroy)(self.handle);
                let _ = dlclose(self.lib);
            }
        }
    }

    pub(in crate::gpu_engine) type FnCublasLtCreate = unsafe extern "C" fn(*mut *mut c_void) -> c_int;
    pub(in crate::gpu_engine) type FnCublasLtDestroy = unsafe extern "C" fn(*mut c_void) -> c_int;
    pub(in crate::gpu_engine) type FnCublasLtMatmulDescCreate = unsafe extern "C" fn(*mut *mut c_void, c_int, c_int) -> c_int;
    pub(in crate::gpu_engine) type FnCublasLtMatmulDescSetAttr =
        unsafe extern "C" fn(*mut c_void, c_int, *const c_void, usize) -> c_int;
    pub(in crate::gpu_engine) type FnCublasLtMatmulDescDestroy = unsafe extern "C" fn(*mut c_void) -> c_int;
    pub(in crate::gpu_engine) type FnCublasLtMatrixLayoutCreate =
        unsafe extern "C" fn(*mut *mut c_void, c_int, u64, u64, i64) -> c_int;
    pub(in crate::gpu_engine) type FnCublasLtMatrixLayoutDestroy = unsafe extern "C" fn(*mut c_void) -> c_int;
    pub(in crate::gpu_engine) type FnCublasLtMatmulPrefCreate = unsafe extern "C" fn(*mut *mut c_void) -> c_int;
    pub(in crate::gpu_engine) type FnCublasLtMatmulPrefSetAttr =
        unsafe extern "C" fn(*mut c_void, c_int, *const c_void, usize) -> c_int;
    pub(in crate::gpu_engine) type FnCublasLtMatmulPrefDestroy = unsafe extern "C" fn(*mut c_void) -> c_int;
    pub(in crate::gpu_engine) type FnCublasLtAlgoGetHeuristic = unsafe extern "C" fn(
        *mut c_void,
        *mut c_void,
        *mut c_void,
        *mut c_void,
        *mut c_void,
        *mut c_void,
        *mut c_void,
        c_int,
        *mut CublasLtMatmulHeuristicResult,
        *mut c_int,
    ) -> c_int;
    pub(in crate::gpu_engine) type FnCublasLtMatmul = unsafe extern "C" fn(
        *mut c_void,
        *mut c_void,
        *const c_void,
        *const c_void,
        *mut c_void,
        *const c_void,
        *mut c_void,
        *const c_void,
        *const c_void,
        *mut c_void,
        *mut c_void,
        *mut c_void,
        *const CublasLtMatmulAlgo,
        *mut c_void,
        usize,
        *mut c_void,
    ) -> c_int;

    #[derive(Clone, Copy)]
    pub(in crate::gpu_engine) struct CachedNvfp4Plan {
        pub(in crate::gpu_engine) op_desc: *mut c_void,
        pub(in crate::gpu_engine) a_desc: *mut c_void,
        pub(in crate::gpu_engine) b_desc: *mut c_void,
        pub(in crate::gpu_engine) c_desc: *mut c_void,
        pub(in crate::gpu_engine) algo: CublasLtMatmulAlgo,
        pub(in crate::gpu_engine) ws_bytes: usize,
    }

    /// Dynamic `dlopen("libcublasLt.so.13" / "libcublasLt.so.12")` wrapper for Blackwell `sm_120a`
    /// block-16 NVFP4 (`VEC16_UE4M3`, 128x4 swizzled scale) Tensor Core prefill GEMMs (`B >= 16`).
    ///
    /// Caches `(op_desc, a_desc, b_desc, c_desc, algo, ws_bytes)` per canonical `(N, B_bucket, K)`
    /// shape so steady-state prefill GEMMs only update scale pointers before `cublasLtMatmul`.
    pub(in crate::gpu_engine) struct CublasLtNvfp4 {
        pub(in crate::gpu_engine) lib: *mut c_void,
        pub(in crate::gpu_engine) handle: *mut c_void,
        pub(in crate::gpu_engine) workspace: DeviceBuffer,
        pub(in crate::gpu_engine) plan_cache: Mutex<HashMap<(i32, i32, i32, bool), Option<CachedNvfp4Plan>>>,
        pub(in crate::gpu_engine) destroy: FnCublasLtDestroy,
        pub(in crate::gpu_engine) matmul_desc_create: FnCublasLtMatmulDescCreate,
        pub(in crate::gpu_engine) matmul_desc_set_attr: FnCublasLtMatmulDescSetAttr,
        pub(in crate::gpu_engine) matmul_desc_destroy: FnCublasLtMatmulDescDestroy,
        pub(in crate::gpu_engine) layout_create: FnCublasLtMatrixLayoutCreate,
        pub(in crate::gpu_engine) layout_destroy: FnCublasLtMatrixLayoutDestroy,
        pub(in crate::gpu_engine) pref_create: FnCublasLtMatmulPrefCreate,
        pub(in crate::gpu_engine) pref_set_attr: FnCublasLtMatmulPrefSetAttr,
        pub(in crate::gpu_engine) pref_destroy: FnCublasLtMatmulPrefDestroy,
        pub(in crate::gpu_engine) algo_get_heuristic: FnCublasLtAlgoGetHeuristic,
        pub(in crate::gpu_engine) matmul: FnCublasLtMatmul,
    }

    // SAFETY: `CublasLtNvfp4` is owned by `LiveQwen4Engine` on a single dedicated GPU worker thread.
    unsafe impl Send for CublasLtNvfp4 {}
    unsafe impl Sync for CublasLtNvfp4 {}

    #[derive(Clone, Copy)]
    pub(in crate::gpu_engine) struct Nvfp4GemmArgs {
        pub(in crate::gpu_engine) w_packed: u64,
        pub(in crate::gpu_engine) w_scales_128x4: u64,
        pub(in crate::gpu_engine) x_packed: u64,
        pub(in crate::gpu_engine) x_scales_128x4: u64,
        pub(in crate::gpu_engine) y_f32: u64,
        pub(in crate::gpu_engine) alpha: f32,
    }

    impl CublasLtNvfp4 {
        pub(in crate::gpu_engine) fn new(backend: &CudaBackend) -> Option<Self> {
            let mut lib = std::ptr::null_mut();
            for cand in ["libcublasLt.so.13", "libcublasLt.so.12", "libcublasLt.so"] {
                let c = CString::new(cand).ok()?;
                // SAFETY: `c` is a valid NUL-terminated library soname.
                lib = unsafe { dlopen(c.as_ptr(), RTLD_LAZY) };
                if !lib.is_null() {
                    break;
                }
            }
            if lib.is_null() {
                return None;
            }
            // SAFETY: Symbols match NVIDIA cuBLASLt 12.8+/13.0 C ABI.
            unsafe {
                let load = |name: &str| -> *mut c_void {
                    let c = CString::new(name).expect("valid C symbol name");
                    dlsym(lib, c.as_ptr())
                };
                let p_create = load("cublasLtCreate");
                let p_destroy = load("cublasLtDestroy");
                let p_md_create = load("cublasLtMatmulDescCreate");
                let p_md_set = load("cublasLtMatmulDescSetAttribute");
                let p_md_destroy = load("cublasLtMatmulDescDestroy");
                let p_ml_create = load("cublasLtMatrixLayoutCreate");
                let p_ml_destroy = load("cublasLtMatrixLayoutDestroy");
                let p_pr_create = load("cublasLtMatmulPreferenceCreate");
                let p_pr_set = load("cublasLtMatmulPreferenceSetAttribute");
                let p_pr_destroy = load("cublasLtMatmulPreferenceDestroy");
                let p_heur = load("cublasLtMatmulAlgoGetHeuristic");
                let p_matmul = load("cublasLtMatmul");

                if [
                    p_create,
                    p_destroy,
                    p_md_create,
                    p_md_set,
                    p_md_destroy,
                    p_ml_create,
                    p_ml_destroy,
                    p_pr_create,
                    p_pr_set,
                    p_pr_destroy,
                    p_heur,
                    p_matmul,
                ]
                .iter()
                .any(|p| p.is_null())
                {
                    let _ = dlclose(lib);
                    return None;
                }

                let create: FnCublasLtCreate = std::mem::transmute(p_create);
                let destroy: FnCublasLtDestroy = std::mem::transmute(p_destroy);
                let mut handle = std::ptr::null_mut();
                if create(&mut handle) != 0 {
                    let _ = dlclose(lib);
                    return None;
                }
                let Ok(workspace) = backend.alloc_device_bytes_raw(CUBLASLT_WORKSPACE_BYTES) else {
                    let _ = destroy(handle);
                    let _ = dlclose(lib);
                    return None;
                };

                Some(Self {
                    lib,
                    handle,
                    workspace,
                    plan_cache: Mutex::new(HashMap::new()),
                    destroy,
                    matmul_desc_create: std::mem::transmute::<
                        *mut c_void,
                        FnCublasLtMatmulDescCreate,
                    >(p_md_create),
                    matmul_desc_set_attr: std::mem::transmute::<
                        *mut c_void,
                        FnCublasLtMatmulDescSetAttr,
                    >(p_md_set),
                    matmul_desc_destroy: std::mem::transmute::<
                        *mut c_void,
                        FnCublasLtMatmulDescDestroy,
                    >(p_md_destroy),
                    layout_create: std::mem::transmute::<*mut c_void, FnCublasLtMatrixLayoutCreate>(
                        p_ml_create,
                    ),
                    layout_destroy: std::mem::transmute::<*mut c_void, FnCublasLtMatrixLayoutDestroy>(
                        p_ml_destroy,
                    ),
                    pref_create: std::mem::transmute::<*mut c_void, FnCublasLtMatmulPrefCreate>(
                        p_pr_create,
                    ),
                    pref_set_attr: std::mem::transmute::<*mut c_void, FnCublasLtMatmulPrefSetAttr>(
                        p_pr_set,
                    ),
                    pref_destroy: std::mem::transmute::<*mut c_void, FnCublasLtMatmulPrefDestroy>(
                        p_pr_destroy,
                    ),
                    algo_get_heuristic: std::mem::transmute::<
                        *mut c_void,
                        FnCublasLtAlgoGetHeuristic,
                    >(p_heur),
                    matmul: std::mem::transmute::<*mut c_void, FnCublasLtMatmul>(p_matmul),
                })
            }
        }

        /// Resolves and caches a persistent Blackwell FP4 Tensor Core plan (descriptors + heuristic
        /// algo) for bucketed `(n, b_gemm, k)`.
        pub(in crate::gpu_engine) fn resolve_plan(
            &self,
            dims: (i32, i32, i32),
            w_scales_128x4: u64,
            x_scales_128x4: u64,
        ) -> Option<CachedNvfp4Plan> {
            self.resolve_plan_typed((dims.0, dims.1, dims.2, false), w_scales_128x4, x_scales_128x4)
        }

        pub(in crate::gpu_engine) fn resolve_plan_bf16(
            &self,
            dims: (i32, i32, i32),
            w_scales_128x4: u64,
            x_scales_128x4: u64,
        ) -> Option<CachedNvfp4Plan> {
            self.resolve_plan_typed((dims.0, dims.1, dims.2, true), w_scales_128x4, x_scales_128x4)
        }

        pub(in crate::gpu_engine) fn resolve_plan_typed(
            &self,
            key: (i32, i32, i32, bool),
            w_scales_128x4: u64,
            x_scales_128x4: u64,
        ) -> Option<CachedNvfp4Plan> {
            let (n, b, k, bf16_out) = key;
            if n <= 0 || b <= 0 || k <= 0 || k % 32 != 0 || n % 16 != 0 {
                return None;
            }
            if let Some(&cached) = self.plan_cache.lock().expect("lock plan_cache").get(&key) {
                return cached;
            }
            let c_dtype = if bf16_out { CUDA_R_16BF } else { CUDA_R_32F };

            let mut op_desc = std::ptr::null_mut();
            let mut a_desc = std::ptr::null_mut();
            let mut b_desc = std::ptr::null_mut();
            let mut c_desc = std::ptr::null_mut();
            let mut pref = std::ptr::null_mut();

            let resolved = (|| -> Option<CachedNvfp4Plan> {
                // SAFETY: All pointers reference valid stack values or aligned GPU buffers.
                unsafe {
                    if (self.matmul_desc_create)(&mut op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != 0
                    {
                        return None;
                    }
                    let op_t = CUBLAS_OP_T;
                    let op_n = CUBLAS_OP_N;
                    let scale_mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
                    let a_sc_ptr = w_scales_128x4 as *const c_void;
                    let b_sc_ptr = x_scales_128x4 as *const c_void;
                    if (self.matmul_desc_set_attr)(
                        op_desc,
                        CUBLASLT_MATMUL_DESC_TRANSA,
                        std::ptr::from_ref(&op_t).cast(),
                        std::mem::size_of::<c_int>(),
                    ) != 0
                        || (self.matmul_desc_set_attr)(
                            op_desc,
                            CUBLASLT_MATMUL_DESC_TRANSB,
                            std::ptr::from_ref(&op_n).cast(),
                            std::mem::size_of::<c_int>(),
                        ) != 0
                        || (self.matmul_desc_set_attr)(
                            op_desc,
                            CUBLASLT_MATMUL_DESC_A_SCALE_MODE,
                            std::ptr::from_ref(&scale_mode).cast(),
                            std::mem::size_of::<c_int>(),
                        ) != 0
                        || (self.matmul_desc_set_attr)(
                            op_desc,
                            CUBLASLT_MATMUL_DESC_B_SCALE_MODE,
                            std::ptr::from_ref(&scale_mode).cast(),
                            std::mem::size_of::<c_int>(),
                        ) != 0
                        || (self.matmul_desc_set_attr)(
                            op_desc,
                            CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                            std::ptr::from_ref(&a_sc_ptr).cast(),
                            std::mem::size_of::<*const c_void>(),
                        ) != 0
                        || (self.matmul_desc_set_attr)(
                            op_desc,
                            CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                            std::ptr::from_ref(&b_sc_ptr).cast(),
                            std::mem::size_of::<*const c_void>(),
                        ) != 0
                    {
                        return None;
                    }

                    if (self.layout_create)(
                        &mut a_desc,
                        CUDA_R_4F_E2M1,
                        k as u64,
                        n as u64,
                        k as i64,
                    ) != 0
                        || (self.layout_create)(
                            &mut b_desc,
                            CUDA_R_4F_E2M1,
                            k as u64,
                            b as u64,
                            k as i64,
                        ) != 0
                        || (self.layout_create)(
                            &mut c_desc,
                            c_dtype,
                            n as u64,
                            b as u64,
                            n as i64,
                        ) != 0
                        || (self.pref_create)(&mut pref) != 0
                    {
                        return None;
                    }

                    // Prefer a zero-workspace Blackwell algorithm first so cuBLASLt avoids split-K
                    // workspace `cuMemsetD8Async` calls (8,565 memsets = 6.6 ms in v10_nsys.sqlite);
                    // only fall back to the full workspace if no zero-workspace heuristic exists.
                    let zero_ws: usize = 0;
                    let mut heur = std::mem::zeroed::<CublasLtMatmulHeuristicResult>();
                    let mut found: c_int = 0;
                    let ok_zero = (self.pref_set_attr)(
                        pref,
                        CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                        std::ptr::from_ref(&zero_ws).cast(),
                        std::mem::size_of::<usize>(),
                    ) == 0
                        && (self.algo_get_heuristic)(
                            self.handle,
                            op_desc,
                            a_desc,
                            b_desc,
                            c_desc,
                            c_desc,
                            pref,
                            1,
                            &mut heur,
                            &mut found,
                        ) == 0
                        && found > 0
                        && heur.state == 0
                        && heur.workspace_size == 0;

                    if !ok_zero {
                        let max_ws = self.workspace.bytes();
                        if (self.pref_set_attr)(
                            pref,
                            CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                            std::ptr::from_ref(&max_ws).cast(),
                            std::mem::size_of::<usize>(),
                        ) != 0
                        {
                            return None;
                        }
                        found = 0;
                        if (self.algo_get_heuristic)(
                            self.handle,
                            op_desc,
                            a_desc,
                            b_desc,
                            c_desc,
                            c_desc,
                            pref,
                            1,
                            &mut heur,
                            &mut found,
                        ) != 0
                            || found == 0
                            || heur.state != 0
                            || heur.workspace_size > self.workspace.bytes()
                        {
                            return None;
                        }
                    }
                    Some(CachedNvfp4Plan {
                        op_desc,
                        a_desc,
                        b_desc,
                        c_desc,
                        algo: heur.algo,
                        ws_bytes: heur.workspace_size,
                    })
                }
            })();

            // SAFETY: Always destroy temporary `pref`; destroy matrix/op descriptors only on miss.
            unsafe {
                if !pref.is_null() {
                    let _ = (self.pref_destroy)(pref);
                }
                if resolved.is_none() {
                    if !c_desc.is_null() {
                        let _ = (self.layout_destroy)(c_desc);
                    }
                    if !b_desc.is_null() {
                        let _ = (self.layout_destroy)(b_desc);
                    }
                    if !a_desc.is_null() {
                        let _ = (self.layout_destroy)(a_desc);
                    }
                    if !op_desc.is_null() {
                        let _ = (self.matmul_desc_destroy)(op_desc);
                    }
                }
            }

            self.plan_cache
                .lock()
                .expect("lock plan_cache")
                .insert(key, resolved);
            resolved
        }

        /// Executes row-major `Y[B_bucket, N] (F32) = alpha * X_fp4[B_bucket, K] * W_fp4[N, K]^T`
        /// via a cached `CachedNvfp4Plan`, updating ONLY the A/B scale pointers on `plan.op_desc`.
        pub(in crate::gpu_engine) fn gemm_nvfp4_f32_with_plan(
            &self,
            args: Nvfp4GemmArgs,
            plan: &CachedNvfp4Plan,
            stream: *mut c_void,
        ) -> Result<bool> {
            let Nvfp4GemmArgs {
                w_packed,
                w_scales_128x4,
                x_packed,
                x_scales_128x4,
                y_f32,
                alpha,
            } = args;

            // SAFETY: `plan` descriptors are owned by `self.plan_cache` on the single GPU worker
            // thread and remain alive until `Drop`.
            let ok = unsafe {
                let a_sc_ptr = w_scales_128x4 as *const c_void;
                let b_sc_ptr = x_scales_128x4 as *const c_void;
                if (self.matmul_desc_set_attr)(
                    plan.op_desc,
                    CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                    std::ptr::from_ref(&a_sc_ptr).cast(),
                    std::mem::size_of::<*const c_void>(),
                ) != 0
                    || (self.matmul_desc_set_attr)(
                        plan.op_desc,
                        CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                        std::ptr::from_ref(&b_sc_ptr).cast(),
                        std::mem::size_of::<*const c_void>(),
                    ) != 0
                {
                    false
                } else {
                    let beta: f32 = 0.0;
                    let rc = (self.matmul)(
                        self.handle,
                        plan.op_desc,
                        std::ptr::from_ref(&alpha).cast(),
                        w_packed as *const c_void,
                        plan.a_desc,
                        x_packed as *const c_void,
                        plan.b_desc,
                        std::ptr::from_ref(&beta).cast(),
                        y_f32 as *const c_void,
                        plan.c_desc,
                        y_f32 as *mut c_void,
                        plan.c_desc,
                        &plan.algo,
                        self.workspace.device_ptr() as *mut c_void,
                        plan.ws_bytes,
                        stream,
                    );
                    rc == 0
                }
            };
            Ok(ok)
        }
    }

    impl Drop for CublasLtNvfp4 {
        fn drop(&mut self) {
            if let Ok(mut cache) = self.plan_cache.lock() {
                for (_, plan_opt) in cache.drain() {
                    if let Some(plan) = plan_opt {
                        // SAFETY: Every cached descriptor was created by `self` and not yet freed.
                        unsafe {
                            let _ = (self.layout_destroy)(plan.c_desc);
                            let _ = (self.layout_destroy)(plan.b_desc);
                            let _ = (self.layout_destroy)(plan.a_desc);
                            let _ = (self.matmul_desc_destroy)(plan.op_desc);
                        }
                    }
                }
            }
            // SAFETY: `self.handle` and `self.lib` were created in `CublasLtNvfp4::new`.
            unsafe {
                let _ = (self.destroy)(self.handle);
                let _ = dlclose(self.lib);
            }
        }
    }

    #[inline]
    pub(in crate::gpu_engine) fn bf16_to_f32(raw: &[u8], idx: usize) -> f32 {
        let bits = u16::from_le_bytes([raw[idx * 2], raw[idx * 2 + 1]]);
        f32::from_bits(u32::from(bits) << 16)
    }

    #[inline]
    pub(in crate::gpu_engine) fn i32_slice_as_bytes(s: &[i32]) -> &[u8] {
        // SAFETY: `i32` has no padding bytes.
        unsafe { std::slice::from_raw_parts(s.as_ptr().cast::<u8>(), std::mem::size_of_val(s)) }
    }

    #[inline]
    pub(in crate::gpu_engine) fn u32_slice_as_bytes(s: &[u32]) -> &[u8] {
        // SAFETY: `u32` has no padding bytes.
        unsafe { std::slice::from_raw_parts(s.as_ptr().cast::<u8>(), std::mem::size_of_val(s)) }
    }

    #[inline]
    pub(in crate::gpu_engine) fn f32_slice_as_bytes(s: &[f32]) -> &[u8] {
        // SAFETY: `f32` has no padding bytes.
        unsafe { std::slice::from_raw_parts(s.as_ptr().cast::<u8>(), std::mem::size_of_val(s)) }
    }

    #[inline]
    pub(in crate::gpu_engine) fn f32_slice_as_bytes_mut(s: &mut [f32]) -> &mut [u8] {
        // SAFETY: `f32` has no padding bytes and accepts all bit patterns.
        unsafe {
            std::slice::from_raw_parts_mut(s.as_mut_ptr().cast::<u8>(), std::mem::size_of_val(s))
        }
    }

    /// GPU backing store for the flat `.q4bin` weight image: either a standard `DeviceBuffer`
    /// (cold NVMe boot) or an imported POSIX-FD `VmmDeviceBuffer` from `qwen4_weight_keeper`
    /// (Architecture F: <0.25 s warm restart at 248 GB/s).
    pub(in crate::gpu_engine) enum FlatGpuBacking {
        Device(DeviceBuffer),
        Vmm(VmmDeviceBuffer),
    }

    impl FlatGpuBacking {
        pub(in crate::gpu_engine) fn device_ptr(&self) -> u64 {
            match self {
                Self::Device(b) => b.device_ptr(),
                Self::Vmm(b) => b.device_ptr(),
            }
        }
    }

    pub(in crate::gpu_engine) struct DeviceFlatWeights {
        pub(in crate::gpu_engine) header: FlatImageHeader,
        pub(in crate::gpu_engine) index: HashMap<String, usize>,
        pub(in crate::gpu_engine) buf: FlatGpuBacking,
    }

    impl DeviceFlatWeights {
        pub(in crate::gpu_engine) fn new(header: FlatImageHeader, buf: DeviceBuffer) -> Self {
            Self::from_backing(header, FlatGpuBacking::Device(buf))
        }

        pub(in crate::gpu_engine) fn from_vmm(header: FlatImageHeader, buf: VmmDeviceBuffer) -> Self {
            Self::from_backing(header, FlatGpuBacking::Vmm(buf))
        }

        pub(in crate::gpu_engine) fn from_backing(header: FlatImageHeader, buf: FlatGpuBacking) -> Self {
            let mut index = HashMap::with_capacity(header.tensors.len());
            for (i, t) in header.tensors.iter().enumerate() {
                index.insert(t.name.clone(), i);
            }
            Self { header, index, buf }
        }

        pub(in crate::gpu_engine) fn contains(&self, name: &str) -> bool {
            self.index.contains_key(name)
        }

        pub(in crate::gpu_engine) fn data_len(&self) -> usize {
            self.header.data_len as usize
        }

        pub(in crate::gpu_engine) fn tensor_ptr(&self, name: &str) -> Result<(u64, &FlatTensorMeta)> {
            let i = *self
                .index
                .get(name)
                .ok_or_else(|| anyhow!("missing tensor `{name}` in GPU weight image"))?;
            let meta = &self.header.tensors[i];
            Ok((self.buf.device_ptr() + meta.offset, meta))
        }
    }

    #[derive(Clone, Copy)]
    pub(in crate::gpu_engine) struct GpuView {
        pub(in crate::gpu_engine) ptr: u64,
    }

    impl GpuView {
        #[inline]
        pub(in crate::gpu_engine) fn device_ptr(&self) -> u64 {
            self.ptr
        }
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub(in crate::gpu_engine) enum DensePrecision {
        StockBf16,
        Fp8Dense,
        Nvfp4Dense,
    }

    impl DensePrecision {
        pub(in crate::gpu_engine) fn parse(s: &str) -> Result<Self> {
            match s {
                "stock" => Ok(Self::StockBf16),
                "fp8-dense" => Ok(Self::Fp8Dense),
                "nvfp4-dense" => Ok(Self::Nvfp4Dense),
                other => bail!(
                    "unsupported precision {other:?}: expected \"nvfp4-dense\", \"fp8-dense\", or \"stock\""
                ),
            }
        }

        pub(in crate::gpu_engine) fn as_str(self) -> &'static str {
            match self {
                Self::StockBf16 => "stock",
                Self::Fp8Dense => "fp8-dense",
                Self::Nvfp4Dense => "nvfp4-dense",
            }
        }
    }

    pub(in crate::gpu_engine) enum DenseWeight {
        Bf16 {
            buf: GpuView,
            n: i32,
            k: i32,
        },
        Fp8 {
            w: GpuView,
            scales: GpuView,
            n: i32,
            k: i32,
        },
        Nvfp4 {
            w: GpuView,
            scales: GpuView,
            scales_128x4: Option<GpuView>,
            tensor_scale: f32,
            n: i32,
            k: i32,
        },
    }

    pub(in crate::gpu_engine) struct HcWeightsGpu {
        pub(in crate::gpu_engine) hc_norm: GpuView,
        pub(in crate::gpu_engine) down: DenseWeight,
        pub(in crate::gpu_engine) up: DenseWeight,
        pub(in crate::gpu_engine) inject: Option<DenseWeight>,
    }

    pub(in crate::gpu_engine) struct LinearAttnGpu {
        pub(in crate::gpu_engine) in_proj_qkv: DenseWeight,
        pub(in crate::gpu_engine) in_proj_z: DenseWeight,
        pub(in crate::gpu_engine) in_proj_a: DenseWeight,
        pub(in crate::gpu_engine) in_proj_b: DenseWeight,
        pub(in crate::gpu_engine) conv1d_w: GpuView, // [8192, 4] BF16
        pub(in crate::gpu_engine) a_log: GpuView,    // [32] BF16
        pub(in crate::gpu_engine) dt_bias: GpuView,  // [32] BF16
        pub(in crate::gpu_engine) norm: GpuView,     // [128] BF16
        pub(in crate::gpu_engine) out_proj: DenseWeight,
        pub(in crate::gpu_engine) conv_state: GpuView, // view into contiguous `conv_state_pool` ([8192, 3] F32)
        pub(in crate::gpu_engine) ssm_state_a: GpuView, // view into contiguous 30 MiB `ssm_pool_a` ([32, 128, 128] BF16)
        pub(in crate::gpu_engine) ssm_state_b: GpuView, // view into contiguous 30 MiB `ssm_pool_b` ([32, 128, 128] BF16)
    }

    impl LinearAttnGpu {
        #[inline]
        pub(in crate::gpu_engine) fn ssm_ptr(&self, bank: usize) -> u64 {
            if (bank & 1) == 0 {
                self.ssm_state_a.device_ptr()
            } else {
                self.ssm_state_b.device_ptr()
            }
        }
    }

    pub(in crate::gpu_engine) struct FullAttnGpu {
        pub(in crate::gpu_engine) q_proj: DenseWeight,
        pub(in crate::gpu_engine) k_proj: DenseWeight,
        pub(in crate::gpu_engine) v_proj: DenseWeight,
        pub(in crate::gpu_engine) o_proj: DenseWeight,
        pub(in crate::gpu_engine) q_norm: GpuView,
        pub(in crate::gpu_engine) k_norm: GpuView,
        pub(in crate::gpu_engine) kv_dtype: KvCacheDType,
        pub(in crate::gpu_engine) k_cache: ElasticKvBacking, // [max_seq_len, 2, 256] BF16 or FP8 E4M3 (ElasticVMM lazy-mapped)
        pub(in crate::gpu_engine) v_cache: ElasticKvBacking, // [max_seq_len, 2, 256] BF16 or FP8 E4M3 (ElasticVMM lazy-mapped)
        pub(in crate::gpu_engine) k_scales: Option<DeviceBuffer>, // [max_seq_len, 2] F32 (when FP8 E4M3)
        pub(in crate::gpu_engine) v_scales: Option<DeviceBuffer>, // [max_seq_len, 2] F32 (when FP8 E4M3)
    }

    /// Wave 3C (V26 / V27) switches resolved at boot against the loaded kernels.
    pub(in crate::gpu_engine) struct Wave3cState {
        /// Routed MoE prefill chunks of at least this many rows run W4A4 (`0` = off).
        pub(in crate::gpu_engine) w4a4_prefill_min_b: usize,
        /// The concurrent verify `lm_head` runs the fused V27 W4A4 Top-32 kernel.
        pub(in crate::gpu_engine) v27_fused_lmhead: bool,
        /// GDN prefill chunks of `>= 64` rows run the V27 chunk-16 TC kernels.
        pub(in crate::gpu_engine) v27_gdn_tc: bool,
        /// V28 paths (already gated on `use_sm120` and the loaded kernels).
        pub(in crate::gpu_engine) v28: V28Switches,
        /// V29 paths (already gated on `use_sm120` and the loaded kernels).
        pub(in crate::gpu_engine) v29: V29Switches,
        /// V30 paths (already gated on `use_sm120` and the loaded kernels).
        pub(in crate::gpu_engine) v30: V30Switches,
        /// `QWEN4_V31_MOE_M64` (default on when `use_sm120` and all 3 V31 M64 MoE kernels loaded).
        pub(in crate::gpu_engine) v31_moe_m64: bool,
        /// `QWEN4_V31_MOE_W4A16` (default on when `use_sm120` and both V31 register-direct W4A16 MoE kernels loaded).
        pub(in crate::gpu_engine) v31_moe_w4a16: bool,
        /// One F32 holding the NVFP4 `lm_head` tensor scale (the V27 kernel reads it by pointer).
        pub(in crate::gpu_engine) lm_head_ts: Option<DeviceBuffer>,
        pub(in crate::gpu_engine) qsa: Option<QsaGpu>,
        /// `QWEN4_QSA_MULTIMODAL`: image prefill chunks run the QSA indexer.
        pub(in crate::gpu_engine) qsa_multimodal: bool,
        /// Scheduler/ECU cutoff past which prefill switches from dense FA (`v34`) to QSA sparse (`v26`/`v34`).
        pub(in crate::gpu_engine) qsa_prefill_min_len: usize,
        /// Minimum decode position past which single-stream decode activates QSA sparse attention (`0` disables).
        pub(in crate::gpu_engine) qsa_decode_min_pos: usize,
        /// Scheduler restore-vs-recompute threshold (`QWEN4_MIN_RESTORE_TOKENS`).
        pub(in crate::gpu_engine) min_restore_tokens: usize,
        /// Concurrent speculative rounds that verified `K = 12` rows per slot.
        pub(in crate::gpu_engine) suffix_k12_rounds: u64,
        /// Concurrent speculative rounds that replayed captured verify graphs.
        pub(in crate::gpu_engine) concurrent_spec_graph_hits: u64,
        /// Concurrent speculative rounds that captured their verify graphs.
        pub(in crate::gpu_engine) concurrent_spec_graph_captures: u64,
        /// Concurrent speculative rounds that ran their verify eagerly.
        pub(in crate::gpu_engine) concurrent_spec_graph_eager: u64,
        /// Captured verify graphs dropped to make room for another round shape.
        pub(in crate::gpu_engine) concurrent_spec_graph_evictions: u64,
        /// Split-KV partitions of the last concurrent verify round.
        pub(in crate::gpu_engine) paged_verify_splits: usize,
        /// `QWEN4_PAGED_VERIFY_SPLITS` (see [`choose_paged_verify_splits`]).
        pub(in crate::gpu_engine) paged_verify_splits_env: Option<String>,
        /// Concurrent speculative rounds that replayed a captured draft graph (Graph A).
        pub(in crate::gpu_engine) concurrent_spec_draft_graph_hits: u64,
        /// Optional `QWEN4_CONCURRENT_SPEC_MAX_K` override for adaptive verify width.
        pub(in crate::gpu_engine) concurrent_spec_max_k: Option<usize>,
    }

    pub(in crate::gpu_engine) enum AttnGpu {
        Linear(LinearAttnGpu),
        Full(FullAttnGpu),
    }

    pub(in crate::gpu_engine) struct MoeGpu {
        pub(in crate::gpu_engine) router_gate: DenseWeight,
        pub(in crate::gpu_engine) gate_u8: GpuView,
        pub(in crate::gpu_engine) gate_sc: GpuView,
        pub(in crate::gpu_engine) gate_ts: GpuView,
        pub(in crate::gpu_engine) up_u8: GpuView,
        pub(in crate::gpu_engine) up_sc: GpuView,
        pub(in crate::gpu_engine) up_ts: GpuView,
        pub(in crate::gpu_engine) down_u8: GpuView,
        pub(in crate::gpu_engine) down_sc: GpuView,
        pub(in crate::gpu_engine) down_ts: GpuView,
        pub(in crate::gpu_engine) shared_gate_proj: DenseWeight,
        pub(in crate::gpu_engine) shared_up_proj: DenseWeight,
        pub(in crate::gpu_engine) shared_down_proj: DenseWeight,
        pub(in crate::gpu_engine) shared_gate_w: DenseWeight,
    }

    pub(in crate::gpu_engine) struct LayerGpu {
        pub(in crate::gpu_engine) attn_hc: HcWeightsGpu,
        pub(in crate::gpu_engine) attn: AttnGpu,
        pub(in crate::gpu_engine) mlp_hc: HcWeightsGpu,
        pub(in crate::gpu_engine) moe: MoeGpu,
        /// Row of the `[40, 256]` MoE routing histogram (`None` for the MTP layer).
        pub(in crate::gpu_engine) moe_hist_row: Option<usize>,
        /// DFlash2 tap slot captured at this layer's attention input (`None` for the MTP layer).
        pub(in crate::gpu_engine) dflash2_tap: Option<usize>,
    }

    pub(in crate::gpu_engine) struct PleLayer1Gpu {
        pub(in crate::gpu_engine) key_proj: DenseWeight,
        pub(in crate::gpu_engine) value_proj: DenseWeight,
        pub(in crate::gpu_engine) norm_query: GpuView,
        pub(in crate::gpu_engine) norm_key: GpuView,
        pub(in crate::gpu_engine) norm_conv: GpuView,
        pub(in crate::gpu_engine) conv1d: GpuView,
        pub(in crate::gpu_engine) conv_state: DeviceBuffer, // [8192, 9] F32 (dilation=3, k=4)
    }

    pub(in crate::gpu_engine) struct MtpGpu {
        pub(in crate::gpu_engine) pre_fc_norm_embedding: GpuView,
        pub(in crate::gpu_engine) pre_fc_norm_hidden: GpuView,
        pub(in crate::gpu_engine) fc_embedding: DenseWeight,
        pub(in crate::gpu_engine) fc_hidden: DenseWeight,
        pub(in crate::gpu_engine) layer0: LayerGpu,
        pub(in crate::gpu_engine) final_hc: HcWeightsGpu,
    }

    /// V9 ping-pong + compact `ReplaySSM` checkpoint bank (eliminates the 210 MiB `ssm_ckpts`
    /// allocation & 94..220 MB/step checkpoint writes!). Keeps:
    /// - `conv_ckpts [7][30][8192*3]` F32 (20 MiB) for exact GDN conv1d rollback
    /// - `replay_kv_pool [30][7][48][128]` BF16 (2.46 MiB) + `replay_gb_pool [30][7][64]` F32 (52.5 KiB)
    ///   for single-launch `gdn_replay_all30_sm120` (~14 us on partial reject!)
    /// - `ple_conv_pre [8192, 9]` F32 (288 KiB) for on-GPU `splice_ple_conv_state_after_reject_gpu`.
    pub(in crate::gpu_engine) const REPLAY_BANK_SLOTS: usize = MAX_DECODE_BATCH;

    pub(in crate::gpu_engine) type TreeStochDists = ([Vec<(i32, f32)>; 8], [Vec<(i32, f32)>; 6]);

    pub(in crate::gpu_engine) struct Kernels {
        pub(in crate::gpu_engine) module: Arc<PtxModule>,
        pub(in crate::gpu_engine) gemv_bf16_b1: CudaFunction,
        pub(in crate::gpu_engine) gemv_bf16_b1_small_n: CudaFunction,
        pub(in crate::gpu_engine) gemv_bf16_b8: CudaFunction,
        pub(in crate::gpu_engine) gemv_bf16_b16: CudaFunction,
        pub(in crate::gpu_engine) gemv_fp8_b1: CudaFunction,
        pub(in crate::gpu_engine) gemv_fp8_b1_small_n: CudaFunction,
        pub(in crate::gpu_engine) gemv_fp8_b8: CudaFunction,
        pub(in crate::gpu_engine) gemv_fp8_b16: CudaFunction,
        pub(in crate::gpu_engine) gemv_nvfp4_b1: CudaFunction,
        pub(in crate::gpu_engine) gemv_nvfp4_b1_small_n: CudaFunction,
        pub(in crate::gpu_engine) gemv_nvfp4_b2: CudaFunction,
        pub(in crate::gpu_engine) gemv_nvfp4_b4: CudaFunction,
        pub(in crate::gpu_engine) gemv_nvfp4_b8_bf16x2: CudaFunction,
        pub(in crate::gpu_engine) grouped_gemma_rmsnorm_8192: CudaFunction,
        pub(in crate::gpu_engine) gemma_rmsnorm_2048: CudaFunction,
        pub(in crate::gpu_engine) mtp_broadcast_add_4x2048: CudaFunction,
        pub(in crate::gpu_engine) fused_ple_engram_layer1_exact_4x2048: CudaFunction,
        pub(in crate::gpu_engine) gdn_conv1d_silu_8192: CudaFunction,
        pub(in crate::gpu_engine) full_attn_prep_mrope_kv_d256: CudaFunction,
        pub(in crate::gpu_engine) full_attn_flash_d256: CudaFunction,
        pub(in crate::gpu_engine) hc_silu_div4: CudaFunction,
        pub(in crate::gpu_engine) hc_mix_reduce_4x2048: CudaFunction,
        pub(in crate::gpu_engine) hc_combine_4x2048: CudaFunction,
        pub(in crate::gpu_engine) fused_hc_up_mix_bf16: CudaFunction,
        pub(in crate::gpu_engine) fused_hc_up_mix_fp8: CudaFunction,
        pub(in crate::gpu_engine) fused_hc_up_mix_nvfp4: CudaFunction,
        pub(in crate::gpu_engine) hc_inject_splitk32_bf16: CudaFunction,
        pub(in crate::gpu_engine) fused_hc_combine_from_splitk32_4x2048: CudaFunction,
        pub(in crate::gpu_engine) fused_shared_gate_up_swiglu_bf16: CudaFunction,
        pub(in crate::gpu_engine) fused_shared_gate_up_swiglu_fp8: CudaFunction,
        pub(in crate::gpu_engine) fused_shared_gate_up_swiglu_nvfp4: CudaFunction,
        pub(in crate::gpu_engine) fused_linear_attn_smem_d128: CudaFunction,
        pub(in crate::gpu_engine) moe_router_top8_256: CudaFunction,
        pub(in crate::gpu_engine) moe_group_experts: CudaFunction,
        pub(in crate::gpu_engine) moe_init_shared_out: CudaFunction,
        pub(in crate::gpu_engine) moe_nvfp4_gate_up_swiglu: CudaFunction,
        pub(in crate::gpu_engine) moe_nvfp4_down_reduce: CudaFunction,
        pub(in crate::gpu_engine) moe_nvfp4_gate_up_swiglu_b1: CudaFunction,
        pub(in crate::gpu_engine) moe_nvfp4_down_reduce_b1: CudaFunction,
        pub(in crate::gpu_engine) swiglu_vec: CudaFunction,
        pub(in crate::gpu_engine) embed_tokens_to_hc4: CudaFunction,
        pub(in crate::gpu_engine) embed_tokens_with_mm_to_hc4: CudaFunction,
        pub(in crate::gpu_engine) f32_to_bf16_vec: CudaFunction,
        // Optional RTX 5090 (`sm_120a`) kernels (gracefully `None` on `qwen4_sm121.cubin`).
        pub(in crate::gpu_engine) gemv_nvfp4_b1_2row_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) gemv_nvfp4_b1_sm120_splitk: Option<CudaFunction>,
        pub(in crate::gpu_engine) gemv_nvfp4_lmhead_b1_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) moe_nvfp4_gate_up_swiglu_b1_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) moe_nvfp4_gate_up_swiglu_fp16x_batched_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) moe_nvfp4_down_reduce_b1_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) full_attn_prep_mrope_kv_fp8_d256: Option<CudaFunction>,
        pub(in crate::gpu_engine) full_attn_flash_fp8_d256: Option<CudaFunction>,
        pub(in crate::gpu_engine) fused_full_attn_decode_fp8_d256: Option<CudaFunction>,
        pub(in crate::gpu_engine) full_attn_splitkv_reduce_d256: Option<CudaFunction>,
        pub(in crate::gpu_engine) dequant_fp8_engram_to_f32: Option<CudaFunction>,
        pub(in crate::gpu_engine) engram_ats_gather_dequant_fp8_to_f32: Option<CudaFunction>,
        pub(in crate::gpu_engine) engram_gather_dequant_dual_f32_fp16_v35_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) pack_dflash2_verify_ctrl_v36_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) quantize_f32_to_nvfp4_block16_swizzled: Option<CudaFunction>,
        pub(in crate::gpu_engine) quantize_f32_to_nvfp4_block16_swizzled_padded: Option<CudaFunction>,
        // RTX 5090 (`sm_120a`) GPU argmax/MTP verify, GDN linear attention, and `_devpos` FP8 attention.
        pub(in crate::gpu_engine) gpu_argmax_batch_vocab: Option<CudaFunction>,
        pub(in crate::gpu_engine) gpu_argmax_batch_vocab_reduce: Option<CudaFunction>,
        pub(in crate::gpu_engine) gpu_mtp_greedy_verify: Option<CudaFunction>,
        pub(in crate::gpu_engine) fused_linear_attn_prefill_sm120_d128: Option<CudaFunction>,
        pub(in crate::gpu_engine) gdn_rmsnorm_silu_gate_d128: Option<CudaFunction>,
        pub(in crate::gpu_engine) gdn_rmsnorm_silu_gate_fp16_d128: Option<CudaFunction>,
        pub(in crate::gpu_engine) full_attn_prep_mrope_kv_fp8_d256_devpos: Option<CudaFunction>,
        pub(in crate::gpu_engine) full_attn_flash_fp8_d256_devpos: Option<CudaFunction>,
        pub(in crate::gpu_engine) fused_full_attn_decode_fp8_d256_devpos: Option<CudaFunction>,
        pub(in crate::gpu_engine) fused_full_attn_decode_fp8_d256_batched_devpos: Option<CudaFunction>,
        pub(in crate::gpu_engine) full_attn_splitkv_reduce_fp16_d256: Option<CudaFunction>,
        // Ultra-fused RTX 5090 (`sm_120a`) FP16-activation NVFP4 GEMVs (`B = 1..=8`), HC, and MoE.
        pub(in crate::gpu_engine) f32_to_fp16_vec: Option<CudaFunction>,
        pub(in crate::gpu_engine) gemv_nvfp4_fp16x_b1_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) gemv_nvfp4_fp16x_small_n_b1_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) gemv_nvfp4_fp16x_small_n_b2_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) gemv_nvfp4_fp16x_small_n_b4_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) gemv_nvfp4_fp16x_small_n_batched_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) gemv_nvfp4_lmhead_fp16x_b1_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) gemv_nvfp4_lmhead_shortlist_argmax_b1_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) gemv_nvfp4_fp16x_b2_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) gemv_nvfp4_fp16x_b3_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) gemv_nvfp4_fp16x_b4_exact_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) gemv_nvfp4_fp16x_b4_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) gemv_nvfp4_fp16x_b5_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) gemv_nvfp4_fp16x_b6_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) gemv_nvfp4_fp16x_b8_exact_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) gemv_nvfp4_fp16x_b8_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) fused_gdn_in_proj_4way_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) fused_gdn_in_proj_4way_conv_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) fused_qkv_proj_3way_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) moe_router_top8_256_fast: Option<CudaFunction>,
        pub(in crate::gpu_engine) fused_hc_norm_down_nvfp4_b1: Option<CudaFunction>,
        pub(in crate::gpu_engine) fused_hc_up_mix_nvfp4_batched_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) fused_hc_up_mix_nvfp4_batched_fp16_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) fused_hc_up_mix_nvfp4_v7_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) fused_hc_inject_combine_bf16_b1: Option<CudaFunction>,
        pub(in crate::gpu_engine) fused_hc_inject_combine_fp8_b1: Option<CudaFunction>,
        pub(in crate::gpu_engine) fused_hc_inject_rmsnorm_fp16_bf16_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) fused_hc_inject_rmsnorm_fp16_fp8_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) fused_shared_gate_up_swiglu_nvfp4_fp16x_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) fused_shared_down_gated_nvfp4_b1: Option<CudaFunction>,
        // V7 Blackwell single-W-read MoE prelude + L2/grouped MoE kernels.
        pub(in crate::gpu_engine) fused_router_and_shared_gate_up_v7_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) fused_top8_and_shared_down_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) fused_top8_and_shared_down_v7_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) moe_nvfp4_gate_up_swiglu_fp16x_l2_batched_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) moe_nvfp4_down_reduce_l2_batched_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) moe_nvfp4_gate_up_swiglu_fp16x_grouped_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) moe_nvfp4_down_reduce_grouped_sm120: Option<CudaFunction>,
        // V8 Blackwell sm_120a kernels: GPU PLE reject splice, exact-B GDN/QKV, wave-512 GDN verify,
        // PDL moe_group_experts, and fused persistent Top-K lm_head + stochastic verify.
        pub(in crate::gpu_engine) splice_ple_conv_state_after_reject_gpu: Option<CudaFunction>,
        pub(in crate::gpu_engine) fused_gdn_in_proj_4way_conv_b1_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) fused_gdn_in_proj_4way_conv_b2_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) fused_gdn_in_proj_4way_conv_b4_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) fused_gdn_in_proj_4way_conv_b8_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) fused_qkv_proj_3way_b1_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) fused_qkv_proj_3way_b2_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) fused_qkv_proj_3way_b4_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) fused_qkv_proj_3way_b8_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) moe_group_experts_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) gemv_nvfp4_lmhead_topk_b2_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) gemv_nvfp4_lmhead_topk_b4_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) gemv_nvfp4_lmhead_topk_batched_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) gemv_nvfp4_lmhead_shortlist_topk_b1_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) gpu_topk_softmax_filter_reduce: Option<CudaFunction>,
        pub(in crate::gpu_engine) gpu_mtp_stochastic_verify: Option<CudaFunction>,
        // V9 Blackwell sm_120a decode/MTP/ping-pong kernels:
        pub(in crate::gpu_engine) fused_linear_attn_verify_pingpong_sm120_d128: Option<CudaFunction>,
        pub(in crate::gpu_engine) gdn_replay_all30_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) mtp_advance_ctrl_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) fused_mtp_embed_and_norm_fp16_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) fused_mtp_fc_add_hc_b1_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) fused_mtp_fc_add_hc_sm120: Option<CudaFunction>,
        // V9 Blackwell sm_120a Tensor Core prefill kernels (`qwen4_sm120_prefill.cu`):
        pub(in crate::gpu_engine) moe_nvfp4_gate_up_swiglu_tc_prefill_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) moe_nvfp4_down_tc_prefill_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) moe_reduce_8slots_shared_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) gdn_conv1d_silu_prefill_2d_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) gdn_conv1d_update_state_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) gdn_prefill_wy_chunk64_prep_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) gdn_prefill_wy_chunk64_recur_out_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) full_attn_flash_fp8_tc_prefill_d256_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) ple_engram_layer1_prep_gate_prefill_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) ple_engram_layer1_prefill_2d_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) ple_engram_layer1_update_conv_sm120: Option<CudaFunction>,
        // V13 Blackwell sm_120a kernels (all optional; older cubins keep the V12 paths):
        pub(in crate::gpu_engine) fused_hc_norm_down_nvfp4_batched_v13_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) moe_nvfp4_down_reduce_l2_staged_v13_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) moe_build_expert_groups_v13_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) moe_nvfp4_gate_up_swiglu_expert_major_v13_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) moe_nvfp4_down_reduce_expert_major_v13_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) moe_reduce_8slots_shared_f32_v13_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) lmhead_topk_stoch_reduce_verify_v13_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) nvfp4_gemm_per_tok_scale_prefill_v13_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) calibrate_globaltimer_v13_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) moe_router_top8_256_fast_hist_v13_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) moe_router_top8_256_prefill_warp_v34_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) qsa_indexer_score_topk_tc_v34_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) full_attn_flash_fp8_qsa_sparse_prefill_pair2_v34_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) grouped_gemma_rmsnorm_f32_to_bf16_quant_v34_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) fused_hc_inject_rmsnorm_bf16_quant_v34_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) hc_mix_reduce_bf16_quant_v34_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) hc_mix_reduce_bf16_multi_v34_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) fused_hc_up_mix_bf16_v34_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) shared_down_bf16_tc_gated_v34_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) hc_silu_div4_quant_nvfp4_v34_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) gdn_conv1d_silu_bf16_io_v34_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) gdn_prefill_tc_chunk16_prep_bf16in_v34_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) gdn_prefill_tc_chunk16_prep_bf16ws_v34_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) gdn_prefill_tc_chunk16_recur_bf16io_v34_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) gdn_recur_2warp_bf16io_v34_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) gdn_recur_2warp_bf16ws_v34_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) gdn_in_proj_4way_conv_tc_b8_tree_v34_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) gdn_verify_pingpong_rmsnorm_gate_tree_v34_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) full_attn_decode_fp8_tc_b8_tree_v34_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) gdn_flush_deferred_replay_v34_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) moe_w4a4_group_and_plan_m16_v34_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) moe_w4a4_tma_gate_up_swiglu_quant_m16_v34_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) moe_w4a4_tma_down_reduce_m16_v34_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) moe_w4a4_tma_down_reduce_rtx5090_sm120a: Option<CudaFunction>,
        pub(in crate::gpu_engine) moe_w4a4_tma_down_reduce_2strip_rtx5090_sm120a: Option<CudaFunction>,
        pub(in crate::gpu_engine) fused_gdn_verify_pingpong_cluster4_rtx5090_sm120a: Option<CudaFunction>,
        pub(in crate::gpu_engine) fused_hc_down_up_mix_128_rtx5090_sm120a: Option<CudaFunction>,
        pub(in crate::gpu_engine) fused_router_and_shared_gate_up_cluster4_rtx5090_sm120a: Option<CudaFunction>,
        pub(in crate::gpu_engine) gdn_verify_deferred_replay_cluster4_rtx5090_sm120a: Option<CudaFunction>,
        pub(in crate::gpu_engine) fused_hc_inject_rmsnorm_cluster4_rtx5090_sm120a: Option<CudaFunction>,
        pub(in crate::gpu_engine) gemv_nvfp4_tc_b8_splitk_cluster4_rtx5090_sm120a: Option<CudaFunction>,
        pub(in crate::gpu_engine) dflash2_bf16_to_fp16_v34_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) gdn_rmsnorm_silu_gate_bf16io_quant_v34_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) full_attn_prep_mrope_kv_fp8_bf16in_v34_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) gdn_decode_multi_slot_bf16io_v34_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) full_attn_prep_mrope_kv_paged_multi_slot_bf16in_v34_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) full_attn_flash_fp8_m16n8k32_gqa8_bf16g_quant_v34_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) full_attn_flash_fp8_qsa_sparse_pair2_bf16g_quant_v34_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) qsa_indexer_prep_pool_mrope3d_bf16_v34_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) qsa_indexer_score_topk_bf16_v34_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) qsa_indexer_score_topk_tc_bf16_v34_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) qsa_indexer_score_topk_decode_local_v35_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) qsa_decode_score_splitk_v35_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) qsa_decode_topk_from_keys_v35_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) qsa_indexer_prep_pool_mrope3d_fp8_v35_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) qsa_indexer_score_topk_tc_fp8_v35_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) qsa_decode_score_splitk_tc_fp8_v35_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) qsa_decode_topk_select_sort_v36_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) full_attn_qsa_sparse_decode_devpos_v35_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) nvfp4_w4a4_small_n_v36_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) fused_shared_gu_swiglu_w4a4_v36_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) shared_down_w4a4_gated_v36_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) fused_hc_up_mix_bf16_wide_v36_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) full_attn_flash_fp8_qsa_sparse_tok1_bf16g_quant_v36_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) gdn_prefill_tc_chunk32_prep_bf16ws_v36_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) gdn_recur_2warp_splitk_chunk32_bf16ws_v36_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) qsa_indexer_score_topk_tc_fp8_bm32_1pass_v36_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) fused_hc_inject_combine_bf16_to_f32_v34_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) gdn_conv1d_silu_prefill_2d_bf16_in_v34_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) gdn_conv1d_update_state_bf16_v34_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) gdn_rmsnorm_silu_gate_bf16z_quant_v34_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) full_attn_paged_fp8_decode_multi_slot_v13_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) gdn_decode_multi_slot_v13_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) full_attn_prep_mrope_kv_paged_multi_slot_v13_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) trace_stamp_v13_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) moe_nvfp4_down_shared_reduce_v14_sm120: Option<CudaFunction>,
        // V14.1 (all optional):
        pub(in crate::gpu_engine) gemv_nvfp4_fp16x_small_n_k8192_b8_v14_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) moe_nvfp4_down_shared_gated_reduce_v14_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) fused_ple_engram_layer1_multi_slot_v14_sm120: Option<CudaFunction>,
        // V15 (all optional; frozen ABI in `V15_KERNEL_ABI`):
        pub(in crate::gpu_engine) dflash2_capture_tap_v15_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) dflash2_embed_block_bf16_v15_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) dflash2_gemv_bf16_b8_v15_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) dflash2_rmsnorm_bf16_v15_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) dflash2_grouped_conv_v15_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) dflash2_swiglu_bf16_v15_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) dflash2_qk_norm_rope_kv_write_v15_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) dflash2_attn_sliding_bf16_v15_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) dflash2_attn_splitkv_reduce_v15_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) dflash2_bf16_to_f32_v15_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) dflash2_candidate_selector_walk_v15_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) moe_nvfp4_gate_up_swiglu_expert_major_v15_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) moe_nvfp4_down_reduce_expert_major_v15_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) dflash2_gemv_fp8_b8_v16_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) gemv_nvfp4_shortlist_lmhead_topk_b8_v16_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) moe_nvfp4_down_reduce_bf16slot_v16_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) moe_nvfp4_down_reduce_bf16slot_v32_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) moe_nvfp4_down_atomic_v32_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) gdn_verify_pingpong_multi_slot_v33_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) nvfp4_quantize_rows_fp16_v33_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) dflash2_shortlist_lmhead_w4a4_v33_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) fused_hc_up_mix_nvfp4_wide_v33_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) moe_nvfp4_gate_up_swiglu_v33_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) moe_reduce_8slots_shared_bf16_v16_sm120: Option<CudaFunction>,
        // V17 (all optional; frozen ABI in `V17_KERNEL_ABI`):
        pub(in crate::gpu_engine) gemv_nvfp4_tc_b8_v17_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) fused_gdn_in_proj_4way_conv_tc_b8_v17_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) fused_qkv_proj_3way_tc_b8_v17_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) hc_down_nvfp4_k8192_b8_v17_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) dflash2_gemv_fp8_tc_b8_v17_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) fused_top8_and_shared_down_v17_sm120: Option<CudaFunction>,
        // V18 (all optional; frozen ABI in `V18_KERNEL_ABI`):
        pub(in crate::gpu_engine) hc_down_nvfp4_tc_splitk_v18_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) fused_hc_up_mix_tc_b8_v18_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) fused_router_and_shared_gate_up_tc_b8_v18_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) fused_top8_and_shared_down_v18_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) dflash2_gemv_bf16_tc_b8_v18_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) gemv_nvfp4_lmhead_topk_tc_b8_v18_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) gemv_nvfp4_shortlist_lmhead_topk_tc_b8_v18_sm120: Option<CudaFunction>,
        // V19 (all optional; frozen ABI in `V19_KERNEL_ABI`):
        pub(in crate::gpu_engine) moe_nvfp4_down_atomic_v19_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) fused_gdn_in_proj_4way_conv_tc_b8_v19_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) gemv_nvfp4_lmhead_topk_fast_v19_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) dflash2_gemv_nvfp4_tc_b8_v19_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) dflash2_gate_up_swiglu_nvfp4_tc_b8_v19_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) dflash2_grouped_conv_rmsnorm_v19_sm120: Option<CudaFunction>,
        // V20 (all optional; frozen ABI in `V20_KERNEL_ABI`):
        pub(in crate::gpu_engine) fused_top8_groups_and_shared_down_v20_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) full_attn_decode_fp8_tc_b8_v20_sm120: Option<CudaFunction>,
        // V21 (all optional; frozen ABI in `V21_KERNEL_ABI`):
        pub(in crate::gpu_engine) fused_hc_down_up_mix_tc_b8_v21_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) dflash2_attn_sliding_bf16_tc_b8_v21_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) gemv_nvfp4_shortlist_lmhead_topk_fast_v21_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) dflash2_conv_proj_and_grouped_conv_v21_sm120: Option<CudaFunction>,
        /// V25 multi-slot kernels in [`V25_KERNEL_ABI`] order.
        pub(in crate::gpu_engine) v25_multi_slot: [Option<CudaFunction>; 18],
        /// V26 prefill kernels in [`V26_KERNEL_ABI`] order.
        pub(in crate::gpu_engine) v26: [Option<CudaFunction>; 8],
        /// V27 kernels in [`V27_KERNEL_ABI`] order.
        pub(in crate::gpu_engine) v27: [Option<CudaFunction>; 3],
        /// V28 kernels in [`V28_KERNEL_ABI`] order.
        pub(in crate::gpu_engine) v28: [Option<CudaFunction>; 5],
        /// V29 kernels in [`V29_KERNEL_ABI`] order.
        pub(in crate::gpu_engine) v29: [Option<CudaFunction>; 6],
        /// V30 kernels in [`V30_KERNEL_ABI`] order.
        pub(in crate::gpu_engine) v30: [Option<CudaFunction>; V30_KERNEL_ABI.len()],
        /// Optional V31 partial-ring multi-slot DFlash2 sliding attention kernel (14 args).
        pub(in crate::gpu_engine) dflash2_attn_partial_v31: Option<CudaFunction>,
        /// V31 kernels in [`V31_KERNEL_ABI`] order (all optional).
        pub(in crate::gpu_engine) v31: [Option<CudaFunction>; 8],
        /// V34 Blackwell GB10 architecture-fix kernels in [`V34_KERNEL_ABI`] order (optional).
        pub(in crate::gpu_engine) v34: [Option<CudaFunction>; V34_KERNEL_ABI.len()],
        // Cache & memory transfer kernels (`qwen4_sm120_cache_mem.cuh`, all optional).
        pub(in crate::gpu_engine) kv_fp8_scatter_gather_all_layers_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) ssm_conv_copy_all_layers_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) qsa_pooled_k_f32_to_bf16_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) qsa_pooled_k_bf16_to_f32_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) copy_mapped_slices_sm120: Option<CudaFunction>,
    }

    impl Kernels {
        pub(in crate::gpu_engine) fn load(backend: &CudaBackend, cubin_path: &Path) -> Result<Self> {
            let cubin = std::fs::read(cubin_path)
                .with_context(|| format!("failed to read cubin at {}", cubin_path.display()))?;
            let module = Arc::new(
                backend
                    .load_cubin_module(&cubin)
                    .with_context(|| format!("failed to load cubin {}", cubin_path.display()))?,
            );
            let get = |name: &str| -> Result<CudaFunction> {
                module
                    .get_function(name)
                    .with_context(|| format!("missing CUDA kernel `{name}` in cubin"))
            };
            let opt = |name: &str| -> Option<CudaFunction> { module.get_function(name).ok() };
            Ok(Self {
                gemv_bf16_b1: get("gemv_bf16_b1")?,
                gemv_bf16_b1_small_n: get("gemv_bf16_b1_small_n")?,
                gemv_bf16_b8: get("gemv_bf16_b8")?,
                gemv_bf16_b16: get("gemv_bf16_b16")?,
                gemv_fp8_b1: get("gemv_fp8_b1")?,
                gemv_fp8_b1_small_n: get("gemv_fp8_b1_small_n")?,
                gemv_fp8_b8: get("gemv_fp8_b8")?,
                gemv_fp8_b16: get("gemv_fp8_b16")?,
                gemv_nvfp4_b1: get("gemv_nvfp4_b1")?,
                gemv_nvfp4_b1_small_n: get("gemv_nvfp4_b1_small_n")?,
                gemv_nvfp4_b2: get("gemv_nvfp4_b2")?,
                gemv_nvfp4_b4: get("gemv_nvfp4_b4")?,
                gemv_nvfp4_b8_bf16x2: get("gemv_nvfp4_b8_bf16x2")?,
                grouped_gemma_rmsnorm_8192: get("grouped_gemma_rmsnorm_8192")?,
                gemma_rmsnorm_2048: get("gemma_rmsnorm_2048")?,
                mtp_broadcast_add_4x2048: get("mtp_broadcast_add_4x2048")?,
                fused_ple_engram_layer1_exact_4x2048: get("fused_ple_engram_layer1_exact_4x2048")?,
                gdn_conv1d_silu_8192: get("gdn_conv1d_silu_8192")?,
                full_attn_prep_mrope_kv_d256: get("full_attn_prep_mrope_kv_d256")?,
                full_attn_flash_d256: get("full_attn_flash_d256")?,
                hc_silu_div4: get("hc_silu_div4")?,
                hc_mix_reduce_4x2048: get("hc_mix_reduce_4x2048")?,
                hc_combine_4x2048: get("hc_combine_4x2048")?,
                fused_hc_up_mix_bf16: get("fused_hc_up_mix_bf16")?,
                fused_hc_up_mix_fp8: get("fused_hc_up_mix_fp8")?,
                fused_hc_up_mix_nvfp4: get("fused_hc_up_mix_nvfp4")?,
                hc_inject_splitk32_bf16: get("hc_inject_splitk32_bf16")?,
                fused_hc_combine_from_splitk32_4x2048: get(
                    "fused_hc_combine_from_splitk32_4x2048",
                )?,
                fused_shared_gate_up_swiglu_bf16: get("fused_shared_gate_up_swiglu_bf16")?,
                fused_shared_gate_up_swiglu_fp8: get("fused_shared_gate_up_swiglu_fp8")?,
                fused_shared_gate_up_swiglu_nvfp4: get("fused_shared_gate_up_swiglu_nvfp4")?,
                fused_linear_attn_smem_d128: get("fused_linear_attn_smem_d128")?,
                moe_router_top8_256: get("moe_router_top8_256")?,
                moe_group_experts: get("moe_group_experts")?,
                moe_init_shared_out: get("moe_init_shared_out")?,
                moe_nvfp4_gate_up_swiglu: get("moe_nvfp4_gate_up_swiglu")?,
                moe_nvfp4_down_reduce: get("moe_nvfp4_down_reduce")?,
                moe_nvfp4_gate_up_swiglu_b1: get("moe_nvfp4_gate_up_swiglu_b1")?,
                moe_nvfp4_down_reduce_b1: get("moe_nvfp4_down_reduce_b1")?,
                swiglu_vec: get("swiglu_vec")?,
                embed_tokens_to_hc4: get("embed_tokens_to_hc4")?,
                embed_tokens_with_mm_to_hc4: get("embed_tokens_with_mm_to_hc4")?,
                f32_to_bf16_vec: get("f32_to_bf16_vec")?,
                gemv_nvfp4_b1_2row_sm120: opt("gemv_nvfp4_b1_2row_sm120"),
                gemv_nvfp4_b1_sm120_splitk: opt("gemv_nvfp4_b1_sm120_splitk"),
                gemv_nvfp4_lmhead_b1_sm120: opt("gemv_nvfp4_lmhead_b1_sm120"),
                moe_nvfp4_gate_up_swiglu_b1_sm120: opt("moe_nvfp4_gate_up_swiglu_b1_sm120"),
                moe_nvfp4_gate_up_swiglu_fp16x_batched_sm120: opt(
                    "moe_nvfp4_gate_up_swiglu_fp16x_batched_sm120",
                ),
                moe_nvfp4_down_reduce_b1_sm120: opt("moe_nvfp4_down_reduce_b1_sm120"),
                full_attn_prep_mrope_kv_fp8_d256: opt("full_attn_prep_mrope_kv_fp8_d256"),
                full_attn_flash_fp8_d256: opt("full_attn_flash_fp8_d256"),
                fused_full_attn_decode_fp8_d256: opt("fused_full_attn_decode_fp8_d256"),
                full_attn_splitkv_reduce_d256: opt("full_attn_splitkv_reduce_d256"),
                dequant_fp8_engram_to_f32: opt("dequant_fp8_engram_to_f32"),
                engram_ats_gather_dequant_fp8_to_f32: opt("engram_ats_gather_dequant_fp8_to_f32"),
                engram_gather_dequant_dual_f32_fp16_v35_sm120: opt(
                    "engram_gather_dequant_dual_f32_fp16_v35_sm120",
                ),
                pack_dflash2_verify_ctrl_v36_sm120: opt("pack_dflash2_verify_ctrl_v36_sm120"),
                quantize_f32_to_nvfp4_block16_swizzled: opt(
                    "quantize_f32_to_nvfp4_block16_swizzled",
                ),
                quantize_f32_to_nvfp4_block16_swizzled_padded: opt(
                    "quantize_f32_to_nvfp4_block16_swizzled_padded",
                ),
                gpu_argmax_batch_vocab: opt("gpu_argmax_batch_vocab"),
                gpu_argmax_batch_vocab_reduce: opt("gpu_argmax_batch_vocab_reduce"),
                gpu_mtp_greedy_verify: opt("gpu_mtp_greedy_verify"),
                fused_linear_attn_prefill_sm120_d128: opt("fused_linear_attn_prefill_sm120_d128"),
                gdn_rmsnorm_silu_gate_d128: opt("gdn_rmsnorm_silu_gate_d128"),
                gdn_rmsnorm_silu_gate_fp16_d128: opt("gdn_rmsnorm_silu_gate_fp16_d128"),
                full_attn_prep_mrope_kv_fp8_d256_devpos: opt(
                    "full_attn_prep_mrope_kv_fp8_d256_devpos",
                ),
                full_attn_flash_fp8_d256_devpos: opt("full_attn_flash_fp8_d256_devpos"),
                fused_full_attn_decode_fp8_d256_devpos: opt(
                    "fused_full_attn_decode_fp8_d256_devpos",
                ),
                fused_full_attn_decode_fp8_d256_batched_devpos: opt(
                    "fused_full_attn_decode_fp8_d256_batched_devpos",
                ),
                full_attn_splitkv_reduce_fp16_d256: opt("full_attn_splitkv_reduce_fp16_d256"),
                f32_to_fp16_vec: opt("f32_to_fp16_vec"),
                gemv_nvfp4_fp16x_b1_sm120: opt("gemv_nvfp4_fp16x_b1_sm120"),
                gemv_nvfp4_fp16x_small_n_b1_sm120: opt("gemv_nvfp4_fp16x_small_n_b1_sm120"),
                gemv_nvfp4_fp16x_small_n_b2_sm120: opt("gemv_nvfp4_fp16x_small_n_b2_sm120"),
                gemv_nvfp4_fp16x_small_n_b4_sm120: opt("gemv_nvfp4_fp16x_small_n_b4_sm120"),
                gemv_nvfp4_fp16x_small_n_batched_sm120: opt(
                    "gemv_nvfp4_fp16x_small_n_batched_sm120",
                ),
                gemv_nvfp4_lmhead_fp16x_b1_sm120: opt("gemv_nvfp4_lmhead_fp16x_b1_sm120"),
                gemv_nvfp4_lmhead_shortlist_argmax_b1_sm120: opt(
                    "gemv_nvfp4_lmhead_shortlist_argmax_b1_sm120",
                ),
                gemv_nvfp4_fp16x_b2_sm120: opt("gemv_nvfp4_fp16x_b2_sm120"),
                gemv_nvfp4_fp16x_b3_sm120: opt("gemv_nvfp4_fp16x_b3_sm120"),
                gemv_nvfp4_fp16x_b4_exact_sm120: opt("gemv_nvfp4_fp16x_b4_exact_sm120"),
                gemv_nvfp4_fp16x_b4_sm120: opt("gemv_nvfp4_fp16x_b4_sm120"),
                gemv_nvfp4_fp16x_b5_sm120: opt("gemv_nvfp4_fp16x_b5_sm120"),
                gemv_nvfp4_fp16x_b6_sm120: opt("gemv_nvfp4_fp16x_b6_sm120"),
                gemv_nvfp4_fp16x_b8_exact_sm120: opt("gemv_nvfp4_fp16x_b8_exact_sm120"),
                gemv_nvfp4_fp16x_b8_sm120: opt("gemv_nvfp4_fp16x_b8_sm120"),
                fused_gdn_in_proj_4way_sm120: opt("fused_gdn_in_proj_4way_sm120"),
                fused_gdn_in_proj_4way_conv_sm120: opt("fused_gdn_in_proj_4way_conv_sm120"),
                fused_qkv_proj_3way_sm120: opt("fused_qkv_proj_3way_sm120"),
                moe_router_top8_256_fast: opt("moe_router_top8_256_fast"),
                fused_hc_norm_down_nvfp4_b1: opt("fused_hc_norm_down_nvfp4_b1"),
                fused_hc_up_mix_nvfp4_batched_sm120: opt("fused_hc_up_mix_nvfp4_batched_sm120"),
                fused_hc_up_mix_nvfp4_batched_fp16_sm120: opt(
                    "fused_hc_up_mix_nvfp4_batched_fp16_sm120",
                ),
                fused_hc_up_mix_nvfp4_v7_sm120: opt("fused_hc_up_mix_nvfp4_v7_sm120"),
                fused_hc_inject_combine_bf16_b1: opt("fused_hc_inject_combine_bf16_b1"),
                fused_hc_inject_combine_fp8_b1: opt("fused_hc_inject_combine_fp8_b1"),
                fused_hc_inject_rmsnorm_fp16_bf16_sm120: opt(
                    "fused_hc_inject_rmsnorm_fp16_bf16_sm120",
                ),
                fused_hc_inject_rmsnorm_fp16_fp8_sm120: opt(
                    "fused_hc_inject_rmsnorm_fp16_fp8_sm120",
                ),
                fused_shared_gate_up_swiglu_nvfp4_fp16x_sm120: opt(
                    "fused_shared_gate_up_swiglu_nvfp4_fp16x_sm120",
                ),
                fused_shared_down_gated_nvfp4_b1: opt("fused_shared_down_gated_nvfp4_b1"),
                fused_router_and_shared_gate_up_v7_sm120: opt(
                    "fused_router_and_shared_gate_up_v7_sm120",
                ),
                fused_top8_and_shared_down_sm120: opt("fused_top8_and_shared_down_sm120"),
                fused_top8_and_shared_down_v7_sm120: opt("fused_top8_and_shared_down_v7_sm120"),
                moe_nvfp4_gate_up_swiglu_fp16x_l2_batched_sm120: opt(
                    "moe_nvfp4_gate_up_swiglu_fp16x_l2_batched_sm120",
                ),
                moe_nvfp4_down_reduce_l2_batched_sm120: opt(
                    "moe_nvfp4_down_reduce_l2_batched_sm120",
                ),
                moe_nvfp4_gate_up_swiglu_fp16x_grouped_sm120: opt(
                    "moe_nvfp4_gate_up_swiglu_fp16x_grouped_sm120",
                ),
                moe_nvfp4_down_reduce_grouped_sm120: opt("moe_nvfp4_down_reduce_grouped_sm120"),
                splice_ple_conv_state_after_reject_gpu: opt(
                    "splice_ple_conv_state_after_reject_gpu",
                ),
                fused_gdn_in_proj_4way_conv_b1_sm120: opt("fused_gdn_in_proj_4way_conv_b1_sm120"),
                fused_gdn_in_proj_4way_conv_b2_sm120: opt("fused_gdn_in_proj_4way_conv_b2_sm120"),
                fused_gdn_in_proj_4way_conv_b4_sm120: opt("fused_gdn_in_proj_4way_conv_b4_sm120"),
                fused_gdn_in_proj_4way_conv_b8_sm120: opt("fused_gdn_in_proj_4way_conv_b8_sm120"),
                fused_qkv_proj_3way_b1_sm120: opt("fused_qkv_proj_3way_b1_sm120"),
                fused_qkv_proj_3way_b2_sm120: opt("fused_qkv_proj_3way_b2_sm120"),
                fused_qkv_proj_3way_b4_sm120: opt("fused_qkv_proj_3way_b4_sm120"),
                fused_qkv_proj_3way_b8_sm120: opt("fused_qkv_proj_3way_b8_sm120"),
                moe_group_experts_sm120: opt("moe_group_experts_sm120"),
                gemv_nvfp4_lmhead_topk_b2_sm120: opt("gemv_nvfp4_lmhead_topk_b2_sm120"),
                gemv_nvfp4_lmhead_topk_b4_sm120: opt("gemv_nvfp4_lmhead_topk_b4_sm120"),
                gemv_nvfp4_lmhead_topk_batched_sm120: opt("gemv_nvfp4_lmhead_topk_batched_sm120"),
                gemv_nvfp4_lmhead_shortlist_topk_b1_sm120: opt(
                    "gemv_nvfp4_lmhead_shortlist_topk_b1_sm120",
                ),
                gpu_topk_softmax_filter_reduce: opt("gpu_topk_softmax_filter_reduce"),
                gpu_mtp_stochastic_verify: opt("gpu_mtp_stochastic_verify"),
                fused_linear_attn_verify_pingpong_sm120_d128: opt(
                    "fused_linear_attn_verify_pingpong_sm120_d128",
                ),
                gdn_replay_all30_sm120: opt("gdn_replay_all30_sm120"),
                mtp_advance_ctrl_sm120: opt("mtp_advance_ctrl_sm120"),
                fused_mtp_embed_and_norm_fp16_sm120: opt("fused_mtp_embed_and_norm_fp16_sm120"),
                fused_mtp_fc_add_hc_b1_sm120: opt("fused_mtp_fc_add_hc_b1_sm120"),
                fused_mtp_fc_add_hc_sm120: opt("fused_mtp_fc_add_hc_sm120"),
                moe_nvfp4_gate_up_swiglu_tc_prefill_sm120: opt(
                    "moe_nvfp4_gate_up_swiglu_tc_prefill_sm120",
                ),
                moe_nvfp4_down_tc_prefill_sm120: opt("moe_nvfp4_down_tc_prefill_sm120"),
                moe_reduce_8slots_shared_sm120: opt("moe_reduce_8slots_shared_sm120"),
                gdn_conv1d_silu_prefill_2d_sm120: opt("gdn_conv1d_silu_prefill_2d_sm120"),
                gdn_conv1d_update_state_sm120: opt("gdn_conv1d_update_state_sm120"),
                gdn_prefill_wy_chunk64_prep_sm120: opt("gdn_prefill_wy_chunk64_prep_sm120"),
                gdn_prefill_wy_chunk64_recur_out_sm120: opt(
                    "gdn_prefill_wy_chunk64_recur_out_sm120",
                ),
                full_attn_flash_fp8_tc_prefill_d256_sm120: opt(
                    "full_attn_flash_fp8_tc_prefill_d256_sm120",
                ),
                ple_engram_layer1_prep_gate_prefill_sm120: opt(
                    "ple_engram_layer1_prep_gate_prefill_sm120",
                ),
                ple_engram_layer1_prefill_2d_sm120: opt("ple_engram_layer1_prefill_2d_sm120"),
                ple_engram_layer1_update_conv_sm120: opt("ple_engram_layer1_update_conv_sm120"),
                fused_hc_norm_down_nvfp4_batched_v13_sm120: opt(
                    "fused_hc_norm_down_nvfp4_batched_v13_sm120",
                ),
                moe_nvfp4_down_reduce_l2_staged_v13_sm120: opt(
                    "moe_nvfp4_down_reduce_l2_staged_v13_sm120",
                ),
                moe_build_expert_groups_v13_sm120: opt("moe_build_expert_groups_v13_sm120"),
                moe_nvfp4_gate_up_swiglu_expert_major_v13_sm120: opt(
                    "moe_nvfp4_gate_up_swiglu_expert_major_v13_sm120",
                ),
                moe_nvfp4_down_reduce_expert_major_v13_sm120: opt(
                    "moe_nvfp4_down_reduce_expert_major_v13_sm120",
                ),
                moe_reduce_8slots_shared_f32_v13_sm120: opt(
                    "moe_reduce_8slots_shared_f32_v13_sm120",
                ),
                lmhead_topk_stoch_reduce_verify_v13_sm120: opt(
                    "lmhead_topk_stoch_reduce_verify_v13_sm120",
                ),
                nvfp4_gemm_per_tok_scale_prefill_v13_sm120: opt(
                    "nvfp4_gemm_per_tok_scale_prefill_v13_sm120",
                ),
                calibrate_globaltimer_v13_sm120: opt("calibrate_globaltimer_v13_sm120"),
                moe_router_top8_256_fast_hist_v13_sm120: opt(
                    "moe_router_top8_256_fast_hist_v13_sm120",
                ),
                moe_router_top8_256_prefill_warp_v34_sm120: opt(
                    "moe_router_top8_256_prefill_warp_v34_sm120",
                ),
                qsa_indexer_score_topk_tc_v34_sm120: opt(
                    "qsa_indexer_score_topk_tc_v34_sm120",
                ),
                full_attn_flash_fp8_qsa_sparse_prefill_pair2_v34_sm120: opt(
                    "full_attn_flash_fp8_qsa_sparse_prefill_pair2_v34_sm120",
                ),
                grouped_gemma_rmsnorm_f32_to_bf16_quant_v34_sm120: opt(
                    "grouped_gemma_rmsnorm_f32_to_bf16_quant_v34_sm120",
                ),
                fused_hc_inject_rmsnorm_bf16_quant_v34_sm120: opt(
                    "fused_hc_inject_rmsnorm_bf16_quant_v34_sm120",
                ),
                hc_mix_reduce_bf16_quant_v34_sm120: opt(
                    "hc_mix_reduce_bf16_quant_v34_sm120",
                ),
                hc_mix_reduce_bf16_multi_v34_sm120: opt(
                    "hc_mix_reduce_bf16_multi_v34_sm120",
                ),
                fused_hc_up_mix_bf16_v34_sm120: opt(
                    "fused_hc_up_mix_bf16_v34_sm120",
                ),
                shared_down_bf16_tc_gated_v34_sm120: opt(
                    "shared_down_bf16_tc_gated_v34_sm120",
                ),
                hc_silu_div4_quant_nvfp4_v34_sm120: opt(
                    "hc_silu_div4_quant_nvfp4_v34_sm120",
                ),
                gdn_conv1d_silu_bf16_io_v34_sm120: opt(
                    "gdn_conv1d_silu_bf16_io_v34_sm120",
                ),
                gdn_prefill_tc_chunk16_prep_bf16in_v34_sm120: opt(
                    "gdn_prefill_tc_chunk16_prep_bf16in_v34_sm120",
                ),
                gdn_prefill_tc_chunk16_prep_bf16ws_v34_sm120: opt(
                    "gdn_prefill_tc_chunk16_prep_bf16ws_v34_sm120",
                ),
                gdn_prefill_tc_chunk16_recur_bf16io_v34_sm120: opt(
                    "gdn_prefill_tc_chunk16_recur_bf16io_v34_sm120",
                ),
                gdn_recur_2warp_bf16io_v34_sm120: opt(
                    "gdn_recur_2warp_bf16io_v34_sm120",
                ),
                gdn_recur_2warp_bf16ws_v34_sm120: opt(
                    "gdn_recur_2warp_bf16ws_v34_sm120",
                ),
                gdn_in_proj_4way_conv_tc_b8_tree_v34_sm120: opt(
                    "fused_gdn_in_proj_4way_conv_tc_b8_tree_v34_sm120",
                ),
                gdn_verify_pingpong_rmsnorm_gate_tree_v34_sm120: opt(
                    "fused_gdn_verify_pingpong_rmsnorm_gate_tree_v34_sm120",
                ),
                full_attn_decode_fp8_tc_b8_tree_v34_sm120: opt(
                    "full_attn_decode_fp8_tc_b8_tree_v34_sm120",
                ),
                gdn_flush_deferred_replay_v34_sm120: opt("gdn_flush_deferred_replay_v34_sm120"),
                moe_w4a4_group_and_plan_m16_v34_sm120: opt("moe_w4a4_group_and_plan_m16_v34_sm120"),
                moe_w4a4_tma_gate_up_swiglu_quant_m16_v34_sm120: opt(
                    "moe_w4a4_tma_gate_up_swiglu_quant_m16_v34_sm120",
                ),
                moe_w4a4_tma_down_reduce_m16_v34_sm120: opt(
                    "moe_w4a4_tma_down_reduce_m16_v34_sm120",
                ),
                moe_w4a4_tma_down_reduce_rtx5090_sm120a: opt(
                    "moe_w4a4_tma_down_reduce_rtx5090_sm120a",
                ),
                moe_w4a4_tma_down_reduce_2strip_rtx5090_sm120a: opt(
                    "moe_w4a4_tma_down_reduce_2strip_rtx5090_sm120a",
                ),
                fused_gdn_verify_pingpong_cluster4_rtx5090_sm120a: opt(
                    "fused_gdn_verify_pingpong_cluster4_rtx5090_sm120a",
                ),
                fused_hc_down_up_mix_128_rtx5090_sm120a: opt(
                    "fused_hc_down_up_mix_128_rtx5090_sm120a",
                ),
                fused_router_and_shared_gate_up_cluster4_rtx5090_sm120a: opt(
                    "fused_router_and_shared_gate_up_cluster4_rtx5090_sm120a",
                ),
                gdn_verify_deferred_replay_cluster4_rtx5090_sm120a: opt(
                    "gdn_verify_deferred_replay_cluster4_rtx5090_sm120a",
                ),
                fused_hc_inject_rmsnorm_cluster4_rtx5090_sm120a: opt(
                    "fused_hc_inject_rmsnorm_cluster4_rtx5090_sm120a",
                ),
                gemv_nvfp4_tc_b8_splitk_cluster4_rtx5090_sm120a: opt(
                    V36_TC_GEMV_B8_SPLITK_CLUSTER4,
                ),
                dflash2_bf16_to_fp16_v34_sm120: opt("dflash2_bf16_to_fp16_v34_sm120"),
                gdn_rmsnorm_silu_gate_bf16io_quant_v34_sm120: opt(
                    "gdn_rmsnorm_silu_gate_bf16io_quant_v34_sm120",
                ),
                full_attn_prep_mrope_kv_fp8_bf16in_v34_sm120: opt(
                    "full_attn_prep_mrope_kv_fp8_bf16in_v34_sm120",
                ),
                gdn_decode_multi_slot_bf16io_v34_sm120: opt(
                    "gdn_decode_multi_slot_bf16io_v34_sm120",
                ),
                full_attn_prep_mrope_kv_paged_multi_slot_bf16in_v34_sm120: opt(
                    "full_attn_prep_mrope_kv_paged_multi_slot_bf16in_v34_sm120",
                ),
                full_attn_flash_fp8_m16n8k32_gqa8_bf16g_quant_v34_sm120: opt(
                    "full_attn_flash_fp8_m16n8k32_gqa8_bf16g_quant_v34_sm120",
                ),
                full_attn_flash_fp8_qsa_sparse_pair2_bf16g_quant_v34_sm120: opt(
                    "full_attn_flash_fp8_qsa_sparse_pair2_bf16g_quant_v34_sm120",
                ),
                qsa_indexer_prep_pool_mrope3d_bf16_v34_sm120: opt(
                    "qsa_indexer_prep_pool_mrope3d_bf16_v34_sm120",
                ),
                qsa_indexer_score_topk_bf16_v34_sm120: opt(
                    "qsa_indexer_score_topk_bf16_v34_sm120",
                ),
                qsa_indexer_score_topk_tc_bf16_v34_sm120: opt(
                    "qsa_indexer_score_topk_tc_bf16_v34_sm120",
                ),
                qsa_indexer_score_topk_decode_local_v35_sm120: opt(
                    "qsa_indexer_score_topk_decode_local_v35_sm120",
                ),
                qsa_decode_score_splitk_v35_sm120: opt("qsa_decode_score_splitk_v35_sm120"),
                qsa_decode_topk_from_keys_v35_sm120: opt("qsa_decode_topk_from_keys_v35_sm120"),
                qsa_indexer_prep_pool_mrope3d_fp8_v35_sm120: opt(
                    "qsa_indexer_prep_pool_mrope3d_fp8_v35_sm120",
                ),
                qsa_indexer_score_topk_tc_fp8_v35_sm120: opt(
                    "qsa_indexer_score_topk_tc_fp8_v35_sm120",
                ),
                qsa_decode_score_splitk_tc_fp8_v35_sm120: opt(
                    "qsa_decode_score_splitk_tc_fp8_v35_sm120",
                ),
                qsa_decode_topk_select_sort_v36_sm120: opt(
                    "qsa_decode_topk_select_sort_v36_sm120",
                ),
                full_attn_qsa_sparse_decode_devpos_v35_sm120: opt(
                    "full_attn_qsa_sparse_decode_devpos_v35_sm120",
                ),
                nvfp4_w4a4_small_n_v36_sm120: opt("nvfp4_w4a4_small_n_v36_sm120"),
                fused_shared_gu_swiglu_w4a4_v36_sm120: opt("fused_shared_gu_swiglu_w4a4_v36_sm120"),
                shared_down_w4a4_gated_v36_sm120: opt("shared_down_w4a4_gated_v36_sm120"),
                fused_hc_up_mix_bf16_wide_v36_sm120: opt("fused_hc_up_mix_bf16_wide_v36_sm120"),
                full_attn_flash_fp8_qsa_sparse_tok1_bf16g_quant_v36_sm120: opt(
                    "full_attn_flash_fp8_qsa_sparse_tok1_bf16g_quant_v36_sm120",
                ),
                gdn_prefill_tc_chunk32_prep_bf16ws_v36_sm120: opt(
                    "gdn_prefill_tc_chunk32_prep_bf16ws_v36_sm120",
                ),
                gdn_recur_2warp_splitk_chunk32_bf16ws_v36_sm120: opt(
                    "gdn_recur_2warp_splitk_chunk32_bf16ws_v36_sm120",
                ),
                qsa_indexer_score_topk_tc_fp8_bm32_1pass_v36_sm120: opt(
                    "qsa_indexer_score_topk_tc_fp8_bm32_1pass_v36_sm120",
                ),
                fused_hc_inject_combine_bf16_to_f32_v34_sm120: opt(
                    "fused_hc_inject_combine_bf16_to_f32_v34_sm120",
                ),
                gdn_conv1d_silu_prefill_2d_bf16_in_v34_sm120: opt(
                    "gdn_conv1d_silu_prefill_2d_bf16_in_v34_sm120",
                ),
                gdn_conv1d_update_state_bf16_v34_sm120: opt(
                    "gdn_conv1d_update_state_bf16_v34_sm120",
                ),
                gdn_rmsnorm_silu_gate_bf16z_quant_v34_sm120: opt(
                    "gdn_rmsnorm_silu_gate_bf16z_quant_v34_sm120",
                ),
                full_attn_paged_fp8_decode_multi_slot_v13_sm120: opt(
                    "full_attn_paged_fp8_decode_multi_slot_v13_sm120",
                ),
                gdn_decode_multi_slot_v13_sm120: opt("gdn_decode_multi_slot_v13_sm120"),
                full_attn_prep_mrope_kv_paged_multi_slot_v13_sm120: opt(
                    "full_attn_prep_mrope_kv_paged_multi_slot_v13_sm120",
                ),
                trace_stamp_v13_sm120: opt("trace_stamp_v13_sm120"),
                moe_nvfp4_down_shared_reduce_v14_sm120: opt(V14_MOE_DOWN_SHARED_REDUCE),
                gemv_nvfp4_fp16x_small_n_k8192_b8_v14_sm120: opt(V14_SMALL_N_K8192_B8),
                moe_nvfp4_down_shared_gated_reduce_v14_sm120: opt(V14_MOE_DOWN_SHARED_GATED_REDUCE),
                fused_ple_engram_layer1_multi_slot_v14_sm120: opt(V14_PLE_MULTI_SLOT),
                dflash2_capture_tap_v15_sm120: opt(V15_DFLASH2_CAPTURE_TAP),
                dflash2_embed_block_bf16_v15_sm120: opt(V15_DFLASH2_EMBED_BLOCK),
                dflash2_gemv_bf16_b8_v15_sm120: opt(V15_DFLASH2_GEMV_B8),
                dflash2_rmsnorm_bf16_v15_sm120: opt(V15_DFLASH2_RMSNORM),
                dflash2_grouped_conv_v15_sm120: opt(V15_DFLASH2_GROUPED_CONV),
                dflash2_swiglu_bf16_v15_sm120: opt(V15_DFLASH2_SWIGLU),
                dflash2_qk_norm_rope_kv_write_v15_sm120: opt(V15_DFLASH2_QK_NORM_ROPE_KV),
                dflash2_attn_sliding_bf16_v15_sm120: opt(V15_DFLASH2_ATTN_SLIDING),
                dflash2_attn_splitkv_reduce_v15_sm120: opt(V15_DFLASH2_ATTN_REDUCE),
                dflash2_bf16_to_f32_v15_sm120: opt(V15_DFLASH2_BF16_TO_F32),
                dflash2_candidate_selector_walk_v15_sm120: opt(V15_DFLASH2_SELECTOR_WALK),
                moe_nvfp4_gate_up_swiglu_expert_major_v15_sm120: opt(V15_MOE_GATE_UP_EXPERT_MAJOR),
                moe_nvfp4_down_reduce_expert_major_v15_sm120: opt(V15_MOE_DOWN_EXPERT_MAJOR),
                dflash2_gemv_fp8_b8_v16_sm120: opt(V16_DFLASH2_GEMV_FP8_B8),
                gemv_nvfp4_shortlist_lmhead_topk_b8_v16_sm120: opt(V16_SHORTLIST_LMHEAD_TOPK_B8),
                moe_nvfp4_down_reduce_bf16slot_v16_sm120: opt(V16_MOE_DOWN_BF16_SLOT),
                moe_nvfp4_down_reduce_bf16slot_v32_sm120: opt(super::V32_MOE_DOWN_BF16_SLOT),
                moe_nvfp4_down_atomic_v32_sm120: opt(super::V32_MOE_DOWN_ATOMIC),
                gdn_verify_pingpong_multi_slot_v33_sm120: opt(super::V33_GDN_VERIFY),
                nvfp4_quantize_rows_fp16_v33_sm120: opt(super::V33_QUANTIZE_FP16),
                dflash2_shortlist_lmhead_w4a4_v33_sm120: opt(super::V33_SHORTLIST_LMHEAD_W4A4),
                fused_hc_up_mix_nvfp4_wide_v33_sm120: opt(super::V33_HC_UP_MIX_WIDE),
                moe_nvfp4_gate_up_swiglu_v33_sm120: opt(super::V33_MOE_GATE_UP),
                moe_reduce_8slots_shared_bf16_v16_sm120: opt(V16_MOE_REDUCE_BF16_SLOT),
                gemv_nvfp4_tc_b8_v17_sm120: opt(V17_TC_GEMV_B8),
                fused_gdn_in_proj_4way_conv_tc_b8_v17_sm120: opt(V17_GDN_4WAY_CONV_TC_B8),
                fused_qkv_proj_3way_tc_b8_v17_sm120: opt(V17_QKV_3WAY_TC_B8),
                hc_down_nvfp4_k8192_b8_v17_sm120: opt(V17_HC_DOWN_K8192_B8),
                dflash2_gemv_fp8_tc_b8_v17_sm120: opt(V17_DFLASH2_GEMV_FP8_TC_B8),
                fused_top8_and_shared_down_v17_sm120: opt(V17_TOP8_SHARED_DOWN),
                hc_down_nvfp4_tc_splitk_v18_sm120: opt(V18_HC_DOWN_SPLITK),
                fused_hc_up_mix_tc_b8_v18_sm120: opt(V18_HC_UP_MIX_TC_B8),
                fused_router_and_shared_gate_up_tc_b8_v18_sm120: opt(V18_ROUTER_SHARED_GU_TC_B8),
                fused_top8_and_shared_down_v18_sm120: opt(V18_TOP8_SHARED_DOWN),
                dflash2_gemv_bf16_tc_b8_v18_sm120: opt(V18_DFLASH2_GEMV_BF16_TC_B8),
                gemv_nvfp4_lmhead_topk_tc_b8_v18_sm120: opt(V18_LMHEAD_TOPK_TC_B8),
                gemv_nvfp4_shortlist_lmhead_topk_tc_b8_v18_sm120: opt(
                    V18_SHORTLIST_LMHEAD_TOPK_TC_B8,
                ),
                moe_nvfp4_down_atomic_v19_sm120: opt(V19_MOE_DOWN_ATOMIC),
                fused_gdn_in_proj_4way_conv_tc_b8_v19_sm120: opt(V19_GDN_4WAY_CONV_TC_B8),
                gemv_nvfp4_lmhead_topk_fast_v19_sm120: opt(V19_LMHEAD_TOPK_FAST),
                dflash2_gemv_nvfp4_tc_b8_v19_sm120: opt(V19_DFLASH2_GEMV_NVFP4_TC_B8),
                dflash2_gate_up_swiglu_nvfp4_tc_b8_v19_sm120: opt(
                    V19_DFLASH2_GATE_UP_SWIGLU_NVFP4_TC_B8,
                ),
                dflash2_grouped_conv_rmsnorm_v19_sm120: opt(V19_DFLASH2_CONV_RMSNORM),
                fused_top8_groups_and_shared_down_v20_sm120: opt(V20_TOP8_GROUPS_SHARED_DOWN),
                full_attn_decode_fp8_tc_b8_v20_sm120: opt(V20_FULL_ATTN_DECODE_FP8_TC_B8),
                fused_hc_down_up_mix_tc_b8_v21_sm120: opt(V21_HC_DOWN_UP_MIX_TC_B8),
                dflash2_attn_sliding_bf16_tc_b8_v21_sm120: opt(V21_DFLASH2_ATTN_SLIDING_BF16_TC_B8),
                gemv_nvfp4_shortlist_lmhead_topk_fast_v21_sm120: opt(V21_SHORTLIST_LMHEAD_TOPK_FAST),
                dflash2_conv_proj_and_grouped_conv_v21_sm120: opt(V21_DFLASH2_CONV_PROJ_GROUPED_CONV),
                v25_multi_slot: V25_KERNEL_ABI.map(|(name, _)| opt(name)),
                v26: V26_KERNEL_ABI.map(|(name, _)| opt(name)),
                v27: V27_KERNEL_ABI.map(|(name, _)| opt(name)),
                v28: V28_KERNEL_ABI.map(|(name, _)| opt(name)),
                v29: V29_KERNEL_ABI.map(|(name, _)| opt(name)),
                v30: V30_KERNEL_ABI.map(|(name, _)| opt(name)),
                dflash2_attn_partial_v31: opt(V31_DFLASH2_ATTN_PARTIAL),
                v31: V31_KERNEL_ABI.map(|(name, _)| opt(name)),
                v34: V34_KERNEL_ABI.map(|(name, _)| opt(name)),
                kv_fp8_scatter_gather_all_layers_sm120: opt(
                    "kv_fp8_scatter_gather_all_layers_sm120",
                ),
                ssm_conv_copy_all_layers_sm120: opt("ssm_conv_copy_all_layers_sm120"),
                qsa_pooled_k_f32_to_bf16_sm120: opt("qsa_pooled_k_f32_to_bf16_sm120"),
                qsa_pooled_k_bf16_to_f32_sm120: opt("qsa_pooled_k_bf16_to_f32_sm120"),
                copy_mapped_slices_sm120: opt("copy_mapped_slices_sm120"),
                module,
            })
        }

        pub(in crate::gpu_engine) fn v33_loaded(&self) -> bool {
            self.gdn_verify_pingpong_multi_slot_v33_sm120.is_some()
                && self.nvfp4_quantize_rows_fp16_v33_sm120.is_some()
                && self.dflash2_shortlist_lmhead_w4a4_v33_sm120.is_some()
                && self.fused_hc_up_mix_nvfp4_wide_v33_sm120.is_some()
                && self.moe_nvfp4_gate_up_swiglu_v33_sm120.is_some()
        }

        pub(in crate::gpu_engine) fn fp16x_caps(&self) -> Nvfp4Fp16xCaps {
            Nvfp4Fp16xCaps {
                has_f32_to_fp16: self.f32_to_fp16_vec.is_some(),
                has_b1: self.gemv_nvfp4_fp16x_b1_sm120.is_some(),
                has_small_n_b1: self.gemv_nvfp4_fp16x_small_n_b1_sm120.is_some(),
                has_small_n_batched: self.gemv_nvfp4_fp16x_small_n_batched_sm120.is_some(),
                has_lmhead_b1: self.gemv_nvfp4_lmhead_fp16x_b1_sm120.is_some(),
                has_b2: self.gemv_nvfp4_fp16x_b2_sm120.is_some(),
                has_b3: self.gemv_nvfp4_fp16x_b3_sm120.is_some(),
                has_b4_exact: self.gemv_nvfp4_fp16x_b4_exact_sm120.is_some(),
                has_b4: self.gemv_nvfp4_fp16x_b4_sm120.is_some(),
                has_b5: self.gemv_nvfp4_fp16x_b5_sm120.is_some(),
                has_b6: self.gemv_nvfp4_fp16x_b6_sm120.is_some(),
                has_b8_exact: self.gemv_nvfp4_fp16x_b8_exact_sm120.is_some(),
                has_b8: self.gemv_nvfp4_fp16x_b8_sm120.is_some(),
            }
        }

        pub(in crate::gpu_engine) fn has_v13_expert_major(&self) -> bool {
            self.moe_build_expert_groups_v13_sm120.is_some()
                && self.moe_nvfp4_gate_up_swiglu_expert_major_v13_sm120.is_some()
                && self.moe_nvfp4_down_reduce_expert_major_v13_sm120.is_some()
                && self.moe_reduce_8slots_shared_f32_v13_sm120.is_some()
        }

        pub(in crate::gpu_engine) fn v13_loaded(&self) -> V13KernelsLoaded {
            V13KernelsLoaded {
                hc_norm_down_batched: self.fused_hc_norm_down_nvfp4_batched_v13_sm120.is_some(),
                moe_down_reduce_l2_staged: self
                    .moe_nvfp4_down_reduce_l2_staged_v13_sm120
                    .is_some(),
                moe_expert_major: self.has_v13_expert_major(),
                lmhead_topk_stoch_reduce_verify: self
                    .lmhead_topk_stoch_reduce_verify_v13_sm120
                    .is_some(),
                nvfp4_gemm_per_tok_scale_prefill: self
                    .nvfp4_gemm_per_tok_scale_prefill_v13_sm120
                    .is_some(),
                calibrate_globaltimer: self.calibrate_globaltimer_v13_sm120.is_some(),
                moe_router_fast_hist: self.moe_router_top8_256_fast_hist_v13_sm120.is_some(),
                full_attn_paged_multi_slot: self
                    .full_attn_paged_fp8_decode_multi_slot_v13_sm120
                    .is_some(),
                gdn_decode_multi_slot: self.gdn_decode_multi_slot_v13_sm120.is_some(),
                full_attn_prep_paged_multi_slot: self
                    .full_attn_prep_mrope_kv_paged_multi_slot_v13_sm120
                    .is_some(),
            }
        }

        pub(in crate::gpu_engine) fn v14_loaded(&self) -> V14KernelsLoaded {
            V14KernelsLoaded {
                moe_down_shared_reduce: self.moe_nvfp4_down_shared_reduce_v14_sm120.is_some(),
                small_n_k8192_b8: self.gemv_nvfp4_fp16x_small_n_k8192_b8_v14_sm120.is_some(),
                moe_down_shared_gated_reduce: self
                    .moe_nvfp4_down_shared_gated_reduce_v14_sm120
                    .is_some(),
                ple_engram_multi_slot: self.fused_ple_engram_layer1_multi_slot_v14_sm120.is_some(),
            }
        }

        pub(in crate::gpu_engine) fn dflash2_kernels(&self) -> Option<Dflash2Kernels<'_>> {
            self.dflash2_capture_tap_v15_sm120.as_ref()?;
            Some(Dflash2Kernels {
                embed_block: self.dflash2_embed_block_bf16_v15_sm120.as_ref()?,
                gemv_b8: self.dflash2_gemv_bf16_b8_v15_sm120.as_ref()?,
                rmsnorm: self.dflash2_rmsnorm_bf16_v15_sm120.as_ref()?,
                grouped_conv: self.dflash2_grouped_conv_v15_sm120.as_ref()?,
                swiglu: self.dflash2_swiglu_bf16_v15_sm120.as_ref()?,
                qk_norm_rope_kv: self.dflash2_qk_norm_rope_kv_write_v15_sm120.as_ref()?,
                attn_sliding: self.dflash2_attn_sliding_bf16_v15_sm120.as_ref()?,
                attn_reduce: self.dflash2_attn_splitkv_reduce_v15_sm120.as_ref()?,
                bf16_to_f32: self.dflash2_bf16_to_f32_v15_sm120.as_ref()?,
                selector_walk: self.dflash2_candidate_selector_walk_v15_sm120.as_ref()?,
                gemv_fp8_b8: self.dflash2_gemv_fp8_b8_v16_sm120.as_ref(),
                gemv_fp8_tc_v17: self.dflash2_gemv_fp8_tc_b8_v17_sm120.as_ref(),
                gemv_bf16_tc_v18: self.dflash2_gemv_bf16_tc_b8_v18_sm120.as_ref(),
                gemv_nvfp4_v19: self.dflash2_gemv_nvfp4_tc_b8_v19_sm120.as_ref(),
                gate_up_swiglu_nvfp4_v19: self.dflash2_gate_up_swiglu_nvfp4_tc_b8_v19_sm120.as_ref(),
                conv_rmsnorm_v19: self.dflash2_grouped_conv_rmsnorm_v19_sm120.as_ref(),
                attn_sliding_v21: self.dflash2_attn_sliding_bf16_tc_b8_v21_sm120.as_ref(),
                conv_proj_v21: self.dflash2_conv_proj_and_grouped_conv_v21_sm120.as_ref(),
            })
        }

        pub(in crate::gpu_engine) fn has_v15_expert_major(&self) -> bool {
            self.moe_nvfp4_gate_up_swiglu_expert_major_v15_sm120.is_some()
                && self.moe_nvfp4_down_reduce_expert_major_v15_sm120.is_some()
        }

        pub(in crate::gpu_engine) fn v16_loaded(&self) -> V16KernelsLoaded {
            V16KernelsLoaded {
                dflash2_fp8_gemv: self.dflash2_gemv_fp8_b8_v16_sm120.is_some(),
                shortlist_lmhead_b8: self.gemv_nvfp4_shortlist_lmhead_topk_b8_v16_sm120.is_some(),
                moe_bf16_slot: self.moe_nvfp4_down_reduce_bf16slot_v16_sm120.is_some()
                    && self.moe_reduce_8slots_shared_bf16_v16_sm120.is_some(),
            }
        }

        pub(in crate::gpu_engine) fn v17_loaded(&self) -> V17KernelsLoaded {
            V17KernelsLoaded {
                tc_gemv_b8: self.gemv_nvfp4_tc_b8_v17_sm120.is_some(),
                gdn_4way_conv_tc_b8: self.fused_gdn_in_proj_4way_conv_tc_b8_v17_sm120.is_some(),
                qkv_3way_tc_b8: self.fused_qkv_proj_3way_tc_b8_v17_sm120.is_some(),
                hc_down_k8192_b8: self.hc_down_nvfp4_k8192_b8_v17_sm120.is_some(),
                dflash2_gemv_fp8_tc_b8: self.dflash2_gemv_fp8_tc_b8_v17_sm120.is_some(),
                top8_shared_down: self.fused_top8_and_shared_down_v17_sm120.is_some(),
            }
        }

        pub(in crate::gpu_engine) fn v18_loaded(&self) -> V18KernelsLoaded {
            V18KernelsLoaded {
                hc_down_splitk: self.hc_down_nvfp4_tc_splitk_v18_sm120.is_some(),
                hc_up_mix_tc_b8: self.fused_hc_up_mix_tc_b8_v18_sm120.is_some(),
                router_shared_gu_tc_b8: self
                    .fused_router_and_shared_gate_up_tc_b8_v18_sm120
                    .is_some(),
                top8_shared_down: self.fused_top8_and_shared_down_v18_sm120.is_some(),
                dflash2_gemv_bf16_tc_b8: self.dflash2_gemv_bf16_tc_b8_v18_sm120.is_some(),
                lmhead_topk_tc_b8: self.gemv_nvfp4_lmhead_topk_tc_b8_v18_sm120.is_some(),
                shortlist_lmhead_topk_tc_b8: self
                    .gemv_nvfp4_shortlist_lmhead_topk_tc_b8_v18_sm120
                    .is_some(),
            }
        }

        /// The V18 router + top-8 pair, only when both are in the cubin (they hand over
        /// `sh_gate_scalar`, so one never runs without the other).
        pub(in crate::gpu_engine) fn v18_router_shared_pair(&self) -> Option<(&CudaFunction, &CudaFunction)> {
            Some((
                self.fused_router_and_shared_gate_up_tc_b8_v18_sm120.as_ref()?,
                self.fused_top8_and_shared_down_v18_sm120.as_ref()?,
            ))
        }

        pub(in crate::gpu_engine) fn v19_loaded(&self) -> V19KernelsLoaded {
            V19KernelsLoaded {
                moe_down_atomic: self.moe_nvfp4_down_atomic_v19_sm120.is_some(),
                gdn_4way_conv_tc_b8: self.fused_gdn_in_proj_4way_conv_tc_b8_v19_sm120.is_some(),
                lmhead_topk_fast: self.gemv_nvfp4_lmhead_topk_fast_v19_sm120.is_some(),
                dflash2_gemv_nvfp4_tc_b8: self.dflash2_gemv_nvfp4_tc_b8_v19_sm120.is_some(),
                dflash2_gate_up_swiglu_nvfp4_tc_b8: self
                    .dflash2_gate_up_swiglu_nvfp4_tc_b8_v19_sm120
                    .is_some(),
                dflash2_conv_rmsnorm: self.dflash2_grouped_conv_rmsnorm_v19_sm120.is_some(),
            }
        }

        pub(in crate::gpu_engine) fn v20_loaded(&self) -> V20KernelsLoaded {
            V20KernelsLoaded {
                top8_groups_shared_down: self.fused_top8_groups_and_shared_down_v20_sm120.is_some(),
                full_attn_decode_fp8_tc_b8: self.full_attn_decode_fp8_tc_b8_v20_sm120.is_some(),
            }
        }

        pub(in crate::gpu_engine) fn v25_loaded(&self) -> [bool; 18] {
            self.v25_multi_slot.each_ref().map(Option::is_some)
        }

        pub(in crate::gpu_engine) fn v26_loaded(&self) -> [bool; 8] {
            self.v26.each_ref().map(Option::is_some)
        }

        pub(in crate::gpu_engine) fn v27_loaded(&self) -> [bool; 3] {
            self.v27.each_ref().map(Option::is_some)
        }

        pub(in crate::gpu_engine) fn v28_loaded(&self) -> [bool; 5] {
            self.v28.each_ref().map(Option::is_some)
        }

        pub(in crate::gpu_engine) fn v29_loaded(&self) -> [bool; 6] {
            self.v29.each_ref().map(Option::is_some)
        }

        pub(in crate::gpu_engine) fn v30_loaded(&self) -> [bool; 6] {
            self.v30.each_ref().map(Option::is_some)
        }

        pub(in crate::gpu_engine) fn v31_loaded(&self) -> [bool; 8] {
            self.v31.each_ref().map(Option::is_some)
        }

        pub(in crate::gpu_engine) fn has_v34_bf16_hc_prefill(&self) -> bool {
            self.grouped_gemma_rmsnorm_f32_to_bf16_quant_v34_sm120.is_some()
                && self.fused_hc_inject_rmsnorm_bf16_quant_v34_sm120.is_some()
                && self.hc_mix_reduce_bf16_quant_v34_sm120.is_some()
                && self.fused_hc_inject_combine_bf16_to_f32_v34_sm120.is_some()
        }

        pub(in crate::gpu_engine) fn has_v34_gdn_bf16_prefill(&self) -> bool {
            self.gdn_conv1d_silu_prefill_2d_bf16_in_v34_sm120.is_some()
                && self.gdn_conv1d_update_state_bf16_v34_sm120.is_some()
                && self.gdn_rmsnorm_silu_gate_bf16z_quant_v34_sm120.is_some()
        }

        pub(in crate::gpu_engine) fn has_v31_moe_m64(&self) -> bool {
            self.v31[V31_MOE_PLAN_M64].is_some()
                && self.v31[V31_MOE_GATE_UP_M64].is_some()
                && self.v31[V31_MOE_DOWN_M64].is_some()
        }

        pub(in crate::gpu_engine) fn has_v31_moe_w4a16(&self) -> bool {
            self.v31[V31_MOE_GATE_UP_W4A16].is_some() && self.v31[V31_MOE_DOWN_W4A16].is_some()
        }

        /// The quantizer, tile planner and both W4A4 MoE GEMMs of V26.
        pub(in crate::gpu_engine) fn has_v26_w4a4_moe(&self) -> bool {
            [V26_NVFP4_QUANTIZE_ROWS, V26_MOE_PLAN_TILES, V26_MOE_W4A4_GATE_UP, V26_MOE_W4A4_DOWN]
                .iter()
                .all(|&i| self.v26[i].is_some())
        }

        /// The QSA indexer prep / score kernels and the sparse prefill attention of V26.
        pub(in crate::gpu_engine) fn has_v26_qsa_prefill(&self) -> bool {
            [V26_QSA_PREP_POOL, V26_QSA_SCORE_TOPK, V26_QSA_SPARSE_PREFILL]
                .iter()
                .all(|&i| self.v26[i].is_some())
        }

        /// The QSA sparse paged verify kernel of V26.
        pub(in crate::gpu_engine) fn has_v26_qsa_verify(&self) -> bool {
            self.v26[V26_QSA_SPARSE_VERIFY].is_some()
        }

        /// The V34 persistent 1D TMA grouped MoE kernels (fused group+plan, gate_up+SwiGLU+quant, down+reduce).
        pub(in crate::gpu_engine) fn has_v34_tma_moe(&self) -> bool {
            [V34_MOE_GROUP_AND_PLAN, V34_MOE_TMA_GATE_UP_QUANT, V34_MOE_TMA_DOWN_REDUCE]
                .iter()
                .all(|&i| self.v34[i].is_some())
        }

        pub(in crate::gpu_engine) fn has_v35_qsa_fp8_graph_decode(&self) -> bool {
            self.qsa_indexer_prep_pool_mrope3d_fp8_v35_sm120.is_some()
                && self.qsa_indexer_score_topk_tc_fp8_v35_sm120.is_some()
                && self.qsa_decode_score_splitk_tc_fp8_v35_sm120.is_some()
                && self.qsa_decode_topk_select_sort_v36_sm120.is_some()
                && self.full_attn_qsa_sparse_decode_devpos_v35_sm120.is_some()
        }

        pub(in crate::gpu_engine) fn has_v34_moe_m16(&self) -> bool {
            self.moe_w4a4_group_and_plan_m16_v34_sm120.is_some()
                && self.moe_w4a4_tma_gate_up_swiglu_quant_m16_v34_sm120.is_some()
                && self.moe_w4a4_tma_down_reduce_m16_v34_sm120.is_some()
        }

        pub(in crate::gpu_engine) fn has_v34_deferred_gdn_replay(&self) -> bool {
            self.v34[V34_GDN_VERIFY_DEFERRED_REPLAY].is_some()
                && self.gdn_flush_deferred_replay_v34_sm120.is_some()
        }

        /// The V26 activation quantizer and the V27 fused `lm_head` Top-32.
        pub(in crate::gpu_engine) fn has_v27_fused_lmhead(&self) -> bool {
            self.v26[V26_NVFP4_QUANTIZE_ROWS].is_some() && self.v27[V27_LMHEAD_TOPK32].is_some()
        }

        pub(in crate::gpu_engine) fn has_v27_gdn_tc(&self) -> bool {
            self.v27[V27_GDN_PREP].is_some() && self.v27[V27_GDN_RECUR].is_some()
        }

        pub(in crate::gpu_engine) fn v21_loaded(&self) -> V21KernelsLoaded {
            V21KernelsLoaded {
                hc_down_up_mix_tc_b8: self.fused_hc_down_up_mix_tc_b8_v21_sm120.is_some(),
                dflash2_attn_sliding_bf16_tc_b8: self
                    .dflash2_attn_sliding_bf16_tc_b8_v21_sm120
                    .is_some(),
                shortlist_lmhead_topk_fast: self
                    .gemv_nvfp4_shortlist_lmhead_topk_fast_v21_sm120
                    .is_some(),
                dflash2_conv_proj_grouped_conv: self
                    .dflash2_conv_proj_and_grouped_conv_v21_sm120
                    .is_some(),
            }
        }

        /// The batched FP8 full-attention decode kernel, grid and split count: the V20 GQA
        /// tensor-core FlashDecoding kernel when eligible, else
        /// `fused_full_attn_decode_fp8_d256_batched_devpos`. Both write the same `splitkv_*`
        /// partials for `full_attn_splitkv_reduce_fp16_d256`.
        pub(in crate::gpu_engine) fn full_attn_decode_batched_launch(
            &self,
            ctx: &DenseCtx<'_>,
            b: i32,
        ) -> Option<(&CudaFunction, LaunchDims, i32)> {
            if ctx.unified_memory
                && ctx.sm_grid.sm_count == qwen4_core::GB10_SM_COUNT
                && (1..=4).contains(&b)
                && let Some(b4) = self.v30[super::V30_FULL_ATTN_BATCHED4].as_ref()
                && should_use_v20_full_attn_tc(ctx.v20_attn_tc, ctx.v17_gate(), ctx.use_sm120, b, true)
            {
                let ns = decode_full_attn_tc_splits_for_hw(
                    b,
                    ctx.sm_grid.sm_count,
                    ctx.unified_memory,
                    true,
                );
                return Some((b4, ((2, ns as u32, (b as u32).div_ceil(4)), (128, 1, 1)), ns));
            }
            if ctx.tree_alt7
                && b == 8
                && let Some(tree_fn) = self.full_attn_decode_fp8_tc_b8_tree_v34_sm120.as_ref()
            {
                let ns = decode_full_attn_tc_splits_for_hw(
                    b,
                    ctx.sm_grid.sm_count,
                    ctx.unified_memory,
                    false,
                );
                return Some((tree_fn, v20_full_attn_tc_launch(b as usize, ns), ns));
            }
            // Long-context (`pos >= 32K`) single-stream decode overflows L2, so route B=1..=8
            // through an 8:1 GQA-shared kernel with high Split-KV parallelism to avoid 8x DRAM reads.
            if ctx.long_ctx_gqa_decode && ctx.use_sm120 && (1..=MAX_DECODE_BATCH as i32).contains(&b) {
                let ns = long_ctx_gqa_shared_decode_splits(b);
                if (3..=4).contains(&b)
                    && let Some(b4) = self.v30[super::V30_FULL_ATTN_BATCHED4].as_ref()
                {
                    return Some((b4, ((2, ns as u32, (b as u32).div_ceil(4)), (128, 1, 1)), ns));
                }
                if let Some(tc) = self.full_attn_decode_fp8_tc_b8_v20_sm120.as_ref() {
                    return Some((tc, v20_full_attn_tc_launch(b as usize, ns), ns));
                }
                if (1..=4).contains(&b)
                    && let Some(b4) = self.v30[super::V30_FULL_ATTN_BATCHED4].as_ref()
                {
                    return Some((b4, ((2, ns as u32, (b as u32).div_ceil(4)), (128, 1, 1)), ns));
                }
            }
            if let Some(tc) = self.full_attn_decode_fp8_tc_b8_v20_sm120.as_ref()
                && should_use_v20_full_attn_tc(ctx.v20_attn_tc, ctx.v17_gate(), ctx.use_sm120, b, true)
            {
                let ns = v20_full_attn_tc_splits(b);
                return Some((tc, v20_full_attn_tc_launch(b as usize, ns), ns));
            }
            let batched = self.fused_full_attn_decode_fp8_d256_batched_devpos.as_ref()?;
            let ns = decode_graph_splitkv_splits(b);
            Some((batched, ((16, ns as u32, b as u32), (256, 1, 1)), ns))
        }

        /// GDN `in_proj` 4-way + conv kernel and grid: the V17 tensor-core kernel when eligible,
        /// else `legacy` (the per-batch / generic kernel). `n` is `(n_qkv, n_z, n_a, n_b)`.
        pub(in crate::gpu_engine) fn has_v34_dflash2_tree(&self) -> bool {
            self.gdn_in_proj_4way_conv_tc_b8_tree_v34_sm120.is_some()
                && self.gdn_verify_pingpong_rmsnorm_gate_tree_v34_sm120.is_some()
                && self.full_attn_decode_fp8_tc_b8_tree_v34_sm120.is_some()
        }

        pub(in crate::gpu_engine) fn gdn_in_proj_4way_conv_launch<'a>(
            &'a self,
            legacy: &'a CudaFunction,
            ctx: &DenseCtx<'_>,
            b: i32,
            n: (i32, i32, i32, i32),
            k: i32,
        ) -> (&'a CudaFunction, LaunchDims) {
            let (n_qkv, n_z, n_a, n_b) = n;
            if ctx.tree_alt7
                && b == 8
                && let Some(tree_fn) = self.gdn_in_proj_4way_conv_tc_b8_tree_v34_sm120.as_ref()
            {
                return (tree_fn, v19_gdn_4way_tc_launch(n_qkv as usize, n_z as usize, n_a as usize, n_b as usize));
            }
            let (use_sm120, multi_slot) = (ctx.use_sm120, ctx.multi_slot.is_some());
            if let Some(v19) = self.fused_gdn_in_proj_4way_conv_tc_b8_v19_sm120.as_ref()
                && should_use_v19_gdn_4way(ctx.v19_gdn_gate(), use_sm120, b, n, k, multi_slot, true)
            {
                let dims = v19_gdn_4way_tc_launch(n_qkv as usize, n_z as usize, n_a as usize, n_b as usize);
                return (v19, dims);
            }
            match self.fused_gdn_in_proj_4way_conv_tc_b8_v17_sm120.as_ref() {
                Some(tc) if should_use_v17_gdn_4way(ctx.v17_gate(), use_sm120, b, (n_qkv, n_z), k, false, true) => (
                    tc,
                    v17_gdn_4way_tc_launch(n_qkv as usize, n_z as usize, n_a as usize, n_b as usize),
                ),
                _ => {
                    let blocks = (n_qkv as u32).div_ceil(4)
                        + (n_z as u32).div_ceil(4)
                        + n_a as u32
                        + n_b as u32;
                    (legacy, ((blocks, 1, 1), (128, 1, 1)))
                }
            }
        }

        /// Full-attention QKV 3-way kernel and grid: the V17 tensor-core kernel when eligible,
        /// else `legacy` (the per-batch / generic kernel). `n` is `(n_q, n_k, n_v)`.
        pub(in crate::gpu_engine) fn qkv_proj_3way_launch<'a>(
            &'a self,
            legacy: &'a CudaFunction,
            tc_gate: V17TcGate,
            use_sm120: bool,
            b: i32,
            n: (i32, i32, i32),
            k: i32,
        ) -> (&'a CudaFunction, LaunchDims) {
            match self.fused_qkv_proj_3way_tc_b8_v17_sm120.as_ref() {
                Some(tc) if should_use_v17_qkv_3way(tc_gate, use_sm120, b, n, k, true) => {
                    (tc, v17_qkv_3way_tc_launch(n.0 as usize, n.1 as usize, n.2 as usize))
                }
                _ => {
                    let blocks = (n.0 as u32).div_ceil(4)
                        + (n.1 as u32).div_ceil(4)
                        + (n.2 as u32).div_ceil(4);
                    (legacy, ((blocks, 1, 1), (128, 1, 1)))
                }
            }
        }

        /// MoE prelude top-8 + shared down kernel and grid (11-arg ABI): V17 when eligible, else
        /// `v7` (`fused_top8_and_shared_down_v7_sm120`).
        pub(in crate::gpu_engine) fn top8_and_shared_down_launch<'a>(
            &'a self,
            v7: &'a CudaFunction,
            tc_gate: V17TcGate,
            use_sm120: bool,
            b: i32,
            v7_grid_x: u32,
        ) -> (&'a CudaFunction, LaunchDims) {
            match self.fused_top8_and_shared_down_v17_sm120.as_ref() {
                Some(tc) if should_use_v17_top8_shared_down(tc_gate, use_sm120, b, true) => {
                    (tc, v17_top8_shared_down_launch(b as usize))
                }
                _ => (v7, ((v7_grid_x, 1, 1), (256, 1, 1))),
            }
        }

        pub(in crate::gpu_engine) fn v15_loaded(&self) -> V15KernelsLoaded {
            V15KernelsLoaded {
                moe_expert_major_v15: self.has_v15_expert_major(),
                dflash2_suite: self.dflash2_kernels().is_some(),
            }
        }

        pub(in crate::gpu_engine) fn supports_fp8_kv(&self) -> bool {
            self.full_attn_prep_mrope_kv_fp8_d256.is_some()
                && self.full_attn_flash_fp8_d256.is_some()
        }

        pub(in crate::gpu_engine) fn supports_gpu_argmax(&self) -> bool {
            self.gpu_argmax_batch_vocab.is_some() && self.gpu_argmax_batch_vocab_reduce.is_some()
        }

        pub(in crate::gpu_engine) fn supports_gpu_topk_sampling(&self) -> bool {
            self.f32_to_fp16_vec.is_some()
                && (self.gemv_nvfp4_lmhead_topk_batched_sm120.is_some()
                    || self.gemv_nvfp4_lmhead_topk_b2_sm120.is_some()
                    || self.gemv_nvfp4_lmhead_topk_b4_sm120.is_some())
                && self.gpu_topk_softmax_filter_reduce.is_some()
        }

        pub(in crate::gpu_engine) fn supports_gpu_stochastic_verify(&self) -> bool {
            self.supports_gpu_topk_sampling() && self.gpu_mtp_stochastic_verify.is_some()
        }

        pub(in crate::gpu_engine) fn gdn_in_proj_4way_conv_fn(&self, b: i32) -> Option<&CudaFunction> {
            match select_fused_proj_batch_variant(
                b,
                self.fused_gdn_in_proj_4way_conv_b1_sm120.is_some(),
                self.fused_gdn_in_proj_4way_conv_b2_sm120.is_some(),
                self.fused_gdn_in_proj_4way_conv_b4_sm120.is_some(),
                self.fused_gdn_in_proj_4way_conv_b8_sm120.is_some(),
                self.fused_gdn_in_proj_4way_conv_sm120.is_some(),
            )? {
                FusedProjBatchVariant::B1 => self.fused_gdn_in_proj_4way_conv_b1_sm120.as_ref(),
                FusedProjBatchVariant::B2 => self.fused_gdn_in_proj_4way_conv_b2_sm120.as_ref(),
                FusedProjBatchVariant::B4 => self.fused_gdn_in_proj_4way_conv_b4_sm120.as_ref(),
                FusedProjBatchVariant::B8 => self.fused_gdn_in_proj_4way_conv_b8_sm120.as_ref(),
                FusedProjBatchVariant::Generic => self.fused_gdn_in_proj_4way_conv_sm120.as_ref(),
            }
        }

        pub(in crate::gpu_engine) fn qkv_proj_3way_fn(&self, b: i32) -> Option<&CudaFunction> {
            match select_fused_proj_batch_variant(
                b,
                self.fused_qkv_proj_3way_b1_sm120.is_some(),
                self.fused_qkv_proj_3way_b2_sm120.is_some(),
                self.fused_qkv_proj_3way_b4_sm120.is_some(),
                self.fused_qkv_proj_3way_b8_sm120.is_some(),
                self.fused_qkv_proj_3way_sm120.is_some(),
            )? {
                FusedProjBatchVariant::B1 => self.fused_qkv_proj_3way_b1_sm120.as_ref(),
                FusedProjBatchVariant::B2 => self.fused_qkv_proj_3way_b2_sm120.as_ref(),
                FusedProjBatchVariant::B4 => self.fused_qkv_proj_3way_b4_sm120.as_ref(),
                FusedProjBatchVariant::B8 => self.fused_qkv_proj_3way_b8_sm120.as_ref(),
                FusedProjBatchVariant::Generic => self.fused_qkv_proj_3way_sm120.as_ref(),
            }
        }

        pub(in crate::gpu_engine) fn supports_fp8_devpos(&self) -> bool {
            self.full_attn_prep_mrope_kv_fp8_d256_devpos.is_some()
                && self.full_attn_flash_fp8_d256_devpos.is_some()
                && (self
                    .fused_full_attn_decode_fp8_d256_batched_devpos
                    .is_some()
                    || self.fused_full_attn_decode_fp8_d256_devpos.is_some())
                && (self.full_attn_splitkv_reduce_fp16_d256.is_some()
                    || self.full_attn_splitkv_reduce_d256.is_some())
        }
    }

    /// The `dflash2_*_v15_sm120` kernels the ingest and draft pass launch (the capture-tap
    /// kernel is launched from `dispatch_layer` through `Kernels` directly). DFlash2 runs only
    /// when all 11 are in the cubin.
    pub(in crate::gpu_engine) struct Dflash2Kernels<'a> {
        pub(in crate::gpu_engine) embed_block: &'a CudaFunction,
        pub(in crate::gpu_engine) gemv_b8: &'a CudaFunction,
        pub(in crate::gpu_engine) rmsnorm: &'a CudaFunction,
        pub(in crate::gpu_engine) grouped_conv: &'a CudaFunction,
        pub(in crate::gpu_engine) swiglu: &'a CudaFunction,
        pub(in crate::gpu_engine) qk_norm_rope_kv: &'a CudaFunction,
        pub(in crate::gpu_engine) attn_sliding: &'a CudaFunction,
        pub(in crate::gpu_engine) attn_reduce: &'a CudaFunction,
        pub(in crate::gpu_engine) bf16_to_f32: &'a CudaFunction,
        pub(in crate::gpu_engine) selector_walk: &'a CudaFunction,
        /// V16 FP8 GEMV, used only when the drafter loaded FP8 linears.
        pub(in crate::gpu_engine) gemv_fp8_b8: Option<&'a CudaFunction>,
        /// V17 tensor-core FP8 GEMV, preferred over `gemv_fp8_b8` when eligible.
        pub(in crate::gpu_engine) gemv_fp8_tc_v17: Option<&'a CudaFunction>,
        /// V18 tensor-core BF16 GEMV, preferred over `gemv_b8` when eligible.
        pub(in crate::gpu_engine) gemv_bf16_tc_v18: Option<&'a CudaFunction>,
        /// V19 NVFP4 GEMV, used only when the drafter loaded NVFP4 linears.
        pub(in crate::gpu_engine) gemv_nvfp4_v19: Option<&'a CudaFunction>,
        /// V19 NVFP4 gate + up + SwiGLU, used only when the drafter loaded NVFP4 linears.
        pub(in crate::gpu_engine) gate_up_swiglu_nvfp4_v19: Option<&'a CudaFunction>,
        /// V19 post-block grouped conv + RMSNorm (`QWEN4_V19`).
        pub(in crate::gpu_engine) conv_rmsnorm_v19: Option<&'a CudaFunction>,
        /// V21 BF16 tensor-core sliding attention with 16 splits (`QWEN4_V21_DFLASH2`).
        pub(in crate::gpu_engine) attn_sliding_v21: Option<&'a CudaFunction>,
        /// V21 pre-block conv projection + grouped conv (`QWEN4_V21_DFLASH2`).
        pub(in crate::gpu_engine) conv_proj_v21: Option<&'a CudaFunction>,
    }

    impl ScratchGpu {
        pub(in crate::gpu_engine) fn new(backend: &CudaBackend, max_b: usize, full_lmhead_partials: usize) -> Result<Self> {
            let max_b = cublaslt_nvfp4_bucket_m(max_b.max(MAX_DECODE_BATCH) as i32) as usize;
            let f = |n: usize| {
                backend
                    .alloc_device_bytes_vmm_or_raw(n * 4)
                    .context("alloc GPU scratch")
            };
            let raw_bytes = |n: usize, what: &str| {
                backend
                    .alloc_device_bytes_vmm_or_raw(n)
                    .with_context(|| format!("alloc {what}"))
            };
            let pad128_b = max_b.div_ceil(128) * 128;
            let pad4_kblocks = (8192usize / 16).div_ceil(4) * 4;
            let max_chunks = max_b.div_ceil(64).max(1);
            let chunks16 = v27_gdn_workspace_chunks16_with_cap(max_b, resolve_gdn_l2_subtile_max_b());
            let v28_max_tiles = v28_moe_max_tiles(max_b);
            Ok(Self {
                max_b,
                token_ids: f(max_b)?,
                mm_slot_for_tok: f(max_b)?,
                pos_t: f(max_b)?,
                pos_h: f(max_b)?,
                pos_w: f(max_b)?,
                hc_streams: f(max_b * HC_COUNT * HIDDEN_SIZE)?,
                hc_normed: f(max_b * HC_COUNT * HIDDEN_SIZE)?,
                hc_normed_alt: f(max_b * HC_COUNT * HIDDEN_SIZE)?,
                hc_streams_alt: f(MAX_DECODE_BATCH * HC_COUNT * HIDDEN_SIZE)?,
                gdn_head_done: {
                    let mut buf = backend
                        .alloc_device_bytes_raw(V14_GDN_HEAD_DONE_BYTES)
                        .context("alloc V14 gdn_head_done")?;
                    buf.copy_from_host(&[0u8; V14_GDN_HEAD_DONE_BYTES])
                        .context("zero V14 gdn_head_done")?;
                    buf
                },
                hc_low_partials: backend
                    .alloc_device_bytes_raw(V18_HC_LOW_PARTIALS_BYTES)
                    .context("alloc V18 hc_low_partials")?,
                hc_down_done: {
                    let mut buf = backend
                        .alloc_device_bytes_raw(V18_HC_DOWN_DONE_BYTES)
                        .context("alloc V18 hc_down_done")?;
                    buf.copy_from_host(&[0u8; V18_HC_DOWN_DONE_BYTES])
                        .context("zero V18 hc_down_done")?;
                    buf
                },
                router_done: {
                    let mut buf = backend
                        .alloc_device_bytes_raw(4)
                        .context("alloc V20 router_done")?;
                    buf.copy_from_host(&[0u8; 4]).context("zero V20 router_done")?;
                    buf
                },
                hc_low_fp16: backend
                    .alloc_device_bytes_raw(V21_HC_LOW_FP16_BYTES)
                    .context("alloc V21 hc_low_fp16")?,
                hc_down_up_done: {
                    let mut buf = backend
                        .alloc_device_bytes_raw(V21_HC_DOWN_UP_DONE_BYTES)
                        .context("alloc V21 hc_down_up_done")?;
                    buf.copy_from_host(&[0u8; V21_HC_DOWN_UP_DONE_BYTES])
                        .context("zero V21 hc_down_up_done")?;
                    buf
                },
                hc_low: f(max_b * HC_LOWRANK)?,
                hc_up: f(max_b * HC_COUNT * HIDDEN_SIZE)?,
                hc_inject: f(max_b * HC_COUNT)?,
                last_hc_streams: f(HC_COUNT * HIDDEN_SIZE)?,
                mtp_saved_hc: f(MAX_DECODE_BATCH * HC_COUNT * HIDDEN_SIZE)?,
                x_in: f(max_b * HIDDEN_SIZE)?,
                block_out: f(max_b * HIDDEN_SIZE)?,
                qkv_buf: f(max_b * 8192)?,
                q_rot_buf: f(max_b * 4096)?,
                gate_buf: f(max_b * 4096)?,
                z_buf: f(max_b * 4096)?,
                a_buf: f(max_b * 32)?,
                b_buf: f(max_b * 32)?,
                k_buf: f(max_b * 512)?,
                v_buf: f(max_b * 512)?,
                attn_out: f(max_b * 4096)?,
                router_logits: f(max_b * NUM_EXPERTS)?,
                topk_ids: f(max_b * 8)?,
                topk_weights: f(max_b * 8)?,
                expert_counts: f(NUM_EXPERTS)?,
                expert_offsets: f(NUM_EXPERTS + 1)?,
                sorted_tok_slot: f(max_b * 8)?,
                active_experts: f(NUM_EXPERTS + 1)?,
                moe_mid: f(max_b * 8 * 512)?,
                sh_gate: f(max_b * 512)?,
                sh_up: f(max_b * 512)?,
                sh_out: f(max_b * HIDDEN_SIZE)?,
                sh_gate_scalar: f(max_b)?,
                hc_inject_alpha: f(max_b * HC_COUNT)?,
                logits: f(MAX_DECODE_BATCH * VOCAB_SIZE)?,
                x_bf16_tmp: backend
                    .alloc_device_bytes_vmm_or_raw(max_b * 8192 * 2)
                    .context("alloc x_bf16_tmp")?,
                ple_engram_in: f(max_b * HIDDEN_SIZE)?,
                ple_engram_fp16: backend
                    .alloc_device_bytes_raw(max_b * HIDDEN_SIZE * 2)
                    .context("alloc ple_engram_fp16")?,
                ple_engram_fp8: backend
                    .alloc_device_bytes_raw(max_b * HIDDEN_SIZE)
                    .context("alloc ple_engram_fp8")?,
                splitkv_out: f(MAX_DECODE_BATCH * 16 * MAX_SPLITKV_SPLITS * 256)?,
                splitkv_m: f(MAX_DECODE_BATCH * 16 * MAX_SPLITKV_SPLITS)?,
                splitkv_l: f(MAX_DECODE_BATCH * 16 * MAX_SPLITKV_SPLITS)?,
                act_nvfp4_packed: backend
                    .alloc_device_bytes_vmm_or_raw(max_b * (8192 / 2))
                    .context("alloc act_nvfp4_packed")?,
                act_nvfp4_scales: backend
                    .alloc_device_bytes_vmm_or_raw(pad128_b * pad4_kblocks)
                    .context("alloc act_nvfp4_scales")?,
                argmax_partial_vals: f(MAX_DECODE_BATCH * ARGMAX_MAX_PARTIALS)?,
                argmax_partial_ids: f(MAX_DECODE_BATCH * ARGMAX_MAX_PARTIALS)?,
                argmax_out_ids: f(MAX_DECODE_BATCH)?,
                mtp_draft_ids_dev: f(MAX_DECODE_BATCH)?,
                mtp_accepted_ids_dev: f(MAX_DECODE_BATCH + 1)?,
                d_decode_ctrl: f(DECODE_CTRL_BYTES / 4)?,
                d_mtp_ctrl: f(MTP_CTRL_BYTES / 4)?,
                d_mtp_sync_ctrl: f(DECODE_CTRL_BYTES / 4)?,
                d_sample_f32: f(GPU_SAMPLE_F32_BYTES / 4)?,
                d_rng_u32: f(GPU_RNG_U32_BYTES / 4)?,
                lmhead_partial_vals: f(CONCURRENT_FUSED_LMHEAD_ROWS * full_lmhead_partials * LMHEAD_TOPK_MAX_K)?,
                lmhead_partial_ids: f(CONCURRENT_FUSED_LMHEAD_ROWS * full_lmhead_partials * LMHEAD_TOPK_MAX_K)?,
                target_topk_ids: f(CONCURRENT_TOPK_ROWS * LMHEAD_TOPK_MAX_K)?,
                target_topk_probs: f(CONCURRENT_TOPK_ROWS * LMHEAD_TOPK_MAX_K)?,
                target_topk_lens: f(CONCURRENT_TOPK_ROWS)?,
                draft_topk_ids: backend
                    .alloc_uma_or_device_bytes(MAX_VERIFY_DRAFTS * LMHEAD_TOPK_MAX_K * 4)
                    .context("alloc draft_topk_ids")?,
                draft_topk_probs: backend
                    .alloc_uma_or_device_bytes(MAX_VERIFY_DRAFTS * LMHEAD_TOPK_MAX_K * 4)
                    .context("alloc draft_topk_probs")?,
                draft_topk_lens: backend
                    .alloc_uma_or_device_bytes(MAX_VERIFY_DRAFTS * 4)
                    .context("alloc draft_topk_lens")?,
                mtp_step_topk_ids: f(LMHEAD_TOPK_MAX_K)?,
                mtp_step_topk_probs: f(LMHEAD_TOPK_MAX_K)?,
                mtp_step_topk_lens: f(1)?,
                d_engram_fp8: backend
                    .alloc_uma_or_device_bytes(MAX_DECODE_BATCH * HIDDEN_SIZE)
                    .context("alloc d_engram_fp8")?,
                moe_slot_out_bf: backend
                    .alloc_device_bytes_vmm_or_raw(max_b * 8 * HIDDEN_SIZE * 2)
                    .context("alloc V9 moe_slot_out_bf")?,
                gdn_wy_w: backend
                    .alloc_device_bytes_vmm_or_raw(max_chunks * 32 * 64 * 128 * 2)
                    .context("alloc V9 gdn_wy_w")?,
                gdn_wy_u: backend
                    .alloc_device_bytes_vmm_or_raw(max_chunks * 32 * 64 * 128 * 2)
                    .context("alloc V9 gdn_wy_u")?,
                gdn_wy_k: backend
                    .alloc_device_bytes_vmm_or_raw(max_chunks * 16 * 64 * 128 * 2)
                    .context("alloc V9 gdn_wy_k")?,
                gdn_wy_q: backend
                    .alloc_device_bytes_vmm_or_raw(max_chunks * 16 * 64 * 128 * 2)
                    .context("alloc V9 gdn_wy_q")?,
                gdn_wy_g: backend
                    .alloc_device_bytes_raw(max_chunks * 32 * 64 * 4)
                    .context("alloc V9 gdn_wy_g")?,
                ple_gate_inv: f(max_b * 4 * 2)?,
                v26_x_packed: raw_bytes(max_b * HIDDEN_SIZE / 2, "V26 x packed")?,
                v26_x_scales: raw_bytes(max_b * HIDDEN_SIZE / 16, "V26 x scales")?,
                v26_x_gs: f(max_b)?,
                v26_mid_packed: raw_bytes(max_b * 8 * 512 / 2, "V26 mid packed")?,
                v26_mid_scales: raw_bytes(max_b * 8 * 512 / 16, "V26 mid scales")?,
                v26_mid_gs: f(max_b * 8)?,
                v26_tile_offsets: f(NUM_EXPERTS + 4)?,
                v27_ws_q: f(chunks16 * 16 * 16 * 128)?,
                v27_ws_k: f(chunks16 * 16 * 16 * 128)?,
                v27_ws_g: f(chunks16 * 32 * 16)?,
                v27_ws_solve: f(chunks16 * 32 * 16 * 16)?,
                v27_ws_mqk: f(chunks16 * 32 * 16 * 16)?,
                v28_tile_expert: f(v28_max_tiles)?,
                v28_tile_start: f(v28_max_tiles)?,
                v28_tile_len: f(v28_max_tiles)?,
                v28_num_tiles: f(1)?,
                v28_max_tiles,
                mm_embeds_buf: None,
            })
        }

        pub(in crate::gpu_engine) fn hc_normed_ptr(&self, slot: HcBufSlot) -> u64 {
            match slot {
                HcBufSlot::Primary => self.hc_normed.device_ptr(),
                HcBufSlot::Alt => self.hc_normed_alt.device_ptr(),
            }
        }

        pub(in crate::gpu_engine) fn hc_streams_ptr(&self, slot: HcBufSlot) -> u64 {
            match slot {
                HcBufSlot::Primary => self.hc_streams.device_ptr(),
                HcBufSlot::Alt => self.hc_streams_alt.device_ptr(),
            }
        }

        /// `num_accepted` shares the accepted-ids buffer (slot 8), so verify reads back once.
        pub(in crate::gpu_engine) fn mtp_num_accepted_ptr(&self) -> u64 {
            self.mtp_accepted_ids_dev.device_ptr() + MTP_NUM_ACCEPTED_BYTE_OFF as u64
        }

        pub(in crate::gpu_engine) fn ensure_mm_embeds_buf(&mut self, backend: &CudaBackend, needed: usize) -> Result<u64> {
            let realloc = self
                .mm_embeds_buf
                .as_ref()
                .is_none_or(|b| b.bytes() < needed);
            if realloc {
                let buf = backend
                    .alloc_device_bytes_raw(needed.max(4096))
                    .context("alloc mm_embeds_buf")?;
                self.mm_embeds_buf = Some(buf);
            }
            Ok(self
                .mm_embeds_buf
                .as_ref()
                .expect("allocated above")
                .device_ptr())
        }
    }

    pub(in crate::gpu_engine) fn effective_dense_prec(k: usize, prec: DensePrecision, allow_nvfp4: bool) -> DensePrecision {
        match prec {
            DensePrecision::StockBf16 => DensePrecision::StockBf16,
            DensePrecision::Fp8Dense => {
                if k.is_multiple_of(16) {
                    DensePrecision::Fp8Dense
                } else {
                    DensePrecision::StockBf16
                }
            }
            DensePrecision::Nvfp4Dense => {
                if allow_nvfp4 && k.is_multiple_of(32) {
                    DensePrecision::Nvfp4Dense
                } else if k.is_multiple_of(16) {
                    DensePrecision::Fp8Dense
                } else {
                    DensePrecision::StockBf16
                }
            }
        }
    }

    /// Checkpoint names of full-attention layer `l`'s QSA indexer tensors with their BF16 byte
    /// sizes: `index_qk_proj [640, 2048]`, `q_layernorm [128]`, `k_layernorm [128]`.
    pub(in crate::gpu_engine) fn qsa_indexer_tensor_names(l: usize) -> [(String, usize); 3] {
        let pfx = format!("model.language_model.layers.{l}.self_attn.indexer");
        [
            (format!("{pfx}.index_qk_proj.weight"), QSA_INDEX_QK_DIM * HIDDEN_SIZE * 2),
            (format!("{pfx}.q_layernorm.weight"), QSA_HEAD_DIM * 2),
            (format!("{pfx}.k_layernorm.weight"), QSA_HEAD_DIM * 2),
        ]
    }

    pub(in crate::gpu_engine) fn view_raw(img: &DeviceFlatWeights, name: &str) -> Result<GpuView> {
        let (ptr, _meta) = img.tensor_ptr(name)?;
        Ok(GpuView { ptr })
    }

    pub(in crate::gpu_engine) fn view_dense(img: &DeviceFlatWeights, name: &str) -> Result<DenseWeight> {
        let (ptr, meta) = img.tensor_ptr(name)?;
        let n = meta.shape[0] as i32;
        let k = meta.shape[1] as i32;
        let w = GpuView { ptr };
        match meta.dtype {
            FlatDType::Bf16 => Ok(DenseWeight::Bf16 { buf: w, n, k }),
            FlatDType::Fp8E4M3 => Ok(DenseWeight::Fp8 {
                w,
                scales: view_raw(img, &format!("{name}.fp8_scale"))?,
                n,
                k,
            }),
            FlatDType::Nvfp4Packed => Ok(DenseWeight::Nvfp4 {
                w,
                scales: view_raw(img, &format!("{name}.nvfp4_scale"))?,
                scales_128x4: view_raw(img, &format!("{name}.nvfp4_scale_128x4")).ok(),
                tensor_scale: meta.tensor_scale,
                n,
                k,
            }),
            other => bail!("unexpected dtype {other:?} for dense weight `{name}`"),
        }
    }

    pub(in crate::gpu_engine) fn view_hc(img: &DeviceFlatWeights, prefix: &str, with_inject: bool) -> Result<HcWeightsGpu> {
        Ok(HcWeightsGpu {
            hc_norm: view_raw(img, &format!("{prefix}.hc_norm.weight"))?,
            down: view_dense(img, &format!("{prefix}.input_mix_weight_down.weight"))?,
            up: view_dense(img, &format!("{prefix}.input_mix_weight_up.weight"))?,
            inject: if with_inject {
                Some(view_dense(
                    img,
                    &format!("{prefix}.block_inject_weight.weight"),
                )?)
            } else {
                None
            },
        })
    }

    pub(in crate::gpu_engine) struct DenseCtx<'a> {
        pub(in crate::gpu_engine) k: &'a Kernels,
        pub(in crate::gpu_engine) mem_ops: &'a CudaMemOps,
        pub(in crate::gpu_engine) cublas: Option<&'a CublasTensorCore>,
        pub(in crate::gpu_engine) cublaslt_nvfp4: Option<&'a CublasLtNvfp4>,
        pub(in crate::gpu_engine) x_bf16_tmp: u64,
        pub(in crate::gpu_engine) act_nvfp4_packed: u64,
        pub(in crate::gpu_engine) act_nvfp4_packed_bytes: usize,
        pub(in crate::gpu_engine) act_nvfp4_scales: u64,
        pub(in crate::gpu_engine) act_nvfp4_scales_bytes: usize,
        pub(in crate::gpu_engine) max_scratch_b: i32,
        pub(in crate::gpu_engine) use_sm120: bool,
        pub(in crate::gpu_engine) unified_memory: bool,
        pub(in crate::gpu_engine) sm_count: usize,
        pub(in crate::gpu_engine) l2_cache_bytes: usize,
        pub(in crate::gpu_engine) use_pdl: bool,
        pub(in crate::gpu_engine) stream: *mut c_void,
        pub(in crate::gpu_engine) v13: V13LaunchCtx,
        /// `QWEN4_V14_MEGA_FUSION` (default on): V14 MoE down kernels when loaded.
        pub(in crate::gpu_engine) v14_mega_fusion: bool,
        pub(in crate::gpu_engine) tree_alt7: bool,
        /// Long-context (`pos >= 32K`) single-stream decode: route B=1..=8 through 8:1 GQA-shared
        /// attention with high Split-KV parallelism to avoid 8x redundant DRAM reads.
        pub(in crate::gpu_engine) long_ctx_gqa_decode: bool,
        /// Set only by the multi-slot continuous-batching forward: row `c` of the batch is slot `c`'s
        /// decode token, so the GDN and attention cores read per-slot state instead of one sequence.
        pub(in crate::gpu_engine) multi_slot: Option<MultiSlotLayer>,
        /// DFlash2 `taps_bf16` base, `0` when DFlash2 is not loaded (then no tap launches) or
        /// for the multi-slot forward.
        pub(in crate::gpu_engine) dflash2_taps_bf16: u64,
        /// `QWEN4_CUBLASLT_MIN_B` (default `16`).
        pub(in crate::gpu_engine) cublaslt_min_b: i32,
        /// `[16, 16384]` f32 pad buffer for `B < 16` `cuBLASLt`, `0` when `cublaslt_min_b >= 16`.
        pub(in crate::gpu_engine) cublaslt_pad_y: u64,
        /// `QWEN4_CUBLASLT_PROJS` (default off): see [`should_bypass_fused_projs_for_cublaslt`].
        pub(in crate::gpu_engine) cublaslt_projs: bool,
        /// `QWEN4_V17_TC` (default on): V17 tensor-core decode kernels when loaded.
        pub(in crate::gpu_engine) v17_tc: bool,
        /// `QWEN4_V17_TC_MIN_B` (default `5`): smallest `B` of the `m16n8k16` NVFP4 kernels.
        pub(in crate::gpu_engine) v17_tc_min_b: i32,
        /// `QWEN4_V18_TC` (default on): V18 tensor-core kernels when loaded.
        pub(in crate::gpu_engine) v18_tc: bool,
        /// `QWEN4_V18_LMHEAD_TC` (default off): V18 full-vocab TC lm_head when loaded.
        pub(in crate::gpu_engine) v18_lmhead_tc: bool,
        /// `QWEN4_V19` (default on): V19 target-decode and MoE-fusion kernels when loaded.
        pub(in crate::gpu_engine) v19: bool,
        /// `QWEN4_V19_GDN` (default off): V19 GDN 4-way when loaded.
        pub(in crate::gpu_engine) v19_gdn: bool,
        /// `QWEN4_V20` (default on): V20 kernels when loaded.
        pub(in crate::gpu_engine) v20: bool,
        /// `QWEN4_V20_ATTN_TC` (default on, off with `QWEN4_V20=0`): V20 TC full attention.
        pub(in crate::gpu_engine) v20_attn_tc: bool,
        /// `[1]` u32 V20 top-8 router arrival counter (zeroed once, self-resetting).
        pub(in crate::gpu_engine) router_done: u64,
        /// `[8, 8, HC_LOWRANK]` f32 split-K partials of the V18 `hc_down`.
        pub(in crate::gpu_engine) hc_low_partials: u64,
        /// `[16]` u32 V18 `hc_down` per-tile done counters (zeroed once, self-resetting).
        pub(in crate::gpu_engine) hc_down_done: u64,
        /// `QWEN4_V21_HC_FUSED` (default on, off with `QWEN4_V21=0`): V21 fused HC down + up_mix.
        pub(in crate::gpu_engine) v21_hc_fused: bool,
        /// `QWEN4_V21_DFLASH2` (default on, off with `QWEN4_V21=0`): V21 DFlash2 kernels.
        pub(in crate::gpu_engine) v21_dflash2: bool,
        /// `QWEN4_V21_DFLASH2_CONV` (default off): V21 fused conv_proj + grouped_conv.
        pub(in crate::gpu_engine) v21_dflash2_conv: bool,
        /// `[MAX_DECODE_BATCH, 256]` fp16 V21 fused HC low-rank activations.
        pub(in crate::gpu_engine) hc_low_fp16: u64,
        /// `[18]` u32 V21 fused HC arrival counters (zeroed once, self-resetting).
        pub(in crate::gpu_engine) hc_down_up_done: u64,
        /// SM-derived Stage-1 `lm_head` partial counts shared by every Stage-1 launch and its
        /// Stage-2 reduce.
        pub(in crate::gpu_engine) sm_grid: SmGridConfig,
        /// `QWEN4_W4A4_PREFILL_MIN_B`, `0` when off or any V26 W4A4 MoE kernel is missing.
        pub(in crate::gpu_engine) w4a4_prefill_min_b: usize,
        /// `QWEN4_V27_GDN_TC` with both V27 GDN kernels loaded.
        pub(in crate::gpu_engine) v27_gdn_tc: bool,
        /// V28 paths resolved at boot.
        pub(in crate::gpu_engine) v28: V28Switches,
        /// V29 paths resolved at boot.
        pub(in crate::gpu_engine) v29: V29Switches,
        /// V30 paths resolved at boot.
        pub(in crate::gpu_engine) v30: V30Switches,
        /// `QWEN4_V31_MOE_M64` (default on when V31 64-row-tile W4A4 MoE kernels loaded).
        pub(in crate::gpu_engine) v31_moe_m64: bool,
        /// `QWEN4_V31_MOE_W4A16` (default on when V31 register-direct W4A16 MoE kernels loaded).
        pub(in crate::gpu_engine) v31_moe_w4a16: bool,
        /// Per-layer QSA indexer state, set by the single-stream prefill layer loop only.
        pub(in crate::gpu_engine) qsa: Option<QsaLayerCtx<'a>>,
        /// Stage marks of the one profiled concurrent verify forward
        /// (`QWEN4_PROFILE_VERIFY_LAYERS=1`), `None` otherwise.
        pub(in crate::gpu_engine) layer_prof: Option<&'a VerifyLayerProfiler>,
        /// True when `engram_gather_dequant_dual_f32_fp16_v35_sm120` pre-emitted `s.ple_engram_fp16`,
        /// allowing `launch_ple_projections` to skip standalone `f32_to_fp16_vec`.
        pub(in crate::gpu_engine) ple_engram_fp16_ready: bool,
    }

    impl DenseCtx<'_> {
        pub(in crate::gpu_engine) fn v17_gate(&self) -> V17TcGate {
            V17TcGate {
                enabled: self.v17_tc,
                min_b: self.v17_tc_min_b,
            }
        }

        /// `QWEN4_V19` with the `QWEN4_V17_TC_MIN_B` batch window.
        pub(in crate::gpu_engine) fn v19_gate(&self) -> V17TcGate {
            V17TcGate {
                enabled: self.v19,
                min_b: self.v17_tc_min_b,
            }
        }

        /// [`v19_gdn_gate`]: `QWEN4_V19` and `QWEN4_V19_GDN` with the batch window.
        pub(in crate::gpu_engine) fn v19_gdn_gate(&self) -> V17TcGate {
            v19_gdn_gate(self.v19_gate(), self.v19_gdn)
        }
    }

    /// Per-layer device pointers of the continuous-batching slot pool.
    #[derive(Clone, Copy)]
    pub(in crate::gpu_engine) enum MultiSlotLayer {
        /// GDN layer: `[C]` device tables of per-slot SSM / conv state pointers + conv tickets.
        Gdn {
            ssm_ptr_table: u64,
            conv_ptr_table: u64,
            conv_tickets: u64,
        },
        /// Full-attention layer: this layer's 4 paged FP8 buffers + shared page tables.
        Attn {
            k_pages: u64,
            k_scales: u64,
            v_pages: u64,
            v_scales: u64,
            page_tables: u64,
            seq_lens: u64,
            max_pages_per_seq: i32,
        },
        /// GDN layer of a `C`-slot `K`-token speculative verify (V25): this layer's `[C]`
        /// conv-state / live-SSM / alt-SSM pointer tables and its conv / replay history slices.
        GdnVerify(GdnVerifyLayer),
        /// Full-attention layer of a `C`-slot `K`-token speculative verify (V25).
        AttnVerify(AttnVerifyLayer),
        /// Unified ragged mixed prefill + decode GDN layer: rows `0..decode_c` advance per-slot
        /// decode SSM/conv states via pointer tables, while rows `decode_c..B` advance the
        /// single-stream prefill SSM/conv state in the SAME 40-layer forward pass.
        MixedGdn {
            decode_c: i32,
            ssm_ptr_table: u64,
            conv_ptr_table: u64,
            conv_tickets: u64,
        },
        /// Unified ragged mixed prefill + decode full-attention layer: rows `0..decode_c` run
        /// paged FP8 decode attention, while rows `decode_c..B` run single-stream prefill
        /// attention in the SAME 40-layer forward pass.
        MixedAttn {
            decode_c: i32,
            k_pages: u64,
            k_scales: u64,
            v_pages: u64,
            v_scales: u64,
            page_tables: u64,
            seq_lens: u64,
            max_pages_per_seq: i32,
            /// Wave 9A-V25: optional `(base_seq_lens, splits, partial_out, partial_m, partial_l)`
            /// enabling 8:1 GQA-shared FP16 TC Split-K paged decode on `0..decode_c`!
            v25_decode: Option<(u64, u32, u64, u64, u64)>,
        },
        /// Batched short-prompt prefill GDN layer: each slice runs isolated conv1d + GDN core
        /// directly into its own slot's SSM & conv state while sharing all projections + MoE.
        BatchedPrefillGdn {
            decode_c: i32,
            ssm_ptr_table: u64,
            conv_ptr_table: u64,
            conv_tickets: u64,
            count: usize,
            slices: [BatchedPrefillGdnSlice; MAX_BATCHED_SHORT_PREFILL],
        },
        /// Batched short-prompt prefill full-attention layer: optional rows `0..decode_c` run
        /// multi-slot paged decode, then each short slice runs isolated causal attention `0..len_i`
        /// and copies its FP8 KV rows directly into its slot's KV pages.
        BatchedPrefillAttn {
            decode_c: i32,
            k_pages: u64,
            v_pages: u64,
            k_scales: u64,
            v_scales: u64,
            page_tables: u64,
            seq_lens: u64,
            max_pages_per_seq: i32,
            count: usize,
            slices: [BatchedPrefillAttnSlice; MAX_BATCHED_SHORT_PREFILL],
        },
    }

    #[derive(Clone, Copy, Default)]
    pub(in crate::gpu_engine) struct BatchedPrefillGdnSlice {
        pub(in crate::gpu_engine) row_offset: usize,
        pub(in crate::gpu_engine) len: usize,
        pub(in crate::gpu_engine) ssm_ptr: u64,
        pub(in crate::gpu_engine) conv_ptr: u64,
    }

    #[derive(Clone, Copy)]
    pub(in crate::gpu_engine) struct BatchedPrefillAttnSlice {
        pub(in crate::gpu_engine) row_offset: usize,
        pub(in crate::gpu_engine) len: usize,
        pub(in crate::gpu_engine) num_pages: usize,
        pub(in crate::gpu_engine) page_table: [u32; 32],
    }

    impl Default for BatchedPrefillAttnSlice {
        fn default() -> Self {
            Self {
                row_offset: 0,
                len: 0,
                num_pages: 0,
                page_table: [0; 32],
            }
        }
    }

    /// One GDN layer of the V25 multi-slot verify (see `gdn_verify_pingpong_multi_slot_v25_sm120`).
    #[derive(Clone, Copy)]
    pub(in crate::gpu_engine) struct GdnDeferredReplayPtrs {
        pub(in crate::gpu_engine) prev_replay_kv_table: u64,
        pub(in crate::gpu_engine) prev_replay_gb_table: u64,
        pub(in crate::gpu_engine) prev_adv: u64,
        pub(in crate::gpu_engine) out_replay_kv_table: u64,
        pub(in crate::gpu_engine) out_replay_gb_table: u64,
    }

    #[derive(Clone, Copy)]
    pub(in crate::gpu_engine) struct GdnVerifyLayer {
        /// `[C]` u64 -> each slot's `[8192, 3]` F32 conv state (read-only during the verify).
        pub(in crate::gpu_engine) conv_ptr_table: u64,
        /// `[C]` u64 -> each slot's live `[32, 128, 128]` BF16 SSM state (read-only).
        pub(in crate::gpu_engine) ssm_live_table: u64,
        /// `[C]` u64 -> each slot's alt SSM bank (receives the post-`K` state).
        pub(in crate::gpu_engine) ssm_alt_table: u64,
        /// `[C, K + 3, 8192]` F32 conv history of this layer.
        pub(in crate::gpu_engine) conv_hist: u64,
        /// `[C, max_log_steps, 48, 128]` BF16 / `[C, max_log_steps, 64]` F32 replay logs.
        pub(in crate::gpu_engine) replay_kv: u64,
        pub(in crate::gpu_engine) replay_gb: u64,
        /// Non-zero when `V34_GDN_VERIFY_DEFERRED_REPLAY` is active: per-row `[C]` u64 pointer
        /// tables to prev/out replay logs + `[C]` i32 `prev_adv` count.
        pub(in crate::gpu_engine) deferred: Option<GdnDeferredReplayPtrs>,
        /// `[C * 32]` u32 self-resetting arrival counters.
        pub(in crate::gpu_engine) head_done: u64,
        pub(in crate::gpu_engine) c: i32,
        pub(in crate::gpu_engine) k: i32,
        pub(in crate::gpu_engine) max_log_steps: i32,
    }

    /// One full-attention layer of the V25 multi-slot verify (see
    /// `full_attn_prep_mrope_kv_paged_verify_v25_sm120`).
    #[derive(Clone, Copy)]
    pub(in crate::gpu_engine) struct AttnVerifyLayer {
        pub(in crate::gpu_engine) k_pages: u64,
        pub(in crate::gpu_engine) k_scales: u64,
        pub(in crate::gpu_engine) v_pages: u64,
        pub(in crate::gpu_engine) v_scales: u64,
        /// `[C, max_pages_per_seq]` i32.
        pub(in crate::gpu_engine) page_tables: u64,
        /// `[C]` i32 KV rows BEFORE the `K` verify rows (the fed token's position).
        pub(in crate::gpu_engine) seq_lens: u64,
        pub(in crate::gpu_engine) max_pages_per_seq: i32,
        pub(in crate::gpu_engine) c: i32,
        pub(in crate::gpu_engine) k: i32,
        /// Split-KV partitions (`gridDim.y`); above `1` the attention writes `[C * K, 16, splits,
        /// 256]` F32 partials + `[C * K, 16, splits]` `m` / `l` and a merge kernel gates them.
        pub(in crate::gpu_engine) splits: u32,
        pub(in crate::gpu_engine) partial_out: u64,
        pub(in crate::gpu_engine) partial_m: u64,
        pub(in crate::gpu_engine) partial_l: u64,
    }

    pub(in crate::gpu_engine) struct ForwardStep<'a> {
        pub(in crate::gpu_engine) tokens: &'a [i32],
        pub(in crate::gpu_engine) pos_t: &'a [i32],
        pub(in crate::gpu_engine) pos_h: &'a [i32],
        pub(in crate::gpu_engine) pos_w: &'a [i32],
        pub(in crate::gpu_engine) mm_embeds_ptr: u64,
        pub(in crate::gpu_engine) mm_slots: Option<&'a [i32]>,
        pub(in crate::gpu_engine) engram_history: &'a [i32],
        pub(in crate::gpu_engine) engram_prefix_len: usize,
        pub(in crate::gpu_engine) start_pos: i32,
        pub(in crate::gpu_engine) lm_head_mode: LmHeadMode,
        pub(in crate::gpu_engine) record_ckpts: bool,
    }

    pub(in crate::gpu_engine) struct MtpBatchArgs<'a> {
        pub(in crate::gpu_engine) hc_src_ptr: u64,
        pub(in crate::gpu_engine) next_tokens: &'a [i32],
        pub(in crate::gpu_engine) pos_t: &'a [i32],
        pub(in crate::gpu_engine) pos_h: &'a [i32],
        pub(in crate::gpu_engine) pos_w: &'a [i32],
        pub(in crate::gpu_engine) kv_start_pos: i32,
        pub(in crate::gpu_engine) lm_head_mode: LmHeadMode,
    }

    pub(in crate::gpu_engine) struct MtpDraftRequest<'a> {
        pub(in crate::gpu_engine) hc_src_ptr: u64,
        pub(in crate::gpu_engine) sync_tokens: &'a [i32],
        pub(in crate::gpu_engine) kv_start_pos: i32,
        pub(in crate::gpu_engine) rope_start_pos: i32,
        pub(in crate::gpu_engine) num_drafts: usize,
        pub(in crate::gpu_engine) sampling: &'a SamplingParams,
        pub(in crate::gpu_engine) generated_tokens: &'a [i32],
        pub(in crate::gpu_engine) use_shortlist: bool,
        pub(in crate::gpu_engine) out_mode: DecodeOutputMode,
        pub(in crate::gpu_engine) req_seed: u64,
    }

    /// Multi-tool VRAM-resident `.q4state` payload for `< 0.1 ms` async GDDR7 DtoD cross-tool
    /// switching with zero `cuMemHostAlloc`, zero H2D transfer, and zero `backend.synchronize()`.
    pub(in crate::gpu_engine) struct VramToolState {
        pub(in crate::gpu_engine) payload_dev: DeviceBuffer,
    }

    /// V9 single-allocation pinned ring slot (`12 x 16 MiB = 192 MiB` contiguous `PinnedHostBuffer`)
    /// synchronized per-slot via `CudaEvent` and fed into 2 non-blocking copy-engine DMA streams.
    pub(in crate::gpu_engine) struct SyncedPinnedSlice {
        pub(in crate::gpu_engine) ring: Arc<PinnedHostBuffer>,
        pub(in crate::gpu_engine) offset: usize,
        pub(in crate::gpu_engine) len: usize,
        pub(in crate::gpu_engine) done_event: Arc<CudaEvent>,
        pub(in crate::gpu_engine) in_flight: Arc<AtomicBool>,
    }

    impl AsMut<[u8]> for SyncedPinnedSlice {
        fn as_mut(&mut self) -> &mut [u8] {
            if self.in_flight.swap(false, Ordering::AcqRel) {
                let _ = self.done_event.synchronize();
            }
            // SAFETY: Each `SyncedPinnedSlice` owns a strictly disjoint `[offset..offset+len)`
            // region inside `self.ring`, and `done_event.synchronize()` above ensures any prior
            // async DMA read on this slot has completed before returning `&mut [u8]`.
            unsafe {
                std::slice::from_raw_parts_mut(
                    self.ring.as_ptr().add(self.offset).cast_mut(),
                    self.len,
                )
            }
        }
    }

    /// Segmented executable CUDA Graph set for `B = 1` decode (BF16 KV / non-`_devpos` fallback).
    pub(in crate::gpu_engine) struct DecodeGraphSet {
        pub(in crate::gpu_engine) segments: Vec<CapturedGraph>,
        pub(in crate::gpu_engine) tail: CapturedGraph,
        /// Tail stopping after `launch_hc_mix` (no dense 248K `lm_head`) for `GpuStochasticTop32`.
        pub(in crate::gpu_engine) tail_no_lmhead: CapturedGraph,
    }

    /// Lazily-captured single unbroken 40-layer FP8 `_devpos` CUDA Graph variants (`LogitsOnly`,
    /// `GpuGreedyTop1`, and `GpuStochasticTop32`) for one `(ssm_bank, batch_size)` pair.
    #[derive(Default)]
    pub(in crate::gpu_engine) struct SingleGraphSlot {
        pub(in crate::gpu_engine) logits_only: Option<CapturedGraph>,
        pub(in crate::gpu_engine) greedy_top1: Option<CapturedGraph>,
        pub(in crate::gpu_engine) stochastic_top32: Option<CapturedGraph>,
    }

    /// Single unbroken 40-layer FP8 `_devpos` CUDA Graphs for `bank in 0..=1`, `B = 1..=8`:
    /// - `bank = 0`: `B >= 2` reads `ssm_pool_a` -> writes `ssm_pool_b`; `B = 1` updates `ssm_pool_a` in-place.
    /// - `bank = 1`: `B >= 2` reads `ssm_pool_b` -> writes `ssm_pool_a`; `B = 1` updates `ssm_pool_b` in-place.
    #[derive(Default)]
    pub(in crate::gpu_engine) struct SingleGraphDecodeSet {
        pub(in crate::gpu_engine) banks: [[SingleGraphSlot; MAX_DECODE_BATCH]; 2],
    }

    impl SingleGraphDecodeSet {
        pub(in crate::gpu_engine) fn get(
            &self,
            bank: usize,
            batch_size: usize,
            mode: DecodeOutputMode,
        ) -> Option<&CapturedGraph> {
            let slot = self.banks[bank & 1].get(batch_size.checked_sub(1)?)?;
            match mode {
                DecodeOutputMode::LogitsOnly => slot.logits_only.as_ref(),
                DecodeOutputMode::GpuGreedyTop1 => slot.greedy_top1.as_ref(),
                DecodeOutputMode::GpuStochasticTop32 => slot.stochastic_top32.as_ref(),
            }
        }

        pub(in crate::gpu_engine) fn set(
            &mut self,
            bank: usize,
            batch_size: usize,
            mode: DecodeOutputMode,
            graph: CapturedGraph,
        ) {
            let Some(slot) = batch_size
                .checked_sub(1)
                .and_then(|i| self.banks[bank & 1].get_mut(i))
            else {
                return;
            };
            match mode {
                DecodeOutputMode::LogitsOnly => slot.logits_only = Some(graph),
                DecodeOutputMode::GpuGreedyTop1 => slot.greedy_top1 = Some(graph),
                DecodeOutputMode::GpuStochasticTop32 => slot.stochastic_top32 = Some(graph),
            }
        }
    }

    /// V12 single-graph multi-step MTP cache (`mode in 0..4`, `draft_steps in 1..=4`, `sync_b in 1..=8`):
    /// executes `sync_b` + `k` MTP draft steps in ONE single `cuGraphLaunch` via `mtp_advance_ctrl_sm120`!
    pub(in crate::gpu_engine) struct MtpChainedGraphSet {
        pub(in crate::gpu_engine) slots: [[[Option<CapturedGraph>; MAX_DECODE_BATCH]; 4]; 4],
    }

    impl Default for MtpChainedGraphSet {
        fn default() -> Self {
            Self {
                slots: std::array::from_fn(|_| {
                    std::array::from_fn(|_| std::array::from_fn(|_| None))
                }),
            }
        }
    }

    impl MtpChainedGraphSet {
        #[inline]
        pub(in crate::gpu_engine) fn mode_idx(mode: MtpGraphMode) -> Option<usize> {
            match mode {
                MtpGraphMode::FullVocabGreedy => Some(0),
                MtpGraphMode::ShortlistGreedy => Some(1),
                MtpGraphMode::FullVocabStochastic => Some(2),
                MtpGraphMode::ShortlistStochastic => Some(3),
                MtpGraphMode::KvSyncOnly => None,
            }
        }

        pub(in crate::gpu_engine) fn get(
            &self,
            mode: MtpGraphMode,
            draft_steps: usize,
            sync_b: usize,
        ) -> Option<&CapturedGraph> {
            let m = Self::mode_idx(mode)?;
            let d = draft_steps.checked_sub(1)?;
            let s = sync_b.checked_sub(1)?;
            self.slots.get(m)?.get(d)?.get(s)?.as_ref()
        }

        pub(in crate::gpu_engine) fn set(
            &mut self,
            mode: MtpGraphMode,
            draft_steps: usize,
            sync_b: usize,
            graph: CapturedGraph,
        ) {
            let Some(m) = Self::mode_idx(mode) else {
                return;
            };
            let Some(d) = draft_steps.checked_sub(1) else {
                return;
            };
            let Some(s) = sync_b.checked_sub(1) else {
                return;
            };
            if let Some(slot) = self
                .slots
                .get_mut(m)
                .and_then(|dm| dm.get_mut(d))
                .and_then(|sm| sm.get_mut(s))
            {
                *slot = Some(graph);
            }
        }
    }

    pub(in crate::gpu_engine) fn extract_pos_embed_u16(bytes: &[u8]) -> Vec<u16> {
        let mut out = Vec::with_capacity(bytes.len() / 2);
        for chunk in bytes.chunks_exact(2) {
            out.push(u16::from_le_bytes([chunk[0], chunk[1]]));
        }
        out
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    pub(in crate::gpu_engine) enum MtpGraphMode {
        FullVocabGreedy,
        ShortlistGreedy,
        FullVocabStochastic,
        ShortlistStochastic,
        KvSyncOnly,
    }

    #[derive(Clone, Copy)]
    pub(in crate::gpu_engine) struct MtpStepCaptureSpec {
        pub(in crate::gpu_engine) sync_b: usize,
        pub(in crate::gpu_engine) tok_ptr: u64,
        pub(in crate::gpu_engine) use_dev_tok_from_ctrl: bool,
        pub(in crate::gpu_engine) pos_ptrs: (u64, u64, u64),
        pub(in crate::gpu_engine) kv_pos_ptr: u64,
        pub(in crate::gpu_engine) mode: MtpGraphMode,
        pub(in crate::gpu_engine) rng_substream: u32,
        pub(in crate::gpu_engine) out_id_ptr: u64,
    }

    /// Committed single-stream state at a yield: `kv_rows` KV rows written (prompt plus every
    /// generated token but the last, which is the next feed) at mRoPE position `rope_pos`.
    #[derive(Debug, Clone, Copy)]
    pub(in crate::gpu_engine) struct LiveSingleYield {
        pub(in crate::gpu_engine) kv_rows: usize,
        pub(in crate::gpu_engine) rope_pos: i32,
    }

    pub(in crate::gpu_engine) struct BgPrefillCursor {
        pub(in crate::gpu_engine) slot: usize,
        pub(in crate::gpu_engine) start: usize,
        pub(in crate::gpu_engine) prompt_len: usize,
        pub(in crate::gpu_engine) next_rope_pos: i32,
        pub(in crate::gpu_engine) prefix_reused_tokens: usize,
        pub(in crate::gpu_engine) session_cache_reused_tokens: usize,
        pub(in crate::gpu_engine) state_restore_ms: f64,
        pub(in crate::gpu_engine) prefill_breakdown: PrefillBreakdown,
        pub(in crate::gpu_engine) t_start: Instant,
        pub(in crate::gpu_engine) t_prefill_us: u64,
        pub(in crate::gpu_engine) need_dflash2_prefill: bool,
        pub(in crate::gpu_engine) static_prefix_split: Option<usize>,
        pub(in crate::gpu_engine) checkpoint_split: Option<usize>,
        pub(in crate::gpu_engine) req_seed: u64,
        pub(in crate::gpu_engine) gpu_rng_step: u32,
        pub(in crate::gpu_engine) mm_embeds_ptr: u64,
        pub(in crate::gpu_engine) mm_slots_all: Vec<i32>,
        pub(in crate::gpu_engine) _mm_pinned_guards: Vec<super::VisionDevBuf>,
        pub(in crate::gpu_engine) vision_policy: VisionCachePolicy,
        pub(in crate::gpu_engine) vision_keys: Vec<VramVisionKey>,
        pub(in crate::gpu_engine) vision_cache_hits: usize,
    }

    /// Piecewise prefill CUDA graph for a fixed chunk bucket (`128 / 256 / 512 / 1024`):
    /// captures Layer 0, each inter-attention segment (post-attn + 3 linear GDN layers +
    /// next pre-attn), and the final post-attn segment while leaving only the dynamic-`start_pos`
    /// full-attention cores and host Engram upload eager.
    pub(in crate::gpu_engine) struct PiecewisePrefillGraph {
        pub(in crate::gpu_engine) layer0: CapturedGraph,
        pub(in crate::gpu_engine) hc_after_l0: HcPingPongState,
        pub(in crate::gpu_engine) pieces: Vec<(CapturedGraph, HcPingPongState)>,
        pub(in crate::gpu_engine) final_post: Option<(CapturedGraph, HcPingPongState)>,
    }

    /// RAII guard restoring `CudaBackend::set_stream_override` on scope exit or early error return.
    pub(in crate::gpu_engine) struct StreamOverrideGuard {
        pub(in crate::gpu_engine) backend: Arc<CudaBackend>,
        pub(in crate::gpu_engine) prev: *mut c_void,
    }

    impl StreamOverrideGuard {
        pub(in crate::gpu_engine) fn new(backend: Arc<CudaBackend>, stream: *mut c_void) -> Self {
            let prev = backend.set_stream_override(stream);
            Self { backend, prev }
        }
    }

    impl Drop for StreamOverrideGuard {
        fn drop(&mut self) {
            let _ = self.backend.set_stream_override(self.prev);
        }
    }

    /// Per-request DFlash2 pacing, reset at the start of every speculative decode.
    pub(in crate::gpu_engine) struct Dflash2Pacing {
        pub(in crate::gpu_engine) adaptive: AdaptiveDflash2State,
        pub(in crate::gpu_engine) in_b4: bool,
        pub(in crate::gpu_engine) shortlist: Dflash2ShortlistGuard,
        /// The prompt ended with an open `<think>`.
        pub(in crate::gpu_engine) think_open_at_start: bool,
        /// The drafts now being verified came from the DFlash2 draft graph: how many of them
        /// are DFlash2's own rows (the rest are deterministic Dirac rows).
        pub(in crate::gpu_engine) round_pending: Option<usize>,
    }

    impl Dflash2Pacing {
        pub(in crate::gpu_engine) fn for_request(think_open_at_start: bool) -> Self {
            Self {
                adaptive: AdaptiveDflash2State::default(),
                in_b4: false,
                shortlist: Dflash2ShortlistGuard::new(true),
                think_open_at_start,
                round_pending: None,
            }
        }
    }

    /// Scoped VRAM vision key per image: the request's resolved tenant (see
    /// [`VisionCachePolicy::for_request`]) plus the image's raw SHA-256 (falling back to
    /// `content_hash` when the request carries no hashed image inputs).
    pub(in crate::gpu_engine) fn request_vision_keys(
        input: &GenerateInput,
        ext: &GenerateRequestExt,
        policy: &VisionCachePolicy,
    ) -> Vec<VramVisionKey> {
        let tenant = policy.tenant.as_deref();
        let refs = ext
            .vision_inputs
            .as_deref()
            .filter(|r| r.len() == input.images.len());
        input
            .images
            .iter()
            .enumerate()
            .map(|(i, img)| {
                let sha = refs.map(|r| r[i].sha256());
                vram_vision_key(tenant, sha.as_ref(), img.content_hash)
            })
            .collect()
    }

    /// VRAM (or zero-copy `HOST_NUMA` VMM on GB10) ring the V13 verify / MTP kernels stamp
    /// `%globaltimer` rounds into, plus the device address of `g_perence_trace_round`.
    pub(in crate::gpu_engine) struct GpuTraceRing {
        pub(in crate::gpu_engine) ring: UmaDeviceOrVmmBuffer,
        pub(in crate::gpu_engine) round_ptr: u64,
    }

    /// Binds `g_perence_trace_ring` / `g_perence_trace_mask` in `module` to a fresh 128 KiB ring.
    /// `None` when the cubin predates the V13 trace globals.
    pub(in crate::gpu_engine) fn bind_gpu_trace_ring(
        backend: &CudaBackend,
        module: &PtxModule,
        mem_ops: &CudaMemOps,
    ) -> Result<Option<GpuTraceRing>> {
        let (Ok((ring_sym, ring_sym_bytes)), Ok((mask_sym, mask_sym_bytes)), Ok((round_ptr, round_bytes))) = (
            module.get_global("g_perence_trace_ring"),
            module.get_global("g_perence_trace_mask"),
            module.get_global("g_perence_trace_round"),
        ) else {
            return Ok(None);
        };
        if ring_sym_bytes != 8 || mask_sym_bytes != 4 || round_bytes != 4 {
            bail!(
                "unexpected trace global sizes: ring={ring_sym_bytes}, mask={mask_sym_bytes}, round={round_bytes}"
            );
        }
        let ring = backend.alloc_uma_or_device_bytes(crate::telemetry::TRACE_RING_BYTES)?;
        let stream = backend.raw_stream();
        mem_ops.memset_zero_async(ring.device_ptr(), ring.bytes(), stream)?;
        mem_ops.memset_zero_async(round_ptr, 4, stream)?;
        let (ptr_bytes, mask_bytes) = trace_ring_bind_payload(ring.device_ptr());
        mem_ops.memcpy_htod_async(ring_sym, &ptr_bytes, stream)?;
        mem_ops.memcpy_htod_async(mask_sym, &mask_bytes, stream)?;
        // The two source arrays live on this stack frame: wait before they go away (boot only).
        backend.synchronize()?;
        Ok(Some(GpuTraceRing { ring, round_ptr }))
    }

    /// Sub-allocated view inside a single 2 MiB `HostNumaVmmBuffer` metadata slab on GB10, or an
    /// owned `DeviceBuffer` fallback on discrete GPUs. Packs all per-step Stage-A control tables
    /// into ONE 2 MiB TLB entry; updates are always stream-ordered via the 16-frame
    /// `ctrl_mapped` ring (`push_mapped_ctrl_slice`) so async prior-round `launch_spec_ingest`
    /// never races with host writes to `d_row_pos` / `d_row_slots`.
    pub(in crate::gpu_engine) struct UmaMetaSlot {
        pub(in crate::gpu_engine) _fallback: Option<DeviceBuffer>,
        pub(in crate::gpu_engine) ptr: u64,
        pub(in crate::gpu_engine) bytes: usize,
    }

    impl UmaMetaSlot {
        pub(in crate::gpu_engine) fn device_ptr(&self) -> u64 {
            self.ptr
        }

        pub(in crate::gpu_engine) fn bytes(&self) -> usize {
            self.bytes
        }
    }

    /// Continuous-batching state (up to 64 slots): the slot scheduler plus its paged FP8/BF16 KV pool and
    /// per-slot SSM/conv state, allocated only when [`LiveQwen4Engine::enable_concurrent_batching`]
    /// finds enough free VRAM.
    pub(in crate::gpu_engine) struct ConcurrentBatching {
        pub(in crate::gpu_engine) scheduler: ConcurrentScheduler,
        pub(in crate::gpu_engine) plan: SlotCapacityPlan,
        pub(in crate::gpu_engine) pool: ConcurrentGpuPool,
    }

    /// One captured `C`-slot forward (embedding, 40 layers, final HC mix). Every kernel reads the
    /// fixed-address token / position / page-table / pointer-table buffers. Without the V14.1
    /// multi-slot PLE kernel the Layer-1 PLE conv state pointers are kernel arguments, so
    /// `ple_states` records them.
    pub(in crate::gpu_engine) struct ConcurrentDecodeGraph {
        pub(in crate::gpu_engine) graph: CapturedGraph,
        pub(in crate::gpu_engine) ple_states: Vec<u64>,
        pub(in crate::gpu_engine) final_x_fp16: Option<u64>,
    }

    /// Runs `calibrate_globaltimer_v13_sm120` once and returns the smallest non-zero
    /// `%globaltimer` step in ns (the resolution of every V13 round stamp).
    pub(in crate::gpu_engine) fn calibrate_globaltimer(backend: &CudaBackend, calib: &CudaFunction) -> Result<f64> {
        let out = backend.alloc_device_bytes(16)?;
        let mut p_out = out.device_ptr();
        // SAFETY: Kernel arguments match `calibrate_globaltimer_v13_sm120` (1 arg, `u64[2]`).
        unsafe {
            let mut args: [*mut c_void; 1] = [(&mut p_out as *mut u64).cast()];
            calib.launch((1, 1, 1), (32, 1, 1), 0, backend.raw_stream(), &mut args)?;
        }
        backend.synchronize()?;
        let mut host = [0u8; 16];
        out.copy_to_host(&mut host)?;
        let mut min_delta = [0u8; 8];
        min_delta.copy_from_slice(&host[..8]);
        Ok(u64::from_le_bytes(min_delta) as f64)
    }

    pub(in crate::gpu_engine) fn time_gpu_loop<F>(backend: &CudaBackend, warmup: usize, iters: usize, mut f: F) -> Result<f64>
    where
        F: FnMut() -> Result<()>,
    {
        for _ in 0..warmup {
            f()?;
        }
        backend.synchronize()?;
        let t0 = Instant::now();
        for _ in 0..iters {
            f()?;
        }
        backend.synchronize()?;
        let us = t0.elapsed().as_secs_f64() * 1e6 / (iters as f64);
        Ok((us * 100.0).round() / 100.0)
    }

    pub(in crate::gpu_engine) fn comp_entry(per_launch_us: f64, count: usize) -> serde_json::Value {
        let total_us = ((per_launch_us * count as f64) * 100.0).round() / 100.0;
        serde_json::json!({
            "per_launch_us": per_launch_us,
            "count": count,
            "total_us": total_us,
        })
    }

    pub(in crate::gpu_engine) fn opt_comp_entry(per_launch_us: Option<f64>, count: usize) -> serde_json::Value {
        match per_launch_us {
            Some(us) => comp_entry(us, count),
            None => serde_json::Value::Null,
        }
    }

    pub(in crate::gpu_engine) struct SpecDraftPlanCtx<'a> {
        pub(in crate::gpu_engine) hc_src_ptr: u64,
        pub(in crate::gpu_engine) sync_tokens: &'a [i32],
        pub(in crate::gpu_engine) kv_start_pos: i32,
        pub(in crate::gpu_engine) rope_start_pos: i32,
        pub(in crate::gpu_engine) max_mtp_k: usize,
        pub(in crate::gpu_engine) max_total_drafts: usize,
        pub(in crate::gpu_engine) cur_tok: i32,
        pub(in crate::gpu_engine) suffix_matcher: &'a SuffixDraftMatcher,
        pub(in crate::gpu_engine) generated_tokens: &'a [i32],
        pub(in crate::gpu_engine) sampling: &'a SamplingParams,
        pub(in crate::gpu_engine) lookahead_planner: Option<&'a crate::tool_routing::JsonSchemaLookahead>,
        /// XML `<tool_call>` grammar drafter built from the request's `tools`.
        pub(in crate::gpu_engine) tool_grammar: Option<&'a crate::tool_routing::ToolCallGrammarDrafter>,
        pub(in crate::gpu_engine) lookahead_text: &'a str,
        pub(in crate::gpu_engine) use_gpu_mtp_verify: bool,
        pub(in crate::gpu_engine) use_mtp_shortlist: bool,
        pub(in crate::gpu_engine) out_mode: DecodeOutputMode,
        pub(in crate::gpu_engine) req_seed: u64,
        pub(in crate::gpu_engine) has_single_grammar: bool,
    }

    pub(in crate::gpu_engine) fn fresh_entropy_seed() -> u64 {
        static REQ_RNG_CTR: AtomicU64 = AtomicU64::new(1);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos() as u64);
        let ctr = REQ_RNG_CTR.fetch_add(1, Ordering::Relaxed);
        let mut x = nanos ^ ctr.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        x ^= x >> 30;
        x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x ^= x >> 27;
        x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^ (x >> 31)
    }

    pub(in crate::gpu_engine) fn extract_json_prefix(raw: &str) -> &str {
        if let Some(idx) = raw.rfind("</think>") {
            &raw[idx + "</think>".len()..]
        } else {
            raw
        }
    }

    impl LiveQwen4Engine {

        pub fn tokenizer(&self) -> &Arc<Qwen4Tokenizer> {
            &self.tokenizer
        }

        /// Installs a custom [`crate::extension::RequestExtension`] for domain-specific lookahead
        /// boilerplate and eager-drafting hooks.
        pub fn set_extension(&mut self, ext: Arc<dyn crate::extension::RequestExtension>) {
            self.extension = ext;
        }

        pub fn config(&self) -> &LiveEngineConfig {
            &self.config
        }

        pub fn hardware_profile(&self) -> &HardwareProfile {
            &self.hardware_profile
        }

        pub fn kv_cache_dtype(&self) -> KvCacheDType {
            self.kv_cache_dtype
        }

        pub fn vision_enabled(&self) -> bool {
            self.vision.is_some()
        }

        pub fn mtp_enabled(&self) -> bool {
            self.mtp.is_some()
        }

        pub fn ssd_engram_enabled(&self) -> bool {
            self.ssd_engram.is_some()
        }
    }
}
#[cfg(feature = "cuda")]
pub(super) mod cuda_reexports {
    pub(in crate::gpu_engine) use super::cuda_part::*;
}
