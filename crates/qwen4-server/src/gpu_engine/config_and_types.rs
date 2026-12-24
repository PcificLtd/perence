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

pub const MAX_DECODE_BATCH: usize = 8;
pub const MAX_VERIFY_DRAFTS: usize = MAX_DECODE_BATCH - 1;
pub const V9_LMHEAD_TOPK_PARTIALS: i32 = 170;
pub const V12_FULL_LMHEAD_TOPK_PARTIALS: i32 = 510;
pub const V9_LMHEAD_TOPK_BLOCK_THREADS: u32 = 256;
pub const V10_SHORTLIST_MAX_TOKENS: usize = crate::qwen4_tokenizer::EXTENDED_SHORTLIST_MAX_TOKENS;
pub const V9_DMA_RING_SLOTS: usize = 12;
pub const V9_DMA_RING_SLOT_BYTES: usize = 16 * 1024 * 1024;
#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) const DEFAULT_VRAM_TOOL_BANK_BYTES: usize = 512 * 1024 * 1024;

#[inline]
pub fn v9_router_shared_grid_x(n_sh: i32) -> u32 {
    128 + (n_sh.max(0) as u32).div_ceil(4)
}

#[inline]
pub fn v9_top8_shared_down_grid_x(_b: i32) -> u32 {
    170
}

#[inline]
pub fn v9_top8_shared_down_grid_x_for_sm(sm_count: usize) -> u32 {
    SmGridConfig::for_sm_count(sm_count).top8_shared_down_grid_x
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub struct SmGridConfig {
    pub sm_count: usize,
    pub full_lmhead_partials: i32,
    pub shortlist_v16_partials: i32,
    pub shortlist_v21_partials: i32,
    pub top8_shared_down_grid_x: u32,
}

impl SmGridConfig {
    pub fn for_sm_count(sm_count: usize) -> Self {
        let sm = sm_count.max(1);
        Self {
            sm_count,
            full_lmhead_partials: (2 * sm).clamp(1, 1024) as i32,
            shortlist_v16_partials: sm.clamp(1, 256) as i32,
            shortlist_v21_partials: (2 * sm).clamp(1, 1024) as i32,
            top8_shared_down_grid_x: sm.max(16) as u32,
        }
    }

    pub fn dflash2_shortlist_stage1_partials(&self, v21_shortlist: bool) -> i32 {
        if v21_shortlist {
            self.shortlist_v21_partials
        } else {
            self.shortlist_v16_partials
        }
    }
}

#[inline]
pub fn v10_ssm_dual_pool_total_bytes(num_linear_layers: usize, ssm_layer_bytes: usize) -> usize {
    2 * num_linear_layers * ssm_layer_bytes
}

#[inline]
pub fn v10_ssm_dual_bank_span(
    bank: usize,
    num_linear_layers: usize,
    ssm_layer_bytes: usize,
) -> (usize, usize) {
    let bank_bytes = num_linear_layers * ssm_layer_bytes;
    ((bank & 1) * bank_bytes, bank_bytes)
}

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
            .max(4096)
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SsmBankTransition {
    pub replay_steps: Option<usize>,
    pub next_bank: usize,
}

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

#[inline]
pub fn should_use_v9_moe_tc_prefill(use_sm120: bool, b: i32, has_kernels: bool) -> bool {
    use_sm120 && b > MAX_DECODE_BATCH as i32 && has_kernels
}

#[inline]
pub fn should_use_v9_gdn_conv_2d(use_sm120: bool, b: i32, has_kernels: bool) -> bool {
    use_sm120 && b >= 4 && has_kernels
}

#[inline]
pub fn should_use_v9_gdn_wy_prefill(
    use_sm120: bool,
    b: i32,
    has_ckpt: bool,
    has_kernels: bool,
) -> bool {
    use_sm120 && b >= 8 && !has_ckpt && has_kernels
}

#[inline]
pub fn should_use_v9_full_attn_tc_prefill(use_sm120: bool, b: i32, has_kernels: bool) -> bool {
    use_sm120 && b >= 8 && has_kernels
}

#[inline]
pub fn should_use_v9_ple_prefill(use_sm120: bool, b: i32, has_kernels: bool) -> bool {
    use_sm120 && b >= 4 && has_kernels
}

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
    pub dflash2_rounds: usize,
    pub dflash2_shortlist_rounds: usize,
    pub dflash2_full_rounds: usize,
    pub dflash2_draft_tokens: usize,
    pub dflash2_us: u64,
    pub batch_hist: [u32; MAX_DECODE_BATCH],
    pub prefill_breakdown: PrefillBreakdown,
}

impl DecodeStats {
    #[inline]
    pub fn record_verify_batch(&mut self, verify_b: usize) {
        if let Some(slot) = verify_b
            .checked_sub(1)
            .and_then(|i| self.batch_hist.get_mut(i))
        {
            *slot = slot.saturating_add(1);
        }
    }

    pub fn format_header_value(&self) -> String {
        let avg_emit = if self.decode_rounds > 0 {
            self.total_emitted as f64 / self.decode_rounds as f64
        } else {
            0.0
        };
        let h = &self.batch_hist;
        let pf = &self.prefill_breakdown;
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

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize)]
pub struct V11KernelsLoaded {
    pub small_n_b4: bool,
    pub lmhead_topk_b4: bool,
}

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
    pub dflash2_fp8: bool,
    pub cublaslt_min_b: i32,
    pub cublaslt_projs: bool,
    pub dflash2_loaded: bool,
    pub dflash2_load_ms: f64,
    pub dflash2_prepare_ms: f64,
    pub dflash2_fp8_cache_hit: bool,
    pub fs_probe: String,
    pub globaltimer_resolution_ns: Option<f64>,
    pub l2_pin_error: Option<String>,
}

impl BootStats {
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

#[derive(Debug, Clone)]
pub struct LiveEngineConfig {
    pub checkpoint_dir: PathBuf,
    pub cache_image: Option<PathBuf>,
    pub cubin_path: PathBuf,
    pub cubin_path_explicit: bool,
    pub precision: String,
    pub load_mode: String,
    pub enable_mtp: bool,
    pub mtp_steps: usize,
    pub enable_ssd_engram: bool,
    pub enable_vision: bool,
    pub max_seq_len: usize,
    pub max_image_pixels: u64,
    pub kv_cache_dtype: Option<KvCacheDType>,
    pub nvfp4_lm_head: bool,
    pub skip_checksum: bool,
    pub use_cuda_graphs: Option<bool>,
    pub state_dir: Option<PathBuf>,
    pub max_prefill_chunk: Option<usize>,
    pub enable_json_lookahead: bool,
    pub swizzle_nvfp4_scales: bool,
    pub dflash2_dir: Option<PathBuf>,
    pub max_seq_len_auto: bool,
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

#[inline]
pub fn should_use_v34_paged_verify_pack4(k_rows: i32, has_kernel: bool) -> bool {
    has_kernel && k_rows >= 8
}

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
    pub fn resolve_runtime_settings(&self, profile: &HardwareProfile) -> ResolvedEngineSettings {
        let mode = FlatLoadMode::parse_mode(&self.load_mode).unwrap_or(FlatLoadMode::Auto);
        #[cfg(target_os = "linux")]
        let mode = if mode == FlatLoadMode::Auto
            && !profile.unified_memory
            && profile.sm_count >= qwen4_core::RTX5090_SM_COUNT
            && let Some(path) = self.cache_image.as_deref()
            && qwen4_weights::flat_image::probe_flat_filesystem(path).mode != FlatLoadMode::Network
            && qwen4_weights::flat_image::flat_image_is_mostly_cached(path)
        {
            FlatLoadMode::Warm
        } else {
            mode
        };
        let mut flat_stream_options = FlatStreamOptions::for_mode(mode, !self.skip_checksum);
        if mode == FlatLoadMode::Warm && !profile.unified_memory {
            let readers = std::thread::available_parallelism().map_or(1, usize::from).min(8);
            flat_stream_options.threads = readers;
            flat_stream_options.chunk_bytes = match readers {
                1..=5 => V9_DMA_RING_SLOT_BYTES,
                6..=7 => 2 * 1024 * 1024,
                _ => 1024 * 1024,
            };
        }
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

pub fn kv_layer_data_and_scale_bytes(seq_len: usize, kv_dtype: KvCacheDType) -> (usize, usize) {
    let data_bytes = seq_len * 512 * kv_dtype.bytes_per_element();
    let scale_bytes = match kv_dtype {
        KvCacheDType::BF16 => 0,
        KvCacheDType::FP8E4M3 => seq_len * 2 * 4,
    };
    (data_bytes, scale_bytes)
}

pub fn kv_layer_snapshot_bytes(seq_len: usize, kv_dtype: KvCacheDType) -> usize {
    let (data, scales) = kv_layer_data_and_scale_bytes(seq_len, kv_dtype);
    data + scales
}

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

pub fn should_alloc_recurrent_ckpt_bank(mtp_loaded: bool, dflash2_enabled: bool) -> bool {
    mtp_loaded || dflash2_enabled
}

#[derive(Debug, Clone)]
pub struct GenerateInput {
    pub prompt_tokens: Vec<i32>,
    pub pos_t: Vec<i32>,
    pub pos_h: Vec<i32>,
    pub pos_w: Vec<i32>,
    pub images: Vec<PreprocessedImage>,
    pub sampling: SamplingParams,
    pub max_tokens: usize,
    pub tool_hint: Option<RequestToolHint>,
    pub json_lookahead: Option<JsonSchemaLookahead>,
    pub json_schema: Option<std::sync::Arc<crate::json_grammar::SchemaNode>>,
}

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
    pub reasoning_tokens: usize,
    pub vision_cache_hits: usize,
    pub session_cache_reused_tokens: usize,
    pub queue_wait_us: u64,
    pub turn_trace: Option<std::sync::Arc<crate::telemetry::TurnTrace>>,
    pub host_rounds: Vec<crate::telemetry::HostRoundRec>,
}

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

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize)]
pub struct V14KernelsLoaded {
    pub moe_down_shared_reduce: bool,
    pub small_n_k8192_b8: bool,
    pub moe_down_shared_gated_reduce: bool,
    pub ple_engram_multi_slot: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HcNormDownKernel {
    V13Batched,
    B1,
    Unfused,
}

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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum V13MoePath {
    ExpertMajor,
    L2StagedDownReduce,
    Legacy,
}

pub fn parse_moe_expert_major_env(raw: Option<&str>) -> Option<bool> {
    match raw?.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "on" => Some(true),
        "0" | "false" | "off" => Some(false),
        _ => None,
    }
}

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

pub const V13_SHARED_DOWN_MAX_TILE_ROWS: i32 = 1024;

pub fn v13_shared_down_tile_rows(total_rows: i32) -> Vec<(i32, i32)> {
    if total_rows < 2 {
        return Vec::new();
    }
    (0..total_rows)
        .step_by(V13_SHARED_DOWN_MAX_TILE_ROWS as usize)
        .map(|row0| (row0, (total_rows - row0).min(V13_SHARED_DOWN_MAX_TILE_ROWS)))
        .collect()
}

pub fn should_use_v13_shared_down_prefill(use_sm120: bool, m: i32, k: i32, has: bool) -> bool {
    use_sm120 && has && m >= 2 && k > 0 && k % 512 == 0
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrewarmTask {
    StateBankUpload,
    CublasLtPlans,
    QsaGraphs,
    StochasticGraph(usize),
    GreedyGraph(usize),
    MtpGraphs(usize),
    VitPlans,
    ConcurrentBucket(usize),
}

pub fn prewarm_plan() -> Vec<PrewarmTask> {
    const FIRST: [usize; 2] = [1, 4];
    let rest = || (1..=MAX_DECODE_BATCH).filter(|b| !FIRST.contains(b));
    let mut plan = vec![
        PrewarmTask::StateBankUpload,
        PrewarmTask::CublasLtPlans,
        PrewarmTask::QsaGraphs,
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

pub const PREFILL_READY_PREWARM_TASKS: usize = 3;

pub const CRITICAL_PREWARM_TASKS: usize = 5;

pub const TARGET_CONCURRENT_KV_PAGES: usize = 20_000;
pub const CONCURRENT_VRAM_HEADROOM_BYTES: usize = 1536 * 1024 * 1024;
pub const MIN_KV_PAGES_PER_SLOT: usize = 64;

pub const HIGH_VRAM_THRESHOLD_BYTES: usize = 48 * 1024 * 1024 * 1024;
pub const HIGH_VRAM_DEFAULT_MAX_SEQ_LEN: usize = 131_072;
pub const HIGH_VRAM_DEFAULT_CONCURRENT_SLOTS: usize =
    qwen4_cache::paged_slot_pool::MAX_CONCURRENT_SLOTS;
pub const HIGH_VRAM_TARGET_CONCURRENT_KV_PAGES: usize = 49_152;
pub const MID_VRAM_THRESHOLD_BYTES: usize = 28 * 1024 * 1024 * 1024;
pub const MID_VRAM_DEFAULT_CONCURRENT_SLOTS: usize = 32;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VramCapacityDefaults {
    pub max_seq_len: usize,
    pub max_concurrent_slots: usize,
    pub target_concurrent_kv_pages: usize,
}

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

pub fn target_concurrent_kv_pages_for_ctx(total_vram_bytes: usize, max_seq_len: usize) -> usize {
    let base = vram_capacity_defaults(total_vram_bytes).target_concurrent_kv_pages;
    if total_vram_bytes >= HIGH_VRAM_THRESHOLD_BYTES && max_seq_len > 524_288 {
        let req_pages = max_seq_len.div_ceil(qwen4_cache::paged_slot_pool::KV_PAGE_TOKENS);
        base.max(req_pages.saturating_add(4_096))
    } else {
        base
    }
}

pub const DISCRETE_LARGE_VRAM_PREFILL_CHUNK: usize = 2048;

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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlotCapacityPlan {
    pub slots: usize,
    pub kv_pages: usize,
    pub kv_bytes: usize,
    pub ssm_slot_bytes: usize,
    pub ssm_bytes: usize,
}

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

pub fn resolve_bg_prefill_chunk(
    active_decode_slots: usize,
    base_chunk: usize,
    env_override: Option<usize>,
) -> usize {
    resolve_active_prefill_chunk(active_decode_slots, base_chunk, false, env_override)
}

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

pub const MAX_CONCURRENT_DECODE_GRAPHS: usize = 64;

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

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) mod cuda_memcpy2d_abi {
    pub const CU_MEMORYTYPE_HOST: u32 = 1;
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BatchPath {
    Single,
    MultiSlot,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ThinkingBudgetTracker {
    pub(in crate::gpu_engine) think_open: i32,
    pub(in crate::gpu_engine) think_close: i32,
    pub(in crate::gpu_engine) soft: Option<usize>,
    pub(in crate::gpu_engine) hard: Option<usize>,
    pub(in crate::gpu_engine) in_think: bool,
    pub(in crate::gpu_engine) reasoning_tokens: usize,
    pub(in crate::gpu_engine) synced: usize,
}

#[derive(Debug, Clone, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct HibernateStats {
    pub persisted_states: usize,
    pub skipped_states: usize,
    pub failed_states: usize,
    pub elapsed_ms: f64,
}

pub fn hibernate_tool_id_for_tenant(tenant_id: Option<&str>) -> String {
    match tenant_id.map(str::trim).filter(|s| !s.is_empty()) {
        Some(t) => format!("ws_t_{:016x}", qwen4_cache::fnv1a64_bytes(t.as_bytes())),
        None => "ws_shared".to_string(),
    }
}

pub fn hibernate_release_for_tokens(tokens: &[i32]) -> String {
    format!(
        "{:016x}_{}",
        qwen4_cache::state_snapshot::fnv1a64_tokens(tokens),
        tokens.len()
    )
}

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

pub fn hibernate_static_cache_to_bank(
    cache: &StaticPrefixStateCache<std::sync::Arc<qwen4_cache::state_snapshot::FrozenToolState>>,
    bank: &mut qwen4_cache::state_snapshot::ToolStateBank,
    now: std::time::Instant,
) -> HibernateStats {
    let t0 = std::time::Instant::now();
    let mut stats = HibernateStats::default();
    for (tenant_id, tokens, state) in cache.iter_unexpired_shared(now) {
        if tokens.is_empty() || !state.header().has_payload_checksum() {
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

#[derive(Debug, Clone, Default)]
pub struct WsPrefillEngineRequest<'a> {
    pub tokens: &'a [i32],
    pub session_id: Option<&'a str>,
    pub tenant_id: Option<&'a str>,
    pub run_id: Option<&'a str>,
    pub run_generation: qwen4_cache::RunGeneration,
    pub contract: Option<&'a str>,
    pub cache_key: Option<&'a str>,
    pub no_store: bool,
    pub ttl_secs: u64,
    pub cache_snapshot: bool,
}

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
    pub(in crate::gpu_engine) weights_fingerprint: u64,
}

pub const PRO6000_SM_LADDER_COMPUTE_SMS: [u32; 8] = [16, 32, 48, 64, 80, 96, 112, 128];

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

#[derive(Debug, Clone)]
pub struct DeferredGdnReplayTracker {
    pub(in crate::gpu_engine) pending_adv: Vec<i32>,
    pub(in crate::gpu_engine) pending_bank: Vec<u8>,
}

pub fn should_use_v34_moe_m16(enabled: bool, b: i32, has_kernels: bool) -> bool {
    enabled && has_kernels && (9..=511).contains(&b)
}

pub fn v34_moe_m16_grid(sm_count: usize, _b: i32) -> u32 {
    (sm_count.max(1) * 4) as u32
}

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

pub fn should_use_paged_multi_slot_out16(use_sm120: bool) -> bool {
    use_sm120
}

pub const GDN_L2_SUBTILE_MAX_B: usize = 2048;

pub fn clamp_gdn_l2_subtile_max_b(n: usize) -> usize {
    n.clamp(512, 10240)
}

pub fn resolve_gdn_l2_subtile_max_b() -> usize {
    std::env::var("QWEN4_GDN_L2_SUBTILE_MAX_B")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .map(clamp_gdn_l2_subtile_max_b)
        .unwrap_or(GDN_L2_SUBTILE_MAX_B)
}

pub fn v27_gdn_workspace_chunks16_with_cap(max_b: usize, subtile_max_b: usize) -> usize {
    max_b.min(subtile_max_b.max(V27_GDN_CHUNK)).div_ceil(V27_GDN_CHUNK).max(1)
}

pub fn v27_gdn_workspace_chunks16(max_b: usize) -> usize {
    v27_gdn_workspace_chunks16_with_cap(max_b, GDN_L2_SUBTILE_MAX_B)
}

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

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn decode_graph_splitkv_splits(b: i32) -> i32 {
    match b {
        ..=2 => 8,
        3..=4 => 4,
        _ => 2,
    }
}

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
    let has_min_p = sampling.min_p.is_finite() && sampling.min_p > 0.0;
    let has_top_p = sampling.top_p.is_finite() && sampling.top_p > 0.0 && sampling.top_p < 1.0;
    if has_min_p && has_top_p {
        return false;
    }
    (1..=32).contains(&sampling.top_k)
        || (sampling.top_k == 0 && sampling.temperature <= 0.4 + 1e-6)
}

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

#[cfg(any(feature = "cuda", test))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(in crate::gpu_engine) enum DecodeOutputMode {
    LogitsOnly,
    GpuGreedyTop1,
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

#[cfg(any(feature = "cuda", test))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::gpu_engine) enum DecodeGraphMode {
    SingleGraphFp8 {
        batch_size: usize,
        include_gpu_argmax: bool,
    },
    SegmentedBf16B1,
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

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn should_enable_pdl(profile: &HardwareProfile) -> bool {
    profile.target_arch == "sm_120a"
}

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn nvfp4_prefill_act_tensor_scale(weight_tensor_scale: f32) -> Option<(f32, f32)> {
    const SAFE_ACT_TENSOR_SCALE: f32 = 0.0625;
    if !weight_tensor_scale.is_finite() || weight_tensor_scale <= 0.0 {
        return None;
    }
    let combined_alpha = weight_tensor_scale * SAFE_ACT_TENSOR_SCALE;
    if !combined_alpha.is_finite() || combined_alpha <= 0.0 {
        return None;
    }
    Some((SAFE_ACT_TENSOR_SCALE, combined_alpha))
}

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

#[cfg(any(feature = "cuda", test))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::gpu_engine) enum Nvfp4Fp16xKernel {
    LmHeadB1,
    SmallNB1,
    SmallNBatched,
    B1,
    B2,
    B3,
    B4Exact,
    B4,
    B5,
    B6,
    B8Exact,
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
    DirectStreamingB1,
    DirectL2Batched,
    GroupedFp16x,
    GroupedPrefill,
}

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

#[cfg(any(feature = "cuda", test))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::gpu_engine) struct HcPingPongState {
    pub(in crate::gpu_engine) slot: HcBufSlot,
    pub(in crate::gpu_engine) next_norm_down_done: bool,
    pub(in crate::gpu_engine) v21_down_pending: bool,
    pub(in crate::gpu_engine) streams: HcBufSlot,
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

    pub(in crate::gpu_engine) fn consume_hc_mix(&mut self) -> bool {
        let already_done = self.next_norm_down_done;
        self.next_norm_down_done = false;
        already_done
    }

    pub(in crate::gpu_engine) fn advance_fused_inject_norm_down(&mut self) {
        self.slot = self.slot.flipped();
        self.next_norm_down_done = true;
    }

    pub(in crate::gpu_engine) fn advance_inject_norm_defer_down_v21(&mut self) {
        self.advance_fused_inject_norm_down();
        self.v21_down_pending = true;
    }

    pub(in crate::gpu_engine) fn take_v21_down_pending(&mut self) -> bool {
        std::mem::take(&mut self.v21_down_pending)
    }
}

pub fn parse_default_on_env(raw: Option<&str>) -> bool {
    !raw.map(str::trim)
        .is_some_and(|v| v == "0" || v.eq_ignore_ascii_case("false") || v.eq_ignore_ascii_case("off"))
}

pub fn parse_default_off_env(raw: Option<&str>) -> bool {
    raw.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "on"))
}

#[cfg(any(feature = "cuda", test))]
pub(crate) type VramVisionKey = (Option<String>, [u8; 32]);

#[cfg(any(feature = "cuda", test))]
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
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct VisionRunClaim {
    pub run_id: Option<String>,
    pub expires_at: std::time::Instant,
}
pub const V16_MOE_DOWN_BF16_SLOT: &str = "moe_nvfp4_down_reduce_bf16slot_v16_sm120";
pub const V32_MOE_DOWN_BF16_SLOT: &str = "moe_nvfp4_down_reduce_bf16slot_v32_sm120";
pub const V32_MOE_DOWN_ATOMIC: &str = "moe_nvfp4_down_atomic_v32_sm120";
pub const V33_QUANTIZE_FP16: &str = "nvfp4_quantize_rows_fp16_v33_sm120";
pub const V33_HC_UP_MIX_WIDE: &str = "fused_hc_up_mix_nvfp4_wide_v33_sm120";
pub const V33_MOE_GATE_UP: &str = "moe_nvfp4_gate_up_swiglu_v33_sm120";
pub const V16_MOE_REDUCE_BF16_SLOT: &str = "moe_reduce_8slots_shared_bf16_v16_sm120";

pub fn v33_lmhead_v_blocks(b: usize, b_max: usize, unified_memory: bool) -> usize {
    v33_lmhead_v_blocks_for_sm(b, b_max, unified_memory, if unified_memory { 48 } else { 32 })
}

pub fn v33_lmhead_v_blocks_for_sm(
    b: usize,
    b_max: usize,
    unified_memory: bool,
    sm_count: usize,
) -> usize {
    let cap_slots = b_max.max(384).saturating_mul(V29_LMHEAD_V_BLOCKS);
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

pub const V16_KERNEL_ABI: [(&str, usize); 4] = [
    (V16_DFLASH2_GEMV_FP8_B8, 8),
    (V16_SHORTLIST_LMHEAD_TOPK_B8, 11),
    (V16_MOE_DOWN_BF16_SLOT, 10),
    (V16_MOE_REDUCE_BF16_SLOT, 5),
];

pub fn v16_moe_down_bf16slot_launch(b: i32) -> LaunchDims {
    ((256, (8 * b.max(1) as u32).min(128), 1), (256, 1, 1))
}

pub fn v32_moe_down_bf16slot_launch(b: i32) -> LaunchDims {
    ((32, (8 * b.max(1) as u32).min(128), 1), (256, 1, 1))
}

pub fn v16_moe_reduce_bf16slot_launch(b: i32) -> LaunchDims {
    ((8, b.max(1) as u32, 1), (256, 1, 1))
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize)]
pub struct V16KernelsLoaded {
    pub dflash2_fp8_gemv: bool,
    pub shortlist_lmhead_b8: bool,
    pub moe_bf16_slot: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Wave6bKnobs {
    pub dflash2_sync_mtp: bool,
    pub dflash2_fp8: bool,
    pub dflash2_shortlist: bool,
    pub v16_moe_bf16_slot: bool,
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

pub fn quantize_rows_fp8_e4m3(w_bf16: &[u8], n: usize, k: usize) -> (Vec<u8>, Vec<f32>) {
    let mut q = vec![0u8; n * k];
    let mut scales = vec![0f32; n];
    quantize_rows_fp8_e4m3_into(w_bf16, k, &mut q, &mut scales);
    (q, scales)
}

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

pub fn should_use_v17_top8_shared_down(tc: V17TcGate, use_sm120: bool, b: i32, has_kernel: bool) -> bool {
    tc.batch_ok(b) && use_sm120 && has_kernel
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize)]
pub struct V17KernelsLoaded {
    pub tc_gemv_b8: bool,
    pub gdn_4way_conv_tc_b8: bool,
    pub qkv_3way_tc_b8: bool,
    pub hc_down_k8192_b8: bool,
    pub dflash2_gemv_fp8_tc_b8: bool,
    pub top8_shared_down: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Wave7bKnobs {
    pub v17_tc: bool,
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Wave8bKnobs {
    pub v17_tc_min_b: i32,
    pub v18_tc: bool,
    pub v18_lmhead_tc: bool,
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

pub const V18_KERNEL_ABI: [(&str, usize); 7] = [
    (V18_HC_DOWN_SPLITK, 9),
    (V18_HC_UP_MIX_TC_B8, 8),
    (V18_ROUTER_SHARED_GU_TC_B8, 16),
    (V18_TOP8_SHARED_DOWN, 10),
    (V18_DFLASH2_GEMV_BF16_TC_B8, 7),
    (V18_LMHEAD_TOPK_TC_B8, 10),
    (V18_SHORTLIST_LMHEAD_TOPK_TC_B8, 11),
];

pub(in crate::gpu_engine) const V18_HC_DOWN_SPLITS: u32 = 8;
pub const V18_HC_LOW_PARTIALS_BYTES: usize =
    V18_HC_DOWN_SPLITS as usize * MAX_DECODE_BATCH * qwen4_core::HC_LOWRANK * 4;
pub const V18_HC_DOWN_DONE_BYTES: usize = 16 * 4;

pub fn v18_hc_down_splitk_launch(n: usize) -> LaunchDims {
    (((n as u32).div_ceil(V17_TC_ROWS_PER_BLOCK), V18_HC_DOWN_SPLITS, 1), (128, 1, 1))
}

pub fn v18_hc_up_mix_launch() -> LaunchDims {
    ((128, 1, 1), (128, 1, 1))
}

pub fn v18_router_shared_gu_launch(n_sh: usize) -> LaunchDims {
    ((16 + (n_sh as u32).div_ceil(V17_TC_ROWS_PER_BLOCK) + 1, 1, 1), (128, 1, 1))
}

pub fn v18_router_shared_gu_splitk_launch(n_sh: usize, single_block: bool) -> LaunchDims {
    let (grid, block) = v18_router_shared_gu_launch(n_sh);
    if single_block {
        (grid, (512, 1, 1))
    } else {
        ((grid.0 * 4, 1, 1), block)
    }
}

pub fn v18_top8_shared_down_launch(b: usize) -> LaunchDims {
    ((b as u32 + 128, 1, 1), (128, 1, 1))
}

pub fn v18_lmhead_topk_launch() -> LaunchDims {
    ((V12_FULL_LMHEAD_TOPK_PARTIALS as u32, 1, 1), (128, 1, 1))
}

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

pub fn should_use_v18_hc_up_mix(v18_tc: bool, use_sm120: bool, b: i32, min_b: i32, has_kernel: bool) -> bool {
    V17TcGate { enabled: v18_tc, min_b }.batch_ok(b) && use_sm120 && has_kernel
}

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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Wave9bKnobs {
    pub v19: bool,
    pub dflash2_nvfp4: bool,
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

pub const V19_KERNEL_ABI: [(&str, usize); 6] = [
    (V19_MOE_DOWN_ATOMIC, 10),
    (V19_GDN_4WAY_CONV_TC_B8, 24),
    (V19_LMHEAD_TOPK_FAST, 10),
    (V19_DFLASH2_GEMV_NVFP4_TC_B8, 9),
    (V19_DFLASH2_GATE_UP_SWIGLU_NVFP4_TC_B8, 11),
    (V19_DFLASH2_CONV_RMSNORM, 11),
];

pub fn v19_moe_down_atomic_launch(b: usize) -> LaunchDims {
    ((128, (8 * b as u32).min(128), 1), (256, 1, 1))
}

pub fn v19_gdn_4way_tc_launch(n_qkv: usize, n_z: usize, n_a: usize, n_b: usize) -> LaunchDims {
    let tiles: u32 = [n_qkv, n_z, n_a, n_b]
        .iter()
        .map(|&n| (n as u32).div_ceil(V17_TC_ROWS_PER_BLOCK))
        .sum();
    ((tiles, 1, 1), (128, 1, 1))
}

pub fn v19_lmhead_topk_fast_launch() -> LaunchDims {
    ((V12_FULL_LMHEAD_TOPK_PARTIALS as u32, 1, 1), (256, 1, 1))
}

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

pub fn v19_gdn_gate(v19: V17TcGate, v19_gdn: bool) -> V17TcGate {
    V17TcGate {
        enabled: v19.enabled && v19_gdn,
        min_b: v19.min_b,
    }
}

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

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize)]
pub struct V19KernelsLoaded {
    pub moe_down_atomic: bool,
    pub gdn_4way_conv_tc_b8: bool,
    pub lmhead_topk_fast: bool,
    pub dflash2_gemv_nvfp4_tc_b8: bool,
    pub dflash2_gate_up_swiglu_nvfp4_tc_b8: bool,
    pub dflash2_conv_rmsnorm: bool,
}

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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Wave10bKnobs {
    pub v20: bool,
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

pub const V20_KERNEL_ABI: [(&str, usize); 2] = [
    (V20_TOP8_GROUPS_SHARED_DOWN, 15),
    (V20_FULL_ATTN_DECODE_FP8_TC_B8, 13),
];

pub const V20_FULL_ATTN_TC_SPLITS: i32 = 16;

pub fn v20_top8_groups_shared_down_launch(b: usize) -> LaunchDims {
    ((b as u32 + 128, 1, 1), (128, 1, 1))
}

pub fn v20_full_attn_tc_launch(b: usize, num_splits: i32) -> LaunchDims {
    ((2, num_splits as u32, (b as u32).div_ceil(2)), (128, 1, 1))
}

pub fn v20_full_attn_tc_splits(_b: i32) -> i32 {
    V20_FULL_ATTN_TC_SPLITS
}

pub const LONG_CTX_SINGLE_STREAM_GQA_MIN_POS: usize = 32_768;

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

pub fn long_ctx_gqa_shared_decode_splits(b: i32) -> i32 {
    match b {
        ..=2 => 64,
        3..=4 => 32,
        _ => V20_FULL_ATTN_TC_SPLITS,
    }
}

pub fn should_use_v20_full_attn_tc(
    v20_attn_tc: bool,
    v17_tc_gate: V17TcGate,
    use_sm120: bool,
    b: i32,
    has_kernel: bool,
) -> bool {
    v20_attn_tc && v17_tc_gate.batch_ok(b) && use_sm120 && has_kernel
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MoePairTop8 {
    V20ParallelRouter,
}

pub fn select_moe_pair_top8(v20: bool, has_v20_top8: bool) -> Option<MoePairTop8> {
    (v20 && has_v20_top8).then_some(MoePairTop8::V20ParallelRouter)
}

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

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize)]
pub struct V20KernelsLoaded {
    pub top8_groups_shared_down: bool,
    pub full_attn_decode_fp8_tc_b8: bool,
}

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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Wave11bKnobs {
    pub v21: bool,
    pub v21_hc_fused: bool,
    pub v21_dflash2: bool,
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

pub const V21_KERNEL_ABI: [(&str, usize); 4] = [
    (V21_HC_DOWN_UP_MIX_TC_B8, 15),
    (V21_DFLASH2_ATTN_SLIDING_BF16_TC_B8, 10),
    (V21_SHORTLIST_LMHEAD_TOPK_FAST, 11),
    (V21_DFLASH2_CONV_PROJ_GROUPED_CONV, 11),
];
pub const V21_HC_LOW_FP16_BYTES: usize = MAX_DECODE_BATCH * qwen4_core::HC_LOWRANK * 2;
pub const V21_HC_DOWN_UP_DONE_BYTES: usize = 18 * 4;

pub fn v21_hc_down_up_mix_launch() -> LaunchDims {
    ((64, 1, 1), (128, 1, 1))
}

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

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize)]
pub struct V21KernelsLoaded {
    pub hc_down_up_mix_tc_b8: bool,
    pub dflash2_attn_sliding_bf16_tc_b8: bool,
    pub shortlist_lmhead_topk_fast: bool,
    pub dflash2_conv_proj_grouped_conv: bool,
}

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

pub const V25_KERNEL_ABI: [(&str, usize); 12] = [
    ("dflash2_embed_multi_slot_v25_sm120", 6),
    ("dflash2_gemm_fp8_tc_batched_v25_sm120", 8),
    ("dflash2_gemm_bf16_tc_batched_v25_sm120", 7),
    ("dflash2_qk_norm_rope_multi_slot_v25_sm120", 15),
    ("dflash2_candidate_selector_walk_multi_slot_v25_sm120", 17),
    ("dflash2_gather_tail_rows_v25_sm120", 5),
    ("gdn_conv1d_silu_multi_slot_verify_v25_sm120", 7),
    ("gdn_conv_rollback_all30_multi_slot_v25_sm120", 7),
    ("full_attn_prep_mrope_kv_paged_verify_v25_sm120", 20),
    ("full_attn_paged_fp8_verify_tc_v25_sm120", 17),
    ("ple_engram_layer1_verify_multi_slot_v25_sm120", 12),
    ("ple_conv_rollback_multi_slot_v25_sm120", 6),
];

pub fn v25_profile_fields(loaded: &[bool; V25_KERNEL_ABI.len()]) -> serde_json::Value {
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

pub const V26_KERNEL_ABI: [(&str, usize); 5] = [
    ("nvfp4_quantize_rows_v26_sm120", 7),
    ("moe_plan_tiles_v26_sm120", 2),
    ("moe_nvfp4_w4a4_gate_up_swiglu_tc_v26_sm120", 14),
    ("moe_nvfp4_w4a4_down_tc_v26_sm120", 12),
    ("full_attn_paged_fp8_qsa_sparse_verify_v26_sm120", 16),
];

pub const V26_NVFP4_QUANTIZE_ROWS: usize = 0;
pub const V26_MOE_PLAN_TILES: usize = 1;
pub const V26_MOE_W4A4_GATE_UP: usize = 2;
pub const V26_MOE_W4A4_DOWN: usize = 3;
pub const V26_QSA_SPARSE_VERIFY: usize = 4;

pub const V34_KERNEL_ABI: [(&str, usize); 10] = [
    ("full_attn_paged_fp8_qsa_sparse_verify_splitk_v34_sm120", 20),
    ("full_attn_paged_fp8_verify_tc_pack4_v34_sm120", 17),
    ("moe_group_and_plan_tiles_v34_sm120", 7),
    ("moe_w4a4_tma_gate_up_swiglu_quant_v34_sm120", 20),
    ("moe_w4a4_tma_down_reduce_v34_sm120", 12),
    ("full_attn_flash_fp8_m16n8k32_gqa8_prefill_v34_sm120", 9),
    ("gdn_verify_deferred_replay_v34_sm120", 20),
    ("dflash2_gemm_fp8_m16n8k32_v34_sm120", 8),
    ("dflash2_gate_up_swiglu_fp8_v34_sm120", 7),
    ("dflash2_attn_sliding_1x_qkt_v34_sm120", 14),
];

pub const V34_QSA_SPARSE_VERIFY_SPLITK: usize = 0;
pub const V34_PAGED_VERIFY_PACK4: usize = 1;
pub const V34_MOE_GROUP_AND_PLAN: usize = 2;
pub const V34_MOE_TMA_GATE_UP_QUANT: usize = 3;
pub const V34_MOE_TMA_DOWN_REDUCE: usize = 4;
pub const V34_FULL_ATTN_FLASH_FP8_GQA8_PREFILL: usize = 5;
pub const V34_GDN_VERIFY_DEFERRED_REPLAY: usize = 6;

pub const fn wide_l2_moe_down_use_1strip(b: i32, l2_cache_bytes: usize) -> bool {
    if l2_cache_bytes >= 128 * 1024 * 1024 {
        b <= 10240
    } else {
        b <= 4096
    }
}

pub const fn v34_moe_down_strips(b: i32, l2_cache_bytes: usize, two_widths: bool) -> u32 {
    if two_widths && b >= 8192 {
        4
    } else if wide_l2_moe_down_use_1strip(b, l2_cache_bytes) && (!two_widths || b <= 5120) {
        1
    } else {
        2
    }
}

pub fn v34_tma_moe_grid(sm_count: usize, _b: i32) -> u32 {
    let sm = sm_count.max(1);
    let max_ctas = sm * 4;
    (sm * 3).min(max_ctas).max(48.min(max_ctas)) as u32
}

pub fn v34_tma_moe_gate_up_grid(sm_count: usize, _b: i32) -> u32 {
    (sm_count.max(1) * 2) as u32
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum V34MoeTiles {
    M16,
    M16GateM64Down,
    M64,
}

pub fn v34_moe_tiles(
    b: i32,
    (m16, has_m16): (bool, bool),
    (m64, has_m64): (bool, bool),
    two_widths: bool,
) -> Option<V34MoeTiles> {
    if two_widths && m16 && has_m16 && m64 && has_m64 && (448..=1024).contains(&b) {
        Some(V34MoeTiles::M16GateM64Down)
    } else if should_use_v34_moe_m16(m16, b, has_m16) {
        Some(V34MoeTiles::M16)
    } else if should_use_v31_moe_m64(m64, b, has_m64) {
        Some(V34MoeTiles::M64)
    } else {
        None
    }
}

pub const V27_KERNEL_ABI: [(&str, usize); 1] = [
    ("gdn_prefill_tc_chunk16_prep_v27_sm120", 12),
];

pub const V27_GDN_PREP: usize = 0;

pub const V28_KERNEL_ABI: [(&str, usize); 2] = [
    ("nvfp4_gemm_bf16_tc_v28_sm120", 8),
    ("gdn_prefill_tc_chunk16_recur_v28_sm120", 12),
];

pub const V28_SHARED_DOWN_BF16_TC: usize = 0;
pub const V28_GDN_RECUR: usize = 1;

pub const DEFAULT_W4A4_PREFILL_MIN_B: usize = 1024;
pub const V27_LMHEAD_V_BLOCKS: usize = CONCURRENT_SPEC_LMHEAD_BLOCKS;
pub const V27_GDN_TC_MIN_B: i32 = 64;
pub const V27_GDN_CHUNK: usize = 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Wave3cKnobs {
    pub w4a4_prefill_min_b: Option<usize>,
    pub qsa_sparse: bool,
    pub qsa_multimodal: bool,
    pub qsa_max_seq_len: Option<usize>,
    pub qsa_prefill_min_len: Option<usize>,
    pub min_restore_tokens: Option<usize>,
    pub v27_fused_lmhead: bool,
    pub v27_gdn_tc: bool,
    pub v28_shared_down: bool,
    pub v28_w4a16_moe: bool,
    pub v28_gdn: bool,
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

pub const W4A4_WIDE_GPU_MIN_SMS: usize = 120;
pub const W4A4_WIDE_GPU_MIN_B: usize = 512;

pub const W4A4_UMA_GB10_MIN_B: usize = 9;

pub fn resolve_w4a4_prefill_min_b(env: Option<usize>, use_sm120: bool, sm_count: usize) -> usize {
    env.unwrap_or(if use_sm120 && sm_count >= W4A4_WIDE_GPU_MIN_SMS {
        W4A4_WIDE_GPU_MIN_B
    } else {
        DEFAULT_W4A4_PREFILL_MIN_B
    })
}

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

pub fn should_use_w4a4_prefill_moe(b: i32, min_b: usize, loaded: bool) -> bool {
    loaded && min_b > 0 && b >= 0 && b as usize >= min_b
}

pub fn rtx5090_expert_groups(rows: u32) -> u32 {
    256 + rows.div_ceil(4)
}

pub fn use_rtx5090_grouped_fp16(b: i32, min_b: usize, sm_count: usize) -> bool {
    sm_count >= qwen4_core::RTX5090_SM_COUNT && b > 8 && !should_use_w4a4_prefill_moe(b, min_b, true)
}

pub fn should_use_v27_fused_lmhead(enabled: bool, kernels_loaded: bool, lm_head_nvfp4: bool) -> bool {
    enabled && kernels_loaded && lm_head_nvfp4
}

pub fn should_use_v27_gdn_tc(b: i32, enabled: bool, recording_verify: bool) -> bool {
    enabled && !recording_verify && b >= V27_GDN_TC_MIN_B
}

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

pub fn should_use_prefill_warp_moe_router(use_sm120: bool, b: i32, loaded: bool) -> bool {
    use_sm120 && loaded && b >= 9
}

pub const DEFAULT_GB10_MIN_RESTORE_TOKENS: usize = 256;

pub fn should_use_v34_bf16_hc_prefill(use_sm120: bool, b: i32, loaded: bool) -> bool {
    use_sm120 && loaded && b >= 32
}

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

pub fn should_skip_layer0_next_hc(ple_active: bool, enter_bf16_hc_after_l0: bool) -> bool {
    ple_active || enter_bf16_hc_after_l0
}

pub fn should_exit_bf16_hc_before_final(bf16_prefill_active: bool) -> bool {
    bf16_prefill_active
}

pub fn hc_mix_bf16_quant_launch_dims(b: i32, quant_b_gemm: Option<i32>) -> (u32, i32) {
    match quant_b_gemm {
        Some(b_gemm) => {
            let m_scales_padded = (b_gemm.max(b) as usize).div_ceil(128) * 128;
            (m_scales_padded as u32, b_gemm)
        }
        None => (b as u32, b),
    }
}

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

pub fn hc_mix_multi_should_skip_f32_out(
    multi_kernel_loaded: bool,
    all_consumers_use_bf16_or_nvfp4: bool,
) -> bool {
    multi_kernel_loaded && all_consumers_use_bf16_or_nvfp4
}

pub fn should_reuse_hc_nvfp4_for_moe_routed(
    bf16_prefill: bool,
    multi_kernel_loaded: bool,
    w4a4_tma_moe_active: bool,
    prequant_ready: bool,
) -> bool {
    bf16_prefill && multi_kernel_loaded && w4a4_tma_moe_active && prequant_ready
}

pub fn should_use_hc_bf16_for_moe_router(
    b: i32,
    has_cublas: bool,
    router_weight_is_bf16: bool,
    x_bf16_ready: bool,
) -> bool {
    b >= 8 && has_cublas && router_weight_is_bf16 && x_bf16_ready
}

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

pub fn hc_silu_div4_quant_launch_dims(b: i32, b_gemm: i32) -> (u32, i32) {
    let rows_padded = (b_gemm.max(b) as usize).div_ceil(128) * 128;
    ((rows_padded / 4) as u32, b_gemm)
}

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

pub const PREFILL_PROGRESS_CHECK_INTERVAL: usize = 10;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrefillProgressAction {
    None,
    Record,
    SyncAndRecord,
    Cancel,
}

pub fn prefill_progress_action(
    layer_idx: usize,
    in_flight_intervals: usize,
    prev_ready: bool,
    cancelled: bool,
) -> PrefillProgressAction {
    if cancelled {
        return PrefillProgressAction::Cancel;
    }
    if layer_idx == 0 || !layer_idx.is_multiple_of(PREFILL_PROGRESS_CHECK_INTERVAL) {
        return PrefillProgressAction::None;
    }
    if in_flight_intervals == 0 || prev_ready {
        PrefillProgressAction::Record
    } else if in_flight_intervals >= 2 {
        PrefillProgressAction::SyncAndRecord
    } else {
        PrefillProgressAction::None
    }
}

pub fn should_use_id_only_greedy_readback(
    profile: &HardwareProfile,
    env_override: Option<&str>,
    compile_feature_v51: bool,
) -> bool {
    if let Some(raw) = env_override {
        match raw.trim().to_ascii_lowercase().as_str() {
            "0" | "false" | "off" | "no" => return false,
            "1" | "true" | "on" | "yes" => return true,
            _ => {}
        }
    }
    compile_feature_v51 || (!profile.unified_memory && profile.sm_count >= 180)
}

pub fn prefill_cancelled(
    stop: Option<&std::sync::Arc<std::sync::atomic::AtomicBool>>,
) -> bool {
    stop.is_some_and(|s| s.load(std::sync::atomic::Ordering::Relaxed))
}

pub fn should_continue_after_single_stream_k0_step(
    generated_len: usize,
    max_tokens: usize,
    cur_pos: usize,
    max_seq_len: usize,
) -> bool {
    generated_len < max_tokens && cur_pos < max_seq_len
}

#[cfg(any(test, feature = "cuda"))]
pub(in crate::gpu_engine) fn resolve_gdn_slots<F>(
    lookup: impl Fn(&'static str) -> Option<F>,
    bf16: bool,
) -> Option<(F, u32)> {
    let (paired, legacy) = if bf16 {
        ("gdn_decode_slots_pair_bf16_pro6000_sm120a", "gdn_decode_multi_slot_bf16io_v34_sm120")
    } else {
        ("gdn_decode_slots_pair_pro6000_sm120a", "gdn_decode_multi_slot_v13_sm120")
    };
    lookup(paired).map(|f| (f, 4)).or_else(|| lookup(legacy).map(|f| (f, 8)))
}

#[cfg(any(test, feature = "cuda"))]
pub(in crate::gpu_engine) fn resolve_gdn_conv_f32<F>(
    lookup: impl Fn(&'static str) -> Option<F>,
) -> Option<(F, Option<F>)> {
    lookup("gdn_conv_f32_pro6000_sm120a")
        .map(|f| (f, None))
        .or_else(|| {
            let conv = lookup("gdn_conv1d_silu_prefill_2d_sm120")?;
            let update = lookup("gdn_conv1d_update_state_sm120")?;
            Some((conv, Some(update)))
        })
}

#[cfg(any(test, feature = "cuda"))]
pub(in crate::gpu_engine) fn gdn_conv_f32_grid(rows: i32, separate_update: bool) -> (u32, u32, u32) {
    if separate_update {
        (32, rows as u32, 1)
    } else {
        gdn_conv1d_bf16_io_grid(rows)
    }
}

pub fn gdn_conv1d_bf16_io_grid(b: i32) -> (u32, u32, u32) {
    (32, (b.max(1) as u32).div_ceil(8), 1)
}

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

pub fn should_use_v34_full_attn_bf16_nvfp4_prefill(
    use_sm120: bool,
    b: i32,
    single_stream: bool,
    fp8_kv: bool,
    kernels_loaded: bool,
) -> bool {
    use_sm120 && b >= 128 && single_stream && fp8_kv && kernels_loaded
}

pub fn full_attn_flash_nvfp4_grid_y(b: i32, b_gemm: i32) -> u32 {
    let rows_padded = (b.max(b_gemm).max(1) as u32).div_ceil(128) * 128;
    rows_padded / 2
}

pub fn fused_hc_up_mix_bf16_grid(b: i32, b_gemm: i32) -> (u32, u32, u32) {
    let rows_padded = (b.max(b_gemm).max(1) as usize).div_ceil(128) * 128;
    (32, (rows_padded / 64) as u32, 1)
}

pub fn fused_hc_up_mix_bf16_wide_grid(b: i32, _b_gemm: i32) -> (u32, u32, u32) {
    (32, (b.max(1) as usize).div_ceil(16) as u32, 1)
}

pub fn should_use_wide_hc_up_mix_v36(b: i32, sm_count: usize, unified_memory: bool) -> bool {
    !unified_memory && sm_count >= W4A4_WIDE_GPU_MIN_SMS && (4..=512).contains(&b)
}

pub fn should_use_v34_fused_hc_up_mix(use_sm120: bool, b: i32, loaded: bool) -> bool {
    use_sm120 && loaded && b >= 64
}

pub fn should_use_v34_mixed_gdn_bf16_deep(
    use_sm120: bool,
    total_b: i32,
    p_rows: i32,
    has_gdn_bf16_decode: bool,
    has_v34_gdn_bf16_prefill: bool,
) -> bool {
    use_sm120 && total_b >= 128 && p_rows >= 16 && has_gdn_bf16_decode && has_v34_gdn_bf16_prefill
}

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

#[cfg(any(test, feature = "cuda"))]
pub(in crate::gpu_engine) fn can_fuse_gdn_conv32(
    sm_count: usize,
    tiles: &[(usize, usize)],
    max_chunks16: usize,
) -> bool {
    !tiles.is_empty() && tiles.iter().all(|&(_, n)| {
        should_use_gdn_chunk32_v36(true, sm_count, n, max_chunks16, true)
    })
}

pub fn gdn_prep_chunk32_grid(num_chunks32: i32) -> (u32, u32, u32) {
    (num_chunks32.max(1) as u32, 16, 1)
}

pub fn gdn_recur_2warp_splitk_chunk32_dims() -> LaunchDims {
    ((16, 32, 1), (64, 1, 1))
}

#[cfg(any(test, feature = "cuda"))]
pub(in crate::gpu_engine) fn resolve_qsa_selectors<F>(
    lookup: impl Fn(&'static str) -> Option<F>,
) -> Option<[F; 2]> {
    Some([
        lookup("qsa_select_ordered_128_pro6000_sm120a")?,
        lookup("qsa_select_ordered_512_pro6000_sm120a")?,
    ])
}

#[cfg(any(test, feature = "cuda"))]
pub(in crate::gpu_engine) fn resolve_qsa_scorers<F>(
    lookup: impl Fn(&'static str) -> Option<F>,
) -> (bool, Option<F>, Option<F>) {
    match (
        lookup("qsa_indexer_score_topk_tc_fp8_split_v35_sm120"),
        lookup("qsa_indexer_score_topk_tc_fp8_bm32_1pass_split_v36_sm120"),
    ) {
        (Some(a), Some(b)) => (true, Some(a), Some(b)),
        _ => (
            false,
            lookup("qsa_indexer_score_topk_tc_fp8_v35_sm120"),
            lookup("qsa_indexer_score_topk_tc_fp8_bm32_1pass_v36_sm120"),
        ),
    }
}

#[cfg(any(test, feature = "cuda"))]
pub(in crate::gpu_engine) fn resolve_wy_prep<F>(
    lookup: impl Fn(&'static str) -> Option<F>,
) -> Option<(F, u32)> {
    lookup("gdn_wy_prep_wide_pro6000_sm120a")
        .map(|f| (f, 256))
        .or_else(|| lookup("gdn_prefill_wy_chunk64_prep_sm120").map(|f| (f, 128)))
}

#[cfg(any(test, feature = "cuda"))]
pub(in crate::gpu_engine) fn resolve_gdn_recur32<F>(
    lookup: impl Fn(&'static str) -> Option<F>,
) -> Option<(F, LaunchDims)> {
    lookup("gdn_recur_quad_chunk32_pro6000_sm120a")
        .map(|f| (f, ((4, 32, 1), (256, 1, 1))))
        .or_else(|| {
            lookup("gdn_recur_2warp_splitk_chunk32_bf16ws_v36_sm120")
                .map(|f| (f, gdn_recur_2warp_splitk_chunk32_dims()))
        })
}

pub const fn ecu_spec_gate_has_grammar(_active_c: usize, has_grammar: bool, _in_thinking: bool) -> bool {
    has_grammar
}

pub fn gdn_bf16_ws_bytes(b: usize) -> usize {
    let chunks = b.div_ceil(V27_GDN_CHUNK);
    chunks * (16 * 16 * 128 * 2 + 16 * 16 * 128 * 2 + 32 * 16 * 4 + 32 * 16 * 16 * 2 + 32 * 16 * 16 * 2)
}

pub fn gdn_recur_bf16ws_dims_for_sm(_sm_count: usize) -> LaunchDims {
    gdn_recur_2warp_bf16ws_dims()
}

pub fn gdn_recur_2warp_bf16ws_dims() -> LaunchDims {
    ((8, 32, 1), (64, 1, 1))
}

pub fn gdn_prep_bf16ws_grid(num_chunks: i32) -> (u32, u32, u32) {
    (num_chunks.max(1) as u32, 16, 1)
}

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

pub fn v26_prefill_scratch_bytes(max_b: usize) -> usize {
    let rows = |n: usize, k: usize| n * (k / 2 + k / 16 + 4);
    rows(max_b, qwen4_core::HIDDEN_SIZE) + rows(max_b * 8, 512) + 257 * 4
}

pub fn v27_gdn_workspace_bytes(max_b: usize) -> usize {
    let chunks = max_b.div_ceil(V27_GDN_CHUNK);
    chunks * (2 * 16 * 16 * 128 + 32 * 16 + 2 * 32 * 16 * 16) * 4
}

pub const V28_MOE_TILE_ROWS: usize = 16;
pub const V28_GDN_RECUR_DIMS: LaunchDims = ((32, 4, 1), (128, 1, 1));

pub fn v28_gdn_recur_dims(sm_count: usize) -> LaunchDims {
    if sm_count <= qwen4_core::GB10_SM_COUNT {
        ((32, 3, 1), (128, 1, 1))
    } else {
        V28_GDN_RECUR_DIMS
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct V28Switches {
    pub shared_down: bool,
    pub w4a16_moe: bool,
    pub gdn: bool,
}

impl V28Switches {
    pub fn resolve(
        knobs: &Wave3cKnobs,
        loaded: [bool; V28_KERNEL_ABI.len()],
        use_sm120: bool,
        _moe_helpers_loaded: bool,
    ) -> Self {
        let all = |idx: &[usize]| use_sm120 && idx.iter().all(|&i| loaded[i]);
        Self {
            shared_down: knobs.v28_shared_down && all(&[V28_SHARED_DOWN_BF16_TC]),
            w4a16_moe: false,
            gdn: knobs.v28_gdn && all(&[V28_GDN_RECUR]),
        }
    }
}

pub fn should_use_v28_shared_down(enabled: bool, m: i32, n: i32, k: i32) -> bool {
    enabled && m >= 2 && n > 0 && n % 16 == 0 && k > 0 && k % 64 == 0
}

pub fn v28_moe_max_tiles(b: usize) -> usize {
    let rows = 8 * b;
    (rows + (V28_MOE_TILE_ROWS - 1) * rows.min(qwen4_core::NUM_EXPERTS)).div_ceil(V28_MOE_TILE_ROWS)
}

pub fn v28_moe_tile_scratch_bytes(max_b: usize) -> usize {
    (3 * v28_moe_max_tiles(max_b) + 1) * 4
}

pub fn should_use_v28_w4a16_moe(enabled: bool, b: i32, tile_capacity: usize) -> bool {
    enabled && b > MAX_DECODE_BATCH as i32 && v28_moe_max_tiles(b as usize) <= tile_capacity
}

pub fn should_use_v28_gdn(enabled: bool, has_gdn_norm: bool, b: i32) -> bool {
    enabled && has_gdn_norm && b >= V27_GDN_TC_MIN_B
}

pub const V29_KERNEL_ABI: [(&str, usize); 4] = [
    ("shared_gate_bf16_dot_v29_sm120", 5),
    ("fused_hc_inject_rmsnorm_wide_v29_sm120", 9),
    ("lmhead_topk_stoch_reduce_verify_multi_slot_v29_sm120", 18),
    ("dflash2_shortlist_lmhead_dynlen_v29_sm120", 11),
];

pub const V29_SHARED_GATE_DOT: usize = 0;
pub const V29_HC_INJECT_WIDE: usize = 1;
pub const V29_STOCH_VERIFY: usize = 2;

pub const V29_LMHEAD_V_BLOCKS: usize = 32;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct V29Switches {
    pub shared_gate: bool,
    pub hc_inject_wide: bool,
    pub hc_up_mix_wide: bool,
    pub lmhead: bool,
    pub verify: bool,
    pub dflash2_dynlen: bool,
}

impl V29Switches {
    pub fn resolve(
        get: impl Fn(&str) -> Option<String>,
        loaded: [bool; V29_KERNEL_ABI.len()],
        use_sm120: bool,
        has_v33_hc_up_mix: bool,
    ) -> Self {
        let master = parse_default_on_env(get("QWEN4_V29").as_deref());
        let on = |key: &str, idx: usize| {
            master && use_sm120 && loaded[idx] && parse_default_on_env(get(key).as_deref())
        };
        let verify = on("QWEN4_V29_VERIFY", V29_STOCH_VERIFY);
        Self {
            shared_gate: on("QWEN4_V29_SHARED_GATE", V29_SHARED_GATE_DOT),
            hc_inject_wide: on("QWEN4_V29_HC_INJECT", V29_HC_INJECT_WIDE),
            hc_up_mix_wide: master
                && use_sm120
                && has_v33_hc_up_mix
                && parse_default_on_env(get("QWEN4_V29_HC_UP_MIX").as_deref()),
            lmhead: false,
            verify,
            dflash2_dynlen: on("QWEN4_V29_DFLASH2_DYNLEN", V29_DFLASH2_SHORTLIST_DYNLEN),
        }
    }
}

pub const V30_KERNEL_ABI: [(&str, usize); 3] = [
    ("full_attn_decode_fp8_batched4_v30_sm120", 13),
    ("lmhead_nvfp4_topk_b16_v30_sm120", 10),
    ("lmhead_nvfp4_w4a4_topk32_v30_sm120", 11),
];

pub fn v30_profile_fields(
    loaded: &[bool; V30_KERNEL_ABI.len()],
    qsa_multimodal: bool,
) -> serde_json::Value {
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

pub const V30_FULL_ATTN_BATCHED4: usize = 0;
pub const V30_LMHEAD_TOPK_B16: usize = 1;
pub const V30_LMHEAD_W4A4_TOPK32: usize = 2;
pub const V30_GDN_RECUR_2WARP_DIMS: LaunchDims = ((32, 8, 1), (64, 1, 1));

pub fn v30_lmhead_dims(b: usize, nvb: usize) -> LaunchDims {
    ((nvb.max(1) as u32, (b.max(1) as u32).div_ceil(64), 1), (128, 1, 1))
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct V30Switches {
    pub moe_m16: bool,
    pub gdn_2warp: bool,
    pub lmhead: bool,
}

impl V30Switches {
    pub fn resolve(
        get: impl Fn(&str) -> Option<String>,
        loaded: [bool; V30_KERNEL_ABI.len()],
        v34_moe_m16_loaded: bool,
        use_sm120: bool,
    ) -> Self {
        Self::resolve_for_hardware(get, loaded, v34_moe_m16_loaded, use_sm120, false)
    }

    pub fn resolve_for_hardware(
        get: impl Fn(&str) -> Option<String>,
        loaded: [bool; V30_KERNEL_ABI.len()],
        v34_moe_m16_loaded: bool,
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
            moe_m16: on("QWEN4_V30_MOE_M16") && v34_moe_m16_loaded,
            gdn_2warp: false,
            lmhead: lmhead_on && loaded[V30_LMHEAD_W4A4_TOPK32],
        }
    }
}

pub const V31_KERNEL_ABI: [(&str, usize); 1] = [
    ("lmhead_nvfp4_w4a4_topk32_masked_v31_sm120", 13),
];

pub const V31_LMHEAD_MASKED: usize = 0;

pub fn v31_profile_fields(
    loaded: &[bool; V31_KERNEL_ABI.len()],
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

pub fn should_use_v31_moe_m64(enabled: bool, b: i32, loaded: bool) -> bool {
    enabled && loaded && b >= 512
}

pub fn should_use_v30_moe_m16(enabled: bool, b: i32, tile_capacity: usize) -> bool {
    enabled && b > 0 && v28_moe_max_tiles(b as usize) <= tile_capacity
}

pub const CONCURRENT_VERIFY_MAX_SPLITS: usize = 4;

pub fn choose_paged_verify_splits(max_kv_len: usize, env: Option<&str>) -> usize {
    choose_paged_verify_splits_for_sm(max_kv_len, 48, env)
}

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

pub fn concurrent_kv_initial_resident_bytes(elastic_kv_layer_bytes: usize) -> usize {
    let target = if elastic_kv_layer_bytes >= 256 * 1024 * 1024 {
        64 * 1024 * 1024
    } else {
        8 * 1024 * 1024
    };
    target.min(elastic_kv_layer_bytes)
}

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

pub fn concurrent_verify_splits_fit(layout: &ConcurrentSpecLayout, splits: usize) -> bool {
    verify_split_partials_fit(layout.b_max, layout.splitkv_out, layout.splitkv_ml, splits)
}

pub fn verify_split_partials_fit(b_max: usize, out_bytes: usize, ml_bytes: usize, splits: usize) -> bool {
    let rows = b_max * 16 * splits;
    out_bytes >= rows * 256 * 4 && ml_bytes >= rows * 4
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Wave7Profile {
    pub v30: V30Switches,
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

pub fn v29_profile_fields(
    loaded: &[bool; V29_KERNEL_ABI.len()],
    enabled: &V29Switches,
    draft_graph_hits: u64,
) -> serde_json::Value {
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

pub fn should_use_v29_shared_gate(enabled: bool, b: i32, n: i32, k: i32) -> bool {
    enabled && b >= 2 && n == 1 && k > 0 && k % 4 == 0
}

pub fn should_use_v29_hc_wide(enabled: bool, b: i32) -> bool {
    enabled && b > MAX_DECODE_BATCH as i32
}

pub fn should_use_v29_hc_up_mix(enabled: bool, b: i32) -> bool {
    enabled && b > MAX_DECODE_BATCH as i32 && b <= 512
}

pub fn should_use_fp32_v29_hc_up_mix(enabled: bool, b: i32, bf16_prefill: bool) -> bool {
    !bf16_prefill && should_use_v29_hc_up_mix(enabled, b)
}

pub fn v29_shared_gate_dims(b: i32) -> LaunchDims {
    (((b.max(1) as u32).div_ceil(4), 1, 1), (128, 1, 1))
}

pub fn v29_hc_inject_dims(b: i32) -> LaunchDims {
    ((4, b.max(1) as u32, 1), (256, 1, 1))
}

pub fn v29_hc_up_mix_dims(b: i32) -> LaunchDims {
    ((256, (b.max(1) as u32).div_ceil(16), 1), (256, 1, 1))
}

pub fn v29_lmhead_dims(b: usize, nvb: usize) -> LaunchDims {
    ((nvb as u32, (b.max(1) as u32).div_ceil(32), 1), (128, 1, 1))
}

pub fn concurrent_verify_lmhead_blocks(v29_lmhead: bool) -> usize {
    if v29_lmhead { V29_LMHEAD_V_BLOCKS } else { CONCURRENT_SPEC_LMHEAD_BLOCKS }
}

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn cublaslt_prewarm_buckets(max_b: i32) -> Vec<i32> {
    CUBLASLT_NVFP4_CANONICAL_BUCKETS
        .iter()
        .copied()
        .chain([2048, 4096])
        .filter(|&b| b <= max_b)
        .collect()
}

pub fn l1_prefix_is_text_only(prompt_tokens: &[i32], l1_tokens: usize, image_pad_id: i32) -> bool {
    !prompt_tokens[..l1_tokens.min(prompt_tokens.len())].contains(&image_pad_id)
}

#[cfg(any(feature = "cuda", test))]
pub(in crate::gpu_engine) fn hc_stream0_gather_2d(dst: u64, src: u64, b: usize) -> cuda_memcpy2d_abi::CuMemcpy2D {
    let row = qwen4_core::HIDDEN_SIZE * 4;
    cuda_memcpy2d_abi::CuMemcpy2D::device(dst, row, src, SNAPSHOT_HC_STREAM_BYTES, row, b)
}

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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VerifyProfileArm {
    pub min_round: u64,
    pub min_c: usize,
}

pub const VERIFY_PROFILE_WARM_ROUNDS: u64 = 4;

impl VerifyProfileArm {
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

    pub fn fires(&self, round: u64, c: usize) -> bool {
        round >= self.min_round && c >= self.min_c
    }
}

pub const PREFILL_PROFILE_MIN_ROWS: usize = 512;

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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VerifyLayerStage {
    Hc,
    GdnProj,
    GdnCore,
    AttnProj,
    AttnCore,
    MoeShared,
    MoeRouted,
}

pub const VERIFY_LAYER_STAGE_FIELDS: [&str; 7] = [
    "hc_ms",
    "gdn_proj_ms",
    "gdn_core_ms",
    "attn_proj_ms",
    "attn_core_ms",
    "moe_shared_ms",
    "moe_routed_ms",
];

pub const VERIFY_LAYER_PROFILE_EVENTS: usize = qwen4_core::NUM_LAYERS * 7 + 1;

pub fn sum_verify_layer_stages(marks: &[(VerifyLayerStage, f32)]) -> [f64; 7] {
    let mut totals = [0.0f64; 7];
    for &(stage, ms) in marks {
        totals[stage as usize] += f64::from(ms);
    }
    totals
}

pub fn verify_layer_profile_line(totals: &[f64; 7]) -> String {
    let mut line: Vec<String> = VERIFY_LAYER_STAGE_FIELDS
        .iter()
        .zip(totals)
        .map(|(field, ms)| format!("{field}={ms:.3}"))
        .collect();
    line.push(format!("total_ms={:.3}", totals.iter().sum::<f64>()));
    line.join(" ")
}

pub static CUBLASLT_FALLBACKS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Wave3cProfile {
    pub v26_loaded: [bool; V26_KERNEL_ABI.len()],
    pub v27_loaded: [bool; V27_KERNEL_ABI.len()],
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
    pub concurrent_spec_graphs_enabled: bool,
    pub concurrent_spec_graph_hits: u64,
    pub v28_loaded: [bool; V28_KERNEL_ABI.len()],
    pub v28_enabled: V28Switches,
}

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

pub fn l1_prefix_is_page_aligned(prefix_tokens: usize) -> bool {
    prefix_tokens > 0 && prefix_tokens.is_multiple_of(qwen4_cache::paged_slot_pool::KV_PAGE_TOKENS)
}

pub fn pad_l1_prompt_hint(prefix_tokens: usize) -> usize {
    let page = qwen4_cache::paged_slot_pool::KV_PAGE_TOKENS;
    (page - prefix_tokens % page) % page
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Wave12bKnobs {
    pub dflash2_ingest_graph: bool,
}

impl Wave12bKnobs {
    pub fn from_lookup(get: impl Fn(&str) -> Option<String>) -> Self {
        Self {
            dflash2_ingest_graph: parse_default_on_env(get("QWEN4_DFLASH2_INGEST_GRAPH").as_deref()),
        }
    }
}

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

#[cfg(any(test, feature = "cuda"))]
pub(in crate::gpu_engine) fn resolve_gdn_gate<F>(
    lookup: impl Fn(&'static str) -> Option<F>,
) -> Option<(F, u32)> {
    lookup("gdn_gate_quant_pro6000_sm120a")
        .map(|f| (f, 8))
        .or_else(|| lookup("gdn_rmsnorm_silu_gate_bf16io_quant_v34_sm120").map(|f| (f, 1)))
}

#[cfg(any(test, feature = "cuda"))]
pub(in crate::gpu_engine) fn resolve_gdn_gate_f16<F>(
    lookup: impl Fn(&'static str) -> Option<F>,
) -> Option<(F, u32)> {
    lookup("gdn_gate_f16_pro6000_sm120a")
        .map(|f| (f, 8))
        .or_else(|| lookup("gdn_rmsnorm_silu_gate_fp16_d128").map(|f| (f, 1)))
}

#[cfg(any(test, feature = "cuda"))]
pub(in crate::gpu_engine) fn resolve_gdn_gate_f32<F>(
    lookup: impl Fn(&'static str) -> Option<F>,
) -> Option<(F, u32)> {
    lookup("gdn_gate_f32_pro6000_sm120a")
        .map(|f| (f, 8))
        .or_else(|| lookup("gdn_rmsnorm_silu_gate_d128").map(|f| (f, 1)))
}

#[cfg(any(test, feature = "cuda"))]
pub(in crate::gpu_engine) fn gdn_gate_rows(warps: u32, rows: u32) -> LaunchDims {
    ((32 / warps, rows, 1), (32 * warps, 1, 1))
}

#[cfg(any(test, feature = "cuda"))]
pub(in crate::gpu_engine) fn gdn_half_gate_grid(warps: u32, rows: u32) -> LaunchDims {
    gdn_gate_rows(if rows <= 12 { warps.min(4) } else { warps }, rows)
}

#[cfg(any(test, feature = "cuda"))]
pub(in crate::gpu_engine) fn gdn_gate_grid(
    warps: u32,
    rows: usize,
) -> ((u32, u32, u32), (u32, u32, u32)) {
    gdn_gate_rows(warps, rows.next_multiple_of(128) as u32)
}

#[cfg(any(test, feature = "cuda"))]
pub(in crate::gpu_engine) fn resolve_gdn_replay<F>(
    lookup: impl Fn(&'static str) -> Option<F>,
) -> Option<(F, u32)> {
    lookup("gdn_verify_deferred_replay_pro6000_sm120a")
        .map(|f| (f, 1))
        .or_else(|| lookup("gdn_verify_deferred_replay_cluster4_rtx5090_sm120a").map(|f| (f, 4)))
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
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Arc, Mutex};
    use std::time::{Instant, SystemTime, UNIX_EPOCH};

    use anyhow::{Context, Result, anyhow, bail};

    use qwen4_core::{
        HC_COUNT, HC_LOWRANK, HIDDEN_SIZE, HardwareProfile, KvCacheDType,
        NUM_EXPERTS, VOCAB_SIZE,
    };
    use qwen4_kernels::backend::{
        PdlLaunchAttrs, UmaDeviceOrVmmBuffer, VmmDeviceBuffer,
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

    pub(in crate::gpu_engine) const GDN_CONV_WEIGHT_BYTES: usize = 8192 * 4 * 2;
    pub(in crate::gpu_engine) const GDN_CONV_STATE_BYTES: usize = 8192 * 3 * 4;
    pub(in crate::gpu_engine) const GDN_SSM_STATE_BYTES: usize = 32 * 128 * 128 * 2;
    pub(in crate::gpu_engine) const PLE_CONV_STATE_BYTES: usize = 8192 * 9 * 4;
    pub(in crate::gpu_engine) const HC_STREAM_BYTES: usize = HC_COUNT * HIDDEN_SIZE * 4;
    pub(in crate::gpu_engine) const ENGRAM_TRIM_INTERVAL: usize = 256;
    pub(in crate::gpu_engine) const MAX_SPLITKV_SPLITS: usize = 16;
    const _: () = assert!(V20_FULL_ATTN_TC_SPLITS as usize == MAX_SPLITKV_SPLITS);
    pub(in crate::gpu_engine) const ARGMAX_BLOCKS_PER_ROW: i32 = 128;
    pub(in crate::gpu_engine) const LMHEAD_TOPK_MAX_K: usize = 32;
    pub(in crate::gpu_engine) const ARGMAX_MAX_PARTIALS: usize = 256;
    pub(in crate::gpu_engine) const REPLAY_KV_STEP_BYTES: usize = 48 * 128 * 2;
    pub(in crate::gpu_engine) const REPLAY_GB_STEP_BYTES: usize = 64 * 4;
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
                lib = unsafe { dlopen(c.as_ptr(), RTLD_LAZY) };
                if !lib.is_null() {
                    break;
                }
            }
            if lib.is_null() {
                bail!("failed to dlopen libcuda.so.1 / libcuda.so");
            }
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
                unsafe {
                    let _ = dlclose(lib);
                }
                bail!("missing required async memcpy/memset/event symbols in libcuda");
            };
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

        pub(in crate::gpu_engine) fn mem_get_info(&self) -> Result<(usize, usize)> {
            let f = self
                .mem_get_info
                .ok_or_else(|| anyhow!("cuMemGetInfo_v2 is not exported by libcuda"))?;
            let (mut free, mut total) = (0usize, 0usize);
            let rc = unsafe { f(&mut free, &mut total) };
            if rc != 0 {
                bail!("cuMemGetInfo_v2 failed with CUDA status {rc}");
            }
            Ok((free, total))
        }

        pub(in crate::gpu_engine) fn create_timing_event(&self) -> Result<*mut c_void> {
            let mut ev: *mut c_void = std::ptr::null_mut();
            let rc = unsafe { (self.event_create)(&mut ev, 0) };
            if rc != 0 {
                bail!("cuEventCreate failed with CUDA status {rc}");
            }
            Ok(ev)
        }

        pub(in crate::gpu_engine) fn record_event(&self, ev: *mut c_void, stream: *mut c_void) -> Result<()> {
            let rc = unsafe { (self.event_record)(ev, stream) };
            if rc != 0 {
                bail!("cuEventRecord failed with CUDA status {rc}");
            }
            Ok(())
        }

        pub(in crate::gpu_engine) fn event_elapsed_us(&self, start: *mut c_void, end: *mut c_void) -> Option<u64> {
            let mut ms = 0.0f32;
            let rc = unsafe { (self.event_elapsed)(&mut ms, start, end) };
            if rc == 0 && ms.is_finite() && ms >= 0.0 {
                Some((ms as f64 * 1000.0) as u64)
            } else {
                None
            }
        }

        pub(in crate::gpu_engine) fn destroy_event(&self, ev: *mut c_void) {
            if !ev.is_null() {
                let _ = unsafe { (self.event_destroy)(ev) };
            }
        }

        pub(in crate::gpu_engine) fn memset_zero_async(&self, dst: u64, bytes: usize, stream: *mut c_void) -> Result<()> {
            if bytes == 0 {
                return Ok(());
            }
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
            let rc =
                unsafe { (self.memcpy_htod_async)(dst, src.as_ptr().cast(), src.len(), stream) };
            if rc != 0 {
                bail!("cuMemcpyHtoDAsync_v2 failed with CUDA status {rc}");
            }
            Ok(())
        }

        pub(in crate::gpu_engine) fn memcpy_dtod_2d_async(&self, copy: &CuMemcpy2D, stream: *mut c_void) -> Result<()> {
            if copy.width_in_bytes == 0 || copy.height == 0 {
                return Ok(());
            }
            let rc = unsafe { (self.memcpy_2d_async)(copy, stream) };
            if rc != 0 {
                bail!("cuMemcpy2DAsync_v2 failed with CUDA status {rc}");
            }
            Ok(())
        }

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
            let rc = unsafe {
                (self.memcpy_dtoh_async)(dst.as_mut_ptr().cast(), src, dst.len(), stream)
            };
            if rc != 0 {
                bail!("cuMemcpyDtoHAsync_v2 failed with CUDA status {rc}");
            }
            Ok(())
        }
    }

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
        unsafe { func.launch(grid_dim, block_dim, shared_mem_bytes, stream, kernel_params) }?;
        Ok(())
    }

    pub(in crate::gpu_engine) struct TimedEvents {
        pub(in crate::gpu_engine) events: Vec<*mut c_void>,
        pub(in crate::gpu_engine) record_fn: FnCuEventRecord,
        pub(in crate::gpu_engine) elapsed_fn: FnCuEventElapsedTime,
        pub(in crate::gpu_engine) destroy_fn: FnCuEventDestroy,
    }

    impl TimedEvents {
        pub(in crate::gpu_engine) fn new(mem_ops: &CudaMemOps, n: usize) -> Result<Self> {
            let mut out = Self {
                events: Vec::with_capacity(n),
                record_fn: mem_ops.event_record,
                elapsed_fn: mem_ops.event_elapsed,
                destroy_fn: mem_ops.event_destroy,
            };
            for _ in 0..n {
                let mut ev = std::ptr::null_mut();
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
            let rc = unsafe { (self.record_fn)(self.events[i], stream) };
            if rc != 0 {
                bail!("cuEventRecord failed with CUDA status {rc}");
            }
            Ok(())
        }

        pub(in crate::gpu_engine) fn elapsed_ms(&self, a: usize, b: usize) -> Result<f32> {
            let mut ms = 0.0f32;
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
                unsafe {
                    (self.destroy_fn)(ev);
                }
            }
        }
    }

    pub(in crate::gpu_engine) const SPEC_EV_BEFORE_VERIFY: usize = 0;
    pub(in crate::gpu_engine) const SPEC_EV_AFTER_FORWARD: usize = 1;
    pub(in crate::gpu_engine) const SPEC_EV_AFTER_LMHEAD: usize = 2;
    pub(in crate::gpu_engine) const SPEC_EV_AFTER_ROLLBACK: usize = 3;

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

    pub(in crate::gpu_engine) const PREFILL_EV_START: usize = 0;
    pub(in crate::gpu_engine) const PREFILL_EV_AFTER_EMBED: usize = 1;
    pub(in crate::gpu_engine) const PREFILL_EV_BEFORE_PLE: usize = 2;
    pub(in crate::gpu_engine) const PREFILL_EV_AFTER_PLE: usize = 3;
    pub(in crate::gpu_engine) const PREFILL_EV_AFTER_LAYERS: usize = 4;
    pub(in crate::gpu_engine) const PREFILL_EV_AFTER_LMHEAD: usize = 5;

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

    pub(in crate::gpu_engine) fn mark_verify_stage(ctx: &DenseCtx<'_>, stage: VerifyLayerStage) -> Result<()> {
        match ctx.layer_prof {
            Some(p) => p.mark(stage, ctx.stream),
            None => Ok(()),
        }
    }

    impl Drop for CudaMemOps {
        fn drop(&mut self) {
            if !self.lib.is_null() {
                unsafe {
                    let _ = dlclose(self.lib);
                }
            }
        }
    }

    pub(in crate::gpu_engine) struct CublasTensorCore {
        pub(in crate::gpu_engine) lib: *mut c_void,
        pub(in crate::gpu_engine) handle: *mut c_void,
        pub(in crate::gpu_engine) set_stream_fn: unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int,
        pub(in crate::gpu_engine) gemm_ex: CublasGemmExFn,
        pub(in crate::gpu_engine) destroy: CublasDestroyFn,
    }

    unsafe impl Send for CublasTensorCore {}

    impl CublasTensorCore {
        pub(in crate::gpu_engine) fn new(stream: *mut c_void) -> Option<Self> {
            let lib = crate::open_cublas()?;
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

        pub(in crate::gpu_engine) fn set_stream(&self, stream: *mut c_void) -> Result<()> {
            let st = unsafe { (self.set_stream_fn)(self.handle, stream) };
            if st != 0 {
                bail!("cublasSetStream_v2 failed with status {st}");
            }
            Ok(())
        }

        pub(in crate::gpu_engine) fn raw_handle(&self) -> *mut c_void {
            self.handle
        }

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

    type Nvfp4PlanCache = Mutex<HashMap<(i32, i32, i32, bool), Option<CachedNvfp4Plan>>>;

    pub(in crate::gpu_engine) struct CublasLtNvfp4 {
        pub(in crate::gpu_engine) lib: *mut c_void,
        pub(in crate::gpu_engine) handle: *mut c_void,
        pub(in crate::gpu_engine) workspace: DeviceBuffer,
        pub(in crate::gpu_engine) plan_cache: Nvfp4PlanCache,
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
                lib = unsafe { dlopen(c.as_ptr(), RTLD_LAZY) };
                if !lib.is_null() {
                    break;
                }
            }
            if lib.is_null() {
                return None;
            }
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
                        unsafe {
                            let _ = (self.layout_destroy)(plan.c_desc);
                            let _ = (self.layout_destroy)(plan.b_desc);
                            let _ = (self.layout_destroy)(plan.a_desc);
                            let _ = (self.matmul_desc_destroy)(plan.op_desc);
                        }
                    }
                }
            }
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
        unsafe { std::slice::from_raw_parts(s.as_ptr().cast::<u8>(), std::mem::size_of_val(s)) }
    }

    #[inline]
    pub(in crate::gpu_engine) fn u32_slice_as_bytes(s: &[u32]) -> &[u8] {
        unsafe { std::slice::from_raw_parts(s.as_ptr().cast::<u8>(), std::mem::size_of_val(s)) }
    }

    #[inline]
    pub(in crate::gpu_engine) fn f32_slice_as_bytes(s: &[f32]) -> &[u8] {
        unsafe { std::slice::from_raw_parts(s.as_ptr().cast::<u8>(), std::mem::size_of_val(s)) }
    }

    #[inline]
    pub(in crate::gpu_engine) fn f32_slice_as_bytes_mut(s: &mut [f32]) -> &mut [u8] {
        unsafe {
            std::slice::from_raw_parts_mut(s.as_mut_ptr().cast::<u8>(), std::mem::size_of_val(s))
        }
    }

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
        pub(in crate::gpu_engine) conv1d_w: GpuView,
        pub(in crate::gpu_engine) a_log: GpuView,
        pub(in crate::gpu_engine) dt_bias: GpuView,
        pub(in crate::gpu_engine) norm: GpuView,
        pub(in crate::gpu_engine) out_proj: DenseWeight,
        pub(in crate::gpu_engine) conv_state: GpuView,
        pub(in crate::gpu_engine) ssm_state_a: GpuView,
        pub(in crate::gpu_engine) ssm_state_b: GpuView,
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
        pub(in crate::gpu_engine) k_cache: ElasticKvBacking,
        pub(in crate::gpu_engine) v_cache: ElasticKvBacking,
        pub(in crate::gpu_engine) k_scales: Option<DeviceBuffer>,
        pub(in crate::gpu_engine) v_scales: Option<DeviceBuffer>,
    }

    pub(in crate::gpu_engine) struct Wave3cState {
        pub(in crate::gpu_engine) w4a4_prefill_min_b: usize,
        pub(in crate::gpu_engine) v27_fused_lmhead: bool,
        pub(in crate::gpu_engine) v27_gdn_tc: bool,
        pub(in crate::gpu_engine) v28: V28Switches,
        pub(in crate::gpu_engine) v29: V29Switches,
        pub(in crate::gpu_engine) v30: V30Switches,
        pub(in crate::gpu_engine) v31_moe_m64: bool,
        pub(in crate::gpu_engine) v31_moe_w4a16: bool,
        pub(in crate::gpu_engine) lm_head_ts: Option<DeviceBuffer>,
        pub(in crate::gpu_engine) qsa: Option<QsaGpu>,
        pub(in crate::gpu_engine) qsa_multimodal: bool,
        pub(in crate::gpu_engine) qsa_prefill_min_len: usize,
        pub(in crate::gpu_engine) qsa_decode_min_pos: usize,
        pub(in crate::gpu_engine) min_restore_tokens: usize,
        pub(in crate::gpu_engine) suffix_k12_rounds: u64,
        pub(in crate::gpu_engine) concurrent_spec_graph_hits: u64,
        pub(in crate::gpu_engine) concurrent_spec_graph_captures: u64,
        pub(in crate::gpu_engine) concurrent_spec_graph_eager: u64,
        pub(in crate::gpu_engine) concurrent_spec_graph_evictions: u64,
        pub(in crate::gpu_engine) paged_verify_splits: usize,
        pub(in crate::gpu_engine) paged_verify_splits_env: Option<String>,
        pub(in crate::gpu_engine) concurrent_spec_draft_graph_hits: u64,
        pub(in crate::gpu_engine) concurrent_spec_max_k: Option<usize>,
    }

    pub(in crate::gpu_engine) enum AttnGpu {
        Linear(Box<LinearAttnGpu>),
        Full(Box<FullAttnGpu>),
    }

    const _: () = assert!(std::mem::size_of::<AttnGpu>() <= 2 * std::mem::size_of::<usize>());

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
        pub(in crate::gpu_engine) moe_hist_row: Option<usize>,
        pub(in crate::gpu_engine) dflash2_tap: Option<usize>,
    }

    pub(in crate::gpu_engine) struct PleLayer1Gpu {
        pub(in crate::gpu_engine) key_proj: DenseWeight,
        pub(in crate::gpu_engine) value_proj: DenseWeight,
        pub(in crate::gpu_engine) norm_query: GpuView,
        pub(in crate::gpu_engine) norm_key: GpuView,
        pub(in crate::gpu_engine) norm_conv: GpuView,
        pub(in crate::gpu_engine) conv1d: GpuView,
        pub(in crate::gpu_engine) conv_state: DeviceBuffer,
    }

    pub(in crate::gpu_engine) struct MtpGpu {
        pub(in crate::gpu_engine) pre_fc_norm_embedding: GpuView,
        pub(in crate::gpu_engine) pre_fc_norm_hidden: GpuView,
        pub(in crate::gpu_engine) fc_embedding: DenseWeight,
        pub(in crate::gpu_engine) fc_hidden: DenseWeight,
        pub(in crate::gpu_engine) layer0: LayerGpu,
        pub(in crate::gpu_engine) final_hc: HcWeightsGpu,
    }

    pub(in crate::gpu_engine) const REPLAY_BANK_SLOTS: usize = MAX_DECODE_BATCH;

    pub(in crate::gpu_engine) type TreeStochDists = ([Vec<(i32, f32)>; 8], [Vec<(i32, f32)>; 6]);

    pub(in crate::gpu_engine) struct Kernels {
        pub(in crate::gpu_engine) module: Arc<PtxModule>,
        pub(in crate::gpu_engine) gemv_bf16_b8: CudaFunction,
        pub(in crate::gpu_engine) gemv_fp8_b8: CudaFunction,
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
        pub(in crate::gpu_engine) swiglu_vec: CudaFunction,
        pub(in crate::gpu_engine) embed_tokens_to_hc4: CudaFunction,
        pub(in crate::gpu_engine) embed_tokens_with_mm_to_hc4: CudaFunction,
        pub(in crate::gpu_engine) f32_to_bf16_vec: CudaFunction,
        pub(in crate::gpu_engine) moe_nvfp4_gate_up_swiglu_fp16x_batched_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) moe_nvfp4_down_reduce_b1_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) full_attn_prep_mrope_kv_fp8_d256: Option<CudaFunction>,
        pub(in crate::gpu_engine) fused_full_attn_decode_fp8_d256: Option<CudaFunction>,
        pub(in crate::gpu_engine) full_attn_splitkv_reduce_d256: Option<CudaFunction>,
        pub(in crate::gpu_engine) dequant_fp8_engram_to_f32: Option<CudaFunction>,
        pub(in crate::gpu_engine) engram_gather_dequant_dual_f32_fp16_v35_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) pack_dflash2_verify_ctrl_v36_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) quantize_f32_to_nvfp4_block16_swizzled_padded: Option<CudaFunction>,
        pub(in crate::gpu_engine) gpu_argmax_batch_vocab: Option<CudaFunction>,
        pub(in crate::gpu_engine) gpu_argmax_batch_vocab_reduce: Option<CudaFunction>,
        pub(in crate::gpu_engine) gpu_mtp_greedy_verify: Option<CudaFunction>,
        pub(in crate::gpu_engine) fused_linear_attn_prefill_sm120_d128: Option<CudaFunction>,
        pub(in crate::gpu_engine) gdn_gate_f32: Option<(CudaFunction, u32)>,
        pub(in crate::gpu_engine) gdn_gate_f16: Option<(CudaFunction, u32)>,
        pub(in crate::gpu_engine) full_attn_prep_mrope_kv_fp8_d256_devpos: Option<CudaFunction>,
        pub(in crate::gpu_engine) fused_full_attn_decode_fp8_d256_batched_devpos: Option<CudaFunction>,
        pub(in crate::gpu_engine) full_attn_splitkv_reduce_fp16_d256: Option<CudaFunction>,
        pub(in crate::gpu_engine) f32_to_fp16_vec: Option<CudaFunction>,
        pub(in crate::gpu_engine) gemv_nvfp4_fp16x_b1_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) gemv_nvfp4_fp16x_small_n_batched_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) gemv_nvfp4_lmhead_fp16x_b1_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) gemv_nvfp4_fp16x_b2_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) gemv_nvfp4_fp16x_b3_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) gemv_nvfp4_fp16x_b4_exact_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) gemv_nvfp4_fp16x_b8_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) fused_gdn_in_proj_4way_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) fused_hc_norm_down_nvfp4_b1: Option<CudaFunction>,
        pub(in crate::gpu_engine) fused_hc_up_mix_nvfp4_v7_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) fused_hc_inject_combine_bf16_b1: Option<CudaFunction>,
        pub(in crate::gpu_engine) fused_hc_inject_rmsnorm_fp16_bf16_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) fused_router_and_shared_gate_up_v7_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) fused_top8_and_shared_down_v7_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) moe_nvfp4_gate_up_swiglu_fp16x_l2_batched_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) splice_ple_conv_state_after_reject_gpu: Option<CudaFunction>,
        pub(in crate::gpu_engine) fused_gdn_in_proj_4way_conv_b1_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) fused_gdn_in_proj_4way_conv_b2_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) fused_gdn_in_proj_4way_conv_b4_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) fused_qkv_proj_3way_b1_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) fused_qkv_proj_3way_b2_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) fused_qkv_proj_3way_b4_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) rtx5090_fp16_gate: Option<CudaFunction>,
        pub(in crate::gpu_engine) rtx5090_fp16_down: Option<CudaFunction>,
        pub(in crate::gpu_engine) moe_group_experts_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) gemv_nvfp4_lmhead_topk_b2_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) gemv_nvfp4_lmhead_topk_b4_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) gemv_nvfp4_lmhead_topk_batched_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) gpu_topk_softmax_filter_reduce: Option<CudaFunction>,
        pub(in crate::gpu_engine) gpu_mtp_stochastic_verify: Option<CudaFunction>,
        pub(in crate::gpu_engine) fused_linear_attn_verify_pingpong_sm120_d128: Option<CudaFunction>,
        pub(in crate::gpu_engine) gdn_replay_all30_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) mtp_advance_ctrl_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) fused_mtp_embed_and_norm_fp16_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) fused_mtp_fc_add_hc_b1_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) fused_mtp_fc_add_hc_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) moe_reduce_8slots_shared_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) gdn_conv_f32: Option<(CudaFunction, Option<CudaFunction>)>,
        pub(in crate::gpu_engine) wy_prep: Option<(CudaFunction, u32)>,
        pub(in crate::gpu_engine) gdn_prefill_wy_chunk64_recur_out_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) full_attn_flash_fp8_tc_prefill_d256_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) ple_engram_layer1_prep_gate_prefill_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) ple_engram_layer1_prefill_2d_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) ple_engram_layer1_update_conv_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) fused_hc_norm_down_nvfp4_batched_v13_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) moe_build_expert_groups_v13_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) calibrate_globaltimer_v13_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) moe_router_top8_256_fast_hist_v13_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) projected_moe: Option<(CudaFunction, CudaFunction)>,
        pub(in crate::gpu_engine) moe_router_top8_256_prefill_warp_v34_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) full_attn_flash_fp8_qsa_sparse_prefill_pair2_v34_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) grouped_gemma_rmsnorm_f32_to_bf16_quant_v34_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) fused_hc_inject_rmsnorm_bf16_quant_v34_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) hc_mix_reduce_bf16_multi_v34_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) fused_hc_up_mix_bf16_v34_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) shared_down_bf16_tc_gated_v34_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) hc_silu_div4_quant_nvfp4_v34_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) gdn_conv1d_silu_bf16_io_v34_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) gdn_prefill_tc_chunk16_prep_bf16ws_v34_sm120: Option<CudaFunction>,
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
        pub(in crate::gpu_engine) moe_w4a4_tma_down_reduce_4strip_pro6000_sm120a: Option<CudaFunction>,
        pub(in crate::gpu_engine) fused_gdn_verify_pingpong_cluster4_rtx5090_sm120a: Option<CudaFunction>,
        pub(in crate::gpu_engine) fused_hc_down_up_mix_128_rtx5090_sm120a: Option<CudaFunction>,
        pub(in crate::gpu_engine) router_shared_gu_splitk: Option<(CudaFunction, bool)>,
        pub(in crate::gpu_engine) gdn_replay: Option<(CudaFunction, u32)>,
        pub(in crate::gpu_engine) hc_wide_inject: Option<CudaFunction>,
        pub(in crate::gpu_engine) hc_inject_single_block: bool,
        pub(in crate::gpu_engine) gemv_splitk: Option<(CudaFunction, bool)>,
        pub(in crate::gpu_engine) dflash2_bf16_to_fp16_v34_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) dflash2_gather_ingest_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) gdn_gate: Option<(CudaFunction, u32)>,
        pub(in crate::gpu_engine) full_attn_prep_mrope_kv_fp8_bf16in_v34_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) gdn_decode_multi_slot_bf16io_v34_sm120: Option<(CudaFunction, u32)>,
        pub(in crate::gpu_engine) full_attn_prep_mrope_kv_paged_multi_slot_bf16in_v34_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) full_attn_flash_fp8_m16n8k32_gqa8_bf16g_quant_v34_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) full_attn_flash_fp8_qsa_sparse_pair2_bf16g_quant_v34_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) qsa_indexer_prep_pool_mrope3d_fp8_v35_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) qsa_raw_ring: bool,
        pub(in crate::gpu_engine) qsa_indexer_split: bool,
        pub(in crate::gpu_engine) qsa_indexer_score_topk_tc_fp8_v35_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) qsa_ordered_selectors: Option<[CudaFunction; 2]>,
        pub(in crate::gpu_engine) qsa_decode_score_splitk_tc_fp8_v35_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) qsa_decode_topk_select_sort_v36_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) full_attn_qsa_sparse_decode_devpos_v35_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) nvfp4_w4a4_small_n_v36_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) fused_shared_gu_swiglu_w4a4_v36_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) shared_down_w4a4_gated_v36_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) fused_hc_up_mix_bf16_wide_v36_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) full_attn_flash_fp8_qsa_sparse_tok1_bf16g_quant_v36_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) gdn_prefill_tc_chunk32_prep_bf16ws_v36_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) gdn_conv_prep32: Option<CudaFunction>,
        pub(in crate::gpu_engine) gdn_recur32: Option<(CudaFunction, LaunchDims)>,
        pub(in crate::gpu_engine) qsa_indexer_score_topk_tc_fp8_bm32_1pass_v36_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) fused_hc_inject_combine_bf16_to_f32_v34_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) full_attn_paged_fp8_decode_multi_slot_v13_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) gdn_decode_multi_slot_v13_sm120: Option<(CudaFunction, u32)>,
        pub(in crate::gpu_engine) full_attn_prep_mrope_kv_paged_multi_slot_v13_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) trace_stamp_v13_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) moe_nvfp4_down_shared_gated_reduce_v14_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) fused_ple_engram_layer1_multi_slot_v14_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) dflash2_capture_tap_v15_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) dflash2_embed_block_bf16_v15_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) dflash2_rmsnorm_bf16_v15_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) dflash2_grouped_conv_v15_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) dflash2_swiglu_bf16_v15_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) dflash2_qk_norm_rope_kv_write_v15_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) dflash2_attn_splitkv_reduce_v15_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) dflash2_candidate_selector_walk_v15_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) moe_nvfp4_down_reduce_bf16slot_v32_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) moe_nvfp4_down_atomic_v32_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) moe_down_grid_x: u32,
        pub(in crate::gpu_engine) nvfp4_quantize_rows_fp16_v33_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) dflash2_shortlist_lmhead_w4a4_v33_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) fused_hc_up_mix_nvfp4_wide_v33_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) moe_nvfp4_gate_up_swiglu_v33_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) moe_reduce_8slots_shared_bf16_v16_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) gemv_nvfp4_tc_b8_v17_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) fused_gdn_in_proj_4way_conv_tc_b8_v17_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) fused_qkv_proj_3way_tc_b8_v17_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) hc_down_nvfp4_k8192_b8_v17_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) dflash2_gemv_fp8_tc_b8_v17_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) fused_hc_up_mix_tc_b8_v18_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) fused_router_and_shared_gate_up_tc_b8_v18_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) dflash2_gemv_bf16_tc_b8_v18_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) gemv_nvfp4_lmhead_topk_fast_v19_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) dflash2_grouped_conv_rmsnorm_v19_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) fused_top8_groups_and_shared_down_v20_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) full_attn_decode_fp8_tc_b8_v20_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) fused_hc_down_up_mix_tc_b8_v21_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) dflash2_attn_sliding_bf16_tc_b8_v21_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) gemv_nvfp4_shortlist_lmhead_topk_fast_v21_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) dflash2_conv_proj_and_grouped_conv_v21_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) v25_multi_slot: [Option<CudaFunction>; V25_KERNEL_ABI.len()],
        pub(in crate::gpu_engine) v26: [Option<CudaFunction>; V26_KERNEL_ABI.len()],
        pub(in crate::gpu_engine) v27: [Option<CudaFunction>; V27_KERNEL_ABI.len()],
        pub(in crate::gpu_engine) v28: [Option<CudaFunction>; V28_KERNEL_ABI.len()],
        pub(in crate::gpu_engine) v29: [Option<CudaFunction>; V29_KERNEL_ABI.len()],
        pub(in crate::gpu_engine) v30: [Option<CudaFunction>; V30_KERNEL_ABI.len()],
        pub(in crate::gpu_engine) v31: [Option<CudaFunction>; V31_KERNEL_ABI.len()],
        pub(in crate::gpu_engine) v34: [Option<CudaFunction>; V34_KERNEL_ABI.len()],
        pub(in crate::gpu_engine) pro6000_moe_plan: bool,
        pub(in crate::gpu_engine) kv_fp8_scatter_gather_all_layers_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) kv_fp8_scrub_private_pages_sm120: Option<CudaFunction>,
        pub(in crate::gpu_engine) ssm_conv_copy_all_layers_sm120: Option<CudaFunction>,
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
            let pro6000_down = opt("moe_nvfp4_down_atomic_pair_pro6000_sm120a");
            let projected_moe = match (
                opt("moe_router_top8_projected_pro6000_sm120a"),
                opt("moe_nvfp4_down_projected_pro6000_sm120a"),
            ) {
                (Some(router), Some(down)) => Some((router, down)),
                (None, None) => None,
                _ => bail!("incomplete projected expert kernel pair"),
            };
            let mut v34 = V34_KERNEL_ABI.map(|(name, _)| opt(name));
            let pro6000_moe_plan = if let Some(plan) = opt("moe_plan_two_widths_pro6000_sm120a") {
                if v34[V34_MOE_GROUP_AND_PLAN].replace(plan).is_some() {
                    bail!("ambiguous expert tile planners");
                }
                true
            } else {
                false
            };
            let qsa_ring = opt("qsa_indexer_prep_pool_mrope3d_fp8_ring_sm120");
            let (qsa_indexer_split, scorer16, scorer32) = resolve_qsa_scorers(opt);
            let hc_single = opt("fused_hc_inject_rmsnorm_pro6000_sm120a");
            Ok(Self {
                gemv_bf16_b8: get("gemv_bf16_b8")?,
                gemv_fp8_b8: get("gemv_fp8_b8")?,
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
                swiglu_vec: get("swiglu_vec")?,
                embed_tokens_to_hc4: get("embed_tokens_to_hc4")?,
                embed_tokens_with_mm_to_hc4: get("embed_tokens_with_mm_to_hc4")?,
                f32_to_bf16_vec: get("f32_to_bf16_vec")?,
                moe_nvfp4_gate_up_swiglu_fp16x_batched_sm120: opt(
                    "moe_nvfp4_gate_up_swiglu_fp16x_batched_sm120",
                ),
                moe_nvfp4_down_reduce_b1_sm120: opt("moe_nvfp4_down_reduce_b1_sm120"),
                full_attn_prep_mrope_kv_fp8_d256: opt("full_attn_prep_mrope_kv_fp8_d256"),
                fused_full_attn_decode_fp8_d256: opt("fused_full_attn_decode_fp8_d256"),
                full_attn_splitkv_reduce_d256: opt("full_attn_splitkv_reduce_d256"),
                dequant_fp8_engram_to_f32: opt("dequant_fp8_engram_to_f32"),
                engram_gather_dequant_dual_f32_fp16_v35_sm120: opt(
                    "engram_gather_dequant_dual_f32_fp16_v35_sm120",
                ),
                pack_dflash2_verify_ctrl_v36_sm120: opt("pack_dflash2_verify_ctrl_v36_sm120"),
                quantize_f32_to_nvfp4_block16_swizzled_padded: opt(
                    "quantize_f32_to_nvfp4_block16_swizzled_padded",
                ),
                gpu_argmax_batch_vocab: opt("gpu_argmax_batch_vocab"),
                gpu_argmax_batch_vocab_reduce: opt("gpu_argmax_batch_vocab_reduce"),
                gpu_mtp_greedy_verify: opt("gpu_mtp_greedy_verify"),
                fused_linear_attn_prefill_sm120_d128: opt("fused_linear_attn_prefill_sm120_d128"),
                gdn_gate_f32: resolve_gdn_gate_f32(opt),
                gdn_gate_f16: resolve_gdn_gate_f16(opt),
                full_attn_prep_mrope_kv_fp8_d256_devpos: opt(
                    "full_attn_prep_mrope_kv_fp8_d256_devpos",
                ),
                fused_full_attn_decode_fp8_d256_batched_devpos: opt(
                    "fused_full_attn_decode_fp8_d256_batched_devpos",
                ),
                full_attn_splitkv_reduce_fp16_d256: opt("full_attn_splitkv_reduce_fp16_d256"),
                f32_to_fp16_vec: opt("f32_to_fp16_vec"),
                gemv_nvfp4_fp16x_b1_sm120: opt("gemv_nvfp4_fp16x_b1_sm120"),
                gemv_nvfp4_fp16x_small_n_batched_sm120: opt(
                    "gemv_nvfp4_fp16x_small_n_batched_sm120",
                ),
                gemv_nvfp4_lmhead_fp16x_b1_sm120: opt("gemv_nvfp4_lmhead_fp16x_b1_sm120"),
                gemv_nvfp4_fp16x_b2_sm120: opt("gemv_nvfp4_fp16x_b2_sm120"),
                gemv_nvfp4_fp16x_b3_sm120: opt("gemv_nvfp4_fp16x_b3_sm120"),
                gemv_nvfp4_fp16x_b4_exact_sm120: opt("gemv_nvfp4_fp16x_b4_exact_sm120"),
                gemv_nvfp4_fp16x_b8_sm120: opt("gemv_nvfp4_fp16x_b8_sm120"),
                fused_gdn_in_proj_4way_sm120: opt("fused_gdn_in_proj_4way_sm120"),
                fused_hc_norm_down_nvfp4_b1: opt("fused_hc_norm_down_nvfp4_b1"),
                fused_hc_up_mix_nvfp4_v7_sm120: opt("fused_hc_up_mix_nvfp4_v7_sm120"),
                fused_hc_inject_combine_bf16_b1: opt("fused_hc_inject_combine_bf16_b1"),
                fused_hc_inject_rmsnorm_fp16_bf16_sm120: opt(
                    "fused_hc_inject_rmsnorm_fp16_bf16_sm120",
                ),
                fused_router_and_shared_gate_up_v7_sm120: opt(
                    "fused_router_and_shared_gate_up_v7_sm120",
                ),
                fused_top8_and_shared_down_v7_sm120: opt("fused_top8_and_shared_down_v7_sm120"),
                moe_nvfp4_gate_up_swiglu_fp16x_l2_batched_sm120: opt(
                    "moe_nvfp4_gate_up_swiglu_fp16x_l2_batched_sm120",
                ),
                splice_ple_conv_state_after_reject_gpu: opt(
                    "splice_ple_conv_state_after_reject_gpu",
                ),
                fused_gdn_in_proj_4way_conv_b1_sm120: opt("fused_gdn_in_proj_4way_conv_b1_sm120"),
                fused_gdn_in_proj_4way_conv_b2_sm120: opt("fused_gdn_in_proj_4way_conv_b2_sm120"),
                fused_gdn_in_proj_4way_conv_b4_sm120: opt("fused_gdn_in_proj_4way_conv_b4_sm120"),
                fused_qkv_proj_3way_b1_sm120: opt("fused_qkv_proj_3way_b1_sm120"),
                fused_qkv_proj_3way_b2_sm120: opt("fused_qkv_proj_3way_b2_sm120"),
                fused_qkv_proj_3way_b4_sm120: opt("fused_qkv_proj_3way_b4_sm120"),
                rtx5090_fp16_gate: opt("moe_nvfp4_gate_up_swiglu_w4a16_tiled_5090"),
                rtx5090_fp16_down: opt("moe_nvfp4_down_w4a16_tiled_5090"),
                moe_group_experts_sm120: opt("moe_group_experts_sm120"),
                gemv_nvfp4_lmhead_topk_b2_sm120: opt("gemv_nvfp4_lmhead_topk_b2_sm120"),
                gemv_nvfp4_lmhead_topk_b4_sm120: opt("gemv_nvfp4_lmhead_topk_b4_sm120"),
                gemv_nvfp4_lmhead_topk_batched_sm120: opt("gemv_nvfp4_lmhead_topk_batched_sm120"),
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
                moe_reduce_8slots_shared_sm120: opt("moe_reduce_8slots_shared_sm120"),
                gdn_conv_f32: resolve_gdn_conv_f32(opt),
                wy_prep: resolve_wy_prep(opt),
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
                moe_build_expert_groups_v13_sm120: opt("moe_build_expert_groups_v13_sm120"),
                calibrate_globaltimer_v13_sm120: opt("calibrate_globaltimer_v13_sm120"),
                projected_moe,
                moe_router_top8_256_fast_hist_v13_sm120: opt(
                    "moe_router_top8_256_fast_hist_v13_sm120",
                ),
                moe_router_top8_256_prefill_warp_v34_sm120: opt(
                    "moe_router_top8_256_prefill_warp_v34_sm120",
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
                gdn_prefill_tc_chunk16_prep_bf16ws_v34_sm120: opt(
                    "gdn_prefill_tc_chunk16_prep_bf16ws_v34_sm120",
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
                moe_w4a4_tma_down_reduce_m16_v34_sm120: opt("moe_w4a4_tma_down_reduce_m16_v34_sm120"),
                moe_w4a4_tma_down_reduce_rtx5090_sm120a: opt("moe_w4a4_tma_down_reduce_rtx5090_sm120a"),
                moe_w4a4_tma_down_reduce_2strip_rtx5090_sm120a: opt("moe_w4a4_tma_down_reduce_2strip_rtx5090_sm120a"),
                moe_w4a4_tma_down_reduce_4strip_pro6000_sm120a: opt("moe_w4a4_tma_down_reduce_4strip_pro6000_sm120a"),
                fused_gdn_verify_pingpong_cluster4_rtx5090_sm120a: opt(
                    "fused_gdn_verify_pingpong_cluster4_rtx5090_sm120a",
                ),
                fused_hc_down_up_mix_128_rtx5090_sm120a: opt(
                    "fused_hc_down_up_mix_128_rtx5090_sm120a",
                ),
                router_shared_gu_splitk: opt("fused_router_and_shared_gate_up_pro6000_sm120a")
                    .map(|f| (f, true))
                    .or_else(|| {
                        opt("fused_router_and_shared_gate_up_cluster4_rtx5090_sm120a")
                            .map(|f| (f, false))
                    }),
                gdn_replay: resolve_gdn_replay(opt),
                hc_inject_single_block: hc_single.is_some(),
                hc_wide_inject: hc_single.or_else(|| opt("fused_hc_inject_rmsnorm_cluster4_rtx5090_sm120a")),
                gemv_splitk: opt("gemv_nvfp4_tc_b8_splitk_pro6000_sm120a")
                    .map(|f| (f, true))
                    .or_else(|| opt(V36_TC_GEMV_B8_SPLITK_CLUSTER4).map(|f| (f, false))),
                dflash2_bf16_to_fp16_v34_sm120: opt("dflash2_bf16_to_fp16_v34_sm120"),
                dflash2_gather_ingest_sm120: opt("dflash2_gather_ingest_sm120"),
                gdn_gate: resolve_gdn_gate(opt),
                full_attn_prep_mrope_kv_fp8_bf16in_v34_sm120: opt(
                    "full_attn_prep_mrope_kv_fp8_bf16in_v34_sm120",
                ),
                gdn_decode_multi_slot_bf16io_v34_sm120: resolve_gdn_slots(opt, true),
                full_attn_prep_mrope_kv_paged_multi_slot_bf16in_v34_sm120: opt(
                    "full_attn_prep_mrope_kv_paged_multi_slot_bf16in_v34_sm120",
                ),
                full_attn_flash_fp8_m16n8k32_gqa8_bf16g_quant_v34_sm120: opt(
                    "full_attn_flash_fp8_m16n8k32_gqa8_bf16g_quant_v34_sm120",
                ),
                full_attn_flash_fp8_qsa_sparse_pair2_bf16g_quant_v34_sm120: opt(
                    "full_attn_flash_fp8_qsa_sparse_pair2_bf16g_quant_v34_sm120",
                ),
                qsa_raw_ring: qsa_ring.is_some(),
                qsa_indexer_prep_pool_mrope3d_fp8_v35_sm120: qsa_ring
                    .or_else(|| opt("qsa_indexer_prep_pool_mrope3d_fp8_v35_sm120")),
                qsa_indexer_split,
                qsa_indexer_score_topk_tc_fp8_v35_sm120: scorer16,
                qsa_ordered_selectors: resolve_qsa_selectors(opt),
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
                gdn_conv_prep32: opt("gdn_conv_prep32_dual_pro6000_sm120a"),
                gdn_recur32: resolve_gdn_recur32(opt),
                qsa_indexer_score_topk_tc_fp8_bm32_1pass_v36_sm120: scorer32,
                fused_hc_inject_combine_bf16_to_f32_v34_sm120: opt(
                    "fused_hc_inject_combine_bf16_to_f32_v34_sm120",
                ),
                full_attn_paged_fp8_decode_multi_slot_v13_sm120: opt(
                    "full_attn_paged_fp8_decode_multi_slot_v13_sm120",
                ),
                gdn_decode_multi_slot_v13_sm120: resolve_gdn_slots(opt, false),
                full_attn_prep_mrope_kv_paged_multi_slot_v13_sm120: opt(
                    "full_attn_prep_mrope_kv_paged_multi_slot_v13_sm120",
                ),
                trace_stamp_v13_sm120: opt("trace_stamp_v13_sm120"),
                moe_nvfp4_down_shared_gated_reduce_v14_sm120: opt(V14_MOE_DOWN_SHARED_GATED_REDUCE),
                fused_ple_engram_layer1_multi_slot_v14_sm120: opt(V14_PLE_MULTI_SLOT),
                dflash2_capture_tap_v15_sm120: opt(V15_DFLASH2_CAPTURE_TAP),
                dflash2_embed_block_bf16_v15_sm120: opt(V15_DFLASH2_EMBED_BLOCK),
                dflash2_rmsnorm_bf16_v15_sm120: opt(V15_DFLASH2_RMSNORM),
                dflash2_grouped_conv_v15_sm120: opt(V15_DFLASH2_GROUPED_CONV),
                dflash2_swiglu_bf16_v15_sm120: opt(V15_DFLASH2_SWIGLU),
                dflash2_qk_norm_rope_kv_write_v15_sm120: opt(V15_DFLASH2_QK_NORM_ROPE_KV),
                dflash2_attn_splitkv_reduce_v15_sm120: opt(V15_DFLASH2_ATTN_REDUCE),
                dflash2_candidate_selector_walk_v15_sm120: opt(V15_DFLASH2_SELECTOR_WALK),
                moe_nvfp4_down_reduce_bf16slot_v32_sm120: opt(super::V32_MOE_DOWN_BF16_SLOT),
                moe_down_grid_x: if pro6000_down.is_some() { 64 } else { 32 },
                moe_nvfp4_down_atomic_v32_sm120: pro6000_down.or_else(|| opt(super::V32_MOE_DOWN_ATOMIC)),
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
                fused_hc_up_mix_tc_b8_v18_sm120: opt(V18_HC_UP_MIX_TC_B8),
                fused_router_and_shared_gate_up_tc_b8_v18_sm120: opt(V18_ROUTER_SHARED_GU_TC_B8),
                dflash2_gemv_bf16_tc_b8_v18_sm120: opt(V18_DFLASH2_GEMV_BF16_TC_B8),
                gemv_nvfp4_lmhead_topk_fast_v19_sm120: opt(V19_LMHEAD_TOPK_FAST),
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
                v31: V31_KERNEL_ABI.map(|(name, _)| opt(name)),
                v34,
                pro6000_moe_plan,
                kv_fp8_scatter_gather_all_layers_sm120: opt(
                    "kv_fp8_scatter_gather_all_layers_sm120",
                ),
                ssm_conv_copy_all_layers_sm120: opt("ssm_conv_copy_all_layers_sm120"),
                kv_fp8_scrub_private_pages_sm120: opt("kv_fp8_scrub_private_pages_sm120"),
                copy_mapped_slices_sm120: opt("copy_mapped_slices_sm120"),
                module,
            })
        }

        pub(in crate::gpu_engine) fn v33_loaded(&self) -> bool {
            self.nvfp4_quantize_rows_fp16_v33_sm120.is_some()
                && self.dflash2_shortlist_lmhead_w4a4_v33_sm120.is_some()
                && self.fused_hc_up_mix_nvfp4_wide_v33_sm120.is_some()
                && self.moe_nvfp4_gate_up_swiglu_v33_sm120.is_some()
        }

        pub(in crate::gpu_engine) fn fp16x_caps(&self) -> Nvfp4Fp16xCaps {
            let has_small_n = self.gemv_nvfp4_fp16x_small_n_batched_sm120.is_some();
            let has_b8 = self.gemv_nvfp4_fp16x_b8_sm120.is_some();
            Nvfp4Fp16xCaps {
                has_f32_to_fp16: self.f32_to_fp16_vec.is_some(),
                has_b1: self.gemv_nvfp4_fp16x_b1_sm120.is_some(),
                has_small_n_b1: has_small_n,
                has_small_n_batched: has_small_n,
                has_lmhead_b1: self.gemv_nvfp4_lmhead_fp16x_b1_sm120.is_some(),
                has_b2: self.gemv_nvfp4_fp16x_b2_sm120.is_some(),
                has_b3: self.gemv_nvfp4_fp16x_b3_sm120.is_some(),
                has_b4_exact: self.gemv_nvfp4_fp16x_b4_exact_sm120.is_some(),
                has_b4: has_b8,
                has_b5: has_b8,
                has_b6: has_b8,
                has_b8_exact: has_b8,
                has_b8,
            }
        }

        pub(in crate::gpu_engine) fn has_v13_expert_major(&self) -> bool {
            self.moe_build_expert_groups_v13_sm120.is_some()
                && self.moe_nvfp4_gate_up_swiglu_v33_sm120.is_some()
                && self.moe_nvfp4_down_reduce_bf16slot_v32_sm120.is_some()
                && self.moe_reduce_8slots_shared_bf16_v16_sm120.is_some()
        }

        pub(in crate::gpu_engine) fn v13_loaded(&self) -> V13KernelsLoaded {
            V13KernelsLoaded {
                hc_norm_down_batched: self.fused_hc_norm_down_nvfp4_batched_v13_sm120.is_some(),
                moe_down_reduce_l2_staged: self
                    .moe_nvfp4_down_shared_gated_reduce_v14_sm120
                    .is_some(),
                moe_expert_major: self.has_v13_expert_major(),
                lmhead_topk_stoch_reduce_verify: false,
                nvfp4_gemm_per_tok_scale_prefill: false,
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
                moe_down_shared_reduce: false,
                small_n_k8192_b8: false,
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
                rmsnorm: self.dflash2_rmsnorm_bf16_v15_sm120.as_ref()?,
                grouped_conv: self.dflash2_grouped_conv_v15_sm120.as_ref()?,
                swiglu: self.dflash2_swiglu_bf16_v15_sm120.as_ref()?,
                qk_norm_rope_kv: self.dflash2_qk_norm_rope_kv_write_v15_sm120.as_ref()?,
                attn_reduce: self.dflash2_attn_splitkv_reduce_v15_sm120.as_ref()?,
                selector_walk: self.dflash2_candidate_selector_walk_v15_sm120.as_ref()?,
                gemv_fp8_tc_v17: self.dflash2_gemv_fp8_tc_b8_v17_sm120.as_ref(),
                gemv_bf16_tc_v18: self.dflash2_gemv_bf16_tc_b8_v18_sm120.as_ref()?,
                conv_rmsnorm_v19: self.dflash2_grouped_conv_rmsnorm_v19_sm120.as_ref(),
                attn_sliding_v21: self.dflash2_attn_sliding_bf16_tc_b8_v21_sm120.as_ref()?,
                conv_proj_v21: self.dflash2_conv_proj_and_grouped_conv_v21_sm120.as_ref(),
            })
        }

        pub(in crate::gpu_engine) fn has_v15_expert_major(&self) -> bool {
            self.moe_nvfp4_gate_up_swiglu_v33_sm120.is_some()
                && self.moe_nvfp4_down_reduce_bf16slot_v32_sm120.is_some()
        }

        pub(in crate::gpu_engine) fn v16_loaded(&self) -> V16KernelsLoaded {
            V16KernelsLoaded {
                dflash2_fp8_gemv: self.dflash2_gemv_fp8_tc_b8_v17_sm120.is_some(),
                shortlist_lmhead_b8: self
                    .gemv_nvfp4_shortlist_lmhead_topk_fast_v21_sm120
                    .is_some()
                    || self.dflash2_shortlist_lmhead_w4a4_v33_sm120.is_some(),
                moe_bf16_slot: self.moe_nvfp4_down_reduce_bf16slot_v32_sm120.is_some()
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
                top8_shared_down: false,
            }
        }

        pub(in crate::gpu_engine) fn v18_loaded(&self) -> V18KernelsLoaded {
            V18KernelsLoaded {
                hc_down_splitk: false,
                hc_up_mix_tc_b8: self.fused_hc_up_mix_tc_b8_v18_sm120.is_some(),
                router_shared_gu_tc_b8: self
                    .fused_router_and_shared_gate_up_tc_b8_v18_sm120
                    .is_some(),
                top8_shared_down: false,
                dflash2_gemv_bf16_tc_b8: self.dflash2_gemv_bf16_tc_b8_v18_sm120.is_some(),
                lmhead_topk_tc_b8: false,
                shortlist_lmhead_topk_tc_b8: false,
            }
        }

        pub(in crate::gpu_engine) fn v19_loaded(&self) -> V19KernelsLoaded {
            V19KernelsLoaded {
                moe_down_atomic: self.moe_nvfp4_down_atomic_v32_sm120.is_some(),
                gdn_4way_conv_tc_b8: false,
                lmhead_topk_fast: self.gemv_nvfp4_lmhead_topk_fast_v19_sm120.is_some(),
                dflash2_gemv_nvfp4_tc_b8: false,
                dflash2_gate_up_swiglu_nvfp4_tc_b8: false,
                dflash2_conv_rmsnorm: self.dflash2_grouped_conv_rmsnorm_v19_sm120.is_some(),
            }
        }

        pub(in crate::gpu_engine) fn v20_loaded(&self) -> V20KernelsLoaded {
            V20KernelsLoaded {
                top8_groups_shared_down: self.fused_top8_groups_and_shared_down_v20_sm120.is_some(),
                full_attn_decode_fp8_tc_b8: self.full_attn_decode_fp8_tc_b8_v20_sm120.is_some(),
            }
        }

        pub(in crate::gpu_engine) fn v25_loaded(&self) -> [bool; V25_KERNEL_ABI.len()] {
            self.v25_multi_slot.each_ref().map(Option::is_some)
        }

        pub(in crate::gpu_engine) fn v26_loaded(&self) -> [bool; V26_KERNEL_ABI.len()] {
            self.v26.each_ref().map(Option::is_some)
        }

        pub(in crate::gpu_engine) fn v27_loaded(&self) -> [bool; V27_KERNEL_ABI.len()] {
            self.v27.each_ref().map(Option::is_some)
        }

        pub(in crate::gpu_engine) fn v28_loaded(&self) -> [bool; V28_KERNEL_ABI.len()] {
            self.v28.each_ref().map(Option::is_some)
        }

        pub(in crate::gpu_engine) fn v29_loaded(&self) -> [bool; V29_KERNEL_ABI.len()] {
            self.v29.each_ref().map(Option::is_some)
        }

        pub(in crate::gpu_engine) fn v30_loaded(&self) -> [bool; V30_KERNEL_ABI.len()] {
            self.v30.each_ref().map(Option::is_some)
        }

        pub(in crate::gpu_engine) fn v31_loaded(&self) -> [bool; V31_KERNEL_ABI.len()] {
            self.v31.each_ref().map(Option::is_some)
        }

        pub(in crate::gpu_engine) fn has_v34_bf16_hc_prefill(&self) -> bool {
            self.grouped_gemma_rmsnorm_f32_to_bf16_quant_v34_sm120.is_some()
                && self.fused_hc_inject_rmsnorm_bf16_quant_v34_sm120.is_some()
                && self.hc_mix_reduce_bf16_multi_v34_sm120.is_some()
                && self.fused_hc_inject_combine_bf16_to_f32_v34_sm120.is_some()
        }

        pub(in crate::gpu_engine) fn has_v34_gdn_bf16_prefill(&self) -> bool {
            self.gdn_conv1d_silu_bf16_io_v34_sm120.is_some()
                && self.gdn_prefill_tc_chunk16_prep_bf16ws_v34_sm120.is_some()
                && self.gdn_recur_2warp_bf16ws_v34_sm120.is_some()
                && self.gdn_gate.is_some()
        }

        pub(in crate::gpu_engine) fn has_v26_w4a4_moe(&self) -> bool {
            [V26_NVFP4_QUANTIZE_ROWS, V26_MOE_PLAN_TILES, V26_MOE_W4A4_GATE_UP, V26_MOE_W4A4_DOWN]
                .iter()
                .all(|&i| self.v26[i].is_some())
        }

        pub(in crate::gpu_engine) fn has_v26_qsa_verify(&self) -> bool {
            self.v26[V26_QSA_SPARSE_VERIFY].is_some()
        }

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

        pub(in crate::gpu_engine) fn has_v27_fused_lmhead(&self) -> bool {
            self.v26[V26_NVFP4_QUANTIZE_ROWS].is_some()
                && self.v30[V30_LMHEAD_W4A4_TOPK32].is_some()
        }

        pub(in crate::gpu_engine) fn has_v27_gdn_tc(&self) -> bool {
            self.v27[V27_GDN_PREP].is_some() && self.v28[V28_GDN_RECUR].is_some()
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

        pub(in crate::gpu_engine) fn has_v34_dflash2_tree(&self) -> bool {
            self.gdn_in_proj_4way_conv_tc_b8_tree_v34_sm120.is_some()
                && self.gdn_verify_pingpong_rmsnorm_gate_tree_v34_sm120.is_some()
                && self.full_attn_decode_fp8_tc_b8_tree_v34_sm120.is_some()
        }

        pub(in crate::gpu_engine) fn gdn_in_proj_4way_conv_launch<'a>(
            &'a self,
            ctx: &DenseCtx<'_>,
            b: i32,
            n: (i32, i32, i32, i32),
            k: i32,
        ) -> Option<(&'a CudaFunction, LaunchDims)> {
            let (n_qkv, n_z, n_a, n_b) = n;
            if ctx.tree_alt7
                && b == 8
                && let Some(tree_fn) = self.gdn_in_proj_4way_conv_tc_b8_tree_v34_sm120.as_ref()
            {
                return Some((
                    tree_fn,
                    v19_gdn_4way_tc_launch(n_qkv as usize, n_z as usize, n_a as usize, n_b as usize),
                ));
            }
            if let Some(tc) = self.fused_gdn_in_proj_4way_conv_tc_b8_v17_sm120.as_ref()
                && should_use_v17_gdn_4way(
                    ctx.v17_gate(),
                    ctx.use_sm120,
                    b,
                    (n_qkv, n_z),
                    k,
                    false,
                    true,
                )
            {
                return Some((
                    tc,
                    v17_gdn_4way_tc_launch(n_qkv as usize, n_z as usize, n_a as usize, n_b as usize),
                ));
            }
            let legacy = match select_fused_proj_batch_variant(
                b,
                self.fused_gdn_in_proj_4way_conv_b1_sm120.is_some(),
                self.fused_gdn_in_proj_4way_conv_b2_sm120.is_some(),
                self.fused_gdn_in_proj_4way_conv_b4_sm120.is_some(),
                false,
                false,
            )? {
                FusedProjBatchVariant::B1 => self.fused_gdn_in_proj_4way_conv_b1_sm120.as_ref()?,
                FusedProjBatchVariant::B2 => self.fused_gdn_in_proj_4way_conv_b2_sm120.as_ref()?,
                FusedProjBatchVariant::B4 => self.fused_gdn_in_proj_4way_conv_b4_sm120.as_ref()?,
                FusedProjBatchVariant::B8 | FusedProjBatchVariant::Generic => return None,
            };
            let blocks = (n_qkv as u32).div_ceil(4)
                + (n_z as u32).div_ceil(4)
                + n_a as u32
                + n_b as u32;
            Some((legacy, ((blocks, 1, 1), (128, 1, 1))))
        }

        pub(in crate::gpu_engine) fn qkv_proj_3way_launch(
            &self,
            tc_gate: V17TcGate,
            use_sm120: bool,
            b: i32,
            n: (i32, i32, i32),
            k: i32,
        ) -> Option<(&CudaFunction, LaunchDims)> {
            if let Some(tc) = self.fused_qkv_proj_3way_tc_b8_v17_sm120.as_ref()
                && should_use_v17_qkv_3way(tc_gate, use_sm120, b, n, k, true)
            {
                return Some((
                    tc,
                    v17_qkv_3way_tc_launch(n.0 as usize, n.1 as usize, n.2 as usize),
                ));
            }
            let legacy = match select_fused_proj_batch_variant(
                b,
                self.fused_qkv_proj_3way_b1_sm120.is_some(),
                self.fused_qkv_proj_3way_b2_sm120.is_some(),
                self.fused_qkv_proj_3way_b4_sm120.is_some(),
                false,
                false,
            )? {
                FusedProjBatchVariant::B1 => self.fused_qkv_proj_3way_b1_sm120.as_ref()?,
                FusedProjBatchVariant::B2 => self.fused_qkv_proj_3way_b2_sm120.as_ref()?,
                FusedProjBatchVariant::B4 => self.fused_qkv_proj_3way_b4_sm120.as_ref()?,
                FusedProjBatchVariant::B8 | FusedProjBatchVariant::Generic => return None,
            };
            let blocks = (n.0 as u32).div_ceil(4)
                + (n.1 as u32).div_ceil(4)
                + (n.2 as u32).div_ceil(4);
            Some((legacy, ((blocks, 1, 1), (128, 1, 1))))
        }

        pub(in crate::gpu_engine) fn v15_loaded(&self) -> V15KernelsLoaded {
            V15KernelsLoaded {
                moe_expert_major_v15: self.has_v15_expert_major(),
                dflash2_suite: self.dflash2_kernels().is_some(),
            }
        }

        pub(in crate::gpu_engine) fn supports_fp8_kv(&self) -> bool {
            self.full_attn_prep_mrope_kv_fp8_d256.is_some()
                && self.full_attn_flash_fp8_tc_prefill_d256_sm120.is_some()
                && self.fused_full_attn_decode_fp8_d256.is_some()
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

        pub(in crate::gpu_engine) fn supports_fp8_devpos(&self) -> bool {
            self.full_attn_prep_mrope_kv_fp8_d256_devpos.is_some()
                && self
                    .fused_full_attn_decode_fp8_d256_batched_devpos
                    .is_some()
                && (self.full_attn_splitkv_reduce_fp16_d256.is_some()
                    || self.full_attn_splitkv_reduce_d256.is_some())
        }
    }

    pub(in crate::gpu_engine) struct Dflash2Kernels<'a> {
        pub(in crate::gpu_engine) embed_block: &'a CudaFunction,
        pub(in crate::gpu_engine) rmsnorm: &'a CudaFunction,
        pub(in crate::gpu_engine) grouped_conv: &'a CudaFunction,
        pub(in crate::gpu_engine) swiglu: &'a CudaFunction,
        pub(in crate::gpu_engine) qk_norm_rope_kv: &'a CudaFunction,
        pub(in crate::gpu_engine) attn_reduce: &'a CudaFunction,
        pub(in crate::gpu_engine) selector_walk: &'a CudaFunction,
        pub(in crate::gpu_engine) gemv_fp8_tc_v17: Option<&'a CudaFunction>,
        pub(in crate::gpu_engine) gemv_bf16_tc_v18: &'a CudaFunction,
        pub(in crate::gpu_engine) conv_rmsnorm_v19: Option<&'a CudaFunction>,
        pub(in crate::gpu_engine) attn_sliding_v21: &'a CudaFunction,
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
                concurrent_sampled_ids: f(CONCURRENT_TOPK_ROWS)?,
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
        pub(in crate::gpu_engine) v14_mega_fusion: bool,
        pub(in crate::gpu_engine) tree_alt7: bool,
        pub(in crate::gpu_engine) long_ctx_gqa_decode: bool,
        pub(in crate::gpu_engine) multi_slot: Option<MultiSlotLayer<'a>>,
        pub(in crate::gpu_engine) dflash2_taps_bf16: u64,
        pub(in crate::gpu_engine) cublaslt_min_b: i32,
        pub(in crate::gpu_engine) cublaslt_pad_y: u64,
        pub(in crate::gpu_engine) cublaslt_projs: bool,
        pub(in crate::gpu_engine) v17_tc: bool,
        pub(in crate::gpu_engine) v17_tc_min_b: i32,
        pub(in crate::gpu_engine) v18_tc: bool,
        pub(in crate::gpu_engine) v19: bool,
        pub(in crate::gpu_engine) v20: bool,
        pub(in crate::gpu_engine) v20_attn_tc: bool,
        pub(in crate::gpu_engine) router_done: u64,
        pub(in crate::gpu_engine) v21_hc_fused: bool,
        pub(in crate::gpu_engine) v21_dflash2: bool,
        pub(in crate::gpu_engine) v21_dflash2_conv: bool,
        pub(in crate::gpu_engine) hc_low_fp16: u64,
        pub(in crate::gpu_engine) hc_down_up_done: u64,
        pub(in crate::gpu_engine) sm_grid: SmGridConfig,
        pub(in crate::gpu_engine) w4a4_prefill_min_b: usize,
        pub(in crate::gpu_engine) v27_gdn_tc: bool,
        pub(in crate::gpu_engine) v28: V28Switches,
        pub(in crate::gpu_engine) v29: V29Switches,
        pub(in crate::gpu_engine) v30: V30Switches,
        pub(in crate::gpu_engine) v31_moe_m64: bool,
        pub(in crate::gpu_engine) qsa: Option<QsaLayerCtx<'a>>,
        pub(in crate::gpu_engine) layer_prof: Option<&'a VerifyLayerProfiler>,
        pub(in crate::gpu_engine) ple_engram_fp16_ready: bool,
    }

    impl DenseCtx<'_> {
        pub(in crate::gpu_engine) fn v17_gate(&self) -> V17TcGate {
            V17TcGate {
                enabled: self.v17_tc,
                min_b: self.v17_tc_min_b,
            }
        }

        pub(in crate::gpu_engine) fn v19_gate(&self) -> V17TcGate {
            V17TcGate {
                enabled: self.v19,
                min_b: self.v17_tc_min_b,
            }
        }
    }

    const _: () = assert!(std::mem::size_of::<MultiSlotLayer>() <= 256);

    #[derive(Clone, Copy)]
    pub(in crate::gpu_engine) enum MultiSlotLayer<'a> {
        Gdn {
            ssm_ptr_table: u64,
            conv_ptr_table: u64,
            conv_tickets: u64,
        },
        Attn {
            k_pages: u64,
            k_scales: u64,
            v_pages: u64,
            v_scales: u64,
            page_tables: u64,
            seq_lens: u64,
            max_pages_per_seq: i32,
        },
        GdnVerify(GdnVerifyLayer),
        AttnVerify(AttnVerifyLayer),
        MixedGdn {
            decode_c: i32,
            ssm_ptr_table: u64,
            conv_ptr_table: u64,
            conv_tickets: u64,
        },
        MixedAttn {
            decode_c: i32,
            k_pages: u64,
            k_scales: u64,
            v_pages: u64,
            v_scales: u64,
            page_tables: u64,
            seq_lens: u64,
            max_pages_per_seq: i32,
            v25_decode: Option<(u64, u32, u64, u64, u64)>,
        },
        BatchedPrefillGdn {
            decode_c: i32,
            ssm_ptr_table: u64,
            conv_ptr_table: u64,
            conv_tickets: u64,
            slices: &'a [BatchedPrefillGdnSlice],
        },
        BatchedPrefillAttn {
            decode_c: i32,
            k_pages: u64,
            v_pages: u64,
            k_scales: u64,
            v_scales: u64,
            page_tables: u64,
            seq_lens: u64,
            max_pages_per_seq: i32,
            slices: &'a [BatchedPrefillAttnSlice],
            scatter: Option<(u64, u64)>,
        },
    }

    #[derive(Clone, Copy, Default)]
    pub(in crate::gpu_engine) struct BatchedPrefillGdnSlice {
        pub(in crate::gpu_engine) row_offset: usize,
        pub(in crate::gpu_engine) len: usize,
        pub(in crate::gpu_engine) ssm_ptr: u64,
        pub(in crate::gpu_engine) conv_ptr: u64,
    }

    #[derive(Clone, Copy, Default)]
    pub(in crate::gpu_engine) struct BatchedPrefillAttnSlice {
        pub(in crate::gpu_engine) row_offset: usize,
        pub(in crate::gpu_engine) len: usize,
        pub(in crate::gpu_engine) num_pages: usize,
        pub(in crate::gpu_engine) page_table: [u32; 32],
    }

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
        pub(in crate::gpu_engine) conv_ptr_table: u64,
        pub(in crate::gpu_engine) ssm_live_table: u64,
        pub(in crate::gpu_engine) ssm_alt_table: u64,
        pub(in crate::gpu_engine) conv_hist: u64,
        pub(in crate::gpu_engine) deferred: Option<GdnDeferredReplayPtrs>,
        pub(in crate::gpu_engine) head_done: u64,
        pub(in crate::gpu_engine) c: i32,
        pub(in crate::gpu_engine) k: i32,
        pub(in crate::gpu_engine) max_log_steps: i32,
    }

    #[derive(Clone, Copy)]
    pub(in crate::gpu_engine) struct AttnVerifyLayer {
        pub(in crate::gpu_engine) k_pages: u64,
        pub(in crate::gpu_engine) k_scales: u64,
        pub(in crate::gpu_engine) v_pages: u64,
        pub(in crate::gpu_engine) v_scales: u64,
        pub(in crate::gpu_engine) page_tables: u64,
        pub(in crate::gpu_engine) seq_lens: u64,
        pub(in crate::gpu_engine) max_pages_per_seq: i32,
        pub(in crate::gpu_engine) c: i32,
        pub(in crate::gpu_engine) k: i32,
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
        pub(in crate::gpu_engine) out_mode: DecodeOutputMode,
        pub(in crate::gpu_engine) req_seed: u64,
    }

    pub(in crate::gpu_engine) struct VramToolState {
        pub(in crate::gpu_engine) payload_dev: DeviceBuffer,
    }

    pub(in crate::gpu_engine) struct DecodeGraphSet {
        pub(in crate::gpu_engine) segments: Vec<CapturedGraph>,
        pub(in crate::gpu_engine) tail: CapturedGraph,
        pub(in crate::gpu_engine) tail_no_lmhead: CapturedGraph,
    }

    #[derive(Default)]
    pub(in crate::gpu_engine) struct SingleGraphSlot {
        pub(in crate::gpu_engine) logits_only: Option<CapturedGraph>,
        pub(in crate::gpu_engine) greedy_top1: Option<CapturedGraph>,
        pub(in crate::gpu_engine) stochastic_top32: Option<CapturedGraph>,
    }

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
        bytes.as_chunks::<2>().0.iter().copied().map(u16::from_le_bytes).collect()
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

    pub(in crate::gpu_engine) struct PiecewisePrefillGraph {
        pub(in crate::gpu_engine) layer0: CapturedGraph,
        pub(in crate::gpu_engine) hc_after_l0: HcPingPongState,
        pub(in crate::gpu_engine) pieces: Vec<(CapturedGraph, HcPingPongState)>,
        pub(in crate::gpu_engine) final_post: Option<(CapturedGraph, HcPingPongState)>,
    }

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

    pub(in crate::gpu_engine) struct Dflash2Pacing {
        pub(in crate::gpu_engine) adaptive: AdaptiveDflash2State,
        pub(in crate::gpu_engine) in_b4: bool,
        pub(in crate::gpu_engine) shortlist: Dflash2ShortlistGuard,
        pub(in crate::gpu_engine) cost: crate::gpu_engine::DraftCostEstimator,
        pub(in crate::gpu_engine) solo_window: Option<crate::gpu_engine::SoloDraftWindow>,
        pub(in crate::gpu_engine) think_open_at_start: bool,
        pub(in crate::gpu_engine) round_pending: Option<usize>,
    }

    impl Dflash2Pacing {
        pub(in crate::gpu_engine) fn for_request(think_open_at_start: bool) -> Self {
            Self {
                adaptive: AdaptiveDflash2State::default(),
                in_b4: false,
                shortlist: Dflash2ShortlistGuard::new(true),
                cost: crate::gpu_engine::DraftCostEstimator::from_env(),
                solo_window: None,
                think_open_at_start,
                round_pending: None,
            }
        }
    }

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

    pub(in crate::gpu_engine) struct GpuTraceRing {
        pub(in crate::gpu_engine) ring: UmaDeviceOrVmmBuffer,
        pub(in crate::gpu_engine) round_ptr: u64,
    }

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
        backend.synchronize()?;
        Ok(Some(GpuTraceRing { ring, round_ptr }))
    }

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

    pub(in crate::gpu_engine) struct ConcurrentBatching {
        pub(in crate::gpu_engine) scheduler: ConcurrentScheduler,
        pub(in crate::gpu_engine) plan: SlotCapacityPlan,
        pub(in crate::gpu_engine) pool: ConcurrentGpuPool,
    }

    pub(in crate::gpu_engine) struct ConcurrentDecodeGraph {
        pub(in crate::gpu_engine) graph: CapturedGraph,
        pub(in crate::gpu_engine) ple_states: Vec<u64>,
        pub(in crate::gpu_engine) final_x_fp16: Option<u64>,
    }

    pub(in crate::gpu_engine) fn calibrate_globaltimer(backend: &CudaBackend, calib: &CudaFunction) -> Result<f64> {
        let out = backend.alloc_device_bytes(16)?;
        let mut p_out = out.device_ptr();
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
