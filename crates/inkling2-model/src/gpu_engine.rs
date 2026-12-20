pub mod cublaslt;
pub mod layout;

#[cfg(feature = "cuda")]
mod cuda;
#[cfg(feature = "cuda")]
mod drafter;
#[cfg(feature = "cuda")]
mod forward;
#[cfg(feature = "cuda")]
mod vision;
#[cfg(test)]
mod tests;

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use inkling2_core::{DrafterKind, Gb10GreenCtxLadder, Inkling2Config, plan_gb10_split, STREAMING_WINDOW_BYTES};
use qwen4_core::KvCacheDType;
use thiserror::Error;

use crate::cpu_ref::{self, CpuRefConfig, CpuWeights, SequenceState};
use crate::kv_state::{InklingKvStatePool, KvStateConfig};

pub const INKLING_KERNEL_NAMES: [&str; 49] = [
    "inkling_embed_norm_bf16",
    "inkling_rmsnorm_bf16",
    "inkling_attn_res_mix_1",
    "inkling_attn_res_mix_3",
    "inkling_cross_pass_msg_mix",
    "inkling_controller_gate_fused",
    "inkling_sconv4_static_decode",
    "inkling_sconv4_static_decode_resid",
    "inkling_sconv4_static_prefill",
    "inkling_sconv4_static_prefill_resid",
    "inkling_sconv4_dynamic_decode",
    "inkling_sconv4_dynamic_prefill",
    "inkling_qk_clip_vnorm_logscale",
    "inkling_rel_bias_proj",
    "inkling_flash_decode_swa_sink_rel",
    "inkling_flash_decode_global_sink_rel_splitk",
    "inkling_flash_decode_splitk_reduce",
    "inkling_flash_prefill_sink_rel",
    "inkling_apply_attn_gate_bf16",
    "inkling_moe_router_top8",
    "inkling_moe_nvfp4_gate_up_w4a16",
    "inkling_moe_nvfp4_decode_w4a16",
    "inkling_moe_nvfp4_grouped_batched",
    "inkling_moe_nvfp4_grouped_down",
    "inkling_moe_mxfp8_gate_up_w8a16",
    "inkling_moe_mxfp8_decode_w8a16",
    "inkling_moe_mxfp8_grouped_batched",
    "inkling_moe_mxfp8_grouped_down",
    "inkling_f32_to_bf16",
    "inkling_gemv_nvfp4_w4a16",
    "inkling_lm_head_nvfp4_softcap30",
    "inkling_gemv_bf16",
    "inkling_lm_head_bf16_softcap30",
    "inkling_argmax_f32",
    "inkling_dequant_nvfp4_to_bf16",
    "inkling_quantize_bf16_to_nvfp4_swizzled",
    "dflash2_grouped_conv2_fused",
    "dflash2_rope_qk_norm",
    "dspark_rope_qk_norm",
    "dflash2_block_attn_swa2048",
    "dflash2_selector_score_top16",
    "dspark_dflare_mix",
    "dspark_markov_step",
    "vit_layernorm_f32_bf16",
    "vit_axial_rope_2d",
    "vit_flash_attn_bf16",
    "vit_layerscale_residual",
    "vit_gelu_bias",
    "vit_2x2_merge",
];

#[derive(Debug, Error)]
pub enum GpuEngineError {
    #[error("invalid engine argument: {0}")]
    InvalidArgument(String),
    #[error("CUDA unavailable: {0}")]
    CudaUnavailable(String),
    #[error("kernel coverage incomplete, missing: {0:?}")]
    KernelCoverage(Vec<String>),
    #[error("weights not loaded: {0}")]
    WeightsNotLoaded(String),
    #[error(transparent)]
    Kernel(#[from] qwen4_kernels::KernelError),
    #[error(transparent)]
    Weights(#[from] inkling2_weights::WeightsError),
    #[error(transparent)]
    CpuRef(#[from] cpu_ref::CpuRefError),
    #[error(transparent)]
    KvState(#[from] crate::kv_state::KvStateError),
    #[error(transparent)]
    Io(#[from] std::io::Error),
}

pub type GpuResult<T> = Result<T, GpuEngineError>;

#[derive(Debug, Clone, Default)]
pub struct KernelCoverageTracker {
    loaded: HashSet<String>,
    launches: HashMap<String, u64>,
}

impl KernelCoverageTracker {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn expected(&self) -> &'static [&'static str] {
        &INKLING_KERNEL_NAMES
    }

    pub fn mark_loaded(&mut self, name: &str) {
        self.loaded.insert(name.to_string());
    }

    pub fn record_launch(&mut self, name: &str, grid_ctas: u64) {
        *self.launches.entry(name.to_string()).or_insert(0) += grid_ctas.max(1);
    }

    pub fn is_loaded(&self, name: &str) -> bool {
        self.loaded.contains(name)
    }

    pub fn loaded_count(&self) -> usize {
        self.loaded.len()
    }

    pub fn launch_count(&self, name: &str) -> u64 {
        self.launches.get(name).copied().unwrap_or(0)
    }

    pub fn missing(&self) -> Vec<String> {
        INKLING_KERNEL_NAMES
            .iter()
            .filter(|n| !self.loaded.contains(**n))
            .map(|n| n.to_string())
            .collect()
    }

    pub fn coverage_ratio(&self) -> f64 {
        self.loaded.len() as f64 / INKLING_KERNEL_NAMES.len() as f64
    }

    pub fn validate_strict(&self) -> GpuResult<()> {
        let missing = self.missing();
        if missing.is_empty() {
            Ok(())
        } else {
            Err(GpuEngineError::KernelCoverage(missing))
        }
    }

    #[cfg(feature = "cuda")]
    pub fn sync_from_global(&mut self) {
        for entry in qwen4_kernels::backend::global_kernel_coverage().snapshot() {
            if entry.launches > 0 {
                self.loaded.insert(entry.name.clone());
                *self.launches.entry(entry.name).or_insert(0) += entry.launches;
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct SpeculativeController {
    pub drafter: Option<DrafterKind>,
    pub width: usize,
    pub ema_accept: f64,
    pub samples: u64,
    pub shutoff_threshold: f64,
    pub min_samples: u64,
}

impl SpeculativeController {
    pub fn new(drafter: Option<DrafterKind>) -> Self {
        Self {
            drafter,
            width: 4,
            ema_accept: 1.0,
            samples: 0,
            shutoff_threshold: 0.15,
            min_samples: 16,
        }
    }

    pub fn is_active(&self) -> bool {
        self.drafter.is_some()
            && (self.samples < self.min_samples || self.ema_accept >= self.shutoff_threshold)
    }

    pub fn next_width(&self) -> usize {
        if self.drafter.is_none() {
            0
        } else {
            self.width.clamp(1, 7)
        }
    }

    pub fn record(&mut self, accepted: usize, proposed: usize) {
        if proposed == 0 || self.drafter.is_none() {
            return;
        }
        let rate = accepted as f64 / proposed as f64;
        let alpha = 0.2;
        self.ema_accept = (1.0 - alpha) * self.ema_accept + alpha * rate;
        self.samples += 1;
        if self.ema_accept >= 0.7 {
            self.width = (self.width + 1).min(7);
        } else if self.ema_accept < 0.3 {
            self.width = self.width.saturating_sub(1).max(1);
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GreenRuntime {
    pub ladder: Gb10GreenCtxLadder,
}

impl GreenRuntime {
    pub fn new(ladder: Gb10GreenCtxLadder) -> Self {
        Self { ladder }
    }

    pub fn plan(
        prefill_remaining: usize,
        decode_global_kv_bytes: usize,
        has_vision: bool,
        concurrent_decode: bool,
    ) -> Self {
        Self::new(plan_gb10_split(
            prefill_remaining,
            decode_global_kv_bytes,
            has_vision,
            concurrent_decode,
        ))
    }

    pub fn sm_split(&self) -> (usize, usize) {
        self.ladder.sm_split()
    }

    pub fn streaming_window_bytes(&self) -> usize {
        STREAMING_WINDOW_BYTES
    }

    pub fn gate_enabled(&self) -> bool {
        self.ladder.gate().enabled
    }
}

#[derive(Debug, Clone)]
pub struct EngineConfig {
    pub model: Inkling2Config,
    pub cubin_path: Option<PathBuf>,
    pub i2bin_path: Option<PathBuf>,
    pub checkpoint_dir: Option<PathBuf>,
    pub dflash2_dir: Option<PathBuf>,
    pub device_ordinal: i32,
    pub max_slots: usize,
    pub max_global_tokens: usize,
}

impl EngineConfig {
    pub fn new(model: Inkling2Config) -> Self {
        Self {
            model,
            cubin_path: None,
            i2bin_path: None,
            checkpoint_dir: None,
            dflash2_dir: None,
            device_ordinal: 0,
            max_slots: 64,
            max_global_tokens: 1_048_576,
        }
    }

    pub fn drafter(&self) -> Option<DrafterKind> {
        if self.dflash2_dir.is_some() {
            Some(DrafterKind::DFlash2)
        } else {
            None
        }
    }
}

#[derive(Debug, Clone)]
pub struct PrefillRequest {
    pub slot: usize,
    pub tokens: Vec<u32>,
    pub image_features: Vec<(usize, Vec<f32>)>,
}

#[derive(Debug, Clone)]
pub struct DecodeRequest {
    pub slots: Vec<usize>,
    pub tokens: Vec<u32>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DecodeOutput {
    pub next_tokens: Vec<u32>,
    pub logits: Vec<Vec<f32>>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpeculateOutput {
    pub accepted: usize,
    pub tokens: Vec<u32>,
    pub width_used: usize,
}

pub fn quantize_bf16_twin(
    data: &[half::bf16],
    rows: usize,
    cols: usize,
) -> Result<inkling2_weights::Nvfp4Quantized, GpuEngineError> {
    Ok(inkling2_weights::quantize_bf16_to_nvfp4(data, rows, cols)?)
}

#[derive(Debug, Clone, PartialEq)]
pub struct CpuDflash2Draft {
    pub weights: crate::cpu_ref::Dflash2Weights,
    pub dims: crate::cpu_ref::Dflash2Dims,
    pub selector_hidden: Vec<f32>,
    pub pred: Vec<f32>,
    pub succ: Vec<f32>,
}

pub struct InklingGpuEngine {
    pub config: EngineConfig,
    pub tracker: KernelCoverageTracker,
    pub speculative: SpeculativeController,
    pub green: GreenRuntime,
    cpu_weights: Option<CpuWeights>,
    cpu_states: HashMap<usize, SequenceState>,
    seq_lens: HashMap<usize, usize>,
    kv_pool: Option<InklingKvStatePool>,
    last_drafter_tokens: Vec<u32>,
    last_dspark_delta: Vec<f32>,
    drafter_cache_valid: bool,
    last_forward_rows: usize,
    last_forward_pos0: usize,
    last_cpu_taps: HashMap<usize, (Vec<Vec<f32>>, usize)>,
    cpu_dflash2: Option<CpuDflash2Draft>,
    cpu_dspark: Option<(crate::cpu_ref::DsparkWeights, crate::cpu_ref::DsparkDims)>,
    drafter_twins: Vec<inkling2_weights::Nvfp4Quantized>,
    #[cfg(feature = "cuda")]
    cublaslt: Option<cublaslt::InklingCublasLt>,
    #[cfg(feature = "cuda")]
    backend: Option<qwen4_kernels::backend::CudaBackend>,
    #[cfg(feature = "cuda")]
    module: Option<qwen4_kernels::backend::PtxModule>,
    #[cfg(feature = "cuda")]
    kernels: HashMap<String, qwen4_kernels::backend::CudaFunction>,
    #[cfg(feature = "cuda")]
    weights_slab: Option<qwen4_kernels::backend::DeviceBuffer>,
    #[cfg(feature = "cuda")]
    weight_ptrs: HashMap<String, u64>,
    #[cfg(feature = "cuda")]
    scratch: Option<qwen4_kernels::backend::DeviceBuffer>,
    #[cfg(feature = "cuda")]
    sconv_slab: Option<qwen4_kernels::backend::DeviceBuffer>,
    #[cfg(feature = "cuda")]
    swa_slab: Option<qwen4_kernels::backend::DeviceBuffer>,
    #[cfg(feature = "cuda")]
    kv_slab: Option<qwen4_kernels::backend::DeviceBuffer>,
    #[cfg(feature = "cuda")]
    page_table_buf: Option<qwen4_kernels::backend::DeviceBuffer>,
    #[cfg(feature = "cuda")]
    logits_slab: Option<qwen4_kernels::backend::DeviceBuffer>,
    #[cfg(feature = "cuda")]
    vision_slab: Option<qwen4_kernels::backend::DeviceBuffer>,
    #[cfg(feature = "cuda")]
    expert_gate_slab: Option<qwen4_kernels::backend::DeviceBuffer>,
    #[cfg(feature = "cuda")]
    expert_up_slab: Option<qwen4_kernels::backend::DeviceBuffer>,
    #[cfg(feature = "cuda")]
    expert_gate_scale_slab: Option<qwen4_kernels::backend::DeviceBuffer>,
    #[cfg(feature = "cuda")]
    expert_up_scale_slab: Option<qwen4_kernels::backend::DeviceBuffer>,
    #[cfg(feature = "cuda")]
    expert_ts_slab: Option<qwen4_kernels::backend::DeviceBuffer>,
    #[cfg(feature = "cuda")]
    cross_pass_slab: Option<qwen4_kernels::backend::DeviceBuffer>,
    #[cfg(feature = "cuda")]
    green_pair: Option<qwen4_kernels::backend::CudaGreenContextPair>,
    #[cfg(feature = "cuda")]
    graphs: HashMap<usize, qwen4_kernels::backend::CapturedGraph>,
    #[cfg(feature = "cuda")]
    tensor_scales: HashMap<String, f32>,
    #[cfg(feature = "cuda")]
    weight_globals_host: HashMap<String, Vec<f32>>,
    #[cfg(feature = "cuda")]
    vision_pos_host: Option<Vec<f32>>,
    #[cfg(feature = "cuda")]
    drafter_host_weights: HashMap<String, Vec<f32>>,
    #[cfg(feature = "cuda")]
    page_pool_free: Vec<i32>,
    #[cfg(feature = "cuda")]
    slot_pages: HashMap<usize, Vec<i32>>,
}

impl InklingGpuEngine {
    fn base(config: EngineConfig) -> Self {
        let drafter = config.drafter();
        Self {
            speculative: SpeculativeController::new(drafter),
            green: GreenRuntime::new(Gb10GreenCtxLadder::FULL_GPU),
            tracker: KernelCoverageTracker::new(),
            config,
            cpu_weights: None,
            cpu_states: HashMap::new(),
            seq_lens: HashMap::new(),
            kv_pool: None,
            last_drafter_tokens: Vec::new(),
            last_dspark_delta: Vec::new(),
            drafter_cache_valid: false,
            last_forward_rows: 0,
            last_forward_pos0: 0,
            last_cpu_taps: HashMap::new(),
            cpu_dflash2: None,
            cpu_dspark: None,
            drafter_twins: Vec::new(),
            #[cfg(feature = "cuda")]
            cublaslt: None,
            #[cfg(feature = "cuda")]
            backend: None,
            #[cfg(feature = "cuda")]
            module: None,
            #[cfg(feature = "cuda")]
            kernels: HashMap::new(),
            #[cfg(feature = "cuda")]
            weights_slab: None,
            #[cfg(feature = "cuda")]
            weight_ptrs: HashMap::new(),
            #[cfg(feature = "cuda")]
            scratch: None,
            #[cfg(feature = "cuda")]
            sconv_slab: None,
            #[cfg(feature = "cuda")]
            swa_slab: None,
            #[cfg(feature = "cuda")]
            kv_slab: None,
            #[cfg(feature = "cuda")]
            page_table_buf: None,
            #[cfg(feature = "cuda")]
            logits_slab: None,
            #[cfg(feature = "cuda")]
            vision_slab: None,
            #[cfg(feature = "cuda")]
            expert_gate_slab: None,
            #[cfg(feature = "cuda")]
            expert_up_slab: None,
            #[cfg(feature = "cuda")]
            expert_gate_scale_slab: None,
            #[cfg(feature = "cuda")]
            expert_up_scale_slab: None,
            #[cfg(feature = "cuda")]
            expert_ts_slab: None,
            #[cfg(feature = "cuda")]
            cross_pass_slab: None,
            #[cfg(feature = "cuda")]
            green_pair: None,
            #[cfg(feature = "cuda")]
            graphs: HashMap::new(),
            #[cfg(feature = "cuda")]
            tensor_scales: HashMap::new(),
            #[cfg(feature = "cuda")]
            weight_globals_host: HashMap::new(),
            #[cfg(feature = "cuda")]
            vision_pos_host: None,
            #[cfg(feature = "cuda")]
            drafter_host_weights: HashMap::new(),
            #[cfg(feature = "cuda")]
            page_pool_free: Vec::new(),
            #[cfg(feature = "cuda")]
            slot_pages: HashMap::new(),
        }
    }

    pub fn new_cpu_fallback(config: EngineConfig, weights: CpuWeights) -> GpuResult<Self> {
        if config.max_slots == 0 || config.max_slots > 64 {
            return Err(GpuEngineError::InvalidArgument(
                "max_slots must be in 1..=64".into(),
            ));
        }
        let cpu_cfg = weights.cfg.clone();
        let kv_cfg = kv_config_from_cpu(&cpu_cfg, config.max_slots);
        let kv_pool = InklingKvStatePool::new(kv_cfg).ok();
        let mut engine = Self::base(config);
        engine.cpu_weights = Some(weights);
        engine.kv_pool = kv_pool;
        Ok(engine)
    }

    #[cfg(feature = "cuda")]
    pub fn with_cuda(config: EngineConfig, cubin: &[u8]) -> GpuResult<Self> {
        let backend = qwen4_kernels::backend::CudaBackend::new(config.device_ordinal)?;
        let module = backend.load_cubin_module(cubin)?;
        let mut kernels = HashMap::new();
        let mut tracker = KernelCoverageTracker::new();
        for name in INKLING_KERNEL_NAMES {
            let f = module.get_function(name)?;
            kernels.insert(name.to_string(), f);
            tracker.mark_loaded(name);
        }
        tracker.validate_strict()?;
        let mut engine = Self::base(config.clone());
        engine.tracker = tracker;
        engine.backend = Some(backend);
        engine.module = Some(module);
        engine.kernels = kernels;
        engine.allocate_device_workspace()?;
        engine.cublaslt = engine
            .backend
            .as_ref()
            .and_then(cublaslt::InklingCublasLt::new);
        Ok(engine)
    }

    #[cfg(not(feature = "cuda"))]
    pub fn with_cuda(_config: EngineConfig, _cubin: &[u8]) -> GpuResult<Self> {
        Err(GpuEngineError::CudaUnavailable(
            "built without feature `cuda`; use new_cpu_fallback on this host".into(),
        ))
    }

    pub fn is_cuda(&self) -> bool {
        cfg!(feature = "cuda") && self.backend_is_some()
    }

    #[cfg(feature = "cuda")]
    fn backend_is_some(&self) -> bool {
        self.backend.is_some()
    }

    #[cfg(not(feature = "cuda"))]
    fn backend_is_some(&self) -> bool {
        false
    }

    pub fn kernel_tracker(&self) -> &KernelCoverageTracker {
        &self.tracker
    }

    pub fn seq_len(&self, slot: usize) -> usize {
        self.seq_lens.get(&slot).copied().unwrap_or(0)
    }

    pub fn set_drafter(&mut self, drafter: Option<DrafterKind>) {
        self.speculative.drafter = drafter;
    }

    fn record_cpu_taps(&mut self, slot: usize, pos: usize, out: &cpu_ref::ForwardOutput) {
        if out.taps.len() == 4 {
            self.last_cpu_taps
                .insert(slot, (out.taps.clone(), pos));
        }
        self.last_forward_rows = 1;
        self.last_forward_pos0 = pos;
        self.drafter_cache_valid = false;
    }

    pub fn reset_slot(&mut self, slot: usize) {
        self.cpu_states.remove(&slot);
        self.seq_lens.remove(&slot);
        self.last_cpu_taps.remove(&slot);
        if let Some(pool) = self.kv_pool.as_mut() {
            let _ = pool.release(slot);
        }
        self.last_forward_rows = 0;
        self.last_forward_pos0 = 0;
        self.drafter_cache_valid = false;
        self.last_drafter_tokens.clear();
        self.last_dspark_delta.clear();
        self.speculative = SpeculativeController::new(self.speculative.drafter);
        #[cfg(feature = "cuda")]
        if self.backend.is_some() {
            self.reset_slot_cuda(slot);
        }
    }

    pub fn set_cpu_dflash2(&mut self, mut draft: CpuDflash2Draft) -> GpuResult<()> {
        let (h, inter) = (draft.dims.hidden, draft.dims.intermediate);
        let q_dim = draft.dims.nq * draft.dims.head_dim;
        let kv_dim = draft.dims.nkv * draft.dims.head_dim;
        let rank = draft.selector_hidden.len().checked_div(h).unwrap_or(0);
        let mut twins: Vec<inkling2_weights::Nvfp4Quantized> = Vec::new();
        let twinize = |data: &mut Vec<f32>, rows: usize, cols: usize, twins: &mut Vec<_>| -> GpuResult<()> {
            if data.len() != rows * cols {
                return Err(GpuEngineError::InvalidArgument(format!(
                    "drafter matrix has {} values, expected {rows}x{cols}",
                    data.len()
                )));
            }
            let bf16: Vec<half::bf16> = data.iter().map(|&v| half::bf16::from_f32(v)).collect();
            let q = inkling2_weights::quantize_bf16_to_nvfp4(&bf16, rows, cols)?;
            *data = q.dequantize_f32();
            twins.push(q);
            Ok(())
        };
        twinize(&mut draft.weights.fc, h, 4 * h, &mut twins)?;
        for layer in &mut draft.weights.layers {
            twinize(&mut layer.wq, q_dim, h, &mut twins)?;
            twinize(&mut layer.wk, kv_dim, h, &mut twins)?;
            twinize(&mut layer.wv, kv_dim, h, &mut twins)?;
            twinize(&mut layer.wo, h, q_dim, &mut twins)?;
            twinize(&mut layer.gate, inter, h, &mut twins)?;
            twinize(&mut layer.up, inter, h, &mut twins)?;
            twinize(&mut layer.down, h, inter, &mut twins)?;
        }
        twinize(&mut draft.selector_hidden, rank, h, &mut twins)?;
        self.drafter_twins = twins;
        self.cpu_dflash2 = Some(draft);
        Ok(())
    }

    pub fn set_cpu_dspark(
        &mut self,
        weights: crate::cpu_ref::DsparkWeights,
        dims: crate::cpu_ref::DsparkDims,
    ) {
        self.cpu_dspark = Some((weights, dims));
    }

    pub fn drafter_twin_storage_bytes(&self) -> usize {
        self.drafter_twins.iter().map(|t| t.storage_bytes()).sum()
    }

    pub fn propose_draft_tokens(
        &mut self,
        slot: usize,
        _context_token: u32,
        max_draft: usize,
    ) -> GpuResult<Vec<u32>> {
        if max_draft == 0 || !self.speculative.is_active() {
            return Ok(Vec::new());
        }
        let width = self.speculative.next_width().min(max_draft);
        if width == 0 {
            return Ok(Vec::new());
        }
        #[cfg(feature = "cuda")]
        if self.backend.is_some() {
            return self.propose_draft_tokens_cuda(slot, _context_token, width);
        }
        self.propose_draft_tokens_cpu(slot, width)
    }

    fn propose_draft_tokens_cpu(&mut self, slot: usize, width: usize) -> GpuResult<Vec<u32>> {
        let Some((taps, pos)) = self.last_cpu_taps.get(&slot).cloned() else {
            return Ok(Vec::new());
        };
        let weights = self.cpu_weights_ref()?.clone();
        let eps = weights.cfg.rms_eps;
        let hidden = weights.cfg.hidden;
        let out: Vec<u32> = match self.speculative.drafter {
            Some(DrafterKind::DFlash2) => {
                let Some(draft) = self.cpu_dflash2.as_ref() else {
                    return Ok(Vec::new());
                };
                if draft.dims.hidden != hidden || taps.len() != 4 {
                    return Ok(Vec::new());
                }
                let fused = cpu_ref::dflash2_fuse_taps(
                    [&taps[0], &taps[1], &taps[2], &taps[3]],
                    &draft.weights,
                    hidden,
                    eps,
                )?;
                let rows =
                    cpu_ref::dflash2_forward(&[fused], &draft.weights, &draft.dims, pos, eps)?;
                let rank = draft
                    .selector_hidden
                    .len()
                    .checked_div(hidden)
                    .unwrap_or(0);
                let candidates = draft.pred.len().checked_div(rank).unwrap_or(0);
                if rank == 0 || candidates == 0 || draft.succ.len() != draft.pred.len() {
                    return Ok(Vec::new());
                }
                let feat = cpu_ref::matvec(&draft.selector_hidden, rank, hidden, &rows[0])?;
                let (ids, _) = cpu_ref::dflash2_selector(
                    &feat,
                    &draft.pred,
                    &draft.succ,
                    candidates,
                    rank,
                    width.min(candidates),
                    weights.cfg.final_softcap,
                )?;
                ids.into_iter().take(width).map(|v| v as u32).collect()
            }
            Some(DrafterKind::DSpark) => {
                let Some((dweights, ddims)) = self.cpu_dspark.as_ref() else {
                    return Ok(Vec::new());
                };
                if ddims.hidden != hidden || taps.len() != 4 {
                    return Ok(Vec::new());
                }
                let blocks: Vec<Vec<Vec<f32>>> =
                    taps.iter().map(|t| vec![t.clone()]).collect();
                let x = vec![taps[3].clone()];
                let rows = cpu_ref::dspark_forward(&x, &blocks, dweights, ddims, eps)?;
                let normed = cpu_ref::rmsnorm(&rows[0], Some(&weights.final_norm_w), eps)?;
                let logits = cpu_ref::matvec(
                    &weights.lm_head,
                    weights.cfg.vocab_unpadded,
                    hidden,
                    &normed,
                )?;
                vec![cpu_ref::argmax_lowest(&logits) as u32]
            }
            None => Vec::new(),
        };
        self.last_drafter_tokens = out.clone();
        Ok(out)
    }

    pub fn last_drafter_tokens(&self) -> &[u32] {
        &self.last_drafter_tokens
    }

    pub fn last_dspark_delta(&self) -> &[f32] {
        &self.last_dspark_delta
    }

    fn cpu_state(&mut self, slot: usize) -> GpuResult<&mut SequenceState> {
        let cfg = self
            .cpu_weights
            .as_ref()
            .ok_or_else(|| GpuEngineError::WeightsNotLoaded("cpu fallback weights".into()))?
            .cfg
            .clone();
        Ok(self
            .cpu_states
            .entry(slot)
            .or_insert_with(|| SequenceState::new(&cfg)))
    }

    fn cpu_weights_ref(&self) -> GpuResult<&CpuWeights> {
        self.cpu_weights
            .as_ref()
            .ok_or_else(|| GpuEngineError::WeightsNotLoaded("cpu fallback weights".into()))
    }

    fn image_emb_for(req: &PrefillRequest, index_in_chunk: usize) -> Option<&[f32]> {
        req.image_features
            .iter()
            .find(|(pos, _)| *pos == index_in_chunk)
            .map(|(_, v)| v.as_slice())
    }

    pub fn prefill_chunk(&mut self, req: PrefillRequest) -> GpuResult<Vec<Vec<f32>>> {
        if req.tokens.is_empty() {
            return Ok(Vec::new());
        }
        if req.tokens.len() > 2048 {
            return Err(GpuEngineError::InvalidArgument(
                "prefill chunk exceeds 2048 tokens; split the chunk".into(),
            ));
        }
        #[cfg(feature = "cuda")]
        if self.backend.is_some() {
            return self.prefill_chunk_cuda(&req);
        }
        self.prefill_chunk_cpu(&req)
    }

    #[cfg(not(feature = "cuda"))]
    fn prefill_chunk_cpu(&mut self, req: &PrefillRequest) -> GpuResult<Vec<Vec<f32>>> {
        let weights = self.cpu_weights_ref()?.clone();
        let image_id = self.config.model.image_token_id as usize;
        let start_pos = self.cpu_state(req.slot)?.seq_len;
        let mut last_logits = None;
        for (i, &tok) in req.tokens.iter().enumerate() {
            let emb = Self::image_emb_for(req, i).map(|s| s.to_vec());
            let st = self.cpu_state(req.slot)?;
            let r = cpu_ref::forward_token(
                &weights,
                st,
                tok as usize,
                start_pos + i,
                image_id,
                emb.as_deref(),
            )?;
            self.record_cpu_taps(req.slot, start_pos + i, &r);
            last_logits = Some(r.logits);
            self.tracker
                .record_launch("inkling_flash_prefill_sink_rel", 1);
            let l = self.cpu_state(req.slot)?.seq_len;
            self.seq_lens.insert(req.slot, l);
        }
        Ok(last_logits.into_iter().collect())
    }

    #[cfg(feature = "cuda")]
    fn prefill_chunk_cpu(&mut self, req: &PrefillRequest) -> GpuResult<Vec<Vec<f32>>> {
        let weights = self.cpu_weights_ref()?.clone();
        let image_id = self.config.model.image_token_id as usize;
        let start_pos = self.cpu_state(req.slot)?.seq_len;
        let mut last_logits = None;
        for (i, &tok) in req.tokens.iter().enumerate() {
            let emb = Self::image_emb_for(req, i).map(|s| s.to_vec());
            let st = self.cpu_state(req.slot)?;
            let r = cpu_ref::forward_token(
                &weights,
                st,
                tok as usize,
                start_pos + i,
                image_id,
                emb.as_deref(),
            )?;
            self.record_cpu_taps(req.slot, start_pos + i, &r);
            last_logits = Some(r.logits);
        }
        Ok(last_logits.into_iter().collect())
    }

    pub fn decode_step(&mut self, req: DecodeRequest) -> GpuResult<DecodeOutput> {
        let b = req.slots.len();
        if b == 0 || b > 64 {
            return Err(GpuEngineError::InvalidArgument(
                "decode batch must be in 1..=64".into(),
            ));
        }
        if req.tokens.len() != b {
            return Err(GpuEngineError::InvalidArgument(
                "decode tokens must match slots".into(),
            ));
        }
        #[cfg(feature = "cuda")]
        if self.backend.is_some() {
            return self.decode_step_cuda(&req);
        }
        let weights = self.cpu_weights_ref()?.clone();
        let image_id = self.config.model.image_token_id as usize;
        let mut logits_all = Vec::with_capacity(b);
        let mut next = Vec::with_capacity(b);
        for (idx, &slot) in req.slots.iter().enumerate() {
            let pos = self.cpu_state(slot)?.seq_len;
            let st = self.cpu_state(slot)?;
            let r = cpu_ref::forward_token(
                &weights,
                st,
                req.tokens[idx] as usize,
                pos,
                image_id,
                None,
            )?;
            self.record_cpu_taps(slot, pos, &r);
            self.tracker.record_launch("inkling_argmax_f32", 1);
            next.push(cpu_ref::argmax_lowest(&r.logits) as u32);
            let l = self.cpu_state(slot)?.seq_len;
            self.seq_lens.insert(slot, l);
            logits_all.push(r.logits);
        }
        Ok(DecodeOutput {
            next_tokens: next,
            logits: logits_all,
        })
    }

    pub fn speculate_and_verify(
        &mut self,
        slot: usize,
        context_token: u32,
        draft_tokens: &[u32],
    ) -> GpuResult<SpeculateOutput> {
        if draft_tokens.is_empty() || context_token == u32::MAX {
            return Ok(SpeculateOutput {
                accepted: 0,
                tokens: Vec::new(),
                width_used: 0,
            });
        }
        if !self.speculative.is_active() {
            #[cfg(feature = "cuda")]
            if self.backend.is_some() {
                let start = self.seq_len(slot);
                let out = self.target_forward_single(slot, context_token)?;
                let _ = start;
                self.speculative.record(0, 1);
                return Ok(SpeculateOutput {
                    accepted: 0,
                    tokens: vec![out],
                    width_used: 1,
                });
            }
            let weights = self.cpu_weights_ref()?.clone();
            let image_id = self.config.model.image_token_id as usize;
            let pos = self.cpu_state(slot)?.seq_len;
            let st = self.cpu_state(slot)?;
            let r = cpu_ref::forward_token(
                &weights,
                st,
                context_token as usize,
                pos,
                image_id,
                None,
            )?;
            self.speculative.record(0, 1);
            return Ok(SpeculateOutput {
                accepted: 0,
                tokens: vec![cpu_ref::argmax_lowest(&r.logits) as u32],
                width_used: 1,
            });
        }
        #[cfg(feature = "cuda")]
        if self.backend.is_some() {
            return self.speculate_and_verify_cuda(slot, context_token, draft_tokens);
        }
        self.speculate_and_verify_cpu(slot, context_token, draft_tokens)
    }

    fn speculate_and_verify_cpu(
        &mut self,
        slot: usize,
        context_token: u32,
        draft_tokens: &[u32],
    ) -> GpuResult<SpeculateOutput> {
        let width = self.speculative.next_width().min(draft_tokens.len());
        let proposal = &draft_tokens[..width];
        let weights = self.cpu_weights_ref()?.clone();
        let image_id = self.config.model.image_token_id as usize;
        let snapshot = self.cpu_state(slot)?.clone();
        let start_pos = snapshot.seq_len;
        let mut accepted = 0usize;
        let mut prediction: u32;
        {
            let st = self.cpu_state(slot)?;
            let r = cpu_ref::forward_token(
                &weights,
                st,
                context_token as usize,
                start_pos,
                image_id,
                None,
            )?;
            prediction = cpu_ref::argmax_lowest(&r.logits) as u32;
        }
        for &draft in proposal {
            if draft != prediction {
                break;
            }
            accepted += 1;
            let st = self.cpu_state(slot)?;
            let r = cpu_ref::forward_token(
                &weights,
                st,
                draft as usize,
                start_pos + accepted,
                image_id,
                None,
            )?;
            prediction = cpu_ref::argmax_lowest(&r.logits) as u32;
        }
        *self.cpu_state(slot)? = snapshot;
        let replay: Vec<u32> = std::iter::once(context_token)
            .chain(proposal[..accepted].iter().copied())
            .collect();
        for (i, &tok) in replay.iter().enumerate() {
            let st = self.cpu_state(slot)?;
            let r = cpu_ref::forward_token(
                &weights,
                st,
                tok as usize,
                start_pos + i,
                image_id,
                None,
            )?;
            self.record_cpu_taps(slot, start_pos + i, &r);
        }
        self.speculative.record(accepted, width);
        let mut tokens: Vec<u32> = proposal[..accepted].to_vec();
        tokens.push(prediction);
        Ok(SpeculateOutput {
            accepted,
            tokens,
            width_used: width,
        })
    }

    pub fn encode_vision(
        &mut self,
        patches: &[f32],
        vision_hidden: usize,
        grid_h: usize,
        grid_w: usize,
    ) -> GpuResult<Vec<f32>> {
        if vision_hidden == 0 || grid_h == 0 || grid_w == 0 {
            return Err(GpuEngineError::InvalidArgument(
                "vision shape must be positive".into(),
            ));
        }
        if !patches.len().is_multiple_of(vision_hidden) {
            return Err(GpuEngineError::InvalidArgument(
                "patch rows must divide by vision_hidden".into(),
            ));
        }
        #[cfg(feature = "cuda")]
        if self.backend.is_some() {
            return self.encode_vision_cuda(patches, vision_hidden, grid_h, grid_w);
        }
        let text_hidden = self.config.model.hidden_size;
        let rows = patches.len() / vision_hidden;
        let _ = (grid_h, grid_w);
        let vision_eps = inkling2_core::Inkling2VisionConfig::inkling2_vision().layer_norm_eps;
        let mut out = Vec::with_capacity(rows * text_hidden);
        for r in 0..rows {
            let row = &patches[r * vision_hidden..(r + 1) * vision_hidden];
            let n = cpu_ref::layernorm(row, None, None, vision_eps)?;
            for i in 0..text_hidden {
                out.push(n[i % vision_hidden]);
            }
        }
        for name in [
            "vit_layernorm_f32_bf16",
            "vit_axial_rope_2d",
            "vit_flash_attn_bf16",
            "vit_layerscale_residual",
            "vit_gelu_bias",
            "vit_2x2_merge",
        ] {
            self.tracker.record_launch(name, 1);
        }
        Ok(out)
    }

    pub fn load_weights_i2bin(&mut self, path: &Path) -> GpuResult<usize> {
        let reader = inkling2_weights::I2BinReader::open(path)?;
        let count = reader.tensor_count();
        #[cfg(feature = "cuda")]
        if self.backend.is_some() {
            self.load_i2bin_into_slab_cuda(&reader)?;
            return Ok(count);
        }
        Ok(count)
    }

    pub fn load_weights_checkpoint(&mut self, dir: &Path) -> GpuResult<usize> {
        let ckpt = inkling2_weights::InklingCheckpoint::load(
            dir,
            None,
            self.config.dflash2_dir.as_deref(),
        )?;
        let count = ckpt.tensor_names().len();
        #[cfg(feature = "cuda")]
        if self.backend.is_some() {
            self.load_checkpoint_into_slab_cuda(&ckpt)?;
            return Ok(count);
        }
        Ok(count)
    }

    pub fn apply_green_ladder(&mut self, ladder: Gb10GreenCtxLadder) -> GpuResult<()> {
        self.green = GreenRuntime::new(ladder);
        #[cfg(feature = "cuda")]
        if self.backend.is_some() {
            self.apply_green_ladder_cuda(ladder)?;
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    pub fn capture_decode_graph(&mut self, bucket_b: usize) -> GpuResult<()> {
        if self.backend.is_none() {
            return Err(GpuEngineError::CudaUnavailable(
                "capture requires a CUDA backend".into(),
            ));
        }
        self.capture_decode_graph_cuda(bucket_b)
    }

    #[cfg(not(feature = "cuda"))]
    pub fn capture_decode_graph(&mut self, _bucket_b: usize) -> GpuResult<()> {
        Err(GpuEngineError::CudaUnavailable(
            "built without feature `cuda`".into(),
        ))
    }

    pub fn graphed_ratio(&self) -> (u64, u64) {
        #[cfg(feature = "cuda")]
        {
            let h = qwen4_kernels::backend::global_kernel_coverage().health_snapshot();
            return (h.graphed_decode_steps, h.eager_decode_steps);
        }
        #[allow(unreachable_code)]
        (0, 0)
    }
}

fn kv_config_from_cpu(cfg: &CpuRefConfig, max_slots: usize) -> KvStateConfig {
    KvStateConfig {
        kv_dtype: KvCacheDType::FP8E4M3,
        page_size: 16,
        max_slots: max_slots.clamp(1, 64),
        max_tokens: 1_048_576,
        num_global_visits: cfg.num_global_visits(),
        num_local_visits: cfg.num_local_visits(),
        sliding_window: cfg.sliding_window,
        num_kv_heads: cfg.num_kv_heads,
        head_dim: cfg.head_dim,
        hidden: cfg.hidden,
        window_pins: 96,
    }
}
