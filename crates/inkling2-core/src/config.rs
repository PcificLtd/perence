use std::str::FromStr;

use serde::{Deserialize, Serialize};
use serde_json::Value;
use thiserror::Error;

pub use qwen4_core::KvCacheDType;

pub const HIDDEN_SIZE: usize = 2304;
pub const NUM_PHYSICAL_LAYERS: usize = 24;
pub const VOCAB_SIZE: usize = 201_024;
pub const UNPADDED_VOCAB_SIZE: usize = 200_058;
pub const EOS_TOKEN_ID: u32 = 200_006;
pub const PAD_TOKEN_ID: u32 = 199_999;
pub const IMAGE_TOKEN_ID: u32 = 200_054;
pub const DFLASH2_MASK_TOKEN_ID: u32 = 200_056;
pub const MODEL_MAX_LENGTH: usize = 1_048_576;

pub const NUM_ATTENTION_HEADS: usize = 24;
pub const NUM_KEY_VALUE_HEADS: usize = 8;
pub const HEAD_DIM: usize = 128;
pub const D_REL: usize = 16;
pub const REL_EXTENT: usize = 1024;
pub const SLIDING_WINDOW_SIZE: usize = 1024;
pub const SCONV_KERNEL_SIZE: usize = 4;
pub const RMS_NORM_EPS: f32 = 1e-6;
pub const QK_L2_CLIP_THRESHOLD: f64 = 22.627416997969522;
pub const REL_L2_CLIP_THRESHOLD: f64 = 8.0;
pub const LOG_SCALING_N_FLOOR: usize = 8192;
pub const LOG_SCALING_ALPHA: f32 = 0.1;
pub const FINAL_LOGIT_SOFTCAPPING: f32 = 30.0;

pub const LOCAL_PHYSICAL_LAYERS: [usize; 20] = [
    0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22,
];
pub const GLOBAL_PHYSICAL_LAYERS: [usize; 4] = [5, 11, 17, 23];

pub const CORE_START: usize = 6;
pub const CORE_END: usize = 18;
pub const NUM_PASSES: usize = 3;
pub const GATE_RANK: usize = 64;
pub const N_LAYERS_PER_ATTN_RES_BLOCK: usize = 6;

pub const NVFP4_AMAX_OUTER_SCALE_DIVISOR: f32 = 2688.0;
pub const STRICT_NVFP4_EXPERT_LAYER_COUNT: usize = 20;

pub const BASE_REASONING_TOKENS: usize = 1024;

#[derive(Debug, Error)]
pub enum ConfigError {
    #[error("invalid JSON config: {0}")]
    InvalidJson(String),
    #[error("invalid config field {field}: {reason}")]
    InvalidField { field: &'static str, reason: String },
    #[error("invalid reasoning effort {0:?}")]
    InvalidReasoningEffort(String),
    #[error("config validation failed: {0}")]
    Validation(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum WeightQuantDtype {
    BF16,
    NVFP4,
    MXFP8,
}

impl WeightQuantDtype {
    pub fn storage_bytes(self, num_elements: usize) -> usize {
        match self {
            WeightQuantDtype::BF16 => num_elements * 2,
            WeightQuantDtype::NVFP4 => num_elements.div_ceil(2) + num_elements.div_ceil(16),
            WeightQuantDtype::MXFP8 => num_elements + num_elements.div_ceil(32),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum QuantMode {
    #[default]
    Strict,
    SparkFullNvfp4,
}

impl QuantMode {
    pub fn expert_dtype_for_layer(self, physical_layer: usize) -> WeightQuantDtype {
        match self {
            QuantMode::Strict => {
                if physical_layer < STRICT_NVFP4_EXPERT_LAYER_COUNT {
                    WeightQuantDtype::NVFP4
                } else {
                    WeightQuantDtype::MXFP8
                }
            }
            QuantMode::SparkFullNvfp4 => WeightQuantDtype::NVFP4,
        }
    }

    pub fn dense_attention_dtype(self) -> WeightQuantDtype {
        match self {
            QuantMode::Strict => WeightQuantDtype::BF16,
            QuantMode::SparkFullNvfp4 => WeightQuantDtype::NVFP4,
        }
    }

    pub fn lm_head_dtype(self) -> WeightQuantDtype {
        self.dense_attention_dtype()
    }

    pub fn is_spark_full_nvfp4(self) -> bool {
        matches!(self, QuantMode::SparkFullNvfp4)
    }

    pub fn label(self) -> &'static str {
        match self {
            QuantMode::Strict => "strict",
            QuantMode::SparkFullNvfp4 => "spark_full_nvfp4",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
pub enum ReasoningEffort {
    None,
    Minimal,
    Low,
    #[default]
    Medium,
    High,
    XHigh,
    Max,
    Custom(f32),
}

impl ReasoningEffort {
    pub fn multiplier(self) -> f32 {
        match self {
            ReasoningEffort::None => 0.0,
            ReasoningEffort::Minimal => 0.5,
            ReasoningEffort::Low => 1.0,
            ReasoningEffort::Medium => 2.0,
            ReasoningEffort::High => 4.0,
            ReasoningEffort::XHigh => 8.0,
            ReasoningEffort::Max => 16.0,
            ReasoningEffort::Custom(v) => {
                if v.is_finite() && v > 0.0 {
                    v
                } else {
                    0.0
                }
            }
        }
    }

    pub fn token_budget(self) -> usize {
        (self.multiplier() * BASE_REASONING_TOKENS as f32).round() as usize
    }

    pub fn token_budget_capped(self, cap_tokens: usize) -> usize {
        self.token_budget().min(cap_tokens)
    }

    pub fn is_enabled(self) -> bool {
        self.token_budget() > 0
    }

    pub fn label(self) -> &'static str {
        match self {
            ReasoningEffort::None => "none",
            ReasoningEffort::Minimal => "minimal",
            ReasoningEffort::Low => "low",
            ReasoningEffort::Medium => "medium",
            ReasoningEffort::High => "high",
            ReasoningEffort::XHigh => "xhigh",
            ReasoningEffort::Max => "max",
            ReasoningEffort::Custom(_) => "custom",
        }
    }
}

impl FromStr for ReasoningEffort {
    type Err = ConfigError;

    fn from_str(s: &str) -> Result<Self, ConfigError> {
        let normalized: String = s
            .trim()
            .to_ascii_lowercase()
            .chars()
            .filter(|c| *c != '-' && *c != '_' && *c != ' ')
            .collect();
        match normalized.as_str() {
            "" | "none" | "off" | "disabled" => Ok(ReasoningEffort::None),
            "minimal" | "min" => Ok(ReasoningEffort::Minimal),
            "low" => Ok(ReasoningEffort::Low),
            "medium" | "med" => Ok(ReasoningEffort::Medium),
            "high" => Ok(ReasoningEffort::High),
            "xhigh" | "x-large" | "extrahigh" => Ok(ReasoningEffort::XHigh),
            "max" | "maximum" => Ok(ReasoningEffort::Max),
            other => match other.parse::<f32>() {
                Ok(v) => Ok(ReasoningEffort::Custom(v)),
                Err(_) => Err(ConfigError::InvalidReasoningEffort(s.to_string())),
            },
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DrafterKind {
    DFlash2,
    DSpark,
}

impl DrafterKind {
    pub const TARGET_LAYER_IDS: [usize; 4] = [5, 23, 41, 48];

    pub fn block_size(self) -> usize {
        8
    }

    pub fn target_layer_ids(self) -> &'static [usize] {
        &Self::TARGET_LAYER_IDS
    }

    pub fn label(self) -> &'static str {
        match self {
            DrafterKind::DFlash2 => "dflash2",
            DrafterKind::DSpark => "dspark",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Inkling2Config {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub vocab_size: usize,
    pub unpadded_vocab_size: usize,
    pub eos_token_id: u32,
    pub pad_token_id: u32,
    pub image_token_id: u32,
    pub dflash2_mask_token_id: u32,
    pub model_max_length: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub d_rel: usize,
    pub rel_extent: usize,
    pub sliding_window_size: usize,
    pub sconv_kernel_size: usize,
    pub rms_norm_eps: f32,
    pub qk_l2_clip_threshold: f64,
    pub rel_l2_clip_threshold: f64,
    pub log_scaling_n_floor: usize,
    pub log_scaling_alpha: f32,
    pub use_value_norm_no_gamma: bool,
    pub final_logit_softcapping: f32,
    pub core_start: usize,
    pub core_end: usize,
    pub num_passes: usize,
    pub gate_rank: usize,
    pub is_varloop: bool,
    pub n_layers_per_attn_res_block: usize,
    pub attn_res_normalize_values: bool,
    pub n_routed_experts: usize,
    pub num_experts_per_tok: usize,
    pub n_shared_experts: usize,
    pub intermediate_size: usize,
    pub mlp_gate_softcap: f32,
    pub mlp_up_softcap: f32,
    pub route_scale: f32,
    pub use_gate_bias: bool,
    pub quant_mode: QuantMode,
    pub kv_cache_dtype: KvCacheDType,
}

impl Default for Inkling2Config {
    fn default() -> Self {
        Self::inkling2_mini()
    }
}

impl Inkling2Config {
    pub fn inkling2_mini() -> Self {
        Self {
            hidden_size: HIDDEN_SIZE,
            num_hidden_layers: NUM_PHYSICAL_LAYERS,
            vocab_size: VOCAB_SIZE,
            unpadded_vocab_size: UNPADDED_VOCAB_SIZE,
            eos_token_id: EOS_TOKEN_ID,
            pad_token_id: PAD_TOKEN_ID,
            image_token_id: IMAGE_TOKEN_ID,
            dflash2_mask_token_id: DFLASH2_MASK_TOKEN_ID,
            model_max_length: MODEL_MAX_LENGTH,
            num_attention_heads: NUM_ATTENTION_HEADS,
            num_key_value_heads: NUM_KEY_VALUE_HEADS,
            head_dim: HEAD_DIM,
            d_rel: D_REL,
            rel_extent: REL_EXTENT,
            sliding_window_size: SLIDING_WINDOW_SIZE,
            sconv_kernel_size: SCONV_KERNEL_SIZE,
            rms_norm_eps: RMS_NORM_EPS,
            qk_l2_clip_threshold: QK_L2_CLIP_THRESHOLD,
            rel_l2_clip_threshold: REL_L2_CLIP_THRESHOLD,
            log_scaling_n_floor: LOG_SCALING_N_FLOOR,
            log_scaling_alpha: LOG_SCALING_ALPHA,
            use_value_norm_no_gamma: true,
            final_logit_softcapping: FINAL_LOGIT_SOFTCAPPING,
            core_start: CORE_START,
            core_end: CORE_END,
            num_passes: NUM_PASSES,
            gate_rank: GATE_RANK,
            is_varloop: false,
            n_layers_per_attn_res_block: N_LAYERS_PER_ATTN_RES_BLOCK,
            attn_res_normalize_values: true,
            n_routed_experts: 128,
            num_experts_per_tok: 8,
            n_shared_experts: 0,
            intermediate_size: 1152,
            mlp_gate_softcap: 4.0,
            mlp_up_softcap: 25.0,
            route_scale: 8.0,
            use_gate_bias: true,
            quant_mode: QuantMode::Strict,
            kv_cache_dtype: KvCacheDType::FP8E4M3,
        }
    }

    pub fn from_hf_config_json(json: &str) -> Result<Self, ConfigError> {
        let root: Value =
            serde_json::from_str(json).map_err(|e| ConfigError::InvalidJson(e.to_string()))?;
        Self::from_hf_config_value(&root)
    }

    pub fn from_hf_config_value(root: &Value) -> Result<Self, ConfigError> {
        if !root.is_object() {
            return Err(ConfigError::InvalidJson(
                "config root must be a JSON object".to_string(),
            ));
        }
        let mut cfg = Self::inkling2_mini();
        for candidate in candidate_objects(root) {
            cfg.overlay_hf_object(candidate);
        }
        cfg.validate()?;
        Ok(cfg)
    }

    fn overlay_hf_object(&mut self, obj: &Value) {
        if let Some(v) = get_usize(obj, &["hidden_size", "d_model"]) {
            self.hidden_size = v;
        }
        if let Some(v) = get_usize(obj, &["num_hidden_layers", "num_layers", "n_layer"]) {
            self.num_hidden_layers = v;
        }
        if let Some(v) = get_usize(obj, &["vocab_size"]) {
            self.vocab_size = v;
        }
        if let Some(v) = get_usize(obj, &["unpadded_vocab_size"]) {
            self.unpadded_vocab_size = v;
        }
        if let Some(v) = get_token_id(obj, &["eos_token_id"]) {
            self.eos_token_id = v;
        }
        if let Some(v) = get_token_id(obj, &["pad_token_id"]) {
            self.pad_token_id = v;
        }
        if let Some(v) = get_token_id(obj, &["image_token_id"]) {
            self.image_token_id = v;
        }
        if let Some(v) = get_token_id(obj, &["dflash2_mask_token_id", "mask_token_id"]) {
            self.dflash2_mask_token_id = v;
        }
        if let Some(v) = get_usize(obj, &["model_max_length", "max_position_embeddings"]) {
            self.model_max_length = v;
        }
        if let Some(v) = get_usize(obj, &["num_attention_heads", "n_head"]) {
            self.num_attention_heads = v;
        }
        if let Some(v) = get_usize(obj, &["num_key_value_heads", "n_kv_heads"]) {
            self.num_key_value_heads = v;
        }
        if let Some(v) = get_usize(obj, &["head_dim", "head_dimension"]) {
            self.head_dim = v;
        }
        if let Some(v) = get_usize(obj, &["d_rel"]) {
            self.d_rel = v;
        }
        if let Some(v) = get_usize(obj, &["rel_extent"]) {
            self.rel_extent = v;
        }
        if let Some(v) = get_usize(obj, &["sliding_window_size", "sliding_window"]) {
            self.sliding_window_size = v;
        }
        if let Some(v) = get_usize(obj, &["sconv_kernel_size"]) {
            self.sconv_kernel_size = v;
        }
        if let Some(v) = get_f64(obj, &["rms_norm_eps"]) {
            self.rms_norm_eps = v as f32;
        }
        if let Some(v) = get_f64(obj, &["qk_l2_clip_threshold"]) {
            self.qk_l2_clip_threshold = v;
        }
        if let Some(v) = get_f64(obj, &["rel_l2_clip_threshold"]) {
            self.rel_l2_clip_threshold = v;
        }
        if let Some(v) = get_usize(obj, &["log_scaling_n_floor"]) {
            self.log_scaling_n_floor = v;
        }
        if let Some(v) = get_f64(obj, &["log_scaling_alpha"]) {
            self.log_scaling_alpha = v as f32;
        }
        if let Some(v) = get_bool(obj, &["use_value_norm_no_gamma"]) {
            self.use_value_norm_no_gamma = v;
        }
        if let Some(v) = get_f64(obj, &["final_logit_softcapping"]) {
            self.final_logit_softcapping = v as f32;
        }
        if let Some(v) = get_usize(obj, &["core_start"]) {
            self.core_start = v;
        }
        if let Some(v) = get_usize(obj, &["core_end"]) {
            self.core_end = v;
        }
        if let Some(v) = get_usize(obj, &["num_passes"]) {
            self.num_passes = v;
        }
        if let Some(v) = get_usize(obj, &["gate_rank"]) {
            self.gate_rank = v;
        }
        if let Some(v) = get_bool(obj, &["is_varloop"]) {
            self.is_varloop = v;
        }
        if let Some(v) = get_usize(obj, &["n_layers_per_attn_res_block"]) {
            self.n_layers_per_attn_res_block = v;
        }
        if let Some(v) = get_bool(obj, &["attn_res_normalize_values"]) {
            self.attn_res_normalize_values = v;
        }
        if let Some(v) = get_usize(obj, &["n_routed_experts", "num_experts"]) {
            self.n_routed_experts = v;
        }
        if let Some(v) = get_usize(obj, &["num_experts_per_tok"]) {
            self.num_experts_per_tok = v;
        }
        if let Some(v) = get_usize(obj, &["n_shared_experts"]) {
            self.n_shared_experts = v;
        }
        if let Some(v) = get_usize(obj, &["intermediate_size"]) {
            self.intermediate_size = v;
        }
        if let Some(v) = get_f64(obj, &["mlp_gate_softcap"]) {
            self.mlp_gate_softcap = v as f32;
        }
        if let Some(v) = get_f64(obj, &["mlp_up_softcap"]) {
            self.mlp_up_softcap = v as f32;
        }
        if let Some(v) = get_f64(obj, &["route_scale"]) {
            self.route_scale = v as f32;
        }
        if let Some(v) = get_bool(obj, &["use_gate_bias"]) {
            self.use_gate_bias = v;
        }
    }

    pub fn validate(&self) -> Result<(), ConfigError> {
        let fail = |msg: &str| Err(ConfigError::Validation(msg.to_string()));
        if self.hidden_size == 0
            || self.num_attention_heads == 0
            || self.num_key_value_heads == 0
            || self.head_dim == 0
            || self.d_rel == 0
        {
            return fail("hidden/head dimensions must be positive");
        }
        if self.vocab_size < self.unpadded_vocab_size || self.unpadded_vocab_size == 0 {
            return fail("vocab_size must be >= unpadded_vocab_size > 0");
        }
        let vocab = self.vocab_size as u32;
        if self.eos_token_id >= vocab
            || self.pad_token_id >= vocab
            || self.image_token_id >= vocab
            || self.dflash2_mask_token_id >= vocab
        {
            return fail("special token ids must be < vocab_size");
        }
        if self.num_hidden_layers == 0
            || self.core_start >= self.core_end
            || self.core_end > self.num_hidden_layers
            || self.num_passes == 0
            || self.gate_rank == 0
            || self.n_layers_per_attn_res_block == 0
        {
            return fail("loop config ranges are inconsistent");
        }
        for layer in 0..self.num_hidden_layers {
            let global = GLOBAL_PHYSICAL_LAYERS.contains(&layer);
            let local = LOCAL_PHYSICAL_LAYERS.contains(&layer);
            if global == local {
                return fail("global/local layer sets must partition physical layers");
            }
        }
        if self.n_routed_experts == 0
            || self.num_experts_per_tok == 0
            || self.num_experts_per_tok > self.n_routed_experts
            || self.intermediate_size == 0
        {
            return fail("MoE expert counts are inconsistent");
        }
        if self.sliding_window_size == 0 || self.sconv_kernel_size == 0 || self.rel_extent == 0 {
            return fail("window/kernel sizes must be positive");
        }
        let is_positive = |v: f64| v.partial_cmp(&0.0) == Some(std::cmp::Ordering::Greater);
        if !is_positive(self.qk_l2_clip_threshold)
            || !is_positive(self.rel_l2_clip_threshold)
            || !is_positive(f64::from(self.rms_norm_eps))
        {
            return fail("clip thresholds and norm eps must be positive");
        }
        Ok(())
    }

    pub fn is_global_physical_layer(&self, physical_layer: usize) -> bool {
        GLOBAL_PHYSICAL_LAYERS.contains(&physical_layer)
    }

    pub fn is_local_physical_layer(&self, physical_layer: usize) -> bool {
        LOCAL_PHYSICAL_LAYERS.contains(&physical_layer)
    }

    pub fn physical_visit_count(&self, physical_layer: usize) -> usize {
        if physical_layer >= self.core_start && physical_layer < self.core_end {
            self.num_passes
        } else {
            1
        }
    }

    pub fn num_logical_visits(&self) -> usize {
        (0..self.num_hidden_layers)
            .map(|layer| self.physical_visit_count(layer))
            .sum()
    }

    pub fn num_global_visits(&self) -> usize {
        GLOBAL_PHYSICAL_LAYERS
            .iter()
            .map(|&layer| self.physical_visit_count(layer))
            .sum()
    }

    pub fn num_local_visits(&self) -> usize {
        self.num_logical_visits() - self.num_global_visits()
    }

    pub fn global_kv_bytes_per_token(&self, dtype: KvCacheDType) -> usize {
        self.num_global_visits()
            * 2
            * self.num_key_value_heads
            * self.head_dim
            * dtype.bytes_per_element()
    }

    pub fn global_kv_bytes_per_token_default(&self) -> usize {
        self.global_kv_bytes_per_token(self.kv_cache_dtype)
    }

    pub fn swa_ring_bytes_per_slot(&self, dtype: KvCacheDType) -> usize {
        self.num_local_visits()
            * self.sliding_window_size
            * 2
            * self.num_key_value_heads
            * self.head_dim
            * dtype.bytes_per_element()
    }

    pub fn sconv_channels(&self) -> usize {
        2 * self.num_key_value_heads * self.head_dim + 2 * self.hidden_size
    }

    pub fn sconv_state_bytes_per_seq(&self) -> usize {
        self.num_logical_visits()
            * self.sconv_channels()
            * self.sconv_kernel_size.saturating_sub(1)
            * 4
    }

    pub fn expert_elements_per_expert(&self) -> usize {
        3 * self.hidden_size * self.intermediate_size
    }

    pub fn expert_elements_per_layer(&self) -> usize {
        self.expert_elements_per_expert() * self.n_routed_experts
    }

    pub fn dense_attention_elements_per_layer(&self) -> usize {
        let q_dim = self.num_attention_heads * self.head_dim;
        let kv_dim = self.num_key_value_heads * self.head_dim;
        let rel_dim = self.num_attention_heads * self.d_rel;
        2 * self.hidden_size * q_dim
            + 2 * self.hidden_size * kv_dim
            + self.hidden_size * rel_dim
            + q_dim * self.hidden_size
    }

    pub fn expert_weight_bytes_per_layer(&self, physical_layer: usize, mode: QuantMode) -> usize {
        mode.expert_dtype_for_layer(physical_layer)
            .storage_bytes(self.expert_elements_per_layer())
    }

    pub fn dense_attention_weight_bytes_per_layer(&self, mode: QuantMode) -> usize {
        mode.dense_attention_dtype()
            .storage_bytes(self.dense_attention_elements_per_layer())
    }

    pub fn lm_head_elements(&self) -> usize {
        self.vocab_size * self.hidden_size
    }

    pub fn lm_head_weight_bytes(&self, mode: QuantMode) -> usize {
        mode.lm_head_dtype().storage_bytes(self.lm_head_elements())
    }

    pub fn embedding_weight_bytes(&self) -> usize {
        self.lm_head_elements() * 2
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Inkling2VisionConfig {
    pub num_hidden_layers: usize,
    pub hidden_size: usize,
    pub num_attention_heads: usize,
    pub head_dim: usize,
    pub mlp_ratio: f32,
    pub native_patch_size: usize,
    pub adapter_merge_size: usize,
    pub projection_hidden_dim: usize,
    pub text_hidden_size: usize,
    pub posemb_grid_size: usize,
    pub layer_norm_eps: f32,
}

impl Default for Inkling2VisionConfig {
    fn default() -> Self {
        Self::inkling2_vision()
    }
}

impl Inkling2VisionConfig {
    pub fn inkling2_vision() -> Self {
        Self {
            num_hidden_layers: 23,
            hidden_size: 1024,
            num_attention_heads: 16,
            head_dim: 64,
            mlp_ratio: 4.0,
            native_patch_size: 20,
            adapter_merge_size: 2,
            projection_hidden_dim: 4096,
            text_hidden_size: 2304,
            posemb_grid_size: 32,
            layer_norm_eps: 1e-5,
        }
    }

    pub fn from_hf_config_json(json: &str) -> Result<Self, ConfigError> {
        let root: Value =
            serde_json::from_str(json).map_err(|e| ConfigError::InvalidJson(e.to_string()))?;
        Self::from_hf_config_value(&root)
    }

    pub fn from_hf_config_value(root: &Value) -> Result<Self, ConfigError> {
        if !root.is_object() {
            return Err(ConfigError::InvalidJson(
                "config root must be a JSON object".to_string(),
            ));
        }
        let mut cfg = Self::inkling2_vision();
        for candidate in candidate_objects(root) {
            if let Some(v) = get_usize(candidate, &["num_hidden_layers", "num_layers"]) {
                cfg.num_hidden_layers = v;
            }
            if let Some(v) = get_usize(candidate, &["hidden_size"]) {
                cfg.hidden_size = v;
            }
            if let Some(v) = get_usize(candidate, &["num_attention_heads"]) {
                cfg.num_attention_heads = v;
            }
            if let Some(v) = get_usize(candidate, &["head_dim"]) {
                cfg.head_dim = v;
            }
            if let Some(v) = get_f64(candidate, &["mlp_ratio"]) {
                cfg.mlp_ratio = v as f32;
            }
            if let Some(v) = get_usize(candidate, &["native_patch_size", "patch_size"]) {
                cfg.native_patch_size = v;
            }
            if let Some(v) = get_usize(candidate, &["adapter_merge_size", "merge_size"]) {
                cfg.adapter_merge_size = v;
            }
            if let Some(v) = get_usize(candidate, &["projection_hidden_dim"]) {
                cfg.projection_hidden_dim = v;
            }
            if let Some(v) = get_usize(candidate, &["text_hidden_size"]) {
                cfg.text_hidden_size = v;
            }
            if let Some(v) = get_usize(candidate, &["posemb_grid_size"]) {
                cfg.posemb_grid_size = v;
            }
            if let Some(v) = get_f64(candidate, &["layer_norm_eps"]) {
                cfg.layer_norm_eps = v as f32;
            }
        }
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<(), ConfigError> {
        let fail = |msg: &str| Err(ConfigError::Validation(msg.to_string()));
        if self.num_hidden_layers == 0
            || self.hidden_size == 0
            || self.num_attention_heads == 0
            || self.head_dim == 0
            || self.native_patch_size == 0
            || self.adapter_merge_size == 0
            || self.posemb_grid_size == 0
        {
            return fail("vision dimensions must be positive");
        }
        if self.num_attention_heads * self.head_dim != self.hidden_size {
            return fail("vision heads * head_dim must equal hidden_size");
        }
        if self.merged_dim() != self.projection_hidden_dim {
            return fail("merged vision dim must equal projection_hidden_dim");
        }
        Ok(())
    }

    pub fn mlp_intermediate_size(&self) -> usize {
        (self.hidden_size as f32 * self.mlp_ratio) as usize
    }

    pub fn merged_dim(&self) -> usize {
        self.hidden_size * self.adapter_merge_size * self.adapter_merge_size
    }

    pub fn tile_side_px(&self) -> usize {
        self.native_patch_size * self.adapter_merge_size
    }

    pub fn image_tokens_for_tiles(&self, num_tiles: usize) -> usize {
        num_tiles
    }

    pub fn weight_elements(&self) -> usize {
        let h = self.hidden_size;
        let patch = 3 * self.native_patch_size * self.native_patch_size * h;
        let pos = self.posemb_grid_size * self.posemb_grid_size * h;
        let attn = 4 * h * h;
        let mlp = 2 * h * self.mlp_intermediate_size();
        let layers = self.num_hidden_layers * (attn + mlp);
        let merger = self.merged_dim() * self.projection_hidden_dim
            + self.projection_hidden_dim * self.text_hidden_size;
        patch + pos + layers + merger
    }

    pub fn weight_bytes_bf16(&self) -> usize {
        self.weight_elements() * 2
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Inkling2DFlash2Config {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub intermediate_size: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub sliding_window: usize,
    pub rope_theta: f64,
    pub block_size: usize,
    pub conv_kernel_size: usize,
    pub conv_group_size: usize,
    pub selector_rank: usize,
    pub selector_top_k: usize,
    pub mask_token_id: u32,
    pub target_layer_ids: Vec<usize>,
}

impl Default for Inkling2DFlash2Config {
    fn default() -> Self {
        Self::inkling2_dflash2()
    }
}

impl Inkling2DFlash2Config {
    pub fn inkling2_dflash2() -> Self {
        Self {
            hidden_size: HIDDEN_SIZE,
            num_hidden_layers: 5,
            intermediate_size: 6912,
            num_attention_heads: 32,
            num_key_value_heads: 8,
            head_dim: 128,
            sliding_window: 2048,
            rope_theta: 10_000.0,
            block_size: 8,
            conv_kernel_size: 2,
            conv_group_size: 16,
            selector_rank: 256,
            selector_top_k: 16,
            mask_token_id: DFLASH2_MASK_TOKEN_ID,
            target_layer_ids: DrafterKind::TARGET_LAYER_IDS.to_vec(),
        }
    }

    pub fn from_hf_config_json(json: &str) -> Result<Self, ConfigError> {
        let root: Value =
            serde_json::from_str(json).map_err(|e| ConfigError::InvalidJson(e.to_string()))?;
        Self::from_hf_config_value(&root)
    }

    pub fn from_hf_config_value(root: &Value) -> Result<Self, ConfigError> {
        if !root.is_object() {
            return Err(ConfigError::InvalidJson(
                "config root must be a JSON object".to_string(),
            ));
        }
        let mut cfg = Self::inkling2_dflash2();
        for candidate in candidate_objects(root) {
            if let Some(v) = get_usize(candidate, &["hidden_size"]) {
                cfg.hidden_size = v;
            }
            if let Some(v) = get_usize(candidate, &["num_hidden_layers", "num_layers"]) {
                cfg.num_hidden_layers = v;
            }
            if let Some(v) = get_usize(candidate, &["intermediate_size"]) {
                cfg.intermediate_size = v;
            }
            if let Some(v) = get_usize(candidate, &["num_attention_heads"]) {
                cfg.num_attention_heads = v;
            }
            if let Some(v) = get_usize(candidate, &["num_key_value_heads"]) {
                cfg.num_key_value_heads = v;
            }
            if let Some(v) = get_usize(candidate, &["head_dim"]) {
                cfg.head_dim = v;
            }
            if let Some(v) = get_usize(candidate, &["sliding_window", "sliding_window_size"]) {
                cfg.sliding_window = v;
            }
            if let Some(v) = get_f64(candidate, &["rope_theta"]) {
                cfg.rope_theta = v;
            }
            if let Some(v) = get_usize(candidate, &["block_size"]) {
                cfg.block_size = v;
            }
            if let Some(v) = get_usize(candidate, &["conv_kernel_size"]) {
                cfg.conv_kernel_size = v;
            }
            if let Some(v) = get_usize(candidate, &["conv_group_size"]) {
                cfg.conv_group_size = v;
            }
            if let Some(v) = get_usize(candidate, &["selector_rank"]) {
                cfg.selector_rank = v;
            }
            if let Some(v) = get_usize(candidate, &["selector_top_k"]) {
                cfg.selector_top_k = v;
            }
            if let Some(v) = get_token_id(candidate, &["mask_token_id"]) {
                cfg.mask_token_id = v;
            }
            if let Some(v) = get_usize_vec(candidate, &["target_layer_ids"]) {
                cfg.target_layer_ids = v;
            }
        }
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<(), ConfigError> {
        let fail = |msg: &str| Err(ConfigError::Validation(msg.to_string()));
        if self.hidden_size == 0
            || self.num_hidden_layers == 0
            || self.num_attention_heads == 0
            || self.num_key_value_heads == 0
            || self.head_dim == 0
            || self.intermediate_size == 0
            || self.sliding_window == 0
            || self.block_size == 0
            || self.selector_rank == 0
            || self.selector_top_k == 0
            || self.selector_top_k > self.selector_rank
        {
            return fail("dflash2 dimensions are inconsistent");
        }
        Ok(())
    }

    pub fn kv_bytes_per_token(&self) -> usize {
        self.num_hidden_layers * 2 * self.num_key_value_heads * self.head_dim * 2
    }

    pub fn kv_bytes_per_stream(&self) -> usize {
        self.kv_bytes_per_token() * self.sliding_window
    }

    pub fn weight_elements(&self) -> usize {
        let h = self.hidden_size;
        let q_dim = self.num_attention_heads * self.head_dim;
        let kv_dim = self.num_key_value_heads * self.head_dim;
        let attn = 2 * h * q_dim + 2 * h * kv_dim;
        let mlp = 3 * h * self.intermediate_size;
        let norms = 2 * h;
        let conv = h * self.conv_kernel_size;
        let per_layer = attn + mlp + norms + conv;
        self.num_hidden_layers * per_layer + h * self.selector_rank
    }

    pub fn weight_bytes_bf16(&self) -> usize {
        self.weight_elements() * 2
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Inkling2DSparkConfig {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub intermediate_size: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub local_layer_ids: Vec<usize>,
    pub sliding_window: usize,
    pub rope_theta: f64,
    pub block_size: usize,
    pub markov_rank: usize,
    pub target_layer_ids: Vec<usize>,
}

impl Default for Inkling2DSparkConfig {
    fn default() -> Self {
        Self::inkling2_dspark()
    }
}

impl Inkling2DSparkConfig {
    pub fn inkling2_dspark() -> Self {
        Self {
            hidden_size: HIDDEN_SIZE,
            num_hidden_layers: 3,
            intermediate_size: 9216,
            num_attention_heads: 24,
            num_key_value_heads: 8,
            head_dim: 128,
            local_layer_ids: vec![0, 2],
            sliding_window: 1024,
            rope_theta: 1_000_000.0,
            block_size: 8,
            markov_rank: 256,
            target_layer_ids: DrafterKind::TARGET_LAYER_IDS.to_vec(),
        }
    }

    pub fn from_hf_config_json(json: &str) -> Result<Self, ConfigError> {
        let root: Value =
            serde_json::from_str(json).map_err(|e| ConfigError::InvalidJson(e.to_string()))?;
        Self::from_hf_config_value(&root)
    }

    pub fn from_hf_config_value(root: &Value) -> Result<Self, ConfigError> {
        if !root.is_object() {
            return Err(ConfigError::InvalidJson(
                "config root must be a JSON object".to_string(),
            ));
        }
        let mut cfg = Self::inkling2_dspark();
        for candidate in candidate_objects(root) {
            if let Some(v) = get_usize(candidate, &["hidden_size"]) {
                cfg.hidden_size = v;
            }
            if let Some(v) = get_usize(candidate, &["num_hidden_layers", "num_layers"]) {
                cfg.num_hidden_layers = v;
            }
            if let Some(v) = get_usize(candidate, &["intermediate_size"]) {
                cfg.intermediate_size = v;
            }
            if let Some(v) = get_usize(candidate, &["num_attention_heads"]) {
                cfg.num_attention_heads = v;
            }
            if let Some(v) = get_usize(candidate, &["num_key_value_heads"]) {
                cfg.num_key_value_heads = v;
            }
            if let Some(v) = get_usize(candidate, &["head_dim"]) {
                cfg.head_dim = v;
            }
            if let Some(v) = get_usize_vec(candidate, &["local_layer_ids"]) {
                cfg.local_layer_ids = v;
            }
            if let Some(v) = get_usize(candidate, &["sliding_window", "sliding_window_size"]) {
                cfg.sliding_window = v;
            }
            if let Some(v) = get_f64(candidate, &["rope_theta"]) {
                cfg.rope_theta = v;
            }
            if let Some(v) = get_usize(candidate, &["block_size"]) {
                cfg.block_size = v;
            }
            if let Some(v) = get_usize(candidate, &["markov_rank"]) {
                cfg.markov_rank = v;
            }
            if let Some(v) = get_usize_vec(candidate, &["target_layer_ids"]) {
                cfg.target_layer_ids = v;
            }
        }
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<(), ConfigError> {
        let fail = |msg: &str| Err(ConfigError::Validation(msg.to_string()));
        if self.hidden_size == 0
            || self.num_hidden_layers == 0
            || self.num_attention_heads == 0
            || self.num_key_value_heads == 0
            || self.head_dim == 0
            || self.intermediate_size == 0
            || self.sliding_window == 0
            || self.block_size == 0
            || self.markov_rank == 0
        {
            return fail("dspark dimensions are inconsistent");
        }
        if self
            .local_layer_ids
            .iter()
            .any(|&layer| layer >= self.num_hidden_layers)
        {
            return fail("dspark local_layer_ids out of range");
        }
        Ok(())
    }

    pub fn is_local_layer(&self, layer: usize) -> bool {
        self.local_layer_ids.contains(&layer)
    }

    pub fn local_kv_bytes_per_token(&self) -> usize {
        self.local_layer_ids.len() * 2 * self.num_key_value_heads * self.head_dim * 2
    }

    pub fn local_kv_bytes_per_stream(&self) -> usize {
        self.local_kv_bytes_per_token() * self.sliding_window
    }

    pub fn weight_elements(&self, vocab_size: usize) -> usize {
        let h = self.hidden_size;
        let q_dim = self.num_attention_heads * self.head_dim;
        let kv_dim = self.num_key_value_heads * self.head_dim;
        let attn = 2 * h * q_dim + 2 * h * kv_dim;
        let mlp = 3 * h * self.intermediate_size;
        let norms = 2 * h;
        let per_layer = attn + mlp + norms;
        let markov = vocab_size * self.markov_rank + self.markov_rank * h;
        self.num_hidden_layers * per_layer + markov
    }

    pub fn weight_bytes_bf16(&self, vocab_size: usize) -> usize {
        self.weight_elements(vocab_size) * 2
    }
}

fn candidate_objects(root: &Value) -> Vec<&Value> {
    let mut out = vec![root];
    for key in ["text_config", "language_config", "llm_config"] {
        if let Some(nested) = root.get(key)
            && nested.is_object()
        {
            out.push(nested);
        }
    }
    if let Some(model) = root.get("model") {
        for key in ["text_config", "language_config"] {
            if let Some(nested) = model.get(key)
                && nested.is_object()
            {
                out.push(nested);
            }
        }
    }
    out
}

fn get_usize(obj: &Value, keys: &[&str]) -> Option<usize> {
    keys.iter()
        .find_map(|key| obj.get(*key).and_then(Value::as_u64).map(|v| v as usize))
}

fn get_f64(obj: &Value, keys: &[&str]) -> Option<f64> {
    keys.iter()
        .find_map(|key| obj.get(*key).and_then(Value::as_f64))
}

fn get_bool(obj: &Value, keys: &[&str]) -> Option<bool> {
    keys.iter()
        .find_map(|key| obj.get(*key).and_then(Value::as_bool))
}

fn get_token_id(obj: &Value, keys: &[&str]) -> Option<u32> {
    keys.iter().find_map(|key| {
        let value = obj.get(*key)?;
        match value {
            Value::Array(items) => items.first().and_then(Value::as_u64),
            _ => value.as_u64(),
        }
        .map(|v| v as u32)
    })
}

fn get_usize_vec(obj: &Value, keys: &[&str]) -> Option<Vec<usize>> {
    keys.iter().find_map(|key| {
        obj.get(*key).and_then(Value::as_array).map(|items| {
            items
                .iter()
                .filter_map(Value::as_u64)
                .map(|v| v as usize)
                .collect()
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checkpoint_constants_match_verified_facts() {
        let cfg = Inkling2Config::inkling2_mini();
        assert_eq!(cfg.hidden_size, 2304);
        assert_eq!(cfg.num_hidden_layers, 24);
        assert_eq!(cfg.vocab_size, 201_024);
        assert_eq!(cfg.unpadded_vocab_size, 200_058);
        assert_eq!(cfg.eos_token_id, 200_006);
        assert_eq!(cfg.pad_token_id, 199_999);
        assert_eq!(cfg.image_token_id, 200_054);
        assert_eq!(cfg.dflash2_mask_token_id, 200_056);
        assert_eq!(cfg.model_max_length, 1_048_576);
        assert_eq!(cfg.num_attention_heads, 24);
        assert_eq!(cfg.num_key_value_heads, 8);
        assert_eq!(cfg.head_dim, 128);
        assert_eq!(cfg.d_rel, 16);
        assert_eq!(cfg.rel_extent, 1024);
        assert_eq!(cfg.sliding_window_size, 1024);
        assert_eq!(cfg.sconv_kernel_size, 4);
        assert!((cfg.rms_norm_eps - 1e-6).abs() < 1e-12);
        assert!((cfg.qk_l2_clip_threshold - 16.0 * std::f64::consts::SQRT_2).abs() < 1e-12);
        assert!((cfg.qk_l2_clip_threshold - 22.627416997969522).abs() < 1e-12);
        assert_eq!(cfg.rel_l2_clip_threshold, 8.0);
        assert_eq!(cfg.log_scaling_n_floor, 8192);
        assert!((cfg.log_scaling_alpha - 0.1).abs() < 1e-7);
        assert!(cfg.use_value_norm_no_gamma);
        assert_eq!(cfg.final_logit_softcapping, 30.0);
        assert_eq!(GLOBAL_PHYSICAL_LAYERS, [5, 11, 17, 23]);
        assert_eq!(LOCAL_PHYSICAL_LAYERS.len(), 20);
        assert_eq!(cfg.core_start, 6);
        assert_eq!(cfg.core_end, 18);
        assert_eq!(cfg.num_passes, 3);
        assert_eq!(cfg.gate_rank, 64);
        assert!(!cfg.is_varloop);
        assert_eq!(cfg.n_layers_per_attn_res_block, 6);
        assert!(cfg.attn_res_normalize_values);
        assert_eq!(cfg.n_routed_experts, 128);
        assert_eq!(cfg.num_experts_per_tok, 8);
        assert_eq!(cfg.n_shared_experts, 0);
        assert_eq!(cfg.intermediate_size, 1152);
        assert_eq!(cfg.mlp_gate_softcap, 4.0);
        assert_eq!(cfg.mlp_up_softcap, 25.0);
        assert_eq!(cfg.route_scale, 8.0);
        assert!(cfg.use_gate_bias);
        assert_eq!(NVFP4_AMAX_OUTER_SCALE_DIVISOR, 2688.0);
        assert!(cfg.validate().is_ok());
        assert_eq!(Inkling2Config::default(), cfg);
    }

    #[test]
    fn visit_counts_are_48_total_8_global_40_local() {
        let cfg = Inkling2Config::inkling2_mini();
        assert_eq!(cfg.num_logical_visits(), 48);
        assert_eq!(cfg.num_global_visits(), 8);
        assert_eq!(cfg.num_local_visits(), 40);
        assert_eq!(cfg.physical_visit_count(0), 1);
        assert_eq!(cfg.physical_visit_count(5), 1);
        assert_eq!(cfg.physical_visit_count(6), 3);
        assert_eq!(cfg.physical_visit_count(17), 3);
        assert_eq!(cfg.physical_visit_count(18), 1);
        assert_eq!(cfg.physical_visit_count(23), 1);
        assert!(cfg.is_global_physical_layer(5));
        assert!(cfg.is_global_physical_layer(11));
        assert!(cfg.is_global_physical_layer(17));
        assert!(cfg.is_global_physical_layer(23));
        assert!(!cfg.is_global_physical_layer(0));
        assert!(!cfg.is_global_physical_layer(22));
        assert!(cfg.is_local_physical_layer(22));
    }

    #[test]
    fn global_kv_and_swa_ring_bytes_match_anchor_values() {
        let cfg = Inkling2Config::inkling2_mini();
        assert_eq!(
            cfg.global_kv_bytes_per_token(KvCacheDType::FP8E4M3),
            16 * 1024
        );
        assert_eq!(cfg.global_kv_bytes_per_token(KvCacheDType::BF16), 32 * 1024);
        assert_eq!(
            cfg.global_kv_bytes_per_token_default(),
            cfg.global_kv_bytes_per_token(KvCacheDType::FP8E4M3)
        );
        assert_eq!(
            cfg.swa_ring_bytes_per_slot(KvCacheDType::FP8E4M3),
            80 * 1024 * 1024
        );
        assert_eq!(
            cfg.swa_ring_bytes_per_slot(KvCacheDType::BF16),
            160 * 1024 * 1024
        );
    }

    #[test]
    fn sconv_state_is_about_3p8_mib_per_sequence() {
        let cfg = Inkling2Config::inkling2_mini();
        assert_eq!(cfg.sconv_channels(), 6656);
        assert_eq!(cfg.sconv_state_bytes_per_seq(), 3_833_856);
        let mib = cfg.sconv_state_bytes_per_seq() as f64 / (1024.0 * 1024.0);
        assert!((mib - 3.65625).abs() < 1e-9, "3.65625 MiB, got {mib}");
    }

    #[test]
    fn quant_mode_strict_vs_spark_per_layer_formats() {
        assert_eq!(
            QuantMode::Strict.expert_dtype_for_layer(0),
            WeightQuantDtype::NVFP4
        );
        assert_eq!(
            QuantMode::Strict.expert_dtype_for_layer(19),
            WeightQuantDtype::NVFP4
        );
        assert_eq!(
            QuantMode::Strict.expert_dtype_for_layer(20),
            WeightQuantDtype::MXFP8
        );
        assert_eq!(
            QuantMode::Strict.expert_dtype_for_layer(23),
            WeightQuantDtype::MXFP8
        );
        assert_eq!(
            QuantMode::SparkFullNvfp4.expert_dtype_for_layer(23),
            WeightQuantDtype::NVFP4
        );
        assert_eq!(
            QuantMode::Strict.dense_attention_dtype(),
            WeightQuantDtype::BF16
        );
        assert_eq!(
            QuantMode::SparkFullNvfp4.dense_attention_dtype(),
            WeightQuantDtype::NVFP4
        );
        assert_eq!(
            QuantMode::SparkFullNvfp4.lm_head_dtype(),
            WeightQuantDtype::NVFP4
        );
        assert!(QuantMode::SparkFullNvfp4.is_spark_full_nvfp4());
        assert!(!QuantMode::Strict.is_spark_full_nvfp4());
        assert_eq!(QuantMode::default(), QuantMode::Strict);
    }

    #[test]
    fn weight_storage_formulas_are_exact() {
        let cfg = Inkling2Config::inkling2_mini();
        assert_eq!(cfg.expert_elements_per_expert(), 7_962_624);
        assert_eq!(cfg.expert_elements_per_layer(), 1_019_215_872);
        assert_eq!(WeightQuantDtype::NVFP4.storage_bytes(16), 9);
        assert_eq!(
            WeightQuantDtype::NVFP4.storage_bytes(cfg.expert_elements_per_expert()),
            4_478_976
        );
        assert_eq!(
            WeightQuantDtype::NVFP4.storage_bytes(cfg.expert_elements_per_layer()),
            573_308_928
        );
        assert_eq!(WeightQuantDtype::MXFP8.storage_bytes(32), 33);
        assert_eq!(
            WeightQuantDtype::MXFP8.storage_bytes(cfg.expert_elements_per_expert()),
            8_211_456
        );
        assert_eq!(
            cfg.expert_weight_bytes_per_layer(0, QuantMode::Strict),
            573_308_928
        );
        assert_eq!(
            cfg.expert_weight_bytes_per_layer(20, QuantMode::Strict),
            1_051_066_368
        );
        assert_eq!(
            cfg.expert_weight_bytes_per_layer(23, QuantMode::SparkFullNvfp4),
            573_308_928
        );
        assert_eq!(cfg.dense_attention_elements_per_layer(), 26_836_992);
        assert_eq!(
            cfg.dense_attention_weight_bytes_per_layer(QuantMode::Strict),
            53_673_984
        );
        assert_eq!(
            cfg.dense_attention_weight_bytes_per_layer(QuantMode::SparkFullNvfp4),
            15_095_808
        );
        assert_eq!(cfg.lm_head_elements(), 463_159_296);
        assert_eq!(cfg.embedding_weight_bytes(), 926_318_592);
        assert_eq!(cfg.lm_head_weight_bytes(QuantMode::Strict), 926_318_592);
        assert_eq!(
            cfg.lm_head_weight_bytes(QuantMode::SparkFullNvfp4),
            260_527_104
        );
    }

    #[test]
    fn reasoning_effort_numeric_mapping_and_budgets_are_exact() {
        let cases = [
            (ReasoningEffort::None, 0.0_f32, 0_usize),
            (ReasoningEffort::Minimal, 0.5, 512),
            (ReasoningEffort::Low, 1.0, 1024),
            (ReasoningEffort::Medium, 2.0, 2048),
            (ReasoningEffort::High, 4.0, 4096),
            (ReasoningEffort::XHigh, 8.0, 8192),
            (ReasoningEffort::Max, 16.0, 16384),
            (ReasoningEffort::Custom(3.0), 3.0, 3072),
            (ReasoningEffort::Custom(0.25), 0.25, 256),
            (ReasoningEffort::Custom(-2.0), 0.0, 0),
        ];
        for (effort, multiplier, budget) in cases {
            assert_eq!(effort.multiplier(), multiplier, "{effort:?}");
            assert_eq!(effort.token_budget(), budget, "{effort:?}");
            assert_eq!(effort.is_enabled(), budget > 0, "{effort:?}");
        }
        assert_eq!(ReasoningEffort::default(), ReasoningEffort::Medium);
        assert_eq!(ReasoningEffort::Max.token_budget_capped(1000), 1000);
        assert_eq!(ReasoningEffort::Custom(f32::NAN).token_budget(), 0);
    }

    #[test]
    fn reasoning_effort_parsing() {
        assert_eq!(
            "none".parse::<ReasoningEffort>().unwrap(),
            ReasoningEffort::None
        );
        assert_eq!(
            " Low ".parse::<ReasoningEffort>().unwrap(),
            ReasoningEffort::Low
        );
        assert_eq!(
            "x-high".parse::<ReasoningEffort>().unwrap(),
            ReasoningEffort::XHigh
        );
        assert_eq!(
            "MAX".parse::<ReasoningEffort>().unwrap(),
            ReasoningEffort::Max
        );
        assert_eq!(
            "2.5".parse::<ReasoningEffort>().unwrap(),
            ReasoningEffort::Custom(2.5)
        );
        assert!("bogus".parse::<ReasoningEffort>().is_err());
    }

    #[test]
    fn hf_parser_overlays_root_and_nested_text_config() {
        let json = r#"{
            "hidden_size": 2304,
            "vocab_size": 201024,
            "eos_token_id": [200006, 200007],
            "text_config": { "core_end": 18, "num_passes": 3, "gate_rank": 64 },
            "unknown_field": true
        }"#;
        let cfg = Inkling2Config::from_hf_config_json(json).unwrap();
        assert_eq!(cfg.hidden_size, 2304);
        assert_eq!(cfg.eos_token_id, 200_006);
        assert_eq!(cfg.core_end, 18);
        assert_eq!(cfg.num_passes, 3);
        assert_eq!(cfg.gate_rank, 64);
        assert_eq!(cfg.num_hidden_layers, 24);
        assert_eq!(cfg.model_max_length, 1_048_576);

        let minimal = Inkling2Config::from_hf_config_json("{}").unwrap();
        assert_eq!(minimal, Inkling2Config::inkling2_mini());

        assert!(Inkling2Config::from_hf_config_json("{not json").is_err());
        assert!(Inkling2Config::from_hf_config_json("[1,2]").is_err());
        let bad = Inkling2Config::from_hf_config_json(r#"{"vocab_size": 100}"#);
        assert!(bad.is_err());
    }

    #[test]
    fn vision_config_matches_checkpoint() {
        let cfg = Inkling2VisionConfig::inkling2_vision();
        assert_eq!(cfg.num_hidden_layers, 23);
        assert_eq!(cfg.hidden_size, 1024);
        assert_eq!(cfg.num_attention_heads, 16);
        assert_eq!(cfg.head_dim, 64);
        assert_eq!(cfg.mlp_ratio, 4.0);
        assert_eq!(cfg.mlp_intermediate_size(), 4096);
        assert_eq!(cfg.native_patch_size, 20);
        assert_eq!(cfg.adapter_merge_size, 2);
        assert_eq!(cfg.tile_side_px(), 40);
        assert_eq!(cfg.merged_dim(), 4096);
        assert_eq!(cfg.projection_hidden_dim, 4096);
        assert_eq!(cfg.text_hidden_size, 2304);
        assert_eq!(cfg.image_tokens_for_tiles(7), 7);
        assert_eq!(cfg.posemb_grid_size, 32);
        assert_eq!(cfg.layer_norm_eps, 1e-5);
        assert!(cfg.validate().is_ok());

        let parsed = Inkling2VisionConfig::from_hf_config_json(r#"{"hidden_size": 1024}"#).unwrap();
        assert_eq!(parsed, cfg);
        assert!(Inkling2VisionConfig::from_hf_config_json("nope").is_err());
    }

    #[test]
    fn dflash2_config_matches_checkpoint() {
        let cfg = Inkling2DFlash2Config::inkling2_dflash2();
        assert_eq!(cfg.num_hidden_layers, 5);
        assert_eq!(cfg.hidden_size, 2304);
        assert_eq!(cfg.num_attention_heads, 32);
        assert_eq!(cfg.num_key_value_heads, 8);
        assert_eq!(cfg.head_dim, 128);
        assert_eq!(cfg.intermediate_size, 6912);
        assert_eq!(cfg.sliding_window, 2048);
        assert_eq!(cfg.rope_theta, 10_000.0);
        assert_eq!(cfg.block_size, 8);
        assert_eq!(cfg.conv_kernel_size, 2);
        assert_eq!(cfg.conv_group_size, 16);
        assert_eq!(cfg.selector_rank, 256);
        assert_eq!(cfg.selector_top_k, 16);
        assert_eq!(cfg.mask_token_id, 200_056);
        assert_eq!(cfg.target_layer_ids, vec![5, 23, 41, 48]);
        assert_eq!(cfg.kv_bytes_per_token(), 20_480);
        assert_eq!(cfg.kv_bytes_per_stream(), 20_480 * 2048);
        assert!(cfg.validate().is_ok());
        assert_eq!(DrafterKind::DFlash2.block_size(), 8);
        assert_eq!(DrafterKind::DFlash2.target_layer_ids(), &[5, 23, 41, 48]);

        let parsed = Inkling2DFlash2Config::from_hf_config_json(
            r#"{"text_config":{"rope_theta":10000.0,"block_size":8}}"#,
        )
        .unwrap();
        assert_eq!(parsed.rope_theta, 10_000.0);
        assert_eq!(parsed.block_size, 8);
    }

    #[test]
    fn dspark_config_matches_checkpoint() {
        let cfg = Inkling2DSparkConfig::inkling2_dspark();
        assert_eq!(cfg.num_hidden_layers, 3);
        assert_eq!(cfg.hidden_size, 2304);
        assert_eq!(cfg.num_attention_heads, 24);
        assert_eq!(cfg.num_key_value_heads, 8);
        assert_eq!(cfg.head_dim, 128);
        assert_eq!(cfg.intermediate_size, 9216);
        assert_eq!(cfg.local_layer_ids, vec![0, 2]);
        assert!(cfg.is_local_layer(0));
        assert!(cfg.is_local_layer(2));
        assert!(!cfg.is_local_layer(1));
        assert_eq!(cfg.sliding_window, 1024);
        assert_eq!(cfg.rope_theta, 1_000_000.0);
        assert_eq!(cfg.block_size, 8);
        assert_eq!(cfg.markov_rank, 256);
        assert_eq!(cfg.target_layer_ids, vec![5, 23, 41, 48]);
        assert_eq!(cfg.local_kv_bytes_per_token(), 8192);
        assert_eq!(cfg.local_kv_bytes_per_stream(), 8192 * 1024);
        assert!(cfg.validate().is_ok());
        assert_eq!(DrafterKind::DSpark.target_layer_ids(), &[5, 23, 41, 48]);
    }

    #[test]
    fn configs_are_serde_round_trippable() {
        fn round_trip<T>(value: &T)
        where
            T: Serialize + for<'de> Deserialize<'de>,
        {
            let json = serde_json::to_string(value).unwrap();
            let back: T = serde_json::from_str(&json).unwrap();
            assert_eq!(serde_json::to_string(&back).unwrap(), json);
        }
        let cfg = Inkling2Config::inkling2_mini();
        let json = serde_json::to_string(&cfg).unwrap();
        let back: Inkling2Config = serde_json::from_str(&json).unwrap();
        assert!((back.qk_l2_clip_threshold - cfg.qk_l2_clip_threshold).abs() < 1e-12);
        let mut back_fixed = back.clone();
        back_fixed.qk_l2_clip_threshold = cfg.qk_l2_clip_threshold;
        assert_eq!(back_fixed, cfg);

        round_trip(&Inkling2VisionConfig::inkling2_vision());
        round_trip(&Inkling2DFlash2Config::inkling2_dflash2());
        round_trip(&Inkling2DSparkConfig::inkling2_dspark());
        round_trip(&ReasoningEffort::Custom(1.5));
        round_trip(&QuantMode::SparkFullNvfp4);
    }
}
