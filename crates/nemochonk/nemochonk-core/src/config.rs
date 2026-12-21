use serde::{Deserialize, Serialize};
use thiserror::Error;

pub const HIDDEN_SIZE: usize = 3072;
pub const NUM_SUBLAYERS: usize = 72;
pub const NUM_BLOCKS: usize = 40;
pub const NUM_GDP_BLOCKS: usize = 32;
pub const NUM_DSA_BLOCKS: usize = 8;
pub const NUM_DENSE_FFN_BLOCKS: usize = 4;
pub const NUM_MOE_BLOCKS: usize = 28;
pub const VOCAB_SIZE: usize = 262_144;
pub const MAX_POSITION_EMBEDDINGS: usize = 1_048_576;
pub const NORM_EPS: f32 = 1e-5;
pub const DENSE_FFN_HIDDEN_DIM: usize = 12_288;

pub const GDP_N_QK_HEADS: usize = 24;
pub const GDP_N_V_HEADS: usize = 24;
pub const GDP_QK_HEAD_DIM: usize = 128;
pub const GDP_V_HEAD_DIM: usize = 64;
pub const GDP_CONV_KERNEL: usize = 4;
pub const GDP_NUM_HOUSEHOLDER: usize = 3;

pub const DSA_N_HEADS: usize = 16;
pub const DSA_N_KV_HEADS: usize = 1;
pub const DSA_HEAD_DIM: usize = 256;
pub const DSA_INDEXER_TOPK: usize = 2048;
pub const DSA_INDEXER_N_HEADS: usize = 4;
pub const DSA_INDEXER_HEAD_DIM: usize = 128;
pub const DSA_INDEXER_NORM_EPS: f32 = 1e-6;

pub const MOE_NUM_EXPERTS: usize = 512;
pub const MOE_TOP_K: usize = 10;
pub const MOE_EXPERT_HIDDEN_DIM: usize = 4096;
pub const MOE_EXPERT_LATENT_DIM: usize = 768;
pub const MOE_NUM_SHARED_EXPERTS: usize = 1;
pub const MOE_ROUTED_SCALE: f32 = 3.16;
pub const ACTIVATION_TANH_CLAMP_SCALE: f32 = 16.0;

pub const WIDE_RESIDUAL_NUM_STREAMS: usize = 3;
pub const WIDE_RESIDUAL_MAX_FORGET: f32 = 0.1;

pub const MTP_NUM_LAYERS: usize = 1;
pub const MTP_DEPTH: usize = 3;

pub const UNK_TOKEN_ID: u32 = 0;
pub const BOS_TOKEN_ID: u32 = 1;
pub const EOS_TOKEN_ID: u32 = 2;
pub const INST_START_TOKEN_ID: u32 = 3;
pub const INST_END_TOKEN_ID: u32 = 4;
pub const AVAILABLE_TOOLS_START_ID: u32 = 5;
pub const AVAILABLE_TOOLS_END_ID: u32 = 6;
pub const TOOL_RESULTS_START_ID: u32 = 7;
pub const TOOL_RESULTS_END_ID: u32 = 8;
pub const TOOL_CALLS_TOKEN_ID: u32 = 9;
pub const IMG_TOKEN_ID: u32 = 10;
pub const PAD_TOKEN_ID: u32 = 11;
pub const IMG_BREAK_TOKEN_ID: u32 = 12;
pub const IMG_END_TOKEN_ID: u32 = 13;
pub const SYSTEM_PROMPT_START_ID: u32 = 17;
pub const SYSTEM_PROMPT_END_ID: u32 = 18;
pub const ARGS_TOKEN_ID: u32 = 32;
pub const CALL_ID_TOKEN_ID: u32 = 33;
pub const THINK_START_TOKEN_ID: u32 = 34;
pub const THINK_END_TOKEN_ID: u32 = 35;
pub const MODEL_SETTINGS_START_ID: u32 = 36;
pub const MODEL_SETTINGS_END_ID: u32 = 37;
pub const NUM_SPECIAL_TOKENS: u32 = 1000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VisionImageSpan {
    pub merged_h: usize,
    pub merged_w: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChunkImageEmbeds {
    /// Token positions relative to the start of a prefill chunk (`0..chunk_len`).
    pub positions: Vec<u32>,
    /// Contiguous BF16 rows as raw `u16`, length == `positions.len() * HIDDEN_SIZE`.
    pub rows_bf16: Vec<u16>,
}

impl ChunkImageEmbeds {
    pub fn is_empty(&self) -> bool {
        self.positions.is_empty()
    }

    pub fn len(&self) -> usize {
        self.positions.len()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PromptImageEmbeds {
    /// Sorted absolute prompt token indices holding `IMG_TOKEN_ID`.
    positions: Vec<usize>,
    /// Contiguous BF16 rows as raw `u16`, length == `positions.len() * HIDDEN_SIZE`.
    rows_bf16: Vec<u16>,
}

impl PromptImageEmbeds {
    pub fn new(positions: Vec<usize>, rows_bf16: Vec<u16>) -> Result<Self, ConfigError> {
        let expected = positions
            .len()
            .checked_mul(HIDDEN_SIZE)
            .ok_or_else(|| ConfigError::Mismatch("image embedding buffer size overflow".into()))?;
        if rows_bf16.len() != expected {
            return Err(ConfigError::Mismatch(format!(
                "image embedding rows_bf16 len {} != positions {} * HIDDEN_SIZE {}",
                rows_bf16.len(),
                positions.len(),
                HIDDEN_SIZE
            )));
        }
        if positions.windows(2).any(|w| w[0] >= w[1]) {
            return Err(ConfigError::Mismatch(
                "image embedding positions must be strictly ascending".into(),
            ));
        }
        Ok(Self {
            positions,
            rows_bf16,
        })
    }

    pub fn is_empty(&self) -> bool {
        self.positions.is_empty()
    }

    pub fn len(&self) -> usize {
        self.positions.len()
    }

    pub fn first_pos(&self) -> Option<usize> {
        self.positions.first().copied()
    }

    pub fn slice_range(&self, start: usize, end: usize) -> Option<ChunkImageEmbeds> {
        if start >= end || self.positions.is_empty() {
            return None;
        }
        let lo = self.positions.partition_point(|&p| p < start);
        let hi = self.positions.partition_point(|&p| p < end);
        if lo == hi {
            return None;
        }
        let positions = self.positions[lo..hi]
            .iter()
            .map(|&p| (p - start) as u32)
            .collect();
        let rows_bf16 = self.rows_bf16[lo * HIDDEN_SIZE..hi * HIDDEN_SIZE].to_vec();
        Some(ChunkImageEmbeds {
            positions,
            rows_bf16,
        })
    }
}

pub const HYBRID_LAYER_PATTERN: &str =
    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";

#[derive(Debug, Error)]
pub enum ConfigError {
    #[error("failed to parse params.json: {0}")]
    Json(#[from] serde_json::Error),
    #[error("invalid hybrid_layer_pattern at index {index}: unexpected symbol '{symbol}'")]
    InvalidPattern { index: usize, symbol: char },
    #[error("configuration mismatch: {0}")]
    Mismatch(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum KvCacheDType {
    Fp8E4M3,
    Bf16,
}

impl KvCacheDType {
    pub const fn bytes_per_token_per_layer(self, head_dim: usize) -> usize {
        match self {
            Self::Fp8E4M3 => 2 * head_dim + 2 * (head_dim / 128) * 4,
            Self::Bf16 => 4 * head_dim,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum ReasoningEffort {
    None,
    Low,
    #[default]
    High,
    Max,
}

impl ReasoningEffort {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "none" | "off" => Some(Self::None),
            "low" | "minimal" => Some(Self::Low),
            "medium" | "high" => Some(Self::High),
            "xhigh" | "max" => Some(Self::Max),
            _ => None,
        }
    }

    pub const fn as_model_setting(self) -> Option<&'static str> {
        match self {
            Self::None => None,
            Self::Low => Some("low"),
            Self::High => Some("high"),
            Self::Max => Some("max"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MixerType {
    GdpLinear,
    DsaSparseMqa,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FfnType {
    None,
    Dense,
    LatentMoe,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct LayerBlockSpec {
    pub block_idx: usize,
    pub mixer_sublayer: usize,
    pub ffn_sublayer: Option<usize>,
    pub mixer: MixerType,
    pub ffn: FfnType,
    pub has_indexer: bool,
    pub gdp_idx: Option<usize>,
    pub dsa_idx: Option<usize>,
    pub moe_idx: Option<usize>,
}

pub fn parse_hybrid_layer_pattern(
    pattern: &str,
    sharing_csv: Option<&str>,
) -> Result<(Vec<LayerBlockSpec>, Vec<usize>), ConfigError> {
    let sharing_modes: Option<Vec<&str>> = sharing_csv.map(|s| s.split(',').collect());
    if let Some(ref modes) = sharing_modes
        && modes.len() != pattern.len()
    {
        return Err(ConfigError::Mismatch(format!(
            "dsa.sharing length {} != hybrid_layer_pattern length {}",
            modes.len(),
            pattern.len()
        )));
    }

    let mut blocks: Vec<LayerBlockSpec> = Vec::new();
    let mut sublayer_to_block: Vec<usize> = Vec::with_capacity(pattern.len());
    let mut gdp_count = 0usize;
    let mut dsa_count = 0usize;
    let mut moe_count = 0usize;

    for (sub_idx, ch) in pattern.chars().enumerate() {
        match ch {
            'M' | '*' => {
                let block_idx = blocks.len();
                let mixer = if ch == 'M' {
                    MixerType::GdpLinear
                } else {
                    MixerType::DsaSparseMqa
                };
                let (gdp_idx, dsa_idx, has_indexer) = match mixer {
                    MixerType::GdpLinear => {
                        let idx = gdp_count;
                        gdp_count += 1;
                        (Some(idx), None, false)
                    }
                    MixerType::DsaSparseMqa => {
                        let idx = dsa_count;
                        dsa_count += 1;
                        let own_idx = match &sharing_modes {
                            Some(modes) => modes[sub_idx] == "full",
                            None => true,
                        };
                        (None, Some(idx), own_idx)
                    }
                };
                blocks.push(LayerBlockSpec {
                    block_idx,
                    mixer_sublayer: sub_idx,
                    ffn_sublayer: None,
                    mixer,
                    ffn: FfnType::None,
                    has_indexer,
                    gdp_idx,
                    dsa_idx,
                    moe_idx: None,
                });
                sublayer_to_block.push(block_idx);
            }
            '-' | 'E' => {
                let last = blocks
                    .last_mut()
                    .ok_or(ConfigError::InvalidPattern {
                        index: sub_idx,
                        symbol: ch,
                    })?;
                if last.ffn != FfnType::None {
                    return Err(ConfigError::InvalidPattern {
                        index: sub_idx,
                        symbol: ch,
                    });
                }
                last.ffn_sublayer = Some(sub_idx);
                if ch == '-' {
                    last.ffn = FfnType::Dense;
                } else {
                    last.ffn = FfnType::LatentMoe;
                    last.moe_idx = Some(moe_count);
                    moe_count += 1;
                }
                sublayer_to_block.push(last.block_idx);
            }
            other => {
                return Err(ConfigError::InvalidPattern {
                    index: sub_idx,
                    symbol: other,
                });
            }
        }
    }

    Ok((blocks, sublayer_to_block))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TpConfig {
    pub tp_size: u32,
    pub tp_rank: u32,
}

impl TpConfig {
    pub const fn tp1() -> Self {
        Self {
            tp_size: 1,
            tp_rank: 0,
        }
    }

    pub fn new(tp_size: u32, tp_rank: u32) -> Result<Self, ConfigError> {
        if tp_size != 1 && tp_size != 2 {
            return Err(ConfigError::Mismatch(format!(
                "unsupported tp_size {tp_size} (supported: 1, 2)"
            )));
        }
        if tp_rank >= tp_size {
            return Err(ConfigError::Mismatch(format!(
                "tp_rank {tp_rank} out of range for tp_size {tp_size}"
            )));
        }
        Ok(Self { tp_size, tp_rank })
    }

    pub const fn is_tp(&self) -> bool {
        self.tp_size > 1
    }
}

impl Default for TpConfig {
    fn default() -> Self {
        Self::tp1()
    }
}

/// Exact per-rank local geometry for a tensor-parallel deployment.
///
/// All fields are the dimensions of the tensors stored in this rank's
/// `.ncbin` manifest. `for_tp(1)` reproduces the unsharded model; `for_tp(2)`
/// is the frozen TP=2 contract (12 GDP qk/v heads, 8 DSA heads, dense inter
/// 6144, MoE/shared inter 2048; KV heads and latent dim stay full).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LocalTpGeo {
    pub tp_size: u32,
    pub hidden_size: usize,
    pub gdp_n_qk_heads: usize,
    pub gdp_n_v_heads: usize,
    pub gdp_qk_head_dim: usize,
    pub gdp_v_head_dim: usize,
    pub gdp_num_householder: usize,
    pub gdp_qdim: usize,
    pub gdp_kdim: usize,
    pub gdp_vdim: usize,
    pub gdp_conv_dim: usize,
    pub gdp_out_dim: usize,
    pub gdp_qkv_gate_dim: usize,
    pub gdp_db_dim: usize,
    pub dsa_n_heads: usize,
    pub dsa_n_kv_heads: usize,
    pub dsa_head_dim: usize,
    pub dsa_qdim: usize,
    pub dsa_qkv_rows: usize,
    pub dsa_wo_cols: usize,
    pub dense_ffn_hidden_dim: usize,
    pub moe_expert_hidden_dim: usize,
    pub moe_expert_latent_dim: usize,
}

impl LocalTpGeo {
    pub fn for_tp(tp_size: u32) -> Result<Self, ConfigError> {
        if tp_size != 1 && tp_size != 2 {
            return Err(ConfigError::Mismatch(format!(
                "unsupported tp_size {tp_size} (supported: 1, 2)"
            )));
        }
        let tp = tp_size as usize;
        let gdp_n_qk_heads = GDP_N_QK_HEADS / tp;
        let gdp_n_v_heads = GDP_N_V_HEADS / tp;
        let gdp_qdim = gdp_n_qk_heads * GDP_QK_HEAD_DIM;
        let gdp_kdim = GDP_NUM_HOUSEHOLDER * gdp_n_qk_heads * GDP_QK_HEAD_DIM;
        let gdp_vdim = GDP_NUM_HOUSEHOLDER * gdp_n_v_heads * GDP_V_HEAD_DIM;
        let gdp_out_dim = gdp_n_v_heads * GDP_V_HEAD_DIM;
        let gdp_conv_dim = gdp_qdim + gdp_kdim + gdp_vdim;
        let gdp_qkv_gate_dim = gdp_conv_dim + gdp_out_dim;
        let gdp_db_dim = gdp_n_v_heads * (1 + GDP_NUM_HOUSEHOLDER);
        let dsa_n_heads = DSA_N_HEADS / tp;
        let dsa_qdim = dsa_n_heads * DSA_HEAD_DIM;
        let dsa_qkv_rows = dsa_qdim + 2 * (DSA_N_KV_HEADS * DSA_HEAD_DIM);
        Ok(Self {
            tp_size,
            hidden_size: HIDDEN_SIZE,
            gdp_n_qk_heads,
            gdp_n_v_heads,
            gdp_qk_head_dim: GDP_QK_HEAD_DIM,
            gdp_v_head_dim: GDP_V_HEAD_DIM,
            gdp_num_householder: GDP_NUM_HOUSEHOLDER,
            gdp_qdim,
            gdp_kdim,
            gdp_vdim,
            gdp_conv_dim,
            gdp_out_dim,
            gdp_qkv_gate_dim,
            gdp_db_dim,
            dsa_n_heads,
            dsa_n_kv_heads: DSA_N_KV_HEADS,
            dsa_head_dim: DSA_HEAD_DIM,
            dsa_qdim,
            dsa_qkv_rows,
            dsa_wo_cols: dsa_qdim,
            dense_ffn_hidden_dim: DENSE_FFN_HIDDEN_DIM / tp,
            moe_expert_hidden_dim: MOE_EXPERT_HIDDEN_DIM / tp,
            moe_expert_latent_dim: MOE_EXPERT_LATENT_DIM,
        })
    }

    /// Rebuild local geometry from an already-local `NemoChonkConfig`.
    pub fn from_config(cfg: &NemoChonkConfig, tp_size: u32) -> Result<Self, ConfigError> {
        let mut geo = Self::for_tp(tp_size)?;
        geo.hidden_size = cfg.hidden_size;
        geo.gdp_n_qk_heads = cfg.gdp_n_qk_heads;
        geo.gdp_n_v_heads = cfg.gdp_n_v_heads;
        geo.gdp_conv_dim = cfg.gdp_conv_dim();
        geo.gdp_out_dim = cfg.gdp_output_dim();
        geo.gdp_qkv_gate_dim = geo.gdp_conv_dim + geo.gdp_out_dim;
        geo.gdp_db_dim = cfg.gdp_n_v_heads * (1 + cfg.gdp_num_householder);
        geo.dsa_n_heads = cfg.dsa_n_heads;
        geo.dsa_n_kv_heads = cfg.dsa_n_kv_heads;
        geo.dsa_qdim = cfg.dsa_n_heads * cfg.dsa_head_dim;
        geo.dsa_qkv_rows = geo.dsa_qdim + 2 * (cfg.dsa_n_kv_heads * cfg.dsa_head_dim);
        geo.dsa_wo_cols = geo.dsa_qdim;
        geo.dense_ffn_hidden_dim = cfg.dense_ffn_hidden_dim;
        geo.moe_expert_hidden_dim = cfg.moe_expert_hidden_dim;
        geo.moe_expert_latent_dim = cfg.moe_expert_latent_dim;
        Ok(geo)
    }

    /// Local LM head vocabulary rows stored on each rank.
    pub const fn local_lm_head_vocab(&self, vocab_sharded: bool) -> usize {
        if vocab_sharded && self.tp_size > 1 {
            VOCAB_SIZE / (self.tp_size as usize)
        } else {
            VOCAB_SIZE
        }
    }

    /// Local `moe.latent_up` input columns stored on each rank.
    pub const fn local_latent_up_cols(&self, latent_up_sharded: bool) -> usize {
        if latent_up_sharded && self.tp_size > 1 {
            self.moe_expert_latent_dim / (self.tp_size as usize)
        } else {
            self.moe_expert_latent_dim
        }
    }

    /// Reject a manifest config whose local geometry does not match this rank.
    pub fn validate_config(&self, cfg: &NemoChonkConfig) -> Result<(), ConfigError> {
        let mut errs: Vec<String> = Vec::new();
        let mut check = |name: &str, actual: usize, expected: usize| {
            if actual != expected {
                errs.push(format!("{name}: manifest={actual} expected={expected}"));
            }
        };
        check("hidden_size", cfg.hidden_size, HIDDEN_SIZE);
        check("gdp_n_qk_heads", cfg.gdp_n_qk_heads, self.gdp_n_qk_heads);
        check("gdp_n_v_heads", cfg.gdp_n_v_heads, self.gdp_n_v_heads);
        check("gdp_qk_head_dim", cfg.gdp_qk_head_dim, GDP_QK_HEAD_DIM);
        check("gdp_v_head_dim", cfg.gdp_v_head_dim, GDP_V_HEAD_DIM);
        check("gdp_conv_kernel", cfg.gdp_conv_kernel, GDP_CONV_KERNEL);
        check("gdp_num_householder", cfg.gdp_num_householder, self.gdp_num_householder);
        check("gdp_conv_dim", cfg.gdp_conv_dim(), self.gdp_conv_dim);
        check("gdp_output_dim", cfg.gdp_output_dim(), self.gdp_out_dim);
        check("dsa_n_heads", cfg.dsa_n_heads, self.dsa_n_heads);
        check("dsa_n_kv_heads", cfg.dsa_n_kv_heads, self.dsa_n_kv_heads);
        check("dsa_head_dim", cfg.dsa_head_dim, DSA_HEAD_DIM);
        check("dsa_topk", cfg.dsa_topk, DSA_INDEXER_TOPK);
        check("dsa_indexer_n_heads", cfg.dsa_indexer_n_heads, DSA_INDEXER_N_HEADS);
        check("dsa_indexer_head_dim", cfg.dsa_indexer_head_dim, DSA_INDEXER_HEAD_DIM);
        check("dense_ffn_hidden_dim", cfg.dense_ffn_hidden_dim, self.dense_ffn_hidden_dim);
        check("moe_num_experts", cfg.moe_num_experts, MOE_NUM_EXPERTS);
        check("moe_top_k", cfg.moe_top_k, MOE_TOP_K);
        check("moe_expert_hidden_dim", cfg.moe_expert_hidden_dim, self.moe_expert_hidden_dim);
        check("moe_expert_latent_dim", cfg.moe_expert_latent_dim, self.moe_expert_latent_dim);
        check("moe_num_shared_experts", cfg.moe_num_shared_experts, MOE_NUM_SHARED_EXPERTS);
        check("vocab_size", cfg.vocab_size, VOCAB_SIZE);
        check("num_sublayers", cfg.num_sublayers, NUM_SUBLAYERS);
        check("blocks_len", cfg.blocks.len(), NUM_BLOCKS);
        check("num_gdp_blocks", cfg.num_gdp_blocks(), NUM_GDP_BLOCKS);
        check("num_dsa_blocks", cfg.num_dsa_blocks(), NUM_DSA_BLOCKS);
        check("num_dense_ffn_blocks", cfg.num_dense_ffn_blocks(), NUM_DENSE_FFN_BLOCKS);
        check("num_moe_blocks", cfg.num_moe_blocks(), NUM_MOE_BLOCKS);
        if cfg.hybrid_layer_pattern != HYBRID_LAYER_PATTERN {
            errs.push(format!(
                "hybrid_layer_pattern: manifest={:?} expected={:?}",
                cfg.hybrid_layer_pattern, HYBRID_LAYER_PATTERN
            ));
        }
        if errs.is_empty() {
            Ok(())
        } else {
            Err(ConfigError::Mismatch(format!(
                "manifest local geometry does not match tp_size={} ({}): {}",
                self.tp_size,
                if self.tp_size == 2 { "TP2" } else { "TP1" },
                errs.join("; ")
            )))
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NemoChonkConfig {
    pub hidden_size: usize,
    pub num_sublayers: usize,
    pub dense_ffn_hidden_dim: usize,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub norm_eps: f32,
    pub unemb_logits_in_fp32: bool,
    pub activation_tanh_clamp_scale: f32,
    pub wide_residual_num_streams: usize,
    pub wide_residual_max_forget: f32,

    pub gdp_n_qk_heads: usize,
    pub gdp_n_v_heads: usize,
    pub gdp_qk_head_dim: usize,
    pub gdp_v_head_dim: usize,
    pub gdp_conv_kernel: usize,
    pub gdp_num_householder: usize,

    pub dsa_n_heads: usize,
    pub dsa_n_kv_heads: usize,
    pub dsa_head_dim: usize,
    pub dsa_topk: usize,
    pub dsa_indexer_n_heads: usize,
    pub dsa_indexer_head_dim: usize,
    pub dsa_indexer_norm_eps: f32,
    pub dsa_fp8_indexer: bool,
    pub dsa_fp8_kv_cache: bool,

    pub moe_num_experts: usize,
    pub moe_top_k: usize,
    pub moe_routed_scale: f32,
    pub moe_expert_hidden_dim: usize,
    pub moe_expert_latent_dim: usize,
    pub moe_num_shared_experts: usize,
    pub moe_shortcut_pos1: bool,

    pub mtp_num_layers: usize,
    pub mtp_depth: usize,
    pub mtp_is_moe: bool,
    pub mtp_shortcut_moe: bool,
    pub mtp_fp8_kv_cache: bool,

    pub hybrid_layer_pattern: String,
    pub blocks: Vec<LayerBlockSpec>,
    pub sublayer_to_block: Vec<usize>,
}

impl NemoChonkConfig {
    pub fn nano_95b_a7b() -> Self {
        let (blocks, sublayer_to_block) =
            parse_hybrid_layer_pattern(HYBRID_LAYER_PATTERN, None)
                .expect("canonical hybrid_layer_pattern is valid");
        Self {
            hidden_size: HIDDEN_SIZE,
            num_sublayers: NUM_SUBLAYERS,
            dense_ffn_hidden_dim: DENSE_FFN_HIDDEN_DIM,
            vocab_size: VOCAB_SIZE,
            max_position_embeddings: MAX_POSITION_EMBEDDINGS,
            norm_eps: NORM_EPS,
            unemb_logits_in_fp32: true,
            activation_tanh_clamp_scale: ACTIVATION_TANH_CLAMP_SCALE,
            wide_residual_num_streams: WIDE_RESIDUAL_NUM_STREAMS,
            wide_residual_max_forget: WIDE_RESIDUAL_MAX_FORGET,
            gdp_n_qk_heads: GDP_N_QK_HEADS,
            gdp_n_v_heads: GDP_N_V_HEADS,
            gdp_qk_head_dim: GDP_QK_HEAD_DIM,
            gdp_v_head_dim: GDP_V_HEAD_DIM,
            gdp_conv_kernel: GDP_CONV_KERNEL,
            gdp_num_householder: GDP_NUM_HOUSEHOLDER,
            dsa_n_heads: DSA_N_HEADS,
            dsa_n_kv_heads: DSA_N_KV_HEADS,
            dsa_head_dim: DSA_HEAD_DIM,
            dsa_topk: DSA_INDEXER_TOPK,
            dsa_indexer_n_heads: DSA_INDEXER_N_HEADS,
            dsa_indexer_head_dim: DSA_INDEXER_HEAD_DIM,
            dsa_indexer_norm_eps: DSA_INDEXER_NORM_EPS,
            dsa_fp8_indexer: true,
            dsa_fp8_kv_cache: true,
            moe_num_experts: MOE_NUM_EXPERTS,
            moe_top_k: MOE_TOP_K,
            moe_routed_scale: MOE_ROUTED_SCALE,
            moe_expert_hidden_dim: MOE_EXPERT_HIDDEN_DIM,
            moe_expert_latent_dim: MOE_EXPERT_LATENT_DIM,
            moe_num_shared_experts: MOE_NUM_SHARED_EXPERTS,
            moe_shortcut_pos1: true,
            mtp_num_layers: MTP_NUM_LAYERS,
            mtp_depth: MTP_DEPTH,
            mtp_is_moe: true,
            mtp_shortcut_moe: true,
            mtp_fp8_kv_cache: false,
            hybrid_layer_pattern: HYBRID_LAYER_PATTERN.to_string(),
            blocks,
            sublayer_to_block,
        }
    }

    /// Return a copy of this config with geometry adjusted for `tp_size`
    /// tensor parallelism. `tp_size == 1` returns `self` unchanged. Blocks,
    /// pattern, vocab, KV heads and indexer dims are always preserved.
    pub fn with_tp_size(mut self, tp_size: u32) -> Self {
        match tp_size {
            1 => self,
            2 => {
                assert!(
                    self.gdp_n_qk_heads.is_multiple_of(2)
                        && self.gdp_n_v_heads.is_multiple_of(2)
                        && self.dsa_n_heads.is_multiple_of(2)
                        && self.dense_ffn_hidden_dim.is_multiple_of(2)
                        && self.moe_expert_hidden_dim.is_multiple_of(2),
                    "NemoChonkConfig::with_tp_size(2) requires even shardable dims"
                );
                self.gdp_n_qk_heads /= 2;
                self.gdp_n_v_heads /= 2;
                self.dsa_n_heads /= 2;
                self.dense_ffn_hidden_dim /= 2;
                self.moe_expert_hidden_dim /= 2;
                self
            }
            other => panic!("NemoChonkConfig::with_tp_size: unsupported tp_size {other} (supported: 1, 2)"),
        }
    }

    pub fn from_params_json(raw: &str) -> Result<Self, ConfigError> {
        let v: serde_json::Value = serde_json::from_str(raw)?;
        let pattern = v["hybrid_layer_pattern"]
            .as_str()
            .ok_or_else(|| ConfigError::Mismatch("missing hybrid_layer_pattern".into()))?;
        let n_layers = v["n_layers"]
            .as_u64()
            .ok_or_else(|| ConfigError::Mismatch("missing n_layers".into()))?
            as usize;
        if pattern.len() != n_layers {
            return Err(ConfigError::Mismatch(format!(
                "hybrid_layer_pattern len {} != n_layers {}",
                pattern.len(),
                n_layers
            )));
        }
        let dsa = &v["dsa"];
        let sharing_csv = dsa["sharing"].as_str();
        let (blocks, sublayer_to_block) = parse_hybrid_layer_pattern(pattern, sharing_csv)?;

        let gdp = &v["gdp"];
        let moe = &v["moe"];
        let mtp = &v["mtp"];
        let wide_res = &v["residual"]["wide_residual"];

        Ok(Self {
            hidden_size: v["dim"].as_u64().unwrap_or(HIDDEN_SIZE as u64) as usize,
            num_sublayers: n_layers,
            dense_ffn_hidden_dim: v["hidden_dim"]
                .as_u64()
                .unwrap_or(DENSE_FFN_HIDDEN_DIM as u64) as usize,
            vocab_size: v["vocab_size"].as_u64().unwrap_or(VOCAB_SIZE as u64) as usize,
            max_position_embeddings: v["max_position_embeddings"]
                .as_u64()
                .unwrap_or(MAX_POSITION_EMBEDDINGS as u64)
                as usize,
            norm_eps: v["norm_eps"].as_f64().unwrap_or(NORM_EPS as f64) as f32,
            unemb_logits_in_fp32: v["unemb_logits_in_fp32"].as_bool().unwrap_or(true),
            activation_tanh_clamp_scale: v["squared_relu_tanh_clamp_scale"]
                .as_f64()
                .unwrap_or(ACTIVATION_TANH_CLAMP_SCALE as f64)
                as f32,
            wide_residual_num_streams: wide_res["num_residuals"]
                .as_u64()
                .unwrap_or(WIDE_RESIDUAL_NUM_STREAMS as u64)
                as usize,
            wide_residual_max_forget: wide_res["retention"]["max_forget"]
                .as_f64()
                .unwrap_or(WIDE_RESIDUAL_MAX_FORGET as f64)
                as f32,
            gdp_n_qk_heads: gdp["n_qk_heads"].as_u64().unwrap_or(GDP_N_QK_HEADS as u64) as usize,
            gdp_n_v_heads: gdp["n_v_heads"].as_u64().unwrap_or(GDP_N_V_HEADS as u64) as usize,
            gdp_qk_head_dim: gdp["qk_head_dim"]
                .as_u64()
                .unwrap_or(GDP_QK_HEAD_DIM as u64) as usize,
            gdp_v_head_dim: gdp["v_head_dim"].as_u64().unwrap_or(GDP_V_HEAD_DIM as u64) as usize,
            gdp_conv_kernel: gdp["conv_kernel_size"]
                .as_u64()
                .unwrap_or(GDP_CONV_KERNEL as u64) as usize,
            gdp_num_householder: gdp["num_householder"]
                .as_u64()
                .unwrap_or(GDP_NUM_HOUSEHOLDER as u64) as usize,
            dsa_n_heads: v["n_heads"].as_u64().unwrap_or(DSA_N_HEADS as u64) as usize,
            dsa_n_kv_heads: v["n_kv_heads"].as_u64().unwrap_or(DSA_N_KV_HEADS as u64) as usize,
            dsa_head_dim: v["head_dim"].as_u64().unwrap_or(DSA_HEAD_DIM as u64) as usize,
            dsa_topk: dsa["topk"].as_u64().unwrap_or(DSA_INDEXER_TOPK as u64) as usize,
            dsa_indexer_n_heads: dsa["n_heads"]
                .as_u64()
                .unwrap_or(DSA_INDEXER_N_HEADS as u64) as usize,
            dsa_indexer_head_dim: dsa["head_dim"]
                .as_u64()
                .unwrap_or(DSA_INDEXER_HEAD_DIM as u64) as usize,
            dsa_indexer_norm_eps: dsa["norm_eps"]
                .as_f64()
                .unwrap_or(DSA_INDEXER_NORM_EPS as f64) as f32,
            dsa_fp8_indexer: dsa["fp8_indexer"].as_bool().unwrap_or(true),
            dsa_fp8_kv_cache: dsa["fp8_kv_cache"].as_bool().unwrap_or(true),
            moe_num_experts: moe["num_experts"]
                .as_u64()
                .unwrap_or(MOE_NUM_EXPERTS as u64) as usize,
            moe_top_k: moe["num_experts_per_tok"]
                .as_u64()
                .unwrap_or(MOE_TOP_K as u64) as usize,
            moe_routed_scale: moe["routed_scale"]
                .as_f64()
                .unwrap_or(MOE_ROUTED_SCALE as f64) as f32,
            moe_expert_hidden_dim: moe["expert_hidden_dim"]
                .as_u64()
                .unwrap_or(MOE_EXPERT_HIDDEN_DIM as u64) as usize,
            moe_expert_latent_dim: moe["expert_latent_dim"]
                .as_u64()
                .unwrap_or(MOE_EXPERT_LATENT_DIM as u64) as usize,
            moe_num_shared_experts: moe["num_shared_experts"]
                .as_u64()
                .unwrap_or(MOE_NUM_SHARED_EXPERTS as u64)
                as usize,
            moe_shortcut_pos1: moe["shortcut_moe_pos1"].as_bool().unwrap_or(true),
            mtp_num_layers: mtp["n_layers"].as_u64().unwrap_or(MTP_NUM_LAYERS as u64) as usize,
            mtp_depth: mtp["depth"].as_u64().unwrap_or(MTP_DEPTH as u64) as usize,
            mtp_is_moe: mtp["is_moe"].as_bool().unwrap_or(true),
            mtp_shortcut_moe: mtp["shortcut_moe"].as_bool().unwrap_or(true),
            mtp_fp8_kv_cache: mtp["dsa"]["fp8_kv_cache"].as_bool().unwrap_or(false),
            hybrid_layer_pattern: pattern.to_string(),
            blocks,
            sublayer_to_block,
        })
    }

    pub const fn gdp_conv_dim(&self) -> usize {
        let q = self.gdp_n_qk_heads * self.gdp_qk_head_dim;
        let k = self.gdp_num_householder * self.gdp_n_qk_heads * self.gdp_qk_head_dim;
        let v = self.gdp_num_householder * self.gdp_n_v_heads * self.gdp_v_head_dim;
        q + k + v
    }

    pub const fn gdp_output_dim(&self) -> usize {
        self.gdp_n_v_heads * self.gdp_v_head_dim
    }

    pub fn num_gdp_blocks(&self) -> usize {
        self.blocks
            .iter()
            .filter(|b| b.mixer == MixerType::GdpLinear)
            .count()
    }

    pub fn num_dsa_blocks(&self) -> usize {
        self.blocks
            .iter()
            .filter(|b| b.mixer == MixerType::DsaSparseMqa)
            .count()
    }

    pub fn num_moe_blocks(&self) -> usize {
        self.blocks
            .iter()
            .filter(|b| b.ffn == FfnType::LatentMoe)
            .count()
    }

    pub fn num_dense_ffn_blocks(&self) -> usize {
        self.blocks
            .iter()
            .filter(|b| b.ffn == FfnType::Dense)
            .count()
    }

    pub fn kv_and_indexer_bytes_per_token(
        &self,
        main_kv_dtype: KvCacheDType,
        include_mtp: bool,
    ) -> usize {
        let idx_bytes_per_layer = if self.dsa_fp8_indexer {
            self.dsa_indexer_head_dim + (self.dsa_indexer_head_dim / 128) * 4
        } else {
            self.dsa_indexer_head_dim * 2
        };
        let main_per_layer =
            main_kv_dtype.bytes_per_token_per_layer(self.dsa_head_dim) + idx_bytes_per_layer;
        let mut total = self.num_dsa_blocks() * main_per_layer;
        if include_mtp && self.mtp_num_layers > 0 {
            let mtp_kv_dtype = if self.mtp_fp8_kv_cache {
                KvCacheDType::Fp8E4M3
            } else {
                KvCacheDType::Bf16
            };
            let mtp_per_layer =
                mtp_kv_dtype.bytes_per_token_per_layer(self.dsa_head_dim) + idx_bytes_per_layer;
            total += self.mtp_num_layers * mtp_per_layer;
        }
        total
    }

    pub fn gdp_state_bytes_per_slot(&self) -> usize {
        let ssm_bytes = self.gdp_n_v_heads * self.gdp_v_head_dim * self.gdp_qk_head_dim * 4;
        let conv_bytes = (self.gdp_conv_kernel - 1) * self.gdp_conv_dim() * 2;
        self.num_gdp_blocks() * (ssm_bytes + conv_bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_hybrid_pattern_matches_exact_checkpoint_counts() {
        let cfg = NemoChonkConfig::nano_95b_a7b();
        assert_eq!(cfg.num_sublayers, 72);
        assert_eq!(cfg.blocks.len(), 40);
        assert_eq!(cfg.num_gdp_blocks(), 32);
        assert_eq!(cfg.num_dsa_blocks(), 8);
        assert_eq!(cfg.num_dense_ffn_blocks(), 4);
        assert_eq!(cfg.num_moe_blocks(), 28);
        let mixer_only = cfg.blocks.iter().filter(|b| b.ffn == FfnType::None).count();
        assert_eq!(mixer_only, 8);
        assert_eq!(cfg.gdp_conv_dim(), 16_896);
        assert_eq!(cfg.gdp_output_dim(), 1_536);

        let dense_subs: Vec<usize> = cfg
            .blocks
            .iter()
            .filter(|b| b.ffn == FfnType::Dense)
            .map(|b| b.ffn_sublayer.unwrap())
            .collect();
        assert_eq!(dense_subs, vec![1, 3, 69, 71]);

        let dsa_subs: Vec<usize> = cfg
            .blocks
            .iter()
            .filter(|b| b.mixer == MixerType::DsaSparseMqa)
            .map(|b| b.mixer_sublayer)
            .collect();
        assert_eq!(dsa_subs, vec![5, 12, 21, 30, 39, 48, 57, 64]);
        assert!(cfg
            .blocks
            .iter()
            .filter(|b| b.mixer == MixerType::DsaSparseMqa)
            .all(|b| b.has_indexer));
    }

    #[test]
    fn kv_budget_at_1m_context_fits_cleanly_in_gb10_uma() {
        let cfg = NemoChonkConfig::nano_95b_a7b();
        assert_eq!(
            cfg.kv_and_indexer_bytes_per_token(KvCacheDType::Fp8E4M3, true),
            6_436
        );
        let bytes_1m = cfg.kv_and_indexer_bytes_per_token(KvCacheDType::Fp8E4M3, true) * 1_048_576;
        assert!(bytes_1m < 7 * 1024 * 1024 * 1024);

        let gdp_64 = cfg.gdp_state_bytes_per_slot() * 64;
        assert!(gdp_64 < 2 * 1024 * 1024 * 1024);
    }

    #[test]
    fn params_json_round_trip_parses_exact_sharing_string() {
        let sharing = "off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,off";
        let raw = format!(
            r#"{{
              "dim": 3072,
              "n_layers": 72,
              "head_dim": 256,
              "hidden_dim": 12288,
              "n_heads": 16,
              "n_kv_heads": 1,
              "norm_eps": 1e-05,
              "vocab_size": 262144,
              "max_position_embeddings": 1048576,
              "hybrid_layer_pattern": "{HYBRID_LAYER_PATTERN}",
              "squared_relu_tanh_clamp_scale": 16.0,
              "unemb_logits_in_fp32": true,
              "dsa": {{"topk": 2048, "n_heads": 4, "head_dim": 128, "norm_eps": 1e-06, "sharing": "{sharing}", "fp8_indexer": true, "fp8_kv_cache": true}},
              "moe": {{"num_experts": 512, "num_experts_per_tok": 10, "routed_scale": 3.16, "expert_hidden_dim": 4096, "num_shared_experts": 1, "expert_latent_dim": 768, "shortcut_moe_pos1": true}},
              "gdp": {{"n_qk_heads": 24, "n_v_heads": 24, "qk_head_dim": 128, "v_head_dim": 64, "conv_kernel_size": 4, "num_householder": 3}},
              "residual": {{"wide_residual": {{"num_residuals": 3, "retention": {{"max_forget": 0.1}}}}}},
              "mtp": {{"n_layers": 1, "depth": 3, "is_moe": true, "shortcut_moe": true, "dsa": {{"fp8_kv_cache": false}}}}
            }}"#
        );
        let parsed = NemoChonkConfig::from_params_json(&raw).unwrap();
        assert_eq!(parsed.blocks.len(), 40);
        assert_eq!(parsed.num_dsa_blocks(), 8);
        assert_eq!(parsed.mtp_depth, 3);
    }

    #[test]
    fn invalid_pattern_is_rejected() {
        assert!(parse_hybrid_layer_pattern("-M", None).is_err());
        assert!(parse_hybrid_layer_pattern("M--", None).is_err());
        assert!(parse_hybrid_layer_pattern("MX", None).is_err());
    }

    #[test]
    fn tp2_local_geometry_matches_frozen_contract_and_tp1_is_unchanged() {
        let tp1 = LocalTpGeo::for_tp(1).unwrap();
        assert_eq!(tp1.gdp_n_qk_heads, 24);
        assert_eq!(tp1.gdp_n_v_heads, 24);
        assert_eq!(tp1.gdp_qdim, 3072);
        assert_eq!(tp1.gdp_kdim, 9216);
        assert_eq!(tp1.gdp_vdim, 4608);
        assert_eq!(tp1.gdp_conv_dim, 16_896);
        assert_eq!(tp1.gdp_out_dim, 1536);
        assert_eq!(tp1.gdp_qkv_gate_dim, 18_432);
        assert_eq!(tp1.gdp_db_dim, 96);
        assert_eq!(tp1.dsa_n_heads, 16);
        assert_eq!(tp1.dsa_qdim, 4096);
        assert_eq!(tp1.dsa_qkv_rows, 4608);
        assert_eq!(tp1.dsa_wo_cols, 4096);
        assert_eq!(tp1.dense_ffn_hidden_dim, 12_288);
        assert_eq!(tp1.moe_expert_hidden_dim, 4096);
        assert_eq!(tp1.moe_expert_latent_dim, 768);
        tp1.validate_config(&NemoChonkConfig::nano_95b_a7b()).unwrap();

        let tp2 = LocalTpGeo::for_tp(2).unwrap();
        assert_eq!(tp2.gdp_n_qk_heads, 12);
        assert_eq!(tp2.gdp_n_v_heads, 12);
        assert_eq!(tp2.gdp_qdim, 1536);
        assert_eq!(tp2.gdp_kdim, 4608);
        assert_eq!(tp2.gdp_vdim, 2304);
        assert_eq!(tp2.gdp_conv_dim, 8448);
        assert_eq!(tp2.gdp_out_dim, 768);
        assert_eq!(tp2.gdp_qkv_gate_dim, 9216);
        assert_eq!(tp2.gdp_db_dim, 48);
        assert_eq!(tp2.dsa_n_heads, 8);
        assert_eq!(tp2.dsa_n_kv_heads, 1);
        assert_eq!(tp2.dsa_qdim, 2048);
        assert_eq!(tp2.dsa_qkv_rows, 2560);
        assert_eq!(tp2.dsa_wo_cols, 2048);
        assert_eq!(tp2.dense_ffn_hidden_dim, 6144);
        assert_eq!(tp2.moe_expert_hidden_dim, 2048);
        assert_eq!(tp2.moe_expert_latent_dim, 768);

        assert!(LocalTpGeo::for_tp(3).is_err());
        assert!(TpConfig::new(2, 2).is_err());
        assert!(TpConfig::new(1, 0).unwrap().tp_size == 1);
        assert!(TpConfig::new(2, 1).unwrap().is_tp());
    }

    #[test]
    fn with_tp_size_adjusts_five_fields_and_validation_rejects_mismatch() {
        let base = NemoChonkConfig::nano_95b_a7b();
        let tp1 = base.clone().with_tp_size(1);
        assert_eq!(tp1.gdp_n_qk_heads, 24);
        assert_eq!(tp1.blocks.len(), base.blocks.len());

        let tp2 = base.clone().with_tp_size(2);
        assert_eq!(tp2.gdp_n_qk_heads, 12);
        assert_eq!(tp2.gdp_n_v_heads, 12);
        assert_eq!(tp2.dsa_n_heads, 8);
        assert_eq!(tp2.dense_ffn_hidden_dim, 6144);
        assert_eq!(tp2.moe_expert_hidden_dim, 2048);
        assert_eq!(tp2.blocks.len(), 40);
        assert_eq!(tp2.gdp_conv_dim(), 8448);
        assert_eq!(tp2.gdp_output_dim(), 768);
        let geo2 = LocalTpGeo::for_tp(2).unwrap();
        geo2.validate_config(&tp2).unwrap();
        assert!(geo2.validate_config(&base).is_err());
        assert!(LocalTpGeo::for_tp(1).unwrap().validate_config(&tp2).is_err());

        let mut bad = tp2.clone();
        bad.gdp_n_qk_heads = 16;
        assert!(geo2.validate_config(&bad).is_err());
    }

    #[test]
    fn local_tp_geo_vocab_and_latent_up_helpers_scale_cleanly() {
        let tp1 = LocalTpGeo::for_tp(1).unwrap();
        assert_eq!(tp1.local_lm_head_vocab(false), VOCAB_SIZE);
        assert_eq!(tp1.local_lm_head_vocab(true), VOCAB_SIZE);
        assert_eq!(tp1.local_latent_up_cols(false), MOE_EXPERT_LATENT_DIM);
        assert_eq!(tp1.local_latent_up_cols(true), MOE_EXPERT_LATENT_DIM);

        let tp2 = LocalTpGeo::for_tp(2).unwrap();
        assert_eq!(tp2.local_lm_head_vocab(false), VOCAB_SIZE);
        assert_eq!(tp2.local_lm_head_vocab(true), VOCAB_SIZE / 2);
        assert_eq!(tp2.local_latent_up_cols(false), MOE_EXPERT_LATENT_DIM);
        assert_eq!(tp2.local_latent_up_cols(true), MOE_EXPERT_LATENT_DIM / 2);
    }

    #[test]
    fn vision_token_ids_and_prompt_image_slice_range_work() {
        assert_eq!(IMG_TOKEN_ID, 10);
        assert_eq!(IMG_BREAK_TOKEN_ID, 12);
        assert_eq!(IMG_END_TOKEN_ID, 13);

        let mut rows = vec![0u16; 3 * HIDDEN_SIZE];
        rows[0] = 11;
        rows[HIDDEN_SIZE] = 22;
        rows[2 * HIDDEN_SIZE] = 33;
        let embeds = PromptImageEmbeds::new(vec![5, 6, 10], rows).unwrap();
        assert_eq!(embeds.first_pos(), Some(5));
        assert!(embeds.slice_range(0, 5).is_none());
        let mid = embeds.slice_range(5, 8).unwrap();
        assert_eq!(mid.positions, vec![0, 1]);
        assert_eq!(mid.rows_bf16.len(), 2 * HIDDEN_SIZE);
        assert_eq!(mid.rows_bf16[0], 11);
        assert_eq!(mid.rows_bf16[HIDDEN_SIZE], 22);
        let tail = embeds.slice_range(8, 12).unwrap();
        assert_eq!(tail.positions, vec![2]);
        assert_eq!(tail.rows_bf16[0], 33);
        assert!(PromptImageEmbeds::new(vec![1], vec![0u16; 4]).is_err());
        assert!(PromptImageEmbeds::new(vec![7, 5], vec![0u16; 2 * HIDDEN_SIZE]).is_err());
    }
}
