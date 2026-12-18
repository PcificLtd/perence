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
pub const GDP_Q_DIM: usize = GDP_N_QK_HEADS * GDP_QK_HEAD_DIM;
pub const GDP_K_DIM: usize = GDP_N_QK_HEADS * GDP_NUM_HOUSEHOLDER * GDP_QK_HEAD_DIM;
pub const GDP_V_DIM: usize = GDP_N_V_HEADS * GDP_NUM_HOUSEHOLDER * GDP_V_HEAD_DIM;
pub const GDP_CONV_DIM: usize = GDP_Q_DIM + GDP_K_DIM + GDP_V_DIM;
pub const GDP_OUT_DIM: usize = GDP_N_V_HEADS * GDP_V_HEAD_DIM;
pub const GDP_QKV_GATE_DIM: usize = GDP_CONV_DIM + GDP_OUT_DIM;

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

pub const MISTRAL_RECOMMENDED_TEMPERATURE: f32 = 1.0;
pub const MISTRAL_RECOMMENDED_TOP_P: f32 = 1.0;
pub const MISTRAL_RECOMMENDED_MIN_P: f32 = 0.005;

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
pub const PAD_TOKEN_ID: u32 = 11;
pub const SYSTEM_PROMPT_START_ID: u32 = 17;
pub const SYSTEM_PROMPT_END_ID: u32 = 18;
pub const ARGS_TOKEN_ID: u32 = 32;
pub const CALL_ID_TOKEN_ID: u32 = 33;
pub const THINK_START_TOKEN_ID: u32 = 34;
pub const THINK_END_TOKEN_ID: u32 = 35;
pub const MODEL_SETTINGS_START_ID: u32 = 36;
pub const MODEL_SETTINGS_END_ID: u32 = 37;
pub const NUM_SPECIAL_TOKENS: u32 = 1000;

pub const HYBRID_LAYER_PATTERN: &str =
    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";

#[derive(Debug, Error)]
pub enum ModelConfigError {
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LmHeadQuant {

    Bf16,

    Fp8TargetNvfp4Draft,

    Nvfp4,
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
) -> Result<(Vec<LayerBlockSpec>, Vec<usize>), ModelConfigError> {
    let sharing_modes: Option<Vec<&str>> = sharing_csv.map(|s| s.split(',').collect());
    if let Some(ref modes) = sharing_modes
        && modes.len() != pattern.len()
    {
        return Err(ModelConfigError::Mismatch(format!(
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
                    .ok_or(ModelConfigError::InvalidPattern {
                        index: sub_idx,
                        symbol: ch,
                    })?;
                if last.ffn != FfnType::None {
                    return Err(ModelConfigError::InvalidPattern {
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
                return Err(ModelConfigError::InvalidPattern {
                    index: sub_idx,
                    symbol: other,
                });
            }
        }
    }

    Ok((blocks, sublayer_to_block))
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
    pub fn canonical_95b() -> Self {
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
            mtp_fp8_kv_cache: true,
            hybrid_layer_pattern: HYBRID_LAYER_PATTERN.to_string(),
            blocks,
            sublayer_to_block,
        }
    }
}
