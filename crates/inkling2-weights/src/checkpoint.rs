use std::collections::HashMap;
use std::path::{Path, PathBuf};

use inkling2_core::config::{D_REL, GATE_RANK, REL_EXTENT};
use inkling2_core::{
    CORE_END, CORE_START, HEAD_DIM, HIDDEN_SIZE, Inkling2Config, Inkling2DFlash2Config,
    Inkling2DSparkConfig, Inkling2VisionConfig, NUM_ATTENTION_HEADS, NUM_PHYSICAL_LAYERS,
    QuantMode, UNPADDED_VOCAB_SIZE, VOCAB_SIZE, WeightQuantDtype,
};
use qwen4_weights::{LoadFilter, SafetensorsIndex, TensorMeta};

use crate::WeightsError;
use crate::quant;

pub const GLOBAL_SCONV_LAYERS: [usize; 4] = [5, 11, 17, 23];

pub const ATTN_QUERY_TRIPLE_INDICES: [usize; 4] = [4, 10, 16, 22];

pub const NUM_ATTN_QUERIES: usize = 23;
pub const NUM_MLP_QUERIES: usize = 24;

pub fn attn_query_is_triple(index: usize) -> bool {
    ATTN_QUERY_TRIPLE_INDICES.contains(&index)
}

fn is_global_layer(layer: usize) -> bool {
    GLOBAL_SCONV_LAYERS.contains(&layer)
}

fn safetensors_dtype_str(dtype: qwen4_core::DType) -> &'static str {
    match dtype {
        qwen4_core::DType::F32 => "F32",
        qwen4_core::DType::BF16 => "BF16",
        qwen4_core::DType::FP8E4M3 => "F8_E4M3",
        qwen4_core::DType::U8 => "U8",
        qwen4_core::DType::I64 => "I64",
        qwen4_core::DType::NVFP4 => "NVFP4",
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ControllerKind {
    Attn,
    K,
    V,
    Mlp,
}

impl ControllerKind {
    pub const ALL: [Self; 4] = [Self::Attn, Self::K, Self::V, Self::Mlp];

    pub fn name(self) -> &'static str {
        match self {
            Self::Attn => "attn",
            Self::K => "k",
            Self::V => "v",
            Self::Mlp => "mlp",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ControllerPart {
    Down,
    Forget,
    Gain,
}

impl ControllerPart {
    pub const ALL: [Self; 3] = [Self::Down, Self::Forget, Self::Gain];

    pub fn name(self) -> &'static str {
        match self {
            Self::Down => "down_weight",
            Self::Forget => "forget_weight",
            Self::Gain => "gain_weight",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VisionPart {
    Ln1Weight,
    Ln1Bias,
    Ln2Weight,
    Ln2Bias,
    Ls1Gamma,
    Ls2Gamma,
    MlpFcWeight,
    MlpFcBias,
    MlpProjWeight,
    MlpProjBias,
    AttnQWeight,
    AttnQBias,
    AttnKWeight,
    AttnKBias,
    AttnVWeight,
    AttnVBias,
    AttnOWeight,
    AttnOBias,
}

impl VisionPart {
    pub const ALL: [Self; 18] = [
        Self::Ln1Weight,
        Self::Ln1Bias,
        Self::Ln2Weight,
        Self::Ln2Bias,
        Self::Ls1Gamma,
        Self::Ls2Gamma,
        Self::MlpFcWeight,
        Self::MlpFcBias,
        Self::MlpProjWeight,
        Self::MlpProjBias,
        Self::AttnQWeight,
        Self::AttnQBias,
        Self::AttnKWeight,
        Self::AttnKBias,
        Self::AttnVWeight,
        Self::AttnVBias,
        Self::AttnOWeight,
        Self::AttnOBias,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::Ln1Weight => "ln_1.weight",
            Self::Ln1Bias => "ln_1.bias",
            Self::Ln2Weight => "ln_2.weight",
            Self::Ln2Bias => "ln_2.bias",
            Self::Ls1Gamma => "ls_1.gamma",
            Self::Ls2Gamma => "ls_2.gamma",
            Self::MlpFcWeight => "mlp.c_fc.weight",
            Self::MlpFcBias => "mlp.c_fc.bias",
            Self::MlpProjWeight => "mlp.c_proj.weight",
            Self::MlpProjBias => "mlp.c_proj.bias",
            Self::AttnQWeight => "self_attn.q_proj.weight",
            Self::AttnQBias => "self_attn.q_proj.bias",
            Self::AttnKWeight => "self_attn.k_proj.weight",
            Self::AttnKBias => "self_attn.k_proj.bias",
            Self::AttnVWeight => "self_attn.v_proj.weight",
            Self::AttnVBias => "self_attn.v_proj.bias",
            Self::AttnOWeight => "self_attn.out_proj.weight",
            Self::AttnOBias => "self_attn.out_proj.bias",
        }
    }

    fn shape(self, cfg: &Inkling2VisionConfig) -> Vec<usize> {
        let h = cfg.hidden_size;
        let m = cfg.mlp_intermediate_size();
        match self {
            Self::MlpFcWeight => vec![m, h],
            Self::MlpFcBias => vec![m],
            Self::MlpProjWeight => vec![h, m],
            Self::AttnQWeight | Self::AttnKWeight | Self::AttnVWeight | Self::AttnOWeight => {
                vec![h, h]
            }
            _ => vec![h],
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DFlash2Part {
    AttentionConvBaseKernel,
    AttentionConvKernelProjection,
    InputLayernorm,
    PostAttentionLayernorm,
    MlpDownProj,
    MlpGateProj,
    MlpUpProj,
    MlpConvBaseKernel,
    MlpConvKernelProjection,
    SelfAttnKNorm,
    SelfAttnKProj,
    SelfAttnOProj,
    SelfAttnQNorm,
    SelfAttnQProj,
    SelfAttnVProj,
}

impl DFlash2Part {
    pub const ALL: [Self; 15] = [
        Self::AttentionConvBaseKernel,
        Self::AttentionConvKernelProjection,
        Self::InputLayernorm,
        Self::PostAttentionLayernorm,
        Self::MlpDownProj,
        Self::MlpGateProj,
        Self::MlpUpProj,
        Self::MlpConvBaseKernel,
        Self::MlpConvKernelProjection,
        Self::SelfAttnKNorm,
        Self::SelfAttnKProj,
        Self::SelfAttnOProj,
        Self::SelfAttnQNorm,
        Self::SelfAttnQProj,
        Self::SelfAttnVProj,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::AttentionConvBaseKernel => "attention_conv.base_kernel",
            Self::AttentionConvKernelProjection => "attention_conv.kernel_projection.weight",
            Self::InputLayernorm => "input_layernorm.weight",
            Self::PostAttentionLayernorm => "post_attention_layernorm.weight",
            Self::MlpDownProj => "mlp.down_proj.weight",
            Self::MlpGateProj => "mlp.gate_proj.weight",
            Self::MlpUpProj => "mlp.up_proj.weight",
            Self::MlpConvBaseKernel => "mlp_conv.base_kernel",
            Self::MlpConvKernelProjection => "mlp_conv.kernel_projection.weight",
            Self::SelfAttnKNorm => "self_attn.k_norm.weight",
            Self::SelfAttnKProj => "self_attn.k_proj.weight",
            Self::SelfAttnOProj => "self_attn.o_proj.weight",
            Self::SelfAttnQNorm => "self_attn.q_norm.weight",
            Self::SelfAttnQProj => "self_attn.q_proj.weight",
            Self::SelfAttnVProj => "self_attn.v_proj.weight",
        }
    }

    fn shape(self, cfg: &Inkling2DFlash2Config) -> Vec<usize> {
        let h = cfg.hidden_size;
        let q = cfg.num_attention_heads * cfg.head_dim;
        let kv = cfg.num_key_value_heads * cfg.head_dim;
        match self {
            Self::AttentionConvBaseKernel | Self::MlpConvBaseKernel => {
                vec![cfg.conv_kernel_size, cfg.conv_kernel_size, h]
            }
            Self::AttentionConvKernelProjection | Self::MlpConvKernelProjection => {
                vec![h / 4, h]
            }
            Self::MlpDownProj => vec![h, cfg.intermediate_size],
            Self::MlpGateProj | Self::MlpUpProj => vec![cfg.intermediate_size, h],
            Self::SelfAttnKNorm | Self::SelfAttnQNorm => vec![cfg.head_dim],
            Self::SelfAttnKProj | Self::SelfAttnVProj => vec![kv, h],
            Self::SelfAttnQProj => vec![q, h],
            Self::SelfAttnOProj => vec![h, q],
            Self::InputLayernorm | Self::PostAttentionLayernorm => vec![h],
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DSparkPart {
    DflareNorm,
    InputLayernorm,
    PostAttentionLayernorm,
    MlpDownProj,
    MlpGateProj,
    MlpUpProj,
    SelfAttnKNorm,
    SelfAttnKNormCtx,
    SelfAttnKProj,
    SelfAttnKProjCtx,
    SelfAttnOProj,
    SelfAttnQNorm,
    SelfAttnQProj,
    SelfAttnVProj,
    SelfAttnVProjCtx,
}

impl DSparkPart {
    pub const ALL: [Self; 15] = [
        Self::DflareNorm,
        Self::InputLayernorm,
        Self::PostAttentionLayernorm,
        Self::MlpDownProj,
        Self::MlpGateProj,
        Self::MlpUpProj,
        Self::SelfAttnKNorm,
        Self::SelfAttnKNormCtx,
        Self::SelfAttnKProj,
        Self::SelfAttnKProjCtx,
        Self::SelfAttnOProj,
        Self::SelfAttnQNorm,
        Self::SelfAttnQProj,
        Self::SelfAttnVProj,
        Self::SelfAttnVProjCtx,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::DflareNorm => "dflare_norm.weight",
            Self::InputLayernorm => "input_layernorm.weight",
            Self::PostAttentionLayernorm => "post_attention_layernorm.weight",
            Self::MlpDownProj => "mlp.down_proj.weight",
            Self::MlpGateProj => "mlp.gate_proj.weight",
            Self::MlpUpProj => "mlp.up_proj.weight",
            Self::SelfAttnKNorm => "self_attn.k_norm.weight",
            Self::SelfAttnKNormCtx => "self_attn.k_norm_ctx.weight",
            Self::SelfAttnKProj => "self_attn.k_proj.weight",
            Self::SelfAttnKProjCtx => "self_attn.k_proj_ctx.weight",
            Self::SelfAttnOProj => "self_attn.o_proj.weight",
            Self::SelfAttnQNorm => "self_attn.q_norm.weight",
            Self::SelfAttnQProj => "self_attn.q_proj.weight",
            Self::SelfAttnVProj => "self_attn.v_proj.weight",
            Self::SelfAttnVProjCtx => "self_attn.v_proj_ctx.weight",
        }
    }

    fn shape(self, cfg: &Inkling2DSparkConfig) -> Vec<usize> {
        let h = cfg.hidden_size;
        let q = cfg.num_attention_heads * cfg.head_dim;
        let kv = cfg.num_key_value_heads * cfg.head_dim;
        match self {
            Self::MlpDownProj => vec![h, cfg.intermediate_size],
            Self::MlpGateProj | Self::MlpUpProj => vec![cfg.intermediate_size, h],
            Self::SelfAttnKNorm
            | Self::SelfAttnKNormCtx
            | Self::SelfAttnQNorm => vec![cfg.head_dim],
            Self::SelfAttnKProj
            | Self::SelfAttnKProjCtx
            | Self::SelfAttnVProj
            | Self::SelfAttnVProjCtx => vec![kv, h],
            Self::SelfAttnQProj => vec![q, h],
            Self::SelfAttnOProj => vec![h, q],
            Self::DflareNorm | Self::InputLayernorm | Self::PostAttentionLayernorm => vec![h],
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct SourceSpec {
    pub name: String,
    pub dtype: &'static str,
    pub shape: Vec<usize>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TensorSlot {
    Embed,
    EmbedNorm,
    FinalNorm,
    UnembedBf16,
    LmHeadNvfp4,
    AttnQuery { index: usize },
    MlpQuery { index: usize },
    OutputQuery,
    CrossPassQueries,
    CrossPassKvQueries,
    AttnSinkProj { layer: usize },
    QProj { layer: usize },
    KProj { layer: usize },
    VProj { layer: usize },
    RelProj { layer: usize },
    GateAttn { layer: usize },
    OProj { layer: usize },
    QkL2Clip { layer: usize },
    RelL2Clip { layer: usize },
    RelLogitsProj { layer: usize },
    AttnSconv { layer: usize },
    MlpSconv { layer: usize },
    KSconv { layer: usize },
    VSconv { layer: usize },
    KSconvStaticW { layer: usize },
    KSconvWeightProj { layer: usize },
    VSconvStaticW { layer: usize },
    VSconvWeightProj { layer: usize },
    AttnNorm { layer: usize },
    MlpNorm { layer: usize },
    QInputNorm { layer: usize },
    KInputNorm { layer: usize },
    VInputNorm { layer: usize },
    RouterWeight { layer: usize },
    RouterBias { layer: usize },
    ExpertsW13 { layer: usize },
    ExpertsW2 { layer: usize },
    Controller {
        layer: usize,
        kind: ControllerKind,
        part: ControllerPart,
    },
    VisionPatchEmbed,
    VisionPosEmbed,
    VisionClassEmbed,
    VisionClsPosEmbed,
    VisionLnPreWeight,
    VisionLnPreBias,
    VisionProjIn,
    VisionProjOut,
    VisionLayer { layer: usize, part: VisionPart },
    DFlash2Fc,
    DFlash2HiddenNorm,
    DFlash2Norm,
    DFlash2SelectorHidden,
    DFlash2Predecessor,
    DFlash2Successor,
    DFlash2Layer { layer: usize, part: DFlash2Part },
    DSparkFuseWeight,
    DSparkMaskEmbed,
    DSparkNorm,
    DSparkMarkovDflareNorm,
    DSparkMarkovHiddenOutWeight,
    DSparkMarkovHiddenOutBias,
    DSparkMarkovW1,
    DSparkRnnProjWeight,
    DSparkRnnProjBias,
    DSparkLayer { layer: usize, part: DSparkPart },
}

impl TensorSlot {
    pub fn layer(self) -> Option<usize> {
        match self {
            Self::AttnSinkProj { layer }
            | Self::QProj { layer }
            | Self::KProj { layer }
            | Self::VProj { layer }
            | Self::RelProj { layer }
            | Self::GateAttn { layer }
            | Self::OProj { layer }
            | Self::QkL2Clip { layer }
            | Self::RelL2Clip { layer }
            | Self::RelLogitsProj { layer }
            | Self::AttnSconv { layer }
            | Self::MlpSconv { layer }
            | Self::KSconv { layer }
            | Self::VSconv { layer }
            | Self::KSconvStaticW { layer }
            | Self::KSconvWeightProj { layer }
            | Self::VSconvStaticW { layer }
            | Self::VSconvWeightProj { layer }
            | Self::AttnNorm { layer }
            | Self::MlpNorm { layer }
            | Self::QInputNorm { layer }
            | Self::KInputNorm { layer }
            | Self::VInputNorm { layer }
            | Self::RouterWeight { layer }
            | Self::RouterBias { layer }
            | Self::ExpertsW13 { layer }
            | Self::ExpertsW2 { layer } => Some(layer),
            Self::Controller { layer, .. } => Some(layer),
            Self::VisionLayer { layer, .. } => Some(layer),
            Self::DFlash2Layer { layer, .. } => Some(layer),
            Self::DSparkLayer { layer, .. } => Some(layer),
            _ => None,
        }
    }

    pub fn is_llm(self) -> bool {
        !matches!(
            self,
            Self::VisionPatchEmbed
                | Self::VisionPosEmbed
                | Self::VisionClassEmbed
                | Self::VisionClsPosEmbed
                | Self::VisionLnPreWeight
                | Self::VisionLnPreBias
                | Self::VisionProjIn
                | Self::VisionProjOut
                | Self::VisionLayer { .. }
                | Self::DFlash2Fc
                | Self::DFlash2HiddenNorm
                | Self::DFlash2Norm
                | Self::DFlash2SelectorHidden
                | Self::DFlash2Predecessor
                | Self::DFlash2Successor
                | Self::DFlash2Layer { .. }
                | Self::DSparkFuseWeight
                | Self::DSparkMaskEmbed
                | Self::DSparkNorm
                | Self::DSparkMarkovDflareNorm
                | Self::DSparkMarkovHiddenOutWeight
                | Self::DSparkMarkovHiddenOutBias
                | Self::DSparkMarkovW1
                | Self::DSparkRnnProjWeight
                | Self::DSparkRnnProjBias
                | Self::DSparkLayer { .. }
        )
    }

    pub fn logical_shape(self, _mode: QuantMode) -> Vec<usize> {
        let cfg = Inkling2Config::inkling2_mini();
        let h = cfg.hidden_size;
        let q = cfg.num_attention_heads * cfg.head_dim;
        let kv = cfg.num_key_value_heads * cfg.head_dim;
        let rel = cfg.num_attention_heads * cfg.d_rel;
        let inter = cfg.intermediate_size;
        let experts = cfg.n_routed_experts;
        match self {
            Self::Embed => vec![VOCAB_SIZE, h],
            Self::EmbedNorm | Self::FinalNorm => vec![h],
            Self::UnembedBf16 | Self::LmHeadNvfp4 => vec![UNPADDED_VOCAB_SIZE, h],
            Self::AttnQuery { index } => {
                if attn_query_is_triple(index) {
                    vec![3, h]
                } else {
                    vec![h]
                }
            }
            Self::MlpQuery { .. } | Self::OutputQuery => vec![h],
            Self::CrossPassQueries | Self::CrossPassKvQueries => vec![cfg.num_hidden_layers, h],
            Self::AttnSinkProj { .. } => vec![cfg.num_attention_heads, h],
            Self::QProj { .. } | Self::GateAttn { .. } => vec![q, h],
            Self::KProj { .. } | Self::VProj { .. } => vec![kv, h],
            Self::RelProj { .. } => vec![rel, h],
            Self::OProj { .. } => vec![h, q],
            Self::QkL2Clip { .. } => vec![cfg.num_attention_heads, cfg.head_dim],
            Self::RelL2Clip { .. } => vec![cfg.num_attention_heads, cfg.d_rel],
            Self::RelLogitsProj { .. } => vec![cfg.d_rel, cfg.rel_extent],
            Self::AttnSconv { .. } | Self::MlpSconv { .. } => {
                vec![h, 1, cfg.sconv_kernel_size]
            }
            Self::KSconv { .. } | Self::VSconv { .. } => vec![kv, 1, cfg.sconv_kernel_size],
            Self::KSconvStaticW { .. } | Self::VSconvStaticW { .. } => {
                vec![cfg.sconv_kernel_size, kv]
            }
            Self::KSconvWeightProj { .. } | Self::VSconvWeightProj { .. } => {
                vec![cfg.num_key_value_heads * cfg.sconv_kernel_size, h]
            }
            Self::AttnNorm { .. }
            | Self::MlpNorm { .. }
            | Self::QInputNorm { .. }
            | Self::KInputNorm { .. }
            | Self::VInputNorm { .. } => vec![h],
            Self::RouterWeight { .. } => vec![experts, h],
            Self::RouterBias { .. } => vec![experts],
            Self::ExpertsW13 { .. } => vec![experts, h, 2 * inter],
            Self::ExpertsW2 { .. } => vec![experts, h, inter],
            Self::Controller { part, .. } => match part {
                ControllerPart::Down => vec![GATE_RANK, 2 * h],
                ControllerPart::Forget | ControllerPart::Gain => vec![h, GATE_RANK],
            },
            Self::VisionPatchEmbed => {
                let v = Inkling2VisionConfig::inkling2_vision();
                vec![
                    v.hidden_size,
                    3 * v.native_patch_size * v.native_patch_size,
                ]
            }
            Self::VisionPosEmbed => {
                let v = Inkling2VisionConfig::inkling2_vision();
                vec![v.posemb_grid_size * v.posemb_grid_size, v.hidden_size]
            }
            Self::VisionClassEmbed | Self::VisionClsPosEmbed => {
                vec![Inkling2VisionConfig::inkling2_vision().hidden_size]
            }
            Self::VisionLnPreWeight | Self::VisionLnPreBias => {
                vec![Inkling2VisionConfig::inkling2_vision().hidden_size]
            }
            Self::VisionProjIn => {
                let v = Inkling2VisionConfig::inkling2_vision();
                vec![v.projection_hidden_dim, v.merged_dim()]
            }
            Self::VisionProjOut => {
                let v = Inkling2VisionConfig::inkling2_vision();
                vec![v.text_hidden_size, v.projection_hidden_dim]
            }
            Self::VisionLayer { part, .. } => {
                part.shape(&Inkling2VisionConfig::inkling2_vision())
            }
            Self::DFlash2Fc => {
                let d = Inkling2DFlash2Config::inkling2_dflash2();
                vec![d.hidden_size, 4 * d.hidden_size]
            }
            Self::DFlash2HiddenNorm | Self::DFlash2Norm => {
                vec![Inkling2DFlash2Config::inkling2_dflash2().hidden_size]
            }
            Self::DFlash2SelectorHidden => {
                let d = Inkling2DFlash2Config::inkling2_dflash2();
                vec![d.selector_rank, d.hidden_size]
            }
            Self::DFlash2Predecessor | Self::DFlash2Successor => {
                let d = Inkling2DFlash2Config::inkling2_dflash2();
                vec![VOCAB_SIZE, d.selector_rank]
            }
            Self::DFlash2Layer { part, .. } => {
                part.shape(&Inkling2DFlash2Config::inkling2_dflash2())
            }
            Self::DSparkFuseWeight => vec![4, 4],
            Self::DSparkMaskEmbed | Self::DSparkNorm | Self::DSparkMarkovDflareNorm => {
                vec![HIDDEN_SIZE]
            }
            Self::DSparkMarkovHiddenOutWeight => {
                vec![HIDDEN_SIZE, Inkling2DSparkConfig::inkling2_dspark().markov_rank]
            }
            Self::DSparkMarkovHiddenOutBias => vec![HIDDEN_SIZE],
            Self::DSparkMarkovW1 => {
                vec![VOCAB_SIZE, Inkling2DSparkConfig::inkling2_dspark().markov_rank]
            }
            Self::DSparkRnnProjWeight => {
                let d = Inkling2DSparkConfig::inkling2_dspark();
                vec![3 * d.markov_rank, 2 * d.markov_rank + 2 * h]
            }
            Self::DSparkRnnProjBias => {
                vec![3 * Inkling2DSparkConfig::inkling2_dspark().markov_rank]
            }
            Self::DSparkLayer { part, .. } => {
                part.shape(&Inkling2DSparkConfig::inkling2_dspark())
            }
        }
    }

    pub fn quant_dtype(self, mode: QuantMode) -> WeightQuantDtype {
        match self {
            Self::QProj { .. }
            | Self::KProj { .. }
            | Self::VProj { .. }
            | Self::RelProj { .. }
            | Self::GateAttn { .. }
            | Self::OProj { .. } => mode.dense_attention_dtype(),
            Self::ExpertsW13 { layer } | Self::ExpertsW2 { layer } => {
                mode.expert_dtype_for_layer(layer)
            }
            Self::LmHeadNvfp4 => WeightQuantDtype::NVFP4,
            _ => WeightQuantDtype::BF16,
        }
    }

    fn sources(self, mode: QuantMode) -> Vec<SourceSpec> {
        let spec = |name: String, dtype: &'static str, shape: Vec<usize>| SourceSpec {
            name,
            dtype,
            shape,
        };
        let llm_layer = |layer: usize, suffix: &str| format!("model.llm.layers.{layer}.{suffix}");
        let spark_layer = |layer: usize, suffix: &str| {
            format!("model.language_model.layers.{layer}.{suffix}")
        };
        let dense_nvfp4 = |base: String, rows: usize, cols: usize| {
            vec![
                spec(base.clone(), "U8", vec![rows, cols / 2]),
                spec(format!("{base}_scale"), "F8_E4M3", vec![rows, cols / 16]),
                spec(format!("{base}_scale_2"), "F32", vec![]),
            ]
        };
        match self {
            Self::Embed => vec![spec(
                "model.llm.embed.weight".into(),
                "BF16",
                vec![VOCAB_SIZE, HIDDEN_SIZE],
            )],
            Self::EmbedNorm => vec![spec(
                "model.llm.embed_norm.weight".into(),
                "BF16",
                vec![HIDDEN_SIZE],
            )],
            Self::FinalNorm => vec![spec(
                "model.llm.norm.weight".into(),
                "BF16",
                vec![HIDDEN_SIZE],
            )],
            Self::UnembedBf16 => vec![spec(
                "model.llm.unembed.weight".into(),
                "BF16",
                vec![VOCAB_SIZE, HIDDEN_SIZE],
            )],
            Self::LmHeadNvfp4 => dense_nvfp4(
                "lm_head.weight".into(),
                UNPADDED_VOCAB_SIZE,
                HIDDEN_SIZE,
            ),
            Self::AttnQuery { index } => {
                let shape = if attn_query_is_triple(index) {
                    vec![3, HIDDEN_SIZE]
                } else {
                    vec![HIDDEN_SIZE]
                };
                vec![spec(
                    format!("model.llm.attn_res.attn_queries.{index}"),
                    "F32",
                    shape,
                )]
            }
            Self::MlpQuery { index } => vec![spec(
                format!("model.llm.attn_res.mlp_queries.{index}"),
                "F32",
                vec![HIDDEN_SIZE],
            )],
            Self::OutputQuery => vec![spec(
                "model.llm.attn_res.output_query".into(),
                "F32",
                vec![HIDDEN_SIZE],
            )],
            Self::CrossPassQueries => vec![spec(
                "model.llm.middle_cycle_cross_pass_queries".into(),
                "F32",
                vec![NUM_PHYSICAL_LAYERS, HIDDEN_SIZE],
            )],
            Self::CrossPassKvQueries => vec![spec(
                "model.llm.middle_cycle_cross_pass_kv_queries".into(),
                "F32",
                vec![NUM_PHYSICAL_LAYERS, HIDDEN_SIZE],
            )],
            Self::AttnSinkProj { layer } => vec![spec(
                llm_layer(layer, "attn.attn_sink_proj.weight"),
                "BF16",
                vec![NUM_ATTENTION_HEADS, HIDDEN_SIZE],
            )],
            Self::QProj { layer }
            | Self::KProj { layer }
            | Self::VProj { layer }
            | Self::RelProj { layer }
            | Self::GateAttn { layer }
            | Self::OProj { layer } => {
                if mode.is_spark_full_nvfp4() {
                    let (suffix, rows, cols) = match self {
                        Self::QProj { .. } => {
                            ("self_attn.q_proj.linear.weight", 3072usize, HIDDEN_SIZE)
                        }
                        Self::KProj { .. } | Self::VProj { .. } => {
                            ("self_attn.k_proj.linear.weight", 1024usize, HIDDEN_SIZE)
                        }
                        Self::RelProj { .. } => (
                            "self_attn.relative_position_bias.linear.weight",
                            384usize,
                            HIDDEN_SIZE,
                        ),
                        Self::GateAttn { .. } => {
                            ("self_attn.o_proj.gate_proj.weight", 3072usize, HIDDEN_SIZE)
                        }
                        _ => ("self_attn.o_proj.linear.weight", HIDDEN_SIZE, 3072usize),
                    };
                    let suffix = match self {
                        Self::VProj { .. } => "self_attn.v_proj.linear.weight",
                        _ => suffix,
                    };
                    dense_nvfp4(spark_layer(layer, suffix), rows, cols)
                } else {
                    let (suffix, shape) = match self {
                        Self::QProj { .. } => ("attn.wq_du.weight", vec![3072, HIDDEN_SIZE]),
                        Self::KProj { .. } => ("attn.wk_dv.weight", vec![1024, HIDDEN_SIZE]),
                        Self::VProj { .. } => ("attn.wv_dv.weight", vec![1024, HIDDEN_SIZE]),
                        Self::RelProj { .. } => ("attn.wr_du.weight", vec![384, HIDDEN_SIZE]),
                        Self::GateAttn { .. } => ("attn.gate_attn.weight", vec![3072, HIDDEN_SIZE]),
                        _ => ("attn.wo_ud.weight", vec![HIDDEN_SIZE, 3072]),
                    };
                    vec![spec(llm_layer(layer, suffix), "BF16", shape)]
                }
            }
            Self::QkL2Clip { layer } => vec![spec(
                llm_layer(layer, "attn.q_l2_clip.scale"),
                "BF16",
                vec![NUM_ATTENTION_HEADS, HEAD_DIM],
            )],
            Self::RelL2Clip { layer } => vec![spec(
                llm_layer(layer, "attn.rel_l2_clip.scale"),
                "BF16",
                vec![NUM_ATTENTION_HEADS, D_REL],
            )],
            Self::RelLogitsProj { layer } => vec![spec(
                llm_layer(layer, "attn.rel_logits_proj.proj"),
                "BF16",
                vec![D_REL, REL_EXTENT],
            )],
            Self::AttnSconv { layer } => vec![spec(
                llm_layer(layer, "attn_sconv.weight"),
                "BF16",
                vec![HIDDEN_SIZE, 1, 4],
            )],
            Self::MlpSconv { layer } => vec![spec(
                llm_layer(layer, "mlp_sconv.weight"),
                "BF16",
                vec![HIDDEN_SIZE, 1, 4],
            )],
            Self::KSconv { layer } => vec![spec(
                llm_layer(layer, "attn.k_sconv.weight"),
                "BF16",
                vec![1024, 1, 4],
            )],
            Self::VSconv { layer } => vec![spec(
                llm_layer(layer, "attn.v_sconv.weight"),
                "BF16",
                vec![1024, 1, 4],
            )],
            Self::KSconvStaticW { layer } => vec![spec(
                llm_layer(layer, "attn.k_sconv.static_w"),
                "BF16",
                vec![4, 1024],
            )],
            Self::KSconvWeightProj { layer } => vec![spec(
                llm_layer(layer, "attn.k_sconv.weight_proj"),
                "BF16",
                vec![32, HIDDEN_SIZE],
            )],
            Self::VSconvStaticW { layer } => vec![spec(
                llm_layer(layer, "attn.v_sconv.static_w"),
                "BF16",
                vec![4, 1024],
            )],
            Self::VSconvWeightProj { layer } => vec![spec(
                llm_layer(layer, "attn.v_sconv.weight_proj"),
                "BF16",
                vec![32, HIDDEN_SIZE],
            )],
            Self::AttnNorm { layer } => vec![spec(
                llm_layer(layer, "attn_norm.weight"),
                "BF16",
                vec![HIDDEN_SIZE],
            )],
            Self::MlpNorm { layer } => vec![spec(
                llm_layer(layer, "mlp_norm.weight"),
                "BF16",
                vec![HIDDEN_SIZE],
            )],
            Self::QInputNorm { layer } => vec![spec(
                llm_layer(layer, "q_input_norm.weight"),
                "BF16",
                vec![HIDDEN_SIZE],
            )],
            Self::KInputNorm { layer } => vec![spec(
                llm_layer(layer, "k_input_norm.weight"),
                "BF16",
                vec![HIDDEN_SIZE],
            )],
            Self::VInputNorm { layer } => vec![spec(
                llm_layer(layer, "v_input_norm.weight"),
                "BF16",
                vec![HIDDEN_SIZE],
            )],
            Self::RouterWeight { layer } => vec![spec(
                llm_layer(layer, "mlp.gate.weight"),
                "BF16",
                vec![128, HIDDEN_SIZE],
            )],
            Self::RouterBias { layer } => vec![spec(
                llm_layer(layer, "mlp.gate.bias"),
                "F32",
                vec![128],
            )],
            Self::ExpertsW13 { layer } | Self::ExpertsW2 { layer } => {
                let is_w13 = matches!(self, Self::ExpertsW13 { .. });
                let (base_stem, packed_cols, logical_cols) = if is_w13 {
                    ("w13_weight", 1152usize, 2304usize)
                } else {
                    ("w2_weight", 576usize, 1152usize)
                };
                match mode.expert_dtype_for_layer(layer) {
                    WeightQuantDtype::NVFP4 => {
                        if mode.is_spark_full_nvfp4() && layer >= 20 {
                            let stem = if is_w13 {
                                "mlp.experts.gate_up_proj.weight"
                            } else {
                                "mlp.experts.down_proj.weight"
                            };
                            let w = spark_layer(layer, stem);
                            vec![
                                spec(w.clone(), "U8", vec![128, HIDDEN_SIZE, packed_cols]),
                                spec(
                                    format!("{w}_scale"),
                                    "F8_E4M3",
                                    vec![128, HIDDEN_SIZE, logical_cols / 16],
                                ),
                                spec(format!("{w}_scale_2"), "F32", vec![128]),
                            ]
                        } else {
                            let w = llm_layer(layer, &format!("mlp.experts.{base_stem}"));
                            vec![
                                spec(w.clone(), "U8", vec![128, HIDDEN_SIZE, packed_cols]),
                                spec(
                                    format!("{w}_scale"),
                                    "F8_E4M3",
                                    vec![128, HIDDEN_SIZE, logical_cols / 16],
                                ),
                                spec(format!("{w}_amax"), "F32", vec![128]),
                                spec(
                                    format!("{w}_outer_scale_denominator"),
                                    "F32",
                                    vec![1],
                                ),
                            ]
                        }
                    }
                    WeightQuantDtype::MXFP8 => {
                        let w = llm_layer(layer, &format!("mlp.experts.{base_stem}"));
                        vec![
                            spec(
                                w.clone(),
                                "F8_E4M3",
                                vec![128, HIDDEN_SIZE, logical_cols],
                            ),
                            spec(
                                format!("{w}_scale"),
                                "U8",
                                vec![128, HIDDEN_SIZE, logical_cols / 32],
                            ),
                        ]
                    }
                    WeightQuantDtype::BF16 => {
                        unreachable!("expert slots are never BF16 in either mode")
                    }
                }
            }
            Self::Controller { layer, kind, part } => {
                let shape = match part {
                    ControllerPart::Down => vec![GATE_RANK, 2 * HIDDEN_SIZE],
                    ControllerPart::Forget | ControllerPart::Gain => {
                        vec![HIDDEN_SIZE, GATE_RANK]
                    }
                };
                vec![spec(
                    llm_layer(
                        layer,
                        &format!("controllers.{}.{}", kind.name(), part.name()),
                    ),
                    "BF16",
                    shape,
                )]
            }
            Self::VisionPatchEmbed => vec![spec(
                "model.visual.backbone.embeddings.patch_embedding.weight".into(),
                "BF16",
                self.logical_shape(mode),
            )],
            Self::VisionPosEmbed => vec![spec(
                "model.visual.backbone.embeddings.position_embedding".into(),
                "BF16",
                self.logical_shape(mode),
            )],
            Self::VisionClassEmbed => vec![spec(
                "model.visual.backbone.embeddings.class_embedding".into(),
                "BF16",
                self.logical_shape(mode),
            )],
            Self::VisionClsPosEmbed => vec![spec(
                "model.visual.backbone.embeddings.cls_position_embedding".into(),
                "BF16",
                self.logical_shape(mode),
            )],
            Self::VisionLnPreWeight => vec![spec(
                "model.visual.backbone.ln_pre.weight".into(),
                "BF16",
                self.logical_shape(mode),
            )],
            Self::VisionLnPreBias => vec![spec(
                "model.visual.backbone.ln_pre.bias".into(),
                "BF16",
                self.logical_shape(mode),
            )],
            Self::VisionProjIn => vec![spec(
                "model.visual.proj_in.weight".into(),
                "BF16",
                self.logical_shape(mode),
            )],
            Self::VisionProjOut => vec![spec(
                "model.visual.proj_out.weight".into(),
                "BF16",
                self.logical_shape(mode),
            )],
            Self::VisionLayer { layer, part } => vec![spec(
                format!("model.visual.backbone.layers.{layer}.{}", part.name()),
                "BF16",
                self.logical_shape(mode),
            )],
            Self::DFlash2Fc => vec![spec(
                "fc.weight".into(),
                "BF16",
                self.logical_shape(mode),
            )],
            Self::DFlash2HiddenNorm => vec![spec(
                "hidden_norm.weight".into(),
                "BF16",
                self.logical_shape(mode),
            )],
            Self::DFlash2Norm => vec![spec(
                "norm.weight".into(),
                "BF16",
                self.logical_shape(mode),
            )],
            Self::DFlash2SelectorHidden => vec![spec(
                "candidate_selector.hidden_projection.weight".into(),
                "BF16",
                self.logical_shape(mode),
            )],
            Self::DFlash2Predecessor => vec![spec(
                "candidate_selector.predecessor_codebook".into(),
                "BF16",
                self.logical_shape(mode),
            )],
            Self::DFlash2Successor => vec![spec(
                "candidate_selector.successor_codebook".into(),
                "BF16",
                self.logical_shape(mode),
            )],
            Self::DFlash2Layer { layer, part } => vec![spec(
                format!("layers.{layer}.{}", part.name()),
                "BF16",
                self.logical_shape(mode),
            )],
            Self::DSparkFuseWeight => vec![spec(
                "fuse_weight".into(),
                "BF16",
                self.logical_shape(mode),
            )],
            Self::DSparkMaskEmbed => vec![spec(
                "mask_embed".into(),
                "BF16",
                self.logical_shape(mode),
            )],
            Self::DSparkNorm => vec![spec(
                "norm.weight".into(),
                "BF16",
                self.logical_shape(mode),
            )],
            Self::DSparkMarkovDflareNorm => vec![spec(
                "markov_head.dflare_norm.weight".into(),
                "BF16",
                self.logical_shape(mode),
            )],
            Self::DSparkMarkovHiddenOutWeight => vec![spec(
                "markov_head.hidden_out.weight".into(),
                "BF16",
                self.logical_shape(mode),
            )],
            Self::DSparkMarkovHiddenOutBias => vec![spec(
                "markov_head.hidden_out.bias".into(),
                "BF16",
                self.logical_shape(mode),
            )],
            Self::DSparkMarkovW1 => vec![spec(
                "markov_head.markov_w1.weight".into(),
                "BF16",
                self.logical_shape(mode),
            )],
            Self::DSparkRnnProjWeight => vec![spec(
                "markov_head.rnn_proj.weight".into(),
                "BF16",
                self.logical_shape(mode),
            )],
            Self::DSparkRnnProjBias => vec![spec(
                "markov_head.rnn_proj.bias".into(),
                "BF16",
                self.logical_shape(mode),
            )],
            Self::DSparkLayer { layer, part } => vec![spec(
                format!("layers.{layer}.{}", part.name()),
                "BF16",
                self.logical_shape(mode),
            )],
        }
    }

    pub fn source_names(self, mode: QuantMode) -> Vec<String> {
        self.sources(mode).into_iter().map(|s| s.name).collect()
    }

    pub fn source_shapes(self, mode: QuantMode) -> Vec<(String, &'static str, Vec<usize>)> {
        self.sources(mode)
            .into_iter()
            .map(|s| (s.name, s.dtype, s.shape))
            .collect()
    }

    pub fn primary_name(self, mode: QuantMode) -> String {
        self.sources(mode)[0].name.clone()
    }

    pub fn physical_dtype(self, mode: QuantMode) -> &'static str {
        self.sources(mode)[0].dtype
    }

    pub fn llm_slots(mode: QuantMode) -> Vec<Self> {
        let mut out = Vec::with_capacity(694);
        out.push(Self::Embed);
        out.push(Self::EmbedNorm);
        out.push(Self::FinalNorm);
        out.push(match mode {
            QuantMode::Strict => Self::UnembedBf16,
            QuantMode::SparkFullNvfp4 => Self::LmHeadNvfp4,
        });
        for index in 0..NUM_ATTN_QUERIES {
            out.push(Self::AttnQuery { index });
        }
        for index in 0..NUM_MLP_QUERIES {
            out.push(Self::MlpQuery { index });
        }
        out.push(Self::OutputQuery);
        out.push(Self::CrossPassQueries);
        out.push(Self::CrossPassKvQueries);
        for layer in 0..NUM_PHYSICAL_LAYERS {
            out.push(Self::AttnSinkProj { layer });
            out.push(Self::QProj { layer });
            out.push(Self::KProj { layer });
            out.push(Self::VProj { layer });
            out.push(Self::RelProj { layer });
            out.push(Self::GateAttn { layer });
            out.push(Self::OProj { layer });
            out.push(Self::QkL2Clip { layer });
            out.push(Self::RelL2Clip { layer });
            out.push(Self::RelLogitsProj { layer });
            out.push(Self::AttnSconv { layer });
            out.push(Self::MlpSconv { layer });
            out.push(Self::MlpNorm { layer });
            out.push(Self::RouterWeight { layer });
            out.push(Self::RouterBias { layer });
            out.push(Self::ExpertsW13 { layer });
            out.push(Self::ExpertsW2 { layer });
            if is_global_layer(layer) {
                out.push(Self::QInputNorm { layer });
                out.push(Self::KInputNorm { layer });
                out.push(Self::VInputNorm { layer });
                out.push(Self::KSconvStaticW { layer });
                out.push(Self::KSconvWeightProj { layer });
                out.push(Self::VSconvStaticW { layer });
                out.push(Self::VSconvWeightProj { layer });
            } else {
                out.push(Self::AttnNorm { layer });
                out.push(Self::KSconv { layer });
                out.push(Self::VSconv { layer });
            }
            if (CORE_START..CORE_END).contains(&layer) {
                for kind in ControllerKind::ALL {
                    for part in ControllerPart::ALL {
                        out.push(Self::Controller { layer, kind, part });
                    }
                }
            }
        }
        out
    }

    pub fn vision_slots() -> Vec<Self> {
        let mut out = vec![
            Self::VisionPatchEmbed,
            Self::VisionPosEmbed,
            Self::VisionClassEmbed,
            Self::VisionClsPosEmbed,
            Self::VisionLnPreWeight,
            Self::VisionLnPreBias,
            Self::VisionProjIn,
            Self::VisionProjOut,
        ];
        let cfg = Inkling2VisionConfig::inkling2_vision();
        for layer in 0..cfg.num_hidden_layers {
            for part in VisionPart::ALL {
                out.push(Self::VisionLayer { layer, part });
            }
        }
        out
    }

    pub fn dflash2_slots() -> Vec<Self> {
        let mut out = vec![
            Self::DFlash2Fc,
            Self::DFlash2HiddenNorm,
            Self::DFlash2Norm,
            Self::DFlash2SelectorHidden,
            Self::DFlash2Predecessor,
            Self::DFlash2Successor,
        ];
        let cfg = Inkling2DFlash2Config::inkling2_dflash2();
        for layer in 0..cfg.num_hidden_layers {
            for part in DFlash2Part::ALL {
                out.push(Self::DFlash2Layer { layer, part });
            }
        }
        out
    }

    pub fn dspark_slots() -> Vec<Self> {
        let mut out = vec![
            Self::DSparkFuseWeight,
            Self::DSparkMaskEmbed,
            Self::DSparkNorm,
            Self::DSparkMarkovDflareNorm,
            Self::DSparkMarkovHiddenOutWeight,
            Self::DSparkMarkovHiddenOutBias,
            Self::DSparkMarkovW1,
            Self::DSparkRnnProjWeight,
            Self::DSparkRnnProjBias,
        ];
        let cfg = Inkling2DSparkConfig::inkling2_dspark();
        for layer in 0..cfg.num_hidden_layers {
            for part in DSparkPart::ALL {
                out.push(Self::DSparkLayer { layer, part });
            }
        }
        out
    }

    pub fn all_slots(
        mode: QuantMode,
        include_vision: bool,
        include_dflash2: bool,
        include_dspark: bool,
    ) -> Vec<Self> {
        let mut out = Self::llm_slots(mode);
        if include_vision {
            out.extend(Self::vision_slots());
        }
        if include_dflash2 {
            out.extend(Self::dflash2_slots());
        }
        if include_dspark {
            out.extend(Self::dspark_slots());
        }
        out
    }

    pub fn from_source_name(name: &str, mode: QuantMode) -> Option<Self> {
        let mut map: HashMap<String, Self> = HashMap::new();
        for slot in Self::all_slots(mode, true, true, true) {
            for source in slot.source_names(mode) {
                map.insert(source, slot);
            }
        }
        map.get(name).copied()
    }
}

#[derive(Debug)]
pub struct InklingCheckpoint {
    config: Inkling2Config,
    quant_mode: QuantMode,
    model_dir: PathBuf,
    dflash2_dir: Option<PathBuf>,
    has_spark_file: bool,
    index: SafetensorsIndex,
    dflash2: Option<SafetensorsIndex>,
}

impl InklingCheckpoint {
    pub fn open(model_dir: &Path) -> Result<Self, WeightsError> {
        Self::load(model_dir, None, None)
    }

    pub fn open_with_mode(model_dir: &Path, quant_mode: Option<QuantMode>) -> Result<Self, WeightsError> {
        Self::load(model_dir, quant_mode, None)
    }

    pub fn load(
        model_dir: &Path,
        quant_mode: Option<QuantMode>,
        dflash2_dir: Option<&Path>,
    ) -> Result<Self, WeightsError> {
        let mut config = Inkling2Config::inkling2_mini();
        let config_path = model_dir.join("config.json");
        if config_path.is_file() {
            let text = std::fs::read_to_string(&config_path)?;
            config = Inkling2Config::from_hf_config_json(&text)
                .map_err(|e| WeightsError::Message(format!("config.json: {e}")))?;
        }

        let has_spark_file = model_dir.join("spark-nvfp4.safetensors").is_file();
        let resolved_mode = quant_mode.unwrap_or(if has_spark_file {
            QuantMode::SparkFullNvfp4
        } else {
            QuantMode::Strict
        });
        if resolved_mode.is_spark_full_nvfp4() && !has_spark_file {
            return Err(WeightsError::Message(format!(
                "SparkFullNvfp4 requested but {} is missing",
                model_dir.join("spark-nvfp4.safetensors").display()
            )));
        }
        config.quant_mode = resolved_mode;

        let index = SafetensorsIndex::open_dir(model_dir, LoadFilter::all())?;
        Self::validate_weight_map(model_dir, &index)?;

        let dflash2 = match dflash2_dir {
            Some(dir) => Some(SafetensorsIndex::open_dir(dir, LoadFilter::all())?),
            None => None,
        };

        Ok(Self {
            config,
            quant_mode: resolved_mode,
            model_dir: model_dir.to_path_buf(),
            dflash2_dir: dflash2_dir.map(Path::to_path_buf),
            has_spark_file,
            index,
            dflash2,
        })
    }

    fn validate_weight_map(model_dir: &Path, index: &SafetensorsIndex) -> Result<(), WeightsError> {
        let index_path = model_dir.join("model.safetensors.index.json");
        if !index_path.is_file() {
            return Ok(());
        }
        let text = std::fs::read_to_string(&index_path)?;
        let value: serde_json::Value = serde_json::from_str(&text)?;
        let Some(map) = value.get("weight_map").and_then(serde_json::Value::as_object) else {
            return Ok(());
        };
        for name in map.keys() {
            if !index.contains(name) {
                return Err(WeightsError::TensorNotFound(format!(
                    "weight_map entry `{name}` missing from checkpoint shards"
                )));
            }
        }
        Ok(())
    }

    pub fn config(&self) -> &Inkling2Config {
        &self.config
    }

    pub fn quant_mode(&self) -> QuantMode {
        self.quant_mode
    }

    pub fn model_dir(&self) -> &Path {
        &self.model_dir
    }

    pub fn dflash2_dir(&self) -> Option<&Path> {
        self.dflash2_dir.as_deref()
    }

    pub fn has_spark_overlay(&self) -> bool {
        self.has_spark_file
    }

    pub fn has_dflash2(&self) -> bool {
        self.dflash2.is_some()
    }

    pub fn has_dspark(&self) -> bool {
        self.index.contains("fuse_weight")
    }

    pub fn has_vision(&self) -> bool {
        self.index
            .contains("model.visual.backbone.embeddings.patch_embedding.weight")
    }

    pub fn tensor_names(&self) -> Vec<&str> {
        self.index.tensor_names().collect()
    }

    pub fn contains(&self, name: &str) -> bool {
        self.index.contains(name) || self.dflash2.as_ref().is_some_and(|d| d.contains(name))
    }

    pub fn tensor_meta(&self, name: &str) -> Option<&TensorMeta> {
        self.index
            .tensor_meta(name)
            .or_else(|| self.dflash2.as_ref().and_then(|d| d.tensor_meta(name)))
    }

    pub fn tensor_bytes_by_name(&self, name: &str) -> Result<&[u8], WeightsError> {
        match self.index.tensor_bytes(name) {
            Ok(bytes) => Ok(bytes),
            Err(_) => match &self.dflash2 {
                Some(d) => Ok(d.tensor_bytes(name)?),
                None => Err(WeightsError::TensorNotFound(name.to_string())),
            },
        }
    }

    fn index_for_slot(&self, slot: TensorSlot) -> Result<&SafetensorsIndex, WeightsError> {
        match slot {
            TensorSlot::DFlash2Fc
            | TensorSlot::DFlash2HiddenNorm
            | TensorSlot::DFlash2Norm
            | TensorSlot::DFlash2SelectorHidden
            | TensorSlot::DFlash2Predecessor
            | TensorSlot::DFlash2Successor
            | TensorSlot::DFlash2Layer { .. } => match &self.dflash2 {
                Some(index) => Ok(index),
                None => Err(WeightsError::Message(
                    "DFlash2 slot requested but no dflash2_dir was loaded".to_string(),
                )),
            },
            _ => Ok(&self.index),
        }
    }

    pub fn slot_meta(&self, slot: TensorSlot) -> Result<&TensorMeta, WeightsError> {
        let index = self.index_for_slot(slot)?;
        let name = slot.primary_name(self.quant_mode);
        index
            .tensor_meta(&name)
            .ok_or(WeightsError::TensorNotFound(name))
    }

    pub fn slot_bytes(&self, slot: TensorSlot) -> Result<&[u8], WeightsError> {
        let index = self.index_for_slot(slot)?;
        let name = slot.primary_name(self.quant_mode);
        Ok(index.tensor_bytes(&name)?)
    }

    pub fn slot_source_bytes(&self, slot: TensorSlot, position: usize) -> Result<&[u8], WeightsError> {
        let index = self.index_for_slot(slot)?;
        let names = slot.source_names(self.quant_mode);
        let name = names.get(position).ok_or_else(|| {
            WeightsError::Message(format!(
                "slot {slot:?} has no source tensor at position {position}"
            ))
        })?;
        Ok(index.tensor_bytes(name)?)
    }

    pub fn slot_global_scales(&self, slot: TensorSlot) -> Result<Vec<f32>, WeightsError> {
        let index = self.index_for_slot(slot)?;
        let names = slot.source_names(self.quant_mode);
        match names.len() {
            4 => {
                let amax = index.read_f32(&names[2])?;
                let denom = index.read_f32(&names[3])?;
                let denom = *denom.first().ok_or_else(|| {
                    WeightsError::ShapeMismatch(format!(
                        "empty outer scale denominator for `{}`",
                        names[3]
                    ))
                })?;
                quant::expert_global_scales(&amax, denom)
            }
            3 => Ok(index.read_f32(&names[2])?),
            _ => Err(WeightsError::Message(format!(
                "slot {slot:?} has no global scale tensors"
            ))),
        }
    }

    pub fn dequantize_slot(&self, slot: TensorSlot) -> Result<Vec<f32>, WeightsError> {
        let mode = self.quant_mode;
        match slot.physical_dtype(mode) {
            "F32" => {
                let index = self.index_for_slot(slot)?;
                Ok(index.read_f32(&slot.primary_name(mode))?)
            }
            "BF16" => {
                let mut bytes = self.slot_bytes(slot)?;
                if matches!(slot, TensorSlot::UnembedBf16) {
                    let keep = UNPADDED_VOCAB_SIZE * HIDDEN_SIZE * 2;
                    bytes = &bytes[..keep.min(bytes.len())];
                }
                quant::bf16_bytes_to_f32(bytes)
            }
            "U8" => {
                let packed = self.slot_bytes(slot)?.to_vec();
                let scales = self.slot_source_bytes(slot, 1)?.to_vec();
                let logical = slot.logical_shape(mode);
                match slot {
                    TensorSlot::ExpertsW13 { .. } | TensorSlot::ExpertsW2 { .. } => {
                        let globals = self.slot_global_scales(slot)?;
                        let (experts, rows, cols) = (logical[0], logical[1], logical[2]);
                        quant::dequantize_nvfp4_experts(
                            &packed, &scales, &globals, experts, rows, cols,
                        )
                    }
                    _ => {
                        let globals = self.slot_global_scales(slot)?;
                        let global = globals.first().copied().unwrap_or(1.0);
                        quant::dequantize_nvfp4(
                            &packed,
                            &scales,
                            global,
                            logical[0],
                            logical[1],
                        )
                    }
                }
            }
            "F8_E4M3" => {
                let data = self.slot_bytes(slot)?.to_vec();
                let scales = self.slot_source_bytes(slot, 1)?.to_vec();
                let logical = slot.logical_shape(mode);
                quant::dequantize_mxfp8_experts(
                    &data,
                    &scales,
                    logical[0],
                    logical[1],
                    logical[2],
                )
            }
            other => Err(WeightsError::UnsupportedDType(format!(
                "slot {slot:?} primary dtype {other}"
            ))),
        }
    }

    pub fn validate(&self) -> Result<usize, WeightsError> {
        let mut slots = TensorSlot::llm_slots(self.quant_mode);
        if self.has_vision() {
            slots.extend(TensorSlot::vision_slots());
        }
        if self.has_dspark() {
            slots.extend(TensorSlot::dspark_slots());
        }
        if self.has_dflash2() {
            slots.extend(TensorSlot::dflash2_slots());
        }
        let mut checked = 0usize;
        for slot in slots {
            let index = self.index_for_slot(slot)?;
            for (name, dtype, shape) in slot.source_shapes(self.quant_mode) {
                let meta = index.tensor_meta(&name).ok_or_else(|| {
                    WeightsError::TensorNotFound(format!(
                        "slot {slot:?} source `{name}` missing"
                    ))
                })?;
                let actual_dtype = safetensors_dtype_str(meta.dtype);
                if actual_dtype != dtype {
                    return Err(WeightsError::ShapeMismatch(format!(
                        "tensor `{name}` dtype {actual_dtype}, expected {dtype}"
                    )));
                }
                if meta.shape != shape {
                    return Err(WeightsError::ShapeMismatch(format!(
                        "tensor `{name}` shape {:?}, expected {shape:?}",
                        meta.shape
                    )));
                }
                checked += 1;
            }
        }
        Ok(checked)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn unique_temp_dir(tag: &str) -> PathBuf {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "i2w_ckpt_{tag}_{}_{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn slot_counts_match_verified_totals() {
        assert_eq!(TensorSlot::llm_slots(QuantMode::Strict).len(), 694);
        assert_eq!(TensorSlot::llm_slots(QuantMode::SparkFullNvfp4).len(), 694);
        assert_eq!(TensorSlot::vision_slots().len(), 422);
        assert_eq!(TensorSlot::dflash2_slots().len(), 81);
        assert_eq!(TensorSlot::dspark_slots().len(), 54);
        let all_strict = TensorSlot::llm_slots(QuantMode::Strict);
        let controllers: Vec<_> = all_strict
            .iter()
            .filter(|s| matches!(s, TensorSlot::Controller { .. }))
            .collect();
        assert_eq!(controllers.len(), 144);
        assert!(controllers.iter().all(|s| {
            let layer = s.layer().unwrap();
            (CORE_START..CORE_END).contains(&layer)
        }));
    }

    #[test]
    fn attn_query_triples_and_cross_pass_shapes() {
        for (index, triple) in [
            (0usize, false),
            (4, true),
            (10, true),
            (16, true),
            (22, true),
            (23 - 1, true),
            (5, false),
        ] {
            let slot = TensorSlot::AttnQuery { index };
            let shape = slot.logical_shape(QuantMode::Strict);
            if triple {
                assert_eq!(shape, vec![3, 2304], "index {index}");
            } else {
                assert_eq!(shape, vec![2304], "index {index}");
            }
        }
        assert_eq!(
            TensorSlot::CrossPassQueries.primary_name(QuantMode::Strict),
            "model.llm.middle_cycle_cross_pass_queries"
        );
        assert_eq!(
            TensorSlot::CrossPassKvQueries.logical_shape(QuantMode::Strict),
            vec![24, 2304]
        );
        assert_eq!(
            TensorSlot::MlpQuery { index: 23 }.primary_name(QuantMode::Strict),
            "model.llm.attn_res.mlp_queries.23"
        );
        assert_eq!(
            TensorSlot::OutputQuery.primary_name(QuantMode::Strict),
            "model.llm.attn_res.output_query"
        );
    }

    #[test]
    fn global_vs_local_sconv_and_norm_families() {
        let strict = QuantMode::Strict;
        let local = TensorSlot::llm_slots(strict);
        assert!(local.contains(&TensorSlot::AttnNorm { layer: 0 }));
        assert!(local.contains(&TensorSlot::KSconv { layer: 0 }));
        assert_eq!(
            TensorSlot::KSconv { layer: 0 }.primary_name(strict),
            "model.llm.layers.0.attn.k_sconv.weight"
        );
        assert_eq!(
            TensorSlot::KSconv { layer: 0 }.logical_shape(strict),
            vec![1024, 1, 4]
        );
        assert!(!local.contains(&TensorSlot::AttnNorm { layer: 5 }));
        assert!(local.contains(&TensorSlot::QInputNorm { layer: 5 }));
        assert!(local.contains(&TensorSlot::KSconvStaticW { layer: 5 }));
        assert_eq!(
            TensorSlot::KSconvStaticW { layer: 5 }.primary_name(strict),
            "model.llm.layers.5.attn.k_sconv.static_w"
        );
        assert_eq!(
            TensorSlot::KSconvStaticW { layer: 5 }.logical_shape(strict),
            vec![4, 1024]
        );
        assert_eq!(
            TensorSlot::KSconvWeightProj { layer: 23 }.primary_name(strict),
            "model.llm.layers.23.attn.k_sconv.weight_proj"
        );
        assert_eq!(
            TensorSlot::KSconvWeightProj { layer: 23 }.logical_shape(strict),
            vec![32, 2304]
        );
        assert_eq!(
            TensorSlot::Controller {
                layer: 6,
                kind: ControllerKind::Attn,
                part: ControllerPart::Down,
            }
            .primary_name(strict),
            "model.llm.layers.6.controllers.attn.down_weight"
        );
        assert_eq!(
            TensorSlot::Controller {
                layer: 17,
                kind: ControllerKind::Mlp,
                part: ControllerPart::Gain,
            }
            .logical_shape(strict),
            vec![2304, 64]
        );
    }

    #[test]
    fn expert_and_dense_sources_match_both_modes() {
        let strict = QuantMode::Strict;
        let spark = QuantMode::SparkFullNvfp4;
        let w13 = TensorSlot::ExpertsW13 { layer: 0 }.source_shapes(strict);
        assert_eq!(w13.len(), 4);
        assert_eq!(w13[0].1, "U8");
        assert_eq!(w13[0].2, vec![128, 2304, 1152]);
        assert_eq!(w13[1].2, vec![128, 2304, 144]);
        assert!(w13[2].0.ends_with("w13_weight_amax"));
        assert!(w13[3].0.ends_with("w13_weight_outer_scale_denominator"));
        assert_eq!(TensorSlot::ExpertsW13 { layer: 0 }.quant_dtype(strict), WeightQuantDtype::NVFP4);
        let w20 = TensorSlot::ExpertsW13 { layer: 20 }.source_shapes(strict);
        assert_eq!(w20.len(), 2);
        assert_eq!(w20[0].1, "F8_E4M3");
        assert_eq!(w20[0].2, vec![128, 2304, 2304]);
        assert_eq!(w20[1].1, "U8");
        assert_eq!(w20[1].2, vec![128, 2304, 72]);
        assert_eq!(TensorSlot::ExpertsW13 { layer: 20 }.quant_dtype(strict), WeightQuantDtype::MXFP8);
        let s20 = TensorSlot::ExpertsW13 { layer: 20 }.source_shapes(spark);
        assert_eq!(s20.len(), 3);
        assert_eq!(s20[0].0, "model.language_model.layers.20.mlp.experts.gate_up_proj.weight");
        assert_eq!(s20[2].2, vec![128]);
        assert_eq!(TensorSlot::ExpertsW2 { layer: 20 }.quant_dtype(spark), WeightQuantDtype::NVFP4);
        assert_eq!(TensorSlot::ExpertsW13 { layer: 0 }.source_names(spark), TensorSlot::ExpertsW13 { layer: 0 }.source_names(strict));
        assert_eq!(
            TensorSlot::QProj { layer: 0 }.primary_name(strict),
            "model.llm.layers.0.attn.wq_du.weight"
        );
        assert_eq!(
            TensorSlot::QProj { layer: 0 }.primary_name(spark),
            "model.language_model.layers.0.self_attn.q_proj.linear.weight"
        );
        assert_eq!(
            TensorSlot::QProj { layer: 0 }.source_shapes(spark)[0].2,
            vec![3072, 1152]
        );
        assert_eq!(
            TensorSlot::OProj { layer: 0 }.source_shapes(spark)[0].2,
            vec![2304, 1536]
        );
        assert_eq!(
            TensorSlot::RelProj { layer: 0 }.logical_shape(strict),
            vec![384, 2304]
        );
        let unembed = TensorSlot::UnembedBf16.source_shapes(strict);
        assert_eq!(unembed[0].2, vec![201024, 2304]);
        assert_eq!(TensorSlot::UnembedBf16.logical_shape(strict), vec![200058, 2304]);
        let head = TensorSlot::LmHeadNvfp4.source_shapes(spark);
        assert_eq!(head[0].2, vec![200058, 1152]);
        assert_eq!(head[1].2, vec![200058, 144]);
        assert_eq!(head[2].2, Vec::<usize>::new());
        for mode in [strict, spark] {
            for slot in [
                TensorSlot::QProj { layer: 3 },
                TensorSlot::ExpertsW2 { layer: 21 },
                TensorSlot::AttnQuery { index: 4 },
                TensorSlot::Controller {
                    layer: 9,
                    kind: ControllerKind::V,
                    part: ControllerPart::Forget,
                },
            ] {
                assert_eq!(
                    TensorSlot::from_source_name(&slot.primary_name(mode), mode),
                    Some(slot)
                );
            }
        }
        assert_eq!(
            TensorSlot::from_source_name("layers.0.mlp.down_proj.weight", strict),
            Some(TensorSlot::DSparkLayer { layer: 0, part: DSparkPart::MlpDownProj })
        );
    }

    #[test]
    fn vision_and_drafter_names_match_real_headers() {
        let strict = QuantMode::Strict;
        assert_eq!(
            TensorSlot::VisionPatchEmbed.primary_name(strict),
            "model.visual.backbone.embeddings.patch_embedding.weight"
        );
        assert_eq!(TensorSlot::VisionPatchEmbed.logical_shape(strict), vec![1024, 1200]);
        assert_eq!(
            TensorSlot::VisionLayer { layer: 22, part: VisionPart::MlpFcWeight }.primary_name(strict),
            "model.visual.backbone.layers.22.mlp.c_fc.weight"
        );
        assert_eq!(
            TensorSlot::VisionProjOut.logical_shape(strict),
            vec![2304, 4096]
        );
        assert_eq!(
            TensorSlot::DFlash2Layer { layer: 4, part: DFlash2Part::SelfAttnQProj }.primary_name(strict),
            "layers.4.self_attn.q_proj.weight"
        );
        assert_eq!(
            TensorSlot::DFlash2Layer { layer: 4, part: DFlash2Part::SelfAttnQProj }.logical_shape(strict),
            vec![4096, 2304]
        );
        assert_eq!(
            TensorSlot::DFlash2Predecessor.logical_shape(strict),
            vec![201024, 256]
        );
        assert_eq!(
            TensorSlot::DSparkLayer { layer: 2, part: DSparkPart::SelfAttnKProjCtx }.primary_name(strict),
            "layers.2.self_attn.k_proj_ctx.weight"
        );
        assert_eq!(
            TensorSlot::DSparkMarkovW1.logical_shape(strict),
            vec![201024, 256]
        );
        assert_eq!(
            TensorSlot::DSparkRnnProjWeight.logical_shape(strict),
            vec![768, 5120]
        );
    }

    #[test]
    fn synthetic_load_detects_modes_and_rejects_missing_spark() {
        let dir = unique_temp_dir("load");
        qwen4_weights::write_safetensors_file(
            &dir.join("model-00001-of-00001.safetensors"),
            &[("model.llm.embed.weight", qwen4_core::DType::BF16, &[2, 4], &[0u8; 16])],
        )
        .unwrap();
        let strict_ckpt = InklingCheckpoint::open(&dir).unwrap();
        assert_eq!(strict_ckpt.quant_mode(), QuantMode::Strict);
        assert!(!strict_ckpt.has_spark_overlay());
        assert_eq!(
            TensorSlot::QProj { layer: 0 }.quant_dtype(strict_ckpt.quant_mode()),
            WeightQuantDtype::BF16
        );
        assert!(strict_ckpt.validate().is_err());

        qwen4_weights::write_safetensors_file(
            &dir.join("spark-nvfp4.safetensors"),
            &[("lm_head.weight_scale_2", qwen4_core::DType::F32, &[], &[0u8; 4])],
        )
        .unwrap();
        let spark_ckpt = InklingCheckpoint::open(&dir).unwrap();
        assert_eq!(spark_ckpt.quant_mode(), QuantMode::SparkFullNvfp4);
        assert!(spark_ckpt.has_spark_overlay());
        let forced = InklingCheckpoint::open_with_mode(&dir, Some(QuantMode::Strict)).unwrap();
        assert_eq!(forced.quant_mode(), QuantMode::Strict);

        let dir2 = unique_temp_dir("nospark");
        qwen4_weights::write_safetensors_file(
            &dir2.join("model.safetensors"),
            &[("model.llm.embed.weight", qwen4_core::DType::BF16, &[2, 4], &[0u8; 16])],
        )
        .unwrap();
        assert!(InklingCheckpoint::open_with_mode(&dir2, Some(QuantMode::SparkFullNvfp4)).is_err());
        assert!(InklingCheckpoint::open(dir2.join("missing").as_path()).is_err());
        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::remove_dir_all(&dir2);
    }

    #[test]
    #[ignore = "requires the real 25 GiB checkpoints via INKLING2_MODEL_DIR"]
    fn real_checkpoint_validation() {
        let model_dir = std::env::var_os("INKLING2_MODEL_DIR").expect("set INKLING2_MODEL_DIR");
        let dflash2_dir = std::env::var_os("INKLING2_DFLASH2_DIR");
        let ckpt = InklingCheckpoint::load(
            Path::new(&model_dir),
            None,
            dflash2_dir.as_deref().map(Path::new),
        )
        .unwrap();
        let checked = ckpt.validate().unwrap();
        assert!(checked > 900, "expected every physical tensor checked, got {checked}");
    }
}
