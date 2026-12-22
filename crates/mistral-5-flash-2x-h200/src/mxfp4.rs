use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::model_config::{PrecisionProfile, SPARSE_MQA_SUBLAYER_INDICES, TensorGroup};

pub const FP8_E4M3_MAX: f32 = 448.0;

const FP8_E4M3_POS_TABLE: [f32; 127] = build_fp8_table();

const fn build_fp8_table() -> [f32; 127] {
    let mut table = [0.0; 127];
    let mut code = 0;
    while code < 127 {
        let exponent = (code >> 3) & 0x0F;
        let mantissa = code & 7;
        table[code] = if exponent == 0 {
            mantissa as f32 / 512.0
        } else {
            let bits = ((exponent as i32 - 7 + 127) as u32) << 23;
            f32::from_bits(bits) * (1.0 + mantissa as f32 / 8.0)
        };
        code += 1;
    }
    table
}

#[derive(Debug, Error, PartialEq)]
pub enum CodecError {
    #[error("invalid codec length {actual}, expected {expected}")]
    InvalidLength { actual: usize, expected: usize },
    #[error("non-finite value cannot be quantized")]
    NonFinite,
}

#[inline]
pub fn fp8_e4m3_to_f32(bits: u8) -> f32 {
    let payload = bits & 0x7F;
    if payload == 0x7F {
        return f32::NAN;
    }
    let magnitude = FP8_E4M3_POS_TABLE[payload as usize];
    if bits & 0x80 == 0 {
        magnitude
    } else {
        -magnitude
    }
}

#[inline]
pub const fn f32_to_fp8_e4m3(value: f32) -> u8 {
    let sign = ((value.to_bits() >> 24) & 0x80) as u8;
    let magnitude = value.abs();
    if magnitude.is_nan() {
        return 0x7f;
    }
    if magnitude >= FP8_E4M3_MAX {
        return sign | 0x7e;
    }
    if magnitude < 1.0 / 64.0 {
        const SUBNORMAL_BIAS: f32 = 16384.0;
        return sign | ((magnitude + SUBNORMAL_BIAS).to_bits() - SUBNORMAL_BIAS.to_bits()) as u8;
    }
    let bits = magnitude.to_bits() - (120 << 23);
    let rounded = bits + 0x7_ffff + ((bits >> 20) & 1);
    sign | (rounded >> 20) as u8
}

#[inline]
pub const fn round_to_pow2_up(value: f32) -> f32 {
    if value == 0.0 || value == f32::INFINITY {
        return value;
    }
    if !value.is_finite() || value < 0.0 {
        return f32::NAN;
    }
    let bits = value.to_bits();
    if bits < 1 << 23 {
        return f32::from_bits(bits.next_power_of_two());
    }
    const FRACTION: u32 = (1 << 23) - 1;
    f32::from_bits((bits + FRACTION) & !FRACTION)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Fp8ScaleMode {
    None,
    Row,
    Block128x128,
    Block32K,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Fp8Row {
    pub values: Vec<u8>,
    pub scale: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Fp8ScaledMatrix {
    pub values: Vec<u8>,
    pub scales: Vec<f32>,
    pub rows: usize,
    pub cols: usize,
    pub mode: Fp8ScaleMode,
}

pub fn quantize_fp8_row(row: &[f32]) -> Result<Fp8Row, CodecError> {
    if row.is_empty() {
        return Err(CodecError::InvalidLength {
            actual: 0,
            expected: 1,
        });
    }
    if row.iter().any(|value| !value.is_finite()) {
        return Err(CodecError::NonFinite);
    }
    let amax = row.iter().fold(0.0f32, |acc, value| acc.max(value.abs()));
    let scale = if amax == 0.0 {
        1.0
    } else {
        round_to_pow2_up(amax / FP8_E4M3_MAX).max(f32::from_bits(1))
    };
    let values = row
        .iter()
        .map(|value| f32_to_fp8_e4m3(value / scale))
        .collect();
    Ok(Fp8Row { values, scale })
}

pub fn quantize_fp8_block128x128(
    matrix: &[f32],
    rows: usize,
    cols: usize,
) -> Result<Fp8ScaledMatrix, CodecError> {
    let expected = rows.checked_mul(cols).ok_or(CodecError::InvalidLength {
        actual: matrix.len(),
        expected: usize::MAX,
    })?;
    if expected == 0 || matrix.len() != expected {
        return Err(CodecError::InvalidLength {
            actual: matrix.len(),
            expected,
        });
    }
    if matrix.iter().any(|value| !value.is_finite()) {
        return Err(CodecError::NonFinite);
    }
    let row_blocks = rows.div_ceil(128);
    let col_blocks = cols.div_ceil(128);
    let mut values = vec![0u8; expected];
    let mut scales = vec![1.0f32; row_blocks * col_blocks];
    for rb in 0..row_blocks {
        let r0 = rb * 128;
        let r1 = (r0 + 128).min(rows);
        for cb in 0..col_blocks {
            let c0 = cb * 128;
            let c1 = (c0 + 128).min(cols);
            let mut amax = 0.0f32;
            for r in r0..r1 {
                let row = &matrix[r * cols + c0..r * cols + c1];
                for &v in row {
                    amax = amax.max(v.abs());
                }
            }
            let scale = if amax == 0.0 {
                1.0
            } else {
                (amax / FP8_E4M3_MAX).max(f32::from_bits(1))
            };
            scales[rb * col_blocks + cb] = scale;
            for r in r0..r1 {
                let dst = &mut values[r * cols + c0..r * cols + c1];
                let src = &matrix[r * cols + c0..r * cols + c1];
                for (out, &v) in dst.iter_mut().zip(src) {
                    *out = f32_to_fp8_e4m3((v / scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX));
                }
            }
        }
    }
    Ok(Fp8ScaledMatrix {
        values,
        scales,
        rows,
        cols,
        mode: Fp8ScaleMode::Block128x128,
    })
}

pub fn dequantize_fp8_block128x128(matrix: &Fp8ScaledMatrix) -> Vec<f32> {
    let col_blocks = matrix.cols.div_ceil(128);
    let mut out = vec![0.0f32; matrix.rows * matrix.cols];
    for r in 0..matrix.rows {
        let rb = r / 128;
        for c in 0..matrix.cols {
            let idx = r * matrix.cols + c;
            let scale = matrix.scales[rb * col_blocks + c / 128];
            out[idx] = fp8_e4m3_to_f32(matrix.values[idx]) * scale;
        }
    }
    out
}

pub fn quantize_fp8_block32k(
    matrix: &[f32],
    rows: usize,
    cols: usize,
) -> Result<Fp8ScaledMatrix, CodecError> {
    let expected = rows.checked_mul(cols).ok_or(CodecError::InvalidLength {
        actual: matrix.len(),
        expected: usize::MAX,
    })?;
    if expected == 0 || matrix.len() != expected {
        return Err(CodecError::InvalidLength {
            actual: matrix.len(),
            expected,
        });
    }
    if matrix.iter().any(|value| !value.is_finite()) {
        return Err(CodecError::NonFinite);
    }
    let col_blocks = cols.div_ceil(32);
    let mut values = vec![0u8; expected];
    let mut scales = vec![1.0f32; rows * col_blocks];
    for r in 0..rows {
        for cb in 0..col_blocks {
            let c0 = cb * 32;
            let c1 = (c0 + 32).min(cols);
            let src = &matrix[r * cols + c0..r * cols + c1];
            let amax = src.iter().fold(0.0f32, |acc, v| acc.max(v.abs()));
            let scale = if amax == 0.0 {
                1.0
            } else {
                (amax / FP8_E4M3_MAX).max(f32::from_bits(1))
            };
            scales[r * col_blocks + cb] = scale;
            let dst = &mut values[r * cols + c0..r * cols + c1];
            for (out, &v) in dst.iter_mut().zip(src) {
                *out = f32_to_fp8_e4m3((v / scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX));
            }
        }
    }
    Ok(Fp8ScaledMatrix {
        values,
        scales,
        rows,
        cols,
        mode: Fp8ScaleMode::Block32K,
    })
}

pub fn dequantize_fp8_block32k(matrix: &Fp8ScaledMatrix) -> Vec<f32> {
    let col_blocks = matrix.cols.div_ceil(32);
    let mut out = vec![0.0f32; matrix.rows * matrix.cols];
    for r in 0..matrix.rows {
        for c in 0..matrix.cols {
            let idx = r * matrix.cols + c;
            let scale = matrix.scales[r * col_blocks + c / 32];
            out[idx] = fp8_e4m3_to_f32(matrix.values[idx]) * scale;
        }
    }
    out
}

pub fn dequantize_fp8_row(row: &Fp8Row) -> Vec<f32> {
    row.values
        .iter()
        .map(|bits| fp8_e4m3_to_f32(*bits) * row.scale)
        .collect()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TensorFamily {
    Unknown,
    TokenEmbedding,
    LmHead,
    GdpWq,
    GdpWk,
    GdpWv,
    GdpWoGate,
    GdpWo,
    GdpDecayBeta,
    GdpConv1d,
    GdpALogDtBias,
    GdpONorm,
    SparseWq,
    SparseWk,
    SparseWv,
    SparseWo,
    IndexerNorms,
    IndexerWqB,
    IndexerWkWeightsProj,
    DenseFfn,
    SharedExperts,
    MainRoutedValues,
    MainRoutedScales,
    RouterGate,
    RouterBias,
    LatentProjections,
    RoutedNormShortcut,
    MainNormsWideResidual,
    VisionPatchConvLnPre,
    VisionAttention,
    VisionFfn,
    VisionNorms,
    VisionPatchMerger,
    VisionAdapters,
    MtpInputLinear,
    MtpSparseWqWo,
    MtpSparseWkWv,
    MtpIndexerNorms,
    MtpIndexerWqB,
    MtpIndexerWkWeightsProj,
    MtpSharedExperts,
    MtpRouterGate,
    MtpRouterBias,
    MtpLatentProjections,
    MtpRoutedNorm,
    MtpOtherNorms,
    MtpRoutedValues,
    MtpRoutedScales,
}

impl TensorFamily {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Unknown => "unknown",
            Self::TokenEmbedding => "token_embedding",
            Self::LmHead => "lm_head",
            Self::GdpWq => "gdp_wq",
            Self::GdpWk => "gdp_wk",
            Self::GdpWv => "gdp_wv",
            Self::GdpWoGate => "gdp_wo_gate",
            Self::GdpWo => "gdp_wo",
            Self::GdpDecayBeta => "gdp_decay_beta",
            Self::GdpConv1d => "gdp_conv1d",
            Self::GdpALogDtBias => "gdp_a_log_dt_bias",
            Self::GdpONorm => "gdp_o_norm",
            Self::SparseWq => "sparse_wq",
            Self::SparseWk => "sparse_wk",
            Self::SparseWv => "sparse_wv",
            Self::SparseWo => "sparse_wo",
            Self::IndexerNorms => "indexer_norms",
            Self::IndexerWqB => "indexer_wq_b",
            Self::IndexerWkWeightsProj => "indexer_wk_weights_proj",
            Self::DenseFfn => "dense_ffn",
            Self::SharedExperts => "shared_experts",
            Self::MainRoutedValues => "main_routed_values",
            Self::MainRoutedScales => "main_routed_scales",
            Self::RouterGate => "router_gate",
            Self::RouterBias => "router_bias",
            Self::LatentProjections => "latent_projections",
            Self::RoutedNormShortcut => "routed_norm_shortcut",
            Self::MainNormsWideResidual => "main_norms_wide_residual",
            Self::VisionPatchConvLnPre => "vision_patch_conv_ln_pre",
            Self::VisionAttention => "vision_attention",
            Self::VisionFfn => "vision_ffn",
            Self::VisionNorms => "vision_norms",
            Self::VisionPatchMerger => "vision_patch_merger",
            Self::VisionAdapters => "vision_adapters",
            Self::MtpInputLinear => "mtp_input_linear",
            Self::MtpSparseWqWo => "mtp_sparse_wq_wo",
            Self::MtpSparseWkWv => "mtp_sparse_wk_wv",
            Self::MtpIndexerNorms => "mtp_indexer_norms",
            Self::MtpIndexerWqB => "mtp_indexer_wq_b",
            Self::MtpIndexerWkWeightsProj => "mtp_indexer_wk_weights_proj",
            Self::MtpSharedExperts => "mtp_shared_experts",
            Self::MtpRouterGate => "mtp_router_gate",
            Self::MtpRouterBias => "mtp_router_bias",
            Self::MtpLatentProjections => "mtp_latent_projections",
            Self::MtpRoutedNorm => "mtp_routed_norm",
            Self::MtpOtherNorms => "mtp_other_norms",
            Self::MtpRoutedValues => "mtp_routed_values",
            Self::MtpRoutedScales => "mtp_routed_scales",
        }
    }

    pub const fn default_dtype(self) -> TargetDtype {
        match self {
            Self::RouterBias | Self::MtpRouterBias => TargetDtype::F32,
            Self::MainRoutedValues | Self::MtpRoutedValues => TargetDtype::Mxfp4E2M1,
            Self::MainRoutedScales | Self::MtpRoutedScales => TargetDtype::E8M0,
            Self::Unknown => TargetDtype::U8,
            _ => TargetDtype::Bf16,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TargetDtype {
    #[serde(rename = "BF16")]
    Bf16,
    #[serde(rename = "F32")]
    F32,
    #[serde(rename = "FP8_E4M3")]
    Fp8E4M3,
    #[serde(rename = "MXFP4_E2M1")]
    Mxfp4E2M1,
    #[serde(rename = "E8M0")]
    E8M0,
    #[serde(rename = "U8")]
    U8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Sharding {
    Replicated,
    Rows,
    Cols,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TensorSpec {
    pub family: TensorFamily,
    pub group: TensorGroup,
    pub sharding: Sharding,
}

const fn spec(family: TensorFamily, group: TensorGroup, sharding: Sharding) -> TensorSpec {
    TensorSpec {
        family,
        group,
        sharding,
    }
}

fn matrix_sharding(name: &str) -> Sharding {
    if name.contains(".w2.") || name.contains(".wo.") {
        Sharding::Cols
    } else {
        Sharding::Rows
    }
}

pub fn classify_tensor_name(name: &str) -> TensorSpec {
    if name == "tok_embeddings.weight" {
        return spec(
            TensorFamily::TokenEmbedding,
            TensorGroup::Core,
            Sharding::Rows,
        );
    }
    if name == "output.weight" {
        return spec(TensorFamily::LmHead, TensorGroup::Core, Sharding::Rows);
    }
    if name == "mtp_linear.weight" {
        return spec(
            TensorFamily::MtpInputLinear,
            TensorGroup::Mtp,
            Sharding::Cols,
        );
    }
    if name.starts_with("mtp_norm") {
        return spec(
            TensorFamily::MtpOtherNorms,
            TensorGroup::Mtp,
            Sharding::Replicated,
        );
    }
    if name.starts_with("mtp_layers.") {
        return classify_mtp(name);
    }
    if name.starts_with("vision_encoder.")
        || name.starts_with("patch_merger.")
        || name == "pre_mm_projector_norm.weight"
        || name.starts_with("vision_language_adapter.")
    {
        return classify_vision(name);
    }
    if name.starts_with("layers.") {
        return classify_main(name);
    }
    if name == "norm.weight" || name.starts_with("wide_residual") {
        return spec(
            TensorFamily::MainNormsWideResidual,
            TensorGroup::Core,
            Sharding::Replicated,
        );
    }
    spec(
        TensorFamily::Unknown,
        TensorGroup::Core,
        Sharding::Replicated,
    )
}

fn classify_main(name: &str) -> TensorSpec {
    let Some(rest) = name.strip_prefix("layers.") else {
        return spec(
            TensorFamily::Unknown,
            TensorGroup::Core,
            Sharding::Replicated,
        );
    };
    let Some((index, rest)) = rest.split_once('.') else {
        return spec(
            TensorFamily::Unknown,
            TensorGroup::Core,
            Sharding::Replicated,
        );
    };
    let Ok(index) = index.parse::<usize>() else {
        return spec(
            TensorFamily::Unknown,
            TensorGroup::Core,
            Sharding::Replicated,
        );
    };
    let sparse = SPARSE_MQA_SUBLAYER_INDICES.contains(&index);
    let unknown = || {
        spec(
            TensorFamily::Unknown,
            TensorGroup::Core,
            Sharding::Replicated,
        )
    };
    if rest.starts_with("experts.") {
        let scales = rest.ends_with(".weight_scale");
        let family = if scales {
            TensorFamily::MainRoutedScales
        } else {
            TensorFamily::MainRoutedValues
        };
        let sharding = if rest.contains(".w1.") {
            Sharding::Rows
        } else {
            Sharding::Cols
        };
        return spec(family, TensorGroup::Core, sharding);
    }
    if rest.starts_with("shared_experts.") {
        return spec(
            TensorFamily::SharedExperts,
            TensorGroup::Core,
            matrix_sharding(name),
        );
    }
    if rest.starts_with("ffn.ffn.") {
        return spec(
            TensorFamily::DenseFfn,
            TensorGroup::Core,
            matrix_sharding(name),
        );
    }
    if rest == "gate.weight" {
        return spec(
            TensorFamily::RouterGate,
            TensorGroup::Core,
            Sharding::Replicated,
        );
    }
    if rest == "router_biases" {
        return spec(
            TensorFamily::RouterBias,
            TensorGroup::Core,
            Sharding::Replicated,
        );
    }
    if rest.starts_with("routed_expert_down_proj.") || rest.starts_with("routed_expert_up_proj.") {
        return spec(
            TensorFamily::LatentProjections,
            TensorGroup::Core,
            Sharding::Replicated,
        );
    }
    if rest.starts_with("routed_expert_norm.") || rest.starts_with("shortcut_moe") {
        return spec(
            TensorFamily::RoutedNormShortcut,
            TensorGroup::Core,
            Sharding::Replicated,
        );
    }
    if let Some(indexer) = rest.strip_prefix("attention.indexer.") {
        let family = if indexer.starts_with("wq_b.") {
            TensorFamily::IndexerWqB
        } else if indexer.starts_with("wk.") || indexer.starts_with("weights_proj.") {
            TensorFamily::IndexerWkWeightsProj
        } else if indexer.starts_with("k_norm.") || indexer.starts_with("q_input_norm.") {
            TensorFamily::IndexerNorms
        } else {
            return unknown();
        };
        return spec(family, TensorGroup::Core, Sharding::Replicated);
    }
    if let Some(attention) = rest.strip_prefix("attention.") {
        if sparse {
            let family = if attention.starts_with("wq.") {
                TensorFamily::SparseWq
            } else if attention.starts_with("wk.") {
                TensorFamily::SparseWk
            } else if attention.starts_with("wv.") {
                TensorFamily::SparseWv
            } else if attention.starts_with("wo.") {
                TensorFamily::SparseWo
            } else {
                return unknown();
            };
            let sharding = if matches!(family, TensorFamily::SparseWk | TensorFamily::SparseWv) {
                Sharding::Replicated
            } else {
                matrix_sharding(name)
            };
            return spec(family, TensorGroup::Core, sharding);
        }
        let family = if attention.starts_with("wq.") {
            TensorFamily::GdpWq
        } else if attention.starts_with("wk.") {
            TensorFamily::GdpWk
        } else if attention.starts_with("wv.") {
            TensorFamily::GdpWv
        } else if attention.starts_with("wo_gate.") {
            TensorFamily::GdpWoGate
        } else if attention.starts_with("wo.") {
            TensorFamily::GdpWo
        } else if attention.starts_with("w_decay.") || attention.starts_with("w_beta.") {
            TensorFamily::GdpDecayBeta
        } else if attention.contains("_conv1d.") {
            TensorFamily::GdpConv1d
        } else if attention.starts_with("decay.A_log") || attention.starts_with("decay.dt_bias") {
            TensorFamily::GdpALogDtBias
        } else if attention.starts_with("o_norm.") {
            TensorFamily::GdpONorm
        } else {
            return unknown();
        };
        let sharding = if family == TensorFamily::GdpWo {
            Sharding::Cols
        } else {
            Sharding::Rows
        };
        return spec(family, TensorGroup::Core, sharding);
    }
    if rest.contains("norm") || rest.contains("_connection") {
        return spec(
            TensorFamily::MainNormsWideResidual,
            TensorGroup::Core,
            Sharding::Replicated,
        );
    }
    unknown()
}

fn classify_mtp(name: &str) -> TensorSpec {
    let rest = name.trim_start_matches("mtp_layers.");
    let Some((_, rest)) = rest.split_once('.') else {
        return spec(
            TensorFamily::Unknown,
            TensorGroup::Mtp,
            Sharding::Replicated,
        );
    };
    let unknown = || {
        spec(
            TensorFamily::Unknown,
            TensorGroup::Mtp,
            Sharding::Replicated,
        )
    };
    if rest.starts_with("experts.") {
        let family = if rest.ends_with(".weight_scale") {
            TensorFamily::MtpRoutedScales
        } else {
            TensorFamily::MtpRoutedValues
        };
        let sharding = if rest.contains(".w1.") {
            Sharding::Rows
        } else {
            Sharding::Cols
        };
        return spec(family, TensorGroup::Mtp, sharding);
    }
    if rest.starts_with("shared_experts.") {
        return spec(
            TensorFamily::MtpSharedExperts,
            TensorGroup::Mtp,
            matrix_sharding(name),
        );
    }
    if rest == "gate.weight" {
        return spec(
            TensorFamily::MtpRouterGate,
            TensorGroup::Mtp,
            Sharding::Replicated,
        );
    }
    if rest == "router_biases" {
        return spec(
            TensorFamily::MtpRouterBias,
            TensorGroup::Mtp,
            Sharding::Replicated,
        );
    }
    if rest.starts_with("routed_expert_down_proj.") || rest.starts_with("routed_expert_up_proj.") {
        return spec(
            TensorFamily::MtpLatentProjections,
            TensorGroup::Mtp,
            Sharding::Replicated,
        );
    }
    if rest.starts_with("routed_expert_norm.") {
        return spec(
            TensorFamily::MtpRoutedNorm,
            TensorGroup::Mtp,
            Sharding::Replicated,
        );
    }
    if let Some(indexer) = rest.strip_prefix("attention.indexer.") {
        let family = if indexer.starts_with("wq_b.") {
            TensorFamily::MtpIndexerWqB
        } else if indexer.starts_with("wk.") || indexer.starts_with("weights_proj.") {
            TensorFamily::MtpIndexerWkWeightsProj
        } else if indexer.starts_with("k_norm.") || indexer.starts_with("q_input_norm.") {
            TensorFamily::MtpIndexerNorms
        } else {
            return unknown();
        };
        return spec(family, TensorGroup::Mtp, Sharding::Replicated);
    }
    if let Some(attention) = rest.strip_prefix("attention.") {
        let family = if attention.starts_with("wk.") || attention.starts_with("wv.") {
            TensorFamily::MtpSparseWkWv
        } else if attention.starts_with("wq.") || attention.starts_with("wo.") {
            TensorFamily::MtpSparseWqWo
        } else {
            return unknown();
        };
        let sharding = if family == TensorFamily::MtpSparseWkWv {
            Sharding::Replicated
        } else {
            matrix_sharding(name)
        };
        return spec(family, TensorGroup::Mtp, sharding);
    }
    if rest.contains("norm") {
        return spec(
            TensorFamily::MtpOtherNorms,
            TensorGroup::Mtp,
            Sharding::Replicated,
        );
    }
    unknown()
}

fn classify_vision(name: &str) -> TensorSpec {
    let unknown = || {
        spec(
            TensorFamily::Unknown,
            TensorGroup::Vision,
            Sharding::Replicated,
        )
    };
    if name.starts_with("vision_encoder.patch_conv.") || name.starts_with("vision_encoder.ln_pre.")
    {
        return spec(
            TensorFamily::VisionPatchConvLnPre,
            TensorGroup::Vision,
            Sharding::Replicated,
        );
    }
    if name.starts_with("patch_merger.") || name == "pre_mm_projector_norm.weight" {
        return spec(
            TensorFamily::VisionPatchMerger,
            TensorGroup::Vision,
            Sharding::Replicated,
        );
    }
    if name.starts_with("vision_language_adapter.") {
        return spec(
            TensorFamily::VisionAdapters,
            TensorGroup::Vision,
            Sharding::Replicated,
        );
    }
    if name.contains(".attention.") {
        return spec(
            TensorFamily::VisionAttention,
            TensorGroup::Vision,
            matrix_sharding(name),
        );
    }
    if name.contains(".feed_forward.") {
        let sharding = if name.contains(".w2.") {
            Sharding::Cols
        } else {
            Sharding::Rows
        };
        return spec(TensorFamily::VisionFfn, TensorGroup::Vision, sharding);
    }
    if name.contains("norm") {
        return spec(
            TensorFamily::VisionNorms,
            TensorGroup::Vision,
            Sharding::Replicated,
        );
    }
    unknown()
}

pub fn fp8_scale_mode(family: TensorFamily, profile: PrecisionProfile) -> Fp8ScaleMode {
    let s1 = matches!(
        family,
        TensorFamily::GdpWq
            | TensorFamily::GdpWk
            | TensorFamily::GdpWv
            | TensorFamily::GdpWoGate
            | TensorFamily::GdpWo
            | TensorFamily::SparseWq
            | TensorFamily::SparseWk
            | TensorFamily::SparseWv
            | TensorFamily::SparseWo
            | TensorFamily::DenseFfn
            | TensorFamily::SharedExperts
    );
    let smart_s2 = matches!(
        family,
        TensorFamily::LatentProjections
            | TensorFamily::MtpInputLinear
            | TensorFamily::MtpSparseWqWo
            | TensorFamily::MtpSparseWkWv
            | TensorFamily::MtpSharedExperts
            | TensorFamily::MtpLatentProjections
    );
    let tier_a2 = matches!(
        family,
        TensorFamily::GdpWq
            | TensorFamily::GdpWk
            | TensorFamily::GdpWv
            | TensorFamily::GdpWoGate
            | TensorFamily::GdpWo
            | TensorFamily::DenseFfn
            | TensorFamily::SharedExperts
    );
    let tier_b = tier_a2
        || matches!(
            family,
            TensorFamily::SparseWq
                | TensorFamily::SparseWk
                | TensorFamily::SparseWv
                | TensorFamily::SparseWo
                | TensorFamily::LatentProjections
        );
    match profile {
        PrecisionProfile::Baseline => Fp8ScaleMode::None,
        PrecisionProfile::S1 => {
            if s1 {
                Fp8ScaleMode::Row
            } else {
                Fp8ScaleMode::None
            }
        }
        PrecisionProfile::SmartS2 => {
            if s1 || smart_s2 {
                Fp8ScaleMode::Row
            } else {
                Fp8ScaleMode::None
            }
        }
        PrecisionProfile::SmartS2Fp8LmHead => {
            if s1 || smart_s2 || family == TensorFamily::LmHead {
                Fp8ScaleMode::Row
            } else {
                Fp8ScaleMode::None
            }
        }
        PrecisionProfile::TierB => {
            if tier_b {
                Fp8ScaleMode::Block128x128
            } else if family == TensorFamily::LmHead {
                Fp8ScaleMode::Block32K
            } else {
                Fp8ScaleMode::None
            }
        }
        PrecisionProfile::TierA2 => {
            if tier_a2 {
                Fp8ScaleMode::Block128x128
            } else {
                Fp8ScaleMode::None
            }
        }
    }
}

pub fn target_dtype(family: TensorFamily, profile: PrecisionProfile) -> TargetDtype {
    if fp8_scale_mode(family, profile) != Fp8ScaleMode::None {
        TargetDtype::Fp8E4M3
    } else {
        family.default_dtype()
    }
}

#[derive(Debug, Default, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConversionMetrics {
    pub max_abs: f64,
    pub relative_l2: f64,
    pub values: u64,
}

#[derive(Debug, Default, Clone)]
pub struct ConversionAccumulator {
    max_abs: f64,
    squared_error: f64,
    squared_reference: f64,
    values: u64,
}

impl ConversionAccumulator {
    pub fn observe(&mut self, reference: &[f32], converted: &[f32]) {
        assert_eq!(reference.len(), converted.len());
        for (expected, actual) in reference.iter().zip(converted) {
            let error = f64::from(*expected) - f64::from(*actual);
            self.max_abs = self.max_abs.max(error.abs());
            self.squared_error += error * error;
            let expected = f64::from(*expected);
            self.squared_reference += expected * expected;
            self.values += 1;
        }
    }

    pub fn merge(&mut self, other: &Self) {
        self.max_abs = self.max_abs.max(other.max_abs);
        self.squared_error += other.squared_error;
        self.squared_reference += other.squared_reference;
        self.values += other.values;
    }

    pub fn finish(&self) -> ConversionMetrics {
        let relative_l2 = if self.squared_reference > 0.0 {
            (self.squared_error / self.squared_reference).sqrt()
        } else if self.squared_error > 0.0 {
            f64::INFINITY
        } else {
            0.0
        };
        ConversionMetrics {
            max_abs: self.max_abs,
            relative_l2,
            values: self.values,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum KvDtype {
    Fp8E4M3,
    Bf16,
}

impl KvDtype {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Fp8E4M3 => "fp8",
            Self::Bf16 => "bf16",
        }
    }
}

impl std::str::FromStr for KvDtype {
    type Err = anyhow::Error;

    fn from_str(value: &str) -> anyhow::Result<Self> {
        match value {
            "fp8" => Ok(Self::Fp8E4M3),
            "bf16" => Ok(Self::Bf16),
            _ => anyhow::bail!("expected fp8 or bf16 for KV precision"),
        }
    }
}
