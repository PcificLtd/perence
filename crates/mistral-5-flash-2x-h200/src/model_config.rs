use std::str::FromStr;

use anyhow::{Result, anyhow, bail, ensure};
use serde::{Deserialize, Serialize};

pub use crate::mxfp4::{Fp8ScaleMode, KvDtype, TensorFamily};
use crate::mxfp4::{TargetDtype, fp8_scale_mode, target_dtype};

pub const MODEL_ID: &str = "mistralai/NemoChonk-Flash-422B-A24B-Preview";

pub const NUM_SUBLAYERS: usize = 92;
pub const NUM_BLOCKS: usize = 56;
pub const NUM_MIXERS: usize = 52;
pub const NUM_GDP_LAYERS: usize = 40;
pub const NUM_SPARSE_MQA_LAYERS: usize = 12;
pub const SPARSE_MQA_SUBLAYER_INDICES: [usize; NUM_SPARSE_MQA_LAYERS] =
    [5, 12, 19, 26, 33, 40, 47, 56, 63, 70, 77, 84];
pub const NUM_MOE_LAYERS: usize = 36;
pub const NUM_DENSE_FFN_LAYERS: usize = 4;
pub const NUM_NO_FFN_BLOCKS: usize = 16;
pub const HIDDEN: usize = 5_632;
pub const DENSE_INTER: usize = 22_528;
pub const VOCAB: usize = 262_144;
pub const MAX_POS: usize = 1_048_576;
pub const NUM_WIDE_RESIDUAL_STREAMS: usize = 3;
pub const WIDE_RESIDUAL_RETENTION_MAX_FORGET: f32 = 0.1;
pub const NUM_Q_HEADS: usize = 32;
pub const NUM_KV_HEADS: usize = 1;
pub const HEAD_DIM: usize = 256;
pub const SPARSE_TOPK: usize = 2_048;
pub const INDEXER_HEADS: usize = 8;
pub const INDEXER_DIM: usize = 128;
pub const GDP_QK_HEADS: usize = 40;
pub const GDP_V_HEADS: usize = 40;
pub const GDP_QK_DIM: usize = 128;
pub const GDP_V_DIM: usize = 64;
pub const GDP_CONV_KERNEL: usize = 4;
pub const GDP_HOUSEHOLDER_RANK: usize = 3;
pub const GDP_DECAY_LOWER_BOUND: f32 = -20.0;
pub const NUM_ROUTED_EXPERTS: usize = 512;
pub const MOE_TOP_K: usize = 10;
pub const MOE_LATENT: usize = 1_536;
pub const MOE_INTER: usize = 7_168;
pub const ROUTED_SCALE: f32 = 3.16;
pub const SQ_RELU_CLAMP: f32 = 16.0;
pub const MTP_DEPTH: u8 = 3;
pub const MAX_MTP_DEPTH: u8 = 5;
pub const MAX_VERIFY_TOKENS: u8 = 6;
pub const VISION_LAYERS: usize = 30;
pub const VISION_HIDDEN: usize = 2_048;
pub const VISION_HEADS: usize = 16;
pub const VISION_HEAD_DIM: usize = 128;
pub const VISION_INTER: usize = 6_144;
pub const VISION_PATCH: usize = 14;
pub const VISION_MAX_SIZE: usize = 1_540;
pub const VISION_MERGE: usize = 2;
pub const PAGE_TOKENS: u64 = 64;
pub const MAX_SLOTS: u64 = 128;
pub const DEFAULT_MAX_VIRTUAL_SLOTS: u64 = 256;

pub const TOTAL_TENSORS: u64 = 77_432;
pub const TOTAL_PAYLOAD_BYTES: u64 = 258_257_436_246;
pub const H200_VRAM_BYTES: u64 = 141_000_000_000;
pub const DEFAULT_WORKSPACE_BYTES: u64 = 256 * 1024 * 1024;
pub const STOCK_WORKSPACE_BYTES_AT_MAX: u64 = 2_214_592_512;
pub const DEFAULT_RUNTIME_RESERVE_BYTES: u64 = 8 * 1024 * 1024 * 1024;

const WORKSPACE_FACTOR_SWITCH: u64 = 262_144;
const WORKSPACE_BYTES_PER_TOKEN_FACTOR: u64 = 1_056;
const FP8_ATTENTION_ROW_BYTES: u64 = 528;
const BF16_ATTENTION_ROW_BYTES: u64 = 1_024;
const INDEXER_ROW_BYTES: u64 = 132;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TensorGroup {
    #[serde(rename = "Core")]
    Core,
    #[serde(rename = "Mtp")]
    Mtp,
    #[serde(rename = "Vision")]
    Vision,
}

impl TensorGroup {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Core => "Core",
            Self::Mtp => "Mtp",
            Self::Vision => "Vision",
        }
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PrecisionProfile {
    #[serde(rename = "baseline")]
    Baseline,
    #[serde(rename = "s1")]
    S1,
    #[serde(rename = "smart-s2")]
    SmartS2,
    #[serde(rename = "smart-s2-fp8-lmhead")]
    SmartS2Fp8LmHead,
    #[default]
    #[serde(rename = "tier-b")]
    TierB,
    #[serde(rename = "tier-a2")]
    TierA2,
}

impl PrecisionProfile {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Baseline => "baseline",
            Self::S1 => "s1",
            Self::SmartS2 => "smart-s2",
            Self::SmartS2Fp8LmHead => "smart-s2-fp8-lmhead",
            Self::TierB => "tier-b",
            Self::TierA2 => "tier-a2",
        }
    }
}

impl FromStr for PrecisionProfile {
    type Err = anyhow::Error;

    fn from_str(value: &str) -> Result<Self> {
        match value {
            "baseline" => Ok(Self::Baseline),
            "s1" => Ok(Self::S1),
            "smart-s2" => Ok(Self::SmartS2),
            "smart-s2-fp8-lmhead" => Ok(Self::SmartS2Fp8LmHead),
            "tier-b" => Ok(Self::TierB),
            "tier-a2" => Ok(Self::TierA2),
            _ => Err(anyhow!("unknown precision profile: {value}")),
        }
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ParallelMode {
    #[default]
    #[serde(rename = "tp2")]
    Tp2,
    #[serde(rename = "dcp2")]
    Dcp2,
}

impl ParallelMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Tp2 => "tp2",
            Self::Dcp2 => "dcp2",
        }
    }

    const fn token_divisor(self) -> u64 {
        match self {
            Self::Tp2 => 1,
            Self::Dcp2 => 2,
        }
    }
}

impl FromStr for ParallelMode {
    type Err = anyhow::Error;

    fn from_str(value: &str) -> Result<Self> {
        match value {
            "tp2" => Ok(Self::Tp2),
            "dcp2" => Ok(Self::Dcp2),
            _ => Err(anyhow!("unknown parallel mode: {value}")),
        }
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DraftKvPrecision {
    #[default]
    Fp8,
    Bf16,
}

impl DraftKvPrecision {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Fp8 => "fp8",
            Self::Bf16 => "bf16",
        }
    }
}

impl FromStr for DraftKvPrecision {
    type Err = anyhow::Error;

    fn from_str(value: &str) -> Result<Self> {
        match value {
            "fp8" => Ok(Self::Fp8),
            "bf16" => Ok(Self::Bf16),
            _ => Err(anyhow!("unknown draft KV precision: {value}")),
        }
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum VisionPlacement {
    #[default]
    Resident,
    OffloadHost,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FamilyPlacement {
    Sharded,
    Replicated,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FamilyAccounting {
    pub family: TensorFamily,
    pub group: TensorGroup,
    pub tensors: u64,
    pub bytes: u64,
    pub placement: FamilyPlacement,
}

const fn row(
    family: TensorFamily,
    group: TensorGroup,
    tensors: u64,
    bytes: u64,
    placement: FamilyPlacement,
) -> FamilyAccounting {
    FamilyAccounting {
        family,
        group,
        tensors,
        bytes,
        placement,
    }
}

use FamilyPlacement::{Replicated as R, Sharded as S};
use TensorFamily as F;
use TensorGroup::{Core, Mtp, Vision};

pub const FAMILY_ACCOUNTING: [FamilyAccounting; 47] = [
    row(F::TokenEmbedding, Core, 1, 2_952_790_016, S),
    row(F::LmHead, Core, 1, 2_952_790_016, S),
    row(F::GdpWq, Core, 40, 2_306_867_200, S),
    row(F::GdpWk, Core, 40, 6_920_601_600, S),
    row(F::GdpWv, Core, 40, 3_460_300_800, S),
    row(F::GdpWoGate, Core, 40, 1_153_433_600, S),
    row(F::GdpWo, Core, 40, 1_153_433_600, S),
    row(F::GdpDecayBeta, Core, 80, 72_089_600, S),
    row(F::GdpConv1d, Core, 120, 9_011_200, S),
    row(F::GdpALogDtBias, Core, 80, 6_400, S),
    row(F::GdpONorm, Core, 40, 204_800, S),
    row(F::SparseWq, Core, 12, 1_107_296_256, S),
    row(F::SparseWk, Core, 12, 34_603_008, R),
    row(F::SparseWv, Core, 12, 34_603_008, R),
    row(F::SparseWo, Core, 12, 1_107_296_256, S),
    row(F::IndexerNorms, Core, 48, 276_480, R),
    row(F::IndexerWqB, Core, 12, 138_412_032, R),
    row(F::IndexerWkWeightsProj, Core, 24, 18_382_848, R),
    row(F::DenseFfn, Core, 8, 2_030_043_136, S),
    row(F::SharedExperts, Core, 72, 5_813_305_344, S),
    row(F::MainRoutedValues, Core, 36_864, 202_937_204_736, S),
    row(F::MainRoutedScales, Core, 36_864, 12_683_575_296, S),
    row(F::RouterGate, Core, 36, 207_618_048, R),
    row(F::RouterBias, Core, 36, 73_728, R),
    row(F::LatentProjections, Core, 72, 1_245_708_288, R),
    row(F::RoutedNormShortcut, Core, 108, 516_312, R),
    row(F::MainNormsWideResidual, Core, 370, 1_049_214, R),
    row(F::VisionPatchConvLnPre, Vision, 2, 2_412_544, R),
    row(F::VisionAttention, Vision, 120, 1_006_632_960, S),
    row(F::VisionFfn, Vision, 90, 2_264_924_160, S),
    row(F::VisionNorms, Vision, 60, 245_760, R),
    row(F::VisionPatchMerger, Vision, 2, 33_558_528, R),
    row(F::VisionAdapters, Vision, 2, 86_507_520, R),
    row(F::MtpInputLinear, Mtp, 1, 126_877_696, S),
    row(F::MtpSparseWqWo, Mtp, 2, 184_549_376, S),
    row(F::MtpSparseWkWv, Mtp, 2, 5_767_168, R),
    row(F::MtpIndexerNorms, Mtp, 4, 23_040, R),
    row(F::MtpIndexerWqB, Mtp, 1, 11_534_336, R),
    row(F::MtpIndexerWkWeightsProj, Mtp, 2, 1_531_904, R),
    row(F::MtpSharedExperts, Mtp, 2, 161_480_704, S),
    row(F::MtpRouterGate, Mtp, 1, 5_767_168, R),
    row(F::MtpRouterBias, Mtp, 1, 2_048, R),
    row(F::MtpLatentProjections, Mtp, 2, 34_603_008, R),
    row(F::MtpRoutedNorm, Mtp, 1, 3_072, R),
    row(F::MtpOtherNorms, Mtp, 5, 56_320, R),
    row(F::MtpRoutedValues, Mtp, 1_024, 5_637_144_576, S),
    row(F::MtpRoutedScales, Mtp, 1_024, 352_321_536, S),
];

pub fn family_bytes(family: TensorFamily) -> u64 {
    FAMILY_ACCOUNTING
        .iter()
        .find(|row| row.family == family)
        .map_or(0, |row| row.bytes)
}

pub fn group_bytes(group: TensorGroup) -> u64 {
    FAMILY_ACCOUNTING
        .iter()
        .filter(|row| row.group == group)
        .map(|row| row.bytes)
        .sum()
}

fn converts_to_fp8(family: TensorFamily, profile: PrecisionProfile) -> bool {
    family.default_dtype() == TargetDtype::Bf16
        && target_dtype(family, profile) == TargetDtype::Fp8E4M3
}

const fn fp8_scale_bytes_per_rank(family: TensorFamily, mode: Fp8ScaleMode) -> u64 {
    match mode {
        Fp8ScaleMode::None => 0,
        Fp8ScaleMode::Row => match family {
            F::LmHead => 524_288,
            F::GdpWq => 409_600,
            F::GdpWk => 1_228_800,
            F::GdpWv => 614_400,
            F::GdpWoGate => 204_800,
            F::GdpWo => 901_120,
            F::SparseWq => 196_608,
            F::SparseWk => 12_288,
            F::SparseWv => 12_288,
            F::SparseWo => 270_336,
            F::DenseFfn => 270_336,
            F::SharedExperts => 1_327_104,
            F::LatentProjections => 1_032_192,
            F::MtpInputLinear => 22_528,
            F::MtpSparseWqWo => 38_912,
            F::MtpSparseWkWv => 2_048,
            F::MtpSharedExperts => 36_864,
            F::MtpLatentProjections => 28_672,
            _ => 0,
        },
        Fp8ScaleMode::Block128x128 => match family {
            F::GdpWq => 140_800,
            F::GdpWk => 422_400,
            F::GdpWv => 211_200,
            F::GdpWoGate => 70_400,
            F::GdpWo => 70_400,
            F::SparseWq => 67_584,
            F::SparseWk => 4_224,
            F::SparseWv => 4_224,
            F::SparseWo => 67_584,
            F::DenseFfn => 123_904,
            F::SharedExperts => 354_816,
            F::LatentProjections => 152_064,
            _ => 0,
        },
        Fp8ScaleMode::Block32K => match family {
            F::LmHead => 92_274_688,
            _ => 0,
        },
    }
}

pub fn weight_lower_bound_bytes_per_rank(profile: PrecisionProfile) -> u64 {
    let twice_bytes = FAMILY_ACCOUNTING.iter().fold(0i128, |total, row| {
        let rank_multiplier = match row.placement {
            FamilyPlacement::Sharded => 1,
            FamilyPlacement::Replicated => 2,
        };
        let resident_bytes = if converts_to_fp8(row.family, profile) {
            i128::from(row.bytes / 2) * rank_multiplier
                + i128::from(fp8_scale_bytes_per_rank(
                    row.family,
                    fp8_scale_mode(row.family, profile),
                )) * 2
        } else {
            i128::from(row.bytes) * rank_multiplier
        };
        total + resident_bytes
    });
    u64::try_from(twice_bytes / 2).expect("canonical weight lower bound fits u64")
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelParams {
    pub routed_scale: f32,
    pub sq_relu_clamp: f32,
    pub wide_residual_retention_max_forget: f32,
    pub vision_placeholder_token: u32,
    pub mtp_special_tokens: Vec<u32>,
}

impl Default for ModelParams {
    fn default() -> Self {
        Self {
            routed_scale: ROUTED_SCALE,
            sq_relu_clamp: SQ_RELU_CLAMP,
            wide_residual_retention_max_forget: WIDE_RESIDUAL_RETENTION_MAX_FORGET,
            vision_placeholder_token: 0,
            mtp_special_tokens: Vec::new(),
        }
    }
}

impl ModelParams {
    pub fn from_params_json(bytes: &[u8]) -> Result<Self> {
        let value: serde_json::Value =
            serde_json::from_slice(bytes).map_err(|error| anyhow!("parse params.json: {error}"))?;
        let obj = value
            .as_object()
            .ok_or_else(|| anyhow!("params.json root must be an object"))?;
        let mut params = Self::default();
        if let Some(v) = obj
            .get("routed_scale")
            .or_else(|| obj.get("routed_scaling_factor"))
        {
            let parsed =
                v.as_f64()
                    .ok_or_else(|| anyhow!("routed_scale must be numeric"))? as f32;
            ensure!(parsed.is_finite() && parsed > 0.0, "invalid routed_scale");
            params.routed_scale = parsed;
        }
        if let Some(v) = obj.get("sq_relu_clamp").or_else(|| obj.get("swiglu_limit")) {
            let parsed = v
                .as_f64()
                .ok_or_else(|| anyhow!("sq_relu_clamp must be numeric"))?
                as f32;
            ensure!(parsed.is_finite() && parsed > 0.0, "invalid sq_relu_clamp");
            params.sq_relu_clamp = parsed;
        }
        if let Some(v) = obj
            .get("wide_residual_retention_max_forget")
            .or_else(|| obj.get("mhc_max_forget"))
        {
            let parsed = v
                .as_f64()
                .ok_or_else(|| anyhow!("wide_residual_retention_max_forget must be numeric"))?
                as f32;
            ensure!(
                parsed.is_finite() && (0.0..=1.0).contains(&parsed),
                "invalid wide_residual_retention_max_forget"
            );
            params.wide_residual_retention_max_forget = parsed;
        }
        if let Some(v) = obj
            .get("vision_placeholder_token")
            .or_else(|| obj.get("image_token_id"))
        {
            let parsed = v
                .as_u64()
                .ok_or_else(|| anyhow!("vision_placeholder_token must be an integer"))?;
            params.vision_placeholder_token = u32::try_from(parsed)?;
        }
        if let Some(v) = obj.get("mtp_special_tokens") {
            let items = v
                .as_array()
                .ok_or_else(|| anyhow!("mtp_special_tokens must be an array"))?;
            params.mtp_special_tokens = items
                .iter()
                .map(|item| {
                    let parsed = item
                        .as_u64()
                        .ok_or_else(|| anyhow!("mtp_special_tokens entries must be integers"))?;
                    u32::try_from(parsed).map_err(Into::into)
                })
                .collect::<Result<Vec<_>>>()?;
        }
        Ok(params)
    }

    pub fn from_file(path: impl AsRef<std::path::Path>) -> Result<Self> {
        let bytes = std::fs::read(path.as_ref())?;
        Self::from_params_json(&bytes)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlotBudget {
    pub max_hbm_resident_slots: u64,
    pub max_virtual_slots: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VramBudget {
    precision_profile: PrecisionProfile,
    parallel_mode: ParallelMode,
    kv_dtype: KvDtype,
    draft_kv_precision: DraftKvPrecision,
    runtime_reserve_bytes: u64,
    slots: SlotBudget,
}

impl VramBudget {
    pub fn new(precision_profile: PrecisionProfile, parallel_mode: ParallelMode) -> Self {
        Self {
            precision_profile,
            parallel_mode,
            kv_dtype: KvDtype::Fp8E4M3,
            draft_kv_precision: DraftKvPrecision::Fp8,
            runtime_reserve_bytes: DEFAULT_RUNTIME_RESERVE_BYTES,
            slots: SlotBudget {
                max_hbm_resident_slots: MAX_SLOTS,
                max_virtual_slots: DEFAULT_MAX_VIRTUAL_SLOTS,
            },
        }
    }

    pub fn with_kv_dtype(mut self, dtype: KvDtype) -> Self {
        self.kv_dtype = dtype;
        self
    }

    pub fn with_draft_kv_precision(mut self, precision: DraftKvPrecision) -> Self {
        self.draft_kv_precision = precision;
        self
    }

    pub fn with_runtime_reserve_bytes(mut self, bytes: u64) -> Self {
        self.runtime_reserve_bytes = bytes;
        self
    }

    pub fn with_slot_limits(mut self, resident: u64, virtual_slots: u64) -> Result<Self> {
        ensure!(
            resident <= virtual_slots,
            "resident slots exceed virtual slots"
        );
        self.slots = SlotBudget {
            max_hbm_resident_slots: resident,
            max_virtual_slots: virtual_slots,
        };
        Ok(self)
    }

    pub const fn slot_budget(&self) -> SlotBudget {
        self.slots
    }

    pub fn main_attention_bytes_per_token(&self) -> u64 {
        let row_bytes = match self.kv_dtype {
            KvDtype::Fp8E4M3 => FP8_ATTENTION_ROW_BYTES,
            KvDtype::Bf16 => BF16_ATTENTION_ROW_BYTES,
        };
        NUM_SPARSE_MQA_LAYERS as u64 * row_bytes / self.parallel_mode.token_divisor()
    }

    pub fn main_indexer_bytes_per_token(&self) -> u64 {
        NUM_SPARSE_MQA_LAYERS as u64 * INDEXER_ROW_BYTES / self.parallel_mode.token_divisor()
    }

    pub fn main_bytes_per_token(&self) -> u64 {
        self.main_attention_bytes_per_token() + self.main_indexer_bytes_per_token()
    }

    pub fn draft_attention_bytes_per_token(&self) -> u64 {
        let row_bytes = match self.draft_kv_precision {
            DraftKvPrecision::Fp8 => FP8_ATTENTION_ROW_BYTES,
            DraftKvPrecision::Bf16 => BF16_ATTENTION_ROW_BYTES,
        };
        row_bytes / self.parallel_mode.token_divisor()
    }

    pub fn draft_indexer_bytes_per_token(&self) -> u64 {
        INDEXER_ROW_BYTES / self.parallel_mode.token_divisor()
    }

    pub fn draft_bytes_per_token(&self) -> u64 {
        self.draft_attention_bytes_per_token() + self.draft_indexer_bytes_per_token()
    }

    pub fn total_bytes_per_token(&self) -> u64 {
        self.main_bytes_per_token() + self.draft_bytes_per_token()
    }

    pub fn token_page_bytes(&self) -> u64 {
        self.total_bytes_per_token() * PAGE_TOKENS
    }

    pub fn gdp_recurrent_bytes_per_slot(&self) -> u64 {
        NUM_GDP_LAYERS as u64 * (GDP_QK_HEADS as u64 / 2) * GDP_V_DIM as u64 * GDP_QK_DIM as u64 * 4
    }

    pub fn gdp_conv_bytes_per_slot(&self, mtp_depth: u8) -> Result<u64> {
        validate_mtp_depth(mtp_depth)?;
        let conv_channels = GDP_QK_HEADS as u64 * GDP_QK_DIM as u64
            + GDP_HOUSEHOLDER_RANK as u64
                * (GDP_QK_HEADS as u64 * GDP_QK_DIM as u64 + GDP_V_HEADS as u64 * GDP_V_DIM as u64);
        let conv_len = GDP_CONV_KERNEL as u64 - 1 + u64::from(mtp_depth);
        to_u64(NUM_GDP_LAYERS as i128 * (i128::from(conv_channels) / 2) * i128::from(conv_len) * 2)
    }

    pub fn gdp_slot_bytes(&self, mtp_depth: u8) -> Result<u64> {
        Ok(self.gdp_recurrent_bytes_per_slot() + self.gdp_conv_bytes_per_slot(mtp_depth)?)
    }

    pub fn max_verify_tokens(&self, mtp_depth: u8) -> Result<u8> {
        validate_mtp_depth(mtp_depth)?;
        Ok(mtp_depth + 1)
    }

    pub fn resident_gdp_state_bytes(&self, slots: u64, mtp_depth: u8) -> Result<u64> {
        to_u64(i128::from(slots) * i128::from(self.gdp_slot_bytes(mtp_depth)?))
    }

    pub fn mtp_rollback_scratch_bytes(&self, slots: u64, mtp_depth: u8) -> Result<u64> {
        to_u64(
            i128::from(slots) * i128::from(mtp_depth) * i128::from(self.gdp_slot_bytes(mtp_depth)?),
        )
    }

    pub fn paused_host_state_bytes(
        &self,
        virtual_slots: u64,
        resident_slots: u64,
        mtp_depth: u8,
    ) -> Result<u64> {
        ensure!(
            resident_slots <= virtual_slots,
            "resident slots exceed virtual slots"
        );
        self.resident_gdp_state_bytes(virtual_slots - resident_slots, mtp_depth)
    }

    pub fn bytes_per_token_at_depth(&self, mtp_depth: u8) -> Result<u64> {
        validate_mtp_depth(mtp_depth)?;
        Ok(self.main_bytes_per_token()
            + if mtp_depth == 0 {
                0
            } else {
                self.draft_bytes_per_token()
            })
    }

    pub fn active_sequence_bytes(&self, context_tokens: u64, mtp_depth: u8) -> Result<u64> {
        let token_bytes =
            i128::from(context_tokens) * i128::from(self.bytes_per_token_at_depth(mtp_depth)?);
        to_u64(token_bytes + i128::from(self.gdp_slot_bytes(mtp_depth)?))
    }

    pub fn weight_bytes_per_rank(&self) -> u64 {
        weight_lower_bound_bytes_per_rank(self.precision_profile)
    }

    fn available_bytes(&self) -> i128 {
        i128::from(H200_VRAM_BYTES)
            - i128::from(self.weight_bytes_per_rank())
            - i128::from(self.runtime_reserve_bytes)
    }

    pub fn max_context_with_stock_workspace(&self, mtp_depth: u8) -> Result<u64> {
        let available = self.available_bytes() - i128::from(self.gdp_slot_bytes(mtp_depth)?);
        if available <= 0 {
            return Ok(0);
        }
        let rate = i128::from(self.bytes_per_token_at_depth(mtp_depth)?);
        let low_rate = rate + 5 * i128::from(WORKSPACE_BYTES_PER_TOKEN_FACTOR);
        let high_rate = rate + 2 * i128::from(WORKSPACE_BYTES_PER_TOKEN_FACTOR);
        let high_context = available / high_rate;
        if high_context > i128::from(WORKSPACE_FACTOR_SWITCH) {
            return to_u64(high_context.min(i128::from(MAX_POS as u64)));
        }
        let low_context = (available / low_rate).min(i128::from(WORKSPACE_FACTOR_SWITCH));
        to_u64(low_context)
    }

    pub fn max_concurrency_with_stock_workspace(
        &self,
        context_tokens: u64,
        mtp_depth: u8,
    ) -> Result<u64> {
        let workspace = stock_workspace_bytes_checked(context_tokens)?;
        self.max_concurrency_with_fixed_workspace(context_tokens, workspace, mtp_depth)
    }

    pub fn max_concurrency_with_fixed_workspace(
        &self,
        context_tokens: u64,
        workspace_bytes: u64,
        mtp_depth: u8,
    ) -> Result<u64> {
        ensure!(context_tokens > 0, "context length must be nonzero");
        ensure!(
            context_tokens <= MAX_POS as u64,
            "context length exceeds MAX_POS"
        );
        let numerator = self.available_bytes() - i128::from(workspace_bytes);
        if numerator <= 0 {
            return Ok(0);
        }
        let sequence_bytes = i128::from(context_tokens)
            * i128::from(self.bytes_per_token_at_depth(mtp_depth)?)
            + i128::from(self.gdp_slot_bytes(mtp_depth)?);
        let memory_limit = numerator / sequence_bytes;
        let limit = memory_limit.min(i128::from(self.slots.max_hbm_resident_slots));
        to_u64(limit)
    }
}

fn validate_mtp_depth(mtp_depth: u8) -> Result<()> {
    ensure!(
        mtp_depth <= MAX_MTP_DEPTH,
        "MTP depth {mtp_depth} exceeds maximum {MAX_MTP_DEPTH}"
    );
    Ok(())
}

fn to_u64(value: i128) -> Result<u64> {
    if value < 0 {
        bail!("byte count cannot be negative");
    }
    u64::try_from(value).map_err(|_| anyhow!("byte count exceeds u64"))
}

fn stock_workspace_bytes_checked(context_tokens: u64) -> Result<u64> {
    let factor = if context_tokens <= WORKSPACE_FACTOR_SWITCH {
        5
    } else {
        2
    };
    to_u64(i128::from(context_tokens) * factor * i128::from(WORKSPACE_BYTES_PER_TOKEN_FACTOR))
}

pub fn stock_workspace_bytes(context_tokens: u64) -> u64 {
    stock_workspace_bytes_checked(context_tokens).expect("stock workspace byte count fits u64")
}
