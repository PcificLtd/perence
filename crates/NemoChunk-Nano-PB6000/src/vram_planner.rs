use crate::model_config::NUM_DENSE_FFN_BLOCKS;
use crate::model_config::{
    DENSE_FFN_HIDDEN_DIM, DSA_HEAD_DIM, DSA_INDEXER_HEAD_DIM, DSA_N_KV_HEADS, GDP_CONV_KERNEL,
    GDP_N_QK_HEADS, GDP_N_V_HEADS, GDP_QK_HEAD_DIM, GDP_V_HEAD_DIM, HIDDEN_SIZE, KvCacheDType,
    MAX_POSITION_EMBEDDINGS, MOE_EXPERT_HIDDEN_DIM, MOE_EXPERT_LATENT_DIM, MOE_TOP_K,
    NUM_DSA_BLOCKS, NUM_GDP_BLOCKS, NUM_MOE_BLOCKS, VOCAB_SIZE,
};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::{PRO6000_RATED_BW_GBS, PRO6000_SUSTAINED_ECC_BW_GBS};

pub const MIN_CONTEXT_TOKENS: usize = 4_096;
pub const MAX_CONTEXT_TOKENS: usize = MAX_POSITION_EMBEDDINGS;
pub const MAX_CONCURRENT_SLOTS: usize = 64;
pub const KV_PAGE_SIZE_TOKENS: usize = 64;
pub const ELASTIC_VMM_GRANULARITY_BYTES: usize = 2 * 1024 * 1024;
pub const MIN_VRAM_HEADROOM_BYTES: usize = 2 * 1024 * 1024 * 1024;
pub const MTP_SLOT_STATE_BYTES: usize = 4 * 1024 * 1024;
pub const VISION_SCRATCH_BYTES: usize = 512 * 1024 * 1024;
pub const DSA_SCORE_SCRATCH_MAX_BYTES: usize = 3 * 1024 * 1024 * 1024;

#[inline]
fn align_up(value: usize, align: usize) -> usize {
    value.div_ceil(align) * align
}

pub const fn gdp_state_bytes_per_slot() -> usize {

    let state_mat_per_layer = GDP_N_QK_HEADS * GDP_QK_HEAD_DIM * GDP_V_HEAD_DIM * 4;
    let conv_channels =
        GDP_N_QK_HEADS * GDP_QK_HEAD_DIM + GDP_N_QK_HEADS * 3 * GDP_QK_HEAD_DIM + GDP_N_V_HEADS * 3 * GDP_V_HEAD_DIM;
    let conv_ring_per_layer = (GDP_CONV_KERNEL - 1) * conv_channels * 2;
    NUM_GDP_BLOCKS * (state_mat_per_layer + conv_ring_per_layer)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ContextPreset {
    Ctx128K,
    Ctx256K,
    Ctx512K,
    Ctx1M,
}

impl ContextPreset {
    pub const fn tokens(self) -> usize {
        match self {
            Self::Ctx128K => 131_072,
            Self::Ctx256K => 262_144,
            Self::Ctx512K => 524_288,
            Self::Ctx1M => 1_048_576,
        }
    }

    pub fn parse_str(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "128k" | "131072" => Some(Self::Ctx128K),
            "256k" | "262144" => Some(Self::Ctx256K),
            "512k" | "524288" => Some(Self::Ctx512K),
            "1m" | "1024k" | "1048576" => Some(Self::Ctx1M),
            _ => None,
        }
    }
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum VramPlanError {
    #[error("unsupported context length {0}: must be in 4096..=1048576")]
    UnsupportedContext(usize),
    #[error("unsupported concurrent slot count {0}: must be in 1..=64")]
    UnsupportedSlots(usize),
    #[error(
        "insufficient VRAM: need {required_bytes} bytes (weights={weights_bytes}) in {total_vram_bytes}"
    )]
    InsufficientVram {
        total_vram_bytes: usize,
        weights_bytes: usize,
        required_bytes: usize,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Pro6000VramRequest {
    pub total_vram_bytes: usize,
    pub model_weights_bytes: usize,
    pub max_seq_len: usize,
    pub max_concurrent_slots: usize,
    pub kv_dtype: KvCacheDType,
    pub enable_mtp: bool,
    pub enable_vision: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Pro6000VramPlan {
    pub max_seq_len: usize,
    pub kv_dtype: KvCacheDType,
    pub unified_paged_kv_only: bool,
    pub duplicate_single_stream_kv_bytes: usize,
    pub max_concurrent_slots: usize,
    pub kv_pages: usize,
    pub kv_pool_bytes: usize,
    pub dsa_covered_tokens: usize,
    pub dsa_indexer_bytes: usize,
    pub dsa_score_scratch_bytes: usize,
    pub gdp_state_pool_bytes: usize,
    pub mtp_pool_bytes: usize,
    pub vision_scratch_bytes: usize,
    pub headroom_bytes: usize,
    pub total_committed_bytes: usize,
    pub free_vram_bytes: usize,
    pub elastic_vmm_granularity_bytes: usize,
    pub elastic_vmm_initial_mapped_bytes: usize,
}

pub fn plan_pro6000_vram(req: Pro6000VramRequest) -> Result<Pro6000VramPlan, VramPlanError> {
    if !(MIN_CONTEXT_TOKENS..=MAX_CONTEXT_TOKENS).contains(&req.max_seq_len) {
        return Err(VramPlanError::UnsupportedContext(req.max_seq_len));
    }
    if req.max_concurrent_slots == 0 || req.max_concurrent_slots > MAX_CONCURRENT_SLOTS {
        return Err(VramPlanError::UnsupportedSlots(req.max_concurrent_slots));
    }

    let kv_pages = req.max_seq_len.div_ceil(KV_PAGE_SIZE_TOKENS);
    let raw_kv_bytes = kv_pages
        * KV_PAGE_SIZE_TOKENS
        * NUM_DSA_BLOCKS
        * DSA_N_KV_HEADS
        * req.kv_dtype.bytes_per_token_per_layer(DSA_HEAD_DIM);
    let kv_pool_bytes = align_up(raw_kv_bytes, ELASTIC_VMM_GRANULARITY_BYTES);

    let raw_indexer_bytes =
        NUM_DSA_BLOCKS * req.max_seq_len * (DSA_INDEXER_HEAD_DIM + std::mem::size_of::<f32>());
    let dsa_indexer_bytes = align_up(raw_indexer_bytes, ELASTIC_VMM_GRANULARITY_BYTES);

    let raw_scratch = (req.max_seq_len * NUM_DSA_BLOCKS * 4 * 8)
        .clamp(64 * 1024 * 1024, DSA_SCORE_SCRATCH_MAX_BYTES);
    let dsa_score_scratch_bytes = align_up(raw_scratch, ELASTIC_VMM_GRANULARITY_BYTES);

    let gdp_state_pool_bytes = align_up(
        req.max_concurrent_slots * gdp_state_bytes_per_slot(),
        ELASTIC_VMM_GRANULARITY_BYTES,
    );
    let mtp_pool_bytes = if req.enable_mtp {
        align_up(
            req.max_concurrent_slots * MTP_SLOT_STATE_BYTES,
            ELASTIC_VMM_GRANULARITY_BYTES,
        )
    } else {
        0
    };
    let vision_scratch_bytes = if req.enable_vision {
        VISION_SCRATCH_BYTES
    } else {
        0
    };
    let headroom_bytes = MIN_VRAM_HEADROOM_BYTES;

    let total_committed_bytes = req.model_weights_bytes
        + kv_pool_bytes
        + dsa_indexer_bytes
        + dsa_score_scratch_bytes
        + gdp_state_pool_bytes
        + mtp_pool_bytes
        + vision_scratch_bytes
        + headroom_bytes;

    if total_committed_bytes > req.total_vram_bytes {
        return Err(VramPlanError::InsufficientVram {
            total_vram_bytes: req.total_vram_bytes,
            weights_bytes: req.model_weights_bytes,
            required_bytes: total_committed_bytes,
        });
    }

    let initial_tokens = req.max_seq_len.min(16_384);
    let elastic_vmm_initial_mapped_bytes = align_up(
        initial_tokens
            * NUM_DSA_BLOCKS
            * (req.kv_dtype.bytes_per_token_per_layer(DSA_HEAD_DIM) + DSA_INDEXER_HEAD_DIM + 4),
        ELASTIC_VMM_GRANULARITY_BYTES,
    );

    Ok(Pro6000VramPlan {
        max_seq_len: req.max_seq_len,
        kv_dtype: req.kv_dtype,
        unified_paged_kv_only: true,
        duplicate_single_stream_kv_bytes: 0,
        max_concurrent_slots: req.max_concurrent_slots,
        kv_pages,
        kv_pool_bytes,
        dsa_covered_tokens: req.max_seq_len,
        dsa_indexer_bytes,
        dsa_score_scratch_bytes,
        gdp_state_pool_bytes,
        mtp_pool_bytes,
        vision_scratch_bytes,
        headroom_bytes,
        total_committed_bytes,
        free_vram_bytes: req.total_vram_bytes - total_committed_bytes,
        elastic_vmm_granularity_bytes: ELASTIC_VMM_GRANULARITY_BYTES,
        elastic_vmm_initial_mapped_bytes,
    })
}

#[inline]
const fn nvfp4_matrix_bytes(rows: usize, cols: usize) -> usize {
    (rows * cols / 16) * 9
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Pro6000Roofline {
    pub active_bytes_per_token: usize,
    pub effective_bw_gbs: f64,
    pub plain_step_ms: f64,
    pub plain_c1_tok_per_sec: f64,
    pub mtp_depth3_round_ms: f64,
    pub mtp_depth3_c1_tok_per_sec: f64,
}

pub fn compute_pro6000_roofline(bw_efficiency: f64, mean_committed_per_round: f64) -> Pro6000Roofline {
    let eff = bw_efficiency.clamp(0.25, 0.98);
    let effective_bw_gbs = (PRO6000_RATED_BW_GBS * eff).min(PRO6000_SUSTAINED_ECC_BW_GBS);

    let gdp_bytes = NUM_GDP_BLOCKS
        * (nvfp4_matrix_bytes(18_432, HIDDEN_SIZE)
            + nvfp4_matrix_bytes(HIDDEN_SIZE, 1_536)
            + 96 * HIDDEN_SIZE * 2);

    let dsa_bytes = NUM_DSA_BLOCKS
        * (nvfp4_matrix_bytes(4_608, HIDDEN_SIZE)
            + nvfp4_matrix_bytes(HIDDEN_SIZE, 4_096)
            + nvfp4_matrix_bytes(512, HIDDEN_SIZE)
            + 132 * HIDDEN_SIZE * 2);

    let dense_ffn_bytes = NUM_DENSE_FFN_BLOCKS
        * (nvfp4_matrix_bytes(DENSE_FFN_HIDDEN_DIM, HIDDEN_SIZE)
            + nvfp4_matrix_bytes(HIDDEN_SIZE, DENSE_FFN_HIDDEN_DIM));

    let moe_per_layer = 2 * nvfp4_matrix_bytes(MOE_EXPERT_LATENT_DIM, HIDDEN_SIZE)
        + 2 * nvfp4_matrix_bytes(MOE_EXPERT_HIDDEN_DIM, HIDDEN_SIZE)
        + MOE_TOP_K * 2 * nvfp4_matrix_bytes(MOE_EXPERT_HIDDEN_DIM, MOE_EXPERT_LATENT_DIM)
        + 512 * HIDDEN_SIZE * 2;
    let moe_bytes = NUM_MOE_BLOCKS * moe_per_layer;

    let lm_head_bytes = VOCAB_SIZE * HIDDEN_SIZE + (VOCAB_SIZE * HIDDEN_SIZE / 32) * 4;
    let misc_bytes = 24 * 1024 * 1024;

    let active_bytes_per_token =
        gdp_bytes + dsa_bytes + dense_ffn_bytes + moe_bytes + lm_head_bytes + misc_bytes;

    let plain_step_ms = (active_bytes_per_token as f64) / (effective_bw_gbs * 1e6);
    let plain_c1_tok_per_sec = 1000.0 / plain_step_ms;

    let mtp_draft_ms = 0.28;
    let mtp_verify_ms = plain_step_ms * 1.12;
    let mtp_depth3_round_ms = mtp_draft_ms + mtp_verify_ms;
    let committed = mean_committed_per_round.max(1.0);
    let mtp_depth3_c1_tok_per_sec = (committed * 1000.0) / mtp_depth3_round_ms;

    Pro6000Roofline {
        active_bytes_per_token,
        effective_bw_gbs,
        plain_step_ms,
        plain_c1_tok_per_sec,
        mtp_depth3_round_ms,
        mtp_depth3_c1_tok_per_sec,
    }
}
