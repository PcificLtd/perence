use qwen4_core::{
    DEFAULT_PAGE_SIZE, FULL_HEAD_DIM, KvCacheDType, NUM_FULL_ATTENTION_LAYERS, NUM_KV_HEADS,
    Qwen4Config,
};
use qwen4_server::gpu_engine::{qsa_indexer_cache_bytes_bf16, qsa_indexer_cache_bytes_fp8};
use serde::{Deserialize, Serialize};
use thiserror::Error;

pub const MIN_CONTEXT_TOKENS: usize = 4_096;
pub const MAX_CONTEXT_TOKENS: usize = 1_048_576;
pub const DEFAULT_CONTEXT_TOKENS: usize = 262_144;
pub const ELASTIC_VMM_GRANULARITY_BYTES: usize = 2 * 1024 * 1024;
pub const MIN_VRAM_HEADROOM_BYTES: usize = 2 * 1024 * 1024 * 1024;
pub const DFLASH2_RING_BYTES_PER_SLOT: usize = 10 * 1024 * 1024;
pub const VISION_1080P_SCRATCH_BYTES: usize = 512 * 1024 * 1024;
pub const QSA_SCORE_SCRATCH_MAX_BYTES: usize = 3 * 1024 * 1024 * 1024;
const QSA_BLOCK_TOKENS: usize = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ContextPreset {
    Ctx256K,
    Ctx512K,
    Ctx1M,
}

impl ContextPreset {
    pub fn tokens(self) -> usize {
        match self {
            Self::Ctx256K => 262_144,
            Self::Ctx512K => 524_288,
            Self::Ctx1M => 1_048_576,
        }
    }

    pub fn parse_str(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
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
        "insufficient VRAM for weights ({weights_bytes}) + headroom ({headroom_bytes}) in {total_vram_bytes}"
    )]
    InsufficientVram {
        total_vram_bytes: usize,
        weights_bytes: usize,
        headroom_bytes: usize,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HostSwapPolicy {
    pub enabled: bool,
    pub host_swap_budget_bytes: usize,
    pub pcie_h2d_gbps: f64,
    pub pcie_d2h_gbps: f64,
    pub min_prefix_tokens_for_swap: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Pro6000VramPlan {
    pub max_seq_len: usize,
    pub kv_dtype: KvCacheDType,
    pub unified_paged_kv_only: bool,
    pub duplicate_single_stream_kv_bytes: usize,
    pub max_concurrent_slots: usize,
    pub kv_pages: usize,
    pub kv_pool_bytes: usize,
    pub ssm_pool_bytes: usize,
    pub dflash2_ring_pool_bytes: usize,
    pub qsa_covered_tokens: usize,
    pub qsa_indexer_bytes: usize,
    pub qsa_score_scratch_bytes: usize,
    pub vision_max_pixels: u64,
    pub vision_scratch_bytes: usize,
    pub headroom_bytes: usize,
    pub total_committed_bytes: usize,
    pub elastic_vmm_granularity_bytes: usize,
    pub elastic_vmm_initial_mapped_bytes: usize,
    pub host_swap: HostSwapPolicy,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Pro6000VramRequest {
    pub total_vram_bytes: usize,
    pub model_weights_bytes: usize,
    pub max_seq_len: usize,
    pub max_concurrent_slots: usize,
    pub kv_dtype: KvCacheDType,
    pub qsa_bf16_cache: bool,
    pub enable_vision: bool,
    pub enable_host_swap: bool,
    pub pcie_gen: u8,
}

impl Default for Pro6000VramRequest {
    fn default() -> Self {
        Self {
            total_vram_bytes: crate::RTX_PRO_6000_TOTAL_VRAM_BYTES,
            model_weights_bytes: 21_300 * 1024 * 1024,
            max_seq_len: DEFAULT_CONTEXT_TOKENS,
            max_concurrent_slots: 64,
            kv_dtype: KvCacheDType::FP8E4M3,
            qsa_bf16_cache: false,
            enable_vision: true,
            enable_host_swap: false,
            pcie_gen: 5,
        }
    }
}

pub fn kv_page_bytes(kv_dtype: KvCacheDType) -> usize {
    let payload = NUM_FULL_ATTENTION_LAYERS
        * 2
        * NUM_KV_HEADS
        * FULL_HEAD_DIM
        * DEFAULT_PAGE_SIZE
        * kv_dtype.bytes_per_element();
    let scales = match kv_dtype {
        KvCacheDType::FP8E4M3 => NUM_FULL_ATTENTION_LAYERS * 2 * NUM_KV_HEADS * DEFAULT_PAGE_SIZE * 4,
        KvCacheDType::BF16 => 0,
    };
    payload + scales
}

pub fn kv_bytes_per_token(kv_dtype: KvCacheDType) -> usize {
    kv_page_bytes(kv_dtype) / DEFAULT_PAGE_SIZE
}

pub fn qsa_indexer_cache_bytes(max_seq_len: usize, bf16_cache: bool) -> usize {
    if bf16_cache {
        let aligned_tokens = max_seq_len.div_ceil(QSA_BLOCK_TOKENS) * QSA_BLOCK_TOKENS;
        qsa_indexer_cache_bytes_bf16(aligned_tokens)
    } else {
        qsa_indexer_cache_bytes_fp8(max_seq_len, ELASTIC_VMM_GRANULARITY_BYTES)
    }
}

pub fn qsa_score_scratch_bytes(sm_count: usize, max_seq_len: usize) -> usize {
    let blocks = max_seq_len.div_ceil(QSA_BLOCK_TOKENS);
    let score_grid = (2 * sm_count).clamp(1, 2 * crate::RTX_PRO_6000_SM_COUNT);
    let ideal_rows = score_grid.saturating_mul(8);
    let row_bytes = blocks.max(1).saturating_mul(4);
    let cap_rows = (QSA_SCORE_SCRATCH_MAX_BYTES / row_bytes).max(score_grid);
    ideal_rows.min(cap_rows).saturating_mul(row_bytes)
}

pub fn plan_pro6000_vram(req: Pro6000VramRequest) -> Result<Pro6000VramPlan, VramPlanError> {
    if !(MIN_CONTEXT_TOKENS..=MAX_CONTEXT_TOKENS).contains(&req.max_seq_len) {
        return Err(VramPlanError::UnsupportedContext(req.max_seq_len));
    }
    if !(1..=64).contains(&req.max_concurrent_slots) {
        return Err(VramPlanError::UnsupportedSlots(req.max_concurrent_slots));
    }

    let headroom_bytes = MIN_VRAM_HEADROOM_BYTES;
    let available = req
        .total_vram_bytes
        .checked_sub(req.model_weights_bytes + headroom_bytes)
        .ok_or(VramPlanError::InsufficientVram {
            total_vram_bytes: req.total_vram_bytes,
            weights_bytes: req.model_weights_bytes,
            headroom_bytes,
        })?;

    let qsa_covered_tokens = req.max_seq_len;
    let qsa_indexer_bytes = qsa_indexer_cache_bytes(qsa_covered_tokens, req.qsa_bf16_cache);
    let qsa_score_scratch_bytes =
        qsa_score_scratch_bytes(crate::RTX_PRO_6000_SM_COUNT, qsa_covered_tokens);
    let vision_max_pixels = if req.enable_vision {
        crate::PRO6000_VISION_1080P_MAX_PIXELS
    } else {
        0
    };
    let vision_scratch_bytes = if req.enable_vision {
        VISION_1080P_SCRATCH_BYTES
    } else {
        0
    };

    let cfg = Qwen4Config::qwen4_35b_a3b();
    let ssm_per_slot = cfg.ssm_state_bytes_per_slot() + cfg.conv_state_bytes_per_slot();
    let page_bytes = kv_page_bytes(req.kv_dtype);
    let min_pages_for_one_context = req.max_seq_len.div_ceil(DEFAULT_PAGE_SIZE);
    let mut max_concurrent_slots = req.max_concurrent_slots;

    let (ssm_pool_bytes, dflash2_ring_pool_bytes, kv_pages, kv_pool_bytes) = loop {
        let ssm_bytes = max_concurrent_slots * ssm_per_slot;
        let ring_bytes = max_concurrent_slots * DFLASH2_RING_BYTES_PER_SLOT;
        let fixed = ssm_bytes
            + ring_bytes
            + qsa_indexer_bytes
            + qsa_score_scratch_bytes
            + vision_scratch_bytes;
        if let Some(kv_budget) = available.checked_sub(fixed) {
            let pages = kv_budget / page_bytes;
            if pages >= min_pages_for_one_context {
                let raw_kv_bytes = pages * page_bytes;
                let aligned_kv_bytes =
                    (raw_kv_bytes / ELASTIC_VMM_GRANULARITY_BYTES) * ELASTIC_VMM_GRANULARITY_BYTES;
                let usable_pages = aligned_kv_bytes / page_bytes;
                if usable_pages >= min_pages_for_one_context {
                    break (ssm_bytes, ring_bytes, usable_pages, aligned_kv_bytes);
                }
            }
        }
        if max_concurrent_slots <= 1 {
            return Err(VramPlanError::InsufficientVram {
                total_vram_bytes: req.total_vram_bytes,
                weights_bytes: req.model_weights_bytes,
                headroom_bytes,
            });
        }
        max_concurrent_slots = (max_concurrent_slots / 2).max(1);
    };

    let total_committed_bytes = req.model_weights_bytes
        + ssm_pool_bytes
        + dflash2_ring_pool_bytes
        + qsa_indexer_bytes
        + qsa_score_scratch_bytes
        + vision_scratch_bytes
        + kv_pool_bytes;

    let initial_target_bytes = (32_768 / DEFAULT_PAGE_SIZE) * page_bytes;
    let elastic_vmm_initial_mapped_bytes = initial_target_bytes
        .min(kv_pool_bytes)
        .div_ceil(ELASTIC_VMM_GRANULARITY_BYTES)
        * ELASTIC_VMM_GRANULARITY_BYTES;

    let (pcie_h2d_gbps, pcie_d2h_gbps) = if req.pcie_gen >= 5 {
        (
            crate::RTX_PRO_6000_PCIE5_H2D_GBPS,
            crate::RTX_PRO_6000_PCIE5_D2H_GBPS,
        )
    } else {
        (27.0, 27.5)
    };

    let host_swap = HostSwapPolicy {
        enabled: req.enable_host_swap,
        host_swap_budget_bytes: if req.enable_host_swap {
            64 * 1024 * 1024 * 1024
        } else {
            0
        },
        pcie_h2d_gbps,
        pcie_d2h_gbps,
        min_prefix_tokens_for_swap: 4_096,
    };

    Ok(Pro6000VramPlan {
        max_seq_len: req.max_seq_len,
        kv_dtype: req.kv_dtype,
        unified_paged_kv_only: true,
        duplicate_single_stream_kv_bytes: 0,
        max_concurrent_slots,
        kv_pages,
        kv_pool_bytes,
        ssm_pool_bytes,
        dflash2_ring_pool_bytes,
        qsa_covered_tokens,
        qsa_indexer_bytes,
        qsa_score_scratch_bytes,
        vision_max_pixels,
        vision_scratch_bytes,
        headroom_bytes,
        total_committed_bytes,
        elastic_vmm_granularity_bytes: ELASTIC_VMM_GRANULARITY_BYTES,
        elastic_vmm_initial_mapped_bytes,
        host_swap,
    })
}
