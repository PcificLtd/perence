use qwen4_core::{
    DEFAULT_PAGE_SIZE, FULL_HEAD_DIM, KvCacheDType, NUM_FULL_ATTENTION_LAYERS, NUM_KV_HEADS,
    Qwen4Config,
};
use qwen4_server::gpu_engine::qsa_indexer_cache_bytes_fp8;
use serde::{Deserialize, Serialize};
use thiserror::Error;

pub const MIN_CONTEXT_TOKENS: usize = 4_096;
pub const MAX_CONTEXT_TOKENS: usize = 500_000;
pub const ELASTIC_VMM_GRANULARITY_BYTES: usize = 2 * 1024 * 1024;
pub const MIN_VRAM_HEADROOM_BYTES: usize = 1536 * 1024 * 1024;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum VramPlanError {
    #[error("unsupported context length {0}: must be in 4096..=500000")]
    UnsupportedContext(usize),
    #[error(
        "insufficient VRAM for weights ({weights_bytes}) + headroom ({headroom_bytes}) in {total_vram_bytes}"
    )]
    InsufficientVram {
        total_vram_bytes: usize,
        weights_bytes: usize,
        headroom_bytes: usize,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum QsaIndexerMode {
    DenseContiguous,
    CompactPaged,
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
pub struct Rtx5090VramPlan {
    pub max_seq_len: usize,
    pub kv_dtype: KvCacheDType,
    pub unified_paged_kv_only: bool,
    pub duplicate_single_stream_kv_bytes: usize,
    pub max_concurrent_slots: usize,
    pub kv_pages: usize,
    pub kv_pool_bytes: usize,
    pub ssm_pool_bytes: usize,
    pub qsa_indexer_mode: QsaIndexerMode,
    pub qsa_indexer_bytes: usize,
    pub headroom_bytes: usize,
    pub total_committed_bytes: usize,
    pub elastic_vmm_granularity_bytes: usize,
    pub elastic_vmm_initial_mapped_bytes: usize,
    pub host_swap: HostSwapPolicy,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rtx5090VramRequest {
    pub total_vram_bytes: usize,
    pub model_weights_bytes: usize,
    pub max_seq_len: usize,
    pub kv_dtype: KvCacheDType,
    pub enable_host_swap: bool,
    pub pcie_gen: u8,
}

impl Default for Rtx5090VramRequest {
    fn default() -> Self {
        Self {
            total_vram_bytes: crate::RTX5090_TOTAL_VRAM_BYTES,
            model_weights_bytes: 21_300 * 1024 * 1024,
            max_seq_len: 65_536,
            kv_dtype: KvCacheDType::FP8E4M3,
            enable_host_swap: false,
            pcie_gen: 4,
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

pub fn plan_rtx5090_vram(req: Rtx5090VramRequest) -> Result<Rtx5090VramPlan, VramPlanError> {
    if !(MIN_CONTEXT_TOKENS..=MAX_CONTEXT_TOKENS).contains(&req.max_seq_len) {
        return Err(VramPlanError::UnsupportedContext(req.max_seq_len));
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

    let mut max_concurrent_slots = if req.max_seq_len <= 65_536
        || (req.kv_dtype == KvCacheDType::FP8E4M3 && req.max_seq_len <= 262_144)
    {
        32
    } else if req.max_seq_len <= 131_072 {
        24
    } else if req.max_seq_len == MAX_CONTEXT_TOKENS {
        1
    } else {
        16
    };

    let qsa_indexer_mode = if req.max_seq_len <= 65_536 {
        QsaIndexerMode::DenseContiguous
    } else {
        QsaIndexerMode::CompactPaged
    };

    let qsa_indexer_bytes =
        qsa_indexer_cache_bytes_fp8(req.max_seq_len, ELASTIC_VMM_GRANULARITY_BYTES);

    let cfg = Qwen4Config::qwen4_35b_a3b();
    let ssm_per_slot = cfg.ssm_state_bytes_per_slot() + cfg.conv_state_bytes_per_slot();
    let page_bytes = kv_page_bytes(req.kv_dtype);
    let min_pages_for_one_context = req.max_seq_len.div_ceil(DEFAULT_PAGE_SIZE);

    let (ssm_pool_bytes, kv_pages, kv_pool_bytes) = loop {
        let ssm_bytes = max_concurrent_slots * ssm_per_slot;
        let fixed = ssm_bytes + qsa_indexer_bytes;
        if let Some(kv_budget) = available.checked_sub(fixed) {
            let pages = kv_budget / page_bytes;
            if pages >= min_pages_for_one_context {
                let raw_kv_bytes = pages * page_bytes;
                let aligned_kv_bytes =
                    (raw_kv_bytes / ELASTIC_VMM_GRANULARITY_BYTES) * ELASTIC_VMM_GRANULARITY_BYTES;
                let usable_pages = aligned_kv_bytes / page_bytes;
                if usable_pages >= min_pages_for_one_context {
                    break (ssm_bytes, usable_pages, aligned_kv_bytes);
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

    let total_committed_bytes =
        req.model_weights_bytes + ssm_pool_bytes + qsa_indexer_bytes + kv_pool_bytes;

    let initial_target_bytes = (16_384 / DEFAULT_PAGE_SIZE) * page_bytes;
    let elastic_vmm_initial_mapped_bytes = initial_target_bytes
        .min(kv_pool_bytes)
        .div_ceil(ELASTIC_VMM_GRANULARITY_BYTES)
        * ELASTIC_VMM_GRANULARITY_BYTES;

    let (pcie_h2d_gbps, pcie_d2h_gbps) = if req.pcie_gen >= 5 {
        (54.0, 55.0)
    } else {
        (crate::RTX5090_PCIE4_H2D_GBPS, crate::RTX5090_PCIE4_D2H_GBPS)
    };

    let host_swap = HostSwapPolicy {
        enabled: req.enable_host_swap,
        host_swap_budget_bytes: if req.enable_host_swap {
            16 * 1024 * 1024 * 1024
        } else {
            0
        },
        pcie_h2d_gbps,
        pcie_d2h_gbps,
        min_prefix_tokens_for_swap: 4_096,
    };

    Ok(Rtx5090VramPlan {
        max_seq_len: req.max_seq_len,
        kv_dtype: req.kv_dtype,
        unified_paged_kv_only: true,
        duplicate_single_stream_kv_bytes: 0,
        max_concurrent_slots,
        kv_pages,
        kv_pool_bytes,
        ssm_pool_bytes,
        qsa_indexer_mode,
        qsa_indexer_bytes,
        headroom_bytes,
        total_committed_bytes,
        elastic_vmm_granularity_bytes: ELASTIC_VMM_GRANULARITY_BYTES,
        elastic_vmm_initial_mapped_bytes,
        host_swap,
    })
}
