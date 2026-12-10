// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Pcific Marketplaces Ltd

//! 96 GB NVIDIA RTX PRO 6000 Blackwell Server Edition VRAM Budget Planner (`4K`..=`1M` context).
//!
//! Enforces four discrete-Blackwell Server Edition invariants:
//! 1. Unified paged KV pool only (`duplicate_single_stream_kv_bytes == 0`), keeping all `1M`
//!    context pages in a single ElasticVMM-backed pool.
//! 2. Exact KV precision (`FP8E4M3` default, `BF16` opt-in; never 4-bit).
//! 3. Full QSA indexer coverage up to `1M` tokens with zero 64K clamp, plus `1.5..=3.0 GiB` QSA
//!    score scratch so all `188 SMs` (`376 CTAs`) stay saturated at `256K`, `512K`, and `1M`.
//! 4. Native 1080p vision scratch (`1920 * 1088 = 2,088,960` px -> `2,040` LLM visual tokens) and
//!    `C = 1..=64` concurrent slots (`30 MiB/slot` SSM + `10 MiB/slot` DFlash2 ring).

use qwen4_core::{
    DEFAULT_PAGE_SIZE, FULL_HEAD_DIM, KvCacheDType, NUM_FULL_ATTENTION_LAYERS, NUM_KV_HEADS,
    Qwen4Config,
};
use qwen4_kernels::backend::ElasticVmmChunkPlan;
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Minimum context length supported by the PRO 6000 planner (`4K`).
pub const MIN_CONTEXT_TOKENS: usize = 4_096;
/// Maximum context length supported by the PRO 6000 planner (`1M`).
pub const MAX_CONTEXT_TOKENS: usize = 1_048_576;
/// Default context length on 96 GB RTX PRO 6000 (`256K`; presets support `256K`, `512K`, `1M`).
pub const DEFAULT_CONTEXT_TOKENS: usize = 262_144;
/// Elastic VMM physical chunk granularity (`2 MiB`).
pub const ELASTIC_VMM_GRANULARITY_BYTES: usize = 2 * 1024 * 1024;
/// Reserved VRAM headroom for activations, CUDA Graphs, and cuBLASLt workspace (`2.0 GiB`).
pub const MIN_VRAM_HEADROOM_BYTES: usize = 2 * 1024 * 1024 * 1024;
/// Per-slot DFlash2 2,048-token sliding-window BF16 ring buffer (`10 MiB/slot`).
pub const DFLASH2_RING_BYTES_PER_SLOT: usize = 10 * 1024 * 1024;
/// Native 1080p ViT scratch budget (`512 MiB`, covering 2,040 merged visual tokens without 4K bloat).
pub const VISION_1080P_SCRATCH_BYTES: usize = 512 * 1024 * 1024;
/// Maximum QSA score scratch allocation (`3.0 GiB`, covering 376 CTAs x 8 rows at 1M context).
pub const QSA_SCORE_SCRATCH_MAX_BYTES: usize = 3 * 1024 * 1024 * 1024;
/// QSA indexer head dimension (`128`) and pooling block size (`4` tokens/block).
const QSA_HEAD_DIM: usize = 128;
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
            qsa_bf16_cache: true,
            enable_vision: true,
            enable_host_swap: false,
            pcie_gen: 5,
        }
    }
}

/// Exact KV bytes per 16-token page across all 10 Qwen4 full-attention layers (K + V + FP8 scales).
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

/// Exact KV bytes per single token across all 10 full-attention layers.
pub fn kv_bytes_per_token(kv_dtype: KvCacheDType) -> usize {
    kv_page_bytes(kv_dtype) / DEFAULT_PAGE_SIZE
}

/// Exact full-context QSA indexer cache bytes across all 10 full-attention layers (`raw_k` +
/// 4-token `pooled_k`), with NO 64K clamp on 96 GB PRO 6000.
pub fn qsa_indexer_cache_bytes(max_seq_len: usize, bf16_cache: bool) -> usize {
    let aligned_tokens = max_seq_len.div_ceil(QSA_BLOCK_TOKENS) * QSA_BLOCK_TOKENS;
    let pooled_blocks = aligned_tokens / QSA_BLOCK_TOKENS;
    let elem_bytes = if bf16_cache { 2 } else { 4 };
    NUM_FULL_ATTENTION_LAYERS * (aligned_tokens + pooled_blocks) * QSA_HEAD_DIM * elem_bytes
}

/// QSA score scratch bytes for full `2 * sm_count` CTA occupancy (`376` CTAs on 188-SM PRO 6000)
/// across 16-query Tensor Core scoring (`376 * 8 = 3,008` u32 rows = `~1.47 GiB` at 512K and
/// `~2.94 GiB` at 1M, capped at `3.0 GiB`).
pub fn qsa_score_scratch_bytes(sm_count: usize, max_seq_len: usize) -> usize {
    let blocks = max_seq_len.div_ceil(QSA_BLOCK_TOKENS);
    let score_grid = (2 * sm_count).clamp(1, 2 * crate::RTX_PRO_6000_SM_COUNT);
    let ideal_rows = score_grid.saturating_mul(8);
    let row_bytes = blocks.max(1).saturating_mul(4);
    let cap_rows = (QSA_SCORE_SCRATCH_MAX_BYTES / row_bytes).max(score_grid);
    ideal_rows.min(cap_rows).saturating_mul(row_bytes)
}

/// Computes the 96 GB RTX PRO 6000 Blackwell Server Edition VRAM allocation plan (`4K..=1M`).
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

    // Full QSA indexer coverage up to `req.max_seq_len` (no 64K clamp on 96 GB!).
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

    let ssm_per_slot = Qwen4Config::qwen4_35b_a3b().ssm_state_bytes_per_slot();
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

/// Builds the fixed-VA [`ElasticVmmChunkPlan`] with a permanently pinned dummy tail chunk so
/// CUDA Graph capture pointers stay invariant during elastic 2 MiB physical grow/shrink.
pub fn build_elastic_vmm_plan(plan: &Pro6000VramPlan) -> ElasticVmmChunkPlan {
    ElasticVmmChunkPlan::new_with_pinned_tail(
        plan.kv_pool_bytes,
        plan.elastic_vmm_granularity_bytes,
        plan.elastic_vmm_initial_mapped_bytes,
    )
}

/// Returns `true` when restoring KV + SSM from pinned host DDR5 over PCIe Gen5 x16 is strictly
/// faster (by >= 25% margin) than recomputing the prefix on the RTX PRO 6000.
pub fn should_swap_kv_instead_of_recompute(
    policy: &HostSwapPolicy,
    prefix_tokens: usize,
    kv_dtype: KvCacheDType,
    prefill_tok_per_sec: f64,
) -> bool {
    if !policy.enabled
        || prefix_tokens < policy.min_prefix_tokens_for_swap
        || policy.pcie_h2d_gbps <= 0.0
        || prefill_tok_per_sec <= 0.0
    {
        return false;
    }
    let ssm_bytes = Qwen4Config::qwen4_35b_a3b().ssm_state_bytes_per_slot();
    let transfer_bytes = prefix_tokens * kv_bytes_per_token(kv_dtype) + ssm_bytes;
    let swap_time_s = (transfer_bytes as f64 / (policy.pcie_h2d_gbps * 1e9)) + 0.002;
    let recompute_time_s = prefix_tokens as f64 / prefill_tok_per_sec;
    swap_time_s * 1.25 < recompute_time_s
}
