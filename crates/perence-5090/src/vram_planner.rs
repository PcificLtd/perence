// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Pcific Marketplaces Ltd

//! 32 GiB RTX 5090 VRAM Budget Planner (`64K` default, cleanly expandable to `256K`).
//!
//! Enforces three discrete-Blackwell invariants:
//! 1. Unified paged KV pool only (`duplicate_single_stream_kv_bytes == 0`), reclaiming 655 MiB at
//!    64K and 2.62 GiB at 256K vs maintaining a duplicate single-stream KV buffer.
//! 2. Exact KV precision (`FP8E4M3` default on RTX 5090, or `BF16`; never 4-bit).
//! 3. Fixed virtual address space via [`ElasticVmmChunkPlan`] (`2 MiB` physical chunks + pinned
//!    dummy tail chunk) so CUDA Graphs never re-capture as KV grows or shrinks.

use qwen4_core::{
    DEFAULT_PAGE_SIZE, FULL_HEAD_DIM, KvCacheDType, NUM_FULL_ATTENTION_LAYERS, NUM_KV_HEADS,
    Qwen4Config,
};
use qwen4_kernels::backend::ElasticVmmChunkPlan;
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Minimum context length supported by the 5090 planner.
pub const MIN_CONTEXT_TOKENS: usize = 4_096;
/// Maximum context length supported by the 5090 planner (`256K`).
pub const MAX_CONTEXT_TOKENS: usize = 262_144;
/// Elastic VMM physical chunk granularity (`2 MiB`).
pub const ELASTIC_VMM_GRANULARITY_BYTES: usize = 2 * 1024 * 1024;
/// Minimum reserved VRAM headroom for activations, CUDA Graphs, and cuBLASLt workspace (`1.5 GiB`).
pub const MIN_VRAM_HEADROOM_BYTES: usize = 1536 * 1024 * 1024;
/// Compact/paged QSA indexer hard VRAM cap (`200 MiB` at 64K, `256 MiB` at 256K).
pub const COMPACT_QSA_INDEXER_MAX_BYTES: usize = 256 * 1024 * 1024;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum VramPlanError {
    #[error("unsupported context length {0}: must be in 4096..=262144")]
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

/// Computes the 32 GiB RTX 5090 VRAM allocation plan for `64K` default through `256K` expansion.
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

    // Adaptive slot-vs-context trading on 32 GiB VRAM:
    // - 64K default: 32 slots (~1.0 GiB SSM)
    // - 128K: 24 slots (~768 MiB SSM)
    // - 256K: 16 slots (~512 MiB SSM)
    let mut max_concurrent_slots = if req.max_seq_len <= 65_536 {
        32
    } else if req.max_seq_len <= 131_072 {
        24
    } else {
        16
    };

    let qsa_indexer_mode = if req.max_seq_len <= 65_536 {
        QsaIndexerMode::DenseContiguous
    } else {
        QsaIndexerMode::CompactPaged
    };

    // Dense 32K-capped QSA indexer costs 200 MiB (160 MiB raw + 40 MiB pooled).
    // At >64K, CompactPaged QSA indexer caps resident indexer memory at <= 256 MiB.
    let qsa_indexer_bytes = match qsa_indexer_mode {
        QsaIndexerMode::DenseContiguous => 200 * 1024 * 1024,
        QsaIndexerMode::CompactPaged => COMPACT_QSA_INDEXER_MAX_BYTES,
    };

    let ssm_per_slot = Qwen4Config::qwen4_35b_a3b().ssm_state_bytes_per_slot();
    let page_bytes = kv_page_bytes(req.kv_dtype);
    let min_pages_for_one_context = req.max_seq_len.div_ceil(DEFAULT_PAGE_SIZE);

    // Ensure at least one full `max_seq_len` stream fits; trade down slots if needed (e.g. BF16).
    let (ssm_pool_bytes, kv_pages, kv_pool_bytes) = loop {
        let ssm_bytes = max_concurrent_slots * ssm_per_slot;
        let fixed = ssm_bytes + qsa_indexer_bytes;
        if let Some(kv_budget) = available.checked_sub(fixed) {
            let pages = kv_budget / page_bytes;
            if pages >= min_pages_for_one_context {
                // Align KV pool size down to 2 MiB ElasticVMM granularity while preserving pages.
                let raw_kv_bytes = pages * page_bytes;
                let aligned_kv_bytes =
                    (raw_kv_bytes / ELASTIC_VMM_GRANULARITY_BYTES) * ELASTIC_VMM_GRANULARITY_BYTES;
                let usable_pages = aligned_kv_bytes / page_bytes;
                if usable_pages >= min_pages_for_one_context {
                    break (ssm_bytes, usable_pages, aligned_kv_bytes);
                }
            }
        }
        if max_concurrent_slots <= 2 {
            return Err(VramPlanError::InsufficientVram {
                total_vram_bytes: req.total_vram_bytes,
                weights_bytes: req.model_weights_bytes,
                headroom_bytes,
            });
        }
        max_concurrent_slots = (max_concurrent_slots / 2).max(2);
    };

    let total_committed_bytes =
        req.model_weights_bytes + ssm_pool_bytes + qsa_indexer_bytes + kv_pool_bytes;

    // Initial physical VMM mapping: enough for 16K tokens (or 25% of pool, whichever is smaller),
    // growing elastically in 2 MiB chunks without moving the virtual address.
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

/// Builds the fixed-VA [`ElasticVmmChunkPlan`] with a permanently pinned dummy tail chunk so
/// CUDA Graph capture pointers stay invariant during elastic 2 MiB physical grow/shrink.
pub fn build_elastic_vmm_plan(plan: &Rtx5090VramPlan) -> ElasticVmmChunkPlan {
    ElasticVmmChunkPlan::new_with_pinned_tail(
        plan.kv_pool_bytes,
        plan.elastic_vmm_granularity_bytes,
        plan.elastic_vmm_initial_mapped_bytes,
    )
}

/// Returns `true` when restoring KV + SSM from pinned host DDR5 over PCIe is strictly faster
/// (by >= 25% margin) than recomputing the prefix on the RTX 5090.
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
    // Include 2 ms host orchestration + stream sync overhead.
    let swap_time_s = (transfer_bytes as f64 / (policy.pcie_h2d_gbps * 1e9)) + 0.002;
    let recompute_time_s = prefix_tokens as f64 / prefill_tok_per_sec;
    swap_time_s * 1.25 < recompute_time_s
}
