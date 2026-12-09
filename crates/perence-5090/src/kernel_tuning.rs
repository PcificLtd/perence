// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Pcific Marketplaces Ltd

//! 1.8 TB/s GDDR7 & 170-SM Kernel Tuning (`B_cliff`, PDL chaining, deeper DFlash2 `K=8..16`).

use serde::{Deserialize, Serialize};

/// Critical `sm_120a` kernel boundaries chained via `CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION`
/// (`GRIDDEPCONTROL`) inside RTX 5090 CUDA Graphs to hide inter-kernel launch latency.
pub const RTX5090_PDL_CHAINED_BOUNDARIES: &[&str] = &[
    "hc_mix_bf16_quant -> qkv_proj",
    "gdn_conv1d -> gdn_recur -> gdn_rms_gate",
    "qsa_indexer_prep -> qsa_indexer_score_topk -> qsa_sparse_attn",
    "moe_group_and_plan -> moe_w4a4_tma_gate_up_swiglu_quant -> moe_w4a4_tma_down_reduce_rtx5090",
    "dflash2_draft_attn -> dflash2_lmhead_topk -> verify_forward",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MoeKernelPath {
    /// Direct L2-cached W4A16 union streaming for ultra-low latency decode.
    W4A16Direct,
    /// Grouped W4A16 16-row Tensor Core kernel for mid-batch decode/verify.
    W4A16GroupedM16,
    /// Native Blackwell W4A4 M16 3-launch fused MoE.
    W4A4FusedM16,
    /// Native Blackwell W4A4 M64 persistent TMA MoE with 1-2 strip 96 MiB L2 down-reduce.
    W4A4TmaM64WideL2,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Rtx5090KernelTuning {
    pub sm_count: usize,
    pub w4a16_direct_b_cliff: usize,
    pub w4a4_m16_min_b: usize,
    pub w4a4_m64_min_b: usize,
    pub enable_pdl_graph_chaining: bool,
    pub max_spec_k_single_stream: usize,
    pub max_spec_k_concurrent: usize,
    pub dflash2_tree_width: usize,
}

impl Default for Rtx5090KernelTuning {
    fn default() -> Self {
        Self::for_rtx5090()
    }
}

impl Rtx5090KernelTuning {
    /// Returns the RTX 5090 (`sm_120a`, 170 SMs, 1,692 GB/s GDDR7) calibrated kernel thresholds.
    pub fn for_rtx5090() -> Self {
        Self {
            sm_count: crate::RTX5090_SM_COUNT,
            // Direct W4A16 union streaming stays fastest up to B=16 on 1.73 TB/s GDDR7.
            w4a16_direct_b_cliff: 16,
            // Grouped W4A16 M16 wins B=17..=128 (avoids activation FP4 quantization round-trip);
            // native Blackwell FP4 Tensor Core M16 takes over at B=129..=511.
            w4a4_m16_min_b: 129,
            // Persistent TMA M64 + 1-2 strip 96 MiB L2 down-reduce takes over at B>=512.
            w4a4_m64_min_b: 512,
            enable_pdl_graph_chaining: true,
            max_spec_k_single_stream: 16,
            max_spec_k_concurrent: 16,
            dflash2_tree_width: 16,
        }
    }

    /// Selects the optimal MoE kernel family for `batch_rows` on RTX 5090.
    pub fn select_moe_path(&self, batch_rows: usize) -> MoeKernelPath {
        if batch_rows <= self.w4a16_direct_b_cliff {
            MoeKernelPath::W4A16Direct
        } else if batch_rows < self.w4a4_m16_min_b {
            MoeKernelPath::W4A16GroupedM16
        } else if batch_rows < self.w4a4_m64_min_b {
            MoeKernelPath::W4A4FusedM16
        } else {
            MoeKernelPath::W4A4TmaM64WideL2
        }
    }

    /// Computes deeper DFlash2 verify width `K` (`8..=16`) calibrated for 1.73 TB/s GDDR7 where
    /// extra verify tokens are nearly free up to the scratch row ceiling.
    pub fn recommended_spec_k(&self, active_slots: usize, max_scratch_rows: usize) -> usize {
        let c = active_slots.max(1);
        let cap = if c == 1 {
            self.max_spec_k_single_stream
        } else {
            self.max_spec_k_concurrent
        };
        let row_budget = max_scratch_rows.min(512);
        [16usize, 12, 8, 6, 4, 2]
            .into_iter()
            .find(|&k| k <= cap && c * k <= row_budget)
            .unwrap_or(1)
    }

    /// Returns the kernel boundaries chained via `GRIDDEPCONTROL` (PDL) inside CUDA Graphs.
    pub fn pdl_chained_boundaries(&self) -> &'static [&'static str] {
        if self.enable_pdl_graph_chaining {
            RTX5090_PDL_CHAINED_BOUNDARIES
        } else {
            &[]
        }
    }
}
