// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Pcific Marketplaces Ltd

//! 188-SM / 1,597 GB/s GDDR7 Kernel Tuning for NVIDIA RTX PRO 6000 Blackwell Server Edition.
//!
//! Because RTX PRO 6000 Server Edition combines `188 SMs` (+10.6% vs RTX 5090's 170 SMs) with
//! `1,597 GB/s` GDDR7 ECC bandwidth, its compute-to-bandwidth ratio (`117.72 SMs / TB/s`) is
//! `+24%` higher than RTX 5090 (`~94.9 SMs / TB/s`). That shifts arithmetic intensity in favor of
//! deeper speculative verification (`C = 1..=64` x `K = 8..=16`, up to `1,024` verify rows),
//! earlier W4A4 Tensor Core crossover, and full PDL (`GRIDDEPCONTROL`) graph chaining.

use serde::{Deserialize, Serialize};

/// Critical `sm_120a` kernel boundaries chained via `CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION`
/// (`GRIDDEPCONTROL`) inside RTX PRO 6000 CUDA Graphs.
pub const PRO6000_PDL_CHAINED_BOUNDARIES: &[&str] = &[
    "hc_mix_bf16_quant -> qkv_proj",
    "gdn_conv1d -> gdn_recur -> gdn_rms_gate",
    "qsa_indexer_prep -> qsa_indexer_score_topk -> qsa_sparse_attn",
    "moe_group_and_plan -> moe_w4a4_tma_gate_up_swiglu_quant -> moe_w4a4_tma_down_reduce",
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
    /// Native Blackwell W4A4 M64 persistent TMA MoE with 1-strip 128 MiB L2 down-reduce.
    W4A4TmaM64WideL2,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Pro6000KernelTuning {
    pub sm_count: usize,
    pub server_bandwidth_gbps: f64,
    pub w4a16_direct_b_cliff: usize,
    pub w4a4_m16_min_b: usize,
    pub w4a4_m64_min_b: usize,
    pub enable_pdl_graph_chaining: bool,
    pub max_spec_k_single_stream: usize,
    pub max_spec_k_concurrent: usize,
    pub max_verify_rows: usize,
    pub dflash2_tree_width: usize,
}

impl Default for Pro6000KernelTuning {
    fn default() -> Self {
        Self::for_pro6000()
    }
}

impl Pro6000KernelTuning {
    /// Returns the RTX PRO 6000 Server Edition (`sm_120a`, 188 SMs, 1,597 GB/s GDDR7 ECC)
    /// calibrated kernel thresholds.
    pub fn for_pro6000() -> Self {
        Self {
            sm_count: crate::RTX_PRO_6000_SM_COUNT,
            server_bandwidth_gbps: crate::RTX_PRO_6000_SERVER_BANDWIDTH_GBPS,
            // Direct W4A16 stays fastest through B=16; higher +24% compute-to-BW ratio shifts
            // W4A4 M16 crossover slightly earlier (B=97) while M64 persistent TMA takes B>=512.
            w4a16_direct_b_cliff: 16,
            w4a4_m16_min_b: 97,
            w4a4_m64_min_b: 512,
            enable_pdl_graph_chaining: true,
            max_spec_k_single_stream: 8,
            max_spec_k_concurrent: 16,
            max_verify_rows: 1_024,
            dflash2_tree_width: 16,
        }
    }

    /// Compute-to-bandwidth ratio in SMs per TB/s (`188 / 1.597 ≈ 117.72`, `+24%` vs RTX 5090).
    pub fn compute_to_bw_ratio_sms_per_tbps(&self) -> f64 {
        if self.server_bandwidth_gbps <= 0.0 {
            return 0.0;
        }
        self.sm_count as f64 / (self.server_bandwidth_gbps / 1_000.0)
    }

    /// Selects the optimal MoE kernel family for `batch_rows` on RTX PRO 6000.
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

    /// Computes DFlash2 verify width `K` (`8..=16`) across `C = 1..=64` active slots up to
    /// `max_verify_rows` (`1,024` verify rows on 96 GB PRO 6000).
    pub fn recommended_spec_k(&self, active_slots: usize, max_scratch_rows: usize) -> usize {
        let c = active_slots.max(1);
        let cap = if c == 1 {
            self.max_spec_k_single_stream
        } else {
            self.max_spec_k_concurrent
        };
        let row_budget = max_scratch_rows.min(self.max_verify_rows);
        [16usize, 12, 8, 6, 4, 2]
            .into_iter()
            .find(|&k| k <= cap && c * k <= row_budget)
            .unwrap_or(1)
    }

    /// Returns the kernel boundaries chained via `GRIDDEPCONTROL` (PDL) inside CUDA Graphs.
    pub fn pdl_chained_boundaries(&self) -> &'static [&'static str] {
        if self.enable_pdl_graph_chaining {
            PRO6000_PDL_CHAINED_BOUNDARIES
        } else {
            &[]
        }
    }
}
