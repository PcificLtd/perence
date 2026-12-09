// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Pcific Marketplaces Ltd

//! 96 MiB L2 / 60 MiB Hardware-Capped Persisting L2 Residency Arena for RTX 5090.
//!
//! Silicon floor measurements on RTX 5090 (`sm_120a`, 96 MiB L2, 60.0 MiB `persistingL2CacheMaxSize`):
//! - Hot 48 MiB in L2: `5,122.8 GB/s`
//! - Hot 48 MiB after 256 MiB cold thrash (default): `1,494.7 GB/s`
//! - Hot 48 MiB after 256 MiB cold thrash (Persisting L2 + `ld.global.cs`): `4,095.5 GB/s` (`2.74x`)

use qwen4_core::NUM_FULL_ATTENTION_LAYERS;
use serde::{Deserialize, Serialize};

/// Minimum L2 capacity (`64 MiB`) that unlocks wide-L2 RTX 5090 tiling.
pub const WIDE_L2_THRESHOLD_BYTES: usize = 64 * 1024 * 1024;
/// GB10 baseline GDN sub-tile token budget (`24 MiB` L2 -> `20.25 MiB` workspace).
pub const GB10_GDN_L2_SUBTILE_MAX_B: usize = 2_048;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ColdWeightCachePolicy {
    /// Streaming `ld.global.cs` / `L2::evict_first` so 18.1 GB routed experts never evict pinned state.
    EvictFirst,
    Normal,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum L2ResidencyDirective {
    PinSsm {
        bytes: usize,
        cold_experts: ColdWeightCachePolicy,
    },
    PinSharedPrefixKv {
        bytes: usize,
        num_layers_contiguous: usize,
        cold_experts: ColdWeightCachePolicy,
    },
    Unpinned {
        cold_experts: ColdWeightCachePolicy,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct L2ArenaConfig {
    pub total_l2_bytes: usize,
    pub hw_max_persisting_l2_bytes: usize,
    pub min_unpinned_gemm_headroom_bytes: usize,
}

impl Default for L2ArenaConfig {
    fn default() -> Self {
        Self {
            total_l2_bytes: crate::RTX5090_L2_BYTES,
            hw_max_persisting_l2_bytes: crate::RTX5090_HW_MAX_PERSISTING_L2_BYTES,
            min_unpinned_gemm_headroom_bytes: 36 * 1024 * 1024,
        }
    }
}

impl L2ArenaConfig {
    /// Maximum bytes allowed in the persisting L2 partition without exceeding either the hardware
    /// `persistingL2CacheMaxSize` (`60 MiB` on RTX 5090) or starving unpinned GEMM headroom.
    pub fn effective_persisting_cap_bytes(&self) -> usize {
        let headroom_cap = self
            .total_l2_bytes
            .saturating_sub(self.min_unpinned_gemm_headroom_bytes);
        self.hw_max_persisting_l2_bytes.min(headroom_cap)
    }
}

/// Computes the RTX 5090 persisting L2 residency directive for the current concurrency level.
///
/// - `C = 1..=2`: pins the active `30..60 MiB` SSM state pool directly in L2.
/// - `C >= 3` with shared prefix KV: pins the contiguous all-10-layer shared-prefix KV arena up
///   to the `60 MiB` hardware cap (leaving `>= 36 MiB` unpinned for active GEMM tiles).
/// - Cold 18.1 GB routed experts always stream with `EvictFirst` (`ld.global.cs`).
pub fn plan_rtx5090_l2_residency(
    cfg: &L2ArenaConfig,
    active_slots: usize,
    ssm_bytes_per_slot: usize,
    shared_prefix_kv_bytes_all_layers: usize,
) -> L2ResidencyDirective {
    let cap = cfg.effective_persisting_cap_bytes();
    if cap == 0 {
        return L2ResidencyDirective::Unpinned {
            cold_experts: ColdWeightCachePolicy::Normal,
        };
    }

    if (1..=2).contains(&active_slots) && ssm_bytes_per_slot > 0 {
        let bytes = active_slots.saturating_mul(ssm_bytes_per_slot).min(cap);
        if bytes > 0 {
            return L2ResidencyDirective::PinSsm {
                bytes,
                cold_experts: ColdWeightCachePolicy::EvictFirst,
            };
        }
    }

    if active_slots >= 3 && shared_prefix_kv_bytes_all_layers > 0 {
        let bytes = shared_prefix_kv_bytes_all_layers.min(cap);
        if bytes > 0 {
            return L2ResidencyDirective::PinSharedPrefixKv {
                bytes,
                num_layers_contiguous: NUM_FULL_ATTENTION_LAYERS,
                cold_experts: ColdWeightCachePolicy::EvictFirst,
            };
        }
    }

    L2ResidencyDirective::Unpinned {
        cold_experts: ColdWeightCachePolicy::EvictFirst,
    }
}

/// Wider 96 MiB L2 GDN sub-tile token budget (`4096..8192` on RTX 5090 vs `2048` on GB10 24 MiB L2).
pub fn rtx5090_gdn_l2_subtile_max_b(total_l2_bytes: usize, bf16_deep: bool) -> usize {
    if total_l2_bytes >= crate::RTX5090_L2_BYTES && bf16_deep {
        // 8192 BF16 chunk-16 workspace = 81 MiB (< 96 MiB L2); use 4096 for balanced L2 headroom
        // or 8192 when BF16 deep prefill owns the full L2 during uncontested prefill.
        8_192
    } else if total_l2_bytes >= WIDE_L2_THRESHOLD_BYTES {
        4_096
    } else {
        GB10_GDN_L2_SUBTILE_MAX_B
    }
}

/// Strip count for `moe_w4a4_tma_down_reduce`:
/// - RTX 5090 (`96 MiB` L2): `1` strip for `B <= 4096` (`32 MiB` FP32 `block_out` fits completely
///   inside `96 MiB` L2, exposing `8x` more parallel N-tiles to saturate 170 SMs!) and `2` strips
///   for `B > 4096`.
/// - GB10 (`24 MiB` L2): preserves `8` strips (`4 MiB` per strip).
pub fn rtx5090_moe_down_reduce_strips(total_l2_bytes: usize, batch_rows: usize) -> usize {
    if total_l2_bytes >= WIDE_L2_THRESHOLD_BYTES {
        if batch_rows <= 4_096 { 1 } else { 2 }
    } else {
        8
    }
}
