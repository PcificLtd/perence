// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Pcific Marketplaces Ltd

//! 128 MiB L2 Persisting Residency Arena for NVIDIA RTX PRO 6000 Blackwell Server Edition.
//!
//! Supports three A/B-testable single/low-concurrency residency modes plus high-concurrency
//! shared-prefix KV pinning, always enforcing `min_unpinned_gemm_headroom_bytes` (`32 MiB`) and
//! clamping to live hardware-queried `CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE`:
//! - [`L2ArenaMode::SsmOnly`]: pins `1..=3` active slots (`30..=90 MiB`) SSM state, leaving
//!   generous unpinned L2 for intra-layer routed-expert reuse and single-strip TMA down-reduce.
//! - [`L2ArenaMode::SsmPlusSharedExpert`]: pins `30 MiB` SSM + contiguous 40-layer Shared Expert
//!   / router slice (up to `67.5 MiB` NVFP4 total, clamped to persisting cap) with `EvictFirst`
//!   (`ld.global.cs`) on cold routed experts.
//! - [`L2ArenaMode::SsmPlusHotRouted`]: pins `30 MiB` SSM + a contiguous hot-routed expert staging
//!   arena driven by [`HotExpertTracker`] with sliding-window frequency tracking and hysteresis.

use std::collections::{HashSet, VecDeque};

use qwen4_core::NUM_FULL_ATTENTION_LAYERS;
use serde::{Deserialize, Serialize};

/// Minimum L2 capacity (`64 MiB`) that unlocks wide-L2 Blackwell tiling.
pub const WIDE_L2_THRESHOLD_BYTES: usize = 64 * 1024 * 1024;
/// Total NVFP4 Shared Expert weight footprint across all 40 Qwen4 layers (`~67.5 MiB`).
pub const PRO6000_SHARED_EXPERT_40L_NVFP4_BYTES: usize = 67_500 * 1024;
/// Minimum unpinned L2 headroom (`32 MiB`) reserved for active GEMM tiles and TMA down-reduce.
pub const PRO6000_MIN_UNPINNED_GEMM_HEADROOM_BYTES: usize = 32 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ColdWeightCachePolicy {
    /// Streaming `ld.global.cs` / `L2::evict_first` so 18.1 GB cold routed experts never evict pinned state.
    EvictFirst,
    Normal,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum L2ArenaMode {
    /// Pins `1..=3` active slots (`30..=90 MiB`) SSM state; leaves wide unpinned L2 for Trick 1.
    SsmOnly,
    /// Pins `30 MiB` SSM + contiguous 40-layer Shared Expert / router slice up to persisting cap.
    SsmPlusSharedExpert,
    /// Pins `30 MiB` SSM + contiguous hot-routed expert staging arena driven by [`HotExpertTracker`].
    SsmPlusHotRouted,
}

impl L2ArenaMode {
    pub fn parse_str(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "ssm-only" | "ssm_only" | "ssm" => Some(Self::SsmOnly),
            "ssm-shared" | "ssm_shared" | "ssm-plus-shared-expert" => {
                Some(Self::SsmPlusSharedExpert)
            }
            "ssm-hot-routed" | "ssm_hot_routed" | "ssm-plus-hot-routed" => {
                Some(Self::SsmPlusHotRouted)
            }
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::SsmOnly => "ssm-only",
            Self::SsmPlusSharedExpert => "ssm-shared",
            Self::SsmPlusHotRouted => "ssm-hot-routed",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum L2ResidencyDirective {
    PinSsmOnly {
        ssm_bytes: usize,
        pinned_slots: usize,
        cold_experts: ColdWeightCachePolicy,
    },
    PinSsmPlusSharedExpert {
        ssm_bytes: usize,
        shared_expert_bytes: usize,
        total_pinned_bytes: usize,
        cold_experts: ColdWeightCachePolicy,
    },
    PinSsmPlusHotRouted {
        ssm_bytes: usize,
        hot_routed_bytes: usize,
        total_pinned_bytes: usize,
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
    pub mode: L2ArenaMode,
}

impl Default for L2ArenaConfig {
    fn default() -> Self {
        Self {
            total_l2_bytes: crate::RTX_PRO_6000_L2_BYTES,
            hw_max_persisting_l2_bytes: crate::RTX_PRO_6000_DEFAULT_PERSISTING_L2_BYTES,
            min_unpinned_gemm_headroom_bytes: PRO6000_MIN_UNPINNED_GEMM_HEADROOM_BYTES,
            mode: L2ArenaMode::SsmOnly,
        }
    }
}

impl L2ArenaConfig {
    /// Clamps `hw_max_persisting_l2_bytes` to the live hardware-queried
    /// `CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE` value reported by the CUDA driver.
    pub fn with_live_hw_cap(mut self, hw_max_persisting_l2_bytes: usize) -> Self {
        self.hw_max_persisting_l2_bytes = hw_max_persisting_l2_bytes.min(self.total_l2_bytes);
        self
    }

    /// Maximum bytes allowed in the persisting L2 partition without exceeding either live hardware
    /// `persistingL2CacheMaxSize` or starving `min_unpinned_gemm_headroom_bytes`.
    pub fn effective_persisting_cap_bytes(&self) -> usize {
        let headroom_cap = self
            .total_l2_bytes
            .saturating_sub(self.min_unpinned_gemm_headroom_bytes);
        self.hw_max_persisting_l2_bytes.min(headroom_cap)
    }
}

/// Repack directive emitted by [`HotExpertTracker`] only when the sliding-window hot expert set
/// shifts beyond the hysteresis threshold.
#[derive(Debug, Clone, PartialEq)]
pub struct HotExpertRepackPlan {
    pub step: u64,
    pub shift_fraction: f64,
    pub hot_experts_per_layer: Vec<Vec<u16>>,
}

/// Trick 2 rolling router-hit tracker with sliding-window frequency counting and hysteresis.
///
/// Tracks per-layer routed expert frequency over a sliding window of decode steps, selects the
/// top-K hottest experts per layer for a contiguous L2 staging arena, and only triggers an arena
/// repack when the hot set shifts by at least `repack_shift_threshold` AND at least
/// `min_steps_between_repacks` steps have elapsed since the previous pack (preventing thrash).
#[derive(Debug, Clone)]
pub struct HotExpertTracker {
    num_layers: usize,
    num_experts: usize,
    top_k_per_layer: usize,
    window_steps: usize,
    repack_shift_threshold: f64,
    min_steps_between_repacks: u64,
    counts: Vec<Vec<u32>>,
    history: VecDeque<Vec<Vec<u16>>>,
    active_hot: Vec<Vec<u16>>,
    step: u64,
    last_repack_step: Option<u64>,
    repack_count: u64,
}

impl HotExpertTracker {
    pub fn new(
        num_layers: usize,
        num_experts: usize,
        top_k_per_layer: usize,
        window_steps: usize,
        repack_shift_threshold: f64,
        min_steps_between_repacks: u64,
    ) -> Self {
        let num_layers = num_layers.max(1);
        let num_experts = num_experts.max(1);
        let top_k_per_layer = top_k_per_layer.clamp(1, num_experts);
        let window_steps = window_steps.max(1);
        Self {
            num_layers,
            num_experts,
            top_k_per_layer,
            window_steps,
            repack_shift_threshold: repack_shift_threshold.clamp(0.0, 1.0),
            min_steps_between_repacks,
            counts: vec![vec![0u32; num_experts]; num_layers],
            history: VecDeque::with_capacity(window_steps + 1),
            active_hot: Vec::new(),
            step: 0,
            last_repack_step: None,
            repack_count: 0,
        }
    }

    /// Records routed expert IDs selected across `0..num_layers` on the latest decode step.
    /// Returns `Some(HotExpertRepackPlan)` only on initial warmup completion or when the hot set
    /// shifts cleanly past the hysteresis threshold after the cooldown window.
    pub fn record_step(&mut self, layer_hits: &[&[u16]]) -> Option<HotExpertRepackPlan> {
        self.step = self.step.saturating_add(1);
        let mut step_snapshot = Vec::with_capacity(self.num_layers);
        for (layer_idx, counts_row) in self.counts.iter_mut().enumerate() {
            let hits = layer_hits.get(layer_idx).copied().unwrap_or(&[]);
            let mut valid = Vec::with_capacity(hits.len());
            for &eid in hits {
                let idx = eid as usize;
                if idx < self.num_experts {
                    counts_row[idx] = counts_row[idx].saturating_add(1);
                    valid.push(eid);
                }
            }
            step_snapshot.push(valid);
        }
        self.history.push_back(step_snapshot);

        if self.history.len() > self.window_steps
            && let Some(evicted) = self.history.pop_front()
        {
            for (layer_idx, hits) in evicted.into_iter().enumerate() {
                for eid in hits {
                    let c = &mut self.counts[layer_idx][eid as usize];
                    *c = c.saturating_sub(1);
                }
            }
        }

        // Wait until the initial sliding window is populated before packing the arena.
        if self.history.len() < self.window_steps {
            return None;
        }

        let candidate = self.compute_top_k();
        if self.active_hot.is_empty() {
            self.active_hot = candidate.clone();
            self.last_repack_step = Some(self.step);
            self.repack_count = self.repack_count.saturating_add(1);
            return Some(HotExpertRepackPlan {
                step: self.step,
                shift_fraction: 1.0,
                hot_experts_per_layer: candidate,
            });
        }

        if let Some(last) = self.last_repack_step
            && self.step.saturating_sub(last) < self.min_steps_between_repacks
        {
            return None;
        }

        let shift = self.compute_shift_fraction(&candidate);
        if shift >= self.repack_shift_threshold {
            self.active_hot = candidate.clone();
            self.last_repack_step = Some(self.step);
            self.repack_count = self.repack_count.saturating_add(1);
            Some(HotExpertRepackPlan {
                step: self.step,
                shift_fraction: shift,
                hot_experts_per_layer: candidate,
            })
        } else {
            None
        }
    }

    pub fn active_hot_set(&self) -> &[Vec<u16>] {
        &self.active_hot
    }

    pub fn repack_count(&self) -> u64 {
        self.repack_count
    }

    fn compute_top_k(&self) -> Vec<Vec<u16>> {
        self.counts
            .iter()
            .map(|row| {
                let mut pairs: Vec<(u32, u16)> = row
                    .iter()
                    .enumerate()
                    .map(|(eid, &cnt)| (cnt, eid as u16))
                    .collect();
                // Sort descending by hit count, deterministic ascending tie-break by expert id.
                pairs.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                pairs
                    .into_iter()
                    .take(self.top_k_per_layer)
                    .map(|(_, eid)| eid)
                    .collect()
            })
            .collect()
    }

    fn compute_shift_fraction(&self, candidate: &[Vec<u16>]) -> f64 {
        let mut total_slots = 0usize;
        let mut replaced_slots = 0usize;
        for (old_layer, new_layer) in self.active_hot.iter().zip(candidate.iter()) {
            let old_set: HashSet<u16> = old_layer.iter().copied().collect();
            for &eid in new_layer {
                total_slots += 1;
                if !old_set.contains(&eid) {
                    replaced_slots += 1;
                }
            }
        }
        if total_slots == 0 {
            0.0
        } else {
            replaced_slots as f64 / total_slots as f64
        }
    }
}

/// Computes the RTX PRO 6000 persisting L2 residency directive for the current concurrency level
/// and active [`L2ArenaMode`].
pub fn plan_pro6000_l2_residency(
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

    // At C >= 3 with a shared prefix KV arena, pin up to `cap` of contiguous 10-layer KV.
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

    if active_slots == 0 || ssm_bytes_per_slot == 0 {
        return L2ResidencyDirective::Unpinned {
            cold_experts: ColdWeightCachePolicy::EvictFirst,
        };
    }

    match cfg.mode {
        L2ArenaMode::SsmOnly => {
            if (1..=3).contains(&active_slots) {
                let ssm_bytes = active_slots.saturating_mul(ssm_bytes_per_slot).min(cap);
                return L2ResidencyDirective::PinSsmOnly {
                    ssm_bytes,
                    pinned_slots: active_slots,
                    cold_experts: ColdWeightCachePolicy::EvictFirst,
                };
            }
        }
        L2ArenaMode::SsmPlusSharedExpert => {
            if active_slots <= 2 {
                let ssm_bytes = ssm_bytes_per_slot.min(cap);
                let remaining = cap.saturating_sub(ssm_bytes);
                let shared_expert_bytes = PRO6000_SHARED_EXPERT_40L_NVFP4_BYTES.min(remaining);
                if shared_expert_bytes > 0 {
                    return L2ResidencyDirective::PinSsmPlusSharedExpert {
                        ssm_bytes,
                        shared_expert_bytes,
                        total_pinned_bytes: ssm_bytes + shared_expert_bytes,
                        cold_experts: ColdWeightCachePolicy::EvictFirst,
                    };
                }
                return L2ResidencyDirective::PinSsmOnly {
                    ssm_bytes,
                    pinned_slots: 1,
                    cold_experts: ColdWeightCachePolicy::EvictFirst,
                };
            }
        }
        L2ArenaMode::SsmPlusHotRouted => {
            if active_slots <= 2 {
                let ssm_bytes = ssm_bytes_per_slot.min(cap);
                let hot_routed_bytes = cap.saturating_sub(ssm_bytes);
                if hot_routed_bytes > 0 {
                    return L2ResidencyDirective::PinSsmPlusHotRouted {
                        ssm_bytes,
                        hot_routed_bytes,
                        total_pinned_bytes: ssm_bytes + hot_routed_bytes,
                        cold_experts: ColdWeightCachePolicy::EvictFirst,
                    };
                }
                return L2ResidencyDirective::PinSsmOnly {
                    ssm_bytes,
                    pinned_slots: 1,
                    cold_experts: ColdWeightCachePolicy::EvictFirst,
                };
            }
        }
    }

    L2ResidencyDirective::Unpinned {
        cold_experts: ColdWeightCachePolicy::EvictFirst,
    }
}

/// 128 MiB wide-L2 GDN sub-tile token budget (`10,240` tokens fits cleanly inside 128 MiB L2
/// so 9.6K prefill completes in 1 single sub-tile and 40K completes in 4 clean chunks!).
pub fn pro6000_gdn_l2_subtile_max_b(total_l2_bytes: usize, bf16_deep: bool) -> usize {
    if total_l2_bytes >= crate::RTX_PRO_6000_L2_BYTES {
        10_240
    } else if total_l2_bytes >= WIDE_L2_THRESHOLD_BYTES {
        if bf16_deep { 8_192 } else { 4_096 }
    } else {
        2_048
    }
}

/// Strip count for `moe_w4a4_tma_down_reduce` on 128 MiB L2:
/// - `1` strip up to `B <= 8_192` (`64 MiB` FP32 `block_out` fits comfortably inside 128 MiB L2,
///   exposing full parallel N-tile concurrency across all 188 SMs!).
/// - `2` strips above `8_192`.
pub fn pro6000_moe_down_reduce_strips(total_l2_bytes: usize, batch_rows: usize) -> usize {
    if total_l2_bytes >= crate::RTX_PRO_6000_L2_BYTES {
        if batch_rows <= 8_192 { 1 } else { 2 }
    } else if total_l2_bytes >= WIDE_L2_THRESHOLD_BYTES {
        if batch_rows <= 4_096 { 1 } else { 2 }
    } else {
        8
    }
}
