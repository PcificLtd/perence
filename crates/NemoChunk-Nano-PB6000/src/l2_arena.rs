use std::collections::{HashMap, VecDeque};
use std::ops::Range;

use crate::model_config::{
    GDP_CONV_KERNEL, GDP_N_V_HEADS, GDP_QK_HEAD_DIM, GDP_V_HEAD_DIM, HIDDEN_SIZE,
    MOE_EXPERT_HIDDEN_DIM, MOE_EXPERT_LATENT_DIM, MOE_NUM_EXPERTS, NUM_GDP_BLOCKS, NUM_MOE_BLOCKS,
};
use serde::{Deserialize, Serialize};

use crate::vram_planner::gdp_state_bytes_per_slot;

pub const PRO6000_MIN_UNPINNED_GEMM_HEADROOM_BYTES: usize = 32 * 1024 * 1024;

pub const ONE_LATENT_EXPERT_NVFP4_BYTES: usize =
    2 * (MOE_EXPERT_HIDDEN_DIM * MOE_EXPERT_LATENT_DIM / 16) * 9;

pub const LATENT_PROJECTIONS_28L_NVFP4_BYTES: usize =
    NUM_MOE_BLOCKS * 2 * (MOE_EXPERT_LATENT_DIM * HIDDEN_SIZE / 16) * 9;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ColdWeightCachePolicy {

    EvictFirst,
    Normal,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum L2ArenaMode {
    GdpOnly,
    GdpPlusLatentAndShared,
    GdpPlusHotRouted,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum L2ResidencyDirective {
    PinGdpOnly {
        active_gdp_bytes: usize,
        pinned_slots: usize,
        unpinned_gemm_headroom_bytes: usize,
        cold_experts: ColdWeightCachePolicy,
    },
    PinGdpPlusLatentAndShared {
        active_gdp_bytes: usize,
        latent_and_shared_bytes: usize,
        total_pinned_bytes: usize,
        unpinned_gemm_headroom_bytes: usize,
        cold_experts: ColdWeightCachePolicy,
    },
    PinGdpPlusHotRouted {
        active_gdp_bytes: usize,
        hot_routed_bytes: usize,
        tracked_expert_ids: Vec<u16>,
        total_pinned_bytes: usize,
        unpinned_gemm_headroom_bytes: usize,
        cold_experts: ColdWeightCachePolicy,
    },
}

#[derive(Debug, Clone)]
pub struct HotExpertTracker {
    window_limit: usize,
    history: VecDeque<Vec<u16>>,
    counts: HashMap<u16, usize>,
}

impl HotExpertTracker {
    pub fn new(window_limit: usize) -> Self {
        Self {
            window_limit: window_limit.max(4),
            history: VecDeque::new(),
            counts: HashMap::new(),
        }
    }

    pub fn record(&mut self, experts: &[u16]) {
        let filtered: Vec<u16> = experts
            .iter()
            .copied()
            .filter(|&id| (id as usize) < MOE_NUM_EXPERTS)
            .collect();
        for &id in &filtered {
            *self.counts.entry(id).or_insert(0) += 1;
        }
        self.history.push_back(filtered);
        while self.history.len() > self.window_limit {
            if let Some(oldest) = self.history.pop_front() {
                for id in oldest {
                    if let Some(c) = self.counts.get_mut(&id) {
                        *c = c.saturating_sub(1);
                        if *c == 0 {
                            self.counts.remove(&id);
                        }
                    }
                }
            }
        }
    }

    pub fn top_hot(&self, limit: usize) -> Vec<u16> {
        let mut entries: Vec<(u16, usize)> = self.counts.iter().map(|(&k, &v)| (k, v)).collect();
        entries.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        entries.into_iter().take(limit).map(|(id, _)| id).collect()
    }
}

#[derive(Debug, Clone)]
pub struct Pro6000L2ArenaPlanner {
    total_l2_bytes: usize,
    max_persisting_bytes: usize,
    min_unpinned_headroom: usize,
    tracker: HotExpertTracker,
}

impl Pro6000L2ArenaPlanner {
    pub fn new(total_l2_bytes: usize, live_max_persisting_l2_bytes: usize) -> Self {
        let min_unpinned_headroom = PRO6000_MIN_UNPINNED_GEMM_HEADROOM_BYTES.min(total_l2_bytes / 2);
        let safe_cap = live_max_persisting_l2_bytes
            .min(total_l2_bytes.saturating_sub(min_unpinned_headroom));
        Self {
            total_l2_bytes,
            max_persisting_bytes: safe_cap,
            min_unpinned_headroom,
            tracker: HotExpertTracker::new(64),
        }
    }

    pub fn record_routed_experts(&mut self, expert_ids: &[u16]) {
        self.tracker.record(expert_ids);
    }

    pub fn plan(
        &self,
        mode: L2ArenaMode,
        active_slots: usize,
        pinned_hint_experts: &[u16],
    ) -> L2ResidencyDirective {
        let slot_bytes = gdp_state_bytes_per_slot();
        let max_slots_fit = (self.max_persisting_bytes / slot_bytes.max(1)).max(1);
        let pinned_slots = active_slots.clamp(1, max_slots_fit);
        let active_gdp_bytes = (pinned_slots * slot_bytes).min(self.max_persisting_bytes);
        let remaining_budget = self.max_persisting_bytes.saturating_sub(active_gdp_bytes);

        match mode {
            L2ArenaMode::GdpOnly => L2ResidencyDirective::PinGdpOnly {
                active_gdp_bytes,
                pinned_slots,
                unpinned_gemm_headroom_bytes: self.total_l2_bytes.saturating_sub(active_gdp_bytes),
                cold_experts: ColdWeightCachePolicy::EvictFirst,
            },
            L2ArenaMode::GdpPlusLatentAndShared => {

                let latent_and_shared_bytes = remaining_budget.min(
                    LATENT_PROJECTIONS_28L_NVFP4_BYTES.max(16 * 1024 * 1024),
                );
                let total_pinned_bytes = active_gdp_bytes + latent_and_shared_bytes;
                let unpinned_gemm_headroom_bytes =
                    self.total_l2_bytes.saturating_sub(total_pinned_bytes);
                debug_assert!(unpinned_gemm_headroom_bytes >= self.min_unpinned_headroom);
                L2ResidencyDirective::PinGdpPlusLatentAndShared {
                    active_gdp_bytes,
                    latent_and_shared_bytes,
                    total_pinned_bytes,
                    unpinned_gemm_headroom_bytes,
                    cold_experts: ColdWeightCachePolicy::EvictFirst,
                }
            }
            L2ArenaMode::GdpPlusHotRouted => {
                let max_experts_fit = remaining_budget / ONE_LATENT_EXPERT_NVFP4_BYTES.max(1);
                let mut tracked = self.tracker.top_hot(max_experts_fit.max(2));
                for &hint in pinned_hint_experts {
                    if !tracked.contains(&hint) && tracked.len() < max_experts_fit.max(2) {
                        tracked.push(hint);
                    }
                }
                let hot_routed_bytes =
                    (tracked.len() * ONE_LATENT_EXPERT_NVFP4_BYTES).min(remaining_budget);
                let total_pinned_bytes = active_gdp_bytes + hot_routed_bytes;
                let unpinned_gemm_headroom_bytes =
                    self.total_l2_bytes.saturating_sub(total_pinned_bytes);
                debug_assert!(unpinned_gemm_headroom_bytes >= self.min_unpinned_headroom);
                L2ResidencyDirective::PinGdpPlusHotRouted {
                    active_gdp_bytes,
                    hot_routed_bytes,
                    tracked_expert_ids: tracked,
                    total_pinned_bytes,
                    unpinned_gemm_headroom_bytes,
                    cold_experts: ColdWeightCachePolicy::EvictFirst,
                }
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SlotMajorL2Window {
    pub base_offset: usize,
    pub pin_bytes: usize,
    pub pinned_complete_slots: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SlotMajorGdpArenaLayout {
    pub max_slots: usize,
    pub num_layers: usize,
    ssm_bytes_per_layer: usize,
    conv_bytes_per_layer: usize,
    layer_stride_bytes: usize,
}

impl SlotMajorGdpArenaLayout {
    pub const fn for_pro6000(max_slots: usize) -> Self {
        let ssm = GDP_N_V_HEADS * GDP_V_HEAD_DIM * GDP_QK_HEAD_DIM * 2;
        let conv_channels = GDP_N_V_HEADS * GDP_QK_HEAD_DIM
            + GDP_N_V_HEADS * 3 * GDP_QK_HEAD_DIM
            + GDP_N_V_HEADS * 3 * GDP_V_HEAD_DIM;
        let conv = (GDP_CONV_KERNEL - 1) * conv_channels * 2;
        let raw = ssm + conv;

        let layer_stride_bytes = raw.div_ceil(256) * 256;
        Self {
            max_slots,
            num_layers: NUM_GDP_BLOCKS,
            ssm_bytes_per_layer: ssm,
            conv_bytes_per_layer: conv,
            layer_stride_bytes,
        }
    }

    #[inline]
    pub const fn bytes_per_layer_per_slot(&self) -> usize {
        self.layer_stride_bytes
    }

    #[inline]
    pub const fn bytes_per_slot_all_layers(&self) -> usize {
        self.num_layers * self.layer_stride_bytes
    }

    #[inline]
    pub const fn total_arena_bytes(&self) -> usize {
        self.max_slots * self.bytes_per_slot_all_layers()
    }

    #[inline]
    pub const fn slot_layer_range(&self, slot: usize, layer: usize) -> Range<usize> {
        let start = slot * self.bytes_per_slot_all_layers() + layer * self.layer_stride_bytes;
        start..(start + self.ssm_bytes_per_layer + self.conv_bytes_per_layer)
    }

    pub fn plan_persisting_window(
        &self,
        active_slots: usize,
        max_persist_bytes: usize,
    ) -> SlotMajorL2Window {
        let slot_bytes = self.bytes_per_slot_all_layers().max(1);
        let max_fit = (max_persist_bytes / slot_bytes).max(1).min(self.max_slots.max(1));
        let pinned_complete_slots = active_slots.clamp(1, max_fit);
        let pin_bytes = (pinned_complete_slots * slot_bytes).min(max_persist_bytes);
        SlotMajorL2Window {
            base_offset: 0,
            pin_bytes,
            pinned_complete_slots,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ShortcutMoePreloadPlan {
    pub router_runs_before_mixer: bool,
    pub depends_on_mixer_output: bool,
    pub preloaded_experts: usize,
    pub overlapped_preload_ms: f64,
    pub exposed_expert_wait_ms: f64,
}

impl ShortcutMoePreloadPlan {

    pub fn plan_for_layer(
        num_experts: usize,
        mixer_ms: f64,
        router_ms: f64,
        preload_ms: f64,
    ) -> Self {
        let available_overlap_ms = (mixer_ms - router_ms).max(0.0);
        let overlapped_preload_ms = preload_ms.min(available_overlap_ms);
        let exposed_expert_wait_ms = (preload_ms - overlapped_preload_ms).max(0.0);
        Self {
            router_runs_before_mixer: true,
            depends_on_mixer_output: false,
            preloaded_experts: num_experts,
            overlapped_preload_ms,
            exposed_expert_wait_ms,
        }
    }
}
