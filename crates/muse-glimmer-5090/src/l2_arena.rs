use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ColdWeightCachePolicy {
    EvictFirst,
    Normal,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum L2ResidencyDirective {
    PinTargetAndDraftSwa {
        target_swa_bytes: usize,
        draft_swa_bytes: usize,
        cold_weights: ColdWeightCachePolicy,
    },
    PinSharedPrefixGlobalKv {
        bytes: usize,
        cold_weights: ColdWeightCachePolicy,
    },
    Unpinned {
        cold_weights: ColdWeightCachePolicy,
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
    pub fn effective_persisting_cap_bytes(&self) -> usize {
        let headroom_cap = self
            .total_l2_bytes
            .saturating_sub(self.min_unpinned_gemm_headroom_bytes);
        self.hw_max_persisting_l2_bytes.min(headroom_cap)
    }
}

pub fn plan_muse_l2_residency(
    cfg: &L2ArenaConfig,
    active_slots: usize,
    target_swa_bytes_per_slot: usize,
    draft_swa_bytes_per_slot: usize,
    shared_prefix_global_kv_bytes: usize,
) -> L2ResidencyDirective {
    let cap = cfg.effective_persisting_cap_bytes();
    if cap == 0 {
        return L2ResidencyDirective::Unpinned {
            cold_weights: ColdWeightCachePolicy::Normal,
        };
    }

    if active_slots == 1 {
        let target = target_swa_bytes_per_slot.min(cap);
        let draft = draft_swa_bytes_per_slot.min(cap.saturating_sub(target));
        if target > 0 {
            return L2ResidencyDirective::PinTargetAndDraftSwa {
                target_swa_bytes: target,
                draft_swa_bytes: draft,
                cold_weights: ColdWeightCachePolicy::EvictFirst,
            };
        }
    }

    if active_slots >= 2 && shared_prefix_global_kv_bytes > 0 {
        return L2ResidencyDirective::PinSharedPrefixGlobalKv {
            bytes: shared_prefix_global_kv_bytes.min(cap),
            cold_weights: ColdWeightCachePolicy::EvictFirst,
        };
    }

    L2ResidencyDirective::Unpinned {
        cold_weights: ColdWeightCachePolicy::EvictFirst,
    }
}
