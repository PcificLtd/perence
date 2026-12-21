use qwen4_core::NUM_FULL_ATTENTION_LAYERS;
use serde::{Deserialize, Serialize};

pub const WIDE_L2_THRESHOLD_BYTES: usize = 64 * 1024 * 1024;
pub const GB10_GDN_L2_SUBTILE_MAX_B: usize = 2_048;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ColdWeightCachePolicy {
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
    pub fn effective_persisting_cap_bytes(&self) -> usize {
        let headroom_cap = self
            .total_l2_bytes
            .saturating_sub(self.min_unpinned_gemm_headroom_bytes);
        self.hw_max_persisting_l2_bytes.min(headroom_cap)
    }
}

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

pub fn rtx5090_gdn_l2_subtile_max_b(total_l2_bytes: usize, bf16_deep: bool) -> usize {
    if total_l2_bytes >= crate::RTX5090_L2_BYTES && bf16_deep {
        8_192
    } else if total_l2_bytes >= WIDE_L2_THRESHOLD_BYTES {
        4_096
    } else {
        GB10_GDN_L2_SUBTILE_MAX_B
    }
}
