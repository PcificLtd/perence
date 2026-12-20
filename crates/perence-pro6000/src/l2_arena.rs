use qwen4_core::NUM_FULL_ATTENTION_LAYERS;
use serde::{Deserialize, Serialize};

pub const WIDE_L2_THRESHOLD_BYTES: usize = 64 * 1024 * 1024;
pub const PRO6000_SHARED_EXPERT_40L_NVFP4_BYTES: usize = 67_500 * 1024;
pub const PRO6000_MIN_UNPINNED_GEMM_HEADROOM_BYTES: usize = 32 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ColdWeightCachePolicy {
    EvictFirst,
    Normal,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum L2ArenaMode {
    SsmOnly,
    SsmPlusSharedExpert,
    SsmPlusHotRouted,
    SharedExpertOnly,
    Unpinned,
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
            "shared" | "shared-only" | "shared_only" => Some(Self::SharedExpertOnly),
            "unpinned" | "off" | "none" => Some(Self::Unpinned),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::SsmOnly => "ssm-only",
            Self::SsmPlusSharedExpert => "ssm-shared",
            Self::SsmPlusHotRouted => "ssm-hot-routed",
            Self::SharedExpertOnly => "shared",
            Self::Unpinned => "unpinned",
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
    pub fn with_live_hw_cap(mut self, hw_max_persisting_l2_bytes: usize) -> Self {
        self.hw_max_persisting_l2_bytes = hw_max_persisting_l2_bytes.min(self.total_l2_bytes);
        self
    }

    pub fn effective_persisting_cap_bytes(&self) -> usize {
        let headroom_cap = self
            .total_l2_bytes
            .saturating_sub(self.min_unpinned_gemm_headroom_bytes);
        self.hw_max_persisting_l2_bytes.min(headroom_cap)
    }
}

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
        L2ArenaMode::SharedExpertOnly => {
            let shared_expert_bytes = PRO6000_SHARED_EXPERT_40L_NVFP4_BYTES.min(cap);
            if shared_expert_bytes > 0 {
                return L2ResidencyDirective::PinSsmPlusSharedExpert {
                    ssm_bytes: 0,
                    shared_expert_bytes,
                    total_pinned_bytes: shared_expert_bytes,
                    cold_experts: ColdWeightCachePolicy::EvictFirst,
                };
            }
        }
        L2ArenaMode::Unpinned => {}
    }

    L2ResidencyDirective::Unpinned {
        cold_experts: ColdWeightCachePolicy::EvictFirst,
    }
}

pub fn pro6000_gdn_l2_subtile_max_b(total_l2_bytes: usize, bf16_deep: bool) -> usize {
    if total_l2_bytes >= crate::RTX_PRO_6000_L2_BYTES {
        10_240
    } else if total_l2_bytes >= WIDE_L2_THRESHOLD_BYTES {
        if bf16_deep { 8_192 } else { 4_096 }
    } else {
        2_048
    }
}
