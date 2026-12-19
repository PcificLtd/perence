use serde::{Deserialize, Serialize};

pub const DEFAULT_RAGGED_INLINE_MAX_TOKENS: usize = 512;
pub const HEAVY_MIXED_PREFILL_THRESHOLD_TOKENS: usize = 4_096;
pub const MEGA_PREFILL_THRESHOLD_TOKENS: usize = 65_536;
pub const RTX5090_LADDER_COMPUTE_SMS: [u32; 6] = [24, 40, 56, 64, 80, 96];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SmPartitionProfile {
    FullGpu,
    TinyMixed,
    LightMixed,
    BalancedMixed,
    HeavyMixed,
    MegaPrefillMixed,
    MaxMixed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MixedDispatchMode {
    FullGpuSolo,
    RaggedInline,
    GreenContextOverlap(SmPartitionProfile),
    SerializedChunked,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GreenContextPartitionPlan {
    pub compute_sms: u32,
    pub decode_sms: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PreallocatedProfileSlot {
    pub profile: SmPartitionProfile,
    pub compute_sms: u32,
    pub decode_sms: u32,
    pub partition_plan: Option<GreenContextPartitionPlan>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OverlapDecisionInputs {
    pub active_decode_slots: usize,
    pub prefill_tokens: usize,
    pub has_vision_vit: bool,
}

#[derive(Debug, Clone)]
pub struct GreenCtxSchedulerBank {
    pub total_sms: usize,
    pub ragged_inline_max_tokens: usize,
    pub profiles: [PreallocatedProfileSlot; 7],
    pub active_profile: SmPartitionProfile,
}

#[inline]
fn align_down_8(n: u32) -> u32 {
    (n / 8) * 8
}

impl GreenCtxSchedulerBank {
    pub fn preallocate_for_sm_count(sm_count: usize) -> Self {
        let total = sm_count as u32;
        let full = PreallocatedProfileSlot {
            profile: SmPartitionProfile::FullGpu,
            compute_sms: total,
            decode_sms: 0,
            partition_plan: None,
        };
        let make_slot = |profile: SmPartitionProfile, compute_sms: u32| {
            let decode_sms = total.saturating_sub(compute_sms);
            PreallocatedProfileSlot {
                profile,
                compute_sms,
                decode_sms,
                partition_plan: (compute_sms >= 8 && decode_sms >= 8).then_some(
                    GreenContextPartitionPlan {
                        compute_sms,
                        decode_sms,
                    },
                ),
            }
        };

        let (tiny, light, balanced, heavy, mega, max_p) = if (160..180).contains(&sm_count) {
            (
                make_slot(SmPartitionProfile::TinyMixed, RTX5090_LADDER_COMPUTE_SMS[0]),
                make_slot(SmPartitionProfile::LightMixed, RTX5090_LADDER_COMPUTE_SMS[1]),
                make_slot(SmPartitionProfile::BalancedMixed, RTX5090_LADDER_COMPUTE_SMS[2]),
                make_slot(SmPartitionProfile::HeavyMixed, RTX5090_LADDER_COMPUTE_SMS[3]),
                make_slot(SmPartitionProfile::MegaPrefillMixed, RTX5090_LADDER_COMPUTE_SMS[4]),
                make_slot(SmPartitionProfile::MaxMixed, RTX5090_LADDER_COMPUTE_SMS[5]),
            )
        } else if sm_count >= 180 {
            (
                make_slot(SmPartitionProfile::TinyMixed, 32),
                make_slot(SmPartitionProfile::LightMixed, 48),
                make_slot(SmPartitionProfile::BalancedMixed, 64),
                make_slot(SmPartitionProfile::HeavyMixed, 80),
                make_slot(SmPartitionProfile::MegaPrefillMixed, 96),
                make_slot(SmPartitionProfile::MaxMixed, 112),
            )
        } else {
            (
                make_slot(SmPartitionProfile::TinyMixed, align_down_8(total / 6).max(8)),
                make_slot(SmPartitionProfile::LightMixed, align_down_8(total / 4).max(8)),
                make_slot(SmPartitionProfile::BalancedMixed, align_down_8(total / 3).max(8)),
                make_slot(SmPartitionProfile::HeavyMixed, align_down_8((total * 2) / 5).max(8)),
                make_slot(SmPartitionProfile::MegaPrefillMixed, align_down_8(total / 2).max(8)),
                make_slot(SmPartitionProfile::MaxMixed, align_down_8((total * 3) / 5).max(8)),
            )
        };

        Self {
            total_sms: sm_count,
            ragged_inline_max_tokens: DEFAULT_RAGGED_INLINE_MAX_TOKENS,
            profiles: [full, tiny, light, balanced, heavy, mega, max_p],
            active_profile: SmPartitionProfile::FullGpu,
        }
    }

    pub const fn rung_count(&self) -> usize {
        6
    }

    pub fn slot_for(&self, profile: SmPartitionProfile) -> PreallocatedProfileSlot {
        match profile {
            SmPartitionProfile::FullGpu => self.profiles[0],
            SmPartitionProfile::TinyMixed => self.profiles[1],
            SmPartitionProfile::LightMixed => self.profiles[2],
            SmPartitionProfile::BalancedMixed => self.profiles[3],
            SmPartitionProfile::HeavyMixed => self.profiles[4],
            SmPartitionProfile::MegaPrefillMixed => self.profiles[5],
            SmPartitionProfile::MaxMixed => self.profiles[6],
        }
    }

    pub fn profile_index(profile: SmPartitionProfile) -> i32 {
        match profile {
            SmPartitionProfile::FullGpu => 0,
            SmPartitionProfile::TinyMixed => 1,
            SmPartitionProfile::LightMixed => 2,
            SmPartitionProfile::BalancedMixed => 3,
            SmPartitionProfile::HeavyMixed => 4,
            SmPartitionProfile::MegaPrefillMixed => 5,
            SmPartitionProfile::MaxMixed => 6,
        }
    }

    pub fn decide(&mut self, input: OverlapDecisionInputs) -> MixedDispatchMode {
        if input.active_decode_slots == 0 || (input.prefill_tokens == 0 && !input.has_vision_vit) {
            self.active_profile = SmPartitionProfile::FullGpu;
            return MixedDispatchMode::FullGpuSolo;
        }
        if !input.has_vision_vit && input.prefill_tokens <= self.ragged_inline_max_tokens {
            self.active_profile = SmPartitionProfile::FullGpu;
            return MixedDispatchMode::RaggedInline;
        }
        let profile = if input.prefill_tokens >= MEGA_PREFILL_THRESHOLD_TOKENS {
            if input.active_decode_slots <= 2 {
                SmPartitionProfile::MaxMixed
            } else if input.active_decode_slots <= 8 {
                SmPartitionProfile::MegaPrefillMixed
            } else {
                SmPartitionProfile::HeavyMixed
            }
        } else if input.has_vision_vit || input.prefill_tokens >= HEAVY_MIXED_PREFILL_THRESHOLD_TOKENS {
            if input.active_decode_slots <= 2 {
                SmPartitionProfile::MegaPrefillMixed
            } else if input.active_decode_slots <= 8 {
                SmPartitionProfile::HeavyMixed
            } else {
                SmPartitionProfile::BalancedMixed
            }
        } else if input.active_decode_slots >= 9 {
            SmPartitionProfile::TinyMixed
        } else if input.active_decode_slots >= 5 {
            SmPartitionProfile::LightMixed
        } else {
            SmPartitionProfile::BalancedMixed
        };
        let slot = self.slot_for(profile);
        if slot.partition_plan.is_some() {
            self.active_profile = profile;
            MixedDispatchMode::GreenContextOverlap(profile)
        } else {
            self.active_profile = SmPartitionProfile::FullGpu;
            MixedDispatchMode::SerializedChunked
        }
    }
}
