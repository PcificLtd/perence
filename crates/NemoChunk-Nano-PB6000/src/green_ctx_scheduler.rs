use serde::{Deserialize, Serialize};

pub const PRO6000_LADDER_COMPUTE_SMS: [u32; 8] = [16, 32, 48, 64, 80, 96, 112, 128];
pub const DEFAULT_RAGGED_INLINE_MAX_TOKENS: usize = 512;
pub const HEAVY_MIXED_PREFILL_THRESHOLD_TOKENS: usize = 4_096;
pub const MEGA_PREFILL_THRESHOLD_TOKENS: usize = 65_536;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct GreenContextPartitionPlan {
    pub compute_sms: u32,
    pub decode_sms: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SmPartitionProfile {
    FullGpu,
    LightMixed,
    HeavyMixed,
    MegaPrefillMixed,
    Ladder(u32),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MixedDispatchMode {
    FullGpuSolo,
    RaggedInline,
    GreenContextOverlap(SmPartitionProfile),
    SerializedChunked,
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
    pub is_bw_bound_prefill_moe: bool,
    pub kernel_has_spinlock: bool,
}

#[derive(Debug, Clone)]
pub struct GreenCtxSchedulerBank {
    pub total_sms: usize,
    pub ragged_inline_max_tokens: usize,
    pub profiles: [PreallocatedProfileSlot; 4],
    pub ladder: [PreallocatedProfileSlot; 8],
    pub active_profile: SmPartitionProfile,
}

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

        let (light, heavy, mega) = if sm_count >= 180 {
            (
                make_slot(SmPartitionProfile::LightMixed, 48),
                make_slot(SmPartitionProfile::HeavyMixed, 80),
                make_slot(SmPartitionProfile::MegaPrefillMixed, 96),
            )
        } else {
            let light_c = align_down_8(total / 4).max(8);
            let heavy_c = align_down_8((total * 2) / 5).max(8);
            let mega_c = align_down_8(total / 2).max(8);
            (
                make_slot(SmPartitionProfile::LightMixed, light_c),
                make_slot(SmPartitionProfile::HeavyMixed, heavy_c),
                make_slot(SmPartitionProfile::MegaPrefillMixed, mega_c),
            )
        };

        let mut ladder = [full; 8];
        for (idx, &compute_sms) in PRO6000_LADDER_COMPUTE_SMS.iter().enumerate() {
            let clamped = align_down_8(compute_sms.min(total.saturating_sub(8))).max(8);
            ladder[idx] = make_slot(SmPartitionProfile::Ladder(clamped), clamped);
        }

        Self {
            total_sms: sm_count,
            ragged_inline_max_tokens: DEFAULT_RAGGED_INLINE_MAX_TOKENS,
            profiles: [full, light, heavy, mega],
            ladder,
            active_profile: SmPartitionProfile::FullGpu,
        }
    }

    pub fn slot_for(&self, profile: SmPartitionProfile) -> PreallocatedProfileSlot {
        match profile {
            SmPartitionProfile::FullGpu => self.profiles[0],
            SmPartitionProfile::LightMixed => self.profiles[1],
            SmPartitionProfile::HeavyMixed => self.profiles[2],
            SmPartitionProfile::MegaPrefillMixed => self.profiles[3],
            SmPartitionProfile::Ladder(compute_sms) => self
                .ladder
                .iter()
                .copied()
                .min_by_key(|slot| slot.compute_sms.abs_diff(compute_sms))
                .unwrap_or(self.profiles[0]),
        }
    }

    pub fn decide(&mut self, input: OverlapDecisionInputs) -> MixedDispatchMode {

        if input.active_decode_slots == 0 || (input.prefill_tokens == 0 && !input.has_vision_vit) {
            self.active_profile = SmPartitionProfile::FullGpu;
            return MixedDispatchMode::FullGpuSolo;
        }

        if input.kernel_has_spinlock || input.is_bw_bound_prefill_moe {
            self.active_profile = SmPartitionProfile::FullGpu;
            return MixedDispatchMode::SerializedChunked;
        }

        if !input.has_vision_vit && input.prefill_tokens <= self.ragged_inline_max_tokens {
            self.active_profile = SmPartitionProfile::FullGpu;
            return MixedDispatchMode::RaggedInline;
        }

        let profile = if input.prefill_tokens >= MEGA_PREFILL_THRESHOLD_TOKENS {
            SmPartitionProfile::MegaPrefillMixed
        } else if input.has_vision_vit
            || input.prefill_tokens >= HEAVY_MIXED_PREFILL_THRESHOLD_TOKENS
        {
            SmPartitionProfile::HeavyMixed
        } else {
            SmPartitionProfile::LightMixed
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
