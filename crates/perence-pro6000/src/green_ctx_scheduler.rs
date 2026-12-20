use qwen4_kernels::backend::GreenContextPartitionPlan;
use serde::{Deserialize, Serialize};

pub const PRO6000_LADDER_COMPUTE_SMS: [u32; 8] = [16, 32, 48, 64, 80, 96, 112, 128];

pub const DEFAULT_RAGGED_INLINE_MAX_TOKENS: usize = 512;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SmPartitionProfile {
    FullGpu,
    LightMixed,
    HeavyMixed,
    MegaPrefillMixed,
    Ladder(u32),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PreallocatedProfileSlot {
    pub profile: SmPartitionProfile,
    pub compute_sms: u32,
    pub decode_sms: u32,
    pub partition_plan: Option<GreenContextPartitionPlan>,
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
        } else if sm_count >= 32 {
            (
                make_slot(SmPartitionProfile::LightMixed, align_down_8(total / 4).max(8)),
                make_slot(
                    SmPartitionProfile::HeavyMixed,
                    align_down_8((total * 2) / 5).max(8),
                ),
                make_slot(
                    SmPartitionProfile::MegaPrefillMixed,
                    align_down_8(total / 2).max(8),
                ),
            )
        } else {
            (
                PreallocatedProfileSlot {
                    profile: SmPartitionProfile::LightMixed,
                    compute_sms: total,
                    decode_sms: 0,
                    partition_plan: None,
                },
                PreallocatedProfileSlot {
                    profile: SmPartitionProfile::HeavyMixed,
                    compute_sms: total,
                    decode_sms: 0,
                    partition_plan: None,
                },
                PreallocatedProfileSlot {
                    profile: SmPartitionProfile::MegaPrefillMixed,
                    compute_sms: total,
                    decode_sms: 0,
                    partition_plan: None,
                },
            )
        };

        let ladder = PRO6000_LADDER_COMPUTE_SMS.map(|c_sms| {
            if sm_count >= 180 {
                make_slot(SmPartitionProfile::Ladder(c_sms), c_sms)
            } else if sm_count >= 32 {
                let scaled = align_down_8((total * c_sms) / 188).clamp(8, total.saturating_sub(8));
                make_slot(SmPartitionProfile::Ladder(c_sms), scaled)
            } else {
                PreallocatedProfileSlot {
                    profile: SmPartitionProfile::Ladder(c_sms),
                    compute_sms: total,
                    decode_sms: 0,
                    partition_plan: None,
                }
            }
        });

        Self {
            total_sms: sm_count,
            ragged_inline_max_tokens: DEFAULT_RAGGED_INLINE_MAX_TOKENS,
            profiles: [full, light, heavy, mega],
            ladder,
            active_profile: SmPartitionProfile::FullGpu,
        }
    }

    pub fn slot(&self, profile: SmPartitionProfile) -> PreallocatedProfileSlot {
        match profile {
            SmPartitionProfile::FullGpu => self.profiles[0],
            SmPartitionProfile::LightMixed => self.profiles[1],
            SmPartitionProfile::HeavyMixed => self.profiles[2],
            SmPartitionProfile::MegaPrefillMixed => self.profiles[3],
            SmPartitionProfile::Ladder(req_c) => self
                .ladder
                .iter()
                .copied()
                .min_by_key(|s| s.compute_sms.abs_diff(req_c))
                .unwrap_or(self.profiles[0]),
        }
    }
}
