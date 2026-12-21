use qwen4_kernels::backend::GreenContextPartitionPlan;
use serde::{Deserialize, Serialize};

pub const DEFAULT_RAGGED_INLINE_MAX_TOKENS: usize = 512;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SmPartitionProfile {
    FullGpu,
    LightMixed,
    HeavyMixed,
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
    pub profiles: [PreallocatedProfileSlot; 3],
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

        let (light, heavy) = if sm_count >= 160 {
            let light_compute = 40u32;
            let light_decode = total.saturating_sub(light_compute);
            let heavy_compute = 72u32;
            let heavy_decode = total.saturating_sub(heavy_compute);
            (
                PreallocatedProfileSlot {
                    profile: SmPartitionProfile::LightMixed,
                    compute_sms: light_compute,
                    decode_sms: light_decode,
                    partition_plan: Some(GreenContextPartitionPlan {
                        compute_sms: light_compute,
                        decode_sms: light_decode,
                    }),
                },
                PreallocatedProfileSlot {
                    profile: SmPartitionProfile::HeavyMixed,
                    compute_sms: heavy_compute,
                    decode_sms: heavy_decode,
                    partition_plan: Some(GreenContextPartitionPlan {
                        compute_sms: heavy_compute,
                        decode_sms: heavy_decode,
                    }),
                },
            )
        } else if sm_count >= 32 {
            let light_compute = align_down_8(total / 4).max(8);
            let light_decode = total.saturating_sub(light_compute);
            let heavy_compute = align_down_8((total * 2) / 5).max(8);
            let heavy_decode = total.saturating_sub(heavy_compute);
            (
                PreallocatedProfileSlot {
                    profile: SmPartitionProfile::LightMixed,
                    compute_sms: light_compute,
                    decode_sms: light_decode,
                    partition_plan: (light_decode >= 8).then_some(GreenContextPartitionPlan {
                        compute_sms: light_compute,
                        decode_sms: light_decode,
                    }),
                },
                PreallocatedProfileSlot {
                    profile: SmPartitionProfile::HeavyMixed,
                    compute_sms: heavy_compute,
                    decode_sms: heavy_decode,
                    partition_plan: (heavy_decode >= 8).then_some(GreenContextPartitionPlan {
                        compute_sms: heavy_compute,
                        decode_sms: heavy_decode,
                    }),
                },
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
            )
        };

        Self {
            total_sms: sm_count,
            ragged_inline_max_tokens: DEFAULT_RAGGED_INLINE_MAX_TOKENS,
            profiles: [full, light, heavy],
            active_profile: SmPartitionProfile::FullGpu,
        }
    }

    pub fn slot(&self, profile: SmPartitionProfile) -> PreallocatedProfileSlot {
        match profile {
            SmPartitionProfile::FullGpu => self.profiles[0],
            SmPartitionProfile::LightMixed => self.profiles[1],
            SmPartitionProfile::HeavyMixed => self.profiles[2],
        }
    }
}
