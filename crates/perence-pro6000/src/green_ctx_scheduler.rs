// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Pcific Marketplaces Ltd

//! 188-SM Dynamic Green Context SM Scheduler for NVIDIA RTX PRO 6000 Blackwell Server Edition.
//!
//! Pre-allocates the full 8-SM-step Green Context ladder at startup so the serving loop pays zero
//! `cuGreenCtxCreate` / `cuGreenCtxDestroy` latency while keeping 96% to 100% of all 188 SMs busy:
//! - `FullGpu`: `188 / 0` SMs (solo decode or solo prefill)
//! - Full 8-SM ladder: `16/172`, `32/156`, `48/140`, `64/124`, `80/108`, `96/92`, `112/76`, `128/60`
//!   (where `60..64` decode SMs already saturate the measured 1,459 GB/s ECC GDDR7 bus, freeing up
//!   to 128 SMs for compute-bound prefill and ViT!).
//! - Legacy tier aliases (`LightMixed` = `48/140`, `HeavyMixed` = `80/108`, `MegaPrefillMixed` =
//!   `96/92`) remain mapped directly onto the pre-allocated ladder.
//!
//! Enforces spinlock and `BW+BW` prefill-MoE safety gates identical to `perence-5090`.

use qwen4_kernels::backend::GreenContextPartitionPlan;
use serde::{Deserialize, Serialize};

/// Canonical 8-SM-step compute-SM ladder on 188-SM RTX PRO 6000 (`16/172` through `128/60`).
pub const PRO6000_LADDER_COMPUTE_SMS: [u32; 8] = [16, 32, 48, 64, 80, 96, 112, 128];

/// Short-prompt threshold (`512` tokens) below which inline ragged mixing beats Green Context handoff.
pub const DEFAULT_RAGGED_INLINE_MAX_TOKENS: usize = 512;
/// Prompt length above which `HeavyMixed` (`80/108`) replaces `LightMixed` (`48/140`).
pub const HEAVY_MIXED_PREFILL_THRESHOLD_TOKENS: usize = 4_096;
/// Giant prompt threshold (`64K` tokens) above which `MegaPrefillMixed` (`96/92`) drains `64K..1M`
/// prefills faster while preserving `92` decode SMs.
pub const MEGA_PREFILL_THRESHOLD_TOKENS: usize = 65_536;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SmPartitionProfile {
    /// Full 188 SMs (`188 / 0`): pure decode or solo prefill.
    FullGpu,
    /// Light mixed split (`48 / 140` on 188-SM PRO 6000).
    LightMixed,
    /// Heavy mixed split (`80 / 108` on 188-SM PRO 6000) for long prefill or ViT vision lane.
    HeavyMixed,
    /// Giant prefill split (`96 / 92` on 188-SM PRO 6000) for `64K..1M` context ingestion.
    MegaPrefillMixed,
    /// Explicit rung on the 8-SM ladder indexed by `compute_sms` (`16, 32, 48, 64, 80, 96, 112, 128`).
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

/// Scheduler-owned pre-allocated bank of 188-SM Green Context partition profiles including the
/// full 8-rung 8-SM ladder (`16/172` through `128/60`).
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
    /// Pre-allocates the static bank of SM partition profiles for `sm_count` at startup.
    ///
    /// On 188-SM RTX PRO 6000:
    /// - `FullGpu`: `188 / 0`
    /// - `LightMixed`: `48 / 140`
    /// - `HeavyMixed`: `80 / 108`
    /// - `MegaPrefillMixed`: `96 / 92`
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

    /// Selects the tightest rung from the full 8-SM ladder (`16/172` .. `128/60`) given active
    /// decode concurrency, queued prefill tokens, and live ViT status.
    pub fn decide_dispatch_ladder(&mut self, inputs: OverlapDecisionInputs) -> MixedDispatchMode {
        if inputs.active_decode_slots == 0
            || (inputs.prefill_tokens == 0 && !inputs.has_vision_vit)
        {
            self.active_profile = SmPartitionProfile::FullGpu;
            return MixedDispatchMode::FullGpuSolo;
        }
        if !inputs.has_vision_vit && inputs.prefill_tokens <= self.ragged_inline_max_tokens {
            self.active_profile = SmPartitionProfile::FullGpu;
            return MixedDispatchMode::RaggedInline;
        }
        if inputs.kernel_has_spinlock || inputs.is_bw_bound_prefill_moe {
            self.active_profile = SmPartitionProfile::FullGpu;
            return MixedDispatchMode::SerializedChunked;
        }
        let eff_pf = if inputs.has_vision_vit {
            inputs.prefill_tokens.max(4_096)
        } else {
            inputs.prefill_tokens
        };
        let target_compute_sms: u32 = match inputs.active_decode_slots {
            1..=2 => {
                if eff_pf >= 4_096 {
                    128
                } else if eff_pf >= 2_048 {
                    112
                } else {
                    96
                }
            }
            3..=4 => {
                if eff_pf >= 4_096 {
                    128
                } else if eff_pf >= 2_048 {
                    112
                } else {
                    80
                }
            }
            5..=8 => {
                if eff_pf >= 16_384 {
                    112
                } else if eff_pf >= 4_096 {
                    96
                } else {
                    80
                }
            }
            9..=16 => {
                if eff_pf >= 16_384 {
                    80
                } else if eff_pf >= 4_096 {
                    64
                } else {
                    48
                }
            }
            17..=32 => {
                if eff_pf >= 8_192 {
                    48
                } else {
                    32
                }
            }
            _ => 16,
        };
        let target = SmPartitionProfile::Ladder(target_compute_sms);
        if self.slot(target).partition_plan.is_some() {
            self.active_profile = target;
            MixedDispatchMode::GreenContextOverlap(target)
        } else {
            self.active_profile = SmPartitionProfile::FullGpu;
            MixedDispatchMode::SerializedChunked
        }
    }

    /// Selects the phase-aware dispatch mode for the next scheduler tick, enforcing both the
    /// `BW+BW` GDDR7 contention gate and the spinlock-free safety gate.
    pub fn decide_dispatch(&mut self, inputs: OverlapDecisionInputs) -> MixedDispatchMode {
        if inputs.active_decode_slots == 0
            || (inputs.prefill_tokens == 0 && !inputs.has_vision_vit)
        {
            self.active_profile = SmPartitionProfile::FullGpu;
            return MixedDispatchMode::FullGpuSolo;
        }

        if !inputs.has_vision_vit && inputs.prefill_tokens <= self.ragged_inline_max_tokens {
            self.active_profile = SmPartitionProfile::FullGpu;
            return MixedDispatchMode::RaggedInline;
        }

        if inputs.kernel_has_spinlock || inputs.is_bw_bound_prefill_moe {
            self.active_profile = SmPartitionProfile::FullGpu;
            return MixedDispatchMode::SerializedChunked;
        }

        let target = if inputs.prefill_tokens >= MEGA_PREFILL_THRESHOLD_TOKENS {
            SmPartitionProfile::MegaPrefillMixed
        } else if inputs.has_vision_vit
            || inputs.prefill_tokens > HEAVY_MIXED_PREFILL_THRESHOLD_TOKENS
        {
            SmPartitionProfile::HeavyMixed
        } else {
            SmPartitionProfile::LightMixed
        };

        if self.slot(target).partition_plan.is_some() {
            self.active_profile = target;
            MixedDispatchMode::GreenContextOverlap(target)
        } else {
            self.active_profile = SmPartitionProfile::FullGpu;
            MixedDispatchMode::SerializedChunked
        }
    }
}

/// Live CUDA Green Context handle bank pre-allocated inside the scheduler at startup, holding all
/// 8 rungs of the 8-SM ladder (`16/172` .. `128/60`) with zero runtime context creation cost.
#[cfg(feature = "cuda")]
pub struct CudaGreenCtxSchedulerBank {
    pub plan: GreenCtxSchedulerBank,
    pub light_mixed: Option<qwen4_kernels::backend::CudaGreenContextPair>,
    pub heavy_mixed: Option<qwen4_kernels::backend::CudaGreenContextPair>,
    pub mega_prefill_mixed: Option<qwen4_kernels::backend::CudaGreenContextPair>,
    pub ladder: [Option<qwen4_kernels::backend::CudaGreenContextPair>; 8],
}

#[cfg(feature = "cuda")]
impl CudaGreenCtxSchedulerBank {
    pub fn preallocate(backend: &qwen4_kernels::backend::CudaBackend) -> anyhow::Result<Self> {
        use qwen4_kernels::backend::ComputeBackend as _;
        let props = backend.device_properties();
        let plan = GreenCtxSchedulerBank::preallocate_for_sm_count(props.sm_count);
        let alloc = |profile: SmPartitionProfile| match plan.slot(profile).partition_plan {
            Some(p) => backend.create_green_context_pair(p).ok(),
            None => None,
        };
        let light_mixed = alloc(SmPartitionProfile::LightMixed);
        let heavy_mixed = alloc(SmPartitionProfile::HeavyMixed);
        let mega_prefill_mixed = alloc(SmPartitionProfile::MegaPrefillMixed);
        let ladder = PRO6000_LADDER_COMPUTE_SMS.map(|c| alloc(SmPartitionProfile::Ladder(c)));
        Ok(Self {
            plan,
            light_mixed,
            heavy_mixed,
            mega_prefill_mixed,
            ladder,
        })
    }

    pub fn active_pair(
        &self,
        profile: SmPartitionProfile,
    ) -> Option<&qwen4_kernels::backend::CudaGreenContextPair> {
        match profile {
            SmPartitionProfile::FullGpu => None,
            SmPartitionProfile::LightMixed => self.light_mixed.as_ref(),
            SmPartitionProfile::HeavyMixed => self.heavy_mixed.as_ref(),
            SmPartitionProfile::MegaPrefillMixed => self.mega_prefill_mixed.as_ref(),
            SmPartitionProfile::Ladder(req_c) => PRO6000_LADDER_COMPUTE_SMS
                .iter()
                .enumerate()
                .min_by_key(|&(_, &c)| c.abs_diff(req_c))
                .and_then(|(idx, _)| self.ladder[idx].as_ref()),
        }
    }
}
