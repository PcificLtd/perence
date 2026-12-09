// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Pcific Marketplaces Ltd

//! Dynamic Green Context SM Scheduler for RTX 5090 (170 SMs).
//!
//! Pre-allocates the static bank of SM partition profiles at startup inside the scheduler so the
//! serving loop pays zero `cuGreenCtxCreate` / `cuGreenCtxDestroy` latency:
//! - `FullGpu`: `170 / 0` SMs (pure decode or solo prefill)
//! - `LightMixed`: `40 / 130` SMs (measured `1.00x` decode speed + `1.61x` overlap on RTX 5090)
//! - `HeavyMixed`: `72 / 98` SMs (measured `1.00x` decode speed + `1.61x` overlap for long prefill / ViT)
//!
//! Short prompts (`<= 512` tokens) stay on V15 inline ragged batching; BW-bound prefill MoE
//! (`BW+BW` contention measured `1.24x..1.77x` decode slowdown) and spinlock kernels are gated off.

use qwen4_kernels::backend::GreenContextPartitionPlan;
use serde::{Deserialize, Serialize};

/// Default short-prompt threshold (`512` tokens) below which V15 ragged inline mixing beats
/// spatial Green Context stream handoff overhead.
pub const DEFAULT_RAGGED_INLINE_MAX_TOKENS: usize = 512;
/// Prompt length above which `HeavyMixed` (`72/98`) is preferred over `LightMixed` (`40/130`).
pub const HEAVY_MIXED_PREFILL_THRESHOLD_TOKENS: usize = 4_096;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SmPartitionProfile {
    /// Full 170 SMs (no split): pure decode or pure solo prefill.
    FullGpu,
    /// Light mixed split (`40` prefill compute SMs / `130` decode BW SMs on RTX 5090).
    LightMixed,
    /// Heavy mixed split (`72` prefill compute SMs / `98` decode BW SMs on RTX 5090).
    HeavyMixed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MixedDispatchMode {
    FullGpuSolo,
    /// Short prompts (`<= 512` tokens) fuse inline via V15 ragged batching.
    RaggedInline,
    /// Long compute-bound prefill / ViT overlaps spatially with decode via pre-allocated Green Context.
    GreenContextOverlap(SmPartitionProfile),
    /// Serialized chunked prefill when BW+BW contention or spinlock safety gate forbids overlap.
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

/// Scheduler-owned pre-allocated bank of Green Context SM partition profiles.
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
    /// Pre-allocates the static bank of SM partition profiles for `sm_count` at startup.
    ///
    /// On 170-SM RTX 5090, this builds:
    /// - `FullGpu`: `170 / 0`
    /// - `LightMixed`: `40 / 130` (8-SM aligned; decode retains 130 SMs for 1.73 TB/s GDDR7)
    /// - `HeavyMixed`: `72 / 98` (8-SM aligned; decode retains 98 SMs for 1.73 TB/s GDDR7)
    pub fn preallocate_for_sm_count(sm_count: usize) -> Self {
        let total = sm_count as u32;
        let full = PreallocatedProfileSlot {
            profile: SmPartitionProfile::FullGpu,
            compute_sms: total,
            decode_sms: 0,
            partition_plan: None,
        };

        let (light, heavy) = if sm_count >= 160 {
            // RTX 5090 (170 SMs) / RTX PRO 6000 (188 SMs): measured 98..138 SMs saturate full
            // 1.73 TB/s GDDR7 bus with 1.00x decode speed while 40..72 SMs crunch prefill/ViT.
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

    /// Selects the phase-aware dispatch mode for the next scheduler tick, enforcing both the
    /// `BW+BW` GDDR7 contention gate and the spinlock-free safety gate.
    pub fn decide_dispatch(&mut self, inputs: OverlapDecisionInputs) -> MixedDispatchMode {
        if inputs.active_decode_slots == 0
            || (inputs.prefill_tokens == 0 && !inputs.has_vision_vit)
        {
            self.active_profile = SmPartitionProfile::FullGpu;
            return MixedDispatchMode::FullGpuSolo;
        }

        // Short prompts fuse inline via V15 ragged mixing with zero Green Context handoff cost.
        if !inputs.has_vision_vit && inputs.prefill_tokens <= self.ragged_inline_max_tokens {
            self.active_profile = SmPartitionProfile::FullGpu;
            return MixedDispatchMode::RaggedInline;
        }

        // Hard safety & contention gates:
        // 1. Spinlock kernels must never run inside a reduced-SM Green Context (deadlock risk).
        // 2. BW-bound prefill MoE overlaps as BW+BW (measured 1.24x..1.77x decode ITL penalty
        //    and 1.00x..1.03x zero wall speedup on RTX 5090).
        if inputs.kernel_has_spinlock || inputs.is_bw_bound_prefill_moe {
            self.active_profile = SmPartitionProfile::FullGpu;
            return MixedDispatchMode::SerializedChunked;
        }

        let target = if inputs.has_vision_vit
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

/// Live CUDA Green Context handle bank pre-allocated inside the scheduler at startup.
#[cfg(feature = "cuda")]
pub struct CudaGreenCtxSchedulerBank {
    pub plan: GreenCtxSchedulerBank,
    pub light_mixed: Option<qwen4_kernels::backend::CudaGreenContextPair>,
    pub heavy_mixed: Option<qwen4_kernels::backend::CudaGreenContextPair>,
}

#[cfg(feature = "cuda")]
impl CudaGreenCtxSchedulerBank {
    /// Pre-allocates real `CUgreenCtx` stream pairs for `LightMixed` and `HeavyMixed` once at
    /// scheduler startup so mixed prefill+decode transitions are zero-allocation pointer swaps.
    pub fn preallocate(backend: &qwen4_kernels::backend::CudaBackend) -> anyhow::Result<Self> {
        use qwen4_kernels::backend::ComputeBackend as _;
        let props = backend.device_properties();
        let plan = GreenCtxSchedulerBank::preallocate_for_sm_count(props.sm_count);
        let light_mixed = match plan.slot(SmPartitionProfile::LightMixed).partition_plan {
            Some(p) => backend.create_green_context_pair(p).ok(),
            None => None,
        };
        let heavy_mixed = match plan.slot(SmPartitionProfile::HeavyMixed).partition_plan {
            Some(p) => backend.create_green_context_pair(p).ok(),
            None => None,
        };
        Ok(Self {
            plan,
            light_mixed,
            heavy_mixed,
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
        }
    }
}
