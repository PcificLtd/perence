use std::collections::BTreeSet;

use anyhow::{Result, ensure};

pub const DEFAULT_PERSISTING_CAP_BYTES: u64 = 39_321_600;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum L2AccessProperty {
    Normal,
    Persisting,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct L2DeviceLimits {
    pub physical_l2_bytes: u64,
    pub persisting_l2_max_bytes: u64,
    pub access_policy_max_window_bytes: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum L2PinClass {
    GdpRecurrentFp32,
    Kv,
    Snapshot,
    Vision,
    GdpConv,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct L2PinRequest {
    pub class: L2PinClass,
    pub offset: u64,
    pub bytes: u64,
    pub stream_id: u32,
    pub hot: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct L2Window {
    pub offset: u64,
    pub bytes: u64,
    pub stream_id: u32,
    pub hit_prop: L2AccessProperty,
    pub miss_prop: L2AccessProperty,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct L2Plan {
    pub budget_bytes: u64,
    pub miss_prop: L2AccessProperty,
    pub windows: Vec<L2Window>,
    pub reset_streams: Vec<u32>,
}

#[derive(Clone, Copy, Debug)]
pub struct L2ArenaPlanner {
    limits: L2DeviceLimits,
    persisting_cap_bytes: u64,
    budget_bytes: u64,
}

impl L2ArenaPlanner {
    pub fn new(limits: L2DeviceLimits) -> Result<Self> {
        Self::with_persisting_cap(limits, DEFAULT_PERSISTING_CAP_BYTES)
    }

    pub fn with_persisting_cap(limits: L2DeviceLimits, persisting_cap_bytes: u64) -> Result<Self> {
        ensure!(
            limits.physical_l2_bytes > 0,
            "physical L2 size must be nonzero"
        );
        ensure!(
            limits.persisting_l2_max_bytes > 0,
            "persisting L2 maximum must be nonzero"
        );
        ensure!(
            limits.access_policy_max_window_bytes > 0,
            "access-policy window must be nonzero"
        );
        ensure!(
            persisting_cap_bytes > 0,
            "persisting L2 cap must be nonzero"
        );
        let budget_bytes = physical_budget(limits)
            .min(limits.persisting_l2_max_bytes)
            .min(persisting_cap_bytes);
        ensure!(budget_bytes > 0, "persisting L2 budget must be nonzero");
        Ok(Self {
            limits,
            persisting_cap_bytes,
            budget_bytes,
        })
    }

    pub fn limits(&self) -> L2DeviceLimits {
        self.limits
    }

    pub fn persisting_cap_bytes(&self) -> u64 {
        self.persisting_cap_bytes
    }

    pub fn clamp_readback(&self, actual: L2DeviceLimits) -> Result<Self> {
        Self::with_persisting_cap(
            L2DeviceLimits {
                physical_l2_bytes: self.limits.physical_l2_bytes.min(actual.physical_l2_bytes),
                persisting_l2_max_bytes: self
                    .limits
                    .persisting_l2_max_bytes
                    .min(actual.persisting_l2_max_bytes),
                access_policy_max_window_bytes: self
                    .limits
                    .access_policy_max_window_bytes
                    .min(actual.access_policy_max_window_bytes),
            },
            self.persisting_cap_bytes,
        )
    }

    pub fn validate_readback(&self, actual: L2DeviceLimits, plan: &L2Plan) -> Result<()> {
        ensure!(
            actual.physical_l2_bytes > 0,
            "physical L2 size must be nonzero"
        );
        ensure!(
            actual.persisting_l2_max_bytes > 0,
            "persisting L2 maximum must be nonzero"
        );
        ensure!(
            actual.access_policy_max_window_bytes > 0,
            "access-policy window must be nonzero"
        );
        let budget = physical_budget(actual)
            .min(actual.persisting_l2_max_bytes)
            .min(self.persisting_cap_bytes);
        ensure!(
            plan.budget_bytes <= budget,
            "L2 readback reduces the persisting budget"
        );
        ensure!(
            plan.miss_prop == L2AccessProperty::Normal,
            "L2 miss property must remain Normal"
        );
        for window in &plan.windows {
            ensure!(
                window.miss_prop == L2AccessProperty::Normal,
                "L2 window miss property must remain Normal"
            );
            ensure!(
                window.bytes <= actual.access_policy_max_window_bytes,
                "L2 readback reduces the access-policy window"
            );
            let end = window
                .offset
                .checked_add(window.bytes)
                .ok_or_else(|| anyhow::anyhow!("L2 readback range overflows"))?;
            ensure!(
                end <= actual.physical_l2_bytes,
                "L2 window exceeds physical L2"
            );
        }
        Ok(())
    }

    pub fn plan(&self, requests: &[L2PinRequest]) -> Result<L2Plan> {
        let mut windows = Vec::new();
        let mut reset_streams = BTreeSet::new();
        let mut total_bytes = 0u64;
        for request in requests {
            ensure!(
                request.class == L2PinClass::GdpRecurrentFp32,
                "only hot FP32 GDP recurrent state can be pinned"
            );
            ensure!(request.hot, "cold GDP recurrent state cannot be pinned");
            ensure!(request.bytes > 0, "L2 pin size must be nonzero");
            let end = request
                .offset
                .checked_add(request.bytes)
                .ok_or_else(|| anyhow::anyhow!("L2 pin range overflows"))?;
            ensure!(
                end <= self.limits.physical_l2_bytes,
                "L2 pin range exceeds physical L2"
            );
            total_bytes = total_bytes
                .checked_add(request.bytes)
                .ok_or_else(|| anyhow::anyhow!("L2 plan size overflows"))?;
            ensure!(
                total_bytes <= self.budget_bytes,
                "L2 pin requests exceed the persisting budget"
            );
            reset_streams.insert(request.stream_id);
            let mut offset = request.offset;
            let mut remaining = request.bytes;
            while remaining > 0 {
                let bytes = remaining.min(self.limits.access_policy_max_window_bytes);
                windows.push(L2Window {
                    offset,
                    bytes,
                    stream_id: request.stream_id,
                    hit_prop: L2AccessProperty::Persisting,
                    miss_prop: L2AccessProperty::Normal,
                });
                offset += bytes;
                remaining -= bytes;
            }
        }
        Ok(L2Plan {
            budget_bytes: self.budget_bytes,
            miss_prop: L2AccessProperty::Normal,
            windows,
            reset_streams: reset_streams.into_iter().collect(),
        })
    }
}

fn physical_budget(limits: L2DeviceLimits) -> u64 {
    limits.physical_l2_bytes / 4 * 3 + (limits.physical_l2_bytes % 4) * 3 / 4
}
