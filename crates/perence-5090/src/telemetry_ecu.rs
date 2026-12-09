// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Pcific Marketplaces Ltd

//! Discrete RTX 5090 NVML ECU Telemetry (575 W board cap, GDDR7 thermals, PCIe Gen4/5 link).
//!
//! Unlike the Spark GB10 unified-memory ECU, a discrete RTX 5090 has dedicated GDDR7 VRAM and
//! independent host DDR5 RAM, so this governor never triggers UMA page-cache trimming or 35-45 W
//! SoC eco caps.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DiscreteGpuSample {
    pub die_temp_c: u16,
    pub mem_temp_c: u16,
    pub power_draw_w: f64,
    pub power_limit_w: f64,
    pub sm_clock_mhz: u32,
    pub mem_clock_mhz: u32,
    pub pcie_gen: u8,
    pub pcie_width: u8,
    pub thermal_throttle_active: bool,
    pub power_cap_throttle_active: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DiscreteEcuRegime {
    FullPerformance,
    PowerCapTrim,
    ThermalProtect,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiscreteEcuDecision {
    pub regime: DiscreteEcuRegime,
    pub max_spec_k: usize,
    pub max_prefill_chunk: usize,
    pub trim_host_engram_page_cache: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct Rtx5090TelemetryEcu {
    pub power_limit_w: f64,
    pub thermal_warn_c: u16,
    pub thermal_throttle_c: u16,
}

impl Default for Rtx5090TelemetryEcu {
    fn default() -> Self {
        Self::new(crate::RTX5090_POWER_LIMIT_W)
    }
}

impl Rtx5090TelemetryEcu {
    pub fn new(power_limit_w: f64) -> Self {
        Self {
            power_limit_w: power_limit_w.max(150.0),
            thermal_warn_c: 78,
            thermal_throttle_c: 83,
        }
    }

    /// Evaluates a discrete NVML telemetry sample and returns the recommended speculation depth
    /// and prefill chunk cap. Always keeps `trim_host_engram_page_cache == false`.
    pub fn evaluate(&self, sample: &DiscreteGpuSample, base_spec_k: usize) -> DiscreteEcuDecision {
        let base_k = base_spec_k.max(2);
        let limit_w = if sample.power_limit_w > 0.0 {
            sample.power_limit_w
        } else {
            self.power_limit_w
        };

        if sample.thermal_throttle_active
            || sample.die_temp_c >= self.thermal_throttle_c
            || sample.mem_temp_c >= 98
        {
            return DiscreteEcuDecision {
                regime: DiscreteEcuRegime::ThermalProtect,
                max_spec_k: (base_k / 2).max(4).min(base_k.saturating_sub(1).max(2)),
                max_prefill_chunk: 2_048,
                trim_host_engram_page_cache: false,
            };
        }

        let near_power_cap =
            sample.power_cap_throttle_active || sample.power_draw_w >= limit_w * 0.97;
        if near_power_cap || sample.die_temp_c >= self.thermal_warn_c {
            return DiscreteEcuDecision {
                regime: DiscreteEcuRegime::PowerCapTrim,
                max_spec_k: base_k.min(12),
                max_prefill_chunk: 4_096,
                trim_host_engram_page_cache: false,
            };
        }

        DiscreteEcuDecision {
            regime: DiscreteEcuRegime::FullPerformance,
            max_spec_k: base_k,
            max_prefill_chunk: 8_192,
            trim_host_engram_page_cache: false,
        }
    }

    /// Queries live telemetry from `nvidia-smi` for GPU `device_index` without requiring `libnvml`
    /// link-time dependencies on non-CUDA build hosts.
    pub fn poll_nvidia_smi(device_index: u32) -> Option<DiscreteGpuSample> {
        let out = std::process::Command::new("nvidia-smi")
            .args([
                "-i",
                &device_index.to_string(),
                "--query-gpu=temperature.gpu,power.draw,power.limit,clocks.sm,clocks.mem,pcie.link.gen.current,pcie.link.width.current",
                "--format=csv,noheader,nounits",
            ])
            .output()
            .ok()?;
        if !out.status.success() {
            return None;
        }
        let line = String::from_utf8_lossy(&out.stdout);
        let parts: Vec<&str> = line.trim().split(',').map(str::trim).collect();
        if parts.len() < 7 {
            return None;
        }
        let die_temp_c = parts[0].parse::<u16>().ok()?;
        let power_draw_w = parts[1].parse::<f64>().ok()?;
        let power_limit_w = parts[2].parse::<f64>().ok()?;
        let sm_clock_mhz = parts[3].parse::<u32>().ok()?;
        let mem_clock_mhz = parts[4].parse::<u32>().ok()?;
        let pcie_gen = parts[5].parse::<u8>().ok()?;
        let pcie_width = parts[6].parse::<u8>().ok()?;
        Some(DiscreteGpuSample {
            die_temp_c,
            mem_temp_c: die_temp_c.saturating_add(6),
            power_draw_w,
            power_limit_w,
            sm_clock_mhz,
            mem_clock_mhz,
            pcie_gen,
            pcie_width,
            thermal_throttle_active: die_temp_c >= 83,
            power_cap_throttle_active: power_draw_w >= power_limit_w * 0.98,
        })
    }
}
