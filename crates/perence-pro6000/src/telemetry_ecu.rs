// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Pcific Marketplaces Ltd

//! Server Edition Passive-Cooled NVML ECU Telemetry for NVIDIA RTX PRO 6000 Blackwell
//! (`400 W..=600 W` configurable server chassis TDP, GDDR7 ECC thermals, PCIe Gen5 x16 link).
//!
//! Reads live `power.limit` from `nvidia-smi` (never hardcodes a consumer board cap like 575 W)
//! and adapts thermal/power-cap trimming smoothly across `400 W`, `450 W`, `500 W`, and `600 W`
//! datacenter airflow envelopes. Never triggers UMA page-cache trimming.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ServerGpuSample {
    pub die_temp_c: u16,
    pub mem_temp_c: u16,
    pub power_draw_w: f64,
    pub power_limit_w: f64,
    pub total_vram_bytes: usize,
    pub sm_clock_mhz: u32,
    pub mem_clock_mhz: u32,
    pub pcie_gen: u8,
    pub pcie_width: u8,
    pub thermal_throttle_active: bool,
    pub power_cap_throttle_active: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ServerEcuRegime {
    FullPerformance,
    PowerCapTrim,
    ThermalProtect,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ServerEcuDecision {
    pub regime: ServerEcuRegime,
    pub effective_power_limit_w: u16,
    pub max_spec_k: usize,
    pub max_prefill_chunk: usize,
    pub trim_host_engram_page_cache: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct Pro6000TelemetryEcu {
    pub default_power_limit_w: f64,
    pub thermal_warn_c: u16,
    pub thermal_throttle_c: u16,
}

impl Default for Pro6000TelemetryEcu {
    fn default() -> Self {
        Self::new(crate::RTX_PRO_6000_DEFAULT_POWER_LIMIT_W)
    }
}

impl Pro6000TelemetryEcu {
    pub fn new(power_limit_w: f64) -> Self {
        Self {
            default_power_limit_w: power_limit_w.clamp(
                crate::RTX_PRO_6000_MIN_POWER_LIMIT_W,
                crate::RTX_PRO_6000_DEFAULT_POWER_LIMIT_W,
            ),
            // Passive server chassis airflow runs slightly warmer under sustained 400-600 W load.
            thermal_warn_c: 80,
            thermal_throttle_c: 85,
        }
    }

    /// Evaluates a live Server Edition NVML telemetry sample across `400 W..=600 W` TDP limits.
    /// Always keeps `trim_host_engram_page_cache == false`.
    pub fn evaluate(&self, sample: &ServerGpuSample, base_spec_k: usize) -> ServerEcuDecision {
        let base_k = base_spec_k.max(2);
        let live_limit_w = if sample.power_limit_w > 0.0 {
            sample.power_limit_w.clamp(
                crate::RTX_PRO_6000_MIN_POWER_LIMIT_W,
                crate::RTX_PRO_6000_DEFAULT_POWER_LIMIT_W,
            )
        } else {
            self.default_power_limit_w
        };
        let effective_power_limit_w = live_limit_w.round() as u16;

        // Scale maximum prefill chunk cleanly when chassis is configured to a 400-450 W TDP cap.
        let full_chunk = if live_limit_w <= 425.0 { 4_096 } else { 8_192 };

        if sample.thermal_throttle_active
            || sample.die_temp_c >= self.thermal_throttle_c
            || sample.mem_temp_c >= 98
        {
            return ServerEcuDecision {
                regime: ServerEcuRegime::ThermalProtect,
                effective_power_limit_w,
                max_spec_k: (base_k / 2).max(4).min(base_k.saturating_sub(1).max(2)),
                max_prefill_chunk: 2_048,
                trim_host_engram_page_cache: false,
            };
        }

        let near_power_cap =
            sample.power_cap_throttle_active || sample.power_draw_w >= live_limit_w * 0.96;
        if near_power_cap || sample.die_temp_c >= self.thermal_warn_c {
            let trim_k = if live_limit_w <= 450.0 {
                base_k.min(8)
            } else {
                base_k.min(12)
            };
            return ServerEcuDecision {
                regime: ServerEcuRegime::PowerCapTrim,
                effective_power_limit_w,
                max_spec_k: trim_k,
                max_prefill_chunk: 4_096,
                trim_host_engram_page_cache: false,
            };
        }

        ServerEcuDecision {
            regime: ServerEcuRegime::FullPerformance,
            effective_power_limit_w,
            max_spec_k: base_k,
            max_prefill_chunk: full_chunk,
            trim_host_engram_page_cache: false,
        }
    }

    /// Parses one CSV row from:
    /// `nvidia-smi --query-gpu=temperature.gpu,power.draw,power.limit,memory.total,clocks.sm,clocks.mem,pcie.link.gen.current,pcie.link.width.current --format=csv,noheader,nounits`
    pub fn parse_nvidia_smi_csv(line: &str) -> Option<ServerGpuSample> {
        let parts: Vec<&str> = line.trim().split(',').map(str::trim).collect();
        if parts.len() < 8 {
            return None;
        }
        let die_temp_c = parts[0].parse::<u16>().ok()?;
        let power_draw_w = parts[1].parse::<f64>().ok()?;
        let power_limit_w = parts[2].parse::<f64>().ok()?;
        let total_vram_mib = parts[3].parse::<usize>().ok()?;
        let sm_clock_mhz = parts[4].parse::<u32>().ok()?;
        let mem_clock_mhz = parts[5].parse::<u32>().ok()?;
        let pcie_gen = parts[6].parse::<u8>().ok()?;
        let pcie_width = parts[7].parse::<u8>().ok()?;
        Some(ServerGpuSample {
            die_temp_c,
            mem_temp_c: die_temp_c.saturating_add(6),
            power_draw_w,
            power_limit_w,
            total_vram_bytes: total_vram_mib.saturating_mul(1024 * 1024),
            sm_clock_mhz,
            mem_clock_mhz,
            pcie_gen,
            pcie_width,
            thermal_throttle_active: die_temp_c >= 85,
            power_cap_throttle_active: power_limit_w > 0.0
                && power_draw_w >= power_limit_w * 0.97,
        })
    }

    /// Queries live telemetry from `nvidia-smi` for GPU `device_index` without requiring `libnvml`
    /// link-time dependencies on non-CUDA build hosts.
    pub fn poll_nvidia_smi(device_index: u32) -> Option<ServerGpuSample> {
        let out = std::process::Command::new("nvidia-smi")
            .args([
                "-i",
                &device_index.to_string(),
                "--query-gpu=temperature.gpu,power.draw,power.limit,memory.total,clocks.sm,clocks.mem,pcie.link.gen.current,pcie.link.width.current",
                "--format=csv,noheader,nounits",
            ])
            .output()
            .ok()?;
        if !out.status.success() {
            return None;
        }
        let line = String::from_utf8_lossy(&out.stdout);
        Self::parse_nvidia_smi_csv(&line)
    }
}
