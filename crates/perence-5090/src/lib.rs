// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Pcific Marketplaces Ltd

//! Dedicated RTX 5090 (`sm_120a`, 170 SMs, 96 MiB L2 / 60 MiB persisting, 32 GiB GDDR7)
//! runtime, scheduler, L2 residency arena, kernel tuning, and discrete NVML ECU.

pub mod green_ctx_scheduler;
pub mod kernel_tuning;
pub mod l2_arena;
pub mod shm_telemetry;
pub mod telemetry_ecu;
pub mod vram_planner;

/// Real RTX 5090 silicon constants measured on Blackwell `sm_120a` (GB202).
pub const RTX5090_SM_COUNT: usize = 170;
pub const RTX5090_L2_BYTES: usize = 96 * 1024 * 1024;
/// Hardware-reported `cudaDeviceProp::persistingL2CacheMaxSize` on RTX 5090 (`60.0 MiB`).
pub const RTX5090_HW_MAX_PERSISTING_L2_BYTES: usize = 60 * 1024 * 1024;
/// Total discrete GDDR7 VRAM reported by NVML on RTX 5090 (`32,607 MiB`).
pub const RTX5090_TOTAL_VRAM_BYTES: usize = 32_607 * 1024 * 1024;
/// Measured GDDR7 streaming ceiling (`1,692.0 GB/s` single-pass, `1,730 GB/s` multipass).
pub const RTX5090_MEASURED_GDDR7_GBPS: f64 = 1_692.0;
/// Measured PCIe Gen4 x16 pinned H2D/D2H bandwidths on EPYC host.
pub const RTX5090_PCIE4_H2D_GBPS: f64 = 26.74;
pub const RTX5090_PCIE4_D2H_GBPS: f64 = 27.66;
/// Rated discrete board power limit (`575 W`).
pub const RTX5090_POWER_LIMIT_W: f64 = 575.0;
