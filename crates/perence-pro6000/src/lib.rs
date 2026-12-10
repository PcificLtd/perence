// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Pcific Marketplaces Ltd

//! Dedicated NVIDIA RTX PRO 6000 Blackwell Server Edition (`sm_120a`, 188 SMs, 128 MiB L2,
//! 96 GB GDDR7 ECC, 1,597 GB/s Server Edition bandwidth, PCIe Gen5 x16, 400-600 W passive TDP)
//! runtime, 1M-context VRAM planner, 128 MiB L2 residency arena, Green Context scheduler,
//! kernel tuning, and Server Edition NVML ECU.

pub mod green_ctx_scheduler;
pub mod kernel_tuning;
pub mod l2_arena;
pub mod shm_telemetry;
pub mod telemetry_ecu;
pub mod vram_planner;

/// NVIDIA RTX PRO 6000 Blackwell Server Edition (`sm_120a`, GB202) silicon constants.
pub const RTX_PRO_6000_SM_COUNT: usize = 188;
pub const RTX_PRO_6000_L2_BYTES: usize = 128 * 1024 * 1024;
/// Default persisting L2 ceiling (`96 MiB`). Always clamped to live hardware-queried
/// `CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE` at runtime.
pub const RTX_PRO_6000_DEFAULT_PERSISTING_L2_BYTES: usize = 96 * 1024 * 1024;
/// Nominal GDDR7 ECC VRAM (`96 GiB`). Note ECC trims usable VRAM slightly; the planner accepts
/// live queried `total_vram_bytes`.
pub const RTX_PRO_6000_TOTAL_VRAM_BYTES: usize = 96 * 1024 * 1024 * 1024;
/// Official RTX PRO 6000 Blackwell Server Edition GDDR7 streaming bandwidth (`1,597.0 GB/s`).
pub const RTX_PRO_6000_SERVER_BANDWIDTH_GBPS: f64 = 1_597.0;
/// Nominal PCIe Gen5 x16 pinned host-to-device bandwidth (`~60.0 GB/s`).
pub const RTX_PRO_6000_PCIE5_H2D_GBPS: f64 = 60.0;
/// Nominal PCIe Gen5 x16 pinned device-to-host bandwidth (`~60.0 GB/s`).
pub const RTX_PRO_6000_PCIE5_D2H_GBPS: f64 = 60.0;
/// Maximum / default Server Edition passive board power limit (`600 W`).
pub const RTX_PRO_6000_DEFAULT_POWER_LIMIT_W: f64 = 600.0;
/// Minimum configurable Server Edition passive board power limit (`400 W`).
pub const RTX_PRO_6000_MIN_POWER_LIMIT_W: f64 = 400.0;
/// Native 1080p vision pixel ceiling aligned to the 32px ViT merge factor (`1920 * 1088 = 2,088,960`
/// pixels -> `60 * 34 = 2,040` merged LLM visual tokens), avoiding 4K quadratic ViT cost.
pub const PRO6000_VISION_1080P_MAX_PIXELS: u64 = 1920 * 1088;
