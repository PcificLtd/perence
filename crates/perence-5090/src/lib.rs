pub mod green_ctx_scheduler;
pub mod kernel_tuning;
pub mod l2_arena;
pub mod shm_telemetry;
pub mod telemetry_ecu;
pub mod vram_planner;

pub const RTX5090_SM_COUNT: usize = 170;
pub const RTX5090_L2_BYTES: usize = 96 * 1024 * 1024;
pub const RTX5090_HW_MAX_PERSISTING_L2_BYTES: usize = 60 * 1024 * 1024;
pub const RTX5090_TOTAL_VRAM_BYTES: usize = 32_607 * 1024 * 1024;
pub const RTX5090_MEASURED_GDDR7_GBPS: f64 = 1_692.0;
pub const RTX5090_PCIE4_H2D_GBPS: f64 = 26.74;
pub const RTX5090_PCIE4_D2H_GBPS: f64 = 27.66;
pub const RTX5090_POWER_LIMIT_W: f64 = 575.0;
