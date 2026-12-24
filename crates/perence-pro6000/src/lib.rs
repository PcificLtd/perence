pub mod green_ctx_scheduler;
pub mod l2_arena;
pub mod shm_telemetry;
pub mod telemetry_ecu;
pub mod vram_planner;

pub const RTX_PRO_6000_SM_COUNT: usize = 188;
pub const PRO6000_PREFILL_CHUNK: usize = 10_240;
pub const RTX_PRO_6000_L2_BYTES: usize = 128 * 1024 * 1024;
pub const RTX_PRO_6000_DEFAULT_PERSISTING_L2_BYTES: usize = 96 * 1024 * 1024;
pub const RTX_PRO_6000_TOTAL_VRAM_BYTES: usize = 96 * 1024 * 1024 * 1024;
pub const RTX_PRO_6000_SERVER_BANDWIDTH_GBPS: f64 = 1_597.0;
pub const RTX_PRO_6000_PCIE5_H2D_GBPS: f64 = 60.0;
pub const RTX_PRO_6000_PCIE5_D2H_GBPS: f64 = 60.0;
pub const RTX_PRO_6000_DEFAULT_POWER_LIMIT_W: f64 = 600.0;
pub const RTX_PRO_6000_MIN_POWER_LIMIT_W: f64 = 400.0;
pub const PRO6000_VISION_1080P_MAX_PIXELS: u64 = 1920 * 1088;
