//! Two-tier hierarchical Engine Control Unit (ECU) and request-aware adaptive scheduler.
//!
//! All policy thresholds derive parametrically from startup-probed [`HardwareProfile`] fields
//! (`sm_count`, `l2_bytes`, `mem_bw_gbps`, `unified_memory`, `target_arch`) so one implementation
//! adapts across NVIDIA Blackwell GPUs (`sm_121a` GB10 Spark, `sm_120a` RTX 5090 / RTX PRO 6000,
//! and future `sm_100a` B200/B300) without hardcoded per-card magic numbers. Per-arch gates are
//! used only where hardware capabilities genuinely differ (unified vs discrete memory, PDL,
//! Green Context SM splitting, and host-DDR5 swap).

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use qwen4_core::HardwareProfile;

/// Number of routed MoE experts per layer in Qwen4-35B-A3B.
pub const MOE_NUM_EXPERTS: f64 = 256.0;
/// Active routed experts selected per token.
pub const MOE_TOP_K: f64 = 8.0;
/// Total routed NVFP4 expert weight bytes across all 40 layers (~18.1 GB).
pub const MOE_TOTAL_EXPERT_BYTES: f64 = 18.1e9;
/// Minimum dwell duration in seconds between slow-loop memory pressure transitions.
pub const ECU_PRESSURE_DWELL_SECS: u64 = 2;
/// Minimum dwell steps at `C == 1` before re-pinning the single-stream L2 persisting window.
pub const ECU_L2_REPIN_DWELL_STEPS: u32 = 32;
/// Hysteresis margin around online speculative breakeven `e*` (`+-10%` Schmitt trigger).
pub const SPEC_SCHMITT_HYSTERESIS: f32 = 0.10;
/// Minimum dwell duration before stepping GPU SM clocks DOWN (prevents thrash on short bursts).
pub const ECU_CLOCK_STEP_DOWN_DWELL: Duration = Duration::from_millis(500);
/// Slow supervisor poll cadence while serving active requests.
pub const ECU_ACTIVE_POLL_INTERVAL: Duration = Duration::from_millis(100);
/// Slow supervisor poll cadence while completely idle (1 Hz avoids waking E-cores unnecessarily).
pub const ECU_IDLE_POLL_INTERVAL: Duration = Duration::from_millis(1000);

/// Power and thermal operating mode (`--power-mode` / `QWEN4_POWER_MODE`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PowerMode {
    /// Maximum raw throughput: no GPU SM clock capping, no thermal derating, full speculation.
    Full,
    /// Near-peak throughput on limited power: caps GPU SM clocks to the memory-bandwidth knee
    /// during idle and low-concurrency decode, boosts immediately for prefill/high-batch, and
    /// applies smooth thermal protection above 75 C.
    #[default]
    Auto,
    /// Lowest power and temperature: trades modest latency/throughput via lower SM clock caps,
    /// capped draft depth (`K <= 4`, tree off), energy-weighted speculation breakeven, smaller
    /// prefill chunks (`<= 1024`), 3 ms admission coalescing, and earlier thermal guard (65 C).
    Eco,
}

impl PowerMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Full => "full",
            Self::Auto => "auto",
            Self::Eco => "eco",
        }
    }

    pub fn parse_str(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "full" | "full-power" | "full_power" | "max" | "performance" => Some(Self::Full),
            "auto" | "balanced" | "default" => Some(Self::Auto),
            "eco" | "low-power" | "low_power" | "quiet" => Some(Self::Eco),
            _ => None,
        }
    }

    pub fn from_env() -> Self {
        std::env::var("QWEN4_POWER_MODE")
            .ok()
            .as_deref()
            .and_then(Self::parse_str)
            .unwrap_or_default()
    }
}

/// Active workload phase published by the hot GPU worker to the slow ECU power controller.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum WorkloadRegime {
    #[default]
    Idle = 0,
    MemBoundDecode = 1,
    HighBatchDecode = 2,
    ComputePrefill = 3,
    ThermalGuard = 4,
}

impl WorkloadRegime {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Idle => "idle",
            Self::MemBoundDecode => "mem-bound-decode",
            Self::HighBatchDecode => "high-batch-decode",
            Self::ComputePrefill => "compute-prefill",
            Self::ThermalGuard => "thermal-guard",
        }
    }

    pub const fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::MemBoundDecode,
            2 => Self::HighBatchDecode,
            3 => Self::ComputePrefill,
            4 => Self::ThermalGuard,
            _ => Self::Idle,
        }
    }
}

/// Target GPU SM clock cap applied by the slow ECU supervisor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SmClockCap {
    /// Full unrestricted hardware boost (`nvmlDeviceResetGpuLockedClocks`).
    #[default]
    Unlocked,
    /// Clamped SM clock range (`nvmlDeviceSetGpuLockedClocks(min_mhz, max_mhz)`).
    Locked { min_mhz: u32, max_mhz: u32 },
}

impl SmClockCap {
    /// Effective upper clock rank for comparing whether a transition steps UP or DOWN.
    const fn rank_mhz(self) -> u32 {
        match self {
            Self::Unlocked => u32::MAX,
            Self::Locked { max_mhz, .. } => max_mhz,
        }
    }

    /// Reported cap MHz for `/debug/ecu` (`0` means unlocked).
    pub const fn reported_max_mhz(self) -> u32 {
        match self {
            Self::Unlocked => 0,
            Self::Locked { max_mhz, .. } => max_mhz,
        }
    }
}

/// Pure, hardware-parametric power and thermal policy derived from [`PowerMode`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PowerPolicy {
    pub mode: PowerMode,
    pub unified_memory: bool,
    pub auto_decode_clock_mhz: u32,
    pub eco_decode_clock_mhz: u32,
    pub thermal_warn_c: u16,
}

impl PowerPolicy {
    pub fn for_mode(mode: PowerMode, unified_memory: bool) -> Self {
        let decode_override = std::env::var("QWEN4_DECODE_SM_CLOCK_MHZ")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .filter(|&mhz| (600..=3000).contains(&mhz));
        let auto_decode_clock_mhz =
            decode_override.unwrap_or(if unified_memory { 1450 } else { 1650 });
        let eco_decode_clock_mhz = decode_override
            .map(|mhz| mhz.saturating_sub(300).max(900))
            .unwrap_or(1150);
        let thermal_warn_c = match mode {
            PowerMode::Full => u16::MAX,
            PowerMode::Auto => 75,
            PowerMode::Eco => 65,
        };
        Self {
            mode,
            unified_memory,
            auto_decode_clock_mhz,
            eco_decode_clock_mhz,
            thermal_warn_c,
        }
    }

    pub const fn effective_regime(&self, requested: WorkloadRegime, temp_c: u16) -> WorkloadRegime {
        if matches!(self.mode, PowerMode::Full) || matches!(requested, WorkloadRegime::Idle) {
            return requested;
        }
        if temp_c >= self.thermal_warn_c {
            WorkloadRegime::ThermalGuard
        } else {
            requested
        }
    }

    pub const fn target_sm_clock(&self, regime: WorkloadRegime, temp_c: u16) -> SmClockCap {
        match self.mode {
            PowerMode::Full => SmClockCap::Unlocked,
            PowerMode::Auto => match self.effective_regime(regime, temp_c) {
                WorkloadRegime::Idle => SmClockCap::Locked {
                    min_mhz: 300,
                    max_mhz: 600,
                },
                WorkloadRegime::MemBoundDecode => SmClockCap::Locked {
                    min_mhz: 300,
                    max_mhz: self.auto_decode_clock_mhz,
                },
                WorkloadRegime::HighBatchDecode | WorkloadRegime::ComputePrefill => {
                    SmClockCap::Unlocked
                }
                WorkloadRegime::ThermalGuard => {
                    let overshoot = temp_c.saturating_sub(self.thermal_warn_c) as u32;
                    let step_down = (overshoot / 2).saturating_mul(150);
                    let cap = 1650u32.saturating_sub(step_down);
                    let max_mhz = if cap < 900 { 900 } else { cap };
                    SmClockCap::Locked {
                        min_mhz: 300,
                        max_mhz,
                    }
                }
            },
            PowerMode::Eco => match self.effective_regime(regime, temp_c) {
                WorkloadRegime::Idle => SmClockCap::Locked {
                    min_mhz: 300,
                    max_mhz: 600,
                },
                WorkloadRegime::MemBoundDecode => SmClockCap::Locked {
                    min_mhz: 300,
                    max_mhz: self.eco_decode_clock_mhz,
                },
                WorkloadRegime::HighBatchDecode => SmClockCap::Locked {
                    min_mhz: 300,
                    max_mhz: 1500,
                },
                WorkloadRegime::ComputePrefill => SmClockCap::Locked {
                    min_mhz: 300,
                    max_mhz: 1800,
                },
                WorkloadRegime::ThermalGuard => {
                    let overshoot = temp_c.saturating_sub(self.thermal_warn_c) as u32;
                    let step_down = (overshoot / 2).saturating_mul(100);
                    let cap = 1250u32.saturating_sub(step_down);
                    let max_mhz = if cap < 900 { 900 } else { cap };
                    SmClockCap::Locked {
                        min_mhz: 300,
                        max_mhz,
                    }
                }
            },
        }
    }

    pub const fn max_single_stream_drafts(&self, max_verify_drafts: usize, temp_c: u16) -> usize {
        match self.mode {
            PowerMode::Full => max_verify_drafts,
            PowerMode::Auto => {
                if temp_c >= self.thermal_warn_c && max_verify_drafts > 4 {
                    4
                } else {
                    max_verify_drafts
                }
            }
            PowerMode::Eco => {
                let cap = if temp_c >= self.thermal_warn_c { 2 } else { 4 };
                if max_verify_drafts > cap {
                    cap
                } else {
                    max_verify_drafts
                }
            }
        }
    }

    pub const fn allow_dflash2_tree(&self, temp_c: u16) -> bool {
        match self.mode {
            PowerMode::Full => true,
            PowerMode::Auto => temp_c < self.thermal_warn_c,
            PowerMode::Eco => false,
        }
    }

    pub const fn spec_energy_multiplier(&self, temp_c: u16) -> f32 {
        match self.mode {
            PowerMode::Full => 1.0,
            PowerMode::Auto => {
                if temp_c >= self.thermal_warn_c {
                    1.25
                } else {
                    1.0
                }
            }
            PowerMode::Eco => {
                if temp_c >= self.thermal_warn_c {
                    1.50
                } else {
                    1.35
                }
            }
        }
    }

    pub const fn prefill_chunk_cap(&self, base_chunk: usize, temp_c: u16) -> usize {
        match self.mode {
            PowerMode::Full => base_chunk,
            PowerMode::Auto => {
                if temp_c >= self.thermal_warn_c && base_chunk > 1024 {
                    1024
                } else {
                    base_chunk
                }
            }
            PowerMode::Eco => {
                let cap = if temp_c >= self.thermal_warn_c {
                    512
                } else {
                    1024
                };
                if base_chunk > cap { cap } else { base_chunk }
            }
        }
    }

    pub const fn eco_coalesce_window(&self) -> Duration {
        match self.mode {
            PowerMode::Full | PowerMode::Auto => Duration::ZERO,
            PowerMode::Eco => Duration::from_millis(3),
        }
    }
}

/// Asymmetric hysteresis controller for GPU SM clock transitions.
///
/// Steps UP immediately (0 ms dwell) so prefill and burst arrivals never stall waiting on clocks,
/// and requires continuous `step_down_dwell` (default 500 ms) before stepping DOWN so short gaps
/// between tokens or requests never thrash NVML clock locks.
#[derive(Debug, Clone)]
pub struct PowerClockGovernor {
    applied: SmClockCap,
    pending_down: Option<(SmClockCap, Instant)>,
    step_down_dwell: Duration,
}

impl PowerClockGovernor {
    pub fn new(step_down_dwell: Duration) -> Self {
        Self {
            applied: SmClockCap::Unlocked,
            pending_down: None,
            step_down_dwell,
        }
    }

    pub const fn applied(&self) -> SmClockCap {
        self.applied
    }

    pub fn update(&mut self, desired: SmClockCap, now: Instant) -> Option<SmClockCap> {
        if desired == self.applied {
            self.pending_down = None;
            return None;
        }
        if desired.rank_mhz() > self.applied.rank_mhz() {
            self.applied = desired;
            self.pending_down = None;
            return Some(desired);
        }
        match self.pending_down {
            Some((pending, since)) if pending == desired => {
                if now.saturating_duration_since(since) >= self.step_down_dwell {
                    self.applied = desired;
                    self.pending_down = None;
                    Some(desired)
                } else {
                    None
                }
            }
            _ => {
                self.pending_down = Some((desired, now));
                None
            }
        }
    }
}

/// Selectable scheduling mode for controlled A/B benchmarking (`QWEN4_SCHED_MODE`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SchedMode {
    /// Legacy Wave 9 fixed-threshold adaptive scheduler (baseline control).
    Wave9,
    /// Fixed always-plain concurrent decode (`C >= 2`; single-stream spec unchanged).
    AlwaysPlain,
    /// Fixed always-speculative concurrent decode (diagnostic upper-bound for structured JSON).
    AlwaysSpec,
    /// Unified online-`e*` Schmitt-trigger + ECU byte-ledger adaptive scheduler (default).
    #[default]
    EcuAdaptive,
}

impl SchedMode {
    /// Canonical lowercase label for observability endpoints and logs.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Wave9 => "wave9",
            Self::AlwaysPlain => "plain",
            Self::AlwaysSpec => "always-spec",
            Self::EcuAdaptive => "ecu-adaptive",
        }
    }

    /// Parses `QWEN4_SCHED_MODE` (`wave9`, `plain`, `always-spec`, `ecu-adaptive`).
    pub fn from_env_str(raw: Option<&str>) -> Self {
        Self::resolve_for_hardware(raw, true)
    }

    /// Resolves `QWEN4_SCHED_MODE` with hardware-safe default:
    /// - Explicit env override always wins (`wave9`, `plain`, `always-spec`, `ecu-adaptive`).
    /// - When unset: defaults to `EcuAdaptive` on unified-memory GPUs (`sm_121a` GB10 Spark)
    ///   and preserves `Wave9` on discrete GPUs (`!unified_memory`) until benchmarked there.
    pub fn resolve_for_hardware(raw: Option<&str>, unified_memory: bool) -> Self {
        match raw.map(str::trim).map(str::to_ascii_lowercase).as_deref() {
            Some("wave9" | "legacy") => Self::Wave9,
            Some("plain" | "always-plain" | "always_plain") => Self::AlwaysPlain,
            Some("spec" | "always-spec" | "always_spec") => Self::AlwaysSpec,
            Some("ecu" | "ecu-adaptive" | "ecu_adaptive" | "adaptive") => Self::EcuAdaptive,
            None | Some(_) => {
                if unified_memory {
                    Self::EcuAdaptive
                } else {
                    Self::Wave9
                }
            }
        }
    }

    pub fn from_env_for_hardware(unified_memory: bool) -> Self {
        Self::resolve_for_hardware(std::env::var("QWEN4_SCHED_MODE").ok().as_deref(), unified_memory)
    }

    pub fn from_env() -> Self {
        Self::from_env_str(std::env::var("QWEN4_SCHED_MODE").ok().as_deref())
    }
}

/// Global memory/bus pressure state published by the slow ECU supervisor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum EcuPressureState {
    Green = 0,
    Yellow = 1,
    Red = 2,
}

impl EcuPressureState {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Green => "green",
            Self::Yellow => "yellow",
            Self::Red => "red",
        }
    }

    fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Yellow,
            2 => Self::Red,
            _ => Self::Green,
        }
    }
}

/// Storage operating mode published by the slow ECU supervisor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum EcuStorageMode {
    Boot = 0,
    Warm = 1,
    ServeHot = 2,
    ServePrefill = 3,
    Idle = 4,
}

impl EcuStorageMode {
    fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Boot,
            1 => Self::Warm,
            2 => Self::ServeHot,
            3 => Self::ServePrefill,
            _ => Self::Idle,
        }
    }
}

/// Unpacked lock-free snapshot published by the slow supervisor and read in ~10 ns per step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EcuSnapshot {
    pub pressure: EcuPressureState,
    pub storage_mode: EcuStorageMode,
    /// Available host/unified RAM in MiB (`MemAvailable` capped by own-cgroup when tighter).
    pub avail_mib: u32,
    /// Peak SoC/GPU thermal zone temperature in degrees Celsius (0 if unavailable).
    pub temp_c: u16,
    /// Whether background I/O (such as Engram prefill) is permitted right now.
    pub allow_bg_io: bool,
    /// Whether host page-cache trim should run at the next safe step boundary.
    pub request_page_cache_trim: bool,
}

impl EcuSnapshot {
    pub fn pack(self) -> u64 {
        (self.pressure as u64 & 0x3)
            | ((self.storage_mode as u64 & 0x7) << 2)
            | ((u64::from(self.allow_bg_io)) << 5)
            | ((u64::from(self.request_page_cache_trim)) << 6)
            | ((u64::from(self.temp_c) & 0x3ff) << 7)
            | (u64::from(self.avail_mib) << 17)
    }

    pub fn unpack(bits: u64) -> Self {
        Self {
            pressure: EcuPressureState::from_u8((bits & 0x3) as u8),
            storage_mode: EcuStorageMode::from_u8(((bits >> 2) & 0x7) as u8),
            allow_bg_io: ((bits >> 5) & 1) != 0,
            request_page_cache_trim: ((bits >> 6) & 1) != 0,
            temp_c: ((bits >> 7) & 0x3ff) as u16,
            avail_mib: (bits >> 17) as u32,
        }
    }
}

/// Parametric Blackwell hardware cost model derived from startup-probed [`HardwareProfile`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BlackwellCostModel {
    pub unified_memory: bool,
    pub sm_count: u32,
    pub l2_bytes: usize,
    /// Sustained effective streaming bandwidth in GB/s (e.g. 237 GB/s GB10, 1790 GB/s 5090).
    pub sustained_bw_gbps: f64,
    /// Full 40-layer routed expert sweep floor (`18.1 GB / BW`) in milliseconds.
    pub full_sweep_floor_ms: f64,
    /// Per-token prefill compute slope `c_tok` in ms/token.
    pub prefill_ms_per_tok: f64,
    /// Batch size `B_cliff` above which MoE switches from union-streaming (`DirectL2Batched`)
    /// to grouped full-sweep (`GroupedPrefill`).
    pub moe_direct_b_cliff: usize,
    /// Whether CUDA Green Context SM splitting is hardware-eligible (`!unified && sm_count >= 96`).
    pub supports_green_sm_split: bool,
    /// Whether discrete host-DDR5 KV swap beats recompute (`!unified`).
    pub supports_host_kv_swap: bool,
    /// Background storage bandwidth cap in GB/s (`0.02 * BW` on unified, uncapped on discrete).
    pub bg_io_bw_cap_gbps: f64,
}

/// Inputs for [`BlackwellCostModel::plan_kv_page_budget`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvBudgetInputs {
    pub effective_free_bytes: usize,
    pub total_mem_bytes: usize,
    pub n_graph_buckets: usize,
    pub bytes_per_graph_shape: usize,
    pub max_slots: usize,
    pub slot_state_bytes: usize,
    pub spec_pool_bytes: usize,
    pub page_bytes: usize,
    pub max_seq_len: usize,
}

impl BlackwellCostModel {
    /// Derives all hardware cost parameters from a probed [`HardwareProfile`] and optional
    /// startup-measured streaming bandwidth (`measured_bw_gbps`).
    pub fn from_profile(profile: &HardwareProfile, moe_direct_b_cliff: usize) -> Self {
        Self::from_profile_with_bw(profile, moe_direct_b_cliff, None)
    }

    /// Derives all hardware cost parameters with an optional measured streaming bandwidth probe.
    pub fn from_profile_with_bw(
        profile: &HardwareProfile,
        moe_direct_b_cliff: usize,
        measured_bw_gbps: Option<f64>,
    ) -> Self {
        let sustained_bw_gbps = measured_bw_gbps.unwrap_or_else(|| {
            if profile.unified_memory {
                // GB10 measured cuMemAlloc streaming bandwidth is 237.03 GB/s (~87% of 273 GB/s nominal).
                237.0
            } else if profile.target_arch.starts_with("sm_100") {
                8000.0
            } else {
                // RTX 5090 / RTX PRO 6000 GDDR7 nominal ~1,792 GB/s.
                1792.0
            }
        });
        let full_sweep_floor_ms = (MOE_TOTAL_EXPERT_BYTES / (sustained_bw_gbps * 1e9)) * 1000.0;
        // Measured GB10 slope: 0.218 ms/tok on 48 SMs; scales inversely with SM count across Blackwell.
        let sm_count = (profile.sm_count.max(1)) as u32;
        let prefill_ms_per_tok = 0.218 * (48.0 / sm_count as f64);
        let supports_green_sm_split = !profile.unified_memory && sm_count >= 96;
        let supports_host_kv_swap = !profile.unified_memory;
        let bg_io_bw_cap_gbps = if profile.unified_memory {
            0.02 * sustained_bw_gbps
        } else {
            16.0
        };
        Self {
            unified_memory: profile.unified_memory,
            sm_count,
            l2_bytes: profile.l2_cache_bytes,
            sustained_bw_gbps,
            full_sweep_floor_ms,
            prefill_ms_per_tok,
            moe_direct_b_cliff: moe_direct_b_cliff.max(2),
            supports_green_sm_split,
            supports_host_kv_swap,
            bg_io_bw_cap_gbps,
        }
    }

    /// Expected number of distinct MoE experts touched per layer by a batch of `b` rows:
    /// `U(B) = 256 * (1 - (248 / 256)^B)`.
    pub fn distinct_experts(b: usize) -> f64 {
        if b == 0 {
            return 0.0;
        }
        MOE_NUM_EXPERTS * (1.0 - ((MOE_NUM_EXPERTS - MOE_TOP_K) / MOE_NUM_EXPERTS).powi(b as i32))
    }

    /// Predicted routed-MoE weight bytes across all 40 layers for a batch of `b` rows.
    /// Unified-memory GB10 crosses into a full-sweep path past `moe_direct_b_cliff`, whereas
    /// discrete Blackwell GPUs (`RTX 5090`, `RTX PRO 6000`) always touch only `U(B) / 256`
    /// distinct experts via grouped W4A4 TMA MoE (`U(16)/256 = 39.7%` = `7.14 GB`, not `18 GB`).
    pub fn moe_weight_bytes(&self, b: usize) -> f64 {
        if b == 0 {
            return 0.0;
        }
        if self.unified_memory && b > self.moe_direct_b_cliff {
            MOE_TOTAL_EXPERT_BYTES
        } else {
            (Self::distinct_experts(b) / MOE_NUM_EXPERTS) * MOE_TOTAL_EXPERT_BYTES
        }
    }

    /// Predicted decode step duration in ms including context-length KV cache traffic `sum_kv_tokens`.
    pub fn predict_step_ms(
        &self,
        b_rows: usize,
        sum_kv_tokens: usize,
        kv_bytes_per_token: usize,
    ) -> f64 {
        let moe_bytes = self.moe_weight_bytes(b_rows);
        // Wide-SM discrete Server Blackwell (RTX PRO 6000: 188 SMs, 128 MiB L2): calibrated to
        // measured silicon (`B=4` 4.9ms, `B=8` 6.5ms, `B=16..256` W4A4 TC compute scaling).
        if !self.unified_memory && self.sm_count >= 180 {
            let eff = if b_rows <= 32 { 0.88 } else { 0.90 };
            let dense_floor_ms = if b_rows == 0 {
                0.0
            } else if b_rows <= 8 {
                2.6
            } else {
                2.8
            };
            let moe_ms = (moe_bytes / (self.sustained_bw_gbps * eff * 1e9)) * 1000.0;
            let compute_ms = if b_rows > 32 {
                ((b_rows - 32) as f64) * self.prefill_ms_per_tok * 0.40
            } else {
                0.0
            };
            let kv_ms =
                ((sum_kv_tokens * kv_bytes_per_token) as f64 / (self.sustained_bw_gbps * 1e9))
                    * 1000.0;
            return dense_floor_ms + moe_ms + compute_ms + kv_ms;
        }
        // Direct union path reaches ~47% effective bus efficiency on GB10 UMA (grouped ~100%).
        // Discrete Blackwell GPUs (`RTX 5090`) hit ~85% on L2-pinned B<=8 decode,
        // ~50% on sparse-padded M16 TMA MoE at B=9..=32, and ~90% on dense B>32 TMA MoE.
        let eff = if self.unified_memory {
            if b_rows <= self.moe_direct_b_cliff {
                0.47
            } else {
                1.0
            }
        } else if b_rows <= self.moe_direct_b_cliff {
            0.85
        } else if b_rows <= 32 {
            0.50
        } else {
            0.90
        };
        let moe_ms = (moe_bytes / (self.sustained_bw_gbps * eff * 1e9)) * 1000.0;
        // Beyond B=32, W4A4 Tensor Core GEMM + verify lm_head + rollback add compute latency
        // scaling with `prefill_ms_per_tok` (inversely proportional to SM count across Blackwell).
        let compute_ms = if b_rows > 32 {
            ((b_rows - 32) as f64) * self.prefill_ms_per_tok * 2.2
        } else {
            0.0
        };
        let kv_ms =
            ((sum_kv_tokens * kv_bytes_per_token) as f64 / (self.sustained_bw_gbps * 1e9)) * 1000.0;
        moe_ms + compute_ms + kv_ms
    }

    /// Computes stall-budget prefill chunk size `P` (multiple of 16, clamped `[256, 4096]`) and
    /// whether prefill rows may piggyback onto the current decode step without crossing `B_cliff`.
    pub fn plan_prefill_chunk(
        &self,
        active_decode_c: usize,
        sum_kv_tokens: usize,
        kv_bytes_per_token: usize,
        stall_budget_ms: f64,
        max_scratch_rows: usize,
    ) -> (usize, bool) {
        let cap = max_scratch_rows.min(4096);
        if active_decode_c == 0 {
            return (cap.max(256), false);
        }
        let kv_overhead_ms =
            ((sum_kv_tokens * kv_bytes_per_token) as f64 / (self.sustained_bw_gbps * 1e9)) * 1000.0;
        // Piggybacking onto decode is only safe when decode is ALREADY past the direct-MoE cliff,
        // so adding prefill rows pays only the compute slope `c_tok` instead of triggering a 2.3x cliff.
        if active_decode_c > self.moe_direct_b_cliff {
            let plain_ms = self.predict_step_ms(active_decode_c, sum_kv_tokens, kv_bytes_per_token);
            let budget_rows = ((0.5 * plain_ms) / self.prefill_ms_per_tok).floor() as usize;
            let aligned = ((budget_rows / 16) * 16).clamp(16, 240).min(cap);
            return (aligned, true);
        }
        let avail_ms = (stall_budget_ms - self.full_sweep_floor_ms - kv_overhead_ms).max(0.0);
        let raw_rows = (avail_ms / self.prefill_ms_per_tok).floor() as usize;
        let aligned = ((raw_rows / 16) * 16).clamp(256, cap.max(256));
        (aligned, false)
    }

    /// Computes explicit CUDA Graph reserve and safe KV page budget for any Blackwell card.
    pub fn plan_kv_page_budget(&self, inp: &KvBudgetInputs) -> usize {
        let r_graph = inp.n_graph_buckets.saturating_mul(inp.bytes_per_graph_shape);
        let r_lazy = 512 * 1024 * 1024usize;
        let r_safe = (256 * 1024 * 1024usize).max(inp.total_mem_bytes / 100);
        let fixed = r_graph
            .saturating_add(r_lazy)
            .saturating_add(r_safe)
            .saturating_add(inp.max_slots.saturating_mul(inp.slot_state_bytes))
            .saturating_add(inp.spec_pool_bytes);
        let kv_bytes = inp.effective_free_bytes.saturating_sub(fixed);
        let useful_cap = inp.max_slots.saturating_mul(inp.max_seq_len.div_ceil(16));
        (kv_bytes / inp.page_bytes.max(1)).min(useful_cap)
    }
}

/// Request-level cost and KV credit estimate (Max dimensions #1 and #2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RequestCostEstimate {
    /// Prompt tokens that still require prefill compute (`prompt - prefix_hit`).
    pub effective_prefill_tokens: usize,
    /// Expected output tokens accounting for thinking budget and structured output constraints.
    pub expected_output_tokens: usize,
    /// Immediate prompt KV pages + decaying output-growth credit pages (`ceil(r * out / 16)`).
    pub kv_credit_pages: usize,
}

/// Estimates per-request prefill work, expected output length, and KV credit pages.
pub fn estimate_request_cost(
    prompt_tokens: usize,
    prefix_hit_tokens: usize,
    max_tokens: usize,
    reasoning_effort: Option<&str>,
    has_structured_schema: bool,
    output_credit_ratio: f32,
) -> RequestCostEstimate {
    let effective_prefill_tokens = prompt_tokens.saturating_sub(prefix_hit_tokens);
    let prior_out = match reasoning_effort
        .map(str::trim)
        .map(str::to_ascii_lowercase)
        .as_deref()
    {
        Some("none" | "off") => {
            if has_structured_schema {
                192
            } else {
                256
            }
        }
        Some("low") => {
            if has_structured_schema {
                384
            } else {
                512
            }
        }
        Some("medium" | "high") => 1536,
        _ => {
            if has_structured_schema {
                256
            } else {
                512
            }
        }
    };
    let expected_output_tokens = max_tokens.min(prior_out).max(1);
    let r = output_credit_ratio.clamp(0.3, 1.0);
    let prompt_pages = effective_prefill_tokens.div_ceil(16);
    let out_credit_pages = ((expected_output_tokens as f32 * r) / 16.0).ceil() as usize;
    RequestCostEstimate {
        effective_prefill_tokens,
        expected_output_tokens,
        kv_credit_pages: prompt_pages.saturating_add(out_credit_pages),
    }
}

/// Cost-aware prefix eviction score: higher score means more valuable to keep in KV cache.
/// Accounts for hit frequency, full-sweep floor + compute recompute time, and GDN state cost.
pub fn prefix_eviction_value(
    hit_count: u64,
    cached_tokens: usize,
    page_count: usize,
    floor_ms: f64,
    prefill_ms_per_tok: f64,
    has_gdn_checkpoint: bool,
) -> f64 {
    if page_count == 0 {
        return 0.0;
    }
    let gdn_bonus_ms = if has_gdn_checkpoint { 25.0 } else { 0.0 };
    let recompute_ms = floor_ms + prefill_ms_per_tok * cached_tokens as f64 + gdn_bonus_ms;
    ((hit_count.max(1) as f64) * recompute_ms) / page_count as f64
}

/// Cliff-aware CUDA Graph bucket selection (Max dimension #9): never pads a batch from `<= b_cliff`
/// to `> b_cliff` (which would trigger a 2.3x MoE slowdown for dummy padding rows).
pub fn cliff_aware_graph_bucket(c: usize, b_cliff: usize, max_slots: usize) -> Option<usize> {
    if c == 0 || c > max_slots {
        return None;
    }
    const CANDIDATES: [usize; 13] = [1, 2, 4, 6, 8, 10, 12, 16, 20, 24, 32, 48, 64];
    for &b in &CANDIDATES {
        if b < c || b > max_slots {
            continue;
        }
        if c <= b_cliff && b > b_cliff {
            return Some(c);
        }
        // Reject padding waste > 25% of real batch size when c >= 4; run exact-C instead.
        if c >= 4 && (b - c) * 4 > c {
            return Some(c);
        }
        return Some(b);
    }
    Some(c)
}

/// Rolling online timer tracker for the fast step-boundary ECU planner.
/// Automatically recalibrates `e*(C, K)` when clock/thermal throttling shifts GPU step latency.
#[derive(Debug, Clone)]
pub struct OnlineStepTimers {
    /// EWMA of plain decode step wall time (ms) bucketed by `c` (`0..=64`).
    plain_ms: [f32; 65],
    /// EWMA of complete speculative round wall time (ms) bucketed by `(c, k)` (`0..=64`, `0..=16`).
    verify_ms: [[f32; 17]; 65],
    /// Cold-prior overhead ratio `rho` applied ONLY before live complete-round timings exist.
    overhead_rho: f32,
    /// Consecutive `C == 1` steps observed since last concurrent batch (L2 re-pin dwell).
    single_stream_dwell: u32,
}

impl Default for OnlineStepTimers {
    fn default() -> Self {
        Self {
            plain_ms: [0.0; 65],
            verify_ms: [[0.0; 17]; 65],
            overhead_rho: 0.20,
            single_stream_dwell: ECU_L2_REPIN_DWELL_STEPS,
        }
    }
}

impl OnlineStepTimers {
    /// Updates rolling plain decode step latency for concurrency `c` (`EWMA alpha = 0.25`).
    pub fn record_plain_step(&mut self, c: usize, elapsed_ms: f32) {
        if elapsed_ms <= 0.0 || !elapsed_ms.is_finite() {
            return;
        }
        let idx = c.min(64);
        let cur = self.plain_ms[idx];
        self.plain_ms[idx] = if cur <= 0.0 {
            elapsed_ms
        } else {
            0.75 * cur + 0.25 * elapsed_ms
        };
        if c <= 1 {
            self.single_stream_dwell = self.single_stream_dwell.saturating_add(1);
        } else {
            self.single_stream_dwell = 0;
        }
    }

    /// Updates rolling complete speculative round latency for `(c, k = 8)`.
    pub fn record_verify_round(&mut self, c: usize, elapsed_ms: f32) {
        self.record_verify_round_k(c, 8, elapsed_ms);
    }

    /// Updates rolling complete speculative round latency for `(c, k)` (`EWMA alpha = 0.25`).
    /// `elapsed_ms` must measure the full round (draft + verify + rollback + ingest).
    pub fn record_verify_round_k(&mut self, c: usize, k: usize, elapsed_ms: f32) {
        if elapsed_ms <= 0.0 || !elapsed_ms.is_finite() {
            return;
        }
        let idx = c.min(64);
        let kb = k.min(16);
        let cur = self.verify_ms[idx][kb];
        self.verify_ms[idx][kb] = if cur <= 0.0 {
            elapsed_ms
        } else {
            0.75 * cur + 0.25 * elapsed_ms
        };
        if c > 1 {
            self.single_stream_dwell = 0;
        }
    }

    /// Increments the single-stream L2 dwell counter from the single-stream decode loop so
    /// `should_repin_single_stream_l2` actually restores the persisting window after a concurrent
    /// batch drains back to `C == 1`.
    pub fn record_single_stream_step(&mut self) {
        self.single_stream_dwell = self.single_stream_dwell.saturating_add(1);
    }

    /// Returns whether the single-stream L2 persisting window may be re-pinned after dwell.
    pub fn should_repin_single_stream_l2(&self, active_c: usize) -> bool {
        active_c <= 1 && self.single_stream_dwell >= ECU_L2_REPIN_DWELL_STEPS
    }

    /// Returns the measured EWMA plain decode step latency in ms for batch size `c` (`0.0` until
    /// calibrated by at least one plain decode step at `c`).
    pub fn plain_ms_for(&self, c: usize) -> f32 {
        self.plain_ms[c.min(64)]
    }

    /// Computes the live speculative breakeven `e*(C, K)` from measured complete-round timers,
    /// falling back to the parametric hardware cost model before both timers are populated.
    /// Because `verify_ms[c][k]` already times the complete round (draft + verify + rollback +
    /// ingest), the live ratio is `tv / tp` directly with no double-counted overhead factor.
    pub fn online_breakeven_emit(&self, c: usize, k: usize, model: &BlackwellCostModel) -> f32 {
        let idx = c.min(64);
        let kb = k.min(16);
        let tp = self.plain_ms[idx];
        let tv = self.verify_ms[idx][kb];
        if tp > 0.0 && tv > 0.0 {
            return (tv / tp).clamp(1.2, 6.0);
        }
        // Cold prior from expert-union byte model until both plain and verify timers exist.
        let p_est = model.predict_step_ms(c.max(1), 0, 0).max(0.5);
        let v_est = model.predict_step_ms(c.saturating_mul(k).max(1), 0, 0).max(p_est);
        let prior = (1.0 + f64::from(self.overhead_rho)) * (v_est / p_est);
        (prior as f32).clamp(1.4, 4.5)
    }

    /// Schmitt-trigger decision for whether a slot with `ema_emit` should run speculative decode.
    /// - `currently_spec == true`: stays in spec unless `ema_emit < (1 - 0.10) * e*`
    /// - `currently_spec == false`: enters spec only when `ema_emit > (1 + 0.10) * e*`
    pub fn schmitt_allow_spec(
        &self,
        c: usize,
        k: usize,
        ema_emit: f32,
        currently_spec: bool,
        model: &BlackwellCostModel,
    ) -> bool {
        if c <= 1 {
            return true;
        }
        let e_star = self.online_breakeven_emit(c, k, model);
        if currently_spec {
            ema_emit >= e_star * (1.0 - SPEC_SCHMITT_HYSTERESIS)
        } else {
            ema_emit > e_star * (1.0 + SPEC_SCHMITT_HYSTERESIS)
        }
    }
}

/// Parses Linux `/proc/self/cgroup` (v2 unified hierarchy `0::<path>`) and returns the
/// process's own cgroup directory path under `/sys/fs/cgroup`.
pub fn parse_self_cgroup_v2_path(proc_self_cgroup: &str) -> Option<String> {
    for line in proc_self_cgroup.lines() {
        if let Some(rest) = line.strip_prefix("0::") {
            let trimmed = rest.trim();
            if trimmed.is_empty() || trimmed == "/" {
                return Some("/sys/fs/cgroup".to_string());
            }
            return Some(format!("/sys/fs/cgroup/{}", trimmed.trim_start_matches('/')));
        }
    }
    None
}

/// Parses Linux PSI (`/proc/pressure/memory` or `/proc/pressure/io`) returning `(some_avg10, full_avg10)`.
pub fn parse_psi_avg10(content: &str) -> (f32, f32) {
    let mut some_avg10 = 0.0f32;
    let mut full_avg10 = 0.0f32;
    for line in content.lines() {
        let mut parts = line.split_whitespace();
        let kind = parts.next();
        for tok in parts {
            if let Some(v) = tok.strip_prefix("avg10=")
                && let Ok(parsed) = v.parse::<f32>()
            {
                if kind == Some("some") {
                    some_avg10 = parsed;
                } else if kind == Some("full") {
                    full_avg10 = parsed;
                }
            }
        }
    }
    (some_avg10, full_avg10)
}

/// Reads finite cgroup v2 available headroom (`memory.max - memory.current + inactive_file`)
/// from the process's OWN cgroup path (walking ancestors up to `/sys/fs/cgroup` if needed).
pub fn read_own_cgroup_v2_available_bytes() -> Option<usize> {
    #[cfg(target_os = "linux")]
    {
        let self_cg = std::fs::read_to_string("/proc/self/cgroup").ok()?;
        let mut dir = std::path::PathBuf::from(parse_self_cgroup_v2_path(&self_cg)?);
        let root = std::path::Path::new("/sys/fs/cgroup");
        let mut tightest: Option<usize> = None;
        loop {
            if let Ok(max_str) = std::fs::read_to_string(dir.join("memory.max")) {
                let max_trimmed = max_str.trim();
                if max_trimmed != "max"
                    && let Ok(max_bytes) = max_trimmed.parse::<usize>()
                    && let Ok(cur_str) = std::fs::read_to_string(dir.join("memory.current"))
                    && let Ok(cur_bytes) = cur_str.trim().parse::<usize>()
                {
                    let inactive_file: usize = std::fs::read_to_string(dir.join("memory.stat"))
                        .ok()
                        .and_then(|s| {
                            s.lines().find_map(|line| {
                                let mut parts = line.split_whitespace();
                                (parts.next()? == "inactive_file")
                                    .then(|| parts.next()?.parse::<usize>().ok())
                                    .flatten()
                            })
                        })
                        .unwrap_or(0);
                    let avail = max_bytes.saturating_sub(cur_bytes).saturating_add(inactive_file);
                    tightest = Some(tightest.map_or(avail, |prev| prev.min(avail)));
                }
            }
            if dir == root || !dir.pop() {
                break;
            }
        }
        tightest
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

/// Reads peak thermal zone temperature in degrees Celsius on Linux (returns 0 on non-Linux).
fn read_peak_thermal_c() -> u16 {
    #[cfg(target_os = "linux")]
    {
        let mut peak_mc: i64 = 0;
        if let Ok(entries) = std::fs::read_dir("/sys/class/thermal") {
            for ent in entries.flatten() {
                let p = ent.path().join("temp");
                if let Ok(s) = std::fs::read_to_string(p)
                    && let Ok(mc) = s.trim().parse::<i64>()
                    && mc > peak_mc
                    && mc < 150_000
                {
                    peak_mc = mc;
                }
            }
        }
        (peak_mc / 1000).clamp(0, 1023) as u16
    }
    #[cfg(not(target_os = "linux"))]
    {
        0
    }
}

/// Pure pressure state-machine transition with hysteresis and minimum dwell (`>= 2 s`).
pub fn next_pressure_state(
    current: EcuPressureState,
    mem_psi_some: f32,
    mem_psi_full: f32,
    avail_bytes: usize,
    os_reserve_bytes: usize,
    dwell_elapsed: bool,
) -> EcuPressureState {
    let red_entry = mem_psi_full > 2.0 || avail_bytes < os_reserve_bytes;
    let yellow_entry =
        mem_psi_some > 5.0 || avail_bytes < os_reserve_bytes.saturating_add(4 * 1024 * 1024 * 1024);
    let green_exit = mem_psi_some < 1.0
        && mem_psi_full < 0.5
        && avail_bytes >= os_reserve_bytes.saturating_add(6 * 1024 * 1024 * 1024);

    if red_entry {
        return EcuPressureState::Red;
    }
    if !dwell_elapsed {
        return current;
    }
    match current {
        EcuPressureState::Green => {
            if yellow_entry {
                EcuPressureState::Yellow
            } else {
                EcuPressureState::Green
            }
        }
        EcuPressureState::Yellow => {
            if green_exit {
                EcuPressureState::Green
            } else {
                EcuPressureState::Yellow
            }
        }
        EcuPressureState::Red => EcuPressureState::Yellow,
    }
}

/// Shared lock-free power telemetry and workload regime state between the hot worker,
/// the slow ECU supervisor, and `GET /debug/ecu`.
#[derive(Debug)]
struct PowerSupervisorState {
    power_mode: PowerMode,
    workload_regime: AtomicU8,
    gpu_power_mw: AtomicU32,
    gpu_sm_clock_cap_mhz: AtomicU32,
    clock_control_active: AtomicBool,
    clock_cap_transitions: AtomicU64,
    wake_lock: Mutex<bool>,
    wake_cv: Condvar,
}

impl PowerSupervisorState {
    fn new(power_mode: PowerMode) -> Self {
        Self {
            power_mode,
            workload_regime: AtomicU8::new(WorkloadRegime::Idle as u8),
            gpu_power_mw: AtomicU32::new(0),
            gpu_sm_clock_cap_mhz: AtomicU32::new(0),
            clock_control_active: AtomicBool::new(false),
            clock_cap_transitions: AtomicU64::new(0),
            wake_lock: Mutex::new(false),
            wake_cv: Condvar::new(),
        }
    }

    fn notify_supervisor(&self) {
        if let Ok(mut woken) = self.wake_lock.lock() {
            *woken = true;
            self.wake_cv.notify_one();
        }
    }
}

/// Selects the temperature fed into GPU clock derating and ECU telemetry.
/// Always prefers the selected GPU's NVML temperature when available; on unified-memory SoCs
/// (GB10) falls back to the system thermal-zone peak, while on discrete hosts avoids letting
/// unrelated hot CPU thermal zones trigger false GPU `ThermalGuard` throttling.
pub(crate) fn select_gpu_clock_temp_c(
    unified_memory: bool,
    nvml_gpu_temp_c: Option<u16>,
    sysfs_peak_temp_c: u16,
) -> u16 {
    if let Some(gpu_temp_c) = nvml_gpu_temp_c {
        return gpu_temp_c;
    }
    if unified_memory {
        sysfs_peak_temp_c
    } else {
        0
    }
}

#[cfg(target_os = "linux")]
struct NvmlClockActuator {
    handle: *mut libc::c_void,
    device: *mut libc::c_void,
    fn_shutdown: Option<unsafe extern "C" fn() -> libc::c_int>,
    fn_get_power: Option<unsafe extern "C" fn(*mut libc::c_void, *mut u32) -> libc::c_int>,
    fn_get_temperature:
        Option<unsafe extern "C" fn(*mut libc::c_void, u32, *mut u32) -> libc::c_int>,
    fn_set_locked_clocks:
        Option<unsafe extern "C" fn(*mut libc::c_void, u32, u32) -> libc::c_int>,
    fn_reset_locked_clocks: Option<unsafe extern "C" fn(*mut libc::c_void) -> libc::c_int>,
    clock_control_supported: bool,
    currently_locked: bool,
}

#[cfg(target_os = "linux")]
impl NvmlClockActuator {
    const NVML_SUCCESS: libc::c_int = 0;
    const NVML_TEMPERATURE_GPU: u32 = 0;

    fn try_open(allow_clock_control: bool) -> Option<Self> {
        unsafe {
            let lib = libc::dlopen(
                c"libnvidia-ml.so.1".as_ptr(),
                libc::RTLD_LAZY | libc::RTLD_LOCAL,
            );
            if lib.is_null() {
                return None;
            }
            let sym = |name: &std::ffi::CStr| libc::dlsym(lib, name.as_ptr());
            let init_ptr = {
                let p = sym(c"nvmlInit_v2");
                if p.is_null() { sym(c"nvmlInit") } else { p }
            };
            let handle_ptr = {
                let p = sym(c"nvmlDeviceGetHandleByIndex_v2");
                if p.is_null() {
                    sym(c"nvmlDeviceGetHandleByIndex")
                } else {
                    p
                }
            };
            if init_ptr.is_null() || handle_ptr.is_null() {
                libc::dlclose(lib);
                return None;
            }
            let fn_init: unsafe extern "C" fn() -> libc::c_int = std::mem::transmute(init_ptr);
            if fn_init() != Self::NVML_SUCCESS {
                libc::dlclose(lib);
                return None;
            }
            let fn_shutdown: Option<unsafe extern "C" fn() -> libc::c_int> = {
                let p = sym(c"nvmlShutdown");
                (!p.is_null()).then(|| std::mem::transmute(p))
            };
            let fn_get_handle: unsafe extern "C" fn(u32, *mut *mut libc::c_void) -> libc::c_int =
                std::mem::transmute(handle_ptr);
            let mut device: *mut libc::c_void = std::ptr::null_mut();
            if fn_get_handle(0, &mut device) != Self::NVML_SUCCESS || device.is_null() {
                if let Some(shutdown) = fn_shutdown {
                    let _ = shutdown();
                }
                libc::dlclose(lib);
                return None;
            }
            let fn_get_power: Option<
                unsafe extern "C" fn(*mut libc::c_void, *mut u32) -> libc::c_int,
            > = {
                let p = sym(c"nvmlDeviceGetPowerUsage");
                (!p.is_null()).then(|| std::mem::transmute(p))
            };
            let fn_get_temperature: Option<
                unsafe extern "C" fn(*mut libc::c_void, u32, *mut u32) -> libc::c_int,
            > = {
                let p = sym(c"nvmlDeviceGetTemperature");
                (!p.is_null()).then(|| std::mem::transmute(p))
            };
            let fn_set_locked_clocks: Option<
                unsafe extern "C" fn(*mut libc::c_void, u32, u32) -> libc::c_int,
            > = {
                let p = sym(c"nvmlDeviceSetGpuLockedClocks");
                (!p.is_null()).then(|| std::mem::transmute(p))
            };
            let fn_reset_locked_clocks: Option<
                unsafe extern "C" fn(*mut libc::c_void) -> libc::c_int,
            > = {
                let p = sym(c"nvmlDeviceResetGpuLockedClocks");
                (!p.is_null()).then(|| std::mem::transmute(p))
            };
            // Probe reset once at startup to check whether the process has permission to adjust
            // SM clocks without actually capping clocks yet.
            let clock_control_supported = allow_clock_control
                && fn_set_locked_clocks.is_some()
                && fn_reset_locked_clocks
                    .is_some_and(|reset| reset(device) == Self::NVML_SUCCESS);
            Some(Self {
                handle: lib,
                device,
                fn_shutdown,
                fn_get_power,
                fn_get_temperature,
                fn_set_locked_clocks,
                fn_reset_locked_clocks,
                clock_control_supported,
                currently_locked: false,
            })
        }
    }

    fn read_power_mw(&self) -> u32 {
        let Some(get_power) = self.fn_get_power else {
            return 0;
        };
        let mut mw = 0u32;
        // SAFETY: `self.device` is a valid NVML device handle initialized in `try_open`.
        if unsafe { get_power(self.device, &mut mw) } == Self::NVML_SUCCESS {
            mw
        } else {
            0
        }
    }

    fn read_temperature_c(&self) -> Option<u16> {
        let get_temp = self.fn_get_temperature?;
        let mut temp_c = 0u32;
        // SAFETY: `self.device` is a valid NVML device handle initialized in `try_open`.
        if unsafe { get_temp(self.device, Self::NVML_TEMPERATURE_GPU, &mut temp_c) }
            == Self::NVML_SUCCESS
        {
            Some(temp_c.min(u16::MAX as u32) as u16)
        } else {
            None
        }
    }

    fn apply_clock_cap(&mut self, cap: SmClockCap) -> bool {
        if !self.clock_control_supported {
            return false;
        }
        let rc = match cap {
            SmClockCap::Unlocked => {
                let Some(reset) = self.fn_reset_locked_clocks else {
                    return false;
                };
                // SAFETY: `self.device` is a valid NVML device handle.
                let rc = unsafe { reset(self.device) };
                if rc == Self::NVML_SUCCESS {
                    self.currently_locked = false;
                }
                rc
            }
            SmClockCap::Locked { min_mhz, max_mhz } => {
                let Some(set_locked) = self.fn_set_locked_clocks else {
                    return false;
                };
                // SAFETY: `self.device` is a valid NVML device handle.
                let rc = unsafe { set_locked(self.device, min_mhz, max_mhz) };
                if rc == Self::NVML_SUCCESS {
                    self.currently_locked = true;
                }
                rc
            }
        };
        if rc != Self::NVML_SUCCESS {
            self.clock_control_supported = false;
            return false;
        }
        true
    }
}

#[cfg(target_os = "linux")]
impl Drop for NvmlClockActuator {
    fn drop(&mut self) {
        if self.currently_locked
            && let Some(reset) = self.fn_reset_locked_clocks
        {
            // SAFETY: always restore unrestricted GPU clocks before shutting down.
            unsafe {
                let _ = reset(self.device);
            }
        }
        if let Some(shutdown) = self.fn_shutdown {
            // SAFETY: balanced with `nvmlInit` in `try_open`.
            unsafe {
                let _ = shutdown();
            }
        }
        if !self.handle.is_null() {
            // SAFETY: `self.handle` came from `dlopen` in `try_open`.
            unsafe {
                let _ = libc::dlclose(self.handle);
            }
        }
    }
}

/// Background Tier-1 ECU supervisor publishing lock-free [`EcuSnapshot`]s and actuating
/// workload-aware GPU SM clock caps in `Auto` / `Eco` power modes.
pub struct EcuSupervisor {
    packed: Arc<AtomicU64>,
    pressure_transitions: Arc<AtomicU64>,
    power: Arc<PowerSupervisorState>,
    policy: PowerPolicy,
    stop: Arc<AtomicBool>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl EcuSupervisor {
    /// Starts the slow supervisor loop on a background thread for unified-memory GPUs using
    /// `QWEN4_POWER_MODE` (defaults to `PowerMode::Auto`).
    pub fn start(unified_memory: bool, os_reserve_bytes: usize) -> Self {
        Self::start_with_power_mode(unified_memory, os_reserve_bytes, PowerMode::from_env())
    }

    /// Starts the slow supervisor loop with an explicit [`PowerMode`].
    /// On discrete GPUs (`!unified_memory`) in `PowerMode::Full`, publishes a static Green
    /// snapshot with zero background threads or `/proc` polling.
    pub fn start_with_power_mode(
        unified_memory: bool,
        os_reserve_bytes: usize,
        power_mode: PowerMode,
    ) -> Self {
        let initial = EcuSnapshot {
            pressure: EcuPressureState::Green,
            storage_mode: EcuStorageMode::ServeHot,
            avail_mib: 0,
            temp_c: 0,
            allow_bg_io: true,
            request_page_cache_trim: false,
        };
        let packed = Arc::new(AtomicU64::new(initial.pack()));
        let pressure_transitions = Arc::new(AtomicU64::new(0));
        let power = Arc::new(PowerSupervisorState::new(power_mode));
        let policy = PowerPolicy::for_mode(power_mode, unified_memory);
        let stop = Arc::new(AtomicBool::new(false));
        let spawn_bg = unified_memory || (cfg!(target_os = "linux") && power_mode != PowerMode::Full);
        if !spawn_bg {
            return Self {
                packed,
                pressure_transitions,
                power,
                policy,
                stop,
                handle: None,
            };
        }
        let packed_bg = Arc::clone(&packed);
        let transitions_bg = Arc::clone(&pressure_transitions);
        let power_bg = Arc::clone(&power);
        let stop_bg = Arc::clone(&stop);

        let handle = std::thread::Builder::new()
            .name("perence-ecu-slow".into())
            .spawn(move || {
                // Keep the background ECU monitor off the pinned GPU worker P-core.
                qwen4_cache::thread_affinity::pin_current_thread_to_pool(
                    &qwen4_cache::thread_affinity::host_topology().e_core_pool,
                );
                let mut state = EcuPressureState::Green;
                let mut last_change = Instant::now();
                #[cfg(target_os = "linux")]
                let mut nvml = NvmlClockActuator::try_open(power_mode != PowerMode::Full);
                #[cfg(target_os = "linux")]
                let mut clock_gov = PowerClockGovernor::new(ECU_CLOCK_STEP_DOWN_DWELL);
                #[cfg(target_os = "linux")]
                if let Some(ref act) = nvml {
                    power_bg
                        .clock_control_active
                        .store(act.clock_control_supported, Ordering::Relaxed);
                }
                while !stop_bg.load(Ordering::Relaxed) {
                    let sysfs_temp_c = read_peak_thermal_c();
                    #[cfg(target_os = "linux")]
                    let nvml_gpu_temp_c = nvml.as_ref().and_then(NvmlClockActuator::read_temperature_c);
                    #[cfg(not(target_os = "linux"))]
                    let nvml_gpu_temp_c: Option<u16> = None;
                    let temp_c = select_gpu_clock_temp_c(unified_memory, nvml_gpu_temp_c, sysfs_temp_c);
                    if unified_memory {
                        let (avail_bytes, mem_some, mem_full, io_some) = sample_linux_pressure();
                        let dwell_ok =
                            last_change.elapsed() >= Duration::from_secs(ECU_PRESSURE_DWELL_SECS);
                        let next = next_pressure_state(
                            state,
                            mem_some,
                            mem_full,
                            avail_bytes,
                            os_reserve_bytes,
                            dwell_ok,
                        );
                        if next != state {
                            state = next;
                            last_change = Instant::now();
                            transitions_bg.fetch_add(1, Ordering::Relaxed);
                        }
                        let snap = EcuSnapshot {
                            pressure: state,
                            storage_mode: if io_some > 5.0 || state != EcuPressureState::Green {
                                EcuStorageMode::ServePrefill
                            } else {
                                EcuStorageMode::ServeHot
                            },
                            avail_mib: (avail_bytes / (1024 * 1024)).min(u32::MAX as usize) as u32,
                            temp_c,
                            allow_bg_io: state == EcuPressureState::Green && io_some <= 5.0,
                            request_page_cache_trim: state != EcuPressureState::Green,
                        };
                        packed_bg.store(snap.pack(), Ordering::Relaxed);
                    } else {
                        let snap = EcuSnapshot {
                            pressure: EcuPressureState::Green,
                            storage_mode: EcuStorageMode::ServeHot,
                            avail_mib: 0,
                            temp_c,
                            allow_bg_io: true,
                            request_page_cache_trim: false,
                        };
                        packed_bg.store(snap.pack(), Ordering::Relaxed);
                    }

                    let requested =
                        WorkloadRegime::from_u8(power_bg.workload_regime.load(Ordering::Relaxed));
                    #[cfg(target_os = "linux")]
                    if let Some(ref mut act) = nvml {
                        let mw = act.read_power_mw();
                        power_bg.gpu_power_mw.store(mw, Ordering::Relaxed);
                        let desired_cap = policy.target_sm_clock(requested, temp_c);
                        if let Some(new_cap) = clock_gov.update(desired_cap, Instant::now()) {
                            if act.apply_clock_cap(new_cap) {
                                power_bg
                                    .gpu_sm_clock_cap_mhz
                                    .store(new_cap.reported_max_mhz(), Ordering::Relaxed);
                                power_bg
                                    .clock_cap_transitions
                                    .fetch_add(1, Ordering::Relaxed);
                            } else {
                                power_bg
                                    .clock_control_active
                                    .store(false, Ordering::Relaxed);
                                power_bg.gpu_sm_clock_cap_mhz.store(0, Ordering::Relaxed);
                            }
                        }
                    }

                    // Back off to 1 Hz while completely idle so E-cores stay asleep; wake
                    // immediately via `wake_cv` when work arrives or on shutdown.
                    let sleep_for = if requested == WorkloadRegime::Idle {
                        ECU_IDLE_POLL_INTERVAL
                    } else {
                        ECU_ACTIVE_POLL_INTERVAL
                    };
                    if let Ok(mut woken) = power_bg.wake_lock.lock() {
                        if !*woken && !stop_bg.load(Ordering::Relaxed) {
                            let (guard, _) = power_bg
                                .wake_cv
                                .wait_timeout(woken, sleep_for)
                                .unwrap_or_else(|e| e.into_inner());
                            woken = guard;
                        }
                        *woken = false;
                    } else {
                        std::thread::sleep(sleep_for);
                    }
                }
            })
            .ok();

        Self {
            packed,
            pressure_transitions,
            power,
            policy,
            stop,
            handle,
        }
    }

    /// Lock-free ~10 ns snapshot read on the hot decode path.
    pub fn snapshot(&self) -> EcuSnapshot {
        EcuSnapshot::unpack(self.packed.load(Ordering::Relaxed))
    }

    /// Active power mode (`Full`, `Auto`, or `Eco`).
    pub const fn power_mode(&self) -> PowerMode {
        self.policy.mode
    }

    /// Derived hardware-parametric power policy.
    pub const fn power_policy(&self) -> PowerPolicy {
        self.policy
    }

    /// Publishes the current workload phase from the hot GPU worker (~2 ns atomic store; wakes
    /// the slow supervisor immediately when stepping UP or leaving Idle so SM clocks boost
    /// with zero wait).
    pub fn set_workload_regime(&self, regime: WorkloadRegime) {
        let prev = self
            .power
            .workload_regime
            .swap(regime as u8, Ordering::Relaxed);
        if prev != regime as u8
            && (prev == WorkloadRegime::Idle as u8
                || matches!(
                    regime,
                    WorkloadRegime::ComputePrefill | WorkloadRegime::HighBatchDecode
                ))
        {
            self.power.notify_supervisor();
        }
    }

    /// Current effective workload regime taking thermal guard into account.
    pub fn effective_workload_regime(&self) -> WorkloadRegime {
        let raw = WorkloadRegime::from_u8(self.power.workload_regime.load(Ordering::Relaxed));
        self.policy.effective_regime(raw, self.snapshot().temp_c)
    }

    /// Number of memory-pressure state transitions observed since engine startup.
    pub fn pressure_transitions(&self) -> u64 {
        self.pressure_transitions.load(Ordering::Relaxed)
    }

    /// Creates a lock-free, clonable telemetry reader sharing this supervisor's atomic snapshot
    /// state and `telemetry` counters so `GET /debug/ecu` never blocks on the GPU worker queue.
    pub fn telemetry_reader(&self, telemetry: Arc<EcuTelemetryAtomics>) -> EcuTelemetryReader {
        EcuTelemetryReader {
            telemetry,
            packed: Arc::clone(&self.packed),
            pressure_transitions: Arc::clone(&self.pressure_transitions),
            power: Arc::clone(&self.power),
            policy: self.policy,
        }
    }
}

/// Lock-free, clonable handle for `GET /debug/ecu` that reads atomic counters and the slow
/// supervisor's packed snapshot directly from `AppState` (~10 ns, zero GPU worker queue wait).
#[derive(Debug, Clone)]
pub struct EcuTelemetryReader {
    telemetry: Arc<EcuTelemetryAtomics>,
    packed: Arc<AtomicU64>,
    pressure_transitions: Arc<AtomicU64>,
    power: Arc<PowerSupervisorState>,
    policy: PowerPolicy,
}

impl EcuTelemetryReader {
    /// Constructs a static lock-free reader (Green pressure, zero background thread) for tests
    /// or non-CUDA states.
    pub fn static_for_mode(sched_mode: SchedMode) -> Self {
        Self::static_for_modes(sched_mode, PowerMode::default())
    }

    pub fn static_for_modes(sched_mode: SchedMode, power_mode: PowerMode) -> Self {
        let initial = EcuSnapshot {
            pressure: EcuPressureState::Green,
            storage_mode: EcuStorageMode::ServeHot,
            avail_mib: 0,
            temp_c: 0,
            allow_bg_io: true,
            request_page_cache_trim: false,
        };
        Self {
            telemetry: Arc::new(EcuTelemetryAtomics::new(sched_mode)),
            packed: Arc::new(AtomicU64::new(initial.pack())),
            pressure_transitions: Arc::new(AtomicU64::new(0)),
            power: Arc::new(PowerSupervisorState::new(power_mode)),
            policy: PowerPolicy::for_mode(power_mode, false),
        }
    }

    pub fn snapshot(&self) -> EcuTelemetrySnapshot {
        let sup = EcuSnapshot::unpack(self.packed.load(Ordering::Relaxed));
        self.telemetry.snapshot_from_parts_and_power(
            sup,
            self.pressure_transitions.load(Ordering::Relaxed),
            &self.power,
            &self.policy,
        )
    }

    pub fn snapshot_json(&self) -> serde_json::Value {
        serde_json::to_value(self.snapshot()).expect("serialize EcuTelemetrySnapshot")
    }
}

/// Identifies max-frequency performance CPU IDs (`P-cores`) on hybrid big.LITTLE / P+E CPUs
/// (such as GB10 Spark's 10x Cortex-X925 @ 3.90 GHz + 10x Cortex-A725 @ 2.81 GHz), ranked by
/// L3 cache size descending (so GB10 Cluster 1 `cpu15..19` with 16 MiB L3 rank ahead of Cluster 0
/// `cpu5..9` with 8 MiB L3).
pub fn detect_performance_cpu_ids_with_l3(
    cores: &[qwen4_cache::thread_affinity::CpuCoreInfo],
) -> Vec<usize> {
    let topo = qwen4_cache::thread_affinity::CpuTopology::from_core_info(cores, None);
    if !topo.is_hybrid {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(topo.p_core_pool.len() + 1);
    if let Some(gpu_cpu) = topo.gpu_worker_cpu {
        out.push(gpu_cpu);
    }
    out.extend(topo.p_core_pool);
    out
}

/// Identifies max-frequency performance CPU IDs (`P-cores`) on hybrid big.LITTLE / P+E CPUs
/// (such as GB10 Spark's 10x Cortex-X925 @ 3.90 GHz + 10x Cortex-A725 @ 2.81 GHz).
/// Returns an empty list on homogeneous CPUs where every core has the same max frequency so no
/// artificial pinning override is applied.
pub fn detect_performance_cpu_ids(max_khz_per_cpu: &[(usize, u64)]) -> Vec<usize> {
    let cores: Vec<qwen4_cache::thread_affinity::CpuCoreInfo> = max_khz_per_cpu
        .iter()
        .map(|&(cpu, max_khz)| qwen4_cache::thread_affinity::CpuCoreInfo {
            cpu,
            max_khz,
            l3_bytes: 0,
        })
        .collect();
    detect_performance_cpu_ids_with_l3(&cores)
}

/// Reads Linux `/sys/devices/system/cpu/cpu*/cpufreq/cpuinfo_max_freq` and
/// `/sys/devices/system/cpu/cpu*/cache/index3/size` (intersected with the container cpuset) and
/// pins the calling thread to the highest-L3 performance core on hybrid CPUs (Cluster 1 `cpu15`
/// with 16 MiB L3 on GB10 Spark), recording `SERVICE_CPUS` with that core excluded so Tokio,
/// vision, ECU, and helper threads never preempt GPU dispatch. Returns `Some(cpu_id)` when pinned,
/// or `None` on homogeneous/non-Linux hosts.
pub fn pin_current_thread_to_p_core() -> Option<usize> {
    #[cfg(target_os = "linux")]
    {
        let topo = qwen4_cache::thread_affinity::host_topology();
        let target_cpu = topo.gpu_worker_cpu?;
        qwen4_cache::thread_affinity::pin_current_thread_to_cpu(target_cpu).then_some(target_cpu)
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

/// Lock-free scheduler transition and cache-window counters exposed via `GET /debug/ecu`
/// with zero GPU synchronization or worker queue stalls.
#[derive(Debug)]
pub struct EcuTelemetryAtomics {
    sched_mode: SchedMode,
    /// `0` = none yet, `1` = plain, `2` = spec.
    last_concurrent_mode: AtomicU64,
    plain_steps: AtomicU64,
    spec_rounds: AtomicU64,
    spec_mode_switches: AtomicU64,
    split_spec_ticks: AtomicU64,
    ecu_plan_ns_ema: AtomicU64,
    active_v25_splits: AtomicU64,
    active_spec_k: AtomicU64,
    l2_persist_active: AtomicBool,
    l2_persist_releases: AtomicU64,
    l2_persist_restores: AtomicU64,
    engram_pressure_trims: AtomicU64,
}

/// Serializable point-in-time snapshot returned by `GET /debug/ecu`.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct EcuTelemetrySnapshot {
    pub sched_mode: &'static str,
    pub power_mode: &'static str,
    pub workload_regime: &'static str,
    pub gpu_power_mw: u32,
    pub gpu_sm_clock_cap_mhz: u32,
    pub clock_control_active: bool,
    pub clock_cap_transitions: u64,
    pub pressure_state: &'static str,
    pub pressure_transitions: u64,
    pub avail_mib: u32,
    pub temp_c: u16,
    pub plain_steps: u64,
    pub spec_rounds: u64,
    pub spec_mode_switches: u64,
    pub split_spec_ticks: u64,
    pub ecu_plan_ns_ema: u64,
    pub active_v25_splits: u64,
    pub active_spec_k: u64,
    pub l2_persist_active: bool,
    pub l2_persist_releases: u64,
    pub l2_persist_restores: u64,
    pub engram_pressure_trims: u64,
}

impl EcuTelemetryAtomics {
    pub fn new(sched_mode: SchedMode) -> Self {
        Self {
            sched_mode,
            last_concurrent_mode: AtomicU64::new(0),
            plain_steps: AtomicU64::new(0),
            spec_rounds: AtomicU64::new(0),
            spec_mode_switches: AtomicU64::new(0),
            split_spec_ticks: AtomicU64::new(0),
            ecu_plan_ns_ema: AtomicU64::new(0),
            active_v25_splits: AtomicU64::new(0),
            active_spec_k: AtomicU64::new(0),
            l2_persist_active: AtomicBool::new(false),
            l2_persist_releases: AtomicU64::new(0),
            l2_persist_restores: AtomicU64::new(0),
            engram_pressure_trims: AtomicU64::new(0),
        }
    }

    pub fn record_split_spec_tick(&self) {
        self.split_spec_ticks.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_plan_ns(&self, ns: u64) {
        let prev = self.ecu_plan_ns_ema.load(Ordering::Relaxed);
        let next = if prev == 0 { ns } else { (prev * 3 + ns) / 4 };
        self.ecu_plan_ns_ema.store(next, Ordering::Relaxed);
    }

    pub fn record_concurrent_step(&self, is_spec: bool, v25_splits: usize, spec_k: usize) {
        let mode = if is_spec { 2u64 } else { 1u64 };
        let prev = self.last_concurrent_mode.swap(mode, Ordering::Relaxed);
        if prev != 0 && prev != mode {
            self.spec_mode_switches.fetch_add(1, Ordering::Relaxed);
        }
        if is_spec {
            self.spec_rounds.fetch_add(1, Ordering::Relaxed);
            if spec_k > 0 {
                self.active_spec_k.store(spec_k as u64, Ordering::Relaxed);
            }
        } else {
            self.plain_steps.fetch_add(1, Ordering::Relaxed);
            if v25_splits > 0 {
                self.active_v25_splits.store(v25_splits as u64, Ordering::Relaxed);
            }
        }
    }

    pub fn set_l2_persist_active(&self, active: bool) {
        self.l2_persist_active.store(active, Ordering::Relaxed);
    }

    pub fn record_l2_release(&self) {
        self.l2_persist_active.store(false, Ordering::Relaxed);
        self.l2_persist_releases.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_l2_restore(&self) {
        self.l2_persist_active.store(true, Ordering::Relaxed);
        self.l2_persist_restores.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_engram_pressure_trim(&self) {
        self.engram_pressure_trims.fetch_add(1, Ordering::Relaxed);
    }

    pub fn snapshot(&self, supervisor: &EcuSupervisor) -> EcuTelemetrySnapshot {
        self.snapshot_from_parts_and_power(
            supervisor.snapshot(),
            supervisor.pressure_transitions(),
            &supervisor.power,
            &supervisor.policy,
        )
    }

    pub fn snapshot_from_parts(
        &self,
        sup: EcuSnapshot,
        pressure_transitions: u64,
    ) -> EcuTelemetrySnapshot {
        let default_power = PowerSupervisorState::new(PowerMode::default());
        let default_policy = PowerPolicy::for_mode(PowerMode::default(), false);
        self.snapshot_from_parts_and_power(sup, pressure_transitions, &default_power, &default_policy)
    }

    fn snapshot_from_parts_and_power(
        &self,
        sup: EcuSnapshot,
        pressure_transitions: u64,
        power: &PowerSupervisorState,
        policy: &PowerPolicy,
    ) -> EcuTelemetrySnapshot {
        let raw_regime = WorkloadRegime::from_u8(power.workload_regime.load(Ordering::Relaxed));
        let eff_regime = policy.effective_regime(raw_regime, sup.temp_c);
        EcuTelemetrySnapshot {
            sched_mode: self.sched_mode.as_str(),
            power_mode: power.power_mode.as_str(),
            workload_regime: eff_regime.as_str(),
            gpu_power_mw: power.gpu_power_mw.load(Ordering::Relaxed),
            gpu_sm_clock_cap_mhz: power.gpu_sm_clock_cap_mhz.load(Ordering::Relaxed),
            clock_control_active: power.clock_control_active.load(Ordering::Relaxed),
            clock_cap_transitions: power.clock_cap_transitions.load(Ordering::Relaxed),
            pressure_state: sup.pressure.as_str(),
            pressure_transitions,
            avail_mib: sup.avail_mib,
            temp_c: sup.temp_c,
            plain_steps: self.plain_steps.load(Ordering::Relaxed),
            spec_rounds: self.spec_rounds.load(Ordering::Relaxed),
            spec_mode_switches: self.spec_mode_switches.load(Ordering::Relaxed),
            split_spec_ticks: self.split_spec_ticks.load(Ordering::Relaxed),
            ecu_plan_ns_ema: self.ecu_plan_ns_ema.load(Ordering::Relaxed),
            active_v25_splits: self.active_v25_splits.load(Ordering::Relaxed),
            active_spec_k: self.active_spec_k.load(Ordering::Relaxed),
            l2_persist_active: self.l2_persist_active.load(Ordering::Relaxed),
            l2_persist_releases: self.l2_persist_releases.load(Ordering::Relaxed),
            l2_persist_restores: self.l2_persist_restores.load(Ordering::Relaxed),
            engram_pressure_trims: self.engram_pressure_trims.load(Ordering::Relaxed),
        }
    }
}

impl Drop for EcuSupervisor {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        self.power.notify_supervisor();
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

fn sample_linux_pressure() -> (usize, f32, f32, f32) {
    #[cfg(target_os = "linux")]
    {
        let proc_avail = std::fs::read_to_string("/proc/meminfo")
            .ok()
            .and_then(|s| qwen4_weights::flat_image::parse_proc_meminfo_available_bytes(&s))
            .and_then(|v| usize::try_from(v).ok())
            .unwrap_or(usize::MAX);
        let cg_avail = read_own_cgroup_v2_available_bytes().unwrap_or(usize::MAX);
        let avail = proc_avail.min(cg_avail);
        let (mem_some, mem_full) = std::fs::read_to_string("/proc/pressure/memory")
            .ok()
            .map(|s| parse_psi_avg10(&s))
            .unwrap_or((0.0, 0.0));
        let (io_some, _) = std::fs::read_to_string("/proc/pressure/io")
            .ok()
            .map(|s| parse_psi_avg10(&s))
            .unwrap_or((0.0, 0.0));
        // If neither `/proc/meminfo` nor cgroup memory limits can be read, fail open (Green)
        // rather than synthesizing 0 available bytes and triggering permanent Red pressure.
        (avail, mem_some, mem_full, io_some)
    }
    #[cfg(not(target_os = "linux"))]
    {
        (64 * 1024 * 1024 * 1024, 0.0, 0.0, 0.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blackwell_cost_model_matches_measured_gb10_and_scales_to_5090_and_pro6000() {
        let gb10 = BlackwellCostModel::from_profile(&HardwareProfile::gb10_spark(), 8);
        assert!(gb10.unified_memory);
        assert!(!gb10.supports_green_sm_split);
        assert!(!gb10.supports_host_kv_swap);
        // Full sweep floor on GB10 (~237.5 GB/s): 18.1 GB / 237.5 GB/s ~= 76.2 ms.
        assert!((gb10.full_sweep_floor_ms - 76.2).abs() < 2.0);
        // Distinct experts law: U(1)=8, U(8)~=57.4, U(16)~=102, U(32)~=163.
        assert!((BlackwellCostModel::distinct_experts(1) - 8.0).abs() < 0.01);
        assert!((BlackwellCostModel::distinct_experts(8) - 57.4).abs() < 0.5);
        assert!((BlackwellCostModel::distinct_experts(16) - 102.0).abs() < 0.8);
        assert!((BlackwellCostModel::distinct_experts(32) - 163.0).abs() < 1.0);
        // Step-time jump across B_cliff=8 on GB10 matches measured 34 ms -> 76 ms cliff.
        let t8 = gb10.predict_step_ms(8, 0, 0);
        let t16 = gb10.predict_step_ms(16, 0, 0);
        assert!(t8 > 30.0 && t8 < 42.0, "expected ~36 ms at B=8, got {t8}");
        assert!(t16 > 72.0 && t16 < 82.0, "expected ~76 ms at B=16, got {t16}");
        // W4A4 compute slope past B=32 separates C=16 verify (B=128, e* < 2.2) from C=32 verify
        // (B=256, e* >= 2.8) so C=16 unlocks spec while C=32 prose stays in fast plain decode.
        let cold = OnlineStepTimers::default();
        let e16 = cold.online_breakeven_emit(16, 8, &gb10);
        let e32 = cold.online_breakeven_emit(32, 8, &gb10);
        assert!(e16 < 2.2, "C=16 cold breakeven must allow spec (got {e16})");
        assert!(e32 >= 2.8, "C=32 cold breakeven must protect plain decode on prose (got {e32})");

        let rtx5090 = BlackwellCostModel::from_profile(&HardwareProfile::rtx_5090(), 8);
        assert!(!rtx5090.unified_memory);
        assert!(rtx5090.supports_green_sm_split);
        assert!(rtx5090.supports_host_kv_swap);
        assert!(rtx5090.full_sweep_floor_ms < 12.0);

        let pro6000 = BlackwellCostModel::from_profile(&HardwareProfile::rtx_pro_6000(), 8);
        assert!(pro6000.supports_green_sm_split);
        assert!(pro6000.prefill_ms_per_tok < rtx5090.prefill_ms_per_tok);
    }

    #[test]
    fn context_length_kv_traffic_increases_step_time_and_tightens_prefill_chunk() {
        let gb10 = BlackwellCostModel::from_profile(&HardwareProfile::gb10_spark(), 8);
        let short_t = gb10.predict_step_ms(8, 8 * 1024, 11_264);
        let long_t = gb10.predict_step_ms(8, 8 * 16_384, 11_264);
        assert!(long_t > short_t + 5.0, "8x16K context must measurably raise step time");

        // At C=8 (<= B_cliff), never piggyback prefill onto decode; keep separate chunks.
        let (chunk_c8, piggy_c8) = gb10.plan_prefill_chunk(8, 8 * 2048, 11_264, 100.0, 2048);
        assert!(!piggy_c8);
        assert_eq!(chunk_c8, 256);

        // At C=16 (> B_cliff), piggybacking is permitted because all experts are already read.
        let (chunk_c16, piggy_c16) = gb10.plan_prefill_chunk(16, 16 * 2048, 11_264, 100.0, 2048);
        assert!(piggy_c16);
        assert!((16..=240).contains(&chunk_c16));

        // Idle (C=0) gets full chunk up to scratch cap.
        let (chunk_idle, piggy_idle) = gb10.plan_prefill_chunk(0, 0, 11_264, 100.0, 2048);
        assert!(!piggy_idle);
        assert_eq!(chunk_idle, 2048);
    }

    #[test]
    fn online_schmitt_trigger_adapts_to_measured_timers_and_avoids_flapping() {
        let gb10 = BlackwellCostModel::from_profile(&HardwareProfile::gb10_spark(), 8);
        let mut timers = OnlineStepTimers::default();
        // Measured GB10 C=8: plain=34.2 ms, complete spec round (K=8)=91.9 ms -> e* = 91.9 / 34.2 = 2.69.
        timers.record_plain_step(8, 34.2);
        timers.record_verify_round(8, 91.9);
        let e_star = timers.online_breakeven_emit(8, 8, &gb10);
        assert!((e_star - 2.69).abs() < 0.05, "got e*={e_star}");

        // Low-acceptance prose (2.20 emit/rd) stays off; structured JSON (4.50 emit/rd) enters cleanly.
        assert!(!timers.schmitt_allow_spec(8, 8, 2.20, false, &gb10));
        assert!(timers.schmitt_allow_spec(8, 8, 4.50, false, &gb10));
        // Inside hysteresis band [0.9*e*, 1.1*e*] (~[2.42, 2.96]): stays in current state (no flap).
        assert!(timers.schmitt_allow_spec(8, 8, 2.65, true, &gb10));
        assert!(!timers.schmitt_allow_spec(8, 8, 2.65, false, &gb10));
        // C=1 always allows spec.
        assert!(timers.schmitt_allow_spec(1, 8, 1.5, false, &gb10));

        // P0 #1 regression guard: concurrent batch resets dwell, then single-stream steps restore it.
        timers.record_plain_step(4, 17.5);
        assert!(!timers.should_repin_single_stream_l2(1));
        for _ in 0..ECU_L2_REPIN_DWELL_STEPS {
            timers.record_single_stream_step();
        }
        assert!(timers.should_repin_single_stream_l2(1));

        // P1 #2: hardware-safe SchedMode defaults (EcuAdaptive on UMA, Wave9 on discrete unless overridden).
        assert_eq!(SchedMode::resolve_for_hardware(None, true), SchedMode::EcuAdaptive);
        assert_eq!(SchedMode::resolve_for_hardware(None, false), SchedMode::Wave9);
        assert_eq!(SchedMode::resolve_for_hardware(Some("ecu-adaptive"), false), SchedMode::EcuAdaptive);
        assert_eq!(SchedMode::resolve_for_hardware(Some("wave9"), true), SchedMode::Wave9);

        // P2: discrete EcuSupervisor spawns no background thread and stays Green.
        let discrete_sup = EcuSupervisor::start(false, 4 * 1024 * 1024 * 1024);
        assert!(discrete_sup.handle.is_none());
        assert_eq!(discrete_sup.snapshot().pressure, EcuPressureState::Green);
    }

    #[test]
    fn cliff_aware_graph_bucket_never_pads_across_moe_cliff() {
        assert_eq!(cliff_aware_graph_bucket(1, 8, 32), Some(1));
        assert_eq!(cliff_aware_graph_bucket(4, 8, 32), Some(4));
        assert_eq!(cliff_aware_graph_bucket(8, 8, 32), Some(8));
        // 9 requests pads to dense bucket 10 (11% waste) instead of 16 (78% waste).
        assert_eq!(cliff_aware_graph_bucket(9, 8, 32), Some(10));
        // 13 requests with bucket 16 (23% waste <= 25%) pads to 16; 17 with 20 (17.6%) pads to 20.
        assert_eq!(cliff_aware_graph_bucket(13, 8, 32), Some(16));
        // 7 requests with B_cliff=8 pads at most to 8 (14% waste), never past 8.
        assert_eq!(cliff_aware_graph_bucket(7, 8, 32), Some(8));
        // With B_cliff=7, 7 stays at 7 and NEVER crosses to 8.
        assert_eq!(cliff_aware_graph_bucket(7, 7, 32), Some(7));
    }

    #[test]
    fn request_cost_and_own_cgroup_and_psi_parsers_work() {
        let short_json = estimate_request_cost(1024, 512, 2048, Some("none"), true, 0.7);
        assert_eq!(short_json.effective_prefill_tokens, 512);
        assert_eq!(short_json.expected_output_tokens, 192);
        let med_think = estimate_request_cost(1024, 0, 2048, Some("medium"), false, 0.7);
        assert!(med_think.kv_credit_pages > short_json.kv_credit_pages * 2);

        let cg = "0::/user.slice/user-1000.slice/session-1464.scope\n";
        assert_eq!(
            parse_self_cgroup_v2_path(cg).as_deref(),
            Some("/sys/fs/cgroup/user.slice/user-1000.slice/session-1464.scope")
        );
        let psi = "some avg10=4.25 avg60=1.00 avg300=0.50 total=123\nfull avg10=0.75 avg60=0.10 avg300=0.00 total=10\n";
        let (s, f) = parse_psi_avg10(psi);
        assert!((s - 4.25).abs() < 1e-4);
        assert!((f - 0.75).abs() < 1e-4);
    }

    #[test]
    fn ecu_snapshot_roundtrip_and_pressure_hysteresis() {
        let snap = EcuSnapshot {
            pressure: EcuPressureState::Yellow,
            storage_mode: EcuStorageMode::ServePrefill,
            avail_mib: 81_920,
            temp_c: 68,
            allow_bg_io: false,
            request_page_cache_trim: true,
        };
        assert_eq!(EcuSnapshot::unpack(snap.pack()), snap);

        let gib = 1024 * 1024 * 1024usize;
        // Without dwell elapsed, Yellow does not bounce back to Green.
        assert_eq!(
            next_pressure_state(EcuPressureState::Yellow, 0.2, 0.0, 40 * gib, 8 * gib, false),
            EcuPressureState::Yellow
        );
        // Once dwell elapsed and headroom recovered, transitions cleanly back to Green.
        assert_eq!(
            next_pressure_state(EcuPressureState::Yellow, 0.2, 0.0, 40 * gib, 8 * gib, true),
            EcuPressureState::Green
        );
        // Immediate emergency transition to Red even before dwell expires.
        assert_eq!(
            next_pressure_state(EcuPressureState::Green, 1.0, 3.0, 40 * gib, 8 * gib, false),
            EcuPressureState::Red
        );
    }

    #[test]
    fn rtx5090_graph_reserve_prevents_32gb_oom() {
        let rtx5090 = BlackwellCostModel::from_profile(&HardwareProfile::rtx_5090(), 8);
        let mib = 1024 * 1024usize;
        // Measured RTX 5090 post-weight free: 8,046 MiB; 24 graph buckets x 28 MiB = 672 MiB reserve.
        let pages = rtx5090.plan_kv_page_budget(&KvBudgetInputs {
            effective_free_bytes: 8046 * mib,
            total_mem_bytes: 32_607 * mib,
            n_graph_buckets: 24,
            bytes_per_graph_shape: 28 * mib,
            max_slots: 32,
            slot_state_bytes: 33 * mib,
            spec_pool_bytes: 2015 * mib,
            page_bytes: 166_400,
            max_seq_len: 32_768,
        });
        // Reserves explicit graph headroom so pages (~21.8K) stay strictly below the 22,382 OOM level.
        assert!(pages > 20_000 && pages < 22_200, "got pages={pages}");
    }

    #[test]
    fn astra_p1_online_breakeven_no_double_count_and_keyed_by_k() {
        let gb10 = BlackwellCostModel::from_profile(&HardwareProfile::gb10_spark(), 8);
        let mut timers = OnlineStepTimers::default();
        // Complete round timing already includes draft + verify + rollback + ingest:
        // plain = 25 ms, complete spec round (K=8) = 50 ms -> true breakeven is 2.0 (NOT 2.4!).
        timers.record_plain_step(8, 25.0);
        timers.record_verify_round_k(8, 8, 50.0);
        let e8 = timers.online_breakeven_emit(8, 8, &gb10);
        assert!((e8 - 2.0).abs() < 0.05, "expected ~2.0 without double-counting overhead, got {e8}");

        // Compact K=4 has its own independent timer bucket and must not overwrite K=8.
        timers.record_verify_round_k(8, 4, 35.0);
        let e4 = timers.online_breakeven_emit(8, 4, &gb10);
        let e8_after = timers.online_breakeven_emit(8, 8, &gb10);
        assert!((e4 - 1.4).abs() < 0.05, "expected ~1.4 for K=4, got {e4}");
        assert!((e8_after - 2.0).abs() < 0.05, "K=8 bucket must stay ~2.0, got {e8_after}");
    }

    #[test]
    fn astra_p2_ecu_telemetry_atomics_track_mode_switches_l2_and_pressure() {
        let tel = EcuTelemetryAtomics::new(SchedMode::EcuAdaptive);
        tel.record_concurrent_step(false, 4, 0);
        tel.record_concurrent_step(false, 4, 0);
        tel.record_concurrent_step(true, 1, 4);
        tel.record_concurrent_step(true, 1, 4);
        tel.record_concurrent_step(false, 2, 0);
        tel.record_l2_release();
        tel.record_l2_restore();
        tel.record_engram_pressure_trim();

        let sup = EcuSupervisor::start(false, 8 * 1024 * 1024 * 1024);
        let snap = tel.snapshot(&sup);
        assert_eq!(snap.sched_mode, "ecu-adaptive");
        assert_eq!(snap.plain_steps, 3);
        assert_eq!(snap.spec_rounds, 2);
        assert_eq!(snap.spec_mode_switches, 2);
        assert_eq!(snap.active_v25_splits, 2);
        assert_eq!(snap.active_spec_k, 4);
        assert_eq!(snap.l2_persist_releases, 1);
        assert_eq!(snap.l2_persist_restores, 1);
        assert_eq!(snap.engram_pressure_trims, 1);
        assert_eq!(snap.pressure_transitions, 0);
        assert_eq!(snap.pressure_state, "green");
    }

    #[test]
    fn v8_detect_performance_cpu_ids_splits_gb10_x925_p_cores_from_a725_e_cores() {
        // Exact GB10 Spark topology: CPUs 0..5, 10..15 = 2808 MHz (A725), 5..10, 15..20 = 3900 MHz (X925).
        let mut gb10_cpus = Vec::new();
        for cpu in 0..20usize {
            let mhz = if (5..10).contains(&cpu) || (15..20).contains(&cpu) {
                3_900_000u64
            } else {
                2_808_000u64
            };
            gb10_cpus.push((cpu, mhz));
        }
        assert_eq!(
            detect_performance_cpu_ids(&gb10_cpus),
            vec![5, 6, 7, 8, 9, 15, 16, 17, 18, 19]
        );
        // Homogeneous CPU (all equal frequency): returns empty (no pinning override needed).
        let hom: Vec<(usize, u64)> = (0..16).map(|c| (c, 4_500_000)).collect();
        assert!(detect_performance_cpu_ids(&hom).is_empty());
    }

    #[test]
    fn v8_ecu_telemetry_tracks_plan_ns_ema_and_split_spec_ticks() {
        let tel = EcuTelemetryAtomics::new(SchedMode::EcuAdaptive);
        tel.record_plan_ns(400);
        tel.record_plan_ns(800);
        tel.record_split_spec_tick();
        tel.record_split_spec_tick();
        let sup = EcuSupervisor::start(false, 8 * 1024 * 1024 * 1024);
        let snap = tel.snapshot(&sup);
        assert_eq!(snap.split_spec_ticks, 2);
        assert!(snap.ecu_plan_ns_ema >= 400 && snap.ecu_plan_ns_ema <= 800, "got {}", snap.ecu_plan_ns_ema);

        // Lock-free EcuTelemetryReader mirrors live atomic counters without channel sends.
        let tel_arc = Arc::new(EcuTelemetryAtomics::new(SchedMode::EcuAdaptive));
        tel_arc.record_concurrent_step(true, 0, 4);
        let reader = sup.telemetry_reader(Arc::clone(&tel_arc));
        let rsnap = reader.snapshot();
        assert_eq!(rsnap.spec_rounds, 1);
        assert_eq!(rsnap.active_spec_k, 4);
        assert_eq!(reader.snapshot_json()["sched_mode"], "ecu-adaptive");
    }

    #[test]
    fn l3_aware_p_core_ranking_prefers_cluster1_cpu15_over_cluster0_cpu5() {
        let mut cores = Vec::new();
        for cpu in 0..20usize {
            let max_khz = if (5..10).contains(&cpu) || (15..20).contains(&cpu) {
                3_900_000
            } else {
                2_808_000
            };
            let l3_bytes = if cpu < 10 {
                8 * 1024 * 1024
            } else {
                16 * 1024 * 1024
            };
            cores.push(qwen4_cache::thread_affinity::CpuCoreInfo {
                cpu,
                max_khz,
                l3_bytes,
            });
        }
        let ranked = detect_performance_cpu_ids_with_l3(&cores);
        assert_eq!(ranked, vec![15, 16, 17, 18, 19, 5, 6, 7, 8, 9]);
    }

    #[test]
    fn power_mode_parses_full_auto_and_eco_variants() {
        assert_eq!(PowerMode::parse_str("full"), Some(PowerMode::Full));
        assert_eq!(PowerMode::parse_str("full-power"), Some(PowerMode::Full));
        assert_eq!(PowerMode::parse_str("performance"), Some(PowerMode::Full));
        assert_eq!(PowerMode::parse_str("auto"), Some(PowerMode::Auto));
        assert_eq!(PowerMode::parse_str("balanced"), Some(PowerMode::Auto));
        assert_eq!(PowerMode::parse_str("eco"), Some(PowerMode::Eco));
        assert_eq!(PowerMode::parse_str("low-power"), Some(PowerMode::Eco));
        assert_eq!(PowerMode::parse_str("invalid"), None);
        assert_eq!(PowerMode::default(), PowerMode::Auto);
    }

    #[test]
    fn power_policy_distinguishes_full_auto_and_eco_throughput_vs_power_tradeoffs() {
        let full = PowerPolicy::for_mode(PowerMode::Full, true);
        let auto = PowerPolicy::for_mode(PowerMode::Auto, true);
        let eco = PowerPolicy::for_mode(PowerMode::Eco, true);

        // Full power never caps SM clocks, never shrinks K/prefill, and keeps tree speculation on.
        assert_eq!(full.target_sm_clock(WorkloadRegime::Idle, 60), SmClockCap::Unlocked);
        assert_eq!(
            full.target_sm_clock(WorkloadRegime::MemBoundDecode, 85),
            SmClockCap::Unlocked
        );
        assert_eq!(full.max_single_stream_drafts(7, 85), 7);
        assert!(full.allow_dflash2_tree(85));
        assert_eq!(full.spec_energy_multiplier(85), 1.0);
        assert_eq!(full.prefill_chunk_cap(4096, 85), 4096);
        assert_eq!(full.eco_coalesce_window(), Duration::ZERO);

        // Auto caps idle and memory-bound decode clocks to bandwidth knee, unlocks for prefill/high-batch,
        // keeps full throughput knobs under normal temps, and only derates under ThermalGuard (>= 75 C).
        assert_eq!(
            auto.target_sm_clock(WorkloadRegime::Idle, 60),
            SmClockCap::Locked {
                min_mhz: 300,
                max_mhz: 600
            }
        );
        assert_eq!(
            auto.target_sm_clock(WorkloadRegime::MemBoundDecode, 62),
            SmClockCap::Locked {
                min_mhz: 300,
                max_mhz: 1450
            }
        );
        assert_eq!(
            auto.target_sm_clock(WorkloadRegime::HighBatchDecode, 62),
            SmClockCap::Unlocked
        );
        assert_eq!(
            auto.target_sm_clock(WorkloadRegime::ComputePrefill, 62),
            SmClockCap::Unlocked
        );
        assert_eq!(auto.max_single_stream_drafts(7, 62), 7);
        assert!(auto.allow_dflash2_tree(62));
        assert_eq!(auto.prefill_chunk_cap(4096, 62), 4096);
        assert_eq!(auto.eco_coalesce_window(), Duration::ZERO);
        // Thermal guard kicks in at 75 C in Auto.
        assert_eq!(
            auto.effective_regime(WorkloadRegime::ComputePrefill, 78),
            WorkloadRegime::ThermalGuard
        );
        assert_eq!(auto.max_single_stream_drafts(7, 78), 4);
        assert!(!auto.allow_dflash2_tree(78));
        assert!(auto.spec_energy_multiplier(78) > 1.0);
        assert_eq!(auto.prefill_chunk_cap(4096, 78), 1024);

        // Eco aggressively reduces clocks, draft depth, tree speculation, prefill spikes, and coalesces.
        assert_eq!(
            eco.target_sm_clock(WorkloadRegime::MemBoundDecode, 55),
            SmClockCap::Locked {
                min_mhz: 300,
                max_mhz: 1150
            }
        );
        assert_eq!(
            eco.target_sm_clock(WorkloadRegime::ComputePrefill, 55),
            SmClockCap::Locked {
                min_mhz: 300,
                max_mhz: 1800
            }
        );
        assert_eq!(eco.max_single_stream_drafts(7, 55), 4);
        assert!(!eco.allow_dflash2_tree(55));
        assert!(eco.spec_energy_multiplier(55) > 1.25);
        assert_eq!(eco.prefill_chunk_cap(4096, 55), 1024);
        assert_eq!(eco.eco_coalesce_window(), Duration::from_millis(3));
        // Eco thermal guard triggers earlier (65 C).
        assert_eq!(eco.max_single_stream_drafts(7, 66), 2);
        assert_eq!(eco.prefill_chunk_cap(4096, 66), 512);
    }

    #[test]
    fn power_clock_governor_boosts_immediately_and_dwells_before_stepping_down() {
        let t0 = Instant::now();
        let mut gov = PowerClockGovernor::new(Duration::from_millis(500));
        let decode_cap = SmClockCap::Locked {
            min_mhz: 300,
            max_mhz: 1450,
        };
        let idle_cap = SmClockCap::Locked {
            min_mhz: 300,
            max_mhz: 600,
        };

        // Initial state is Unlocked. Requesting decode_cap (step DOWN) must dwell 500 ms.
        assert_eq!(gov.update(decode_cap, t0), None);
        assert_eq!(gov.update(decode_cap, t0 + Duration::from_millis(499)), None);
        assert_eq!(
            gov.update(decode_cap, t0 + Duration::from_millis(500)),
            Some(decode_cap)
        );

        // Requesting prefill boost (step UP to Unlocked) fires IMMEDIATELY (0 ms dwell).
        assert_eq!(
            gov.update(SmClockCap::Unlocked, t0 + Duration::from_millis(505)),
            Some(SmClockCap::Unlocked)
        );

        // Stepping down again starts a fresh dwell window; interrupting resets the timer.
        assert_eq!(gov.update(idle_cap, t0 + Duration::from_millis(600)), None);
        assert_eq!(
            gov.update(SmClockCap::Unlocked, t0 + Duration::from_millis(900)),
            None
        );
        assert_eq!(gov.update(idle_cap, t0 + Duration::from_millis(1000)), None);
        assert_eq!(
            gov.update(idle_cap, t0 + Duration::from_millis(1500)),
            Some(idle_cap)
        );
    }

    #[test]
    fn ecu_supervisor_and_telemetry_expose_power_mode_and_workload_regime() {
        let sup = EcuSupervisor::start_with_power_mode(false, 8 * 1024 * 1024 * 1024, PowerMode::Eco);
        assert_eq!(sup.power_mode(), PowerMode::Eco);
        sup.set_workload_regime(WorkloadRegime::MemBoundDecode);

        let tel = Arc::new(EcuTelemetryAtomics::new(SchedMode::EcuAdaptive));
        let reader = sup.telemetry_reader(Arc::clone(&tel));
        let json = reader.snapshot_json();
        assert_eq!(json["power_mode"], "eco");
        assert_eq!(json["workload_regime"], "mem-bound-decode");
        assert_eq!(json["gpu_sm_clock_cap_mhz"], 0);
        assert_eq!(json["clock_control_active"], false);
        assert_eq!(json["clock_cap_transitions"], 0);
    }

    #[test]
    fn pr2_codex_discrete_gpu_clock_policy_uses_nvml_gpu_temp_not_hot_cpu_sysfs() {
        // Discrete GPU with NVML temp uses NVML GPU temp (62 C), ignoring hot 95 C CPU thermal zone.
        assert_eq!(select_gpu_clock_temp_c(false, Some(62), 95), 62);
        // Discrete GPU without NVML temp never lets CPU thermal zone falsely throttle the GPU.
        assert_eq!(select_gpu_clock_temp_c(false, None, 95), 0);
        // Unified-memory SoC (GB10) falls back to SoC thermal zone when NVML temp is absent,
        // and still prefers NVML GPU temp when present.
        assert_eq!(select_gpu_clock_temp_c(true, None, 86), 86);
        assert_eq!(select_gpu_clock_temp_c(true, Some(74), 86), 74);
    }

    #[test]
    fn pro6000_cost_model_unlocks_c4_c8_c16_c32_c64_spec_without_cold_prior_veto() {
        let pro6000_prof = HardwareProfile::rtx_pro_6000();
        let pro6000 = BlackwellCostModel::from_profile_with_bw(&pro6000_prof, 8, Some(1597.0));
        let cold = OnlineStepTimers::default();
        for (c, k) in [(4, 4), (8, 4), (16, 4), (32, 4), (64, 4)] {
            let prior = cold.online_breakeven_emit(c, k, &pro6000);
            assert!(
                prior <= 2.60,
                "PRO 6000 cold prior for C={c} K={k} must allow spec (<=2.60), got {prior}"
            );
        }
    }
}
