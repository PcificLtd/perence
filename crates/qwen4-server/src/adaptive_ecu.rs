use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use qwen4_core::HardwareProfile;

pub const MOE_NUM_EXPERTS: f64 = 256.0;
pub const MOE_TOP_K: f64 = 8.0;
pub const MOE_TOTAL_EXPERT_BYTES: f64 = 18.1e9;
pub const ECU_PRESSURE_DWELL_SECS: u64 = 2;
pub const ECU_L2_REPIN_DWELL_STEPS: u32 = 32;
pub const SPEC_SCHMITT_HYSTERESIS: f32 = 0.10;
pub const ECU_CLOCK_STEP_DOWN_DWELL: Duration = Duration::from_millis(500);
pub const ECU_ACTIVE_POLL_INTERVAL: Duration = Duration::from_millis(100);
pub const ECU_IDLE_POLL_INTERVAL: Duration = Duration::from_millis(1000);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PowerMode {
    Full,
    #[default]
    Auto,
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SmClockCap {
    #[default]
    Unlocked,
    Locked { min_mhz: u32, max_mhz: u32 },
}

impl SmClockCap {
    const fn rank_mhz(self) -> u32 {
        match self {
            Self::Unlocked => u32::MAX,
            Self::Locked { max_mhz, .. } => max_mhz,
        }
    }

    pub const fn reported_max_mhz(self) -> u32 {
        match self {
            Self::Unlocked => 0,
            Self::Locked { max_mhz, .. } => max_mhz,
        }
    }
}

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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SchedMode {
    Wave9,
    AlwaysPlain,
    AlwaysSpec,
    #[default]
    EcuAdaptive,
}

impl SchedMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Wave9 => "wave9",
            Self::AlwaysPlain => "plain",
            Self::AlwaysSpec => "always-spec",
            Self::EcuAdaptive => "ecu-adaptive",
        }
    }

    pub fn from_env_str(raw: Option<&str>) -> Self {
        Self::resolve_for_hardware(raw, true)
    }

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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EcuSnapshot {
    pub pressure: EcuPressureState,
    pub storage_mode: EcuStorageMode,
    pub avail_mib: u32,
    pub temp_c: u16,
    pub allow_bg_io: bool,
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

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BlackwellCostModel {
    pub unified_memory: bool,
    pub sm_count: u32,
    pub l2_bytes: usize,
    pub sustained_bw_gbps: f64,
    pub full_sweep_floor_ms: f64,
    pub prefill_ms_per_tok: f64,
    pub moe_direct_b_cliff: usize,
    pub supports_green_sm_split: bool,
    pub supports_host_kv_swap: bool,
    pub bg_io_bw_cap_gbps: f64,
}

impl BlackwellCostModel {
    pub fn from_profile(profile: &HardwareProfile, moe_direct_b_cliff: usize) -> Self {
        Self::from_profile_with_bw(profile, moe_direct_b_cliff, None)
    }

    pub fn from_profile_with_bw(
        profile: &HardwareProfile,
        moe_direct_b_cliff: usize,
        measured_bw_gbps: Option<f64>,
    ) -> Self {
        let sustained_bw_gbps = measured_bw_gbps.unwrap_or_else(|| {
            if profile.unified_memory {
                237.0
            } else if profile.target_arch.starts_with("sm_100") {
                8000.0
            } else {
                1792.0
            }
        });
        let full_sweep_floor_ms = (MOE_TOTAL_EXPERT_BYTES / (sustained_bw_gbps * 1e9)) * 1000.0;
        let sm_count = (profile.sm_count.max(1)) as u32;
        let prefill_ms_per_tok = 0.218 * (48.0 / sm_count as f64);
        let supports_green_sm_split = (!profile.unified_memory && sm_count >= 96)
            || (profile.unified_memory && sm_count >= 48);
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

    pub fn distinct_experts(b: usize) -> f64 {
        if b == 0 {
            return 0.0;
        }
        MOE_NUM_EXPERTS * (1.0 - ((MOE_NUM_EXPERTS - MOE_TOP_K) / MOE_NUM_EXPERTS).powi(b as i32))
    }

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

    pub fn predict_step_ms(
        &self,
        b_rows: usize,
        sum_kv_tokens: usize,
        kv_bytes_per_token: usize,
    ) -> f64 {
        let moe_bytes = self.moe_weight_bytes(b_rows);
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
        let compute_ms = if b_rows > 32 {
            ((b_rows - 32) as f64) * self.prefill_ms_per_tok * 2.2
        } else {
            0.0
        };
        let kv_ms =
            ((sum_kv_tokens * kv_bytes_per_token) as f64 / (self.sustained_bw_gbps * 1e9)) * 1000.0;
        moe_ms + compute_ms + kv_ms
    }
}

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

#[derive(Debug, Clone)]
pub struct OnlineStepTimers {
    plain_ms: [f32; 65],
    verify_ms: [[f32; 17]; 65],
    overhead_rho: f32,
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

    pub fn record_verify_round(&mut self, c: usize, elapsed_ms: f32) {
        self.record_verify_round_k(c, 8, elapsed_ms);
    }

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

    pub fn record_single_stream_step(&mut self) {
        self.single_stream_dwell = self.single_stream_dwell.saturating_add(1);
    }

    pub fn should_repin_single_stream_l2(&self, active_c: usize) -> bool {
        active_c <= 1 && self.single_stream_dwell >= ECU_L2_REPIN_DWELL_STEPS
    }

    pub fn plain_ms_for(&self, c: usize) -> f32 {
        self.plain_ms[c.min(64)]
    }

    pub fn online_breakeven_emit(&self, c: usize, k: usize, model: &BlackwellCostModel) -> f32 {
        let idx = c.min(64);
        let kb = k.min(16);
        let tp = self.plain_ms[idx];
        let tv = self.verify_ms[idx][kb];
        if tp > 0.0 && tv > 0.0 {
            return (tv / tp).clamp(1.2, 6.0);
        }
        let p_est = model.predict_step_ms(c.max(1), 0, 0).max(0.5);
        let v_est = model.predict_step_ms(c.saturating_mul(k).max(1), 0, 0).max(p_est);
        let prior = (1.0 + f64::from(self.overhead_rho)) * (v_est / p_est);
        (prior as f32).clamp(1.4, 4.5)
    }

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
        if unsafe { get_power(self.device, &mut mw) } == Self::NVML_SUCCESS {
            mw
        } else {
            0
        }
    }

    fn read_temperature_c(&self) -> Option<u16> {
        let get_temp = self.fn_get_temperature?;
        let mut temp_c = 0u32;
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
            unsafe {
                let _ = reset(self.device);
            }
        }
        if let Some(shutdown) = self.fn_shutdown {
            unsafe {
                let _ = shutdown();
            }
        }
        if !self.handle.is_null() {
            unsafe {
                let _ = libc::dlclose(self.handle);
            }
        }
    }
}

pub struct EcuSupervisor {
    packed: Arc<AtomicU64>,
    pressure_transitions: Arc<AtomicU64>,
    power: Arc<PowerSupervisorState>,
    policy: PowerPolicy,
    stop: Arc<AtomicBool>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl EcuSupervisor {
    pub fn start(unified_memory: bool, os_reserve_bytes: usize) -> Self {
        Self::start_with_power_mode(unified_memory, os_reserve_bytes, PowerMode::from_env())
    }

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

    pub fn snapshot(&self) -> EcuSnapshot {
        EcuSnapshot::unpack(self.packed.load(Ordering::Relaxed))
    }

    pub const fn power_mode(&self) -> PowerMode {
        self.policy.mode
    }

    pub const fn power_policy(&self) -> PowerPolicy {
        self.policy
    }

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

    pub fn effective_workload_regime(&self) -> WorkloadRegime {
        let raw = WorkloadRegime::from_u8(self.power.workload_regime.load(Ordering::Relaxed));
        self.policy.effective_regime(raw, self.snapshot().temp_c)
    }

    pub fn pressure_transitions(&self) -> u64 {
        self.pressure_transitions.load(Ordering::Relaxed)
    }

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

#[derive(Debug, Clone)]
pub struct EcuTelemetryReader {
    telemetry: Arc<EcuTelemetryAtomics>,
    packed: Arc<AtomicU64>,
    pressure_transitions: Arc<AtomicU64>,
    power: Arc<PowerSupervisorState>,
    policy: PowerPolicy,
}

impl EcuTelemetryReader {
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

#[derive(Debug)]
pub struct EcuTelemetryAtomics {
    sched_mode: SchedMode,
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
        assert!(gb10.supports_green_sm_split);
        assert!(!gb10.supports_host_kv_swap);
        assert!((gb10.full_sweep_floor_ms - 76.2).abs() < 2.0);
        assert!((BlackwellCostModel::distinct_experts(1) - 8.0).abs() < 0.01);
        assert!((BlackwellCostModel::distinct_experts(8) - 57.4).abs() < 0.5);
        assert!((BlackwellCostModel::distinct_experts(16) - 102.0).abs() < 0.8);
        assert!((BlackwellCostModel::distinct_experts(32) - 163.0).abs() < 1.0);
        let t8 = gb10.predict_step_ms(8, 0, 0);
        let t16 = gb10.predict_step_ms(16, 0, 0);
        assert!(t8 > 30.0 && t8 < 42.0, "expected ~36 ms at B=8, got {t8}");
        assert!(t16 > 72.0 && t16 < 82.0, "expected ~76 ms at B=16, got {t16}");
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
    fn context_length_kv_traffic_increases_step_time() {
        let gb10 = BlackwellCostModel::from_profile(&HardwareProfile::gb10_spark(), 8);
        let short_t = gb10.predict_step_ms(8, 8 * 1024, 11_264);
        let long_t = gb10.predict_step_ms(8, 8 * 16_384, 11_264);
        assert!(long_t > short_t + 5.0, "8x16K context must measurably raise step time");
    }

    #[test]
    fn online_schmitt_trigger_adapts_to_measured_timers_and_avoids_flapping() {
        let gb10 = BlackwellCostModel::from_profile(&HardwareProfile::gb10_spark(), 8);
        let mut timers = OnlineStepTimers::default();
        timers.record_plain_step(8, 34.2);
        timers.record_verify_round(8, 91.9);
        let e_star = timers.online_breakeven_emit(8, 8, &gb10);
        assert!((e_star - 2.69).abs() < 0.05, "got e*={e_star}");

        assert!(!timers.schmitt_allow_spec(8, 8, 2.20, false, &gb10));
        assert!(timers.schmitt_allow_spec(8, 8, 4.50, false, &gb10));
        assert!(timers.schmitt_allow_spec(8, 8, 2.65, true, &gb10));
        assert!(!timers.schmitt_allow_spec(8, 8, 2.65, false, &gb10));
        assert!(timers.schmitt_allow_spec(1, 8, 1.5, false, &gb10));

        timers.record_plain_step(4, 17.5);
        assert!(!timers.should_repin_single_stream_l2(1));
        for _ in 0..ECU_L2_REPIN_DWELL_STEPS {
            timers.record_single_stream_step();
        }
        assert!(timers.should_repin_single_stream_l2(1));

        assert_eq!(SchedMode::resolve_for_hardware(None, true), SchedMode::EcuAdaptive);
        assert_eq!(SchedMode::resolve_for_hardware(None, false), SchedMode::Wave9);
        assert_eq!(SchedMode::resolve_for_hardware(Some("ecu-adaptive"), false), SchedMode::EcuAdaptive);
        assert_eq!(SchedMode::resolve_for_hardware(Some("wave9"), true), SchedMode::Wave9);
    }

    #[test]
    fn full_power_discrete_supervisor_starts_green_without_a_background_worker() {
        let discrete_sup =
            EcuSupervisor::start_with_power_mode(false, 4 * 1024 * 1024 * 1024, PowerMode::Full);
        assert_eq!(discrete_sup.power_mode(), PowerMode::Full);
        assert!(discrete_sup.handle.is_none());
        assert_eq!(discrete_sup.snapshot().pressure, EcuPressureState::Green);
    }

    #[test]
    fn own_cgroup_and_psi_parsers_work() {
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
        assert_eq!(
            next_pressure_state(EcuPressureState::Yellow, 0.2, 0.0, 40 * gib, 8 * gib, false),
            EcuPressureState::Yellow
        );
        assert_eq!(
            next_pressure_state(EcuPressureState::Yellow, 0.2, 0.0, 40 * gib, 8 * gib, true),
            EcuPressureState::Green
        );
        assert_eq!(
            next_pressure_state(EcuPressureState::Green, 1.0, 3.0, 40 * gib, 8 * gib, false),
            EcuPressureState::Red
        );
    }

    #[test]
    fn astra_p1_online_breakeven_no_double_count_and_keyed_by_k() {
        let gb10 = BlackwellCostModel::from_profile(&HardwareProfile::gb10_spark(), 8);
        let mut timers = OnlineStepTimers::default();
        timers.record_plain_step(8, 25.0);
        timers.record_verify_round_k(8, 8, 50.0);
        let e8 = timers.online_breakeven_emit(8, 8, &gb10);
        assert!((e8 - 2.0).abs() < 0.05, "expected ~2.0 without double-counting overhead, got {e8}");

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
        assert_eq!(sup.power_mode(), PowerMode::from_env());
        assert_eq!(sup.handle.is_some(), cfg!(target_os = "linux") && sup.power_mode() != PowerMode::Full);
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
        assert_eq!(
            auto.effective_regime(WorkloadRegime::ComputePrefill, 78),
            WorkloadRegime::ThermalGuard
        );
        assert_eq!(auto.max_single_stream_drafts(7, 78), 4);
        assert!(!auto.allow_dflash2_tree(78));
        assert!(auto.spec_energy_multiplier(78) > 1.0);
        assert_eq!(auto.prefill_chunk_cap(4096, 78), 1024);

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

        assert_eq!(gov.update(decode_cap, t0), None);
        assert_eq!(gov.update(decode_cap, t0 + Duration::from_millis(499)), None);
        assert_eq!(
            gov.update(decode_cap, t0 + Duration::from_millis(500)),
            Some(decode_cap)
        );

        assert_eq!(
            gov.update(SmClockCap::Unlocked, t0 + Duration::from_millis(505)),
            Some(SmClockCap::Unlocked)
        );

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
        assert_eq!(select_gpu_clock_temp_c(false, Some(62), 95), 62);
        assert_eq!(select_gpu_clock_temp_c(false, None, 95), 0);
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
