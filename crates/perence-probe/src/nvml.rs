use crate::protocol::{GpuMetrics, GpuProcessInfo};
use libloading::{Library, Symbol};
use std::collections::{HashMap, HashSet};
use std::ffi::{CStr, c_char, c_int, c_uint, c_void};
use std::process::Command;

const NVML_SUCCESS: c_int = 0;
const NVML_ERROR_INSUFFICIENT_SIZE: c_int = 7;
const NVML_CLOCK_GRAPHICS: c_uint = 0;
const NVML_TEMPERATURE_GPU: c_uint = 0;

pub fn decode_throttle_reasons(mask: u64) -> Vec<String> {
    if mask == 0 {
        return vec!["None".to_string()];
    }
    const BITS: &[(u64, &str)] = &[
        (0x0000_0000_0000_0001, "GpuIdle"),
        (0x0000_0000_0000_0002, "ApplicationsClocksSetting"),
        (0x0000_0000_0000_0004, "SwPowerCap"),
        (0x0000_0000_0000_0008, "HwSlowdown"),
        (0x0000_0000_0000_0010, "SyncBoost"),
        (0x0000_0000_0000_0020, "SwThermalSlowdown"),
        (0x0000_0000_0000_0040, "HwThermalSlowdown"),
        (0x0000_0000_0000_0080, "HwPowerBrakeSlowdown"),
        (0x0000_0000_0000_0100, "DisplayClockSetting"),
    ];
    let mut out = Vec::new();
    for &(bit, name) in BITS {
        if (mask & bit) != 0 {
            out.push(name.to_string());
        }
    }
    if out.is_empty() {
        out.push(format!("Unknown(0x{mask:x})"));
    }
    out
}

#[repr(C)]
#[derive(Default, Clone, Copy)]
struct NvmlUtilization {
    gpu: c_uint,
    memory: c_uint,
}

#[repr(C)]
#[derive(Default, Clone, Copy)]
struct NvmlMemory {
    total: u64,
    free: u64,
    used: u64,
}

#[repr(C)]
#[derive(Default, Clone, Copy)]
struct NvmlProcessInfoV2 {
    pid: c_uint,
    used_gpu_memory: u64,
    gpu_instance_id: c_uint,
    compute_instance_id: c_uint,
}

#[derive(Debug, Clone)]
pub struct NvmlStaticInfo {
    pub name: String,
    pub driver_version: Option<String>,
    pub vram_total_bytes: Option<u64>,
    pub max_clock_mhz: u32,
}

type FnInit = unsafe extern "C" fn() -> c_int;
type FnShutdown = unsafe extern "C" fn() -> c_int;
type FnGetCount = unsafe extern "C" fn(*mut c_uint) -> c_int;
type FnGetHandle = unsafe extern "C" fn(c_uint, *mut *mut c_void) -> c_int;
type FnGetName = unsafe extern "C" fn(*mut c_void, *mut c_char, c_uint) -> c_int;
type FnGetDriver = unsafe extern "C" fn(*mut c_char, c_uint) -> c_int;
type FnGetUtil = unsafe extern "C" fn(*mut c_void, *mut NvmlUtilization) -> c_int;
#[repr(C)]
struct FanSpeedInfo {
    version: c_uint,
    fan: c_uint,
    speed: c_uint,
}

type FnGetFanRpm = unsafe extern "C" fn(*mut c_void, *mut FanSpeedInfo) -> c_int;

fn fan_rpm(device: *mut c_void, read: Option<FnGetFanRpm>, fan: u32) -> Option<u32> {
    let query = read?;
    let mut info = FanSpeedInfo {
        version: (1 << 24) | size_of::<FanSpeedInfo>() as u32,
        fan,
        speed: 0,
    };
    (unsafe { query(device, &mut info) } == NVML_SUCCESS).then_some(info.speed)
}

type FnGetPcie = unsafe extern "C" fn(*mut c_void, c_uint, *mut c_uint) -> c_int;
type FnGetClock = unsafe extern "C" fn(*mut c_void, c_uint, *mut c_uint) -> c_int;
type FnGetPower = unsafe extern "C" fn(*mut c_void, *mut c_uint) -> c_int;
type FnGetTemp = unsafe extern "C" fn(*mut c_void, c_uint, *mut c_uint) -> c_int;
type FnGetReasons = unsafe extern "C" fn(*mut c_void, *mut u64) -> c_int;
type FnGetMem = unsafe extern "C" fn(*mut c_void, *mut NvmlMemory) -> c_int;
type FnGetProcs = unsafe extern "C" fn(*mut c_void, *mut c_uint, *mut NvmlProcessInfoV2) -> c_int;

fn pcie_rates(device: *mut c_void, read: Option<FnGetPcie>) -> (Option<u32>, Option<u32>) {
    const TX: c_uint = 0;
    const RX: c_uint = 1;
    let sample = |kind| {
        let mut value = 0;
        let query = read?;
        (unsafe { query(device, kind, &mut value) } == NVML_SUCCESS).then_some(value)
    };
    (sample(RX), sample(TX))
}

pub struct NvmlBackend {
    _lib: Library,
    device: *mut c_void,
    fn_shutdown: Option<FnShutdown>,
    fn_util: Option<FnGetUtil>,
    fn_fan: Option<FnGetFanRpm>,
    fn_pcie: Option<FnGetPcie>,
    fn_clock: Option<FnGetClock>,
    fn_max_clock: Option<FnGetClock>,
    fn_power: Option<FnGetPower>,
    fn_power_limit: Option<FnGetPower>,
    fn_temp: Option<FnGetTemp>,
    fn_reasons: Option<FnGetReasons>,
    fn_mem: Option<FnGetMem>,
    fn_procs: Option<FnGetProcs>,
    power_limit_supported: bool,
    mem_info_supported: bool,
    static_info: NvmlStaticInfo,
}

unsafe impl Send for NvmlBackend {}

impl Drop for NvmlBackend {
    fn drop(&mut self) {
        if let Some(shutdown) = self.fn_shutdown {
            let _ = unsafe { shutdown() };
        }
    }
}

impl NvmlBackend {
    pub fn try_load() -> Option<Self> {
        const CANDIDATES: &[&str] = &[
            "libnvidia-ml.so.1",
            "/lib/aarch64-linux-gnu/libnvidia-ml.so.1",
            "/usr/lib/aarch64-linux-gnu/libnvidia-ml.so.1",
            "/usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1",
            "/usr/lib64/libnvidia-ml.so.1",
        ];

        let mut loaded = None;
        for path in CANDIDATES {
            if let Ok(lib) = unsafe { Library::new(path) } {
                loaded = Some(lib);
                break;
            }
        }
        let lib = loaded?;

        unsafe {
            let init: Symbol<'_, FnInit> = lib
                .get(b"nvmlInit_v2\0")
                .or_else(|_| lib.get(b"nvmlInit\0"))
                .ok()?;
            if init() != NVML_SUCCESS {
                return None;
            }

            let fn_shutdown = lib.get::<FnShutdown>(b"nvmlShutdown\0").ok().map(|s| *s);
            let get_count: Symbol<'_, FnGetCount> = lib
                .get(b"nvmlDeviceGetCount_v2\0")
                .or_else(|_| lib.get(b"nvmlDeviceGetCount\0"))
                .ok()?;
            let mut count: c_uint = 0;
            if get_count(&mut count) != NVML_SUCCESS || count == 0 {
                if let Some(sh) = fn_shutdown {
                    let _ = sh();
                }
                return None;
            }

            let get_handle: Symbol<'_, FnGetHandle> = lib
                .get(b"nvmlDeviceGetHandleByIndex_v2\0")
                .or_else(|_| lib.get(b"nvmlDeviceGetHandleByIndex\0"))
                .ok()?;
            let mut device: *mut c_void = std::ptr::null_mut();
            if get_handle(0, &mut device) != NVML_SUCCESS || device.is_null() {
                if let Some(sh) = fn_shutdown {
                    let _ = sh();
                }
                return None;
            }

            let mut name_buf = [0 as c_char; 96];
            let name = if let Ok(get_name) = lib.get::<FnGetName>(b"nvmlDeviceGetName\0") {
                if get_name(device, name_buf.as_mut_ptr(), name_buf.len() as c_uint) == NVML_SUCCESS
                {
                    CStr::from_ptr(name_buf.as_ptr())
                        .to_string_lossy()
                        .into_owned()
                } else {
                    "NVIDIA GPU".to_string()
                }
            } else {
                "NVIDIA GPU".to_string()
            };

            let mut drv_buf = [0 as c_char; 80];
            let driver_version = if let Ok(get_drv) =
                lib.get::<FnGetDriver>(b"nvmlSystemGetDriverVersion\0")
            {
                if get_drv(drv_buf.as_mut_ptr(), drv_buf.len() as c_uint) == NVML_SUCCESS {
                    Some(
                        CStr::from_ptr(drv_buf.as_ptr())
                            .to_string_lossy()
                            .into_owned(),
                    )
                } else {
                    None
                }
            } else {
                None
            };

            let fn_util = lib
                .get::<FnGetUtil>(b"nvmlDeviceGetUtilizationRates\0")
                .ok()
                .map(|s| *s);
            let fn_fan = lib
                .get::<FnGetFanRpm>(b"nvmlDeviceGetFanSpeedRPM\0")
                .ok()
                .map(|s| *s);
            let fn_pcie = lib
                .get::<FnGetPcie>(b"nvmlDeviceGetPcieThroughput\0")
                .ok()
                .map(|s| *s);
            let fn_clock = lib
                .get::<FnGetClock>(b"nvmlDeviceGetClockInfo\0")
                .ok()
                .map(|s| *s);
            let fn_max_clock = lib
                .get::<FnGetClock>(b"nvmlDeviceGetMaxClockInfo\0")
                .ok()
                .map(|s| *s);
            let fn_power = lib
                .get::<FnGetPower>(b"nvmlDeviceGetPowerUsage\0")
                .ok()
                .map(|s| *s);
            let fn_power_limit = lib
                .get::<FnGetPower>(b"nvmlDeviceGetPowerManagementLimit\0")
                .ok()
                .map(|s| *s);
            let fn_temp = lib
                .get::<FnGetTemp>(b"nvmlDeviceGetTemperature\0")
                .ok()
                .map(|s| *s);
            let fn_reasons = lib
                .get::<FnGetReasons>(b"nvmlDeviceGetCurrentClocksEventReasons\0")
                .or_else(|_| lib.get::<FnGetReasons>(b"nvmlDeviceGetCurrentClocksThrottleReasons\0"))
                .ok()
                .map(|s| *s);
            let fn_mem = lib
                .get::<FnGetMem>(b"nvmlDeviceGetMemoryInfo\0")
                .ok()
                .map(|s| *s);
            let fn_procs = lib
                .get::<FnGetProcs>(b"nvmlDeviceGetComputeRunningProcesses_v3\0")
                .or_else(|_| lib.get::<FnGetProcs>(b"nvmlDeviceGetComputeRunningProcesses_v2\0"))
                .ok()
                .map(|s| *s);

            let mut max_clock_mhz = 0u32;
            if let Some(f) = fn_max_clock {
                let _ = f(device, NVML_CLOCK_GRAPHICS, &mut max_clock_mhz);
            }

            let mut power_limit_supported = false;
            if let Some(f) = fn_power_limit {
                let mut limit_mw = 0u32;
                if f(device, &mut limit_mw) == NVML_SUCCESS && limit_mw > 0 {
                    power_limit_supported = true;
                }
            }

            let mut vram_total_bytes = None;
            let mut mem_info_supported = false;
            if let Some(f) = fn_mem {
                let mut m = NvmlMemory::default();
                if f(device, &mut m) == NVML_SUCCESS && m.total > 0 {
                    vram_total_bytes = Some(m.total);
                    mem_info_supported = true;
                }
            }

            Some(Self {
                _lib: lib,
                device,
                fn_shutdown,
                fn_util,
                fn_fan,
                fn_pcie,
                fn_clock,
                fn_max_clock,
                fn_power,
                fn_power_limit,
                fn_temp,
                fn_reasons,
                fn_mem,
                fn_procs,
                power_limit_supported,
                mem_info_supported,
                static_info: NvmlStaticInfo {
                    name,
                    driver_version,
                    vram_total_bytes,
                    max_clock_mhz,
                },
            })
        }
    }

    pub fn static_info(&self) -> &NvmlStaticInfo {
        &self.static_info
    }

    pub fn sample(
        &self,
        prev_majflt: &mut HashMap<u32, u64>,
        cached_procs: &mut Vec<GpuProcessInfo>,
        refresh_procs: bool,
    ) -> GpuMetrics {
        let mut util = NvmlUtilization::default();
        if let Some(f) = self.fn_util {
            let _ = unsafe { f(self.device, &mut util) };
        }

        let mut clock_mhz = 0u32;
        if let Some(f) = self.fn_clock {
            let _ = unsafe { f(self.device, NVML_CLOCK_GRAPHICS, &mut clock_mhz) };
        }

        let mut max_clock_mhz = self.static_info.max_clock_mhz;
        if max_clock_mhz == 0
            && let Some(f) = self.fn_max_clock
        {
            let _ = unsafe { f(self.device, NVML_CLOCK_GRAPHICS, &mut max_clock_mhz) };
        }

        let mut power_mw = 0u32;
        if let Some(f) = self.fn_power {
            let _ = unsafe { f(self.device, &mut power_mw) };
        }

        let mut power_limit_w = None;
        if self.power_limit_supported
            && let Some(f) = self.fn_power_limit
        {
            let mut limit_mw = 0u32;
            if unsafe { f(self.device, &mut limit_mw) } == NVML_SUCCESS && limit_mw > 0 {
                power_limit_w = Some(limit_mw as f64 / 1000.0);
            }
        }

        let mut temp_c = 0u32;
        if let Some(f) = self.fn_temp {
            let _ = unsafe { f(self.device, NVML_TEMPERATURE_GPU, &mut temp_c) };
        }

        let mut throttle_mask = 0u64;
        if let Some(f) = self.fn_reasons {
            let _ = unsafe { f(self.device, &mut throttle_mask) };
        }

        let mut vram_used_bytes = None;
        let mut vram_total_bytes = self.static_info.vram_total_bytes;
        if self.mem_info_supported
            && let Some(f) = self.fn_mem
        {
            let mut m = NvmlMemory::default();
            if unsafe { f(self.device, &mut m) } == NVML_SUCCESS && m.total > 0 {
                vram_used_bytes = Some(m.used);
                vram_total_bytes = Some(m.total);
            }
        }

        let processes = if refresh_procs && let Some(f) = self.fn_procs {
            let mut processes = Vec::new();
            let mut cap: c_uint = 32;
            let mut buf = vec![NvmlProcessInfoV2::default(); cap as usize];
            let mut rc = unsafe { f(self.device, &mut cap, buf.as_mut_ptr()) };
            if rc == NVML_ERROR_INSUFFICIENT_SIZE && cap > 0 && cap <= 512 {
                buf.resize(cap as usize, NvmlProcessInfoV2::default());
                rc = unsafe { f(self.device, &mut cap, buf.as_mut_ptr()) };
            }
            if rc == NVML_SUCCESS {
                let mut active_pids = Vec::with_capacity(cap as usize);
                for p in buf.iter().take(cap as usize) {
                    active_pids.push(p.pid);
                    let proc_name = crate::sysfs::read_proc_name(p.pid)
                        .unwrap_or_else(|| format!("pid-{}", p.pid));
                    let counters = crate::sysfs::read_proc_pid_counters(p.pid);
                    let prev = prev_majflt.insert(p.pid, counters.major_faults);
                    let delta_major = match prev {
                        Some(old) => counters.major_faults.saturating_sub(old),
                        None => 0,
                    };
                    let mem_mib = if p.used_gpu_memory == u64::MAX {
                        0.0
                    } else {
                        p.used_gpu_memory as f64 / (1024.0 * 1024.0)
                    };
                    processes.push(GpuProcessInfo {
                        pid: p.pid,
                        name: proc_name,
                        gpu_mem_mib: (mem_mib * 10.0).round() / 10.0,
                        voluntary_ctxt_switches: counters.voluntary_ctxt_switches,
                        nonvoluntary_ctxt_switches: counters.nonvoluntary_ctxt_switches,
                        minor_faults: counters.minor_faults,
                        major_faults: counters.major_faults,
                        delta_major_faults: delta_major,
                    });
                }
                prune_stale_majflt(prev_majflt, &active_pids);
            }
            *cached_procs = processes.clone();
            processes
        } else {
            clone_cached_processes_zero_deltas(cached_procs)
        };

        let (pcie_rx_kb_s, pcie_tx_kb_s) = pcie_rates(self.device, self.fn_pcie);
        GpuMetrics {
            available: true,
            pcie_rx_kb_s,
            pcie_tx_kb_s,
            gpm: None,
            fan_rpm: [0, 1].map(|fan| fan_rpm(self.device, self.fn_fan, fan)),
            sm_util_pct: util.gpu as f64,
            mem_ctrl_util_pct: util.memory as f64,
            clock_mhz,
            max_clock_mhz,
            power_w: (power_mw as f64 / 100.0).round() / 10.0,
            power_limit_w,
            temp_c: temp_c as f64,
            throttle_mask,
            throttle_reasons: decode_throttle_reasons(throttle_mask),
            vram_used_bytes,
            vram_total_bytes,
            processes,
        }
    }
}

pub fn prune_stale_majflt(prev_majflt: &mut HashMap<u32, u64>, active_pids: &[u32]) {
    let active: HashSet<u32> = active_pids.iter().copied().collect();
    prev_majflt.retain(|pid, _| active.contains(pid));
}

pub fn clone_cached_processes_zero_deltas(cached: &[GpuProcessInfo]) -> Vec<GpuProcessInfo> {
    cached
        .iter()
        .map(|p| {
            let mut c = p.clone();
            c.delta_major_faults = 0;
            c
        })
        .collect()
}

pub fn sample_nvidia_smi_fallback() -> Option<GpuMetrics> {
    let out = Command::new("nvidia-smi")
        .args([
            "--query-gpu=utilization.gpu,utilization.memory,clocks.gr,clocks.max.gr,power.draw,power.limit,temperature.gpu,clocks_event_reasons.active",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let line = String::from_utf8_lossy(&out.stdout);
    let parts: Vec<&str> = line.lines().next()?.split(',').map(|s| s.trim()).collect();
    if parts.len() < 8 {
        return None;
    }
    let mask = parts[7]
        .strip_prefix("0x")
        .and_then(|h| u64::from_str_radix(h, 16).ok())
        .unwrap_or(0);
    Some(GpuMetrics {
        available: true,
        sm_util_pct: parts[0].parse().unwrap_or(0.0),
        mem_ctrl_util_pct: parts[1].parse().unwrap_or(0.0),
        clock_mhz: parts[2].parse().unwrap_or(0),
        max_clock_mhz: parts[3].parse().unwrap_or(0),
        power_w: parts[4].parse().unwrap_or(0.0),
        power_limit_w: parts[5].parse().ok(),
        temp_c: parts[6].parse().unwrap_or(0.0),
        throttle_mask: mask,
        throttle_reasons: decode_throttle_reasons(mask),
        pcie_rx_kb_s: None,
        pcie_tx_kb_s: None,
        gpm: None,
        fan_rpm: [None; 2],
        vram_used_bytes: None,
        vram_total_bytes: None,
        processes: Vec::new(),
    })
}

pub fn empty_gpu_metrics() -> GpuMetrics {
    GpuMetrics {
        available: false,
        sm_util_pct: 0.0,
        mem_ctrl_util_pct: 0.0,
        clock_mhz: 0,
        max_clock_mhz: 0,
        power_w: 0.0,
        power_limit_w: None,
        temp_c: 0.0,
        throttle_mask: 0,
        throttle_reasons: vec!["None".to_string()],
        pcie_rx_kb_s: None,
        pcie_tx_kb_s: None,
        gpm: None,
        fan_rpm: [None; 2],
        vram_used_bytes: None,
        vram_total_bytes: None,
        processes: Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tachometers_distinguish_stopped_missing_and_turning_fans() {
        unsafe extern "C" fn read(_: *mut c_void, info: *mut FanSpeedInfo) -> c_int {
            let info = unsafe { &mut *info };
            if info.version != 0x0100000c || info.fan > 1 {
                return 2;
            }
            info.speed = info.fan * 1280;
            NVML_SUCCESS
        }
        let device = std::ptr::null_mut();
        assert_eq!(fan_rpm(device, Some(read), 0), Some(0));
        assert_eq!(fan_rpm(device, Some(read), 1), Some(1280));
        assert_eq!(fan_rpm(device, Some(read), 2), None);
        assert_eq!(fan_rpm(device, None, 0), None);
    }

    #[test]
    fn link_rates_keep_receive_and_transmit_separate_from_missing_data() {
        unsafe extern "C" fn counter(_: *mut c_void, kind: c_uint, out: *mut c_uint) -> c_int {
            unsafe { *out = if kind == 0 { 0 } else { 321 } };
            NVML_SUCCESS
        }
        let device = std::ptr::null_mut();
        assert_eq!(pcie_rates(device, Some(counter)), (Some(321), Some(0)));
        assert_eq!(pcie_rates(device, None), (None, None));
        let mut old = serde_json::to_value(empty_gpu_metrics()).unwrap();
        old.as_object_mut().unwrap().remove("pcie_rx_kb_s");
        old.as_object_mut().unwrap().remove("pcie_tx_kb_s");
        let gpu: GpuMetrics = serde_json::from_value(old).unwrap();
        assert_eq!(gpu.pcie_rx_kb_s, None);
    }
}
