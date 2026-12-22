use std::path::Path;

mod capacity;
mod inventory;
pub use inventory::{MachineInventory, NvmeDrive};
mod placement;
pub use capacity::{HostCapacity, HostResourcePlan};
pub use placement::{PeerTransport, Replica, TensorShard, plan_replicas};

#[cfg(not(feature = "cuda"))]
use anyhow::bail;
use anyhow::{Context, Result, ensure};

use crate::cache::{L2ArenaPlanner, L2DeviceLimits};
use crate::contracts::DeviceInfo;
use crate::host_runtime::read_cgroup_v2_limits;

pub const DEFAULT_MIN_FREE_DISK_BYTES: u64 = 750 * 1024 * 1024 * 1024;
pub const PCIE_GEN5_GT_S: f64 = 32.0;

pub trait PreflightDevice: Send + Sync {
    fn device_info(&self, device: i32) -> Result<DeviceInfo>;
    fn nvlink_peer_access(&self, device: i32, peer: i32) -> Result<bool>;
    fn pcie_peer_access(&self, _device: i32, _peer: i32) -> Result<bool> {
        Ok(false)
    }
}

pub struct CudaDeviceQuery;

impl PreflightDevice for CudaDeviceQuery {
    fn device_info(&self, device: i32) -> Result<DeviceInfo> {
        #[cfg(feature = "cuda")]
        {
            crate::cuda_ffi::query_native_device_info(device)
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = device;
            bail!("native device preflight requires the cuda feature")
        }
    }

    fn nvlink_peer_access(&self, device: i32, peer: i32) -> Result<bool> {
        #[cfg(feature = "cuda")]
        {
            crate::cuda_ffi::query_native_nvlink_peer(device, peer).or_else(|error| {
                tracing::warn!(%error, device, peer, "NVLink status unavailable, checking CUDA peer access");
                Ok(false)
            })
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (device, peer);
            bail!("native NVLink preflight requires the cuda feature")
        }
    }

    #[cfg(feature = "cuda")]
    fn pcie_peer_access(&self, device: i32, peer: i32) -> Result<bool> {
        unsafe extern "C" {
            fn cudaDeviceCanAccessPeer(result: *mut i32, device: i32, peer: i32) -> i32;
        }
        let mut accessible = 0;
        let status = unsafe { cudaDeviceCanAccessPeer(&mut accessible, device, peer) };
        ensure!(
            status == 0,
            "cannot query peer access {device} -> {peer}, CUDA status {status}"
        );
        Ok(accessible != 0)
    }
}

#[derive(Debug, Clone)]
pub struct PreflightReport {
    pub infos: [DeviceInfo; 2],
    pub limits: [L2DeviceLimits; 2],
    pub transport: PeerTransport,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PciLinkInfo {
    pub speed_gt_s: f64,
    pub width: u32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct NvlinkTopology {
    pub lanes: [u32; 2],
    pub bandwidth_gbps: [f64; 2],
    pub nvswitch_present: bool,
    pub fabricmanager_active: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KernelKnobs {
    pub read_ahead_kb: Option<u64>,
    pub nr_requests: Option<u64>,
    pub scheduler: Option<String>,
    pub swappiness: Option<u32>,
    pub thp_mode: Option<String>,
}

#[derive(Debug, Clone)]
pub struct HostPreflightConfig {
    pub min_free_disk_bytes: u64,
    pub strict_disk_check: bool,
    pub min_host_ram_bytes: u64,
    pub require_pcie_gen5_x16: bool,
    pub require_same_numa: bool,
    pub min_nvlink_lanes: u32,
}

impl Default for HostPreflightConfig {
    fn default() -> Self {
        Self {
            min_free_disk_bytes: DEFAULT_MIN_FREE_DISK_BYTES,
            strict_disk_check: false,
            min_host_ram_bytes: 0,
            require_pcie_gen5_x16: false,
            require_same_numa: false,
            min_nvlink_lanes: 1,
        }
    }
}

#[derive(Debug, Clone)]
pub struct HostPreflightReport {
    pub inventory: MachineInventory,
    pub gpu_numa_nodes: [Option<u32>; 2],
    pub cross_socket_upi: bool,
    pub pcie_links: [Option<PciLinkInfo>; 2],
    pub nvlink: NvlinkTopology,
    pub host_ram_total_bytes: Option<u64>,
    pub host_available_bytes: Option<u64>,
    pub cgroup_available_bytes: Option<u64>,
    pub cgroup_memory_max_bytes: Option<u64>,
    pub memlock_soft_bytes: Option<u64>,
    pub filesystem_kind: String,
    pub free_disk_bytes: Option<u64>,
    pub kernel_knobs: KernelKnobs,
    pub warnings: Vec<String>,
}

fn device_limits(info: &DeviceInfo) -> L2DeviceLimits {
    L2DeviceLimits {
        physical_l2_bytes: info.physical_l2_bytes,
        persisting_l2_max_bytes: info.persisting_l2_max,
        access_policy_max_window_bytes: info.access_policy_max_window_bytes,
    }
}

fn check_device(rank: usize, info: &DeviceInfo, required_bytes: u64) -> Result<L2DeviceLimits> {
    let name = info.name.to_ascii_lowercase();
    let model = name.strip_prefix("nvidia ").unwrap_or(&name);
    ensure!(
        info.compute_capability == (9, 0) && (model == "h200" || model.starts_with("h200 ")),
        "rank {rank} is not an sm_90a NVIDIA H200: {} {:?}",
        info.name,
        info.compute_capability
    );
    ensure!(
        info.free_memory_bytes >= required_bytes,
        "insufficient free HBM on rank {rank}: required {required_bytes} bytes, found {} bytes",
        info.free_memory_bytes
    );
    let limits = device_limits(info);
    L2ArenaPlanner::new(limits)?;
    Ok(limits)
}

fn peer_transport(
    devices: &dyn PreflightDevice,
    [a, b]: [i32; 2],
) -> Result<Option<PeerTransport>> {
    if devices.nvlink_peer_access(a, b)? && devices.nvlink_peer_access(b, a)? {
        return Ok(Some(PeerTransport::NvLink));
    }
    if devices.pcie_peer_access(a, b)? && devices.pcie_peer_access(b, a)? {
        return Ok(Some(PeerTransport::Pcie));
    }
    Ok(None)
}

pub fn preflight_ranks(
    devices: &dyn PreflightDevice,
    required_bytes: [u64; 2],
) -> Result<PreflightReport> {
    let infos = [devices.device_info(0)?, devices.device_info(1)?];
    let limits = [
        check_device(0, &infos[0], required_bytes[0])?,
        check_device(1, &infos[1], required_bytes[1])?,
    ];
    let transport = peer_transport(devices, [0, 1])?
        .context("missing bidirectional GPU peer access, both 0 -> 1 and 1 -> 0 are required")?;
    Ok(PreflightReport {
        infos,
        limits,
        transport,
    })
}

pub fn clamp_l2_readback(
    requested: L2DeviceLimits,
    actual: L2DeviceLimits,
) -> Result<L2DeviceLimits> {
    let planner = L2ArenaPlanner::new(requested)?;
    let clamped = planner.clamp_readback(actual)?;
    let plan = clamped.plan(&[])?;
    clamped.validate_readback(actual, &plan)?;
    Ok(clamped.limits())
}

pub fn min_l2_limits(limits: [L2DeviceLimits; 2]) -> L2DeviceLimits {
    L2DeviceLimits {
        physical_l2_bytes: limits[0].physical_l2_bytes.min(limits[1].physical_l2_bytes),
        persisting_l2_max_bytes: limits[0]
            .persisting_l2_max_bytes
            .min(limits[1].persisting_l2_max_bytes),
        access_policy_max_window_bytes: limits[0]
            .access_policy_max_window_bytes
            .min(limits[1].access_policy_max_window_bytes),
    }
}

pub fn parse_pcie_link_speed(raw: &str) -> Result<f64> {
    let token = raw
        .split_whitespace()
        .next()
        .context("empty PCIe link speed")?;
    let speed = token.parse::<f64>().context("parse PCIe link speed")?;
    ensure!(speed.is_finite() && speed > 0.0, "invalid PCIe link speed");
    Ok(speed)
}

pub fn parse_pcie_link_width(raw: &str) -> Result<u32> {
    let width = raw.trim().parse::<u32>().context("parse PCIe link width")?;
    ensure!(width > 0, "invalid PCIe link width");
    Ok(width)
}

pub fn parse_active_bracket_token(raw: &str) -> Option<String> {
    for token in raw.split_whitespace() {
        if let Some(inner) = token
            .strip_prefix('[')
            .and_then(|rest| rest.strip_suffix(']'))
        {
            return Some(inner.to_owned());
        }
    }
    None
}

pub fn parse_meminfo_total_bytes(raw: &str) -> Result<u64> {
    meminfo_bytes(raw, "MemTotal:")
}

fn meminfo_bytes(raw: &str, key: &str) -> Result<u64> {
    let mut fields = raw
        .lines()
        .find_map(|line| line.strip_prefix(key))
        .with_context(|| format!("missing {key} in /proc/meminfo"))?
        .split_whitespace();
    let kb = fields
        .next()
        .context("missing memory value")?
        .parse::<u64>()?;
    ensure!(fields.next() == Some("kB"), "invalid unit for {key}");
    kb.checked_mul(1024).context("host RAM size overflow")
}

pub fn parse_nvlink_status(raw: &str) -> (u32, f64) {
    let mut lanes = 0u32;
    let mut bw_gbps = 0.0f64;
    for line in raw.lines() {
        if !line.contains("Link ") || !line.contains("GB/s") {
            continue;
        }
        if let Some(pos) = line.find("GB/s") {
            let prefix = &line[..pos];
            if let Some(val) = prefix
                .split_whitespace()
                .last()
                .and_then(|token| token.parse::<f64>().ok())
                && val > 0.0
            {
                lanes += 1;
                bw_gbps += val;
            }
        }
    }
    (lanes, bw_gbps)
}

pub fn gpu_attachment(ordinal: u32) -> (Option<u32>, Option<PciLinkInfo>) {
    let Ok(bdf) = crate::host_runtime::get_gpu_pci_bus_id(ordinal) else {
        return (None, None);
    };
    let base = Path::new("/sys/bus/pci/devices").join(bdf);
    let read = |file| std::fs::read_to_string(base.join(file)).ok();
    let node = read("numa_node").and_then(|s| s.trim().parse::<u32>().ok());
    let speed = read("current_link_speed").and_then(|s| parse_pcie_link_speed(&s).ok());
    let width = read("current_link_width").and_then(|s| parse_pcie_link_width(&s).ok());
    (
        node,
        speed
            .zip(width)
            .map(|(speed_gt_s, width)| PciLinkInfo { speed_gt_s, width }),
    )
}

pub fn preflight_host(
    model_dir: Option<&Path>,
    config: &HostPreflightConfig,
) -> Result<HostPreflightReport> {
    let cgroup = read_cgroup_v2_limits()?;
    #[cfg(target_os = "linux")]
    {
        preflight_host_linux(model_dir, config, cgroup)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (model_dir, config);
        Ok(HostPreflightReport {
            inventory: MachineInventory::default(),
            gpu_numa_nodes: [None, None],
            cross_socket_upi: false,
            pcie_links: [None, None],
            nvlink: NvlinkTopology {
                lanes: [0, 0],
                bandwidth_gbps: [0.0, 0.0],
                nvswitch_present: false,
                fabricmanager_active: false,
            },
            host_ram_total_bytes: None,
            host_available_bytes: None,
            cgroup_available_bytes: None,
            cgroup_memory_max_bytes: cgroup.memory_max_bytes,
            memlock_soft_bytes: None,
            filesystem_kind: "unsupported".into(),
            free_disk_bytes: None,
            kernel_knobs: KernelKnobs {
                read_ahead_kb: None,
                nr_requests: None,
                scheduler: None,
                swappiness: None,
                thp_mode: None,
            },
            warnings: vec!["host preflight checks require Linux".into()],
        })
    }
}

#[cfg(target_os = "linux")]
fn preflight_host_linux(
    model_dir: Option<&Path>,
    config: &HostPreflightConfig,
    cgroup: crate::host_runtime::CgroupV2Limits,
) -> Result<HostPreflightReport> {
    use std::fs;
    use std::process::Command;

    let mut warnings = Vec::new();
    let mut gpu_numa_nodes = [None, None];
    let mut pcie_links = [None, None];
    let mut nvlink_lanes = [0u32; 2];
    let mut nvlink_bw = [0.0f64; 2];

    for rank in 0..2 {
        let (node, link) = gpu_attachment(rank as u32);
        gpu_numa_nodes[rank] = node;
        pcie_links[rank] = link;
        if let Some(PciLinkInfo { speed_gt_s, width }) = link
            && (speed_gt_s < PCIE_GEN5_GT_S || width < 16)
        {
            let msg = format!(
                "GPU {rank} PCIe link is {speed_gt_s} GT/s x{width} (expected Gen5 32 GT/s x16)"
            );
            if config.require_pcie_gen5_x16 {
                anyhow::bail!(msg);
            }
            warnings.push(msg);
        }
        let selector = crate::host_runtime::resolve_cuda_visible_selector(rank as u32)
            .unwrap_or_else(|_| rank.to_string());
        if let Ok(output) = Command::new("nvidia-smi")
            .args(["nvlink", "-s", "-i", &selector])
            .output()
            && output.status.success()
            && let Ok(text) = std::str::from_utf8(&output.stdout)
        {
            let (lanes, bw) = parse_nvlink_status(text);
            nvlink_lanes[rank] = lanes;
            nvlink_bw[rank] = bw;
            if lanes < config.min_nvlink_lanes {
                warnings.push(format!(
                    "GPU {rank} reports {lanes} active NVLink lanes ({bw:.1} GB/s)"
                ));
            }
        }
    }

    let cross_socket_upi = matches!(
        (gpu_numa_nodes[0], gpu_numa_nodes[1]),
        (Some(a), Some(b)) if a != b
    );
    if cross_socket_upi {
        let msg = format!(
            "GPUs span NUMA nodes {:?} and {:?} (cross-socket UPI traffic possible)",
            gpu_numa_nodes[0], gpu_numa_nodes[1]
        );
        if config.require_same_numa {
            anyhow::bail!(msg);
        }
        warnings.push(msg);
    }

    let nvswitch_present = fs::read_dir("/dev")
        .map(|entries| {
            entries.flatten().any(|entry| {
                entry
                    .file_name()
                    .to_string_lossy()
                    .starts_with("nvidia-nvswitch")
            })
        })
        .unwrap_or(false);
    let fabricmanager_active = if nvswitch_present {
        detect_fabricmanager_active()
    } else {
        false
    };
    if nvswitch_present && !fabricmanager_active {
        warnings.push("NVSwitch device present but nvidia-fabricmanager is not active".into());
    }

    let meminfo = fs::read_to_string("/proc/meminfo").context("read host RAM capacity")?;
    let host_ram_total_bytes = Some(parse_meminfo_total_bytes(&meminfo)?);
    let host_available_bytes = Some(meminfo_bytes(&meminfo, "MemAvailable:")?);
    let cgroup_memory_max_bytes = cgroup.memory_max_bytes;
    let effective_ram_bytes = match (host_ram_total_bytes, cgroup_memory_max_bytes) {
        (Some(total), Some(cap)) => Some(total.min(cap)),
        (Some(total), None) => Some(total),
        (None, Some(cap)) => Some(cap),
        (None, None) => None,
    };
    if config.min_host_ram_bytes > 0
        && let Some(available) = effective_ram_bytes
    {
        ensure!(
            available >= config.min_host_ram_bytes,
            "insufficient host RAM: required {} bytes, found {available} bytes",
            config.min_host_ram_bytes
        );
    }

    let memlock_soft_bytes = read_rlimit_memlock();
    if let Some(limit) = memlock_soft_bytes
        && limit != u64::MAX
        && limit < 4 * 1024 * 1024 * 1024
    {
        warnings.push(format!("RLIMIT_MEMLOCK soft limit is only {limit} bytes"));
    }

    let (filesystem_kind, free_disk_bytes) = if let Some(dir) = model_dir {
        let kind = crate::loader::classify_filesystem(dir)
            .map(|fs_kind| fs_kind.as_str().to_owned())
            .unwrap_or_else(|_| "unknown".into());
        let free = read_free_disk_bytes(dir);
        if let Some(avail) = free
            && avail < config.min_free_disk_bytes
        {
            let msg = format!(
                "insufficient free disk space at {}: required {} bytes, found {avail} bytes",
                dir.display(),
                config.min_free_disk_bytes
            );
            if config.strict_disk_check {
                anyhow::bail!(msg);
            }
            warnings.push(msg);
        }
        (kind, free)
    } else {
        ("unspecified".into(), None)
    };

    let inventory = MachineInventory::detect(model_dir);
    let kernel_knobs = audit_kernel_knobs(&mut warnings, &inventory);

    Ok(HostPreflightReport {
        inventory,
        gpu_numa_nodes,
        cross_socket_upi,
        pcie_links,
        nvlink: NvlinkTopology {
            lanes: nvlink_lanes,
            bandwidth_gbps: nvlink_bw,
            nvswitch_present,
            fabricmanager_active,
        },
        host_ram_total_bytes,
        host_available_bytes,
        cgroup_available_bytes: cgroup.available_bytes,
        cgroup_memory_max_bytes,
        memlock_soft_bytes,
        filesystem_kind,
        free_disk_bytes,
        kernel_knobs,
        warnings,
    })
}

#[cfg(target_os = "linux")]
fn detect_fabricmanager_active() -> bool {
    let Ok(entries) = std::fs::read_dir("/proc") else {
        return false;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if !name.bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        if let Ok(comm) = std::fs::read_to_string(entry.path().join("comm"))
            && comm.trim().contains("nv-fabricmanage")
        {
            return true;
        }
    }
    false
}

#[cfg(target_os = "linux")]
fn read_rlimit_memlock() -> Option<u64> {
    let mut limit = libc::rlimit {
        rlim_cur: 0,
        rlim_max: 0,
    };
    if unsafe { libc::getrlimit(libc::RLIMIT_MEMLOCK, &mut limit) } != 0 {
        return None;
    }
    if limit.rlim_cur == libc::RLIM_INFINITY {
        Some(u64::MAX)
    } else {
        Some(limit.rlim_cur)
    }
}

#[cfg(target_os = "linux")]
fn read_free_disk_bytes(path: &Path) -> Option<u64> {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;

    let c_path = CString::new(path.as_os_str().as_bytes()).ok()?;
    let mut stat: libc::statvfs = unsafe { std::mem::zeroed() };
    if unsafe { libc::statvfs(c_path.as_ptr(), &mut stat) } != 0 {
        return None;
    }
    (stat.f_bavail as u64).checked_mul(stat.f_frsize as u64)
}

#[cfg(target_os = "linux")]
fn audit_kernel_knobs(warnings: &mut Vec<String>, inventory: &MachineInventory) -> KernelKnobs {
    use std::fs;

    let swappiness = fs::read_to_string("/proc/sys/vm/swappiness")
        .ok()
        .and_then(|s| s.trim().parse::<u32>().ok());
    if let Some(value) = swappiness
        && value > 10
    {
        warnings.push(format!("vm.swappiness={value} (recommend <= 10)"));
    }
    let thp_mode = fs::read_to_string("/sys/kernel/mm/transparent_hugepage/enabled")
        .ok()
        .and_then(|s| parse_active_bracket_token(&s));
    if let Some(mode) = thp_mode.as_deref()
        && mode != "madvise"
    {
        warnings.push(format!("THP mode is {mode} (recommend madvise)"));
    }
    let mut read_ahead_kb = None;
    let mut nr_requests = None;
    let mut scheduler = None;
    if let [dev] = inventory.backing_devices.as_slice() {
        let queue = Path::new("/sys/class/block").join(dev).join("queue");
        read_ahead_kb = fs::read_to_string(queue.join("read_ahead_kb"))
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok());
        nr_requests = fs::read_to_string(queue.join("nr_requests"))
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok());
        scheduler = fs::read_to_string(queue.join("scheduler"))
            .ok()
            .and_then(|s| parse_active_bracket_token(&s));
        if let Some(mode) = scheduler.as_deref()
            && mode != "none"
        {
            warnings.push(format!("{dev} scheduler is {mode} (recommend none)"));
        }
    }
    KernelKnobs {
        read_ahead_kb,
        nr_requests,
        scheduler,
        swappiness,
        thp_mode,
    }
}
