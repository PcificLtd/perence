use crate::nvml::NvmlStaticInfo;
use crate::protocol::NodeTopology;
use std::fs;
use std::process::Command;

#[derive(Debug, Clone)]
pub struct ChipSpec {
    pub vendor: String,
    pub gpu_arch: String,
    pub sm_count: u32,
    pub l2_cache_bytes: u64,
    pub memory_type: String,
    pub unified_memory: bool,
    pub peak_bandwidth_gbps: f64,
}

const MIB: u64 = 1024 * 1024;

pub fn lookup_chip_spec(chip_name: &str) -> ChipSpec {
    let lower = chip_name.to_ascii_lowercase();

    if lower.contains("gb10") {
        return ChipSpec {
            vendor: "NVIDIA".into(),
            gpu_arch: "Blackwell sm_121".into(),
            sm_count: 48,
            l2_cache_bytes: 24 * MIB,
            memory_type: "LPDDR5X Unified".into(),
            unified_memory: true,
            peak_bandwidth_gbps: 237.0,
        };
    }
    if lower.contains("b200") || lower.contains("gb200") {
        return ChipSpec {
            vendor: "NVIDIA".into(),
            gpu_arch: "Blackwell sm_100".into(),
            sm_count: 148,
            l2_cache_bytes: 126 * MIB,
            memory_type: "HBM3e".into(),
            unified_memory: false,
            peak_bandwidth_gbps: 8000.0,
        };
    }
    if lower.contains("h200") {
        return ChipSpec {
            vendor: "NVIDIA".into(),
            gpu_arch: "Hopper sm_90".into(),
            sm_count: 132,
            l2_cache_bytes: 50 * MIB,
            memory_type: "HBM3e".into(),
            unified_memory: false,
            peak_bandwidth_gbps: 4800.0,
        };
    }
    if lower.contains("h100") {
        return ChipSpec {
            vendor: "NVIDIA".into(),
            gpu_arch: "Hopper sm_90".into(),
            sm_count: 132,
            l2_cache_bytes: 50 * MIB,
            memory_type: "HBM3".into(),
            unified_memory: false,
            peak_bandwidth_gbps: 3350.0,
        };
    }
    if lower.contains("a100") {
        return ChipSpec {
            vendor: "NVIDIA".into(),
            gpu_arch: "Ampere sm_80".into(),
            sm_count: 108,
            l2_cache_bytes: 40 * MIB,
            memory_type: "HBM2e".into(),
            unified_memory: false,
            peak_bandwidth_gbps: 2039.0,
        };
    }
    if lower.contains("pro 6000") || (lower.contains("6000") && lower.contains("blackwell")) {
        let peak_bandwidth_gbps = if lower.contains("server") {
            1597.6
        } else {
            1792.0
        };
        return ChipSpec {
            vendor: "NVIDIA".into(),
            gpu_arch: "Blackwell sm_120".into(),
            sm_count: 188,
            l2_cache_bytes: 128 * MIB,
            memory_type: "GDDR7 ECC".into(),
            unified_memory: false,
            peak_bandwidth_gbps,
        };
    }
    if lower.contains("5090") {
        return ChipSpec {
            vendor: "NVIDIA".into(),
            gpu_arch: "Blackwell sm_120".into(),
            sm_count: 170,
            l2_cache_bytes: 96 * MIB,
            memory_type: "GDDR7".into(),
            unified_memory: false,
            peak_bandwidth_gbps: 1792.0,
        };
    }
    if lower.contains("4090") {
        return ChipSpec {
            vendor: "NVIDIA".into(),
            gpu_arch: "Ada Lovelace sm_89".into(),
            sm_count: 128,
            l2_cache_bytes: 72 * MIB,
            memory_type: "GDDR6X".into(),
            unified_memory: false,
            peak_bandwidth_gbps: 1008.0,
        };
    }
    if lower.contains("apple")
        || lower.contains("m4")
        || lower.contains("m3")
        || lower.contains("m2")
        || lower.contains("m1")
    {
        let (cores, bw) = if lower.contains("ultra") {
            (76, 800.0)
        } else if lower.contains("m4 max") {
            (40, 546.0)
        } else if lower.contains("m3 max") {
            (40, 400.0)
        } else if lower.contains("max") {
            (38, 400.0)
        } else if lower.contains("m4 pro") {
            (20, 273.0)
        } else if lower.contains("pro") {
            (18, 200.0)
        } else {
            (10, 120.0)
        };
        return ChipSpec {
            vendor: "Apple".into(),
            gpu_arch: "Apple Silicon Metal".into(),
            sm_count: cores,
            l2_cache_bytes: 16 * MIB,
            memory_type: "LPDDR5X Unified".into(),
            unified_memory: true,
            peak_bandwidth_gbps: bw,
        };
    }
    if lower.contains("mi300") {
        return ChipSpec {
            vendor: "AMD".into(),
            gpu_arch: "CDNA 3 gfx942".into(),
            sm_count: 304,
            l2_cache_bytes: 256 * MIB,
            memory_type: "HBM3".into(),
            unified_memory: false,
            peak_bandwidth_gbps: 5300.0,
        };
    }
    if lower.contains("radeon") || lower.contains("amd") {
        return ChipSpec {
            vendor: "AMD".into(),
            gpu_arch: "RDNA".into(),
            sm_count: 64,
            l2_cache_bytes: 64 * MIB,
            memory_type: "GDDR6".into(),
            unified_memory: false,
            peak_bandwidth_gbps: 800.0,
        };
    }
    if lower.contains("nvidia") {
        return ChipSpec {
            vendor: "NVIDIA".into(),
            gpu_arch: "NVIDIA CUDA".into(),
            sm_count: 64,
            l2_cache_bytes: 32 * MIB,
            memory_type: "GDDR6".into(),
            unified_memory: false,
            peak_bandwidth_gbps: 600.0,
        };
    }

    ChipSpec {
        vendor: "Generic".into(),
        gpu_arch: "Host CPU".into(),
        sm_count: 16,
        l2_cache_bytes: 16 * MIB,
        memory_type: "System DDR".into(),
        unified_memory: true,
        peak_bandwidth_gbps: 100.0,
    }
}

pub fn detect_local_topology(node_id: &str, nvml_info: Option<&NvmlStaticInfo>) -> NodeTopology {
    let hostname = read_hostname();
    let os = std::env::consts::OS.to_string();
    let arch = std::env::consts::ARCH.to_string();

    let (cpu_model, cpu_cores, cpu_p_cores, cpu_e_cores) = detect_cpu_info();
    let sys_mem = crate::sysfs::sample_memory().total_bytes;

    let chip_name = if let Some(info) = nvml_info {
        info.name.clone()
    } else if let Some(amd) = detect_amd_drm_name() {
        amd
    } else {
        cpu_model.clone()
    };

    let mut spec = lookup_chip_spec(&chip_name);
    if cfg!(target_os = "macos")
        && let Some(actual_gpu_cores) = detect_macos_gpu_cores()
    {
        spec.sm_count = actual_gpu_cores;
    }

    let (interconnect, interconnect_ports) = detect_interconnect(&spec);
    let memory_total_bytes = if spec.unified_memory {
        sys_mem
    } else {
        nvml_info
            .and_then(|n| n.vram_total_bytes)
            .unwrap_or(sys_mem)
    };

    NodeTopology {
        node_id: node_id.to_string(),
        hostname,
        os,
        arch,
        vendor: spec.vendor,
        chip_name,
        gpu_arch: spec.gpu_arch,
        sm_count: spec.sm_count,
        l2_cache_bytes: spec.l2_cache_bytes,
        memory_type: spec.memory_type,
        unified_memory: spec.unified_memory,
        memory_total_bytes,
        peak_bandwidth_gbps: spec.peak_bandwidth_gbps,
        cpu_model,
        cpu_cores,
        cpu_p_cores,
        cpu_e_cores,
        interconnect,
        interconnect_ports,
        driver_version: nvml_info.and_then(|i| i.driver_version.clone()),
        probe_version: env!("CARGO_PKG_VERSION").to_string(),
    }
}

fn read_hostname() -> String {
    if let Ok(h) = fs::read_to_string("/etc/hostname") {
        let trimmed = h.trim();
        if !trimmed.is_empty() {
            return trimmed.to_string();
        }
    }
    if let Ok(out) = Command::new("hostname").output() {
        let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
        if !s.is_empty() {
            return s;
        }
    }
    "unknown-host".to_string()
}

fn detect_amd_drm_name() -> Option<String> {
    let entries = fs::read_dir("/sys/class/drm").ok()?;
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        if !name.starts_with("card") || name.contains('-') {
            continue;
        }
        let vendor = fs::read_to_string(entry.path().join("device/vendor")).ok()?;
        if vendor.trim().eq_ignore_ascii_case("0x1002") {
            let product = fs::read_to_string(entry.path().join("device/product_name"))
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| "AMD Radeon GPU".to_string());
            return Some(product);
        }
    }
    None
}

fn detect_interconnect(spec: &ChipSpec) -> (String, Vec<String>) {
    let mut ports = Vec::new();
    let mut best_rate = String::new();

    if let Ok(entries) = fs::read_dir("/sys/class/infiniband") {
        let mut names: Vec<String> = entries
            .flatten()
            .map(|e| e.file_name().to_string_lossy().to_string())
            .collect();
        names.sort();
        for dev in names {
            let rate = fs::read_to_string(format!("/sys/class/infiniband/{dev}/ports/1/rate"))
                .unwrap_or_default()
                .trim()
                .to_string();
            let state = fs::read_to_string(format!("/sys/class/infiniband/{dev}/ports/1/state"))
                .unwrap_or_default()
                .trim()
                .to_string();
            if state.contains("ACTIVE") && best_rate.is_empty() {
                best_rate = rate;
            }
            ports.push(dev);
        }
    }

    if !ports.is_empty() {
        let label = if best_rate.contains("200") {
            "ConnectX-7 200 Gbps RoCE v2".to_string()
        } else if !best_rate.is_empty() {
            format!("RDMA / RoCE v2 ({best_rate})")
        } else {
            "ConnectX-7 RoCE v2".to_string()
        };
        return (label, ports);
    }

    if spec.unified_memory {
        ("Unified Fabric".to_string(), Vec::new())
    } else {
        ("PCIe Gen5".to_string(), Vec::new())
    }
}

fn detect_cpu_info() -> (String, u32, u32, u32) {
    #[cfg(target_os = "macos")]
    {
        let brand = sysctl_string("machdep.cpu.brand_string")
            .unwrap_or_else(|| "Apple Silicon".to_string());
        let total = sysctl_u32("hw.ncpu").unwrap_or(1);
        let p = sysctl_u32("hw.perflevel0.physicalcpu").unwrap_or(total);
        let e = sysctl_u32("hw.perflevel1.physicalcpu").unwrap_or(0);
        (brand, total, p, e)
    }

    #[cfg(not(target_os = "macos"))]
    {
        // Use _SC_NPROCESSORS_ONLN rather than available_parallelism() so pinning to an E-core
        // never under-reports total machine cores.
        let total = unsafe { libc::sysconf(libc::_SC_NPROCESSORS_ONLN) };
        let total = if total > 0 {
            total as u32
        } else {
            std::thread::available_parallelism()
                .map(|n| n.get() as u32)
                .unwrap_or(1)
        };
        let mask = crate::sysfs::detect_p_core_mask(total as usize);
        let p_cores = mask.iter().filter(|&&b| b).count() as u32;
        let e_cores = total.saturating_sub(p_cores);

        let mut model = String::new();
        if let Ok(out) = Command::new("lscpu").output() {
            let text = String::from_utf8_lossy(&out.stdout);
            let mut models = Vec::new();
            for line in text.lines() {
                if let Some(rest) = line.strip_prefix("Model name:") {
                    let m = rest.trim().to_string();
                    if !m.is_empty() && !models.contains(&m) {
                        models.push(m);
                    }
                }
            }
            if !models.is_empty() {
                model = models.join(" + ");
            }
        }
        if model.is_empty() {
            model = format!("{} CPU ({} cores)", std::env::consts::ARCH, total);
        }
        (model, total, p_cores, e_cores)
    }
}

#[cfg(target_os = "macos")]
fn sysctl_string(key: &str) -> Option<String> {
    let out = Command::new("sysctl").args(["-n", key]).output().ok()?;
    if !out.status.success() {
        return None;
    }
    let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if s.is_empty() { None } else { Some(s) }
}

#[cfg(target_os = "macos")]
fn sysctl_u32(key: &str) -> Option<u32> {
    sysctl_string(key)?.parse().ok()
}

fn detect_macos_gpu_cores() -> Option<u32> {
    #[cfg(target_os = "macos")]
    {
        let out = Command::new("ioreg")
            .args(["-rc", "AGXAccelerator"])
            .output()
            .ok()?;
        let text = String::from_utf8_lossy(&out.stdout);
        for line in text.lines() {
            if line.contains("\"gpu-core-count\"")
                && let Some(rhs) = line.split('=').nth(1)
                && let Ok(v) = rhs.trim().parse::<u32>()
            {
                return Some(v);
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chip_spec_detects_rtx_pro_6000_blackwell_server_and_workstation() {
        let srv = lookup_chip_spec("NVIDIA RTX PRO 6000 Blackwell Server Edition");
        assert_eq!(srv.gpu_arch, "Blackwell sm_120");
        assert_eq!(srv.sm_count, 188);
        assert_eq!(srv.l2_cache_bytes, 128 * MIB);
        assert_eq!(srv.memory_type, "GDDR7 ECC");
        assert!(!srv.unified_memory);
        assert!((srv.peak_bandwidth_gbps - 1597.6).abs() < 1e-6);

        let ws = lookup_chip_spec("NVIDIA RTX PRO 6000 Blackwell Workstation Edition");
        assert_eq!(ws.sm_count, 188);
        assert_eq!(ws.l2_cache_bytes, 128 * MIB);
        assert!((ws.peak_bandwidth_gbps - 1792.0).abs() < 1e-6);
    }
}
