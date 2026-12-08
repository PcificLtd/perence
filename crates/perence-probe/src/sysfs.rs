use crate::protocol::{DiskMetrics, InterconnectMetrics, InterconnectPortMetrics, MemoryMetrics};
use std::collections::HashMap;
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, Default)]
pub struct CpuTicks {
    pub total: Vec<u64>,
    pub idle: Vec<u64>,
}

#[derive(Debug, Clone, Default)]
pub struct ProcCounters {
    pub voluntary_ctxt_switches: u64,
    pub nonvoluntary_ctxt_switches: u64,
    pub minor_faults: u64,
    pub major_faults: u64,
}

#[derive(Debug, Clone, Default)]
pub struct DiskCounters {
    pub device: String,
    pub read_sectors: u64,
    pub write_sectors: u64,
}

#[derive(Debug, Clone, Default)]
pub struct IbCounters {
    pub name: String,
    pub state: String,
    pub rate: String,
    pub xmit_words: u64,
    pub rcv_words: u64,
    pub xmit_wait: u64,
    pub errors: u64,
}

pub fn parse_meminfo(content: &str) -> MemoryMetrics {
    let mut mem_total_kb = 0u64;
    let mut mem_avail_kb = 0u64;
    let mut mem_free_kb = 0u64;
    let mut buffers_kb = 0u64;
    let mut cached_kb = 0u64;
    let mut swap_total_kb = 0u64;
    let mut swap_free_kb = 0u64;

    for line in content.lines() {
        let mut parts = line.split_whitespace();
        let Some(key) = parts.next() else { continue };
        let Some(val_str) = parts.next() else { continue };
        let Ok(val) = val_str.parse::<u64>() else { continue };
        match key {
            "MemTotal:" => mem_total_kb = val,
            "MemAvailable:" => mem_avail_kb = val,
            "MemFree:" => mem_free_kb = val,
            "Buffers:" => buffers_kb = val,
            "Cached:" => cached_kb = val,
            "SwapTotal:" => swap_total_kb = val,
            "SwapFree:" => swap_free_kb = val,
            _ => {}
        }
    }

    if mem_avail_kb == 0 {
        mem_avail_kb = mem_free_kb.saturating_add(buffers_kb).saturating_add(cached_kb);
    }

    let total_bytes = mem_total_kb * 1024;
    let available_bytes = mem_avail_kb * 1024;
    let cached_bytes = (cached_kb + buffers_kb) * 1024;
    let used_bytes = total_bytes.saturating_sub(available_bytes);
    let swap_used_bytes = swap_total_kb.saturating_sub(swap_free_kb) * 1024;

    MemoryMetrics {
        total_bytes,
        used_bytes,
        cached_bytes,
        available_bytes,
        swap_used_bytes,
    }
}

pub fn parse_proc_stat(content: &str) -> CpuTicks {
    let mut total = Vec::new();
    let mut idle = Vec::new();

    for line in content.lines() {
        if !line.starts_with("cpu") {
            break;
        }
        let mut parts = line.split_whitespace();
        let Some(label) = parts.next() else { continue };
        if label != "cpu"
            && !label
                .strip_prefix("cpu")
                .is_some_and(|s| s.chars().all(|c| c.is_ascii_digit()))
        {
            continue;
        }
        let nums: Vec<u64> = parts.filter_map(|s| s.parse().ok()).collect();
        if nums.len() < 4 {
            continue;
        }
        let sum: u64 = nums.iter().sum();
        let idle_ticks = nums[3] + nums.get(4).copied().unwrap_or(0);
        total.push(sum);
        idle.push(idle_ticks);
    }

    CpuTicks { total, idle }
}

pub fn compute_cpu_util(prev: &CpuTicks, curr: &CpuTicks) -> (f64, Vec<f64>) {
    let n = prev.total.len().min(curr.total.len());
    if n == 0 {
        return (0.0, Vec::new());
    }
    let calc = |i: usize| -> f64 {
        let dt = curr.total[i].saturating_sub(prev.total[i]);
        let di = curr.idle[i].saturating_sub(prev.idle[i]);
        if dt == 0 {
            return 0.0;
        }
        let busy = dt.saturating_sub(di) as f64;
        ((busy / dt as f64) * 1000.0).round() / 10.0
    };

    let overall = calc(0);
    let per_core = (1..n).map(calc).collect();
    (overall, per_core)
}

pub fn parse_proc_pid_counters(stat: &str, status: &str) -> ProcCounters {
    let mut out = ProcCounters::default();

    if let Some(close_idx) = stat.rfind(')') {
        let after = stat[close_idx + 1..].trim();
        let fields: Vec<&str> = after.split_whitespace().collect();
        if let Some(v) = fields.get(7).and_then(|s| s.parse().ok()) {
            out.minor_faults = v;
        }
        if let Some(v) = fields.get(9).and_then(|s| s.parse().ok()) {
            out.major_faults = v;
        }
    }

    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("voluntary_ctxt_switches:") {
            if let Ok(v) = rest.trim().parse() {
                out.voluntary_ctxt_switches = v;
            }
        } else if let Some(rest) = line.strip_prefix("nonvoluntary_ctxt_switches:")
            && let Ok(v) = rest.trim().parse()
        {
            out.nonvoluntary_ctxt_switches = v;
        }
    }
    out
}

pub fn parse_diskstats(content: &str) -> Option<DiskCounters> {
    let mut fallback = None;
    for line in content.lines() {
        let fields: Vec<&str> = line.split_whitespace().collect();
        if fields.len() < 10 {
            continue;
        }
        let name = fields[2];
        if name.starts_with("loop") || name.starts_with("ram") {
            continue;
        }
        let is_nvme_root = name.starts_with("nvme") && !name.contains('p');
        let is_whole_disk = is_nvme_root
            || ((name.starts_with("sd") || name.starts_with("vd"))
                && name.chars().last().is_some_and(|c| c.is_ascii_alphabetic()));
        if !is_whole_disk {
            continue;
        }
        let read_sectors = fields[5].parse().unwrap_or(0);
        let write_sectors = fields[9].parse().unwrap_or(0);
        let c = DiskCounters {
            device: name.to_string(),
            read_sectors,
            write_sectors,
        };
        if is_nvme_root {
            return Some(c);
        }
        if fallback.is_none() {
            fallback = Some(c);
        }
    }
    fallback
}

pub fn compute_disk_metrics(prev: &DiskCounters, curr: &DiskCounters, dt_secs: f64) -> DiskMetrics {
    let dt = dt_secs.max(0.001);
    let r_bytes = curr.read_sectors.saturating_sub(prev.read_sectors) as f64 * 512.0;
    let w_bytes = curr.write_sectors.saturating_sub(prev.write_sectors) as f64 * 512.0;
    DiskMetrics {
        device: curr.device.clone(),
        read_mb_s: ((r_bytes / (1024.0 * 1024.0) / dt) * 10.0).round() / 10.0,
        write_mb_s: ((w_bytes / (1024.0 * 1024.0) / dt) * 10.0).round() / 10.0,
    }
}

pub fn compute_ib_port_metrics(
    prev: &IbCounters,
    curr: &IbCounters,
    dt_secs: f64,
) -> InterconnectPortMetrics {
    let dt = dt_secs.max(0.001);
    let tx_bytes = curr.xmit_words.saturating_sub(prev.xmit_words) as f64 * 4.0;
    let rx_bytes = curr.rcv_words.saturating_sub(prev.rcv_words) as f64 * 4.0;
    let tx_gbps = ((tx_bytes * 8.0 / 1e9 / dt) * 100.0).round() / 100.0;
    let rx_gbps = ((rx_bytes * 8.0 / 1e9 / dt) * 100.0).round() / 100.0;
    InterconnectPortMetrics {
        name: curr.name.clone(),
        state: curr.state.clone(),
        rate: curr.rate.clone(),
        tx_gbps,
        rx_gbps,
        xmit_wait_delta: curr.xmit_wait.saturating_sub(prev.xmit_wait),
        errors_delta: curr.errors.saturating_sub(prev.errors),
        errors_total: curr.errors,
    }
}

pub fn read_proc_name(pid: u32) -> Option<String> {
    if let Ok(cmdline) = fs::read_to_string(format!("/proc/{pid}/cmdline")) {
        let first = cmdline.split('\0').next().unwrap_or("").trim();
        if !first.is_empty() {
            let base = Path::new(first)
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or(first);
            return Some(base.to_string());
        }
    }
    fs::read_to_string(format!("/proc/{pid}/comm"))
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

pub fn read_proc_pid_counters(pid: u32) -> ProcCounters {
    let stat = fs::read_to_string(format!("/proc/{pid}/stat")).unwrap_or_default();
    let status = fs::read_to_string(format!("/proc/{pid}/status")).unwrap_or_default();
    parse_proc_pid_counters(&stat, &status)
}

pub fn detect_p_core_mask(num_cores: usize) -> Vec<bool> {
    #[cfg(target_os = "macos")]
    {
        let p = std::process::Command::new("sysctl")
            .args(["-n", "hw.perflevel0.physicalcpu"])
            .output()
            .ok()
            .and_then(|o| String::from_utf8_lossy(&o.stdout).trim().parse::<usize>().ok())
            .unwrap_or(num_cores);
        (0..num_cores).map(|i| i < p).collect()
    }

    #[cfg(not(target_os = "macos"))]
    {
        let mut max_freqs = Vec::with_capacity(num_cores);
        for i in 0..num_cores {
            let freq = fs::read_to_string(format!(
                "/sys/devices/system/cpu/cpu{i}/cpufreq/cpuinfo_max_freq"
            ))
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .unwrap_or(0);
            max_freqs.push(freq);
        }
        let highest = max_freqs.iter().copied().max().unwrap_or(0);
        let lowest = max_freqs.iter().copied().filter(|&f| f > 0).min().unwrap_or(0);
        if highest > 0 && highest > lowest {
            let threshold = (highest + lowest) / 2;
            max_freqs.into_iter().map(|f| f >= threshold).collect()
        } else {
            vec![true; num_cores]
        }
    }
}

pub fn sample_memory() -> MemoryMetrics {
    #[cfg(target_os = "linux")]
    {
        if let Ok(content) = fs::read_to_string("/proc/meminfo") {
            return parse_meminfo(&content);
        }
        MemoryMetrics {
            total_bytes: 0,
            used_bytes: 0,
            cached_bytes: 0,
            available_bytes: 0,
            swap_used_bytes: 0,
        }
    }

    #[cfg(target_os = "macos")]
    {
        sample_macos_memory()
    }

    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        MemoryMetrics {
            total_bytes: 0,
            used_bytes: 0,
            cached_bytes: 0,
            available_bytes: 0,
            swap_used_bytes: 0,
        }
    }
}

#[cfg(target_os = "macos")]
fn sample_macos_memory() -> MemoryMetrics {
    let total_bytes = std::process::Command::new("sysctl")
        .args(["-n", "hw.memsize"])
        .output()
        .ok()
        .and_then(|o| String::from_utf8_lossy(&o.stdout).trim().parse::<u64>().ok())
        .unwrap_or(0);

    let vm = std::process::Command::new("vm_stat")
        .output()
        .ok()
        .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
        .unwrap_or_default();

    let mut page_size = 16384u64;
    let mut pages_free = 0u64;
    let mut pages_inactive = 0u64;
    let mut pages_speculative = 0u64;
    let mut pages_purgeable = 0u64;
    let mut pages_file_backed = 0u64;

    for line in vm.lines() {
        if line.contains("page size of") {
            if let Some(num) = line
                .split("page size of")
                .nth(1)
                .and_then(|s| s.split_whitespace().next())
                .and_then(|s| s.parse::<u64>().ok())
            {
                page_size = num;
            }
            continue;
        }
        let parse_pages = |l: &str| -> u64 {
            l.split(':')
                .nth(1)
                .and_then(|v| v.trim().trim_end_matches('.').parse().ok())
                .unwrap_or(0)
        };
        if line.starts_with("Pages free:") {
            pages_free = parse_pages(line);
        } else if line.starts_with("Pages inactive:") {
            pages_inactive = parse_pages(line);
        } else if line.starts_with("Pages speculative:") {
            pages_speculative = parse_pages(line);
        } else if line.starts_with("Pages purgeable:") {
            pages_purgeable = parse_pages(line);
        } else if line.starts_with("File-backed pages:") {
            pages_file_backed = parse_pages(line);
        }
    }

    let available_bytes = (pages_free + pages_inactive + pages_speculative + pages_purgeable)
        .saturating_mul(page_size)
        .min(total_bytes);
    let cached_bytes = pages_file_backed.saturating_mul(page_size).min(total_bytes);
    let used_bytes = total_bytes.saturating_sub(available_bytes);

    MemoryMetrics {
        total_bytes,
        used_bytes,
        cached_bytes,
        available_bytes,
        swap_used_bytes: 0,
    }
}

pub fn sample_proc_stat_raw() -> CpuTicks {
    if let Ok(content) = fs::read_to_string("/proc/stat") {
        return parse_proc_stat(&content);
    }
    CpuTicks::default()
}

pub fn sample_disk_raw() -> Option<DiskCounters> {
    let content = fs::read_to_string("/proc/diskstats").ok()?;
    parse_diskstats(&content)
}

pub fn sample_ib_raw() -> Vec<IbCounters> {
    let Ok(entries) = fs::read_dir("/sys/class/infiniband") else {
        return Vec::new();
    };
    let mut names: Vec<String> = entries
        .flatten()
        .map(|e| e.file_name().to_string_lossy().to_string())
        .collect();
    names.sort();

    let mut out = Vec::new();
    for name in names {
        let base = format!("/sys/class/infiniband/{name}/ports/1");
        let state = fs::read_to_string(format!("{base}/state"))
            .unwrap_or_default()
            .trim()
            .to_string();
        let rate = fs::read_to_string(format!("{base}/rate"))
            .unwrap_or_default()
            .trim()
            .to_string();
        let read_ctr = |c: &str| -> u64 {
            fs::read_to_string(format!("{base}/counters/{c}"))
                .ok()
                .and_then(|s| s.trim().parse().ok())
                .unwrap_or(0)
        };
        let xmit_words = read_ctr("port_xmit_data");
        let rcv_words = read_ctr("port_rcv_data");
        let xmit_wait = read_ctr("port_xmit_wait");
        let errors = read_ctr("port_rcv_errors")
            + read_ctr("port_xmit_discards")
            + read_ctr("link_error_recovery")
            + read_ctr("symbol_error")
            + read_ctr("local_link_integrity_errors");
        out.push(IbCounters {
            name,
            state,
            rate,
            xmit_words,
            rcv_words,
            xmit_wait,
            errors,
        });
    }
    out
}

pub fn compute_interconnect_metrics(
    prev: &HashMap<String, IbCounters>,
    curr: &[IbCounters],
    dt_secs: f64,
) -> InterconnectMetrics {
    let mut ports = Vec::with_capacity(curr.len());
    let mut total_tx_gbps = 0.0;
    let mut total_rx_gbps = 0.0;

    for c in curr {
        let metrics = if let Some(p) = prev.get(&c.name) {
            compute_ib_port_metrics(p, c, dt_secs)
        } else {
            InterconnectPortMetrics {
                name: c.name.clone(),
                state: c.state.clone(),
                rate: c.rate.clone(),
                tx_gbps: 0.0,
                rx_gbps: 0.0,
                xmit_wait_delta: 0,
                errors_delta: 0,
                errors_total: c.errors,
            }
        };
        total_tx_gbps += metrics.tx_gbps;
        total_rx_gbps += metrics.rx_gbps;
        ports.push(metrics);
    }

    InterconnectMetrics {
        ports,
        total_tx_gbps: (total_tx_gbps * 100.0).round() / 100.0,
        total_rx_gbps: (total_rx_gbps * 100.0).round() / 100.0,
    }
}
