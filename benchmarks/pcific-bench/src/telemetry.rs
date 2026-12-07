use crate::config::PUBLIC_SEED;
use crate::metrics::empirical_quantile;
use crate::parity::read_proc_meminfo_snapshot;
use crate::workloads::DeterministicRng;
use anyhow::{bail, Result};
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::Path;
use std::process::{Command, Output, Stdio};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc, Mutex, OnceLock,
};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::task::JoinHandle;

/// Strict default subprocess timeout so a wedged GPU (e.g. Xid 79) can never hang telemetry or parity probes.
pub const DEFAULT_SUBPROCESS_TIMEOUT: Duration = Duration::from_secs(5);

/// Executes an external command with a hard wall-clock timeout, draining stdout and stderr on
/// separate reader threads to avoid pipe-buffer deadlocks on large logs (e.g. `dmesg`/`journalctl`).
pub fn run_command_with_timeout(
    program: &str,
    args: &[&str],
    timeout: Duration,
) -> std::result::Result<Output, String> {
    let mut child = Command::new(program)
        .args(args)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("failed to spawn '{program}': {e}"))?;

    let mut stdout_pipe = child.stdout.take();
    let mut stderr_pipe = child.stderr.take();

    let stdout_thread = std::thread::spawn(move || -> Vec<u8> {
        let mut buf = Vec::new();
        if let Some(ref mut r) = stdout_pipe {
            let _ = r.read_to_end(&mut buf);
        }
        buf
    });
    let stderr_thread = std::thread::spawn(move || -> Vec<u8> {
        let mut buf = Vec::new();
        if let Some(ref mut r) = stderr_pipe {
            let _ = r.read_to_end(&mut buf);
        }
        buf
    });

    let deadline = Instant::now() + timeout;
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break st,
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    let _ = stdout_thread.join();
                    let _ = stderr_thread.join();
                    return Err(format!(
                        "command '{program}' timed out after {}ms",
                        timeout.as_millis()
                    ));
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                let _ = stdout_thread.join();
                let _ = stderr_thread.join();
                return Err(format!("failed waiting on '{program}': {e}"));
            }
        }
    };

    let stdout = stdout_thread.join().unwrap_or_default();
    let stderr = stderr_thread.join().unwrap_or_default();
    Ok(Output {
        status,
        stdout,
        stderr,
    })
}

/// RFC 4180 CSV field escaping: quotes fields containing `,`, `"`, `\n`, or `\r` and doubles `"` -> `""`.
pub fn csv_escape(field: &str) -> String {
    if field.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", field.replace('"', "\"\""))
    } else {
        field.to_string()
    }
}

/// Redacts usernames, home paths, NVML GPU UUIDs, and host identifiers before saving artifacts.
pub fn redact_string(input: &str) -> String {
    static HOME_RE: OnceLock<Regex> = OnceLock::new();
    static UUID_RE: OnceLock<Regex> = OnceLock::new();

    let home_re = HOME_RE.get_or_init(|| Regex::new(r#"/(Users|home)/[^/\s"']+"#).unwrap());
    let uuid_re = UUID_RE.get_or_init(|| {
        Regex::new(
            r"GPU-[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}",
        )
        .unwrap()
    });

    let step1 = home_re.replace_all(input, "/$1/<REDACTED>");
    uuid_re.replace_all(&step1, "GPU-<REDACTED>").into_owned()
}

/// Raises RLIMIT_NOFILE toward `target` (for W6 500 idle + 8 active sockets) without failing on restricted hosts.
pub fn raise_nofile_limit(target: u64) -> u64 {
    let mut lim = libc::rlimit {
        rlim_cur: 0,
        rlim_max: 0,
    };
    // SAFETY: valid mutable pointer to stack-allocated `libc::rlimit`.
    let rc = unsafe { libc::getrlimit(libc::RLIMIT_NOFILE, &mut lim) };
    if rc != 0 {
        return 0;
    }
    let desired = target.min(lim.rlim_max);
    if desired > lim.rlim_cur {
        lim.rlim_cur = desired;
        // SAFETY: valid pointer to initialized `libc::rlimit`.
        let _ = unsafe { libc::setrlimit(libc::RLIMIT_NOFILE, &lim) };
    }
    lim.rlim_cur
}

/// Reads Linux `/proc/meminfo` `MemAvailable` in MiB (returns `None` on non-Linux hosts).
pub fn read_mem_available_mib() -> Option<f64> {
    let content = fs::read_to_string("/proc/meminfo").ok()?;
    for line in content.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            let kb: f64 = rest.split_whitespace().next()?.parse().ok()?;
            return Some(kb / 1024.0);
        }
    }
    None
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NvmlSnapshot {
    pub gpu_name: Option<String>,
    pub total_energy_mj: Option<u64>,
    pub power_mw: Option<u32>,
    pub temp_c: Option<u32>,
    pub sm_clock_mhz: Option<u32>,
}

/// Dynamic NVML reader loaded via `libc::dlopen("libnvidia-ml.so.1")` on Linux.
/// Zero build-time CUDA/NVML link dependency; gracefully returns `None` on macOS or CPU-only hosts.
pub struct NvmlProbe {
    #[cfg(target_os = "linux")]
    lib: *mut libc::c_void,
    #[cfg(target_os = "linux")]
    device: *mut libc::c_void,
}

#[cfg(target_os = "linux")]
unsafe impl Send for NvmlProbe {}
#[cfg(target_os = "linux")]
unsafe impl Sync for NvmlProbe {}

impl NvmlProbe {
    #[cfg(target_os = "linux")]
    pub fn try_open(device_index: u32) -> Option<Self> {
        use std::ffi::CString;

        type NvmlInitV2 = unsafe extern "C" fn() -> i32;
        type NvmlDeviceByIndex = unsafe extern "C" fn(u32, *mut *mut libc::c_void) -> i32;

        let lib_name = CString::new("libnvidia-ml.so.1").ok()?;
        // SAFETY: dlopen on standard NVIDIA runtime shared object.
        let lib = unsafe { libc::dlopen(lib_name.as_ptr(), libc::RTLD_LAZY) };
        if lib.is_null() {
            return None;
        }

        let init_sym = CString::new("nvmlInit_v2").ok()?;
        let dev_sym = CString::new("nvmlDeviceGetHandleByIndex_v2").ok()?;
        // SAFETY: dlsym lookups against opened NVML library handle.
        let init_ptr = unsafe { libc::dlsym(lib, init_sym.as_ptr()) };
        let dev_ptr = unsafe { libc::dlsym(lib, dev_sym.as_ptr()) };
        if init_ptr.is_null() || dev_ptr.is_null() {
            unsafe { libc::dlclose(lib) };
            return None;
        }

        // SAFETY: transmute function pointers matching NVML C ABI.
        let init_fn: NvmlInitV2 = unsafe { std::mem::transmute(init_ptr) };
        let dev_fn: NvmlDeviceByIndex = unsafe { std::mem::transmute(dev_ptr) };
        if unsafe { init_fn() } != 0 {
            unsafe { libc::dlclose(lib) };
            return None;
        }
        let mut device: *mut libc::c_void = std::ptr::null_mut();
        if unsafe { dev_fn(device_index, &mut device) } != 0 || device.is_null() {
            unsafe { libc::dlclose(lib) };
            return None;
        }
        Some(Self { lib, device })
    }

    #[cfg(not(target_os = "linux"))]
    pub fn try_open(_device_index: u32) -> Option<Self> {
        None
    }

    #[cfg(target_os = "linux")]
    pub fn sample(&self) -> NvmlSnapshot {
        use std::ffi::CString;

        type GetEnergy = unsafe extern "C" fn(*mut libc::c_void, *mut u64) -> i32;
        type GetPower = unsafe extern "C" fn(*mut libc::c_void, *mut u32) -> i32;
        type GetTemp = unsafe extern "C" fn(*mut libc::c_void, u32, *mut u32) -> i32;
        type GetClock = unsafe extern "C" fn(*mut libc::c_void, u32, *mut u32) -> i32;
        type GetName = unsafe extern "C" fn(*mut libc::c_void, *mut libc::c_char, u32) -> i32;

        let total_energy_mj = CString::new("nvmlDeviceGetTotalEnergyConsumption")
            .ok()
            .and_then(|s| {
                let p = unsafe { libc::dlsym(self.lib, s.as_ptr()) };
                if p.is_null() {
                    return None;
                }
                let f: GetEnergy = unsafe { std::mem::transmute(p) };
                let mut mj = 0u64;
                if unsafe { f(self.device, &mut mj) } == 0 {
                    Some(mj)
                } else {
                    None
                }
            });

        let power_mw = CString::new("nvmlDeviceGetPowerUsage").ok().and_then(|s| {
            let p = unsafe { libc::dlsym(self.lib, s.as_ptr()) };
            if p.is_null() {
                return None;
            }
            let f: GetPower = unsafe { std::mem::transmute(p) };
            let mut mw = 0u32;
            if unsafe { f(self.device, &mut mw) } == 0 {
                Some(mw)
            } else {
                None
            }
        });

        let temp_c = CString::new("nvmlDeviceGetTemperature").ok().and_then(|s| {
            let p = unsafe { libc::dlsym(self.lib, s.as_ptr()) };
            if p.is_null() {
                return None;
            }
            let f: GetTemp = unsafe { std::mem::transmute(p) };
            let mut tc = 0u32;
            // NVML_TEMPERATURE_GPU = 0
            if unsafe { f(self.device, 0, &mut tc) } == 0 {
                Some(tc)
            } else {
                None
            }
        });

        let sm_clock_mhz = CString::new("nvmlDeviceGetClockInfo").ok().and_then(|s| {
            let p = unsafe { libc::dlsym(self.lib, s.as_ptr()) };
            if p.is_null() {
                return None;
            }
            let f: GetClock = unsafe { std::mem::transmute(p) };
            let mut mhz = 0u32;
            // NVML_CLOCK_SM = 1
            if unsafe { f(self.device, 1, &mut mhz) } == 0 {
                Some(mhz)
            } else {
                None
            }
        });

        let gpu_name = CString::new("nvmlDeviceGetName").ok().and_then(|s| {
            let p = unsafe { libc::dlsym(self.lib, s.as_ptr()) };
            if p.is_null() {
                return None;
            }
            let f: GetName = unsafe { std::mem::transmute(p) };
            let mut buf = [0 as libc::c_char; 96];
            if unsafe { f(self.device, buf.as_mut_ptr(), buf.len() as u32) } == 0 {
                let cstr = unsafe { std::ffi::CStr::from_ptr(buf.as_ptr()) };
                Some(redact_string(&cstr.to_string_lossy()))
            } else {
                None
            }
        });

        NvmlSnapshot {
            gpu_name,
            total_energy_mj,
            power_mw,
            temp_c,
            sm_clock_mhz,
        }
    }

    #[cfg(not(target_os = "linux"))]
    pub fn sample(&self) -> NvmlSnapshot {
        NvmlSnapshot {
            gpu_name: None,
            total_energy_mj: None,
            power_mw: None,
            temp_c: None,
            sm_clock_mhz: None,
        }
    }
}

#[cfg(target_os = "linux")]
impl Drop for NvmlProbe {
    fn drop(&mut self) {
        if !self.lib.is_null() {
            // SAFETY: closing handle obtained from dlopen.
            unsafe { libc::dlclose(self.lib) };
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TelemetrySample {
    pub elapsed_ms: u64,
    pub mem_available_mib: Option<f64>,
    pub nvml_energy_mj: Option<u64>,
    pub nvml_power_mw: Option<u32>,
    pub nvml_temp_c: Option<u32>,
    pub nvml_sm_clock_mhz: Option<u32>,
    pub ecu_snapshot: Option<serde_json::Value>,
}

/// Polls `GET /debug/ecu` ONLY when `allow_ecu_probe == true` (strictly S1..S5; NEVER H/B/neutral).
pub async fn poll_ecu_if_allowed(
    base_url: &str,
    allow_ecu_probe: bool,
) -> Option<serde_json::Value> {
    if !allow_ecu_probe {
        return None;
    }
    let uri: hyper::Uri = base_url.parse().ok()?;
    let host = uri.host()?;
    let port = uri.port_u16().unwrap_or(80);
    let authority = format!("{host}:{port}");
    let stream = tokio::time::timeout(
        Duration::from_millis(250),
        tokio::net::TcpStream::connect(&authority),
    )
    .await
    .ok()?
    .ok()?;
    let _ = stream.set_nodelay(true);
    let io = hyper_util::rt::TokioIo::new(stream);
    let (mut sender, conn) = hyper::client::conn::http1::handshake(io).await.ok()?;
    tokio::spawn(async move {
        let _ = conn.await;
    });
    let req = hyper::Request::builder()
        .method(hyper::Method::GET)
        .uri("/debug/ecu")
        .header("host", &authority)
        .body(http_body_util::Full::new(bytes::Bytes::new()))
        .ok()?;
    let resp = tokio::time::timeout(Duration::from_millis(500), sender.send_request(req))
        .await
        .ok()?
        .ok()?;
    if !resp.status().is_success() {
        return None;
    }
    use http_body_util::BodyExt as _;
    let bytes = resp.into_body().collect().await.ok()?.to_bytes();
    serde_json::from_slice(&bytes).ok()
}

/// Pre/post-run ONLY profile capture with mandatory cooldown.
/// NEVER call during active measurements because `/debug/profile` drains batches and zeroes SSM state.
pub async fn capture_profile_outside_measurement(
    base_url: &str,
    cooldown: Duration,
) -> Option<serde_json::Value> {
    let uri: hyper::Uri = base_url.parse().ok()?;
    let host = uri.host()?;
    let port = uri.port_u16().unwrap_or(80);
    let authority = format!("{host}:{port}");
    let stream = tokio::time::timeout(
        Duration::from_secs(2),
        tokio::net::TcpStream::connect(&authority),
    )
    .await
    .ok()?
    .ok()?;
    let io = hyper_util::rt::TokioIo::new(stream);
    let (mut sender, conn) = hyper::client::conn::http1::handshake(io).await.ok()?;
    tokio::spawn(async move {
        let _ = conn.await;
    });
    let req = hyper::Request::builder()
        .method(hyper::Method::GET)
        .uri("/debug/profile")
        .header("host", &authority)
        .body(http_body_util::Full::new(bytes::Bytes::new()))
        .ok()?;
    let resp = tokio::time::timeout(Duration::from_secs(10), sender.send_request(req))
        .await
        .ok()?
        .ok()?;
    let parsed = if resp.status().is_success() {
        use http_body_util::BodyExt as _;
        let bytes = resp.into_body().collect().await.ok()?.to_bytes();
        serde_json::from_slice(&bytes).ok()
    } else {
        None
    };
    tokio::time::sleep(cooldown).await;
    parsed
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TostResult {
    pub median_a: f64,
    pub median_b: f64,
    pub ratio_ci_90: (f64, f64),
    pub equivalent: bool,
}

/// Two One-Sided Tests (TOST) on medians using 90% bootstrap ratio CI against `[low_bound, high_bound]`
/// (equivalent to two alpha=0.05 one-sided tests; tails excluded per hardware-equivalence protocol).
pub fn tost_median_equivalence(
    a: &[f64],
    b: &[f64],
    low_bound: f64,
    high_bound: f64,
    seed: u64,
) -> TostResult {
    let mut sa = a.to_vec();
    let mut sb = b.to_vec();
    sa.sort_by(|x, y| x.total_cmp(y));
    sb.sort_by(|x, y| x.total_cmp(y));
    let median_a = empirical_quantile(&sa, 0.50);
    let median_b = empirical_quantile(&sb, 0.50);

    let mut rng = DeterministicRng::from_domain(seed ^ 0x7057_E001, "tost", 0);
    let resamples = 4_000usize;
    let mut ratios = Vec::with_capacity(resamples);
    let mut ba = Vec::with_capacity(a.len());
    let mut bb = Vec::with_capacity(b.len());

    for _ in 0..resamples {
        ba.clear();
        bb.clear();
        for _ in 0..a.len() {
            ba.push(a[rng.gen_range_usize(0, a.len())]);
        }
        for _ in 0..b.len() {
            bb.push(b[rng.gen_range_usize(0, b.len())]);
        }
        ba.sort_by(|x, y| x.total_cmp(y));
        bb.sort_by(|x, y| x.total_cmp(y));
        let ma = empirical_quantile(&ba, 0.50);
        let mb = empirical_quantile(&bb, 0.50);
        ratios.push(if mb.abs() < 1e-12 { 1.0 } else { ma / mb });
    }
    ratios.sort_by(|x, y| x.total_cmp(y));
    let lo = empirical_quantile(&ratios, 0.05);
    let hi = empirical_quantile(&ratios, 0.95);
    let equivalent = lo >= low_bound && hi <= high_bound;

    TostResult {
        median_a,
        median_b,
        ratio_ci_90: (lo, hi),
        equivalent,
    }
}

/// Checks observed running process names against a disallowed-heavy-load / allowlist policy.
/// Returns `(allowlist_ok, flagged_processes)`.
pub fn check_process_allowlist(observed_procs: &[String]) -> (bool, Vec<String>) {
    // Disallow competing GPU/CPU compute workloads that would bias hardware equivalence
    const DISALLOWED_HEAVY_PROCS: [&str; 8] = [
        "stress-ng",
        "stress",
        "ffmpeg",
        "blender",
        "xmrig",
        "hashcat",
        "llama-server",
        "python3-train",
    ];
    let mut flagged = Vec::new();
    for p in observed_procs {
        let base = p.rsplit('/').next().unwrap_or(p).trim().to_ascii_lowercase();
        if DISALLOWED_HEAVY_PROCS.contains(&base.as_str()) {
            flagged.push(base);
        }
    }
    (flagged.is_empty(), flagged)
}

fn inspect_running_process_names() -> Vec<String> {
    let Ok(out) = Command::new("ps").args(["-eo", "comm"]).output() else {
        return Vec::new();
    };
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .skip(1)
        .map(|l| l.trim().to_string())
        .filter(|l| !l.is_empty())
        .collect()
}

fn probe_gpu_fingerprint() -> Option<String> {
    if let Some(nvml) = NvmlProbe::try_open(0)
        && let Some(name) = nvml.sample().gpu_name
    {
        return Some(name);
    }
    let out = run_command_with_timeout(
        "nvidia-smi",
        &["--query-gpu=name,driver_version", "--format=csv,noheader"],
        DEFAULT_SUBPROCESS_TIMEOUT,
    )
    .ok()?;
    if !out.status.success() {
        return None;
    }
    let line = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if line.is_empty() {
        None
    } else {
        Some(redact_string(&line))
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HwEquivReport {
    pub os: String,
    pub arch: String,
    pub gpu_fingerprint: Option<String>,
    pub mem_available_mib: Option<f64>,
    pub stream_triad_gb_s: f64,
    pub stream_triad_samples_gb_s: Vec<f64>,
    pub process_allowlist_ok: bool,
    pub flagged_processes: Vec<String>,
    pub recommended_design: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HwEquivVerdict {
    pub passed: bool,
    pub bw_rel_diff: f64,
    pub tost_stream: TostResult,
    pub reasons: Vec<String>,
    pub recommended_design: String,
}

/// Executes a single STREAM Triad sweep (`a[i] = b[i] + scalar * c[i]`) wrapped in
/// `std::hint::black_box` so release-mode LLVM optimizations cannot elide memory traffic.
pub fn run_stream_triad_iteration(a: &mut [f64], b: &[f64], c: &[f64], scalar: f64) -> f64 {
    let n = a.len().min(b.len()).min(c.len());
    if n == 0 {
        return 0.0;
    }
    let s = std::hint::black_box(scalar);
    let b_ref = std::hint::black_box(&b[..n]);
    let c_ref = std::hint::black_box(&c[..n]);
    for i in 0..n {
        a[i] = b_ref[i] + s * c_ref[i];
    }
    std::hint::black_box(&a[..n]);
    std::hint::black_box(a[0] + a[n - 1])
}

/// Runs 12 replicate DRAM-sized (3 x 32 MiB = 96 MiB total, exceeding L3 cache) STREAM Triad
/// host-memory probes, GPU fingerprint capture, and real process allowlist verification.
pub fn run_hw_equiv_local() -> Result<HwEquivReport> {
    let n = 4_194_304usize; // 4,194,304 * 8 B = 32 MiB per array -> 96 MiB total
    let mut a = vec![0.0f64; n];
    let b = vec![1.5f64; n];
    let c = vec![2.5f64; n];

    let mut samples = Vec::with_capacity(12);
    let mut sink = 0.0f64;
    for iter in 0..12usize {
        let scalar = 3.0f64 + (iter as f64) * 1e-6;
        let t0 = Instant::now();
        sink += run_stream_triad_iteration(&mut a, &b, &c, scalar);
        let elapsed_s = t0.elapsed().as_secs_f64().max(1e-6);
        let bytes = (3 * 8 * n) as f64;
        samples.push((bytes / 1e9) / elapsed_s);
    }
    let _ = std::hint::black_box(sink);
    let mut sorted = samples.clone();
    sorted.sort_by(|x, y| x.total_cmp(y));
    let stream_triad_gb_s = empirical_quantile(&sorted, 0.50);

    let procs = inspect_running_process_names();
    let (process_allowlist_ok, flagged_processes) = check_process_allowlist(&procs);
    let gpu_fingerprint = probe_gpu_fingerprint();

    Ok(HwEquivReport {
        os: std::env::consts::OS.to_string(),
        arch: std::env::consts::ARCH.to_string(),
        gpu_fingerprint,
        mem_available_mib: read_mem_available_mib(),
        stream_triad_gb_s,
        stream_triad_samples_gb_s: samples,
        process_allowlist_ok,
        flagged_processes,
        recommended_design:
            "crossover (A on node-a / B on node-b, then swap) or same-node interleaved ABAB"
                .to_string(),
    })
}

pub fn compare_hw_equiv(a: &HwEquivReport, b: &HwEquivReport) -> HwEquivVerdict {
    let mut reasons = Vec::new();
    if a.os != b.os || a.arch != b.arch {
        reasons.push(format!(
            "platform mismatch: {}/{} vs {}/{}",
            a.os, a.arch, b.os, b.arch
        ));
    }
    if a.gpu_fingerprint != b.gpu_fingerprint {
        reasons.push(format!(
            "GPU fingerprint mismatch: {:?} vs {:?}",
            a.gpu_fingerprint, b.gpu_fingerprint
        ));
    }

    let samples_a = if a.stream_triad_samples_gb_s.is_empty() {
        vec![a.stream_triad_gb_s]
    } else {
        a.stream_triad_samples_gb_s.clone()
    };
    let samples_b = if b.stream_triad_samples_gb_s.is_empty() {
        vec![b.stream_triad_gb_s]
    } else {
        b.stream_triad_samples_gb_s.clone()
    };

    let tost_stream = tost_median_equivalence(&samples_a, &samples_b, 0.97, 1.03, PUBLIC_SEED);
    let mean_bw = 0.5 * (tost_stream.median_a + tost_stream.median_b).max(1e-6);
    let bw_rel_diff = (tost_stream.median_a - tost_stream.median_b).abs() / mean_bw;

    if !tost_stream.equivalent {
        reasons.push(format!(
            "STREAM median TOST failed [0.97, 1.03]: 90% ratio CI = [{:.4}, {:.4}]",
            tost_stream.ratio_ci_90.0, tost_stream.ratio_ci_90.1
        ));
    }
    if !a.process_allowlist_ok || !b.process_allowlist_ok {
        reasons.push(format!(
            "disallowed background process detected: a={:?}, b={:?}",
            a.flagged_processes, b.flagged_processes
        ));
    }
    HwEquivVerdict {
        passed: reasons.is_empty(),
        bw_rel_diff,
        tost_stream,
        reasons,
        recommended_design: a.recommended_design.clone(),
    }
}

/// Safe `netem` cleanup helper (removes any lingering `tc qdisc` on Linux loopback).
pub fn cleanup_netem(iface: &str) -> Result<()> {
    if !cfg!(target_os = "linux") {
        return Ok(());
    }
    let status = Command::new("tc")
        .args(["qdisc", "del", "dev", iface, "root"])
        .status();
    match status {
        Ok(s) if s.success() => Ok(()),
        Ok(_) => Ok(()),
        Err(e) => bail!("failed to invoke tc for netem cleanup: {e}"),
    }
}

/// Checks whether a `netem` qdisc is already installed on `iface` and refuses to overwrite it.
pub fn ensure_no_existing_netem(iface: &str) -> Result<()> {
    if !cfg!(target_os = "linux") {
        return Ok(());
    }
    let out = Command::new("tc")
        .args(["qdisc", "show", "dev", iface])
        .output()?;
    let stdout = String::from_utf8_lossy(&out.stdout);
    if stdout.contains("netem") {
        bail!(
            "existing netem qdisc detected on '{iface}'; run `pcific-bench netem-cleanup --iface {iface}` first"
        );
    }
    Ok(())
}

pub const ON_DEVICE_POWER_LABEL: &str = "On-Device Power (NOT wall power)";

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ThrottleReasons {
    pub raw_bitmask: String,
    pub gpu_idle: bool,
    pub applications_clocks_setting: bool,
    pub sw_power_cap: bool,
    pub hw_slowdown: bool,
    pub sync_boost: bool,
    pub sw_thermal_slowdown: bool,
    pub hw_thermal_slowdown: bool,
    pub hw_power_brake_slowdown: bool,
    pub display_clock_setting: bool,
}

/// Explicit three-state throttle reading so `[N/A]` / `[Not Supported]` / empty / failed probe
/// output is NEVER silently converted into `0x0` ("never throttled").
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", content = "reasons", rename_all = "snake_case")]
pub enum ThrottleReading {
    Parsed(ThrottleReasons),
    NotSupported,
    ProbeFailed(String),
}

impl Default for ThrottleReading {
    fn default() -> Self {
        Self::ProbeFailed("throttle telemetry not probed".to_string())
    }
}

impl ThrottleReading {
    pub fn as_parsed(&self) -> Option<&ThrottleReasons> {
        match self {
            Self::Parsed(r) => Some(r),
            Self::NotSupported | Self::ProbeFailed(_) => None,
        }
    }
}

fn is_smi_not_supported(trimmed: &str) -> bool {
    trimmed.eq_ignore_ascii_case("n/a")
        || trimmed.eq_ignore_ascii_case("[n/a]")
        || trimmed.eq_ignore_ascii_case("[not supported]")
        || trimmed.eq_ignore_ascii_case("not supported")
}

/// Decodes an NVML `clocks_event_reasons` / `clocks_throttle_reasons` hex bitmask string.
/// Fails closed: `[N/A]` / `[Not Supported]` returns `ThrottleReading::NotSupported` and empty or
/// invalid output returns `ThrottleReading::ProbeFailed` (never silently `0`).
pub fn parse_throttle_bitmask(raw: &str) -> ThrottleReading {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return ThrottleReading::ProbeFailed("empty throttle bitmask".to_string());
    }
    if is_smi_not_supported(trimmed) {
        return ThrottleReading::NotSupported;
    }
    let hex_part = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
        .unwrap_or(trimmed);
    let Ok(bits) = u64::from_str_radix(hex_part, 16) else {
        return ThrottleReading::ProbeFailed(format!(
            "unparseable throttle bitmask: {}",
            redact_string(trimmed)
        ));
    };
    ThrottleReading::Parsed(ThrottleReasons {
        raw_bitmask: trimmed.to_string(),
        gpu_idle: (bits & 0x0001) != 0,
        applications_clocks_setting: (bits & 0x0002) != 0,
        sw_power_cap: (bits & 0x0004) != 0,
        hw_slowdown: (bits & 0x0008) != 0,
        sync_boost: (bits & 0x0010) != 0,
        sw_thermal_slowdown: (bits & 0x0020) != 0,
        hw_thermal_slowdown: (bits & 0x0040) != 0,
        hw_power_brake_slowdown: (bits & 0x0080) != 0,
        display_clock_setting: (bits & 0x0100) != 0,
    })
}

enum SmiFlagCell {
    Active,
    NotActive,
    NotSupported,
    Invalid,
}

fn parse_smi_flag_cell(cell: &str) -> SmiFlagCell {
    let t = cell.trim();
    if t.eq_ignore_ascii_case("active") {
        SmiFlagCell::Active
    } else if t.eq_ignore_ascii_case("not active") {
        SmiFlagCell::NotActive
    } else if is_smi_not_supported(t) {
        SmiFlagCell::NotSupported
    } else {
        SmiFlagCell::Invalid
    }
}

/// Parses both the bitmask cell and the 9 individual Active/Not Active throttle flag cells.
pub fn parse_throttle_reading(bitmask_cell: &str, flag_cells: &[&str]) -> ThrottleReading {
    let parsed_flags: Vec<SmiFlagCell> = flag_cells.iter().map(|c| parse_smi_flag_cell(c)).collect();
    let any_valid_flag = parsed_flags
        .iter()
        .any(|f| matches!(f, SmiFlagCell::Active | SmiFlagCell::NotActive));
    let all_not_supported_flags = !parsed_flags.is_empty()
        && parsed_flags
            .iter()
            .all(|f| matches!(f, SmiFlagCell::NotSupported));
    let flag_is_active = |idx: usize| -> bool {
        matches!(parsed_flags.get(idx), Some(SmiFlagCell::Active))
    };

    match parse_throttle_bitmask(bitmask_cell) {
        ThrottleReading::Parsed(mut tr) => {
            tr.gpu_idle |= flag_is_active(0);
            tr.applications_clocks_setting |= flag_is_active(1);
            tr.sw_power_cap |= flag_is_active(2);
            tr.hw_slowdown |= flag_is_active(3);
            tr.sync_boost |= flag_is_active(4);
            tr.sw_thermal_slowdown |= flag_is_active(5);
            tr.hw_thermal_slowdown |= flag_is_active(6);
            tr.hw_power_brake_slowdown |= flag_is_active(7);
            tr.display_clock_setting |= flag_is_active(8);
            ThrottleReading::Parsed(tr)
        }
        ThrottleReading::NotSupported => {
            if any_valid_flag {
                ThrottleReading::Parsed(ThrottleReasons {
                    raw_bitmask: "[Not Supported]".to_string(),
                    gpu_idle: flag_is_active(0),
                    applications_clocks_setting: flag_is_active(1),
                    sw_power_cap: flag_is_active(2),
                    hw_slowdown: flag_is_active(3),
                    sync_boost: flag_is_active(4),
                    sw_thermal_slowdown: flag_is_active(5),
                    hw_thermal_slowdown: flag_is_active(6),
                    hw_power_brake_slowdown: flag_is_active(7),
                    display_clock_setting: flag_is_active(8),
                })
            } else if all_not_supported_flags || parsed_flags.is_empty() {
                ThrottleReading::NotSupported
            } else {
                ThrottleReading::ProbeFailed(
                    "throttle bitmask not supported and flag cells unparseable".to_string(),
                )
            }
        }
        ThrottleReading::ProbeFailed(err) => {
            if any_valid_flag {
                ThrottleReading::Parsed(ThrottleReasons {
                    raw_bitmask: redact_string(bitmask_cell.trim()),
                    gpu_idle: flag_is_active(0),
                    applications_clocks_setting: flag_is_active(1),
                    sw_power_cap: flag_is_active(2),
                    hw_slowdown: flag_is_active(3),
                    sync_boost: flag_is_active(4),
                    sw_thermal_slowdown: flag_is_active(5),
                    hw_thermal_slowdown: flag_is_active(6),
                    hw_power_brake_slowdown: flag_is_active(7),
                    display_clock_setting: flag_is_active(8),
                })
            } else {
                ThrottleReading::ProbeFailed(err)
            }
        }
    }
}

fn parse_opt_f64_cell(cell: &str) -> Option<f64> {
    let trimmed = cell.trim();
    if trimmed.is_empty()
        || trimmed.eq_ignore_ascii_case("n/a")
        || trimmed.eq_ignore_ascii_case("[n/a]")
        || trimmed.eq_ignore_ascii_case("[not supported]")
        || trimmed.eq_ignore_ascii_case("not supported")
    {
        return None;
    }
    trimmed.split_whitespace().next()?.parse::<f64>().ok()
}

fn parse_opt_u32_cell(cell: &str) -> Option<u32> {
    parse_opt_f64_cell(cell).map(|v| v.round().max(0.0) as u32)
}

fn parse_opt_u64_cell(cell: &str) -> Option<u64> {
    let trimmed = cell.trim();
    if trimmed.is_empty()
        || trimmed.eq_ignore_ascii_case("n/a")
        || trimmed.eq_ignore_ascii_case("[n/a]")
        || trimmed.eq_ignore_ascii_case("[not supported]")
        || trimmed.eq_ignore_ascii_case("not supported")
    {
        return None;
    }
    trimmed.split_whitespace().next()?.parse::<u64>().ok()
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct NvidiaSmiTelemetrySample {
    pub gpu_temp_c: Option<f64>,
    pub mem_temp_c: Option<f64>,
    pub sm_clock_mhz: Option<u32>,
    pub graphics_clock_mhz: Option<u32>,
    pub mem_clock_mhz: Option<u32>,
    pub max_sm_clock_mhz: Option<u32>,
    pub max_mem_clock_mhz: Option<u32>,
    pub power_draw_w: Option<f64>,
    pub power_limit_w: Option<f64>,
    pub gpu_util_pct: Option<f64>,
    pub mem_util_pct: Option<f64>,
    pub throttle_reading: ThrottleReading,
    pub ecc_corrected_volatile_total: Option<u64>,
    pub ecc_uncorrected_volatile_total: Option<u64>,
}

/// Parses a 22-column (current Driver 580+ without `display_clock_setting`) or 23-column (legacy)
/// `nvidia-smi --query-gpu=... --format=csv,noheader,nounits` line supporting BOTH newer
/// `clocks_event_reasons.*` and legacy `clocks_throttle_reasons.*` output formats.
pub fn parse_nvidia_smi_telemetry_csv(csv_line: &str) -> Option<NvidiaSmiTelemetrySample> {
    let line = csv_line.lines().find(|l| !l.trim().is_empty())?;
    let cols: Vec<&str> = line.split(',').collect();
    if cols.len() < 20 {
        return None;
    }

    // 23+ cols: 11 base + 1 bitmask + 9 individual flags + 2 ECC
    // 22 cols:  11 base + 1 bitmask + 8 individual flags (no display_clock_setting) + 2 ECC
    // 21 cols:  11 base + 1 bitmask + 9 individual flags (no ECC)
    // 20 cols:  11 base + 1 bitmask + 8 individual flags (no ECC)
    let (flag_end, ecc_corr_idx, ecc_uncorr_idx) = if cols.len() >= 23 {
        (21, Some(21), Some(22))
    } else if cols.len() == 22 {
        (20, Some(20), Some(21))
    } else if cols.len() == 21 {
        (21, None, None)
    } else {
        (20, None, None)
    };

    let throttle_reading = parse_throttle_reading(cols[11], &cols[12..flag_end]);
    let ecc_corrected = ecc_corr_idx.and_then(|i| cols.get(i).and_then(|c| parse_opt_u64_cell(c)));
    let ecc_uncorrected =
        ecc_uncorr_idx.and_then(|i| cols.get(i).and_then(|c| parse_opt_u64_cell(c)));

    Some(NvidiaSmiTelemetrySample {
        gpu_temp_c: parse_opt_f64_cell(cols[0]),
        mem_temp_c: parse_opt_f64_cell(cols[1]),
        sm_clock_mhz: parse_opt_u32_cell(cols[2]),
        graphics_clock_mhz: parse_opt_u32_cell(cols[3]),
        mem_clock_mhz: parse_opt_u32_cell(cols[4]),
        max_sm_clock_mhz: parse_opt_u32_cell(cols[5]),
        max_mem_clock_mhz: parse_opt_u32_cell(cols[6]),
        power_draw_w: parse_opt_f64_cell(cols[7]),
        power_limit_w: parse_opt_f64_cell(cols[8]),
        gpu_util_pct: parse_opt_f64_cell(cols[9]),
        mem_util_pct: parse_opt_f64_cell(cols[10]),
        throttle_reading,
        ecc_corrected_volatile_total: ecc_corrected,
        ecc_uncorrected_volatile_total: ecc_uncorrected,
    })
}

// Note: `display_clock_setting` is intentionally omitted from the individual query fields because
// NVIDIA Driver 580+ rejects it with exit code 2; bit 0x100 is still decoded from `.active`.
const SMI_QUERY_EVENT_REASONS: &str = "\
temperature.gpu,temperature.memory,\
clocks.current.sm,clocks.current.graphics,clocks.current.memory,\
clocks.max.sm,clocks.max.memory,\
power.draw,power.limit,\
utilization.gpu,utilization.memory,\
clocks_event_reasons.active,\
clocks_event_reasons.gpu_idle,\
clocks_event_reasons.applications_clocks_setting,\
clocks_event_reasons.sw_power_cap,\
clocks_event_reasons.hw_slowdown,\
clocks_event_reasons.sync_boost,\
clocks_event_reasons.sw_thermal_slowdown,\
clocks_event_reasons.hw_thermal_slowdown,\
clocks_event_reasons.hw_power_brake_slowdown,\
ecc.errors.corrected.volatile.total,\
ecc.errors.uncorrected.volatile.total";

const SMI_QUERY_THROTTLE_REASONS: &str = "\
temperature.gpu,temperature.memory,\
clocks.current.sm,clocks.current.graphics,clocks.current.memory,\
clocks.max.sm,clocks.max.memory,\
power.draw,power.limit,\
utilization.gpu,utilization.memory,\
clocks_throttle_reasons.active,\
clocks_throttle_reasons.gpu_idle,\
clocks_throttle_reasons.applications_clocks_setting,\
clocks_throttle_reasons.sw_power_cap,\
clocks_throttle_reasons.hw_slowdown,\
clocks_throttle_reasons.sync_boost,\
clocks_throttle_reasons.sw_thermal_slowdown,\
clocks_throttle_reasons.hw_thermal_slowdown,\
clocks_throttle_reasons.hw_power_brake_slowdown,\
ecc.errors.corrected.volatile.total,\
ecc.errors.uncorrected.volatile.total";

fn query_nvidia_smi_telemetry(
    use_legacy_query: &mut Option<bool>,
) -> std::result::Result<NvidiaSmiTelemetrySample, String> {
    let run_query = |fields: &str| -> std::result::Result<NvidiaSmiTelemetrySample, String> {
        let query_arg = format!("--query-gpu={fields}");
        let out = run_command_with_timeout(
            "nvidia-smi",
            &[query_arg.as_str(), "--format=csv,noheader,nounits"],
            DEFAULT_SUBPROCESS_TIMEOUT,
        )?;
        if !out.status.success() {
            return Err(format!(
                "nvidia-smi telemetry query exited with status {}",
                out.status
            ));
        }
        parse_nvidia_smi_telemetry_csv(&String::from_utf8_lossy(&out.stdout))
            .ok_or_else(|| "nvidia-smi telemetry CSV unparseable or incomplete".to_string())
    };

    match *use_legacy_query {
        Some(false) => run_query(SMI_QUERY_EVENT_REASONS),
        Some(true) => run_query(SMI_QUERY_THROTTLE_REASONS),
        None => match run_query(SMI_QUERY_EVENT_REASONS) {
            Ok(sample) => {
                *use_legacy_query = Some(false);
                Ok(sample)
            }
            Err(first_err) => match run_query(SMI_QUERY_THROTTLE_REASONS) {
                Ok(sample) => {
                    *use_legacy_query = Some(true);
                    Ok(sample)
                }
                Err(_) => Err(first_err),
            },
        },
    }
}

fn query_ecc_volatile_counts() -> (Option<u64>, Option<u64>) {
    let Ok(out) = run_command_with_timeout(
        "nvidia-smi",
        &[
            "--query-gpu=ecc.errors.corrected.volatile.total,ecc.errors.uncorrected.volatile.total",
            "--format=csv,noheader,nounits",
        ],
        DEFAULT_SUBPROCESS_TIMEOUT,
    ) else {
        return (None, None);
    };
    if !out.status.success() {
        return (None, None);
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let Some(line) = text.lines().find(|l| !l.trim().is_empty()) else {
        return (None, None);
    };
    let cols: Vec<&str> = line.split(',').collect();
    if cols.len() < 2 {
        return (None, None);
    }
    (parse_opt_u64_cell(cols[0]), parse_opt_u64_cell(cols[1]))
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VmstatSnapshot {
    pub pgfault: Option<u64>,
    pub pgmajfault: Option<u64>,
}

/// Parses `/proc/vmstat` for cumulative `pgfault` and `pgmajfault` counters.
pub fn parse_proc_vmstat(content: &str) -> VmstatSnapshot {
    let mut snap = VmstatSnapshot::default();
    for line in content.lines() {
        let mut parts = line.split_whitespace();
        let Some(key) = parts.next() else { continue };
        let Some(val) = parts.next().and_then(|v| v.parse::<u64>().ok()) else {
            continue;
        };
        match key {
            "pgfault" => snap.pgfault = Some(val),
            "pgmajfault" => snap.pgmajfault = Some(val),
            _ => {}
        }
    }
    snap
}

pub fn read_proc_vmstat() -> VmstatSnapshot {
    fs::read_to_string("/proc/vmstat")
        .map(|s| parse_proc_vmstat(&s))
        .unwrap_or_default()
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct NvmeStatSnapshot {
    pub sectors_read: u64,
    pub in_flight: u64,
}

/// Parses a single Linux `/sys/block/nvme*/stat` line (field 2 = sectors read, field 8 = in_flight).
pub fn parse_nvme_stat_line(line: &str) -> Option<NvmeStatSnapshot> {
    let fields: Vec<u64> = line
        .split_whitespace()
        .filter_map(|t| t.parse::<u64>().ok())
        .collect();
    if fields.len() < 9 {
        return None;
    }
    Some(NvmeStatSnapshot {
        sectors_read: fields[2],
        in_flight: fields[8],
    })
}

fn read_nvme_stats_aggregate() -> Option<NvmeStatSnapshot> {
    let block_dir = Path::new("/sys/block");
    let entries = fs::read_dir(block_dir).ok()?;
    let mut found = false;
    let mut agg = NvmeStatSnapshot::default();
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if !name.starts_with("nvme") {
            continue;
        }
        let stat_path = entry.path().join("stat");
        if let Ok(raw) = fs::read_to_string(stat_path)
            && let Some(st) = parse_nvme_stat_line(&raw)
        {
            found = true;
            agg.sectors_read = agg.sectors_read.saturating_add(st.sectors_read);
            agg.in_flight = agg.in_flight.saturating_add(st.in_flight);
        }
    }
    if found { Some(agg) } else { None }
}

fn read_nvme_temps_c() -> (Option<f64>, Option<f64>) {
    let mut temps = Vec::new();
    // 1) /sys/class/hwmon/hwmon* where name == "nvme"
    if let Ok(entries) = fs::read_dir("/sys/class/hwmon") {
        for entry in entries.flatten() {
            let dir = entry.path();
            let name = fs::read_to_string(dir.join("name"))
                .unwrap_or_default()
                .trim()
                .to_ascii_lowercase();
            if name == "nvme"
                && let Ok(files) = fs::read_dir(&dir)
            {
                for f in files.flatten() {
                    let fname = f.file_name().to_string_lossy().into_owned();
                    if fname.starts_with("temp")
                        && fname.ends_with("_input")
                        && let Ok(raw) = fs::read_to_string(f.path())
                        && let Ok(mc) = raw.trim().parse::<f64>()
                    {
                        temps.push(mc / 1000.0);
                    }
                }
            }
        }
    }
    // 2) Fallback: /sys/class/nvme/nvme*/hwmon*/temp*_input
    if temps.is_empty()
        && let Ok(entries) = fs::read_dir("/sys/class/nvme")
    {
        for entry in entries.flatten() {
            let dir = entry.path();
            if let Ok(sub) = fs::read_dir(&dir) {
                for s in sub.flatten() {
                    let sname = s.file_name().to_string_lossy().into_owned();
                    if sname.starts_with("hwmon")
                        && let Ok(files) = fs::read_dir(s.path())
                    {
                        for f in files.flatten() {
                            let fname = f.file_name().to_string_lossy().into_owned();
                            if fname.starts_with("temp")
                                && fname.ends_with("_input")
                                && let Ok(raw) = fs::read_to_string(f.path())
                                && let Ok(mc) = raw.trim().parse::<f64>()
                            {
                                temps.push(mc / 1000.0);
                            }
                        }
                    }
                }
            }
        }
    }
    if temps.is_empty() {
        return (None, None);
    }
    let max_t = temps.iter().copied().max_by(|a, b| a.total_cmp(b));
    let mean_t = Some(temps.iter().sum::<f64>() / temps.len() as f64);
    (max_t, mean_t)
}

#[derive(Debug, Clone, Default)]
pub struct CpuJiffies {
    pub total: u64,
    pub idle: u64,
    pub iowait: u64,
}

#[derive(Debug, Clone, Default)]
pub struct CpuStatSnapshot {
    pub aggregate: Option<CpuJiffies>,
    pub per_core: Vec<CpuJiffies>,
    pub ctxt: Option<u64>,
}

#[derive(Debug, Clone, Default)]
pub struct CpuStatDelta {
    pub per_core_util_pct: Vec<f64>,
    pub util_mean_pct: Option<f64>,
    pub util_min_pct: Option<f64>,
    pub util_max_pct: Option<f64>,
    pub busiest_core: Option<usize>,
    pub ctxt_switches_per_s: Option<f64>,
    pub iowait_pct: Option<f64>,
}

fn parse_cpu_jiffies_line(rest: &str) -> Option<CpuJiffies> {
    let vals: Vec<u64> = rest
        .split_whitespace()
        .filter_map(|v| v.parse::<u64>().ok())
        .collect();
    if vals.len() < 4 {
        return None;
    }
    let idle = vals[3];
    let iowait = vals.get(4).copied().unwrap_or(0);
    let total: u64 = vals.iter().copied().sum();
    Some(CpuJiffies {
        total,
        idle: idle.saturating_add(iowait),
        iowait,
    })
}

/// Parses Linux `/proc/stat` for aggregate CPU jiffies, per-core `cpu0..cpuN`, and `ctxt`.
pub fn parse_cpu_stat_snapshot(content: &str) -> CpuStatSnapshot {
    let mut snap = CpuStatSnapshot::default();
    let mut cores: Vec<(usize, CpuJiffies)> = Vec::new();
    for line in content.lines() {
        let mut parts = line.split_whitespace();
        let Some(tag) = parts.next() else { continue };
        let rest = line[tag.len()..].trim();
        if tag == "cpu" {
            snap.aggregate = parse_cpu_jiffies_line(rest);
        } else if let Some(idx_str) = tag.strip_prefix("cpu")
            && let Ok(idx) = idx_str.parse::<usize>()
            && let Some(j) = parse_cpu_jiffies_line(rest)
        {
            cores.push((idx, j));
        } else if tag == "ctxt" {
            snap.ctxt = parts.next().and_then(|v| v.parse::<u64>().ok());
        }
    }
    cores.sort_by_key(|(idx, _)| *idx);
    snap.per_core = cores.into_iter().map(|(_, j)| j).collect();
    snap
}

impl CpuStatSnapshot {
    pub fn delta_since(&self, prev: &CpuStatSnapshot, elapsed_s: f64) -> CpuStatDelta {
        let mut per_core_util_pct = Vec::new();
        for (curr, old) in self.per_core.iter().zip(prev.per_core.iter()) {
            let dt = curr.total.saturating_sub(old.total);
            let di = curr.idle.saturating_sub(old.idle);
            if dt > 0 {
                let busy = dt.saturating_sub(di) as f64;
                per_core_util_pct.push((busy / dt as f64) * 100.0);
            } else {
                per_core_util_pct.push(0.0);
            }
        }
        let (util_mean_pct, util_min_pct, util_max_pct, busiest_core) =
            if per_core_util_pct.is_empty() {
                (None, None, None, None)
            } else {
                let mean = per_core_util_pct.iter().sum::<f64>() / per_core_util_pct.len() as f64;
                let min_v = per_core_util_pct
                    .iter()
                    .copied()
                    .min_by(|a, b| a.total_cmp(b));
                let mut max_v = -1.0f64;
                let mut max_i = 0usize;
                for (i, &v) in per_core_util_pct.iter().enumerate() {
                    if v > max_v {
                        max_v = v;
                        max_i = i;
                    }
                }
                (Some(mean), min_v, Some(max_v), Some(max_i))
            };

        let ctxt_switches_per_s = match (self.ctxt, prev.ctxt) {
            (Some(c), Some(p)) if elapsed_s > 1e-6 => {
                Some(c.saturating_sub(p) as f64 / elapsed_s)
            }
            _ => None,
        };

        let iowait_pct = match (&self.aggregate, &prev.aggregate) {
            (Some(c), Some(p)) => {
                let dt = c.total.saturating_sub(p.total);
                let dio = c.iowait.saturating_sub(p.iowait);
                if dt > 0 {
                    Some((dio as f64 / dt as f64) * 100.0)
                } else {
                    Some(0.0)
                }
            }
            _ => None,
        };

        CpuStatDelta {
            per_core_util_pct,
            util_mean_pct,
            util_min_pct,
            util_max_pct,
            busiest_core,
            ctxt_switches_per_s,
            iowait_pct,
        }
    }
}

fn read_cpu_stat_snapshot() -> CpuStatSnapshot {
    fs::read_to_string("/proc/stat")
        .map(|s| parse_cpu_stat_snapshot(&s))
        .unwrap_or_default()
}

fn is_excluded_non_cpu_thermal(label_lower: &str) -> bool {
    const EXCLUDE: [&str; 25] = [
        "gpu", "nvme", "wifi", "iwlwifi", "wlan", "nic", "eth", "board", "ambient", "skin",
        "battery", "bat", "pch", "acpi", "ddr", "mem", "dram", "ssd", "pci", "chassis", "fan",
        "aux", "pmic", "vrm", "tj_gpu",
    ];
    EXCLUDE.iter().any(|k| label_lower.contains(k))
}

fn is_cpu_thermal_sensor(label_lower: &str) -> bool {
    if is_excluded_non_cpu_thermal(label_lower) {
        return false;
    }
    const CPU_KEYS: [&str; 14] = [
        "cpu",
        "coretemp",
        "k10temp",
        "zenpower",
        "x86_pkg_temp",
        "pkg",
        "package",
        "tctl",
        "tdie",
        "soc_thermal",
        "grace",
        "cluster",
        "bigcore",
        "littlecore",
    ];
    CPU_KEYS.iter().any(|k| label_lower.contains(k))
}

/// Filters thermal zone and hwmon sensor readings to actual CPU/package/core sensors,
/// excluding GPU/NVMe/WiFi/board/ambient sensors when CPU sensors exist, and returning an
/// explicit fallback label (`"fallback_non_cpu_zones"`) only when zero CPU sensors match.
pub fn select_cpu_temps(
    thermal_zones: &[(String, f64)],
    hwmon_temps: &[(String, f64)],
) -> (Option<f64>, Option<f64>, String) {
    let mut cpu_vals = Vec::new();
    let mut fallback_vals = Vec::new();

    for (label, temp) in thermal_zones.iter().chain(hwmon_temps.iter()) {
        if !temp.is_finite() || *temp <= -50.0 || *temp >= 200.0 {
            continue;
        }
        let lower = label.trim().to_ascii_lowercase();
        if is_cpu_thermal_sensor(&lower) {
            cpu_vals.push(*temp);
        } else if !lower.contains("nvme") && !lower.contains("gpu") {
            fallback_vals.push(*temp);
        }
    }

    if !cpu_vals.is_empty() {
        let mean = cpu_vals.iter().sum::<f64>() / cpu_vals.len() as f64;
        let max_t = cpu_vals.iter().copied().max_by(|a, b| a.total_cmp(b));
        (Some(mean), max_t, "cpu_sensors".to_string())
    } else if !fallback_vals.is_empty() {
        let mean = fallback_vals.iter().sum::<f64>() / fallback_vals.len() as f64;
        let max_t = fallback_vals.iter().copied().max_by(|a, b| a.total_cmp(b));
        (Some(mean), max_t, "fallback_non_cpu_zones".to_string())
    } else {
        (None, None, "unavailable".to_string())
    }
}

fn read_cpu_temps_c() -> (Option<f64>, Option<f64>, String) {
    let mut thermal_zones = Vec::new();
    if let Ok(entries) = fs::read_dir("/sys/class/thermal") {
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            if !name.starts_with("thermal_zone") {
                continue;
            }
            let ztype = fs::read_to_string(entry.path().join("type"))
                .unwrap_or_else(|_| name.clone())
                .trim()
                .to_string();
            if let Ok(raw) = fs::read_to_string(entry.path().join("temp"))
                && let Ok(mc) = raw.trim().parse::<f64>()
                && mc > -50_000.0
                && mc < 200_000.0
            {
                thermal_zones.push((ztype, mc / 1000.0));
            }
        }
    }

    let mut hwmon_temps = Vec::new();
    if let Ok(entries) = fs::read_dir("/sys/class/hwmon") {
        for entry in entries.flatten() {
            let dir = entry.path();
            let hw_name = fs::read_to_string(dir.join("name"))
                .unwrap_or_else(|_| entry.file_name().to_string_lossy().into_owned())
                .trim()
                .to_string();
            if let Ok(files) = fs::read_dir(&dir) {
                for f in files.flatten() {
                    let fname = f.file_name().to_string_lossy().into_owned();
                    if let Some(prefix) = fname.strip_suffix("_input")
                        && prefix.starts_with("temp")
                        && let Ok(raw) = fs::read_to_string(f.path())
                        && let Ok(mc) = raw.trim().parse::<f64>()
                        && mc > -50_000.0
                        && mc < 200_000.0
                    {
                        let chan_label = fs::read_to_string(dir.join(format!("{prefix}_label")))
                            .ok()
                            .map(|s| s.trim().to_string())
                            .filter(|s| !s.is_empty())
                            .unwrap_or_else(|| prefix.to_string());
                        hwmon_temps.push((format!("{hw_name}:{chan_label}"), mc / 1000.0));
                    }
                }
            }
        }
    }

    select_cpu_temps(&thermal_zones, &hwmon_temps)
}

fn read_cpu_per_core_freqs_mhz() -> Vec<f64> {
    let mut indexed: Vec<(usize, f64)> = Vec::new();
    if let Ok(entries) = fs::read_dir("/sys/devices/system/cpu") {
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            if let Some(idx_str) = name.strip_prefix("cpu")
                && let Ok(idx) = idx_str.parse::<usize>()
                && let Ok(raw) = fs::read_to_string(entry.path().join("cpufreq/scaling_cur_freq"))
                && let Ok(khz) = raw.trim().parse::<f64>()
            {
                indexed.push((idx, khz / 1000.0));
            }
        }
    }
    indexed.sort_by_key(|(idx, _)| *idx);
    indexed.into_iter().map(|(_, mhz)| mhz).collect()
}

/// Reads Linux SoC/module `hwmon` power sensors (`/sys/class/hwmon/hwmon*/power*_input` or `power*_average`).
/// Values are converted from microwatts to watts and clearly represent on-device telemetry (NOT wall power).
fn read_soc_hwmon_power_sensors() -> BTreeMap<String, f64> {
    let mut sensors = BTreeMap::new();
    let Ok(entries) = fs::read_dir("/sys/class/hwmon") else {
        return sensors;
    };
    for entry in entries.flatten() {
        let dir = entry.path();
        let hwmon_name = fs::read_to_string(dir.join("name"))
            .unwrap_or_else(|_| entry.file_name().to_string_lossy().into_owned())
            .trim()
            .to_string();
        let Ok(files) = fs::read_dir(&dir) else {
            continue;
        };
        let mut channels: BTreeMap<String, f64> = BTreeMap::new();
        for f in files.flatten() {
            let fname = f.file_name().to_string_lossy().into_owned();
            let prefix = if let Some(p) = fname.strip_suffix("_input") {
                if p.starts_with("power") {
                    Some((p.to_string(), true))
                } else {
                    None
                }
            } else if let Some(p) = fname.strip_suffix("_average") {
                if p.starts_with("power") {
                    Some((p.to_string(), false))
                } else {
                    None
                }
            } else {
                None
            };
            if let Some((chan, is_input)) = prefix
                && let Ok(raw) = fs::read_to_string(f.path())
                && let Ok(uw) = raw.trim().parse::<f64>()
                && uw >= 0.0
                && (is_input || !channels.contains_key(&chan))
            {
                channels.insert(chan, uw / 1_000_000.0);
            }
        }
        for (chan, watts) in channels {
            let label = fs::read_to_string(dir.join(format!("{chan}_label")))
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| chan.clone());
            let key = redact_string(&format!("{hwmon_name}:{label}"));
            sensors.insert(key, watts);
        }
    }
    sensors
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct OnDevicePowerBreakdown {
    pub gpu_power_w: Option<f64>,
    pub hwmon_power_sensors: BTreeMap<String, f64>,
    pub soc_non_overlapping_power_w: Option<f64>,
    pub total_on_device_power_w: Option<f64>,
    pub selection_method: String,
}

fn is_system_total_rail(lower: &str) -> bool {
    const SYS_TOTAL_KEYS: [&str; 12] = [
        "vdd_in",
        "pom_5v_in",
        "sys_total",
        "system_total",
        "system_power",
        "board_total",
        "module_total",
        "total_power",
        "dc_in",
        "input_power",
        "vin_sys",
        "pwr_in",
    ];
    SYS_TOTAL_KEYS.iter().any(|k| lower.contains(k))
}

fn is_gpu_duplicate_rail(lower: &str) -> bool {
    const GPU_KEYS: [&str; 6] = ["vdd_gpu", "gpu", "nvidia", "nvgpu", "amdgpu", "vram"];
    GPU_KEYS.iter().any(|k| lower.contains(k))
}

fn is_parent_package_rail(channel_lower: &str) -> bool {
    channel_lower.contains("package")
        || channel_lower.contains("pkg")
        || channel_lower.contains("soc_total")
}

/// Aggregates GPU and hwmon on-device power channels WITHOUT blindly summing nested rails.
/// Always represents `On-Device Power (NOT wall power)`.
pub fn aggregate_on_device_power(
    gpu_power_w: Option<f64>,
    hwmon_sensors: &BTreeMap<String, f64>,
) -> OnDevicePowerBreakdown {
    // 1) If a whole-system / module input total rail (e.g. VDD_IN, POM_5V_IN, system_total) exists,
    // select the single highest-wattage system-total rail instead of summing nested sub-rails or
    // double-counting GPU power on top of VDD_IN.
    let sys_total = hwmon_sensors
        .iter()
        .filter(|(k, v)| v.is_finite() && **v >= 0.0 && is_system_total_rail(&k.to_ascii_lowercase()))
        .max_by(|a, b| a.1.total_cmp(b.1));

    if let Some((rail_name, &total_w)) = sys_total {
        let soc_non_overlap = match gpu_power_w {
            Some(g) => Some((total_w - g).max(0.0)),
            None => Some(total_w),
        };
        return OnDevicePowerBreakdown {
            gpu_power_w,
            hwmon_power_sensors: hwmon_sensors.clone(),
            soc_non_overlapping_power_w: soc_non_overlap,
            total_on_device_power_w: Some(total_w),
            selection_method: format!("single_module_total_rail({rail_name})"),
        };
    }

    // 2) Otherwise group non-GPU hwmon rails by device prefix (`hwmon_name:label`) and avoid
    // summing nested child rails (`core`, `dram`, `uncore`) when a parent `package`/`pkg` rail exists.
    let mut by_device: BTreeMap<String, Vec<(String, f64)>> = BTreeMap::new();
    for (full_name, &watts) in hwmon_sensors {
        if !watts.is_finite() || watts < 0.0 {
            continue;
        }
        let lower = full_name.to_ascii_lowercase();
        if gpu_power_w.is_some() && is_gpu_duplicate_rail(&lower) {
            continue;
        }
        let (dev, chan) = match full_name.split_once(':') {
            Some((d, c)) => (d.to_string(), c.to_string()),
            None => ("hwmon".to_string(), full_name.clone()),
        };
        by_device.entry(dev).or_default().push((chan, watts));
    }

    let mut non_overlapping_soc_sum = 0.0f64;
    let mut selected_count = 0usize;
    for channels in by_device.values() {
        let parents: Vec<f64> = channels
            .iter()
            .filter(|(c, _)| is_parent_package_rail(&c.to_ascii_lowercase()))
            .map(|(_, w)| *w)
            .collect();
        if !parents.is_empty() {
            for w in parents {
                non_overlapping_soc_sum += w;
                selected_count += 1;
            }
        } else {
            for (_, w) in channels {
                non_overlapping_soc_sum += *w;
                selected_count += 1;
            }
        }
    }

    let soc_power = if selected_count > 0 {
        Some(non_overlapping_soc_sum)
    } else {
        None
    };
    let total_power = match (gpu_power_w, soc_power) {
        (Some(g), Some(s)) => Some(g + s),
        (Some(g), None) => Some(g),
        (None, Some(s)) => Some(s),
        (None, None) => None,
    };
    let selection_method = match (gpu_power_w.is_some(), soc_power.is_some()) {
        (true, true) => "gpu_plus_non_overlapping_soc_rails".to_string(),
        (true, false) => "gpu_only".to_string(),
        (false, true) => "non_overlapping_soc_rails_only".to_string(),
        (false, false) => "unavailable".to_string(),
    };

    OnDevicePowerBreakdown {
        gpu_power_w,
        hwmon_power_sensors: hwmon_sensors.clone(),
        soc_non_overlapping_power_w: soc_power,
        total_on_device_power_w: total_power,
        selection_method,
    }
}

/// Extracts `NVRM: Xid` kernel error lines from `dmesg` or `journalctl -k` output.
pub fn parse_xid_lines(log_text: &str) -> Vec<String> {
    log_text
        .lines()
        .filter(|l| l.contains("NVRM: Xid"))
        .map(|l| redact_string(l.trim()))
        .collect()
}

/// Multiset diff of pre-run vs post-run Xid lines so kernel ring-buffer wraps during long soaks
/// (where old lines drop off and `post.len() <= pre.len()`) NEVER miss new Xid errors.
pub fn diff_xid_lines(pre: &[String], post: &[String]) -> Vec<String> {
    let mut pre_counts: BTreeMap<&str, usize> = BTreeMap::new();
    for line in pre {
        *pre_counts.entry(line.as_str()).or_insert(0) += 1;
    }
    let mut new_lines = Vec::new();
    for line in post {
        if let Some(cnt) = pre_counts.get_mut(line.as_str())
            && *cnt > 0
        {
            *cnt -= 1;
            continue;
        }
        new_lines.push(line.clone());
    }
    new_lines
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct XidProbeResult {
    pub source: String,
    pub accessible: bool,
    pub total_kernel_lines: usize,
    pub lines: Vec<String>,
    pub error: Option<String>,
}

/// Queries kernel logs for NVIDIA Xid messages via `dmesg` or `journalctl -k` with a hard 5 s timeout.
/// Confirms actual kernel-log read access (>= 1 kernel log line returned) so restricted environments
/// where `journalctl -k` silently returns 0 lines are flagged `accessible = false` (blind) rather than clean.
pub fn probe_xid_errors() -> XidProbeResult {
    if !cfg!(target_os = "linux") {
        return XidProbeResult {
            source: "unavailable".to_string(),
            accessible: false,
            total_kernel_lines: 0,
            lines: Vec::new(),
            error: Some("non-Linux host (no kernel dmesg/journalctl)".to_string()),
        };
    }

    let mut errors = Vec::new();
    match run_command_with_timeout("dmesg", &[], DEFAULT_SUBPROCESS_TIMEOUT) {
        Ok(out) if out.status.success() => {
            let text = String::from_utf8_lossy(&out.stdout);
            let total_lines = text.lines().filter(|l| !l.trim().is_empty()).count();
            if total_lines > 0 {
                return XidProbeResult {
                    source: "dmesg".to_string(),
                    accessible: true,
                    total_kernel_lines: total_lines,
                    lines: parse_xid_lines(&text),
                    error: None,
                };
            }
            errors.push("dmesg succeeded but returned 0 kernel lines (restricted)".to_string());
        }
        Ok(out) => errors.push(format!("dmesg exited with status {}", out.status)),
        Err(e) => errors.push(e),
    }

    match run_command_with_timeout(
        "journalctl",
        &["-k", "--no-pager", "-q"],
        DEFAULT_SUBPROCESS_TIMEOUT,
    ) {
        Ok(out) if out.status.success() => {
            let text = String::from_utf8_lossy(&out.stdout);
            let total_lines = text.lines().filter(|l| !l.trim().is_empty()).count();
            if total_lines > 0 {
                return XidProbeResult {
                    source: "journalctl".to_string(),
                    accessible: true,
                    total_kernel_lines: total_lines,
                    lines: parse_xid_lines(&text),
                    error: None,
                };
            }
            // Confirm via `journalctl -k -n 1` whether kernel logs are actually readable
            let probe_one = run_command_with_timeout(
                "journalctl",
                &["-k", "-n", "1", "--no-pager", "-q"],
                DEFAULT_SUBPROCESS_TIMEOUT,
            )
            .ok()
            .filter(|o| o.status.success())
            .map(|o| {
                String::from_utf8_lossy(&o.stdout)
                    .lines()
                    .filter(|l| !l.trim().is_empty())
                    .count()
            })
            .unwrap_or(0);
            if probe_one > 0 {
                return XidProbeResult {
                    source: "journalctl".to_string(),
                    accessible: true,
                    total_kernel_lines: probe_one,
                    lines: Vec::new(),
                    error: None,
                };
            }
            errors.push(
                "journalctl -k returned 0 kernel lines (kernel log access restricted)".to_string(),
            );
        }
        Ok(out) => errors.push(format!("journalctl -k exited with status {}", out.status)),
        Err(e) => errors.push(e),
    }

    XidProbeResult {
        source: "unavailable".to_string(),
        accessible: false,
        total_kernel_lines: 0,
        lines: Vec::new(),
        error: Some(errors.join("; ")),
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RichTelemetrySample {
    pub timestamp_unix_ms: u64,
    pub elapsed_s: f64,
    pub gpu_temp_c: Option<f64>,
    pub mem_temp_c: Option<f64>,
    pub sm_clock_mhz: Option<u32>,
    pub graphics_clock_mhz: Option<u32>,
    pub mem_clock_mhz: Option<u32>,
    pub max_sm_clock_mhz: Option<u32>,
    pub max_mem_clock_mhz: Option<u32>,
    pub power_draw_w: Option<f64>,
    pub power_limit_w: Option<f64>,
    pub soc_power_draw_w: Option<f64>,
    pub soc_power_sensors: BTreeMap<String, f64>,
    pub total_on_device_power_w: Option<f64>,
    #[serde(default)]
    pub power_selection_method: String,
    pub gpu_util_pct: Option<f64>,
    pub mem_util_pct: Option<f64>,
    pub throttle_reading: ThrottleReading,
    pub cpu_temp_mean_c: Option<f64>,
    pub cpu_temp_max_c: Option<f64>,
    #[serde(default)]
    pub cpu_temp_sensor_source: String,
    pub cpu_freq_mean_mhz: Option<f64>,
    pub cpu_freq_min_mhz: Option<f64>,
    pub cpu_freq_max_mhz: Option<f64>,
    pub cpu_per_core_freq_mhz: Vec<f64>,
    pub cpu_per_core_util_pct: Vec<f64>,
    pub cpu_util_mean_pct: Option<f64>,
    pub cpu_util_min_pct: Option<f64>,
    pub cpu_util_max_pct: Option<f64>,
    pub cpu_busiest_core: Option<usize>,
    pub cpu_ctxt_switches_per_s: Option<f64>,
    pub cpu_iowait_pct: Option<f64>,
    pub mem_used_mib: Option<f64>,
    pub mem_available_mib: Option<f64>,
    pub swap_used_mib: Option<f64>,
    pub pgmajfault_delta: Option<u64>,
    pub pgfault_delta: Option<u64>,
    pub anon_hugepages_mib: Option<f64>,
    pub shmem_hugepages_mib: Option<f64>,
    pub hugepages_used_count: Option<u64>,
    pub nvme_read_mib_s: Option<f64>,
    pub nvme_queue_depth: Option<u64>,
    pub nvme_temp_c: Option<f64>,
    pub nvme_temp_mean_c: Option<f64>,
    pub ecc_corrected_volatile_total: Option<u64>,
    pub ecc_uncorrected_volatile_total: Option<u64>,
    pub xid_error_count: Option<u64>,
    pub nvml_energy_mj: Option<u64>,
    pub ecu_snapshot: Option<serde_json::Value>,
}

fn fmt_opt_f64(v: Option<f64>) -> String {
    v.map(|x| format!("{x:.3}")).unwrap_or_default()
}

fn fmt_opt_u32(v: Option<u32>) -> String {
    v.map(|x| x.to_string()).unwrap_or_default()
}

fn fmt_opt_u64(v: Option<u64>) -> String {
    v.map(|x| x.to_string()).unwrap_or_default()
}

fn fmt_opt_usize(v: Option<usize>) -> String {
    v.map(|x| x.to_string()).unwrap_or_default()
}

pub const THERMAL_TELEMETRY_CSV_HEADER: &str = "\
timestamp_unix_ms,elapsed_s,\
gpu_temp_c,mem_temp_c,\
sm_clock_mhz,graphics_clock_mhz,mem_clock_mhz,max_sm_clock_mhz,max_mem_clock_mhz,\
power_draw_w,power_limit_w,soc_power_draw_w,total_on_device_power_w,\
gpu_util_pct,mem_util_pct,\
throttle_reasons_raw,throttle_gpu_idle,throttle_applications_clocks_setting,\
throttle_sw_power_cap,throttle_hw_slowdown,throttle_sync_boost,\
throttle_sw_thermal_slowdown,throttle_hw_thermal_slowdown,\
throttle_hw_power_brake_slowdown,throttle_display_clock_setting,\
cpu_temp_mean_c,cpu_temp_max_c,cpu_freq_mean_mhz,cpu_freq_min_mhz,cpu_freq_max_mhz,\
cpu_util_mean_pct,cpu_util_min_pct,cpu_util_max_pct,cpu_busiest_core,\
cpu_ctxt_switches_per_s,cpu_iowait_pct,\
mem_used_mib,mem_available_mib,swap_used_mib,pgmajfault_delta,pgfault_delta,\
anon_hugepages_mib,shmem_hugepages_mib,hugepages_used_count,\
nvme_read_mib_s,nvme_queue_depth,nvme_temp_c,\
ecc_corrected_volatile_total,ecc_uncorrected_volatile_total,xid_error_count";

/// Writes a publishable 1 s CSV log (`thermal_telemetry.csv`) with RFC 4180 escaped string fields.
pub fn write_thermal_telemetry_csv(path: &Path, samples: &[RichTelemetrySample]) -> Result<()> {
    let mut f = File::create(path)?;
    writeln!(f, "{THERMAL_TELEMETRY_CSV_HEADER}")?;
    for s in samples {
        let (
            raw_cell,
            f_idle,
            f_app,
            f_sw_pwr,
            f_hw_slow,
            f_sync,
            f_sw_therm,
            f_hw_therm,
            f_hw_brake,
            f_disp,
        ) = match &s.throttle_reading {
            ThrottleReading::Parsed(tr) => (
                csv_escape(&tr.raw_bitmask),
                tr.gpu_idle.to_string(),
                tr.applications_clocks_setting.to_string(),
                tr.sw_power_cap.to_string(),
                tr.hw_slowdown.to_string(),
                tr.sync_boost.to_string(),
                tr.sw_thermal_slowdown.to_string(),
                tr.hw_thermal_slowdown.to_string(),
                tr.hw_power_brake_slowdown.to_string(),
                tr.display_clock_setting.to_string(),
            ),
            ThrottleReading::NotSupported => (
                "NOT_SUPPORTED".to_string(),
                String::new(),
                String::new(),
                String::new(),
                String::new(),
                String::new(),
                String::new(),
                String::new(),
                String::new(),
                String::new(),
            ),
            ThrottleReading::ProbeFailed(err) => (
                csv_escape(&format!("PROBE_FAILED:{err}")),
                String::new(),
                String::new(),
                String::new(),
                String::new(),
                String::new(),
                String::new(),
                String::new(),
                String::new(),
                String::new(),
            ),
        };
        writeln!(
            f,
            "{},{:.3},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}",
            s.timestamp_unix_ms,
            s.elapsed_s,
            fmt_opt_f64(s.gpu_temp_c),
            fmt_opt_f64(s.mem_temp_c),
            fmt_opt_u32(s.sm_clock_mhz),
            fmt_opt_u32(s.graphics_clock_mhz),
            fmt_opt_u32(s.mem_clock_mhz),
            fmt_opt_u32(s.max_sm_clock_mhz),
            fmt_opt_u32(s.max_mem_clock_mhz),
            fmt_opt_f64(s.power_draw_w),
            fmt_opt_f64(s.power_limit_w),
            fmt_opt_f64(s.soc_power_draw_w),
            fmt_opt_f64(s.total_on_device_power_w),
            fmt_opt_f64(s.gpu_util_pct),
            fmt_opt_f64(s.mem_util_pct),
            raw_cell,
            f_idle,
            f_app,
            f_sw_pwr,
            f_hw_slow,
            f_sync,
            f_sw_therm,
            f_hw_therm,
            f_hw_brake,
            f_disp,
            fmt_opt_f64(s.cpu_temp_mean_c),
            fmt_opt_f64(s.cpu_temp_max_c),
            fmt_opt_f64(s.cpu_freq_mean_mhz),
            fmt_opt_f64(s.cpu_freq_min_mhz),
            fmt_opt_f64(s.cpu_freq_max_mhz),
            fmt_opt_f64(s.cpu_util_mean_pct),
            fmt_opt_f64(s.cpu_util_min_pct),
            fmt_opt_f64(s.cpu_util_max_pct),
            fmt_opt_usize(s.cpu_busiest_core),
            fmt_opt_f64(s.cpu_ctxt_switches_per_s),
            fmt_opt_f64(s.cpu_iowait_pct),
            fmt_opt_f64(s.mem_used_mib),
            fmt_opt_f64(s.mem_available_mib),
            fmt_opt_f64(s.swap_used_mib),
            fmt_opt_u64(s.pgmajfault_delta),
            fmt_opt_u64(s.pgfault_delta),
            fmt_opt_f64(s.anon_hugepages_mib),
            fmt_opt_f64(s.shmem_hugepages_mib),
            fmt_opt_u64(s.hugepages_used_count),
            fmt_opt_f64(s.nvme_read_mib_s),
            fmt_opt_u64(s.nvme_queue_depth),
            fmt_opt_f64(s.nvme_temp_c),
            fmt_opt_u64(s.ecc_corrected_volatile_total),
            fmt_opt_u64(s.ecc_uncorrected_volatile_total),
            fmt_opt_u64(s.xid_error_count),
        )?;
    }
    Ok(())
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct HardwareErrorAudit {
    pub xid_source: String,
    #[serde(default)]
    pub xid_probe_accessible: Option<bool>,
    pub xid_pre_count: u64,
    pub xid_post_count: u64,
    pub xid_new_lines: Vec<String>,
    pub ecc_corrected_pre: Option<u64>,
    pub ecc_corrected_post: Option<u64>,
    pub ecc_uncorrected_pre: Option<u64>,
    pub ecc_uncorrected_post: Option<u64>,
}

#[derive(Debug, Clone)]
pub struct TelemetrySummaryInputs {
    pub interval_s: f64,
    pub aggregate_output_tok_s: f64,
    pub room_temp_c: Option<f64>,
    pub hw_errors: HardwareErrorAudit,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ThermalSummary {
    pub power_measurement_scope: String,
    #[serde(default)]
    pub power_selection_method: String,
    pub total_duration_s: f64,
    pub active_duration_s: f64,
    pub sample_count: usize,
    #[serde(default)]
    pub gpu_sample_count: usize,
    pub active_sample_count: usize,
    #[serde(default)]
    pub throttle_telemetry_status: String,
    #[serde(default)]
    pub throttle_parsed_samples: usize,
    #[serde(default)]
    pub throttle_not_supported_samples: usize,
    #[serde(default)]
    pub throttle_probe_failed_samples: usize,
    pub throttled_seconds_by_reason: BTreeMap<String, f64>,
    pub throttled_pct_active_by_reason: BTreeMap<String, f64>,
    pub gpu_temp_mean_c: Option<f64>,
    pub gpu_temp_peak_c: Option<f64>,
    pub mem_temp_mean_c: Option<f64>,
    pub mem_temp_peak_c: Option<f64>,
    pub cpu_temp_mean_c: Option<f64>,
    pub cpu_temp_peak_c: Option<f64>,
    #[serde(default)]
    pub cpu_temp_sensor_source: String,
    pub nvme_temp_mean_c: Option<f64>,
    pub nvme_temp_peak_c: Option<f64>,
    pub room_temp_c: Option<f64>,
    pub sm_clock_baseline_mhz: Option<f64>,
    pub sm_clock_mean_mhz: Option<f64>,
    pub sm_clock_min_mhz: Option<f64>,
    pub sm_clock_max_drop_mhz: Option<f64>,
    pub sm_clock_max_drop_pct: Option<f64>,
    pub mem_clock_mean_mhz: Option<f64>,
    pub mem_clock_min_mhz: Option<f64>,
    pub mem_clock_max_drop_mhz: Option<f64>,
    pub power_draw_mean_w: Option<f64>,
    pub power_draw_peak_w: Option<f64>,
    pub power_limit_w: Option<f64>,
    pub soc_power_draw_mean_w: Option<f64>,
    pub soc_power_draw_peak_w: Option<f64>,
    pub soc_power_sensor_names: Vec<String>,
    #[serde(default)]
    pub hwmon_power_sensors_mean_w: BTreeMap<String, f64>,
    pub total_on_device_power_mean_w: Option<f64>,
    pub total_on_device_power_peak_w: Option<f64>,
    pub aggregate_output_tok_s: f64,
    pub gpu_tokens_per_watt: Option<f64>,
    #[serde(default)]
    pub gpu_plus_soc_tokens_per_watt: Option<f64>,
    pub total_on_device_tokens_per_watt: Option<f64>,
    pub mem_used_mean_mib: Option<f64>,
    pub mem_used_peak_mib: Option<f64>,
    pub mem_available_min_mib: Option<f64>,
    pub swap_used_peak_mib: Option<f64>,
    pub pgmajfault_total: u64,
    pub pgfault_total: u64,
    pub anon_hugepages_peak_mib: Option<f64>,
    pub shmem_hugepages_peak_mib: Option<f64>,
    pub hugepages_used_peak_count: Option<u64>,
    pub nvme_read_mean_mib_s: Option<f64>,
    pub nvme_read_peak_mib_s: Option<f64>,
    pub nvme_queue_depth_peak: Option<u64>,
    pub cpu_util_mean_pct: Option<f64>,
    pub cpu_util_peak_pct: Option<f64>,
    pub cpu_busiest_core: Option<usize>,
    pub cpu_freq_mean_mhz: Option<f64>,
    pub cpu_freq_min_mhz: Option<f64>,
    pub cpu_freq_max_mhz: Option<f64>,
    pub cpu_ctxt_switches_mean_per_s: Option<f64>,
    pub cpu_iowait_mean_pct: Option<f64>,
    pub cpu_iowait_peak_pct: Option<f64>,
    pub xid_source: String,
    #[serde(default)]
    pub xid_probe_blind: bool,
    #[serde(default)]
    pub xid_status: String,
    pub xid_pre_count: u64,
    pub xid_post_count: u64,
    pub xid_new_count: u64,
    pub xid_new_lines: Vec<String>,
    pub ecc_corrected_pre: Option<u64>,
    pub ecc_corrected_post: Option<u64>,
    pub ecc_corrected_new: u64,
    pub ecc_uncorrected_pre: Option<u64>,
    pub ecc_uncorrected_post: Option<u64>,
    pub ecc_uncorrected_new: u64,
    pub run_valid: bool,
    pub invalid_reasons: Vec<String>,
    pub comparable: bool,
    pub not_comparable_reasons: Vec<String>,
}

fn mean_opt(vals: &[f64]) -> Option<f64> {
    if vals.is_empty() {
        None
    } else {
        Some(vals.iter().sum::<f64>() / vals.len() as f64)
    }
}

fn max_opt(vals: &[f64]) -> Option<f64> {
    vals.iter().copied().max_by(|a, b| a.total_cmp(b))
}

fn min_opt(vals: &[f64]) -> Option<f64> {
    vals.iter().copied().min_by(|a, b| a.total_cmp(b))
}

fn compute_sample_dts(samples: &[RichTelemetrySample], nominal_dt: f64) -> Vec<f64> {
    let n = samples.len();
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![nominal_dt];
    }
    let mut dts = Vec::with_capacity(n);
    for i in 0..(n - 1) {
        let delta = samples[i + 1].elapsed_s - samples[i].elapsed_s;
        dts.push(if delta.is_finite() && delta >= 0.0 {
            delta
        } else {
            0.0
        });
    }
    let last_delta = samples[n - 1].elapsed_s - samples[n - 2].elapsed_s;
    let tail_dt = if last_delta.is_finite() && last_delta > 0.0 {
        last_delta.min(nominal_dt * 2.0)
    } else {
        nominal_dt
    };
    dts.push(tail_dt);
    dts
}

/// Computes the per-run thermal, clock, throttling, unified-memory, NVMe, CPU, on-device power,
/// hardware-error invalidation, and fail-closed comparability summary using actual elapsed `dt`.
pub fn summarize_telemetry(
    samples: &[RichTelemetrySample],
    inputs: &TelemetrySummaryInputs,
) -> ThermalSummary {
    let nominal_dt = inputs.interval_s.max(0.05);
    let sample_dts = compute_sample_dts(samples, nominal_dt);
    let total_duration_s: f64 = sample_dts.iter().sum();

    let gpu_sample_count = samples
        .iter()
        .filter(|s| {
            s.gpu_temp_c.is_some()
                || s.sm_clock_mhz.is_some()
                || s.power_draw_w.is_some()
                || matches!(s.throttle_reading, ThrottleReading::Parsed(_))
        })
        .count();

    let mut throttle_parsed_samples = 0usize;
    let mut throttle_not_supported_samples = 0usize;
    let mut throttle_probe_failed_samples = 0usize;
    for s in samples {
        match s.throttle_reading {
            ThrottleReading::Parsed(_) => throttle_parsed_samples += 1,
            ThrottleReading::NotSupported => throttle_not_supported_samples += 1,
            ThrottleReading::ProbeFailed(_) => throttle_probe_failed_samples += 1,
        }
    }
    let throttle_telemetry_status = if samples.is_empty() || gpu_sample_count == 0 {
        "UNVERIFIED (no GPU telemetry samples)".to_string()
    } else if throttle_probe_failed_samples > 0 {
        format!(
            "PROBE_FAILED (parsed={throttle_parsed_samples}, failed={throttle_probe_failed_samples})"
        )
    } else if throttle_parsed_samples == 0 && throttle_not_supported_samples > 0 {
        "NOT_SUPPORTED".to_string()
    } else if throttle_parsed_samples > 0 {
        "VERIFIED".to_string()
    } else {
        "UNVERIFIED".to_string()
    };

    let active_flags: Vec<bool> = samples
        .iter()
        .map(|s| match &s.throttle_reading {
            ThrottleReading::Parsed(tr) => !tr.gpu_idle || s.gpu_util_pct.unwrap_or(0.0) > 5.0,
            ThrottleReading::NotSupported | ThrottleReading::ProbeFailed(_) => {
                s.gpu_util_pct.unwrap_or(0.0) > 5.0
            }
        })
        .collect();
    let active_sample_count = active_flags.iter().filter(|&&a| a).count();
    let active_duration_s: f64 = sample_dts
        .iter()
        .zip(active_flags.iter())
        .filter(|(_, a)| **a)
        .map(|(dt, _)| *dt)
        .sum();

    type ThrottlePred = fn(&ThrottleReasons) -> bool;
    let reason_keys: [(&str, ThrottlePred); 9] = [
        ("sw_thermal_slowdown", |t| t.sw_thermal_slowdown),
        ("hw_thermal_slowdown", |t| t.hw_thermal_slowdown),
        ("sw_power_cap", |t| t.sw_power_cap),
        ("hw_slowdown", |t| t.hw_slowdown),
        ("hw_power_brake_slowdown", |t| t.hw_power_brake_slowdown),
        ("sync_boost", |t| t.sync_boost),
        ("gpu_idle", |t| t.gpu_idle),
        ("applications_clocks_setting", |t| t.applications_clocks_setting),
        ("display_clock_setting", |t| t.display_clock_setting),
    ];

    let mut throttled_seconds_by_reason = BTreeMap::new();
    let mut throttled_pct_active_by_reason = BTreeMap::new();
    for (name, pred) in reason_keys {
        let secs: f64 = samples
            .iter()
            .zip(active_flags.iter())
            .zip(sample_dts.iter())
            .filter(|((s, is_active), _)| {
                let Some(tr) = s.throttle_reading.as_parsed() else {
                    return false;
                };
                if name == "gpu_idle" {
                    pred(tr)
                } else {
                    **is_active && pred(tr)
                }
            })
            .map(|(_, dt)| *dt)
            .sum();
        let pct = if name == "gpu_idle" {
            if total_duration_s > 0.0 {
                (secs / total_duration_s) * 100.0
            } else {
                0.0
            }
        } else if active_duration_s > 0.0 {
            (secs / active_duration_s) * 100.0
        } else {
            0.0
        };
        throttled_seconds_by_reason.insert(name.to_string(), secs);
        throttled_pct_active_by_reason.insert(name.to_string(), pct);
    }

    let gpu_temps: Vec<f64> = samples.iter().filter_map(|s| s.gpu_temp_c).collect();
    let mem_temps: Vec<f64> = samples.iter().filter_map(|s| s.mem_temp_c).collect();
    let cpu_mean_temps: Vec<f64> = samples.iter().filter_map(|s| s.cpu_temp_mean_c).collect();
    let cpu_max_temps: Vec<f64> = samples.iter().filter_map(|s| s.cpu_temp_max_c).collect();
    let cpu_temp_sensor_source = samples
        .iter()
        .map(|s| s.cpu_temp_sensor_source.as_str())
        .find(|src| !src.is_empty())
        .unwrap_or("unavailable")
        .to_string();
    let nvme_mean_temps: Vec<f64> = samples.iter().filter_map(|s| s.nvme_temp_mean_c).collect();
    let nvme_peak_temps: Vec<f64> = samples.iter().filter_map(|s| s.nvme_temp_c).collect();

    let active_sm_clocks: Vec<f64> = samples
        .iter()
        .zip(active_flags.iter())
        .filter(|(_, a)| **a)
        .filter_map(|(s, _)| s.sm_clock_mhz.map(|c| c as f64))
        .collect();
    let unthrottled_sm_clocks: Vec<f64> = samples
        .iter()
        .zip(active_flags.iter())
        .filter(|(s, a)| {
            if !**a {
                return false;
            }
            let Some(tr) = s.throttle_reading.as_parsed() else {
                return false;
            };
            !tr.sw_thermal_slowdown
                && !tr.hw_thermal_slowdown
                && !tr.sw_power_cap
                && !tr.hw_slowdown
                && !tr.hw_power_brake_slowdown
        })
        .filter_map(|(s, _)| s.sm_clock_mhz.map(|c| c as f64))
        .collect();
    let sm_clock_baseline_mhz = max_opt(&unthrottled_sm_clocks)
        .or_else(|| max_opt(&active_sm_clocks))
        .or_else(|| {
            samples
                .iter()
                .filter_map(|s| s.max_sm_clock_mhz.map(|c| c as f64))
                .next()
        });
    let sm_clock_mean_mhz = mean_opt(&active_sm_clocks);
    let sm_clock_min_mhz = min_opt(&active_sm_clocks);
    let sm_clock_max_drop_mhz = match (sm_clock_baseline_mhz, sm_clock_min_mhz) {
        (Some(base), Some(min_c)) => Some((base - min_c).max(0.0)),
        _ => None,
    };
    let sm_clock_max_drop_pct = match (sm_clock_baseline_mhz, sm_clock_max_drop_mhz) {
        (Some(base), Some(drop)) if base > 0.0 => Some((drop / base) * 100.0),
        _ => None,
    };

    let active_mem_clocks: Vec<f64> = samples
        .iter()
        .zip(active_flags.iter())
        .filter(|(_, a)| **a)
        .filter_map(|(s, _)| s.mem_clock_mhz.map(|c| c as f64))
        .collect();
    let mem_clock_baseline = max_opt(&active_mem_clocks);
    let mem_clock_mean_mhz = mean_opt(&active_mem_clocks);
    let mem_clock_min_mhz = min_opt(&active_mem_clocks);
    let mem_clock_max_drop_mhz = match (mem_clock_baseline, mem_clock_min_mhz) {
        (Some(base), Some(min_c)) => Some((base - min_c).max(0.0)),
        _ => None,
    };

    let gpu_power: Vec<f64> = samples.iter().filter_map(|s| s.power_draw_w).collect();
    let power_limit_w = samples.iter().filter_map(|s| s.power_limit_w).next();
    let soc_power: Vec<f64> = samples.iter().filter_map(|s| s.soc_power_draw_w).collect();
    let total_power: Vec<f64> = samples
        .iter()
        .filter_map(|s| s.total_on_device_power_w)
        .collect();
    let mut sensor_names = BTreeSet::new();
    let mut sensor_series: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    for s in samples {
        for (k, &v) in &s.soc_power_sensors {
            sensor_names.insert(k.clone());
            sensor_series.entry(k.clone()).or_default().push(v);
        }
    }
    let hwmon_power_sensors_mean_w: BTreeMap<String, f64> = sensor_series
        .into_iter()
        .filter_map(|(k, vals)| mean_opt(&vals).map(|m| (k, m)))
        .collect();
    let default_power_method = if !total_power.is_empty() && !soc_power.is_empty() {
        "gpu_plus_non_overlapping_soc_rails"
    } else if !gpu_power.is_empty() {
        "gpu_only"
    } else {
        "unavailable"
    };
    let power_selection_method = samples
        .iter()
        .map(|s| s.power_selection_method.as_str())
        .find(|m| !m.is_empty())
        .unwrap_or(default_power_method)
        .to_string();

    let power_draw_mean_w = mean_opt(&gpu_power);
    let power_draw_peak_w = max_opt(&gpu_power);
    let soc_power_draw_mean_w = mean_opt(&soc_power);
    let soc_power_draw_peak_w = max_opt(&soc_power);
    let total_on_device_power_mean_w = mean_opt(&total_power);
    let total_on_device_power_peak_w = max_opt(&total_power);

    let gpu_tokens_per_watt = power_draw_mean_w
        .filter(|&w| w > 1e-6)
        .map(|w| inputs.aggregate_output_tok_s / w);
    let total_on_device_tokens_per_watt = total_on_device_power_mean_w
        .filter(|&w| w > 1e-6)
        .map(|w| inputs.aggregate_output_tok_s / w);
    let gpu_plus_soc_tokens_per_watt = total_on_device_tokens_per_watt;

    // Unified memory
    let mem_used: Vec<f64> = samples.iter().filter_map(|s| s.mem_used_mib).collect();
    let mem_avail: Vec<f64> = samples.iter().filter_map(|s| s.mem_available_mib).collect();
    let swap_used: Vec<f64> = samples.iter().filter_map(|s| s.swap_used_mib).collect();
    let anon_hp: Vec<f64> = samples
        .iter()
        .filter_map(|s| s.anon_hugepages_mib)
        .collect();
    let shmem_hp: Vec<f64> = samples
        .iter()
        .filter_map(|s| s.shmem_hugepages_mib)
        .collect();
    let hp_used_peak = samples.iter().filter_map(|s| s.hugepages_used_count).max();
    let pgmajfault_total: u64 = samples
        .iter()
        .filter_map(|s| s.pgmajfault_delta)
        .sum();
    let pgfault_total: u64 = samples.iter().filter_map(|s| s.pgfault_delta).sum();

    // NVMe
    let nvme_reads: Vec<f64> = samples.iter().filter_map(|s| s.nvme_read_mib_s).collect();
    let nvme_qd_peak = samples.iter().filter_map(|s| s.nvme_queue_depth).max();

    // CPU
    let cpu_utils: Vec<f64> = samples.iter().filter_map(|s| s.cpu_util_mean_pct).collect();
    let cpu_util_peaks: Vec<f64> = samples.iter().filter_map(|s| s.cpu_util_max_pct).collect();
    let cpu_busiest_core = samples
        .iter()
        .filter_map(|s| Some((s.cpu_util_max_pct?, s.cpu_busiest_core?)))
        .max_by(|a, b| a.0.total_cmp(&b.0))
        .map(|(_, core)| core);
    let cpu_freq_means: Vec<f64> = samples.iter().filter_map(|s| s.cpu_freq_mean_mhz).collect();
    let cpu_freq_mins: Vec<f64> = samples.iter().filter_map(|s| s.cpu_freq_min_mhz).collect();
    let cpu_freq_maxs: Vec<f64> = samples.iter().filter_map(|s| s.cpu_freq_max_mhz).collect();
    let cpu_ctxts: Vec<f64> = samples
        .iter()
        .filter_map(|s| s.cpu_ctxt_switches_per_s)
        .collect();
    let cpu_iowaits: Vec<f64> = samples.iter().filter_map(|s| s.cpu_iowait_pct).collect();

    // Hardware errors (Xid & ECC): ANY new error marks run INVALID!
    let hw = &inputs.hw_errors;
    let xid_accessible = hw
        .xid_probe_accessible
        .unwrap_or_else(|| hw.xid_source == "dmesg" || hw.xid_source == "journalctl");
    let xid_probe_blind = hw.xid_source == "unavailable" || !xid_accessible;
    let xid_new_count = (hw.xid_new_lines.len() as u64)
        .max(hw.xid_post_count.saturating_sub(hw.xid_pre_count));
    let ecc_corrected_new = match (hw.ecc_corrected_pre, hw.ecc_corrected_post) {
        (Some(pre), Some(post)) => post.saturating_sub(pre),
        (None, Some(post)) => post,
        _ => 0,
    };
    let ecc_uncorrected_new = match (hw.ecc_uncorrected_pre, hw.ecc_uncorrected_post) {
        (Some(pre), Some(post)) => post.saturating_sub(pre),
        (None, Some(post)) => post,
        _ => 0,
    };
    let mut invalid_reasons = Vec::new();
    if xid_new_count > 0 {
        invalid_reasons.push(format!(
            "NVIDIA Xid hardware error occurred during run (new_count={xid_new_count})"
        ));
    }
    if ecc_corrected_new > 0 {
        invalid_reasons.push(format!(
            "GPU volatile corrected ECC error occurred during run (new_count={ecc_corrected_new})"
        ));
    }
    if ecc_uncorrected_new > 0 {
        invalid_reasons.push(format!(
            "GPU volatile uncorrected ECC error occurred during run (new_count={ecc_uncorrected_new})"
        ));
    }
    let run_valid = invalid_reasons.is_empty();

    let xid_status = if xid_new_count > 0 {
        format!("INVALID (xid_new={xid_new_count})")
    } else if xid_probe_blind {
        "UNVERIFIED (kernel log restricted)".to_string()
    } else {
        "CLEAN".to_string()
    };

    // Fail-closed comparability gate: zero GPU telemetry, blind Xid, unavailable/failed throttle,
    // active throttling, or hardware invalidity ALL set comparable = false!
    let mut not_comparable_reasons = Vec::new();
    if samples.is_empty() || gpu_sample_count == 0 {
        not_comparable_reasons.push("no GPU telemetry samples recorded".to_string());
    } else {
        if throttle_parsed_samples == 0 {
            not_comparable_reasons.push(format!(
                "GPU throttle telemetry unavailable ({throttle_telemetry_status})"
            ));
        } else if throttle_probe_failed_samples > 0 {
            not_comparable_reasons.push(format!(
                "GPU throttle probe failed on {throttle_probe_failed_samples}/{} samples",
                samples.len()
            ));
        }
    }
    if xid_probe_blind {
        not_comparable_reasons.push("Xid status UNVERIFIED (kernel log restricted)".to_string());
    }

    let hw_therm_s = *throttled_seconds_by_reason
        .get("hw_thermal_slowdown")
        .unwrap_or(&0.0);
    if hw_therm_s > 0.0 {
        not_comparable_reasons.push(format!(
            "hw_thermal_slowdown active for {hw_therm_s:.1} s (> 0 s limit)"
        ));
    }
    let hw_brake_s = *throttled_seconds_by_reason
        .get("hw_power_brake_slowdown")
        .unwrap_or(&0.0);
    if hw_brake_s > 0.0 {
        not_comparable_reasons.push(format!(
            "hw_power_brake_slowdown active for {hw_brake_s:.1} s (> 0 s limit)"
        ));
    }
    let sw_therm_pct = *throttled_pct_active_by_reason
        .get("sw_thermal_slowdown")
        .unwrap_or(&0.0);
    if sw_therm_pct > 2.0 {
        not_comparable_reasons.push(format!(
            "sw_thermal_slowdown active for {sw_therm_pct:.2}% of active time (> 2.0% limit)"
        ));
    }
    let hw_slow_pct = *throttled_pct_active_by_reason
        .get("hw_slowdown")
        .unwrap_or(&0.0);
    if hw_slow_pct > 2.0 {
        not_comparable_reasons.push(format!(
            "hw_slowdown active for {hw_slow_pct:.2}% of active time (> 2.0% limit)"
        ));
    }
    let sw_pwr_pct = *throttled_pct_active_by_reason
        .get("sw_power_cap")
        .unwrap_or(&0.0);
    let drop_pct = sm_clock_max_drop_pct.unwrap_or(0.0);
    if sw_pwr_pct > 5.0 && drop_pct >= 5.0 {
        not_comparable_reasons.push(format!(
            "sw_power_cap active for {sw_pwr_pct:.2}% of active time with {drop_pct:.2}% SM clock drop"
        ));
    }
    if !run_valid {
        not_comparable_reasons.push(format!(
            "run INVALID due to hardware error: {}",
            invalid_reasons.join("; ")
        ));
    }

    ThermalSummary {
        power_measurement_scope: ON_DEVICE_POWER_LABEL.to_string(),
        power_selection_method,
        total_duration_s,
        active_duration_s,
        sample_count: samples.len(),
        gpu_sample_count,
        active_sample_count,
        throttle_telemetry_status,
        throttle_parsed_samples,
        throttle_not_supported_samples,
        throttle_probe_failed_samples,
        throttled_seconds_by_reason,
        throttled_pct_active_by_reason,
        gpu_temp_mean_c: mean_opt(&gpu_temps),
        gpu_temp_peak_c: max_opt(&gpu_temps),
        mem_temp_mean_c: mean_opt(&mem_temps),
        mem_temp_peak_c: max_opt(&mem_temps),
        cpu_temp_mean_c: mean_opt(&cpu_mean_temps),
        cpu_temp_peak_c: max_opt(&cpu_max_temps),
        cpu_temp_sensor_source,
        nvme_temp_mean_c: mean_opt(&nvme_mean_temps),
        nvme_temp_peak_c: max_opt(&nvme_peak_temps),
        room_temp_c: inputs.room_temp_c,
        sm_clock_baseline_mhz,
        sm_clock_mean_mhz,
        sm_clock_min_mhz,
        sm_clock_max_drop_mhz,
        sm_clock_max_drop_pct,
        mem_clock_mean_mhz,
        mem_clock_min_mhz,
        mem_clock_max_drop_mhz,
        power_draw_mean_w,
        power_draw_peak_w,
        power_limit_w,
        soc_power_draw_mean_w,
        soc_power_draw_peak_w,
        soc_power_sensor_names: sensor_names.into_iter().collect(),
        hwmon_power_sensors_mean_w,
        total_on_device_power_mean_w,
        total_on_device_power_peak_w,
        aggregate_output_tok_s: inputs.aggregate_output_tok_s,
        gpu_tokens_per_watt,
        gpu_plus_soc_tokens_per_watt,
        total_on_device_tokens_per_watt,
        mem_used_mean_mib: mean_opt(&mem_used),
        mem_used_peak_mib: max_opt(&mem_used),
        mem_available_min_mib: min_opt(&mem_avail),
        swap_used_peak_mib: max_opt(&swap_used),
        pgmajfault_total,
        pgfault_total,
        anon_hugepages_peak_mib: max_opt(&anon_hp),
        shmem_hugepages_peak_mib: max_opt(&shmem_hp),
        hugepages_used_peak_count: hp_used_peak,
        nvme_read_mean_mib_s: mean_opt(&nvme_reads),
        nvme_read_peak_mib_s: max_opt(&nvme_reads),
        nvme_queue_depth_peak: nvme_qd_peak,
        cpu_util_mean_pct: mean_opt(&cpu_utils),
        cpu_util_peak_pct: max_opt(&cpu_util_peaks),
        cpu_busiest_core,
        cpu_freq_mean_mhz: mean_opt(&cpu_freq_means),
        cpu_freq_min_mhz: min_opt(&cpu_freq_mins),
        cpu_freq_max_mhz: max_opt(&cpu_freq_maxs),
        cpu_ctxt_switches_mean_per_s: mean_opt(&cpu_ctxts),
        cpu_iowait_mean_pct: mean_opt(&cpu_iowaits),
        cpu_iowait_peak_pct: max_opt(&cpu_iowaits),
        xid_source: hw.xid_source.clone(),
        xid_probe_blind,
        xid_status,
        xid_pre_count: hw.xid_pre_count,
        xid_post_count: hw.xid_post_count,
        xid_new_count,
        xid_new_lines: hw.xid_new_lines.clone(),
        ecc_corrected_pre: hw.ecc_corrected_pre,
        ecc_corrected_post: hw.ecc_corrected_post,
        ecc_corrected_new,
        ecc_uncorrected_pre: hw.ecc_uncorrected_pre,
        ecc_uncorrected_post: hw.ecc_uncorrected_post,
        ecc_uncorrected_new,
        run_valid,
        invalid_reasons,
        comparable: not_comparable_reasons.is_empty(),
        not_comparable_reasons,
    }
}

struct SamplerState {
    run_start: Instant,
    prev_tick: Instant,
    prev_vmstat: VmstatSnapshot,
    prev_cpu: CpuStatSnapshot,
    prev_nvme: Option<NvmeStatSnapshot>,
    use_legacy_smi_query: Option<bool>,
    nvml: Option<NvmlProbe>,
}

/// Collects one periodic 1 s telemetry sample. NEVER spawns `dmesg`/`journalctl` during active measurement!
fn collect_one_rich_sample(state: &mut SamplerState) -> RichTelemetrySample {
    let now = Instant::now();
    let elapsed_s = now.duration_since(state.run_start).as_secs_f64();
    let delta_s = now.duration_since(state.prev_tick).as_secs_f64().max(1e-3);
    state.prev_tick = now;

    let timestamp_unix_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64;

    let smi_res = query_nvidia_smi_telemetry(&mut state.use_legacy_smi_query);
    let smi = smi_res.as_ref().ok();
    let throttle_reading = match &smi_res {
        Ok(s) => s.throttle_reading.clone(),
        Err(err) => ThrottleReading::ProbeFailed(err.clone()),
    };
    let nvml_snap = state.nvml.as_ref().map(|p| p.sample());

    let mem = read_proc_meminfo_snapshot();
    let vm = read_proc_vmstat();
    let pgfault_delta = match (vm.pgfault, state.prev_vmstat.pgfault) {
        (Some(c), Some(p)) => Some(c.saturating_sub(p)),
        _ => None,
    };
    let pgmajfault_delta = match (vm.pgmajfault, state.prev_vmstat.pgmajfault) {
        (Some(c), Some(p)) => Some(c.saturating_sub(p)),
        _ => None,
    };
    state.prev_vmstat = vm;

    let cpu_now = read_cpu_stat_snapshot();
    let cpu_delta = cpu_now.delta_since(&state.prev_cpu, delta_s);
    state.prev_cpu = cpu_now;

    let (cpu_temp_mean_c, cpu_temp_max_c, cpu_temp_sensor_source) = read_cpu_temps_c();
    let cpu_per_core_freq_mhz = read_cpu_per_core_freqs_mhz();
    let cpu_freq_mean_mhz = mean_opt(&cpu_per_core_freq_mhz);
    let cpu_freq_min_mhz = min_opt(&cpu_per_core_freq_mhz);
    let cpu_freq_max_mhz = max_opt(&cpu_per_core_freq_mhz);

    let nvme_now = read_nvme_stats_aggregate();
    let nvme_read_mib_s = match (&nvme_now, &state.prev_nvme) {
        (Some(c), Some(p)) => {
            let delta_sectors = c.sectors_read.saturating_sub(p.sectors_read);
            Some(((delta_sectors as f64) * 512.0) / (1024.0 * 1024.0) / delta_s)
        }
        _ => None,
    };
    let nvme_queue_depth = nvme_now.as_ref().map(|n| n.in_flight);
    state.prev_nvme = nvme_now;
    let (nvme_temp_c, nvme_temp_mean_c) = read_nvme_temps_c();

    let raw_hwmon_sensors = read_soc_hwmon_power_sensors();
    let gpu_power_w = smi
        .and_then(|s| s.power_draw_w)
        .or_else(|| nvml_snap.as_ref().and_then(|n| n.power_mw).map(|mw| mw as f64 / 1000.0));
    let pwr = aggregate_on_device_power(gpu_power_w, &raw_hwmon_sensors);

    let gpu_temp_c = smi
        .and_then(|s| s.gpu_temp_c)
        .or_else(|| nvml_snap.as_ref().and_then(|n| n.temp_c).map(|t| t as f64));
    let sm_clock_mhz = smi
        .and_then(|s| s.sm_clock_mhz)
        .or_else(|| nvml_snap.as_ref().and_then(|n| n.sm_clock_mhz));

    RichTelemetrySample {
        timestamp_unix_ms,
        elapsed_s,
        gpu_temp_c,
        mem_temp_c: smi.and_then(|s| s.mem_temp_c),
        sm_clock_mhz,
        graphics_clock_mhz: smi.and_then(|s| s.graphics_clock_mhz),
        mem_clock_mhz: smi.and_then(|s| s.mem_clock_mhz),
        max_sm_clock_mhz: smi.and_then(|s| s.max_sm_clock_mhz),
        max_mem_clock_mhz: smi.and_then(|s| s.max_mem_clock_mhz),
        power_draw_w: pwr.gpu_power_w,
        power_limit_w: smi.and_then(|s| s.power_limit_w),
        soc_power_draw_w: pwr.soc_non_overlapping_power_w,
        soc_power_sensors: pwr.hwmon_power_sensors,
        total_on_device_power_w: pwr.total_on_device_power_w,
        power_selection_method: pwr.selection_method,
        gpu_util_pct: smi.and_then(|s| s.gpu_util_pct),
        mem_util_pct: smi.and_then(|s| s.mem_util_pct),
        throttle_reading,
        cpu_temp_mean_c,
        cpu_temp_max_c,
        cpu_temp_sensor_source,
        cpu_freq_mean_mhz,
        cpu_freq_min_mhz,
        cpu_freq_max_mhz,
        cpu_per_core_freq_mhz,
        cpu_per_core_util_pct: cpu_delta.per_core_util_pct,
        cpu_util_mean_pct: cpu_delta.util_mean_pct,
        cpu_util_min_pct: cpu_delta.util_min_pct,
        cpu_util_max_pct: cpu_delta.util_max_pct,
        cpu_busiest_core: cpu_delta.busiest_core,
        cpu_ctxt_switches_per_s: cpu_delta.ctxt_switches_per_s,
        cpu_iowait_pct: cpu_delta.iowait_pct,
        mem_used_mib: mem.mem_used_mib,
        mem_available_mib: mem.mem_available_mib,
        swap_used_mib: mem.swap_used_mib,
        pgmajfault_delta,
        pgfault_delta,
        anon_hugepages_mib: mem.anon_hugepages_mib,
        shmem_hugepages_mib: mem.shmem_hugepages_mib,
        hugepages_used_count: mem.hugepages_used_count,
        nvme_read_mib_s,
        nvme_queue_depth,
        nvme_temp_c,
        nvme_temp_mean_c,
        ecc_corrected_volatile_total: smi.and_then(|s| s.ecc_corrected_volatile_total),
        ecc_uncorrected_volatile_total: smi.and_then(|s| s.ecc_uncorrected_volatile_total),
        xid_error_count: None,
        nvml_energy_mj: nvml_snap.and_then(|n| n.total_energy_mj),
        ecu_snapshot: None,
    }
}

/// Separate ECU showcase snapshot record (kept out of the periodic 1 s thermal/throttle series
/// so out-of-order ECU polls never corrupt throttle interval dt calculations).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EcuTelemetryEvent {
    pub timestamp_unix_ms: u64,
    pub elapsed_s: f64,
    pub mem_available_mib: Option<f64>,
    pub ecu_snapshot: serde_json::Value,
}

/// Background 1 s (configurable) telemetry collector running off the Tokio reactor via `spawn_blocking`
/// so periodic probes never induce client-side scheduling lag.
/// Scans kernel Xid logs strictly ONCE before the run and ONCE after the run (zero 1 s `dmesg` spawns).
pub struct TelemetryMonitor {
    interval_ms: u64,
    stop: Arc<AtomicBool>,
    samples: Arc<Mutex<Vec<RichTelemetrySample>>>,
    ecu_events: Arc<Mutex<Vec<EcuTelemetryEvent>>>,
    pre_xid: XidProbeResult,
    pre_ecc_corrected: Option<u64>,
    pre_ecc_uncorrected: Option<u64>,
    handle: JoinHandle<()>,
}

impl TelemetryMonitor {
    pub async fn start(run_start: Instant, interval_ms: u64) -> Self {
        let clamped_ms = interval_ms.max(200);
        let (pre_xid, (pre_ecc_corrected, pre_ecc_uncorrected)) =
            tokio::task::spawn_blocking(|| (probe_xid_errors(), query_ecc_volatile_counts()))
                .await
                .unwrap_or_else(|_| (XidProbeResult::default(), (None, None)));

        let stop = Arc::new(AtomicBool::new(false));
        let samples = Arc::new(Mutex::new(Vec::with_capacity(256)));
        let ecu_events = Arc::new(Mutex::new(Vec::new()));
        let stop_c = Arc::clone(&stop);
        let samples_c = Arc::clone(&samples);

        let handle = tokio::spawn(async move {
            let state = Arc::new(Mutex::new(SamplerState {
                run_start,
                prev_tick: Instant::now(),
                prev_vmstat: read_proc_vmstat(),
                prev_cpu: read_cpu_stat_snapshot(),
                prev_nvme: read_nvme_stats_aggregate(),
                use_legacy_smi_query: None,
                nvml: NvmlProbe::try_open(0),
            }));

            let mut ticker = tokio::time::interval(Duration::from_millis(clamped_ms));
            ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

            loop {
                ticker.tick().await;
                if stop_c.load(Ordering::Relaxed) {
                    break;
                }
                let st_c = Arc::clone(&state);
                if let Ok(sample) = tokio::task::spawn_blocking(move || {
                    let mut guard = st_c.lock().expect("sampler state lock");
                    collect_one_rich_sample(&mut guard)
                })
                .await
                    && let Ok(mut guard) = samples_c.lock()
                {
                    guard.push(sample);
                }
            }
        });

        Self {
            interval_ms: clamped_ms,
            stop,
            samples,
            ecu_events,
            pre_xid,
            pre_ecc_corrected,
            pre_ecc_uncorrected,
            handle,
        }
    }

    /// Records an ECU telemetry snapshot (S1..S5 only) off the Tokio async runtime into a dedicated
    /// event buffer WITHOUT injecting out-of-order 1 ms delta samples into throttle calculations.
    pub async fn record_ecu_snapshot(&self, run_start: Instant, ecu_snapshot: serde_json::Value) {
        let ecu_buf = Arc::clone(&self.ecu_events);
        let _ = tokio::task::spawn_blocking(move || {
            let timestamp_unix_ms = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_millis() as u64;
            let elapsed_s = run_start.elapsed().as_secs_f64();
            let mem_available_mib = read_mem_available_mib();
            if let Ok(mut guard) = ecu_buf.lock() {
                guard.push(EcuTelemetryEvent {
                    timestamp_unix_ms,
                    elapsed_s,
                    mem_available_mib,
                    ecu_snapshot,
                });
            }
        })
        .await;
    }

    pub async fn stop_and_summarize(
        self,
        aggregate_output_tok_s: f64,
        room_temp_c: Option<f64>,
    ) -> (Vec<RichTelemetrySample>, Vec<EcuTelemetryEvent>, ThermalSummary) {
        self.stop.store(true, Ordering::Relaxed);
        let _ = self.handle.await;

        let post_xid = tokio::task::spawn_blocking(probe_xid_errors)
            .await
            .unwrap_or_else(|_| XidProbeResult {
                source: "unavailable".to_string(),
                accessible: false,
                total_kernel_lines: 0,
                lines: Vec::new(),
                error: Some("post-run Xid probe task panicked".to_string()),
            });
        let (post_ecc_corr, post_ecc_uncorr) =
            tokio::task::spawn_blocking(query_ecc_volatile_counts)
                .await
                .unwrap_or((None, None));

        let xid_pre_count = self.pre_xid.lines.len() as u64;
        let xid_post_count = post_xid.lines.len() as u64;
        let xid_new_lines = diff_xid_lines(&self.pre_xid.lines, &post_xid.lines);
        let xid_probe_accessible = self.pre_xid.accessible && post_xid.accessible;
        let xid_source = if post_xid.accessible {
            post_xid.source
        } else if self.pre_xid.accessible {
            self.pre_xid.source
        } else {
            "unavailable".to_string()
        };

        let collected = self
            .samples
            .lock()
            .map(|v| v.clone())
            .unwrap_or_default();
        let ecu_events = self
            .ecu_events
            .lock()
            .map(|v| v.clone())
            .unwrap_or_default();

        let summary = summarize_telemetry(
            &collected,
            &TelemetrySummaryInputs {
                interval_s: (self.interval_ms as f64) / 1000.0,
                aggregate_output_tok_s,
                room_temp_c,
                hw_errors: HardwareErrorAudit {
                    xid_source,
                    xid_probe_accessible: Some(xid_probe_accessible),
                    xid_pre_count,
                    xid_post_count,
                    xid_new_lines,
                    ecc_corrected_pre: self.pre_ecc_corrected,
                    ecc_corrected_post: post_ecc_corr,
                    ecc_uncorrected_pre: self.pre_ecc_uncorrected,
                    ecc_uncorrected_post: post_ecc_uncorr,
                },
            },
        );
        (collected, ecu_events, summary)
    }
}

/// Sampled profiler subset metrics (`ncu` CSV ingestion; NOT collected on every run).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProfileSubsetMetrics {
    pub source_tool: String,
    pub sampled_subset_note: String,
    pub kernels_sampled: usize,
    pub dram_throughput_pct_peak_mean: Option<f64>,
    pub dram_throughput_pct_peak_max: Option<f64>,
    pub l2_sector_hit_rate_pct_mean: Option<f64>,
    pub sm_throughput_pct_peak_mean: Option<f64>,
    pub sm_throughput_pct_peak_max: Option<f64>,
}

fn split_csv_line(line: &str) -> Vec<String> {
    let mut fields = Vec::new();
    let mut cur = String::new();
    let mut in_quotes = false;
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '"' => {
                if in_quotes && chars.peek() == Some(&'"') {
                    chars.next();
                    cur.push('"');
                } else {
                    in_quotes = !in_quotes;
                }
            }
            ',' if !in_quotes => {
                fields.push(cur.trim().to_string());
                cur.clear();
            }
            _ => cur.push(c),
        }
    }
    fields.push(cur.trim().to_string());
    fields
}

fn parse_ncu_number(raw: &str) -> Option<f64> {
    let cleaned = raw
        .trim()
        .trim_end_matches('%')
        .replace(',', "");
    cleaned.parse::<f64>().ok()
}

/// Parses `ncu --csv` output (both long format with `Metric Name`/`Metric Value` columns and
/// wide format with metric names as headers) into `ProfileSubsetMetrics`.
pub fn parse_ncu_csv(csv_content: &str) -> Result<ProfileSubsetMetrics> {
    let mut lines = csv_content.lines().map(str::trim).filter(|l| {
        !l.is_empty()
            && !l.starts_with("==PROF==")
            && !l.starts_with("==ERROR==")
            && !l.starts_with("==WARNING==")
            && !l.starts_with("==INFO==")
    });
    let Some(header_line) = lines.next() else {
        bail!("ncu CSV is empty");
    };
    let headers = split_csv_line(header_line);

    let mut dram_vals = Vec::new();
    let mut l2_vals = Vec::new();
    let mut sm_vals = Vec::new();
    let mut kernel_ids = std::collections::BTreeSet::new();

    let metric_name_col = headers
        .iter()
        .position(|h| h.eq_ignore_ascii_case("Metric Name"));
    let metric_val_col = headers
        .iter()
        .position(|h| h.eq_ignore_ascii_case("Metric Value"));
    let id_col = headers.iter().position(|h| h.eq_ignore_ascii_case("ID"));

    if let (Some(name_i), Some(val_i)) = (metric_name_col, metric_val_col) {
        for (row_idx, line) in lines.enumerate() {
            let cols = split_csv_line(line);
            if cols.len() <= name_i.max(val_i) {
                continue;
            }
            let metric = cols[name_i].trim();
            let Some(val) = parse_ncu_number(&cols[val_i]) else {
                continue;
            };
            let kid = id_col
                .and_then(|i| cols.get(i).cloned())
                .unwrap_or_else(|| row_idx.to_string());
            match metric {
                "dram__throughput.avg.pct_of_peak_sustained_elapsed" => {
                    dram_vals.push(val);
                    kernel_ids.insert(kid);
                }
                "lts__t_sector_hit_rate.pct" => {
                    l2_vals.push(val);
                    kernel_ids.insert(kid);
                }
                "sm__throughput.avg.pct_of_peak_sustained_elapsed" => {
                    sm_vals.push(val);
                    kernel_ids.insert(kid);
                }
                _ => {}
            }
        }
    } else {
        // Wide CSV format where metric names are headers
        let dram_col = headers
            .iter()
            .position(|h| h == "dram__throughput.avg.pct_of_peak_sustained_elapsed");
        let l2_col = headers
            .iter()
            .position(|h| h == "lts__t_sector_hit_rate.pct");
        let sm_col = headers
            .iter()
            .position(|h| h == "sm__throughput.avg.pct_of_peak_sustained_elapsed");

        for (row_idx, line) in lines.enumerate() {
            let cols = split_csv_line(line);
            let mut matched = false;
            if let Some(i) = dram_col
                && let Some(v) = cols.get(i).and_then(|s| parse_ncu_number(s))
            {
                dram_vals.push(v);
                matched = true;
            }
            if let Some(i) = l2_col
                && let Some(v) = cols.get(i).and_then(|s| parse_ncu_number(s))
            {
                l2_vals.push(v);
                matched = true;
            }
            if let Some(i) = sm_col
                && let Some(v) = cols.get(i).and_then(|s| parse_ncu_number(s))
            {
                sm_vals.push(v);
                matched = true;
            }
            if matched {
                kernel_ids.insert(row_idx.to_string());
            }
        }
    }

    if dram_vals.is_empty() && l2_vals.is_empty() && sm_vals.is_empty() {
        bail!(
            "no recognized ncu metrics found in CSV (expected dram__throughput.avg.pct_of_peak_sustained_elapsed, lts__t_sector_hit_rate.pct, or sm__throughput.avg.pct_of_peak_sustained_elapsed)"
        );
    }

    Ok(ProfileSubsetMetrics {
        source_tool: "ncu".to_string(),
        sampled_subset_note: "Sampled profiler subset only (NOT collected on every run)".to_string(),
        kernels_sampled: kernel_ids.len(),
        dram_throughput_pct_peak_mean: mean_opt(&dram_vals),
        dram_throughput_pct_peak_max: max_opt(&dram_vals),
        l2_sector_hit_rate_pct_mean: mean_opt(&l2_vals),
        sm_throughput_pct_peak_mean: mean_opt(&sm_vals),
        sm_throughput_pct_peak_max: max_opt(&sm_vals),
    })
}
