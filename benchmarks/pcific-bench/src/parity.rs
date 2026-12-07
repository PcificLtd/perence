use crate::config::{
    default_category_templates, parse_reasoning_effort_override, profile_concurrency_levels,
    profile_context_lengths, Profile,
};
use crate::telemetry::{redact_string, run_command_with_timeout, DEFAULT_SUBPROCESS_TIMEOUT};
use crate::workloads::generate_corpus_manifest;
use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

pub const DEFAULT_MEM_AVAILABLE_REL_TOL: f64 = 0.05;
pub const DEFAULT_MAX_TEMP_DELTA_C: f64 = 3.0;
pub const DEFAULT_IDLE_BASELINE_SECS: u64 = 10;
pub const DEFAULT_MAX_PARITY_AGE_SECS: u64 = 1800;
pub const SINGLE_HOST_PARITY_STATUS: &str = "SINGLE_HOST_ONLY (not cross-host verified)";

/// Explicit three-state parity field value so genuine hardware non-support (`[N/A]` / `[Not Supported]`
/// on a working query) is never conflated with a failed/timed-out probe or missing tool.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "state", content = "value", rename_all = "snake_case")]
pub enum FieldValue<T> {
    Present(T),
    NotSupportedByHardware,
    ProbeFailed(String),
}

impl<T> FieldValue<T> {
    pub fn as_present(&self) -> Option<&T> {
        match self {
            Self::Present(v) => Some(v),
            Self::NotSupportedByHardware | Self::ProbeFailed(_) => None,
        }
    }

    pub fn is_present(&self) -> bool {
        matches!(self, Self::Present(_))
    }

    pub fn is_not_supported(&self) -> bool {
        matches!(self, Self::NotSupportedByHardware)
    }

    pub fn is_probe_failed(&self) -> bool {
        matches!(self, Self::ProbeFailed(_))
    }
}

fn format_field_val<T: std::fmt::Debug>(v: &FieldValue<T>) -> String {
    match v {
        FieldValue::Present(inner) => format!("{inner:?}"),
        FieldValue::NotSupportedByHardware => "NotSupportedByHardware".to_string(),
        FieldValue::ProbeFailed(err) => format!("ProbeFailed({err})"),
    }
}

fn is_unspecified_str(s: &str) -> bool {
    let t = s.trim();
    t.is_empty() || t.eq_ignore_ascii_case("unspecified")
}

fn is_hw_not_supported_token(trimmed: &str) -> bool {
    trimmed.eq_ignore_ascii_case("n/a")
        || trimmed.eq_ignore_ascii_case("[n/a]")
        || trimmed.eq_ignore_ascii_case("[not supported]")
        || trimmed.eq_ignore_ascii_case("not supported")
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct MeminfoSnapshot {
    pub mem_total_mib: Option<f64>,
    pub mem_available_mib: Option<f64>,
    pub mem_used_mib: Option<f64>,
    pub swap_total_mib: Option<f64>,
    pub swap_free_mib: Option<f64>,
    pub swap_used_mib: Option<f64>,
    pub hugepages_total: Option<u64>,
    pub hugepages_free: Option<u64>,
    pub hugepages_used_count: Option<u64>,
    pub hugepages_size_kb: Option<u64>,
    pub anon_hugepages_mib: Option<f64>,
    pub shmem_hugepages_mib: Option<f64>,
}

/// Parses Linux `/proc/meminfo` into unified memory, swap, and hugepage fields.
pub fn parse_proc_meminfo(content: &str) -> MeminfoSnapshot {
    let mut mem_total_kb: Option<f64> = None;
    let mut mem_avail_kb: Option<f64> = None;
    let mut swap_total_kb: Option<f64> = None;
    let mut swap_free_kb: Option<f64> = None;
    let mut hugepages_total: Option<u64> = None;
    let mut hugepages_free: Option<u64> = None;
    let mut hugepages_size_kb: Option<u64> = None;
    let mut anon_huge_kb: Option<f64> = None;
    let mut shmem_huge_kb: Option<f64> = None;

    for line in content.lines() {
        let Some((key, rest)) = line.split_once(':') else {
            continue;
        };
        let first_val = rest.split_whitespace().next();
        match key.trim() {
            "MemTotal" => mem_total_kb = first_val.and_then(|v| v.parse::<f64>().ok()),
            "MemAvailable" => mem_avail_kb = first_val.and_then(|v| v.parse::<f64>().ok()),
            "SwapTotal" => swap_total_kb = first_val.and_then(|v| v.parse::<f64>().ok()),
            "SwapFree" => swap_free_kb = first_val.and_then(|v| v.parse::<f64>().ok()),
            "HugePages_Total" => hugepages_total = first_val.and_then(|v| v.parse::<u64>().ok()),
            "HugePages_Free" => hugepages_free = first_val.and_then(|v| v.parse::<u64>().ok()),
            "Hugepagesize" => hugepages_size_kb = first_val.and_then(|v| v.parse::<u64>().ok()),
            "AnonHugePages" => anon_huge_kb = first_val.and_then(|v| v.parse::<f64>().ok()),
            "ShmemHugePages" => shmem_huge_kb = first_val.and_then(|v| v.parse::<f64>().ok()),
            _ => {}
        }
    }

    let mem_total_mib = mem_total_kb.map(|v| v / 1024.0);
    let mem_available_mib = mem_avail_kb.map(|v| v / 1024.0);
    let mem_used_mib = match (mem_total_mib, mem_available_mib) {
        (Some(tot), Some(avail)) => Some((tot - avail).max(0.0)),
        _ => None,
    };
    let swap_total_mib = swap_total_kb.map(|v| v / 1024.0);
    let swap_free_mib = swap_free_kb.map(|v| v / 1024.0);
    let swap_used_mib = match (swap_total_mib, swap_free_mib) {
        (Some(tot), Some(free)) => Some((tot - free).max(0.0)),
        _ => None,
    };
    let hugepages_used_count = match (hugepages_total, hugepages_free) {
        (Some(tot), Some(free)) => Some(tot.saturating_sub(free)),
        _ => None,
    };

    MeminfoSnapshot {
        mem_total_mib,
        mem_available_mib,
        mem_used_mib,
        swap_total_mib,
        swap_free_mib,
        swap_used_mib,
        hugepages_total,
        hugepages_free,
        hugepages_used_count,
        hugepages_size_kb,
        anon_hugepages_mib: anon_huge_kb.map(|v| v / 1024.0),
        shmem_hugepages_mib: shmem_huge_kb.map(|v| v / 1024.0),
    }
}

pub fn read_proc_meminfo_snapshot() -> MeminfoSnapshot {
    fs::read_to_string("/proc/meminfo")
        .map(|s| parse_proc_meminfo(&s))
        .unwrap_or_default()
}

fn read_proc_meminfo_result() -> std::result::Result<MeminfoSnapshot, String> {
    fs::read_to_string("/proc/meminfo")
        .map(|s| parse_proc_meminfo(&s))
        .map_err(|e| format!("failed to read /proc/meminfo: {e}"))
}

/// Extracts the active bracketed option (e.g. `"madvise"`) from Linux sysfs THP strings like `"always [madvise] never"`.
pub fn parse_thp_bracketed_setting(content: &str) -> Option<String> {
    let start = content.find('[')?;
    let rest = &content[start + 1..];
    let end = rest.find(']')?;
    let val = rest[..end].trim();
    if val.is_empty() {
        None
    } else {
        Some(val.to_string())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NvidiaHostFields {
    pub nvidia_driver_version: FieldValue<String>,
    pub gpu_name: FieldValue<String>,
    pub vbios_version: FieldValue<String>,
    pub gpu_clocks_max_sm_mhz: FieldValue<u32>,
    pub gpu_clocks_max_mem_mhz: FieldValue<u32>,
    pub gpu_app_clocks_sm_mhz: FieldValue<u32>,
    pub gpu_app_clocks_mem_mhz: FieldValue<u32>,
    pub power_limit_w: FieldValue<f64>,
    pub power_default_limit_w: FieldValue<f64>,
    pub power_min_limit_w: FieldValue<f64>,
    pub power_max_limit_w: FieldValue<f64>,
    pub persistence_mode: FieldValue<String>,
    pub ecc_mode_current: FieldValue<String>,
    pub ecc_mode_pending: FieldValue<String>,
}

impl NvidiaHostFields {
    pub fn all_probe_failed(reason: &str) -> Self {
        let err = reason.to_string();
        Self {
            nvidia_driver_version: FieldValue::ProbeFailed(err.clone()),
            gpu_name: FieldValue::ProbeFailed(err.clone()),
            vbios_version: FieldValue::ProbeFailed(err.clone()),
            gpu_clocks_max_sm_mhz: FieldValue::ProbeFailed(err.clone()),
            gpu_clocks_max_mem_mhz: FieldValue::ProbeFailed(err.clone()),
            gpu_app_clocks_sm_mhz: FieldValue::ProbeFailed(err.clone()),
            gpu_app_clocks_mem_mhz: FieldValue::ProbeFailed(err.clone()),
            power_limit_w: FieldValue::ProbeFailed(err.clone()),
            power_default_limit_w: FieldValue::ProbeFailed(err.clone()),
            power_min_limit_w: FieldValue::ProbeFailed(err.clone()),
            power_max_limit_w: FieldValue::ProbeFailed(err.clone()),
            persistence_mode: FieldValue::ProbeFailed(err.clone()),
            ecc_mode_current: FieldValue::ProbeFailed(err.clone()),
            ecc_mode_pending: FieldValue::ProbeFailed(err),
        }
    }
}

fn parse_smi_string_field(cell: &str) -> FieldValue<String> {
    let trimmed = cell.trim();
    if trimmed.is_empty() {
        FieldValue::ProbeFailed("empty nvidia-smi cell".to_string())
    } else if is_hw_not_supported_token(trimmed) {
        FieldValue::NotSupportedByHardware
    } else {
        FieldValue::Present(redact_string(trimmed))
    }
}

fn parse_smi_u32_field(cell: &str) -> FieldValue<u32> {
    let trimmed = cell.trim();
    if trimmed.is_empty() {
        return FieldValue::ProbeFailed("empty nvidia-smi u32 cell".to_string());
    }
    if is_hw_not_supported_token(trimmed) {
        return FieldValue::NotSupportedByHardware;
    }
    let Some(num) = trimmed.split_whitespace().next() else {
        return FieldValue::ProbeFailed("empty nvidia-smi u32 token".to_string());
    };
    if let Ok(v) = num.parse::<u32>() {
        FieldValue::Present(v)
    } else if let Ok(f) = num.parse::<f64>()
        && f.is_finite()
        && f >= 0.0
    {
        FieldValue::Present(f.round() as u32)
    } else {
        FieldValue::ProbeFailed(format!("unparseable u32 cell: {}", redact_string(trimmed)))
    }
}

fn parse_smi_f64_field(cell: &str) -> FieldValue<f64> {
    let trimmed = cell.trim();
    if trimmed.is_empty() {
        return FieldValue::ProbeFailed("empty nvidia-smi f64 cell".to_string());
    }
    if is_hw_not_supported_token(trimmed) {
        return FieldValue::NotSupportedByHardware;
    }
    let Some(num) = trimmed.split_whitespace().next() else {
        return FieldValue::ProbeFailed("empty nvidia-smi f64 token".to_string());
    };
    match num.parse::<f64>() {
        Ok(v) if v.is_finite() => FieldValue::Present(v),
        _ => FieldValue::ProbeFailed(format!("unparseable f64 cell: {}", redact_string(trimmed))),
    }
}

/// Parses a single `nvidia-smi --query-gpu=... --format=csv,noheader` row with 14 host fields:
/// `driver_version,name,vbios_version,clocks.max.sm,clocks.max.memory,clocks.applications.graphics,clocks.applications.memory,power.limit,power.default_limit,power.min_limit,power.max_limit,persistence_mode,ecc.mode.current,ecc.mode.pending`
pub fn parse_nvidia_smi_host_csv(csv_line: &str) -> std::result::Result<NvidiaHostFields, String> {
    let Some(line) = csv_line.lines().find(|l| !l.trim().is_empty()) else {
        return Err("nvidia-smi host query returned empty output".to_string());
    };
    let cols: Vec<&str> = line.split(',').collect();
    if cols.len() < 14 {
        return Err(format!(
            "nvidia-smi host query returned {} columns (expected 14)",
            cols.len()
        ));
    }
    Ok(NvidiaHostFields {
        nvidia_driver_version: parse_smi_string_field(cols[0]),
        gpu_name: parse_smi_string_field(cols[1]),
        vbios_version: parse_smi_string_field(cols[2]),
        gpu_clocks_max_sm_mhz: parse_smi_u32_field(cols[3]),
        gpu_clocks_max_mem_mhz: parse_smi_u32_field(cols[4]),
        gpu_app_clocks_sm_mhz: parse_smi_u32_field(cols[5]),
        gpu_app_clocks_mem_mhz: parse_smi_u32_field(cols[6]),
        power_limit_w: parse_smi_f64_field(cols[7]),
        power_default_limit_w: parse_smi_f64_field(cols[8]),
        power_min_limit_w: parse_smi_f64_field(cols[9]),
        power_max_limit_w: parse_smi_f64_field(cols[10]),
        persistence_mode: parse_smi_string_field(cols[11]),
        ecc_mode_current: parse_smi_string_field(cols[12]),
        ecc_mode_pending: parse_smi_string_field(cols[13]),
    })
}

/// Parses `CUDA Version: X.Y` from `nvidia-smi` banner output.
pub fn parse_nvidia_smi_cuda_version(smi_banner: &str) -> Option<String> {
    let marker = "CUDA Version:";
    let idx = smi_banner.find(marker)?;
    let rest = &smi_banner[idx + marker.len()..];
    let ver = rest
        .split(|c: char| c.is_whitespace() || c == '|')
        .find(|s| !s.is_empty())?;
    let clean = ver.trim();
    if clean.is_empty() || is_hw_not_supported_token(clean) {
        None
    } else {
        Some(clean.to_string())
    }
}

/// Parses `release X.Y` from `nvcc --version` output.
pub fn parse_nvcc_version(nvcc_out: &str) -> Option<String> {
    let marker = "release ";
    let idx = nvcc_out.find(marker)?;
    let rest = &nvcc_out[idx + marker.len()..];
    let ver = rest.split([',', ' ', '\n', '\r']).next()?.trim();
    if ver.is_empty() {
        None
    } else {
        Some(ver.to_string())
    }
}

/// Parses `nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader`.
/// Excludes every PID in `allowed_server_pids` (supports multi-process servers).
pub fn parse_compute_apps_csv(csv: &str, allowed_server_pids: &[u32]) -> Vec<String> {
    let mut procs = Vec::new();
    for line in csv.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let cols: Vec<&str> = trimmed.split(',').map(str::trim).collect();
        if cols.len() < 2 {
            continue;
        }
        let pid = cols[0].parse::<u32>().ok();
        if let Some(p) = pid
            && allowed_server_pids.contains(&p)
        {
            continue;
        }
        let proc_name = cols[1].rsplit('/').next().unwrap_or(cols[1]);
        let mem = cols.get(2).copied().unwrap_or("unknown");
        let desc = match pid {
            Some(p) => format!("pid={p} {} ({mem})", redact_string(proc_name)),
            None => format!("{} ({mem})", redact_string(proc_name)),
        };
        procs.push(desc);
    }
    procs.sort();
    procs.dedup();
    procs
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
struct FileHashCacheKey {
    path_sha256: String,
    len: u64,
    mtime_ns: u128,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct FileHashCacheRecord {
    path_sha256: String,
    len: u64,
    mtime_ns: u128,
    file_sha256: String,
}

fn in_memory_weight_cache() -> &'static Mutex<HashMap<FileHashCacheKey, String>> {
    static CACHE: OnceLock<Mutex<HashMap<FileHashCacheKey, String>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn load_disk_hash_cache(cache_path: &Path) -> HashMap<FileHashCacheKey, String> {
    let mut map = HashMap::new();
    let Ok(raw) = fs::read_to_string(cache_path) else {
        return map;
    };
    for line in raw.lines() {
        if line.trim().is_empty() {
            continue;
        }
        if let Ok(rec) = serde_json::from_str::<FileHashCacheRecord>(line) {
            map.insert(
                FileHashCacheKey {
                    path_sha256: rec.path_sha256,
                    len: rec.len,
                    mtime_ns: rec.mtime_ns,
                },
                rec.file_sha256,
            );
        }
    }
    map
}

fn save_disk_hash_cache(cache_path: &Path, map: &HashMap<FileHashCacheKey, String>) {
    if let Some(parent) = cache_path.parent()
        && !parent.as_os_str().is_empty()
    {
        let _ = fs::create_dir_all(parent);
    }
    let mut out = String::new();
    for (k, v) in map {
        let rec = FileHashCacheRecord {
            path_sha256: k.path_sha256.clone(),
            len: k.len,
            mtime_ns: k.mtime_ns,
            file_sha256: v.clone(),
        };
        if let Ok(line) = serde_json::to_string(&rec) {
            out.push_str(&line);
            out.push('\n');
        }
    }
    let _ = fs::write(cache_path, out);
}

fn stream_sha256_file(path: &Path) -> Result<String> {
    let mut f = File::open(path).with_context(|| format!("failed to open {}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1_048_576];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex::encode(hasher.finalize()))
}

fn hash_canonical_path_key(path: &Path, len: u64, mtime_ns: u128) -> FileHashCacheKey {
    let canonical = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let mut h = Sha256::new();
    h.update(canonical.to_string_lossy().as_bytes());
    FileHashCacheKey {
        path_sha256: hex::encode(h.finalize()),
        len,
        mtime_ns,
    }
}

/// Computes a full streaming SHA-256 fingerprint over 100% of bytes of every weight shard
/// (`.safetensors` / `.q4bin` / `.bin`) and `model.safetensors.index.json` (if present).
/// Uses a hashed-path `(canonical_path_sha256, len, mtime_ns)` cache for multi-megabyte shards
/// (or all shards when `explicit_cache_path` is provided) so repeated runs are instant with zero PII on disk.
pub fn compute_weights_sha256_with_cache(
    weights_dir: &Path,
    explicit_cache_path: Option<&Path>,
) -> Result<String> {
    if !weights_dir.exists() {
        bail!("weights directory does not exist: {}", weights_dir.display());
    }
    let mut hasher = Sha256::new();
    let index_path = weights_dir.join("model.safetensors.index.json");
    if index_path.exists() {
        let idx_bytes = fs::read(&index_path)
            .with_context(|| format!("failed to read {}", index_path.display()))?;
        hasher.update(b"index:model.safetensors.index.json\n");
        hasher.update((idx_bytes.len() as u64).to_le_bytes());
        hasher.update(&idx_bytes);
    }

    let mut shard_paths = Vec::new();
    for entry in fs::read_dir(weights_dir)? {
        let entry = entry?;
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
        if matches!(ext, "safetensors" | "q4bin" | "bin") {
            shard_paths.push(path);
        }
    }
    shard_paths.sort();
    if shard_paths.is_empty() && !index_path.exists() {
        bail!(
            "no weight shards (.safetensors/.q4bin/.bin) or index found in {}",
            weights_dir.display()
        );
    }

    let default_cache_path = std::env::temp_dir().join("pcific_weights_sha256.cache");
    let cache_path = explicit_cache_path.unwrap_or(default_cache_path.as_path());
    let force_cache = explicit_cache_path.is_some();
    const CACHE_SIZE_THRESHOLD_BYTES: u64 = 1_048_576;

    let mut disk_cache = load_disk_hash_cache(cache_path);
    let mut disk_dirty = false;

    for path in shard_paths {
        let name = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        let meta = fs::metadata(&path)?;
        let len = meta.len();
        let mtime_ns = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| d.as_nanos())
            .unwrap_or(0);

        let use_cache = (force_cache || len >= CACHE_SIZE_THRESHOLD_BYTES) && mtime_ns > 0;
        let shard_digest = if use_cache {
            let key = hash_canonical_path_key(&path, len, mtime_ns);
            let mem_hit = if !force_cache {
                in_memory_weight_cache()
                    .lock()
                    .ok()
                    .and_then(|m| m.get(&key).cloned())
            } else {
                None
            };
            if let Some(d) = mem_hit {
                d
            } else if let Some(d) = disk_cache.get(&key).cloned() {
                if !force_cache
                    && let Ok(mut mem) = in_memory_weight_cache().lock()
                {
                    mem.insert(key, d.clone());
                }
                d
            } else {
                let d = stream_sha256_file(&path)?;
                disk_cache.insert(key.clone(), d.clone());
                disk_dirty = true;
                if !force_cache
                    && let Ok(mut mem) = in_memory_weight_cache().lock()
                {
                    mem.insert(key, d.clone());
                }
                d
            }
        } else {
            stream_sha256_file(&path)?
        };

        hasher.update(b"shard:");
        hasher.update(name.as_bytes());
        hasher.update(len.to_le_bytes());
        hasher.update(shard_digest.as_bytes());
    }

    if disk_dirty {
        save_disk_hash_cache(cache_path, &disk_cache);
    }

    Ok(hex::encode(hasher.finalize()))
}

/// Computes a full streaming SHA-256 fingerprint over 100% of bytes of every weight shard in `weights_dir`.
pub fn compute_weights_sha256(weights_dir: &Path) -> Result<String> {
    compute_weights_sha256_with_cache(weights_dir, None)
}

/// Computes a deterministic SHA-256 over `tokenizer.json`, `tokenizer_config.json`,
/// and `chat_template.jinja` (if present) in `weights_dir`.
pub fn compute_tokenizer_sha256(weights_dir: &Path) -> Result<String> {
    if !weights_dir.exists() {
        bail!(
            "weights directory does not exist for tokenizer hash: {}",
            weights_dir.display()
        );
    }
    let mut hasher = Sha256::new();
    let mut hashed_required = false;
    for (fname, is_core) in [
        ("tokenizer.json", true),
        ("tokenizer_config.json", true),
        ("chat_template.jinja", false),
    ] {
        let p = weights_dir.join(fname);
        if p.exists() {
            let bytes = fs::read(&p)?;
            hasher.update(fname.as_bytes());
            hasher.update((bytes.len() as u64).to_le_bytes());
            hasher.update(&bytes);
            if is_core {
                hashed_required = true;
            }
        }
    }
    if !hashed_required {
        bail!(
            "neither tokenizer.json nor tokenizer_config.json found in {}",
            weights_dir.display()
        );
    }
    Ok(hex::encode(hasher.finalize()))
}

/// Hard validation for `reasoning_effort`: MUST be explicitly `"low"` or `"medium"`.
/// Rejects `"high"`, empty/omitted values, and any other string.
pub fn validate_reasoning_effort_value(effort: &str) -> std::result::Result<(), String> {
    match effort.trim() {
        "low" | "medium" => Ok(()),
        "" => Err("reasoning_effort is empty/omitted; MUST be explicitly 'low' or 'medium'".into()),
        "high" => Err(
            "reasoning_effort='high' is FORBIDDEN; MUST be explicitly 'low' or 'medium'".into(),
        ),
        other => Err(format!(
            "reasoning_effort='{other}' is invalid; MUST be explicitly 'low' or 'medium'"
        )),
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HostRuntimeSnapshot {
    pub schema_version: String,
    pub captured_at_unix_ms: u64,
    pub host_label: String,
    pub kernel_version: FieldValue<String>,
    pub nvidia_driver_version: FieldValue<String>,
    pub cuda_driver_version: FieldValue<String>,
    pub cuda_toolkit_version: FieldValue<String>,
    pub gpu_name: FieldValue<String>,
    pub vbios_version: FieldValue<String>,
    pub gpu_clocks_max_sm_mhz: FieldValue<u32>,
    pub gpu_clocks_max_mem_mhz: FieldValue<u32>,
    pub gpu_app_clocks_sm_mhz: FieldValue<u32>,
    pub gpu_app_clocks_mem_mhz: FieldValue<u32>,
    pub power_limit_w: FieldValue<f64>,
    pub power_default_limit_w: FieldValue<f64>,
    pub power_min_limit_w: FieldValue<f64>,
    pub power_max_limit_w: FieldValue<f64>,
    pub persistence_mode: FieldValue<String>,
    pub ecc_mode_current: FieldValue<String>,
    pub ecc_mode_pending: FieldValue<String>,
    pub cpu_governors: FieldValue<Vec<String>>,
    pub thp_enabled: FieldValue<String>,
    pub thp_defrag: FieldValue<String>,
    pub hugepages_total: FieldValue<u64>,
    pub hugepages_size_kb: FieldValue<u64>,
    pub mem_total_mib: FieldValue<f64>,
    pub mem_available_mib: FieldValue<f64>,
    pub swap_total_mib: FieldValue<f64>,
    pub swap_used_mib: FieldValue<f64>,
    pub room_temp_c: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CategorySamplingConfig {
    pub temperature: f64,
    pub top_p: f64,
    pub top_k: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SamplingParityConfig {
    pub per_category: BTreeMap<String, CategorySamplingConfig>,
    pub seed: u64,
    pub seed_formula: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WarmupProcedure {
    pub request_count: usize,
    pub prompt_tokens: usize,
    pub max_tokens: u32,
}

/// Returns the exact warmup procedure that `execute_run` runs prior to measurement scenarios.
pub fn warmup_procedure_for(_profile: Profile, scenarios: &[String]) -> WarmupProcedure {
    let normalized: BTreeSet<String> = scenarios
        .iter()
        .map(|s| s.trim().to_ascii_uppercase())
        .filter(|s| !s.is_empty())
        .collect();
    let h2_only = normalized.len() == 1 && normalized.contains("H2");
    if h2_only {
        WarmupProcedure {
            request_count: 0,
            prompt_tokens: 0,
            max_tokens: 0,
        }
    } else {
        WarmupProcedure {
            request_count: 3,
            prompt_tokens: 256,
            max_tokens: 64,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WorkloadParityConfig {
    pub weights_sha256: String,
    pub quantization: String,
    pub tokenizer_sha256: String,
    pub context_lengths: Vec<usize>,
    pub concurrency_levels: Vec<usize>,
    pub sampling_settings: SamplingParityConfig,
    pub reasoning_effort_override: Option<String>,
    pub reasoning_effort_by_category: BTreeMap<String, String>,
    pub max_tokens: BTreeMap<String, u32>,
    pub workload_manifest_sha256: String,
    pub warmup_procedure: WarmupProcedure,
}

impl WorkloadParityConfig {
    pub fn reasoning_effort_summary(&self) -> String {
        if let Some(ref ov) = self.reasoning_effort_override {
            format!("pinned:{ov}")
        } else {
            let low_n = self
                .reasoning_effort_by_category
                .values()
                .filter(|v| v.as_str() == "low")
                .count();
            let med_n = self
                .reasoning_effort_by_category
                .values()
                .filter(|v| v.as_str() == "medium")
                .count();
            format!("per-category ({low_n} low, {med_n} medium)")
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IdleBaselineProbe {
    pub duration_secs: u64,
    pub sample_count: usize,
    pub idle_temp_start_c: FieldValue<f64>,
    pub idle_temp_mean_c: FieldValue<f64>,
    pub idle_temp_peak_c: FieldValue<f64>,
    pub compute_apps_probe_ok: bool,
    pub compute_apps_probe_error: Option<String>,
    pub background_gpu_processes: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RuntimeParitySnapshot {
    pub host: HostRuntimeSnapshot,
    pub workload: WorkloadParityConfig,
    pub idle_baseline: IdleBaselineProbe,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParityCheckPolicy {
    pub mem_available_rel_tol: f64,
    pub max_temp_delta_c: f64,
    pub max_parity_age_secs: u64,
}

impl Default for ParityCheckPolicy {
    fn default() -> Self {
        Self {
            mem_available_rel_tol: DEFAULT_MEM_AVAILABLE_REL_TOL,
            max_temp_delta_c: DEFAULT_MAX_TEMP_DELTA_C,
            max_parity_age_secs: DEFAULT_MAX_PARITY_AGE_SECS,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParityMismatch {
    pub field: String,
    pub host_a: String,
    pub host_b: String,
    pub reason: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RuntimeParityReport {
    pub passed: bool,
    pub cross_host_verified: bool,
    pub status: String,
    pub mode: String,
    pub policy: ParityCheckPolicy,
    pub host_a: RuntimeParitySnapshot,
    pub host_b: Option<RuntimeParitySnapshot>,
    pub mismatches: Vec<ParityMismatch>,
    pub room_temp_c_a: Option<f64>,
    pub room_temp_c_b: Option<f64>,
}

fn push_eq_mismatch<T: PartialEq + std::fmt::Debug>(
    mismatches: &mut Vec<ParityMismatch>,
    field: &str,
    a: &T,
    b: &T,
) {
    if a != b {
        mismatches.push(ParityMismatch {
            field: field.to_string(),
            host_a: format!("{a:?}"),
            host_b: format!("{b:?}"),
            reason: format!("{field} differs between hosts"),
        });
    }
}

fn push_required_str_mismatch(
    mismatches: &mut Vec<ParityMismatch>,
    field: &str,
    a: &str,
    b: &str,
) {
    if is_unspecified_str(a) || is_unspecified_str(b) {
        mismatches.push(ParityMismatch {
            field: field.to_string(),
            host_a: format!("{a:?}"),
            host_b: format!("{b:?}"),
            reason: format!("{field} is missing or 'unspecified' (fail-closed parity requirement)"),
        });
    } else if a != b {
        mismatches.push(ParityMismatch {
            field: field.to_string(),
            host_a: format!("{a:?}"),
            host_b: format!("{b:?}"),
            reason: format!("{field} differs between hosts"),
        });
    }
}

fn push_required_field_str(
    mismatches: &mut Vec<ParityMismatch>,
    field: &str,
    a: &FieldValue<String>,
    b: &FieldValue<String>,
) {
    match (a, b) {
        (FieldValue::Present(va), FieldValue::Present(vb)) => {
            push_required_str_mismatch(mismatches, field, va, vb);
        }
        _ => {
            mismatches.push(ParityMismatch {
                field: field.to_string(),
                host_a: format_field_val(a),
                host_b: format_field_val(b),
                reason: format!(
                    "{field} is a required parity field and MUST be Present on both hosts"
                ),
            });
        }
    }
}

fn push_hw_field_eq<T: PartialEq + std::fmt::Debug>(
    mismatches: &mut Vec<ParityMismatch>,
    field: &str,
    a: &FieldValue<T>,
    b: &FieldValue<T>,
) {
    match (a, b) {
        (FieldValue::Present(va), FieldValue::Present(vb)) => {
            if va != vb {
                mismatches.push(ParityMismatch {
                    field: field.to_string(),
                    host_a: format_field_val(a),
                    host_b: format_field_val(b),
                    reason: format!("{field} differs between hosts"),
                });
            }
        }
        (FieldValue::NotSupportedByHardware, FieldValue::NotSupportedByHardware) => {}
        (FieldValue::ProbeFailed(_), _) | (_, FieldValue::ProbeFailed(_)) => {
            mismatches.push(ParityMismatch {
                field: field.to_string(),
                host_a: format_field_val(a),
                host_b: format_field_val(b),
                reason: format!("{field} probe failed on one or both hosts (fail closed)"),
            });
        }
        _ => {
            mismatches.push(ParityMismatch {
                field: field.to_string(),
                host_a: format_field_val(a),
                host_b: format_field_val(b),
                reason: format!(
                    "{field} differs: Present on one host vs NotSupportedByHardware on the other"
                ),
            });
        }
    }
}

fn push_hw_field_f64(
    mismatches: &mut Vec<ParityMismatch>,
    field: &str,
    a: &FieldValue<f64>,
    b: &FieldValue<f64>,
    abs_tol: f64,
    required: bool,
) {
    match (a, b) {
        (FieldValue::Present(x), FieldValue::Present(y)) => {
            if !x.is_finite() || !y.is_finite() || (x - y).abs() > abs_tol {
                mismatches.push(ParityMismatch {
                    field: field.to_string(),
                    host_a: format_field_val(a),
                    host_b: format_field_val(b),
                    reason: format!("{field} differs beyond tolerance ({abs_tol})"),
                });
            }
        }
        (FieldValue::NotSupportedByHardware, FieldValue::NotSupportedByHardware) if !required => {}
        (FieldValue::ProbeFailed(_), _) | (_, FieldValue::ProbeFailed(_)) => {
            mismatches.push(ParityMismatch {
                field: field.to_string(),
                host_a: format_field_val(a),
                host_b: format_field_val(b),
                reason: format!("{field} probe failed on one or both hosts (fail closed)"),
            });
        }
        _ => {
            mismatches.push(ParityMismatch {
                field: field.to_string(),
                host_a: format_field_val(a),
                host_b: format_field_val(b),
                reason: if required {
                    format!("{field} is a required parity field and MUST be Present on both hosts")
                } else {
                    format!(
                        "{field} differs: Present on one host vs NotSupportedByHardware on the other"
                    )
                },
            });
        }
    }
}

fn validate_reasoning_effort_config(
    mismatches: &mut Vec<ParityMismatch>,
    side_label: &str,
    workload: &WorkloadParityConfig,
) {
    if let Some(ref ov) = workload.reasoning_effort_override
        && let Err(reason) = validate_reasoning_effort_value(ov)
    {
        mismatches.push(ParityMismatch {
            field: "reasoning_effort_override".to_string(),
            host_a: format!("{ov:?}"),
            host_b: "N/A".to_string(),
            reason: format!("{side_label} invalid reasoning_effort_override: {reason}"),
        });
    }
    if workload.reasoning_effort_by_category.is_empty() {
        mismatches.push(ParityMismatch {
            field: "reasoning_effort_by_category".to_string(),
            host_a: "{}".to_string(),
            host_b: "N/A".to_string(),
            reason: format!("{side_label} reasoning_effort_by_category is empty"),
        });
    }
    for (cat, effort) in &workload.reasoning_effort_by_category {
        if let Err(reason) = validate_reasoning_effort_value(effort) {
            mismatches.push(ParityMismatch {
                field: format!("reasoning_effort_by_category.{cat}"),
                host_a: format!("{effort:?}"),
                host_b: "N/A".to_string(),
                reason: format!("{side_label} category '{cat}' invalid reasoning_effort: {reason}"),
            });
        }
    }
}

/// Strictly diffs two host + workload + idle-baseline snapshots (fail closed).
/// ANY missing required field, failed probe, `"unspecified"` hash, forbidden `reasoning_effort`,
/// stale peer timestamp, non-zero swap usage, failed compute-apps probe, foreign GPU process,
/// memory delta > tolerance, or idle temperature delta > tolerance produces a structured mismatch
/// and sets `passed = false`.
pub fn diff_parity_snapshots(
    a: &RuntimeParitySnapshot,
    b: &RuntimeParitySnapshot,
    policy: &ParityCheckPolicy,
) -> RuntimeParityReport {
    let mut m: Vec<ParityMismatch> = Vec::new();

    // --- Snapshot freshness check (P2-15) ---
    let age_diff_ms = a.host.captured_at_unix_ms.abs_diff(b.host.captured_at_unix_ms);
    let max_age_ms = policy.max_parity_age_secs.saturating_mul(1000);
    if age_diff_ms > max_age_ms {
        m.push(ParityMismatch {
            field: "captured_at_unix_ms".to_string(),
            host_a: a.host.captured_at_unix_ms.to_string(),
            host_b: b.host.captured_at_unix_ms.to_string(),
            reason: format!(
                "parity snapshot age delta {:.1}s exceeds --max-parity-age-secs ({}s)",
                age_diff_ms as f64 / 1000.0,
                policy.max_parity_age_secs
            ),
        });
    }

    // --- Required host hardware / driver / OS parity fields (fail closed!) ---
    push_required_field_str(&mut m, "kernel_version", &a.host.kernel_version, &b.host.kernel_version);
    push_required_field_str(
        &mut m,
        "nvidia_driver_version",
        &a.host.nvidia_driver_version,
        &b.host.nvidia_driver_version,
    );
    push_required_field_str(
        &mut m,
        "cuda_driver_version",
        &a.host.cuda_driver_version,
        &b.host.cuda_driver_version,
    );
    push_required_field_str(&mut m, "gpu_name", &a.host.gpu_name, &b.host.gpu_name);
    push_required_field_str(
        &mut m,
        "vbios_version",
        &a.host.vbios_version,
        &b.host.vbios_version,
    );

    // --- Hardware-capability-gated fields (NotSupportedByHardware matches NotSupportedByHardware; ProbeFailed ALWAYS fails!) ---
    push_hw_field_eq(
        &mut m,
        "cuda_toolkit_version",
        &a.host.cuda_toolkit_version,
        &b.host.cuda_toolkit_version,
    );
    push_hw_field_eq(
        &mut m,
        "gpu_clocks_max_sm_mhz",
        &a.host.gpu_clocks_max_sm_mhz,
        &b.host.gpu_clocks_max_sm_mhz,
    );
    push_hw_field_eq(
        &mut m,
        "gpu_clocks_max_mem_mhz",
        &a.host.gpu_clocks_max_mem_mhz,
        &b.host.gpu_clocks_max_mem_mhz,
    );
    push_hw_field_eq(
        &mut m,
        "gpu_app_clocks_sm_mhz",
        &a.host.gpu_app_clocks_sm_mhz,
        &b.host.gpu_app_clocks_sm_mhz,
    );
    push_hw_field_eq(
        &mut m,
        "gpu_app_clocks_mem_mhz",
        &a.host.gpu_app_clocks_mem_mhz,
        &b.host.gpu_app_clocks_mem_mhz,
    );
    push_hw_field_f64(
        &mut m,
        "power_limit_w",
        &a.host.power_limit_w,
        &b.host.power_limit_w,
        0.05,
        false,
    );
    push_hw_field_f64(
        &mut m,
        "power_default_limit_w",
        &a.host.power_default_limit_w,
        &b.host.power_default_limit_w,
        0.05,
        false,
    );
    push_hw_field_f64(
        &mut m,
        "power_min_limit_w",
        &a.host.power_min_limit_w,
        &b.host.power_min_limit_w,
        0.05,
        false,
    );
    push_hw_field_f64(
        &mut m,
        "power_max_limit_w",
        &a.host.power_max_limit_w,
        &b.host.power_max_limit_w,
        0.05,
        false,
    );
    push_hw_field_eq(
        &mut m,
        "persistence_mode",
        &a.host.persistence_mode,
        &b.host.persistence_mode,
    );
    push_hw_field_eq(
        &mut m,
        "ecc_mode_current",
        &a.host.ecc_mode_current,
        &b.host.ecc_mode_current,
    );
    push_hw_field_eq(
        &mut m,
        "ecc_mode_pending",
        &a.host.ecc_mode_pending,
        &b.host.ecc_mode_pending,
    );
    push_hw_field_eq(
        &mut m,
        "cpu_governors",
        &a.host.cpu_governors,
        &b.host.cpu_governors,
    );
    push_hw_field_eq(&mut m, "thp_enabled", &a.host.thp_enabled, &b.host.thp_enabled);
    push_hw_field_eq(&mut m, "thp_defrag", &a.host.thp_defrag, &b.host.thp_defrag);
    push_hw_field_eq(
        &mut m,
        "hugepages_total",
        &a.host.hugepages_total,
        &b.host.hugepages_total,
    );
    push_hw_field_eq(
        &mut m,
        "hugepages_size_kb",
        &a.host.hugepages_size_kb,
        &b.host.hugepages_size_kb,
    );
    push_hw_field_f64(
        &mut m,
        "mem_total_mib",
        &a.host.mem_total_mib,
        &b.host.mem_total_mib,
        1.0,
        true,
    );
    push_hw_field_f64(
        &mut m,
        "swap_total_mib",
        &a.host.swap_total_mib,
        &b.host.swap_total_mib,
        1.0,
        false,
    );

    // Swap MUST be Present and 0 on both hosts!
    match (&a.host.swap_used_mib, &b.host.swap_used_mib) {
        (FieldValue::Present(sa), FieldValue::Present(sb)) => {
            if *sa > 0.0 || *sb > 0.0 {
                m.push(ParityMismatch {
                    field: "swap_used_mib".to_string(),
                    host_a: format!("{sa:.2} MiB"),
                    host_b: format!("{sb:.2} MiB"),
                    reason: "swap_used_mib MUST be 0 on both hosts before starting".to_string(),
                });
            }
        }
        _ => {
            m.push(ParityMismatch {
                field: "swap_used_mib".to_string(),
                host_a: format_field_val(&a.host.swap_used_mib),
                host_b: format_field_val(&b.host.swap_used_mib),
                reason: "swap_used_mib probe failed or missing on one or both hosts (fail closed)"
                    .to_string(),
            });
        }
    }

    // MemAvailable relative tolerance check (required Present on both hosts!)
    match (&a.host.mem_available_mib, &b.host.mem_available_mib) {
        (FieldValue::Present(ma), FieldValue::Present(mb)) => {
            let denom = ma.max(*mb).max(1.0);
            let rel_diff = (ma - mb).abs() / denom;
            if rel_diff > policy.mem_available_rel_tol {
                m.push(ParityMismatch {
                    field: "mem_available_mib".to_string(),
                    host_a: format!("{ma:.1} MiB"),
                    host_b: format!("{mb:.1} MiB"),
                    reason: format!(
                        "mem_available_mib relative diff {:.2}% exceeds {:.2}% tolerance",
                        rel_diff * 100.0,
                        policy.mem_available_rel_tol * 100.0
                    ),
                });
            }
        }
        _ => {
            m.push(ParityMismatch {
                field: "mem_available_mib".to_string(),
                host_a: format_field_val(&a.host.mem_available_mib),
                host_b: format_field_val(&b.host.mem_available_mib),
                reason: "mem_available_mib MUST be Present on both hosts (fail closed)".to_string(),
            });
        }
    }

    // --- Model & Workload configuration parity (fail closed on unspecified!) ---
    push_required_str_mismatch(
        &mut m,
        "weights_sha256",
        &a.workload.weights_sha256,
        &b.workload.weights_sha256,
    );
    push_required_str_mismatch(
        &mut m,
        "quantization",
        &a.workload.quantization,
        &b.workload.quantization,
    );
    push_required_str_mismatch(
        &mut m,
        "tokenizer_sha256",
        &a.workload.tokenizer_sha256,
        &b.workload.tokenizer_sha256,
    );
    push_required_str_mismatch(
        &mut m,
        "workload_manifest_sha256",
        &a.workload.workload_manifest_sha256,
        &b.workload.workload_manifest_sha256,
    );
    push_eq_mismatch(
        &mut m,
        "context_lengths",
        &a.workload.context_lengths,
        &b.workload.context_lengths,
    );
    push_eq_mismatch(
        &mut m,
        "concurrency_levels",
        &a.workload.concurrency_levels,
        &b.workload.concurrency_levels,
    );
    push_eq_mismatch(
        &mut m,
        "sampling_settings.seed",
        &a.workload.sampling_settings.seed,
        &b.workload.sampling_settings.seed,
    );
    push_eq_mismatch(
        &mut m,
        "sampling_settings.seed_formula",
        &a.workload.sampling_settings.seed_formula,
        &b.workload.sampling_settings.seed_formula,
    );
    let all_sampling_cats: BTreeSet<&String> = a
        .workload
        .sampling_settings
        .per_category
        .keys()
        .chain(b.workload.sampling_settings.per_category.keys())
        .collect();
    if all_sampling_cats.is_empty() {
        m.push(ParityMismatch {
            field: "sampling_settings.per_category".to_string(),
            host_a: "{}".to_string(),
            host_b: "{}".to_string(),
            reason: "sampling_settings.per_category is empty".to_string(),
        });
    }
    for cat in all_sampling_cats {
        let sa = a.workload.sampling_settings.per_category.get(cat);
        let sb = b.workload.sampling_settings.per_category.get(cat);
        let same = match (sa, sb) {
            (Some(x), Some(y)) => {
                (x.temperature - y.temperature).abs() <= 1e-6
                    && (x.top_p - y.top_p).abs() <= 1e-6
                    && x.top_k == y.top_k
            }
            _ => false,
        };
        if !same {
            m.push(ParityMismatch {
                field: format!("sampling_settings.per_category.{cat}"),
                host_a: format!("{sa:?}"),
                host_b: format!("{sb:?}"),
                reason: format!("sampling settings for category '{cat}' differ between hosts"),
            });
        }
    }

    // Explicit hard validation for reasoning_effort on BOTH hosts plus equality
    validate_reasoning_effort_config(&mut m, "host_a", &a.workload);
    validate_reasoning_effort_config(&mut m, "host_b", &b.workload);
    push_eq_mismatch(
        &mut m,
        "reasoning_effort_override",
        &a.workload.reasoning_effort_override,
        &b.workload.reasoning_effort_override,
    );
    push_eq_mismatch(
        &mut m,
        "reasoning_effort_by_category",
        &a.workload.reasoning_effort_by_category,
        &b.workload.reasoning_effort_by_category,
    );

    push_eq_mismatch(
        &mut m,
        "max_tokens",
        &a.workload.max_tokens,
        &b.workload.max_tokens,
    );
    push_eq_mismatch(
        &mut m,
        "warmup_procedure",
        &a.workload.warmup_procedure,
        &b.workload.warmup_procedure,
    );

    // --- Idle baseline probe parity (fail closed on probe failure!) ---
    if !a.idle_baseline.compute_apps_probe_ok || !b.idle_baseline.compute_apps_probe_ok {
        m.push(ParityMismatch {
            field: "compute_apps_probe_ok".to_string(),
            host_a: format!(
                "ok={} err={:?}",
                a.idle_baseline.compute_apps_probe_ok, a.idle_baseline.compute_apps_probe_error
            ),
            host_b: format!(
                "ok={} err={:?}",
                b.idle_baseline.compute_apps_probe_ok, b.idle_baseline.compute_apps_probe_error
            ),
            reason: "compute-apps GPU process probe failed on one or both hosts (fail closed)"
                .to_string(),
        });
    }
    if !a.idle_baseline.background_gpu_processes.is_empty()
        || !b.idle_baseline.background_gpu_processes.is_empty()
    {
        m.push(ParityMismatch {
            field: "background_gpu_processes".to_string(),
            host_a: format!("{:?}", a.idle_baseline.background_gpu_processes),
            host_b: format!("{:?}", b.idle_baseline.background_gpu_processes),
            reason: "unauthorized background GPU compute process detected during idle baseline"
                .to_string(),
        });
    }

    for (field_name, ta, tb) in [
        (
            "idle_temp_start_c",
            &a.idle_baseline.idle_temp_start_c,
            &b.idle_baseline.idle_temp_start_c,
        ),
        (
            "idle_temp_mean_c",
            &a.idle_baseline.idle_temp_mean_c,
            &b.idle_baseline.idle_temp_mean_c,
        ),
    ] {
        match (ta, tb) {
            (FieldValue::Present(x), FieldValue::Present(y)) => {
                let delta = (x - y).abs();
                if delta > policy.max_temp_delta_c {
                    m.push(ParityMismatch {
                        field: field_name.to_string(),
                        host_a: format!("{x:.2} C"),
                        host_b: format!("{y:.2} C"),
                        reason: format!(
                            "{field_name} delta {delta:.2} C exceeds max tolerance {:.2} C",
                            policy.max_temp_delta_c
                        ),
                    });
                }
            }
            _ => {
                m.push(ParityMismatch {
                    field: field_name.to_string(),
                    host_a: format_field_val(ta),
                    host_b: format_field_val(tb),
                    reason: format!(
                        "{field_name} is required and MUST be Present on both hosts (fail closed)"
                    ),
                });
            }
        }
    }

    let passed = m.is_empty();
    RuntimeParityReport {
        passed,
        cross_host_verified: passed,
        status: if passed {
            "PASS".to_string()
        } else {
            "PARITY FAIL".to_string()
        },
        mode: "peer-diff".to_string(),
        policy: policy.clone(),
        host_a: a.clone(),
        host_b: Some(b.clone()),
        mismatches: m,
        room_temp_c_a: a.host.room_temp_c,
        room_temp_c_b: b.host.room_temp_c,
    }
}

/// Validates a single local snapshot (used when running standalone without `--parity-peer`).
/// Always hard-fails on invalid `reasoning_effort` (e.g. `"high"` or empty).
/// NEVER marks `cross_host_verified = true` or status `PASS`; explicitly records
/// `SINGLE_HOST_ONLY (not cross-host verified)`.
pub fn single_host_parity_report(
    local: &RuntimeParitySnapshot,
    policy: &ParityCheckPolicy,
) -> RuntimeParityReport {
    let mut m = Vec::new();
    validate_reasoning_effort_config(&mut m, "local", &local.workload);
    let local_ok = m.is_empty();
    RuntimeParityReport {
        passed: local_ok,
        cross_host_verified: false,
        status: if local_ok {
            SINGLE_HOST_PARITY_STATUS.to_string()
        } else {
            "FAIL (single-host validation failed)".to_string()
        },
        mode: "single-host-capture".to_string(),
        policy: policy.clone(),
        host_a: local.clone(),
        host_b: None,
        mismatches: m,
        room_temp_c_a: local.host.room_temp_c,
        room_temp_c_b: None,
    }
}

fn read_kernel_version() -> FieldValue<String> {
    match run_command_with_timeout("uname", &["-r"], DEFAULT_SUBPROCESS_TIMEOUT) {
        Ok(out) if out.status.success() => {
            let trimmed = redact_string(String::from_utf8_lossy(&out.stdout).trim());
            if trimmed.is_empty() {
                FieldValue::ProbeFailed("uname -r returned empty output".to_string())
            } else {
                FieldValue::Present(trimmed)
            }
        }
        Ok(out) => FieldValue::ProbeFailed(format!("uname -r exited with status {}", out.status)),
        Err(err) => FieldValue::ProbeFailed(err),
    }
}

fn read_cpu_governors() -> FieldValue<Vec<String>> {
    let cpu_root = Path::new("/sys/devices/system/cpu");
    let entries = match fs::read_dir(cpu_root) {
        Ok(e) => e,
        Err(e) => {
            return FieldValue::ProbeFailed(format!(
                "failed to read /sys/devices/system/cpu: {e}"
            ));
        }
    };
    let mut govs = BTreeSet::new();
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.starts_with("cpu") && name[3..].chars().all(|c| c.is_ascii_digit()) {
            let p = entry.path().join("cpufreq/scaling_governor");
            if let Ok(raw) = fs::read_to_string(p) {
                let trimmed = raw.trim();
                if !trimmed.is_empty() {
                    govs.insert(trimmed.to_string());
                }
            }
        }
    }
    if govs.is_empty() {
        FieldValue::NotSupportedByHardware
    } else {
        FieldValue::Present(govs.into_iter().collect())
    }
}

fn read_thp_field(path: &str) -> FieldValue<String> {
    match fs::read_to_string(path) {
        Ok(raw) => match parse_thp_bracketed_setting(&raw) {
            Some(v) => FieldValue::Present(v),
            None => FieldValue::ProbeFailed(format!("unparseable THP setting at {path}")),
        },
        Err(e) if cfg!(target_os = "linux") && e.kind() == std::io::ErrorKind::NotFound => {
            FieldValue::NotSupportedByHardware
        }
        Err(e) => FieldValue::ProbeFailed(format!("failed to read {path}: {e}")),
    }
}

fn query_nvidia_host_fields() -> NvidiaHostFields {
    match run_command_with_timeout(
        "nvidia-smi",
        &[
            "--query-gpu=driver_version,name,vbios_version,clocks.max.sm,clocks.max.memory,clocks.applications.graphics,clocks.applications.memory,power.limit,power.default_limit,power.min_limit,power.max_limit,persistence_mode,ecc.mode.current,ecc.mode.pending",
            "--format=csv,noheader",
        ],
        DEFAULT_SUBPROCESS_TIMEOUT,
    ) {
        Ok(o) if o.status.success() => {
            match parse_nvidia_smi_host_csv(&String::from_utf8_lossy(&o.stdout)) {
                Ok(fields) => fields,
                Err(err) => NvidiaHostFields::all_probe_failed(&err),
            }
        }
        Ok(o) => NvidiaHostFields::all_probe_failed(&format!(
            "nvidia-smi host query exited with status {}",
            o.status
        )),
        Err(err) => NvidiaHostFields::all_probe_failed(&err),
    }
}

fn query_cuda_driver_version() -> FieldValue<String> {
    match run_command_with_timeout("nvidia-smi", &[], DEFAULT_SUBPROCESS_TIMEOUT) {
        Ok(out) if out.status.success() => {
            match parse_nvidia_smi_cuda_version(&String::from_utf8_lossy(&out.stdout)) {
                Some(v) => FieldValue::Present(v),
                None => FieldValue::ProbeFailed(
                    "CUDA Version not found in nvidia-smi output".to_string(),
                ),
            }
        }
        Ok(out) => {
            FieldValue::ProbeFailed(format!("nvidia-smi exited with status {}", out.status))
        }
        Err(err) => FieldValue::ProbeFailed(err),
    }
}

fn query_cuda_toolkit_version() -> FieldValue<String> {
    match run_command_with_timeout("nvcc", &["--version"], DEFAULT_SUBPROCESS_TIMEOUT) {
        Ok(out) if out.status.success() => {
            match parse_nvcc_version(&String::from_utf8_lossy(&out.stdout)) {
                Some(v) => FieldValue::Present(v),
                None => FieldValue::ProbeFailed(
                    "release version not found in nvcc --version output".to_string(),
                ),
            }
        }
        Ok(out) => {
            FieldValue::ProbeFailed(format!("nvcc --version exited with status {}", out.status))
        }
        Err(err) => FieldValue::ProbeFailed(err),
    }
}

fn query_gpu_temp_once() -> std::result::Result<f64, String> {
    let out = run_command_with_timeout(
        "nvidia-smi",
        &["--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
        DEFAULT_SUBPROCESS_TIMEOUT,
    )?;
    if !out.status.success() {
        return Err(format!(
            "nvidia-smi temperature.gpu exited with status {}",
            out.status
        ));
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let Some(line) = text.lines().find(|l| !l.trim().is_empty()) else {
        return Err("nvidia-smi temperature.gpu returned empty output".to_string());
    };
    line.trim()
        .parse::<f64>()
        .ok()
        .filter(|v| v.is_finite())
        .ok_or_else(|| format!("unparseable GPU temperature: {}", redact_string(line.trim())))
}

fn query_compute_apps_once(allowed_server_pids: &[u32]) -> std::result::Result<Vec<String>, String> {
    let out = run_command_with_timeout(
        "nvidia-smi",
        &[
            "--query-compute-apps=pid,process_name,used_memory",
            "--format=csv,noheader",
        ],
        DEFAULT_SUBPROCESS_TIMEOUT,
    )?;
    if !out.status.success() {
        return Err(format!(
            "nvidia-smi --query-compute-apps exited with status {}",
            out.status
        ));
    }
    Ok(parse_compute_apps_csv(
        &String::from_utf8_lossy(&out.stdout),
        allowed_server_pids,
    ))
}

#[derive(Debug, Clone)]
pub struct ParityCaptureOptions {
    pub host_label: String,
    pub profile: Profile,
    pub seed: u64,
    pub scenarios: Vec<String>,
    pub weights_dir: Option<PathBuf>,
    pub weights_hash: Option<String>,
    pub tokenizer_hash: Option<String>,
    pub quantization: String,
    pub reasoning_effort: Option<String>,
    pub idle_baseline_secs: u64,
    pub allowed_server_pids: Vec<u32>,
    pub room_temp_c: Option<f64>,
    pub workload_manifest_sha256: Option<String>,
}

impl Default for ParityCaptureOptions {
    fn default() -> Self {
        Self {
            host_label: "local".to_string(),
            profile: Profile::Quick,
            seed: crate::config::PUBLIC_SEED,
            scenarios: Vec::new(),
            weights_dir: None,
            weights_hash: None,
            tokenizer_hash: None,
            quantization: "NVFP4".to_string(),
            reasoning_effort: None,
            idle_baseline_secs: DEFAULT_IDLE_BASELINE_SECS,
            allowed_server_pids: Vec::new(),
            room_temp_c: None,
            workload_manifest_sha256: None,
        }
    }
}

pub fn build_workload_parity_config(opts: &ParityCaptureOptions) -> Result<WorkloadParityConfig> {
    let effort_override = parse_reasoning_effort_override(opts.reasoning_effort.as_deref())
        .map_err(|e| anyhow::anyhow!("{e}"))?;

    let weights_sha256 = if let Some(ref h) = opts.weights_hash {
        h.clone()
    } else if let Some(ref dir) = opts.weights_dir {
        compute_weights_sha256(dir)?
    } else {
        "unspecified".to_string()
    };

    let tokenizer_sha256 = if let Some(ref h) = opts.tokenizer_hash {
        h.clone()
    } else if let Some(ref dir) = opts.weights_dir {
        compute_tokenizer_sha256(dir)?
    } else {
        "unspecified".to_string()
    };

    let context_lengths = profile_context_lengths(opts.profile, &opts.scenarios);
    let concurrency_levels = profile_concurrency_levels(opts.profile, &opts.scenarios);

    let templates = default_category_templates();
    let mut max_tokens = BTreeMap::new();
    let mut per_category_sampling = BTreeMap::new();
    let mut reasoning_effort_by_category = BTreeMap::new();
    for (cat, tpl) in &templates {
        let key = cat.as_str().to_string();
        max_tokens.insert(key.clone(), tpl.max_completion_tokens);
        per_category_sampling.insert(
            key.clone(),
            CategorySamplingConfig {
                temperature: tpl.temperature,
                top_p: tpl.top_p,
                top_k: None,
            },
        );
        let eff = effort_override.unwrap_or(tpl.reasoning_effort);
        reasoning_effort_by_category.insert(key, eff.as_str().to_string());
    }

    let workload_manifest_sha256 = match &opts.workload_manifest_sha256 {
        Some(h) => h.clone(),
        None => generate_corpus_manifest(opts.seed, 2)?.manifest_sha256,
    };

    let warmup_procedure = warmup_procedure_for(opts.profile, &opts.scenarios);

    Ok(WorkloadParityConfig {
        weights_sha256,
        quantization: opts.quantization.clone(),
        tokenizer_sha256,
        context_lengths,
        concurrency_levels,
        sampling_settings: SamplingParityConfig {
            per_category: per_category_sampling,
            seed: opts.seed,
            seed_formula: "(seed ^ item_id) & 0x7FFF_FFFF".to_string(),
        },
        reasoning_effort_override: effort_override.map(|e| e.as_str().to_string()),
        reasoning_effort_by_category,
        max_tokens,
        workload_manifest_sha256,
        warmup_procedure,
    })
}

/// Captures a comprehensive local host, hardware/driver/OS, workload, and short idle-baseline
/// parity snapshot. Runs all blocking subprocess and streaming SHA-256 work inside `spawn_blocking`.
pub async fn capture_local_parity_snapshot(
    opts: &ParityCaptureOptions,
) -> Result<RuntimeParitySnapshot> {
    let opts_host = opts.clone();
    let (host, workload) = tokio::task::spawn_blocking(move || -> Result<(HostRuntimeSnapshot, WorkloadParityConfig)> {
        let now_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis() as u64;

        let smi = query_nvidia_host_fields();
        let mem_res = read_proc_meminfo_result();
        let (mem_total_mib, mem_available_mib, swap_total_mib, swap_used_mib, hugepages_total, hugepages_size_kb) =
            match mem_res {
                Ok(mem) => (
                    mem.mem_total_mib
                        .map(FieldValue::Present)
                        .unwrap_or_else(|| FieldValue::ProbeFailed("MemTotal missing in /proc/meminfo".into())),
                    mem.mem_available_mib
                        .map(FieldValue::Present)
                        .unwrap_or_else(|| FieldValue::ProbeFailed("MemAvailable missing in /proc/meminfo".into())),
                    mem.swap_total_mib
                        .map(FieldValue::Present)
                        .unwrap_or_else(|| FieldValue::ProbeFailed("SwapTotal missing in /proc/meminfo".into())),
                    mem.swap_used_mib
                        .map(FieldValue::Present)
                        .unwrap_or_else(|| FieldValue::ProbeFailed("SwapFree/SwapTotal missing in /proc/meminfo".into())),
                    mem.hugepages_total
                        .map(FieldValue::Present)
                        .unwrap_or(FieldValue::NotSupportedByHardware),
                    mem.hugepages_size_kb
                        .map(FieldValue::Present)
                        .unwrap_or(FieldValue::NotSupportedByHardware),
                ),
                Err(err) => (
                    FieldValue::ProbeFailed(err.clone()),
                    FieldValue::ProbeFailed(err.clone()),
                    FieldValue::ProbeFailed(err.clone()),
                    FieldValue::ProbeFailed(err.clone()),
                    FieldValue::ProbeFailed(err.clone()),
                    FieldValue::ProbeFailed(err),
                ),
            };

        let host = HostRuntimeSnapshot {
            schema_version: "2.0.0".to_string(),
            captured_at_unix_ms: now_ms,
            host_label: redact_string(&opts_host.host_label),
            kernel_version: read_kernel_version(),
            nvidia_driver_version: smi.nvidia_driver_version,
            cuda_driver_version: query_cuda_driver_version(),
            cuda_toolkit_version: query_cuda_toolkit_version(),
            gpu_name: smi.gpu_name,
            vbios_version: smi.vbios_version,
            gpu_clocks_max_sm_mhz: smi.gpu_clocks_max_sm_mhz,
            gpu_clocks_max_mem_mhz: smi.gpu_clocks_max_mem_mhz,
            gpu_app_clocks_sm_mhz: smi.gpu_app_clocks_sm_mhz,
            gpu_app_clocks_mem_mhz: smi.gpu_app_clocks_mem_mhz,
            power_limit_w: smi.power_limit_w,
            power_default_limit_w: smi.power_default_limit_w,
            power_min_limit_w: smi.power_min_limit_w,
            power_max_limit_w: smi.power_max_limit_w,
            persistence_mode: smi.persistence_mode,
            ecc_mode_current: smi.ecc_mode_current,
            ecc_mode_pending: smi.ecc_mode_pending,
            cpu_governors: read_cpu_governors(),
            thp_enabled: read_thp_field("/sys/kernel/mm/transparent_hugepage/enabled"),
            thp_defrag: read_thp_field("/sys/kernel/mm/transparent_hugepage/defrag"),
            hugepages_total,
            hugepages_size_kb,
            mem_total_mib,
            mem_available_mib,
            swap_total_mib,
            swap_used_mib,
            room_temp_c: opts_host.room_temp_c,
        };

        let workload = build_workload_parity_config(&opts_host)?;
        Ok((host, workload))
    })
    .await??;

    // Short idle baseline probe (default 10s; 0s performs single instant check)
    let mut temps = Vec::new();
    let mut temp_last_err: Option<String> = None;
    let mut bg_procs = BTreeSet::new();
    let mut compute_apps_probe_ok = true;
    let mut compute_apps_probe_error: Option<String> = None;
    let ticks = opts.idle_baseline_secs.max(1);
    for tick in 0..ticks {
        let pids = opts.allowed_server_pids.clone();
        let (temp_res, apps_res) = tokio::task::spawn_blocking(move || {
            (query_gpu_temp_once(), query_compute_apps_once(&pids))
        })
        .await?;

        match temp_res {
            Ok(t) => temps.push(t),
            Err(e) => temp_last_err = Some(e),
        }
        match apps_res {
            Ok(procs) => {
                for p in procs {
                    bg_procs.insert(p);
                }
            }
            Err(e) => {
                compute_apps_probe_ok = false;
                compute_apps_probe_error = Some(e);
            }
        }
        if opts.idle_baseline_secs > 0 && tick + 1 < ticks {
            tokio::time::sleep(Duration::from_secs(1)).await;
        }
    }

    let temp_err = temp_last_err.unwrap_or_else(|| "no GPU temperature samples recorded".to_string());
    let idle_temp_start_c = temps
        .first()
        .copied()
        .map(FieldValue::Present)
        .unwrap_or_else(|| FieldValue::ProbeFailed(temp_err.clone()));
    let idle_temp_mean_c = if temps.is_empty() {
        FieldValue::ProbeFailed(temp_err.clone())
    } else {
        FieldValue::Present(temps.iter().sum::<f64>() / temps.len() as f64)
    };
    let idle_temp_peak_c = temps
        .iter()
        .copied()
        .max_by(|a, b| a.total_cmp(b))
        .map(FieldValue::Present)
        .unwrap_or_else(|| FieldValue::ProbeFailed(temp_err));

    let idle_baseline = IdleBaselineProbe {
        duration_secs: opts.idle_baseline_secs,
        sample_count: temps.len(),
        idle_temp_start_c,
        idle_temp_mean_c,
        idle_temp_peak_c,
        compute_apps_probe_ok,
        compute_apps_probe_error,
        background_gpu_processes: bg_procs.into_iter().collect(),
    };

    Ok(RuntimeParitySnapshot {
        host,
        workload,
        idle_baseline,
    })
}
