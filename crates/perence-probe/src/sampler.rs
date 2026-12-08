use crate::logs::LogTailer;
use crate::nvml::{NvmlBackend, empty_gpu_metrics, sample_nvidia_smi_fallback};
use crate::protocol::{CpuMetrics, DiskMetrics, GpuProcessInfo, LogEntry, NodeTopology, TelemetryFrame};
use crate::shm::read_shm_telemetry;
use crate::sysfs::{
    CpuTicks, DiskCounters, IbCounters, compute_cpu_util, compute_disk_metrics,
    compute_interconnect_metrics, detect_p_core_mask, sample_disk_raw, sample_ib_raw,
    sample_memory, sample_proc_stat_raw,
};
use crate::topology::detect_local_topology;
use chrono::Utc;
use std::collections::HashMap;
use std::path::PathBuf;
use std::time::Instant;

pub struct ProbeSampler {
    node_id: String,
    topology: NodeTopology,
    nvml: Option<NvmlBackend>,
    use_smi_fallback: bool,
    prev_cpu: CpuTicks,
    core_is_p_core: Vec<bool>,
    prev_disk: Option<DiskCounters>,
    prev_ib: HashMap<String, IbCounters>,
    prev_majflt: HashMap<u32, u64>,
    cached_procs: Vec<GpuProcessInfo>,
    last_sample: Instant,
    seq: u64,
    shm_path: Option<PathBuf>,
    log_tailer: LogTailer,
    next_log_id: u64,
}

impl ProbeSampler {
    pub fn new(node_id: String, shm_path: Option<PathBuf>, log_files: Vec<PathBuf>) -> Self {
        let nvml = NvmlBackend::try_load();
        let use_smi_fallback = nvml.is_none() && sample_nvidia_smi_fallback().is_some();
        let topology = detect_local_topology(&node_id, nvml.as_ref().map(|n| n.static_info()));
        let core_is_p_core = detect_p_core_mask(topology.cpu_cores as usize);
        let prev_cpu = sample_proc_stat_raw();
        let prev_disk = sample_disk_raw();
        let prev_ib = sample_ib_raw()
            .into_iter()
            .map(|c| (c.name.clone(), c))
            .collect();
        let mut log_tailer = LogTailer::new(log_files);
        log_tailer.seek_to_end();

        Self {
            node_id,
            topology,
            nvml,
            use_smi_fallback,
            prev_cpu,
            core_is_p_core,
            prev_disk,
            prev_ib,
            prev_majflt: HashMap::new(),
            cached_procs: Vec::new(),
            last_sample: Instant::now(),
            seq: 0,
            shm_path,
            log_tailer,
            next_log_id: 1,
        }
    }

    pub fn topology(&self) -> &NodeTopology {
        &self.topology
    }

    pub fn sample_frame(&mut self) -> TelemetryFrame {
        let now = Instant::now();
        let dt_secs = now.duration_since(self.last_sample).as_secs_f64().max(0.05);
        self.last_sample = now;
        self.seq += 1;

        let refresh_procs = self.seq == 1 || self.seq.is_multiple_of(5);
        let gpu = if let Some(nvml) = &self.nvml {
            nvml.sample(&mut self.prev_majflt, &mut self.cached_procs, refresh_procs)
        } else if self.use_smi_fallback {
            sample_nvidia_smi_fallback().unwrap_or_else(empty_gpu_metrics)
        } else {
            empty_gpu_metrics()
        };

        let memory = sample_memory();

        let curr_cpu = sample_proc_stat_raw();
        let (total_util_pct, per_core_util_pct) = if !curr_cpu.total.is_empty() {
            let res = compute_cpu_util(&self.prev_cpu, &curr_cpu);
            self.prev_cpu = curr_cpu;
            res
        } else {
            sample_macos_cpu_fallback(self.topology.cpu_cores as usize)
        };
        let cpu = CpuMetrics {
            total_util_pct,
            per_core_util_pct,
            core_is_p_core: self.core_is_p_core.clone(),
        };

        let curr_disk = sample_disk_raw();
        let disk = match (&self.prev_disk, &curr_disk) {
            (Some(p), Some(c)) => compute_disk_metrics(p, c, dt_secs),
            (_, Some(c)) => DiskMetrics {
                device: c.device.clone(),
                read_mb_s: 0.0,
                write_mb_s: 0.0,
            },
            _ => DiskMetrics {
                device: "none".to_string(),
                read_mb_s: 0.0,
                write_mb_s: 0.0,
            },
        };
        if curr_disk.is_some() {
            self.prev_disk = curr_disk;
        }

        let curr_ib = sample_ib_raw();
        let interconnect = compute_interconnect_metrics(&self.prev_ib, &curr_ib, dt_secs);
        self.prev_ib = curr_ib.into_iter().map(|c| (c.name.clone(), c)).collect();

        let shm = self
            .shm_path
            .as_deref()
            .and_then(|p| read_shm_telemetry(p).ok().flatten());

        TelemetryFrame {
            node_id: self.node_id.clone(),
            ts_ms: Utc::now().timestamp_millis(),
            seq: self.seq,
            gpu,
            memory,
            cpu,
            disk,
            interconnect,
            shm,
        }
    }

    pub fn poll_logs(&mut self) -> Vec<LogEntry> {
        self.log_tailer.poll(&self.node_id, &mut self.next_log_id)
    }
}

#[cfg(target_os = "macos")]
fn sample_macos_cpu_fallback(cores: usize) -> (f64, Vec<f64>) {
    // Lightweight getloadavg fallback on macOS to avoid spawning subprocesses at 5 Hz.
    let mut load = [0.0f64; 3];
    // SAFETY: libc::getloadavg writes up to 3 f64s.
    let n = unsafe { libc::getloadavg(load.as_mut_ptr(), 3) };
    let pct = if n > 0 && cores > 0 {
        ((load[0] / cores as f64) * 100.0).clamp(0.0, 100.0)
    } else {
        0.0
    };
    let rounded = (pct * 10.0).round() / 10.0;
    (rounded, vec![rounded; cores])
}

#[cfg(not(target_os = "macos"))]
fn sample_macos_cpu_fallback(cores: usize) -> (f64, Vec<f64>) {
    (0.0, vec![0.0; cores])
}
