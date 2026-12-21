use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct NodeTopology {
    pub node_id: String,
    pub hostname: String,
    pub os: String,
    pub arch: String,
    pub vendor: String,
    pub chip_name: String,
    pub gpu_arch: String,
    pub sm_count: u32,
    pub l2_cache_bytes: u64,
    pub memory_type: String,
    pub unified_memory: bool,
    pub memory_total_bytes: u64,
    pub peak_bandwidth_gbps: f64,
    pub cpu_model: String,
    pub cpu_cores: u32,
    pub cpu_p_cores: u32,
    pub cpu_e_cores: u32,
    pub interconnect: String,
    pub interconnect_ports: Vec<String>,
    pub driver_version: Option<String>,
    pub probe_version: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct GpuMetrics {
    pub available: bool,
    pub pcie_rx_kb_s: Option<u32>,
    pub pcie_tx_kb_s: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gpm: Option<GpmMetrics>,
    #[serde(default)]
    pub fan_rpm: [Option<u32>; 2],
    pub sm_util_pct: f64,
    pub mem_ctrl_util_pct: f64,
    pub clock_mhz: u32,
    pub max_clock_mhz: u32,
    pub power_w: f64,
    pub power_limit_w: Option<f64>,
    pub temp_c: f64,
    pub throttle_mask: u64,
    pub throttle_reasons: Vec<String>,
    pub vram_used_bytes: Option<u64>,
    pub vram_total_bytes: Option<u64>,
    pub processes: Vec<GpuProcessInfo>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct GpmMetrics {
    pub sm_active_pct: f64,
    pub sm_occupancy_pct: f64,
    pub tensor_util_pct: f64,
    pub dram_bw_util_pct: f64,
    pub dram_bw_gbps: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct GpuProcessInfo {
    pub pid: u32,
    pub name: String,
    pub gpu_mem_mib: f64,
    pub voluntary_ctxt_switches: u64,
    pub nonvoluntary_ctxt_switches: u64,
    pub minor_faults: u64,
    pub major_faults: u64,
    pub delta_major_faults: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MemoryMetrics {
    pub total_bytes: u64,
    pub used_bytes: u64,
    pub cached_bytes: u64,
    pub available_bytes: u64,
    pub swap_used_bytes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CpuMetrics {
    pub total_util_pct: f64,
    pub per_core_util_pct: Vec<f64>,
    pub core_is_p_core: Vec<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DiskMetrics {
    pub device: String,
    pub read_mb_s: f64,
    pub write_mb_s: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct InterconnectPortMetrics {
    pub name: String,
    pub state: String,
    pub rate: String,
    pub tx_gbps: f64,
    pub rx_gbps: f64,
    pub xmit_wait_delta: u64,
    pub errors_delta: u64,
    pub errors_total: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct InterconnectMetrics {
    pub ports: Vec<InterconnectPortMetrics>,
    pub total_tx_gbps: f64,
    pub total_rx_gbps: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ShmEngineMetrics {
    pub engine: String,
    pub model: String,
    pub timestamp_ns: u64,
    pub l2_pinned_bytes: u64,
    pub l2_owner: String,
    pub kv_used_pages: u32,
    pub kv_total_pages: u32,
    pub prefix_hit_pct: f64,
    pub gdn_slab_mib: f64,
    pub spec_slab_mib: f64,
    pub active_batch: u32,
    pub layer_timings_ms: Vec<f32>,
    pub dflash_accept_hist: Vec<u32>,
    #[serde(default)]
    pub decode_sms: u32,
    #[serde(default)]
    pub prefill_sms: u32,
    #[serde(default)]
    pub host_kv_swap_mib: f64,
    #[serde(default)]
    pub decode_step_ms: f32,
    #[serde(default)]
    pub prefill_step_ms: f32,
    #[serde(default)]
    pub prefill_tok_per_s: f32,
    #[serde(default)]
    pub decode_tok_per_s: f32,
    #[serde(default)]
    pub prefill_tokens_in_flight: u32,
    #[serde(default)]
    pub active_kernel: String,
    #[serde(default)]
    pub cuda_graph_hits: u64,
    #[serde(default)]
    pub cuda_graph_breaks: u64,
    #[serde(default)]
    pub cuda_graph_recaptures: u64,
    #[serde(default)]
    pub cuda_graph_break_reason: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TelemetryFrame {
    pub node_id: String,
    pub ts_ms: i64,
    pub seq: u64,
    pub gpu: GpuMetrics,
    pub memory: MemoryMetrics,
    pub cpu: CpuMetrics,
    pub disk: DiskMetrics,
    pub interconnect: InterconnectMetrics,
    pub shm: Option<ShmEngineMetrics>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct LogEntry {
    pub id: u64,
    pub node_id: String,
    pub ts_ms: i64,
    pub level: String,
    pub source: String,
    pub component: String,
    pub message: String,
    pub fields: BTreeMap<String, serde_json::Value>,
    pub raw: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ProbeMessage {
    Handshake { topology: NodeTopology },
    Telemetry { frame: Box<TelemetryFrame> },
    Log { entry: LogEntry },
}
