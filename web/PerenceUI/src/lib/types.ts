export interface NodeTopology {
  node_id: string;
  hostname: string;
  os: string;
  arch: string;
  vendor: string;
  chip_name: string;
  gpu_arch: string;
  sm_count: number;
  l2_cache_bytes: number;
  memory_type: string;
  unified_memory: boolean;
  memory_total_bytes: number;
  peak_bandwidth_gbps: number;
  cpu_model: string;
  cpu_cores: number;
  cpu_p_cores: number;
  cpu_e_cores: number;
  interconnect: string;
  interconnect_ports: string[];
  driver_version: string | null;
  probe_version: string;
}

export interface GpuProcessInfo {
  pid: number;
  name: string;
  gpu_mem_mib: number;
  voluntary_ctxt_switches: number;
  nonvoluntary_ctxt_switches: number;
  minor_faults: number;
  major_faults: number;
  delta_major_faults: number;
}

export interface GpmMetrics {
  sm_active_pct: number;
  sm_occupancy_pct: number;
  tensor_util_pct: number;
  dram_bw_util_pct: number;
  dram_bw_gbps: number;
}

export interface GpuMetrics {
  available: boolean;
  sm_util_pct: number;
  mem_ctrl_util_pct: number;
  clock_mhz: number;
  max_clock_mhz: number;
  power_w: number;
  power_limit_w: number | null;
  temp_c: number;
  throttle_mask: number;
  throttle_reasons: string[];
  vram_used_bytes: number | null;
  vram_total_bytes: number | null;
  processes: GpuProcessInfo[];
  gpm?: GpmMetrics | null;
}

export interface MemoryMetrics {
  total_bytes: number;
  used_bytes: number;
  cached_bytes: number;
  available_bytes: number;
  swap_used_bytes: number;
}

export interface CpuMetrics {
  total_util_pct: number;
  per_core_util_pct: number[];
  core_is_p_core: boolean[];
}

export interface DiskMetrics {
  device: string;
  read_mb_s: number;
  write_mb_s: number;
}

export interface InterconnectPortMetrics {
  name: string;
  state: string;
  rate: string;
  tx_gbps: number;
  rx_gbps: number;
  xmit_wait_delta: number;
  errors_delta: number;
  errors_total: number;
}

export interface InterconnectMetrics {
  ports: InterconnectPortMetrics[];
  total_tx_gbps: number;
  total_rx_gbps: number;
}

export interface ShmEngineMetrics {
  engine: string;
  model: string;
  timestamp_ns: number;
  l2_pinned_bytes: number;
  l2_owner: string;
  kv_used_pages: number;
  kv_total_pages: number;
  prefix_hit_pct: number;
  gdn_slab_mib: number;
  spec_slab_mib: number;
  active_batch: number;
  layer_timings_ms: number[];
  dflash_accept_hist: number[];
  decode_sms?: number;
  prefill_sms?: number;
  host_kv_swap_mib?: number;
  decode_step_ms?: number;
  prefill_step_ms?: number;
  prefill_tok_per_s?: number;
  decode_tok_per_s?: number;
  prefill_tokens_in_flight?: number;
  active_kernel?: string;
  cuda_graph_hits?: number;
  cuda_graph_breaks?: number;
  cuda_graph_recaptures?: number;
  cuda_graph_break_reason?: string;
}

export interface TelemetryFrame {
  node_id: string;
  ts_ms: number;
  seq: number;
  gpu: GpuMetrics;
  memory: MemoryMetrics;
  cpu: CpuMetrics;
  disk: DiskMetrics;
  interconnect: InterconnectMetrics;
  shm: ShmEngineMetrics | null;
}

export interface LogEntry {
  id: number;
  node_id: string;
  ts_ms: number;
  level: string;
  source: string;
  component: string;
  message: string;
  fields: Record<string, string | number | boolean | null>;
  raw: string;
}

export interface AlertEvent {
  id: number;
  node_id: string;
  ts_ms: number;
  severity: "warn" | "critical" | string;
  category: string;
  title: string;
  detail: string;
}

export type NodeTransport =
  | { kind: "direct"; url: string }
    | {
        kind: "ssh_tunnel";
        user: string;
        host: string;
        ssh_port?: number | null;
        ssh_key: string | null;
        remote_port: number;
      }
  | { kind: "local" };

export interface NodeSnapshot {
  id: string;
  label: string;
  connected: boolean;
  last_seen_ms: number | null;
  transport: NodeTransport;
  error: string | null;
  topology: NodeTopology | null;
  latest: TelemetryFrame | null;
}

export interface RunPhase {
  name: string;
  ts_ms: number;
  note: string | null;
}

export interface RunHardwareSummary {
  samples: number;
  avg_sm_util_pct: number;
  max_sm_util_pct: number;
  avg_power_w: number;
  max_power_w: number;
  avg_temp_c: number;
  max_temp_c: number;
  avg_clock_mhz: number;
  throttle_frames: number;
  total_alerts: number;
}

export interface BenchmarkRun {
  id: string;
  name: string;
  engine: string;
  model: string;
  node_id: string;
  tags: string[];
  status: string;
  started_ms: number;
  finished_ms: number | null;
  phases: RunPhase[];
  metrics: Record<string, number>;
  hardware: RunHardwareSummary;
  notes: string | null;
}

export interface RunReplay {
  run: BenchmarkRun;
  frames: TelemetryFrame[];
  logs: LogEntry[];
  alerts: AlertEvent[];
}

export interface MetricDiff {
  name: string;
  a: number | null;
  b: number | null;
  delta: number | null;
  pct_change: number | null;
}

export interface RunComparison {
  run_a: BenchmarkRun;
  run_b: BenchmarkRun;
  metric_diffs: MetricDiff[];
  hardware_diffs: MetricDiff[];
}

export type HubEvent =
  | {
      type: "bootstrap";
      nodes: NodeSnapshot[];
      history: Record<string, TelemetryFrame[]>;
      logs: LogEntry[];
      alerts: AlertEvent[];
      runs: BenchmarkRun[];
    }
  | { type: "node_status"; node: NodeSnapshot }
  | { type: "telemetry"; frame: TelemetryFrame }
  | { type: "log"; entry: LogEntry }
  | { type: "alert"; alert: AlertEvent }
  | { type: "run_update"; run: BenchmarkRun };

export type ViewTab = "silicon" | "timeline" | "benchmarks" | "nodes";
export type ThemeMode = "auto" | "light" | "dark";
