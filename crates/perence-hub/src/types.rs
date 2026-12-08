use perence_probe::protocol::{LogEntry, NodeTopology, TelemetryFrame};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum NodeTransport {
    Direct {
        url: String,
    },
    SshTunnel {
        user: String,
        host: String,
        ssh_key: Option<String>,
        remote_port: u16,
    },
    Local,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct NodeSpec {
    pub id: String,
    pub label: String,
    pub transport: NodeTransport,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NodeSnapshot {
    pub id: String,
    pub label: String,
    pub connected: bool,
    pub last_seen_ms: Option<i64>,
    pub transport: NodeTransport,
    pub error: Option<String>,
    pub topology: Option<NodeTopology>,
    pub latest: Option<TelemetryFrame>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AlertEvent {
    pub id: u64,
    pub node_id: String,
    pub ts_ms: i64,
    pub severity: String,
    pub category: String,
    pub title: String,
    pub detail: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RunPhase {
    pub name: String,
    pub ts_ms: i64,
    pub note: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq)]
pub struct RunHardwareSummary {
    pub samples: u64,
    pub avg_sm_util_pct: f64,
    pub max_sm_util_pct: f64,
    pub avg_power_w: f64,
    pub max_power_w: f64,
    pub avg_temp_c: f64,
    pub max_temp_c: f64,
    pub avg_clock_mhz: f64,
    pub throttle_frames: u64,
    pub total_alerts: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct BenchmarkRun {
    pub id: String,
    pub name: String,
    pub engine: String,
    pub model: String,
    pub node_id: String,
    pub tags: Vec<String>,
    pub status: String,
    pub started_ms: i64,
    pub finished_ms: Option<i64>,
    pub phases: Vec<RunPhase>,
    pub metrics: BTreeMap<String, f64>,
    pub hardware: RunHardwareSummary,
    pub notes: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunReplay {
    pub run: BenchmarkRun,
    pub frames: Vec<TelemetryFrame>,
    pub logs: Vec<LogEntry>,
    pub alerts: Vec<AlertEvent>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MetricDiff {
    pub name: String,
    pub a: Option<f64>,
    pub b: Option<f64>,
    pub delta: Option<f64>,
    pub pct_change: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunComparison {
    pub run_a: BenchmarkRun,
    pub run_b: BenchmarkRun,
    pub metric_diffs: Vec<MetricDiff>,
    pub hardware_diffs: Vec<MetricDiff>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum HubEvent {
    Bootstrap {
        nodes: Vec<NodeSnapshot>,
        history: BTreeMap<String, Vec<TelemetryFrame>>,
        logs: Vec<LogEntry>,
        alerts: Vec<AlertEvent>,
        runs: Vec<BenchmarkRun>,
    },
    NodeStatus {
        node: Box<NodeSnapshot>,
    },
    Telemetry {
        frame: Box<TelemetryFrame>,
    },
    Log {
        entry: LogEntry,
    },
    Alert {
        alert: AlertEvent,
    },
    RunUpdate {
        run: BenchmarkRun,
    },
}
