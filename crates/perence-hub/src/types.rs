use anyhow::{Result, bail};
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
        #[serde(default)]
        ssh_port: Option<u16>,
        ssh_key: Option<String>,
        remote_port: u16,
    },
    Local,
}

/// Parses a `--node` CLI specification into a [`NodeSpec`].
///
/// Supported schemes:
/// - `ID=ws://host:port/ws` or `ID=wss://...`
/// - `ID=ssh://user@host[:ssh_port][?key=...&ssh_port=...&remote_port=7788]`
pub fn parse_node_arg(arg: &str) -> Result<NodeSpec> {
    let Some((id, target)) = arg.split_once('=') else {
        bail!(
            "--node expects ID=ws://... or ID=ssh://user@host[:ssh_port]?key=...&remote_port=7788"
        );
    };
    if target.starts_with("ws://") || target.starts_with("wss://") {
        return Ok(NodeSpec {
            id: id.to_string(),
            label: id.to_string(),
            transport: NodeTransport::Direct {
                url: target.to_string(),
            },
        });
    }
    if let Some(rest) = target.strip_prefix("ssh://") {
        let (user_host_port, query) = rest.split_once('?').unwrap_or((rest, ""));
        let Some((user, host_part)) = user_host_port.split_once('@') else {
            bail!("ssh target must be ssh://user@host[:ssh_port]");
        };
        let (host, mut ssh_port) = if let Some(bracketed) = host_part.strip_prefix('[') {
            let Some((h, tail)) = bracketed.split_once(']') else {
                bail!("malformed IPv6 host in ssh target: {host_part}");
            };
            let port = tail
                .strip_prefix(':')
                .map(|p| p.parse::<u16>())
                .transpose()?;
            (h, port)
        } else if let Some((h, p)) = host_part.rsplit_once(':') {
            (h, Some(p.parse::<u16>()?))
        } else {
            (host_part, None)
        };
        let mut ssh_key = None;
        let mut remote_port = 7788u16;
        for pair in query.split('&').filter(|s| !s.is_empty()) {
            if let Some((k, v)) = pair.split_once('=') {
                match k {
                    "key" => ssh_key = Some(v.to_string()),
                    "ssh_port" => ssh_port = Some(v.parse()?),
                    "remote_port" | "port" => remote_port = v.parse()?,
                    _ => {}
                }
            }
        }
        return Ok(NodeSpec {
            id: id.to_string(),
            label: id.to_string(),
            transport: NodeTransport::SshTunnel {
                user: user.to_string(),
                host: host.to_string(),
                ssh_port,
                ssh_key,
                remote_port,
            },
        });
    }
    bail!("unsupported node target scheme: {target}")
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
