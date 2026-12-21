use crate::alerts::{detect_frame_alerts, detect_log_alert, is_active_throttle_reason};
use crate::types::{
    AlertEvent, BenchmarkRun, MetricDiff, NodeSnapshot, NodeSpec, RunComparison,
    RunHardwareSummary, RunPhase, RunReplay,
};
use anyhow::{Context, Result, bail};
use chrono::Utc;
use perence_probe::protocol::{LogEntry, NodeTopology, TelemetryFrame};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::PathBuf;
use uuid::Uuid;

const MAX_FRAMES_PER_NODE: usize = 1800;
const MAX_LOGS_TOTAL: usize = 4000;
const MAX_ALERTS_TOTAL: usize = 500;

struct ActiveRunBuffer {
    run: BenchmarkRun,
    frames: Vec<TelemetryFrame>,
    logs: Vec<LogEntry>,
    alerts: Vec<AlertEvent>,
}

struct NodeEntry {
    snapshot: NodeSnapshot,
    history: VecDeque<TelemetryFrame>,
}

pub struct HubStore {
    runs_dir: PathBuf,
    nodes: BTreeMap<String, NodeEntry>,
    logs: VecDeque<LogEntry>,
    alerts: VecDeque<AlertEvent>,
    active_runs: BTreeMap<String, ActiveRunBuffer>,
    saved_runs: BTreeMap<String, BenchmarkRun>,
    next_alert_id: u64,
    next_log_id: u64,
}

impl HubStore {
    pub fn new(runs_dir: PathBuf) -> Result<Self> {
        fs::create_dir_all(&runs_dir)
            .with_context(|| format!("create runs dir {}", runs_dir.display()))?;

        let mut saved_runs = BTreeMap::new();
        if let Ok(entries) = fs::read_dir(&runs_dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.extension().and_then(|s| s.to_str()) == Some("json")
                    && let Ok(text) = fs::read_to_string(&path)
                    && let Ok(run) = serde_json::from_str::<BenchmarkRun>(&text)
                {
                    saved_runs.insert(run.id.clone(), run);
                }
            }
        }

        Ok(Self {
            runs_dir,
            nodes: BTreeMap::new(),
            logs: VecDeque::with_capacity(MAX_LOGS_TOTAL),
            alerts: VecDeque::with_capacity(MAX_ALERTS_TOTAL),
            active_runs: BTreeMap::new(),
            saved_runs,
            next_alert_id: 1,
            next_log_id: 1,
        })
    }

    fn next_log_id(&mut self) -> u64 {
        let id = self.next_log_id;
        self.next_log_id += 1;
        id
    }

    pub fn upsert_node(&mut self, spec: NodeSpec) -> NodeSnapshot {
        let entry = self.nodes.entry(spec.id.clone()).or_insert_with(|| NodeEntry {
            snapshot: NodeSnapshot {
                id: spec.id.clone(),
                label: spec.label.clone(),
                connected: false,
                last_seen_ms: None,
                transport: spec.transport.clone(),
                error: None,
                topology: None,
                latest: None,
            },
            history: VecDeque::with_capacity(MAX_FRAMES_PER_NODE),
        });
        entry.snapshot.label = spec.label;
        entry.snapshot.transport = spec.transport;
        entry.snapshot.clone()
    }

    pub fn remove_node(&mut self, node_id: &str) -> bool {
        self.nodes.remove(node_id).is_some()
    }

    pub fn set_node_connection(
        &mut self,
        node_id: &str,
        connected: bool,
        error: Option<String>,
    ) -> Option<NodeSnapshot> {
        let entry = self.nodes.get_mut(node_id)?;
        entry.snapshot.connected = connected;
        entry.snapshot.error = error;
        if connected {
            entry.snapshot.last_seen_ms = Some(Utc::now().timestamp_millis());
        }
        Some(entry.snapshot.clone())
    }

    pub fn set_node_topology(&mut self, node_id: &str, topo: NodeTopology) -> Option<NodeSnapshot> {
        let entry = self.nodes.get_mut(node_id)?;
        entry.snapshot.topology = Some(topo);
        entry.snapshot.connected = true;
        entry.snapshot.error = None;
        entry.snapshot.last_seen_ms = Some(Utc::now().timestamp_millis());
        Some(entry.snapshot.clone())
    }

    pub fn get_node_snapshot(&self, node_id: &str) -> Option<NodeSnapshot> {
        self.nodes.get(node_id).map(|e| e.snapshot.clone())
    }

    pub fn list_nodes(&self) -> Vec<NodeSnapshot> {
        self.nodes.values().map(|e| e.snapshot.clone()).collect()
    }

    pub fn history_by_node(&self, max_points: usize) -> BTreeMap<String, Vec<TelemetryFrame>> {
        let mut out = BTreeMap::new();
        for (id, entry) in &self.nodes {
            let skip = entry.history.len().saturating_sub(max_points);
            out.insert(id.clone(), entry.history.iter().skip(skip).cloned().collect());
        }
        out
    }

    pub fn recent_logs(&self, max_logs: usize) -> Vec<LogEntry> {
        let skip = self.logs.len().saturating_sub(max_logs);
        self.logs.iter().skip(skip).cloned().collect()
    }

    pub fn recent_alerts(&self, max_alerts: usize) -> Vec<AlertEvent> {
        let skip = self.alerts.len().saturating_sub(max_alerts);
        self.alerts.iter().skip(skip).cloned().collect()
    }

    pub fn ingest_frame(&mut self, frame: TelemetryFrame) -> Vec<AlertEvent> {
        if let Some(entry) = self.nodes.get_mut(&frame.node_id) {
            entry.snapshot.connected = true;
            entry.snapshot.error = None;
            entry.snapshot.last_seen_ms = Some(frame.ts_ms);
            entry.snapshot.latest = Some(frame.clone());
            if entry.history.len() >= MAX_FRAMES_PER_NODE {
                entry.history.pop_front();
            }
            entry.history.push_back(frame.clone());
        }

        let alerts = detect_frame_alerts(&frame, &mut self.next_alert_id);
        for alert in &alerts {
            if self.alerts.len() >= MAX_ALERTS_TOTAL {
                self.alerts.pop_front();
            }
            self.alerts.push_back(alert.clone());
        }

        for buf in self.active_runs.values_mut() {
            if buf.run.node_id == frame.node_id || buf.run.node_id == "*" {
                buf.frames.push(frame.clone());
                buf.alerts.extend(alerts.iter().cloned());
            }
        }

        alerts
    }

    pub fn ingest_log(&mut self, mut entry: LogEntry) -> (LogEntry, Option<AlertEvent>) {
        entry.id = self.next_log_id();
        if self.logs.len() >= MAX_LOGS_TOTAL {
            self.logs.pop_front();
        }
        self.logs.push_back(entry.clone());

        let alert = detect_log_alert(&entry, &mut self.next_alert_id);
        if let Some(a) = &alert {
            if self.alerts.len() >= MAX_ALERTS_TOTAL {
                self.alerts.pop_front();
            }
            self.alerts.push_back(a.clone());
        }

        for buf in self.active_runs.values_mut() {
            if buf.run.node_id == entry.node_id || buf.run.node_id == "*" {
                buf.logs.push(entry.clone());
                if let Some(a) = &alert {
                    buf.alerts.push(a.clone());
                }
            }
        }
        (entry, alert)
    }

    pub fn start_run(
        &mut self,
        name: String,
        engine: String,
        model: String,
        node_id: String,
        tags: Vec<String>,
    ) -> BenchmarkRun {
        let id = format!(
            "run-{}-{}",
            Utc::now().format("%Y%m%d-%H%M%S"),
            &Uuid::new_v4().simple().to_string()[..6]
        );
        let run = BenchmarkRun {
            id: id.clone(),
            name,
            engine,
            model,
            node_id,
            tags,
            status: "running".to_string(),
            started_ms: Utc::now().timestamp_millis(),
            finished_ms: None,
            phases: Vec::new(),
            metrics: BTreeMap::new(),
            hardware: RunHardwareSummary::default(),
            notes: None,
        };
        self.active_runs.insert(
            id,
            ActiveRunBuffer {
                run: run.clone(),
                frames: Vec::new(),
                logs: Vec::new(),
                alerts: Vec::new(),
            },
        );
        run
    }

    pub fn add_phase(
        &mut self,
        run_id: &str,
        name: String,
        note: Option<String>,
    ) -> Result<BenchmarkRun> {
        let Some(buf) = self.active_runs.get_mut(run_id) else {
            bail!("active run not found: {run_id}");
        };
        buf.run.phases.push(RunPhase {
            name,
            ts_ms: Utc::now().timestamp_millis(),
            note,
        });
        Ok(buf.run.clone())
    }

    pub fn append_run_log(&mut self, run_id: &str, mut entry: LogEntry) -> Result<(LogEntry, Option<AlertEvent>)> {
        if !self.active_runs.contains_key(run_id) {
            bail!("active run not found: {run_id}");
        }
        entry.id = self.next_log_id();
        if self.logs.len() >= MAX_LOGS_TOTAL {
            self.logs.pop_front();
        }
        self.logs.push_back(entry.clone());

        let alert = detect_log_alert(&entry, &mut self.next_alert_id);
        if let Some(a) = &alert {
            if self.alerts.len() >= MAX_ALERTS_TOTAL {
                self.alerts.pop_front();
            }
            self.alerts.push_back(a.clone());
        }

        if let Some(buf) = self.active_runs.get_mut(run_id) {
            buf.logs.push(entry.clone());
            if let Some(a) = &alert {
                buf.alerts.push(a.clone());
            }
        }

        Ok((entry, alert))
    }

    pub fn complete_run(
        &mut self,
        run_id: &str,
        status: String,
        metrics: BTreeMap<String, f64>,
        notes: Option<String>,
    ) -> Result<BenchmarkRun> {
        let Some(mut buf) = self.active_runs.remove(run_id) else {
            bail!("active run not found: {run_id}");
        };
        buf.run.status = status;
        buf.run.finished_ms = Some(Utc::now().timestamp_millis());
        buf.run.metrics = metrics;
        buf.run.notes = notes;
        buf.run.hardware = summarize_hardware(&buf.frames, &buf.alerts);

        self.persist_run(&buf)?;
        self.saved_runs.insert(buf.run.id.clone(), buf.run.clone());
        Ok(buf.run)
    }

    fn persist_run(&self, buf: &ActiveRunBuffer) -> Result<()> {
        let id = &buf.run.id;
        let meta_path = self.runs_dir.join(format!("{id}.json"));
        fs::write(&meta_path, serde_json::to_vec_pretty(&buf.run)?)?;

        write_jsonl(&self.runs_dir.join(format!("{id}.frames.jsonl")), &buf.frames)?;
        write_jsonl(&self.runs_dir.join(format!("{id}.logs.jsonl")), &buf.logs)?;
        write_jsonl(&self.runs_dir.join(format!("{id}.alerts.jsonl")), &buf.alerts)?;
        Ok(())
    }

    pub fn list_runs(&self) -> Vec<BenchmarkRun> {
        let mut all: Vec<BenchmarkRun> = self
            .active_runs
            .values()
            .map(|b| {
                let mut r = b.run.clone();
                r.hardware = summarize_hardware(&b.frames, &b.alerts);
                r
            })
            .chain(self.saved_runs.values().cloned())
            .collect();
        all.sort_by_key(|b| std::cmp::Reverse(b.started_ms));
        all
    }

    pub fn get_run(&self, run_id: &str) -> Option<BenchmarkRun> {
        if let Some(b) = self.active_runs.get(run_id) {
            let mut r = b.run.clone();
            r.hardware = summarize_hardware(&b.frames, &b.alerts);
            return Some(r);
        }
        self.saved_runs.get(run_id).cloned()
    }

    pub fn load_replay(&self, run_id: &str) -> Result<RunReplay> {
        if let Some(buf) = self.active_runs.get(run_id) {
            let mut r = buf.run.clone();
            r.hardware = summarize_hardware(&buf.frames, &buf.alerts);
            return Ok(RunReplay {
                run: r,
                frames: buf.frames.clone(),
                logs: buf.logs.clone(),
                alerts: buf.alerts.clone(),
            });
        }
        let Some(run) = self.saved_runs.get(run_id).cloned() else {
            bail!("run not found: {run_id}");
        };
        let frames = read_jsonl(&self.runs_dir.join(format!("{run_id}.frames.jsonl")))?;
        let logs = read_jsonl(&self.runs_dir.join(format!("{run_id}.logs.jsonl")))?;
        let alerts = read_jsonl(&self.runs_dir.join(format!("{run_id}.alerts.jsonl")))?;
        Ok(RunReplay {
            run,
            frames,
            logs,
            alerts,
        })
    }

    pub fn compare_runs(&self, a_id: &str, b_id: &str) -> Result<RunComparison> {
        let Some(run_a) = self.get_run(a_id) else {
            bail!("run not found: {a_id}");
        };
        let Some(run_b) = self.get_run(b_id) else {
            bail!("run not found: {b_id}");
        };

        let mut keys = BTreeSet::new();
        keys.extend(run_a.metrics.keys().cloned());
        keys.extend(run_b.metrics.keys().cloned());

        let metric_diffs = keys
            .into_iter()
            .map(|name| {
                let a = run_a.metrics.get(&name).copied();
                let b = run_b.metrics.get(&name).copied();
                make_diff(name, a, b)
            })
            .collect();

        let ha = &run_a.hardware;
        let hb = &run_b.hardware;
        let hardware_diffs = vec![
            make_diff("avg_sm_util_pct".into(), Some(ha.avg_sm_util_pct), Some(hb.avg_sm_util_pct)),
            make_diff("avg_power_w".into(), Some(ha.avg_power_w), Some(hb.avg_power_w)),
            make_diff("max_power_w".into(), Some(ha.max_power_w), Some(hb.max_power_w)),
            make_diff("avg_temp_c".into(), Some(ha.avg_temp_c), Some(hb.avg_temp_c)),
            make_diff("max_temp_c".into(), Some(ha.max_temp_c), Some(hb.max_temp_c)),
            make_diff("avg_clock_mhz".into(), Some(ha.avg_clock_mhz), Some(hb.avg_clock_mhz)),
            make_diff("throttle_frames".into(), Some(ha.throttle_frames as f64), Some(hb.throttle_frames as f64)),
        ];

        Ok(RunComparison {
            run_a,
            run_b,
            metric_diffs,
            hardware_diffs,
        })
    }
}

fn make_diff(name: String, a: Option<f64>, b: Option<f64>) -> MetricDiff {
    let (delta, pct_change) = match (a, b) {
        (Some(va), Some(vb)) => {
            let d = vb - va;
            let pct = if va.abs() > 1e-9 {
                Some(((d / va) * 1000.0).round() / 10.0)
            } else {
                None
            };
            (Some((d * 1000.0).round() / 1000.0), pct)
        }
        _ => (None, None),
    };
    MetricDiff {
        name,
        a,
        b,
        delta,
        pct_change,
    }
}

fn summarize_hardware(frames: &[TelemetryFrame], alerts: &[AlertEvent]) -> RunHardwareSummary {
    if frames.is_empty() {
        return RunHardwareSummary {
            total_alerts: alerts.len() as u64,
            ..Default::default()
        };
    }
    let n = frames.len() as f64;
    let mut sum_sm = 0.0;
    let mut max_sm = 0.0f64;
    let mut sum_pwr = 0.0;
    let mut max_pwr = 0.0f64;
    let mut sum_temp = 0.0;
    let mut max_temp = 0.0f64;
    let mut sum_clk = 0.0;
    let mut throttle_frames = 0u64;

    for f in frames {
        sum_sm += f.gpu.sm_util_pct;
        max_sm = max_sm.max(f.gpu.sm_util_pct);
        sum_pwr += f.gpu.power_w;
        max_pwr = max_pwr.max(f.gpu.power_w);
        sum_temp += f.gpu.temp_c;
        max_temp = max_temp.max(f.gpu.temp_c);
        sum_clk += f.gpu.clock_mhz as f64;
        if f.gpu.throttle_reasons.iter().any(|r| is_active_throttle_reason(r)) {
            throttle_frames += 1;
        }
    }

    let r1 = |v: f64| (v * 10.0).round() / 10.0;
    RunHardwareSummary {
        samples: frames.len() as u64,
        avg_sm_util_pct: r1(sum_sm / n),
        max_sm_util_pct: r1(max_sm),
        avg_power_w: r1(sum_pwr / n),
        max_power_w: r1(max_pwr),
        avg_temp_c: r1(sum_temp / n),
        max_temp_c: r1(max_temp),
        avg_clock_mhz: (sum_clk / n).round(),
        throttle_frames,
        total_alerts: alerts.len() as u64,
    }
}

fn write_jsonl<T: serde::Serialize>(path: &PathBuf, items: &[T]) -> Result<()> {
    let f = File::create(path)?;
    let mut w = BufWriter::new(f);
    for item in items {
        serde_json::to_writer(&mut w, item)?;
        w.write_all(b"\n")?;
    }
    w.flush()?;
    Ok(())
}

fn read_jsonl<T: serde::de::DeserializeOwned>(path: &PathBuf) -> Result<Vec<T>> {
    if !path.exists() {
        return Ok(Vec::new());
    }
    let f = File::open(path)?;
    let reader = BufReader::new(f);
    let mut out = Vec::new();
    for line in reader.lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        out.push(serde_json::from_str(&line)?);
    }
    Ok(out)
}
