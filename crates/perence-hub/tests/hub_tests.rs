use perence_hub::alerts::{detect_frame_alerts, detect_log_alert};
use perence_hub::store::HubStore;
use perence_hub::types::{NodeSpec, NodeTransport};
use perence_probe::protocol::{
    CpuMetrics, DiskMetrics, GpuMetrics, GpuProcessInfo, InterconnectMetrics,
    InterconnectPortMetrics, LogEntry, MemoryMetrics, TelemetryFrame,
};
use std::collections::BTreeMap;
use tempfile::tempdir;

fn make_frame(node_id: &str, seq: u64, temp_c: f64, power_w: f64, reasons: Vec<&str>) -> TelemetryFrame {
    TelemetryFrame {
        node_id: node_id.into(),
        ts_ms: 1_700_000_000_000 + (seq as i64) * 200,
        seq,
        gpu: GpuMetrics {
            available: true,
            pcie_rx_kb_s: Some(12000),
            pcie_tx_kb_s: Some(1300),
            gpm: None,
            fan_rpm: [None; 2],
            sm_util_pct: 82.0,
            mem_ctrl_util_pct: 64.0,
            clock_mhz: 2650,
            max_clock_mhz: 3003,
            power_w,
            power_limit_w: None,
            temp_c,
            throttle_mask: if reasons == vec!["None"] { 0 } else { 4 },
            throttle_reasons: reasons.into_iter().map(String::from).collect(),
            vram_used_bytes: None,
            vram_total_bytes: None,
            processes: vec![GpuProcessInfo {
                pid: 42,
                name: "qwen4_live_server".into(),
                gpu_mem_mib: 22000.0,
                voluntary_ctxt_switches: 100,
                nonvoluntary_ctxt_switches: 5,
                minor_faults: 500,
                major_faults: 2,
                delta_major_faults: if seq == 2 { 2 } else { 0 },
            }],
        },
        memory: MemoryMetrics {
            total_bytes: 121 * 1024 * 1024 * 1024,
            used_bytes: 50 * 1024 * 1024 * 1024,
            cached_bytes: 40 * 1024 * 1024 * 1024,
            available_bytes: 71 * 1024 * 1024 * 1024,
            swap_used_bytes: 0,
        },
        cpu: CpuMetrics {
            total_util_pct: 25.0,
            per_core_util_pct: vec![25.0; 20],
            core_is_p_core: vec![true; 10].into_iter().chain(vec![false; 10]).collect(),
        },
        disk: DiskMetrics {
            device: "nvme0n1".into(),
            read_mb_s: 12.0,
            write_mb_s: 1.5,
        },
        interconnect: InterconnectMetrics {
            ports: vec![InterconnectPortMetrics {
                name: "rocep1s0f1".into(),
                state: "4: ACTIVE".into(),
                rate: "200 Gb/sec (2X NDR)".into(),
                tx_gbps: 14.2,
                rx_gbps: 12.1,
                xmit_wait_delta: 0,
                errors_delta: if seq == 3 { 1 } else { 0 },
                errors_total: if seq >= 3 { 1 } else { 0 },
            }],
            total_tx_gbps: 14.2,
            total_rx_gbps: 12.1,
        },
        shm: None,
    }
}

#[test]
fn alert_detector_flags_throttle_temp_faults_roce_and_error_logs() {
    let mut next_id = 1u64;
    let healthy = make_frame("spark-node-1", 1, 55.0, 45.0, vec!["None"]);
    assert!(detect_frame_alerts(&healthy, &mut next_id).is_empty());

    let hot_throttled = make_frame("spark-node-1", 2, 84.0, 95.0, vec!["SwPowerCap"]);
    let alerts = detect_frame_alerts(&hot_throttled, &mut next_id);
    assert!(alerts.iter().any(|a| a.category == "throttle"));
    assert!(alerts.iter().any(|a| a.category == "thermal"));
    assert!(alerts.iter().any(|a| a.category == "page_fault"));

    let roce_err = make_frame("spark-node-1", 3, 60.0, 50.0, vec!["None"]);
    let alerts2 = detect_frame_alerts(&roce_err, &mut next_id);
    assert!(alerts2.iter().any(|a| a.category == "interconnect"));

    let log = LogEntry {
        id: 1,
        node_id: "spark-node-1".into(),
        ts_ms: 1000,
        level: "ERROR".into(),
        source: "engine".into(),
        component: "decode".into(),
        message: "kv cache exhausted".into(),
        fields: BTreeMap::new(),
        raw: "ERROR decode kv cache exhausted".into(),
    };
    let log_alert = detect_log_alert(&log, &mut next_id).expect("error log emits alert");
    assert_eq!(log_alert.severity, "critical");
}

#[test]
fn run_lifecycle_persistence_replay_and_ab_compare() {
    let dir = tempdir().unwrap();
    let mut store = HubStore::new(dir.path().to_path_buf()).unwrap();
    store.upsert_node(NodeSpec {
        id: "spark-node-1".into(),
        label: "Spark 0799".into(),
        transport: NodeTransport::Direct {
            url: "ws://127.0.0.1:7788/ws".into(),
        },
    });

    let run_a = store.start_run(
        "baseline".into(),
        "perence".into(),
        "Qwen4-35B".into(),
        "spark-node-1".into(),
        vec!["batch7".into()],
    );
    store.add_phase(&run_a.id, "TTFT 40K".into(), None).unwrap();
    store.ingest_frame(make_frame("spark-node-1", 1, 60.0, 65.0, vec!["None"]));
    store.ingest_frame(make_frame("spark-node-1", 2, 62.0, 70.0, vec!["SwPowerCap"]));
    let mut ma = BTreeMap::new();
    ma.insert("decode_tps".into(), 78.5);
    ma.insert("ttft_ms".into(), 640.0);
    let done_a = store
        .complete_run(&run_a.id, "completed".into(), ma, None)
        .unwrap();
    assert_eq!(done_a.hardware.samples, 2);
    assert_eq!(done_a.hardware.throttle_frames, 1);

    let run_b = store.start_run(
        "candidate".into(),
        "perence".into(),
        "Qwen4-35B".into(),
        "spark-node-1".into(),
        vec!["batch7".into()],
    );
    store.ingest_frame(make_frame("spark-node-1", 3, 58.0, 60.0, vec!["None"]));
    let mut mb = BTreeMap::new();
    mb.insert("decode_tps".into(), 94.2);
    mb.insert("ttft_ms".into(), 512.0);
    store
        .complete_run(&run_b.id, "completed".into(), mb, None)
        .unwrap();

    let reloaded = HubStore::new(dir.path().to_path_buf()).unwrap();
    let replay_a = reloaded.load_replay(&run_a.id).unwrap();
    assert_eq!(replay_a.frames.len(), 2);
    assert_eq!(replay_a.run.phases.len(), 1);

    let cmp = reloaded.compare_runs(&run_a.id, &run_b.id).unwrap();
    let tps_diff = cmp
        .metric_diffs
        .iter()
        .find(|d| d.name == "decode_tps")
        .expect("decode_tps diff");
    assert!((tps_diff.delta.unwrap() - 15.7).abs() < 0.01);
    assert!((tps_diff.pct_change.unwrap() - 20.0).abs() < 0.1);
}

#[tokio::test]
async fn live_ws_and_benchmark_runner_end_to_end() {
    use futures_util::StreamExt;
    use perence_hub::api::{HubState, build_hub_router};
    use perence_hub::collector::NodeManager;
    use perence_hub::runner::{RunnerConfig, run_benchmark_command};
    use perence_hub::types::HubEvent;
    use std::sync::Arc;
    use tokio::sync::{Mutex, RwLock, broadcast};
    use tokio_tungstenite::connect_async;

    let dir = tempdir().unwrap();
    let store = Arc::new(RwLock::new(HubStore::new(dir.path().to_path_buf()).unwrap()));
    let (tx, _) = broadcast::channel::<HubEvent>(128);
    let nodes = Arc::new(Mutex::new(NodeManager::new(store.clone(), tx.clone())));
    let state = HubState {
        store: store.clone(),
        nodes,
        tx,
    };

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let app = build_hub_router(state, None);
    let server_task = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let (mut ws, _) = connect_async(format!("ws://{addr}/ws/live")).await.unwrap();
    let first = ws.next().await.unwrap().unwrap();
    let boot: HubEvent = serde_json::from_str(first.to_text().unwrap()).unwrap();
    assert!(matches!(boot, HubEvent::Bootstrap { .. }));

    let exit_code = run_benchmark_command(RunnerConfig {
        hub_url: format!("http://{addr}"),
        name: "e2e-cli-check".into(),
        engine: "perence".into(),
        model: "Qwen4-35B".into(),
        node_id: "spark-node-1".into(),
        tags: vec!["test".into()],
        command: vec![
            "sh".into(),
            "-c".into(),
            "echo '=== TTFT 40K ==='; echo 'INFO decode ttft_ms=540.5 decode_tps=91.2'; echo 'PERENCE_METRICS_JSON:{\"ttft_ms\":540.5,\"decode_tps\":91.2}'".into(),
        ],
    })
    .await
    .unwrap();
    assert_eq!(exit_code, 0);

    let runs = store.read().await.list_runs();
    assert_eq!(runs.len(), 1);
    let run = &runs[0];
    assert_eq!(run.name, "e2e-cli-check");
    assert_eq!(run.status, "completed");
    assert_eq!(run.phases.len(), 1);
    assert_eq!(run.phases[0].name, "TTFT 40K");
    assert_eq!(run.metrics.get("decode_tps"), Some(&91.2));

    let replay = store.read().await.load_replay(&run.id).unwrap();
    assert!(replay.logs.len() >= 3);

    server_task.abort();
}

#[test]
fn ingest_log_returns_globally_unique_hub_assigned_ids() {
    use perence_probe::protocol::LogEntry;
    use std::collections::BTreeMap;

    let dir = tempdir().unwrap();
    let mut store = HubStore::new(dir.path().to_path_buf()).unwrap();
    let probe_entry_a = LogEntry {
        id: 1,
        ts_ms: 1000,
        node_id: "spark-node-1".into(),
        source: "engine".into(),
        level: "INFO".into(),
        component: "server".into(),
        message: "first".into(),
        fields: BTreeMap::new(),
        raw: "INFO server first".into(),
    };
    let probe_entry_b = LogEntry {
        id: 1,
        ts_ms: 2000,
        node_id: "spark-node-1".into(),
        source: "engine".into(),
        level: "WARN".into(),
        component: "scheduler".into(),
        message: "tail spike".into(),
        fields: BTreeMap::new(),
        raw: "WARN scheduler tail spike".into(),
    };

    let (stored_a, alert_a) = store.ingest_log(probe_entry_a);
    let (stored_b, alert_b) = store.ingest_log(probe_entry_b);
    assert_eq!(stored_a.id, 1);
    assert!(alert_a.is_none());
    assert_eq!(stored_b.id, 2);
    assert!(alert_b.is_some());
    assert_eq!(store.recent_logs(10).iter().map(|l| l.id).collect::<Vec<_>>(), vec![1, 2]);
}

#[test]
fn parse_ssh_node_arg_and_tunnel_args_support_custom_ssh_port() {
    use perence_hub::collector::build_ssh_tunnel_args;
    use perence_hub::types::parse_node_arg;

    let with_colon = parse_node_arg(
        "rtx5090=ssh://root@198.51.100.10:39717?key=/tmp/runpod-key&remote_port=7788",
    )
    .unwrap();
    assert_eq!(with_colon.id, "rtx5090");
    assert_eq!(
        with_colon.transport,
        NodeTransport::SshTunnel {
            user: "root".into(),
            host: "198.51.100.10".into(),
            ssh_port: Some(39717),
            ssh_key: Some("/tmp/runpod-key".into()),
            remote_port: 7788,
        }
    );

    let with_query = parse_node_arg(
        "rtx5090=ssh://root@198.51.100.10?ssh_port=39717&key=/tmp/runpod-key&remote_port=7788",
    )
    .unwrap();
    assert_eq!(with_query.transport, with_colon.transport);

    let default_port = parse_node_arg("spark=ssh://ubuntu@198.51.100.20?remote_port=7788").unwrap();
    assert_eq!(
        default_port.transport,
        NodeTransport::SshTunnel {
            user: "ubuntu".into(),
            host: "198.51.100.20".into(),
            ssh_port: None,
            ssh_key: None,
            remote_port: 7788,
        }
    );

    let args = build_ssh_tunnel_args(
        "root",
        "198.51.100.10",
        Some(39717),
        Some("/tmp/runpod-key"),
        17788,
        7788,
    );
    let p_idx = args.iter().position(|a| a == "-p").expect("-p flag present");
    assert_eq!(args[p_idx + 1], "39717");
    let i_idx = args.iter().position(|a| a == "-i").expect("-i flag present");
    assert_eq!(args[i_idx + 1], "/tmp/runpod-key");

    let args_default =
        build_ssh_tunnel_args("ubuntu", "198.51.100.20", None, None, 17788, 7788);
    assert!(!args_default.iter().any(|a| a == "-p"));
}

#[tokio::test]
async fn discover_endpoint_and_first_party_benchmark_parsers_work() {
    use perence_hub::api::{HubState, build_hub_router};
    use perence_hub::collector::NodeManager;
    use perence_hub::runner::{detect_phase_marker, extract_metrics_from_line, http_get_json};
    use perence_hub::types::HubEvent;
    use std::sync::Arc;
    use tokio::sync::{Mutex, RwLock, broadcast};

    assert_eq!(
        detect_phase_marker("[1/9] TTFT ladder (300..40K)"),
        Some("1/9 TTFT ladder (300..40K)".to_string())
    );
    assert_eq!(
        detect_phase_marker("--- [7/9] Cancellations (Mid-Prefill 8K) ---"),
        Some("7/9 Cancellations (Mid-Prefill 8K)".to_string())
    );
    assert_eq!(
        detect_phase_marker("=== C=16 Concurrency ==="),
        Some("C=16 Concurrency".to_string())
    );

    let basalt_pp = extract_metrics_from_line("| pp16384   | 32009 ± 12 |        - |         - |")
        .expect("basalt pp16384");
    assert_eq!(basalt_pp.get("pp16384_tps"), Some(&32009.0));

    let basalt_tg = extract_metrics_from_line("| tg conv   |   558 ± 7 |     66.3 |      2.34 |")
        .expect("basalt tg conv");
    assert_eq!(basalt_tg.get("tg_conv_tps"), Some(&558.0));

    let stage3_c = extract_metrics_from_line("  C=16: median 1307.6 tok/s (p95 TTFT 420.5 ms)")
        .expect("stage3 concurrency line");
    assert_eq!(stage3_c.get("c16_tps"), Some(&1307.6));

    let dir = tempdir().unwrap();
    let mut store_inner = HubStore::new(dir.path().to_path_buf()).unwrap();
    store_inner.upsert_node(NodeSpec {
        id: "rtx-5090".into(),
        label: "RTX 5090".into(),
        transport: NodeTransport::Direct {
            url: "ws://127.0.0.1:7788/ws".into(),
        },
    });
    store_inner.set_node_connection("rtx-5090", true, None);
    let store = Arc::new(RwLock::new(store_inner));
    let (tx, _) = broadcast::channel::<HubEvent>(32);
    let nodes = Arc::new(Mutex::new(NodeManager::new(store.clone(), tx.clone())));
    let app = build_hub_router(HubState { store, nodes, tx }, None);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let disc = http_get_json(&format!("http://{addr}"), "/api/discover")
        .await
        .unwrap();
    assert_eq!(disc["default_node_id"], "rtx-5090");
    assert_eq!(disc["shm_path"], "/dev/shm/perence_telemetry.shm");
    assert!(disc["nodes"].as_array().unwrap().len() == 1);

    server.abort();
}

#[test]
fn forwards_optional_memory_throughput_without_estimating_from_busy_time() {
    let frame = make_frame("memory", 1, 44.0, 110.0, vec![]);
    let mut wire = serde_json::to_value(frame).unwrap();
    assert!(wire["gpu"]["gpm"].is_null());
    wire["gpu"]["gpm"] = serde_json::json!({
        "sm_active_pct": 60.0, "sm_occupancy_pct": 50.0, "tensor_util_pct": 10.0,
        "dram_bw_util_pct": 40.0, "dram_bw_gbps": 671.25
    });
    let parsed: TelemetryFrame = serde_json::from_value(wire.clone()).unwrap();
    assert_eq!(
        serde_json::to_value(parsed).unwrap()["gpu"]["gpm"],
        wire["gpu"]["gpm"]
    );
}

#[test]
fn append_run_log_rejects_unknown_run_id_without_mutating_global_logs_or_alerts() {
    let dir = tempdir().unwrap();
    let mut store = HubStore::new(dir.path().to_path_buf()).unwrap();
    let err = store.append_run_log(
        "missing-run",
        LogEntry {
            id: 0,
            ts_ms: 1_700_000_000_000,
            node_id: "node-1".into(),
            source: "bench".into(),
            component: "engine".into(),
            level: "ERROR".into(),
            message: "CUDA out of memory".into(),
            fields: BTreeMap::new(),
            raw: "ERROR CUDA out of memory".into(),
        },
    );
    assert!(err.is_err());
    assert!(
        store.recent_logs(10).is_empty(),
        "unknown run_id must not pollute global logs"
    );
    assert!(
        store.recent_alerts(10).is_empty(),
        "unknown run_id must not pollute global alerts"
    );
}
