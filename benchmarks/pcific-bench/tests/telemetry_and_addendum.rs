use bytes::Bytes;
use futures_util::{SinkExt, StreamExt};
use http_body_util::Full;
use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper::{Request, Response, StatusCode};
use hyper_util::rt::TokioIo;
use pcific_bench::config::{Lane, Profile, PUBLIC_SEED};
use pcific_bench::loadgen::{execute_run, RunConfig};
use pcific_bench::metrics::{append_ledger_entry_with_all_digests, sha256_file_hex, ArtifactDigests};
use pcific_bench::parity::{
    FieldValue, HostRuntimeSnapshot, IdleBaselineProbe, RuntimeParitySnapshot,
};
use pcific_bench::report::{audit_directory, regenerate_report_with_options, ReportOptions};
use pcific_bench::telemetry::{
    parse_cpu_stat_snapshot, parse_ncu_csv, parse_nvme_stat_line, parse_nvidia_smi_telemetry_csv,
    parse_proc_vmstat, parse_throttle_bitmask, parse_xid_lines, run_stream_triad_iteration,
    summarize_telemetry, write_thermal_telemetry_csv, CpuStatDelta, HardwareErrorAudit,
    RichTelemetrySample, TelemetrySummaryInputs, ThrottleReading, ThrottleReasons,
    ON_DEVICE_POWER_LABEL,
};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::time::Duration;
use tempfile::tempdir;
use tokio::net::TcpListener;
use tokio_tungstenite::tungstenite::Message;

fn make_clean_sample(
    elapsed_s: f64,
    gpu_temp: f64,
    sm_clk: u32,
    gpu_w: f64,
    soc_w: Option<f64>,
) -> RichTelemetrySample {
    let mut soc_map = BTreeMap::new();
    if let Some(sw) = soc_w {
        soc_map.insert("soc_module_power".to_string(), sw);
    }
    let total_w = match soc_w {
        Some(sw) => Some(gpu_w + sw),
        None => Some(gpu_w),
    };
    RichTelemetrySample {
        timestamp_unix_ms: 1_750_000_000_000 + (elapsed_s * 1000.0) as u64,
        elapsed_s,
        gpu_temp_c: Some(gpu_temp),
        mem_temp_c: Some(gpu_temp + 4.0),
        sm_clock_mhz: Some(sm_clk),
        graphics_clock_mhz: Some(sm_clk),
        mem_clock_mhz: Some(14001),
        max_sm_clock_mhz: Some(2415),
        max_mem_clock_mhz: Some(14001),
        power_draw_w: Some(gpu_w),
        power_limit_w: Some(100.0),
        soc_power_draw_w: soc_w,
        soc_power_sensors: soc_map,
        total_on_device_power_w: total_w,
        power_selection_method: "gpu_plus_non_overlapping_soc_rails".to_string(),
        gpu_util_pct: Some(92.0),
        mem_util_pct: Some(68.0),
        throttle_reading: ThrottleReading::Parsed(ThrottleReasons {
            raw_bitmask: "0x0000000000000000".to_string(),
            ..ThrottleReasons::default()
        }),
        cpu_temp_mean_c: Some(54.0),
        cpu_temp_max_c: Some(58.0),
        cpu_temp_sensor_source: "cpu_sensors".to_string(),
        cpu_freq_mean_mhz: Some(3200.0),
        cpu_freq_min_mhz: Some(2800.0),
        cpu_freq_max_mhz: Some(3600.0),
        cpu_per_core_freq_mhz: vec![3000.0, 3400.0],
        cpu_per_core_util_pct: vec![25.0, 75.0],
        cpu_util_mean_pct: Some(50.0),
        cpu_util_min_pct: Some(25.0),
        cpu_util_max_pct: Some(75.0),
        cpu_busiest_core: Some(1),
        cpu_ctxt_switches_per_s: Some(14_500.0),
        cpu_iowait_pct: Some(1.2),
        mem_used_mib: Some(42_000.0),
        mem_available_mib: Some(86_000.0),
        swap_used_mib: Some(0.0),
        pgmajfault_delta: Some(2),
        pgfault_delta: Some(1200),
        anon_hugepages_mib: Some(4096.0),
        shmem_hugepages_mib: Some(256.0),
        hugepages_used_count: Some(16),
        nvme_read_mib_s: Some(320.5),
        nvme_queue_depth: Some(4),
        nvme_temp_c: Some(46.0),
        nvme_temp_mean_c: Some(45.0),
        ecc_corrected_volatile_total: Some(0),
        ecc_uncorrected_volatile_total: Some(0),
        xid_error_count: None,
        nvml_energy_mj: None,
        ecu_snapshot: None,
    }
}

/// Re-seals a run directory's `method_card.json` hashes and appends a fresh verified ledger entry
/// when a test creates a modified synthetic run in a new root directory.
fn clone_and_reseal_run(
    src_run: &Path,
    dest_root: &Path,
    new_run_id: &str,
    new_thermal_summary: &pcific_bench::telemetry::ThermalSummary,
) -> std::path::PathBuf {
    let dest_dir = dest_root.join(new_run_id);
    fs::create_dir_all(&dest_dir).unwrap();
    for f in [
        "requests.jsonl",
        "thermal_telemetry.csv",
        "runtime_parity_report.json",
    ] {
        fs::copy(src_run.join(f), dest_dir.join(f)).unwrap();
    }
    fs::write(
        dest_dir.join("thermal_summary.json"),
        serde_json::to_string_pretty(new_thermal_summary).unwrap(),
    )
    .unwrap();

    let req_sha = sha256_file_hex(&dest_dir.join("requests.jsonl")).unwrap();
    let ts_sha = sha256_file_hex(&dest_dir.join("thermal_summary.json")).unwrap();
    let csv_sha = sha256_file_hex(&dest_dir.join("thermal_telemetry.csv")).unwrap();
    let pr_sha = sha256_file_hex(&dest_dir.join("runtime_parity_report.json")).unwrap();

    let mut card: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(src_run.join("method_card.json")).unwrap())
            .unwrap();
    card["run_id"] = serde_json::json!(new_run_id);
    card["valid"] = serde_json::json!(new_thermal_summary.run_valid);
    card["invalid_reasons"] = serde_json::json!(new_thermal_summary.invalid_reasons);
    card["invalid_reason"] = if new_thermal_summary.invalid_reasons.is_empty() {
        serde_json::Value::Null
    } else {
        serde_json::json!(new_thermal_summary.invalid_reasons.join("; "))
    };
    card["thermal_comparable"] = serde_json::json!(new_thermal_summary.comparable);
    card["thermal_summary_sha256"] = serde_json::json!(ts_sha);
    card["thermal_telemetry_csv_sha256"] = serde_json::json!(csv_sha);
    card["runtime_parity_report_sha256"] = serde_json::json!(pr_sha);
    fs::write(
        dest_dir.join("method_card.json"),
        serde_json::to_string_pretty(&card).unwrap(),
    )
    .unwrap();

    let card_sha = sha256_file_hex(&dest_dir.join("method_card.json")).unwrap();
    append_ledger_entry_with_all_digests(
        &dest_root.join("ledger.jsonl"),
        new_run_id,
        card["engine_label"].as_str().unwrap_or("engine"),
        "default-neutral",
        new_thermal_summary.run_valid,
        "synthetic-resealed",
        &ArtifactDigests {
            requests_sha256: req_sha,
            method_card_sha256: card_sha,
            thermal_summary_sha256: ts_sha,
            thermal_telemetry_csv_sha256: csv_sha,
            runtime_parity_report_sha256: pr_sha,
        },
    )
    .unwrap();
    dest_dir
}

#[test]
fn throttle_parsers_handle_bitmask_event_reasons_and_legacy_throttle_reasons() {
    let ThrottleReading::Parsed(mask) = parse_throttle_bitmask("0x00000000000001EF") else {
        panic!("expected Parsed bitmask");
    };
    assert!(mask.gpu_idle);
    assert!(mask.applications_clocks_setting);
    assert!(mask.sw_power_cap);
    assert!(mask.hw_slowdown);
    assert!(!mask.sync_boost);
    assert!(mask.sw_thermal_slowdown);
    assert!(mask.hw_thermal_slowdown);
    assert!(mask.hw_power_brake_slowdown);
    assert!(mask.display_clock_setting);

    // Fail closed on [N/A] / [Not Supported] / empty bitmask
    assert_eq!(parse_throttle_bitmask("[N/A]"), ThrottleReading::NotSupported);
    assert_eq!(
        parse_throttle_bitmask("[Not Supported]"),
        ThrottleReading::NotSupported
    );
    assert!(matches!(
        parse_throttle_bitmask(""),
        ThrottleReading::ProbeFailed(_)
    ));

    // Blackwell newer `clocks_event_reasons.*` style CSV line
    let csv_new = "68, 72, 2350, 2350, 14001, 2415, 14001, 88.50, 100.00, 95, 70, 0x0000000000000024, Not Active, Not Active, Active, Not Active, Not Active, Active, Not Active, Not Active, Not Active, 0, 0";
    let parsed_new = parse_nvidia_smi_telemetry_csv(csv_new).expect("parse new format");
    assert_eq!(parsed_new.gpu_temp_c, Some(68.0));
    assert_eq!(parsed_new.mem_temp_c, Some(72.0));
    assert_eq!(parsed_new.sm_clock_mhz, Some(2350));
    let tr_new = parsed_new.throttle_reading.as_parsed().unwrap();
    assert!(tr_new.sw_power_cap);
    assert!(tr_new.sw_thermal_slowdown);
    assert!(!tr_new.hw_thermal_slowdown);
    assert_eq!(parsed_new.ecc_corrected_volatile_total, Some(0));
    assert_eq!(parsed_new.ecc_uncorrected_volatile_total, Some(0));

    // Legacy `clocks_throttle_reasons.*` with [N/A] memory temp and ECC N/A
    let csv_old = "64, [N/A], 2100, 2100, 14001, 2415, 14001, 82.00, 100.00, 90, 60, 0x0000000000000040, Not Active, Not Active, Not Active, Not Active, Not Active, Not Active, Active, Not Active, Not Active, [N/A], [N/A]";
    let parsed_old = parse_nvidia_smi_telemetry_csv(csv_old).expect("parse legacy format");
    assert_eq!(parsed_old.mem_temp_c, None);
    let tr_old = parsed_old.throttle_reading.as_parsed().unwrap();
    assert!(tr_old.hw_thermal_slowdown);
    assert_eq!(parsed_old.ecc_corrected_volatile_total, None);

    // All [Not Supported] throttle columns MUST yield ThrottleReading::NotSupported (never 0x0!)
    let csv_na = "64, [N/A], 2100, 2100, [N/A], 2415, [N/A], 82.00, 100.00, 90, 60, [Not Supported], [Not Supported], [Not Supported], [Not Supported], [Not Supported], [Not Supported], [Not Supported], [Not Supported], [Not Supported], [Not Supported], [N/A], [N/A]";
    let parsed_na = parse_nvidia_smi_telemetry_csv(csv_na).expect("parse na throttle format");
    assert_eq!(parsed_na.throttle_reading, ThrottleReading::NotSupported);
}

#[test]
fn addendum_parsers_for_vmstat_nvme_cpustat_and_xid_work_accurately() {
    let vm1 = parse_proc_vmstat("nr_free_pages 1000\npgfault 50000\npgmajfault 12\n");
    let vm2 = parse_proc_vmstat("nr_free_pages 900\npgfault 52500\npgmajfault 15\n");
    assert_eq!(vm2.pgfault.unwrap() - vm1.pgfault.unwrap(), 2500);
    assert_eq!(vm2.pgmajfault.unwrap() - vm1.pgmajfault.unwrap(), 3);

    // /sys/block/nvme0n1/stat: field 2 = sectors read, field 8 = in_flight
    let s1 = parse_nvme_stat_line("  100 0 2048 50 10 0 100 5 2 80 60").unwrap();
    let s2 = parse_nvme_stat_line("  150 0 6144 90 10 0 100 5 6 120 100").unwrap();
    // delta = 4096 sectors * 512 B = 2 MiB over 1.0 s = 2.0 MiB/s
    let read_mib_s = ((s2.sectors_read - s1.sectors_read) as f64 * 512.0) / (1024.0 * 1024.0);
    assert!((read_mib_s - 2.0).abs() < 1e-6);
    assert_eq!(s2.in_flight, 6);

    let stat1 = parse_cpu_stat_snapshot(
        "cpu  100 0 50 800 50 0 0 0\ncpu0 50 0 25 400 25 0 0 0\ncpu1 50 0 25 400 25 0 0 0\nctxt 10000\n",
    );
    let stat2 = parse_cpu_stat_snapshot(
        "cpu  160 0 90 830 70 0 0 0\ncpu0 60 0 35 425 30 0 0 0\ncpu1 100 0 55 405 40 0 0 0\nctxt 25000\n",
    );
    let delta: CpuStatDelta = stat2.delta_since(&stat1, 1.0);
    assert!((delta.ctxt_switches_per_s.unwrap() - 15_000.0).abs() < 1e-6);
    // Total agg delta = 60+40+30+20 = 150, iowait delta = 20 -> 13.333%
    assert!((delta.iowait_pct.unwrap() - (20.0 / 150.0 * 100.0)).abs() < 0.05);
    assert_eq!(delta.per_core_util_pct.len(), 2);
    assert_eq!(delta.busiest_core, Some(1));
    assert!(delta.per_core_util_pct[1] > delta.per_core_util_pct[0]);

    let dmesg_out = "\
[  12.345] Linux version 6.11.0
[ 401.222] NVRM: Xid (PCI:0000:01:00): 79, pid=1234, name=bench, GPU has fallen off the bus.
[ 402.000] NVRM: Xid (PCI:0000:01:00): 31, pid=1234, MMU Fault
";
    let xids = parse_xid_lines(dmesg_out);
    assert_eq!(xids.len(), 2);
    assert!(xids[0].contains("NVRM: Xid"));
}

#[test]
fn thermal_summary_gates_throttling_hardware_errors_and_on_device_tokens_per_watt() {
    // 1) Clean run -> comparable, valid, accurate tokens/watt with On-Device label
    let clean_samples: Vec<RichTelemetrySample> = (0..10)
        .map(|i| make_clean_sample(i as f64, 65.0 + (i as f64) * 0.5, 2400, 80.0, Some(20.0)))
        .collect();
    let inputs = TelemetrySummaryInputs {
        interval_s: 1.0,
        aggregate_output_tok_s: 200.0,
        room_temp_c: Some(23.0),
        hw_errors: HardwareErrorAudit {
            xid_source: "dmesg".to_string(),
            xid_probe_accessible: Some(true),
            xid_pre_count: 0,
            xid_post_count: 0,
            xid_new_lines: Vec::new(),
            ecc_corrected_pre: Some(0),
            ecc_corrected_post: Some(0),
            ecc_uncorrected_pre: Some(0),
            ecc_uncorrected_post: Some(0),
        },
    };
    let clean_sum = summarize_telemetry(&clean_samples, &inputs);
    assert!(clean_sum.comparable);
    assert!(clean_sum.run_valid);
    assert!(!clean_sum.xid_probe_blind);
    assert_eq!(clean_sum.xid_status, "CLEAN");
    assert_eq!(clean_sum.power_measurement_scope, ON_DEVICE_POWER_LABEL);
    assert!(clean_sum.power_measurement_scope.contains("NOT wall power"));
    // 200 tok/s / 80 W = 2.5 GPU tok/W; 200 / 100 W = 2.0 total on-device tok/W
    assert!((clean_sum.gpu_tokens_per_watt.unwrap() - 2.5).abs() < 1e-6);
    assert!((clean_sum.gpu_plus_soc_tokens_per_watt.unwrap() - 2.0).abs() < 1e-6);
    assert!((clean_sum.total_on_device_tokens_per_watt.unwrap() - 2.0).abs() < 1e-6);
    assert_eq!(clean_sum.pgmajfault_total, 20);
    assert_eq!(clean_sum.pgfault_total, 12_000);
    assert_eq!(clean_sum.room_temp_c, Some(23.0));

    // 2) HW thermal slowdown (> 0 s) -> NOT COMPARABLE
    let mut hw_throt = clean_samples.clone();
    if let ThrottleReading::Parsed(ref mut tr) = hw_throt[5].throttle_reading {
        tr.hw_thermal_slowdown = true;
    }
    hw_throt[5].sm_clock_mhz = Some(1900);
    let throt_sum = summarize_telemetry(&hw_throt, &inputs);
    assert!(!throt_sum.comparable);
    assert!(throt_sum
        .not_comparable_reasons
        .iter()
        .any(|r| r.contains("hw_thermal_slowdown")));
    assert!((throt_sum.sm_clock_max_drop_mhz.unwrap() - 500.0).abs() < 1e-6);

    // 3) SW power cap > 5% with >= 5% clock drop -> NOT COMPARABLE
    let mut pwr_throt = clean_samples.clone();
    for s in pwr_throt.iter_mut().take(3) {
        if let ThrottleReading::Parsed(ref mut tr) = s.throttle_reading {
            tr.sw_power_cap = true;
        }
        s.sm_clock_mhz = Some(2100);
    }
    let pwr_sum = summarize_telemetry(&pwr_throt, &inputs);
    assert!(!pwr_sum.comparable);
    assert!(pwr_sum
        .not_comparable_reasons
        .iter()
        .any(|r| r.contains("sw_power_cap")));

    // 4) New Xid error -> run_valid = false (INVALID)
    let mut xid_inputs = inputs.clone();
    xid_inputs.hw_errors.xid_post_count = 1;
    xid_inputs
        .hw_errors
        .xid_new_lines
        .push("NVRM: Xid (PCI:0000:01:00): 79".to_string());
    let xid_sum = summarize_telemetry(&clean_samples, &xid_inputs);
    assert!(!xid_sum.run_valid);
    assert!(!xid_sum.comparable);
    assert!(xid_sum.invalid_reasons.iter().any(|r| r.contains("Xid")));

    // 5) New ECC error -> run_valid = false (INVALID)
    let mut ecc_inputs = inputs.clone();
    ecc_inputs.hw_errors.ecc_corrected_post = Some(1);
    let ecc_sum = summarize_telemetry(&clean_samples, &ecc_inputs);
    assert!(!ecc_sum.run_valid);
    assert!(ecc_sum.invalid_reasons.iter().any(|r| r.contains("ECC")));

    // 6) CSV serialization writes clean header and rows
    let tmp = tempdir().unwrap();
    let csv_path = tmp.path().join("thermal_telemetry.csv");
    write_thermal_telemetry_csv(&csv_path, &clean_samples).unwrap();
    let csv_text = fs::read_to_string(&csv_path).unwrap();
    let lines: Vec<&str> = csv_text.lines().collect();
    assert_eq!(lines.len(), 11);
    assert!(lines[0].contains("throttle_hw_thermal_slowdown"));
    assert!(lines[0].contains("nvme_read_mib_s"));
    assert!(lines[0].contains("anon_hugepages_mib"));
    assert!(lines[0].contains("cpu_iowait_pct"));
    assert!(lines[0].contains("total_on_device_power_w"));
}

#[test]
fn ncu_csv_ingestion_parses_dram_l2_and_sm_metrics() {
    let ncu_long_csv = "\
\"ID\",\"Kernel Name\",\"Metric Name\",\"Metric Unit\",\"Metric Value\"
\"0\",\"nvfp4_gemv_kernel\",\"dram__throughput.avg.pct_of_peak_sustained_elapsed\",\"%\",\"74.20\"
\"0\",\"nvfp4_gemv_kernel\",\"lts__t_sector_hit_rate.pct\",\"%\",\"61.50\"
\"0\",\"nvfp4_gemv_kernel\",\"sm__throughput.avg.pct_of_peak_sustained_elapsed\",\"%\",\"48.10\"
\"1\",\"gdn_recurrent_kernel\",\"dram__throughput.avg.pct_of_peak_sustained_elapsed\",\"%\",\"82.60\"
\"1\",\"gdn_recurrent_kernel\",\"lts__t_sector_hit_rate.pct\",\"%\",\"55.30\"
\"1\",\"gdn_recurrent_kernel\",\"sm__throughput.avg.pct_of_peak_sustained_elapsed\",\"%\",\"52.90\"
";
    let parsed = parse_ncu_csv(ncu_long_csv).expect("parse ncu long csv");
    assert_eq!(parsed.kernels_sampled, 2);
    assert!((parsed.dram_throughput_pct_peak_mean.unwrap() - 78.4).abs() < 0.01);
    assert!((parsed.dram_throughput_pct_peak_max.unwrap() - 82.6).abs() < 0.01);
    assert!((parsed.l2_sector_hit_rate_pct_mean.unwrap() - 58.4).abs() < 0.01);
    assert!((parsed.sm_throughput_pct_peak_mean.unwrap() - 50.5).abs() < 0.01);
    assert!(parsed
        .sampled_subset_note
        .to_ascii_lowercase()
        .contains("sampled"));
}

#[test]
fn stream_triad_kernel_writes_expected_values_without_elision() {
    let n = 4096usize;
    let mut a = vec![0.0f64; n];
    let b = vec![1.5f64; n];
    let c = vec![2.5f64; n];
    let scalar = 3.0f64;

    let guard = run_stream_triad_iteration(&mut a, &b, &c, scalar);
    assert!((guard - 18.0).abs() < 1e-9);
    for (idx, &val) in a.iter().enumerate() {
        assert!(
            (val - 9.0).abs() < 1e-9,
            "triad output mismatch at index {idx}: got {val}"
        );
    }
}

#[tokio::test]
async fn w1_w6_connects_fresh_when_entering_w_block_after_long_http_scenarios() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();

    tokio::spawn(async move {
        loop {
            let Ok((stream, _)) = listener.accept().await else {
                break;
            };
            tokio::spawn(async move {
                let mut peek = [0u8; 512];
                let n = stream.peek(&mut peek).await.unwrap_or(0);
                let head = String::from_utf8_lossy(&peek[..n]).to_ascii_lowercase();
                if head.contains("upgrade: websocket") {
                    if let Ok(mut ws) = tokio_tungstenite::accept_async(stream).await {
                        let _ = ws
                            .send(Message::Text(
                                r#"{"type":"session.created","capabilities":["live_typing"]}"#
                                    .into(),
                            ))
                            .await;
                        // Server enforces a strict 120ms idle timeout!
                        while let Ok(Some(Ok(msg))) =
                            tokio::time::timeout(Duration::from_millis(120), ws.next()).await
                        {
                            if let Message::Text(txt) = msg
                                && let Ok(v) = serde_json::from_str::<serde_json::Value>(&txt)
                                && v.get("type").and_then(|t| t.as_str())
                                    == Some("response.create")
                            {
                                let _ = ws
                                    .send(Message::Text(
                                        r#"{"type":"response.output_text.delta","delta":"Fresh realtime reply."}"#
                                            .into(),
                                    ))
                                    .await;
                                let _ = ws
                                    .send(Message::Text(
                                        r#"{"type":"response.done","response":{"status":"completed"}}"#
                                            .into(),
                                    ))
                                    .await;
                            }
                        }
                        let _ = ws.close(None).await;
                    }
                } else {
                    let io = TokioIo::new(stream);
                    let svc = service_fn(move |req: Request<hyper::body::Incoming>| async move {
                        let path = req.uri().path().to_string();
                        if path == "/health" {
                            return Ok::<_, hyper::Error>(
                                Response::builder()
                                    .status(StatusCode::OK)
                                    .header("content-type", "application/json")
                                    .header("connection", "close")
                                    .body(Full::new(Bytes::from(r#"{"status":"ok"}"#)))
                                    .unwrap(),
                            );
                        }
                        // Delay HTTP chat completions longer than WS idle timeout (220ms > 120ms)
                        tokio::time::sleep(Duration::from_millis(220)).await;
                        let body = "data: {\"choices\":[{\"delta\":{\"content\":\"Delayed peer reply with enough words.\"},\"finish_reason\":null}]}\n\n\
data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":64,\"completion_tokens\":8}}\n\n\
data: [DONE]\n\n";
                        Ok(Response::builder()
                            .status(StatusCode::OK)
                            .header("content-type", "text/event-stream")
                            .header("connection", "close")
                            .body(Full::new(Bytes::from(body)))
                            .unwrap())
                    });
                    let _ = http1::Builder::new().serve_connection(io, svc).await;
                }
            });
        }
    });

    let tmp = tempdir().unwrap();
    let cfg = RunConfig {
        base_url: format!("http://{addr}"),
        model: "mock-qwen4".into(),
        engine_label: "engine-ws-fresh".into(),
        profile: Profile::Quick,
        lane: Lane::Realtime,
        seed: PUBLIC_SEED,
        ws_path: Some("/v1/realtime".into()),
        scenarios: vec!["B3".into(), "W2".into()],
        out_dir: tmp.path().join("runs_ws_fresh"),
        idle_baseline_secs: 0,
        ..RunConfig::default()
    };

    let run_dir = execute_run(&cfg).await.unwrap();
    let card: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(run_dir.join("method_card.json")).unwrap())
            .unwrap();
    assert_eq!(card["ws_supported"], serde_json::json!(true));
    assert_eq!(
        card["w_turns_succeeded"],
        serde_json::json!(3),
        "W2 must succeed all 3 turns over a fresh WS opened right at W1..W6 entry!"
    );

    // Also verify thermal_telemetry.csv and thermal_summary.json were created and pass hygiene audit
    assert!(run_dir.join("thermal_telemetry.csv").exists());
    assert!(run_dir.join("thermal_summary.json").exists());
    assert!(run_dir.join("runtime_parity_report.json").exists());

    // Attach ncu profile subset and regenerate publishable report
    let ncu_csv = "\
\"ID\",\"Kernel Name\",\"Metric Name\",\"Metric Unit\",\"Metric Value\"
\"0\",\"decode_kernel\",\"dram__throughput.avg.pct_of_peak_sustained_elapsed\",\"%\",\"79.5\"
\"0\",\"decode_kernel\",\"lts__t_sector_hit_rate.pct\",\"%\",\"62.1\"
\"0\",\"decode_kernel\",\"sm__throughput.avg.pct_of_peak_sustained_elapsed\",\"%\",\"51.0\"
";
    let profile_subset = parse_ncu_csv(ncu_csv).unwrap();
    fs::write(
        run_dir.join("profile_subset.json"),
        serde_json::to_string_pretty(&profile_subset).unwrap(),
    )
    .unwrap();

    let rep_dir = tmp.path().join("reports");
    regenerate_report_with_options(
        std::slice::from_ref(&run_dir),
        &rep_dir,
        &ReportOptions::default(),
    )
    .unwrap();
    let md = fs::read_to_string(rep_dir.join("scoreboard.md")).unwrap();
    let html = fs::read_to_string(rep_dir.join("scoreboard.html")).unwrap();
    assert!(md.contains("Thermal, Clocks & Throttling Summary"));
    assert!(md.contains("On-Device Power (NOT wall power)"));
    assert!(md.contains("Sampled Profiler Subset"));
    assert!(md.contains("79.5"));
    assert!(html.contains("Thermal, Clocks &amp; Throttling Summary"));
    assert!(rep_dir.join("thermal_summary.csv").exists());
    assert!(rep_dir.join("thermal_telemetry.csv").exists());

    let findings = audit_directory(tmp.path()).unwrap();
    assert!(
        findings.is_empty(),
        "Generated parity, thermal, CSV, and report artifacts must have 0 hygiene findings: {findings:#?}"
    );
}

#[tokio::test]
async fn compare_flags_not_comparable_on_throttling_and_invalid_on_xid_or_ecc_and_room_temp_na() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        loop {
            let Ok((stream, _)) = listener.accept().await else {
                break;
            };
            tokio::spawn(async move {
                let io = TokioIo::new(stream);
                let svc = service_fn(move |req: Request<hyper::body::Incoming>| async move {
                    let path = req.uri().path().to_string();
                    if path == "/health" {
                        return Ok::<_, hyper::Error>(
                            Response::builder()
                                .status(StatusCode::OK)
                                .header("content-type", "application/json")
                                .header("connection", "close")
                                .body(Full::new(Bytes::from(r#"{"status":"ok"}"#)))
                                .unwrap(),
                        );
                    }
                    let body = "data: {\"choices\":[{\"delta\":{\"content\":\"Valid mock response text with enough words.\"},\"finish_reason\":null}]}\n\n\
data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":64,\"completion_tokens\":8}}\n\n\
data: [DONE]\n\n";
                    Ok(Response::builder()
                        .status(StatusCode::OK)
                        .header("content-type", "text/event-stream")
                        .header("connection", "close")
                        .body(Full::new(Bytes::from(body)))
                        .unwrap())
                });
                let _ = http1::Builder::new().serve_connection(io, svc).await;
            });
        }
    });

    let tmp = tempdir().unwrap();
    let runs_root = tmp.path().join("runs");

    let cfg_a = RunConfig {
        base_url: format!("http://{addr}"),
        model: "mock-qwen4".into(),
        engine_label: "engine-a".into(),
        scenarios: vec!["B3".into()],
        out_dir: runs_root.clone(),
        room_temp_c: None, // Omitted -> must render as N/A
        ..RunConfig::default()
    };

    let mut cfg_b = cfg_a.clone();
    cfg_b.engine_label = "engine-b".into();
    cfg_b.room_temp_c = Some(22.5);

    let run_a = execute_run(&cfg_a).await.unwrap();
    let run_b = execute_run(&cfg_b).await.unwrap();

    // 1) Properly resealed throttled thermal_summary.json -> compare MUST flag NOT COMPARABLE!
    let mut throttled_samples: Vec<RichTelemetrySample> = (0..10)
        .map(|i| make_clean_sample(i as f64, 78.0, 2400, 95.0, Some(15.0)))
        .collect();
    if let ThrottleReading::Parsed(ref mut tr) = throttled_samples[3].throttle_reading {
        tr.hw_thermal_slowdown = true;
    }
    throttled_samples[3].sm_clock_mhz = Some(1800);
    let throt_sum = summarize_telemetry(
        &throttled_samples,
        &TelemetrySummaryInputs {
            interval_s: 1.0,
            aggregate_output_tok_s: 150.0,
            room_temp_c: Some(22.5),
            hw_errors: HardwareErrorAudit {
                xid_source: "dmesg".into(),
                xid_probe_accessible: Some(true),
                ..HardwareErrorAudit::default()
            },
        },
    );
    let throt_root = tmp.path().join("runs_throt");
    let run_b_throt = clone_and_reseal_run(&run_b, &throt_root, "run_b_throt", &throt_sum);

    let cmp_throt_dir = tmp.path().join("cmp_throt");
    regenerate_report_with_options(
        &[run_a.clone(), run_b_throt],
        &cmp_throt_dir,
        &ReportOptions::default(),
    )
    .unwrap();
    let md_t = fs::read_to_string(cmp_throt_dir.join("scoreboard.md")).unwrap();
    let html_t = fs::read_to_string(cmp_throt_dir.join("scoreboard.html")).unwrap();
    assert!(md_t.contains("NOT COMPARABLE"));
    assert!(md_t.contains("NO CONTEST (INCOMPARABLE)"));
    assert!(md_t.contains("22.5 C"));
    assert!(md_t.contains("| N/A |"));
    assert!(html_t.contains("NOT COMPARABLE"));

    // 2) Properly resealed Xid hardware error run -> compare MUST flag INVALID!
    let xid_sum = summarize_telemetry(
        &throttled_samples,
        &TelemetrySummaryInputs {
            interval_s: 1.0,
            aggregate_output_tok_s: 150.0,
            room_temp_c: Some(22.5),
            hw_errors: HardwareErrorAudit {
                xid_source: "dmesg".into(),
                xid_probe_accessible: Some(true),
                xid_pre_count: 0,
                xid_post_count: 1,
                xid_new_lines: vec!["NVRM: Xid (PCI:0000:01:00): 79".into()],
                ecc_corrected_pre: Some(0),
                ecc_corrected_post: Some(0),
                ecc_uncorrected_pre: Some(0),
                ecc_uncorrected_post: Some(0),
            },
        },
    );
    let xid_root = tmp.path().join("runs_xid");
    let run_b_xid = clone_and_reseal_run(&run_b, &xid_root, "run_b_xid", &xid_sum);

    let cmp_xid_dir = tmp.path().join("cmp_xid");
    regenerate_report_with_options(
        &[run_a, run_b_xid],
        &cmp_xid_dir,
        &ReportOptions::default(),
    )
    .unwrap();
    let md_x = fs::read_to_string(cmp_xid_dir.join("scoreboard.md")).unwrap();
    let html_x = fs::read_to_string(cmp_xid_dir.join("scoreboard.html")).unwrap();
    assert!(md_x.contains("INVALID (Hardware / Artifact Error)"));
    assert!(md_x.contains("NVIDIA Xid hardware error"));
    assert!(html_x.contains("INVALID (Hardware / Artifact Error)"));
}

#[test]
fn cli_parity_capture_check_and_attach_profile_subcommands_work_end_to_end() {
    let bin = env!("CARGO_BIN_EXE_pcific-bench");
    let tmp = tempdir().unwrap();
    let snap_a = tmp.path().join("snap_a.json");
    let snap_b = tmp.path().join("snap_b.json");
    let rep_ok = tmp.path().join("parity_ok.json");
    let rep_fail = tmp.path().join("parity_fail.json");

    // Create a minimal weights dir so weights & tokenizer hashes are real (not unspecified)
    let weights_dir = tmp.path().join("weights");
    fs::create_dir_all(&weights_dir).unwrap();
    fs::write(weights_dir.join("shard0.safetensors"), b"weights-bytes").unwrap();
    fs::write(weights_dir.join("tokenizer.json"), r#"{"v":1}"#).unwrap();

    // 1) parity-capture rejects forbidden reasoning_effort="high"
    let bad_cap = std::process::Command::new(bin)
        .args([
            "parity-capture",
            "--out",
            snap_a.to_str().unwrap(),
            "--reasoning-effort",
            "high",
            "--idle-baseline-secs",
            "0",
        ])
        .output()
        .unwrap();
    assert!(
        !bad_cap.status.success(),
        "parity-capture MUST reject reasoning_effort='high'"
    );

    // 2) Valid parity-capture for node-a and node-b (with multiple --allowed-server-pid values!)
    for (out_p, label) in [(&snap_a, "node-a"), (&snap_b, "node-b")] {
        let out = std::process::Command::new(bin)
            .args([
                "parity-capture",
                "--out",
                out_p.to_str().unwrap(),
                "--host-label",
                label,
                "--weights-dir",
                weights_dir.to_str().unwrap(),
                "--quantization",
                "NVFP4",
                "--reasoning-effort",
                "medium",
                "--allowed-server-pid",
                "1001,1002",
                "--idle-baseline-secs",
                "0",
                "--room-temp-c",
                "21.0",
            ])
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "parity-capture failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    // 3) Populate valid Present GPU/host hardware fields on both snapshots (so macOS dev machines
    //    without nvidia-smi can test the passing parity-check CLI path, while raw GPU-less snapshots
    //    genuinely fail closed!)
    for p in [&snap_a, &snap_b] {
        let mut snap: RuntimeParitySnapshot =
            serde_json::from_str(&fs::read_to_string(p).unwrap()).unwrap();
        snap.host = HostRuntimeSnapshot {
            schema_version: "2.0.0".into(),
            captured_at_unix_ms: 1_750_000_000_000,
            host_label: snap.host.host_label,
            kernel_version: FieldValue::Present("6.11.0-nvidia".into()),
            nvidia_driver_version: FieldValue::Present("570.124.06".into()),
            cuda_driver_version: FieldValue::Present("12.8".into()),
            cuda_toolkit_version: FieldValue::Present("12.8".into()),
            gpu_name: FieldValue::Present("NVIDIA GB10".into()),
            vbios_version: FieldValue::Present("97.00.1A.00.01".into()),
            gpu_clocks_max_sm_mhz: FieldValue::Present(2415),
            gpu_clocks_max_mem_mhz: FieldValue::NotSupportedByHardware,
            gpu_app_clocks_sm_mhz: FieldValue::Present(2415),
            gpu_app_clocks_mem_mhz: FieldValue::NotSupportedByHardware,
            power_limit_w: FieldValue::Present(100.0),
            power_default_limit_w: FieldValue::Present(100.0),
            power_min_limit_w: FieldValue::Present(40.0),
            power_max_limit_w: FieldValue::Present(120.0),
            persistence_mode: FieldValue::Present("Enabled".into()),
            ecc_mode_current: FieldValue::NotSupportedByHardware,
            ecc_mode_pending: FieldValue::NotSupportedByHardware,
            cpu_governors: FieldValue::Present(vec!["performance".into()]),
            thp_enabled: FieldValue::Present("madvise".into()),
            thp_defrag: FieldValue::Present("madvise".into()),
            hugepages_total: FieldValue::Present(0),
            hugepages_size_kb: FieldValue::Present(2048),
            mem_total_mib: FieldValue::Present(128_000.0),
            mem_available_mib: FieldValue::Present(120_000.0),
            swap_total_mib: FieldValue::Present(8192.0),
            swap_used_mib: FieldValue::Present(0.0),
            room_temp_c: Some(21.0),
        };
        snap.idle_baseline = IdleBaselineProbe {
            duration_secs: 0,
            sample_count: 1,
            idle_temp_start_c: FieldValue::Present(40.0),
            idle_temp_mean_c: FieldValue::Present(40.0),
            idle_temp_peak_c: FieldValue::Present(40.0),
            compute_apps_probe_ok: true,
            compute_apps_probe_error: None,
            background_gpu_processes: Vec::new(),
        };
        fs::write(p, serde_json::to_string_pretty(&snap).unwrap()).unwrap();
    }

    // 4) parity-check passes when identical with real Present fields
    let ok_chk = std::process::Command::new(bin)
        .args([
            "parity-check",
            "--a",
            snap_a.to_str().unwrap(),
            "--b",
            snap_b.to_str().unwrap(),
            "--out",
            rep_ok.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        ok_chk.status.success(),
        "parity-check should pass: {}",
        String::from_utf8_lossy(&ok_chk.stderr)
    );

    // 5) Mutate quantization in snap_b -> parity-check MUST exit non-zero
    let mut b_val: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&snap_b).unwrap()).unwrap();
    b_val["workload"]["quantization"] = serde_json::json!("FP8");
    fs::write(&snap_b, serde_json::to_string_pretty(&b_val).unwrap()).unwrap();

    let fail_chk = std::process::Command::new(bin)
        .args([
            "parity-check",
            "--a",
            snap_a.to_str().unwrap(),
            "--b",
            snap_b.to_str().unwrap(),
            "--out",
            rep_fail.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        !fail_chk.status.success(),
        "parity-check MUST exit non-zero on quantization mismatch"
    );
    assert!(rep_fail.exists());

    // 6) attach-profile parses ncu CSV into run/profile_subset.json
    let fake_run = tmp.path().join("run_001");
    fs::create_dir_all(&fake_run).unwrap();
    let ncu_path = tmp.path().join("sample.ncu.csv");
    fs::write(
        &ncu_path,
        "\"ID\",\"Kernel Name\",\"Metric Name\",\"Metric Unit\",\"Metric Value\"\n\
\"0\",\"k0\",\"dram__throughput.avg.pct_of_peak_sustained_elapsed\",\"%\",\"71.2\"\n\
\"0\",\"k0\",\"lts__t_sector_hit_rate.pct\",\"%\",\"64.0\"\n\
\"0\",\"k0\",\"sm__throughput.avg.pct_of_peak_sustained_elapsed\",\"%\",\"44.5\"\n",
    )
    .unwrap();

    let attach_out = std::process::Command::new(bin)
        .args([
            "attach-profile",
            "--run",
            fake_run.to_str().unwrap(),
            "--ncu-csv",
            ncu_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        attach_out.status.success(),
        "attach-profile failed: {}",
        String::from_utf8_lossy(&attach_out.stderr)
    );
    let ps_raw = fs::read_to_string(fake_run.join("profile_subset.json")).unwrap();
    assert!(ps_raw.contains("71.2"));
    assert!(ps_raw.contains("64.0"));
}

#[test]
fn nvidia_smi_22col_driver_580_gb10_format_and_display_clock_bitmask() {
    // Live NVIDIA Driver 580.196.07 on GB10 rejects `clocks_event_reasons.display_clock_setting`
    // with exit code 2, so the telemetry query asks for 22 columns (bitmask + 8 individual flags + 2 ECC).
    // Bit 0x100 in the hex bitmask still decodes display_clock_setting, and ECC columns sit at [20, 21].
    let row = "67, N/A, 2171, 2171, [N/A], 3003, [N/A], 36.25, [N/A], 98, 45, 0x0000000000000104, Not Active, Not Active, Active, Not Active, Not Active, Not Active, Not Active, Not Active, 7, 1";
    let sample = pcific_bench::telemetry::parse_nvidia_smi_telemetry_csv(row)
        .expect("22-column driver 580 GB10 row must parse");
    assert_eq!(sample.gpu_temp_c, Some(67.0));
    assert_eq!(sample.sm_clock_mhz, Some(2171));
    assert_eq!(sample.max_sm_clock_mhz, Some(3003));
    assert_eq!(sample.power_draw_w, Some(36.25));
    assert_eq!(sample.ecc_corrected_volatile_total, Some(7));
    assert_eq!(sample.ecc_uncorrected_volatile_total, Some(1));
    match sample.throttle_reading {
        pcific_bench::telemetry::ThrottleReading::Parsed(tr) => {
            assert!(tr.sw_power_cap, "0x004 must set sw_power_cap");
            assert!(
                tr.display_clock_setting,
                "0x100 in active bitmask must set display_clock_setting without querying invalid sub-field"
            );
            assert!(!tr.hw_thermal_slowdown);
        }
        other => panic!("expected Parsed throttle reading, got {other:?}"),
    }

    // Verify neither query string includes the invalid display_clock_setting field.
    let src = include_str!("../src/telemetry.rs");
    assert!(
        !src.contains("clocks_event_reasons.display_clock_setting"),
        "driver 580 rejects clocks_event_reasons.display_clock_setting with exit status 2"
    );
    assert!(
        !src.contains("clocks_throttle_reasons.display_clock_setting"),
        "legacy query must also omit display_clock_setting and decode 0x100 from active bitmask"
    );
}

#[test]
fn ncu_csv_skips_prof_error_and_warning_preamble_lines() {
    let csv = "\
==PROF== Connected to process 23607 (/tmp/qwen4_live_server)
==WARNING== Some non-fatal ncu warning
==ERROR== The application returned an error code (9).
\"ID\",\"Process ID\",\"Kernel Name\",\"Metric Name\",\"Metric Unit\",\"Metric Value\"
\"0\",\"23607\",\"lmhead_nvfp4_w4a4_topk32_v30_sm120\",\"dram__throughput.avg.pct_of_peak_sustained_elapsed\",\"\",\"n/a\"
\"0\",\"23607\",\"lmhead_nvfp4_w4a4_topk32_v30_sm120\",\"lts__t_sector_hit_rate.pct\",\"%\",\"48.5\"
\"0\",\"23607\",\"lmhead_nvfp4_w4a4_topk32_v30_sm120\",\"sm__throughput.avg.pct_of_peak_sustained_elapsed\",\"%\",\"19.2\"
";
    let parsed = pcific_bench::telemetry::parse_ncu_csv(csv)
        .expect("ncu CSV with ==PROF==/==WARNING==/==ERROR== preamble must parse");
    assert_eq!(parsed.kernels_sampled, 1);
    assert_eq!(parsed.dram_throughput_pct_peak_mean, None);
    assert_eq!(parsed.l2_sector_hit_rate_pct_mean, Some(48.5));
    assert_eq!(parsed.sm_throughput_pct_peak_mean, Some(19.2));
}
