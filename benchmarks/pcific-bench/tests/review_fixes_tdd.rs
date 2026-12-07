use bytes::Bytes;
use http_body_util::Full;
use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper::{Request, Response, StatusCode};
use hyper_util::rt::TokioIo;
use pcific_bench::config::{default_category_templates, CategoryId, Profile, PUBLIC_SEED};
use pcific_bench::loadgen::{execute_run, RunConfig};
use pcific_bench::metrics::{
    append_ledger_entry_with_all_digests, sha256_file_hex, verify_ledger_chain, ArtifactDigests,
};
use pcific_bench::parity::{
    build_workload_parity_config, compute_tokenizer_sha256, compute_weights_sha256,
    compute_weights_sha256_with_cache, diff_parity_snapshots, parse_compute_apps_csv,
    CategorySamplingConfig, FieldValue, HostRuntimeSnapshot, IdleBaselineProbe,
    ParityCaptureOptions, ParityCheckPolicy, RuntimeParityReport, RuntimeParitySnapshot,
    SamplingParityConfig, WarmupProcedure, WorkloadParityConfig, SINGLE_HOST_PARITY_STATUS,
};
use pcific_bench::report::{regenerate_report, regenerate_report_with_options, ReportOptions};
use pcific_bench::telemetry::{
    aggregate_on_device_power, csv_escape, diff_xid_lines, parse_nvidia_smi_telemetry_csv,
    run_command_with_timeout, select_cpu_temps, summarize_telemetry, HardwareErrorAudit,
    RichTelemetrySample, TelemetryMonitor, TelemetrySummaryInputs, ThrottleReading,
    ThrottleReasons, ON_DEVICE_POWER_LABEL,
};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tempfile::tempdir;
use tokio::net::TcpListener;

fn sample_valid_snapshot(label: &str) -> RuntimeParitySnapshot {
    let templates = default_category_templates();
    let mut max_tokens = BTreeMap::new();
    let mut per_cat_sampling = BTreeMap::new();
    let mut effort_by_cat = BTreeMap::new();
    for (cat, tpl) in &templates {
        max_tokens.insert(cat.as_str().to_string(), tpl.max_completion_tokens);
        per_cat_sampling.insert(
            cat.as_str().to_string(),
            CategorySamplingConfig {
                temperature: tpl.temperature,
                top_p: tpl.top_p,
                top_k: None,
            },
        );
        effort_by_cat.insert(
            cat.as_str().to_string(),
            tpl.reasoning_effort.as_str().to_string(),
        );
    }

    RuntimeParitySnapshot {
        host: HostRuntimeSnapshot {
            schema_version: "2.0.0".to_string(),
            captured_at_unix_ms: 1_750_000_000_000,
            host_label: label.to_string(),
            kernel_version: FieldValue::Present("6.11.0-1012-nvidia".to_string()),
            nvidia_driver_version: FieldValue::Present("570.124.06".to_string()),
            cuda_driver_version: FieldValue::Present("12.8".to_string()),
            cuda_toolkit_version: FieldValue::Present("12.8".to_string()),
            gpu_name: FieldValue::Present("NVIDIA GB10".to_string()),
            vbios_version: FieldValue::Present("97.00.1A.00.01".to_string()),
            gpu_clocks_max_sm_mhz: FieldValue::Present(2415),
            gpu_clocks_max_mem_mhz: FieldValue::NotSupportedByHardware,
            gpu_app_clocks_sm_mhz: FieldValue::Present(2415),
            gpu_app_clocks_mem_mhz: FieldValue::NotSupportedByHardware,
            power_limit_w: FieldValue::Present(100.0),
            power_default_limit_w: FieldValue::Present(100.0),
            power_min_limit_w: FieldValue::Present(40.0),
            power_max_limit_w: FieldValue::Present(120.0),
            persistence_mode: FieldValue::Present("Enabled".to_string()),
            ecc_mode_current: FieldValue::NotSupportedByHardware,
            ecc_mode_pending: FieldValue::NotSupportedByHardware,
            cpu_governors: FieldValue::Present(vec!["performance".to_string()]),
            thp_enabled: FieldValue::Present("madvise".to_string()),
            thp_defrag: FieldValue::Present("madvise".to_string()),
            hugepages_total: FieldValue::Present(0),
            hugepages_size_kb: FieldValue::Present(2048),
            mem_total_mib: FieldValue::Present(128_000.0),
            mem_available_mib: FieldValue::Present(120_000.0),
            swap_total_mib: FieldValue::Present(8192.0),
            swap_used_mib: FieldValue::Present(0.0),
            room_temp_c: Some(22.0),
        },
        workload: WorkloadParityConfig {
            weights_sha256: "aaaa1111bbbb2222cccc3333dddd4444eeee5555ffff66667777888899990000"
                .to_string(),
            quantization: "NVFP4".to_string(),
            tokenizer_sha256: "1111222233334444555566667777888899990000aaaabbbbccccddddeeeeffff"
                .to_string(),
            context_lengths: vec![256, 1024, 2048, 8192, 131_072],
            concurrency_levels: vec![1, 4, 8, 16],
            sampling_settings: SamplingParityConfig {
                per_category: per_cat_sampling,
                seed: PUBLIC_SEED,
                seed_formula: "(seed ^ item_id) & 0x7FFF_FFFF".to_string(),
            },
            reasoning_effort_override: None,
            reasoning_effort_by_category: effort_by_cat,
            max_tokens,
            workload_manifest_sha256:
                "fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210".to_string(),
            warmup_procedure: WarmupProcedure {
                request_count: 3,
                prompt_tokens: 256,
                max_tokens: 64,
            },
        },
        idle_baseline: IdleBaselineProbe {
            duration_secs: 10,
            sample_count: 10,
            idle_temp_start_c: FieldValue::Present(41.0),
            idle_temp_mean_c: FieldValue::Present(41.5),
            idle_temp_peak_c: FieldValue::Present(42.0),
            compute_apps_probe_ok: true,
            compute_apps_probe_error: None,
            background_gpu_processes: Vec::new(),
        },
    }
}

fn make_clean_telemetry_sample(elapsed_s: f64) -> RichTelemetrySample {
    RichTelemetrySample {
        timestamp_unix_ms: 1_750_000_000_000 + (elapsed_s * 1000.0) as u64,
        elapsed_s,
        gpu_temp_c: Some(62.0),
        sm_clock_mhz: Some(2400),
        power_draw_w: Some(80.0),
        total_on_device_power_w: Some(95.0),
        gpu_util_pct: Some(90.0),
        throttle_reading: ThrottleReading::Parsed(ThrottleReasons {
            raw_bitmask: "0x0000000000000000".to_string(),
            ..ThrottleReasons::default()
        }),
        cpu_temp_mean_c: Some(50.0),
        cpu_temp_max_c: Some(55.0),
        cpu_temp_sensor_source: "cpu_sensors".to_string(),
        ..RichTelemetrySample::default()
    }
}

fn reseal_run_with_artifacts(
    src_run: &Path,
    dest_root: &Path,
    run_id: &str,
    parity_snap: &RuntimeParitySnapshot,
    thermal_summary: &pcific_bench::telemetry::ThermalSummary,
) -> std::path::PathBuf {
    let dest = dest_root.join(run_id);
    fs::create_dir_all(&dest).unwrap();
    fs::copy(src_run.join("requests.jsonl"), dest.join("requests.jsonl")).unwrap();
    fs::copy(
        src_run.join("thermal_telemetry.csv"),
        dest.join("thermal_telemetry.csv"),
    )
    .unwrap();
    let pr = pcific_bench::parity::single_host_parity_report(
        parity_snap,
        &ParityCheckPolicy::default(),
    );
    fs::write(
        dest.join("runtime_parity_report.json"),
        serde_json::to_string_pretty(&pr).unwrap(),
    )
    .unwrap();
    fs::write(
        dest.join("thermal_summary.json"),
        serde_json::to_string_pretty(thermal_summary).unwrap(),
    )
    .unwrap();

    let req_sha = sha256_file_hex(&dest.join("requests.jsonl")).unwrap();
    let ts_sha = sha256_file_hex(&dest.join("thermal_summary.json")).unwrap();
    let csv_sha = sha256_file_hex(&dest.join("thermal_telemetry.csv")).unwrap();
    let pr_sha = sha256_file_hex(&dest.join("runtime_parity_report.json")).unwrap();

    let mut card: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(src_run.join("method_card.json")).unwrap())
            .unwrap();
    card["run_id"] = serde_json::json!(run_id);
    card["valid"] = serde_json::json!(thermal_summary.run_valid);
    card["thermal_comparable"] = serde_json::json!(thermal_summary.comparable);
    card["thermal_summary_sha256"] = serde_json::json!(ts_sha);
    card["thermal_telemetry_csv_sha256"] = serde_json::json!(csv_sha);
    card["runtime_parity_report_sha256"] = serde_json::json!(pr_sha);
    fs::write(
        dest.join("method_card.json"),
        serde_json::to_string_pretty(&card).unwrap(),
    )
    .unwrap();

    let card_sha = sha256_file_hex(&dest.join("method_card.json")).unwrap();
    append_ledger_entry_with_all_digests(
        &dest_root.join("ledger.jsonl"),
        run_id,
        card["engine_label"].as_str().unwrap_or("engine"),
        "default-neutral",
        thermal_summary.run_valid,
        "resealed",
        &ArtifactDigests {
            requests_sha256: req_sha,
            method_card_sha256: card_sha,
            thermal_summary_sha256: ts_sha,
            thermal_telemetry_csv_sha256: csv_sha,
            runtime_parity_report_sha256: pr_sha,
        },
    )
    .unwrap();
    dest
}

#[test]
fn p1_1_and_p2_15_parity_fails_closed_on_unspecified_probe_failed_stale_peer_and_supports_multi_pid()
{
    let policy = ParityCheckPolicy::default();

    // 1) unspecified weights_sha256 on both hosts MUST fail
    let mut a = sample_valid_snapshot("node-a");
    let mut b = sample_valid_snapshot("node-b");
    a.workload.weights_sha256 = "unspecified".to_string();
    b.workload.weights_sha256 = "unspecified".to_string();
    let rep = diff_parity_snapshots(&a, &b, &policy);
    assert!(!rep.passed);

    // 2) ProbeFailed on both hosts for required nvidia_driver_version MUST fail
    let mut a2 = sample_valid_snapshot("node-a");
    let mut b2 = sample_valid_snapshot("node-b");
    a2.host.nvidia_driver_version = FieldValue::ProbeFailed("nvidia-smi missing".into());
    b2.host.nvidia_driver_version = FieldValue::ProbeFailed("nvidia-smi missing".into());
    let rep2 = diff_parity_snapshots(&a2, &b2, &policy);
    assert!(!rep2.passed);

    // 3) compute_apps_probe_ok == false MUST hard-fail even if background_gpu_processes is empty!
    let mut a3 = sample_valid_snapshot("node-a");
    let b3 = sample_valid_snapshot("node-b");
    a3.idle_baseline.compute_apps_probe_ok = false;
    a3.idle_baseline.compute_apps_probe_error = Some("nvidia-smi timed out".into());
    let rep3 = diff_parity_snapshots(&a3, &b3, &policy);
    assert!(!rep3.passed);
    assert!(rep3.mismatches.iter().any(|m| m.field == "compute_apps_probe_ok"));

    // 4) Peer freshness check (P2-15): > max_parity_age_secs MUST fail
    let a4 = sample_valid_snapshot("node-a");
    let mut b4 = sample_valid_snapshot("node-b");
    b4.host.captured_at_unix_ms = a4.host.captured_at_unix_ms + 1801 * 1000;
    let rep4 = diff_parity_snapshots(&a4, &b4, &policy);
    assert!(!rep4.passed);
    assert!(rep4.mismatches.iter().any(|m| m.field == "captured_at_unix_ms"));

    // 5) Multiple allowed server PIDs (P2-15)
    let apps = "101, /usr/bin/server-main, 12000 MiB\n102, /usr/bin/server-worker, 8000 MiB\n999, /usr/bin/rogue, 500 MiB\n";
    let filtered = parse_compute_apps_csv(apps, &[101, 102]);
    assert_eq!(filtered.len(), 1);
    assert!(filtered[0].contains("rogue"));
}

#[test]
fn p1_3_workload_parity_derives_real_templates_n128k_and_effort_map() {
    let opts = ParityCaptureOptions {
        profile: Profile::Quick,
        reasoning_effort: None,
        ..ParityCaptureOptions::default()
    };
    let w = build_workload_parity_config(&opts).unwrap();
    assert!(w.context_lengths.contains(&131_072));
    assert!(w.context_lengths.contains(&8192));
    assert_eq!(w.concurrency_levels, vec![1, 4, 8, 16]);

    // Real per-category template sampling (Cat01 has temp 0.2 / top_p 0.95, Cat05 has temp 0.0 / top_p 1.0)
    let cat01_s = w
        .sampling_settings
        .per_category
        .get(CategoryId::Cat01BusinessChat.as_str())
        .unwrap();
    assert!((cat01_s.temperature - 0.2).abs() < 1e-9);
    assert!((cat01_s.top_p - 0.95).abs() < 1e-9);
    assert_eq!(cat01_s.top_k, None);

    // When omitted, per-category effort map matches default templates (Cat01=low, Cat03=medium)
    assert_eq!(w.reasoning_effort_override, None);
    assert_eq!(
        w.reasoning_effort_by_category
            .get(CategoryId::Cat01BusinessChat.as_str())
            .map(String::as_str),
        Some("low")
    );
    assert_eq!(
        w.reasoning_effort_by_category
            .get(CategoryId::Cat03LongRag.as_str())
            .map(String::as_str),
        Some("medium")
    );

    // When pinned to "medium", all categories become "medium"
    let opts_med = ParityCaptureOptions {
        reasoning_effort: Some("medium".into()),
        ..opts.clone()
    };
    let w_med = build_workload_parity_config(&opts_med).unwrap();
    assert_eq!(w_med.reasoning_effort_override.as_deref(), Some("medium"));
    assert!(w_med.reasoning_effort_by_category.values().all(|v| v == "medium"));

    // "high" MUST be rejected
    let opts_high = ParityCaptureOptions {
        reasoning_effort: Some("high".into()),
        ..opts
    };
    assert!(build_workload_parity_config(&opts_high).is_err());
}

#[test]
fn p1_4_weights_sha256_hashes_middle_bytes_uses_cache_and_tokenizer_includes_chat_template() {
    let dir = tempdir().unwrap();
    let cache_file = dir.path().join("test_weights.cache");
    let mut payload = vec![0x42u8; 300 * 1024];
    fs::write(dir.path().join("shard0.safetensors"), &payload).unwrap();
    let h1 = compute_weights_sha256_with_cache(dir.path(), Some(&cache_file)).unwrap();
    assert!(cache_file.exists(), "cache file should be written");
    let cache_text = fs::read_to_string(&cache_file).unwrap();
    assert!(
        !cache_text.contains("shard0.safetensors"),
        "cache file must hash canonical paths so zero PII/paths are persisted"
    );

    // Flip a single byte right in the middle (offset 150 KiB)
    payload[150 * 1024] ^= 0xFF;
    fs::write(dir.path().join("shard0.safetensors"), &payload).unwrap();
    let h2 = compute_weights_sha256(dir.path()).unwrap();
    assert_ne!(
        h1, h2,
        "full streaming SHA-256 MUST detect middle-of-shard byte changes!"
    );

    // chat_template.jinja must affect tokenizer_sha256
    fs::write(dir.path().join("tokenizer.json"), r#"{"v":1}"#).unwrap();
    fs::write(dir.path().join("tokenizer_config.json"), r#"{"max":131072}"#).unwrap();
    let t1 = compute_tokenizer_sha256(dir.path()).unwrap();
    fs::write(dir.path().join("chat_template.jinja"), "{{ messages }}").unwrap();
    let t2 = compute_tokenizer_sha256(dir.path()).unwrap();
    assert_ne!(
        t1, t2,
        "chat_template.jinja MUST be included in tokenizer_sha256!"
    );
}

#[test]
fn p1_5_p2_11_p2_12_p2_13_p2_14_p2_9_telemetry_unit_invariants() {
    let clean_inputs = TelemetrySummaryInputs {
        interval_s: 1.0,
        aggregate_output_tok_s: 100.0,
        room_temp_c: None,
        hw_errors: HardwareErrorAudit {
            xid_source: "dmesg".to_string(),
            xid_probe_accessible: Some(true),
            ..HardwareErrorAudit::default()
        },
    };

    // P1-5: Zero samples MUST NOT be comparable!
    let empty_sum = summarize_telemetry(&[], &clean_inputs);
    assert!(!empty_sum.comparable);
    assert!(empty_sum
        .not_comparable_reasons
        .iter()
        .any(|r| r.contains("no GPU telemetry samples recorded")));

    // P1-5: [Not Supported] throttle columns MUST NOT count as verified/comparable!
    let csv_na = "64, [N/A], 2100, 2100, [N/A], 2415, [N/A], 82.00, 100.00, 90, 60, [Not Supported], [Not Supported], [Not Supported], [Not Supported], [Not Supported], [Not Supported], [Not Supported], [Not Supported], [Not Supported], [Not Supported], [N/A], [N/A]";
    let parsed_na = parse_nvidia_smi_telemetry_csv(csv_na).unwrap();
    assert_eq!(parsed_na.throttle_reading, ThrottleReading::NotSupported);
    let mut na_sample = make_clean_telemetry_sample(0.0);
    na_sample.throttle_reading = ThrottleReading::NotSupported;
    let na_sum = summarize_telemetry(&[na_sample], &clean_inputs);
    assert!(!na_sum.comparable);

    // P1-5: Blind Xid probe (unavailable or xid_probe_accessible=false) MUST NOT be comparable!
    let s0 = make_clean_telemetry_sample(0.0);
    let s1 = make_clean_telemetry_sample(4.0);
    let s2 = make_clean_telemetry_sample(5.0);
    let blind_inputs = TelemetrySummaryInputs {
        interval_s: 1.0,
        aggregate_output_tok_s: 100.0,
        room_temp_c: None,
        hw_errors: HardwareErrorAudit {
            xid_source: "journalctl".to_string(),
            xid_probe_accessible: Some(false),
            ..HardwareErrorAudit::default()
        },
    };
    let blind_sum = summarize_telemetry(&[s0.clone(), s1.clone(), s2.clone()], &blind_inputs);
    assert!(!blind_sum.comparable);
    assert!(blind_sum.xid_probe_blind);
    assert_eq!(blind_sum.xid_status, "UNVERIFIED (kernel log restricted)");

    // P2-11: Uneven elapsed_s [0.0, 4.0, 5.0] with sample 0 throttled -> 4.0 s, NOT 1.0 s!
    let mut s0_throt = s0;
    if let ThrottleReading::Parsed(ref mut tr) = s0_throt.throttle_reading {
        tr.sw_thermal_slowdown = true;
    }
    let uneven_sum = summarize_telemetry(&[s0_throt, s1, s2], &clean_inputs);
    let sw_s = *uneven_sum
        .throttled_seconds_by_reason
        .get("sw_thermal_slowdown")
        .unwrap_or(&0.0);
    assert!(
        (sw_s - 4.0).abs() < 0.05,
        "throttled seconds must use actual elapsed dt (expected ~4.0s, got {sw_s}s)"
    );

    // P2-12: Multiset Xid diff catches new Xid even when ring buffer wraps (post.len() < pre.len())
    let pre = vec![
        "[  10.000] NVRM: Xid (PCI:0000:01:00): 13 old-a".to_string(),
        "[  11.000] NVRM: Xid (PCI:0000:01:00): 13 old-b".to_string(),
        "[  12.000] NVRM: Xid (PCI:0000:01:00): 13 old-c".to_string(),
    ];
    let post = vec![
        "[  12.000] NVRM: Xid (PCI:0000:01:00): 13 old-c".to_string(),
        "[ 900.000] NVRM: Xid (PCI:0000:01:00): 79 new-crash".to_string(),
    ];
    let diff = diff_xid_lines(&pre, &post);
    assert_eq!(diff.len(), 1);
    assert!(diff[0].contains("79 new-crash"));

    // P2-13a: On-device power avoids double-counting nested VDD_IN + sub-rails
    let mut nested = BTreeMap::new();
    nested.insert("ina3221:VDD_IN".to_string(), 115.0);
    nested.insert("ina3221:VDD_GPU_SOC".to_string(), 80.0);
    nested.insert("ina3221:VDD_CPU_CV".to_string(), 25.0);
    let agg_in = aggregate_on_device_power(Some(78.0), &nested);
    assert!((agg_in.total_on_device_power_w.unwrap() - 115.0).abs() < 1e-6);
    assert!((agg_in.soc_non_overlapping_power_w.unwrap() - 37.0).abs() < 1e-6);

    // P2-13a: On-device power excludes GPU duplicate & nested RAPL child rails when package rail exists
    let mut rapl = BTreeMap::new();
    rapl.insert("rapl:package-0".to_string(), 35.0);
    rapl.insert("rapl:core".to_string(), 22.0);
    rapl.insert("rapl:dram".to_string(), 8.0);
    rapl.insert("nvidia:gpu_power".to_string(), 80.0);
    let agg_rapl = aggregate_on_device_power(Some(80.0), &rapl);
    assert!((agg_rapl.soc_non_overlapping_power_w.unwrap() - 35.0).abs() < 1e-6);
    assert!((agg_rapl.total_on_device_power_w.unwrap() - 115.0).abs() < 1e-6);

    // P2-13b: CPU temp filtering excludes GPU/NVMe/WiFi/board/ambient when CPU sensors exist
    let zones = vec![
        ("iwlwifi_1".to_string(), 35.0),
        ("board_ambient".to_string(), 28.0),
        ("gpu-thermal".to_string(), 75.0),
        ("x86_pkg_temp".to_string(), 60.0),
        ("cpu-thermal".to_string(), 64.0),
    ];
    let (mean_c, max_c, src) = select_cpu_temps(&zones, &[]);
    assert_eq!(src, "cpu_sensors");
    assert!((mean_c.unwrap() - 62.0).abs() < 1e-6);
    assert!((max_c.unwrap() - 64.0).abs() < 1e-6);

    // Fallback label when no CPU sensors match
    let fallback_zones = vec![("custom_zone0".to_string(), 44.0)];
    let (fb_mean, _, fb_src) = select_cpu_temps(&fallback_zones, &[]);
    assert_eq!(fb_src, "fallback_non_cpu_zones");
    assert!((fb_mean.unwrap() - 44.0).abs() < 1e-6);

    // P2-14: RFC 4180 CSV escaping
    assert_eq!(csv_escape("plain"), "plain");
    assert_eq!(csv_escape(r#"eng,"quoted""#), r#""eng,""quoted""""#);
    assert_eq!(csv_escape("line1\nline2"), "\"line1\nline2\"");

    // P2-9: Subprocess timeout kills hung process promptly instead of hanging forever
    let t0 = Instant::now();
    let res = run_command_with_timeout("sh", &["-c", "sleep 30"], Duration::from_millis(150));
    assert!(res.is_err(), "hung subprocess MUST time out");
    assert!(
        t0.elapsed() < Duration::from_secs(2),
        "timeout must kill promptly, took {:?}",
        t0.elapsed()
    );
    assert_eq!(ON_DEVICE_POWER_LABEL, "On-Device Power (NOT wall power)");
}

#[tokio::test]
async fn p2_10_record_ecu_snapshot_does_not_inject_into_periodic_throttle_samples() {
    let run_start = Instant::now();
    let mon = TelemetryMonitor::start(run_start, 500).await;
    mon.record_ecu_snapshot(run_start, serde_json::json!({"mode": "balanced"}))
        .await;
    mon.record_ecu_snapshot(run_start, serde_json::json!({"mode": "turbo"}))
        .await;
    let (samples, ecu_events, _summary) = mon.stop_and_summarize(100.0, None).await;
    assert_eq!(ecu_events.len(), 2);
    assert!(
        samples.iter().all(|s| s.ecu_snapshot.is_none()),
        "ECU snapshots must NOT be injected into periodic throttle samples"
    );
}

#[tokio::test]
async fn p1_2_p1_3_p1_7_p2_14_e2e_single_host_compare_parity_warmup_effort_ledger_and_csv() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let seen_bodies: Arc<Mutex<Vec<serde_json::Value>>> = Arc::new(Mutex::new(Vec::new()));
    let seen_c = Arc::clone(&seen_bodies);

    tokio::spawn(async move {
        loop {
            let Ok((stream, _)) = listener.accept().await else {
                break;
            };
            let bodies_c = Arc::clone(&seen_c);
            tokio::spawn(async move {
                let io = TokioIo::new(stream);
                let svc = service_fn(move |req: Request<hyper::body::Incoming>| {
                    let bodies_inner = Arc::clone(&bodies_c);
                    async move {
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
                        use http_body_util::BodyExt as _;
                        let bytes = req.into_body().collect().await.unwrap().to_bytes();
                        if let Ok(v) = serde_json::from_slice::<serde_json::Value>(&bytes) {
                            bodies_inner.lock().unwrap().push(v);
                        }
                        let body = "data: {\"choices\":[{\"delta\":{\"content\":\"Valid mock response with enough words.\"},\"finish_reason\":null}]}\n\n\
data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":64,\"completion_tokens\":8}}\n\n\
data: [DONE]\n\n";
                        Ok(Response::builder()
                            .status(StatusCode::OK)
                            .header("content-type", "text/event-stream")
                            .header("connection", "close")
                            .body(Full::new(Bytes::from(body)))
                            .unwrap())
                    }
                });
                let _ = http1::Builder::new().serve_connection(io, svc).await;
            });
        }
    });

    let tmp = tempdir().unwrap();
    let runs_root = tmp.path().join("runs");
    let cfg = RunConfig {
        base_url: format!("http://{addr}"),
        model: "mock-qwen4".into(),
        engine_label: r#"eng,"quoted""#.into(),
        scenarios: vec!["B3".into()],
        out_dir: runs_root.clone(),
        reasoning_effort: Some("medium".into()),
        idle_baseline_secs: 0,
        ..RunConfig::default()
    };
    let run_dir = execute_run(&cfg).await.unwrap();

    // P1-3: Warmup (3 requests with max_completion_tokens=64) + B3 (3 requests) = 6 total,
    // and ALL requests must carry overridden reasoning_effort="medium"!
    let bodies = seen_bodies.lock().unwrap().clone();
    assert!(
        bodies.len() >= 6,
        "expected >=3 warmup + 3 B3 requests, got {}",
        bodies.len()
    );
    assert_eq!(bodies[0]["max_completion_tokens"], serde_json::json!(64));
    assert_eq!(bodies[1]["max_completion_tokens"], serde_json::json!(64));
    assert_eq!(bodies[2]["max_completion_tokens"], serde_json::json!(64));
    for (idx, b) in bodies.iter().enumerate() {
        assert_eq!(
            b["reasoning_effort"],
            serde_json::json!("medium"),
            "request {idx} MUST send overridden reasoning_effort='medium'"
        );
    }

    // P1-2: Single-host report MUST NOT say `PASS | single-host-capture`
    let rep_dir = tmp.path().join("rep");
    regenerate_report_with_options(
        std::slice::from_ref(&run_dir),
        &rep_dir,
        &ReportOptions::default(),
    )
    .unwrap();
    let md = fs::read_to_string(rep_dir.join("scoreboard.md")).unwrap();
    assert!(
        !md.contains("| PASS | single-host-capture"),
        "single-host mode MUST NEVER print PASS | single-host-capture:\n{md}"
    );
    assert!(
        md.contains(SINGLE_HOST_PARITY_STATUS),
        "single-host mode MUST report {SINGLE_HOST_PARITY_STATUS}:\n{md}"
    );

    // P2-14: CSV must RFC 4180 escape engine_label containing comma & quotes
    let csv = fs::read_to_string(rep_dir.join("thermal_summary.csv")).unwrap();
    assert!(
        csv.contains("\"eng,\"\"quoted\"\"\""),
        "CSV must RFC 4180 escape quotes and commas in engine_label:\n{csv}"
    );

    // P1-2: `compare` runs FULL strict parity diff across Run A and Run B's embedded snapshots!
    let clean_samples: Vec<RichTelemetrySample> = (0..4)
        .map(|i| make_clean_telemetry_sample(i as f64))
        .collect();
    let clean_ts = summarize_telemetry(
        &clean_samples,
        &TelemetrySummaryInputs {
            interval_s: 1.0,
            aggregate_output_tok_s: 200.0,
            room_temp_c: Some(22.0),
            hw_errors: HardwareErrorAudit {
                xid_source: "dmesg".into(),
                xid_probe_accessible: Some(true),
                ..HardwareErrorAudit::default()
            },
        },
    );
    let snap_a = sample_valid_snapshot("node-a");
    let mut snap_b = sample_valid_snapshot("node-b");
    snap_b.host.nvidia_driver_version = FieldValue::Present("565.00.00".into());

    let cmp_root = tmp.path().join("cmp_runs");
    let r_a = reseal_run_with_artifacts(&run_dir, &cmp_root, "run_a", &snap_a, &clean_ts);
    let r_b = reseal_run_with_artifacts(&run_dir, &cmp_root, "run_b", &snap_b, &clean_ts);
    let cmp_out = tmp.path().join("cmp_out");
    regenerate_report(&[r_a, r_b], &cmp_out).unwrap();
    let cmp_md = fs::read_to_string(cmp_out.join("scoreboard.md")).unwrap();
    assert!(
        cmp_md.contains("PARITY FAIL") && cmp_md.contains("NOT COMPARABLE"),
        "compare MUST surface cross-run parity mismatch as PARITY FAIL / NOT COMPARABLE:\n{cmp_md}"
    );
    assert!(cmp_md.contains("nvidia_driver_version"));
    let cross_rep: RuntimeParityReport = serde_json::from_str(
        &fs::read_to_string(cmp_out.join("cross_run_parity_report.json")).unwrap(),
    )
    .unwrap();
    assert!(!cross_rep.passed);

    // P1-7: Missing or corrupt side file MUST flag INVALID / NOT COMPARABLE (never silently pass)
    let missing_root = tmp.path().join("missing_side");
    let missing_dir = missing_root.join("run_missing_ts");
    fs::create_dir_all(&missing_dir).unwrap();
    fs::copy(run_dir.join("requests.jsonl"), missing_dir.join("requests.jsonl")).unwrap();
    let mut card_no_hash: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(run_dir.join("method_card.json")).unwrap())
            .unwrap();
    card_no_hash["run_id"] = serde_json::json!("run_missing_ts");
    card_no_hash["thermal_summary_sha256"] = serde_json::Value::Null;
    card_no_hash["runtime_parity_report_sha256"] = serde_json::Value::Null;
    card_no_hash["thermal_telemetry_csv_sha256"] = serde_json::Value::Null;
    fs::write(
        missing_dir.join("method_card.json"),
        serde_json::to_string_pretty(&card_no_hash).unwrap(),
    )
    .unwrap();
    let m_req_sha = sha256_file_hex(&missing_dir.join("requests.jsonl")).unwrap();
    let m_card_sha = sha256_file_hex(&missing_dir.join("method_card.json")).unwrap();
    append_ledger_entry_with_all_digests(
        &missing_root.join("ledger.jsonl"),
        "run_missing_ts",
        "eng",
        "default-neutral",
        true,
        "missing-side",
        &ArtifactDigests {
            requests_sha256: m_req_sha,
            method_card_sha256: m_card_sha,
            ..ArtifactDigests::default()
        },
    )
    .unwrap();
    let miss_out = tmp.path().join("miss_out");
    regenerate_report(std::slice::from_ref(&missing_dir), &miss_out).unwrap();
    let miss_md = fs::read_to_string(miss_out.join("scoreboard.md")).unwrap();
    assert!(
        miss_md.contains("INVALID") && miss_md.contains("thermal_summary.json missing"),
        "missing thermal_summary.json MUST flag INVALID (never silently pass):\n{miss_md}"
    );

    // P1-7: Tampering thermal_summary.json, thermal_telemetry.csv, or runtime_parity_report.json
    // MUST fail BOTH verify_ledger_chain AND regenerate_report!
    let ts_path = run_dir.join("thermal_summary.json");
    let mut ts_raw = fs::read_to_string(&ts_path).unwrap();
    ts_raw.push(' ');
    fs::write(&ts_path, ts_raw).unwrap();
    assert!(
        verify_ledger_chain(&runs_root.join("ledger.jsonl")).is_err(),
        "tampering thermal_summary.json MUST fail verify_ledger_chain!"
    );
    assert!(
        regenerate_report(std::slice::from_ref(&run_dir), &tmp.path().join("rep_tamper")).is_err(),
        "tampering thermal_summary.json MUST fail regenerate_report!"
    );
}

#[tokio::test]
async fn p1_6_telemetry_monitor_starts_before_h2_cold_boots() {
    // Pick an unused ephemeral port so the H2 boot command can bind to it.
    let probe = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = probe.local_addr().unwrap().port();
    drop(probe);

    let tmp = tempdir().unwrap();
    let script_path = tmp.path().join("mock_h2_server.py");
    let script = format!(
        r#"import http.server, socketserver, time
time.sleep(0.25)
class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(b'{{"status":"ok"}}')
    def do_POST(self):
        l = int(self.headers.get("Content-Length", 0))
        self.rfile.read(l)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        body = (
            b'data: {{"choices":[{{"delta":{{"content":"Cold boot reply with enough words."}},"finish_reason":null}}]}}\n\n'
            b'data: {{"choices":[{{"delta":{{}},"finish_reason":"stop"}}],"usage":{{"prompt_tokens":32,"completion_tokens":8}}}}\n\n'
            b'data: [DONE]\n\n'
        )
        self.wfile.write(body)
class S(socketserver.TCPServer):
    allow_reuse_address = True
S(("127.0.0.1", {port}), H).serve_forever()
"#
    );
    fs::write(&script_path, script).unwrap();
    let boot_cmd = format!("python3 {}", script_path.display());

    let cfg = RunConfig {
        base_url: format!("http://127.0.0.1:{port}"),
        model: "mock-qwen4".into(),
        engine_label: "engine-h2-tele".into(),
        scenarios: vec!["H2".into()],
        boot_cmd: Some(boot_cmd),
        out_dir: tmp.path().join("runs_h2"),
        idle_baseline_secs: 0,
        telemetry_interval_ms: 200,
        ..RunConfig::default()
    };

    let run_dir = execute_run(&cfg).await.unwrap();
    let csv = fs::read_to_string(run_dir.join("thermal_telemetry.csv")).unwrap();
    let data_rows: Vec<&str> = csv.lines().skip(1).filter(|l| !l.trim().is_empty()).collect();
    assert!(
        data_rows.len() >= 2,
        "TelemetryMonitor MUST start BEFORE H2 cold boots and capture samples during H2 (got {} rows)",
        data_rows.len()
    );
    // Verify H2-only recorded warmup_procedure.request_count == 0 in parity report
    let pr: serde_json::Value = serde_json::from_str(
        &fs::read_to_string(run_dir.join("runtime_parity_report.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(
        pr["host_a"]["workload"]["warmup_procedure"]["request_count"],
        serde_json::json!(0)
    );
}

#[tokio::test]
async fn p1_7_orphan_run_missing_from_ledger_is_rejected() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        loop {
            let Ok((stream, _)) = listener.accept().await else {
                break;
            };
            tokio::spawn(async move {
                let io = TokioIo::new(stream);
                let svc = service_fn(|req: Request<hyper::body::Incoming>| async move {
                    if req.uri().path() == "/health" {
                        return Ok::<_, hyper::Error>(
                            Response::builder()
                                .status(StatusCode::OK)
                                .header("content-type", "application/json")
                                .header("connection", "close")
                                .body(Full::new(Bytes::from(r#"{"status":"ok"}"#)))
                                .unwrap(),
                        );
                    }
                    let body = "data: {\"choices\":[{\"delta\":{\"content\":\"Valid mock response with enough words.\"},\"finish_reason\":null}]}\n\n\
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
    let cfg = RunConfig {
        base_url: format!("http://{addr}"),
        model: "mock-qwen4".into(),
        engine_label: "engine-orphan-test".into(),
        scenarios: vec!["B3".into()],
        out_dir: runs_root.clone(),
        idle_baseline_secs: 0,
        ..RunConfig::default()
    };
    let run_dir = execute_run(&cfg).await.unwrap();

    // Copy the valid run into an orphan directory that has NO entry in ledger.jsonl, and tamper
    // with requests.jsonl: report MUST refuse to accept an unrecorded run folder.
    let orphan_dir = runs_root.join("orphan_run_not_in_ledger");
    fs::create_dir_all(&orphan_dir).unwrap();
    for entry in fs::read_dir(&run_dir).unwrap() {
        let entry = entry.unwrap();
        if entry.path().is_file() {
            fs::copy(entry.path(), orphan_dir.join(entry.file_name())).unwrap();
        }
    }
    let mut reqs = fs::read_to_string(orphan_dir.join("requests.jsonl")).unwrap();
    reqs.push('\n');
    fs::write(orphan_dir.join("requests.jsonl"), reqs).unwrap();

    let rep_out = tmp.path().join("rep_orphan");
    let err = regenerate_report_with_options(
        std::slice::from_ref(&orphan_dir),
        &rep_out,
        &ReportOptions::default(),
    )
    .expect_err("orphan run missing from ledger.jsonl MUST fail report verification");
    let msg = format!("{err:#}");
    assert!(
        msg.contains("ledger") || msg.contains("orphan_run_not_in_ledger"),
        "expected ledger error, got: {msg}"
    );
}
