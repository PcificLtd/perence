use pcific_bench::config::{Lane, Profile, PUBLIC_SEED};
use pcific_bench::loadgen::{execute_run, RunConfig};
use pcific_bench::parity::{
    compute_tokenizer_sha256, compute_weights_sha256, diff_parity_snapshots,
    parse_compute_apps_csv, parse_nvcc_version, parse_nvidia_smi_cuda_version,
    parse_nvidia_smi_host_csv, parse_proc_meminfo, parse_thp_bracketed_setting,
    validate_reasoning_effort_value, CategorySamplingConfig, FieldValue, HostRuntimeSnapshot,
    IdleBaselineProbe, ParityCheckPolicy, RuntimeParitySnapshot, SamplingParityConfig,
    WarmupProcedure, WorkloadParityConfig,
};
use std::collections::BTreeMap;
use std::fs;
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc,
};
use tempfile::tempdir;
use tokio::net::TcpListener;

fn sample_snapshot(label: &str) -> RuntimeParitySnapshot {
    let mut max_tokens = BTreeMap::new();
    max_tokens.insert("cat01_business_chat".to_string(), 1024);
    max_tokens.insert("cat05_strict_json".to_string(), 1024);

    let mut per_cat_sampling = BTreeMap::new();
    per_cat_sampling.insert(
        "cat01_business_chat".to_string(),
        CategorySamplingConfig {
            temperature: 0.2,
            top_p: 0.95,
            top_k: None,
        },
    );
    per_cat_sampling.insert(
        "cat05_strict_json".to_string(),
        CategorySamplingConfig {
            temperature: 0.0,
            top_p: 1.0,
            top_k: None,
        },
    );

    let mut effort_by_cat = BTreeMap::new();
    effort_by_cat.insert("cat01_business_chat".to_string(), "low".to_string());
    effort_by_cat.insert("cat05_strict_json".to_string(), "low".to_string());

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
            gpu_clocks_max_mem_mhz: FieldValue::Present(14001),
            gpu_app_clocks_sm_mhz: FieldValue::Present(2415),
            gpu_app_clocks_mem_mhz: FieldValue::Present(14001),
            power_limit_w: FieldValue::Present(100.0),
            power_default_limit_w: FieldValue::Present(100.0),
            power_min_limit_w: FieldValue::Present(40.0),
            power_max_limit_w: FieldValue::Present(120.0),
            persistence_mode: FieldValue::Present("Enabled".to_string()),
            ecc_mode_current: FieldValue::Present("Enabled".to_string()),
            ecc_mode_pending: FieldValue::Present("Enabled".to_string()),
            cpu_governors: FieldValue::Present(vec!["performance".to_string()]),
            thp_enabled: FieldValue::Present("madvise".to_string()),
            thp_defrag: FieldValue::Present("madvise".to_string()),
            hugepages_total: FieldValue::Present(0),
            hugepages_size_kb: FieldValue::Present(2048),
            mem_total_mib: FieldValue::Present(128_000.0),
            mem_available_mib: FieldValue::Present(120_000.0),
            swap_total_mib: FieldValue::Present(8192.0),
            swap_used_mib: FieldValue::Present(0.0),
            room_temp_c: Some(22.5),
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
            reasoning_effort_override: Some("low".to_string()),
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

#[test]
fn parity_parsers_handle_linux_and_nvidia_smi_formats() {
    let smi_csv = "570.124.06, NVIDIA GB10, 97.00.1A.00.01, 2415 MHz, [N/A], 2415 MHz, [Not Supported], 100.00 W, 100.00 W, 40.00 W, 120.00 W, Enabled, [N/A], [Not Supported]";
    let parsed = parse_nvidia_smi_host_csv(smi_csv).expect("should parse host csv");
    assert_eq!(
        parsed.nvidia_driver_version,
        FieldValue::Present("570.124.06".to_string())
    );
    assert_eq!(
        parsed.gpu_name,
        FieldValue::Present("NVIDIA GB10".to_string())
    );
    assert_eq!(
        parsed.vbios_version,
        FieldValue::Present("97.00.1A.00.01".to_string())
    );
    assert_eq!(parsed.gpu_clocks_max_sm_mhz, FieldValue::Present(2415));
    assert_eq!(
        parsed.gpu_clocks_max_mem_mhz,
        FieldValue::NotSupportedByHardware
    );
    assert_eq!(parsed.gpu_app_clocks_sm_mhz, FieldValue::Present(2415));
    assert_eq!(
        parsed.gpu_app_clocks_mem_mhz,
        FieldValue::NotSupportedByHardware
    );
    assert_eq!(parsed.power_limit_w, FieldValue::Present(100.0));
    assert_eq!(parsed.power_default_limit_w, FieldValue::Present(100.0));
    assert_eq!(parsed.power_min_limit_w, FieldValue::Present(40.0));
    assert_eq!(parsed.power_max_limit_w, FieldValue::Present(120.0));
    assert_eq!(
        parsed.persistence_mode,
        FieldValue::Present("Enabled".to_string())
    );
    assert_eq!(parsed.ecc_mode_current, FieldValue::NotSupportedByHardware);
    assert_eq!(parsed.ecc_mode_pending, FieldValue::NotSupportedByHardware);

    // Empty output MUST return Err (never silently NotSupportedByHardware)
    assert!(parse_nvidia_smi_host_csv("").is_err());

    let banner = "| NVIDIA-SMI 570.124.06             Driver Version: 570.124.06     CUDA Version: 12.8     |";
    assert_eq!(
        parse_nvidia_smi_cuda_version(banner).as_deref(),
        Some("12.8")
    );

    let nvcc_out = "nvcc: NVIDIA (R) Cuda compiler driver\nCuda compilation tools, release 12.8, V12.8.61\n";
    assert_eq!(parse_nvcc_version(nvcc_out).as_deref(), Some("12.8"));

    let apps_csv = "1234, /usr/bin/bench-server, 24000 MiB\n5678, /usr/bin/bench-worker, 4096 MiB\n9999, /usr/bin/stray-worker, 512 MiB\n";
    let all_apps = parse_compute_apps_csv(apps_csv, &[]);
    assert_eq!(all_apps.len(), 3);
    // P2-15: Multiple allowed server PIDs
    let filtered = parse_compute_apps_csv(apps_csv, &[1234, 5678]);
    assert_eq!(filtered.len(), 1);
    assert!(filtered[0].contains("stray-worker"));

    let meminfo = "\
MemTotal:       131072000 kB
MemFree:         20000000 kB
MemAvailable:   122880000 kB
SwapTotal:        8388608 kB
SwapFree:         8388608 kB
AnonHugePages:    2097152 kB
ShmemHugePages:    524288 kB
HugePages_Total:       64
HugePages_Free:        48
Hugepagesize:        2048 kB
";
    let mi = parse_proc_meminfo(meminfo);
    assert!((mi.mem_total_mib.unwrap() - 128_000.0).abs() < 0.01);
    assert!((mi.mem_available_mib.unwrap() - 120_000.0).abs() < 0.01);
    assert!((mi.swap_used_mib.unwrap() - 0.0).abs() < 0.01);
    assert_eq!(mi.hugepages_total, Some(64));
    assert_eq!(mi.hugepages_used_count, Some(16));
    assert_eq!(mi.hugepages_size_kb, Some(2048));
    assert!((mi.anon_hugepages_mib.unwrap() - 2048.0).abs() < 0.01);
    assert!((mi.shmem_hugepages_mib.unwrap() - 512.0).abs() < 0.01);

    assert_eq!(
        parse_thp_bracketed_setting("always [madvise] never").as_deref(),
        Some("madvise")
    );
}

#[test]
fn weights_and_tokenizer_hashes_are_deterministic_and_sensitive() {
    let dir = tempdir().unwrap();
    fs::write(
        dir.path().join("model.safetensors.index.json"),
        r#"{"weight_map":{"a":"shard1.safetensors"}}"#,
    )
    .unwrap();
    fs::write(dir.path().join("shard1.safetensors"), b"header-payload-1").unwrap();
    fs::write(dir.path().join("tokenizer.json"), r#"{"version":"1.0"}"#).unwrap();
    fs::write(
        dir.path().join("tokenizer_config.json"),
        r#"{"model_max_length":131072}"#,
    )
    .unwrap();

    let w1 = compute_weights_sha256(dir.path()).unwrap();
    let w2 = compute_weights_sha256(dir.path()).unwrap();
    assert_eq!(w1, w2);
    assert_eq!(w1.len(), 64);

    let t1 = compute_tokenizer_sha256(dir.path()).unwrap();
    assert_eq!(t1.len(), 64);

    fs::write(dir.path().join("shard1.safetensors"), b"header-payload-2").unwrap();
    let w3 = compute_weights_sha256(dir.path()).unwrap();
    assert_ne!(w1, w3);

    fs::write(dir.path().join("tokenizer.json"), r#"{"version":"1.1"}"#).unwrap();
    let t2 = compute_tokenizer_sha256(dir.path()).unwrap();
    assert_ne!(t1, t2);
}

#[test]
fn parity_gate_passes_when_identical_and_fails_on_every_mismatch_category() {
    let policy = ParityCheckPolicy::default();
    let base_a = sample_snapshot("node-a");
    let base_b = sample_snapshot("node-b");

    let ok_report = diff_parity_snapshots(&base_a, &base_b, &policy);
    assert!(
        ok_report.passed && ok_report.cross_host_verified && ok_report.mismatches.is_empty(),
        "identical hosts should pass: {:?}",
        ok_report.mismatches
    );

    // Genuine hardware [Not Supported] on BOTH hosts (e.g. GB10 UMA memory clock & ECC) matches!
    let mut gb10_a = sample_snapshot("gb10-a");
    let mut gb10_b = sample_snapshot("gb10-b");
    gb10_a.host.gpu_clocks_max_mem_mhz = FieldValue::NotSupportedByHardware;
    gb10_b.host.gpu_clocks_max_mem_mhz = FieldValue::NotSupportedByHardware;
    gb10_a.host.ecc_mode_current = FieldValue::NotSupportedByHardware;
    gb10_b.host.ecc_mode_current = FieldValue::NotSupportedByHardware;
    let gb10_rep = diff_parity_snapshots(&gb10_a, &gb10_b, &policy);
    assert!(
        gb10_rep.passed,
        "matching NotSupportedByHardware on GB10 UMA fields must pass: {:?}",
        gb10_rep.mismatches
    );

    // Every single field category MUST trigger a hard failure with the field named.
    type ParityMutator = Box<dyn Fn(&mut RuntimeParitySnapshot, &mut RuntimeParitySnapshot)>;
    let cases: Vec<(&str, ParityMutator)> = vec![
        ("kernel_version", Box::new(|_, b| b.host.kernel_version = FieldValue::Present("6.8.0-generic".into()))),
        ("nvidia_driver_version", Box::new(|_, b| b.host.nvidia_driver_version = FieldValue::Present("565.57.01".into()))),
        ("nvidia_driver_probe_failed_both", Box::new(|a, b| {
            a.host.nvidia_driver_version = FieldValue::ProbeFailed("missing".into());
            b.host.nvidia_driver_version = FieldValue::ProbeFailed("missing".into());
        })),
        ("cuda_driver_version", Box::new(|_, b| b.host.cuda_driver_version = FieldValue::Present("12.6".into()))),
        ("cuda_toolkit_version", Box::new(|_, b| b.host.cuda_toolkit_version = FieldValue::Present("12.6".into()))),
        ("gpu_name", Box::new(|_, b| b.host.gpu_name = FieldValue::Present("NVIDIA RTX 5090".into()))),
        ("vbios_version", Box::new(|_, b| b.host.vbios_version = FieldValue::Present("97.00.1A.00.02".into()))),
        ("vbios_not_supported_both", Box::new(|a, b| {
            a.host.vbios_version = FieldValue::NotSupportedByHardware;
            b.host.vbios_version = FieldValue::NotSupportedByHardware;
        })),
        ("gpu_clocks_max_sm_mhz", Box::new(|_, b| b.host.gpu_clocks_max_sm_mhz = FieldValue::Present(2100))),
        ("gpu_clocks_max_mem_mhz", Box::new(|_, b| b.host.gpu_clocks_max_mem_mhz = FieldValue::Present(12000))),
        ("gpu_clocks_max_mem_present_vs_na", Box::new(|_, b| b.host.gpu_clocks_max_mem_mhz = FieldValue::NotSupportedByHardware)),
        ("gpu_clocks_max_mem_probe_failed", Box::new(|a, b| {
            a.host.gpu_clocks_max_mem_mhz = FieldValue::ProbeFailed("err".into());
            b.host.gpu_clocks_max_mem_mhz = FieldValue::ProbeFailed("err".into());
        })),
        ("gpu_app_clocks_sm_mhz", Box::new(|_, b| b.host.gpu_app_clocks_sm_mhz = FieldValue::Present(2100))),
        ("gpu_app_clocks_mem_mhz", Box::new(|_, b| b.host.gpu_app_clocks_mem_mhz = FieldValue::Present(12000))),
        ("power_limit_w", Box::new(|_, b| b.host.power_limit_w = FieldValue::Present(90.0))),
        ("power_default_limit_w", Box::new(|_, b| b.host.power_default_limit_w = FieldValue::Present(95.0))),
        ("power_min_limit_w", Box::new(|_, b| b.host.power_min_limit_w = FieldValue::Present(35.0))),
        ("power_max_limit_w", Box::new(|_, b| b.host.power_max_limit_w = FieldValue::Present(115.0))),
        ("persistence_mode", Box::new(|_, b| b.host.persistence_mode = FieldValue::Present("Disabled".into()))),
        ("ecc_mode_current", Box::new(|_, b| b.host.ecc_mode_current = FieldValue::Present("Disabled".into()))),
        ("ecc_mode_pending", Box::new(|_, b| b.host.ecc_mode_pending = FieldValue::Present("Disabled".into()))),
        ("cpu_governors", Box::new(|_, b| b.host.cpu_governors = FieldValue::Present(vec!["powersave".into()]))),
        ("thp_enabled", Box::new(|_, b| b.host.thp_enabled = FieldValue::Present("always".into()))),
        ("thp_defrag", Box::new(|_, b| b.host.thp_defrag = FieldValue::Present("never".into()))),
        ("hugepages_total", Box::new(|_, b| b.host.hugepages_total = FieldValue::Present(32))),
        ("hugepages_size_kb", Box::new(|_, b| b.host.hugepages_size_kb = FieldValue::Present(1_048_576))),
        ("mem_total_mib", Box::new(|_, b| b.host.mem_total_mib = FieldValue::Present(64_000.0))),
        ("mem_available_mib", Box::new(|_, b| b.host.mem_available_mib = FieldValue::Present(100_000.0))),
        ("swap_used_mib", Box::new(|a, b| {
            a.host.swap_used_mib = FieldValue::Present(64.0);
            b.host.swap_used_mib = FieldValue::Present(64.0);
        })),
        ("captured_at_stale", Box::new(|_, b| b.host.captured_at_unix_ms += 3_600_000)),
        ("weights_sha256", Box::new(|_, b| b.workload.weights_sha256 = "0000".into())),
        ("weights_sha256_unspecified_both", Box::new(|a, b| {
            a.workload.weights_sha256 = "unspecified".into();
            b.workload.weights_sha256 = "unspecified".into();
        })),
        ("quantization", Box::new(|_, b| b.workload.quantization = "FP8".into())),
        ("tokenizer_sha256", Box::new(|_, b| b.workload.tokenizer_sha256 = "9999".into())),
        ("tokenizer_sha256_unspecified_both", Box::new(|a, b| {
            a.workload.tokenizer_sha256 = "unspecified".into();
            b.workload.tokenizer_sha256 = "unspecified".into();
        })),
        ("context_lengths", Box::new(|_, b| b.workload.context_lengths = vec![1024, 4096])),
        ("concurrency_levels", Box::new(|_, b| b.workload.concurrency_levels = vec![1, 4, 8])),
        ("sampling_settings.temperature", Box::new(|_, b| {
            b.workload.sampling_settings.per_category.get_mut("cat01_business_chat").unwrap().temperature = 0.7;
        })),
        ("sampling_settings.top_p", Box::new(|_, b| {
            b.workload.sampling_settings.per_category.get_mut("cat01_business_chat").unwrap().top_p = 0.8;
        })),
        ("sampling_settings.top_k", Box::new(|_, b| {
            b.workload.sampling_settings.per_category.get_mut("cat01_business_chat").unwrap().top_k = Some(40);
        })),
        ("sampling_settings.seed", Box::new(|_, b| b.workload.sampling_settings.seed = 42)),
        ("reasoning_effort_mismatch", Box::new(|_, b| {
            b.workload.reasoning_effort_override = Some("medium".into());
        })),
        ("reasoning_effort_high_both", Box::new(|a, b| {
            a.workload.reasoning_effort_override = Some("high".into());
            b.workload.reasoning_effort_override = Some("high".into());
        })),
        ("reasoning_effort_cat_high_both", Box::new(|a, b| {
            a.workload.reasoning_effort_by_category.insert("cat01_business_chat".into(), "high".into());
            b.workload.reasoning_effort_by_category.insert("cat01_business_chat".into(), "high".into());
        })),
        ("reasoning_effort_empty_both", Box::new(|a, b| {
            a.workload.reasoning_effort_by_category.clear();
            b.workload.reasoning_effort_by_category.clear();
        })),
        ("max_tokens", Box::new(|_, b| { b.workload.max_tokens.insert("cat01_business_chat".into(), 2048); })),
        ("workload_manifest_sha256", Box::new(|_, b| b.workload.workload_manifest_sha256 = "deadbeef".into())),
        ("warmup_procedure", Box::new(|_, b| b.workload.warmup_procedure.request_count = 1)),
        ("idle_temp_start_c", Box::new(|_, b| b.idle_baseline.idle_temp_start_c = FieldValue::Present(48.0))),
        ("idle_temp_mean_c", Box::new(|_, b| b.idle_baseline.idle_temp_mean_c = FieldValue::Present(47.0))),
        ("idle_temp_probe_failed_both", Box::new(|a, b| {
            a.idle_baseline.idle_temp_mean_c = FieldValue::ProbeFailed("no smi".into());
            b.idle_baseline.idle_temp_mean_c = FieldValue::ProbeFailed("no smi".into());
        })),
        ("compute_apps_probe_failed", Box::new(|_, b| {
            b.idle_baseline.compute_apps_probe_ok = false;
            b.idle_baseline.compute_apps_probe_error = Some("nvidia-smi failed".into());
        })),
        ("background_gpu_processes", Box::new(|_, b| b.idle_baseline.background_gpu_processes = vec!["pid=4242 stray-job 256 MiB".into()])),
    ];

    for (name, mutate) in cases {
        let mut a = sample_snapshot("node-a");
        let mut b = sample_snapshot("node-b");
        mutate(&mut a, &mut b);
        let rep = diff_parity_snapshots(&a, &b, &policy);
        assert!(
            !rep.passed && !rep.mismatches.is_empty(),
            "case '{name}' MUST fail parity gate, but passed!"
        );
    }

    assert!(validate_reasoning_effort_value("low").is_ok());
    assert!(validate_reasoning_effort_value("medium").is_ok());
    assert!(validate_reasoning_effort_value("high").is_err());
    assert!(validate_reasoning_effort_value("").is_err());
}

#[tokio::test]
async fn execute_run_hard_fails_before_any_request_when_parity_peer_mismatches() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let hits = Arc::new(AtomicUsize::new(0));
    let hits_c = Arc::clone(&hits);
    tokio::spawn(async move {
        while let Ok((_stream, _)) = listener.accept().await {
            hits_c.fetch_add(1, Ordering::SeqCst);
        }
    });

    let tmp = tempdir().unwrap();
    let mut peer = sample_snapshot("peer-host");
    peer.host.kernel_version = FieldValue::Present("99.99.99-mismatched-kernel".to_string());
    let peer_path = tmp.path().join("peer_snapshot.json");
    fs::write(&peer_path, serde_json::to_string_pretty(&peer).unwrap()).unwrap();

    let cfg = RunConfig {
        base_url: format!("http://{addr}"),
        model: "mock-qwen4".into(),
        engine_label: "engine-a".into(),
        profile: Profile::Quick,
        lane: Lane::DefaultNeutral,
        seed: PUBLIC_SEED,
        out_dir: tmp.path().join("runs"),
        scenarios: vec!["B3".into()],
        parity_peer: Some(peer_path),
        idle_baseline_secs: 0,
        room_temp_c: Some(21.5),
        ..RunConfig::default()
    };

    let res = execute_run(&cfg).await;
    assert!(
        res.is_err(),
        "execute_run MUST fail non-zero when peer snapshot mismatches"
    );
    assert_eq!(
        hits.load(Ordering::SeqCst),
        0,
        "parity gate MUST abort BEFORE sending any HTTP request or health probe!"
    );

    // Verify runtime_parity_report.json was persisted with passed=false and room_temp_c
    let mut found_report = None;
    for entry in fs::read_dir(&cfg.out_dir).unwrap() {
        let p = entry.unwrap().path().join("runtime_parity_report.json");
        if p.exists() {
            found_report = Some(p);
        }
    }
    let report_path = found_report.expect("runtime_parity_report.json must be saved on failure");
    let raw = fs::read_to_string(&report_path).unwrap();
    let val: serde_json::Value = serde_json::from_str(&raw).unwrap();
    assert_eq!(val["passed"], serde_json::json!(false));
    assert_eq!(val["cross_host_verified"], serde_json::json!(false));
    assert_eq!(val["room_temp_c_a"], serde_json::json!(21.5));
    assert!(!val["mismatches"].as_array().unwrap().is_empty());
}
