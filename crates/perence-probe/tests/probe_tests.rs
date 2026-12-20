use perence_probe::logs::{LogTailer, parse_log_line};
use perence_probe::nvml::decode_throttle_reasons;
use perence_probe::protocol::ShmEngineMetrics;
use perence_probe::shm::{SHM_SIZE, ShmTelemetryWriter, read_shm_telemetry};
use perence_probe::sysfs::{
    IbCounters, compute_cpu_util, compute_disk_metrics, compute_ib_port_metrics, parse_diskstats,
    parse_meminfo, parse_proc_pid_counters, parse_proc_stat,
};
use perence_probe::topology::lookup_chip_spec;
use std::fs::{self, OpenOptions};
use std::io::Write;
use tempfile::tempdir;

#[test]
fn decode_throttle_reasons_handles_none_and_bitmasks() {
    assert_eq!(decode_throttle_reasons(0), vec!["None"]);
    assert_eq!(decode_throttle_reasons(0x0000_0000_0000_0001), vec!["GpuIdle"]);
    let combined = 0x0000_0000_0000_0004 | 0x0000_0000_0000_0040;
    let reasons = decode_throttle_reasons(combined);
    assert!(reasons.contains(&"SwPowerCap".to_string()));
    assert!(reasons.contains(&"HwThermalSlowdown".to_string()));
    assert_eq!(reasons.len(), 2);
}

#[test]
fn lookup_chip_spec_identifies_gb10_and_other_gpus() {
    let gb10 = lookup_chip_spec("NVIDIA GB10");
    assert_eq!(gb10.vendor, "NVIDIA");
    assert_eq!(gb10.sm_count, 48);
    assert_eq!(gb10.l2_cache_bytes, 24 * 1024 * 1024);
    assert!(gb10.unified_memory);
    assert!((gb10.peak_bandwidth_gbps - 237.0).abs() < 0.1);

    let h100 = lookup_chip_spec("NVIDIA H100 80GB HBM3");
    assert_eq!(h100.vendor, "NVIDIA");
    assert_eq!(h100.sm_count, 132);
    assert!(!h100.unified_memory);
    assert!(h100.peak_bandwidth_gbps > 3000.0);

    let apple = lookup_chip_spec("Apple M4 Max");
    assert_eq!(apple.vendor, "Apple");
    assert!(apple.unified_memory);
    assert!(apple.sm_count >= 32);
}

#[test]
fn parse_meminfo_extracts_unified_ram_bytes() {
    let sample = "\
MemTotal:       127598640 kB
MemFree:          9911832 kB
MemAvailable:    75415840 kB
Buffers:           193320 kB
Cached:          65956756 kB
SwapTotal:        4194304 kB
SwapFree:         4000000 kB
";
    let mem = parse_meminfo(sample);
    assert_eq!(mem.total_bytes, 127_598_640 * 1024);
    assert_eq!(mem.available_bytes, 75_415_840 * 1024);
    assert_eq!(mem.cached_bytes, (65_956_756 + 193_320) * 1024);
    assert_eq!(mem.used_bytes, (127_598_640 - 75_415_840) * 1024);
    assert_eq!(mem.swap_used_bytes, (4_194_304 - 4_000_000) * 1024);
}

#[test]
fn parse_proc_stat_computes_per_core_utilization() {
    let t0 = "\
cpu  100 0 100 800 0 0 0 0 0 0
cpu0 50 0 50 400 0 0 0 0 0 0
cpu1 50 0 50 400 0 0 0 0 0 0
";
    let t1 = "\
cpu  200 0 100 900 0 0 0 0 0 0
cpu0 150 0 50 400 0 0 0 0 0 0
cpu1 50 0 50 500 0 0 0 0 0 0
";
    let p0 = parse_proc_stat(t0);
    let p1 = parse_proc_stat(t1);
    let (total, per_core) = compute_cpu_util(&p0, &p1);
    assert!((total - 50.0).abs() < 0.1, "got total={total}");
    assert_eq!(per_core.len(), 2);
    assert!((per_core[0] - 100.0).abs() < 0.1, "got c0={}", per_core[0]);
    assert!((per_core[1] - 0.0).abs() < 0.1, "got c1={}", per_core[1]);
}

#[test]
fn parse_proc_pid_counters_reads_faults_and_context_switches() {
    let stat = "1241918 (qwen4_live_serv) S 1 1241918 1241918 0 -1 4194304 54321 0 17 0 100 20 0 0 20 0 16 0 1000 10000 500";
    let status = "\
Name:\tqwen4_live_serv
Pid:\t1241918
voluntary_ctxt_switches:\t88123
nonvoluntary_ctxt_switches:\t456
";
    let c = parse_proc_pid_counters(stat, status);
    assert_eq!(c.minor_faults, 54321);
    assert_eq!(c.major_faults, 17);
    assert_eq!(c.voluntary_ctxt_switches, 88123);
    assert_eq!(c.nonvoluntary_ctxt_switches, 456);
}

#[test]
fn parse_diskstats_and_ib_counters_compute_rates() {
    let d0 = " 259 0 nvme0n1 100 0 10000 10 200 0 20000 20 0 10 30\n";
    let d1 = " 259 0 nvme0n1 110 0 14096 12 220 0 22048 25 0 12 37\n";
    let c0 = parse_diskstats(d0).expect("nvme0n1 parsed");
    let c1 = parse_diskstats(d1).expect("nvme0n1 parsed");
    let disk = compute_disk_metrics(&c0, &c1, 1.0);
    assert_eq!(disk.device, "nvme0n1");
    assert!((disk.read_mb_s - 2.0).abs() < 0.15, "read_mb_s={}", disk.read_mb_s);
    assert!((disk.write_mb_s - 1.0).abs() < 0.15, "write_mb_s={}", disk.write_mb_s);

    let ib0 = IbCounters {
        name: "rocep1s0f1".into(),
        state: "4: ACTIVE".into(),
        rate: "200 Gb/sec (2X NDR)".into(),
        xmit_words: 1_000_000,
        rcv_words: 2_000_000,
        xmit_wait: 10,
        errors: 0,
    };
    let ib1 = IbCounters {
        name: "rocep1s0f1".into(),
        state: "4: ACTIVE".into(),
        rate: "200 Gb/sec (2X NDR)".into(),
        xmit_words: 1_000_000 + 31_250_000,
        rcv_words: 2_000_000 + 62_500_000,
        xmit_wait: 15,
        errors: 2,
    };
    let port = compute_ib_port_metrics(&ib0, &ib1, 1.0);
    assert!((port.tx_gbps - 1.0).abs() < 0.01, "tx_gbps={}", port.tx_gbps);
    assert!((port.rx_gbps - 2.0).abs() < 0.01, "rx_gbps={}", port.rx_gbps);
    assert_eq!(port.xmit_wait_delta, 5);
    assert_eq!(port.errors_delta, 2);
}

#[test]
fn shm_seqlock_roundtrip_is_exact_4kib() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("perence_telemetry.shm");
    let writer = ShmTelemetryWriter::create(&path).unwrap();
    let meta = fs::metadata(&path).unwrap();
    assert_eq!(meta.len() as usize, SHM_SIZE);

    let sample = ShmEngineMetrics {
        engine: "perence".into(),
        model: "Qwen4-35B-A3B-NVFP4".into(),
        timestamp_ns: 1_700_000_000_000,
        l2_pinned_bytes: 18 * 1024 * 1024,
        l2_owner: "gdn_state+router".into(),
        kv_used_pages: 420,
        kv_total_pages: 4096,
        prefix_hit_pct: 84.5,
        gdn_slab_mib: 960.0,
        spec_slab_mib: 128.0,
        active_batch: 16,
        layer_timings_ms: (0..40).map(|i| 0.25 + (i as f32) * 0.01).collect(),
        dflash_accept_hist: vec![12, 34, 58, 90, 44, 10],
        decode_sms: 40,
        prefill_sms: 128,
        host_kv_swap_mib: 650.5,
        decode_step_ms: 1.85,
        prefill_step_ms: 12.4,
        prefill_tok_per_s: 28400.0,
        decode_tok_per_s: 482.5,
        prefill_tokens_in_flight: 2048,
        active_kernel: "moe_w4a4_tma_gate_up_v34".into(),
        cuda_graph_hits: 1420,
        cuda_graph_breaks: 1,
        cuda_graph_recaptures: 3,
        cuda_graph_break_reason: "masked_verify".into(),
    };
    writer.write(&sample).unwrap();

    let loaded = read_shm_telemetry(&path).unwrap().expect("shm present");
    assert_eq!(loaded.engine, "perence");
    assert_eq!(loaded.model, "Qwen4-35B-A3B-NVFP4");
    assert_eq!(loaded.l2_pinned_bytes, 18 * 1024 * 1024);
    assert_eq!(loaded.l2_owner, "gdn_state+router");
    assert_eq!(loaded.kv_used_pages, 420);
    assert_eq!(loaded.active_batch, 16);
    assert_eq!(loaded.layer_timings_ms.len(), 40);
    assert!((loaded.layer_timings_ms[0] - 0.25).abs() < 1e-5);
    assert_eq!(&loaded.dflash_accept_hist[..6], &[12, 34, 58, 90, 44, 10]);
    assert_eq!(loaded.decode_sms, 40);
    assert_eq!(loaded.prefill_sms, 128);
    assert!((loaded.host_kv_swap_mib - 650.5).abs() < 1e-6);
    assert!((loaded.decode_step_ms - 1.85).abs() < 1e-5);
    assert!((loaded.prefill_step_ms - 12.4).abs() < 1e-5);
    assert!((loaded.prefill_tok_per_s - 28400.0).abs() < 1e-2);
    assert!((loaded.decode_tok_per_s - 482.5).abs() < 1e-3);
    assert_eq!(loaded.prefill_tokens_in_flight, 2048);
    assert_eq!(loaded.active_kernel, "moe_w4a4_tma_gate_up_v34");
    assert_eq!(loaded.cuda_graph_hits, 1420);
    assert_eq!(loaded.cuda_graph_breaks, 1);
    assert_eq!(loaded.cuda_graph_recaptures, 3);
    assert_eq!(loaded.cuda_graph_break_reason, "masked_verify");

    let rtx5090 = lookup_chip_spec("NVIDIA GeForce RTX 5090");
    assert_eq!(rtx5090.sm_count, 170);
    assert_eq!(rtx5090.l2_cache_bytes, 96 * 1024 * 1024);
    assert!(!rtx5090.unified_memory);
}

#[test]
fn structured_log_parser_and_rotation_tailer() {
    let line = "2026-12-08T07:10:00Z WARN qwen4_server::decode request finished ttft_ms=612.4 decode_tps=88.5 cached=true verify_ms=4.2 finish_reason=stop";
    let entry = parse_log_line(1, "spark-node-1", "engine", 1000, line);
    assert_eq!(entry.level, "WARN");
    assert_eq!(entry.component, "qwen4_server::decode");
    assert_eq!(entry.fields.get("ttft_ms").and_then(|v| v.as_f64()), Some(612.4));
    assert_eq!(entry.fields.get("decode_tps").and_then(|v| v.as_f64()), Some(88.5));
    assert_eq!(entry.fields.get("cached").and_then(|v| v.as_bool()), Some(true));
    assert_eq!(
        entry.fields.get("finish_reason").and_then(|v| v.as_str()),
        Some("stop")
    );

    let dir = tempdir().unwrap();
    let log_path = dir.path().join("engine.log");
    fs::write(&log_path, "INFO boot ready=true\n").unwrap();

    let mut tailer = LogTailer::new(vec![log_path.clone()]);
    let mut next_id = 1u64;
    let first = tailer.poll("spark-node-1", &mut next_id);
    assert_eq!(first.len(), 1);
    assert_eq!(first[0].level, "INFO");

    let mut f = OpenOptions::new().append(true).open(&log_path).unwrap();
    writeln!(f, "ERROR oom_guard active_batch=32").unwrap();
    drop(f);
    let second = tailer.poll("spark-node-1", &mut next_id);
    assert_eq!(second.len(), 1);
    assert_eq!(second[0].level, "ERROR");

    fs::rename(&log_path, dir.path().join("engine.log.1")).unwrap();
    fs::write(&log_path, "INFO rotated ttft_ms=120.0\n").unwrap();
    let third = tailer.poll("spark-node-1", &mut next_id);
    assert_eq!(third.len(), 1);
    assert_eq!(third[0].fields.get("ttft_ms").and_then(|v| v.as_f64()), Some(120.0));
}

#[test]
fn cached_process_clone_clears_interval_major_fault_deltas() {
    use perence_probe::nvml::clone_cached_processes_zero_deltas;
    use perence_probe::protocol::GpuProcessInfo;

    let cached = vec![GpuProcessInfo {
        pid: 4242,
        name: "qwen4_live_server".into(),
        gpu_mem_mib: 21500.0,
        voluntary_ctxt_switches: 120,
        nonvoluntary_ctxt_switches: 3,
        minor_faults: 900,
        major_faults: 7,
        delta_major_faults: 2,
    }];
    let reused = clone_cached_processes_zero_deltas(&cached);
    assert_eq!(reused.len(), 1);
    assert_eq!(reused[0].major_faults, 7);
    assert_eq!(reused[0].gpu_mem_mib, 21500.0);
    assert_eq!(reused[0].delta_major_faults, 0);
}

#[test]
fn prev_majflt_prunes_exited_pids_while_keeping_active_baselines() {
    use perence_probe::nvml::prune_stale_majflt;
    use std::collections::HashMap;

    let mut prev = HashMap::from([(101u32, 5u64), (202u32, 9u64), (303u32, 12u64)]);
    prune_stale_majflt(&mut prev, &[202, 404]);
    assert_eq!(prev.len(), 1);
    assert_eq!(prev.get(&202), Some(&9));
    assert!(!prev.contains_key(&101));
    assert!(!prev.contains_key(&303));
}
