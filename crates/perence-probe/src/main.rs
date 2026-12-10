use anyhow::Result;
use perence_probe::affinity::apply_low_overhead_affinity;
use perence_probe::protocol::ShmEngineMetrics;
use perence_probe::server::{ProbeConfig, run_probe_server};
use perence_probe::shm::ShmTelemetryWriter;
use std::net::SocketAddr;
use std::path::PathBuf;
use tracing_subscriber::EnvFilter;

fn main() -> Result<()> {
    apply_low_overhead_affinity();
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .init();

    let args: Vec<String> = std::env::args().collect();
    let mut bind: SocketAddr = "127.0.0.1:7788".parse()?;
    let mut node_id = default_node_id();
    let mut hz = 5.0f64;
    let mut shm_path: Option<PathBuf> = Some(PathBuf::from("/dev/shm/perence_telemetry.shm"));
    let mut log_files: Vec<PathBuf> = Vec::new();
    let mut demo_shm: Option<PathBuf> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--bind" if i + 1 < args.len() => {
                bind = args[i + 1].parse()?;
                i += 2;
            }
            "--node-id" if i + 1 < args.len() => {
                node_id = args[i + 1].clone();
                i += 2;
            }
            "--hz" if i + 1 < args.len() => {
                hz = args[i + 1].parse()?;
                i += 2;
            }
            "--shm-path" if i + 1 < args.len() => {
                shm_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--no-shm" => {
                shm_path = None;
                i += 1;
            }
            "--log-file" if i + 1 < args.len() => {
                log_files.push(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--demo-shm" if i + 1 < args.len() => {
                demo_shm = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--help" | "-h" => {
                println!(
                    "perence-probe [--bind 127.0.0.1:7788] [--node-id NAME] [--hz 5] [--shm-path PATH] [--log-file PATH]... [--demo-shm PATH]"
                );
                return Ok(());
            }
            other => {
                anyhow::bail!("unknown argument: {other}");
            }
        }
    }

    if let Some(path) = demo_shm {
        let writer = ShmTelemetryWriter::create(&path)?;
        let sample = ShmEngineMetrics {
            engine: "perence".into(),
            model: "Qwen4-35B-A3B-NVFP4".into(),
            timestamp_ns: chrono::Utc::now().timestamp_nanos_opt().unwrap_or(0) as u64,
            l2_pinned_bytes: 18 * 1024 * 1024,
            l2_owner: "gdn_state+router".into(),
            kv_used_pages: 512,
            kv_total_pages: 4096,
            prefix_hit_pct: 88.4,
            gdn_slab_mib: 960.0,
            spec_slab_mib: 128.0,
            active_batch: 16,
            layer_timings_ms: (0..40)
                .map(|l| if (l + 1) % 4 == 0 { 0.62 } else { 0.24 })
                .collect(),
            dflash_accept_hist: vec![4, 18, 42, 76, 51, 19],
            decode_sms: 0,
            prefill_sms: 0,
            host_kv_swap_mib: 0.0,
            decode_step_ms: 0.0,
            prefill_step_ms: 0.0,
            prefill_tok_per_s: 0.0,
            decode_tok_per_s: 0.0,
            prefill_tokens_in_flight: 0,
            active_kernel: String::new(),
            cuda_graph_hits: 0,
            cuda_graph_breaks: 0,
            cuda_graph_recaptures: 0,
            cuda_graph_break_reason: String::new(),
        };
        writer.write(&sample)?;
        println!("wrote 4 KiB demo SHM frame to {}", path.display());
        return Ok(());
    }

    // Minimal single-threaded runtime to keep RSS < 10 MiB and CPU < 0.5% on Spark nodes.
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    rt.block_on(run_probe_server(ProbeConfig {
        bind,
        node_id,
        hz,
        shm_path,
        log_files,
    }))
}

fn default_node_id() -> String {
    if let Ok(h) = std::fs::read_to_string("/etc/hostname") {
        let s = h.trim();
        if !s.is_empty() {
            return s.to_string();
        }
    }
    if let Ok(out) = std::process::Command::new("hostname").output() {
        let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
        if !s.is_empty() {
            return s;
        }
    }
    "node-local".to_string()
}
