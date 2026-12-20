use perence_5090::{
    RTX5090_L2_BYTES, RTX5090_POWER_LIMIT_W, RTX5090_SM_COUNT, RTX5090_TOTAL_VRAM_BYTES,
    green_ctx_scheduler::GreenCtxSchedulerBank,
    l2_arena::{L2ArenaConfig, rtx5090_gdn_l2_subtile_max_b},
    shm_telemetry::{DEFAULT_SHM_TELEMETRY_PATH, spawn_shm_telemetry_publisher_with_opts},
    telemetry_ecu::Rtx5090TelemetryEcu,
    vram_planner::{Rtx5090VramPlan, Rtx5090VramRequest, plan_rtx5090_vram},
};
#[cfg(feature = "cuda")]
use perence_5090::{
    kernel_tuning::Rtx5090KernelTuning, shm_telemetry::spawn_shm_telemetry_publisher,
};

const STARTUP_BANNER: &str = concat!(
    "  [#][#][#][ ]   PERENCE-5090 v",
    env!("CARGO_PKG_VERSION"),
    "\n",
    "  [#][ ][ ][+]   Dedicated RTX 5090 (sm_120a, 170 SMs, 96 MiB L2, 32 GiB GDDR7)\n",
    "  [#][#][#][ ]   Qwen4-35B-A3B-NVFP4 + DFlash2 | Unified ElasticVMM + Green Contexts\n",
    "  [#][ ][ ][ ]   MIT License | https://github.com/PcificLtd/perence\n",
);

#[derive(Debug, Clone, PartialEq, Eq)]
struct Rtx5090BootOverrides {
    max_seq_len: usize,
    listen_port: u16,
    enable_host_swap: bool,
    show_help: bool,
    shm_bridge_only_port: Option<u16>,
    shm_bridge_engine_name: String,
    shm_bridge_log_file: Option<String>,
}

fn parse_boot_overrides<I, S>(args: I) -> Rtx5090BootOverrides
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let mut max_seq_len = 65_536usize;
    let mut listen_port = std::env::var("PORT")
        .ok()
        .and_then(|s| s.trim().parse::<u16>().ok())
        .unwrap_or(8000);
    let mut enable_host_swap = false;
    let mut show_help = false;
    let mut shm_bridge_only_port = None;
    let mut shm_bridge_engine_name = "perence-5090".to_string();
    let mut shm_bridge_log_file = None;
    let mut iter = args.into_iter();
    while let Some(arg) = iter.next() {
        match arg.as_ref() {
            "-h" | "--help" => show_help = true,
            "--enable-host-swap" => enable_host_swap = true,
            "--shm-bridge-only" => {
                if let Some(val) = iter.next()
                    && let Ok(p) = val.as_ref().parse::<u16>()
                {
                    shm_bridge_only_port = Some(p);
                }
            }
            "--engine-name" => {
                if let Some(val) = iter.next() {
                    shm_bridge_engine_name = val.as_ref().to_string();
                }
            }
            "--log-file" => {
                if let Some(val) = iter.next() {
                    shm_bridge_log_file = Some(val.as_ref().to_string());
                }
            }
            "--port" => {
                if let Some(val) = iter.next()
                    && let Ok(p) = val.as_ref().parse::<u16>()
                {
                    listen_port = p;
                }
            }
            "--max-seq-len" => {
                if let Some(val) = iter.next()
                    && let Ok(n) = val.as_ref().parse::<usize>()
                {
                    max_seq_len = n;
                }
            }
            "--context-profile" => {
                if let Some(val) = iter.next() {
                    max_seq_len = match val.as_ref().to_ascii_lowercase().as_str() {
                        "500k" => 500_000,
                        "256k" => 262_144,
                        "128k" => 131_072,
                        _ => 65_536,
                    };
                }
            }
            other => {
                if let Some(val) = other.strip_prefix("--context-profile=") {
                    max_seq_len = match val.to_ascii_lowercase().as_str() {
                        "500k" => 500_000,
                        "256k" => 262_144,
                        "128k" => 131_072,
                        _ => 65_536,
                    };
                }
            }
        }
    }
    Rtx5090BootOverrides {
        max_seq_len,
        listen_port,
        enable_host_swap,
        show_help,
        shm_bridge_only_port,
        shm_bridge_engine_name,
        shm_bridge_log_file,
    }
}

#[cfg(any(feature = "cuda", test))]
fn strip_wrapper_only_args<I, S>(args: I) -> Vec<String>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let mut out = Vec::new();
    let mut iter = args.into_iter();
    while let Some(arg) = iter.next() {
        let s = arg.as_ref();
        match s {
            "--enable-host-swap" => {}
            "--context-profile" | "--shm-bridge-only" | "--engine-name" | "--log-file" => {
                let _ = iter.next();
            }
            _ if s.starts_with("--context-profile=")
                || s.starts_with("--shm-bridge-only=")
                || s.starts_with("--engine-name=")
                || s.starts_with("--log-file=") => {}
            _ => out.push(s.to_string()),
        }
    }
    out
}

fn compute_rtx5090_env_defaults(
    plan: &Rtx5090VramPlan,
    l2_bytes: usize,
) -> Vec<(&'static str, String)> {
    let gdn_subtile = rtx5090_gdn_l2_subtile_max_b(l2_bytes, false);
    let prompt_chunk = 2048usize;
    vec![
        ("SWIZZLE_NVFP4_SCALES", "1".to_string()),
        ("NVFP4_LM_HEAD", "1".to_string()),
        ("QWEN4_ENGRAM_RAM_CACHE", "1".to_string()),
        ("QWEN4_ELASTIC_VMM_KV", "1".to_string()),
        ("QWEN4_GDN_L2_SUBTILE_MAX_B", gdn_subtile.to_string()),
        ("QWEN4_MAX_CONCURRENT_SLOTS", plan.max_concurrent_slots.to_string()),
        ("MAX_SEQ_LEN", plan.max_seq_len.to_string()),
        ("QWEN4_QSA_MAX_SEQ_LEN", plan.max_seq_len.to_string()),
        ("QWEN4_W4A4_PREFILL_MIN_B", "9".to_string()),
        ("QWEN4_V17_TC_MIN_B", "4".to_string()),
        ("QWEN4_V30_MOE_M16", "1".to_string()),
        ("QWEN4_V30_LMHEAD", "1".to_string()),
        ("QWEN4_V21_DFLASH2_CONV", "1".to_string()),
        ("QWEN4_MAX_PREFILL_CHUNK", prompt_chunk.to_string()),
        ("QWEN4_BG_PREFILL_CHUNK", "512".to_string()),
        ("QWEN4_L2_ARENA_MODE", "ssm-only".to_string()),
        ("QWEN4_ID_ONLY_GREEDY_READBACK", "1".to_string()),
        ("QWEN4_DUAL_STREAM_GREEN_CTX", "1".to_string()),
        ("QWEN4_SCHED_MODE", "ecu-adaptive".to_string()),
    ]
}

fn host_swap_flag_warning(enable_host_swap: bool) -> Option<&'static str> {
    enable_host_swap.then_some(
        "[perence-5090] warning: --enable-host-swap is currently planner-only and is not wired into qwen4_server::live_server",
    )
}

fn run_shm_bridge_only(opts: &Rtx5090BootOverrides, bridge_port: u16) -> anyhow::Result<()> {
    let req = Rtx5090VramRequest {
        total_vram_bytes: RTX5090_TOTAL_VRAM_BYTES,
        max_seq_len: opts.max_seq_len,
        enable_host_swap: opts.enable_host_swap,
        ..Rtx5090VramRequest::default()
    };
    let plan = plan_rtx5090_vram(req)?;
    let shm_path = std::env::var("PERENCE_SHM_TELEMETRY_PATH")
        .unwrap_or_else(|_| DEFAULT_SHM_TELEMETRY_PATH.to_string());
    let handle = spawn_shm_telemetry_publisher_with_opts(
        std::path::Path::new(&shm_path),
        opts.shm_bridge_engine_name.clone(),
        bridge_port,
        opts.shm_bridge_log_file.clone().map(std::path::PathBuf::from),
        plan,
        L2ArenaConfig::default(),
        GreenCtxSchedulerBank::preallocate_for_sm_count(RTX5090_SM_COUNT),
    );
    if let Some(h) = handle {
        let _ = h.join();
    }
    Ok(())
}

#[cfg(not(feature = "cuda"))]
fn main() -> anyhow::Result<()> {
    let opts = parse_boot_overrides(std::env::args().skip(1));
    if let Some(msg) = host_swap_flag_warning(opts.enable_host_swap) {
        eprintln!("{msg}");
    }
    if let Some(bridge_port) = opts.shm_bridge_only_port {
        return run_shm_bridge_only(&opts, bridge_port);
    }

    if !opts.show_help {
        eprintln!("{STARTUP_BANNER}");
    }
    let req = Rtx5090VramRequest {
        total_vram_bytes: RTX5090_TOTAL_VRAM_BYTES,
        max_seq_len: opts.max_seq_len,
        enable_host_swap: opts.enable_host_swap,
        ..Rtx5090VramRequest::default()
    };
    if let Ok(plan) = plan_rtx5090_vram(req) {
        let env_defaults = compute_rtx5090_env_defaults(&plan, RTX5090_L2_BYTES);
        let ecu = Rtx5090TelemetryEcu::new(RTX5090_POWER_LIMIT_W);
        let bank = GreenCtxSchedulerBank::preallocate_for_sm_count(RTX5090_SM_COUNT);
        eprintln!(
            "Planned RTX 5090 profile: ctx={} slots={} kv_pages={} ({} defaults, {} SMs, ECU {:.0}W)",
            plan.max_seq_len,
            plan.max_concurrent_slots,
            plan.kv_pages,
            env_defaults.len(),
            bank.total_sms,
            ecu.power_limit_w
        );
    }
    eprintln!(
        "perence-5090 requires CUDA support.\n\
         Build with: cargo build --release -p perence-5090 --features cuda"
    );
    std::process::exit(1);
}

#[cfg(feature = "cuda")]
fn main() -> anyhow::Result<()> {
    let opts = parse_boot_overrides(std::env::args().skip(1));
    if let Some(msg) = host_swap_flag_warning(opts.enable_host_swap) {
        eprintln!("{msg}");
    }
    if let Some(bridge_port) = opts.shm_bridge_only_port {
        return run_shm_bridge_only(&opts, bridge_port);
    }

    if !opts.show_help {
        eprintln!("{STARTUP_BANNER}");
    }

    let req = Rtx5090VramRequest {
        total_vram_bytes: RTX5090_TOTAL_VRAM_BYTES,
        max_seq_len: opts.max_seq_len,
        enable_host_swap: opts.enable_host_swap,
        ..Rtx5090VramRequest::default()
    };
    let plan = plan_rtx5090_vram(req)?;
    let tuning = Rtx5090KernelTuning::for_rtx5090();
    let ecu = Rtx5090TelemetryEcu::new(RTX5090_POWER_LIMIT_W);
    if !opts.show_help {
        if let Some(sample) = Rtx5090TelemetryEcu::poll_nvidia_smi(0) {
            let dec = ecu.evaluate(&sample, tuning.max_spec_k_single_stream);
            eprintln!(
                "[perence-5090] Discrete ECU: die={}C power={:.1}/{:.0}W PCIe Gen{}x{} regime={:?} max_k={}",
                sample.die_temp_c,
                sample.power_draw_w,
                sample.power_limit_w,
                sample.pcie_gen,
                sample.pcie_width,
                dec.regime,
                dec.max_spec_k
            );
        }
        eprintln!(
            "[perence-5090] 32 GiB VRAM plan: ctx={} slots={} kv_pages={} ({:.2} GiB ElasticVMM) qsa={:?} ({} MiB) headroom={:.2} GiB",
            plan.max_seq_len,
            plan.max_concurrent_slots,
            plan.kv_pages,
            plan.kv_pool_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            plan.qsa_indexer_mode,
            plan.qsa_indexer_bytes / (1024 * 1024),
            plan.headroom_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        );
    }

    for (k, v) in compute_rtx5090_env_defaults(&plan, RTX5090_L2_BYTES) {
        if std::env::var_os(k).is_none() {
            unsafe {
                std::env::set_var(k, v);
            }
        }
    }

    let _shm_pub = if !opts.show_help {
        let shm_path = std::env::var("PERENCE_SHM_TELEMETRY_PATH")
            .unwrap_or_else(|_| DEFAULT_SHM_TELEMETRY_PATH.to_string());
        spawn_shm_telemetry_publisher(
            std::path::Path::new(&shm_path),
            opts.listen_port,
            plan.clone(),
            L2ArenaConfig::default(),
            GreenCtxSchedulerBank::preallocate_for_sm_count(RTX5090_SM_COUNT),
        )
    } else {
        None
    };

    let service_cpus = qwen4_core::thread_affinity::host_topology()
        .service_cpus
        .clone();
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .on_thread_start(move || {
            service_cpus.apply_to_current_thread();
        })
        .build()?;
    let forwarded_args = strip_wrapper_only_args(std::env::args().skip(1));
    rt.block_on(qwen4_server::live_server::run_with_args(forwarded_args))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn boot_overrides_parse_64k_and_256k_profiles() {
        let d = parse_boot_overrides(["--port", "18600"]);
        assert_eq!(d.max_seq_len, 65_536);
        assert!(!d.enable_host_swap);
        assert!(!d.show_help);

        let big = parse_boot_overrides(["--context-profile", "256k", "--enable-host-swap"]);
        assert_eq!(big.max_seq_len, 262_144);
        assert!(big.enable_host_swap);
        assert_eq!(parse_boot_overrides(["--context-profile", "500k"]).max_seq_len, 500_000);
        assert_eq!(parse_boot_overrides(["--context-profile=500k"]).max_seq_len, 500_000);

        let help = parse_boot_overrides(["--help"]);
        assert!(help.show_help);
    }

    #[test]
    fn env_defaults_include_elastic_vmm_and_wide_l2_gdn_subtile() {
        let plan = plan_rtx5090_vram(Rtx5090VramRequest::default()).unwrap();
        let defs = compute_rtx5090_env_defaults(&plan, RTX5090_L2_BYTES);
        assert!(defs.iter().any(|(k, v)| *k == "QWEN4_ELASTIC_VMM_KV" && v == "1"));
        assert!(defs.iter().any(|(k, v)| *k == "QWEN4_GDN_L2_SUBTILE_MAX_B" && v == "4096"));
        assert!(defs.iter().any(|(k, v)| *k == "QWEN4_MAX_CONCURRENT_SLOTS" && v == "32"));
        assert!(defs.iter().any(|(k, v)| *k == "QWEN4_MAX_PREFILL_CHUNK" && v == "2048"));
        assert!(defs.iter().any(|(k, v)| *k == "QWEN4_BG_PREFILL_CHUNK" && v == "512"));
        assert!(defs.iter().any(|(k, v)| *k == "QWEN4_L2_ARENA_MODE" && v == "ssm-only"));
        assert!(defs.iter().any(|(k, v)| *k == "QWEN4_ID_ONLY_GREEDY_READBACK" && v == "1"));
        assert!(!defs.iter().any(|(k, _)| *k == "QWEN4_CONCURRENT_SPEC_MAX_K"));
        assert!(
            !defs.iter().any(|(k, _)| *k == "QWEN4_PDL"),
            "dead QWEN4_PDL env var must not be exported while qwen4-server ignores it"
        );
    }

    #[test]
    fn dead_wrapper_flags_emit_explicit_warnings() {
        assert!(host_swap_flag_warning(false).is_none());
        let msg = host_swap_flag_warning(true).expect("must warn on planner-only --enable-host-swap");
        assert!(msg.contains("planner-only"));
    }

    #[test]
    fn rtx5090_four_row_verification_uses_tensor_cores() {
        let plan = plan_rtx5090_vram(Rtx5090VramRequest::default()).unwrap();
        let defs = compute_rtx5090_env_defaults(&plan, RTX5090_L2_BYTES);
        assert!(defs.iter().any(|(k, v)| *k == "QWEN4_V17_TC_MIN_B" && v == "4"));
        assert!(!defs.iter().any(|(k, _)| *k == "QWEN4_DFLASH2_DRAFT_LEN"));
    }

    #[test]
    fn prompt_index_covers_every_position_in_each_profile() {
        for max_seq_len in [65_536, 131_072, 262_144, 500_000] {
            let plan = plan_rtx5090_vram(Rtx5090VramRequest {
                max_seq_len,
                ..Rtx5090VramRequest::default()
            })
            .unwrap();
            let defs = compute_rtx5090_env_defaults(&plan, RTX5090_L2_BYTES);
            assert!(defs.contains(&("QWEN4_QSA_MAX_SEQ_LEN", max_seq_len.to_string())));
        }
    }

    #[test]
    fn experimental_500k_uses_smaller_prompt_chunks_only_at_the_ceiling() {
        for (max_seq_len, expected) in [(262_144, "2048"), (500_000, "2048")] {
            let plan = plan_rtx5090_vram(Rtx5090VramRequest {
                max_seq_len,
                ..Rtx5090VramRequest::default()
            })
            .unwrap();
            let defs = compute_rtx5090_env_defaults(&plan, RTX5090_L2_BYTES);
            assert!(defs.iter().any(|(k, v)| *k == "QWEN4_MAX_PREFILL_CHUNK" && v == expected));
        }
    }

    #[test]
    fn strip_wrapper_only_args_consumes_5090_flags_and_preserves_server_flags() {
        let forwarded = strip_wrapper_only_args([
            "--port",
            "18600",
            "--context-profile",
            "128k",
            "--enable-host-swap",
            "--model-dir",
            "/models/qwen4",
            "--context-profile=256k",
            "--swizzle-nvfp4-scales",
        ]);
        assert_eq!(
            forwarded,
            vec![
                "--port",
                "18600",
                "--model-dir",
                "/models/qwen4",
                "--swizzle-nvfp4-scales",
            ]
        );
    }
}
