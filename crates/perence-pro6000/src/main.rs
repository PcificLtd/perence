use perence_pro6000::{
    PRO6000_VISION_1080P_MAX_PIXELS, RTX_PRO_6000_SM_COUNT,
    green_ctx_scheduler::GreenCtxSchedulerBank,
    l2_arena::{L2ArenaConfig, L2ArenaMode, pro6000_gdn_l2_subtile_max_b},
    shm_telemetry::{DEFAULT_SHM_TELEMETRY_PATH, ENGINE_NAME, spawn_shm_telemetry_publisher_with_opts},
    vram_planner::{
        ContextPreset, DEFAULT_CONTEXT_TOKENS, Pro6000VramPlan, Pro6000VramRequest,
        plan_for_indexer,
    },
};
#[cfg(not(feature = "cuda"))]
use perence_pro6000::{
    RTX_PRO_6000_DEFAULT_POWER_LIMIT_W, telemetry_ecu::Pro6000TelemetryEcu,
};
#[cfg(feature = "cuda")]
use perence_pro6000::shm_telemetry::spawn_shm_telemetry_publisher;

const STARTUP_BANNER: &str = concat!(
    "  [#][#][#][ ]   PERENCE-PRO6000 v",
    env!("CARGO_PKG_VERSION"),
    "\n",
    "  [#][ ][ ][+]   Dedicated RTX PRO 6000 Blackwell Server Edition (188 SMs, 128 MiB L2, 96 GB ECC)\n",
    "  [#][#][#][ ]   Qwen4-35B-A3B-NVFP4 + DFlash2 | 1M Unified ElasticVMM + 188-SM Green Contexts\n",
    "  [#][ ][ ][ ]   MIT License | https://github.com/PcificLtd/perence\n",
);

#[derive(Debug, Clone, PartialEq, Eq)]
struct Pro6000BootOverrides {
    max_seq_len: usize,
    listen_port: u16,
    l2_arena_mode: L2ArenaMode,
    enable_host_swap: bool,
    show_help: bool,
    shm_bridge_only_port: Option<u16>,
    shm_bridge_engine_name: String,
    shm_bridge_log_file: Option<String>,
}

fn parse_boot_overrides<I, S>(args: I) -> Pro6000BootOverrides
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let mut max_seq_len = DEFAULT_CONTEXT_TOKENS;
    let mut listen_port = std::env::var("PORT")
        .ok()
        .and_then(|s| s.trim().parse::<u16>().ok())
        .unwrap_or(8000);
    let mut l2_arena_mode = std::env::var("QWEN4_L2_ARENA_MODE")
        .ok()
        .and_then(|s| L2ArenaMode::parse_str(&s))
        .unwrap_or(L2ArenaMode::SsmPlusSharedExpert);
    let mut enable_host_swap = false;
    let mut show_help = false;
    let mut shm_bridge_only_port = None;
    let mut shm_bridge_engine_name = ENGINE_NAME.to_string();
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
                if let Some(val) = iter.next()
                    && let Some(preset) = ContextPreset::parse_str(val.as_ref())
                {
                    max_seq_len = preset.tokens();
                }
            }
            "--l2-arena-mode" => {
                if let Some(val) = iter.next()
                    && let Some(mode) = L2ArenaMode::parse_str(val.as_ref())
                {
                    l2_arena_mode = mode;
                }
            }
            other => {
                if let Some(val) = other.strip_prefix("--context-profile=")
                    && let Some(preset) = ContextPreset::parse_str(val)
                {
                    max_seq_len = preset.tokens();
                } else if let Some(val) = other.strip_prefix("--l2-arena-mode=")
                    && let Some(mode) = L2ArenaMode::parse_str(val)
                {
                    l2_arena_mode = mode;
                }
            }
        }
    }
    Pro6000BootOverrides {
        max_seq_len,
        listen_port,
        l2_arena_mode,
        enable_host_swap,
        show_help,
        shm_bridge_only_port,
        shm_bridge_engine_name,
        shm_bridge_log_file,
    }
}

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
            "--context-profile"
            | "--l2-arena-mode"
            | "--shm-bridge-only"
            | "--engine-name"
            | "--log-file" => {
                let _ = iter.next();
            }
            _ if s.starts_with("--context-profile=")
                || s.starts_with("--l2-arena-mode=")
                || s.starts_with("--shm-bridge-only=")
                || s.starts_with("--engine-name=")
                || s.starts_with("--log-file=") => {}
            _ => out.push(s.to_string()),
        }
    }
    out
}

fn has_ring_kernel(path: &std::path::Path) -> bool {
    use std::io::Read;

    let Ok(file) = std::fs::File::open(path) else {
        return false;
    };
    let mut prefix = Vec::with_capacity(65536);
    file.take(65536).read_to_end(&mut prefix).is_ok()
        && prefix.split(|&b| b == 0).any(|name| {
            name.ends_with(b"qsa_indexer_prep_pool_mrope3d_fp8_ring_sm120")
        })
}

fn plan_for_launch(
    opts: &Pro6000BootOverrides,
    args: &[String],
    env: impl Fn(&str) -> Option<String>,
    has_ring: impl FnOnce(&std::path::Path) -> bool,
) -> anyhow::Result<Pro6000VramPlan> {
    let cli = qwen4_server::live_server::protocol::parse_cli_with_env(args, &env)
        .map_err(anyhow::Error::msg)?
        .unwrap_or_default();
    let default = Pro6000VramRequest::default();
    let req = Pro6000VramRequest {
        max_seq_len: if cli.max_seq_len_auto { opts.max_seq_len } else { cli.max_seq_len },
        kv_dtype: cli.kv_cache_dtype.unwrap_or(default.kv_dtype),
        max_concurrent_slots: cli.max_concurrent_slots_override.unwrap_or(default.max_concurrent_slots),
        enable_vision: cli.enable_vision,
        enable_host_swap: opts.enable_host_swap,
        ..default
    };
    let knobs = qwen4_server::gpu_engine::Wave3cKnobs::from_lookup(&env);
    let covered = if knobs.qsa_sparse && req.kv_dtype != qwen4_core::KvCacheDType::BF16 {
        knobs.qsa_max_seq_len.unwrap_or(req.max_seq_len)
    } else {
        0
    };
    let chunk = if covered > 0 && has_ring(&cli.cubin_path) {
        cli.max_prefill_chunk
            .or_else(|| env("QWEN4_MAX_PREFILL_CHUNK")?.trim().parse().ok().filter(|&n| n > 0))
            .unwrap_or(perence_pro6000::PRO6000_PREFILL_CHUNK)
    } else {
        req.max_seq_len
    };
    Ok(plan_for_indexer(req, covered, chunk)?)
}

fn compute_pro6000_env_defaults(
    plan: &Pro6000VramPlan,
    l2_cfg: &L2ArenaConfig,
) -> Vec<(&'static str, String)> {
    let gdn_subtile = pro6000_gdn_l2_subtile_max_b(l2_cfg.total_l2_bytes, false);
    vec![
        ("SWIZZLE_NVFP4_SCALES", "1".to_string()),
        ("NVFP4_LM_HEAD", "1".to_string()),
        ("QWEN4_ENGRAM_RAM_CACHE", "1".to_string()),
        ("QWEN4_PLE_VRAM", "auto".to_string()),
        ("QWEN4_QSA_DECODE_MIN_POS", "16384".to_string()),
        ("QWEN4_V17_TC_MIN_B", "2".to_string()),
        ("QWEN4_ELASTIC_VMM_KV", "1".to_string()),
        ("QWEN4_GDN_L2_SUBTILE_MAX_B", gdn_subtile.to_string()),
        (
            "QWEN4_MAX_CONCURRENT_SLOTS",
            plan.max_concurrent_slots.to_string(),
        ),
        ("MAX_SEQ_LEN", plan.max_seq_len.to_string()),
        ("QWEN4_QSA_MAX_SEQ_LEN", plan.qsa_covered_tokens.to_string()),
        (
            "VIT_MAX_PIXELS",
            PRO6000_VISION_1080P_MAX_PIXELS.to_string(),
        ),
        ("QWEN4_L2_ARENA_MODE", l2_cfg.mode.as_str().to_string()),
        ("QWEN4_W4A4_PREFILL_MIN_B", "9".to_string()),
        ("QWEN4_V30_MOE_M16", "1".to_string()),
        ("QWEN4_V30_LMHEAD", "1".to_string()),
        ("QWEN4_V21_DFLASH2_CONV", "1".to_string()),
        ("QWEN4_MAX_PREFILL_CHUNK", perence_pro6000::PRO6000_PREFILL_CHUNK.to_string()),
        ("QWEN4_DUAL_STREAM_GREEN_CTX", "1".to_string()),
        ("QWEN4_SCHED_MODE", "ecu-adaptive".to_string()),
    ]
}

fn host_swap_flag_warning(enable_host_swap: bool) -> Option<&'static str> {
    enable_host_swap.then_some(
        "[perence-pro6000] warning: --enable-host-swap is currently planner-only and is not wired into qwen4_server::live_server",
    )
}

fn run_shm_bridge_only(
    opts: &Pro6000BootOverrides,
    bridge_port: u16,
    l2_cfg: L2ArenaConfig,
) -> anyhow::Result<()> {
    let args = strip_wrapper_only_args(std::env::args().skip(1));
    let plan = plan_for_launch(opts, &args, |k| std::env::var(k).ok(), has_ring_kernel)?;
    let shm_path = std::env::var("PERENCE_SHM_TELEMETRY_PATH")
        .unwrap_or_else(|_| DEFAULT_SHM_TELEMETRY_PATH.to_string());
    let handle = spawn_shm_telemetry_publisher_with_opts(
        std::path::Path::new(&shm_path),
        opts.shm_bridge_engine_name.clone(),
        bridge_port,
        opts.shm_bridge_log_file.clone().map(std::path::PathBuf::from),
        plan,
        l2_cfg,
        GreenCtxSchedulerBank::preallocate_for_sm_count(RTX_PRO_6000_SM_COUNT),
    );
    if let Some(h) = handle {
        let _ = h.join();
    }
    Ok(())
}

#[cfg(not(feature = "cuda"))]
pub fn main() -> anyhow::Result<()> {
    let opts = parse_boot_overrides(std::env::args().skip(1));
    let l2_cfg = L2ArenaConfig {
        mode: opts.l2_arena_mode,
        ..L2ArenaConfig::default()
    };
    if let Some(msg) = host_swap_flag_warning(opts.enable_host_swap) {
        eprintln!("{msg}");
    }
    if let Some(bridge_port) = opts.shm_bridge_only_port {
        return run_shm_bridge_only(&opts, bridge_port, l2_cfg);
    }

    if !opts.show_help {
        eprintln!("{STARTUP_BANNER}");
    }
    let args = strip_wrapper_only_args(std::env::args().skip(1));
    if let Ok(plan) = plan_for_launch(&opts, &args, |k| std::env::var(k).ok(), has_ring_kernel) {
        let env_defaults = compute_pro6000_env_defaults(&plan, &l2_cfg);
        let ecu = Pro6000TelemetryEcu::new(RTX_PRO_6000_DEFAULT_POWER_LIMIT_W);
        let bank = GreenCtxSchedulerBank::preallocate_for_sm_count(RTX_PRO_6000_SM_COUNT);
        eprintln!(
            "Planned RTX PRO 6000 profile: ctx={} slots={} kv_pages={} l2_mode={} ({} defaults, {} SMs, ECU default {:.0}W)",
            plan.max_seq_len,
            plan.max_concurrent_slots,
            plan.kv_pages,
            l2_cfg.mode.as_str(),
            env_defaults.len(),
            bank.total_sms,
            ecu.default_power_limit_w
        );
    }
    eprintln!(
        "perence-pro6000 requires CUDA support.\n\
         Build with: cargo build --release -p perence-pro6000 --features cuda"
    );
    std::process::exit(1);
}

#[cfg(feature = "cuda")]
pub fn main() -> anyhow::Result<()> {
    let opts = parse_boot_overrides(std::env::args().skip(1));
    let l2_cfg = L2ArenaConfig {
        mode: opts.l2_arena_mode,
        ..L2ArenaConfig::default()
    };
    if let Some(msg) = host_swap_flag_warning(opts.enable_host_swap) {
        eprintln!("{msg}");
    }
    if let Some(bridge_port) = opts.shm_bridge_only_port {
        return run_shm_bridge_only(&opts, bridge_port, l2_cfg);
    }

    if !opts.show_help {
        eprintln!("{STARTUP_BANNER}");
    }

    let total_vram_bytes = perence_pro6000::RTX_PRO_6000_TOTAL_VRAM_BYTES;
    let forwarded_args = strip_wrapper_only_args(std::env::args().skip(1));
    let plan = plan_for_launch(&opts, &forwarded_args, |k| std::env::var(k).ok(), has_ring_kernel)?;
    if !opts.show_help {
        eprintln!(
            "[perence-pro6000] 96 GB VRAM plan (nominal={:.2} GiB): ctx={} slots={} kv_pages={} ({:.2} GiB ElasticVMM) qsa={}tok ({:.2} GiB cache + {:.2} GiB scratch) l2_mode={} (cap={} MiB) vit_max_px={}",
            total_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            plan.max_seq_len,
            plan.max_concurrent_slots,
            plan.kv_pages,
            plan.kv_pool_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            plan.qsa_covered_tokens,
            plan.qsa_indexer_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            plan.qsa_score_scratch_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            l2_cfg.mode.as_str(),
            l2_cfg.effective_persisting_cap_bytes() / (1024 * 1024),
            plan.vision_max_pixels,
        );
    }

    for (k, v) in compute_pro6000_env_defaults(&plan, &l2_cfg) {
        if std::env::var_os(k).is_none() {
            unsafe {
                std::env::set_var(k, v);
            }
        }
    }

    let _shm_pub = if !opts.show_help {
        let shm_path = std::env::var("PERENCE_SHM_TELEMETRY_PATH")
            .unwrap_or_else(|_| DEFAULT_SHM_TELEMETRY_PATH.to_string());
        let green_plan = GreenCtxSchedulerBank::preallocate_for_sm_count(RTX_PRO_6000_SM_COUNT);
        spawn_shm_telemetry_publisher(
            std::path::Path::new(&shm_path),
            opts.listen_port,
            plan.clone(),
            l2_cfg,
            green_plan,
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
    rt.block_on(qwen4_server::live_server::run_with_args(forwarded_args))
}

#[cfg(test)]
mod tests {
    use super::*;
    use perence_pro6000::vram_planner::plan_pro6000_vram;

    #[test]
    fn disabled_sparse_attention_reserves_nothing_and_skips_image_probe() {
        let opts = parse_boot_overrides(["--context-profile", "1m"]);
        let env = |k: &str| (k == "QWEN4_QSA_SPARSE").then(|| "0".to_owned());
        let plan = plan_for_launch(&opts, &[], env, |_| panic!("unneeded lookup")).unwrap();
        assert_eq!(plan.qsa_covered_tokens, 0);
        assert_eq!(plan.qsa_indexer_bytes + plan.qsa_score_scratch_bytes, 0);
        let args = strip_wrapper_only_args(["--kv-dtype", "bf16"]);
        let bf = plan_for_launch(&opts, &args, |_| None, |_| panic!("unused indexer")).unwrap();
        assert_eq!(bf.qsa_covered_tokens, 0);
        let env = |k: &str| (k == "QWEN4_QSA_MAX_SEQ_LEN").then(|| " 524288 ".to_owned());
        let plan = plan_for_launch(&opts, &[], env, |_| true).unwrap();
        assert_eq!(plan.qsa_covered_tokens, 524_288);
    }

    #[test]
    fn launch_plan_honors_cache_dtype_chunk_override_and_legacy_image() {
        let opts = parse_boot_overrides(["--context-profile", "1m"]);
        let env = |k: &str| match k {
            "QWEN4_MAX_PREFILL_CHUNK" => Some("10240".to_owned()),
            "KV_DTYPE" => Some("fp8".to_owned()),
            _ => None,
        };
        let args = strip_wrapper_only_args([
            "--context-profile", "1m", "--kv-dtype", "bf16", "--max-prefill-chunk", "32768",
            "--max-concurrent-slots", "16",
        ]);
        let plan = plan_for_launch(&opts, &args, env, |_| true).unwrap();
        assert_eq!(plan.kv_dtype, qwen4_core::KvCacheDType::BF16);
        assert_eq!(plan.max_concurrent_slots, 1);
        assert_eq!(plan.qsa_covered_tokens, 0);
        assert_eq!(plan.qsa_indexer_bytes + plan.qsa_score_scratch_bytes, 0);
        let args = strip_wrapper_only_args([
            "--context-profile", "1m", "--kv-dtype", "fp8", "--max-prefill-chunk", "32768",
            "--max-concurrent-slots", "16",
        ]);
        let large = plan_for_launch(&opts, &args, env, |_| true).unwrap();
        assert_eq!(large.max_concurrent_slots, 16);
        assert_eq!(large.qsa_covered_tokens, 1_048_576);
        assert_eq!(large.qsa_indexer_bytes, 490 * 1024 * 1024);
        let before = plan_for_launch(&opts, &args, env, |_| false).unwrap();
        assert_eq!(before.qsa_indexer_bytes, 2890 * 1024 * 1024);
        let small = plan_for_launch(&opts, &[], env, |_| true).unwrap();
        assert_eq!(small.kv_dtype, qwen4_core::KvCacheDType::FP8E4M3);
        assert_eq!(small.qsa_indexer_bytes, 370 * 1024 * 1024);
        let invalid = strip_wrapper_only_args(["--kv-dtype", "nvfp4"]);
        assert!(plan_for_launch(&opts, &invalid, env, |_| true).is_err());
    }

    #[test]
    fn boot_overrides_parse_256k_512k_1m_and_l2_arena_modes() {
        let d = parse_boot_overrides(["--port", "18600"]);
        assert_eq!(d.max_seq_len, 262_144);
        assert_eq!(d.l2_arena_mode, L2ArenaMode::SsmPlusSharedExpert);
        assert!(!d.enable_host_swap);

        let p512 = parse_boot_overrides(["--context-profile", "512k", "--l2-arena-mode", "ssm-shared"]);
        assert_eq!(p512.max_seq_len, 524_288);
        assert_eq!(p512.l2_arena_mode, L2ArenaMode::SsmPlusSharedExpert);

        let p1m = parse_boot_overrides([
            "--context-profile=1m",
            "--l2-arena-mode=ssm-hot-routed",
            "--enable-host-swap",
        ]);
        assert_eq!(p1m.max_seq_len, 1_048_576);
        assert_eq!(p1m.l2_arena_mode, L2ArenaMode::SsmPlusHotRouted);
        assert!(p1m.enable_host_swap);
    }

    #[test]
    fn env_defaults_have_no_64k_qsa_clamp_no_256k_cap_and_set_1080p_vit() {
        let req = Pro6000VramRequest {
            max_seq_len: 1_048_576,
            ..Pro6000VramRequest::default()
        };
        let plan = plan_pro6000_vram(req).unwrap();
        let l2_cfg = L2ArenaConfig {
            mode: L2ArenaMode::SsmPlusSharedExpert,
            ..L2ArenaConfig::default()
        };
        let defs = compute_pro6000_env_defaults(&plan, &l2_cfg);
        assert!(defs.iter().any(|(k, v)| *k == "QWEN4_MAX_PREFILL_CHUNK" && v == "10240"));
        assert!(defs.iter().any(|(k, v)| *k == "MAX_SEQ_LEN" && v == "1048576"));
        assert!(
            defs.iter()
                .any(|(k, v)| *k == "QWEN4_QSA_MAX_SEQ_LEN" && v == "1048576"),
            "PRO 6000 must never clamp QSA to 64K"
        );
        assert!(defs.iter().any(|(k, v)| *k == "VIT_MAX_PIXELS" && v == "2088960"));
        assert!(defs.iter().any(|(k, v)| *k == "QWEN4_PLE_VRAM" && v == "auto"));
        assert!(defs.iter().any(|(k, v)| *k == "QWEN4_QSA_DECODE_MIN_POS" && v == "16384"));
        assert!(defs.iter().any(|(k, v)| *k == "QWEN4_V17_TC_MIN_B" && v == "2"));
        assert!(defs.iter().any(|(k, v)| *k == "QWEN4_L2_ARENA_MODE" && v == "ssm-shared"));
        assert!(defs.iter().any(|(k, v)| *k == "QWEN4_MAX_CONCURRENT_SLOTS" && v == "64"));
        assert!(defs.iter().any(|(k, v)| *k == "QWEN4_GDN_L2_SUBTILE_MAX_B" && v == "10240"));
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
    fn strip_wrapper_only_args_consumes_pro6000_flags_and_preserves_server_flags() {
        let forwarded = strip_wrapper_only_args([
            "--port",
            "18600",
            "--context-profile",
            "1m",
            "--l2-arena-mode",
            "ssm-hot-routed",
            "--enable-host-swap",
            "--model-dir",
            "/models/qwen4",
            "--l2-arena-mode=ssm-shared",
            "--max-seq-len",
            "1048576",
        ]);
        assert_eq!(
            forwarded,
            vec![
                "--port",
                "18600",
                "--model-dir",
                "/models/qwen4",
                "--max-seq-len",
                "1048576",
            ]
        );
    }
}
