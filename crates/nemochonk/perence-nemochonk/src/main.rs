use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
#[cfg(feature = "cuda")]
use std::time::Instant;

use anyhow::{Context, Result, bail};
#[cfg(feature = "cuda")]
use tracing::info;

use nemochonk_core::KvCacheDType;
use perence_nemochonk::scheduler::{SchedulerConfig, SchedulerHandle, pin_current_thread_to_cpus};
use perence_nemochonk::server::{NemoChonkServer, bind_and_serve};
use perence_nemochonk::tokenizer::TekkenTokenizer;

#[derive(Debug)]
struct CliConfig {
    bind: String,
    ncbin: Option<PathBuf>,
    cubin: Option<PathBuf>,
    tekken: Option<PathBuf>,
    served_model_name: String,
    max_seq_len: usize,
    max_concurrent_slots: usize,
    max_prefill_chunk: usize,
    kv_dtype: KvCacheDType,
    mtp_enabled: bool,
    green_ctx_enabled: bool,
    l2_arena_mib: usize,
    tokio_workers: usize,
    max_blocking_threads: usize,
    http_cpus: Option<Vec<usize>>,
    rdma_cpu: Option<usize>,
    rdma_cpu_explicit: bool,
    sched: SchedulerConfig,
    mock: bool,
    verify_parity: bool,
    mtp_depth: usize,
    mtp_adaptive: bool,
    bench_only: bool,
    bench_chunk_sweep: Vec<usize>,
    tp_size: u32,
    tp_rank: u32,
    tp_ip: Option<String>,
    tp_peer: Option<String>,
    tp_port: u16,
    tp_rdma_dev: Option<String>,
    tp_gid_index: Option<u32>,
    tp_transport: String,
    tp_cubin: Option<PathBuf>,
    tp_follower: bool,
    vision_weights: Option<PathBuf>,
    vision_worker: Option<PathBuf>,
    vision_python: Option<PathBuf>,
    no_vision: bool,
}

fn parse_cpu_list(spec: &str) -> Result<Vec<usize>> {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        bail!("empty CPU list");
    }
    let mut cpus = Vec::new();
    for part in trimmed.split(',') {
        let tok = part.trim();
        if tok.is_empty() {
            bail!("invalid CPU list '{spec}'");
        }
        if let Some((a, b)) = tok.split_once('-') {
            let start: usize = a.trim().parse().with_context(|| format!("invalid CPU '{tok}'"))?;
            let end: usize = b.trim().parse().with_context(|| format!("invalid CPU '{tok}'"))?;
            if start > end {
                bail!("inverted CPU range '{tok}'");
            }
            for c in start..=end {
                if !cpus.contains(&c) {
                    cpus.push(c);
                }
            }
        } else {
            let c: usize = tok.parse().with_context(|| format!("invalid CPU '{tok}'"))?;
            if !cpus.contains(&c) {
                cpus.push(c);
            }
        }
    }
    Ok(cpus)
}

fn env_usize(name: &str) -> Option<usize> {
    std::env::var(name).ok().and_then(|v| v.trim().parse().ok())
}

fn env_u64(name: &str) -> Option<u64> {
    std::env::var(name).ok().and_then(|v| v.trim().parse().ok())
}

fn default_http_cpus() -> Option<Vec<usize>> {
    #[cfg(target_os = "linux")]
    {
        let n = std::thread::available_parallelism().ok()?.get();
        if n >= 20 {
            return Some(vec![0, 1, 2, 3, 4]);
        }
    }
    None
}

fn parse_cli_args(raw_args: impl IntoIterator<Item = String>) -> Result<CliConfig> {
    let mut args = raw_args.into_iter();
    let mut sched = SchedulerConfig::default();
    if let Some(c) = env_usize("PERENCE_GPU_CPU") {
        sched.gpu_cpu = Some(c);
    }
    if let Some(m) = env_usize("PERENCE_MTP_MAX_CONCURRENCY") {
        sched.mtp_max_concurrency = m;
    }
    if let Some(u) = env_u64("PERENCE_BATCH_COALESCE_US") {
        sched.batch_coalesce_us = u;
    }
    if let Some(p) = env_usize("PERENCE_PREFIX_CHECKPOINT_CHUNKS") {
        sched.prefix_checkpoint_chunks = p;
    }

    let (rdma_cpu, rdma_cpu_explicit) = match std::env::var("PERENCE_RDMA_CPU") {
        Ok(s) if s.trim().eq_ignore_ascii_case("none") => (None, true),
        Ok(s) if !s.trim().is_empty() => (
            Some(
                s.trim()
                    .parse::<usize>()
                    .with_context(|| format!("invalid PERENCE_RDMA_CPU '{s}'"))?,
            ),
            true,
        ),
        _ => (None, false),
    };

    let mut cfg = CliConfig {
        bind: "127.0.0.1:18605".to_string(),
        ncbin: None,
        cubin: None,
        tekken: None,
        served_model_name: "NemoChonk-Nano-95B-A7B-NVFP4".to_string(),
        max_seq_len: 1_048_576,
        max_concurrent_slots: 64,
        max_prefill_chunk: 2048,
        kv_dtype: KvCacheDType::Fp8E4M3,
        mtp_enabled: true,
        green_ctx_enabled: true,
        l2_arena_mib: 12,
        tokio_workers: env_usize("PERENCE_TOKIO_WORKERS").unwrap_or(4).max(1),
        max_blocking_threads: env_usize("PERENCE_MAX_BLOCKING_THREADS").unwrap_or(4).max(1),
        http_cpus: match std::env::var("PERENCE_HTTP_CPUS") {
            Ok(s) if s.trim().eq_ignore_ascii_case("none") => None,
            Ok(s) if !s.trim().is_empty() => Some(parse_cpu_list(&s)?),
            _ => default_http_cpus(),
        },
        rdma_cpu,
        rdma_cpu_explicit,
        sched,
        mock: false,
        verify_parity: false,
        mtp_depth: env_usize("PERENCE_MTP_DEPTH")
            .unwrap_or(3)
            .clamp(1, 5),
        mtp_adaptive: !matches!(
            std::env::var("PERENCE_NO_MTP_ADAPTIVE"),
            Ok(v) if matches!(v.trim(), "1" | "true" | "on" | "yes")
        ),
        bench_only: false,
        bench_chunk_sweep: Vec::new(),
        tp_size: 1,
        tp_rank: 0,
        tp_ip: None,
        tp_peer: None,
        tp_port: 18_765,
        tp_rdma_dev: None,
        tp_gid_index: None,
        tp_transport: "auto".to_string(),
        tp_cubin: None,
        tp_follower: false,
        vision_weights: None,
        vision_worker: None,
        vision_python: None,
        no_vision: false,
    };

    while let Some(a) = args.next() {
        match a.as_str() {
            "--bind" => cfg.bind = args.next().context("--bind")?,
            "--ncbin" => cfg.ncbin = Some(PathBuf::from(args.next().context("--ncbin")?)),
            "--cubin" => cfg.cubin = Some(PathBuf::from(args.next().context("--cubin")?)),
            "--tekken" => cfg.tekken = Some(PathBuf::from(args.next().context("--tekken")?)),
            "--served-model-name" => {
                cfg.served_model_name = args.next().context("--served-model-name")?;
            }
            "--max-seq-len" => cfg.max_seq_len = args.next().context("--max-seq-len")?.parse()?,
            "--max-concurrent-slots" => {
                cfg.max_concurrent_slots =
                    args.next().context("--max-concurrent-slots")?.parse()?;
            }
            "--max-prefill-chunk" => {
                cfg.max_prefill_chunk = args.next().context("--max-prefill-chunk")?.parse()?;
            }
            "--kv-dtype" => {
                cfg.kv_dtype = match args.next().context("--kv-dtype")?.as_str() {
                    "fp8" => KvCacheDType::Fp8E4M3,
                    "bf16" => KvCacheDType::Bf16,
                    other => bail!("unsupported --kv-dtype '{other}' (only fp8|bf16 allowed)"),
                };
            }
            "--no-mtp" => cfg.mtp_enabled = false,
            "--no-green-ctx" => cfg.green_ctx_enabled = false,
            "--l2-arena-mib" => cfg.l2_arena_mib = args.next().context("--l2-arena-mib")?.parse()?,
            "--tokio-workers" => {
                cfg.tokio_workers = args
                    .next()
                    .context("--tokio-workers")?
                    .parse::<usize>()?
                    .max(1);
            }
            "--max-blocking-threads" => {
                cfg.max_blocking_threads = args
                    .next()
                    .context("--max-blocking-threads")?
                    .parse::<usize>()?
                    .max(1);
            }
            "--gpu-cpu" => {
                let raw = args.next().context("--gpu-cpu")?;
                cfg.sched.gpu_cpu = if raw == "none" {
                    None
                } else {
                    Some(raw.parse()?)
                };
            }
            "--http-cpus" => {
                let raw = args.next().context("--http-cpus")?;
                cfg.http_cpus = if raw == "none" {
                    None
                } else {
                    Some(parse_cpu_list(&raw)?)
                };
            }
            "--rdma-cpu" => {
                let raw = args.next().context("--rdma-cpu")?;
                cfg.rdma_cpu_explicit = true;
                cfg.rdma_cpu = if raw.eq_ignore_ascii_case("none") {
                    None
                } else {
                    Some(
                        raw.parse()
                            .with_context(|| format!("invalid --rdma-cpu '{raw}'"))?,
                    )
                };
            }
            "--mtp-max-concurrency" => {
                cfg.sched.mtp_max_concurrency =
                    args.next().context("--mtp-max-concurrency")?.parse()?;
            }
            "--batch-coalesce-us" => {
                cfg.sched.batch_coalesce_us =
                    args.next().context("--batch-coalesce-us")?.parse()?;
            }
            "--prefix-checkpoint-chunks" => {
                cfg.sched.prefix_checkpoint_chunks =
                    args.next().context("--prefix-checkpoint-chunks")?.parse()?;
            }
            "--mock" => cfg.mock = true,
            "--verify-parity" => cfg.verify_parity = true,
            "--mtp-depth" => {
                let raw = args.next().context("--mtp-depth")?;
                let depth: usize = raw.parse().with_context(|| format!("invalid --mtp-depth '{raw}'"))?;
                if !(1..=5).contains(&depth) {
                    bail!("--mtp-depth must be between 1 and 5 (got {depth})");
                }
                cfg.mtp_depth = depth;
            }
            "--no-mtp-adaptive" => cfg.mtp_adaptive = false,
            "--bench-only" => cfg.bench_only = true,
            "--bench-chunk-sweep" => {
                let raw = args.next().context("--bench-chunk-sweep")?;
                cfg.bench_chunk_sweep = raw
                    .split(',')
                    .map(|p| p.trim())
                    .filter(|p| !p.is_empty())
                    .map(|p| {
                        let v: usize = p
                            .parse()
                            .with_context(|| format!("invalid chunk size '{p}' in --bench-chunk-sweep"))?;
                        if v < 32 {
                            bail!("--bench-chunk-sweep chunk size {v} is too small (min 32)");
                        }
                        Ok(v)
                    })
                    .collect::<Result<Vec<usize>>>()?;
                if cfg.bench_chunk_sweep.is_empty() {
                    bail!("--bench-chunk-sweep requires at least one chunk size");
                }
            }
            "--tp-size" => {
                cfg.tp_size = args.next().context("--tp-size")?.parse()?;
                if cfg.tp_size != 1 && cfg.tp_size != 2 {
                    bail!("--tp-size must be 1 or 2 (got {})", cfg.tp_size);
                }
            }
            "--tp-rank" => cfg.tp_rank = args.next().context("--tp-rank")?.parse()?,
            "--tp-ip" => cfg.tp_ip = Some(args.next().context("--tp-ip")?),
            "--tp-peer" => cfg.tp_peer = Some(args.next().context("--tp-peer")?),
            "--tp-port" => cfg.tp_port = args.next().context("--tp-port")?.parse()?,
            "--tp-rdma-dev" => cfg.tp_rdma_dev = Some(args.next().context("--tp-rdma-dev")?),
            "--tp-gid-index" => {
                cfg.tp_gid_index = Some(args.next().context("--tp-gid-index")?.parse()?);
            }
            "--tp-transport" => {
                let raw = args.next().context("--tp-transport")?;
                match raw.trim().to_ascii_lowercase().as_str() {
                    "auto" | "rdma" | "verbs" | "tcp" => cfg.tp_transport = raw,
                    other => bail!("unsupported --tp-transport '{other}' (expected auto|rdma|tcp)"),
                }
            }
            "--tp-cubin" => cfg.tp_cubin = Some(PathBuf::from(args.next().context("--tp-cubin")?)),
            "--tp-follower" => cfg.tp_follower = true,
            "--vision-weights" => {
                cfg.vision_weights = Some(PathBuf::from(args.next().context("--vision-weights")?));
            }
            "--vision-worker" => {
                cfg.vision_worker = Some(PathBuf::from(args.next().context("--vision-worker")?));
            }
            "--vision-python" => {
                cfg.vision_python = Some(PathBuf::from(args.next().context("--vision-python")?));
            }
            "--no-vision" => cfg.no_vision = true,
            other => bail!("unknown argument '{other}'"),
        }
    }
    if cfg.tp_rank >= cfg.tp_size {
        bail!(
            "--tp-rank {} out of range for --tp-size {}",
            cfg.tp_rank,
            cfg.tp_size
        );
    }
    if cfg.tp_follower && (cfg.tp_size != 2 || cfg.tp_rank != 1) {
        bail!("--tp-follower requires --tp-size 2 and --tp-rank 1");
    }
    if cfg.bench_only || !cfg.bench_chunk_sweep.is_empty() {
        cfg.verify_parity = true;
    }
    Ok(cfg)
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let cfg = parse_cli_args(std::env::args().skip(1))?;
    if cfg.rdma_cpu.is_some() && cfg.rdma_cpu == cfg.sched.gpu_cpu {
        tracing::warn!(
            rdma_cpu = ?cfg.rdma_cpu,
            gpu_cpu = ?cfg.sched.gpu_cpu,
            "RDMA proxy CPU overlaps GPU worker CPU; recommend separate X925 cores (e.g. --gpu-cpu 15 --rdma-cpu 16)"
        );
    }
    let build_tokio_rt = || -> Result<tokio::runtime::Runtime> {
        let mut rt_builder = tokio::runtime::Builder::new_multi_thread();
        rt_builder
            .worker_threads(cfg.tokio_workers)
            .max_blocking_threads(cfg.max_blocking_threads)
            .enable_all();
        if let Some(ref cpus) = cfg.http_cpus {
            let pin_cpus = cpus.clone();
            rt_builder.on_thread_start(move || {
                let _ = pin_current_thread_to_cpus(&pin_cpus);
            });
        }
        rt_builder.build().context("build tokio runtime")
    };

    if cfg.mock {
        let rt = build_tokio_rt()?;
        let tokenizer = if let Some(ref tk_path) = cfg.tekken {
            Arc::new(TekkenTokenizer::from_file(tk_path)?)
        } else {
            Arc::new(TekkenTokenizer::synthetic_for_test())
        };
        let scheduler = SchedulerHandle::spawn_mock();
        let addr: SocketAddr = cfg.bind.parse()?;
        return rt.block_on(bind_and_serve(
            addr,
            NemoChonkServer {
                served_model_name: cfg.served_model_name,
                tokenizer,
                scheduler,
                vision: None,
            },
        ));
    }

    #[cfg(not(feature = "cuda"))]
    {
        let _ = cfg;
        bail!("built without --features cuda (pass --mock for CPU testing)");
    }

    #[cfg(feature = "cuda")]
    {
        use nemochonk_model::gpu_engine::{
            EngineOptions, NemoChonkGpuEngine, TpOptions, TpTransportKind,
        };
        use perence_nemochonk::tp::{EngineRunner, TpMirror};

        let rt = if !cfg.tp_follower {
            Some(build_tokio_rt()?)
        } else {
            None
        };
        if cfg.rdma_cpu_explicit {
            let val = match cfg.rdma_cpu {
                Some(cpu) => cpu.to_string(),
                None => "none".to_string(),
            };
            // SAFETY: startup path before load_with_tp spawns any RDMA proxy threads.
            unsafe {
                std::env::set_var("PERENCE_TP_PROXY_CPU", val);
            }
        }
        let tk_path = cfg.tekken.context("missing --tekken <tekken.json>")?;
        let ncbin_path = cfg.ncbin.context("missing --ncbin <file.ncbin>")?;
        let cubin_path = cfg.cubin.context("missing --cubin <nemochonk_sm121a.cubin>")?;

        let vis_thread = if !cfg.tp_follower && !cfg.no_vision && !cfg.verify_parity {
            let weights = perence_nemochonk::vision::resolve_vision_weights(
                &ncbin_path,
                cfg.vision_weights.as_deref(),
            );
            let worker =
                perence_nemochonk::vision::resolve_vision_worker(cfg.vision_worker.as_deref());
            let python =
                perence_nemochonk::vision::resolve_vision_python(cfg.vision_python.as_deref());
            if let (Some(w_path), Some(s_path)) = (weights, worker) {
                info!(
                    python = %python.display(),
                    worker = %s_path.display(),
                    weights = %w_path.display(),
                    "spawning Pixtral 30L vision encoder worker"
                );
                Some(
                    std::thread::Builder::new()
                        .name("nemochonk-vis-load".into())
                        .spawn(move || {
                            perence_nemochonk::vision::VisionEncoderClient::spawn(
                                &python, &s_path, &w_path,
                            )
                        })
                        .context("spawn vision loader thread")?,
                )
            } else {
                None
            }
        } else {
            None
        };

        let tok_cpus = cfg.http_cpus.clone();
        let tok_thread = std::thread::Builder::new()
            .name("nemochonk-tok-load".into())
            .spawn(move || -> Result<(TekkenTokenizer, f64)> {
                if let Some(ref cpus) = tok_cpus {
                    let _ = pin_current_thread_to_cpus(cpus);
                }
                let t0 = Instant::now();
                let tok = TekkenTokenizer::from_file(&tk_path)?;
                Ok((tok, t0.elapsed().as_secs_f64()))
            })
            .context("spawn tokenizer loader thread")?;

        let tp_transport = TpTransportKind::parse(&cfg.tp_transport)?;
        let tp_opts = if cfg.tp_size > 1 {
            Some(TpOptions {
                tp_size: cfg.tp_size,
                tp_rank: cfg.tp_rank,
                ip: cfg.tp_ip.clone(),
                peer: cfg.tp_peer.clone(),
                port: cfg.tp_port,
                rdma_dev: cfg.tp_rdma_dev.clone(),
                gid_index: cfg.tp_gid_index,
                cubin: cfg.tp_cubin.clone(),
                transport: tp_transport,
            })
        } else {
            None
        };
        let sweep_max = cfg
            .bench_chunk_sweep
            .iter()
            .copied()
            .max()
            .unwrap_or(0);
        // Fold PERENCE_MTP_MAX_DEPTH into EngineOptions and clear the variable so
        // the engine does not keep a second rank-local depth cap that cannot be
        // overridden by mirrored leader depth. Both ranks read the same var in
        // deployment; clearing it preserves the previous cap semantics while
        // letting the follower mirror the leader's chosen adaptive depth exactly.
        let mtp_max_depth_env = env_usize("PERENCE_MTP_MAX_DEPTH").map(|v| v.clamp(1, 5));
        if mtp_max_depth_env.is_some() {
            // SAFETY: startup path before any engine worker threads read this env.
            unsafe {
                std::env::remove_var("PERENCE_MTP_MAX_DEPTH");
            }
        }
        let load_prefill_chunk_cap = if cfg.tp_follower {
            cfg.max_prefill_chunk.max(sweep_max).max(2048)
        } else if cfg.verify_parity {
            cfg.max_prefill_chunk.max(sweep_max)
        } else {
            cfg.max_prefill_chunk
        };
        let opts = EngineOptions {
            max_seq_len: cfg.max_seq_len,
            max_concurrent_slots: cfg.max_concurrent_slots,
            max_prefill_chunk: load_prefill_chunk_cap,
            main_kv_dtype: cfg.kv_dtype,
            mtp_enabled: cfg.mtp_enabled,
            green_ctx_enabled: cfg.green_ctx_enabled,
            l2_arena_bytes: cfg.l2_arena_mib * 1024 * 1024,
            mtp_depth: mtp_max_depth_env.unwrap_or(cfg.mtp_depth),
            mtp_adaptive: cfg.mtp_adaptive,
            tp_size: cfg.tp_size,
            tp_rank: cfg.tp_rank,
            tp_ip: cfg.tp_ip.clone(),
            tp_peer: cfg.tp_peer.clone(),
            tp_port: cfg.tp_port,
            tp_rdma_dev: cfg.tp_rdma_dev.clone(),
            tp_gid_index: cfg.tp_gid_index,
            tp_cubin: cfg.tp_cubin.clone(),
            tp_transport,
            tp_follower: cfg.tp_follower,
            ..EngineOptions::default()
        };
        let mut engine = NemoChonkGpuEngine::load_with_tp(&ncbin_path, &cubin_path, opts, tp_opts)?;
        let (tokenizer, tok_s) = tok_thread
            .join()
            .map_err(|_| anyhow::anyhow!("tokenizer loader thread panicked"))??;
        let tokenizer = Arc::new(tokenizer);

        if cfg.tp_follower {
            if cfg.tp_size != 2 || cfg.tp_rank != 1 {
                bail!("--tp-follower requires --tp-size 2 --tp-rank 1");
            }
            let control_port = cfg.tp_port.saturating_add(1);
            info!(
                control_port,
                tp_peer = ?cfg.tp_peer,
                "entering TP rank1 follower mirror mode"
            );
            perence_nemochonk::tp::run_follower_loop(
                &mut engine,
                cfg.tp_ip.as_deref(),
                control_port,
                cfg.sched.gpu_cpu,
            )?;
            return Ok(());
        }

        let mirror = if cfg.tp_size > 1 {
            let peer = cfg
                .tp_peer
                .clone()
                .context("--tp-peer <rank1-ip> is required for TP rank0")?;
            let control_port = cfg.tp_port.saturating_add(1);
            let m = TpMirror::connect(&peer, control_port).with_context(|| {
                format!(
                    "connect TP follower control channel at {peer}:{control_port} (start rank1 with --tp-follower first)"
                )
            })?;
            info!(control_port, "connected TP follower mirror control channel");
            Some(m)
        } else {
            None
        };
        let mut runner = EngineRunner::new(engine, mirror);
        if cfg.tp_size > 1 || load_prefill_chunk_cap != cfg.max_prefill_chunk {
            runner.update_opts(|o| o.max_prefill_chunk = cfg.max_prefill_chunk)?;
        }

        if cfg.verify_parity {
            let bench = BenchRunConfig {
                bench_only: cfg.bench_only,
                chunk_sweep: cfg.bench_chunk_sweep.clone(),
            };
            run_verify_parity(&mut runner, &tokenizer, &bench)?;
            if let Err(e) = runner.shutdown_follower() {
                tracing::warn!(error = %e, "failed to send Shutdown to TP follower");
            }
            return Ok(());
        }

        let vision = match vis_thread {
            Some(h) => match h.join() {
                Ok(Ok(client)) => {
                    info!("Pixtral 30L vision encoder online and warmed");
                    Some(Arc::new(client))
                }
                Ok(Err(e)) => {
                    tracing::warn!(error = %e, "Pixtral vision encoder failed to start; vision disabled");
                    None
                }
                Err(_) => {
                    tracing::warn!("Pixtral vision loader thread panicked; vision disabled");
                    None
                }
            },
            None => None,
        };
        info!(
            tokenizer_s = format!("{tok_s:.2}"),
            weights_s = format!("{:.2}", runner.engine.boot_timings.weights_load_s),
            ready_s = format!("{:.2}", runner.engine.boot_timings.ready_s),
            green_pairs = ?runner.engine.boot_timings.green_pairs_ready,
            cublaslt = runner.engine.boot_timings.cublaslt_active,
            tokio_workers = cfg.tokio_workers,
            max_blocking_threads = cfg.max_blocking_threads,
            gpu_cpu = ?cfg.sched.gpu_cpu,
            rdma_cpu = ?cfg.rdma_cpu,
            http_cpus = ?cfg.http_cpus,
            mtp_max_c = cfg.sched.mtp_max_concurrency,
            coalesce_us = cfg.sched.batch_coalesce_us,
            ckpt_chunks = cfg.sched.prefix_checkpoint_chunks,
            tp_size = cfg.tp_size,
            tp_rank = cfg.tp_rank,
            vision_enabled = vision.is_some(),
            "launching perence-nemochonk live server"
        );
        let (engine, mirror) = runner.into_parts();
        let scheduler =
            SchedulerHandle::spawn_gpu_with_config_tp(engine, cfg.sched, mirror);
        let addr: SocketAddr = cfg.bind.parse()?;
        rt.context("missing tokio runtime")?.block_on(bind_and_serve(
            addr,
            NemoChonkServer {
                served_model_name: cfg.served_model_name,
                tokenizer,
                scheduler,
                vision,
            },
        ))
    }
}

#[cfg(feature = "cuda")]
struct BenchRunConfig {
    bench_only: bool,
    chunk_sweep: Vec<usize>,
}

#[cfg(feature = "cuda")]
fn run_verify_parity(
    runner: &mut perence_nemochonk::tp::EngineRunner,
    tok: &TekkenTokenizer,
    bench: &BenchRunConfig,
) -> Result<()> {
    use sha1::{Digest, Sha1};
    let mut hasher = Sha1::new();
    fn mix_seq(hasher: &mut Sha1, tag: &str, ids: &[u32]) {
        hasher.update(tag.as_bytes());
        hasher.update(b":");
        hasher.update((ids.len() as u64).to_le_bytes());
        for &id in ids {
            hasher.update(id.to_le_bytes());
        }
    }
    let prompts: [(&str, Vec<u32>); 3] = [
        (
            "greeting_low",
            vec![
                1, 17, 8683, 1907, 30469, 1046, 18, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557,
                1418, 2358, 23665, 37, 3, 25415, 1033, 4,
            ],
        ),
        (
            "multi_turn_low",
            vec![
                1, 17, 60121, 18, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 2358, 23665,
                37, 3, 1081, 1049, 4, 1065, 1049, 2, 3, 1081, 1050, 4,
            ],
        ),
        (
            "tools_weather",
            vec![
                1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 2358, 23665, 37, 3, 54892,
                1320, 13125, 1063, 4,
            ],
        ),
    ];

    println!("=== SM121a ENGINE LOGIT PARITY CHECK ===");
    if !bench.bench_only {
        for (name, ids) in &prompts {
            let slot = runner.alloc_slot()?;
            let t0 = Instant::now();
            let logits = runner.prefill_full(slot, ids)?;
            let prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let mut ranked: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
            ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
            let top5_ids: Vec<usize> = ranked.iter().take(5).map(|x| x.0).collect();
            let top5_vals: Vec<f32> = ranked.iter().take(5).map(|x| (x.1 * 10000.0).round() / 10000.0).collect();
            let top5_u32: Vec<u32> = top5_ids.iter().map(|&x| x as u32).collect();
            if let Ok(base) = std::env::var("PERENCE_DEBUG_LOGITS_PATH") {
                let mut bytes = Vec::with_capacity(logits.len() * 4);
                for v in &logits {
                    bytes.extend_from_slice(&v.to_le_bytes());
                }
                let _ = std::fs::write(format!("{base}.{name}.bin"), &bytes);
            }
            println!("{name}: prefill={prefill_ms:.1}ms top5_ids={top5_ids:?} top5_vals={top5_vals:?}");
            // Emit 16 greedy continuation tokens per prompt and fold them (plus the
            // prompt's top-5 ids) into the cross-TP parity digest.
            let mut emitted: Vec<u32> = Vec::with_capacity(16);
            let mut cur = top5_u32[0];
            for _ in 0..15 {
                emitted.push(cur);
                let next = runner.decode_batch_greedy(&[(slot, cur)], false)?[0];
                cur = next;
                if cur == nemochonk_core::EOS_TOKEN_ID {
                    break;
                }
            }
            emitted.push(cur);
            mix_seq(&mut hasher, name, &emitted);
            mix_seq(&mut hasher, &format!("{name}_top5"), &top5_u32);
            debug_dump_u32s(&format!("{name}_emitted"), &emitted);
            runner.free_slot(slot);
        }
    } else {
        println!("bench-only: skipping 3-prompt logit parity loop (TPS/prefill sweeps still run)");
    }

    let test_prompt = &prompts[0].1;

    runner.update_opts(|o| o.mtp_enabled = false)?;
    let slot_off = runner.alloc_slot()?;
    let logits0 = runner.prefill_full(slot_off, test_prompt)?;
    let mut tok0 = argmax(&logits0);
    let mut seq_off = vec![tok0];
    let t_off = Instant::now();
    for _ in 1..64 {
        let next = runner.decode_batch_greedy(&[(slot_off, tok0)], false)?[0];
        seq_off.push(next);
        tok0 = next;
        if tok0 == nemochonk_core::EOS_TOKEN_ID {
            break;
        }
    }
    let dt_off = t_off.elapsed().as_secs_f64();
    let tps_off = (seq_off.len().saturating_sub(1) as f64) / dt_off.max(1e-6);
    debug_dump_u32s("seq_off", &seq_off);
    if let Ok((full_id, bnb_id, eval_rows, tot_rows, zero_pct)) = runner.check_bnb_lm_head_parity() {
        let skip_pct = if tot_rows > 0 {
            100.0 * (1.0 - eval_rows as f64 / tot_rows as f64)
        } else {
            0.0
        };
        println!(
            "NVFP4-R4 B&B LM HEAD PARITY: full_id={full_id} bnb_id={bnb_id} exact={} eval={eval_rows}/{tot_rows} (skipped={skip_pct:.2}%) | MOE clamped_relu2 exact_zeros={zero_pct:.2}%",
            full_id == bnb_id
        );
    }
    runner.free_slot(slot_off);
    println!(
        "\nMTP OFF: {} tokens in {:.3}s = {:.2} tok/s\nids={:?}\ntext={:?}",
        seq_off.len(),
        dt_off,
        tps_off,
        &seq_off[..seq_off.len().min(24)],
        tok.decode(&seq_off, false)
    );

    runner.update_opts(|o| {
        o.mtp_enabled = true;
        o.mtp_adaptive = false;
        o.mtp_depth = 3;
    })?;
    let slot_on = runner.alloc_slot()?;
    let logits1 = runner.prefill_full(slot_on, test_prompt)?;
    let mut cur = argmax(&logits1);
    let mut seq_on = vec![cur];
    let t_on = Instant::now();
    let mut steps = 0usize;
    let mut accepted_drafts = 0usize;
    let mut proposed_drafts = 0usize;
    while seq_on.len() < seq_off.len() {
        let out = runner.decode_speculative_mtp_c1_gpu(slot_on, cur, None)?;
        steps += 1;
        proposed_drafts += out.proposed_drafts;
        accepted_drafts += out.accepted_drafts;
        for &id in &out.accepted_tokens {
            if seq_on.len() < seq_off.len() {
                seq_on.push(id);
                cur = id;
                if id == nemochonk_core::EOS_TOKEN_ID {
                    break;
                }
            }
        }
        if cur == nemochonk_core::EOS_TOKEN_ID {
            break;
        }
    }
    let dt_on = t_on.elapsed().as_secs_f64();
    let tps_on = (seq_on.len().saturating_sub(1) as f64) / dt_on.max(1e-6);
    let exact_match = seq_off == seq_on;
    debug_dump_u32s("seq_on", &seq_on);
    runner.free_slot(slot_on);
    println!(
        "\nMTP ON (depth=3): {} tokens in {:.3}s = {:.2} tok/s (steps={}, avg_emit={:.2}, draft_acc={:.1}%, LOSSLESS_EXACT_MATCH={})\nids={:?}\ntext={:?}",
        seq_on.len(),
        dt_on,
        tps_on,
        steps,
        (seq_on.len().saturating_sub(1) as f64) / (steps.max(1) as f64),
        if proposed_drafts > 0 { 100.0 * accepted_drafts as f64 / proposed_drafts as f64 } else { 0.0 },
        exact_match,
        &seq_on[..seq_on.len().min(24)],
        tok.decode(&seq_on, false)
    );

    let btree_prompt = perence_nemochonk::chat_template::render_chat_tokens(
        tok,
        &[perence_nemochonk::chat_template::ChatMessage {
            role: "user".into(),
            content: Some(
                "Explain in detail how B-tree page splits preserve balanced lookup latency on NVMe SSDs.".into(),
            ),
            tool_calls: None,
            tool_call_id: None,
            name: None,
        }],
        None,
        nemochonk_core::ReasoningEffort::Low,
    );
    println!("\n=== 256-TOK C=1 DECODE SWEEP (prompt={} tok) ===", btree_prompt.len());
    runner.update_opts(|o| o.mtp_enabled = false)?;
    let s0 = runner.alloc_slot()?;
    let l0 = runner.prefill_full(s0, &btree_prompt)?;
    let mut cur0 = argmax(&l0);
    let mut ref256 = vec![cur0];
    let t0 = Instant::now();
    for _ in 1..256 {
        let nxt = runner.decode_batch_greedy(&[(s0, cur0)], false)?[0];
        ref256.push(nxt);
        cur0 = nxt;
        if cur0 == nemochonk_core::EOS_TOKEN_ID {
            break;
        }
    }
    let dt0 = t0.elapsed().as_secs_f64();
    println!(
        "  MTP OFF:       {} tok in {:.3}s = {:.2} tok/s ({:.2} ms/tok)\n  prompt_decoded={:?}\n  ref256_text={:?}",
        ref256.len(),
        dt0,
        (ref256.len().saturating_sub(1) as f64) / dt0,
        dt0 * 1000.0 / (ref256.len().saturating_sub(1).max(1) as f64),
        tok.decode(&btree_prompt, false),
        tok.decode(&ref256[..ref256.len().min(60)], false),
    );
    debug_dump_u32s("ref256", &ref256);
    runner.free_slot(s0);

    for &(depth, shortlist, fp8_draft) in &[
        (1usize, 32_768i32, false),
        (2, 32_768, false),
        (3, 32_768, false),
    ] {
        runner.update_opts(|o| {
            o.mtp_enabled = true;
            o.mtp_adaptive = false;
            o.mtp_depth = depth;
            o.draft_shortlist_vocab = shortlist;
            o.mtp_use_fp8_lm_head = fp8_draft;
        })?;
        let s1 = runner.alloc_slot()?;
        let l1 = runner.prefill_full(s1, &btree_prompt)?;
        let mut cur1 = argmax(&l1);
        let mut out1 = vec![cur1];
        let mut st = 0usize;
        let mut acc = 0usize;
        let mut prop = 0usize;
        let mut k_hits = [0usize; 3];
        let t1 = Instant::now();
        while out1.len() < ref256.len() {
            let r = runner.decode_speculative_mtp_c1_gpu(s1, cur1, None)?;
            st += 1;
            prop += r.proposed_drafts;
            acc += r.accepted_drafts;
            for (k, h) in k_hits.iter_mut().enumerate().take(depth) {
                if r.accepted_drafts > k {
                    *h += 1;
                }
            }
            for &id in &r.accepted_tokens {
                if out1.len() < ref256.len() {
                    out1.push(id);
                    cur1 = id;
                    if id == nemochonk_core::EOS_TOKEN_ID {
                        break;
                    }
                }
            }
            if cur1 == nemochonk_core::EOS_TOKEN_ID {
                break;
            }
        }
        let dt1 = t1.elapsed().as_secs_f64();
        let emitted = out1.len().saturating_sub(1) as f64;
        let first_diff = out1.iter().zip(ref256.iter()).position(|(a, b)| a != b);
        let st_f = st.max(1) as f64;
        println!(
            "  MTP d={} v={:6} fp8={:5}: {} tok in {:.3}s = {:.2} tok/s ({:.2} ms/step, avg_emit={:.2}, acc={:.1}%, k0={:.0}% k1={:.0}% k2={:.0}%, exact={}, first_diff={:?})",
            depth,
            shortlist,
            fp8_draft,
            out1.len(),
            dt1,
            emitted / dt1,
            dt1 * 1000.0 / st_f,
            emitted / st_f,
            if prop > 0 { 100.0 * acc as f64 / prop as f64 } else { 0.0 },
            100.0 * k_hits[0] as f64 / st_f,
            100.0 * k_hits[1] as f64 / st_f,
            100.0 * k_hits[2] as f64 / st_f,
            out1 == ref256,
            first_diff,
        );
        runner.free_slot(s1);
    }

    for &(label, text) in &[
        (
            "prose_none",
            "Explain in detail how B-tree page splits preserve balanced lookup latency on NVMe SSDs.",
        ),
        (
            "rust_code_none",
            "Write a clean, idiomatic Rust implementation of a generic thread-safe LRU cache with O(1) get and put.",
        ),
    ] {
        let pr = perence_nemochonk::chat_template::render_chat_tokens(
            tok,
            &[perence_nemochonk::chat_template::ChatMessage {
                role: "user".into(),
                content: Some(text.into()),
                tool_calls: None,
                tool_call_id: None,
                name: None,
            }],
            None,
            nemochonk_core::ReasoningEffort::None,
        );
        println!("\n=== 256-TOK {} (prompt={} tok) ===", label, pr.len());
        runner.update_opts(|o| {
            o.mtp_use_fp8_lm_head = false;
            o.draft_shortlist_vocab = 32_768;
        })?;
        for &depth in &[1usize, 2, 3] {
            runner.update_opts(|o| {
                o.mtp_enabled = true;
                o.mtp_depth = depth;
            })?;
            let s1 = runner.alloc_slot()?;
            let l1 = runner.prefill_full(s1, &pr)?;
            let mut cur1 = argmax(&l1);
            let mut out1 = vec![cur1];
            let mut st = 0usize;
            let mut acc = 0usize;
            let mut prop = 0usize;
            let mut k_hits = [0usize; 3];
            let t1 = Instant::now();
            while out1.len() < 256 {
                let r = runner.decode_speculative_mtp_c1_gpu(s1, cur1, None)?;
                st += 1;
                prop += r.proposed_drafts;
                acc += r.accepted_drafts;
                for (k, h) in k_hits.iter_mut().enumerate().take(depth) {
                    if r.accepted_drafts > k {
                        *h += 1;
                    }
                }
                for &id in &r.accepted_tokens {
                    if out1.len() < 256 {
                        out1.push(id);
                        cur1 = id;
                        if id == nemochonk_core::EOS_TOKEN_ID {
                            break;
                        }
                    }
                }
                if cur1 == nemochonk_core::EOS_TOKEN_ID {
                    break;
                }
            }
            let dt1 = t1.elapsed().as_secs_f64();
            let emitted = out1.len().saturating_sub(1) as f64;
            let st_f = st.max(1) as f64;
            println!(
                "  MTP d={} v=32768: {} tok in {:.3}s = {:.2} tok/s ({:.2} ms/step, avg_emit={:.2}, acc={:.1}%, k0={:.0}% k1={:.0}% k2={:.0}%)",
                depth,
                out1.len(),
                dt1,
                emitted / dt1,
                dt1 * 1000.0 / st_f,
                emitted / st_f,
                if prop > 0 { 100.0 * acc as f64 / prop as f64 } else { 0.0 },
                100.0 * k_hits[0] as f64 / st_f,
                100.0 * k_hits[1] as f64 / st_f,
                100.0 * k_hits[2] as f64 / st_f,
            );
            debug_dump_u32s(&format!("mtp_{label}_d{depth}"), &out1);
            runner.free_slot(s1);
        }
    }

    println!("\n=== CONCURRENCY DECODE SWEEP (C=4..64) & 2048-TOK PREFILL ===");
    runner.update_opts(|o| o.mtp_enabled = false)?;
    let p2048: Vec<u32> = (0..2048).map(|i| 1050 + (i % 500) as u32).collect();
    let sp = runner.alloc_slot()?;
    let tp0 = Instant::now();
    let _ = runner.prefill_full(sp, &p2048)?;
    let dtp = tp0.elapsed().as_secs_f64();
    let (fp4_ok, fp4_fail) = runner.cublaslt_fp4_stats();
    println!(
        "  Prefill 2048 tok: {:.1} ms ({:.1} tok/s) | cuBLASLt FP4 ok={} fail={}",
        dtp * 1000.0,
        2048.0 / dtp,
        fp4_ok,
        fp4_fail
    );
    runner.free_slot(sp);

    let max_slots = runner.opts.max_concurrent_slots;
    let c_sweep: Vec<usize> = [4usize, 8, 16, 32, 64]
        .into_iter()
        .filter(|&c| c <= max_slots)
        .collect();
    if c_sweep.len() < 5 {
        println!(
            "  (capping concurrency sweep to configured max_concurrent_slots={max_slots}: {c_sweep:?})"
        );
    }
    if c_sweep.is_empty() && max_slots > 0 {
        println!("  (max_concurrent_slots={max_slots} < 4; skipping concurrency sweep)");
    }
    for &c in &c_sweep {
        let mut slots = Vec::with_capacity(c);
        let mut cur_toks = Vec::with_capacity(c);
        for _ in 0..c {
            let sl = runner.alloc_slot()?;
            let lg = runner.prefill_full(sl, &prompts[0].1)?;
            slots.push(sl);
            cur_toks.push(argmax(&lg));
        }
        for _ in 0..2 {
            let batch: Vec<(usize, u32)> = slots.iter().copied().zip(cur_toks.iter().copied()).collect();
            cur_toks = runner.decode_batch_greedy(&batch, false)?;
        }
        let steps_c = 16usize;
        let tc = Instant::now();
        for _ in 0..steps_c {
            let batch: Vec<(usize, u32)> = slots.iter().copied().zip(cur_toks.iter().copied()).collect();
            cur_toks = runner.decode_batch_greedy(&batch, false)?;
        }
        let dtc = tc.elapsed().as_secs_f64();
        let agg = (c * steps_c) as f64 / dtc;
        println!(
            "  C={:2}: agg={:6.1} tok/s ({:5.2} tok/s/user, {:.2} ms/step)",
            c,
            agg,
            agg / c as f64,
            dtc * 1000.0 / steps_c as f64
        );
        for sl in slots {
            runner.free_slot(sl);
        }
    }

    if !bench.chunk_sweep.is_empty() {
        println!("\n=== PREFILL CHUNK SWEEP (2048-tok prompt) ===");
        runner.update_opts(|o| o.mtp_enabled = false)?;
        let sweep_prompt: Vec<u32> = (0..2048).map(|i| 1050 + (i % 500) as u32).collect();
        for &chunk in &bench.chunk_sweep {
            runner.update_opts(|o| o.max_prefill_chunk = chunk)?;
            let mut best_dt = f64::INFINITY;
            let mut last_dt = 0.0f64;
            for _ in 0..2 {
                let slot = runner.alloc_slot()?;
                let t0 = Instant::now();
                let _ = runner.prefill_full(slot, &sweep_prompt)?;
                let dt = t0.elapsed().as_secs_f64();
                last_dt = dt;
                best_dt = best_dt.min(dt);
                runner.free_slot(slot);
            }
            println!(
                "  chunk={:5}: last={:.1} ms ({:.1} tok/s)  best={:.1} ms ({:.1} tok/s)",
                chunk,
                last_dt * 1000.0,
                2048.0 / last_dt.max(1e-6),
                best_dt * 1000.0,
                2048.0 / best_dt.max(1e-6)
            );
        }
    }

    if bench.bench_only {
        println!("bench_only=true (verify_parity_digest skipped)");
    } else {
        let digest = hasher.finalize();
        let digest_hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
        println!("verify_parity_digest={digest_hex}");
    }
    Ok(())
}

#[cfg(feature = "cuda")]
fn debug_dump_u32s(name: &str, ids: &[u32]) {
    if let Ok(base) = std::env::var("PERENCE_DEBUG_TOKENS_PATH") {
        let mut bytes = Vec::with_capacity(ids.len() * 4);
        for &v in ids {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        let _ = std::fs::write(format!("{base}.{name}"), &bytes);
    }
}

#[cfg(feature = "cuda")]
fn argmax(logits: &[f32]) -> u32 {
    let mut bi = 0usize;
    let mut bv = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > bv {
            bv = v;
            bi = i;
        }
    }
    bi as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_cpu_list_handles_single_ranges_and_errors() {
        assert_eq!(parse_cpu_list("15").unwrap(), vec![15]);
        assert_eq!(parse_cpu_list("0-3,8,10-11").unwrap(), vec![0, 1, 2, 3, 8, 10, 11]);
        assert_eq!(parse_cpu_list(" 2 - 4 , 2 ").unwrap(), vec![2, 3, 4]);
        assert!(parse_cpu_list("").is_err());
        assert!(parse_cpu_list("5-2").is_err());
        assert!(parse_cpu_list("abc").is_err());
    }

    #[test]
    fn cli_parser_supports_serving_and_affinity_flags() {
        let args = [
            "--mock",
            "--tokio-workers",
            "6",
            "--max-blocking-threads",
            "2",
            "--gpu-cpu",
            "12",
            "--http-cpus",
            "0-3",
            "--mtp-max-concurrency",
            "4",
            "--batch-coalesce-us",
            "500",
            "--prefix-checkpoint-chunks",
            "8",
        ]
        .into_iter()
        .map(String::from)
        .collect::<Vec<_>>();
        let cfg = parse_cli_args(args).unwrap();
        assert!(cfg.mock);
        assert_eq!(cfg.tokio_workers, 6);
        assert_eq!(cfg.max_blocking_threads, 2);
        assert_eq!(cfg.sched.gpu_cpu, Some(12));
        assert_eq!(cfg.http_cpus, Some(vec![0, 1, 2, 3]));
        assert_eq!(cfg.sched.mtp_max_concurrency, 4);
        assert_eq!(cfg.sched.batch_coalesce_us, 500);
        assert_eq!(cfg.sched.prefix_checkpoint_chunks, 8);
        assert_eq!(cfg.tp_size, 1);
        assert_eq!(cfg.tp_rank, 0);
        assert_eq!(cfg.tp_port, 18_765);
    }

    #[test]
    fn cli_parser_supports_tp_flags_and_validates_tp_rank() {
        let args = [
            "--tp-size",
            "2",
            "--tp-rank",
            "1",
            "--tp-ip",
            "10.10.2.2",
            "--tp-peer",
            "10.10.2.1",
            "--tp-port",
            "18765",
            "--tp-rdma-dev",
            "auto",
            "--tp-gid-index",
            "3",
            "--tp-transport",
            "tcp",
            "--tp-cubin",
            "/tmp/tp_allreduce_sm121a.cubin",
            "--tp-follower",
        ]
        .into_iter()
        .map(String::from)
        .collect::<Vec<_>>();
        let cfg = parse_cli_args(args).unwrap();
        assert_eq!(cfg.tp_size, 2);
        assert_eq!(cfg.tp_rank, 1);
        assert_eq!(cfg.tp_ip.as_deref(), Some("10.10.2.2"));
        assert_eq!(cfg.tp_peer.as_deref(), Some("10.10.2.1"));
        assert_eq!(cfg.tp_port, 18765);
        assert_eq!(cfg.tp_rdma_dev.as_deref(), Some("auto"));
        assert_eq!(cfg.tp_gid_index, Some(3));
        assert_eq!(cfg.tp_transport, "tcp");
        assert_eq!(
            cfg.tp_cubin.as_deref(),
            Some(std::path::Path::new("/tmp/tp_allreduce_sm121a.cubin"))
        );
        assert!(cfg.tp_follower);

        let bad_rank = ["--tp-size", "2", "--tp-rank", "2"]
            .into_iter()
            .map(String::from)
            .collect::<Vec<_>>();
        assert!(parse_cli_args(bad_rank).is_err());

        let bad_size = ["--tp-size", "4"].into_iter().map(String::from).collect::<Vec<_>>();
        assert!(parse_cli_args(bad_size).is_err());

        let bad_transport = ["--tp-transport", "shmem"]
            .into_iter()
            .map(String::from)
            .collect::<Vec<_>>();
        assert!(parse_cli_args(bad_transport).is_err());

        let bad_follower = ["--tp-follower", "--tp-size", "1"]
            .into_iter()
            .map(String::from)
            .collect::<Vec<_>>();
        assert!(parse_cli_args(bad_follower).is_err());
    }

    #[test]
    fn cli_parser_supports_bench_mtp_and_chunk_sweep_flags() {
        let args = [
            "--mtp-depth",
            "2",
            "--no-mtp-adaptive",
            "--bench-only",
            "--bench-chunk-sweep",
            "512,1024,2048",
            "--max-concurrent-slots",
            "4",
            "--verify-parity",
        ]
        .into_iter()
        .map(String::from)
        .collect::<Vec<_>>();
        let cfg = parse_cli_args(args).unwrap();
        assert_eq!(cfg.mtp_depth, 2);
        assert!(!cfg.mtp_adaptive);
        assert!(cfg.bench_only);
        assert_eq!(cfg.bench_chunk_sweep, vec![512, 1024, 2048]);
        assert_eq!(cfg.max_concurrent_slots, 4);
        assert!(cfg.verify_parity);

        let defaults = parse_cli_args(Vec::<String>::new()).unwrap();
        assert_eq!(defaults.mtp_depth, 3);
        assert!(defaults.mtp_adaptive);
        assert!(!defaults.bench_only);
        assert!(defaults.bench_chunk_sweep.is_empty());

        let implied = parse_cli_args(["--bench-only"].into_iter().map(String::from).collect::<Vec<_>>()).unwrap();
        assert!(implied.verify_parity);
        let implied_sweep = parse_cli_args(
            ["--bench-chunk-sweep", "512,1024"]
                .into_iter()
                .map(String::from)
                .collect::<Vec<_>>(),
        )
        .unwrap();
        assert!(implied_sweep.verify_parity);

        for bad in [
            vec!["--mtp-depth", "0"],
            vec!["--mtp-depth", "9"],
            vec!["--bench-chunk-sweep", ""],
            vec!["--bench-chunk-sweep", "16"],
            vec!["--bench-chunk-sweep", "abc"],
        ] {
            let args = bad.iter().copied().map(String::from).collect::<Vec<_>>();
            assert!(parse_cli_args(args).is_err(), "{bad:?} should be rejected");
        }
    }

    #[test]
    fn cli_parser_supports_rdma_cpu_and_none() {
        let args = ["--gpu-cpu", "15", "--rdma-cpu", "16", "--tp-size", "2"]
            .into_iter()
            .map(String::from)
            .collect::<Vec<_>>();
        let cfg = parse_cli_args(args).unwrap();
        assert_eq!(cfg.sched.gpu_cpu, Some(15));
        assert_eq!(cfg.rdma_cpu, Some(16));
        assert!(cfg.rdma_cpu_explicit);

        let none_args = ["--rdma-cpu", "none"]
            .into_iter()
            .map(String::from)
            .collect::<Vec<_>>();
        let none_cfg = parse_cli_args(none_args).unwrap();
        assert_eq!(none_cfg.rdma_cpu, None);
        assert!(none_cfg.rdma_cpu_explicit);

        let bad_args = ["--rdma-cpu", "not-a-cpu"]
            .into_iter()
            .map(String::from)
            .collect::<Vec<_>>();
        assert!(parse_cli_args(bad_args).is_err());
    }
}
