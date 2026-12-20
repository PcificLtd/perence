use std::collections::HashMap;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use inkling2_core::{DrafterKind, Inkling2Config, QuantMode};
#[cfg(feature = "cuda")]
use perence_spark::scheduler::RealEngineBackend;
use perence_spark::scheduler::{MockEngine, SchedulerConfig, SchedulerHandle};
use perence_spark::server::{SparkServer, bind_and_serve};
use perence_spark::telemetry::{self, ServerInfo, Telemetry};
use perence_spark::tokenizer::InklingTokenizer;

const USAGE: &str = "\
Usage: perence-spark [OPTIONS]

Options:
  --bind <ADDR>                  Listen address (default 127.0.0.1:18602)
  --model-dir <DIR>              Safetensors checkpoint directory
  --cache-image <FILE>           Pre-packed .i2bin flat weight image
  --pack-i2bin <FILE>            Pack --model-dir into a .i2bin image, then exit
  --cubin <FILE>                 inkling_sm121a.cubin kernel image (CUDA builds)
  --dflash2-dir <DIR>            DFlash2 drafter checkpoint directory
  --drafter <MODE>               auto|dflash2|dspark|none (default auto)
  --quant-mode <MODE>            auto|strict|spark-nvfp4 (default auto)
  --served-model-name <NAME>     Served model id (default Inkling-2-Mini)
  --max-seq-len <N>              Maximum sequence length (default 1048576)
  --max-concurrent-slots <N>     Concurrent slots 1..=64 (default 64)
  --kv-dtype <MODE>              fp8|bf16 KV cache dtype (default fp8)
  --max-prefill-chunk <N>        Prefill chunk tokens (default 2048)
  --green-ctx[=true|false]       Enable Green Context SM splitting (default off)
  --l2-arena-mib <N>             Solo-decode L2 arena MiB, clamped to 8 (default 0)
  --power-mode <MODE>            auto|low (default auto)
  --mock                         Run the deterministic CPU mock engine
  --verify-parity <PROMPT>       Load real weights, prefill + 16 greedy decode steps, print top-5 token-0 logits + generated ids/text, exit 0
  -h, --help                     Show this help
";

const STARTUP_BANNER: &str = concat!(
    "  [#][#][#][ ]   PERENCE-SPARK v",
    env!("CARGO_PKG_VERSION"),
    "\n",
    "  [#][ ][ ][+]   Dedicated NVIDIA DGX Spark GB10 (sm_121a, 48 SMs, 24 MiB L2, UMA)\n",
    "  [#][ ][ ][ ]   Inkling-2-Mini | Green Context ladder + 0 MiB L2 prefill policy\n",
    "  [#][ ][ ][ ]   MIT License | https://github.com/PcificLtd/perence\n",
);

#[derive(Debug, Clone, PartialEq)]
pub struct SparkArgs {
    pub bind: String,
    pub model_dir: Option<PathBuf>,
    pub cache_image: Option<PathBuf>,
    pub pack_i2bin: Option<PathBuf>,
    pub cubin: Option<PathBuf>,
    pub dflash2_dir: Option<PathBuf>,
    pub drafter: String,
    pub quant_mode: String,
    pub served_model_name: String,
    pub max_seq_len: usize,
    pub max_concurrent_slots: usize,
    pub kv_dtype: String,
    pub max_prefill_chunk: usize,
    pub green_ctx: bool,
    pub l2_arena_mib: u64,
    pub power_mode: String,
    pub mock: bool,
    pub verify_parity: Option<String>,
    pub show_help: bool,
}

impl Default for SparkArgs {
    fn default() -> Self {
        Self {
            bind: "127.0.0.1:18602".to_string(),
            model_dir: None,
            cache_image: None,
            pack_i2bin: None,
            cubin: None,
            dflash2_dir: None,
            drafter: "auto".to_string(),
            quant_mode: "auto".to_string(),
            served_model_name: "Inkling-2-Mini".to_string(),
            max_seq_len: 1_048_576,
            max_concurrent_slots: 64,
            kv_dtype: "fp8".to_string(),
            max_prefill_chunk: 2048,
            green_ctx: false,
            l2_arena_mib: 0,
            power_mode: "auto".to_string(),
            mock: false,
            verify_parity: None,
            show_help: false,
        }
    }
}

pub fn parse_args<I, S>(args: I) -> Result<SparkArgs>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let mut out = SparkArgs::default();
    let items: Vec<String> = args.into_iter().map(|v| v.as_ref().to_string()).collect();
    let mut index = 0usize;
    macro_rules! take_value {
        ($name:expr) => {{
            if index >= items.len() {
                bail!("{} requires a value", $name);
            }
            let value = items[index].clone();
            index += 1;
            let result: std::result::Result<String, anyhow::Error> = Ok(value);
            result
        }};
    }
    while index < items.len() {
        let owned = items[index].clone();
        index += 1;
        let arg = owned.as_str();
        match arg {
            "-h" | "--help" => out.show_help = true,
            "--mock" => out.mock = true,
            "--green-ctx" => out.green_ctx = true,
            "pack-i2bin" => {
                out.pack_i2bin = Some(PathBuf::from(take_value!("--pack-i2bin")?));
            }
            "--bind" => out.bind = take_value!("--bind")?,
            "--model-dir" => out.model_dir = Some(PathBuf::from(take_value!("--model-dir")?)),
            "--cache-image" => out.cache_image = Some(PathBuf::from(take_value!("--cache-image")?)),
            "--pack-i2bin" => out.pack_i2bin = Some(PathBuf::from(take_value!("--pack-i2bin")?)),
            "--cubin" => out.cubin = Some(PathBuf::from(take_value!("--cubin")?)),
            "--dflash2-dir" => out.dflash2_dir = Some(PathBuf::from(take_value!("--dflash2-dir")?)),
            "--drafter" => out.drafter = take_value!("--drafter")?,
            "--quant-mode" => out.quant_mode = take_value!("--quant-mode")?,
            "--served-model-name" => out.served_model_name = take_value!("--served-model-name")?,
            "--max-seq-len" => {
                out.max_seq_len = take_value!("--max-seq-len")?
                    .parse()
                    .context("--max-seq-len must be a number")?
            }
            "--max-concurrent-slots" => {
                out.max_concurrent_slots = take_value!("--max-concurrent-slots")?
                    .parse()
                    .context("--max-concurrent-slots must be a number")?
            }
            "--kv-dtype" => out.kv_dtype = take_value!("--kv-dtype")?,
            "--max-prefill-chunk" => {
                out.max_prefill_chunk = take_value!("--max-prefill-chunk")?
                    .parse()
                    .context("--max-prefill-chunk must be a number")?
            }
            "--l2-arena-mib" => {
                out.l2_arena_mib = take_value!("--l2-arena-mib")?
                    .parse()
                    .context("--l2-arena-mib must be a number")?
            }
            "--power-mode" => out.power_mode = take_value!("--power-mode")?,
            "--verify-parity" => out.verify_parity = Some(take_value!("--verify-parity")?),
            other => {
                let Some((name, value)) = other.split_once('=') else {
                    bail!("unknown argument: {other}");
                };
                match name {
                    "--bind" => out.bind = value.to_string(),
                    "--model-dir" => out.model_dir = Some(PathBuf::from(value)),
                    "--cache-image" => out.cache_image = Some(PathBuf::from(value)),
                    "--pack-i2bin" => out.pack_i2bin = Some(PathBuf::from(value)),
                    "--cubin" => out.cubin = Some(PathBuf::from(value)),
                    "--dflash2-dir" => out.dflash2_dir = Some(PathBuf::from(value)),
                    "--drafter" => out.drafter = value.to_string(),
                    "--quant-mode" => out.quant_mode = value.to_string(),
                    "--served-model-name" => out.served_model_name = value.to_string(),
                    "--kv-dtype" => out.kv_dtype = value.to_string(),
                    "--power-mode" => out.power_mode = value.to_string(),
                    "--verify-parity" => out.verify_parity = Some(value.to_string()),
                    "--green-ctx" => {
                        out.green_ctx = matches!(value, "true" | "1" | "yes");
                        if !matches!(value, "true" | "false" | "1" | "0" | "yes" | "no") {
                            bail!("--green-ctx value must be true or false, got {value:?}");
                        }
                    }
                    "--max-seq-len" => {
                        out.max_seq_len = value.parse().context("--max-seq-len must be a number")?
                    }
                    "--max-concurrent-slots" => {
                        out.max_concurrent_slots = value
                            .parse()
                            .context("--max-concurrent-slots must be a number")?
                    }
                    "--max-prefill-chunk" => {
                        out.max_prefill_chunk = value
                            .parse()
                            .context("--max-prefill-chunk must be a number")?
                    }
                    "--l2-arena-mib" => {
                        out.l2_arena_mib =
                            value.parse().context("--l2-arena-mib must be a number")?
                    }
                    _ => bail!("unknown argument: {other}"),
                }
            }
        }
    }
    Ok(out)
}

fn parse_kv_dtype(mode: &str) -> Result<(qwen4_core::KvCacheDType, &'static str)> {
    match mode.trim().to_ascii_lowercase().as_str() {
        "fp8" | "fp8e4m3" | "e4m3" => Ok((qwen4_core::KvCacheDType::FP8E4M3, "fp8")),
        "bf16" => Ok((qwen4_core::KvCacheDType::BF16, "bf16")),
        other => bail!("unknown --kv-dtype {other:?} (expected fp8 or bf16)"),
    }
}

fn resolve_quant_mode(mode: &str, checkpoint: Option<QuantMode>) -> Result<QuantMode> {
    match mode.trim().to_ascii_lowercase().as_str() {
        "auto" => Ok(checkpoint.unwrap_or_default()),
        "strict" => Ok(QuantMode::Strict),
        "spark-nvfp4" | "spark_full_nvfp4" | "sparkfullnvfp4" | "spark" => {
            Ok(QuantMode::SparkFullNvfp4)
        }
        other => bail!("unknown --quant-mode {other:?} (expected auto, strict, or spark-nvfp4)"),
    }
}

fn resolve_drafter(
    mode: &str,
    has_dflash2_dir: bool,
) -> Result<(Option<DrafterKind>, &'static str)> {
    match mode.trim().to_ascii_lowercase().as_str() {
        "auto" => {
            if has_dflash2_dir {
                Ok((Some(DrafterKind::DFlash2), "dflash2"))
            } else {
                Ok((None, "none"))
            }
        }
        "dflash2" => Ok((Some(DrafterKind::DFlash2), "dflash2")),
        "dspark" => Ok((Some(DrafterKind::DSpark), "dspark")),
        "none" => Ok((None, "none")),
        other => bail!("unknown --drafter {other:?} (expected auto, dflash2, dspark, or none)"),
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct BootTimings {
    pub weights_load_s: f64,
    pub cubin_load_s: f64,
    pub graph_prewarm_s: f64,
    pub ready_s: f64,
}

impl BootTimings {
    pub fn line(&self) -> String {
        format!(
            "weights_load_s={:.3} cubin_load_s={:.3} graph_prewarm_s={:.3} ready_s={:.3}",
            self.weights_load_s, self.cubin_load_s, self.graph_prewarm_s, self.ready_s
        )
    }
}

fn synthetic_mock_tokenizer() -> Result<Arc<InklingTokenizer>> {
    let mut ranks: HashMap<Vec<u8>, u32> = HashMap::new();
    for b in 0u8..=255 {
        ranks.insert(vec![b], u32::from(b));
    }
    let specials: HashMap<u32, String> = [
        (257, "<|message_model|>"),
        (258, "<|content_text|>"),
        (259, "<|content_thinking|>"),
        (260, "<|end_message|>"),
        (261, "<|content_model_end_sampling|>"),
        (262, "<|content_invoke_tool_json|>"),
        (263, "<|unused_200054|>"),
        (264, "<|message_user|>"),
        (265, "<|message_system|>"),
        (266, "<|message_tool|>"),
        (267, "<|content_tool_error|>"),
        (268, "<|content_invoke_tool_text|>"),
        (269, "<|endoftext|>"),
    ]
    .into_iter()
    .map(|(id, s)| (id, s.to_string()))
    .collect();
    Ok(Arc::new(
        InklingTokenizer::from_in_memory(ranks, specials)
            .context("failed to build synthetic mock tokenizer")?,
    ))
}

fn load_tokenizer(args: &SparkArgs) -> Result<Arc<InklingTokenizer>> {
    if let Some(dir) = &args.model_dir {
        let path = dir.join("tokenizer.json");
        if path.exists() {
            return Ok(Arc::new(InklingTokenizer::from_file(&path).with_context(
                || format!("failed to load tokenizer {}", path.display()),
            )?));
        }
        if !args.mock {
            bail!(
                "tokenizer.json not found under {} (pass --mock for the synthetic CPU tokenizer)",
                dir.display()
            );
        }
    }
    if args.mock {
        return synthetic_mock_tokenizer();
    }
    bail!("--model-dir is required (or pass --mock for a CPU smoke run)")
}

fn load_model_config(
    args: &SparkArgs,
    quant_mode: QuantMode,
    kv_dtype: qwen4_core::KvCacheDType,
) -> Inkling2Config {
    let mut config = match &args.model_dir {
        Some(dir) => {
            let config_path = dir.join("config.json");
            std::fs::read_to_string(&config_path)
                .ok()
                .and_then(|text| Inkling2Config::from_hf_config_json(&text).ok())
                .unwrap_or_else(Inkling2Config::inkling2_mini)
        }
        None => Inkling2Config::inkling2_mini(),
    };
    config.quant_mode = quant_mode;
    config.kv_cache_dtype = kv_dtype;
    config.model_max_length = args.max_seq_len.max(1);
    config
}

fn run_pack(args: &SparkArgs) -> Result<()> {
    let dir = args
        .model_dir
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("--pack-i2bin requires --model-dir"))?;
    let out = args
        .pack_i2bin
        .as_ref()
        .expect("pack output checked by caller");
    let checkpoint = inkling2_weights::InklingCheckpoint::load(
        dir,
        None,
        args.dflash2_dir.as_deref(),
    )
    .with_context(|| format!("failed to open checkpoint {}", dir.display()))?;
    let options = inkling2_weights::PackOptions {
        include_vision: true,
        include_dflash2: args.dflash2_dir.is_some(),
        include_dspark: false,
        fuse_qkv_rel_gate: true,
    };
    let started = Instant::now();
    let bytes = inkling2_weights::pack_from_checkpoint(&checkpoint, out, options)
        .with_context(|| format!("failed to pack {}", out.display()))?;
    println!(
        "packed {} tensors ({} bytes) into {} in {:.2}s",
        checkpoint.tensor_names().len(),
        bytes,
        out.display(),
        started.elapsed().as_secs_f64()
    );
    Ok(())
}

fn run(args: SparkArgs) -> Result<()> {
    if args.pack_i2bin.is_some() {
        return run_pack(&args);
    }
    if let Some(prompt) = args.verify_parity.clone() {
        return run_verify_parity(&args, &prompt);
    }
    let boot_start = Instant::now();
    let mut timings = BootTimings::default();

    let (kv_dtype, kv_label) = parse_kv_dtype(&args.kv_dtype)?;
    let max_slots = args.max_concurrent_slots.clamp(1, 64);
    let (drafter_kind, drafter_label) = resolve_drafter(&args.drafter, args.dflash2_dir.is_some())?;

    let checkpoint_quant = match &args.model_dir {
        Some(dir) if dir.exists() => inkling2_weights::InklingCheckpoint::open(dir)
            .ok()
            .map(|ckpt| ckpt.quant_mode()),
        _ => None,
    };
    let quant_mode = resolve_quant_mode(&args.quant_mode, checkpoint_quant)?;
    let model_config = load_model_config(&args, quant_mode, kv_dtype);
    let tokenizer = load_tokenizer(&args)?;

    let backend: Box<dyn perence_spark::scheduler::EngineBackend> = if args.mock {
        Box::new(MockEngine::new(Arc::clone(&tokenizer)))
    } else {
        build_real_backend(&args, &model_config, drafter_kind, &mut timings)?
    };

    timings.ready_s = boot_start.elapsed().as_secs_f64();

    let telemetry = Arc::new(Telemetry::new());
    let mut scheduler_config = SchedulerConfig::production(max_slots, args.max_seq_len, kv_dtype);
    scheduler_config.max_prefill_chunk = args.max_prefill_chunk.max(1);
    scheduler_config.green_ctx_enabled = args.green_ctx;
    scheduler_config.l2_arena_bytes = (args.l2_arena_mib as usize).saturating_mul(1024 * 1024);
    scheduler_config.spec_enabled = drafter_kind.is_some();
    let scheduler = SchedulerHandle::spawn(
        scheduler_config.clone(),
        backend,
        Arc::clone(&tokenizer),
        Arc::clone(&telemetry),
    );
    let _shm = telemetry::spawn_shm_publisher(
        Arc::clone(&telemetry),
        args.served_model_name.clone(),
        scheduler_config.kv_config.swa_ring_bytes_per_slot(),
    );

    let bind: SocketAddr = args
        .bind
        .parse()
        .with_context(|| format!("invalid --bind address {:?}", args.bind))?;
    let server = Arc::new(SparkServer::new(
        scheduler,
        telemetry,
        ServerInfo {
            model: args.served_model_name.clone(),
            max_seq_len: args.max_seq_len,
            max_concurrent_slots: max_slots,
            kv_dtype: kv_label.to_string(),
            quant_mode: quant_mode.label().to_string(),
            drafter: drafter_label.to_string(),
        },
        args.power_mode.clone(),
    ));

    eprint!("{STARTUP_BANNER}");
    eprintln!(
        "[perence-spark] mock={} quant={} kv={} drafter={} green_ctx={} l2_arena_mib={}",
        args.mock,
        quant_mode.label(),
        kv_label,
        drafter_label,
        args.green_ctx,
        args.l2_arena_mib,
    );
    eprintln!("[perence-spark] boot: {}", timings.line());
    eprintln!(
        "[perence-spark] listening on {bind} (model={})",
        args.served_model_name
    );

    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .context("failed to build tokio runtime")?;
    runtime.block_on(bind_and_serve(bind, server))
}

fn build_real_backend(
    args: &SparkArgs,
    model_config: &Inkling2Config,
    drafter_kind: Option<DrafterKind>,
    timings: &mut BootTimings,
) -> Result<Box<dyn perence_spark::scheduler::EngineBackend>> {
    let engine = build_engine(args, model_config, drafter_kind, timings)?;
    #[cfg(feature = "cuda")]
    {
        Ok(Box::new(RealEngineBackend::new(engine)))
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = engine;
        unreachable!("build_engine bails without the cuda feature")
    }
}

fn build_engine(
    args: &SparkArgs,
    model_config: &Inkling2Config,
    drafter_kind: Option<DrafterKind>,
    timings: &mut BootTimings,
) -> Result<inkling2_model::InklingGpuEngine> {
    #[cfg(feature = "cuda")]
    {
        let cubin_path = args.cubin.as_ref().ok_or_else(|| {
            anyhow::anyhow!("--cubin is required for the real GPU engine (or pass --mock)")
        })?;
        let cubin_start = Instant::now();
        let cubin_bytes = std::fs::read(cubin_path)
            .with_context(|| format!("failed to read cubin {}", cubin_path.display()))?;
        let mut engine_config = inkling2_model::EngineConfig::new(model_config.clone());
        engine_config.max_slots = args.max_concurrent_slots.clamp(1, 64);
        engine_config.max_global_tokens = args.max_seq_len;
        engine_config.cubin_path = args.cubin.clone();
        engine_config.i2bin_path = args.cache_image.clone();
        engine_config.checkpoint_dir = args.model_dir.clone();
        engine_config.dflash2_dir = args.dflash2_dir.clone();
        let mut engine = inkling2_model::InklingGpuEngine::with_cuda(engine_config, &cubin_bytes)
            .context("failed to load inkling_sm121a.cubin")?;
        timings.cubin_load_s = cubin_start.elapsed().as_secs_f64();
        engine.set_drafter(drafter_kind);

        let weights_start = Instant::now();
        let tensor_count = if let Some(image) = &args.cache_image {
            engine
                .load_weights_i2bin(image)
                .with_context(|| format!("failed to load .i2bin {}", image.display()))?
        } else if let Some(dir) = &args.model_dir {
            engine
                .load_weights_checkpoint(dir)
                .with_context(|| format!("failed to load checkpoint {}", dir.display()))?
        } else {
            bail!("--cache-image or --model-dir is required for the real GPU engine");
        };
        timings.weights_load_s = weights_start.elapsed().as_secs_f64();
        eprintln!("[perence-spark] loaded {tensor_count} weight tensors");

        let prewarm_start = Instant::now();
        for bucket in decode_graph_buckets(args.max_concurrent_slots) {
            if let Err(err) = engine.capture_decode_graph(bucket) {
                eprintln!("[perence-spark] decode graph capture for B={bucket} skipped: {err}");
            }
        }
        timings.graph_prewarm_s = prewarm_start.elapsed().as_secs_f64();
        Ok(engine)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (args, model_config, drafter_kind, timings);
        bail!(
            "built without the `cuda` feature: rebuild with \
             `cargo build --release -p perence-spark --features cuda` or run with --mock"
        )
    }
}

#[cfg(any(feature = "cuda", test))]
pub(crate) fn decode_graph_buckets(max_slots: usize) -> Vec<usize> {
    (1..=max_slots.clamp(1, 8)).collect()
}

fn top5_logits(logits: &[f32]) -> Vec<(u32, f32)> {
    let mut ids: Vec<u32> = (0..logits.len() as u32).collect();
    ids.sort_by(|&a, &b| {
        logits[b as usize]
            .partial_cmp(&logits[a as usize])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(&b))
    });
    ids.truncate(5);
    ids.into_iter().map(|id| (id, logits[id as usize])).collect()
}

fn run_verify_parity(args: &SparkArgs, prompt: &str) -> Result<()> {
    let (kv_dtype, _) = parse_kv_dtype(&args.kv_dtype)?;
    let (drafter_kind, _) = resolve_drafter(&args.drafter, args.dflash2_dir.is_some())?;
    let checkpoint_quant = match &args.model_dir {
        Some(dir) if dir.exists() => inkling2_weights::InklingCheckpoint::open(dir)
            .ok()
            .map(|ckpt| ckpt.quant_mode()),
        _ => None,
    };
    let quant_mode = resolve_quant_mode(&args.quant_mode, checkpoint_quant)?;
    let model_config = load_model_config(args, quant_mode, kv_dtype);
    let tokenizer = load_tokenizer(args)?;
    let mut timings = BootTimings::default();
    let mut engine = build_engine(args, &model_config, drafter_kind, &mut timings)
        .context("verify-parity needs the real GPU engine (--cubin + weights, cuda build)")?;

    let prompt_tokens = tokenizer.encode(prompt);
    if prompt_tokens.is_empty() {
        bail!("--verify-parity prompt tokenized to zero tokens");
    }
    let mut last_logits: Vec<f32> = Vec::new();
    for chunk in prompt_tokens.chunks(2048) {
        let rows = engine.prefill_chunk(inkling2_model::PrefillRequest {
            slot: 0,
            tokens: chunk.to_vec(),
            image_features: Vec::new(),
        })?;
        last_logits = rows
            .last()
            .cloned()
            .ok_or_else(|| anyhow::anyhow!("prefill returned no logits"))?;
    }
    let top5 = top5_logits(&last_logits);
    println!("verify_parity prompt_tokens={}", prompt_tokens.len());
    print!("verify_parity token0_top5:");
    for (id, logit) in &top5 {
        print!(" ({id},{logit:.6})");
    }
    println!();
    let mut current = top5.first().map(|(id, _)| *id).unwrap_or(0);
    let mut generated: Vec<u32> = Vec::with_capacity(16);
    for _ in 0..16 {
        let out = engine.decode_step(inkling2_model::DecodeRequest {
            slots: vec![0],
            tokens: vec![current],
        })?;
        current = out.next_tokens.first().copied().unwrap_or(0);
        generated.push(current);
    }
    println!(
        "verify_parity generated_ids={}",
        generated
            .iter()
            .map(u32::to_string)
            .collect::<Vec<_>>()
            .join(",")
    );
    println!(
        "verify_parity generated_text={}",
        tokenizer.decode(&generated, false)
    );
    Ok(())
}

fn main() {
    let args = match parse_args(std::env::args().skip(1)) {
        Ok(args) => args,
        Err(err) => {
            eprintln!("error: {err:#}\n{USAGE}");
            std::process::exit(2);
        }
    };
    if args.show_help {
        print!("{USAGE}");
        return;
    }
    if let Err(err) = run(args) {
        eprintln!("error: {err:#}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_match_the_spark_cli_contract() {
        let args = parse_args([] as [&str; 0]).unwrap();
        assert_eq!(args.bind, "127.0.0.1:18602");
        assert_eq!(args.served_model_name, "Inkling-2-Mini");
        assert_eq!(args.max_seq_len, 1_048_576);
        assert_eq!(args.max_concurrent_slots, 64);
        assert_eq!(args.max_prefill_chunk, 2048);
        assert_eq!(args.l2_arena_mib, 0);
        assert!(!args.green_ctx);
        assert!(!args.mock);
        assert_eq!(args.drafter, "auto");
        assert_eq!(args.quant_mode, "auto");
    }

    #[test]
    fn parses_space_and_equals_forms_and_pack_subcommand() {
        let args = parse_args([
            "--bind",
            "127.0.0.1:19000",
            "--model-dir=/models/inkling",
            "--max-seq-len=262144",
            "--green-ctx",
            "--l2-arena-mib",
            "4",
            "--kv-dtype",
            "bf16",
            "--quant-mode",
            "spark-nvfp4",
            "--drafter=dspark",
            "--mock",
        ])
        .unwrap();
        assert_eq!(args.bind, "127.0.0.1:19000");
        assert_eq!(args.model_dir, Some(PathBuf::from("/models/inkling")));
        assert_eq!(args.max_seq_len, 262_144);
        assert!(args.green_ctx);
        assert_eq!(args.l2_arena_mib, 4);
        assert_eq!(args.kv_dtype, "bf16");
        assert_eq!(args.quant_mode, "spark-nvfp4");

        let pack = parse_args(["pack-i2bin", "/tmp/out.i2bin", "--model-dir", "/m"]).unwrap();
        assert_eq!(pack.pack_i2bin, Some(PathBuf::from("/tmp/out.i2bin")));
        assert_eq!(pack.model_dir, Some(PathBuf::from("/m")));

        let pack_flag = parse_args(["--pack-i2bin=/tmp/o.i2bin", "--model-dir", "/m"]).unwrap();
        assert_eq!(pack_flag.pack_i2bin, Some(PathBuf::from("/tmp/o.i2bin")));
    }

    #[test]
    fn verify_parity_flag_parses_both_forms() {
        assert_eq!(parse_args([] as [&str; 0]).unwrap().verify_parity, None);
        let space = parse_args(["--verify-parity", "hello world"]).unwrap();
        assert_eq!(space.verify_parity, Some("hello world".to_string()));
        let equals = parse_args(["--verify-parity=hi there"]).unwrap();
        assert_eq!(equals.verify_parity, Some("hi there".to_string()));
        assert!(parse_args(["--verify-parity"]).is_err());
    }

    #[test]
    fn top5_orders_descending_ties_to_lowest_id() {
        assert_eq!(
            top5_logits(&[1.0, 3.0, 3.0, -1.0, 2.0]),
            vec![(1, 3.0), (2, 3.0), (4, 2.0), (0, 1.0), (3, -1.0)]
        );
        assert_eq!(top5_logits(&[]), Vec::<(u32, f32)>::new());
    }

    #[test]
    fn unknown_and_malformed_arguments_fail() {
        assert!(parse_args(["--bogus"]).is_err());
        assert!(parse_args(["--bind"]).is_err());
        assert!(parse_args(["--max-seq-len", "abc"]).is_err());
        assert!(parse_args(["positional"]).is_err());
        assert!(parse_args(["--green-ctx=maybe"]).is_err());
    }

    #[test]
    fn kv_quant_and_drafter_resolution() {
        assert_eq!(parse_kv_dtype("fp8").unwrap().1, "fp8");
        assert_eq!(parse_kv_dtype("BF16").unwrap().1, "bf16");
        assert!(parse_kv_dtype("int4").is_err());

        assert_eq!(resolve_quant_mode("auto", None).unwrap(), QuantMode::Strict);
        assert_eq!(
            resolve_quant_mode("auto", Some(QuantMode::SparkFullNvfp4)).unwrap(),
            QuantMode::SparkFullNvfp4
        );
        assert_eq!(
            resolve_quant_mode("spark-nvfp4", None).unwrap(),
            QuantMode::SparkFullNvfp4
        );
        assert!(resolve_quant_mode("fp16", None).is_err());

        assert_eq!(resolve_drafter("auto", true).unwrap().1, "dflash2");
        assert_eq!(resolve_drafter("auto", false).unwrap().1, "none");
        assert_eq!(resolve_drafter("dspark", false).unwrap().1, "dspark");
        assert_eq!(resolve_drafter("none", true).unwrap().0, None);
        assert!(resolve_drafter("mtp", false).is_err());
    }

    #[test]
    fn timings_line_and_mock_tokenizer_specials() {
        let timings = BootTimings {
            weights_load_s: 1.25,
            cubin_load_s: 0.5,
            graph_prewarm_s: 0.25,
            ready_s: 2.0,
        };
        assert_eq!(
            timings.line(),
            "weights_load_s=1.250 cubin_load_s=0.500 graph_prewarm_s=0.250 ready_s=2.000"
        );
        let tok = synthetic_mock_tokenizer().unwrap();
        let ids = tok.encode("<|message_model|>Hi<|content_model_end_sampling|>");
        assert_eq!(ids[0], 257);
        assert_eq!(*ids.last().unwrap(), tok.eos_token_id());
        assert!(tok.decode(&ids, false).contains("Hi"));
    }

    #[test]
    fn decode_graph_buckets_cover_1_through_8_and_skip_oversized() {
        assert_eq!(decode_graph_buckets(64), vec![1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(decode_graph_buckets(4), vec![1, 2, 3, 4]);
        assert_eq!(decode_graph_buckets(0), vec![1]);
    }
}
