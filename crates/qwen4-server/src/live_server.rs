//! Production async Tokio HTTP/1.1 OpenAI-compatible serving runtime for `Qwen4-35B-A3B-NVFP4`
//! powered by [`crate::gpu_engine::LiveQwen4Engine`], extensible via
//! [`crate::extension::RequestExtension`].

#[cfg(feature = "cuda")]
pub async fn run() -> anyhow::Result<()> {
    run_with_args(std::env::args().skip(1).collect()).await
}

#[cfg(feature = "cuda")]
pub async fn run_with_args(raw_args: Vec<String>) -> anyhow::Result<()> {
    run_with_extension_and_args(
        std::sync::Arc::new(crate::extension::DefaultRequestExtension),
        raw_args,
    )
    .await
}

#[cfg(feature = "cuda")]
pub async fn run_with_extension(
    ext: std::sync::Arc<dyn crate::extension::RequestExtension>,
) -> anyhow::Result<()> {
    run_with_extension_and_args(ext, std::env::args().skip(1).collect()).await
}

#[cfg(feature = "cuda")]
pub async fn run_with_extension_and_args(
    ext: std::sync::Arc<dyn crate::extension::RequestExtension>,
    raw_args: Vec<String>,
) -> anyhow::Result<()> {
    server_impl::run_with_extension_and_args(ext, raw_args).await
}

#[cfg(any(feature = "cuda", test))]
mod protocol {
    use std::borrow::Borrow;
    use std::path::PathBuf;

    use qwen4_core::KvCacheDType;
    use qwen4_weights::FlatLoadMode;
    use serde::{Deserialize, Serialize};
    use serde_json::Value;

    use crate::gpu_engine::{DecodeStats, GenerateSummary, PrewarmStats};
    use crate::qwen4_chat::{
        ChatEncodeOptions, ChatMessage, ContentPart, IM_START, MessageContent, Qwen4ChatEncoder,
        Qwen4ResponseStreamParser, ReasoningEffort, StreamParseOutput, ThinkingBudget, ToolChoice,
        ToolDefinition,
    };
    use crate::qwen4_sampler::SamplingParams;
    use crate::qwen4_tokenizer::{Qwen4Tokenizer, StreamingUtf8Decoder};
    use crate::qwen4_vision::{
        PreprocessedImage, VIT_SPATIAL_MERGE_SIZE, VisionImageInput, sha256_hex,
    };
    use crate::telemetry::{HttpPhase, TurnTraceSummary};
    use crate::tool_routing::{
        BlindCacheKey, JsonSchemaLookahead, RequestPriority, RequestContract,
        RequestEnvelope, ToolId, RequestToolHint,
    };
    use qwen4_cache::RunAdmission;

    pub const CORS_HEADERS: &str = "Access-Control-Allow-Origin: *\r\n\
                                    Access-Control-Allow-Methods: GET, POST, DELETE, OPTIONS\r\n\
                                    Access-Control-Allow-Headers: Content-Type, Authorization, x-perence-tool, x-perence-release, x-perence-run-id, x-perence-tenant-id, x-perence-priority, x-perence-zdr, x-perence-cache-ttl-sec, x-perence-cache-write, x-perence-final-turn, x-perence-cache-key, x-perence-cache-turn, x-perence-thinking-budget\r\n\
                                    Access-Control-Expose-Headers: x-perence-ttft-ms, x-perence-decode-tps, x-perence-state-restore-ms, x-perence-prefix-reused, x-perence-cached-tokens, x-perence-vision-cache-hits\r\n";

    /// Upper bound of concurrently decoding request slots (`--max-concurrent-slots`).
    pub const MAX_CONCURRENT_SLOTS: usize = qwen4_cache::paged_slot_pool::MAX_CONCURRENT_SLOTS;

    /// Turn-completion records buffered for the background telemetry logger. When the logger
    /// falls 1024 turns behind, new records are dropped rather than stalling the GPU worker.
    pub const TELEMETRY_CHANNEL_CAPACITY: usize = 1024;
    /// Ingress GPU worker queue capacity: large enough that burst arrivals (including >64
    /// background jobs) never head-of-line block interactive HTTP requests before `PriorityLanes`.
    pub const GPU_JOB_CHANNEL_CAPACITY: usize = 2048;

    /// Builds HTTP/1.1 streaming SSE response headers with `X-Accel-Buffering: no` so reverse
    /// proxies (nginx / Cloud Load Balancer) flush the first token immediately.
    pub fn format_sse_response_headers_keep_alive(keep_alive: bool) -> String {
        let conn = if keep_alive {
            "Connection: keep-alive\r\nKeep-Alive: timeout=60\r\n"
        } else {
            "Connection: close\r\n"
        };
        format!(
            "HTTP/1.1 200 OK\r\n\
             Content-Type: text/event-stream; charset=utf-8\r\n\
             Cache-Control: no-store\r\n\
             X-Accel-Buffering: no\r\n\
             Transfer-Encoding: chunked\r\n\
             {CORS_HEADERS}\
             {conn}\r\n"
        )
    }

    /// Encodes one HTTP/1.1 chunked-transfer frame (`{hex}\r\n{data}\r\n`) into a single
    /// contiguous buffer so each SSE token is dispatched in one `write_all` syscall.
    pub fn encode_http_chunk(data: &[u8]) -> Vec<u8> {
        if data.is_empty() {
            return Vec::new();
        }
        let prefix = format!("{:x}\r\n", data.len());
        let mut frame = Vec::with_capacity(prefix.len() + data.len() + 2);
        frame.extend_from_slice(prefix.as_bytes());
        frame.extend_from_slice(data);
        frame.extend_from_slice(b"\r\n");
        frame
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct BakeStateSpec {
        pub tool_id: String,
        pub release: String,
        pub prompt_file: PathBuf,
        pub out_path: PathBuf,
    }

    impl BakeStateSpec {
        /// Parses `<TOOL:RELEASE:PROMPT_FILE:OUT_PATH>`.
        pub fn parse(raw: &str) -> Result<Self, String> {
            let mut parts = raw.splitn(4, ':');
            let tool_id = parts
                .next()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| format!("invalid --bake-state {raw:?}: missing TOOL"))?
                .to_string();
            let release = parts
                .next()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| format!("invalid --bake-state {raw:?}: missing RELEASE"))?
                .to_string();
            let prompt_file = parts
                .next()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| format!("invalid --bake-state {raw:?}: missing PROMPT_FILE"))?;
            let out_path = parts
                .next()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| format!("invalid --bake-state {raw:?}: missing OUT_PATH"))?;
            Ok(Self {
                tool_id,
                release,
                prompt_file: PathBuf::from(prompt_file),
                out_path: PathBuf::from(out_path),
            })
        }
    }

    pub fn parse_kv_dtype(raw: &str) -> Result<KvCacheDType, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "bf16" => Ok(KvCacheDType::BF16),
            "fp8" | "fp8e4m3" | "fp8_e4m3" => Ok(KvCacheDType::FP8E4M3),
            other => Err(format!(
                "invalid KV cache dtype {other:?}: expected \"bf16\" or \"fp8\""
            )),
        }
    }

    pub fn parse_bool_env(name: &str, raw: &str) -> Result<bool, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" | "on" => Ok(true),
            "0" | "false" | "no" | "off" => Ok(false),
            other => Err(format!(
                "invalid {name} env var {other:?}: expected 1|0|true|false"
            )),
        }
    }

    /// Encodes a `--bake-state` prompt file into the exact Qwen4 chat prefix tokens produced by
    /// `/v1/chat/completions` for `[system, user, ...]`.
    ///
    /// If `raw` already begins with `<|im_start|>`, it is treated as pre-formatted Qwen4 chat
    /// markup and tokenized directly with special tokens enabled. Otherwise, the trimmed system
    /// prompt is encoded through [`Qwen4ChatEncoder::encode_segments`] with
    /// `add_generation_prompt: false` and `reasoning_effort`, guaranteeing an exact
    /// token-for-token prefix match against live requests (text-only and multimodal).
    pub fn encode_bake_state_prompt_tokens(
        tokenizer: &Qwen4Tokenizer,
        raw: &str,
        reasoning_effort: ReasoningEffort,
    ) -> Result<Vec<i32>, String> {
        if raw.starts_with(IM_START) {
            return Ok(tokenizer.tokenize_segment(raw, true));
        }
        let trimmed = raw.trim();
        let encoded = Qwen4ChatEncoder::encode_segments(
            &[ChatMessage::system(trimmed)],
            None,
            &ChatEncodeOptions {
                add_generation_prompt: false,
                enable_thinking: Some(reasoning_effort.is_thinking_enabled()),
                reasoning_effort: Some(reasoning_effort.as_str().to_string()),
                preserve_thinking: true,
                tool_choice: crate::qwen4_chat::ToolChoice::Auto,
            },
        )?;
        Ok(encoded.to_tokens(tokenizer))
    }

    #[derive(Debug, Clone)]
    pub struct ServerCli {
        pub bind_addr: String,
        pub served_model_name: String,
        pub checkpoint_dir: PathBuf,
        pub cache_image: Option<PathBuf>,
        pub cubin_path: PathBuf,
        pub cubin_path_explicit: bool,
        pub precision: String,
        pub load_mode: String,
        pub enable_mtp: bool,
        pub mtp_steps: usize,
        pub enable_ssd_engram: bool,
        pub enable_vision: bool,
        pub max_seq_len: usize,
        /// `true` until `MAX_SEQ_LEN` / `--max-seq-len` pins `max_seq_len`; the engine then picks
        /// the context window from total VRAM (128K on >= 48 GiB, else 64K).
        pub max_seq_len_auto: bool,
        pub max_image_pixels: u64,
        pub kv_cache_dtype: Option<KvCacheDType>,
        pub nvfp4_lm_head: bool,
        pub skip_checksum: bool,
        pub state_dir: Option<PathBuf>,
        pub dflash2_dir: Option<PathBuf>,
        pub use_cuda_graphs: Option<bool>,
        pub max_prefill_chunk: Option<usize>,
        pub enable_json_lookahead: bool,
        pub swizzle_nvfp4_scales: bool,
        pub bake_reasoning_effort: ReasoningEffort,
        pub bake_states: Vec<BakeStateSpec>,
        pub max_concurrent_slots: usize,
        /// Slot cap set by `QWEN4_MAX_CONCURRENT_SLOTS` / `--max-concurrent-slots`; `None` lets
        /// the engine size the pool from total VRAM (16 below 48 GiB, else 64).
        pub max_concurrent_slots_override: Option<usize>,
        /// Power and thermal scheduling mode (`--power-mode full|auto|eco`, env `QWEN4_POWER_MODE`).
        pub power_mode: crate::adaptive_ecu::PowerMode,
    }

    impl Default for ServerCli {
        fn default() -> Self {
            Self {
                bind_addr: "0.0.0.0:8000".to_string(),
                served_model_name: "Qwen4-35B-A3B-NVFP4".to_string(),
                checkpoint_dir: PathBuf::from("./models/Qwen4-35B-A3B-NVFP4"),
                cache_image: None,
                cubin_path: default_cubin_path(),
                cubin_path_explicit: false,
                precision: "nvfp4-dense".to_string(),
                load_mode: "auto".to_string(),
                enable_mtp: false,
                mtp_steps: 0,
                enable_ssd_engram: true,
                enable_vision: true,
                max_seq_len: 65_536,
                max_seq_len_auto: true,
                max_image_pixels: 1_048_576,
                kv_cache_dtype: None,
                nvfp4_lm_head: false,
                skip_checksum: false,
                state_dir: None,
                dflash2_dir: None,
                use_cuda_graphs: None,
                max_prefill_chunk: None,
                enable_json_lookahead: true,
                swizzle_nvfp4_scales: false,
                bake_reasoning_effort: ReasoningEffort::Low,
                bake_states: Vec::new(),
                max_concurrent_slots: MAX_CONCURRENT_SLOTS,
                max_concurrent_slots_override: None,
                power_mode: crate::adaptive_ecu::PowerMode::default(),
            }
        }
    }

    fn default_cubin_path() -> PathBuf {
        for cand in [
            "target/qwen4_sm121a.cubin",
            "target/qwen4_sm121.cubin",
            "target/qwen4_sm120a.cubin",
            "target/qwen4_sm120.cubin",
        ] {
            let local = PathBuf::from(cand);
            if local.exists() {
                return local;
            }
        }
        if let Ok(exe) = std::env::current_exe()
            && let Some(dir) = exe.parent()
        {
            for name in [
                "qwen4_sm121a.cubin",
                "qwen4_sm121.cubin",
                "qwen4_sm120a.cubin",
                "qwen4_sm120.cubin",
            ] {
                let beside = dir.join(name);
                if beside.exists() {
                    return beside;
                }
            }
        }
        PathBuf::from("target/qwen4_sm121a.cubin")
    }

    pub fn usage() -> &'static str {
        "Usage: qwen4_live_server [OPTIONS]\n\
         \n\
         Options:\n\
           --host <IP>                         Bind host (default: 0.0.0.0)\n\
           --port <PORT>                       Bind port (default: 8000, env: PORT)\n\
           --bind <HOST:PORT>                  Bind socket address (overrides --host/--port)\n\
           --served-model-name <NAME>          Model ID exposed by /v1/models (default: Qwen4-35B-A3B-NVFP4)\n\
           --model-dir <PATH>                  Checkpoint directory (env: MODEL_DIR)\n\
           --cache-image <PATH>                Pre-packed .q4bin image path (env: CACHE_IMAGE)\n\
           --cubin <PATH>                      Path to qwen4_sm120.cubin (env: CUBIN_PATH)\n\
           --precision <MODE>                  nvfp4-dense | fp8-dense | stock (default: nvfp4-dense)\n\
           --load-mode <MODE>                  auto | direct | warm | network (env: LOAD_MODE; default: auto)\n\
           --kv-dtype <bf16|fp8>               KV cache dtype override (env: KV_DTYPE; default: hardware profile)\n\
           --profile <gb10>                    Hardware preset (gb10 sets FP8 KV + NVFP4 lm_head)\n\
           --nvfp4-lm-head                     Quantize lm_head.weight to NVFP4 (~223 MB less traffic/token, env: NVFP4_LM_HEAD)\n\
           --no-nvfp4-lm-head                  Keep lm_head.weight in BF16 (overrides NVFP4_LM_HEAD)\n\
           --skip-checksum                     Skip post-load CPU checksum scan (fast serverless cold boot)\n\
           --state-dir <PATH>                  Directory of pre-baked .q4state snapshots (env: STATE_DIR)\n\
           --dflash2-dir <PATH>                DFlash2 drafter checkpoint dir (config.json + model.safetensors, env: DFLASH2_DIR)\n\
           --no-cuda-graphs                    Disable CUDA Graph capture/replay during decode\n\
           --max-prefill-chunk <N>             Override prefill chunk size (env: QWEN4_MAX_PREFILL_CHUNK; default: 2048 on GB10/5090/PRO 6000)\n\
           --swizzle-nvfp4-scales              Store 128x4 swizzled scales in .q4bin for cuBLASLt FP4 prefill (env: SWIZZLE_NVFP4_SCALES)\n\
           --no-swizzle-nvfp4-scales           Disable 128x4 swizzled scales (overrides SWIZZLE_NVFP4_SCALES)\n\
           --no-json-lookahead                 Disable lossless JSON Schema lookahead during MTP decode\n\
           --bake-reasoning-effort <EFFORT>    Reasoning effort for --bake-state: off|low|high|xhigh (env: BAKE_REASONING_EFFORT; default: low)\n\
           --bake-state <TOOL:REL:PROMPT:OUT>  Bake .q4state snapshot(s) and exit with status 0 (repeatable)\n\
           --enable-mtp                        Enable shipped NVFP4 MTP speculative decoding (default steps=3)\n\
           --no-mtp                            Disable MTP speculative decoding\n\
           --mtp-steps <0|1|2|3|4>             MTP speculative draft steps (env: QWEN4_MTP_STEPS / MTP_STEPS; 0 disables MTP)\n\
           --enable-ssd-engram                 Enable Layer-1 SSD Engram (default)\n\
           --no-ssd-engram                     Disable Layer-1 SSD Engram\n\
           --enable-vision                     Enable Qwen3-VL vision encoder (default)\n\
           --no-vision                         Disable vision encoder\n\
           --max-seq-len <N>                   Max KV cache sequence length (env: MAX_SEQ_LEN; default: 131072 on >= 48 GiB VRAM, else 65536)\n\
           --max-image-pixels <N>              Max pixels per image (default: 1048576)\n\
           --max-concurrent-slots <N>          Concurrent request slots, clamped 1..=64 (env: QWEN4_MAX_CONCURRENT_SLOTS; default: 64 on >= 48 GiB VRAM, 32 on >= 28 GiB, else 16)\n\
           --power-mode <full|auto|eco>        Power/thermal scheduling profile (env: QWEN4_POWER_MODE; default: auto)\n\
           -h, --help                          Show this help message"
    }

    pub fn parse_cli(args: &[String]) -> Result<Option<ServerCli>, String> {
        parse_cli_with_env(args, |k| std::env::var(k).ok())
    }

    pub fn parse_cli_with_env<F>(args: &[String], env: F) -> Result<Option<ServerCli>, String>
    where
        F: Fn(&str) -> Option<String>,
    {
        let parse_slots = |source: &str, raw: &str| -> Result<usize, String> {
            raw.trim()
                .parse::<usize>()
                .map(|n| n.clamp(1, MAX_CONCURRENT_SLOTS))
                .map_err(|_| format!("invalid {source} value: {raw:?}"))
        };
        let mut cfg = ServerCli::default();
        let mut host = "0.0.0.0".to_string();
        let mut port: u16 = 8000;
        let mut explicit_bind: Option<String> = None;
        let mut mtp_steps_set = false;
        let mut nvfp4_lm_head_set = false;

        // Apply environment-variable fallbacks first so explicit CLI flags always win.
        if let Some(v) = env("PORT").filter(|s| !s.trim().is_empty()) {
            port = v
                .trim()
                .parse()
                .map_err(|_| format!("invalid PORT env var: {v:?}"))?;
        }
        if let Some(v) = env("MODEL_DIR").filter(|s| !s.trim().is_empty()) {
            cfg.checkpoint_dir = PathBuf::from(v.trim());
        }
        if let Some(v) = env("CACHE_IMAGE").filter(|s| !s.trim().is_empty()) {
            cfg.cache_image = Some(PathBuf::from(v.trim()));
        }
        if let Some(v) = env("CUBIN_PATH").filter(|s| !s.trim().is_empty()) {
            cfg.cubin_path = PathBuf::from(v.trim());
            cfg.cubin_path_explicit = true;
        }
        if let Some(v) = env("STATE_DIR").filter(|s| !s.trim().is_empty()) {
            cfg.state_dir = Some(PathBuf::from(v.trim()));
        }
        if let Some(v) = env("DFLASH2_DIR").filter(|s| !s.trim().is_empty()) {
            cfg.dflash2_dir = Some(PathBuf::from(v.trim()));
        }
        if let Some(v) = env("KV_DTYPE").filter(|s| !s.trim().is_empty()) {
            cfg.kv_cache_dtype = Some(parse_kv_dtype(&v)?);
        }
        if let Some(v) = env("LOAD_MODE").filter(|s| !s.trim().is_empty()) {
            let parsed = FlatLoadMode::parse_mode(&v).ok_or_else(|| {
                format!(
                    "invalid LOAD_MODE env var: {v:?} (expected auto, direct, warm, or network)"
                )
            })?;
            cfg.load_mode = parsed.as_str().to_string();
        }
        if let Some(v) = env("NVFP4_LM_HEAD").filter(|s| !s.trim().is_empty()) {
            cfg.nvfp4_lm_head = parse_bool_env("NVFP4_LM_HEAD", &v)?;
            nvfp4_lm_head_set = true;
        }
        if let Some(v) = env("SWIZZLE_NVFP4_SCALES").filter(|s| !s.trim().is_empty()) {
            cfg.swizzle_nvfp4_scales = parse_bool_env("SWIZZLE_NVFP4_SCALES", &v)?;
        }
        if let Some(v) = env("BAKE_REASONING_EFFORT").filter(|s| !s.trim().is_empty()) {
            cfg.bake_reasoning_effort = ReasoningEffort::parse_openai(None, Some(&v))
                .map_err(|e| format!("invalid BAKE_REASONING_EFFORT env var: {e}"))?;
        }
        if let Some(v) = env("QWEN4_MAX_CONCURRENT_SLOTS").filter(|s| !s.trim().is_empty()) {
            cfg.max_concurrent_slots = parse_slots("QWEN4_MAX_CONCURRENT_SLOTS env var", &v)?;
            cfg.max_concurrent_slots_override = Some(cfg.max_concurrent_slots);
        }
        if let Some(v) = env("QWEN4_POWER_MODE").filter(|s| !s.trim().is_empty()) {
            cfg.power_mode = crate::adaptive_ecu::PowerMode::parse_str(&v).ok_or_else(|| {
                format!("invalid QWEN4_POWER_MODE env var: {v:?} (expected full, auto, or eco)")
            })?;
        }
        if let Some(v) = env("MAX_SEQ_LEN").filter(|s| !s.trim().is_empty()) {
            cfg.max_seq_len = v
                .trim()
                .parse()
                .map_err(|_| format!("invalid MAX_SEQ_LEN env var: {v:?}"))?;
            cfg.max_seq_len_auto = false;
        }
        if let Some(v) = env("VIT_MAX_PIXELS").filter(|s| !s.trim().is_empty()) {
            cfg.max_image_pixels = v
                .trim()
                .parse()
                .map_err(|_| format!("invalid VIT_MAX_PIXELS env var: {v:?}"))?;
        }
        if let Some(v) = env("QWEN4_MTP_STEPS").filter(|s| !s.trim().is_empty()) {
            let steps = crate::gpu_engine::parse_mtp_steps_env(Some(&v));
            cfg.mtp_steps = steps;
            cfg.enable_mtp = steps > 0;
            mtp_steps_set = true;
        } else if let Some(v) = env("MTP_STEPS").filter(|s| !s.trim().is_empty()) {
            let steps: usize = v
                .trim()
                .parse()
                .map_err(|_| format!("invalid MTP_STEPS env var: {v:?}"))?;
            if steps > 4 {
                return Err(format!("MTP_STEPS must be 0..=4, got {steps}"));
            }
            cfg.mtp_steps = steps;
            cfg.enable_mtp = steps > 0;
            mtp_steps_set = true;
        }

        let mut i = 0usize;
        while i < args.len() {
            let arg = args[i].as_str();
            let next_val = |idx: &mut usize, flag: &str| -> Result<String, String> {
                *idx += 1;
                args.get(*idx)
                    .cloned()
                    .ok_or_else(|| format!("missing value for {flag}"))
            };
            match arg {
                "-h" | "--help" => return Ok(None),
                "--host" => {
                    host = next_val(&mut i, "--host")?;
                }
                "--port" => {
                    let v = next_val(&mut i, "--port")?;
                    port = v
                        .parse()
                        .map_err(|_| format!("invalid --port value: {v:?}"))?;
                }
                "--bind" => {
                    explicit_bind = Some(next_val(&mut i, "--bind")?);
                }
                "--served-model-name" | "--model-name" => {
                    cfg.served_model_name = next_val(&mut i, arg)?;
                }
                "--model-dir" | "--checkpoint-dir" => {
                    cfg.checkpoint_dir = PathBuf::from(next_val(&mut i, arg)?);
                }
                "--cache-image" => {
                    cfg.cache_image = Some(PathBuf::from(next_val(&mut i, "--cache-image")?));
                }
                "--cubin" => {
                    cfg.cubin_path = PathBuf::from(next_val(&mut i, "--cubin")?);
                    cfg.cubin_path_explicit = true;
                }
                "--profile" => {
                    let v = next_val(&mut i, "--profile")?;
                    match v.trim().to_ascii_lowercase().as_str() {
                        "gb10" | "gb10-spark" | "spark" => {
                            if cfg.kv_cache_dtype.is_none() {
                                cfg.kv_cache_dtype = Some(KvCacheDType::FP8E4M3);
                            }
                            if !nvfp4_lm_head_set {
                                cfg.nvfp4_lm_head = true;
                            }
                        }
                        other => {
                            return Err(format!("invalid --profile value: {other:?} (expected gb10)"));
                        }
                    }
                }
                "--precision" => {
                    cfg.precision = next_val(&mut i, "--precision")?;
                }
                "--power-mode" => {
                    let raw = next_val(&mut i, "--power-mode")?;
                    cfg.power_mode =
                        crate::adaptive_ecu::PowerMode::parse_str(&raw).ok_or_else(|| {
                            format!(
                                "invalid --power-mode value: {raw:?} (expected full, auto, or eco)"
                            )
                        })?;
                }
                "--load-mode" => {
                    let raw = next_val(&mut i, "--load-mode")?;
                    let parsed = FlatLoadMode::parse_mode(&raw).ok_or_else(|| {
                        format!(
                            "invalid --load-mode value: {raw:?} (expected auto, direct, warm, or network)"
                        )
                    })?;
                    cfg.load_mode = parsed.as_str().to_string();
                }
                "--kv-dtype" => {
                    let v = next_val(&mut i, "--kv-dtype")?;
                    cfg.kv_cache_dtype = Some(parse_kv_dtype(&v)?);
                }
                "--nvfp4-lm-head" => {
                    cfg.nvfp4_lm_head = true;
                    nvfp4_lm_head_set = true;
                }
                "--no-nvfp4-lm-head" => {
                    cfg.nvfp4_lm_head = false;
                    nvfp4_lm_head_set = true;
                }
                "--skip-checksum" => {
                    cfg.skip_checksum = true;
                }
                "--state-dir" => {
                    cfg.state_dir = Some(PathBuf::from(next_val(&mut i, "--state-dir")?));
                }
                "--dflash2-dir" => {
                    cfg.dflash2_dir = Some(PathBuf::from(next_val(&mut i, "--dflash2-dir")?));
                }
                "--no-cuda-graphs" => {
                    cfg.use_cuda_graphs = Some(false);
                }
                "--max-prefill-chunk" => {
                    let v = next_val(&mut i, "--max-prefill-chunk")?;
                    let n: usize = v
                        .parse()
                        .map_err(|_| format!("invalid --max-prefill-chunk value: {v:?}"))?;
                    if n == 0 {
                        return Err("--max-prefill-chunk must be > 0".to_string());
                    }
                    cfg.max_prefill_chunk = Some(n);
                }
                "--swizzle-nvfp4-scales" => {
                    cfg.swizzle_nvfp4_scales = true;
                }
                "--no-swizzle-nvfp4-scales" => {
                    cfg.swizzle_nvfp4_scales = false;
                }
                "--no-json-lookahead" => {
                    cfg.enable_json_lookahead = false;
                }
                "--bake-reasoning-effort" => {
                    let v = next_val(&mut i, "--bake-reasoning-effort")?;
                    cfg.bake_reasoning_effort = ReasoningEffort::parse_openai(None, Some(&v))
                        .map_err(|e| format!("invalid --bake-reasoning-effort value: {e}"))?;
                }
                "--bake-state" => {
                    let v = next_val(&mut i, "--bake-state")?;
                    cfg.bake_states.push(BakeStateSpec::parse(&v)?);
                }
                "--enable-mtp" => {
                    cfg.enable_mtp = true;
                    if !mtp_steps_set {
                        cfg.mtp_steps = crate::gpu_engine::DEFAULT_V12_MTP_STEPS;
                    }
                }
                "--no-mtp" => {
                    cfg.enable_mtp = false;
                    cfg.mtp_steps = 0;
                    mtp_steps_set = true;
                }
                "--mtp-steps" => {
                    let v = next_val(&mut i, "--mtp-steps")?;
                    let steps: usize = v
                        .parse()
                        .map_err(|_| format!("invalid --mtp-steps value: {v:?}"))?;
                    if steps > 4 {
                        return Err(format!("--mtp-steps must be 0..=4, got {steps}"));
                    }
                    cfg.mtp_steps = steps;
                    cfg.enable_mtp = steps > 0;
                    mtp_steps_set = true;
                }
                "--enable-ssd-engram" => {
                    cfg.enable_ssd_engram = true;
                }
                "--no-ssd-engram" => {
                    cfg.enable_ssd_engram = false;
                }
                "--enable-vision" => {
                    cfg.enable_vision = true;
                }
                "--no-vision" => {
                    cfg.enable_vision = false;
                }
                "--max-seq-len" => {
                    let v = next_val(&mut i, "--max-seq-len")?;
                    cfg.max_seq_len = v
                        .parse()
                        .map_err(|_| format!("invalid --max-seq-len value: {v:?}"))?;
                    cfg.max_seq_len_auto = false;
                }
                "--max-image-pixels" => {
                    let v = next_val(&mut i, "--max-image-pixels")?;
                    cfg.max_image_pixels = v
                        .parse()
                        .map_err(|_| format!("invalid --max-image-pixels value: {v:?}"))?;
                }
                "--max-concurrent-slots" => {
                    let v = next_val(&mut i, "--max-concurrent-slots")?;
                    cfg.max_concurrent_slots = parse_slots("--max-concurrent-slots", &v)?;
                    cfg.max_concurrent_slots_override = Some(cfg.max_concurrent_slots);
                }
                other => return Err(format!("unknown argument: {other}")),
            }
            i += 1;
        }

        cfg.bind_addr = explicit_bind.unwrap_or_else(|| format!("{host}:{port}"));
        Ok(Some(cfg))
    }

    /// Returns `true` when `(method, raw_path)` matches `GET /debug/profile` (ignoring query string).
    pub fn is_debug_profile_route(method: &str, raw_path: &str) -> bool {
        let path = raw_path.split('?').next().unwrap_or(raw_path);
        method == "GET" && path == "/debug/profile"
    }

    /// How a `GET /debug/profile` read is served.
    ///
    /// `Counters` is the `?counters=1` query live pollers (such as `scripts/watchdog_verify.py`)
    /// use: the same counter and capability fields, but none of the GPU microbenchmarks and no
    /// request-state reset, which otherwise stall live traffic for tens of seconds.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum DebugProfileQuery {
        Full,
        Counters,
    }

    impl DebugProfileQuery {
        /// Parses the `/debug/profile` query string; every value but `counters=1` keeps `Full`.
        pub fn from_raw_path(raw_path: &str) -> Self {
            let query = raw_path.split_once('?').map_or("", |(_, query)| query);
            if query.split('&').any(|param| param == "counters=1") {
                Self::Counters
            } else {
                Self::Full
            }
        }

        /// Returns `true` for the counter read, which touches only host-side bookkeeping and can
        /// run between decode ticks of a live batch.
        pub fn runs_inline_between_ticks(self) -> bool {
            matches!(self, Self::Counters)
        }

        /// Returns `true` when the read resets request state, so active batches must drain first.
        pub fn needs_batch_drain(self) -> bool {
            matches!(self, Self::Full)
        }
    }

    /// Formats the `HTTP/1.1 200 OK` JSON response for `GET /debug/profile`.
    pub fn format_debug_profile_response(payload: &Value) -> String {
        let body = serde_json::to_string_pretty(payload).expect("serialize debug profile payload");
        format!(
            "HTTP/1.1 200 OK\r\n\
             Content-Type: application/json\r\n\
             Content-Length: {}\r\n\
             {CORS_HEADERS}\
             Connection: close\r\n\r\n\
             {body}",
            body.len()
        )
    }

    /// Classification of non-`Generate` GPU worker control jobs for scheduling tests and runtime
    /// admission logic.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum WsControlKind {
        Prewarm,
        PrefillPrefix,
        RecentTraces,
        PurgeDeviceCaches,
        Hibernate,
        DebugProfile,
    }

    /// Returns `true` for control jobs safe to execute inline between concurrent decode ticks
    /// without draining active slots. `PrefillPrefix` and `Hibernate` MUST be inline so typing
    /// drafts and scale-to-zero flushes never starve behind continuous `Generate` traffic.
    pub fn is_ws_inline_control_kind(kind: WsControlKind) -> bool {
        !matches!(kind, WsControlKind::DebugProfile)
    }

    /// Two-stage serverless readiness gate (`Booting -> PrefillReady -> DecodeReady -> Closed`).
    ///
    /// - `/ping` flips from `204 No Content` to `200 OK` at `PrefillReady` so serverless load
    ///   balancers route incoming WebSocket connections ~200-300 ms earlier while decode CUDA
    ///   graphs finish capturing in idle gaps between keystrokes.
    /// - Direct WebSocket clients arriving before `PrefillReady` call [`Self::wait_prefill_ready`]
    ///   while buffering `system` / `image` / `draft` frames instead of receiving HTTP `503`.
    pub struct ReadinessGate<T: Clone> {
        tx: tokio::sync::watch::Sender<ReadinessState<T>>,
        decode_ready: std::sync::atomic::AtomicBool,
    }

    #[derive(Clone)]
    enum ReadinessState<T: Clone> {
        Booting,
        Ready(T),
        Closed,
    }

    impl<T: Clone> Default for ReadinessGate<T> {
        fn default() -> Self {
            Self::new()
        }
    }

    impl<T: Clone> ReadinessGate<T> {
        pub fn new() -> Self {
            let (tx, _rx) = tokio::sync::watch::channel(ReadinessState::Booting);
            Self {
                tx,
                decode_ready: std::sync::atomic::AtomicBool::new(false),
            }
        }

        pub fn get_ready(&self) -> Option<T> {
            match &*self.tx.borrow() {
                ReadinessState::Ready(v) => Some(v.clone()),
                ReadinessState::Booting | ReadinessState::Closed => None,
            }
        }

        pub fn is_prefill_ready(&self) -> bool {
            matches!(&*self.tx.borrow(), ReadinessState::Ready(_))
        }

        pub fn is_decode_ready(&self) -> bool {
            self.decode_ready.load(std::sync::atomic::Ordering::Acquire)
        }

        pub fn set_prefill_ready(&self, value: T) {
            self.tx.send_replace(ReadinessState::Ready(value));
        }

        pub fn set_decode_ready(&self) {
            self.decode_ready
                .store(true, std::sync::atomic::Ordering::Release);
        }

        pub fn close(&self) {
            self.decode_ready
                .store(false, std::sync::atomic::Ordering::Release);
            self.tx.send_replace(ReadinessState::Closed);
        }

        /// Awaits until the engine reaches `PrefillReady` (`Some(value)`) or shuts down (`None`).
        pub async fn wait_prefill_ready(&self) -> Option<T> {
            let mut rx = self.tx.subscribe();
            loop {
                {
                    let state = rx.borrow_and_update();
                    match &*state {
                        ReadinessState::Ready(v) => return Some(v.clone()),
                        ReadinessState::Closed => return None,
                        ReadinessState::Booting => {}
                    }
                }
                if rx.changed().await.is_err() {
                    return None;
                }
            }
        }
    }

    /// Formats the Cloud Load Balancer Serverless `GET /ping` HTTP response:
    /// - `204 No Content` while the GPU model is still loading
    /// - `200 OK` with `{"status":"healthy"}` once the engine is ready to serve requests
    pub fn format_ping_response(ready: bool) -> String {
        if !ready {
            format!(
                "HTTP/1.1 204 No Content\r\n\
                 Content-Length: 0\r\n\
                 {CORS_HEADERS}\
                 Connection: close\r\n\r\n"
            )
        } else {
            let body = r#"{"status":"healthy"}"#;
            format!(
                "HTTP/1.1 200 OK\r\n\
                 Content-Type: application/json\r\n\
                 Content-Length: {}\r\n\
                 {CORS_HEADERS}\
                 Connection: close\r\n\r\n\
                 {body}",
                body.len()
            )
        }
    }

    /// Formats Perence timing and state-reuse HTTP telemetry headers for `perence_bench`.
    pub fn format_perence_telemetry_headers(
        ttft_ms: f64,
        decode_tps: f64,
        state_restore_ms: f64,
        prefix_reused_tokens: usize,
    ) -> String {
        format!(
            "x-perence-ttft-ms: {ttft_ms:.2}\r\n\
             x-perence-decode-tps: {decode_tps:.2}\r\n\
             x-perence-state-restore-ms: {state_restore_ms:.2}\r\n\
             x-perence-prefix-reused: {prefix_reused_tokens}\r\n"
        )
    }

    /// Formats Perence HTTP telemetry headers including V9 `X-Perence-Decode-Stats` microsecond
    /// component breakdown (`rounds`, `emitted`, `avg_emit`, `verify_ms`, `mtp_ms`, `restore_ms`,
    /// `host_ms`, `json_drafts`, `ngram_drafts`, `skips`).
    pub fn format_perence_telemetry_headers_with_decode_stats(
        ttft_ms: f64,
        decode_tps: f64,
        state_restore_ms: f64,
        prefix_reused_tokens: usize,
        decode_stats: &DecodeStats,
    ) -> String {
        let mut out = format_perence_telemetry_headers(
            ttft_ms,
            decode_tps,
            state_restore_ms,
            prefix_reused_tokens,
        );
        out.push_str(&format!(
            "X-Perence-Decode-Stats: {}\r\n",
            decode_stats.format_header_value()
        ));
        out
    }

    /// Formats `x-perence-cached-tokens` (prompt tokens served from the radix prefix or an L2
    /// session checkpoint) and `x-perence-vision-cache-hits` for non-streaming responses.
    pub fn format_perence_cache_headers(cached_tokens: usize, vision_cache_hits: usize) -> String {
        format!(
            "x-perence-cached-tokens: {cached_tokens}\r\n\
             x-perence-vision-cache-hits: {vision_cache_hits}\r\n"
        )
    }

    /// The parts of a chat request body that [`RequestContract::parse`] reads. Message
    /// content keeps only `role`, part `type` / `text` and `cache_control`, so multi-MB base64
    /// `image_url` payloads are skipped by the deserializer instead of being copied into a
    /// `serde_json::Value` tree.
    #[derive(Debug, Default, Deserialize)]
    struct ContractBodyView {
        #[serde(default)]
        metadata: Option<Value>,
        #[serde(default)]
        extra_body: Option<Value>,
        #[serde(default)]
        user: Option<Value>,
        #[serde(default)]
        prompt_cache_key: Option<Value>,
        #[serde(default)]
        prompt_cache_retention: Option<Value>,
        #[serde(default)]
        store: Option<Value>,
        #[serde(default)]
        cache_control: Option<Value>,
        #[serde(default)]
        system: Option<Value>,
        #[serde(default)]
        perence_schema_hints: Option<Value>,
        #[serde(default)]
        messages: Vec<ContractMessageView>,
    }

    #[derive(Debug, Deserialize)]
    struct ContractMessageView {
        #[serde(default)]
        role: Option<String>,
        #[serde(default)]
        content: ContractContentView,
        #[serde(default)]
        cache_control: Option<Value>,
    }

    #[derive(Debug, Default)]
    enum ContractContentView {
        #[default]
        Absent,
        Text(String),
        Parts(Vec<ContractPartView>),
    }

    #[derive(Debug, Deserialize)]
    struct ContractPartView {
        #[serde(default, rename = "type")]
        kind: Option<String>,
        #[serde(default)]
        text: Option<String>,
        #[serde(default)]
        cache_control: Option<Value>,
    }

    impl<'de> Deserialize<'de> for ContractContentView {
        fn deserialize<D: serde::Deserializer<'de>>(de: D) -> Result<Self, D::Error> {
            struct ContentVisitor;
            impl<'de> serde::de::Visitor<'de> for ContentVisitor {
                type Value = ContractContentView;

                fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                    f.write_str("message content string or array of parts")
                }

                fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<Self::Value, E> {
                    Ok(ContractContentView::Text(v.to_string()))
                }

                fn visit_unit<E: serde::de::Error>(self) -> Result<Self::Value, E> {
                    Ok(ContractContentView::Absent)
                }

                fn visit_seq<A: serde::de::SeqAccess<'de>>(
                    self,
                    mut seq: A,
                ) -> Result<Self::Value, A::Error> {
                    let mut parts = Vec::new();
                    while let Some(part) = seq.next_element::<ContractPartView>()? {
                        parts.push(part);
                    }
                    Ok(ContractContentView::Parts(parts))
                }
            }
            de.deserialize_any(ContentVisitor)
        }
    }

    impl ContractBodyView {
        fn into_value(self) -> Value {
            let mut root = serde_json::Map::new();
            for (key, val) in [
                ("metadata", self.metadata),
                ("extra_body", self.extra_body),
                ("user", self.user),
                ("prompt_cache_key", self.prompt_cache_key),
                ("prompt_cache_retention", self.prompt_cache_retention),
                ("store", self.store),
                ("cache_control", self.cache_control),
                ("system", self.system),
                ("perence_schema_hints", self.perence_schema_hints),
            ] {
                if let Some(v) = val {
                    root.insert(key.to_string(), v);
                }
            }
            let messages = self
                .messages
                .into_iter()
                .map(|m| {
                    let mut msg = serde_json::Map::new();
                    if let Some(role) = m.role {
                        msg.insert("role".to_string(), Value::String(role));
                    }
                    if let Some(cc) = m.cache_control {
                        msg.insert("cache_control".to_string(), cc);
                    }
                    match m.content {
                        ContractContentView::Absent => {}
                        ContractContentView::Text(t) => {
                            msg.insert("content".to_string(), Value::String(t));
                        }
                        ContractContentView::Parts(parts) => {
                            let parts = parts
                                .into_iter()
                                .map(|p| {
                                    let mut part = serde_json::Map::new();
                                    if let Some(kind) = p.kind {
                                        part.insert("type".to_string(), Value::String(kind));
                                    }
                                    if let Some(text) = p.text {
                                        part.insert("text".to_string(), Value::String(text));
                                    }
                                    if let Some(cc) = p.cache_control {
                                        part.insert("cache_control".to_string(), cc);
                                    }
                                    Value::Object(part)
                                })
                                .collect();
                            msg.insert("content".to_string(), Value::Array(parts));
                        }
                    }
                    Value::Object(msg)
                })
                .collect();
            root.insert("messages".to_string(), Value::Array(messages));
            Value::Object(root)
        }
    }

    /// Parses the [`RequestEnvelope`] of a `/v1/chat/completions` request from its HTTP
    /// headers and raw JSON body. The privacy policy is always present; the contract is `None`
    /// when no PERENCE tool resolves. A body that is not valid JSON is read as headers only (the
    /// chat request parser reports that error).
    pub fn parse_request_envelope_with_ext<'a, I>(
        headers: I,
        body: &[u8],
        ext: &dyn crate::extension::RequestExtension,
    ) -> RequestEnvelope
    where
        I: IntoIterator<Item = (&'a str, &'a str)>,
    {
        let view = serde_json::from_slice::<ContractBodyView>(body)
            .ok()
            .map(ContractBodyView::into_value);
        RequestEnvelope::parse_with_ext(headers, view.as_ref(), ext)
    }

    #[cfg(test)]
    pub fn parse_request_envelope<'a, I>(headers: I, body: &[u8]) -> RequestEnvelope
    where
        I: IntoIterator<Item = (&'a str, &'a str)>,
    {
        parse_request_envelope_with_ext(headers, body, &crate::extension::DefaultRequestExtension)
    }

    /// What the server lets one request do with caches, and the contract the engine sees.
    ///
    /// The engine only knows ZDR and TTL through [`RequestContract`] and treats a missing
    /// contract as "retain under the default TTL", so whenever the privacy policy restricts the
    /// cache a contract is synthesised even when no PERENCE tool resolved.
    #[derive(Debug, Clone)]
    pub struct EngineAdmission {
        pub contract: Option<RequestContract>,
        /// The request may be served from cached prefixes and vision embeddings.
        pub cache_read: bool,
        /// The request may leave prefixes and vision embeddings behind.
        pub cache_write: bool,
        /// Scheduled in the interactive lane ahead of background work.
        pub interactive: bool,
        /// `x-perence-priority` the request named, kept for the slot scheduler independently of
        /// whether a contract is synthesised.
        pub priority: Option<RequestPriority>,
        /// `x-perence-cache-key`, kept only when the request may read caches: L2 checkpoints of
        /// the run are then sealed under it in the blind cache instead of stored in plaintext.
        pub cache_key: Option<BlindCacheKey>,
        /// `x-perence-cache-turn`.
        pub cache_turn: Option<u64>,
        /// `x-perence-final-turn: true`: the blind run is closed once this request finishes.
        pub final_turn: bool,
        /// Optional `x-perence-tenant-id` header preserved for generic non-contract requests so
        /// automatic static-prefix caching stays isolated per tenant.
        pub generic_tenant: Option<String>,
        /// `x-perence-run-id` preserved for generic non-contract requests, so what they cache is
        /// claimed by their run and `DELETE /v1/cache/run/{id}` releases it.
        pub generic_run: Option<String>,
        /// Deletion generation stamped at admission for every live run (both contracted and
        /// contract-less generic runs), so mid-request deletes fence every store uniformly.
        pub run_generation: qwen4_cache::RunGeneration,
        /// The privacy policy's cache lifetime, so a request without a contract keeps the TTL
        /// it asked for instead of the global maximum.
        privacy_ttl_secs: u64,
    }

    impl EngineAdmission {
        /// `run_deleted(tenant, run_id)` reports runs deleted through
        /// `DELETE /v1/cache/run/{run_id}`; those are served as ZDR so nothing cached for the run
        /// is read again. `headers` supply the tenant of a synthesised contract.
        #[cfg(test)]
        pub fn new<'a, I>(
            envelope: RequestEnvelope,
            headers: I,
            run_deleted: impl FnOnce(&str, &str) -> bool,
        ) -> Self
        where
            I: IntoIterator<Item = (&'a str, &'a str)>,
        {
            Self::new_with_ext(
                envelope,
                headers,
                &crate::extension::DefaultRequestExtension,
                |tenant, run_id| {
                    if run_deleted(tenant, run_id) {
                        RunAdmission::Deleted
                    } else {
                        RunAdmission::Live(qwen4_cache::RunGeneration::default())
                    }
                },
            )
        }

        /// `admit_run(tenant, run_id)` asks the [`qwen4_cache::RunDeletionFence`] about the run:
        /// a run deleted through `DELETE /v1/cache/run/{run_id}` is served as ZDR so nothing
        /// cached for it is read again, and a live run's ticket rides on the contract so nothing
        /// this request caches is committed after a later deletion.
        pub fn new_with_ext<'a, I>(
            envelope: RequestEnvelope,
            headers: I,
            ext: &dyn crate::extension::RequestExtension,
            admit_run: impl FnOnce(&str, &str) -> RunAdmission,
        ) -> Self
        where
            I: IntoIterator<Item = (&'a str, &'a str)>,
        {
            let RequestEnvelope { privacy, contract } = envelope;
            // Canonical priority resolved once at ingress so `PriorityLanes`, synthesized
            // contracts, and `concurrent_job_priority` never disagree: an explicit contract or
            // `x-perence-priority` header wins; absent both, default to `Interactive`.
            let canonical_priority = contract
                .as_ref()
                .map(|c| c.priority)
                .or(privacy.priority)
                .unwrap_or(RequestPriority::Interactive);
            let interactive = canonical_priority == RequestPriority::Interactive;
            let header_pairs: Vec<(&str, &str)> = headers.into_iter().collect();
            let hdr_tenant = header_pairs
                .iter()
                .rev()
                .find(|(k, _)| crate::tool_routing::header_matches_suffix(k, "tenant-id", ext))
                .map(|(_, v)| v.trim().to_string())
                .filter(|v| !v.is_empty());
            let hdr_run = header_pairs
                .iter()
                .rev()
                .find(|(k, _)| crate::tool_routing::header_matches_suffix(k, "run-id", ext))
                .map(|(_, v)| v.trim().to_string())
                .filter(|v| !v.is_empty());
            let eff_tenant = contract
                .as_ref()
                .and_then(|c| c.tenant_id.as_deref())
                .or(hdr_tenant.as_deref());
            let eff_run = contract
                .as_ref()
                .and_then(|c| c.run_id.as_deref())
                .or(hdr_run.as_deref());
            let run_admission = match (eff_tenant, eff_run) {
                (Some(t), Some(r)) => admit_run(t, r),
                _ => {
                    // Stamp a live generation >= fence.floor so generic L2 checkpoints are never
                    // permanently rejected (`SkippedDeletedRun`) after an unrelated run deletion
                    // tombstone expires and advances `RunDeletionFence::floor`.
                    let generation = match admit_run("__generic__", "__generic_turns__") {
                        RunAdmission::Live(g) => g,
                        RunAdmission::Deleted => qwen4_cache::RunGeneration::default(),
                    };
                    RunAdmission::Live(generation)
                }
            };
            let deleted = run_admission == RunAdmission::Deleted;
            let cache_read = privacy.allows_cache_read() && !deleted;
            let cache_write = cache_read && privacy.allows_cache_write();
            let cache_turn = privacy.cache_turn.map(u64::from);
            let final_turn = privacy.final_turn;
            let cache_key = if cache_read { privacy.cache_key } else { None };
            let generic_tenant = hdr_tenant.clone();
            let generic_run = hdr_run.clone();
            let contract = if cache_write {
                match contract {
                    Some(mut c) => {
                        c.cache_ttl_secs = c.cache_ttl_secs.min(privacy.cache_ttl_secs);
                        Some(c)
                    }
                    None if cache_key.is_some()
                        && hdr_tenant.is_some()
                        && hdr_run.is_some() => {
                        Some(RequestContract {
                            tool: ToolId::new("generic"),
                            release: "1".to_string(),
                            run_id: hdr_run,
                            tenant_id: hdr_tenant,
                            priority: canonical_priority,
                            zdr: false,
                            cache_ttl_secs: privacy.cache_ttl_secs,
                            schema_hints: None,
                            run_generation: qwen4_cache::RunGeneration::default(),
                        })
                    }
                    None => None,
                }
            } else {
                let mut c = contract.unwrap_or_else(|| RequestContract {
                    tool: ToolId::new("generic"),
                    release: "1".to_string(),
                    run_id: hdr_run,
                    tenant_id: hdr_tenant,
                    // Preserve the canonical priority resolved at ingress.
                    priority: canonical_priority,
                    zdr: false,
                    cache_ttl_secs: 0,
                    schema_hints: None,
                    run_generation: qwen4_cache::RunGeneration::default(),
                });
                c.zdr = !cache_read;
                c.cache_ttl_secs = 0;
                Some(c)
            };
            let run_generation = match run_admission {
                RunAdmission::Live(generation) => generation,
                RunAdmission::Deleted => qwen4_cache::RunGeneration::default(),
            };
            let contract = contract.map(|mut c| {
                c.run_generation = run_generation;
                c
            });
            Self {
                contract,
                cache_read,
                cache_write,
                interactive,
                priority: Some(canonical_priority),
                cache_key,
                cache_turn,
                final_turn,
                generic_tenant,
                generic_run,
                run_generation,
                privacy_ttl_secs: privacy.cache_ttl_secs,
            }
        }

        pub fn tenant_id(&self) -> Option<&str> {
            self.contract
                .as_ref()
                .and_then(|c| c.tenant_id.as_deref())
                .or(self.generic_tenant.as_deref())
        }

        pub fn run_id(&self) -> Option<&str> {
            self.contract
                .as_ref()
                .and_then(|c| c.run_id.as_deref())
                .or(self.generic_run.as_deref())
        }

        /// How long anything this request caches lives (`None` when it may not cache): the
        /// contract's TTL, or the privacy policy's for a request without one.
        pub fn cache_ttl(&self) -> Option<std::time::Duration> {
            let secs = self
                .contract
                .as_ref()
                .map_or(self.privacy_ttl_secs, |c| c.cache_ttl_secs);
            (self.cache_write && secs > 0).then(|| std::time::Duration::from_secs(secs))
        }
    }

    fn resolve_schema_ref<'a>(root: &'a Value, ref_str: &str) -> Option<&'a Value> {
        let ptr = ref_str.strip_prefix('#')?;
        if ptr.is_empty() {
            return Some(root);
        }
        let mut cur = root;
        for seg in ptr.split('/').skip(1) {
            let unescaped = seg.replace("~1", "/").replace("~0", "~");
            cur = cur.get(&unescaped)?;
        }
        Some(cur)
    }

    /// Renders a minimal 1-line JSON shape skeleton from a JSON Schema node so models immediately
    /// see nested object and array shapes, `$ref`/`$defs`, multi-value enums, and nullable unions
    /// without mistaking nested objects for plain strings. Pure generic JSON Schema recursion.
    fn json_schema_skeleton(root: &Value, schema: &Value, depth: usize) -> Value {
        if depth >= 8 {
            return Value::String("...".to_string());
        }
        if let Some(ref_str) = schema.get("$ref").and_then(Value::as_str)
            && let Some(target) = resolve_schema_ref(root, ref_str)
        {
            return json_schema_skeleton(root, target, depth + 1);
        }
        if let Some(c) = schema.get("const") {
            return c.clone();
        }
        if let Some(arr) = schema.get("enum").and_then(Value::as_array)
            && !arr.is_empty()
        {
            if arr.len() == 1 {
                return arr[0].clone();
            }
            if arr.iter().all(Value::is_string) && arr.len() <= 6 {
                let choices: Vec<&str> = arr.iter().filter_map(Value::as_str).collect();
                return Value::String(format!("<{}>", choices.join("|")));
            }
            return arr[0].clone();
        }
        if let Some(types) = schema.get("type").and_then(Value::as_array) {
            let non_null: Vec<&str> = types
                .iter()
                .filter_map(Value::as_str)
                .filter(|&t| t != "null")
                .collect();
            let nullable = types.iter().any(|v| v.as_str() == Some("null"));
            if let Some(&primary) = non_null.first() {
                if nullable && non_null.len() == 1 {
                    return match primary {
                        "string" => Value::String("<string|null>".to_string()),
                        "integer" => Value::String("<integer|null>".to_string()),
                        "number" => Value::String("<number|null>".to_string()),
                        "boolean" => Value::String("<boolean|null>".to_string()),
                        _ => json_schema_skeleton_typed(root, schema, primary, depth),
                    };
                }
                return json_schema_skeleton_typed(root, schema, primary, depth);
            }
            return Value::Null;
        }
        let ty = schema.get("type").and_then(Value::as_str).or_else(|| {
            if schema.get("properties").is_some() || schema.get("required").is_some() {
                Some("object")
            } else if schema.get("items").is_some() {
                Some("array")
            } else {
                None
            }
        });
        match ty {
            Some(t) => json_schema_skeleton_typed(root, schema, t, depth),
            None => {
                for key in ["anyOf", "oneOf"] {
                    if let Some(branches) = schema.get(key).and_then(Value::as_array)
                        && let Some(branch) = branches
                            .iter()
                            .find(|b| b.get("type").and_then(Value::as_str) != Some("null"))
                    {
                        return json_schema_skeleton(root, branch, depth + 1);
                    }
                }
                Value::String("<value>".to_string())
            }
        }
    }

    fn json_schema_skeleton_typed(root: &Value, schema: &Value, ty: &str, depth: usize) -> Value {
        match ty {
            "object" => {
                let mut map = serde_json::Map::new();
                if let Some(props) = schema.get("properties").and_then(Value::as_object) {
                    for (k, v) in props {
                        map.insert(k.clone(), json_schema_skeleton(root, v, depth + 1));
                    }
                } else if let Some(req) = schema.get("required").and_then(Value::as_array) {
                    for k in req.iter().filter_map(Value::as_str) {
                        map.insert(k.to_string(), Value::String("<value>".to_string()));
                    }
                }
                Value::Object(map)
            }
            "array" => {
                let elem = schema
                    .get("items")
                    .map(|item| json_schema_skeleton(root, item, depth + 1));
                Value::Array(elem.into_iter().collect())
            }
            "string" => Value::String("<string>".to_string()),
            "integer" => serde_json::json!(0),
            "number" => serde_json::json!(0.0),
            "boolean" => Value::Bool(true),
            "null" => Value::Null,
            _ => Value::String("<value>".to_string()),
        }
    }

    /// Extracts and compiles a hard-enforcement [`crate::json_grammar::SchemaNode`] from an
    /// OpenAI `response_format` object (`json_schema` or `json_object`).
    pub fn extract_response_format_schema(
        response_format: Option<&Value>,
    ) -> Option<std::sync::Arc<crate::json_grammar::SchemaNode>> {
        static CACHE: std::sync::OnceLock<std::sync::Mutex<crate::json_grammar::JsonGrammarCache>> =
            std::sync::OnceLock::new();
        let rf = response_format?;
        match rf.get("type").and_then(Value::as_str)? {
            "json_schema" => {
                let schema = rf.get("json_schema").and_then(|js| js.get("schema"))?;
                let cache = CACHE.get_or_init(|| {
                    std::sync::Mutex::new(crate::json_grammar::JsonGrammarCache::default())
                });
                let compiled = match cache.lock() {
                    Ok(mut guard) => guard.get_or_compile(schema),
                    Err(poisoned) => poisoned.into_inner().get_or_compile(schema),
                };
                Some(compiled)
            }
            "json_object" => Some(std::sync::Arc::new(
                crate::json_grammar::SchemaNode::Object(std::sync::Arc::new(
                    crate::json_grammar::ObjectSpec {
                        properties: std::collections::BTreeMap::new(),
                        ordered_keys: Vec::new(),
                        required: Vec::new(),
                        additional_properties: Some(crate::json_grammar::SchemaNode::Any),
                    },
                )),
            )),
            _ => None,
        }
    }

    /// Appends a compact JSON-schema directive carrying `response_format.json_schema.schema` to
    /// the last `user` message when a request asks for strict JSON-schema output (e.g. Summary
    /// Pack `structured_summary`). Qwen4's chat template downweights a trailing `system` turn
    /// after `user`, so the directive rides on the user turn instead; every earlier message stays
    /// byte-identical, keeping L1 `.q4state` and L2 prefixes intact. A `user` message is pushed
    /// only when none exists.
    pub fn append_json_schema_instruction(
        messages: &mut Vec<crate::qwen4_chat::ChatMessage>,
        response_format: Option<&Value>,
    ) {
        use crate::qwen4_chat::{ChatMessage, ContentPart, MessageContent};
        let Some(rf) = response_format else {
            return;
        };
        if rf.get("type").and_then(Value::as_str) != Some("json_schema") {
            return;
        }
        let Some(schema) = rf.get("json_schema").and_then(|js| js.get("schema")) else {
            return;
        };
        let Ok(compact) = serde_json::to_string(schema) else {
            return;
        };
        let skeleton_line = if schema.get("properties").is_some() || schema.get("$ref").is_some() {
            serde_json::to_string(&json_schema_skeleton(schema, schema, 0))
                .ok()
                .map(|skel| format!("Required JSON shape: {skel}\n"))
                .unwrap_or_default()
        } else {
            String::new()
        };
        let directive = format!(
            "Respond ONLY with a single raw JSON object that strictly validates against this JSON Schema (exact property names, nested object shapes, and required fields; no markdown fences or extra text):\n{skeleton_line}{compact}"
        );
        let Some(user) = messages.iter_mut().rev().find(|m| m.role == "user") else {
            messages.push(ChatMessage {
                role: "user".to_string(),
                content: Some(MessageContent::Text(directive)),
                reasoning_content: None,
                reasoning: None,
                tool_calls: None,
                tool_call_id: None,
                id: None,
                name: None,
            });
            return;
        };
        match user.content.as_mut() {
            Some(MessageContent::Text(text)) => {
                text.push_str("\n\n");
                text.push_str(&directive);
            }
            Some(MessageContent::Parts(parts)) => {
                let last_text = parts.iter_mut().rev().find_map(|p| match p {
                    ContentPart::Text { text } => Some(text),
                    _ => None,
                });
                match last_text {
                    Some(text) => {
                        text.push_str("\n\n");
                        text.push_str(&directive);
                    }
                    None => parts.push(ContentPart::Text { text: directive }),
                }
            }
            None => user.content = Some(MessageContent::Text(directive)),
        }
    }

    /// `x-perence-thinking-budget`: a hard thinking-token cap, `0` meaning unbounded.
    pub fn parse_thinking_budget_header_with_ext<'a, I>(
        headers: I,
        ext: &dyn crate::extension::RequestExtension,
    ) -> Result<Option<usize>, String>
    where
        I: IntoIterator<Item = (&'a str, &'a str)>,
    {
        headers
            .into_iter()
            .filter(|(k, _)| {
                crate::tool_routing::header_matches_suffix(k, "thinking-budget", ext)
            })
            .map(|(_, v)| v.trim().to_string())
            .filter(|v| !v.is_empty())
            .last()
            .map(|raw| {
                raw.parse::<usize>().map_err(|_| {
                    format!("x-perence-thinking-budget must be a non-negative integer, got {raw:?}")
                })
            })
            .transpose()
    }

    #[cfg(test)]
    pub fn parse_thinking_budget_header<'a, I>(headers: I) -> Result<Option<usize>, String>
    where
        I: IntoIterator<Item = (&'a str, &'a str)>,
    {
        parse_thinking_budget_header_with_ext(headers, &crate::extension::DefaultRequestExtension)
    }

    /// The thinking budget a request runs under: the body's `thinking_budget`, else the
    /// `x-perence-thinking-budget` header, else `effort`'s default. An explicit cap of `0` is
    /// unbounded; with thinking off there is no budget.
    pub fn resolve_thinking_budget(
        effort: ReasoningEffort,
        body_budget: Option<usize>,
        header_budget: Option<usize>,
    ) -> Option<ThinkingBudget> {
        if !effort.is_thinking_enabled() {
            return None;
        }
        match body_budget.or(header_budget) {
            Some(hard) => ThinkingBudget::from_hard_cap(hard),
            None => effort.default_thinking_budget(),
        }
    }

    /// Clamps an effort-default thinking budget for strict JSON Schema requests under small
    /// `max_tokens` caps (when no explicit `thinking_budget` body/header override was passed),
    /// reserving at least `62.5%` of `max_tokens` for the JSON payload so the model closes
    /// `</think>` in time to produce a complete, schema-valid JSON document instead of truncating
    /// with `finish_reason="length"`.
    pub fn clamp_default_thinking_budget_for_json_schema(
        budget: Option<ThinkingBudget>,
        max_tokens: usize,
        has_json_schema: bool,
        has_explicit_budget_override: bool,
    ) -> Option<ThinkingBudget> {
        if !has_json_schema || has_explicit_budget_override {
            return budget;
        }
        let b = budget?;
        if max_tokens < 128 {
            return Some(b);
        }
        let max_think_hard = (max_tokens * 3 / 8).max(32);
        if b.hard_tokens <= max_think_hard {
            return Some(b);
        }
        ThinkingBudget::from_hard_cap(max_think_hard)
    }

    /// Clamps an effort-default thinking budget for structured outputs (strict JSON Schema OR tool
    /// calling) under small `max_tokens` caps when no explicit `thinking_budget` override was
    /// passed, reserving at least `62.5%` of `max_tokens` so `</think>` closes in time for the
    /// complete JSON payload or `<tool_call>` block.
    pub fn clamp_default_thinking_budget_for_structured_output(
        budget: Option<ThinkingBudget>,
        max_tokens: usize,
        has_json_schema: bool,
        has_tools: bool,
        has_explicit_budget_override: bool,
    ) -> Option<ThinkingBudget> {
        clamp_default_thinking_budget_for_json_schema(
            budget,
            max_tokens,
            has_json_schema || has_tools,
            has_explicit_budget_override,
        )
    }

    /// Headroom-aware default thinking budget clamping for both structured and prose requests:
    /// - Explicit user `thinking_budget` overrides are never modified.
    /// - Structured outputs (`json_schema` / `tools`) reserve `62.5%` of `max_tokens`.
    /// - Prose requests with `max_tokens <= 1024` (and `>= 128`) reserve at least `45%` of
    ///   `max_tokens` for the final answer so default reasoning budgets never truncate answers
    ///   with `finish_reason="length"` (e.g. `H1 Warm/Cold 8K`).
    pub fn clamp_default_thinking_budget_for_request(
        budget: Option<ThinkingBudget>,
        max_tokens: usize,
        has_json_schema: bool,
        has_tools: bool,
        has_explicit_budget_override: bool,
    ) -> Option<ThinkingBudget> {
        if has_explicit_budget_override {
            return budget;
        }
        if has_json_schema || has_tools {
            return clamp_default_thinking_budget_for_structured_output(
                budget,
                max_tokens,
                has_json_schema,
                has_tools,
                false,
            );
        }
        let b = budget?;
        if !(128..=1024).contains(&max_tokens) {
            return Some(b);
        }
        let max_think_hard = (max_tokens * 55 / 100).max(64);
        if b.hard_tokens <= max_think_hard {
            return Some(b);
        }
        ThinkingBudget::from_hard_cap(max_think_hard)
    }

    /// Returns `true` when `req_path` (with optional query string) targets a WebSocket upgrade
    /// endpoint (`/v1/ws`, `/v1/ws/prefill`, `/v1/ws/session`, or OpenAI `/v1/realtime`).
    pub fn is_ws_upgrade_path(req_path: &str) -> bool {
        let path = req_path.split('?').next().unwrap_or(req_path);
        matches!(
            path,
            "/v1/ws/prefill" | "/v1/ws" | "/v1/ws/session" | "/v1/realtime"
        )
    }

    /// A cached image's `(grid_t, grid_h, grid_w)` patch grid.
    pub type VisionGrid = (usize, usize, usize);

    struct VisionIndexEntry {
        grid: VisionGrid,
        run_id: Option<String>,
        expires_at: std::time::Instant,
    }

    /// Hard entry cap on [`VisionHashIndex`] so long-running servers cannot grow unboundedly.
    pub const MAX_VISION_HASH_INDEX_ENTRIES: usize = 16_384;

    /// Which raw-image SHA-256s each tenant scope has in the engine's L3 vision cache, with
    /// their patch grids, so the HTTP task answers the vision-cache probe itself instead of
    /// queueing a job behind a running GPU batch. Filled after a successful prewarm or a
    /// photo-bearing turn that may cache; a miss here is always safe (raw bytes are decoded and
    /// the engine still finds its own L3 entry, hash-only refs get `409`).
    pub struct VisionHashIndex {
        unscoped: std::collections::HashMap<[u8; 32], VisionIndexEntry>,
        scoped: std::collections::HashMap<String, std::collections::HashMap<[u8; 32], VisionIndexEntry>>,
        max_entries: usize,
    }

    impl Default for VisionHashIndex {
        fn default() -> Self {
            Self::with_capacity(MAX_VISION_HASH_INDEX_ENTRIES)
        }
    }

    impl VisionHashIndex {
        pub fn with_capacity(max_entries: usize) -> Self {
            Self {
                unscoped: std::collections::HashMap::new(),
                scoped: std::collections::HashMap::new(),
                max_entries: max_entries.max(1),
            }
        }

        fn total_entries(&self) -> usize {
            self.unscoped.len()
                + self
                    .scoped
                    .values()
                    .map(std::collections::HashMap::len)
                    .sum::<usize>()
        }

        fn contains_key(&self, tenant: Option<&str>, sha256: &[u8; 32]) -> bool {
            match tenant {
                Some(t) => self.scoped.get(t).is_some_and(|b| b.contains_key(sha256)),
                None => self.unscoped.contains_key(sha256),
            }
        }

        fn evict_oldest_entry(&mut self) -> bool {
            let mut oldest: Option<(Option<String>, [u8; 32], std::time::Instant)> = None;
            for (sha, entry) in &self.unscoped {
                if oldest.as_ref().is_none_or(|o| entry.expires_at < o.2) {
                    oldest = Some((None, *sha, entry.expires_at));
                }
            }
            for (tenant, bucket) in &self.scoped {
                for (sha, entry) in bucket {
                    if oldest.as_ref().is_none_or(|o| entry.expires_at < o.2) {
                        oldest = Some((Some(tenant.clone()), *sha, entry.expires_at));
                    }
                }
            }
            let Some((tenant, sha, _)) = oldest else {
                return false;
            };
            self.remove(tenant.as_deref(), &sha);
            true
        }

        #[cfg(test)]
        pub fn len(&self) -> usize {
            self.total_entries()
        }

        #[cfg(test)]
        pub fn is_empty(&self) -> bool {
            self.total_entries() == 0
        }

        pub fn insert(
            &mut self,
            tenant: Option<&str>,
            sha256: [u8; 32],
            grid: VisionGrid,
            run_id: Option<&str>,
            expires_at: std::time::Instant,
        ) {
            if !self.contains_key(tenant, &sha256) && self.total_entries() >= self.max_entries {
                let now = std::time::Instant::now();
                self.prune_expired(now);
                while self.total_entries() >= self.max_entries {
                    if !self.evict_oldest_entry() {
                        break;
                    }
                }
            }
            let entry = VisionIndexEntry {
                grid,
                run_id: run_id.map(str::to_string),
                expires_at,
            };
            match tenant {
                Some(t) => {
                    if let Some(bucket) = self.scoped.get_mut(t) {
                        bucket.insert(sha256, entry);
                    } else {
                        let mut bucket = std::collections::HashMap::new();
                        bucket.insert(sha256, entry);
                        self.scoped.insert(t.to_string(), bucket);
                    }
                }
                None => {
                    self.unscoped.insert(sha256, entry);
                }
            }
        }

        pub fn lookup(
            &self,
            tenant: Option<&str>,
            sha256: &[u8; 32],
            now: std::time::Instant,
        ) -> Option<VisionGrid> {
            let entry = match tenant {
                Some(t) => self.scoped.get(t)?.get(sha256)?,
                None => self.unscoped.get(sha256)?,
            };
            (entry.expires_at > now).then_some(entry.grid)
        }

        /// Drops expired entries; returns how many.
        pub fn prune_expired(&mut self, now: std::time::Instant) -> usize {
            let mut dropped = 0usize;
            let before_unscoped = self.unscoped.len();
            self.unscoped.retain(|_, e| e.expires_at > now);
            dropped += before_unscoped - self.unscoped.len();
            self.scoped.retain(|_, bucket| {
                let before = bucket.len();
                bucket.retain(|_, e| e.expires_at > now);
                dropped += before - bucket.len();
                !bucket.is_empty()
            });
            dropped
        }

        /// Drops the entry of `sha256` in `tenant`'s scope (one whose embedding is gone).
        fn remove(&mut self, tenant: Option<&str>, sha256: &[u8; 32]) {
            match tenant {
                Some(t) => {
                    if let Some(bucket) = self.scoped.get_mut(t) {
                        bucket.remove(sha256);
                        if bucket.is_empty() {
                            self.scoped.remove(t);
                        }
                    }
                }
                None => {
                    self.unscoped.remove(sha256);
                }
            }
        }

        /// Drops every entry `run_id` of `tenant` cached; returns how many.
        pub fn remove_run(&mut self, tenant: &str, run_id: &str) -> usize {
            let Some(bucket) = self.scoped.get_mut(tenant) else {
                return 0;
            };
            let before = bucket.len();
            bucket.retain(|_, e| e.run_id.as_deref() != Some(run_id));
            let dropped = before - bucket.len();
            if bucket.is_empty() {
                self.scoped.remove(tenant);
            }
            dropped
        }
    }

    /// Cached grid per image (`None` = decode it), or the `perence-sha256:` references the client
    /// must resend as bytes. Without `cache_read` the index is never consulted, so every hash
    /// reference is sent back.
    pub fn probe_vision_index(
        index: &VisionHashIndex,
        tenant: Option<&str>,
        inputs: &[VisionImageInput],
        cache_read: bool,
        now: std::time::Instant,
    ) -> Result<Vec<Option<VisionGrid>>, Vec<[u8; 32]>> {
        let cached: Vec<Option<VisionGrid>> = inputs
            .iter()
            .map(|input| {
                cache_read
                    .then(|| index.lookup(tenant, &input.sha256(), now))
                    .flatten()
            })
            .collect();
        let hit_flags: Vec<bool> = cached.iter().map(Option::is_some).collect();
        let missing = missing_hash_refs(inputs, &hit_flags);
        if missing.is_empty() {
            Ok(cached)
        } else {
            Err(missing)
        }
    }

    /// A durable hold on each indexed image's host embedding, so the request may send that image
    /// as a zero-pixel placeholder: `Some(embedding)` for an index hit whose embedding the host
    /// store still holds in `tenant`'s scope, `None` for an image to decode from its bytes (an
    /// index miss, or a stale hit whose embedding was evicted; its index entry is dropped). A
    /// `perence-sha256:` reference without a live embedding is returned in `Err` for a `409`.
    pub fn claim_vision_embeddings(
        index: &mut VisionHashIndex,
        store: &mut qwen4_cache::ttl_session_cache::VisionCacheStore,
        tenant: Option<&str>,
        inputs: &[VisionImageInput],
        cache_read: bool,
        now: std::time::Instant,
        wall_now: std::time::SystemTime,
    ) -> Result<Vec<Option<VisionClaim>>, Vec<[u8; 32]>> {
        let grids = probe_vision_index(index, tenant, inputs, cache_read, now)?;
        let claims: Vec<Option<VisionClaim>> = grids
            .iter()
            .zip(inputs)
            .map(|(grid, input)| {
                let sha = input.sha256();
                grid.and_then(|_| {
                    let claim = store
                        .lookup_by_hash(&crate::gpu_engine::vision_cache_key(tenant, &sha), wall_now);
                    if claim.is_none() {
                        index.remove(tenant, &sha);
                    }
                    claim
                })
            })
            .collect();
        let held: Vec<bool> = claims.iter().map(Option::is_some).collect();
        let missing = missing_hash_refs(inputs, &held);
        if missing.is_empty() {
            Ok(claims)
        } else {
            Err(missing)
        }
    }

    /// An image embedding the host store holds, claimed for the duration of one request.
    pub type VisionClaim = std::sync::Arc<qwen4_cache::ttl_session_cache::VisionEmbedding>;

    /// Builds per-image [`PreprocessedImage`]s: an image with a durable embedding claim (see
    /// [`claim_vision_embeddings`]), whether sent as bytes or as a `perence-sha256:` reference,
    /// becomes a zero-pixel placeholder sized from the claimed embedding; every other image runs
    /// the full CPU decode + resize, in parallel.
    pub fn prepare_images(
        inputs: &[VisionImageInput],
        claims: &[Option<VisionClaim>],
        max_image_pixels: u64,
    ) -> anyhow::Result<Vec<PreprocessedImage>> {
        let miss_bytes: Vec<&[u8]> = inputs
            .iter()
            .zip(claims)
            .filter_map(|(input, claim)| match input {
                VisionImageInput::Bytes { bytes, .. } if claim.is_none() => Some(bytes.as_slice()),
                _ => None,
            })
            .collect();
        let mut decoded =
            crate::qwen4_vision::preprocess_images_bytes_parallel(&miss_bytes, max_image_pixels)?
                .into_iter();
        inputs
            .iter()
            .zip(claims)
            .enumerate()
            .map(|(idx, (input, claim))| match (input, claim) {
                (_, Some(embedding)) => {
                    let [t, h, w] = embedding.grid_thw;
                    Ok(cached_image_placeholder_from_grid(
                        &input.sha256(),
                        (t as usize, h as usize, w as usize),
                    ))
                }
                (VisionImageInput::Bytes { .. }, None) => decoded
                    .next()
                    .ok_or_else(|| anyhow::anyhow!("missing decoded image {idx}")),
                (VisionImageInput::HashRef(sha), None) => Err(anyhow::anyhow!(
                    "image {idx} is an uncached perence-sha256:{} reference without bytes",
                    crate::qwen4_vision::sha256_hex(sha)
                )),
            })
            .collect()
    }

    /// Spliced prompt tokens, 3D mRoPE positions, decoded images, and hash refs produced for a
    /// WebSocket `commit` frame that carries attached images.
    pub struct WsCommitVisionSpliced {
        pub prompt_tokens: Vec<i32>,
        pub pos_t: Vec<i32>,
        pub pos_h: Vec<i32>,
        pub pos_w: Vec<i32>,
        pub images: Vec<PreprocessedImage>,
        pub image_hashes: Vec<VisionImageInput>,
        pub fresh_grids: Vec<([u8; 32], VisionGrid)>,
    }

    /// Resolves WebSocket attached image URLs / `perence-sha256:` references to raw bytes + SHA-256
    /// without decoding pixels yet.
    pub fn resolve_image_urls_for_ws<'a>(
        urls: impl Iterator<Item = &'a str>,
        policy: &crate::qwen4_vision::VisionUrlPolicy,
        ext: &dyn crate::extension::RequestExtension,
    ) -> anyhow::Result<Vec<VisionImageInput>> {
        use anyhow::Context as _;
        let aliases = ext.vision_hash_prefix_aliases();
        urls.enumerate()
            .map(|(idx, url)| {
                crate::qwen4_vision::resolve_image_input_with_aliases(url, policy, aliases)
                    .with_context(|| format!("failed to load WS image {idx} URL"))
            })
            .collect()
    }

    /// Decodes uncached attached WebSocket images, expands `<|image_pad|>` markers inside
    /// `prompt_tokens` to match each image's `(T, H, W)` grid, checks `max_seq_len`, and computes
    /// 3D mRoPE `(pos_t, pos_h, pos_w)` coordinates.
    pub fn splice_ws_commit_images(
        prompt_tokens: Vec<i32>,
        inputs: &[VisionImageInput],
        claims: &[Option<VisionClaim>],
        max_image_pixels: u64,
        max_seq_len: usize,
    ) -> anyhow::Result<WsCommitVisionSpliced> {
        let images = prepare_images(inputs, claims, max_image_pixels)?;
        let grids: Vec<(usize, usize, usize)> = images.iter().map(|im| im.grid_thw).collect();
        let prompt_tokens = if grids.is_empty() {
            prompt_tokens
        } else {
            crate::qwen4_chat::expand_image_pad_tokens(
                &prompt_tokens,
                &grids,
                crate::qwen4_tokenizer::IMAGE_PAD_ID,
                2,
            )
            .map_err(|e| anyhow::anyhow!(e))?
        };
        if prompt_tokens.len() >= max_seq_len {
            anyhow::bail!(
                "commit prompt length {} reaches or exceeds max_seq_len {}",
                prompt_tokens.len(),
                max_seq_len
            );
        }
        let (pos_t, pos_h, pos_w) = crate::qwen4_chat::compute_mrope_positions(
            &prompt_tokens,
            &grids,
            crate::qwen4_tokenizer::IMAGE_PAD_ID,
            2,
        );
        let image_hashes: Vec<VisionImageInput> = inputs
            .iter()
            .map(|v| VisionImageInput::HashRef(v.sha256()))
            .collect();
        let fresh_grids: Vec<([u8; 32], VisionGrid)> = inputs
            .iter()
            .zip(&grids)
            .zip(claims)
            .filter(|(_, claim)| claim.is_none())
            .map(|((v, grid), _)| (v.sha256(), *grid))
            .collect();
        Ok(WsCommitVisionSpliced {
            prompt_tokens,
            pos_t,
            pos_h,
            pos_w,
            images,
            image_hashes,
            fresh_grids,
        })
    }

    /// The cache side of `DELETE /v1/cache/run/{run_id}`: advances the run's deletion fence (every
    /// later request of it is ZDR, and nothing admitted earlier commits again), drops its
    /// vision-index entries and host image claims, queues its device image claims and automatic
    /// prefix pins for the GPU worker, shreds its blind erase secrets and evicts its plaintext L2
    /// checkpoints (on a background thread when the store is busy). Returns the deletion and how
    /// many vision-index entries went.
    pub fn delete_run_caches_now(
        fence: &qwen4_cache::RunDeletionFence,
        vision_index: &std::sync::RwLock<VisionHashIndex>,
        blind: &crate::gpu_engine::EngineBlindCache,
        (sessions, run_scoped): (
            &std::sync::Arc<std::sync::Mutex<crate::gpu_engine::EngineSessionCaches>>,
            &crate::gpu_engine::RunScopedCacheHandles,
        ),
        tenant: &str,
        run_id: &str,
        now: std::time::Instant,
    ) -> (crate::gpu_engine::RunCacheDeletion, usize) {
        let deletion = crate::gpu_engine::delete_run_caches(
            fence, blind, sessions, run_scoped, tenant, run_id, now,
        );
        let dropped = vision_index
            .write()
            .expect("vision index lock")
            .remove_run(tenant, run_id);
        (deletion, dropped)
    }

    /// Records images a turn or prewarm just cached, with this request's TTL, so an entry never
    /// outlives the engine's own copy (L3 lookups do not extend an entry's lifetime). Nothing is
    /// recorded for a run deleted after the request was admitted; the check runs under the
    /// index lock, so a deletion either sees the entries to drop or this sees the deletion.
    /// Returns how many entries were recorded.
    pub fn record_fresh_vision_grids(
        vision_index: &std::sync::RwLock<VisionHashIndex>,
        fence: &qwen4_cache::RunDeletionFence,
        admission: &EngineAdmission,
        fresh: &[([u8; 32], VisionGrid)],
        now: std::time::Instant,
    ) -> usize {
        // Blind-key, final-turn, and non-writable requests must never record image hashes into
        // the plaintext VisionHashIndex.
        if admission.cache_key.is_some() || admission.final_turn || !admission.cache_write {
            return 0;
        }
        let Some(ttl) = admission.cache_ttl().filter(|_| !fresh.is_empty()) else {
            return 0;
        };
        let mut index = vision_index.write().expect("vision index lock");
        if let (Some(tenant), Some(run_id)) = (admission.tenant_id(), admission.run_id())
            && !fence.admits(tenant, run_id, admission.run_generation)
        {
            return 0;
        }
        for (sha, grid) in fresh {
            index.insert(
                admission.tenant_id(),
                *sha,
                *grid,
                admission.run_id(),
                now + ttl,
            );
        }
        fresh.len()
    }

    /// `None` unless `raw_path` is `/v1/cache/run/{run_id}`; otherwise the percent-decoded run
    /// id, or why it is invalid (empty, a raw `/`, bad `%XX`, or not UTF-8).
    pub fn parse_cache_run_path(raw_path: &str) -> Option<Result<String, &'static str>> {
        let path = raw_path.split('?').next().unwrap_or(raw_path);
        let encoded = path.strip_prefix("/v1/cache/run/")?;
        if encoded.is_empty() {
            return Some(Err("run id must not be empty"));
        }
        if encoded.contains('/') {
            return Some(Err("run id must be a single percent-encoded path segment"));
        }
        let raw = encoded.as_bytes();
        let mut decoded = Vec::with_capacity(raw.len());
        let mut i = 0;
        while i < raw.len() {
            if raw[i] == b'%' {
                let byte = raw
                    .get(i + 1..i + 3)
                    .and_then(|hex| std::str::from_utf8(hex).ok())
                    .and_then(|hex| u8::from_str_radix(hex, 16).ok());
                let Some(byte) = byte else {
                    return Some(Err("invalid percent-encoding in run id"));
                };
                decoded.push(byte);
                i += 3;
            } else {
                decoded.push(raw[i]);
                i += 1;
            }
        }
        Some(String::from_utf8(decoded).map_err(|_| "run id is not valid UTF-8"))
    }

    /// Requests waiting for the GPU worker in two FIFO lanes: interactive work (a person is
    /// waiting) always leaves before background work.
    pub struct PriorityLanes<T> {
        interactive: std::collections::VecDeque<T>,
        background: std::collections::VecDeque<T>,
    }

    impl<T> Default for PriorityLanes<T> {
        fn default() -> Self {
            Self {
                interactive: std::collections::VecDeque::new(),
                background: std::collections::VecDeque::new(),
            }
        }
    }

    impl<T> PriorityLanes<T> {
        pub fn push(&mut self, item: T, interactive: bool) {
            if interactive {
                self.interactive.push_back(item);
            } else {
                self.background.push_back(item);
            }
        }

        /// Removes the first item `admit` accepts, interactive lane first. Items `cancelled`
        /// reports (their client already left) are dropped without ever being returned.
        pub fn pop_next(
            &mut self,
            cancelled: impl Fn(&T) -> bool,
            admit: impl Fn(&T) -> bool,
        ) -> Option<T> {
            for lane in [&mut self.interactive, &mut self.background] {
                lane.retain(|item| !cancelled(item));
                if let Some(pos) = lane.iter().position(&admit) {
                    return lane.remove(pos);
                }
            }
            None
        }

        /// The next item for the worker to run once no batch is active: the first control item
        /// (`is_control`) from either lane, else [`Self::pop_next`] order. Control jobs are short
        /// and a client is blocked on each, so they never wait behind queued generations.
        pub fn pop_control_first(
            &mut self,
            cancelled: impl Fn(&T) -> bool,
            is_control: impl Fn(&T) -> bool,
        ) -> Option<T> {
            self.pop_next(&cancelled, &is_control)
                .or_else(|| self.pop_next(&cancelled, |_| true))
        }

        /// Pops the first waiting control item matching `is_control` (interactive lane first),
        /// leaving queued `Generate` items untouched so inline-safe control work (`/v1/prewarm`,
        /// trace dumps) runs between decode ticks without draining active slots.
        pub fn pop_control_only(
            &mut self,
            cancelled: impl Fn(&T) -> bool,
            is_control: impl Fn(&T) -> bool,
        ) -> Option<T> {
            self.pop_next(cancelled, is_control)
        }

        /// The next non-control item to admit into a running batch, or `None` only while a
        /// drain-required control item (`is_drain_control`, such as `DebugProfile`) waits.
        /// Inline-safe control jobs (`Prewarm`, `RecentTraces`, `EcuTelemetry`) run between decode
        /// ticks via [`Self::pop_control_only`] and never halt `Generate` admissions.
        pub fn pop_batch_admission(
            &mut self,
            cancelled: impl Fn(&T) -> bool,
            is_control: impl Fn(&T) -> bool,
            is_drain_control: impl Fn(&T) -> bool,
        ) -> Option<T> {
            let drain_waiting = self
                .interactive
                .iter()
                .chain(&self.background)
                .any(|item| !cancelled(item) && is_drain_control(item));
            if drain_waiting {
                return None;
            }
            self.pop_next(cancelled, |item| !is_control(item))
        }
    }

    /// `perence-sha256:` image references the L3 vision cache does not hold. `cached[i]` is the
    /// cache probe result for `inputs[i]`; uncached raw-byte images are not missing because the
    /// server decodes them.
    pub fn missing_hash_refs(inputs: &[VisionImageInput], cached: &[bool]) -> Vec<[u8; 32]> {
        inputs
            .iter()
            .zip(cached)
            .filter_map(|(input, &hit)| match input {
                VisionImageInput::HashRef(sha) if !hit => Some(*sha),
                _ => None,
            })
            .collect()
    }

    /// `409 Conflict` telling the client which hash-only images to resend as bytes.
    pub fn format_vision_cache_miss_response(missing: &[[u8; 32]]) -> String {
        let body = serde_json::json!({
            "error": "vision_cache_miss",
            "missing_hashes": missing.iter().map(sha256_hex).collect::<Vec<_>>(),
        })
        .to_string();
        format!(
            "{}{body}",
            format_json_response_head(409, "Conflict", "", body.len())
        )
    }

    /// Status line and headers of a JSON response. Responses can carry prompt text, so no
    /// browser or proxy may keep them (`Cache-Control: no-store`).
    pub fn format_json_response_head(
        status: u16,
        reason: &str,
        extra_headers: &str,
        content_length: usize,
    ) -> String {
        format_json_response_head_keep_alive(status, reason, extra_headers, content_length, false)
    }

    pub fn format_json_response_head_keep_alive(
        status: u16,
        reason: &str,
        extra_headers: &str,
        content_length: usize,
        keep_alive: bool,
    ) -> String {
        let conn = if keep_alive {
            "Connection: keep-alive\r\nKeep-Alive: timeout=60\r\n"
        } else {
            "Connection: close\r\n"
        };
        format!(
            "HTTP/1.1 {status} {reason}\r\n\
             Content-Type: application/json\r\n\
             Content-Length: {content_length}\r\n\
             Cache-Control: no-store\r\n\
             {extra_headers}\
             {CORS_HEADERS}\
             {conn}\r\n"
        )
    }

    /// `202 Accepted` answering `DELETE /v1/cache/run/{run_id}` when the run is already
    /// fenced off and unreadable but its plaintext checkpoints are still being evicted in the
    /// background behind a running save.
    pub fn format_accepted_response() -> String {
        format!(
            "HTTP/1.1 202 Accepted\r\n\
             Content-Length: 0\r\n\
             Cache-Control: no-store\r\n\
             {CORS_HEADERS}\
             Connection: close\r\n\r\n"
        )
    }

    /// `204 No Content` answering `DELETE /v1/cache/run/{run_id}`.
    pub fn format_no_content_response() -> String {
        format!(
            "HTTP/1.1 204 No Content\r\n\
             Content-Length: 0\r\n\
             Cache-Control: no-store\r\n\
             {CORS_HEADERS}\
             Connection: close\r\n\r\n"
        )
    }

    /// OpenAI-shaped error JSON; `code` is the machine-readable reason (for example
    /// `invalid_privacy_contract`).
    pub fn error_body(message: &str, code: Option<&str>) -> String {
        let mut error = serde_json::json!({
            "message": message,
            "type": "invalid_request_error",
        });
        if let Some(code) = code {
            error["code"] = Value::String(code.to_string());
        }
        serde_json::json!({ "error": error }).to_string()
    }

    /// Builds a zero-pixel [`PreprocessedImage`] directly from a cached L3 `(t, h, w)` grid so
    /// `perence-sha256:` hash-only references can be served without re-uploading bytes.
    pub fn cached_image_placeholder_from_grid(
        sha256: &[u8; 32],
        grid_thw: (usize, usize, usize),
    ) -> PreprocessedImage {
        let (grid_t, grid_h, grid_w) = grid_thw;
        let num_patches = grid_t * grid_h * grid_w;
        let merged =
            grid_t * (grid_h / VIT_SPATIAL_MERGE_SIZE) * (grid_w / VIT_SPATIAL_MERGE_SIZE);
        let content_hash = u64::from_le_bytes([
            sha256[0], sha256[1], sha256[2], sha256[3], sha256[4], sha256[5], sha256[6], sha256[7],
        ]);
        PreprocessedImage {
            content_hash,
            grid_thw,
            num_patches,
            num_merged_tokens: merged,
            patches_f32: Vec::new(),
            rope_cos: Vec::new(),
            rope_sin: Vec::new(),
        }
    }

    /// `POST /v1/prewarm` body.
    #[derive(Debug, Clone, Default, Deserialize)]
    pub struct PrewarmRequest {
        #[serde(default)]
        pub tool: Option<String>,
        #[serde(default)]
        pub release: Option<String>,
        #[serde(default)]
        pub tenant_id: Option<String>,
        #[serde(default)]
        pub zdr: bool,
        #[serde(default)]
        pub cache_ttl_secs: Option<u64>,
        /// OpenAI-style image URLs (`data:`, file path, `https://`, `perence-sha256:`).
        #[serde(default)]
        pub images: Vec<String>,
        /// Render `messages` + `tools` into the L1 tool-prompt prefix and bake it live.
        #[serde(default)]
        pub bake_l1: bool,
        /// Leading turns (normally the system prompt) shared by the tool's chat requests.
        #[serde(default)]
        pub messages: Vec<ChatMessage>,
        #[serde(default)]
        pub tools: Option<Vec<ToolDefinition>>,
        #[serde(default)]
        pub reasoning_effort: Option<String>,
    }

    /// Renders the `bake_l1` prefix of a `POST /v1/prewarm` body into the exact token IDs a
    /// live `/v1/chat/completions` request with the same leading turns, tools and reasoning
    /// effort starts with. `None` when the body does not ask for an L1 bake.
    pub fn prepare_prewarm_bake_tokens(
        req: &PrewarmRequest,
        tok: &Qwen4Tokenizer,
    ) -> anyhow::Result<Option<Vec<i32>>> {
        if !req.bake_l1 || req.messages.is_empty() {
            return Ok(None);
        }
        let opts = ChatEncodeOptions {
            add_generation_prompt: false,
            enable_thinking: None,
            reasoning_effort: req.reasoning_effort.clone(),
            preserve_thinking: true,
            tool_choice: crate::qwen4_chat::ToolChoice::Auto,
        };
        let encoded = Qwen4ChatEncoder::encode_segments(&req.messages, req.tools.as_deref(), &opts)
            .map_err(|e| anyhow::anyhow!(e))?;
        Ok(Some(encoded.to_tokens(tok)))
    }

    impl PrewarmRequest {
        #[cfg(test)]
        pub fn envelope<'a, I>(&self, headers: I) -> RequestEnvelope
        where
            I: IntoIterator<Item = (&'a str, &'a str)>,
        {
            self.envelope_with_ext(headers, &crate::extension::DefaultRequestExtension)
        }

        /// Privacy policy and contract from the body fields, with real HTTP headers taking
        /// priority, parsed with `ext` exactly as chat and `DELETE` parse them, so deployment
        /// header aliases mean the same thing on every route.
        pub fn envelope_with_ext<'a, I>(
            &self,
            headers: I,
            ext: &dyn crate::extension::RequestExtension,
        ) -> RequestEnvelope
        where
            I: IntoIterator<Item = (&'a str, &'a str)>,
        {
            let ttl = self.cache_ttl_secs.map(|t| t.to_string());
            let mut merged: Vec<(&str, &str)> = Vec::new();
            for (name, val) in [
                ("x-perence-tool", self.tool.as_deref()),
                ("x-perence-release", self.release.as_deref()),
                ("x-perence-tenant-id", self.tenant_id.as_deref()),
                ("x-perence-cache-ttl-sec", ttl.as_deref()),
                ("x-perence-zdr", self.zdr.then_some("true")),
            ] {
                if let Some(v) = val {
                    merged.push((name, v));
                }
            }
            // The envelope parser lets the last duplicate header win.
            for (name, val) in headers {
                merged.push((name, val));
            }
            RequestEnvelope::parse_with_ext(merged, None, ext)
        }
    }

    /// Why `POST /v1/prewarm` was refused.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct PrewarmRejection {
        pub status: u16,
        pub reason: &'static str,
        pub code: &'static str,
        pub message: &'static str,
    }

    /// `QWEN4_ALLOW_LIVE_L1_BAKE`: `Some(true)` / `Some(false)` when set to a boolean, `None` when
    /// unset or unreadable (then only PERENCE production tools may bake).
    pub fn parse_allow_live_l1_bake(raw: Option<&str>) -> Option<bool> {
        match raw?.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" => Some(true),
            "0" | "false" | "no" => Some(false),
            _ => None,
        }
    }

    /// A prewarm exists to fill caches, so a request that may not touch them at all (ZDR, a
    /// rejected cache key, or a zero TTL) is refused. `x-perence-cache-write: false` or a final
    /// turn still warms the tool state; [`EngineAdmission`] then keeps any image from being
    /// stored. `bake_l1` writes a tool-prompt prefix into the shared L1 bank (and its disk files), so it
    /// is allowed only for PERENCE production tools unless `allow_live_bake` says otherwise.
    pub fn check_prewarm_privacy_with_ext(
        req: &PrewarmRequest,
        envelope: &RequestEnvelope,
        allow_live_bake: Option<bool>,
        ext: &dyn crate::extension::RequestExtension,
    ) -> Result<(), PrewarmRejection> {
        if !envelope.privacy.allows_cache_read() {
            return Err(PrewarmRejection {
                status: 400,
                reason: "Bad Request",
                code: "invalid_privacy_contract",
                message: "prewarm fills caches, which this request's privacy policy forbids \
                          (ZDR, a rejected x-perence-cache-key, or a zero cache TTL)",
            });
        }
        if req.bake_l1 {
            let tool = envelope.contract.as_ref().map(|c| &c.tool);
            let allowed = envelope.privacy.allows_cache_write()
                && tool.is_some_and(|t| {
                    allow_live_bake.unwrap_or_else(|| ext.allow_live_l1_bake_for(t.as_tool_id()))
                });
            if !allowed {
                return Err(PrewarmRejection {
                    status: 403,
                    reason: "Forbidden",
                    code: "live_l1_bake_disabled",
                    message: "bake_l1 needs cache writes allowed and a permitted tool \
                              (or a resolved tool with QWEN4_ALLOW_LIVE_L1_BAKE=1)",
                });
            }
        }
        Ok(())
    }

    #[cfg(test)]
    pub fn check_prewarm_privacy(
        req: &PrewarmRequest,
        envelope: &RequestEnvelope,
        allow_live_bake: Option<bool>,
    ) -> Result<(), PrewarmRejection> {
        check_prewarm_privacy_with_ext(
            req,
            envelope,
            allow_live_bake,
            &crate::extension::DefaultRequestExtension,
        )
    }

    /// JSON body of `POST /v1/prewarm`. `server_vision_hits` counts images the HTTP layer
    /// already found cached (and therefore never decoded or sent to the GPU worker).
    pub fn prewarm_response_json(
        stats: &PrewarmStats,
        server_vision_hits: usize,
        elapsed_ms: f64,
    ) -> Value {
        serde_json::json!({
            "l1_state_ready": stats.tool_state_ready,
            "vision_hits": server_vision_hits + stats.images_already_cached,
            "vision_encoded": stats.images_encoded,
            "elapsed_ms": elapsed_ms,
            "stats": stats,
        })
    }

    /// Time the HTTP layer spent on a request before the GPU worker started it.
    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
    pub struct HttpPrepTiming {
        /// Reading and parsing the HTTP request.
        pub recv_us: u64,
        /// Chat-template encoding.
        pub prep_template_us: u64,
        /// Image URL resolution, cache probe and decode.
        pub image_prep_us: u64,
        /// Waiting in the GPU job queue.
        pub queue_wait_us: u64,
    }

    impl HttpPrepTiming {
        pub fn to_http_phase(self) -> HttpPhase {
            HttpPhase {
                parse_ms: self.recv_us as f64 / 1000.0,
                tokenize_ms: (self.prep_template_us + self.image_prep_us) as f64 / 1000.0,
                queue_ms: self.queue_wait_us as f64 / 1000.0,
            }
        }
    }

    /// Builds the OpenAI `usage` object (plus Perence extensions) for a finished turn.
    pub fn usage_from_summary(summary: &GenerateSummary, http: HttpPhase) -> UsagePayload {
        UsagePayload {
            prompt_tokens: summary.prompt_tokens,
            completion_tokens: summary.completion_tokens,
            total_tokens: summary.prompt_tokens + summary.completion_tokens,
            prompt_tokens_details: Some(PromptTokensDetails {
                cached_tokens: summary.prefix_reused_tokens + summary.session_cache_reused_tokens,
            }),
            completion_tokens_details: Some(CompletionTokensDetails {
                reasoning_tokens: summary.reasoning_tokens,
            }),
            ttft_ms: Some(summary.ttft_ms),
            decode_tps: Some(summary.decode_tps),
            state_restore_ms: Some(summary.state_restore_ms),
            prefix_reused_tokens: Some(summary.prefix_reused_tokens),
            decode_stats: Some(summary.decode_stats.format_header_value()),
            x_perence: summary.turn_trace.as_ref().map(|t| {
                let mut s = t.summarize();
                s.http = http;
                s
            }),
        }
    }

    /// One finished turn, handed from the GPU worker to the background telemetry logger.
    #[derive(Debug, Clone)]
    pub struct TurnTelemetryRecord {
        pub request_id: String,
        pub finish_reason: &'static str,
        pub queue_wait_us: u64,
        pub summary: GenerateSummary,
    }

    /// Queues `record` for the telemetry logger without ever blocking the caller. Returns
    /// `false` when the channel is full or closed and the record was dropped.
    pub fn export_turn_telemetry(
        tx: &tokio::sync::mpsc::Sender<TurnTelemetryRecord>,
        record: TurnTelemetryRecord,
    ) -> bool {
        tx.try_send(record).is_ok()
    }

    /// Logs one finished turn; runs on the background telemetry task, never on the GPU worker.
    pub fn log_turn_telemetry(record: &TurnTelemetryRecord) {
        let s = &record.summary;
        tracing::info!(
            id = %record.request_id,
            prompt_tokens = s.prompt_tokens,
            completion_tokens = s.completion_tokens,
            reasoning_tokens = s.reasoning_tokens,
            finish_reason = record.finish_reason,
            queue_wait_us = record.queue_wait_us,
            ttft_ms = format_args!("{:.1}", s.ttft_ms),
            decode_tps = format_args!("{:.1}", s.decode_tps),
            state_restore_ms = format_args!("{:.2}", s.state_restore_ms),
            prefix_reused_tokens = s.prefix_reused_tokens,
            session_cache_reused_tokens = s.session_cache_reused_tokens,
            vision_cache_hits = s.vision_cache_hits,
            mtp_drafts = s.mtp_drafts,
            mtp_accepted = s.mtp_accepted,
            decode_stats = %s.decode_stats.format_header_value(),
            "completed generation"
        );
    }

    #[derive(Debug, Clone, Deserialize)]
    #[serde(untagged)]
    pub enum StopParam {
        Single(String),
        Multiple(Vec<String>),
    }

    impl StopParam {
        pub fn into_vec(self) -> Vec<String> {
            match self {
                StopParam::Single(s) => {
                    if s.is_empty() {
                        Vec::new()
                    } else {
                        vec![s]
                    }
                }
                StopParam::Multiple(v) => v.into_iter().filter(|s| !s.is_empty()).collect(),
            }
        }
    }

    #[derive(Debug, Clone, Default, Deserialize)]
    pub struct StreamOptions {
        #[serde(default)]
        pub include_usage: bool,
    }

    #[derive(Debug, Clone, Default, Deserialize)]
    pub struct ChatTemplateKwargs {
        #[serde(default)]
        pub enable_thinking: Option<bool>,
        #[serde(default)]
        pub reasoning_effort: Option<String>,
        #[serde(default)]
        pub preserve_thinking: Option<bool>,
    }

    #[derive(Debug, Clone, Deserialize)]
    pub struct OpenAiChatRequest {
        #[serde(default)]
        pub model: Option<String>,
        pub messages: Vec<ChatMessage>,
        #[serde(default)]
        pub tools: Option<Vec<ToolDefinition>>,
        #[serde(default)]
        pub tool_choice: Option<Value>,
        #[serde(default)]
        pub reasoning_effort: Option<String>,
        #[serde(default)]
        pub enable_thinking: Option<bool>,
        #[serde(default)]
        pub temperature: Option<f32>,
        #[serde(default)]
        pub top_p: Option<f32>,
        #[serde(default)]
        pub top_k: Option<usize>,
        #[serde(default)]
        pub min_p: Option<f32>,
        #[serde(default)]
        pub presence_penalty: Option<f32>,
        #[serde(default)]
        pub frequency_penalty: Option<f32>,
        #[serde(default)]
        pub repetition_penalty: Option<f32>,
        #[serde(default)]
        pub logit_bias: Option<std::collections::HashMap<String, f32>>,
        #[serde(default)]
        pub max_tokens: Option<usize>,
        #[serde(default)]
        pub max_completion_tokens: Option<usize>,
        /// Hard cap on thinking tokens; `0` means unbounded. Overrides
        /// `x-perence-thinking-budget` and the effort's default budget.
        #[serde(default)]
        pub thinking_budget: Option<usize>,
        #[serde(default)]
        pub stop: Option<StopParam>,
        #[serde(default)]
        pub stream: bool,
        #[serde(default)]
        pub stream_options: Option<StreamOptions>,
        #[serde(default)]
        pub seed: Option<i64>,
        #[serde(default)]
        pub chat_template_kwargs: Option<ChatTemplateKwargs>,
        #[serde(default)]
        pub response_format: Option<Value>,
        #[serde(default)]
        pub metadata: Option<Value>,
        #[serde(default)]
        pub extra_body: Option<Value>,
        #[serde(default)]
        pub user: Option<String>,
        #[serde(default)]
        pub prompt_cache_key: Option<Value>,
        #[serde(default)]
        pub prompt_cache_retention: Option<Value>,
        #[serde(default)]
        pub store: Option<Value>,
        #[serde(default)]
        pub cache_control: Option<Value>,
        #[serde(default)]
        pub system: Option<Value>,
        #[serde(default)]
        pub perence_schema_hints: Option<Value>,
    }

    impl OpenAiChatRequest {
        /// Builds the lightweight contract metadata JSON value directly from the already-parsed
        /// request without re-parsing multi-MB base64 multimodal bodies a second time.
        pub fn to_contract_value(&self) -> Value {
            let mut root = serde_json::Map::new();
            for (key, val) in [
                ("metadata", self.metadata.as_ref()),
                ("extra_body", self.extra_body.as_ref()),
                ("prompt_cache_key", self.prompt_cache_key.as_ref()),
                ("prompt_cache_retention", self.prompt_cache_retention.as_ref()),
                ("store", self.store.as_ref()),
                ("cache_control", self.cache_control.as_ref()),
                ("system", self.system.as_ref()),
                ("perence_schema_hints", self.perence_schema_hints.as_ref()),
            ] {
                if let Some(v) = val {
                    root.insert(key.to_string(), v.clone());
                }
            }
            if let Some(ref u) = self.user {
                root.insert("user".to_string(), Value::String(u.clone()));
            }
            let messages = self
                .messages
                .iter()
                .map(|m| {
                    let mut msg = serde_json::Map::new();
                    msg.insert("role".to_string(), Value::String(m.role.clone()));
                    if let Some(ref content) = m.content {
                        match content {
                            crate::qwen4_chat::MessageContent::Text(t) => {
                                msg.insert("content".to_string(), Value::String(t.clone()));
                            }
                            crate::qwen4_chat::MessageContent::Parts(parts) => {
                                let out_parts: Vec<Value> = parts
                                    .iter()
                                    .map(|p| {
                                        let mut part = serde_json::Map::new();
                                        match p {
                                            crate::qwen4_chat::ContentPart::Text { text } => {
                                                part.insert(
                                                    "type".to_string(),
                                                    Value::String("text".to_string()),
                                                );
                                                part.insert(
                                                    "text".to_string(),
                                                    Value::String(text.clone()),
                                                );
                                            }
                                            crate::qwen4_chat::ContentPart::ImageUrl { .. } => {
                                                part.insert(
                                                    "type".to_string(),
                                                    Value::String("image_url".to_string()),
                                                );
                                            }
                                            crate::qwen4_chat::ContentPart::Image { .. } => {
                                                part.insert(
                                                    "type".to_string(),
                                                    Value::String("image".to_string()),
                                                );
                                            }
                                            crate::qwen4_chat::ContentPart::VideoUrl { .. } => {
                                                part.insert(
                                                    "type".to_string(),
                                                    Value::String("video_url".to_string()),
                                                );
                                            }
                                            crate::qwen4_chat::ContentPart::Video { .. } => {
                                                part.insert(
                                                    "type".to_string(),
                                                    Value::String("video".to_string()),
                                                );
                                            }
                                            crate::qwen4_chat::ContentPart::AudioUrl { .. } => {
                                                part.insert(
                                                    "type".to_string(),
                                                    Value::String("audio_url".to_string()),
                                                );
                                            }
                                            crate::qwen4_chat::ContentPart::Audio { .. } => {
                                                part.insert(
                                                    "type".to_string(),
                                                    Value::String("audio".to_string()),
                                                );
                                            }
                                        }
                                        Value::Object(part)
                                    })
                                    .collect();
                                msg.insert("content".to_string(), Value::Array(out_parts));
                            }
                        }
                    }
                    Value::Object(msg)
                })
                .collect();
            root.insert("messages".to_string(), Value::Array(messages));
            Value::Object(root)
        }

        pub fn sampling_params_checked(&self) -> std::result::Result<SamplingParams, String> {
            let mut p = SamplingParams::default();
            if let Some(t) = self.temperature {
                p.temperature = t;
            }
            if let Some(tp) = self.top_p {
                p.top_p = tp;
            }
            if let Some(tk) = self.top_k {
                p.top_k = tk;
            }
            if let Some(mp) = self.min_p {
                p.min_p = mp;
            }
            if let Some(pp) = self.presence_penalty {
                if !pp.is_finite() {
                    return Err("presence_penalty must be finite".to_string());
                }
                p.presence_penalty = pp;
            }
            if let Some(fp) = self.frequency_penalty {
                if !fp.is_finite() {
                    return Err("frequency_penalty must be finite".to_string());
                }
                p.frequency_penalty = fp;
            }
            if let Some(rp) = self.repetition_penalty {
                if !rp.is_finite() || rp <= 0.0 {
                    return Err("repetition_penalty must be finite and > 0".to_string());
                }
                p.repetition_penalty = rp;
            }
            if let Some(ref lb) = self.logit_bias {
                let mut pairs: Vec<(i32, f32)> = Vec::with_capacity(lb.len());
                for (k, &v) in lb {
                    let tok_id: i32 = k
                        .trim()
                        .parse()
                        .map_err(|_| format!("invalid logit_bias token id `{k}`"))?;
                    if tok_id < 0 || (tok_id as usize) >= qwen4_core::VOCAB_SIZE {
                        return Err(format!(
                            "logit_bias token id `{tok_id}` must be in 0..{}",
                            qwen4_core::VOCAB_SIZE
                        ));
                    }
                    if !v.is_finite() {
                        return Err(format!("logit_bias for token `{tok_id}` must be finite"));
                    }
                    pairs.push((tok_id, v.clamp(-100.0, 100.0)));
                }
                pairs.sort_unstable_by_key(|&(id, _)| id);
                p.logit_bias = pairs;
            }
            if let Some(s) = self.seed {
                p.seed = s as u64;
            }
            Ok(p)
        }

        pub fn effective_enable_thinking(&self) -> Option<bool> {
            self.enable_thinking.or_else(|| {
                self.chat_template_kwargs
                    .as_ref()
                    .and_then(|k| k.enable_thinking)
            })
        }

        pub fn effective_reasoning_effort(&self) -> Option<String> {
            self.reasoning_effort.clone().or_else(|| {
                self.chat_template_kwargs
                    .as_ref()
                    .and_then(|k| k.reasoning_effort.clone())
            })
        }

        pub fn effective_preserve_thinking(&self) -> bool {
            self.chat_template_kwargs
                .as_ref()
                .and_then(|k| k.preserve_thinking)
                .unwrap_or(true)
        }

        pub fn effective_max_tokens(&self) -> usize {
            self.max_completion_tokens
                .or(self.max_tokens)
                .unwrap_or(4096)
        }

        /// Parses `tool_choice`: `"none"`, `"auto"`, `"required"` or
        /// `{"type": "function", "function": {"name": ...}}`. Omitted means `auto`.
        pub fn tool_choice(&self) -> Result<ToolChoice, String> {
            let Some(choice) = self.tool_choice.as_ref() else {
                return Ok(ToolChoice::Auto);
            };
            if let Some(mode) = choice.as_str() {
                return match mode {
                    "none" => Ok(ToolChoice::None),
                    "auto" => Ok(ToolChoice::Auto),
                    "required" => Ok(ToolChoice::Required),
                    other => Err(format!(
                        "unsupported tool_choice {other:?}; expected \"none\", \"auto\", \"required\" or a named function"
                    )),
                };
            }
            let name = choice
                .get("function")
                .and_then(|f| f.get("name"))
                .and_then(Value::as_str)
                .filter(|_| choice.get("type").and_then(Value::as_str) == Some("function"))
                .ok_or_else(|| {
                    "tool_choice object must be {\"type\": \"function\", \"function\": {\"name\": ...}}"
                        .to_string()
                })?;
            Ok(ToolChoice::Function(name.to_string()))
        }

        /// The functions this request offers the model, after `tool_choice`: none for `"none"`,
        /// only the named one for a named choice. A choice that cannot be honored (a named
        /// function missing from `tools`, or a required call with no tools) is an error.
        pub fn active_tools(&self) -> Result<Vec<ToolDefinition>, String> {
            let tools = self.tools.as_deref().unwrap_or_default();
            match self.tool_choice()? {
                ToolChoice::None => Ok(Vec::new()),
                ToolChoice::Auto => Ok(tools.to_vec()),
                ToolChoice::Required if tools.is_empty() => {
                    Err("tool_choice \"required\" needs at least one tool in tools".to_string())
                }
                ToolChoice::Required => Ok(tools.to_vec()),
                ToolChoice::Function(name) => {
                    let named: Vec<ToolDefinition> =
                        tools.iter().filter(|t| t.function.name == name).cloned().collect();
                    if named.is_empty() {
                        Err(format!("tool_choice names function {name:?}, which is not in tools"))
                    } else {
                        Ok(named)
                    }
                }
            }
        }

        /// Extracts a lossless recursive [`JsonSchemaLookahead`] planner when `response_format`
        /// carries a JSON object schema (`{"type": "json_schema", "json_schema": {"schema": {...}}}`).
        pub fn json_schema_lookahead_with_ext(
            &self,
            ext: &dyn crate::extension::RequestExtension,
        ) -> Option<JsonSchemaLookahead> {
            JsonSchemaLookahead::from_response_format_with_ext(self.response_format.as_ref()?, ext)
        }

        #[cfg(test)]
        pub fn json_schema_lookahead(&self) -> Option<JsonSchemaLookahead> {
            self.json_schema_lookahead_with_ext(&crate::extension::DefaultRequestExtension)
        }

        /// Resolves [`RequestToolHint`] in strict priority order (HTTP headers > `metadata` /
        /// `extra_body` / `user` > system prompt) directly from the deserialized request without
        /// cloning multi-MB multimodal `messages` into an intermediate `serde_json::Value` DOM.
        pub fn resolve_tool_hint_with_ext<'a, I>(
            &self,
            headers: I,
            ext: &dyn crate::extension::RequestExtension,
        ) -> Option<RequestToolHint>
        where
            I: IntoIterator<Item = (&'a str, &'a str)>,
        {
            let mut body_meta = serde_json::Map::new();
            if let Some(ref m) = self.metadata {
                body_meta.insert("metadata".to_string(), m.clone());
            }
            if let Some(ref eb) = self.extra_body {
                body_meta.insert("extra_body".to_string(), eb.clone());
            }
            if let Some(ref u) = self.user {
                body_meta.insert("user".to_string(), Value::String(u.clone()));
            }
            let body_val = (!body_meta.is_empty()).then_some(Value::Object(body_meta));
            let sys_prompt = self.first_system_prompt();
            RequestToolHint::resolve_with_ext(headers, body_val.as_ref(), sys_prompt.as_deref(), ext)
        }

        #[cfg(test)]
        pub fn resolve_tool_hint<'a, I>(&self, headers: I) -> Option<RequestToolHint>
        where
            I: IntoIterator<Item = (&'a str, &'a str)>,
        {
            self.resolve_tool_hint_with_ext(headers, &crate::extension::DefaultRequestExtension)
        }

        fn first_system_prompt(&self) -> Option<String> {
            for msg in &self.messages {
                if msg.role != "system" {
                    continue;
                }
                match msg.content.as_ref() {
                    Some(MessageContent::Text(s)) if !s.trim().is_empty() => {
                        return Some(s.clone());
                    }
                    Some(MessageContent::Parts(parts)) => {
                        let mut combined = String::new();
                        for part in parts {
                            if let ContentPart::Text { text } = part {
                                combined.push_str(text);
                            }
                        }
                        if !combined.trim().is_empty() {
                            return Some(combined);
                        }
                    }
                    _ => {}
                }
            }
            None
        }
    }

    #[derive(Debug, Serialize)]
    pub struct PromptTokensDetails {
        pub cached_tokens: usize,
    }

    #[derive(Debug, Serialize)]
    pub struct CompletionTokensDetails {
        pub reasoning_tokens: usize,
    }

    #[derive(Debug, Default, Serialize)]
    pub struct UsagePayload {
        pub prompt_tokens: usize,
        pub completion_tokens: usize,
        pub total_tokens: usize,
        #[serde(skip_serializing_if = "Option::is_none")]
        pub prompt_tokens_details: Option<PromptTokensDetails>,
        #[serde(skip_serializing_if = "Option::is_none")]
        pub completion_tokens_details: Option<CompletionTokensDetails>,
        #[serde(skip_serializing_if = "Option::is_none")]
        pub ttft_ms: Option<f64>,
        #[serde(skip_serializing_if = "Option::is_none")]
        pub decode_tps: Option<f64>,
        #[serde(skip_serializing_if = "Option::is_none")]
        pub state_restore_ms: Option<f64>,
        #[serde(skip_serializing_if = "Option::is_none")]
        pub prefix_reused_tokens: Option<usize>,
        #[serde(skip_serializing_if = "Option::is_none")]
        pub decode_stats: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        pub x_perence: Option<TurnTraceSummary>,
    }

    #[derive(Debug, Serialize)]
    pub struct ToolCallFunctionPayload {
        pub name: String,
        pub arguments: String,
    }

    #[derive(Debug, Serialize)]
    pub struct ToolCallPayload {
        pub id: String,
        #[serde(rename = "type")]
        pub kind: &'static str,
        pub function: ToolCallFunctionPayload,
    }

    #[derive(Debug, Serialize)]
    pub struct StreamToolCallFunctionDelta {
        #[serde(skip_serializing_if = "Option::is_none")]
        pub name: Option<String>,
        pub arguments: String,
    }

    #[derive(Debug, Serialize)]
    pub struct StreamToolCallDelta {
        pub index: usize,
        #[serde(skip_serializing_if = "Option::is_none")]
        pub id: Option<String>,
        #[serde(rename = "type", skip_serializing_if = "Option::is_none")]
        pub kind: Option<&'static str>,
        pub function: StreamToolCallFunctionDelta,
    }

    #[derive(Debug, Serialize)]
    pub struct AssistantMessagePayload {
        pub role: &'static str,
        pub content: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        pub reasoning_content: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        pub tool_calls: Option<Vec<ToolCallPayload>>,
    }

    #[derive(Debug, Serialize)]
    pub struct CompletionChoicePayload {
        pub index: usize,
        pub message: AssistantMessagePayload,
        pub finish_reason: &'static str,
    }

    #[derive(Debug, Serialize)]
    pub struct CompletionResponsePayload {
        pub id: String,
        pub object: &'static str,
        pub created: u64,
        pub model: String,
        pub choices: Vec<CompletionChoicePayload>,
        pub usage: UsagePayload,
    }

    #[derive(Debug, Default, Serialize)]
    pub struct StreamDeltaPayload {
        #[serde(skip_serializing_if = "Option::is_none")]
        pub role: Option<&'static str>,
        #[serde(skip_serializing_if = "Option::is_none")]
        pub reasoning_content: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        pub content: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        pub tool_calls: Option<Vec<StreamToolCallDelta>>,
    }

    #[derive(Debug, Serialize)]
    pub struct StreamChoicePayload {
        pub index: usize,
        pub delta: StreamDeltaPayload,
        pub finish_reason: Option<&'static str>,
    }

    #[derive(Debug, Serialize)]
    pub struct StreamChunkPayload {
        pub id: String,
        pub object: &'static str,
        pub created: u64,
        pub model: String,
        pub choices: Vec<StreamChoicePayload>,
        #[serde(skip_serializing_if = "Option::is_none")]
        pub usage: Option<UsagePayload>,
    }

    /// Streaming UTF-8-safe stop-sequence matcher that buffers only the minimal trailing suffix
    /// capable of completing a configured stop string, passing everything else through immediately.
    pub struct StopSequenceFilter {
        stops: Vec<String>,
        buf: String,
        matched: bool,
    }

    impl StopSequenceFilter {
        pub fn new(stops: Vec<String>) -> Self {
            let stops: Vec<String> = stops.into_iter().filter(|s| !s.is_empty()).collect();
            Self {
                stops,
                buf: String::new(),
                matched: false,
            }
        }

        pub fn matched(&self) -> bool {
            self.matched
        }

        /// Feeds decoded text and returns `(safe_prefix_to_emit, stop_triggered)`.
        pub fn push(&mut self, text: &str) -> (String, bool) {
            if self.matched {
                return (String::new(), true);
            }
            if self.stops.is_empty() {
                return (text.to_string(), false);
            }
            if text.is_empty() {
                return (String::new(), false);
            }
            self.buf.push_str(text);

            let mut earliest: Option<usize> = None;
            for stop in &self.stops {
                if let Some(pos) = self.buf.find(stop.as_str()) {
                    earliest = Some(earliest.map_or(pos, |e| e.min(pos)));
                }
            }
            if let Some(cut) = earliest {
                let prefix = self.buf[..cut].to_string();
                self.buf.clear();
                self.matched = true;
                return (prefix, true);
            }

            let mut hold = 0usize;
            for stop in &self.stops {
                let h = longest_suffix_matching_prefix(&self.buf, stop);
                if h > hold {
                    hold = h;
                }
            }

            let mut emit_len = self.buf.len().saturating_sub(hold);
            while emit_len > 0 && !self.buf.is_char_boundary(emit_len) {
                emit_len -= 1;
            }
            if emit_len == 0 {
                return (String::new(), false);
            }
            let emitted = self.buf[..emit_len].to_string();
            self.buf.drain(..emit_len);
            (emitted, false)
        }

        /// Flushes any buffered trailing text when generation ends without hitting a stop string.
        pub fn finish(&mut self) -> String {
            if self.matched {
                self.buf.clear();
                return String::new();
            }
            std::mem::take(&mut self.buf)
        }
    }

    /// Turns the raw token IDs the GPU worker streams into OpenAI deltas: UTF-8 reassembly,
    /// stop-sequence truncation and `<think>` / XML `<tool_call>` parsing. It runs on the HTTP
    /// task so the GPU worker's per-token callback does no string work between verify rounds.
    pub struct TokenStreamConsumer<T: Borrow<Qwen4Tokenizer>> {
        utf8: StreamingUtf8Decoder<T>,
        stop_filter: StopSequenceFilter,
        parser: Qwen4ResponseStreamParser,
        saw_tool_calls: bool,
    }

    impl<T: Borrow<Qwen4Tokenizer>> TokenStreamConsumer<T> {
        pub fn new(
            tokenizer: T,
            stop_sequences: Vec<String>,
            thinking_prefilled_open: bool,
            tools: &[ToolDefinition],
        ) -> Self {
            Self {
                utf8: StreamingUtf8Decoder::new(tokenizer),
                stop_filter: StopSequenceFilter::new(stop_sequences),
                parser: Qwen4ResponseStreamParser::new(thinking_prefilled_open).with_tools(tools),
                saw_tool_calls: false,
            }
        }

        /// Consumes one generated token. Returns the parsed delta and whether a stop sequence
        /// has been hit; once it has, later tokens produce nothing.
        pub fn push_token(&mut self, tok_id: i32) -> (StreamParseOutput, bool) {
            let text = self.utf8.push_token(tok_id);
            if text.is_empty() {
                return (StreamParseOutput::default(), self.stop_filter.matched());
            }
            let (safe_text, hit_stop) = self.stop_filter.push(&text);
            (self.parse(&safe_text), hit_stop)
        }

        /// Flushes the UTF-8, stop-filter and parser tails once the GPU reports the turn done,
        /// and picks the OpenAI `finish_reason`: `tool_calls`, then `stop`, then the engine's.
        /// A tool call cut off mid-markup keeps the truncation's reason (`stop` for a stop
        /// sequence, `length` for the token limit) so the client neither runs a partial batch
        /// nor skips a retry; a call the model itself left open is a tool-call error.
        pub fn finish(
            &mut self,
            engine_finish_reason: &'static str,
        ) -> (StreamParseOutput, &'static str) {
            let utf8_tail = self.utf8.finish();
            let (safe_tail, _) = self.stop_filter.push(&utf8_tail);
            let flush_text = format!("{safe_tail}{}", self.stop_filter.finish());
            let mut out = self.parse(&flush_text);
            let tail = self.parser.finish();
            self.saw_tool_calls |= !tail.tool_calls.is_empty();
            out.reasoning_content.push_str(&tail.reasoning_content);
            out.content.push_str(&tail.content);
            out.tool_calls.extend(tail.tool_calls);
            out.tool_call_errors.extend(tail.tool_call_errors);
            let truncated_call = self.parser.ended_inside_tool_call();
            if truncated_call && !self.stop_filter.matched() && engine_finish_reason != "length" {
                out.tool_call_errors
                    .push("the model ended inside an unfinished tool call".to_string());
            }
            let finish_reason = if truncated_call {
                if self.stop_filter.matched() { "stop" } else { engine_finish_reason }
            } else if self.saw_tool_calls {
                "tool_calls"
            } else if self.stop_filter.matched() {
                "stop"
            } else {
                engine_finish_reason
            };
            (out, finish_reason)
        }

        fn parse(&mut self, text: &str) -> StreamParseOutput {
            if text.is_empty() {
                return StreamParseOutput::default();
            }
            let parsed = self.parser.push_text(text);
            self.saw_tool_calls |= !parsed.tool_calls.is_empty();
            parsed
        }
    }

    fn longest_suffix_matching_prefix(haystack: &str, needle: &str) -> usize {
        let max_len = haystack.len().min(needle.len().saturating_sub(1));
        for len in (1..=max_len).rev() {
            if haystack.as_bytes().ends_with(&needle.as_bytes()[..len]) {
                return len;
            }
        }
        0
    }
}

#[cfg(feature = "cuda")]
mod server_impl {
    use std::net::SocketAddr;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

    use anyhow::{Context, Result, anyhow};
    use crate::gpu_engine::{
        CheckpointEviction, ConcurrentJob, EngineSessionCaches, FinalTurnFinalizer, GenerateInput,
        GenerateRequestExt, GenerateSummary, HibernateStats, LiveEngineConfig, LiveQwen4Engine,
        PrefixPrefillStats, PrewarmStats, RunScopedCacheHandles, SharedBlindCache,
        WsPrefillEngineRequest, unix_now_secs,
    };
    use crate::qwen4_chat::{
        ChatEncodeOptions, Qwen4ChatEncoder, ReasoningEffort, ThinkingBudget, ToolDefinition,
        compute_mrope_positions, expand_image_pad_tokens,
    };
    use crate::qwen4_tokenizer::{IMAGE_PAD_ID, Qwen4Tokenizer};
    use crate::qwen4_vision::{
        PreprocessedImage, VisionImageInput, VisionUrlPolicy, resolve_image_input_with_aliases,
    };
    use crate::tool_routing::RequestContract;
    use serde::Serialize;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::{TcpListener, TcpStream};
    use tokio::sync::{mpsc, oneshot};
    use tracing::{debug, error, info, warn};

    use super::protocol::{
        AssistantMessagePayload, BakeStateSpec, CORS_HEADERS, CompletionChoicePayload,
        CompletionResponsePayload, DebugProfileQuery, EngineAdmission, HttpPrepTiming,
        OpenAiChatRequest,
        PrewarmRequest, PriorityLanes, StreamChoicePayload, StreamChunkPayload,
        StreamDeltaPayload, StreamToolCallDelta, GPU_JOB_CHANNEL_CAPACITY,
        TELEMETRY_CHANNEL_CAPACITY, TokenStreamConsumer,
        ToolCallFunctionPayload, ToolCallPayload, TurnTelemetryRecord, VisionGrid, VisionHashIndex,
        VisionClaim, check_prewarm_privacy_with_ext, claim_vision_embeddings, delete_run_caches_now,
        encode_bake_state_prompt_tokens,
        encode_http_chunk, error_body, export_turn_telemetry, format_debug_profile_response,
        format_accepted_response, format_json_response_head, format_json_response_head_keep_alive,
        format_no_content_response,
        format_perence_cache_headers,
        format_perence_telemetry_headers_with_decode_stats, format_ping_response,
        format_sse_response_headers_keep_alive, format_vision_cache_miss_response,
        is_debug_profile_route,
        log_turn_telemetry, parse_allow_live_l1_bake, parse_cache_run_path, parse_cli,
        parse_request_envelope_with_ext, parse_thinking_budget_header_with_ext, prepare_prewarm_bake_tokens,
        prepare_images, prewarm_response_json, record_fresh_vision_grids,
        resolve_thinking_budget, usage,
        usage_from_summary,
    };

    const MAX_HEADER_BYTES: usize = 64 * 1024;
    const MAX_BODY_BYTES: usize = 64 * 1024 * 1024; // 64 MiB for base64 screenshots
    /// How often expired L2 checkpoints, blind runs, L3 vision embeddings, session pattern
    /// rings, vision-index entries and run tombstones are swept.
    const CACHE_EVICTION_INTERVAL: Duration = Duration::from_secs(60);

    /// What the GPU worker sends the HTTP task. Only raw token IDs cross the channel; all
    /// text work happens in the HTTP task's [`TokenStreamConsumer`].
    enum StreamEvent {
        Token(i32),
        Done {
            summary: Box<GenerateSummary>,
            queue_wait_us: u64,
        },
        Error(String),
    }

    struct GenerateJob {
        input: GenerateInput,
        ext: GenerateRequestExt,
        enqueued_at: Instant,
        event_tx: mpsc::UnboundedSender<StreamEvent>,
        /// Raised by the HTTP task on a stop sequence or client disconnect; the GPU worker
        /// polls it per token and ends the turn, and drops the job unstarted if it is raised
        /// while the job still waits in the queue.
        stop_flag: Arc<AtomicBool>,
        /// Queued in the interactive lane, ahead of background work.
        interactive: bool,
        /// Thinking-token budget from [`resolve_thinking_budget`]; `None` is unbounded or
        /// thinking off.
        resolved_thinking_budget: Option<ThinkingBudget>,
    }

    /// Raises the job's stop flag when the HTTP handler exits on any path (finished, write
    /// error from a closed client socket, or early return), so the GPU worker stops decoding.
    struct StopOnDrop(Arc<AtomicBool>);

    impl Drop for StopOnDrop {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Relaxed);
        }
    }

    enum GpuJob {
        Generate(Box<GenerateJob>),
        DebugProfile {
            query: DebugProfileQuery,
            reply_tx: oneshot::Sender<Result<serde_json::Value>>,
        },
        Prewarm {
            contract: Option<Box<RequestContract>>,
            vision_policy: crate::gpu_engine::VisionCachePolicy,
            images: Vec<([u8; 32], PreprocessedImage)>,
            /// Exact L1 tool-prompt prefix from `bake_l1`, rendered off the GPU worker.
            bake_l1_tokens: Option<Vec<i32>>,
            reply_tx: oneshot::Sender<Result<PrewarmStats>>,
        },
        /// Incremental prefix-only prefill driven by `/v1/ws/prefill` / `/v1/ws/session` (`system`
        /// and live `draft` frames). Runs inline between concurrent decode ticks so typing drafts
        /// never starve behind active `Generate` batches.
        PrefillPrefix {
            session_id: Option<String>,
            tokens: Vec<i32>,
            tenant_id: Option<String>,
            run_id: Option<String>,
            run_generation: qwen4_cache::RunGeneration,
            contract: Option<String>,
            cache_key: Option<String>,
            no_store: bool,
            ttl_secs: u64,
            cache_snapshot: bool,
            reply_tx: oneshot::Sender<Result<PrefixPrefillStats>>,
        },
        /// Flushes unexpired shared static prefix snapshots to `--state-dir` before scale-to-zero.
        Hibernate {
            reply_tx: oneshot::Sender<HibernateStats>,
        },
        RecentTraces {
            reply_tx: oneshot::Sender<serde_json::Value>,
        },
        /// Inline purge of GPU-side caches (device vision claims, auto-prefix pins, DFlash2 ring
        /// snapshots) so DELETE and TTL expiry clear VRAM even when the server is idle.
        PurgeDeviceCaches,
    }

    struct WorkerReady {
        tokenizer: Arc<Qwen4Tokenizer>,
        vision_enabled: bool,
        mtp_enabled: bool,
        mtp_steps: usize,
        ssd_engram_enabled: bool,
        max_seq_len: usize,
        max_image_pixels: u64,
        /// Slots of the allocated continuous-batching pool (`1` without one).
        max_concurrent_slots: usize,
        session_caches: Arc<std::sync::Mutex<EngineSessionCaches>>,
        run_scoped: RunScopedCacheHandles,
        session_patterns: Arc<std::sync::Mutex<qwen4_cache::SessionPatternStore>>,
        run_fence: Arc<qwen4_cache::RunDeletionFence>,
        blind_cache: SharedBlindCache,
        ecu_telemetry: crate::adaptive_ecu::EcuTelemetryReader,
    }

    struct AppState {
        served_model_name: String,
        tokenizer: Arc<Qwen4Tokenizer>,
        vision_enabled: bool,
        mtp_enabled: bool,
        mtp_steps: usize,
        ssd_engram_enabled: bool,
        max_seq_len: usize,
        max_image_pixels: u64,
        max_concurrent_slots: usize,
        url_policy: VisionUrlPolicy,
        job_tx: mpsc::Sender<GpuJob>,
        telemetry_tx: mpsc::Sender<TurnTelemetryRecord>,
        next_req_id: AtomicU64,
        /// Answers vision-cache probes on the HTTP task, never through the GPU job queue.
        vision_index: std::sync::RwLock<VisionHashIndex>,
        /// Run deletions: tombstones checked at admission, and generations every run-keyed
        /// commit (checkpoint save, blind seal, vision-index entry) is checked against.
        run_fence: Arc<qwen4_cache::RunDeletionFence>,
        /// The engine's plaintext L2 / L3 caches, session pattern store and blind L2 cache,
        /// reached directly so run deletion, expiry and cache stats never queue behind a GPU
        /// batch.
        session_caches: Arc<std::sync::Mutex<EngineSessionCaches>>,
        /// The host image store (claimed by image probes) and the GPU-side run deletion queue.
        run_scoped: RunScopedCacheHandles,
        session_patterns: Arc<std::sync::Mutex<qwen4_cache::SessionPatternStore>>,
        blind_cache: SharedBlindCache,
        /// Lock-free ECU telemetry handle for `GET /debug/ecu` (never touches `job_tx`).
        ecu_telemetry: crate::adaptive_ecu::EcuTelemetryReader,
        /// `QWEN4_ALLOW_LIVE_L1_BAKE`, read once at startup.
        allow_live_l1_bake: Option<bool>,
        extension: Arc<dyn crate::extension::RequestExtension>,
        /// Sticky flag set by `sweep_expired_caches` and `DELETE /v1/cache/run/{id}` so a full
        /// `job_tx` channel never drops a pending GPU device-cache purge.
        pending_device_purge: Arc<AtomicBool>,
    }

    struct ServerReadiness {
        gate: super::protocol::ReadinessGate<Arc<AppState>>,
    }

    impl ServerReadiness {
        fn new() -> Self {
            Self {
                gate: super::protocol::ReadinessGate::new(),
            }
        }

        async fn get_ready(&self) -> Option<Arc<AppState>> {
            self.gate.get_ready()
        }

        async fn set_ready(&self, state: Arc<AppState>) {
            self.gate.set_prefill_ready(state);
        }

        fn is_decode_ready(&self) -> bool {
            self.gate.is_decode_ready()
        }

        fn set_decode_ready(&self) {
            self.gate.set_decode_ready();
        }

        fn close(&self) {
            self.gate.close();
        }

        async fn wait_prefill_ready(&self) -> Option<Arc<AppState>> {
            self.gate.wait_prefill_ready().await
        }
    }

    #[derive(Serialize)]
    struct HealthPayload<'a> {
        status: &'static str,
        decode_ready: bool,
        model: &'a str,
        vision: bool,
        mtp: bool,
        mtp_steps: usize,
        ssd_engram: bool,
        max_seq_len: usize,
        max_concurrent_slots: usize,
    }

    #[derive(Serialize)]
    struct ModelEntry<'a> {
        id: &'a str,
        object: &'static str,
        created: u64,
        owned_by: &'static str,
    }

    #[derive(Serialize)]
    struct ModelsListPayload<'a> {
        object: &'static str,
        data: Vec<ModelEntry<'a>>,
    }

    /// Deterministic insertion-ordered HTTP header list (lowercase keys) so repeated or aliased
    /// header resolution never depends on `HashMap` hash-seed iteration order.
    #[derive(Debug, Default, Clone)]
    struct OrderedHeaders {
        entries: Vec<(String, String)>,
    }

    impl OrderedHeaders {
        fn insert(&mut self, key: String, val: String) {
            self.entries.push((key, val));
        }

        fn get(&self, key: &str) -> Option<&String> {
            self.entries
                .iter()
                .rev()
                .find(|(k, _)| k == key)
                .map(|(_, v)| v)
        }

        fn iter(&self) -> impl DoubleEndedIterator<Item = (&String, &String)> {
            self.entries.iter().map(|(k, v)| (k, v))
        }
    }

    struct HttpRequest {
        method: String,
        path: String,
        http_version: String,
        headers: OrderedHeaders,
        body: Vec<u8>,
    }

    impl HttpRequest {
        fn wants_keep_alive(&self) -> bool {
            let conn = self
                .headers
                .get("connection")
                .map(|v| v.to_ascii_lowercase());
            if self.http_version.eq_ignore_ascii_case("HTTP/1.1") {
                !conn
                    .as_deref()
                    .is_some_and(|v| v.split(',').any(|t| t.trim() == "close"))
            } else {
                conn.as_deref()
                    .is_some_and(|v| v.split(',').any(|t| t.trim() == "keep-alive"))
            }
        }
    }

    struct HttpParseError {
        status: u16,
        reason: &'static str,
        message: String,
    }

    impl HttpParseError {
        fn bad_request(msg: impl Into<String>) -> Self {
            Self {
                status: 400,
                reason: "Bad Request",
                message: msg.into(),
            }
        }

        fn payload_too_large(msg: impl Into<String>) -> Self {
            Self {
                status: 413,
                reason: "Payload Too Large",
                message: msg.into(),
            }
        }
    }

    pub async fn run_with_extension_and_args(
        extension: Arc<dyn crate::extension::RequestExtension>,
        raw_args: Vec<String>,
    ) -> Result<()> {
        tracing_subscriber::fmt()
            .with_env_filter(
                tracing_subscriber::EnvFilter::try_from_default_env()
                    .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
            )
            .init();

        let cli = match parse_cli(&raw_args) {
            Ok(Some(c)) => c,
            Ok(None) => {
                println!("{}", usage());
                return Ok(());
            }
            Err(err) => {
                eprintln!("error: {err}\n\n{}", usage());
                std::process::exit(2);
            }
        };

        let bind_addr: SocketAddr = cli
            .bind_addr
            .parse()
            .with_context(|| format!("invalid bind address {:?}", cli.bind_addr))?;

        let engine_cfg = LiveEngineConfig {
            checkpoint_dir: cli.checkpoint_dir.clone(),
            cache_image: cli.cache_image.clone(),
            cubin_path: cli.cubin_path.clone(),
            cubin_path_explicit: cli.cubin_path_explicit,
            precision: cli.precision.clone(),
            load_mode: cli.load_mode.clone(),
            enable_mtp: cli.enable_mtp,
            mtp_steps: cli.mtp_steps,
            enable_ssd_engram: cli.enable_ssd_engram,
            enable_vision: cli.enable_vision,
            max_seq_len: cli.max_seq_len,
            max_image_pixels: cli.max_image_pixels,
            kv_cache_dtype: cli.kv_cache_dtype,
            nvfp4_lm_head: cli.nvfp4_lm_head,
            skip_checksum: cli.skip_checksum,
            use_cuda_graphs: cli.use_cuda_graphs,
            state_dir: cli.state_dir.clone(),
            max_prefill_chunk: cli.max_prefill_chunk,
            enable_json_lookahead: cli.enable_json_lookahead,
            swizzle_nvfp4_scales: cli.swizzle_nvfp4_scales,
            dflash2_dir: cli.dflash2_dir.clone(),
            max_seq_len_auto: cli.max_seq_len_auto,
            power_mode: cli.power_mode,
        };

        // Offline tool-state bake mode: bake every `--bake-state` spec and exit cleanly with code 0.
        if !cli.bake_states.is_empty() {
            return run_bake_states(engine_cfg, &cli.bake_states, cli.bake_reasoning_effort);
        }

        // Bind TCP listener IMMEDIATELY so Cloud Load Balancer `GET /ping` receives `204 No Content`
        // while the GPU engine loads in the background, flipping to `200 OK {"status":"healthy"}`
        // as soon as the model is ready.
        let listener = TcpListener::bind(bind_addr)
            .await
            .with_context(|| format!("bind TCP listener on {bind_addr}"))?;
        let local_addr = listener.local_addr()?;
        info!(
            bind = %local_addr,
            model = %cli.served_model_name,
            "qwen4_live_server bound; loading GPU engine (GET /ping -> 204 until ready)"
        );

        let readiness = Arc::new(ServerReadiness::new());
        let (job_tx, job_rx) = mpsc::channel::<GpuJob>(GPU_JOB_CHANNEL_CAPACITY);
        let (ready_tx, mut ready_rx) = oneshot::channel::<Result<WorkerReady>>();

        // Turn-completion logging runs here; HTTP handlers only `try_send` finished turns.
        let (telemetry_tx, mut telemetry_rx) =
            mpsc::channel::<TurnTelemetryRecord>(TELEMETRY_CHANNEL_CAPACITY);
        tokio::spawn(async move {
            while let Some(record) = telemetry_rx.recv().await {
                log_turn_telemetry(&record);
            }
        });

        let max_concurrent_slots_override = cli.max_concurrent_slots_override;
        let worker_ext = Arc::clone(&extension);
        let pending_device_purge = Arc::new(AtomicBool::new(false));
        let worker_pending_purge = Arc::clone(&pending_device_purge);
        let worker_readiness = Arc::clone(&readiness);
        let worker_handle = std::thread::Builder::new()
            .name("qwen4-gpu-worker".to_string())
            .spawn(move || {
                run_gpu_worker(
                    engine_cfg,
                    max_concurrent_slots_override,
                    worker_ext,
                    worker_pending_purge,
                    worker_readiness,
                    ready_tx,
                    job_rx,
                )
            })
            .context("spawn dedicated GPU worker thread")?;

        let shutdown = wait_for_shutdown_signal();
        tokio::pin!(shutdown);
        let mut engine_loaded = false;
        let mut startup_err: Option<anyhow::Error> = None;

        loop {
            tokio::select! {
                _ = &mut shutdown => {
                    info!("received shutdown signal (SIGINT/SIGTERM), stopping server");
                    break;
                }
                res = &mut ready_rx, if !engine_loaded => {
                    engine_loaded = true;
                    match res {
                        Ok(Ok(ready)) => {
                            let app = Arc::new(AppState {
                                served_model_name: cli.served_model_name.clone(),
                                tokenizer: ready.tokenizer,
                                vision_enabled: ready.vision_enabled,
                                mtp_enabled: ready.mtp_enabled,
                                mtp_steps: ready.mtp_steps,
                                ssd_engram_enabled: ready.ssd_engram_enabled,
                                max_seq_len: ready.max_seq_len,
                                max_image_pixels: ready.max_image_pixels,
                                max_concurrent_slots: ready.max_concurrent_slots,
                                url_policy: VisionUrlPolicy::from_env(),
                                job_tx: job_tx.clone(),
                                telemetry_tx: telemetry_tx.clone(),
                                next_req_id: AtomicU64::new(1),
                                vision_index: std::sync::RwLock::default(),
                                run_fence: ready.run_fence,
                                session_caches: ready.session_caches,
                                run_scoped: ready.run_scoped,
                                session_patterns: ready.session_patterns,
                                blind_cache: ready.blind_cache,
                                ecu_telemetry: ready.ecu_telemetry,
                                allow_live_l1_bake: parse_allow_live_l1_bake(
                                    std::env::var("QWEN4_ALLOW_LIVE_L1_BAKE").ok().as_deref(),
                                ),
                                extension: Arc::clone(&extension),
                                pending_device_purge: Arc::clone(&pending_device_purge),
                            });
                            spawn_cache_expiry(Arc::clone(&app));
                            info!(
                                bind = %local_addr,
                                model = %app.served_model_name,
                                vision = app.vision_enabled,
                                mtp = app.mtp_enabled,
                                mtp_steps = app.mtp_steps,
                                ssd_engram = app.ssd_engram_enabled,
                                max_seq_len = app.max_seq_len,
                                max_concurrent_slots = app.max_concurrent_slots,
                                "qwen4_live_server ready (GET /ping -> 200 healthy)"
                            );
                            readiness.set_ready(app).await;
                        }
                        Ok(Err(err)) => {
                            error!(error = %err, "GPU engine startup failed");
                            startup_err = Some(err);
                            break;
                        }
                        Err(_) => {
                            let err = anyhow!("GPU worker thread exited during startup");
                            error!(error = %err, "GPU worker startup failure");
                            startup_err = Some(err);
                            break;
                        }
                    }
                }
                accepted = listener.accept() => {
                    let (stream, _peer) = accepted?;
                    let _ = stream.set_nodelay(true);
                    let readiness_ref = Arc::clone(&readiness);
                    tokio::spawn(async move {
                        if let Err(err) = handle_connection(stream, readiness_ref).await {
                            warn!(error = %err, "HTTP connection error");
                        }
                    });
                }
            }
        }

        // Graceful hibernation flush on shutdown so warm shared static prefixes survive scale-to-zero.
        if readiness.get_ready().await.is_some() {
            let (hib_tx, hib_rx) = oneshot::channel();
            if job_tx.try_send(GpuJob::Hibernate { reply_tx: hib_tx }).is_ok() {
                let _ = tokio::time::timeout(Duration::from_secs(2), hib_rx).await;
            }
        }
        drop(job_tx);
        readiness.close();
        let _ = worker_handle.join();
        if let Some(err) = startup_err {
            return Err(err);
        }
        Ok(())
    }

    /// Every [`CACHE_EVICTION_INTERVAL`], runs [`sweep_expired_caches`] on a blocking thread.
    /// The sweep reaches the caches directly, never through the GPU job queue, so expiry keeps
    /// its deadline under continuous load.
    fn spawn_cache_expiry(state: Arc<AppState>) {
        // A sleeping timer must not keep the GPU job sender alive after readiness closes.
        let state = Arc::downgrade(&state);
        tokio::spawn(async move {
            let mut ticker = tokio::time::interval(CACHE_EVICTION_INTERVAL);
            ticker.tick().await;
            loop {
                ticker.tick().await;
                let Some(sweep_state) = state.upgrade() else {
                    break;
                };
                if sweep_state.job_tx.is_closed() {
                    break;
                }
                if tokio::task::spawn_blocking(move || sweep_expired_caches(&sweep_state))
                    .await
                    .is_err()
                {
                    warn!("cache expiry sweep panicked");
                }
            }
        });
    }

    /// Drops everything past its deadline: plaintext L2 checkpoints (RAM, SSD files, and
    /// retries of earlier failed unlinks), L3 vision embeddings, session pattern rings, blind
    /// runs and objects, vision-index entries and expired run tombstones. Takes only the cache
    /// locks (the session store's may wait behind a running save), never the GPU worker.
    /// Returns how many cache entries were dropped.
    fn sweep_expired_caches(state: &AppState) -> usize {
        let now = Instant::now();
        state
            .vision_index
            .write()
            .expect("vision index lock")
            .prune_expired(now);
        state.run_fence.prune_expired(now);
        let blind = state.blind_cache.evict_expired(unix_now_secs());
        let sessions = state
            .session_caches
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .evict_expired()
            .unwrap_or_else(|err| {
                warn!(error = %err, "session cache expiry left a file to retry");
                0
            });
        if blind + sessions > 0 {
            info!(
                evicted = blind + sessions,
                "evicted expired session/vision cache entries"
            );
        }
        state.pending_device_purge.store(true, Ordering::Release);
        let _ = state.job_tx.try_send(GpuJob::PurgeDeviceCaches);
        blind + sessions
    }

    async fn wait_for_shutdown_signal() {
        #[cfg(unix)]
        {
            use tokio::signal::unix::{SignalKind, signal};
            match signal(SignalKind::terminate()) {
                Ok(mut sigterm) => {
                    tokio::select! {
                        _ = tokio::signal::ctrl_c() => {}
                        _ = sigterm.recv() => {}
                    }
                }
                Err(_) => {
                    let _ = tokio::signal::ctrl_c().await;
                }
            }
        }
        #[cfg(not(unix))]
        {
            let _ = tokio::signal::ctrl_c().await;
        }
    }

    fn run_bake_states(
        cfg: LiveEngineConfig,
        specs: &[BakeStateSpec],
        bake_reasoning_effort: ReasoningEffort,
    ) -> Result<()> {
        let mut engine = LiveQwen4Engine::load(cfg)?;
        let tokenizer = Arc::clone(engine.tokenizer());
        for spec in specs {
            let raw = std::fs::read_to_string(&spec.prompt_file).with_context(|| {
                format!(
                    "failed to read --bake-state prompt file {}",
                    spec.prompt_file.display()
                )
            })?;
            let prompt_tokens =
                encode_bake_state_prompt_tokens(&tokenizer, &raw, bake_reasoning_effort)
                    .map_err(|e| anyhow!("failed to encode system prompt for bake: {e}"))?;
            let state = engine.bake_tool_state(
                &spec.tool_id,
                &spec.release,
                &prompt_tokens,
                &spec.out_path,
            )?;
            info!(
                tool = %spec.tool_id,
                release = %spec.release,
                reasoning_effort = bake_reasoning_effort.as_str(),
                tokens = state.header().prompt_token_len,
                out = %spec.out_path.display(),
                "successfully baked .q4state snapshot"
            );
        }
        Ok(())
    }

    fn run_gpu_worker(
        cfg: LiveEngineConfig,
        max_concurrent_slots_override: Option<usize>,
        extension: Arc<dyn crate::extension::RequestExtension>,
        pending_device_purge: Arc<AtomicBool>,
        readiness: Arc<ServerReadiness>,
        ready_tx: oneshot::Sender<Result<WorkerReady>>,
        job_rx: mpsc::Receiver<GpuJob>,
    ) {
        let mut engine = match LiveQwen4Engine::load(cfg) {
            Ok(mut e) => {
                e.set_extension(extension);
                e
            }
            Err(err) => {
                let _ = ready_tx.send(Err(err));
                return;
            }
        };

        // Two-stage readiness: warm the tool-state VRAM bank and cuBLASLt prefill plans BEFORE
        // `/ping` reports 200 so Wake-on-Type WebSocket prefills start ~200-300 ms sooner; decode
        // CUDA graphs (`B = 1` / `B = 4`) capture immediately afterward in idle gaps between
        // keystrokes and flip `decode_ready`.
        let next_step = engine.prewarm_prefill_ready();

        let max_concurrent_slots = if max_concurrent_slots_override == Some(1) {
            1
        } else {
            match engine.enable_concurrent_batching_with_max_slots(max_concurrent_slots_override) {
                Ok(Some(plan)) => {
                    info!(
                        max_slots = plan.slots,
                        kv_pages = plan.kv_pages,
                        "continuous batching pool enabled"
                    );
                    plan.slots
                }
                Ok(None) => {
                    let reason = engine.concurrent_decode_unavailable_reason().unwrap_or_else(
                        || "insufficient free VRAM for >= 2 concurrent slots".to_string(),
                    );
                    warn!(
                        reason = %reason,
                        "continuous batching pool unavailable; running single-stream mode"
                    );
                    1
                }
                Err(err) => {
                    warn!(error = %err, "failed to allocate continuous batching pool; running single-stream mode");
                    1
                }
            }
        };
        let concurrent_enabled = max_concurrent_slots > 1;

        let (session_caches, blind_cache) = engine.session_cache_handles();
        let (run_scoped, run_fence, session_patterns) = {
            let caches = session_caches
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            (
                caches.run_scoped_handles(),
                caches.run_fence(),
                caches.session_patterns(),
            )
        };
        let ready = WorkerReady {
            tokenizer: Arc::clone(engine.tokenizer()),
            vision_enabled: engine.vision_enabled(),
            mtp_enabled: engine.mtp_enabled(),
            mtp_steps: if engine.mtp_enabled() {
                engine.config().mtp_steps
            } else {
                0
            },
            ssd_engram_enabled: engine.ssd_engram_enabled(),
            max_seq_len: engine.config().max_seq_len,
            max_image_pixels: engine.config().max_image_pixels,
            max_concurrent_slots,
            session_caches,
            run_scoped,
            session_patterns,
            run_fence,
            blind_cache,
            ecu_telemetry: engine.ecu_telemetry_reader(),
        };
        if ready_tx.send(Ok(ready)).is_err() {
            return;
        }

        // Pillar 3: kick off low-priority SSD Engram page-cache warmup AFTER `/ping -> 200`
        // and run preemptible idle warmup (tool VRAM preload + CUDA graph captures) between
        // incoming requests so real inference jobs are never delayed.
        engine.spawn_background_engram_warmup();

        // Pin ONLY the GPU worker thread to a high-frequency P-core AFTER parallel weight loading
        // and background warmup threads are spawned so they never inherit single-core affinity.
        // Pinning records the service's CPU set first; checkpoint save threads and AES-GCM chunk
        // workers started from here on restore it.
        if let Some(p_cpu) = crate::adaptive_ecu::pin_current_thread_to_p_core() {
            info!(cpu = p_cpu, "pinned GPU worker thread to high-frequency P-core");
        }

        let mut warmup_step = next_step;
        let mut warmup_done = false;
        // Every ready job is drained from the channel into two lanes, so an interactive request
        // that arrives behind queued background work still starts first. Inline-safe control jobs
        // (`Prewarm`, `RecentTraces`, `EcuTelemetry`) execute between concurrent decode ticks
        // without draining active slots; only `DebugProfile` pauses admissions until idle.
        let worker_queue = std::cell::RefCell::new((job_rx, PriorityLanes::<GpuJob>::default()));
        let mut next_job_id: u64 = 1;
        loop {
            if pending_device_purge.swap(false, Ordering::AcqRel)
                && let Err(err) = engine.purge_stale_device_caches()
            {
                warn!(error = %err, "failed to purge stale GPU-side caches");
            }
            let (connected, maybe_job) = {
                let mut q = worker_queue.borrow_mut();
                let (ref mut rx, ref mut queued) = *q;
                let connected = drain_ready_jobs(rx, queued);
                let job = queued.pop_control_first(gpu_job_cancelled, is_control_job);
                (connected, job)
            };
            let Some(job) = maybe_job else {
                if !connected {
                    break;
                }
                if !warmup_done {
                    if !engine.prewarm_next_step(warmup_step) {
                        warmup_done = true;
                        readiness.set_decode_ready();
                    }
                    warmup_step = warmup_step.saturating_add(1);
                    if warmup_step >= crate::gpu_engine::CRITICAL_PREWARM_TASKS {
                        readiness.set_decode_ready();
                    }
                } else {
                    engine.set_workload_regime(crate::adaptive_ecu::WorkloadRegime::Idle);
                    let next_incoming = {
                        let mut q = worker_queue.borrow_mut();
                        q.0.blocking_recv()
                    };
                    if let Some(job) = next_incoming {
                        let interactive = gpu_job_is_interactive(&job);
                        worker_queue.borrow_mut().1.push(job, interactive);
                    } else {
                        break;
                    }
                }
                continue;
            };

            match job {
                GpuJob::Generate(first) if concurrent_enabled => {
                    let mut initial = Vec::with_capacity(max_concurrent_slots);
                    initial.push(into_concurrent_job(take_job_id(&mut next_job_id), *first));
                    let drain_initial = |initial: &mut Vec<ConcurrentJob>, next_job_id: &mut u64| {
                        let mut q = worker_queue.borrow_mut();
                        let (ref mut rx, ref mut queued) = *q;
                        drain_ready_jobs(rx, queued);
                        while initial.len() < max_concurrent_slots {
                            let maybe_more = queued.pop_batch_admission(
                                gpu_job_cancelled,
                                is_control_job,
                                is_drain_control_job,
                            );
                            let Some(GpuJob::Generate(more)) = maybe_more else {
                                break;
                            };
                            initial.push(into_concurrent_job(take_job_id(next_job_id), *more));
                        }
                    };
                    drain_initial(&mut initial, &mut next_job_id);
                    // Micro-coalesce concurrent structured JSON schema arrivals (up to 2 ms) so
                    // C=8 JSON bursts batch all 8 prompts in one pass instead of a 1+7 split, or
                    // apply Eco mode's bounded admission coalesce window to amortize fixed weight reads.
                    if initial.len() == 1 && initial[0].input.json_schema.is_some() {
                        for _ in 0..8 {
                            std::thread::sleep(Duration::from_micros(250));
                            drain_initial(&mut initial, &mut next_job_id);
                            if initial.len() >= 2 {
                                std::thread::sleep(Duration::from_micros(1000));
                                drain_initial(&mut initial, &mut next_job_id);
                                break;
                            }
                        }
                    } else if initial.len() == 1 {
                        let eco_wait = engine.power_policy().eco_coalesce_window();
                        if !eco_wait.is_zero() {
                            std::thread::sleep(eco_wait);
                            drain_initial(&mut initial, &mut next_job_id);
                        }
                    }
                    engine.run_concurrent_batch_with_control(
                        initial,
                        || {
                            let mut q = worker_queue.borrow_mut();
                            let (ref mut rx, ref mut queued) = *q;
                            drain_ready_jobs(rx, queued);
                            let Some(GpuJob::Generate(more)) = queued.pop_batch_admission(
                                gpu_job_cancelled,
                                is_control_job,
                                is_drain_control_job,
                            ) else {
                                return None;
                            };
                            Some(into_concurrent_job(take_job_id(&mut next_job_id), *more))
                        },
                        |eng| {
                            if pending_device_purge.swap(false, Ordering::AcqRel)
                                && let Err(err) = eng.purge_stale_device_caches()
                            {
                                warn!(error = %err, "failed to purge stale GPU-side caches");
                            }
                            let ctrl = {
                                let mut q = worker_queue.borrow_mut();
                                let (ref mut rx, ref mut queued) = *q;
                                drain_ready_jobs(rx, queued);
                                queued.pop_control_only(gpu_job_cancelled, is_inline_control_job)
                            };
                            if let Some(ctrl) = ctrl {
                                process_gpu_job(eng, ctrl);
                            }
                        },
                    );
                }
                other => process_gpu_job(&mut engine, other),
            }
        }
    }

    /// Moves every job already in the channel into its lane. `false` once every sender is gone.
    fn drain_ready_jobs(
        job_rx: &mut mpsc::Receiver<GpuJob>,
        queued: &mut PriorityLanes<GpuJob>,
    ) -> bool {
        loop {
            match job_rx.try_recv() {
                Ok(job) => {
                    let interactive = gpu_job_is_interactive(&job);
                    queued.push(job, interactive);
                }
                Err(mpsc::error::TryRecvError::Empty) => return true,
                Err(mpsc::error::TryRecvError::Disconnected) => return false,
            }
        }
    }

    /// Short control jobs a person waits on go in the interactive lane; background prewarms do
    /// not.
    fn gpu_job_is_interactive(job: &GpuJob) -> bool {
        match job {
            GpuJob::Generate(job) => job.interactive,
            GpuJob::Prewarm { contract, .. } => contract
                .as_deref()
                .is_some_and(RequestContract::interactive_priority),
            GpuJob::PrefillPrefix { .. } | GpuJob::Hibernate { .. } => false,
            GpuJob::DebugProfile { .. }
            | GpuJob::RecentTraces { .. }
            | GpuJob::PurgeDeviceCaches => true,
        }
    }

    /// A generation whose client already left; it is dropped before any prefill runs.
    fn gpu_job_cancelled(job: &GpuJob) -> bool {
        matches!(job, GpuJob::Generate(job) if job.stop_flag.load(Ordering::Relaxed))
    }

    fn is_control_job(job: &GpuJob) -> bool {
        !matches!(job, GpuJob::Generate(_))
    }

    /// Control jobs that do not touch `engine.concurrent` and can run safely between decode ticks.
    fn is_inline_control_job(job: &GpuJob) -> bool {
        let kind = match job {
            GpuJob::Prewarm { .. } => super::protocol::WsControlKind::Prewarm,
            GpuJob::PrefillPrefix { .. } => super::protocol::WsControlKind::PrefillPrefix,
            GpuJob::Hibernate { .. } => super::protocol::WsControlKind::Hibernate,
            GpuJob::RecentTraces { .. } => super::protocol::WsControlKind::RecentTraces,
            GpuJob::PurgeDeviceCaches => super::protocol::WsControlKind::PurgeDeviceCaches,
            GpuJob::DebugProfile { query, .. } => {
                if query.runs_inline_between_ticks() {
                    return true;
                }
                super::protocol::WsControlKind::DebugProfile
            }
            GpuJob::Generate(_) => return false,
        };
        super::protocol::is_ws_inline_control_kind(kind)
    }

    /// Control jobs that require `engine.concurrent` to be restored before running.
    fn is_drain_control_job(job: &GpuJob) -> bool {
        match job {
            GpuJob::DebugProfile { query, .. } => query.needs_batch_drain(),
            _ => false,
        }
    }

    #[cfg(test)]
    mod debug_profile_dispatch_tests {
        use super::{GpuJob, is_drain_control_job, is_inline_control_job};
        use crate::live_server::protocol::DebugProfileQuery;

        fn profile_job(query: DebugProfileQuery) -> GpuJob {
            let (reply_tx, reply_rx) = tokio::sync::oneshot::channel();
            std::mem::drop(reply_rx);
            GpuJob::DebugProfile { query, reply_tx }
        }

        #[test]
        fn counters_only_profile_query_runs_inline_without_draining_batches() {
            let counters = profile_job(DebugProfileQuery::Counters);
            assert!(is_inline_control_job(&counters));
            assert!(!is_drain_control_job(&counters));

            let full = profile_job(DebugProfileQuery::Full);
            assert!(!is_inline_control_job(&full));
            assert!(is_drain_control_job(&full));
        }
    }

    fn take_job_id(next_job_id: &mut u64) -> u64 {
        let id = *next_job_id;
        *next_job_id = id.wrapping_add(1);
        id
    }

    /// The per-token callback both decode paths run on the GPU worker: one relaxed atomic load
    /// and one channel send of a 4-byte token ID. Returns `false` to end the turn.
    fn forward_token(
        stop_flag: &AtomicBool,
        event_tx: &mpsc::UnboundedSender<StreamEvent>,
        tok_id: i32,
    ) -> bool {
        !stop_flag.load(Ordering::Relaxed) && event_tx.send(StreamEvent::Token(tok_id)).is_ok()
    }

    fn send_generate_result(
        event_tx: &mpsc::UnboundedSender<StreamEvent>,
        res: Result<GenerateSummary>,
        queue_wait_us: u64,
    ) {
        let event = match res {
            Ok(summary) => StreamEvent::Done {
                summary: Box::new(summary),
                queue_wait_us,
            },
            Err(err) => {
                error!(error = %err, "GPU generation failed");
                StreamEvent::Error(err.to_string())
            }
        };
        let _ = event_tx.send(event);
    }

    fn into_concurrent_job(job_id: u64, job: GenerateJob) -> ConcurrentJob {
        let fallback_queue_wait_us = job.enqueued_at.elapsed().as_micros() as u64;
        debug!(job_id, thinking_budget = ?job.resolved_thinking_budget, "admitting generation");
        let token_tx = job.event_tx.clone();
        let stop_flag = Arc::clone(&job.stop_flag);
        let on_token = Box::new(move |tok_id: i32, _decoded: &str| -> bool {
            forward_token(&stop_flag, &token_tx, tok_id)
        });
        let event_tx = job.event_tx;
        let on_done = Box::new(move |res: Result<GenerateSummary>| {
            let queue_wait_us = res
                .as_ref()
                .map(|s| s.queue_wait_us.max(fallback_queue_wait_us))
                .unwrap_or(fallback_queue_wait_us);
            send_generate_result(&event_tx, res, queue_wait_us);
        });
        ConcurrentJob {
            job_id,
            input: job.input,
            ext: job.ext,
            on_token,
            on_done,
            stop_flag: job.stop_flag,
            enqueued_at: job.enqueued_at,
            needs_worker_detok: false,
        }
    }

    fn process_gpu_job(engine: &mut LiveQwen4Engine, job: GpuJob) {
        match job {
            GpuJob::DebugProfile { query, reply_tx } => {
                let res = if query.runs_inline_between_ticks() {
                    engine.profile_counters()
                } else {
                    engine.profile_decode_breakdown()
                };
                let _ = reply_tx.send(res);
            }
            GpuJob::Generate(job) => process_generate_job(engine, *job),
            GpuJob::Prewarm {
                contract,
                vision_policy,
                images,
                bake_l1_tokens,
                reply_tx,
            } => {
                // Bake first so `prewarm_request` finds the new L1 state already banked.
                let baked = match &bake_l1_tokens {
                    Some(tokens) => engine.prewarm_bake_l1_prefix(contract.as_deref(), tokens),
                    None => Ok(false),
                };
                let result = baked.and_then(|baked| {
                    if baked {
                        info!("prewarm baked the bake_l1 prefix into the L1 tool state bank");
                    }
                    engine.prewarm_request_with_policy(contract.as_deref(), &vision_policy, &images)
                });
                let _ = reply_tx.send(result);
            }
            GpuJob::PrefillPrefix {
                session_id,
                tokens,
                tenant_id,
                run_id,
                run_generation,
                contract,
                cache_key,
                no_store,
                ttl_secs,
                cache_snapshot,
                reply_tx,
            } => {
                let res = engine.prefill_prefix_only_ext(&WsPrefillEngineRequest {
                    tokens: &tokens,
                    session_id: session_id.as_deref(),
                    tenant_id: tenant_id.as_deref(),
                    run_id: run_id.as_deref(),
                    run_generation,
                    contract: contract.as_deref(),
                    cache_key: cache_key.as_deref(),
                    no_store,
                    ttl_secs,
                    cache_snapshot,
                });
                let _ = reply_tx.send(res);
            }
            GpuJob::Hibernate { reply_tx } => {
                let stats = engine.hibernate_caches();
                let _ = reply_tx.send(stats);
            }
            GpuJob::RecentTraces { reply_tx } => {
                let _ = reply_tx.send(engine.recent_traces_json());
            }
            GpuJob::PurgeDeviceCaches => {
                if let Err(err) = engine.purge_stale_device_caches() {
                    warn!(error = %err, "failed to purge stale GPU-side caches");
                }
            }
        }
    }

    fn process_generate_job(engine: &mut LiveQwen4Engine, job: GenerateJob) {
        let queue_wait_us = job.enqueued_at.elapsed().as_micros() as u64;
        debug!(thinking_budget = ?job.resolved_thinking_budget, "serving generation");
        let gen_res = engine.generate_stream_ext(&job.input, &job.ext, |tok_id| {
            forward_token(&job.stop_flag, &job.event_tx, tok_id)
        });
        send_generate_result(&job.event_tx, gen_res, queue_wait_us);
    }

    async fn handle_connection(
        mut stream: TcpStream,
        readiness: Arc<ServerReadiness>,
    ) -> std::io::Result<()> {
        let _ = stream.set_nodelay(true);
        let mut carry_buf: Vec<u8> = Vec::new();
        let mut req_idx: usize = 0;
        loop {
            let recv_start = Instant::now();
            let req_res = if req_idx == 0 {
                read_http_request(&mut stream, &mut carry_buf).await
            } else {
                match tokio::time::timeout(
                    std::time::Duration::from_secs(60),
                    read_http_request(&mut stream, &mut carry_buf),
                )
                .await
                {
                    Ok(res) => res,
                    Err(_) => return Ok(()),
                }
            };
            let req = match req_res {
                Ok(Some(r)) => {
                    req_idx = req_idx.saturating_add(1);
                    r
                }
                Ok(None) => return Ok(()),
                Err(err) => {
                    write_error_json(&mut stream, err.status, err.reason, &err.message).await?;
                    return Ok(());
                }
            };
            let mut keep_alive = req.wants_keep_alive();

            if is_debug_profile_route(&req.method, &req.path) {
            let Some(state) = readiness.get_ready().await else {
                write_error_json(
                    &mut stream,
                    503,
                    "Service Unavailable",
                    "model is still loading",
                )
                .await?;
                return Ok(());
            };
            let (reply_tx, reply_rx) = oneshot::channel();
            let query = DebugProfileQuery::from_raw_path(&req.path);
            if state
                .job_tx
                .send(GpuJob::DebugProfile { query, reply_tx })
                .await
                .is_err()
            {
                write_error_json(
                    &mut stream,
                    503,
                    "Service Unavailable",
                    "GPU worker is not accepting requests",
                )
                .await?;
                return Ok(());
            }
            match reply_rx.await {
                Ok(Ok(mut payload)) => {
                    let blind = state.blind_cache.stats();
                    if let (Some(out), serde_json::Value::Object(stats)) =
                        (payload.as_object_mut(), blind.to_json())
                    {
                        out.extend(stats);
                    }
                    let resp = format_debug_profile_response(&payload);
                    stream.write_all(resp.as_bytes()).await?;
                    stream.flush().await?;
                }
                Ok(Err(err)) => {
                    error!(error = %err, "GPU debug profile failed");
                    write_error_json(
                        &mut stream,
                        500,
                        "Internal Server Error",
                        &format!("debug profile failed: {err}"),
                    )
                    .await?;
                }
                Err(_) => {
                    write_error_json(
                        &mut stream,
                        500,
                        "Internal Server Error",
                        "GPU worker dropped debug profile channel",
                    )
                    .await?;
                }
            }
            return Ok(());
        }

        let recv_us = recv_start.elapsed().as_micros() as u64;
        let path = req.path.split('?').next().unwrap_or(&req.path);
        match (req.method.as_str(), path) {
            ("OPTIONS", _) => {
                let header = format!(
                    "HTTP/1.1 204 No Content\r\n\
                     {CORS_HEADERS}\
                     Content-Length: 0\r\n\
                     Connection: close\r\n\r\n"
                );
                stream.write_all(header.as_bytes()).await?;
                stream.flush().await?;
            }
            ("GET", "/ping") => {
                let is_ready = readiness.gate.is_prefill_ready();
                let resp = format_ping_response(is_ready);
                stream.write_all(resp.as_bytes()).await?;
                stream.flush().await?;
            }
            ("GET", "/health") => {
                let Some(state) = readiness.get_ready().await else {
                    write_error_json(
                        &mut stream,
                        503,
                        "Service Unavailable",
                        "model is still loading",
                    )
                    .await?;
                    return Ok(());
                };
                let body = serde_json::to_string(&HealthPayload {
                    status: "ok",
                    decode_ready: readiness.is_decode_ready(),
                    model: &state.served_model_name,
                    vision: state.vision_enabled,
                    mtp: state.mtp_enabled,
                    mtp_steps: state.mtp_steps,
                    ssd_engram: state.ssd_engram_enabled,
                    max_seq_len: state.max_seq_len,
                    max_concurrent_slots: state.max_concurrent_slots,
                })
                .expect("serialize health payload");
                write_json_response(&mut stream, 200, "OK", &body).await?;
            }
            ("GET", "/v1/models") => {
                let Some(state) = readiness.get_ready().await else {
                    write_error_json(
                        &mut stream,
                        503,
                        "Service Unavailable",
                        "model is still loading",
                    )
                    .await?;
                    return Ok(());
                };
                let body = serde_json::to_string(&ModelsListPayload {
                    object: "list",
                    data: vec![ModelEntry {
                        id: &state.served_model_name,
                        object: "model",
                        created: unix_timestamp(),
                        owned_by: "spark-qwen4-1p1d",
                    }],
                })
                .expect("serialize models payload");
                write_json_response(&mut stream, 200, "OK", &body).await?;
            }
            ("POST", "/v1/chat/completions") => {
                let Some(state) = readiness.get_ready().await else {
                    write_error_json(
                        &mut stream,
                        503,
                        "Service Unavailable",
                        "model is still loading",
                    )
                    .await?;
                    return Ok(());
                };
                handle_chat_completions(
                    &mut stream,
                    &state,
                    &req.headers,
                    &req.body,
                    recv_us,
                    &mut keep_alive,
                )
                .await?;
            }
            ("POST", "/v1/prewarm") => {
                let Some(state) = readiness.get_ready().await else {
                    write_error_json(
                        &mut stream,
                        503,
                        "Service Unavailable",
                        "model is still loading",
                    )
                    .await?;
                    return Ok(());
                };
                keep_alive = false;
                handle_prewarm(&mut stream, &state, &req.headers, &req.body).await?;
            }
            ("POST", "/v1/admin/hibernate") => {
                let Some(state) = readiness.get_ready().await else {
                    write_error_json(
                        &mut stream,
                        503,
                        "Service Unavailable",
                        "model is still loading",
                    )
                    .await?;
                    return Ok(());
                };
                let (reply_tx, reply_rx) = oneshot::channel();
                if state
                    .job_tx
                    .send(GpuJob::Hibernate { reply_tx })
                    .await
                    .is_err()
                {
                    write_error_json(
                        &mut stream,
                        503,
                        "Service Unavailable",
                        "GPU worker is not accepting requests",
                    )
                    .await?;
                    return Ok(());
                }
                match reply_rx.await {
                    Ok(stats) => {
                        let body =
                            serde_json::to_string(&stats).expect("serialize HibernateStats");
                        write_json_response(&mut stream, 200, "OK", &body).await?;
                    }
                    Err(_) => {
                        write_error_json(
                            &mut stream,
                            500,
                            "Internal Server Error",
                            "GPU worker dropped hibernate channel",
                        )
                        .await?;
                    }
                }
            }
            ("GET", p) if super::protocol::is_ws_upgrade_path(p) => {
                // Always upgrade immediately (never HTTP 503 during cold boot): if the GPU is
                // still waking, `serve_ws_session_stream` announces `session_state: "waking"`,
                // buffers incoming `system` / `image` / latest-wins `draft` frames, and flushes
                // them the millisecond `prefill_ready` fires.
                let upgrade_resp =
                    match crate::ws_prefill::build_ws_upgrade_response(&req.headers.entries) {
                        Ok(resp) => resp,
                        Err(msg) => {
                            write_error_json(&mut stream, 400, "Bad Request", msg).await?;
                            return Ok(());
                        }
                    };
                stream.write_all(upgrade_resp.as_bytes()).await?;
                stream.flush().await?;
                let readiness_for_ws = Arc::clone(&readiness);
                crate::ws_prefill::serve_ws_session_stream(stream, async move {
                    let state = readiness_for_ws.wait_prefill_ready().await?;
                    let info = crate::ws_prefill::WsReadyInfo {
                        tokenizer: Arc::clone(&state.tokenizer),
                        model_name: state.served_model_name.clone(),
                        max_seq_len: state.max_seq_len,
                        vision_enabled: state.vision_enabled,
                    };
                    let backend: Arc<dyn crate::ws_prefill::WsSessionBackend> =
                        Arc::new(LiveWsSessionBackend { state });
                    Some((info, backend))
                })
                .await;
                return Ok(());
            }
            ("GET", "/debug/ecu") => {
                let Some(state) = readiness.get_ready().await else {
                    write_error_json(
                        &mut stream,
                        503,
                        "Service Unavailable",
                        "model is still loading",
                    )
                    .await?;
                    return Ok(());
                };
                let ecu = state.ecu_telemetry.snapshot_json();
                let body = serde_json::to_string(&ecu).expect("serialize ecu telemetry");
                write_json_response(&mut stream, 200, "OK", &body).await?;
            }
            ("GET", "/debug/kernel-coverage") => {
                if readiness.get_ready().await.is_none() {
                    write_error_json(
                        &mut stream,
                        503,
                        "Service Unavailable",
                        "model is still loading",
                    )
                    .await?;
                    return Ok(());
                }
                let cov = crate::gpu_engine::kernel_coverage_snapshot_json();
                let body = serde_json::to_string(&cov).expect("serialize kernel coverage");
                write_json_response(&mut stream, 200, "OK", &body).await?;
            }
            ("POST", "/debug/kernel-coverage/reset") => {
                if readiness.get_ready().await.is_none() {
                    write_error_json(
                        &mut stream,
                        503,
                        "Service Unavailable",
                        "model is still loading",
                    )
                    .await?;
                    return Ok(());
                }
                qwen4_kernels::global_kernel_coverage().reset_counts();
                write_json_response(&mut stream, 200, "OK", "{\"reset\":true}").await?;
            }
            ("GET", "/debug/traces/recent") => {
                let Some(state) = readiness.get_ready().await else {
                    write_error_json(
                        &mut stream,
                        503,
                        "Service Unavailable",
                        "model is still loading",
                    )
                    .await?;
                    return Ok(());
                };
                let (reply_tx, reply_rx) = oneshot::channel();
                let sent = state
                    .job_tx
                    .send(GpuJob::RecentTraces { reply_tx })
                    .await
                    .is_ok();
                match (sent, reply_rx.await) {
                    (true, Ok(traces)) => {
                        let body = serde_json::to_string(&traces).expect("serialize traces");
                        write_json_response(&mut stream, 200, "OK", &body).await?;
                    }
                    _ => {
                        write_error_json(
                            &mut stream,
                            503,
                            "Service Unavailable",
                            "GPU worker is not accepting requests",
                        )
                        .await?;
                    }
                }
            }
            ("DELETE", _) if parse_cache_run_path(path).is_some() => {
                let Some(state) = readiness.get_ready().await else {
                    write_error_json(
                        &mut stream,
                        503,
                        "Service Unavailable",
                        "model is still loading",
                    )
                    .await?;
                    return Ok(());
                };
                handle_delete_run(&mut stream, &state, &req.headers, &req.path).await?;
            }
            _ => {
                keep_alive = false;
                write_error_json(&mut stream, 404, "Not Found", "route not found").await?;
            }
        }
        // Only `/v1/chat/completions` emits `Connection: keep-alive` today; all other endpoints
        // send `Connection: close`, so close the socket unless keep-alive was explicitly preserved.
        if !keep_alive || path != "/v1/chat/completions" {
            return Ok(());
        }
        }
    }

    /// `DELETE /v1/cache/run/{run_id}` (percent-encoded) for the `x-perence-tenant-id` tenant:
    /// the run's deletion generation advances first, so no save, seal or vision-index entry
    /// admitted before it can commit afterwards; its blind erase secrets are zeroized and its
    /// vision-index entries go at once; its plaintext L2 checkpoints are evicted; and the
    /// tombstone makes every later request of the run ZDR until anything it cached has expired.
    /// `204` means every checkpoint file is gone, `202` means eviction continues in the
    /// background behind a running save, and `500` means a file could not be removed (it stays
    /// unreadable and queued, and a retried DELETE or the expiry sweep removes it).
    async fn handle_delete_run(
        stream: &mut TcpStream,
        state: &AppState,
        req_headers: &OrderedHeaders,
        raw_path: &str,
    ) -> std::io::Result<()> {
        let run_id = match parse_cache_run_path(raw_path) {
            Some(Ok(run_id)) => run_id,
            Some(Err(msg)) => return write_error_json(stream, 400, "Bad Request", msg).await,
            None => return write_error_json(stream, 404, "Not Found", "route not found").await,
        };
        let Some(tenant) = req_headers
            .iter()
            .find(|(k, _)| {
                crate::tool_routing::header_matches_suffix(k, "tenant-id", &*state.extension)
            })
            .map(|(_, t)| t.trim())
            .filter(|t| !t.is_empty())
        else {
            return write_error_json(
                stream,
                400,
                "Bad Request",
                "x-perence-tenant-id is required to delete a run",
            )
            .await;
        };
        let (deletion, dropped) = delete_run_caches_now(
            &state.run_fence,
            &state.vision_index,
            &state.blind_cache,
            (&state.session_caches, &state.run_scoped),
            tenant,
            &run_id,
            Instant::now(),
        );
        // Wake an idle GPU worker to release device images, auto-prefix pins, and DFlash2 rings.
        state.pending_device_purge.store(true, Ordering::Release);
        let _ = state.job_tx.try_send(GpuJob::PurgeDeviceCaches);
        match deletion.checkpoints {
            CheckpointEviction::Evicted(n) => info!(
                vision_index_entries = dropped,
                blind_erased = deletion.blind_erased,
                l2_checkpoints = n,
                "deleted run cache"
            ),
            // The detached thread evicts once the saver releases the store.
            CheckpointEviction::Deferred(_) => {
                info!(
                    vision_index_entries = dropped,
                    blind_erased = deletion.blind_erased,
                    "deleted run cache; L2 checkpoint eviction deferred"
                );
                stream
                    .write_all(format_accepted_response().as_bytes())
                    .await?;
                return stream.flush().await;
            }
            CheckpointEviction::Failed(err) => {
                warn!(
                    error = %err,
                    blind_erased = deletion.blind_erased,
                    "deleted run cache; L2 checkpoint eviction failed"
                );
                return write_error_json(
                    stream,
                    500,
                    "Internal Server Error",
                    "a cached checkpoint file could not be removed; retry the deletion",
                )
                .await;
            }
        }
        stream
            .write_all(format_no_content_response().as_bytes())
            .await?;
        stream.flush().await
    }

    /// Outcome of probing the L3 vision cache for a request's images.
    enum VisionProbe {
        /// `claims[i]` holds the host embedding of image `i`, or `None` when it must be decoded.
        Ready(Vec<Option<VisionClaim>>),
        /// Hash-only images the cache does not hold; already answered with `409 Conflict`.
        Answered,
    }

    /// Resolves every image URL to raw bytes + SHA-256 (or a `perence-sha256:` reference) without
    /// decoding pixels.
    fn resolve_image_urls<'a>(
        urls: impl Iterator<Item = &'a str>,
        policy: &VisionUrlPolicy,
        ext: &dyn crate::extension::RequestExtension,
    ) -> Result<Vec<VisionImageInput>> {
        let aliases = ext.vision_hash_prefix_aliases();
        urls.enumerate()
            .map(|(idx, url)| {
                resolve_image_input_with_aliases(url, policy, aliases)
                    .with_context(|| format!("failed to load image {idx} URL"))
            })
            .collect()
    }

    /// Probes the HTTP-side [`VisionHashIndex`] (never the GPU worker, which may be busy with a
    /// whole batch) and claims each indexed image's host embedding (see
    /// [`claim_vision_embeddings`]); index entries whose embedding is gone are dropped. Answers
    /// `409 Conflict` when a `perence-sha256:` reference has no live embedding, or is sent by a
    /// request that may not read caches, so the client resends those bytes.
    async fn probe_vision_cache(
        stream: &mut TcpStream,
        state: &AppState,
        admission: &EngineAdmission,
        inputs: &[VisionImageInput],
    ) -> std::io::Result<VisionProbe> {
        let plaintext_vision_read = admission.cache_read && admission.cache_key.is_none();
        let probe = claim_vision_embeddings(
            &mut state.vision_index.write().expect("vision index lock"),
            &mut crate::gpu_engine::lock_run_scoped(&state.run_scoped.vision),
            admission.tenant_id(),
            inputs,
            plaintext_vision_read,
            Instant::now(),
            SystemTime::now(),
        );
        match probe {
            Ok(cached) => Ok(VisionProbe::Ready(cached)),
            Err(missing) => {
                let resp = format_vision_cache_miss_response(&missing);
                stream.write_all(resp.as_bytes()).await?;
                stream.flush().await?;
                Ok(VisionProbe::Answered)
            }
        }
    }

    /// Records images a turn or prewarm just cached. Only images the index did not know are
    /// recorded, with this request's TTL, so an entry never outlives the engine's own copy
    /// (L3 lookups do not extend an entry's lifetime).
    fn record_vision_index(
        state: &AppState,
        admission: &EngineAdmission,
        fresh: &[([u8; 32], VisionGrid)],
    ) {
        record_fresh_vision_grids(
            &state.vision_index,
            &state.run_fence,
            admission,
            fresh,
            Instant::now(),
        );
    }

    /// What the HTTP task waits for between writes.
    enum Next {
        Event(StreamEvent),
        /// The GPU worker dropped the job's channel.
        WorkerGone,
        /// The client closed its socket; the caller returns, raising the job's stop flag.
        ClientGone,
    }

    /// The next GPU event, watching the socket meanwhile so a client that leaves while its job
    /// is still queued raises the stop flag and the GPU worker drops the job unstarted.
    /// `watch_peer` turns off once the client sends unexpected bytes, so `peek` cannot spin.
    async fn next_event(
        stream: &TcpStream,
        event_rx: &mut mpsc::UnboundedReceiver<StreamEvent>,
        watch_peer: &mut bool,
    ) -> Next {
        loop {
            let mut probe = [0u8; 1];
            tokio::select! {
                ev = event_rx.recv() => return ev.map_or(Next::WorkerGone, Next::Event),
                peeked = stream.peek(&mut probe), if *watch_peer => match peeked {
                    Ok(0) | Err(_) => return Next::ClientGone,
                    Ok(_) => *watch_peer = false,
                },
            }
        }
    }

    /// [`EngineAdmission`] for a request, checking deleted runs against the run fence and
    /// stamping live runs with the generation their cache commits are checked against.
    fn admit_request(
        state: &AppState,
        envelope: crate::tool_routing::RequestEnvelope,
        req_headers: &OrderedHeaders,
    ) -> EngineAdmission {
        EngineAdmission::new_with_ext(
            envelope,
            req_headers.iter().map(|(k, v)| (k.as_str(), v.as_str())),
            &*state.extension,
            |tenant, run_id| state.run_fence.admit(tenant, run_id, Instant::now()),
        )
    }

    async fn handle_chat_completions(
        stream: &mut TcpStream,
        state: &Arc<AppState>,
        req_headers: &OrderedHeaders,
        body: &[u8],
        recv_us: u64,
        keep_alive: &mut bool,
    ) -> std::io::Result<()> {
        let req: OpenAiChatRequest = match serde_json::from_slice(body) {
            Ok(r) => r,
            Err(err) => {
                *keep_alive = false;
                write_error_json(stream, 400, "Bad Request", &format!("invalid JSON: {err}"))
                    .await?;
                return Ok(());
            }
        };

        if req.messages.is_empty() {
            *keep_alive = false;
            write_error_json(stream, 400, "Bad Request", "messages must not be empty").await?;
            return Ok(());
        }
        let (active_tools, tool_choice) =
            match req.active_tools().and_then(|tools| Ok((tools, req.tool_choice()?))) {
                Ok(v) => v,
                Err(msg) => {
                    write_error_json(stream, 400, "Bad Request", &msg).await?;
                    return Ok(());
                }
            };

        let header_pairs = || req_headers.iter().map(|(k, v)| (k.as_str(), v.as_str()));
        // Privacy first: ZDR, cache-write and a malformed cache key are known before any tool
        // resolution or cache probe, and hold even when no PERENCE tool resolves.
        // Avoid re-parsing multi-MB base64 JSON bodies unless per-message `cache_control` hints
        // are present in the raw payload.
        let envelope = if body.windows(13).any(|w| w == b"cache_control") {
            parse_request_envelope_with_ext(header_pairs(), body, &*state.extension)
        } else {
            let view = req.to_contract_value();
            crate::RequestEnvelope::parse_with_ext(header_pairs(), Some(&view), &*state.extension)
        };
        let admission = admit_request(state, envelope, req_headers);
        let tool_hint = req.resolve_tool_hint_with_ext(header_pairs(), &*state.extension);
        let json_lookahead = req.json_schema_lookahead_with_ext(&*state.extension);
        let json_schema = super::protocol::extract_response_format_schema(req.response_format.as_ref());
        // A grammar-constrained JSON answer cannot be a tool call, so any `<tool_call>` text in it
        // is part of the JSON and must reach the client unchanged.
        let response_tools: &[ToolDefinition] =
            if json_schema.is_some() { &[] } else { &active_tools };
        let header_thinking_budget =
            match parse_thinking_budget_header_with_ext(header_pairs(), &*state.extension) {
            Ok(budget) => budget,
            Err(msg) => {
                write_error_json(stream, 400, "Bad Request", &msg).await?;
                return Ok(());
            }
        };

        let stream_mode = req.stream;
        let model_name = req
            .model
            .clone()
            .unwrap_or_else(|| state.served_model_name.clone());
        let sampling = match req.sampling_params_checked() {
            Ok(s) => s,
            Err(msg) => {
                *keep_alive = false;
                write_error_json(stream, 400, "Bad Request", &msg).await?;
                return Ok(());
            }
        };
        let max_tokens = req.effective_max_tokens();
        let include_usage = req.stream_options.as_ref().is_some_and(|o| o.include_usage);
        let stop_sequences = req.stop.clone().map(|s| s.into_vec()).unwrap_or_default();
        let tools_json = (!active_tools.is_empty())
            .then(|| serde_json::to_string(&active_tools).expect("serialize tool definitions"));
        let encode_opts = ChatEncodeOptions {
            add_generation_prompt: true,
            enable_thinking: req.effective_enable_thinking(),
            reasoning_effort: req.effective_reasoning_effort(),
            preserve_thinking: req.effective_preserve_thinking(),
            tool_choice,
        };

        // Chat-template encoding and image URL resolution run off the Tokio reactor and off the
        // GPU worker thread. Images are only hashed here; pixels are decoded after the cache probe.
        let vision_enabled = state.vision_enabled;
        let url_policy = state.url_policy.clone();
        let ext_for_images = Arc::clone(&state.extension);
        let mut messages_for_prep = req.messages;
        super::protocol::append_json_schema_instruction(&mut messages_for_prep, req.response_format.as_ref());
        let tools_for_prep = active_tools.clone();
        let resolved = tokio::task::spawn_blocking(move || {
            let t_template = Instant::now();
            let tools_opt = (!tools_for_prep.is_empty()).then_some(tools_for_prep.as_slice());
            let encoded =
                Qwen4ChatEncoder::encode_segments(&messages_for_prep, tools_opt, &encode_opts)
                    .map_err(|e| anyhow!(e))?;
            if !encoded.images.is_empty() && !vision_enabled {
                anyhow::bail!(
                    "request contains {} image(s), but server was started without vision support",
                    encoded.images.len()
                );
            }
            let prep_template_us = t_template.elapsed().as_micros() as u64;
            let t_images = Instant::now();
            let inputs = resolve_image_urls(
                encoded.images.iter().map(|i| i.url.as_str()),
                &url_policy,
                &*ext_for_images,
            )?;
            Ok((
                encoded,
                inputs,
                prep_template_us,
                t_images.elapsed().as_micros() as u64,
            ))
        })
        .await;
        let (encoded, vision_inputs, prep_template_us, resolve_us) = match resolved {
            Ok(Ok(v)) => v,
            Ok(Err(err)) => {
                write_error_json(stream, 400, "Bad Request", &format!("{err:#}")).await?;
                return Ok(());
            }
            Err(join_err) => {
                write_error_json(
                    stream,
                    500,
                    "Internal Server Error",
                    &format!("prompt preparation task failed: {join_err}"),
                )
                .await?;
                return Ok(());
            }
        };

        let t_probe = Instant::now();
        let claims = match probe_vision_cache(stream, state, &admission, &vision_inputs).await? {
            VisionProbe::Ready(claims) => claims,
            VisionProbe::Answered => return Ok(()),
        };
        let probe_us = t_probe.elapsed().as_micros() as u64;
        let index_misses: Vec<bool> = claims.iter().map(Option::is_none).collect();

        let max_image_pixels = state.max_image_pixels;
        let max_seq_len = state.max_seq_len;
        let tok_ref = Arc::clone(&state.tokenizer);
        let prepared = tokio::task::spawn_blocking(move || {
            let t_decode = Instant::now();
            let images = prepare_images(&vision_inputs, &claims, max_image_pixels)?;
            let mut tokens = encoded.to_tokens(&tok_ref);
            let grids: Vec<(usize, usize, usize)> = images.iter().map(|im| im.grid_thw).collect();
            if !grids.is_empty() {
                tokens = expand_image_pad_tokens(&tokens, &grids, IMAGE_PAD_ID, 2)
                    .map_err(|e| anyhow!(e))?;
            }
            if tokens.len() >= max_seq_len {
                anyhow::bail!(
                    "prompt length {} reaches or exceeds max_seq_len {}",
                    tokens.len(),
                    max_seq_len
                );
            }
            let (pos_t, pos_h, pos_w) = compute_mrope_positions(&tokens, &grids, IMAGE_PAD_ID, 2);
            // The engine only needs each image's SHA-256, so the raw bytes are dropped here.
            let image_hashes: Vec<VisionImageInput> = vision_inputs
                .iter()
                .map(|v| VisionImageInput::HashRef(v.sha256()))
                .collect();
            let fresh_grids: Vec<([u8; 32], VisionGrid)> = vision_inputs
                .iter()
                .zip(&grids)
                .zip(&index_misses)
                .filter(|(_, miss)| **miss)
                .map(|((v, grid), _)| (v.sha256(), *grid))
                .collect();
            Ok((
                GenerateInput {
                    prompt_tokens: tokens,
                    pos_t,
                    pos_h,
                    pos_w,
                    images,
                    sampling,
                    max_tokens,
                    tool_hint,
                    json_lookahead,
                    json_schema,
                },
                (image_hashes, claims),
                fresh_grids,
                encoded.effective_effort,
                t_decode.elapsed().as_micros() as u64,
            ))
        })
        .await;

        let (gen_input, (image_hashes, vision_claims), fresh_grids, effective_effort, decode_us) = match prepared {
            Ok(Ok(v)) => v,
            Ok(Err(err)) => {
                write_error_json(stream, 400, "Bad Request", &format!("{err:#}")).await?;
                return Ok(());
            }
            Err(join_err) => {
                write_error_json(
                    stream,
                    500,
                    "Internal Server Error",
                    &format!("prompt preparation task failed: {join_err}"),
                )
                .await?;
                return Ok(());
            }
        };

        let resolved_thinking_budget = super::protocol::clamp_default_thinking_budget_for_request(
            resolve_thinking_budget(effective_effort, req.thinking_budget, header_thinking_budget),
            gen_input.max_tokens,
            gen_input.json_schema.is_some(),
            tools_json.is_some(),
            req.thinking_budget.is_some() || header_thinking_budget.is_some(),
        );
        let req_num = state.next_req_id.fetch_add(1, Ordering::Relaxed);
        let completion_id = format!("chatcmpl-{req_num}");
        let created = unix_timestamp();
        let mut prep_timing = HttpPrepTiming {
            recv_us,
            prep_template_us,
            image_prep_us: resolve_us + probe_us + decode_us,
            queue_wait_us: 0,
        };

        let (event_tx, mut event_rx) = mpsc::unbounded_channel();
        let stop_flag = Arc::new(AtomicBool::new(false));
        let _stop_on_exit = StopOnDrop(Arc::clone(&stop_flag));
        let mut consumer = TokenStreamConsumer::new(
            Arc::clone(&state.tokenizer),
            stop_sequences,
            effective_effort != ReasoningEffort::Off,
            response_tools,
        );
        let job = GpuJob::Generate(Box::new(GenerateJob {
            input: gen_input,
            ext: GenerateRequestExt {
                contract: admission.contract.clone(),
                priority: admission.priority,
                tools_json,
                // Without plaintext cache reads (ZDR, deleted run, or blind-key) the engine gets
                // no image hashes, so it neither looks up nor stores plaintext L3/VRAM embeddings.
                vision_inputs: (!image_hashes.is_empty()
                    && admission.cache_read
                    && admission.cache_key.is_none())
                .then_some(image_hashes),
                request_id: Some(completion_id.clone()),
                blind_cache_key: admission.cache_key.clone(),
                cache_turn: admission.cache_turn,
                final_turn: admission.final_turn,
                thinking_budget_soft: resolved_thinking_budget.map(|b| b.soft_tokens),
                thinking_budget_hard: resolved_thinking_budget.map(|b| b.hard_tokens),
                generic_prefix_cache_ttl_secs: (admission.contract.is_none()
                    && admission.cache_read
                    && admission.cache_key.is_none())
                .then(|| {
                    admission
                        .cache_ttl()
                        .map(|d| d.as_secs())
                        .unwrap_or(crate::tool_routing::MAX_EPHEMERAL_CACHE_TTL_SECS)
                }),
                generic_prefix_cache_write: admission.contract.is_none()
                    && admission.cache_write
                    && admission.cache_key.is_none(),
                // The resolved owner of everything a contract-less request may cache.
                generic_prefix_cache_tenant: admission
                    .contract
                    .is_none()
                    .then(|| admission.generic_tenant.clone())
                    .flatten(),
                generic_run_id: admission
                    .contract
                    .is_none()
                    .then(|| admission.generic_run.clone())
                    .flatten(),
                run_generation: admission.run_generation,
                vision_claims,
            },
            enqueued_at: Instant::now(),
            event_tx,
            stop_flag: Arc::clone(&stop_flag),
            interactive: admission.interactive,
            resolved_thinking_budget,
        }));
        // Turn telemetry is exported here, once the HTTP task knows the final `finish_reason`.
        let export_telemetry =
            |finish_reason: &'static str, summary: &GenerateSummary, queue_wait_us: u64| {
                export_turn_telemetry(
                    &state.telemetry_tx,
                    TurnTelemetryRecord {
                        request_id: completion_id.clone(),
                        finish_reason,
                        queue_wait_us,
                        summary: summary.clone(),
                    },
                );
            };

        if state.job_tx.send(job).await.is_err() {
            write_error_json(
                stream,
                503,
                "Service Unavailable",
                "GPU worker is not accepting requests",
            )
            .await?;
            return Ok(());
        }
        // A declared final turn closes its blind run and session pattern ring however this
        // handler exits: normal finish, worker error, worker gone or client disconnect.
        let _final_turn = FinalTurnFinalizer::arm(
            &state.blind_cache,
            &state.session_patterns,
            admission.contract.as_ref(),
            admission.cache_key.as_ref(),
            admission.final_turn,
        );

        if stream_mode {
            // Defer HTTP 200 OK + initial role chunk until the first Token or Done event arrives
            // so immediate GPU errors return a real HTTP 500 JSON error instead of a broken 200 OK
            // SSE stream, and coalesce headers + role + first token burst into one write syscall.
            let mut headers_sent = false;
            let mut streamed_tool_indices: std::collections::HashSet<usize> =
                std::collections::HashSet::new();
            let mut next_tool_idx = 0usize;
            let mut watch_peer = true;
            let append_sse_chunk = |out_buf: &mut Vec<u8>, chunk: &StreamChunkPayload| {
                let json = serde_json::to_string(chunk).expect("serialize sse chunk");
                let mut frame = Vec::with_capacity(json.len() + 8);
                frame.extend_from_slice(b"data: ");
                frame.extend_from_slice(json.as_bytes());
                frame.extend_from_slice(b"\n\n");
                out_buf.extend_from_slice(&encode_http_chunk(&frame));
            };
            let ensure_headers_and_role = |out_buf: &mut Vec<u8>, sent: &mut bool, ka: bool| {
                if !*sent {
                    *sent = true;
                    out_buf.extend_from_slice(
                        format_sse_response_headers_keep_alive(ka).as_bytes(),
                    );
                    let role_chunk = StreamChunkPayload {
                        id: completion_id.clone(),
                        object: "chat.completion.chunk",
                        created,
                        model: model_name.clone(),
                        choices: vec![StreamChoicePayload {
                            index: 0,
                            delta: StreamDeltaPayload {
                                role: Some("assistant"),
                                ..Default::default()
                            },
                            finish_reason: None,
                        }],
                        usage: None,
                    };
                    append_sse_chunk(out_buf, &role_chunk);
                }
            };
            loop {
                let ev = match next_event(stream, &mut event_rx, &mut watch_peer).await {
                    Next::Event(ev) => ev,
                    Next::WorkerGone => break,
                    Next::ClientGone => {
                        *keep_alive = false;
                        return Ok(());
                    }
                };
                // Coalesce any additional tokens already buffered in `event_rx` (e.g., from a
                // speculative verify block) into a single SSE write burst.
                let mut batch = vec![ev];
                if matches!(batch[0], StreamEvent::Token(_)) {
                    while let Ok(more) = event_rx.try_recv() {
                        let is_tok = matches!(more, StreamEvent::Token(_));
                        batch.push(more);
                        if !is_tok {
                            break;
                        }
                    }
                }
                // Emit one SSE `data:` frame per accepted token inside a single `wire_buf` write
                // (zero extra syscalls) so clients observe per-token inter-token latency (~0.1 ms
                // for speculative burst tokens 2..N instead of whole-round 6.5 ms bursts).
                let mut token_frames: Vec<(String, String)> = Vec::with_capacity(batch.len());
                let mut combined_tool_deltas = Vec::new();
                let mut combined_tool_calls = Vec::new();
                let mut first_tool_err: Option<String> = None;
                let mut finished = None;
                for item in batch {
                    match item {
                        StreamEvent::Token(tok_id) => {
                            let (parsed, hit_stop) = consumer.push_token(tok_id);
                            if hit_stop {
                                stop_flag.store(true, Ordering::Relaxed);
                            }
                            if first_tool_err.is_none() {
                                first_tool_err = parsed.tool_call_errors.into_iter().next();
                            }
                            if !parsed.reasoning_content.is_empty() || !parsed.content.is_empty() {
                                token_frames.push((parsed.reasoning_content, parsed.content));
                            }
                            combined_tool_deltas.extend(parsed.tool_call_deltas);
                            combined_tool_calls.extend(parsed.tool_calls);
                        }
                        StreamEvent::Done {
                            summary,
                            queue_wait_us,
                        } => {
                            let (tail, finish_reason) = consumer.finish(summary.finish_reason);
                            if first_tool_err.is_none() {
                                first_tool_err = tail.tool_call_errors.into_iter().next();
                            }
                            if !tail.reasoning_content.is_empty() || !tail.content.is_empty() {
                                token_frames.push((tail.reasoning_content, tail.content));
                            }
                            combined_tool_deltas.extend(tail.tool_call_deltas);
                            combined_tool_calls.extend(tail.tool_calls);
                            finished = Some((finish_reason, summary, queue_wait_us));
                        }
                        StreamEvent::Error(err_msg) => {
                            *keep_alive = false;
                            if !headers_sent {
                                return write_error_json(
                                    stream,
                                    500,
                                    "Internal Server Error",
                                    &err_msg,
                                )
                                .await;
                            }
                            return write_sse_error(stream, &err_msg).await;
                        }
                    }
                }
                if let Some(err) = first_tool_err {
                    *keep_alive = false;
                    let msg = invalid_tool_call_message(&err);
                    if !headers_sent {
                        return write_error_json(stream, 500, "Internal Server Error", &msg).await;
                    }
                    return write_sse_error(stream, &msg).await;
                }
                let mut wire_buf = Vec::new();
                ensure_headers_and_role(&mut wire_buf, &mut headers_sent, *keep_alive);
                for (reasoning, content) in token_frames {
                    let chunk = StreamChunkPayload {
                        id: completion_id.clone(),
                        object: "chat.completion.chunk",
                        created,
                        model: model_name.clone(),
                        choices: vec![StreamChoicePayload {
                            index: 0,
                            delta: StreamDeltaPayload {
                                role: None,
                                reasoning_content: (!reasoning.is_empty()).then_some(reasoning),
                                content: (!content.is_empty()).then_some(content),
                                tool_calls: None,
                            },
                            finish_reason: None,
                        }],
                        usage: None,
                    };
                    append_sse_chunk(&mut wire_buf, &chunk);
                }
                for td in combined_tool_deltas {
                    streamed_tool_indices.insert(td.index);
                    next_tool_idx = next_tool_idx.max(td.index + 1);
                    let tc_chunk = StreamChunkPayload {
                        id: completion_id.clone(),
                        object: "chat.completion.chunk",
                        created,
                        model: model_name.clone(),
                        choices: vec![StreamChoicePayload {
                            index: 0,
                            delta: StreamDeltaPayload {
                                role: None,
                                reasoning_content: None,
                                content: None,
                                tool_calls: Some(vec![StreamToolCallDelta {
                                    index: td.index,
                                    id: td.id.clone(),
                                    kind: td.id.as_ref().map(|_| "function"),
                                    function: super::protocol::StreamToolCallFunctionDelta {
                                        name: td.name,
                                        arguments: td.arguments_delta,
                                    },
                                }]),
                            },
                            finish_reason: None,
                        }],
                        usage: None,
                    };
                    append_sse_chunk(&mut wire_buf, &tc_chunk);
                }
                for tc in combined_tool_calls {
                    // Only emit the monolithic tool call if it wasn't already streamed incrementally.
                    let idx_from_id = tc
                        .id
                        .strip_prefix("call_")
                        .and_then(|s| s.parse::<usize>().ok());
                    if idx_from_id.is_some_and(|i| streamed_tool_indices.contains(&i)) {
                        continue;
                    }
                    let tc_chunk = StreamChunkPayload {
                        id: completion_id.clone(),
                        object: "chat.completion.chunk",
                        created,
                        model: model_name.clone(),
                        choices: vec![StreamChoicePayload {
                            index: 0,
                            delta: StreamDeltaPayload {
                                role: None,
                                reasoning_content: None,
                                content: None,
                                tool_calls: Some(vec![StreamToolCallDelta {
                                    index: next_tool_idx,
                                    id: Some(tc.id),
                                    kind: Some("function"),
                                    function: super::protocol::StreamToolCallFunctionDelta {
                                        name: Some(tc.name),
                                        arguments: tc.arguments_json,
                                    },
                                }]),
                            },
                            finish_reason: None,
                        }],
                        usage: None,
                    };
                    next_tool_idx += 1;
                    append_sse_chunk(&mut wire_buf, &tc_chunk);
                }
                if let Some((finish_reason, summary, queue_wait_us)) = finished {
                    export_telemetry(finish_reason, &summary, queue_wait_us);
                    record_vision_index(state, &admission, &fresh_grids);
                    let finish_chunk = StreamChunkPayload {
                        id: completion_id.clone(),
                        object: "chat.completion.chunk",
                        created,
                        model: model_name.clone(),
                        choices: vec![StreamChoicePayload {
                            index: 0,
                            delta: StreamDeltaPayload::default(),
                            finish_reason: Some(finish_reason),
                        }],
                        usage: None,
                    };
                    append_sse_chunk(&mut wire_buf, &finish_chunk);

                    if include_usage {
                        prep_timing.queue_wait_us = queue_wait_us;
                        let usage_chunk = StreamChunkPayload {
                            id: completion_id.clone(),
                            object: "chat.completion.chunk",
                            created,
                            model: model_name.clone(),
                            choices: Vec::new(),
                            usage: Some(usage_from_summary(&summary, prep_timing.to_http_phase())),
                        };
                        append_sse_chunk(&mut wire_buf, &usage_chunk);
                    }
                    wire_buf.extend_from_slice(&encode_http_chunk(b"data: [DONE]\n\n"));
                    wire_buf.extend_from_slice(b"0\r\n\r\n");
                    stream.write_all(&wire_buf).await?;
                    stream.flush().await?;
                    return Ok(());
                }
                if !wire_buf.is_empty() {
                    stream.write_all(&wire_buf).await?;
                    stream.flush().await?;
                }
            }

            // The worker dropped the job without a final event, so the answer is incomplete.
            *keep_alive = false;
            if !headers_sent {
                write_error_json(stream, 500, "Internal Server Error", WORKER_GONE).await?;
            } else {
                write_sse_error(stream, WORKER_GONE).await?;
            }
        } else {
            let mut reasoning = String::new();
            let mut content = String::new();
            let mut tool_calls: Vec<ToolCallPayload> = Vec::new();
            let mut finish_reason = "stop";
            let mut summary = Box::<GenerateSummary>::default();

            let mut watch_peer = true;
            loop {
                let ev = match next_event(stream, &mut event_rx, &mut watch_peer).await {
                    Next::Event(ev) => ev,
                    Next::WorkerGone => {
                        write_error_json(stream, 500, "Internal Server Error", WORKER_GONE).await?;
                        return Ok(());
                    }
                    Next::ClientGone => return Ok(()),
                };
                let (parsed, done) = match ev {
                    StreamEvent::Token(tok_id) => {
                        let (parsed, hit_stop) = consumer.push_token(tok_id);
                        if hit_stop {
                            stop_flag.store(true, Ordering::Relaxed);
                        }
                        (parsed, false)
                    }
                    StreamEvent::Done {
                        summary: s,
                        queue_wait_us,
                    } => {
                        let (tail, fr) = consumer.finish(s.finish_reason);
                        export_telemetry(fr, &s, queue_wait_us);
                        record_vision_index(state, &admission, &fresh_grids);
                        finish_reason = fr;
                        summary = s;
                        prep_timing.queue_wait_us = queue_wait_us;
                        (tail, true)
                    }
                    StreamEvent::Error(err_msg) => {
                        write_error_json(stream, 500, "Internal Server Error", &err_msg).await?;
                        return Ok(());
                    }
                };
                if let Some(err) = parsed.tool_call_errors.first() {
                    let msg = invalid_tool_call_message(err);
                    write_error_json(stream, 500, "Internal Server Error", &msg).await?;
                    return Ok(());
                }
                reasoning.push_str(&parsed.reasoning_content);
                content.push_str(&parsed.content);
                for tc in parsed.tool_calls {
                    tool_calls.push(ToolCallPayload {
                        id: tc.id,
                        kind: "function",
                        function: ToolCallFunctionPayload {
                            name: tc.name,
                            arguments: tc.arguments_json,
                        },
                    });
                }
                if done {
                    break;
                }
            }

            let message_content = if content.is_empty() && !tool_calls.is_empty() {
                None
            } else {
                Some(content)
            };

            let resp = CompletionResponsePayload {
                id: completion_id,
                object: "chat.completion",
                created,
                model: model_name,
                choices: vec![CompletionChoicePayload {
                    index: 0,
                    message: AssistantMessagePayload {
                        role: "assistant",
                        content: message_content,
                        reasoning_content: (!reasoning.is_empty()).then_some(reasoning),
                        tool_calls: (!tool_calls.is_empty()).then_some(tool_calls),
                    },
                    finish_reason,
                }],
                usage: usage_from_summary(&summary, prep_timing.to_http_phase()),
            };
            let payload = serde_json::to_string(&resp).expect("serialize chat completion");
            let mut extra_headers = format_perence_telemetry_headers_with_decode_stats(
                summary.ttft_ms,
                summary.decode_tps,
                summary.state_restore_ms,
                summary.prefix_reused_tokens,
                &summary.decode_stats,
            );
            extra_headers.push_str(&format_perence_cache_headers(
                summary.prefix_reused_tokens + summary.session_cache_reused_tokens,
                summary.vision_cache_hits,
            ));
            let header = format_json_response_head_keep_alive(
                200,
                "OK",
                &extra_headers,
                payload.len(),
                *keep_alive,
            );
            let mut resp_buf = Vec::with_capacity(header.len() + payload.len());
            resp_buf.extend_from_slice(header.as_bytes());
            resp_buf.extend_from_slice(payload.as_bytes());
            stream.write_all(&resp_buf).await?;
            stream.flush().await?;
        }

        Ok(())
    }

    fn format_sha256_hex(bytes: &[u8; 32]) -> String {
        let mut out = String::with_capacity(64);
        for b in bytes {
            use std::fmt::Write as _;
            let _ = write!(&mut out, "{b:02x}");
        }
        out
    }

    /// Production [`crate::ws_prefill::WsSessionBackend`] backing `/v1/ws`, `/v1/ws/prefill`,
    /// and `/v1/ws/session` on top of `qwen4_live_server`'s GPU worker queue.
    struct LiveWsSessionBackend {
        state: Arc<AppState>,
    }

    impl crate::ws_prefill::WsSessionBackend for LiveWsSessionBackend {
        fn prefill(
            &self,
            req: crate::ws_prefill::WsPrefillDispatch,
        ) -> std::pin::Pin<
            Box<dyn std::future::Future<Output = Result<PrefixPrefillStats, String>> + Send + '_>,
        > {
            Box::pin(async move {
                let tenant_scope = req.tenant_id.as_deref().unwrap_or("__generic__");
                let run_scope = req.run_id.as_deref().unwrap_or("__generic_turns__");
                let run_admission =
                    self.state
                        .run_fence
                        .admit(tenant_scope, run_scope, Instant::now());
                let deleted_run = run_admission == qwen4_cache::RunAdmission::Deleted;
                let run_generation = match run_admission {
                    qwen4_cache::RunAdmission::Live(generation) => generation,
                    qwen4_cache::RunAdmission::Deleted => qwen4_cache::RunGeneration::default(),
                };
                let (reply_tx, reply_rx) = oneshot::channel();
                let job = GpuJob::PrefillPrefix {
                    session_id: req.session_id,
                    tokens: req.tokens,
                    tenant_id: req.tenant_id,
                    run_id: req.run_id,
                    run_generation,
                    contract: req.contract,
                    cache_key: req.cache_key,
                    no_store: req.no_store || deleted_run,
                    ttl_secs: req.ttl_secs,
                    cache_snapshot: req.cache_snapshot && !deleted_run,
                    reply_tx,
                };
                if self.state.job_tx.send(job).await.is_err() {
                    return Err("GPU worker is not accepting requests".to_string());
                }
                match reply_rx.await {
                    Ok(Ok(stats)) => Ok(stats),
                    Ok(Err(err)) => Err(format!("{err:#}")),
                    Err(_) => Err("GPU worker dropped prefill channel".to_string()),
                }
            })
        }

        fn prewarm_image(
            &self,
            req: crate::ws_prefill::WsImageDispatch,
        ) -> std::pin::Pin<
            Box<
                dyn std::future::Future<Output = Result<crate::ws_prefill::WsImageAckStats, String>>
                    + Send
                    + '_,
            >,
        > {
            Box::pin(async move {
                if !self.state.vision_enabled {
                    return Err("server was started without vision support".to_string());
                }
                if req.no_store {
                    return Err("image prewarm is forbidden when no_store is enabled".to_string());
                }
                let url = match (req.url.as_deref(), req.sha256.as_deref()) {
                    (Some(u), _) if !u.trim().is_empty() => u.trim().to_string(),
                    (_, Some(h)) if !h.trim().is_empty() => {
                        let clean = h.trim();
                        if clean.starts_with("perence-sha256:") {
                            clean.to_string()
                        } else {
                            format!("perence-sha256:{clean}")
                        }
                    }
                    _ => return Err("image frame requires either `url` or `sha256`".to_string()),
                };

                let url_policy = self.state.url_policy.clone();
                let ext = Arc::clone(&self.state.extension);
                let max_image_pixels = self.state.max_image_pixels;
                let inputs = tokio::task::spawn_blocking(move || {
                    resolve_image_urls(std::iter::once(url.as_str()), &url_policy, &*ext)
                })
                .await
                .map_err(|e| format!("image resolve join error: {e}"))?
                .map_err(|e| format!("{e:#}"))?;
                let first = inputs
                    .into_iter()
                    .next()
                    .ok_or_else(|| "no image resolved".to_string())?;
                let sha = first.sha256();
                let sha_hex = format_sha256_hex(&sha);

                let cached = self
                    .state
                    .vision_index
                    .read()
                    .expect("vision index read")
                    .lookup(req.tenant_id.as_deref(), &sha, Instant::now())
                    .is_some();
                if cached {
                    return Ok(crate::ws_prefill::WsImageAckStats {
                        sha256: sha_hex,
                        cached: true,
                        encode_ms: 0.0,
                    });
                }

                let decoded = tokio::task::spawn_blocking(move || {
                    prepare_images(&[first], &[None], max_image_pixels)
                })
                .await
                .map_err(|e| format!("image decode join error: {e}"))?
                .map_err(|e| format!("{e:#}"))?;
                let img = decoded
                    .into_iter()
                    .next()
                    .ok_or_else(|| "failed to decode image".to_string())?;
                let grid = img.grid_thw;

                let tenant_scope = req.tenant_id.as_deref().unwrap_or("__generic__");
                let run_scope = req.run_id.as_deref().unwrap_or("__generic_turns__");
                let run_generation = match self.state.run_fence.admit(
                    tenant_scope,
                    run_scope,
                    Instant::now(),
                ) {
                    qwen4_cache::RunAdmission::Live(generation) => generation,
                    qwen4_cache::RunAdmission::Deleted => {
                        return Err("run has been deleted".to_string());
                    }
                };
                let vision_policy = crate::gpu_engine::VisionCachePolicy::for_prewarm_scoped(
                    None,
                    req.tenant_id.as_deref(),
                    req.run_id.as_deref(),
                    Some(req.ttl_secs.max(1)),
                    run_generation,
                    req.cache_key.is_some(),
                );
                let (reply_tx, reply_rx) = oneshot::channel();
                let job = GpuJob::Prewarm {
                    contract: None,
                    vision_policy,
                    images: vec![(sha, img)],
                    bake_l1_tokens: None,
                    reply_tx,
                };
                if self.state.job_tx.send(job).await.is_err() {
                    return Err("GPU worker is not accepting requests".to_string());
                }
                let stats = match reply_rx.await {
                    Ok(Ok(s)) => s,
                    Ok(Err(err)) => return Err(format!("{err:#}")),
                    Err(_) => return Err("GPU worker dropped prewarm channel".to_string()),
                };
                if stats.images_stored > 0 || stats.images_already_cached > 0 {
                    let expires_at = Instant::now() + Duration::from_secs(req.ttl_secs.max(1));
                    let mut idx = self.state.vision_index.write().expect("vision index write");
                    idx.insert(
                        req.tenant_id.as_deref(),
                        sha,
                        grid,
                        req.run_id.as_deref(),
                        expires_at,
                    );
                }
                Ok(crate::ws_prefill::WsImageAckStats {
                    sha256: sha_hex,
                    cached: stats.images_already_cached > 0 && stats.images_encoded == 0,
                    encode_ms: stats.vision_ms,
                })
            })
        }

        fn commit(
            &self,
            req: crate::ws_prefill::WsCommitDispatch,
        ) -> std::pin::Pin<
            Box<
                dyn std::future::Future<
                        Output = Result<
                            mpsc::UnboundedReceiver<crate::ws_prefill::WsCommitEvent>,
                            String,
                        >,
                    > + Send
                    + '_,
            >,
        > {
            Box::pin(async move {
                let started = Instant::now();
                let mut sampling = crate::qwen4_sampler::SamplingParams::default();
                if let Some(t) = req.temperature {
                    sampling.temperature = t;
                }
                if let Some(p) = req.top_p {
                    sampling.top_p = p;
                }
                if let Some(k) = req.top_k {
                    sampling.top_k = k.max(0) as usize;
                }
                if let Some(m) = req.min_p {
                    sampling.min_p = m;
                }
                if let Some(rp) = req.repetition_penalty {
                    sampling.repetition_penalty = rp;
                }
                if let Some(pp) = req.presence_penalty {
                    sampling.presence_penalty = pp;
                }
                if let Some(seed) = req.seed {
                    sampling.seed = seed;
                }

                let json_schema =
                    super::protocol::extract_response_format_schema(req.response_format.as_ref());
                let active_tools = req.tools.unwrap_or_default();
                let response_tools = if json_schema.is_some() {
                    Vec::new()
                } else {
                    active_tools.clone()
                };
                let tools_json = (!active_tools.is_empty())
                    .then(|| serde_json::to_string(&active_tools).expect("serialize WS tools"));

                let effective_effort = req.effective_effort;
                let max_tokens = req.max_tokens.unwrap_or(2048);
                let explicit_budget: Option<usize> = match req.thinking_budget.as_deref() {
                    Some(raw) => Some(raw.trim().parse::<usize>().map_err(|_| {
                        format!(
                            "thinking_budget must be a non-negative integer, got {raw:?}"
                        )
                    })?),
                    None => None,
                };
                let resolved_thinking_budget =
                    super::protocol::clamp_default_thinking_budget_for_request(
                        resolve_thinking_budget(effective_effort, explicit_budget, None),
                        max_tokens,
                        json_schema.is_some(),
                        tools_json.is_some(),
                        explicit_budget.is_some(),
                    );

                let blind_cache_key = match req.cache_key.as_deref() {
                    Some(raw) => Some(
                        crate::tool_routing::BlindCacheKey::parse(raw)
                            .ok_or_else(|| "invalid cache_key: expected 44-char base64".to_string())?,
                    ),
                    None => None,
                };
                let tenant_scope = req.tenant_id.as_deref().unwrap_or("__generic__");
                let run_scope = req.run_id.as_deref().unwrap_or("__generic_turns__");
                let run_admission =
                    self.state
                        .run_fence
                        .admit(tenant_scope, run_scope, Instant::now());
                let deleted_run = run_admission == qwen4_cache::RunAdmission::Deleted;
                let run_generation = match run_admission {
                    qwen4_cache::RunAdmission::Live(generation) => generation,
                    qwen4_cache::RunAdmission::Deleted => qwen4_cache::RunGeneration::default(),
                };
                let allow_cache_read = !req.no_store && !deleted_run;
                let allow_cache_write = allow_cache_read && blind_cache_key.is_none();
                let json_lookahead = req.response_format.as_ref().and_then(|rf| {
                    crate::JsonSchemaLookahead::from_response_format_with_ext(
                        rf,
                        &*self.state.extension,
                    )
                });

                let (prompt_tokens, pos_t, pos_h, pos_w, images, vision_inputs, vision_claims) =
                    if req.image_urls.is_empty() {
                        let (pos_t, pos_h, pos_w) =
                            compute_mrope_positions(&req.prompt_tokens, &[], IMAGE_PAD_ID, 2);
                        (
                            req.prompt_tokens,
                            pos_t,
                            pos_h,
                            pos_w,
                            Vec::new(),
                            None,
                            Vec::new(),
                        )
                    } else {
                        if !self.state.vision_enabled {
                            return Err("commit contains attached images, but server was started without vision support".to_string());
                        }
                        let image_urls = req.image_urls;
                        let url_policy = self.state.url_policy.clone();
                        let ext_for_images = Arc::clone(&self.state.extension);
                        let resolved_inputs = tokio::task::spawn_blocking(move || {
                            super::protocol::resolve_image_urls_for_ws(
                                image_urls.iter().map(String::as_str),
                                &url_policy,
                                &*ext_for_images,
                            )
                        })
                        .await
                        .map_err(|e| format!("WS image resolve join error: {e}"))?
                        .map_err(|e| format!("{e:#}"))?;

                        let plaintext_vision_read = allow_cache_read && blind_cache_key.is_none();
                        let claims = super::protocol::claim_vision_embeddings(
                            &mut self.state.vision_index.write().expect("vision index lock"),
                            &mut crate::gpu_engine::lock_run_scoped(&self.state.run_scoped.vision),
                            req.tenant_id.as_deref(),
                            &resolved_inputs,
                            plaintext_vision_read,
                            Instant::now(),
                            SystemTime::now(),
                        )
                        .map_err(|missing| {
                            format!(
                                "attached image cache miss for {} hash reference(s); resend bytes",
                                missing.len()
                            )
                        })?;

                        let max_image_pixels = self.state.max_image_pixels;
                        let max_seq_len = self.state.max_seq_len;
                        let raw_prompt_tokens = req.prompt_tokens;
                        let spliced = tokio::task::spawn_blocking(move || {
                            let res = super::protocol::splice_ws_commit_images(
                                raw_prompt_tokens,
                                &resolved_inputs,
                                &claims,
                                max_image_pixels,
                                max_seq_len,
                            )?;
                            Ok::<_, anyhow::Error>((res, claims))
                        })
                        .await
                        .map_err(|e| format!("WS image decode join error: {e}"))?
                        .map_err(|e| format!("{e:#}"))?;

                        let (spliced, claims) = spliced;
                        if allow_cache_write && !spliced.fresh_grids.is_empty() {
                            let expires_at =
                                Instant::now() + Duration::from_secs(req.ttl_secs.max(1));
                            let mut idx =
                                self.state.vision_index.write().expect("vision index write");
                            for (sha, grid) in &spliced.fresh_grids {
                                idx.insert(
                                    req.tenant_id.as_deref(),
                                    *sha,
                                    *grid,
                                    req.run_id.as_deref(),
                                    expires_at,
                                );
                            }
                        }
                        let vision_inputs = (!spliced.image_hashes.is_empty()
                            && plaintext_vision_read)
                            .then_some(spliced.image_hashes);
                        (
                            spliced.prompt_tokens,
                            spliced.pos_t,
                            spliced.pos_h,
                            spliced.pos_w,
                            spliced.images,
                            vision_inputs,
                            claims,
                        )
                    };
                let req_num = self.state.next_req_id.fetch_add(1, Ordering::Relaxed);
                let completion_id = format!("ws-chatcmpl-{req_num}");

                let (event_tx, mut event_rx) = mpsc::unbounded_channel::<StreamEvent>();
                let stop_flag = Arc::clone(&req.stop_flag);
                let job = GpuJob::Generate(Box::new(GenerateJob {
                    input: GenerateInput {
                        prompt_tokens,
                        pos_t,
                        pos_h,
                        pos_w,
                        images,
                        sampling,
                        max_tokens,
                        tool_hint: None,
                        json_lookahead,
                        json_schema,
                    },
                    ext: GenerateRequestExt {
                        contract: None,
                        priority: Some(if req.interactive {
                            crate::tool_routing::RequestPriority::Interactive
                        } else {
                            crate::tool_routing::RequestPriority::Background
                        }),
                        tools_json,
                        vision_inputs,
                        request_id: Some(completion_id),
                        blind_cache_key,
                        cache_turn: None,
                        final_turn: false,
                        thinking_budget_soft: resolved_thinking_budget.map(|b| b.soft_tokens),
                        thinking_budget_hard: resolved_thinking_budget.map(|b| b.hard_tokens),
                        generic_prefix_cache_ttl_secs: (allow_cache_read && allow_cache_write)
                            .then_some(req.ttl_secs.max(1)),
                        generic_prefix_cache_write: allow_cache_write,
                        generic_prefix_cache_tenant: req.tenant_id,
                        generic_run_id: req.run_id,
                        run_generation,
                        vision_claims,
                    },
                    enqueued_at: Instant::now(),
                    event_tx,
                    stop_flag: Arc::clone(&stop_flag),
                    interactive: req.interactive,
                    resolved_thinking_budget,
                }));

                if self.state.job_tx.send(job).await.is_err() {
                    return Err("GPU worker is not accepting requests".to_string());
                }

                let (ws_tx, ws_rx) = mpsc::unbounded_channel();
                let tok = Arc::clone(&self.state.tokenizer);
                let stop_sequences = req.stop;
                let thinking_open = effective_effort != ReasoningEffort::Off;
                tokio::spawn(async move {
                    let mut consumer = TokenStreamConsumer::new(
                        tok,
                        stop_sequences,
                        thinking_open,
                        &response_tools,
                    );
                    let mut all_tool_calls: Vec<ToolCallPayload> = Vec::new();
                    while let Some(ev) = event_rx.recv().await {
                        match ev {
                            StreamEvent::Token(tok_id) => {
                                let (parsed, hit_stop) = consumer.push_token(tok_id);
                                if hit_stop {
                                    stop_flag.store(true, Ordering::Relaxed);
                                }
                                for tc in parsed.tool_calls {
                                    let idx = all_tool_calls.len();
                                    all_tool_calls.push(ToolCallPayload {
                                        id: format!("call_ws_{idx}"),
                                        kind: "function",
                                        function: ToolCallFunctionPayload {
                                            name: tc.name,
                                            arguments: tc.arguments_json,
                                        },
                                    });
                                }
                                if !parsed.content.is_empty() || !parsed.reasoning_content.is_empty()
                                {
                                    let reasoning_delta = (!parsed.reasoning_content.is_empty())
                                        .then_some(parsed.reasoning_content);
                                    if ws_tx
                                        .send(crate::ws_prefill::WsCommitEvent::Token {
                                            delta: parsed.content,
                                            reasoning_delta,
                                        })
                                        .is_err()
                                    {
                                        stop_flag.store(true, Ordering::Relaxed);
                                        break;
                                    }
                                }
                            }
                            StreamEvent::Done { summary, .. } => {
                                let (tail, finish_reason) = consumer.finish(summary.finish_reason);
                                for tc in tail.tool_calls {
                                    let idx = all_tool_calls.len();
                                    all_tool_calls.push(ToolCallPayload {
                                        id: format!("call_ws_{idx}"),
                                        kind: "function",
                                        function: ToolCallFunctionPayload {
                                            name: tc.name,
                                            arguments: tc.arguments_json,
                                        },
                                    });
                                }
                                if !tail.content.is_empty() || !tail.reasoning_content.is_empty() {
                                    let reasoning_delta = (!tail.reasoning_content.is_empty())
                                        .then_some(tail.reasoning_content);
                                    let _ = ws_tx.send(crate::ws_prefill::WsCommitEvent::Token {
                                        delta: tail.content,
                                        reasoning_delta,
                                    });
                                }
                                let tool_calls = (!all_tool_calls.is_empty()).then(|| {
                                    serde_json::to_value(&all_tool_calls)
                                        .expect("serialize WS tool_calls")
                                });
                                let _ = ws_tx.send(crate::ws_prefill::WsCommitEvent::Done {
                                    finish_reason: finish_reason.to_string(),
                                    prompt_tokens: summary.prompt_tokens,
                                    completion_tokens: summary.completion_tokens,
                                    reused_tokens: summary.prefix_reused_tokens
                                        + summary.session_cache_reused_tokens,
                                    ttft_ms: summary.ttft_ms,
                                    total_ms: started.elapsed().as_secs_f64() * 1000.0,
                                    tool_calls,
                                });
                                break;
                            }
                            StreamEvent::Error(msg) => {
                                let _ = ws_tx.send(crate::ws_prefill::WsCommitEvent::Error(msg));
                                break;
                            }
                        }
                    }
                });

                Ok(ws_rx)
            })
        }
    }

    /// `POST /v1/prewarm`: loads the contract's `.q4state` into VRAM and ViT-encodes any images
    /// the L3 cache does not hold yet, so the following chat request skips both.
    async fn handle_prewarm(
        stream: &mut TcpStream,
        state: &Arc<AppState>,
        req_headers: &OrderedHeaders,
        body: &[u8],
    ) -> std::io::Result<()> {
        let started = Instant::now();
        let req: PrewarmRequest = match serde_json::from_slice(body) {
            Ok(r) => r,
            Err(err) => {
                write_error_json(stream, 400, "Bad Request", &format!("invalid JSON: {err}"))
                    .await?;
                return Ok(());
            }
        };
        if !req.images.is_empty() && !state.vision_enabled {
            write_error_json(
                stream,
                400,
                "Bad Request",
                "prewarm contains images, but server was started without vision support",
            )
            .await?;
            return Ok(());
        }
        let envelope = req.envelope_with_ext(
            req_headers.iter().map(|(k, v)| (k.as_str(), v.as_str())),
            &*state.extension,
        );
        if let Err(rejection) = check_prewarm_privacy_with_ext(
            &req,
            &envelope,
            state.allow_live_l1_bake,
            &*state.extension,
        ) {
            let body = error_body(rejection.message, Some(rejection.code));
            return write_json_response(stream, rejection.status, rejection.reason, &body).await;
        }
        let admission = admit_request(state, envelope, req_headers);

        let tok = Arc::clone(&state.tokenizer);
        let rendered = tokio::task::spawn_blocking(move || {
            let tokens = prepare_prewarm_bake_tokens(&req, &tok);
            (req, tokens)
        })
        .await;
        let (req, bake_l1_tokens) = match rendered {
            Ok((req, Ok(tokens))) => (req, tokens),
            Ok((_, Err(err))) => {
                write_error_json(stream, 400, "Bad Request", &format!("{err:#}")).await?;
                return Ok(());
            }
            Err(join_err) => {
                write_error_json(
                    stream,
                    500,
                    "Internal Server Error",
                    &format!("bake_l1 prompt rendering task failed: {join_err}"),
                )
                .await?;
                return Ok(());
            }
        };

        let url_policy = state.url_policy.clone();
        let urls = req.images;
        let ext_for_prewarm = Arc::clone(&state.extension);
        let resolved = tokio::task::spawn_blocking(move || {
            resolve_image_urls(urls.iter().map(String::as_str), &url_policy, &*ext_for_prewarm)
        })
        .await;
        let inputs = match resolved {
            Ok(Ok(v)) => v,
            Ok(Err(err)) => {
                write_error_json(stream, 400, "Bad Request", &format!("{err:#}")).await?;
                return Ok(());
            }
            Err(join_err) => {
                write_error_json(
                    stream,
                    500,
                    "Internal Server Error",
                    &format!("image resolution task failed: {join_err}"),
                )
                .await?;
                return Ok(());
            }
        };

        let claims = match probe_vision_cache(stream, state, &admission, &inputs).await? {
            VisionProbe::Ready(claims) => claims,
            VisionProbe::Answered => return Ok(()),
        };
        let server_hits = claims.iter().filter(|claim| claim.is_some()).count();

        // Only uncached raw-byte images are decoded and sent to the ViT.
        let max_image_pixels = state.max_image_pixels;
        let decoded =
            tokio::task::spawn_blocking(move || -> Result<Vec<([u8; 32], PreprocessedImage)>> {
                let misses: Vec<VisionImageInput> = inputs
                    .into_iter()
                    .zip(claims)
                    .filter_map(|(input, claim)| claim.is_none().then_some(input))
                    .collect();
                let shas: Vec<[u8; 32]> = misses.iter().map(VisionImageInput::sha256).collect();
                let images = prepare_images(&misses, &vec![None; misses.len()], max_image_pixels)?;
                Ok(shas.into_iter().zip(images).collect())
            })
            .await;
        let images = match decoded {
            Ok(Ok(v)) => v,
            Ok(Err(err)) => {
                write_error_json(stream, 400, "Bad Request", &format!("{err:#}")).await?;
                return Ok(());
            }
            Err(join_err) => {
                write_error_json(
                    stream,
                    500,
                    "Internal Server Error",
                    &format!("image decode task failed: {join_err}"),
                )
                .await?;
                return Ok(());
            }
        };

        let encoded_grids: Vec<([u8; 32], VisionGrid)> = images
            .iter()
            .map(|(sha, img)| (*sha, img.grid_thw))
            .collect();
        let vision_policy = crate::gpu_engine::VisionCachePolicy::for_prewarm_scoped(
            admission.contract.as_ref(),
            admission.tenant_id(),
            admission.run_id(),
            admission.cache_ttl().map(|d| d.as_secs()),
            admission.run_generation,
            admission.cache_key.is_some(),
        );
        let (reply_tx, reply_rx) = oneshot::channel();
        let job = GpuJob::Prewarm {
            contract: admission.contract.clone().map(Box::new),
            vision_policy,
            images,
            bake_l1_tokens,
            reply_tx,
        };
        let reply = match state.job_tx.send(job).await {
            Ok(()) => reply_rx.await.ok(),
            Err(_) => None,
        };
        match reply {
            Some(Ok(stats)) => {
                // Record every successfully cached or newly encoded image unconditionally
                // (never dropping all images just because one was a duplicate or L3 hit),
                // while still never indexing blind-key requests into plaintext VisionHashIndex.
                if admission.cache_key.is_none() && !encoded_grids.is_empty() {
                    if !stats.cached_shas.is_empty() {
                        let cached_grids: Vec<([u8; 32], VisionGrid)> = encoded_grids
                            .iter()
                            .copied()
                            .filter(|(sha, _)| stats.cached_shas.contains(sha))
                            .collect();
                        if !cached_grids.is_empty() {
                            record_vision_index(state, &admission, &cached_grids);
                        }
                    } else if stats.images_already_cached + stats.images_stored >= encoded_grids.len()
                    {
                        record_vision_index(state, &admission, &encoded_grids);
                    }
                }
                let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
                let body = prewarm_response_json(&stats, server_hits, elapsed_ms).to_string();
                write_json_response(stream, 200, "OK", &body).await?;
            }
            Some(Err(err)) => {
                error!(error = %err, "prewarm failed");
                write_error_json(
                    stream,
                    500,
                    "Internal Server Error",
                    &format!("prewarm failed: {err}"),
                )
                .await?;
            }
            None => {
                write_error_json(
                    stream,
                    503,
                    "Service Unavailable",
                    "GPU worker is not accepting requests",
                )
                .await?;
            }
        }
        Ok(())
    }

    fn unix_timestamp() -> u64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs())
    }

    async fn write_http_chunk(stream: &mut TcpStream, data: &[u8]) -> std::io::Result<()> {
        if data.is_empty() {
            return Ok(());
        }
        let frame = encode_http_chunk(data);
        stream.write_all(&frame).await?;
        stream.flush().await
    }

    /// Ends an SSE response with an error event, then the `[DONE]` marker and the final chunk.
    async fn write_sse_error(stream: &mut TcpStream, message: &str) -> std::io::Result<()> {
        let err_sse = format!(
            "data: {}\n\ndata: [DONE]\n\n",
            serde_json::json!({ "error": { "message": message } })
        );
        write_http_chunk(stream, err_sse.as_bytes()).await?;
        stream.write_all(b"0\r\n\r\n").await?;
        stream.flush().await
    }

    /// Sent when the GPU worker drops a job's event channel before `Done` or `Error`.
    const WORKER_GONE: &str = "the GPU worker stopped before finishing this request";

    fn invalid_tool_call_message(err: &str) -> String {
        format!("the model produced an invalid tool call: {err}")
    }

    async fn write_error_json(
        stream: &mut TcpStream,
        status: u16,
        reason: &str,
        message: &str,
    ) -> std::io::Result<()> {
        write_json_response(stream, status, reason, &error_body(message, None)).await
    }

    async fn write_json_response(
        stream: &mut TcpStream,
        status: u16,
        reason: &str,
        body: &str,
    ) -> std::io::Result<()> {
        write_json_response_with_headers(stream, status, reason, "", body).await
    }

    async fn write_json_response_with_headers(
        stream: &mut TcpStream,
        status: u16,
        reason: &str,
        extra_headers: &str,
        body: &str,
    ) -> std::io::Result<()> {
        let header = format_json_response_head(status, reason, extra_headers, body.len());
        stream.write_all(header.as_bytes()).await?;
        stream.write_all(body.as_bytes()).await?;
        stream.flush().await
    }

    async fn read_http_request(
        stream: &mut TcpStream,
        carry: &mut Vec<u8>,
    ) -> std::result::Result<Option<HttpRequest>, HttpParseError> {
        let mut buf = std::mem::take(carry);
        let mut tmp = vec![0u8; 128 * 1024];

        let header_end = loop {
            if let Some(pos) = find_header_end(&buf) {
                break pos;
            }
            if buf.len() > MAX_HEADER_BYTES {
                return Err(HttpParseError::bad_request("request headers too large"));
            }
            let n = stream
                .read(&mut tmp)
                .await
                .map_err(|e| HttpParseError::bad_request(format!("read error: {e}")))?;
            if n == 0 {
                if buf.is_empty() {
                    return Ok(None);
                }
                return Err(HttpParseError::bad_request("incomplete HTTP headers"));
            }
            buf.extend_from_slice(&tmp[..n]);
        };

        let header_str = std::str::from_utf8(&buf[..header_end])
            .map_err(|_| HttpParseError::bad_request("non-UTF8 HTTP headers"))?;
        let mut lines = header_str.split("\r\n");
        let request_line = lines
            .next()
            .ok_or_else(|| HttpParseError::bad_request("empty HTTP request line"))?;
        let mut parts = request_line.split_whitespace();
        let method = parts
            .next()
            .ok_or_else(|| HttpParseError::bad_request("missing HTTP method"))?
            .to_string();
        let path = parts
            .next()
            .ok_or_else(|| HttpParseError::bad_request("missing HTTP path"))?
            .to_string();
        let http_version = parts.next().unwrap_or("HTTP/1.1").to_string();

        let mut headers = OrderedHeaders::default();
        for line in lines {
            if let Some((name, value)) = line.split_once(':') {
                let key = name.trim().to_ascii_lowercase();
                let val = value.trim().to_string();
                if key == "content-length"
                    && let Some(prev) = headers.get(&key)
                    && prev != &val
                {
                    return Err(HttpParseError::bad_request(
                        "conflicting duplicate Content-Length headers",
                    ));
                }
                headers.insert(key, val);
            }
        }

        if headers
            .get("expect")
            .is_some_and(|v| v.eq_ignore_ascii_case("100-continue"))
        {
            stream
                .write_all(b"HTTP/1.1 100 Continue\r\n\r\n")
                .await
                .map_err(|e| {
                    HttpParseError::bad_request(format!("write 100-continue error: {e}"))
                })?;
            stream.flush().await.map_err(|e| {
                HttpParseError::bad_request(format!("flush 100-continue error: {e}"))
            })?;
        }

        let is_chunked = headers.get("transfer-encoding").is_some_and(|v| {
            v.split(',')
                .any(|tok| tok.trim().eq_ignore_ascii_case("chunked"))
        });
        if is_chunked && headers.get("content-length").is_some() {
            return Err(HttpParseError::bad_request(
                "request must not include both Transfer-Encoding and Content-Length",
            ));
        }

        let body_start = header_end + 4;
        let body = if is_chunked {
            read_chunked_body(stream, buf[body_start..].to_vec(), carry).await?
        } else {
            let content_length = match headers.get("content-length") {
                Some(raw) => raw.parse::<usize>().map_err(|_| {
                    HttpParseError::bad_request(format!("invalid Content-Length `{raw}`"))
                })?,
                None => 0,
            };
            if content_length > MAX_BODY_BYTES {
                return Err(HttpParseError::payload_too_large(
                    "request body exceeds 64 MiB limit",
                ));
            }
            let mut body = Vec::with_capacity(content_length);
            body.extend_from_slice(&buf[body_start..]);
            while body.len() < content_length {
                let remaining = content_length - body.len();
                let to_read = remaining.min(tmp.len());
                let n = stream
                    .read(&mut tmp[..to_read])
                    .await
                    .map_err(|e| HttpParseError::bad_request(format!("read body error: {e}")))?;
                if n == 0 {
                    return Err(HttpParseError::bad_request(
                        "unexpected EOF while reading request body",
                    ));
                }
                body.extend_from_slice(&tmp[..n]);
            }
            if body.len() > content_length {
                carry.extend_from_slice(&body[content_length..]);
                body.truncate(content_length);
            }
            body
        };

        Ok(Some(HttpRequest {
            method,
            path,
            http_version,
            headers,
            body,
        }))
    }

    async fn read_chunked_body(
        stream: &mut TcpStream,
        mut raw: Vec<u8>,
        carry: &mut Vec<u8>,
    ) -> std::result::Result<Vec<u8>, HttpParseError> {
        let mut decoded = Vec::new();
        let mut cursor = 0usize;
        let mut tmp = vec![0u8; 128 * 1024];

        loop {
            let line_end = loop {
                if let Some(rel) = find_crlf(&raw[cursor..]) {
                    break cursor + rel;
                }
                if raw.len() - cursor > MAX_HEADER_BYTES {
                    return Err(HttpParseError::bad_request("chunk header line too long"));
                }
                let n = stream
                    .read(&mut tmp)
                    .await
                    .map_err(|e| HttpParseError::bad_request(format!("read chunk error: {e}")))?;
                if n == 0 {
                    return Err(HttpParseError::bad_request(
                        "unexpected EOF in chunked body",
                    ));
                }
                raw.extend_from_slice(&tmp[..n]);
            };

            let size_line = std::str::from_utf8(&raw[cursor..line_end])
                .map_err(|_| HttpParseError::bad_request("invalid UTF-8 chunk size"))?;
            let hex_part = size_line.split(';').next().unwrap_or("").trim();
            let chunk_size = usize::from_str_radix(hex_part, 16).map_err(|_| {
                HttpParseError::bad_request(format!("invalid hex chunk size `{hex_part}`"))
            })?;
            cursor = line_end + 2;

            if chunk_size == 0 {
                // Consume optional trailer header lines and the terminating empty `\r\n` so
                // neither disconnect detection (`stream.peek`) nor HTTP/1.1 Keep-Alive sees
                // stale bytes in the socket receive buffer.
                loop {
                    let trailer_end = loop {
                        if let Some(rel) = find_crlf(&raw[cursor..]) {
                            break cursor + rel;
                        }
                        if raw.len() - cursor > MAX_HEADER_BYTES {
                            return Err(HttpParseError::bad_request("chunk trailer too long"));
                        }
                        let n = stream.read(&mut tmp).await.map_err(|e| {
                            HttpParseError::bad_request(format!("read chunk trailer error: {e}"))
                        })?;
                        if n == 0 {
                            return Err(HttpParseError::bad_request(
                                "unexpected EOF in chunked trailer",
                            ));
                        }
                        raw.extend_from_slice(&tmp[..n]);
                    };
                    let empty_line = trailer_end == cursor;
                    cursor = trailer_end + 2;
                    if empty_line {
                        break;
                    }
                }
                if cursor < raw.len() {
                    carry.extend_from_slice(&raw[cursor..]);
                }
                break;
            }
            if decoded.len().saturating_add(chunk_size) > MAX_BODY_BYTES {
                return Err(HttpParseError::payload_too_large(
                    "chunked request body exceeds 64 MiB limit",
                ));
            }

            let needed = cursor + chunk_size + 2;
            while raw.len() < needed {
                let n = stream.read(&mut tmp).await.map_err(|e| {
                    HttpParseError::bad_request(format!("read chunk payload error: {e}"))
                })?;
                if n == 0 {
                    return Err(HttpParseError::bad_request(
                        "unexpected EOF inside chunk payload",
                    ));
                }
                raw.extend_from_slice(&tmp[..n]);
            }
            decoded.extend_from_slice(&raw[cursor..cursor + chunk_size]);
            if &raw[cursor + chunk_size..cursor + chunk_size + 2] != b"\r\n" {
                return Err(HttpParseError::bad_request(
                    "missing CRLF after chunk payload",
                ));
            }
            cursor += chunk_size + 2;
            if cursor > 64 * 1024 {
                raw.drain(..cursor);
                cursor = 0;
            }
        }

        Ok(decoded)
    }

    fn find_header_end(buf: &[u8]) -> Option<usize> {
        buf.windows(4).position(|w| w == b"\r\n\r\n")
    }

    fn find_crlf(buf: &[u8]) -> Option<usize> {
        buf.windows(2).position(|w| w == b"\r\n")
    }

    /// Drives one chat request through the production HTTP/1.1 handler over a local socket, with
    /// `worker` standing in for the GPU worker.
    #[cfg(test)]
    mod area4_http {
        use super::*;

        async fn chat_over_http(
            body: serde_json::Value,
            worker: impl FnOnce(Box<GenerateJob>) + Send + 'static,
        ) -> String {
            chat_over_http_with_headers("", body, worker).await
        }

        /// [`chat_over_http`] with `headers` (CRLF-terminated lines) added to the request.
        async fn chat_over_http_with_headers(
            headers: &str,
            body: serde_json::Value,
            worker: impl FnOnce(Box<GenerateJob>) + Send + 'static,
        ) -> String {
            chat_over_http_seeded(headers, body, |_| {}, worker).await
        }

        /// [`chat_over_http_with_headers`] after `seed` prepared the server's caches.
        async fn chat_over_http_seeded(
            headers: &str,
            body: serde_json::Value,
            seed: impl FnOnce(&AppState),
            worker: impl FnOnce(Box<GenerateJob>) + Send + 'static,
        ) -> String {
            let (job_tx, jobs) = mpsc::channel(1);
            let state = review_state(job_tx, review_caches(None), None);
            seed(&state);
            exchange_over_http(state, jobs, chat_request(headers, &body), worker).await
        }

        fn review_caches(ssd_dir: Option<std::path::PathBuf>) -> EngineSessionCaches {
            EngineSessionCaches::new(
                qwen4_cache::ttl_session_cache::CheckpointStoreConfig {
                    ram_budget_bytes: if ssd_dir.is_some() { 0 } else { 1024 },
                    ssd_dir,
                    max_ttl: Duration::from_secs(60),
                },
                1024,
                1,
            )
            .unwrap()
        }

        /// An [`AppState`] around `caches`, sharing their deletion fence and pattern store with
        /// `blind` (a fresh blind cache when `None`).
        fn review_state(
            job_tx: mpsc::Sender<GpuJob>,
            caches: EngineSessionCaches,
            blind: Option<SharedBlindCache>,
        ) -> Arc<AppState> {
            let (telemetry_tx, _telemetry) = mpsc::channel(1);
            let tokenizer = Qwen4Tokenizer::from_in_memory(
                (0u8..=255).map(|n| (vec![n], i32::from(n))).collect(),
                std::collections::HashMap::from([
                    (crate::qwen4_tokenizer::VISION_START_ID, "<|vision_start|>".to_string()),
                    (crate::qwen4_tokenizer::VISION_END_ID, "<|vision_end|>".to_string()),
                    (IMAGE_PAD_ID, "<|image_pad|>".to_string()),
                ]),
            )
            .unwrap();
            let run_scoped = caches.run_scoped_handles();
            let run_fence = caches.run_fence();
            let session_patterns = caches.session_patterns();
            let blind_cache = blind.unwrap_or_else(|| {
                Arc::new(crate::gpu_engine::EngineBlindCache::new(
                    1024,
                    1,
                    Arc::clone(&run_fence),
                ))
            });
            Arc::new(AppState {
                served_model_name: "review".into(),
                tokenizer: Arc::new(tokenizer),
                vision_enabled: true,
                mtp_enabled: false,
                mtp_steps: 0,
                ssd_engram_enabled: false,
                max_seq_len: 4096,
                max_image_pixels: 1_048_576,
                max_concurrent_slots: 1,
                url_policy: VisionUrlPolicy::default(),
                job_tx,
                telemetry_tx,
                next_req_id: AtomicU64::new(1),
                vision_index: Default::default(),
                run_fence,
                session_caches: Arc::new(std::sync::Mutex::new(caches)),
                run_scoped,
                session_patterns,
                blind_cache,
                ecu_telemetry: crate::adaptive_ecu::EcuTelemetryReader::static_for_mode(
                    crate::adaptive_ecu::SchedMode::EcuAdaptive,
                ),
                allow_live_l1_bake: None,
                extension: Arc::new(crate::extension::DefaultRequestExtension),
                pending_device_purge: Arc::new(AtomicBool::new(false)),
            })
        }

        #[tokio::test]
        async fn cache_expiry_does_not_keep_the_gpu_queue_open_after_shutdown() {
            let (job_tx, mut jobs) = mpsc::channel(1);
            let state = review_state(job_tx, review_caches(None), None);
            let readiness = ServerReadiness::new();
            readiness.set_ready(Arc::clone(&state)).await;
            spawn_cache_expiry(state);
            readiness.close();
            assert!(
                tokio::time::timeout(Duration::from_millis(100), jobs.recv())
                    .await
                    .expect("the idle GPU worker must not wait for the expiry timer")
                    .is_none()
            );
        }

        fn chat_request(headers: &str, body: &serde_json::Value) -> String {
            let body = body.to_string();
            let conn = if headers.to_ascii_lowercase().contains("connection:") {
                ""
            } else {
                "Connection: close\r\n"
            };
            format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n{conn}{headers}Content-Length: {}\r\n\r\n{body}",
                body.len()
            )
        }

        /// Serves `request` through the production handler. `worker` stands in for the GPU
        /// worker and gets the first generation job. The client reads the whole response.
        async fn exchange_over_http(
            state: Arc<AppState>,
            jobs: mpsc::Receiver<GpuJob>,
            request: String,
            worker: impl FnOnce(Box<GenerateJob>) + Send + 'static,
        ) -> String {
            exchange(state, jobs, request, worker, true).await
        }

        async fn exchange(
            state: Arc<AppState>,
            mut jobs: mpsc::Receiver<GpuJob>,
            request: String,
            worker: impl FnOnce(Box<GenerateJob>) + Send + 'static,
            read_response: bool,
        ) -> String {
            let readiness = Arc::new(ServerReadiness::new());
            readiness.set_ready(state).await;
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            let gpu = tokio::spawn(async move {
                if let Some(GpuJob::Generate(job)) = jobs.recv().await {
                    worker(job);
                }
            });
            let server = async {
                let (s, _) = listener.accept().await.unwrap();
                handle_connection(s, readiness).await.unwrap();
            };
            let client = async {
                let mut s = TcpStream::connect(addr).await.unwrap();
                s.write_all(request.as_bytes()).await.unwrap();
                let mut response = String::new();
                if read_response {
                    s.read_to_string(&mut response).await.unwrap();
                }
                response
            };
            let ((), response) = tokio::join!(server, client);
            gpu.abort();
            response
        }

        /// A worker that streams `text` byte by byte, then finishes with `finish_reason`.
        fn emit(text: &'static str, finish_reason: &'static str) -> impl FnOnce(Box<GenerateJob>) {
            move |job| {
                for &b in text.as_bytes() {
                    job.event_tx.send(StreamEvent::Token(i32::from(b))).ok().unwrap();
                }
                let summary = Box::new(GenerateSummary {
                    finish_reason,
                    ..GenerateSummary::default()
                });
                job.event_tx
                    .send(StreamEvent::Done { summary, queue_wait_us: 0 })
                    .ok()
                    .unwrap();
            }
        }

        fn strict_review_request(stream: bool) -> serde_json::Value {
            serde_json::json!({
                "messages": [{"role": "user", "content": "Review it"}],
                "reasoning_effort": "none", "stream": stream,
                "tools": [{"type": "function", "function": {"name": "submit_review", "strict": true,
                    "parameters": {"type": "object", "additionalProperties": false,
                        "properties": {"score": {"type": "integer"}}, "required": ["score"]}}}]
            })
        }

        /// Concatenates every `delta.content` in an SSE response.
        fn sse_content(response: &str) -> String {
            response
                .lines()
                .filter_map(|l| l.strip_prefix("data: "))
                .filter_map(|d| serde_json::from_str::<serde_json::Value>(d).ok())
                .filter_map(|v| v["choices"][0]["delta"]["content"].as_str().map(str::to_string))
                .collect()
        }

        const BAD_CALL: &str = "<tool_call><function=submit_review><parameter=score>three</parameter></function></tool_call>";

        #[tokio::test]
        async fn area4_named_choice_missing_from_tools_is_a_bad_request() {
            let mut body = strict_review_request(false);
            body["tool_choice"] = serde_json::json!({"type": "function", "function": {"name": "lookup"}});
            let response = chat_over_http(body, |_| panic!("no job may reach the GPU")).await;
            assert!(response.starts_with("HTTP/1.1 400"), "{response}");
            assert!(response.contains("lookup"), "{response}");
        }

        #[tokio::test]
        async fn area4_invalid_strict_call_is_an_http_error() {
            let response = chat_over_http(strict_review_request(false), emit(BAD_CALL, "stop")).await;
            assert!(response.starts_with("HTTP/1.1 500"), "{response}");
            assert!(response.contains("invalid tool call"), "{response}");
            assert!(!response.contains("\"tool_calls\""), "{response}");
        }

        #[tokio::test]
        async fn area4_invalid_strict_call_sends_a_stream_error() {
            let response = chat_over_http(strict_review_request(true), emit(BAD_CALL, "stop")).await;
            assert!(response.contains("\"error\""), "{response}");
            assert!(!response.contains("\"tool_calls\""), "{response}");
            assert!(!response.contains("finish_reason\":\"tool_calls"), "{response}");
        }

        #[tokio::test]
        async fn area4_strict_json_answer_keeps_literal_tool_markup_with_tools_offered() {
            let json = r#"{"example":"<tool_call><function=submit_review></function></tool_call>"}"#;
            let mut body = strict_review_request(false);
            body["response_format"] = serde_json::json!({"type": "json_object"});
            let response = chat_over_http(body, emit(json, "stop")).await;
            assert!(response.starts_with("HTTP/1.1 200"), "{response}");
            let payload: serde_json::Value =
                serde_json::from_str(response.split("\r\n\r\n").nth(1).unwrap()).unwrap();
            assert_eq!(payload["choices"][0]["message"]["content"], json);
            assert!(payload["choices"][0]["message"].get("tool_calls").is_none());
            assert_eq!(payload["choices"][0]["finish_reason"], "stop");
        }

        #[tokio::test]
        async fn area4_tool_choice_none_streams_tool_markup_as_content() {
            let text = "<tool_call><function=submit_review><parameter=score>7</parameter></function></tool_call>";
            let mut body = strict_review_request(true);
            body["tool_choice"] = serde_json::json!("none");
            let response = chat_over_http(body, emit(text, "stop")).await;
            assert!(!response.contains("\"tool_calls\""), "{response}");
            assert!(response.contains("finish_reason\":\"stop"), "{response}");
            assert_eq!(sse_content(&response), text);
        }

        /// A worker that streams one token and then drops its job without a final event.
        fn vanish(job: Box<GenerateJob>) {
            job.event_tx.send(StreamEvent::Token(i32::from(b'x'))).ok().unwrap();
        }

        #[tokio::test]
        async fn tdd_deferred_sse_returns_http_500_on_immediate_worker_error() {
            let mut body = strict_review_request(true);
            body["tools"] = serde_json::json!([]);
            let response = chat_over_http(body, |job| {
                let _ = job
                    .event_tx
                    .send(StreamEvent::Error("synthetic immediate failure".to_string()));
            })
            .await;
            assert!(
                response.starts_with("HTTP/1.1 500"),
                "immediate stream error must return HTTP 500, not premature 200 OK: {response}"
            );
            assert!(response.contains("synthetic immediate failure"), "{response}");
        }

        #[tokio::test]
        async fn tdd_chunked_post_consumes_final_crlf_and_preserves_disconnect_detection() {
            let (job_tx, mut jobs) = mpsc::channel(2);
            let state = review_state(job_tx, review_caches(None), None);
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            let readiness = Arc::new(ServerReadiness::new());
            readiness.set_ready(state).await;
            let server_task = tokio::spawn(async move {
                let (sock, _) = listener.accept().await.unwrap();
                let _ = handle_connection(sock, readiness).await;
            });

            let mut client = TcpStream::connect(addr).await.unwrap();
            let payload = serde_json::json!({
                "messages": [{"role": "user", "content": "hi"}],
                "stream": true
            })
            .to_string();
            let req = format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n{:x}\r\n{}\r\n0\r\n\r\n",
                payload.len(),
                payload
            );
            client.write_all(req.as_bytes()).await.unwrap();
            client.flush().await.unwrap();

            let GpuJob::Generate(job) = jobs.recv().await.unwrap() else {
                panic!("expected Generate job");
            };
            // Drop client socket while job is waiting; stop_flag MUST flip true!
            drop(client);
            let deadline = Instant::now() + std::time::Duration::from_secs(2);
            while !job.stop_flag.load(Ordering::Relaxed) && Instant::now() < deadline {
                tokio::time::sleep(std::time::Duration::from_millis(10)).await;
            }
            assert!(
                job.stop_flag.load(Ordering::Relaxed),
                "chunked POST must consume trailing CRLF so disconnect detection trips stop_flag"
            );
            drop(job);
            let _ = server_task.await;
        }

        #[tokio::test]
        async fn tdd_http11_keep_alive_serves_two_requests_on_one_socket() {
            let (job_tx, mut jobs) = mpsc::channel(4);
            let state = review_state(job_tx, review_caches(None), None);
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            let readiness = Arc::new(ServerReadiness::new());
            readiness.set_ready(state).await;
            let server_task = tokio::spawn(async move {
                let (sock, _) = listener.accept().await.unwrap();
                let _ = handle_connection(sock, readiness).await;
            });
            let worker_task = tokio::spawn(async move {
                for reply in ["one", "two"] {
                    let GpuJob::Generate(job) = jobs.recv().await.unwrap() else {
                        panic!("expected Generate job");
                    };
                    for b in reply.bytes() {
                        let _ = job.event_tx.send(StreamEvent::Token(i32::from(b)));
                    }
                    let _ = job.event_tx.send(StreamEvent::Done {
                        summary: Box::new(GenerateSummary {
                            finish_reason: "stop",
                            completion_tokens: reply.len(),
                            ..GenerateSummary::default()
                        }),
                        queue_wait_us: 0,
                    });
                }
            });

            let mut client = TcpStream::connect(addr).await.unwrap();
            let body = serde_json::json!({
                "messages": [{"role": "user", "content": "hi"}],
                "reasoning_effort": "none",
                "stream": false
            })
            .to_string();
            let req1 = format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{}",
                body.len(),
                body
            );
            let req2 = format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            client.write_all(req1.as_bytes()).await.unwrap();
            client.write_all(req2.as_bytes()).await.unwrap();
            client.flush().await.unwrap();

            let mut all = String::new();
            client.read_to_string(&mut all).await.unwrap();
            assert!(all.contains("Connection: keep-alive"), "{all}");
            assert!(all.contains("\"content\":\"one\""), "{all}");
            assert!(all.contains("\"content\":\"two\""), "{all}");
            let _ = worker_task.await;
            let _ = server_task.await;
        }

        #[tokio::test]
        async fn tdd_rejects_chunked_plus_content_length_smuggling_with_400() {
            let (job_tx, jobs) = mpsc::channel(1);
            let state = review_state(job_tx, review_caches(None), None);
            let req = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\nContent-Length: 5\r\nConnection: close\r\n\r\n0\r\n\r\n".to_string();
            let resp = exchange_over_http(state, jobs, req, |_| {}).await;
            assert!(
                resp.starts_with("HTTP/1.1 400"),
                "Transfer-Encoding + Content-Length must be rejected with HTTP 400: {resp}"
            );
        }

        fn hello(stream: bool) -> serde_json::Value {
            serde_json::json!({"messages":[{"role":"user","content":"Hello"}],
                "reasoning_effort":"none","stream":stream})
        }

        #[tokio::test]
        async fn area4_closed_channel_is_an_http_error() {
            let response = chat_over_http(hello(false), vanish).await;
            assert!(response.starts_with("HTTP/1.1 5"), "{response}");
        }

        #[tokio::test]
        async fn area4_closed_channel_sends_a_stream_error() {
            let response = chat_over_http(hello(true), vanish).await;
            assert!(response.contains("\"error\""), "{response}");
            assert!(!response.contains("finish_reason\":\"stop"), "{response}");
        }

        #[tokio::test]
        async fn area4_valid_strict_call_is_published() {
            let good = "<tool_call><function=submit_review><parameter=score>7</parameter></function></tool_call>";
            let response = chat_over_http(strict_review_request(false), emit(good, "stop")).await;
            assert!(response.starts_with("HTTP/1.1 200"), "{response}");
            assert!(response.contains(r#""arguments":"{\"score\":7}""#), "{response}");
            assert!(response.contains(r#""finish_reason":"tool_calls""#), "{response}");
        }

        /// The slot priority the concurrent scheduler gives a plain chat request sent with
        /// `headers`.
        async fn slot_priority_over_http(headers: &'static str) -> qwen4_cache::paged_slot_pool::SlotPriority {
            let (tx, rx) = std::sync::mpsc::channel();
            let body = serde_json::json!({
                "messages": [{"role": "user", "content": "Hello"}],
                "reasoning_effort": "none", "stream": false
            });
            chat_over_http_with_headers(headers, body, move |job| {
                let job = into_concurrent_job(1, *job);
                tx.send(crate::gpu_engine::concurrent_job_priority(&job)).unwrap();
            })
            .await;
            rx.recv().unwrap()
        }

        fn a3_png() -> Vec<u8> {
            let img = image::RgbImage::from_fn(64, 64, |x, y| image::Rgb([x as u8, y as u8, 7]));
            let mut out = std::io::Cursor::new(Vec::new());
            image::DynamicImage::ImageRgb8(img)
                .write_to(&mut out, image::ImageFormat::Png)
                .unwrap();
            out.into_inner()
        }

        fn a3_image_request(url: &str) -> serde_json::Value {
            serde_json::json!({
                "messages": [{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": url}},
                    {"type": "text", "text": "Describe it"}
                ]}],
                "reasoning_effort": "none", "stream": false
            })
        }

        /// Indexes `sha` for tenant `acme` while the host store holds nothing for it, the state
        /// the HTTP task sees after the store evicted an embedding the index still remembers.
        fn a3_stale_index(sha: [u8; 32]) -> impl FnOnce(&AppState) {
            move |state| {
                state.vision_index.write().unwrap().insert(
                    Some("acme"),
                    sha,
                    (1, 4, 4),
                    None,
                    Instant::now() + Duration::from_secs(60),
                );
            }
        }

        #[tokio::test]
        async fn area4_stale_image_index_still_sends_the_supplied_pixels() {
            use base64::Engine as _;
            let png = a3_png();
            let sha = crate::qwen4_vision::hash_image_bytes_sha256(&png);
            let url = format!(
                "data:image/png;base64,{}",
                base64::engine::general_purpose::STANDARD.encode(&png)
            );
            let (tx, rx) = std::sync::mpsc::channel();
            let response = chat_over_http_seeded(
                "X-Perence-Tenant-Id: acme\r\nX-Perence-Run-Id: run-1\r\n",
                a3_image_request(&url),
                a3_stale_index(sha),
                move |job| {
                    let img = &job.input.images[0];
                    tx.send((
                        img.patches_f32.len(),
                        job.ext.vision_claims.first().is_some_and(Option::is_some),
                        job.ext.generic_prefix_cache_tenant.clone(),
                        job.ext.generic_run_id.clone(),
                    ))
                    .unwrap();
                    emit("ok", "stop")(job);
                },
            )
            .await;
            assert!(response.starts_with("HTTP/1.1 200"), "{response}");
            let (patches, claimed, tenant, run) = rx.recv().unwrap();
            assert!(patches > 0, "the encoder must get the decoded pixels, not a placeholder");
            assert!(!claimed);
            assert_eq!((tenant.as_deref(), run.as_deref()), (Some("acme"), Some("run-1")));
        }

        #[tokio::test]
        async fn area4_stale_image_index_hash_only_ref_asks_for_the_bytes() {
            let sha = crate::qwen4_vision::hash_image_bytes_sha256(&a3_png());
            let url = format!("perence-sha256:{}", crate::qwen4_vision::sha256_hex(&sha));
            let response = chat_over_http_seeded(
                "X-Perence-Tenant-Id: acme\r\n",
                a3_image_request(&url),
                a3_stale_index(sha),
                |_| panic!("an evicted hash-only image must never reach the GPU"),
            )
            .await;
            assert!(response.starts_with("HTTP/1.1 409"), "{response}");
            assert!(response.contains(&crate::qwen4_vision::sha256_hex(&sha)), "{response}");
        }

        #[tokio::test]
        async fn area4_indexed_image_rides_with_a_durable_embedding_claim() {
            let png = a3_png();
            let sha = crate::qwen4_vision::hash_image_bytes_sha256(&png);
            let grid = crate::qwen4_vision::preprocess_image_bytes(&png, 1_048_576).unwrap().grid_thw;
            let url = format!("perence-sha256:{}", crate::qwen4_vision::sha256_hex(&sha));
            let (tx, rx) = std::sync::mpsc::channel();
            let response = chat_over_http_seeded(
                "X-Perence-Tenant-Id: acme\r\n",
                a3_image_request(&url),
                move |state| {
                    a3_stale_index(sha)(state);
                    let merged = grid.0 * (grid.1 / 2) * (grid.2 / 2);
                    let embedding = qwen4_cache::ttl_session_cache::VisionEmbedding {
                        grid_thw: [grid.0 as u32, grid.1 as u32, grid.2 as u32],
                        num_tokens: merged,
                        bf16_embeddings: vec![1; merged],
                    };
                    let policy = crate::gpu_engine::VisionCachePolicy {
                        tenant: Some("acme".into()),
                        run_id: None,
                        allow_read: true,
                        write_ttl_secs: Some(60),
                        run_generation: qwen4_cache::RunGeneration::default(),
                    };
                    state.session_caches.lock().unwrap().put_vision(&policy, &sha, embedding).unwrap();
                },
                move |job| {
                    tx.send((
                        job.input.images[0].grid_thw,
                        job.ext.vision_claims[0].as_ref().map(|c| c.grid_thw),
                    ))
                    .unwrap();
                    emit("ok", "stop")(job);
                },
            )
            .await;
            assert!(response.starts_with("HTTP/1.1 200"), "{response}");
            let (placeholder_grid, claim_grid) = rx.recv().unwrap();
            assert_eq!(placeholder_grid, grid, "the placeholder is sized from the claimed embedding");
            assert_eq!(claim_grid, Some([grid.0 as u32, grid.1 as u32, grid.2 as u32]));
        }

        #[tokio::test]
        async fn area4_generic_background_priority_survives_slot_admission() {
            use qwen4_cache::paged_slot_pool::SlotPriority::{Background, Interactive};
            assert_eq!(slot_priority_over_http("X-Perence-Priority: background\r\n").await, Background);
            let zdr = "X-Perence-Priority: background\r\nX-Perence-Zdr: true\r\n";
            assert_eq!(slot_priority_over_http(zdr).await, Background);
            // A request that names no priority keeps the engine's interactive default.
            assert_eq!(slot_priority_over_http("").await, Interactive);
            assert_eq!(slot_priority_over_http("X-Perence-Zdr: true\r\n").await, Interactive);
        }

        // ---------------- Area 3: deletion status, final-turn exits, periodic expiry ----------------

        const OWNER_KEY: &str = "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=";
        const STRANGER_KEY: &str = "AQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQE=";

        fn a3_spill_dir(tag: &str) -> std::path::PathBuf {
            let dir = std::env::temp_dir().join(format!(
                "perence-a3-http-{tag}-{}-{}",
                std::process::id(),
                SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
            std::fs::create_dir_all(&dir).unwrap();
            dir
        }

        fn delete_request(run_id: &str) -> String {
            format!(
                "DELETE /v1/cache/run/{run_id} HTTP/1.1\r\nHost: localhost\r\nX-Perence-Tenant-Id: acme\r\nContent-Length: 0\r\n\r\n"
            )
        }

        fn blind_contract(ttl: u64) -> RequestContract {
            RequestContract {
                tool: crate::tool_routing::ToolId::new("generic"),
                release: "1".into(),
                run_id: Some("run-9".into()),
                tenant_id: Some("acme".into()),
                priority: crate::tool_routing::RequestPriority::Interactive,
                zdr: false,
                cache_ttl_secs: ttl,
                schema_hints: None,
                run_generation: Default::default(),
            }
        }

        /// A state whose blind cache holds one sealed run `acme/run-9` under [`OWNER_KEY`].
        fn state_with_sealed_blind_run(
            job_tx: mpsc::Sender<GpuJob>,
        ) -> (Arc<AppState>, SharedBlindCache) {
            let caches = review_caches(None);
            let blind = Arc::new(crate::gpu_engine::EngineBlindCache::new(
                1 << 20,
                1,
                caches.run_fence(),
            ));
            let key = crate::tool_routing::BlindCacheKey::parse(OWNER_KEY).unwrap();
            let tokens: Vec<i32> = (0..8).collect();
            blind
                .seal_checkpoint(
                    &key,
                    &blind_contract(300),
                    None,
                    crate::gpu_engine::BlindPrefix {
                        tokens: &tokens,
                        image_hashes: &[],
                        mrope_positions: &[],
                    },
                    b"sealed",
                    SystemTime::now()
                        .duration_since(UNIX_EPOCH)
                        .unwrap()
                        .as_secs(),
                )
                .unwrap();
            assert_eq!(blind.stats().active_runs, 1);
            (
                review_state(job_tx, caches, Some(Arc::clone(&blind))),
                blind,
            )
        }

        fn final_turn_headers(key: &str) -> String {
            format!(
                "X-Perence-Tenant-Id: acme\r\nX-Perence-Run-Id: run-9\r\nX-Perence-Cache-Key: {key}\r\nX-Perence-Final-Turn: true\r\n"
            )
        }

        #[tokio::test]
        async fn a3_delete_run_answers_500_until_its_spill_file_is_really_gone() {
            let dir = a3_spill_dir("delete");
            let mut caches = review_caches(Some(dir.clone()));
            let tokens: Vec<i32> = (0..8).collect();
            caches
                .save_checkpoint(
                    &blind_contract(60),
                    &tokens,
                    &[],
                    &[],
                    tokens.len(),
                    b"plaintext",
                )
                .unwrap();
            let file = std::fs::read_dir(&dir)
                .unwrap()
                .next()
                .unwrap()
                .unwrap()
                .path();
            let backup = file.with_extension("backup");
            std::fs::rename(&file, &backup).unwrap();
            std::fs::create_dir(&file).unwrap(); // The unlink now fails, even as root.

            // DELETE never reaches the GPU worker.
            let (job_tx, _jobs) = mpsc::channel(1);
            let state = review_state(job_tx, caches, None);
            let idle = || mpsc::channel(1).1;
            let response =
                exchange_over_http(Arc::clone(&state), idle(), delete_request("run-9"), |_| {})
                    .await;
            assert!(response.starts_with("HTTP/1.1 500"), "{response}");

            std::fs::remove_dir(&file).unwrap();
            std::fs::rename(&backup, &file).unwrap();
            let response = exchange_over_http(state, idle(), delete_request("run-9"), |_| {}).await;
            assert!(response.starts_with("HTTP/1.1 204"), "{response}");
            assert!(!file.exists(), "the retry removed the plaintext checkpoint");
            let _ = std::fs::remove_dir_all(&dir);
        }

        #[tokio::test]
        async fn a3_final_turn_worker_error_still_closes_the_blind_run() {
            let (job_tx, jobs) = mpsc::channel(1);
            let (state, blind) = state_with_sealed_blind_run(job_tx);
            let request = chat_request(&final_turn_headers(OWNER_KEY), &hello(false));
            let response = exchange_over_http(state, jobs, request, |job| {
                job.event_tx
                    .send(StreamEvent::Error("device fault".into()))
                    .ok()
                    .unwrap();
            })
            .await;
            assert!(response.starts_with("HTTP/1.1 500"), "{response}");
            assert_eq!(
                blind.stats().active_runs,
                0,
                "the declared final turn closed its run"
            );
        }

        #[tokio::test]
        async fn a3_final_turn_client_disconnect_still_closes_the_blind_run() {
            let (job_tx, jobs) = mpsc::channel(1);
            let (state, blind) = state_with_sealed_blind_run(job_tx);
            let request = chat_request(&final_turn_headers(OWNER_KEY), &hello(false));
            // The worker keeps the job alive; only the client goes away.
            let (hold_tx, held) = std::sync::mpsc::channel();
            exchange(
                state,
                jobs,
                request,
                move |job| hold_tx.send(job).unwrap(),
                false,
            )
            .await;
            assert_eq!(
                blind.stats().active_runs,
                0,
                "the declared final turn closed its run"
            );
            drop(held);
        }

        #[tokio::test]
        async fn a3_final_turn_with_another_key_leaves_the_run_open() {
            let (job_tx, jobs) = mpsc::channel(1);
            let (state, blind) = state_with_sealed_blind_run(job_tx);
            let request = chat_request(&final_turn_headers(STRANGER_KEY), &hello(false));
            let response = exchange_over_http(state, jobs, request, emit("ok", "stop")).await;
            assert!(response.starts_with("HTTP/1.1 200"), "{response}");
            assert_eq!(
                blind.stats().active_runs,
                1,
                "a key that cannot open the run cannot close it"
            );
        }

        #[test]
        fn a3_periodic_expiry_runs_while_the_gpu_queue_is_full() {
            let (job_tx, _jobs) = mpsc::channel(1);
            let (reply_tx, _reply) = oneshot::channel();
            job_tx
                .try_send(GpuJob::RecentTraces { reply_tx })
                .ok()
                .unwrap();
            assert_eq!(job_tx.capacity(), 0, "the GPU queue is saturated");
            let caches = review_caches(None);
            let blind = Arc::new(crate::gpu_engine::EngineBlindCache::new(
                1 << 20,
                1,
                caches.run_fence(),
            ));
            let key = crate::tool_routing::BlindCacheKey::parse(OWNER_KEY).unwrap();
            let tokens: Vec<i32> = (0..8).collect();
            let long_ago = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_secs()
                - 3600;
            blind
                .seal_checkpoint(
                    &key,
                    &blind_contract(60),
                    None,
                    crate::gpu_engine::BlindPrefix {
                        tokens: &tokens,
                        image_hashes: &[],
                        mrope_positions: &[],
                    },
                    b"stale",
                    long_ago,
                )
                .unwrap();
            let patterns = caches.session_patterns();
            {
                let mut store = patterns.lock().unwrap();
                let k = store.derive_key(Some("acme"), "run-9");
                store.begin_turn(k, Some(Duration::ZERO), false, Instant::now());
                store.end_turn(k, false);
            }
            let state = review_state(job_tx, caches, Some(Arc::clone(&blind)));
            assert_eq!(sweep_expired_caches(&state), 2);
            assert_eq!(blind.stats().active_runs, 0);
            assert_eq!(patterns.lock().unwrap().session_count(), 0);
        }

        #[tokio::test]
        async fn p1_delete_and_expiry_enqueue_device_cache_purge_job() {
            let (job_tx, mut jobs) = mpsc::channel(4);
            let state = review_state(job_tx, review_caches(None), None);
            // Periodic expiry enqueues PurgeDeviceCaches when the queue has space.
            let _ = sweep_expired_caches(&state);
            assert!(
                matches!(jobs.try_recv(), Ok(GpuJob::PurgeDeviceCaches)),
                "periodic expiry must wake an idle GPU worker to purge device caches"
            );

            // DELETE /v1/cache/run/{id} also enqueues PurgeDeviceCaches so idle VRAM is freed.
            let readiness = Arc::new(ServerReadiness::new());
            readiness.set_ready(Arc::clone(&state)).await;
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            let req = "DELETE /v1/cache/run/run-idle HTTP/1.1\r\nHost: localhost\r\nX-Perence-Tenant-Id: acme\r\nContent-Length: 0\r\n\r\n";
            let server = async {
                let (s, _) = listener.accept().await.unwrap();
                handle_connection(s, readiness).await.unwrap();
            };
            let client = async {
                let mut s = TcpStream::connect(addr).await.unwrap();
                s.write_all(req.as_bytes()).await.unwrap();
                let mut response = String::new();
                s.read_to_string(&mut response).await.unwrap();
                response
            };
            let ((), response) = tokio::join!(server, client);
            assert!(response.starts_with("HTTP/1.1 204"), "{response}");
            assert!(
                matches!(jobs.try_recv(), Ok(GpuJob::PurgeDeviceCaches)),
                "DELETE /v1/cache/run must wake an idle GPU worker to purge device caches"
            );
        }

        #[tokio::test]
        async fn debug_ecu_reads_lock_free_without_touching_gpu_worker_queue() {
            // Drop `job_rx` so any attempt to send a `GpuJob` to the GPU worker fails;
            // `GET /debug/ecu` must still return 200 OK lock-free from `AppState`.
            let (job_tx, job_rx) = mpsc::channel(1);
            drop(job_rx);
            let state = review_state(job_tx, review_caches(None), None);
            let readiness = Arc::new(ServerReadiness::new());
            readiness.set_ready(Arc::clone(&state)).await;
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            let req = "GET /debug/ecu HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n";
            let server = async {
                let (s, _) = listener.accept().await.unwrap();
                handle_connection(s, readiness).await.unwrap();
            };
            let client = async {
                let mut s = TcpStream::connect(addr).await.unwrap();
                s.write_all(req.as_bytes()).await.unwrap();
                let mut response = String::new();
                s.read_to_string(&mut response).await.unwrap();
                response
            };
            let ((), response) = tokio::join!(server, client);
            assert!(response.starts_with("HTTP/1.1 200 OK\r\n"), "{response}");
            assert!(response.contains("\"sched_mode\""), "{response}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::protocol::{
        AssistantMessagePayload, CompletionChoicePayload, CompletionResponsePayload,
        OpenAiChatRequest, StopSequenceFilter, StreamChoicePayload, StreamChunkPayload,
        StreamDeltaPayload, StreamToolCallDelta, ToolCallFunctionPayload, ToolCallPayload,
        UsagePayload, parse_cli, usage,
    };

    #[test]
    fn stop_sequence_filter_handles_split_tokens_and_utf8() {
        let mut filter =
            StopSequenceFilter::new(vec!["Observation:".to_string(), "STOP".to_string()]);
        let chunks = ["Hello 世界 ", "Obser", "vat", "ion: ignored", " tail"];
        let mut out = String::new();
        let mut stopped = false;

        for c in chunks {
            let (emitted, hit) = filter.push(c);
            out.push_str(&emitted);
            if hit {
                stopped = true;
                break;
            }
        }
        out.push_str(&filter.finish());
        assert!(stopped);
        assert!(filter.matched());
        assert_eq!(out, "Hello 世界 ");

        // Empty stop list passes through with zero buffering.
        let mut passthrough = StopSequenceFilter::new(Vec::new());
        let (e, hit) = passthrough.push("instant");
        assert!(!hit);
        assert_eq!(e, "instant");
    }

    #[test]
    fn openai_request_parses_chat_template_kwargs_and_sampling() {
        let raw = r#"{
            "model": "Qwen4-35B-A3B-NVFP4",
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{
                "type": "function",
                "function": { "name": "ping", "parameters": { "type": "object" } }
            }],
            "tool_choice": "none",
            "temperature": 0.6,
            "top_p": 0.9,
            "top_k": 40,
            "min_p": 0.05,
            "presence_penalty": 0.2,
            "repetition_penalty": 1.1,
            "max_completion_tokens": 256,
            "stop": "\nUser:",
            "stream": true,
            "stream_options": { "include_usage": true },
            "seed": 12345,
            "chat_template_kwargs": {
                "enable_thinking": false,
                "reasoning_effort": "off",
                "preserve_thinking": false
            }
        }"#;
        let req: OpenAiChatRequest = serde_json::from_str(raw).expect("parse OpenAI request");
        assert_eq!(req.model.as_deref(), Some("Qwen4-35B-A3B-NVFP4"));
        assert_eq!(req.messages.len(), 1);
        assert_eq!(req.tools.as_ref().map(Vec::len), Some(1));
        assert_eq!(req.tool_choice(), Ok(crate::qwen4_chat::ToolChoice::None));
        assert!(req.active_tools().unwrap().is_empty());
        assert!(req.stream);
        assert!(req.stream_options.as_ref().is_some_and(|o| o.include_usage));
        assert_eq!(req.effective_max_tokens(), 256);
        assert_eq!(req.effective_enable_thinking(), Some(false));
        assert_eq!(req.effective_reasoning_effort().as_deref(), Some("off"));
        assert!(!req.effective_preserve_thinking());
        let sp = req.sampling_params_checked().unwrap();
        assert!((sp.temperature - 0.6).abs() < 1e-6);
        assert!((sp.top_p - 0.9).abs() < 1e-6);
        assert_eq!(sp.top_k, 40);
        assert!((sp.min_p - 0.05).abs() < 1e-6);
        assert!((sp.presence_penalty - 0.2).abs() < 1e-6);
        assert!((sp.repetition_penalty - 1.1).abs() < 1e-6);
        assert_eq!(sp.seed, 12345);
        assert_eq!(req.stop.unwrap().into_vec(), vec!["\nUser:".to_string()]);
    }

    #[test]
    fn openai_response_and_sse_payloads_serialize_expected_schema() {
        let resp = CompletionResponsePayload {
            id: "chatcmpl-1".to_string(),
            object: "chat.completion",
            created: 1_700_000_000,
            model: "Qwen4-35B-A3B-NVFP4".to_string(),
            choices: vec![CompletionChoicePayload {
                index: 0,
                message: AssistantMessagePayload {
                    role: "assistant",
                    content: None,
                    reasoning_content: Some("thinking".to_string()),
                    tool_calls: Some(vec![ToolCallPayload {
                        id: "call_0".to_string(),
                        kind: "function",
                        function: ToolCallFunctionPayload {
                            name: "get_weather".to_string(),
                            arguments: r#"{"city":"SF"}"#.to_string(),
                        },
                    }]),
                },
                finish_reason: "tool_calls",
            }],
            usage: UsagePayload {
                prompt_tokens: 10,
                completion_tokens: 5,
                total_tokens: 15,
                ttft_ms: None,
                decode_tps: None,
                state_restore_ms: None,
                prefix_reused_tokens: None,
                decode_stats: None,
                ..UsagePayload::default()
            },
        };
        let resp_val = serde_json::to_value(&resp).expect("serialize completion");
        assert_eq!(resp_val["choices"][0]["finish_reason"], "tool_calls");
        assert_eq!(
            resp_val["choices"][0]["message"]["tool_calls"][0]["type"],
            "function"
        );
        assert_eq!(resp_val["usage"]["total_tokens"], 15);

        let chunk = StreamChunkPayload {
            id: "chatcmpl-1".to_string(),
            object: "chat.completion.chunk",
            created: 1_700_000_000,
            model: "Qwen4-35B-A3B-NVFP4".to_string(),
            choices: vec![StreamChoicePayload {
                index: 0,
                delta: StreamDeltaPayload {
                    role: Some("assistant"),
                    reasoning_content: Some("step".to_string()),
                    content: Some("ok".to_string()),
                    tool_calls: Some(vec![StreamToolCallDelta {
                        index: 0,
                        id: Some("call_0".to_string()),
                        kind: Some("function"),
                        function: super::protocol::StreamToolCallFunctionDelta {
                            name: Some("ping".to_string()),
                            arguments: "{}".to_string(),
                        },
                    }]),
                },
                finish_reason: None,
            }],
            usage: None,
        };
        let chunk_val = serde_json::to_value(&chunk).expect("serialize stream chunk");
        assert_eq!(chunk_val["object"], "chat.completion.chunk");
        assert_eq!(
            chunk_val["choices"][0]["delta"]["tool_calls"][0]["index"],
            0
        );
    }

    #[test]
    fn cli_parses_mtp_and_flags_cleanly() {
        assert!(usage().contains("--enable-mtp"));
        let args: Vec<String> = [
            "--host",
            "127.0.0.1",
            "--port",
            "9000",
            "--enable-mtp",
            "--mtp-steps",
            "2",
            "--no-vision",
            "--precision",
            "nvfp4-dense",
        ]
        .iter()
        .map(|s| (*s).to_string())
        .collect();
        let cfg = parse_cli(&args).expect("parse cli").expect("not help");
        assert_eq!(cfg.bind_addr, "127.0.0.1:9000");
        assert!(cfg.enable_mtp);
        assert_eq!(cfg.mtp_steps, 2);
        assert!(!cfg.enable_vision);
        assert!(cfg.enable_ssd_engram);
    }

    #[test]
    fn cli_parses_rtx5090_flags_bake_state_and_env_fallbacks() {
        use qwen4_core::KvCacheDType;
        use std::collections::HashMap;
        use std::path::PathBuf;

        let env_map: HashMap<&str, &str> = HashMap::from([
            ("PORT", "8080"),
            ("MODEL_DIR", "/cloud-volume/qwen4"),
            ("CACHE_IMAGE", "/cloud-volume/qwen4.q4bin"),
            ("CUBIN_PATH", "/app/qwen4_sm120.cubin"),
            ("STATE_DIR", "/cloud-volume/states"),
            ("KV_DTYPE", "fp8"),
            ("MTP_STEPS", "3"),
        ]);
        let env_lookup = |k: &str| env_map.get(k).map(|v| (*v).to_string());

        let from_env = super::protocol::parse_cli_with_env(&[], env_lookup)
            .expect("parse env")
            .expect("not help");
        assert_eq!(from_env.bind_addr, "0.0.0.0:8080");
        assert_eq!(
            from_env.checkpoint_dir,
            PathBuf::from("/cloud-volume/qwen4")
        );
        assert_eq!(
            from_env.cache_image,
            Some(PathBuf::from("/cloud-volume/qwen4.q4bin"))
        );
        assert_eq!(from_env.cubin_path, PathBuf::from("/app/qwen4_sm120.cubin"));
        assert_eq!(
            from_env.state_dir,
            Some(PathBuf::from("/cloud-volume/states"))
        );
        assert_eq!(from_env.kv_cache_dtype, Some(KvCacheDType::FP8E4M3));
        assert!(from_env.enable_mtp);
        assert_eq!(from_env.mtp_steps, 3);

        // Explicit CLI flags override env vars and parse --bake-state + new serverless flags.
        let cli_args: Vec<String> = [
            "--port",
            "9090",
            "--kv-dtype",
            "bf16",
            "--nvfp4-lm-head",
            "--skip-checksum",
            "--no-cuda-graphs",
            "--state-dir",
            "/tmp/states",
            "--bake-state",
            "planner:2.0.0:/prompts/planner.txt:/tmp/states/planner_v2.0.0.q4state",
        ]
        .iter()
        .map(|s| (*s).to_string())
        .collect();
        let cfg = super::protocol::parse_cli_with_env(&cli_args, env_lookup)
            .expect("parse cli with env")
            .expect("not help");
        assert_eq!(cfg.bind_addr, "0.0.0.0:9090");
        assert_eq!(cfg.kv_cache_dtype, Some(KvCacheDType::BF16));
        assert!(cfg.nvfp4_lm_head);
        assert!(cfg.skip_checksum);
        assert_eq!(cfg.use_cuda_graphs, Some(false));
        assert_eq!(cfg.state_dir, Some(PathBuf::from("/tmp/states")));
        assert_eq!(cfg.bake_states.len(), 1);
        assert_eq!(cfg.bake_states[0].tool_id, "planner");
        assert_eq!(cfg.bake_states[0].release, "2.0.0");
        assert_eq!(
            cfg.bake_states[0].prompt_file,
            PathBuf::from("/prompts/planner.txt")
        );
        assert_eq!(
            cfg.bake_states[0].out_path,
            PathBuf::from("/tmp/states/planner_v2.0.0.q4state")
        );
    }

    #[test]
    fn cli_parses_power_mode_flag_and_env_with_full_auto_eco() {
        use crate::adaptive_ecu::PowerMode;
        use std::collections::HashMap;

        assert!(usage().contains("--power-mode"));
        let empty_env = |_: &str| None;
        let def = super::protocol::parse_cli_with_env(&[], empty_env)
            .expect("default parse")
            .expect("not help");
        assert_eq!(def.power_mode, PowerMode::Auto);

        let env_eco: HashMap<&str, &str> = HashMap::from([("QWEN4_POWER_MODE", "eco")]);
        let from_env =
            super::protocol::parse_cli_with_env(&[], |k| env_eco.get(k).map(|v| (*v).to_string()))
                .expect("env eco")
                .expect("not help");
        assert_eq!(from_env.power_mode, PowerMode::Eco);

        let cli_full: Vec<String> = ["--power-mode", "full"]
            .iter()
            .map(|s| (*s).to_string())
            .collect();
        let override_full = super::protocol::parse_cli_with_env(&cli_full, |k| {
            env_eco.get(k).map(|v| (*v).to_string())
        })
        .expect("cli full overrides env eco")
        .expect("not help");
        assert_eq!(override_full.power_mode, PowerMode::Full);

        let cli_bad: Vec<String> = ["--power-mode", "turbo"]
            .iter()
            .map(|s| (*s).to_string())
            .collect();
        assert!(super::protocol::parse_cli_with_env(&cli_bad, empty_env).is_err());
    }

    #[test]
    fn cli_parses_dflash2_dir_flag_with_env_fallback() {
        use std::path::PathBuf;

        let no_env = |_: &str| None;
        let defaults = super::protocol::parse_cli_with_env(&[], no_env)
            .expect("parse")
            .expect("not help");
        assert_eq!(defaults.dflash2_dir, None);

        let env = |k: &str| (k == "DFLASH2_DIR").then(|| "/models/dflash2-env".to_string());
        let from_env = super::protocol::parse_cli_with_env(&[], env)
            .expect("parse env")
            .expect("not help");
        assert_eq!(from_env.dflash2_dir, Some(PathBuf::from("/models/dflash2-env")));

        let blank = |k: &str| (k == "DFLASH2_DIR").then(|| "  ".to_string());
        let from_blank = super::protocol::parse_cli_with_env(&[], blank)
            .expect("parse blank env")
            .expect("not help");
        assert_eq!(from_blank.dflash2_dir, None);

        let args: Vec<String> = ["--dflash2-dir", "/models/dflash2"]
            .iter()
            .map(|s| (*s).to_string())
            .collect();
        let from_flag = super::protocol::parse_cli_with_env(&args, env)
            .expect("parse flag")
            .expect("not help");
        assert_eq!(from_flag.dflash2_dir, Some(PathBuf::from("/models/dflash2")));

        let missing: Vec<String> = vec!["--dflash2-dir".to_string()];
        assert!(super::protocol::parse_cli_with_env(&missing, no_env).is_err());
        assert!(super::protocol::usage().contains("--dflash2-dir <PATH>"));
    }

    #[test]
    fn ping_response_returns_204_while_loading_and_200_healthy_when_ready() {
        let loading = super::protocol::format_ping_response(false);
        assert!(loading.starts_with("HTTP/1.1 204 No Content\r\n"));
        assert!(loading.contains("Content-Length: 0\r\n"));

        let ready = super::protocol::format_ping_response(true);
        assert!(ready.starts_with("HTTP/1.1 200 OK\r\n"));
        assert!(ready.ends_with(r#"{"status":"healthy"}"#));
    }

    #[test]
    fn openai_request_parses_response_format_schema_tool_hints_and_telemetry_headers() {
        let raw = r#"{
            "model": "Qwen4-35B-A3B-NVFP4",
            "messages": [
                {"role": "system", "content": "System prompt: tool-alpha."},
                {"role": "user", "content": "Classify item"}
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "planner_result",
                    "schema": {
                        "type": "object",
                        "required": ["title", "price"],
                        "properties": {
                            "title": {"type": "string"},
                            "price": {"type": "number"}
                        }
                    }
                }
            }
        }"#;
        let req: OpenAiChatRequest = serde_json::from_str(raw).expect("parse request");
        let lookahead = req
            .json_schema_lookahead()
            .expect("should build JsonSchemaLookahead from response_format");
        assert_eq!(
            lookahead.propose_next_literal("").as_deref(),
            Some("{\n  \"title\": \"")
        );

        let raw_val: serde_json::Value = serde_json::from_str(raw).expect("parse value");
        let hint = crate::RequestToolHint::resolve(
            [
                ("x-perence-tool", "reviewer"),
                ("x-perence-release", "2.1.0"),
            ],
            Some(&raw_val),
            None,
        )
        .expect("resolve tool hint");
        assert_eq!(hint.tool.as_tool_id(), "reviewer");
        assert_eq!(hint.release, "2.1.0");

        let headers = super::protocol::format_perence_telemetry_headers(18.5, 195.25, 1.35, 1408);
        assert!(headers.contains("x-perence-ttft-ms: 18.50\r\n"));
        assert!(headers.contains("x-perence-decode-tps: 195.25\r\n"));
        assert!(headers.contains("x-perence-state-restore-ms: 1.35\r\n"));
        assert!(headers.contains("x-perence-prefix-reused: 1408\r\n"));
    }

    #[test]
    fn sse_response_headers_disable_proxy_buffering_and_chunk_encoder_coalesces_single_frame() {
        let head = super::protocol::format_sse_response_headers_keep_alive(false);
        assert!(head.starts_with("HTTP/1.1 200 OK\r\n"));
        assert!(head.contains("Content-Type: text/event-stream; charset=utf-8\r\n"));
        assert!(head.contains("Transfer-Encoding: chunked\r\n"));
        assert!(head.contains("X-Accel-Buffering: no\r\n"));
        assert!(head.ends_with("\r\n\r\n"));

        let payload = b"data: {\"ok\":true}\n\n";
        let frame = super::protocol::encode_http_chunk(payload);
        assert_eq!(frame, b"13\r\ndata: {\"ok\":true}\n\n\r\n");
        assert!(super::protocol::encode_http_chunk(b"").is_empty());
    }

    #[test]
    fn bake_state_prompt_tokens_match_exact_chat_prefix_for_text_and_multimodal() {
        use crate::qwen4_chat::{
            ChatEncodeOptions, ChatMessage, ContentPart, IM_END, IM_START, IMAGE_PAD, ImageUrl,
            ImageUrlValue, MessageContent, Qwen4ChatEncoder, ReasoningEffort, THINK_CLOSE,
            THINK_OPEN, TOOL_CALL_CLOSE, TOOL_CALL_OPEN, VISION_END, VISION_START,
            compute_mrope_positions, expand_image_pad_tokens,
        };
        use crate::qwen4_tokenizer::{
            IM_END_ID, IM_START_ID, IMAGE_PAD_ID, Qwen4Tokenizer, TOOL_CALL_CLOSE_ID,
            TOOL_CALL_OPEN_ID, VISION_END_ID, VISION_START_ID,
        };
        use std::collections::HashMap;

        let mut ranks = HashMap::new();
        for b in 0u8..=255u8 {
            ranks.insert(vec![b], i32::from(b));
        }
        let mut specials = HashMap::new();
        specials.insert(IM_START_ID, IM_START.to_string());
        specials.insert(IM_END_ID, IM_END.to_string());
        specials.insert(VISION_START_ID, VISION_START.to_string());
        specials.insert(VISION_END_ID, VISION_END.to_string());
        specials.insert(IMAGE_PAD_ID, IMAGE_PAD.to_string());
        specials.insert(TOOL_CALL_OPEN_ID, TOOL_CALL_OPEN.to_string());
        specials.insert(TOOL_CALL_CLOSE_ID, TOOL_CALL_CLOSE.to_string());
        specials.insert(248_068, THINK_OPEN.to_string());
        specials.insert(248_069, THINK_CLOSE.to_string());
        let tok = Qwen4Tokenizer::from_in_memory(ranks, specials).expect("in-memory tokenizer");

        let sys_prompt = "System prompt: tool-alpha. Return valid JSON.";
        // Default ServerCli bake_reasoning_effort must match PERENCE-Standard-R production config (Low).
        let default_cli = super::protocol::ServerCli::default();
        assert_eq!(default_cli.bake_reasoning_effort, ReasoningEffort::Low);
        assert!(super::protocol::usage().contains("default: low"));

        // Even if the prompt file on disk has a trailing newline, trimming keeps exact token parity.
        let baked_tokens = super::protocol::encode_bake_state_prompt_tokens(
            &tok,
            &format!("{sys_prompt}\n"),
            default_cli.bake_reasoning_effort,
        )
        .expect("encode bake prompt");
        assert!(!baked_tokens.is_empty());

        // 1. Text-only [system, user] request with enable_thinking=true, reasoning_effort="low" (as sent by perence_bench).
        let text_msgs = vec![
            ChatMessage::system(sys_prompt),
            ChatMessage::user("Selling iPhone 15 Pro 256GB, £540."),
        ];
        let text_encoded = Qwen4ChatEncoder::encode_segments(
            &text_msgs,
            None,
            &ChatEncodeOptions {
                add_generation_prompt: true,
                enable_thinking: Some(true),
                reasoning_effort: Some("low".to_string()),
                preserve_thinking: true,
                tool_choice: crate::qwen4_chat::ToolChoice::Auto,
            },
        )
        .expect("encode text chat");
        let text_tokens = text_encoded.to_tokens(&tok);
        assert!(
            text_tokens.starts_with(&baked_tokens),
            "baked tokens must be exact token-for-token prefix of text-only chat prompt"
        );
        assert!(text_tokens.len() > baked_tokens.len());

        // 2. Multimodal [system, user(text + image_url)] after expand_image_pad_tokens & mRoPE.
        let mm_msgs = vec![
            ChatMessage::system(sys_prompt),
            ChatMessage::user(MessageContent::Parts(vec![
                ContentPart::Text {
                    text: "3 photos below.".to_string(),
                },
                ContentPart::ImageUrl {
                    image_url: ImageUrlValue::Object(ImageUrl {
                        url: "data:image/jpeg;base64,AA==".to_string(),
                        detail: None,
                    }),
                },
            ])),
        ];
        let mm_encoded = Qwen4ChatEncoder::encode_segments(
            &mm_msgs,
            None,
            &ChatEncodeOptions {
                add_generation_prompt: true,
                enable_thinking: Some(true),
                reasoning_effort: Some("low".to_string()),
                preserve_thinking: true,
                tool_choice: crate::qwen4_chat::ToolChoice::Auto,
            },
        )
        .expect("encode multimodal chat");
        let raw_mm_tokens = mm_encoded.to_tokens(&tok);
        let grids = vec![(1usize, 4usize, 4usize)];
        let expanded_mm_tokens = expand_image_pad_tokens(&raw_mm_tokens, &grids, IMAGE_PAD_ID, 2)
            .expect("expand image pad tokens");
        assert!(
            expanded_mm_tokens.starts_with(&baked_tokens),
            "baked tokens must be exact token-for-token prefix of multimodal chat prompt"
        );
        let (pos_t, pos_h, pos_w) =
            compute_mrope_positions(&expanded_mm_tokens, &grids, IMAGE_PAD_ID, 2);
        for idx in 0..baked_tokens.len() {
            let p = idx as i32;
            assert_eq!((pos_t[idx], pos_h[idx], pos_w[idx]), (p, p, p));
        }

        // 3. Explicit ReasoningEffort::Off and ReasoningEffort::High match their respective live requests.
        let baked_off = super::protocol::encode_bake_state_prompt_tokens(
            &tok,
            sys_prompt,
            ReasoningEffort::Off,
        )
        .expect("encode bake prompt off");
        let off_tokens = Qwen4ChatEncoder::encode_segments(
            &text_msgs,
            None,
            &ChatEncodeOptions {
                add_generation_prompt: true,
                enable_thinking: Some(false),
                reasoning_effort: None,
                preserve_thinking: true,
                tool_choice: crate::qwen4_chat::ToolChoice::Auto,
            },
        )
        .expect("encode off chat")
        .to_tokens(&tok);
        assert!(off_tokens.starts_with(&baked_off));
        assert_ne!(baked_tokens, baked_off);

        let baked_high = super::protocol::encode_bake_state_prompt_tokens(
            &tok,
            sys_prompt,
            ReasoningEffort::High,
        )
        .expect("encode bake prompt high");
        let high_tokens = Qwen4ChatEncoder::encode_segments(
            &text_msgs,
            None,
            &ChatEncodeOptions {
                add_generation_prompt: true,
                enable_thinking: None,
                reasoning_effort: None,
                preserve_thinking: true,
                tool_choice: crate::qwen4_chat::ToolChoice::Auto,
            },
        )
        .expect("encode high chat")
        .to_tokens(&tok);
        assert!(high_tokens.starts_with(&baked_high));
        assert_ne!(baked_tokens, baked_high);
    }

    #[test]
    fn cli_parses_swizzle_nvfp4_scales_and_nvfp4_lm_head_env_vars_and_overrides() {
        use crate::qwen4_chat::ReasoningEffort;
        use std::collections::HashMap;

        let env_on: HashMap<&str, &str> = HashMap::from([
            ("SWIZZLE_NVFP4_SCALES", "1"),
            ("NVFP4_LM_HEAD", "1"),
            ("BAKE_REASONING_EFFORT", "high"),
        ]);
        let cfg_on =
            super::protocol::parse_cli_with_env(&[], |k| env_on.get(k).map(|v| (*v).to_string()))
                .expect("parse env on")
                .expect("not help");
        assert!(cfg_on.swizzle_nvfp4_scales);
        assert!(cfg_on.nvfp4_lm_head);
        assert_eq!(cfg_on.bake_reasoning_effort, ReasoningEffort::High);

        let env_off: HashMap<&str, &str> =
            HashMap::from([("SWIZZLE_NVFP4_SCALES", "0"), ("NVFP4_LM_HEAD", "false")]);
        let cfg_off =
            super::protocol::parse_cli_with_env(&[], |k| env_off.get(k).map(|v| (*v).to_string()))
                .expect("parse env off")
                .expect("not help");
        assert!(!cfg_off.swizzle_nvfp4_scales);
        assert!(!cfg_off.nvfp4_lm_head);

        // Explicit CLI flags override env vars.
        let cli_override: Vec<String> = [
            "--no-swizzle-nvfp4-scales",
            "--no-nvfp4-lm-head",
            "--bake-reasoning-effort",
            "off",
        ]
        .iter()
        .map(|s| (*s).to_string())
        .collect();
        let cfg_over = super::protocol::parse_cli_with_env(&cli_override, |k| {
            env_on.get(k).map(|v| (*v).to_string())
        })
        .expect("parse cli override")
        .expect("not help");
        assert!(!cfg_over.swizzle_nvfp4_scales);
        assert!(!cfg_over.nvfp4_lm_head);
        assert_eq!(cfg_over.bake_reasoning_effort, ReasoningEffort::Off);
    }

    #[test]
    fn v7_cli_parses_load_mode_network_and_env_fallback() {
        use std::collections::HashMap;

        let env_net: HashMap<&str, &str> = HashMap::from([("LOAD_MODE", "network")]);
        let cfg_env =
            super::protocol::parse_cli_with_env(&[], |k| env_net.get(k).map(|v| (*v).to_string()))
                .expect("parse LOAD_MODE env")
                .expect("not help");
        assert_eq!(cfg_env.load_mode, "network");

        let cli_direct: Vec<String> = ["--load-mode", "direct"]
            .iter()
            .map(|s| (*s).to_string())
            .collect();
        let cfg_cli = super::protocol::parse_cli_with_env(&cli_direct, |k| {
            env_net.get(k).map(|v| (*v).to_string())
        })
        .expect("CLI overrides LOAD_MODE env")
        .expect("not help");
        assert_eq!(cfg_cli.load_mode, "direct");

        let cli_bad: Vec<String> = ["--load-mode", "bogus"]
            .iter()
            .map(|s| (*s).to_string())
            .collect();
        assert!(
            super::protocol::parse_cli_with_env(&cli_bad, |_| None).is_err(),
            "invalid --load-mode must fail cleanly"
        );
        assert!(super::protocol::usage().contains("network"));
    }

    #[test]
    fn v7_openai_request_zero_clone_parses_tool_hint_and_recursive_json_schema_lookahead() {
        let raw = br#"{
            "model": "Qwen4-35B-A3B-NVFP4",
            "metadata": {"perence_tool": "planner", "perence_release": "2.0.0"},
            "messages": [
                {"role": "system", "content": "System prompt: tool-gamma."},
                {"role": "user", "content": "Check this listing"}
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "nested_planner",
                    "schema": {
                        "type": "object",
                        "required": ["meta", "verdict"],
                        "properties": {
                            "meta": {
                                "type": "object",
                                "required": ["status"],
                                "properties": {
                                    "status": {"const": "ok"}
                                }
                            },
                            "verdict": {"type": "string"}
                        }
                    }
                }
            }
        }"#;
        let req: OpenAiChatRequest = serde_json::from_slice(raw).expect("zero-clone slice parse");

        // Header > metadata > system prompt priority without cloning full serde_json::Value DOM.
        let hdr_hint = req
            .resolve_tool_hint([
                ("x-perence-tool", "chat-assistant"),
                ("x-perence-release", "3.0.0"),
            ])
            .expect("header hint");
        assert_eq!(hdr_hint.tool.as_tool_id(), "chat-assistant");
        assert_eq!(hdr_hint.release, "3.0.0");

        let meta_hint = req.resolve_tool_hint([]).expect("metadata hint");
        assert_eq!(meta_hint.tool.as_tool_id(), "planner");
        assert_eq!(meta_hint.release, "2.0.0");

        let lookahead = req
            .json_schema_lookahead()
            .expect("recursive lookahead from response_format");
        assert_eq!(
            lookahead.next_literal("").as_deref(),
            Some("{\n  \"meta\": {\n    \"status\": \"ok\"")
        );
    }

    #[test]
    fn v9_cli_defaults_to_load_mode_auto_and_emits_x_perence_decode_stats_header() {
        use crate::gpu_engine::DecodeStats;
        use std::collections::HashMap;

        // Default CLI load_mode is `auto`.
        let cfg_default = super::protocol::parse_cli_with_env(&[], |_| None)
            .expect("default CLI")
            .expect("not help");
        assert_eq!(cfg_default.load_mode, "auto");

        // All 4 load modes parse cleanly via CLI and env.
        for mode in ["auto", "direct", "warm", "network"] {
            let cli_args: Vec<String> = ["--load-mode", mode]
                .iter()
                .map(|s| (*s).to_string())
                .collect();
            let parsed = super::protocol::parse_cli_with_env(&cli_args, |_| None)
                .expect("parse --load-mode")
                .expect("not help");
            assert_eq!(parsed.load_mode, mode);

            let env_map: HashMap<&str, &str> = HashMap::from([("LOAD_MODE", mode)]);
            let parsed_env = super::protocol::parse_cli_with_env(&[], |k| {
                env_map.get(k).map(|v| (*v).to_string())
            })
            .expect("parse LOAD_MODE env")
            .expect("not help");
            assert_eq!(parsed_env.load_mode, mode);
        }
        assert!(super::protocol::usage().contains("auto | direct | warm | network"));

        // `X-Perence-Decode-Stats` telemetry header formatting.
        let decode_stats = DecodeStats {
            decode_rounds: 100,
            total_emitted: 350,
            verify_us: 210_500,
            mtp_us: 31_200,
            restore_us: 4_800,
            host_us: 9_100,
            json_draft_tokens: 20,
            ngram_draft_tokens: 15,
            mtp_skip_rounds: 12,
            ..DecodeStats::default()
        };
        let headers = super::protocol::format_perence_telemetry_headers_with_decode_stats(
            18.5,
            195.25,
            1.35,
            1408,
            &decode_stats,
        );
        assert!(headers.contains("x-perence-ttft-ms: 18.50\r\n"));
        assert!(headers.contains("x-perence-decode-tps: 195.25\r\n"));
        assert!(headers.contains(
            "X-Perence-Decode-Stats: rounds=100,emitted=350,avg_emit=3.50,verify_ms=210.5,engram_ms=0.0,mtp_ms=31.2,restore_ms=4.8,host_ms=9.1,json_drafts=20,ngram_drafts=15,suffix_drafts=0,skips=12,b_hist=0/0/0/0/0/0/0/0,pf_vision_ms=0.0,pf_restore_ms=0.0,pf_ms=0.0,pf_tok0_ms=0.0\r\n"
        ));
    }

    #[test]
    fn v10_sse_usage_chunk_carries_decode_stats_and_entrypoint_defaults_mtp_2() {
        let decode_stats = crate::gpu_engine::DecodeStats {
            decode_rounds: 50,
            total_emitted: 94,
            verify_us: 100_000,
            mtp_us: 12_000,
            restore_us: 1_500,
            host_us: 3_000,
            json_draft_tokens: 18,
            ngram_draft_tokens: 6,
            mtp_skip_rounds: 5,
            ..crate::gpu_engine::DecodeStats::default()
        };
        let usage_chunk = StreamChunkPayload {
            id: "chatcmpl-v10".to_string(),
            object: "chat.completion.chunk",
            created: 1_700_000_000,
            model: "Qwen4-35B-A3B-NVFP4".to_string(),
            choices: Vec::new(),
            usage: Some(UsagePayload {
                prompt_tokens: 512,
                completion_tokens: 94,
                total_tokens: 606,
                ttft_ms: Some(45.2),
                decode_tps: Some(520.0),
                state_restore_ms: Some(0.1),
                prefix_reused_tokens: Some(400),
                decode_stats: Some(decode_stats.format_header_value()),
                ..UsagePayload::default()
            }),
        };
        let chunk_val = serde_json::to_value(&usage_chunk).expect("serialize SSE usage chunk");
        assert_eq!(chunk_val["object"], "chat.completion.chunk");
        assert_eq!(chunk_val["choices"], serde_json::json!([]));
        assert_eq!(
            chunk_val["usage"]["decode_stats"],
            "rounds=50,emitted=94,avg_emit=1.88,verify_ms=100.0,engram_ms=0.0,mtp_ms=12.0,restore_ms=1.5,host_ms=3.0,json_drafts=18,ngram_drafts=6,suffix_drafts=0,skips=5,b_hist=0/0/0/0/0/0/0/0,pf_vision_ms=0.0,pf_restore_ms=0.0,pf_ms=0.0,pf_tok0_ms=0.0"
        );

        let usage_no_stats = UsagePayload {
            prompt_tokens: 10,
            completion_tokens: 5,
            total_tokens: 15,
            ttft_ms: None,
            decode_tps: None,
            state_restore_ms: None,
            prefix_reused_tokens: None,
            decode_stats: None,
            ..UsagePayload::default()
        };
        let no_stats_val = serde_json::to_value(&usage_no_stats).expect("serialize UsagePayload");
        assert!(no_stats_val.get("decode_stats").is_none());
    }

    #[test]
    fn debug_profile_route_and_http_json_formatting() {
        assert!(super::protocol::is_debug_profile_route(
            "GET",
            "/debug/profile"
        ));
        assert!(super::protocol::is_debug_profile_route(
            "GET",
            "/debug/profile?foo=1"
        ));
        assert!(!super::protocol::is_debug_profile_route(
            "POST",
            "/debug/profile"
        ));
        assert!(!super::protocol::is_debug_profile_route(
            "GET",
            "/v1/models"
        ));

        let payload = serde_json::json!({
            "kv_pos": 1024,
            "boot": { "load_mode_resolved": "direct", "use_pdl": true },
            "cuda_graphs_us": { "b1": { "greedy_top1": 1820.5 } }
        });
        let http = super::protocol::format_debug_profile_response(&payload);
        assert!(http.starts_with("HTTP/1.1 200 OK\r\n"));
        assert!(http.contains("Content-Type: application/json\r\n"));
        let (_, body) = http
            .split_once("\r\n\r\n")
            .expect("HTTP response has header/body separator");
        let parsed: serde_json::Value =
            serde_json::from_str(body).expect("parse debug profile JSON body");
        assert_eq!(parsed["kv_pos"], 1024);
        assert_eq!(parsed["boot"]["load_mode_resolved"], "direct");
        assert_eq!(parsed["cuda_graphs_us"]["b1"]["greedy_top1"], 1820.5);
    }

    #[test]
    fn debug_profile_counters_query_is_parsed_on_the_same_route() {
        use super::protocol::{DebugProfileQuery, is_debug_profile_route};

        assert!(is_debug_profile_route("GET", "/debug/profile?counters=1"));
        assert_eq!(
            DebugProfileQuery::from_raw_path("/debug/profile"),
            DebugProfileQuery::Full
        );
        assert_eq!(
            DebugProfileQuery::from_raw_path("/debug/profile?foo=1"),
            DebugProfileQuery::Full
        );
        assert_eq!(
            DebugProfileQuery::from_raw_path("/debug/profile?counters=1"),
            DebugProfileQuery::Counters
        );
        assert_eq!(
            DebugProfileQuery::from_raw_path("/debug/profile?foo=1&counters=1"),
            DebugProfileQuery::Counters
        );
        assert_eq!(
            DebugProfileQuery::from_raw_path("/debug/profile?counters=0"),
            DebugProfileQuery::Full
        );
        assert_eq!(
            DebugProfileQuery::from_raw_path("/debug/profile?counters"),
            DebugProfileQuery::Full
        );

        // Only the full profile resets request state, so only it may stop batch admissions.
        assert!(!DebugProfileQuery::Full.runs_inline_between_ticks());
        assert!(DebugProfileQuery::Full.needs_batch_drain());
        assert!(DebugProfileQuery::Counters.runs_inline_between_ticks());
        assert!(!DebugProfileQuery::Counters.needs_batch_drain());
    }

    #[test]
    fn v12_cli_parses_qwen4_mtp_steps_env_and_defaults_enable_mtp_to_3() {
        use std::collections::HashMap;

        // `--enable-mtp` without `--mtp-steps` or env defaults to 3 in V12.
        let args = vec!["--enable-mtp".to_string()];
        let cfg = super::protocol::parse_cli_with_env(&args, |_| None)
            .expect("parse --enable-mtp")
            .expect("not help");
        assert!(cfg.enable_mtp);
        assert_eq!(cfg.mtp_steps, 3);

        // `QWEN4_MTP_STEPS` sets MTP steps (clamped to 1..=4) and enables MTP.
        let env_map: HashMap<&str, &str> = HashMap::from([("QWEN4_MTP_STEPS", "4")]);
        let from_qwen4_env =
            super::protocol::parse_cli_with_env(&[], |k| env_map.get(k).map(|v| (*v).to_string()))
                .expect("parse QWEN4_MTP_STEPS=4")
                .expect("not help");
        assert!(from_qwen4_env.enable_mtp);
        assert_eq!(from_qwen4_env.mtp_steps, 4);

        // `QWEN4_MTP_STEPS=9` clamps to 4.
        let env_high: HashMap<&str, &str> = HashMap::from([("QWEN4_MTP_STEPS", "9")]);
        let clamped_high =
            super::protocol::parse_cli_with_env(&[], |k| env_high.get(k).map(|v| (*v).to_string()))
                .expect("parse QWEN4_MTP_STEPS=9")
                .expect("not help");
        assert!(clamped_high.enable_mtp);
        assert_eq!(clamped_high.mtp_steps, 4);

        // `QWEN4_MTP_STEPS=0` disables MTP (0 steps, does not load MTP weights) without breaking DFlash2.
        let env_low: HashMap<&str, &str> = HashMap::from([("QWEN4_MTP_STEPS", "0")]);
        let disabled_mtp =
            super::protocol::parse_cli_with_env(&[], |k| env_low.get(k).map(|v| (*v).to_string()))
                .expect("parse QWEN4_MTP_STEPS=0")
                .expect("not help");
        assert!(!disabled_mtp.enable_mtp);
        assert_eq!(disabled_mtp.mtp_steps, 0);

        // `--mtp-steps 4` and `MTP_STEPS=4` are accepted in V12, while `5` is rejected.
        let cli_4 = super::protocol::parse_cli_with_env(
            &["--mtp-steps".to_string(), "4".to_string()],
            |_| None,
        )
        .expect("parse --mtp-steps 4")
        .expect("not help");
        assert!(cli_4.enable_mtp);
        assert_eq!(cli_4.mtp_steps, 4);
        assert!(
            super::protocol::parse_cli_with_env(
                &["--mtp-steps".to_string(), "5".to_string()],
                |_| None
            )
            .is_err()
        );
    }

    fn byte_level_test_tokenizer() -> crate::qwen4_tokenizer::Qwen4Tokenizer {
        use crate::qwen4_chat::{
            IM_END, IM_START, IMAGE_PAD, THINK_CLOSE, THINK_OPEN, TOOL_CALL_CLOSE, TOOL_CALL_OPEN,
            VISION_END, VISION_START,
        };
        use crate::qwen4_tokenizer::{
            IM_END_ID, IM_START_ID, IMAGE_PAD_ID, Qwen4Tokenizer, TOOL_CALL_CLOSE_ID,
            TOOL_CALL_OPEN_ID, VISION_END_ID, VISION_START_ID,
        };
        use std::collections::HashMap;

        let mut ranks = HashMap::new();
        for b in 0u8..=255u8 {
            ranks.insert(vec![b], i32::from(b));
        }
        let mut specials = HashMap::new();
        specials.insert(IM_START_ID, IM_START.to_string());
        specials.insert(IM_END_ID, IM_END.to_string());
        specials.insert(VISION_START_ID, VISION_START.to_string());
        specials.insert(VISION_END_ID, VISION_END.to_string());
        specials.insert(IMAGE_PAD_ID, IMAGE_PAD.to_string());
        specials.insert(TOOL_CALL_OPEN_ID, TOOL_CALL_OPEN.to_string());
        specials.insert(TOOL_CALL_CLOSE_ID, TOOL_CALL_CLOSE.to_string());
        specials.insert(248_068, THINK_OPEN.to_string());
        specials.insert(248_069, THINK_CLOSE.to_string());
        Qwen4Tokenizer::from_in_memory(ranks, specials).expect("in-memory tokenizer")
    }

    fn png_bytes(width: u32, height: u32) -> Vec<u8> {
        let img = image::RgbImage::from_fn(width, height, |x, y| {
            image::Rgb([(x % 251) as u8, (y % 241) as u8, ((x + y) % 239) as u8])
        });
        let mut out = std::io::Cursor::new(Vec::new());
        image::DynamicImage::ImageRgb8(img)
            .write_to(&mut out, image::ImageFormat::Png)
            .expect("encode test PNG");
        out.into_inner()
    }

    #[test]
    fn wave2b_cli_parses_max_concurrent_slots_flag_env_and_clamps() {
        use std::collections::HashMap;

        assert!(usage().contains("--max-concurrent-slots"));
        assert!(usage().contains("QWEN4_MAX_CONCURRENT_SLOTS"));

        let default_cfg = super::protocol::parse_cli_with_env(&[], |_| None)
            .expect("default CLI")
            .expect("not help");
        assert_eq!(default_cfg.max_concurrent_slots, 64);
        assert_eq!(default_cfg.max_concurrent_slots_override, None);

        let env_map: HashMap<&str, &str> = HashMap::from([("QWEN4_MAX_CONCURRENT_SLOTS", "4")]);
        let env_lookup = |k: &str| env_map.get(k).map(|v| (*v).to_string());
        let from_env = super::protocol::parse_cli_with_env(&[], env_lookup)
            .expect("parse env")
            .expect("not help");
        assert_eq!(from_env.max_concurrent_slots, 4);
        assert_eq!(from_env.max_concurrent_slots_override, Some(4));

        let flag = vec!["--max-concurrent-slots".to_string(), "8".to_string()];
        let from_flag = super::protocol::parse_cli_with_env(&flag, env_lookup)
            .expect("flag overrides env")
            .expect("not help");
        assert_eq!(from_flag.max_concurrent_slots, 8);
        assert_eq!(from_flag.max_concurrent_slots_override, Some(8));

        let sixty_four = vec!["--max-concurrent-slots".to_string(), "64".to_string()];
        let full = super::protocol::parse_cli_with_env(&sixty_four, |_| None)
            .expect("64 slots")
            .expect("not help");
        assert_eq!(full.max_concurrent_slots_override, Some(64));

        let too_high = vec!["--max-concurrent-slots".to_string(), "99".to_string()];
        let clamped_high = super::protocol::parse_cli_with_env(&too_high, |_| None)
            .expect("clamp high")
            .expect("not help");
        assert_eq!(clamped_high.max_concurrent_slots, 64);
        assert_eq!(clamped_high.max_concurrent_slots_override, Some(64));

        let env_zero: HashMap<&str, &str> = HashMap::from([("QWEN4_MAX_CONCURRENT_SLOTS", "0")]);
        let clamped_low =
            super::protocol::parse_cli_with_env(&[], |k| env_zero.get(k).map(|v| (*v).to_string()))
                .expect("clamp low")
                .expect("not help");
        assert_eq!(clamped_low.max_concurrent_slots, 1);
        assert_eq!(clamped_low.max_concurrent_slots_override, Some(1));

        let bad = vec!["--max-concurrent-slots".to_string(), "many".to_string()];
        assert!(super::protocol::parse_cli_with_env(&bad, |_| None).is_err());
    }

    #[test]
    fn wave0b_cli_max_seq_len_defaults_to_auto_and_env_or_flag_pins_it() {
        use std::collections::HashMap;

        assert_eq!(
            super::protocol::MAX_CONCURRENT_SLOTS,
            qwen4_cache::paged_slot_pool::MAX_CONCURRENT_SLOTS
        );
        assert!(usage().contains("MAX_SEQ_LEN"));

        let default_cfg = super::protocol::parse_cli_with_env(&[], |_| None)
            .expect("default CLI")
            .expect("not help");
        assert_eq!(default_cfg.max_seq_len, 65_536);
        assert!(default_cfg.max_seq_len_auto);

        let env_map: HashMap<&str, &str> = HashMap::from([("MAX_SEQ_LEN", "32768")]);
        let env_lookup = |k: &str| env_map.get(k).map(|v| (*v).to_string());
        let from_env = super::protocol::parse_cli_with_env(&[], env_lookup)
            .expect("parse env")
            .expect("not help");
        assert_eq!(from_env.max_seq_len, 32_768);
        assert!(!from_env.max_seq_len_auto);

        let flag = vec!["--max-seq-len".to_string(), "131072".to_string()];
        let from_flag = super::protocol::parse_cli_with_env(&flag, env_lookup)
            .expect("flag overrides env")
            .expect("not help");
        assert_eq!(from_flag.max_seq_len, 131_072);
        assert!(!from_flag.max_seq_len_auto);

        let bad_env: HashMap<&str, &str> = HashMap::from([("MAX_SEQ_LEN", "lots")]);
        assert!(
            super::protocol::parse_cli_with_env(&[], |k| bad_env.get(k).map(|v| (*v).to_string()))
                .is_err()
        );
    }

    #[test]
    fn pro6000_vit_max_pixels_env_var_and_cli_override() {
        use std::collections::HashMap;

        let default_cfg = super::protocol::parse_cli_with_env(&[], |_| None)
            .expect("default CLI")
            .expect("not help");
        assert_eq!(default_cfg.max_image_pixels, 1_048_576);

        // 1080p aligned to 32px merge factor: 1920 * 1088 = 2_088_960
        let env_map: HashMap<&str, &str> = HashMap::from([("VIT_MAX_PIXELS", "2088960")]);
        let env_lookup = |k: &str| env_map.get(k).map(|v| (*v).to_string());
        let from_env = super::protocol::parse_cli_with_env(&[], env_lookup)
            .expect("parse VIT_MAX_PIXELS")
            .expect("not help");
        assert_eq!(from_env.max_image_pixels, 2_088_960);

        let flag = vec!["--max-image-pixels".to_string(), "1048576".to_string()];
        let from_flag = super::protocol::parse_cli_with_env(&flag, env_lookup)
            .expect("flag overrides env")
            .expect("not help");
        assert_eq!(from_flag.max_image_pixels, 1_048_576);

        let bad_env: HashMap<&str, &str> = HashMap::from([("VIT_MAX_PIXELS", "huge")]);
        assert!(
            super::protocol::parse_cli_with_env(&[], |k| bad_env.get(k).map(|v| (*v).to_string()))
                .is_err()
        );
    }

    #[test]
    fn wave2b_request_contract_parses_headers_and_body_without_image_bytes() {
        use crate::tool_routing::{RequestPriority, ToolId};

        let body = br#"{
            "model": "Qwen4-35B-A3B-NVFP4",
            "prompt_cache_key": "run-42",
            "store": true,
            "metadata": {"perence_schema_hints": "{\"expected_tool\":\"submit_record\"}"},
            "messages": [
                {"role": "system", "content": "System prompt: tool-alpha."},
                {"role": "user", "content": [
                    {"type": "text", "text": "two photos", "cache_control": {"type": "ephemeral", "ttl": "5m"}},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
                ]}
            ]
        }"#;
        let headers = [
            ("x-perence-tool", "planner"),
            ("x-perence-release", "2.0.0"),
            ("x-perence-tenant-id", "acme"),
            ("x-perence-priority", "interactive"),
        ];
        let contract =
            super::protocol::parse_request_envelope(headers, body).contract.expect("contract from headers");
        assert_eq!(contract.tool, ToolId::new("planner"));
        assert_eq!(contract.release, "2.0.0");
        assert_eq!(contract.run_id.as_deref(), Some("run-42"));
        assert_eq!(contract.tenant_id.as_deref(), Some("acme"));
        assert_eq!(contract.priority, RequestPriority::Interactive);
        assert!(!contract.zdr);
        assert_eq!(contract.cache_ttl_secs, 300);
        assert_eq!(
            contract
                .schema_hints
                .as_ref()
                .and_then(|h| h.expected_tool.as_deref()),
            Some("submit_record")
        );

        // Metadata tool resolution plus `store: false` => zero data retention.
        let zdr_body = br#"{
            "store": false,
            "metadata": {"tool": "reviewer"},
            "messages": [
                {"role": "system", "content": [{"type": "text", "text": "System prompt."}]},
                {"role": "user", "content": "check"}
            ]
        }"#;
        let zdr = super::protocol::parse_request_envelope([], zdr_body).contract.expect("metadata tool");
        assert_eq!(zdr.tool, ToolId::new("reviewer"));
        assert!(zdr.zdr);
        assert_eq!(zdr.cache_ttl_secs, 0);

        let ttl_body = br#"{"messages": [{"role": "user", "content": "hi"}]}"#;
        let ttl = super::protocol::parse_request_envelope(
            [
                ("x-perence-tool", "planner"),
                ("x-perence-cache-ttl-sec", "7200"),
            ],
            ttl_body,
        )
        .contract
        .expect("ttl header");
        assert_eq!(ttl.cache_ttl_secs, 7200);
        let zdr_hdr = super::protocol::parse_request_envelope(
            [
                ("x-perence-tool", "planner"),
                ("x-perence-cache-ttl-sec", "7200"),
                ("x-perence-zdr", "1"),
            ],
            ttl_body,
        )
        .contract
        .expect("zdr header");
        assert!(zdr_hdr.zdr);
        assert_eq!(zdr_hdr.cache_ttl_secs, 0);

        assert!(super::protocol::parse_request_envelope([], ttl_body).contract.is_none());
        assert!(super::protocol::parse_request_envelope([], b"not json").contract.is_none());
    }

    #[test]
    fn wave2b_vision_cache_miss_returns_409_with_missing_hex_hashes() {
        use crate::qwen4_vision::VisionImageInput;

        let a = [0xaa; 32];
        let b = [0xbb; 32];
        let c = [0x0c; 32];
        let inputs = vec![
            VisionImageInput::Bytes {
                sha256: a,
                bytes: vec![1, 2, 3],
            },
            VisionImageInput::HashRef(b),
            VisionImageInput::HashRef(c),
        ];
        // An uncached `Bytes` image is decoded, so only uncached hash refs are missing.
        let missing = super::protocol::missing_hash_refs(&inputs, &[false, true, false]);
        assert_eq!(missing, vec![c]);
        assert!(super::protocol::missing_hash_refs(&inputs, &[false, true, true]).is_empty());

        let http = super::protocol::format_vision_cache_miss_response(&missing);
        assert!(http.starts_with("HTTP/1.1 409 Conflict\r\n"));
        assert!(http.contains("Content-Type: application/json\r\n"));
        let (_, body) = http.split_once("\r\n\r\n").expect("header/body separator");
        let parsed: serde_json::Value = serde_json::from_str(body).expect("409 JSON body");
        assert_eq!(
            parsed,
            serde_json::json!({
                "error": "vision_cache_miss",
                "missing_hashes": ["0c".repeat(32)],
            })
        );
    }

    #[test]
    fn wave2b_cached_image_placeholder_matches_full_preprocess_grid_without_decoding_pixels() {
        use crate::qwen4_vision::{hash_image_bytes_sha256, preprocess_image_bytes};

        for (w, h, max_pixels) in [(300, 200, 1_048_576), (1920, 1080, 1_048_576), (64, 64, 0)] {
            let bytes = png_bytes(w, h);
            let sha = hash_image_bytes_sha256(&bytes);
            let full = preprocess_image_bytes(&bytes, max_pixels).expect("full preprocess");
            let placeholder =
                super::protocol::cached_image_placeholder_from_grid(&sha, full.grid_thw);
            assert_eq!(placeholder.grid_thw, full.grid_thw);
            assert_eq!(placeholder.num_patches, full.num_patches);
            assert_eq!(placeholder.num_merged_tokens, full.num_merged_tokens);
            assert!(placeholder.patches_f32.is_empty());
            assert!(placeholder.rope_cos.is_empty() && placeholder.rope_sin.is_empty());
        }
    }

    #[test]
    fn wave2b_prewarm_request_builds_contract_and_stats_json() {
        use crate::gpu_engine::PrewarmStats;
        use crate::tool_routing::ToolId;

        let raw = br#"{
            "tool": "planner",
            "release": "2.0.0",
            "tenant_id": "acme",
            "zdr": false,
            "cache_ttl_secs": 600,
            "images": ["perence-sha256:0000000000000000000000000000000000000000000000000000000000000000"]
        }"#;
        let req: super::protocol::PrewarmRequest =
            serde_json::from_slice(raw).expect("parse prewarm body");
        assert_eq!(req.images.len(), 1);
        let contract = req.envelope([]).contract.expect("contract from body");
        assert_eq!(contract.tool, ToolId::new("planner"));
        assert_eq!(contract.release, "2.0.0");
        assert_eq!(contract.tenant_id.as_deref(), Some("acme"));
        assert!(!contract.zdr);
        assert_eq!(contract.cache_ttl_secs, 600);

        // HTTP headers win over body fields.
        let overridden = req
            .envelope([("x-perence-tenant-id", "globex")])
            .contract
            .expect("header override");
        assert_eq!(overridden.tenant_id.as_deref(), Some("globex"));

        let zdr_req: super::protocol::PrewarmRequest =
            serde_json::from_slice(br#"{"tool": "reviewer", "zdr": true, "cache_ttl_secs": 600}"#)
                .expect("parse zdr prewarm");
        let zdr = zdr_req.envelope([]).contract.expect("zdr contract");
        assert!(zdr.zdr);
        assert_eq!(zdr.cache_ttl_secs, 0);

        let anon: super::protocol::PrewarmRequest =
            serde_json::from_slice(b"{}").expect("empty prewarm body");
        assert!(anon.envelope([]).contract.is_none());

        let stats = PrewarmStats {
            tool_state_ready: true,
            images_requested: 2,
            images_already_cached: 1,
            images_encoded: 1,
            images_stored: 1,
            state_ms: 1.5,
            vision_ms: 20.0,
            cached_shas: Vec::new(),
        };
        let json = super::protocol::prewarm_response_json(&stats, 2, 30.0);
        assert_eq!(json["l1_state_ready"], true);
        assert_eq!(json["vision_hits"], 3);
        assert_eq!(json["vision_encoded"], 1);
        assert_eq!(json["elapsed_ms"], 30.0);
        assert_eq!(json["stats"]["images_stored"], 1);
    }

    #[test]
    fn wave2b_usage_carries_cached_tokens_reasoning_tokens_and_x_perence() {
        use crate::gpu_engine::GenerateSummary;
        use crate::telemetry::TurnTrace;
        use std::sync::Arc;

        let timing = super::protocol::HttpPrepTiming {
            recv_us: 1_500,
            prep_template_us: 2_000,
            image_prep_us: 3_000,
            queue_wait_us: 500,
        };
        let http = timing.to_http_phase();
        assert!((http.parse_ms - 1.5).abs() < 1e-9);
        assert!((http.tokenize_ms - 5.0).abs() < 1e-9);
        assert!((http.queue_ms - 0.5).abs() < 1e-9);

        let summary = GenerateSummary {
            prompt_tokens: 100,
            completion_tokens: 20,
            prefix_reused_tokens: 40,
            session_cache_reused_tokens: 30,
            reasoning_tokens: 7,
            vision_cache_hits: 2,
            ttft_ms: 12.0,
            turn_trace: Some(Arc::new(TurnTrace {
                request_id: "chatcmpl-7".to_string(),
                completion_tokens: 20,
                ..TurnTrace::default()
            })),
            ..GenerateSummary::default()
        };
        let usage = super::protocol::usage_from_summary(&summary, http);
        let v = serde_json::to_value(&usage).expect("serialize usage");
        assert_eq!(v["prompt_tokens"], 100);
        assert_eq!(v["completion_tokens"], 20);
        assert_eq!(v["total_tokens"], 120);
        assert_eq!(v["prompt_tokens_details"]["cached_tokens"], 70);
        assert_eq!(v["completion_tokens_details"]["reasoning_tokens"], 7);
        assert_eq!(v["prefix_reused_tokens"], 40);
        assert_eq!(v["ttft_ms"], 12.0);
        assert!(v["decode_stats"].is_string());
        assert_eq!(v["x_perence"]["request_id"], "chatcmpl-7");
        assert_eq!(v["x_perence"]["http"]["parse_ms"], 1.5);
        assert_eq!(v["x_perence"]["http"]["queue_ms"], 0.5);

        let no_trace = GenerateSummary {
            turn_trace: None,
            ..summary
        };
        let v2 = serde_json::to_value(super::protocol::usage_from_summary(&no_trace, http))
            .expect("serialize usage without trace");
        assert!(v2.get("x_perence").is_none());
        assert_eq!(v2["prompt_tokens_details"]["cached_tokens"], 70);

        let headers = super::protocol::format_perence_cache_headers(70, 2);
        assert!(headers.contains("x-perence-cached-tokens: 70\r\n"));
        assert!(headers.contains("x-perence-vision-cache-hits: 2\r\n"));
        assert!(super::protocol::CORS_HEADERS.contains("x-perence-cached-tokens"));
        assert!(super::protocol::CORS_HEADERS.contains("x-perence-tenant-id"));
    }

    #[test]
    fn wave2b_telemetry_export_never_blocks_when_channel_full() {
        use crate::gpu_engine::GenerateSummary;

        assert_eq!(super::protocol::TELEMETRY_CHANNEL_CAPACITY, 1024);
        let record = super::protocol::TurnTelemetryRecord {
            request_id: "chatcmpl-9".to_string(),
            finish_reason: "stop",
            queue_wait_us: 250,
            summary: GenerateSummary::default(),
        };
        let (tx, mut rx) = tokio::sync::mpsc::channel(1);
        assert!(super::protocol::export_turn_telemetry(&tx, record.clone()));
        // Full channel: the record is dropped immediately instead of stalling the GPU worker.
        assert!(!super::protocol::export_turn_telemetry(&tx, record));
        let got = rx.try_recv().expect("first record delivered");
        assert_eq!(got.request_id, "chatcmpl-9");
        assert_eq!(got.queue_wait_us, 250);
        assert!(rx.try_recv().is_err());
        super::protocol::log_turn_telemetry(&got);
    }

    #[test]
    fn wave2b_bake_prompt_with_tools_prerendered_is_tokenized_verbatim() {
        use crate::qwen4_chat::{
            ChatEncodeOptions, ChatMessage, Qwen4ChatEncoder, ReasoningEffort, ToolDefinition,
        };

        let tok = byte_level_test_tokenizer();
        let sys_prompt = "System prompt: tool-alpha. Return valid JSON.";
        let tools: Vec<ToolDefinition> = serde_json::from_value(serde_json::json!([{
            "type": "function",
            "function": {
                "name": "submit_record",
                "description": "Submit the listing",
                "parameters": {"type": "object", "properties": {"title": {"type": "string"}}}
            }
        }]))
        .expect("tool definitions");
        let opts = |add_generation_prompt| ChatEncodeOptions {
            add_generation_prompt,
            enable_thinking: Some(true),
            reasoning_effort: Some("low".to_string()),
            preserve_thinking: true,
            tool_choice: crate::qwen4_chat::ToolChoice::Auto,
        };

        // What `bake_perence_states.sh --with-tools DIR` expects on disk: system + tools rendered.
        let bundle = Qwen4ChatEncoder::encode_segments(
            &[ChatMessage::system(sys_prompt)],
            Some(&tools),
            &opts(false),
        )
        .expect("render tool bundle")
        .render_string();
        assert!(bundle.starts_with("<|im_start|>"));

        let baked =
            super::protocol::encode_bake_state_prompt_tokens(&tok, &bundle, ReasoningEffort::Low)
                .expect("encode pre-rendered bundle");
        assert_eq!(baked, tok.tokenize_segment(&bundle, true));

        let live = Qwen4ChatEncoder::encode_segments(
            &[
                ChatMessage::system(sys_prompt),
                ChatMessage::user("Selling a bike"),
            ],
            Some(&tools),
            &opts(true),
        )
        .expect("encode live request")
        .to_tokens(&tok);
        assert!(
            live.starts_with(&baked),
            "pre-rendered tool bundle must be an exact token prefix of the live request"
        );

        let bare = super::protocol::encode_bake_state_prompt_tokens(
            &tok,
            sys_prompt,
            ReasoningEffort::Low,
        )
        .expect("encode bare system prompt");
        assert!(
            baked.len() > bare.len(),
            "tool bundle must not be re-wrapped"
        );
    }

    /// The pre-Wave-3A GPU-thread pipeline (UTF-8 decode -> stop filter -> XML parser, then the
    /// tail flush), kept here as the reference the off-thread consumer must match exactly.
    fn reference_gpu_thread_pipeline(
        tok: &crate::qwen4_tokenizer::Qwen4Tokenizer,
        ids: &[i32],
        stops: Vec<String>,
        thinking_prefilled_open: bool,
        tools: &[crate::qwen4_chat::ToolDefinition],
        engine_finish_reason: &'static str,
    ) -> (crate::qwen4_chat::StreamParseOutput, &'static str) {
        use crate::qwen4_chat::{Qwen4ResponseStreamParser, StreamParseOutput};
        use crate::qwen4_tokenizer::StreamingUtf8Decoder;

        let mut utf8 = StreamingUtf8Decoder::new(tok);
        let mut stop = StopSequenceFilter::new(stops);
        let mut parser = Qwen4ResponseStreamParser::new(thinking_prefilled_open).with_tools(tools);
        let mut all = StreamParseOutput::default();
        let absorb = |all: &mut StreamParseOutput, p: StreamParseOutput| {
            all.reasoning_content.push_str(&p.reasoning_content);
            all.content.push_str(&p.content);
            all.tool_calls.extend(p.tool_calls);
        };
        for &id in ids {
            let text = utf8.push_token(id);
            if text.is_empty() {
                continue;
            }
            let (safe, hit) = stop.push(&text);
            if !safe.is_empty() {
                absorb(&mut all, parser.push_text(&safe));
            }
            if hit {
                break;
            }
        }
        let (safe_tail, _) = stop.push(&utf8.finish());
        let flush = format!("{safe_tail}{}", stop.finish());
        if !flush.is_empty() {
            absorb(&mut all, parser.push_text(&flush));
        }
        absorb(&mut all, parser.finish());
        let finish = if !all.tool_calls.is_empty() {
            "tool_calls"
        } else if stop.matched() {
            "stop"
        } else {
            engine_finish_reason
        };
        (all, finish)
    }

    /// Feeds `ids` one token at a time (as `StreamEvent::Token` would) and concatenates every
    /// emitted delta. Tokens keep arriving after `hit_stop`, as they do while the GPU worker
    /// has not yet observed the shared stop flag.
    fn run_token_stream_consumer(
        tok: &crate::qwen4_tokenizer::Qwen4Tokenizer,
        ids: &[i32],
        stops: Vec<String>,
        thinking_prefilled_open: bool,
        tools: &[crate::qwen4_chat::ToolDefinition],
        engine_finish_reason: &'static str,
    ) -> (
        crate::qwen4_chat::StreamParseOutput,
        &'static str,
        Option<usize>,
    ) {
        use crate::qwen4_chat::StreamParseOutput;

        let mut consumer =
            super::protocol::TokenStreamConsumer::new(tok, stops, thinking_prefilled_open, tools);
        let mut all = StreamParseOutput::default();
        let mut first_stop_at = None;
        for (i, &id) in ids.iter().enumerate() {
            let (parsed, hit_stop) = consumer.push_token(id);
            if hit_stop && first_stop_at.is_none() {
                first_stop_at = Some(i);
            }
            all.reasoning_content.push_str(&parsed.reasoning_content);
            all.content.push_str(&parsed.content);
            all.tool_calls.extend(parsed.tool_calls);
        }
        let (tail, finish) = consumer.finish(engine_finish_reason);
        all.reasoning_content.push_str(&tail.reasoning_content);
        all.content.push_str(&tail.content);
        all.tool_calls.extend(tail.tool_calls);
        (all, finish, first_stop_at)
    }

    fn weather_tools() -> Vec<crate::qwen4_chat::ToolDefinition> {
        serde_json::from_value(serde_json::json!([{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Weather lookup",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}
                }
            }
        }]))
        .expect("tool definitions")
    }

    /// Feeds `ids` through the consumer and returns every tool-call error it reported.
    fn token_stream_tool_call_errors(
        tok: &crate::qwen4_tokenizer::Qwen4Tokenizer,
        ids: &[i32],
        tools: &[crate::qwen4_chat::ToolDefinition],
        engine_finish_reason: &'static str,
    ) -> Vec<String> {
        let mut consumer = super::protocol::TokenStreamConsumer::new(tok, Vec::new(), false, tools);
        let mut errors = Vec::new();
        for &id in ids {
            errors.extend(consumer.push_token(id).0.tool_call_errors);
        }
        errors.extend(consumer.finish(engine_finish_reason).0.tool_call_errors);
        errors
    }

    fn strict_review_tools() -> Vec<crate::qwen4_chat::ToolDefinition> {
        serde_json::from_value(serde_json::json!([{"type":"function","function":{
            "name":"submit_review","strict":true,"parameters":{"type":"object",
            "additionalProperties":false,"properties":{"score":{"type":"integer"}},
            "required":["score"]}}}]))
        .expect("tool definitions")
    }

    #[test]
    fn area4_json_with_literal_tool_markup_round_trips() {
        let tok = byte_level_test_tokenizer();
        let json = r#"{"example":"<tool_call> is the opening tag"}"#;
        let ids = tok.tokenize_segment(json, false);
        let (out, reason, _) = run_token_stream_consumer(&tok, &ids, vec![], false, &[], "stop");
        assert_eq!(out.content, json);
        assert!(out.tool_calls.is_empty());
        assert_eq!(reason, "stop");
    }

    #[test]
    fn area4_disabled_tools_do_not_emit_actions() {
        let tok = byte_level_test_tokenizer();
        let text = "<tool_call><function=get_weather></function></tool_call>";
        let ids = tok.tokenize_segment(text, true);
        let (out, reason, _) = run_token_stream_consumer(&tok, &ids, vec![], false, &[], "stop");
        assert!(out.tool_calls.is_empty());
        assert_ne!(reason, "tool_calls");
    }

    #[test]
    fn area4_truncated_second_call_keeps_length_finish_reason() {
        let tok = byte_level_test_tokenizer();
        let tools = weather_tools();
        let text = "<tool_call><function=get_weather></function></tool_call><tool_call><function=get_weather><parameter=city>Lon";
        let ids = tok.tokenize_segment(text, true);
        let (out, reason, _) = run_token_stream_consumer(&tok, &ids, vec![], false, &tools, "length");
        assert_eq!(out.tool_calls.len(), 1);
        assert_eq!(reason, "length");
        assert!(token_stream_tool_call_errors(&tok, &ids, &tools, "length").is_empty());
    }

    #[test]
    fn area4_call_left_open_when_the_model_stops_is_an_error() {
        let tok = byte_level_test_tokenizer();
        let text = "<tool_call><function=get_weather><parameter=city>Lon";
        let ids = tok.tokenize_segment(text, true);
        let errors = token_stream_tool_call_errors(&tok, &ids, &weather_tools(), "stop");
        assert_eq!(errors.len(), 1, "{errors:?}");
    }

    #[test]
    fn area4_strict_flag_survives_request_parsing() {
        let request: OpenAiChatRequest = serde_json::from_value(serde_json::json!({
            "messages": [], "tools": [{"type":"function","function":{
                "name":"submit_review","strict":true,"parameters":{"type":"object"}
            }}]
        }))
        .unwrap();
        let wire = serde_json::to_value(request.tools.unwrap()).unwrap();
        assert_eq!(wire[0]["function"]["strict"], true);
    }

    #[test]
    fn area4_named_choice_only_exposes_the_selected_tool() {
        let req: OpenAiChatRequest = serde_json::from_value(serde_json::json!({
            "messages":[],"tools":[{"type":"function","function":{"name":"lookup"}},
            {"type":"function","function":{"name":"submit"}}],
            "tool_choice":{"type":"function","function":{"name":"submit"}}
        }))
        .unwrap();
        let names = req
            .active_tools()
            .expect("the named tool is offered")
            .into_iter()
            .map(|t| t.function.name)
            .collect::<Vec<_>>();
        assert_eq!(names, ["submit"]);
    }

    #[test]
    fn area4_tool_choice_that_cannot_be_honored_is_rejected() {
        let request = |tool_choice: serde_json::Value, tools: serde_json::Value| {
            serde_json::from_value::<OpenAiChatRequest>(serde_json::json!({
                "messages": [], "tools": tools, "tool_choice": tool_choice
            }))
            .unwrap()
        };
        let lookup = serde_json::json!([{"type":"function","function":{"name":"lookup"}}]);
        let unknown = request(
            serde_json::json!({"type":"function","function":{"name":"delete_all"}}),
            lookup.clone(),
        );
        let err = unknown.active_tools().expect_err("unknown named tool");
        assert!(err.contains("delete_all"), "{err}");
        assert!(request(serde_json::json!("required"), serde_json::json!([])).active_tools().is_err());
        assert!(request(serde_json::json!("sometimes"), lookup.clone()).active_tools().is_err());
        assert!(request(serde_json::json!({"type":"function"}), lookup.clone()).active_tools().is_err());
        assert!(request(serde_json::json!("none"), lookup.clone()).active_tools().unwrap().is_empty());
        assert_eq!(request(serde_json::json!("required"), lookup).active_tools().unwrap().len(), 1);
    }

    #[test]
    fn area4_strict_integer_is_never_published_as_a_string() {
        let tok = byte_level_test_tokenizer();
        let tools = strict_review_tools();
        let ids = tok.tokenize_segment(
            "<tool_call><function=submit_review><parameter=score>three</parameter></function></tool_call>",
            true,
        );
        let (out, _, _) = run_token_stream_consumer(&tok, &ids, vec![], false, &tools, "stop");
        for call in out.tool_calls {
            let args: serde_json::Value = serde_json::from_str(&call.arguments_json).unwrap();
            assert!(args["score"].is_i64());
        }
    }

    #[test]
    fn area4_invalid_strict_arguments_are_reported_as_an_error() {
        let tok = byte_level_test_tokenizer();
        let tools = strict_review_tools();
        for body in [
            "<parameter=score>three</parameter>",
            "<parameter=score>3</parameter><parameter=comment>great</parameter>",
            "",
            "<parameter=score>3",
        ] {
            let text = format!("<tool_call><function=submit_review>{body}</function></tool_call>");
            let ids = tok.tokenize_segment(&text, true);
            let errors = token_stream_tool_call_errors(&tok, &ids, &tools, "stop");
            assert_eq!(errors.len(), 1, "{body}: {errors:?}");
        }
        let ids = tok.tokenize_segment(
            "<tool_call><function=submit_review><parameter=score>7</parameter></function></tool_call>",
            true,
        );
        assert!(token_stream_tool_call_errors(&tok, &ids, &tools, "stop").is_empty());
        let (out, reason, _) = run_token_stream_consumer(&tok, &ids, vec![], false, &tools, "stop");
        assert_eq!(out.tool_calls[0].arguments_json, r#"{"score":7}"#);
        assert_eq!(reason, "tool_calls");
    }

    #[test]
    fn lenient_tool_keeps_string_fallback_when_coercion_fails() {
        let tok = byte_level_test_tokenizer();
        let ids = tok.tokenize_segment(
            "<tool_call><function=get_weather><parameter=days>three</parameter></function></tool_call>",
            true,
        );
        let (out, reason, _) = run_token_stream_consumer(&tok, &ids, vec![], false, &weather_tools(), "stop");
        assert!(token_stream_tool_call_errors(&tok, &ids, &weather_tools(), "stop").is_empty());
        assert_eq!(out.tool_calls.len(), 1);
        assert_eq!(out.tool_calls[0].arguments_json, r#"{"days":"three"}"#);
        assert_eq!(reason, "tool_calls");
    }

    #[test]
    fn area4_call_to_an_unoffered_function_is_reported_instead_of_published() {
        let tok = byte_level_test_tokenizer();
        let ids = tok.tokenize_segment(
            "<tool_call><function=launch_rockets><parameter=count>3</parameter></function></tool_call>",
            true,
        );
        let (out, reason, _) =
            run_token_stream_consumer(&tok, &ids, vec![], false, &weather_tools(), "stop");
        assert!(out.tool_calls.is_empty());
        assert_ne!(reason, "tool_calls");
        let errors = token_stream_tool_call_errors(&tok, &ids, &weather_tools(), "stop");
        assert!(errors.iter().any(|e| e.contains("launch_rockets")), "{errors:?}");
    }

    #[test]
    fn wave3a_token_stream_consumer_matches_gpu_thread_pipeline_for_thinking_and_tool_calls() {
        let tok = byte_level_test_tokenizer();
        let tools = weather_tools();
        // Byte-level ids split every multi-byte character (é, 日本, 🚲) across several tokens.
        let generated = "Plan: café 日本 🚲 weather</think>Checking now.\n\
                         <tool_call>\n<function=get_weather>\n<parameter=city>\nKöln\n</parameter>\n\
                         <parameter=days>\n3\n</parameter>\n</function>\n</tool_call>";
        let ids = tok.tokenize_segment(generated, true);

        let (want, want_finish) =
            reference_gpu_thread_pipeline(&tok, &ids, Vec::new(), true, &tools, "eos");
        let (got, got_finish, stop_at) =
            run_token_stream_consumer(&tok, &ids, Vec::new(), true, &tools, "eos");

        assert_eq!(got, want);
        assert_eq!(got_finish, want_finish);
        assert_eq!(got_finish, "tool_calls");
        assert_eq!(stop_at, None);
        assert_eq!(got.reasoning_content.trim(), "Plan: café 日本 🚲 weather");
        assert_eq!(got.tool_calls.len(), 1);
        assert_eq!(got.tool_calls[0].name, "get_weather");
        assert_eq!(
            got.tool_calls[0].arguments_json,
            r#"{"city":"Köln","days":3}"#
        );
    }

    #[test]
    fn wave3a_token_stream_consumer_truncates_at_stop_sequence_and_ignores_late_tokens() {
        let tok = byte_level_test_tokenizer();
        let generated = "Answer: naïve 日本語 text Observation: leaked 🚲 tail";
        let ids = tok.tokenize_segment(generated, true);
        let stops = vec!["Observation:".to_string()];

        let (want, want_finish) =
            reference_gpu_thread_pipeline(&tok, &ids, stops.clone(), false, &[], "eos");
        let (got, got_finish, stop_at) =
            run_token_stream_consumer(&tok, &ids, stops, false, &[], "eos");

        assert_eq!(got, want);
        assert_eq!(got_finish, want_finish);
        assert_eq!(got_finish, "stop");
        assert_eq!(got.content, "Answer: naïve 日本語 text ");
        assert!(!got.content.contains("leaked"));
        // `hit_stop` fires on the token that completes the stop string, so the HTTP task can
        // raise the shared stop flag right then.
        let stop_end = generated.find("Observation:").expect("stop") + "Observation:".len();
        assert_eq!(stop_at, Some(stop_end - 1));
    }

    #[test]
    fn wave3a_token_stream_consumer_falls_back_to_engine_finish_reason_and_flushes_tail() {
        let tok = byte_level_test_tokenizer();
        let generated = "Partial answer ending in a held stop prefix Obs";
        let ids = tok.tokenize_segment(generated, true);
        let stops = vec!["Observation:".to_string()];

        let (want, want_finish) =
            reference_gpu_thread_pipeline(&tok, &ids, stops.clone(), false, &[], "length");
        let (got, got_finish, stop_at) =
            run_token_stream_consumer(&tok, &ids, stops, false, &[], "length");

        assert_eq!(got, want);
        assert_eq!(got_finish, want_finish);
        assert_eq!(got_finish, "length");
        assert_eq!(stop_at, None);
        // The held `Obs` suffix is released only by the tail flush on `StreamEvent::Done`.
        assert_eq!(got.content, generated);
    }

    #[test]
    fn wave3a_prewarm_request_parses_bake_l1_fields_with_defaults() {
        let legacy: super::protocol::PrewarmRequest =
            serde_json::from_value(serde_json::json!({"tool": "planner"})).expect("legacy body");
        assert!(!legacy.bake_l1);
        assert!(legacy.messages.is_empty());
        assert!(legacy.tools.is_none());
        assert!(legacy.reasoning_effort.is_none());

        let tok = byte_level_test_tokenizer();
        assert_eq!(
            super::protocol::prepare_prewarm_bake_tokens(&legacy, &tok).expect("no bake"),
            None
        );

        let no_messages: super::protocol::PrewarmRequest =
            serde_json::from_value(serde_json::json!({"bake_l1": true})).expect("body");
        assert!(no_messages.bake_l1);
        assert_eq!(
            super::protocol::prepare_prewarm_bake_tokens(&no_messages, &tok).expect("no bake"),
            None
        );
    }

    #[test]
    fn wave3a_prewarm_bake_tokens_are_exact_prefix_of_live_chat_request_with_tools() {
        let tok = byte_level_test_tokenizer();
        let system = "System prompt: tool-alpha. Return valid JSON.";
        let tools = serde_json::to_value(weather_tools()).expect("tools json");

        let prewarm: super::protocol::PrewarmRequest = serde_json::from_value(serde_json::json!({
            "tool": "planner",
            "bake_l1": true,
            "messages": [{"role": "system", "content": system}],
            "tools": tools,
            "reasoning_effort": "low"
        }))
        .expect("prewarm body");
        let baked = super::protocol::prepare_prewarm_bake_tokens(&prewarm, &tok)
            .expect("render bake prefix")
            .expect("bake_l1 with messages yields tokens");

        // Encode the live request exactly as `handle_chat_completions` does.
        let live: OpenAiChatRequest = serde_json::from_value(serde_json::json!({
            "model": "qwen4",
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": "Weather in Köln for 3 days?"}
            ],
            "tools": tools,
            "reasoning_effort": "low"
        }))
        .expect("live request");
        let opts = crate::qwen4_chat::ChatEncodeOptions {
            add_generation_prompt: true,
            enable_thinking: live.effective_enable_thinking(),
            reasoning_effort: live.effective_reasoning_effort(),
            preserve_thinking: live.effective_preserve_thinking(),
            tool_choice: crate::qwen4_chat::ToolChoice::Auto,
        };
        let live_tokens = crate::qwen4_chat::Qwen4ChatEncoder::encode_segments(
            &live.messages,
            live.tools.as_deref(),
            &opts,
        )
        .expect("encode live request")
        .to_tokens(&tok);

        assert!(baked.len() < live_tokens.len());
        assert!(
            live_tokens.starts_with(&baked),
            "baked L1 prefix must be an exact token prefix of the live chat request"
        );
        // The prefix carries the rendered tool definitions and ends on the system turn.
        let rendered = tok.decode(&baked);
        assert!(rendered.contains("get_weather"));
        assert!(rendered.ends_with("<|im_end|>\n"));
        assert!(!rendered.contains("Köln"));
    }

    /// O1: a client that omits `reasoning_effort` gets High (the OpenAI contract pinned by
    /// `qwen4_chat::reasoning_effort_mapping_and_conflicts`). A `/v1/prewarm` that also omits it
    /// bakes the same High prefix, while the Low-baked `--bake-state` snapshot is deliberately a
    /// different prefix, so such a client misses the L1 state instead of reusing the wrong one.
    #[test]
    fn omitted_reasoning_effort_prefix_contract_between_bake_and_live() {
        use crate::qwen4_chat::{ChatEncodeOptions, Qwen4ChatEncoder, ReasoningEffort};

        let tok = byte_level_test_tokenizer();
        let system = "System prompt: tool-alpha. Return valid JSON.";
        let tools = serde_json::to_value(weather_tools()).expect("tools json");
        let live_tokens = |reasoning_effort: Option<&str>| {
            let mut body = serde_json::json!({
                "model": "qwen4",
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": "Weather in Köln for 3 days?"}
                ],
                "tools": tools,
            });
            if let Some(effort) = reasoning_effort {
                body["reasoning_effort"] = serde_json::json!(effort);
            }
            let live: OpenAiChatRequest = serde_json::from_value(body).expect("live request");
            let opts = ChatEncodeOptions {
                add_generation_prompt: true,
                enable_thinking: live.effective_enable_thinking(),
                reasoning_effort: live.effective_reasoning_effort(),
                preserve_thinking: live.effective_preserve_thinking(),
                tool_choice: crate::qwen4_chat::ToolChoice::Auto,
            };
            Qwen4ChatEncoder::encode_segments(&live.messages, live.tools.as_deref(), &opts)
                .expect("encode live request")
                .to_tokens(&tok)
        };
        let prewarm_tokens = |reasoning_effort: Option<&str>| {
            let mut body = serde_json::json!({
                "tool": "planner",
                "bake_l1": true,
                "messages": [{"role": "system", "content": system}],
                "tools": tools,
            });
            if let Some(effort) = reasoning_effort {
                body["reasoning_effort"] = serde_json::json!(effort);
            }
            let req: super::protocol::PrewarmRequest =
                serde_json::from_value(body).expect("prewarm body");
            super::protocol::prepare_prewarm_bake_tokens(&req, &tok)
                .expect("render bake prefix")
                .expect("bake tokens")
        };

        let live_omitted = live_tokens(None);
        assert_eq!(live_omitted, live_tokens(Some("high")));
        assert!(live_omitted.starts_with(&prewarm_tokens(None)));

        let live_low = live_tokens(Some("low"));
        let prewarm_low = prewarm_tokens(Some("low"));
        assert!(live_low.starts_with(&prewarm_low));
        assert!(!live_omitted.starts_with(&prewarm_low));

        let offline_low = super::protocol::encode_bake_state_prompt_tokens(
            &tok,
            system,
            super::protocol::ServerCli::default().bake_reasoning_effort,
        )
        .expect("encode offline bake");
        let offline_high =
            super::protocol::encode_bake_state_prompt_tokens(&tok, system, ReasoningEffort::High)
                .expect("encode offline high bake");
        assert_ne!(offline_low, offline_high);
        assert!(!offline_high.starts_with(&offline_low));
    }

    /// `--bake-state` writes to its own `OUT_PATH`, never to `--state-dir`, so a missing
    /// `--state-dir` cannot make the bake skip; an unwritable `OUT_PATH` fails the exact
    /// `save_atomic` call `LiveQwen4Engine::bake_tool_state` propagates with `?`.
    #[test]
    fn bake_state_without_writable_state_dir_errors() {
        use qwen4_cache::{FrozenToolState, FrozenToolStateInput};
        use qwen4_core::KvCacheDType;

        let scratch = std::env::temp_dir().join(format!("qwen4_bake_out_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&scratch);
        std::fs::create_dir_all(&scratch).unwrap();
        let blocker = scratch.join("not_a_dir");
        std::fs::write(&blocker, b"x").unwrap();
        let out_path = blocker.join("planner_v2.0.0.q4state");

        let spec = format!("planner:2.0.0:/prompts/planner.txt:{}", out_path.display());
        let args: Vec<String> = ["--bake-state", spec.as_str()]
            .iter()
            .map(|s| (*s).to_string())
            .collect();
        let cli = super::protocol::parse_cli_with_env(&args, |_| None)
            .expect("--bake-state parses without --state-dir")
            .expect("not help");
        assert_eq!(cli.state_dir, None);
        assert_eq!(cli.bake_states.len(), 1);
        assert_eq!(cli.bake_states[0].out_path, out_path);

        let state = FrozenToolState::build(FrozenToolStateInput {
            tool_id: "planner".to_string(),
            release: "2.0.0".to_string(),
            prompt_tokens: &[1, 2, 3],
            next_rope_pos: 3,
            kv_dtype: KvCacheDType::BF16,
            num_full_layers: 1,
            num_linear_layers: 1,
            full_k: &[1; 8],
            full_v: &[2; 8],
            mtp_k: None,
            mtp_v: None,
            mtp_last_hc: None,
            ssm: &[3; 8],
            conv: &[4; 8],
            ple_conv: None,
        })
        .expect("build state");
        assert!(state.save_atomic(&cli.bake_states[0].out_path).is_err());
        assert!(!out_path.exists());
        let _ = std::fs::remove_dir_all(&scratch);
    }

    #[test]
    fn v13_cached_image_placeholder_from_grid_supports_hash_only_refs_without_bytes() {
        let sha = [0xABu8; 32];
        let ph = super::protocol::cached_image_placeholder_from_grid(&sha, (1, 28, 28));
        assert_eq!(ph.grid_thw, (1, 28, 28));
        assert_eq!(ph.num_patches, 784);
        assert_eq!(ph.num_merged_tokens, 196);
        assert!(ph.patches_f32.is_empty());
        assert!(ph.rope_cos.is_empty());
        assert!(ph.rope_sin.is_empty());
    }

    const VALID_CACHE_KEY: &str = "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=";

    fn admit(
        headers: &[(&str, &str)],
        body: &[u8],
        deleted: bool,
    ) -> super::protocol::EngineAdmission {
        let envelope = super::protocol::parse_request_envelope(headers.iter().copied(), body);
        super::protocol::EngineAdmission::new(envelope, headers.iter().copied(), |_, _| deleted)
    }

    #[test]
    fn a3_generic_positive_lifetime_survives_admission() {
        let admission = admit(&[("x-perence-cache-ttl-sec", "7")], b"{}", false);
        assert_eq!(
            admission.cache_ttl(),
            Some(std::time::Duration::from_secs(7))
        );
    }

    #[test]
    fn a3_prewarm_ttl_alias_agrees_with_chat() {
        struct Alias;
        impl crate::extension::RequestExtension for Alias {
            fn header_prefix_aliases(&self) -> &[&str] {
                &["x-fixture-"]
            }
        }
        let headers = [("x-fixture-cache-ttl-sec", "7")];
        let req: super::protocol::PrewarmRequest = serde_json::from_str("{}").unwrap();
        let chat = super::protocol::parse_request_envelope_with_ext(headers, b"{}", &Alias);
        assert_eq!(chat.privacy.cache_ttl_secs, 7);
        assert_eq!(
            req.envelope_with_ext(headers, &Alias)
                .privacy
                .cache_ttl_secs,
            chat.privacy.cache_ttl_secs
        );
    }

    #[test]
    fn track_s_zdr_without_a_tool_still_reaches_the_engine_as_zdr() {
        use crate::tool_routing::RequestPriority;

        let body = br#"{"messages": [{"role": "user", "content": "hi"}]}"#;
        let a = admit(&[("x-perence-zdr", "true"), ("x-perence-tenant-id", "acme")], body, false);
        assert!(!a.cache_read && !a.cache_write);
        let c = a.contract.expect("ZDR forces an engine contract even without a PERENCE tool");
        assert!(c.zdr);
        assert_eq!(c.cache_ttl_secs, 0);
        assert_eq!(c.tenant_id.as_deref(), Some("acme"));
        let a = admit(&[("x-perence-zdr", "true"), ("x-perence-tenant-id", "acme")], body, false);
        assert_eq!(a.tenant_id(), Some("acme"));
        assert_eq!(a.cache_ttl(), None, "ZDR caches nothing");
        // No tool means no priority class; the engine keeps treating it as interactive.
        assert_eq!(c.priority, RequestPriority::Interactive);

        // `store: false` is ZDR too.
        let a = admit(&[], br#"{"store": false, "messages": []}"#, false);
        assert!(a.contract.expect("store:false contract").zdr);
    }

    #[test]
    fn track_s_malformed_cache_key_fails_closed_like_zdr() {
        let body = br#"{"messages": [{"role": "user", "content": "hi"}]}"#;
        let a = admit(
            &[("x-perence-tool", "planner"), ("x-perence-cache-key", "not-base64")],
            body,
            false,
        );
        assert!(!a.cache_read && !a.cache_write);
        let c = a.contract.expect("planner contract");
        assert!(c.zdr);
        assert_eq!(c.cache_ttl_secs, 0);

        let ok = admit(
            &[("x-perence-tool", "planner"), ("x-perence-cache-key", VALID_CACHE_KEY)],
            body,
            false,
        );
        assert!(ok.cache_read && ok.cache_write);
        assert!(!ok.contract.expect("planner contract").zdr);
    }

    #[test]
    fn track_s_final_turn_and_cache_write_false_keep_reads_but_stop_writes() {
        let body = br#"{"messages": [{"role": "user", "content": "hi"}]}"#;
        for header in [("x-perence-final-turn", "true"), ("x-perence-cache-write", "false")] {
            let a = admit(&[("x-perence-tool", "planner"), header], body, false);
            assert!(a.cache_read, "{header:?} still reads");
            assert!(!a.cache_write, "{header:?} must not write");
            let c = a.contract.expect("planner contract");
            assert!(!c.zdr, "{header:?} is not ZDR");
            assert_eq!(c.cache_ttl_secs, 0, "{header:?} writes nothing");
        }
        // Without a tool the engine would retain L3 vision embeddings for `None`, so a
        // write-suppressing request always carries a TTL-0 contract.
        let a = admit(&[("x-perence-final-turn", "true")], body, false);
        let c = a.contract.expect("write suppression forces an engine contract");
        assert!(!c.zdr);
        assert_eq!(c.cache_ttl_secs, 0);
    }

    #[test]
    fn track_s_cache_ttl_is_capped_at_the_ephemeral_maximum() {
        use crate::tool_routing::{MAX_EPHEMERAL_CACHE_TTL_SECS, MAX_NON_BLIND_CACHE_TTL_SECS};

        let body = br#"{"messages": [{"role": "user", "content": "hi"}]}"#;
        // Non-blind caches honor configured TTLs up to 24h (86400s), while clamping beyond 24h.
        let a = admit(
            &[("x-perence-tool", "planner"), ("x-perence-cache-ttl-sec", "7200")],
            body,
            false,
        );
        assert_eq!(a.contract.expect("planner").cache_ttl_secs, 7200);
        let a_over = admit(
            &[("x-perence-tool", "planner"), ("x-perence-cache-ttl-sec", "999999")],
            body,
            false,
        );
        assert_eq!(
            a_over.contract.expect("planner").cache_ttl_secs,
            MAX_NON_BLIND_CACHE_TTL_SECS
        );
        // Blind caches with x-perence-cache-key are strictly capped at 300s.
        let a_blind = admit(
            &[
                ("x-perence-tool", "planner"),
                ("x-perence-cache-key", VALID_CACHE_KEY),
                ("x-perence-cache-ttl-sec", "7200"),
            ],
            body,
            false,
        );
        assert_eq!(
            a_blind.contract.expect("blind planner").cache_ttl_secs,
            MAX_EPHEMERAL_CACHE_TTL_SECS
        );
        let a = admit(
            &[
                ("x-perence-tool", "planner"),
                ("x-perence-cache-ttl-sec", "60"),
                ("x-perence-tenant-id", "acme"),
                ("x-perence-run-id", "run-9"),
            ],
            body,
            false,
        );
        assert_eq!(a.cache_ttl(), Some(std::time::Duration::from_secs(60)));
        assert_eq!((a.tenant_id(), a.run_id()), (Some("acme"), Some("run-9")));
        assert_eq!(a.contract.expect("planner").cache_ttl_secs, 60);
        // A plain request keeps the engine's no-contract path, defaulting to ephemeral TTL.
        let plain = admit(&[], body, false);
        assert_eq!(
            plain.cache_ttl(),
            Some(std::time::Duration::from_secs(MAX_EPHEMERAL_CACHE_TTL_SECS))
        );
        assert_eq!((plain.tenant_id(), plain.run_id()), (None, None));
        assert!(plain.contract.is_none());
        assert!(plain.cache_read && plain.cache_write);
    }

    #[test]
    fn track_s_deleted_run_is_served_as_zdr() {
        let body = br#"{"messages": [{"role": "user", "content": "hi"}]}"#;
        let headers = [
            ("x-perence-tool", "planner"),
            ("x-perence-tenant-id", "acme"),
            ("x-perence-run-id", "run-1"),
        ];
        let envelope = super::protocol::parse_request_envelope(headers, body);
        let mut seen = None;
        let a = super::protocol::EngineAdmission::new(envelope, headers, |t, r| {
            seen = Some((t.to_string(), r.to_string()));
            true
        });
        assert_eq!(seen, Some(("acme".to_string(), "run-1".to_string())));
        assert!(!a.cache_read && !a.cache_write);
        assert!(a.contract.expect("planner").zdr);
    }

    #[test]
    fn generic_explicit_background_survives_privacy_contract() {
        let headers = [("x-perence-priority", "background"), ("x-perence-zdr", "true")];
        let a = admit(&headers, br#"{"messages":[{"role":"user","content":"hi"}]}"#, false);
        assert!(!a.interactive);
        assert_eq!(a.priority, Some(crate::tool_routing::RequestPriority::Background));
        let contract = a.contract.expect("ZDR forces an engine contract");
        assert!(contract.zdr);
        assert!(!contract.interactive_priority());
    }

    #[test]
    fn track_s_interactive_lane_follows_header_then_extension_default() {
        struct ChatInteractiveExt;
        impl crate::extension::RequestExtension for ChatInteractiveExt {
            fn default_priority(&self, tool_id: &str) -> crate::tool_routing::RequestPriority {
                if tool_id == "chat-assistant" {
                    crate::tool_routing::RequestPriority::Interactive
                } else {
                    crate::tool_routing::RequestPriority::Background
                }
            }
        }
        let body = br#"{"messages": [{"role": "user", "content": "hi"}]}"#;
        let admit_ext = |headers: &[(&str, &str)]| {
            let env = super::protocol::parse_request_envelope_with_ext(
                headers.iter().copied(),
                body,
                &ChatInteractiveExt,
            );
            super::protocol::EngineAdmission::new_with_ext(
                env,
                headers.iter().copied(),
                &ChatInteractiveExt,
                |_, _| qwen4_cache::RunAdmission::Live(qwen4_cache::RunGeneration::default()),
            )
        };
        assert!(admit_ext(&[("x-perence-tool", "chat-assistant")]).interactive);
        assert!(!admit_ext(&[("x-perence-tool", "planner")]).interactive);
        assert!(
            admit_ext(&[("x-perence-tool", "planner"), ("x-perence-priority", "interactive")])
                .interactive
        );
        assert!(
            !admit_ext(&[("x-perence-tool", "chat-assistant"), ("x-perence-priority", "background")])
                .interactive
        );
        assert!(admit(&[("x-perence-priority", "interactive")], body, false).interactive);
        assert!(admit(&[], body, false).interactive);
        assert!(!admit(&[("x-perence-priority", "background")], body, false).interactive);
    }

    #[test]
    fn track_s_vision_index_hits_scoped_expires_and_prunes_by_run() {
        use std::time::{Duration, Instant};

        let now = Instant::now();
        let ttl = Duration::from_secs(300);
        let mut idx = super::protocol::VisionHashIndex::default();
        let a = [1u8; 32];
        let b = [2u8; 32];
        idx.insert(Some("acme"), a, (1, 28, 28), Some("run-1"), now + ttl);
        idx.insert(Some("acme"), b, (1, 14, 14), Some("run-2"), now + ttl);
        assert_eq!(idx.lookup(Some("acme"), &a, now), Some((1, 28, 28)));
        // Tenant scoping: another tenant (or the anonymous scope) never sees acme's images.
        assert_eq!(idx.lookup(Some("globex"), &a, now), None);
        assert_eq!(idx.lookup(None, &a, now), None);
        // Expired entries miss and are pruned.
        assert_eq!(idx.lookup(Some("acme"), &a, now + ttl), None);
        assert_eq!(idx.remove_run("acme", "run-1"), 1);
        assert_eq!(idx.lookup(Some("acme"), &a, now), None);
        assert_eq!(idx.lookup(Some("acme"), &b, now), Some((1, 14, 14)));
        assert_eq!(idx.remove_run("globex", "run-2"), 0);
        assert_eq!(idx.prune_expired(now + ttl), 1);
        assert_eq!(idx.prune_expired(now + ttl), 0);
    }

    #[test]
    fn track_s_vision_probe_never_reads_the_index_without_cache_read() {
        use crate::qwen4_vision::VisionImageInput;
        use std::time::{Duration, Instant};

        let now = Instant::now();
        let mut idx = super::protocol::VisionHashIndex::default();
        let hit = [7u8; 32];
        let cold = [8u8; 32];
        idx.insert(Some("acme"), hit, (1, 28, 28), None, now + Duration::from_secs(60));
        let inputs = vec![
            VisionImageInput::HashRef(hit),
            VisionImageInput::Bytes {
                sha256: cold,
                bytes: vec![1, 2, 3],
            },
        ];
        assert_eq!(
            super::protocol::probe_vision_index(&idx, Some("acme"), &inputs, true, now),
            Ok(vec![Some((1, 28, 28)), None])
        );
        // ZDR: the cached hash ref is rejected so the client resends raw bytes.
        assert_eq!(
            super::protocol::probe_vision_index(&idx, Some("acme"), &inputs, false, now),
            Err(vec![hit])
        );
        // An uncached hash ref is a miss the client must resend.
        assert_eq!(
            super::protocol::probe_vision_index(&idx, Some("globex"), &inputs, true, now),
            Err(vec![hit])
        );
    }

    #[test]
    fn track_s_run_tombstones_expire_after_the_ephemeral_maximum() {
        use crate::tool_routing::MAX_EPHEMERAL_CACHE_TTL_SECS;
        use qwen4_cache::RunAdmission;
        use std::time::{Duration, Instant};

        let now = Instant::now();
        let t =
            qwen4_cache::RunDeletionFence::new(Duration::from_secs(MAX_EPHEMERAL_CACHE_TTL_SECS));
        t.delete("acme", "run-1", now);
        assert_eq!(t.admit("acme", "run-1", now), RunAdmission::Deleted);
        assert!(matches!(
            t.admit("globex", "run-1", now),
            RunAdmission::Live(_)
        ));
        assert!(matches!(
            t.admit("acme", "run-2", now),
            RunAdmission::Live(_)
        ));
        let later = now + Duration::from_secs(MAX_EPHEMERAL_CACHE_TTL_SECS);
        assert!(matches!(
            t.admit("acme", "run-1", later),
            RunAdmission::Live(_)
        ));
        assert_eq!(t.prune_expired(later), 1);
    }

    #[test]
    fn a3_vision_index_publication_after_delete_is_discarded() {
        use super::protocol::{VisionHashIndex, record_fresh_vision_grids};
        use std::sync::RwLock;
        use std::time::{Duration, Instant};

        let fence = qwen4_cache::RunDeletionFence::default();
        let headers = [
            ("x-perence-tool", "planner"),
            ("x-perence-release", "2026.05.1"),
            ("x-perence-tenant-id", "acme"),
            ("x-perence-run-id", "run-9"),
        ];
        let now = Instant::now();
        let envelope = super::protocol::parse_request_envelope(headers, b"{}");
        let admission = super::protocol::EngineAdmission::new_with_ext(
            envelope,
            headers,
            &crate::extension::DefaultRequestExtension,
            |t, r| fence.admit(t, r, now),
        );
        assert!(admission.cache_write);
        let index = RwLock::new(VisionHashIndex::default());
        // The run is deleted while the admitted turn is still generating.
        fence.delete("acme", "run-9", now);
        let fresh = [([7u8; 32], (1, 2, 2))];
        assert_eq!(
            record_fresh_vision_grids(&index, &fence, &admission, &fresh, now),
            0
        );
        assert_eq!(
            index.read().unwrap().lookup(Some("acme"), &[7; 32], now),
            None
        );

        // A turn admitted after the tombstone expired publishes normally.
        let later = now + Duration::from_secs(crate::tool_routing::MAX_EPHEMERAL_CACHE_TTL_SECS);
        let envelope = super::protocol::parse_request_envelope(headers, b"{}");
        let fresh_turn = super::protocol::EngineAdmission::new_with_ext(
            envelope,
            headers,
            &crate::extension::DefaultRequestExtension,
            |t, r| fence.admit(t, r, later),
        );
        assert_eq!(
            record_fresh_vision_grids(&index, &fence, &fresh_turn, &fresh, later),
            1
        );
        assert_eq!(
            index.read().unwrap().lookup(Some("acme"), &[7; 32], later),
            Some((1, 2, 2))
        );
    }

    #[test]
    fn track_s_delete_run_path_percent_decodes_like_perence_raw_bench() {
        use super::protocol::parse_cache_run_path;

        assert_eq!(parse_cache_run_path("/v1/chat/completions"), None);
        assert_eq!(parse_cache_run_path("/v1/cache/run/run-1"), Some(Ok("run-1".to_string())));
        assert_eq!(
            parse_cache_run_path("/v1/cache/run/run%2D1%20a%2Fb%3A%E2%9C%93"),
            Some(Ok("run-1 a/b:\u{2713}".to_string()))
        );
        assert_eq!(parse_cache_run_path("/v1/cache/run/r1?x=1"), Some(Ok("r1".to_string())));
        assert!(matches!(parse_cache_run_path("/v1/cache/run/"), Some(Err(_))));
        assert!(matches!(parse_cache_run_path("/v1/cache/run/a%2"), Some(Err(_))));
        assert!(matches!(parse_cache_run_path("/v1/cache/run/a%zz"), Some(Err(_))));
        assert!(matches!(parse_cache_run_path("/v1/cache/run/%FF"), Some(Err(_))));
        assert!(matches!(parse_cache_run_path("/v1/cache/run/a/b"), Some(Err(_))));
    }

    #[test]
    fn track_s_responses_are_no_store_and_cors_allows_privacy_headers() {
        use super::protocol::{
            CORS_HEADERS, format_accepted_response, format_json_response_head,
            format_no_content_response, format_sse_response_headers_keep_alive,
            format_vision_cache_miss_response,
        };

        let sse = format_sse_response_headers_keep_alive(false);
        assert!(sse.contains("Cache-Control: no-store\r\n"));
        assert!(!sse.contains("no-cache"));
        assert!(format_vision_cache_miss_response(&[]).contains("Cache-Control: no-store\r\n"));
        let head = format_json_response_head(400, "Bad Request", "x-a: 1\r\n", 7);
        assert!(head.starts_with("HTTP/1.1 400 Bad Request\r\n"));
        assert!(head.contains("Cache-Control: no-store\r\n"));
        assert!(head.contains("Content-Length: 7\r\n"));
        assert!(head.contains("x-a: 1\r\n"));
        assert!(head.ends_with("\r\n\r\n"));
        let gone = format_no_content_response();
        assert!(gone.starts_with("HTTP/1.1 204 No Content\r\n"));
        assert!(gone.contains("Cache-Control: no-store\r\n"));
        assert!(gone.contains("Content-Length: 0\r\n"));
        let deferred = format_accepted_response();
        assert!(deferred.starts_with("HTTP/1.1 202 Accepted\r\n"));
        assert!(deferred.contains("Cache-Control: no-store\r\n"));
        assert!(deferred.contains("Content-Length: 0\r\n"));
        assert!(deferred.contains(CORS_HEADERS));
        for h in [
            "x-perence-cache-write",
            "x-perence-final-turn",
            "x-perence-cache-key",
            "x-perence-cache-turn",
            "x-perence-priority",
        ] {
            assert!(CORS_HEADERS.contains(h), "CORS must allow {h}");
        }
        assert!(CORS_HEADERS.contains("Access-Control-Allow-Methods: GET, POST, DELETE, OPTIONS"));
    }

    #[test]
    fn track_s_privacy_error_body_names_the_code() {
        let body = super::protocol::error_body("ZDR forbids prewarm", Some("invalid_privacy_contract"));
        let v: serde_json::Value = serde_json::from_str(&body).expect("error JSON");
        assert_eq!(v["error"]["code"], "invalid_privacy_contract");
        assert_eq!(v["error"]["type"], "invalid_request_error");
        assert_eq!(v["error"]["message"], "ZDR forbids prewarm");
        let plain: serde_json::Value =
            serde_json::from_str(&super::protocol::error_body("x", None)).expect("error JSON");
        assert!(plain["error"].get("code").is_none());
    }

    #[test]
    fn track_s_prewarm_rejects_zdr_and_gates_live_l1_bake() {
        use super::protocol::{PrewarmRequest, check_prewarm_privacy, parse_allow_live_l1_bake};

        let parse = |raw: serde_json::Value| -> PrewarmRequest {
            serde_json::from_value(raw).expect("prewarm body")
        };
        let gate = |req: &PrewarmRequest, headers: &[(&str, &str)], allow: Option<bool>| {
            check_prewarm_privacy(req, &req.envelope(headers.iter().copied()), allow)
                .map_err(|r| (r.status, r.code))
        };

        let zdr = parse(serde_json::json!({"tool": "planner", "zdr": true}));
        assert_eq!(gate(&zdr, &[], Some(true)), Err((400, "invalid_privacy_contract")));
        let planner = parse(serde_json::json!({"tool": "planner"}));
        assert_eq!(gate(&planner, &[("x-perence-zdr", "1")], None), Err((400, "invalid_privacy_contract")));
        assert_eq!(
            gate(&planner, &[("x-perence-cache-key", "bad")], None),
            Err((400, "invalid_privacy_contract"))
        );
        assert_eq!(gate(&planner, &[("x-perence-cache-write", "false")], None), Ok(()));
        // A zero TTL means no cache access at all in the privacy policy.
        assert_eq!(
            gate(&planner, &[("x-perence-cache-ttl-sec", "0")], None),
            Err((400, "invalid_privacy_contract"))
        );
        assert_eq!(gate(&planner, &[], None), Ok(()));

        let bake = |tool: &str| {
            parse(serde_json::json!({
                "tool": tool,
                "bake_l1": true,
                "messages": [{"role": "system", "content": "x"}]
            }))
        };
        // Unset with default extension: live L1 bake is disabled unless allowed by env or extension.
        assert_eq!(gate(&bake("planner"), &[], None), Err((403, "live_l1_bake_disabled")));
        assert_eq!(gate(&bake("my-own-tool"), &[], None), Err((403, "live_l1_bake_disabled")));
        struct AllowPlannerBake;
        impl crate::extension::RequestExtension for AllowPlannerBake {
            fn allow_live_l1_bake_for(&self, tool_id: &str) -> bool {
                tool_id == "planner"
            }
        }
        assert_eq!(
            super::protocol::check_prewarm_privacy_with_ext(
                &bake("planner"),
                &bake("planner").envelope(std::iter::empty::<(&str, &str)>()),
                None,
                &AllowPlannerBake,
            )
            .map_err(|r| (r.status, r.code)),
            Ok(())
        );
        assert_eq!(gate(&bake("my-own-tool"), &[], Some(true)), Ok(()));
        assert_eq!(gate(&bake("planner"), &[], Some(false)), Err((403, "live_l1_bake_disabled")));
        assert_eq!(
            gate(&bake("planner"), &[("x-perence-final-turn", "true")], Some(true)),
            Err((403, "live_l1_bake_disabled"))
        );
        let no_tool = parse(serde_json::json!({"bake_l1": true, "messages": [{"role": "system", "content": "x"}]}));
        assert_eq!(gate(&no_tool, &[], Some(true)), Err((403, "live_l1_bake_disabled")));

        assert_eq!(parse_allow_live_l1_bake(None), None);
        assert_eq!(parse_allow_live_l1_bake(Some("1")), Some(true));
        assert_eq!(parse_allow_live_l1_bake(Some("TRUE")), Some(true));
        assert_eq!(parse_allow_live_l1_bake(Some("0")), Some(false));
        assert_eq!(parse_allow_live_l1_bake(Some("false")), Some(false));
        assert_eq!(parse_allow_live_l1_bake(Some("maybe")), None);
    }

    #[test]
    fn track_s_priority_lanes_put_interactive_first_and_drop_cancelled_jobs() {
        let mut lanes = super::protocol::PriorityLanes::default();
        lanes.push(("summary", false), false);
        lanes.push(("planner", false), false);
        lanes.push(("ask-gone", true), true);
        lanes.push(("ask", false), true);
        lanes.push(("control", false), false);
        let cancelled = |j: &(&str, bool)| j.1;
        let any = |_: &(&str, bool)| true;
        assert_eq!(lanes.pop_next(cancelled, any), Some(("ask", false)));
        // Admission filter: skip a control job without losing it.
        assert_eq!(
            lanes.pop_next(cancelled, |j: &(&str, bool)| j.0 == "planner"),
            Some(("planner", false))
        );
        assert_eq!(lanes.pop_next(cancelled, any), Some(("summary", false)));
        assert_eq!(lanes.pop_next(cancelled, any), Some(("control", false)));
        assert_eq!(lanes.pop_next(cancelled, any), None);
    }

    #[test]
    fn w7_control_jobs_are_not_starved_behind_continuous_generate_arrivals() {
        #[derive(Debug, PartialEq)]
        enum Job {
            Generate(u32),
            Prewarm,
            DebugProfile,
        }
        let is_control = |j: &Job| !matches!(j, Job::Generate(_));
        let is_inline_control = |j: &Job| matches!(j, Job::Prewarm);
        let is_drain_control = |j: &Job| matches!(j, Job::DebugProfile);
        let never_cancelled = |_: &Job| false;
        let mut lanes = super::protocol::PriorityLanes::default();
        let mut next = 0u32;
        let mut admitted = 0u32;
        // A full C = 32 batch keeps admitting interactive arrivals between steps.
        for _ in 0..32 {
            lanes.push(Job::Generate(next), true);
            next += 1;
            assert!(
                lanes
                    .pop_batch_admission(never_cancelled, is_control, is_drain_control)
                    .is_some()
            );
            admitted += 1;
        }
        assert_eq!(admitted, 32);
        // A background prewarm lands while interactive arrivals keep coming: it is serviced inline
        // between decode ticks via `pop_control_only` WITHOUT blocking `Generate` admissions!
        lanes.push(Job::Prewarm, false);
        lanes.push(Job::Generate(next), true);
        next += 1;
        assert_eq!(
            lanes.pop_batch_admission(never_cancelled, is_control, is_drain_control),
            Some(Job::Generate(32))
        );
        assert_eq!(
            lanes.pop_control_only(never_cancelled, is_inline_control),
            Some(Job::Prewarm)
        );
        // A drain-only control job (DebugProfile) still pauses new admissions so the batch drains.
        lanes.push(Job::DebugProfile, true);
        for _ in 0..10 {
            lanes.push(Job::Generate(next), true);
            next += 1;
            assert_eq!(
                lanes.pop_batch_admission(never_cancelled, is_control, is_drain_control),
                None
            );
        }
        assert_eq!(
            lanes.pop_control_first(never_cancelled, is_control),
            Some(Job::DebugProfile)
        );
        // With no drain-only control job waiting, Generates are admitted again in arrival order.
        assert_eq!(
            lanes.pop_batch_admission(never_cancelled, is_control, is_drain_control),
            Some(Job::Generate(33))
        );
    }

    #[test]
    fn v14_u4_json_schema_clamps_default_thinking_budget_under_small_max_tokens() {
        use super::protocol::clamp_default_thinking_budget_for_json_schema;
        use crate::qwen4_chat::{ReasoningEffort, ThinkingBudget};

        let low = ReasoningEffort::Low.default_thinking_budget();
        // Strict JSON + small max_tokens=384 without explicit override reserves >=62.5% (240 tok) for JSON.
        assert_eq!(
            clamp_default_thinking_budget_for_json_schema(low, 384, true, false),
            ThinkingBudget::from_hard_cap(144)
        );
        // Non-JSON requests keep the full effort default untouched.
        assert_eq!(
            clamp_default_thinking_budget_for_json_schema(low, 384, false, false),
            low
        );
        // Explicit user thinking_budget override is never clamped.
        let explicit = ThinkingBudget::from_hard_cap(300);
        assert_eq!(
            clamp_default_thinking_budget_for_json_schema(explicit, 384, true, true),
            explicit
        );
        // Large max_tokens (e.g. 4096) does not shrink Low default (1024 <= 1536).
        assert_eq!(
            clamp_default_thinking_budget_for_json_schema(low, 4096, true, false),
            low
        );
        // Unbounded (None) remains None.
        assert_eq!(
            clamp_default_thinking_budget_for_json_schema(None, 384, true, false),
            None
        );
    }

    #[test]
    fn pro6000_pass1_prose_thinking_budget_clamp_and_realtime_ws_route() {
        use super::protocol::{clamp_default_thinking_budget_for_request, is_ws_upgrade_path};
        use crate::qwen4_chat::{ReasoningEffort, ThinkingBudget};

        let low = ReasoningEffort::Low.default_thinking_budget();
        // Prose max_tokens=512 clamps Low (1024) down to 281 (55%) so 45% stays for visible answer.
        assert_eq!(
            clamp_default_thinking_budget_for_request(low, 512, false, false, false),
            ThinkingBudget::from_hard_cap(281)
        );
        // Prose max_tokens=1024 clamps Low (1024) down to 563 (55%).
        assert_eq!(
            clamp_default_thinking_budget_for_request(low, 1024, false, false, false),
            ThinkingBudget::from_hard_cap(563)
        );
        // Prose max_tokens=2048 leaves Low untouched.
        assert_eq!(
            clamp_default_thinking_budget_for_request(low, 2048, false, false, false),
            low
        );
        // Explicit override is never clamped.
        let explicit = ThinkingBudget::from_hard_cap(800);
        assert_eq!(
            clamp_default_thinking_budget_for_request(explicit, 512, false, false, true),
            explicit
        );
        // /v1/realtime and query-string variants match WebSocket upgrade paths.
        assert!(is_ws_upgrade_path("/v1/realtime"));
        assert!(is_ws_upgrade_path("/v1/realtime?model=Qwen4-35B-A3B-NVFP4"));
        assert!(is_ws_upgrade_path("/v1/ws/session"));
        assert!(!is_ws_upgrade_path("/v1/chat/completions"));
    }

    #[test]
    fn w7_resolve_thinking_budget_body_over_header_over_effort_default() {
        use super::protocol::{parse_thinking_budget_header, resolve_thinking_budget};
        use crate::qwen4_chat::{ReasoningEffort, ThinkingBudget};
        let low = ReasoningEffort::Low.default_thinking_budget();
        assert_eq!(resolve_thinking_budget(ReasoningEffort::Low, None, None), low);
        assert_eq!(
            resolve_thinking_budget(ReasoningEffort::Medium, None, None),
            Some(ThinkingBudget {
                soft_tokens: 1_536,
                hard_tokens: 2_048
            })
        );
        assert_eq!(resolve_thinking_budget(ReasoningEffort::XHigh, None, None), None);
        assert_eq!(
            resolve_thinking_budget(ReasoningEffort::Low, None, Some(400)),
            ThinkingBudget::from_hard_cap(400)
        );
        assert_eq!(
            resolve_thinking_budget(ReasoningEffort::Low, Some(800), Some(400)),
            ThinkingBudget::from_hard_cap(800)
        );
        // `0` is explicitly unbounded, in the body or the header.
        assert_eq!(resolve_thinking_budget(ReasoningEffort::High, Some(0), Some(400)), None);
        assert_eq!(resolve_thinking_budget(ReasoningEffort::High, None, Some(0)), None);
        // Thinking off never gets a budget, whatever the request says.
        assert_eq!(resolve_thinking_budget(ReasoningEffort::Off, Some(500), Some(400)), None);

        assert_eq!(parse_thinking_budget_header([("x-other", "1")]), Ok(None));
        assert_eq!(
            parse_thinking_budget_header([("X-Perence-Thinking-Budget", " 1024 ")]),
            Ok(Some(1_024))
        );
        assert_eq!(parse_thinking_budget_header([("x-perence-thinking-budget", "0")]), Ok(Some(0)));
        assert!(parse_thinking_budget_header([("x-perence-thinking-budget", "-3")]).is_err());
        assert!(parse_thinking_budget_header([("x-perence-thinking-budget", "lots")]).is_err());

        let req: OpenAiChatRequest = serde_json::from_value(serde_json::json!({
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": "medium",
            "thinking_budget": 640
        }))
        .unwrap();
        assert_eq!(req.thinking_budget, Some(640));
        assert!(super::protocol::CORS_HEADERS.contains("x-perence-thinking-budget"));
    }

    const TRACK_G_HEADERS: [(&str, &str); 4] = [
        ("x-perence-tool", "planner"),
        ("x-perence-tenant-id", "acme"),
        ("x-perence-run-id", "run-9"),
        ("x-perence-cache-key", VALID_CACHE_KEY),
    ];
    const TRACK_G_BODY: &[u8] = br#"{"messages": [{"role": "user", "content": "hi"}]}"#;

    fn track_g_headers(extra: &[(&'static str, &'static str)]) -> Vec<(&'static str, &'static str)> {
        TRACK_G_HEADERS.iter().chain(extra).copied().collect()
    }

    #[test]
    fn track_g_admission_threads_blind_key_turn_and_final_turn() {
        let a = admit(&track_g_headers(&[("x-perence-cache-turn", "3")]), TRACK_G_BODY, false);
        assert!(a.cache_key.is_some());
        assert_eq!(a.cache_turn, Some(3));
        assert!(!a.final_turn);

        let last = admit(&track_g_headers(&[("x-perence-final-turn", "true")]), TRACK_G_BODY, false);
        assert!(last.final_turn && last.cache_read && !last.cache_write);
        assert!(last.cache_key.is_some(), "the final turn may still read its blind checkpoint");

        // No cache access means no key reaches the engine: ZDR, a deleted run, or no header.
        let zdr = admit(&track_g_headers(&[("x-perence-zdr", "true")]), TRACK_G_BODY, false);
        assert!(zdr.cache_key.is_none());
        assert!(admit(&TRACK_G_HEADERS, TRACK_G_BODY, true).cache_key.is_none());
        assert!(admit(&TRACK_G_HEADERS[..3], TRACK_G_BODY, false).cache_key.is_none());
    }

    #[test]
    fn track_g_delete_run_shreds_blind_run_evicts_checkpoints_and_answers_204_no_store() {
        use super::protocol::{VisionHashIndex, delete_run_caches_now, format_no_content_response};
        use crate::gpu_engine::{
            BlindPrefix, CheckpointEviction, EngineBlindCache, EngineSessionCaches,
        };
        use std::sync::{Arc, Mutex, RwLock};
        use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

        let a = admit(&TRACK_G_HEADERS, TRACK_G_BODY, false);
        let contract = a.contract.clone().expect("planner contract");
        let key = a.cache_key.clone().expect("blind key admitted");
        let sessions = Arc::new(Mutex::new(
            EngineSessionCaches::new(
                qwen4_cache::ttl_session_cache::CheckpointStoreConfig {
                    ram_budget_bytes: 1 << 20,
                    ssd_dir: None,
                    max_ttl: Duration::from_secs(300),
                },
                1 << 20,
                7,
            )
            .expect("caches"),
        ));
        let fence = sessions.lock().unwrap().run_fence();
        let blind = EngineBlindCache::new(1 << 20, 7, Arc::clone(&fence));
        let tokens: Vec<i32> = (0..8).collect();
        let now_unix = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_secs();
        sessions
            .lock()
            .unwrap()
            .save_checkpoint(&contract, &tokens, &[], &[], tokens.len(), b"plaintext")
            .expect("save");
        let prefix = BlindPrefix {
            tokens: &tokens,
            image_hashes: &[],
            mrope_positions: &[],
        };
        blind
            .seal_checkpoint(&key, &contract, None, prefix, b"sealed", now_unix)
            .expect("seal");
        let vision = RwLock::new(VisionHashIndex::default());
        let handles = sessions.lock().unwrap().run_scoped_handles();
        let now = Instant::now();
        vision.write().unwrap().insert(
            Some("acme"),
            [1; 32],
            (1, 2, 2),
            Some("run-9"),
            now + Duration::from_secs(60),
        );

        let (deletion, vision_dropped) =
            delete_run_caches_now(&fence, &vision, &blind, (&sessions, &handles), "acme", "run-9", now);
        assert!(deletion.blind_erased);
        assert!(matches!(deletion.checkpoints, CheckpointEviction::Evicted(1)));
        assert_eq!(vision_dropped, 1);
        let stats = blind.stats();
        assert_eq!((stats.active_runs, stats.bytes, stats.deletes), (0, 0, 1));
        assert_eq!(sessions.lock().unwrap().checkpoint_count(), 0);
        assert_eq!(
            fence.admit("acme", "run-9", now),
            qwen4_cache::RunAdmission::Deleted
        );
        assert!(
            blind
                .open_checkpoint(&key, &contract, None, prefix, now_unix)
                .is_err()
        );
        let response = format_no_content_response();
        assert!(response.starts_with("HTTP/1.1 204 No Content\r\n"));
        assert!(response.contains("Cache-Control: no-store\r\n"));
    }

    #[test]
    fn track_g_blind_key_without_tool_synthesizes_contract_and_honors_delete() {
        let key_b64 = "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=";
        let headers = [
            ("x-perence-tenant-id", "tenant-raw"),
            ("x-perence-run-id", "run-raw-1"),
            ("x-perence-cache-key", key_b64),
            ("x-perence-cache-ttl-sec", "120"),
            ("x-perence-cache-write", "true"),
            ("x-perence-zdr", "false"),
        ];
        let body = br#"{"messages":[{"role":"user","content":"hello"}]}"#;
        let env = super::protocol::parse_request_envelope(headers, body);
        let adm = super::protocol::EngineAdmission::new(env, headers, |_, _| false);
        assert!(adm.cache_read && adm.cache_write);
        assert!(adm.cache_key.is_some());
        let c = adm.contract.as_ref().expect("synthetic blind contract");
        assert!(!c.tool.as_tool_id().is_empty() && !c.release.is_empty());
        assert_eq!(c.tenant_id.as_deref(), Some("tenant-raw"));
        assert_eq!(c.run_id.as_deref(), Some("run-raw-1"));
        assert_eq!(c.cache_ttl_secs, 120);
        assert!(!c.zdr);

        // A read-only follow-up (`x-perence-cache-write: false`) without a tool header must bind
        // the exact same synthetic `(tool, release)` AAD so it opens the blind checkpoint sealed above.
        let read_only_headers = [
            ("x-perence-tenant-id", "tenant-raw"),
            ("x-perence-run-id", "run-raw-1"),
            ("x-perence-cache-key", key_b64),
            ("x-perence-cache-ttl-sec", "120"),
            ("x-perence-cache-write", "false"),
            ("x-perence-zdr", "false"),
        ];
        let env_ro = super::protocol::parse_request_envelope(read_only_headers, body);
        let adm_ro = super::protocol::EngineAdmission::new(env_ro, read_only_headers, |_, _| false);
        assert!(adm_ro.cache_read && !adm_ro.cache_write);
        let c_ro = adm_ro.contract.as_ref().expect("read-only synthetic blind contract");
        assert_eq!(c_ro.tool, c.tool);
        assert_eq!(c_ro.release, c.release);

        // Once tombstoned, the exact same untooled headers must be served as ZDR.
        let env2 = super::protocol::parse_request_envelope(headers, body);
        let adm2 = super::protocol::EngineAdmission::new(env2, headers, |t, r| {
            t == "tenant-raw" && r == "run-raw-1"
        });
        assert!(!adm2.cache_read && !adm2.cache_write);
        assert!(adm2.cache_key.is_none());
        assert!(adm2.contract.as_ref().expect("zdr contract").zdr);
    }

    fn chat_msg(role: &str, text: &str) -> crate::qwen4_chat::ChatMessage {
        crate::qwen4_chat::ChatMessage {
            role: role.to_string(),
            content: Some(crate::qwen4_chat::MessageContent::Text(text.to_string())),
            reasoning_content: None,
            reasoning: None,
            tool_calls: None,
            tool_call_id: None,
            id: None,
            name: None,
        }
    }

    fn msg_text(m: &crate::qwen4_chat::ChatMessage) -> String {
        match m.content.as_ref() {
            Some(crate::qwen4_chat::MessageContent::Text(t)) => t.clone(),
            Some(crate::qwen4_chat::MessageContent::Parts(parts)) => parts
                .iter()
                .filter_map(|p| match p {
                    crate::qwen4_chat::ContentPart::Text { text } => Some(text.as_str()),
                    _ => None,
                })
                .collect::<Vec<_>>()
                .join(""),
            None => String::new(),
        }
    }

    fn summary_schema_rf() -> serde_json::Value {
        serde_json::json!({
            "type": "json_schema",
            "json_schema": {
                "name": "structured_summary",
                "strict": true,
                "schema": {"type": "object", "required": ["summary"]}
            }
        })
    }

    #[test]
    fn json_schema_directive_appends_to_last_user_message_not_trailing_system() {
        let mut msgs = vec![
            chat_msg("system", "sys0"),
            chat_msg("user", "first"),
            chat_msg("assistant", "ack"),
            chat_msg("user", "case"),
        ];
        super::protocol::append_json_schema_instruction(&mut msgs, Some(&summary_schema_rf()));
        assert_eq!(msgs.len(), 4, "no message may be pushed when a user turn exists");
        assert!(msgs.iter().filter(|m| m.role == "system").count() == 1);
        assert_eq!(msgs[3].role, "user");
        let text = msg_text(&msgs[3]);
        assert!(text.starts_with("case\n\nRespond ONLY with a single raw JSON object that strictly validates"), "got: {text}");
        assert!(text.ends_with(":\n{\"required\":[\"summary\"],\"type\":\"object\"}"), "got: {text}");
    }

    #[test]
    fn json_schema_directive_leaves_earlier_messages_byte_identical() {
        let original = vec![
            chat_msg("system", "sys0 prefix"),
            chat_msg("user", "first"),
            chat_msg("assistant", "ack"),
            chat_msg("user", "case"),
        ];
        let mut msgs = original.clone();
        super::protocol::append_json_schema_instruction(&mut msgs, Some(&summary_schema_rf()));
        for (i, (after, before)) in msgs.iter().zip(&original).take(3).enumerate() {
            assert_eq!(
                serde_json::to_string(after).expect("ser"),
                serde_json::to_string(before).expect("ser"),
                "message {i} changed"
            );
        }
    }

    #[test]
    fn json_schema_directive_appends_to_last_text_part_of_multipart_user() {
        let mut msgs = vec![chat_msg("system", "sys0"), chat_msg("user", "")];
        msgs[1].content = Some(crate::qwen4_chat::MessageContent::Parts(vec![
            crate::qwen4_chat::ContentPart::Text { text: "case".to_string() },
        ]));
        super::protocol::append_json_schema_instruction(&mut msgs, Some(&summary_schema_rf()));
        assert_eq!(msgs.len(), 2);
        assert!(msg_text(&msgs[1]).starts_with("case\n\nRespond ONLY"), "got: {}", msg_text(&msgs[1]));
    }

    #[test]
    fn json_schema_directive_pushes_user_message_when_none_exists() {
        let mut msgs = vec![chat_msg("system", "sys0")];
        super::protocol::append_json_schema_instruction(&mut msgs, Some(&summary_schema_rf()));
        assert_eq!(msgs.len(), 2);
        assert_eq!(msgs[0].role, "system");
        assert_eq!(msg_text(&msgs[0]), "sys0");
        assert_eq!(msgs[1].role, "user");
        let text = msg_text(&msgs[1]);
        assert!(text.starts_with("Respond ONLY with a single raw JSON object"), "got: {text}");
        assert!(text.contains("\"required\":[\"summary\"]"), "got: {text}");
    }

    #[test]
    fn w8_json_schema_directive_includes_compact_nested_shape_skeleton() {
        let rf = serde_json::json!({
            "type": "json_schema",
            "json_schema": {
                "name": "structured_summary",
                "strict": true,
                "schema": {
                    "type": "object",
                    "required": ["summary", "items"],
                    "properties": {
                        "summary": {
                            "type": "object",
                            "required": ["text", "evidence"],
                            "properties": {
                                "text": { "type": "string" },
                                "evidence": { "type": "array", "items": { "type": "string" } }
                            }
                        },
                        "items": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "required": ["score", "ok"],
                                "properties": {
                                    "score": { "type": "integer" },
                                    "ok": { "type": "boolean" }
                                }
                            }
                        }
                    }
                }
            }
        });
        let mut msgs = vec![chat_msg("system", "sys0"), chat_msg("user", "case")];
        super::protocol::append_json_schema_instruction(&mut msgs, Some(&rf));
        let text = msg_text(&msgs[1]);
        assert!(
            text.contains(
                "Required JSON shape: {\"items\":[{\"ok\":true,\"score\":0}],\"summary\":{\"evidence\":[\"<string>\"],\"text\":\"<string>\"}}"
            ),
            "expected compact nested JSON skeleton in directive, got: {text}"
        );
    }

    #[test]
    fn lever2_json_schema_skeleton_resolves_refs_enums_and_nullable_unions() {
        let rf = serde_json::json!({
            "type": "json_schema",
            "json_schema": {
                "name": "writeup",
                "strict": true,
                "schema": {
                    "$defs": {
                        "Severity": { "type": "string", "enum": ["low", "high"] }
                    },
                    "type": "object",
                    "required": ["severity", "note"],
                    "properties": {
                        "severity": { "$ref": "#/$defs/Severity" },
                        "note": { "type": ["string", "null"] }
                    }
                }
            }
        });
        let mut msgs = vec![chat_msg("user", "write")];
        super::protocol::append_json_schema_instruction(&mut msgs, Some(&rf));
        let text = msg_text(&msgs[0]);
        assert!(
            text.contains("\"severity\":\"<low|high>\""),
            "expected resolved $ref enum choices, got: {text}"
        );
        assert!(
            text.contains("\"note\":\"<string|null>\""),
            "expected nullable union type, got: {text}"
        );
        assert!(super::protocol::extract_response_format_schema(Some(&rf)).is_some());
    }

    #[test]
    fn v10_1_generic_admission_preserves_tenant_header_for_prefix_isolation() {
        let headers = [("x-perence-tenant-id", "tenant-a")];
        let env = crate::tool_routing::RequestEnvelope {
            privacy: crate::tool_routing::PrivacyPolicy::parse(headers, None),
            contract: None,
        };
        let adm = super::protocol::EngineAdmission::new(env, headers, |_, _| false);
        assert!(adm.contract.is_none());
        assert_eq!(adm.tenant_id(), Some("tenant-a"));
    }

    #[test]
    fn a3_generic_named_run_is_preserved_for_image_accounting() {
        let headers = [("x-perence-tenant-id", "fixture"), ("x-perence-run-id", "turn")];
        let admission = admit(&headers, b"{}", false);
        assert_eq!(admission.run_id(), Some("turn"));
    }

    #[test]
    fn a3_generic_named_tenant_and_run_reach_the_engine_scope() {
        let headers = [("x-perence-tenant-id", "fixture"), ("x-perence-run-id", "turn")];
        let admission = admit(&headers, b"{}", false);
        assert!(admission.contract.is_none(), "a plain generic request synthesises no contract");
        assert_eq!(admission.tenant_id(), Some("fixture"));
        // Read-only generic requests keep their run for accounting as well.
        let ro = [("x-perence-tenant-id", "fixture"), ("x-perence-run-id", "turn"), ("x-perence-cache-write", "false")];
        assert_eq!(admit(&ro, b"{}", false).run_id(), Some("turn"));
    }

    fn a3_embedding(grid: (usize, usize, usize)) -> qwen4_cache::ttl_session_cache::VisionEmbedding {
        let merged = grid.0 * (grid.1 / 2) * (grid.2 / 2);
        qwen4_cache::ttl_session_cache::VisionEmbedding {
            grid_thw: [grid.0 as u32, grid.1 as u32, grid.2 as u32],
            num_tokens: merged,
            bf16_embeddings: vec![1; merged * 4],
        }
    }

    #[test]
    fn a3_stale_image_index_hit_never_turns_into_an_empty_patch_image() {
        use crate::qwen4_vision::{VisionImageInput, hash_image_bytes_sha256, preprocess_image_bytes};
        use qwen4_cache::ttl_session_cache::{CacheRetentionPolicy, VisionCacheStore};
        use std::time::{Duration, Instant, SystemTime};

        let now = Instant::now();
        let wall = SystemTime::now();
        let bytes = png_bytes(64, 64);
        let sha = hash_image_bytes_sha256(&bytes);
        let grid = preprocess_image_bytes(&bytes, 1_048_576).expect("decode").grid_thw;
        let mut index = super::protocol::VisionHashIndex::default();
        index.insert(Some("acme"), sha, grid, Some("run-1"), now + Duration::from_secs(60));
        // The host store evicted the embedding after the index recorded it.
        let mut store = VisionCacheStore::new(1 << 20, Duration::from_secs(300));
        let raw = vec![VisionImageInput::Bytes { sha256: sha, bytes: bytes.clone() }];
        let hash_only = vec![VisionImageInput::HashRef(sha)];
        let claims = super::protocol::claim_vision_embeddings(&mut index, &mut store, Some("acme"), &raw, true, now, wall)
            .expect("raw bytes never need a resend");
        assert!(claims[0].is_none(), "a stale index hit is a miss");
        assert_eq!(index.lookup(Some("acme"), &sha, now), None, "the stale entry is dropped");
        index.insert(Some("acme"), sha, grid, Some("run-1"), now + Duration::from_secs(60));
        let images = super::protocol::prepare_images(&raw, &claims, 1_048_576).expect("prepare");
        assert!(!images[0].patches_f32.is_empty(), "the supplied bytes are decoded for the encoder");
        assert_eq!(
            super::protocol::claim_vision_embeddings(&mut index, &mut store, Some("acme"), &hash_only, true, now, wall),
            Err(vec![sha]),
            "a hash-only reference to an evicted embedding asks for the bytes"
        );

        // A live embedding is claimed, and the claim outlives a later eviction from the store.
        index.insert(Some("acme"), sha, grid, Some("run-1"), now + Duration::from_secs(60));
        let key = crate::gpu_engine::vision_cache_key(Some("acme"), &sha);
        let ttl = CacheRetentionPolicy::from_client(false, Some(Duration::from_secs(60)));
        store.put(key, Some("run-1"), ttl, a3_embedding(grid), wall).expect("put");
        let claims = super::protocol::claim_vision_embeddings(&mut index, &mut store, Some("acme"), &hash_only, true, now, wall)
            .expect("cached");
        assert_eq!(store.evict_run("acme", "run-1"), 1);
        let claim = claims[0].as_ref().expect("durable claim");
        assert_eq!(claim.grid_thw, [grid.0 as u32, grid.1 as u32, grid.2 as u32]);
        let images = super::protocol::prepare_images(&hash_only, &claims, 1_048_576).expect("prepare");
        assert_eq!(images[0].grid_thw, grid);
        // Another tenant's index entry for the same image never yields acme's embedding.
        assert_eq!(
            super::protocol::claim_vision_embeddings(&mut index, &mut store, Some("globex"), &hash_only, true, now, wall),
            Err(vec![sha])
        );
    }

    #[test]
    fn p1_generic_run_without_contract_is_fenced_in_vision_index() {
        use std::sync::RwLock;
        use std::time::{Duration, Instant};

        let fence = qwen4_cache::RunDeletionFence::new(Duration::from_secs(300));
        let now = Instant::now();
        let headers = [
            ("x-perence-tenant-id", "acme"),
            ("x-perence-run-id", "generic-run-1"),
            ("x-perence-cache-ttl", "60"),
        ];
        let body = br#"{"messages": [{"role": "user", "content": "hi"}]}"#;
        let env = super::protocol::parse_request_envelope_with_ext(
            headers,
            body,
            &crate::extension::DefaultRequestExtension,
        );
        let admission = super::protocol::EngineAdmission::new_with_ext(
            env,
            headers,
            &crate::extension::DefaultRequestExtension,
            |t, r| fence.admit(t, r, now),
        );
        assert!(admission.contract.is_none(), "generic write without blind key has no contract");
        assert_eq!(admission.tenant_id(), Some("acme"));
        assert_eq!(admission.run_id(), Some("generic-run-1"));

        // DELETE arrives after admission, before this request publishes its vision grid.
        fence.delete("acme", "generic-run-1", now);
        let index = RwLock::new(super::protocol::VisionHashIndex::default());
        let recorded = super::protocol::record_fresh_vision_grids(
            &index,
            &fence,
            &admission,
            &[([7u8; 32], (1, 2, 2))],
            now,
        );
        assert_eq!(
            recorded, 0,
            "a deleted generic run without a contract must still be fenced out of vision_index"
        );
    }

    #[test]
    fn cli_profile_gb10_sets_fp8_kv_and_nvfp4_lm_head_and_respects_overrides() {
        let args = vec!["--profile".to_string(), "gb10".to_string()];
        let cfg = super::protocol::parse_cli_with_env(&args, |_| None)
            .expect("parse --profile gb10")
            .expect("not help");
        assert_eq!(cfg.kv_cache_dtype, Some(qwen4_core::KvCacheDType::FP8E4M3));
        assert!(cfg.nvfp4_lm_head);
        assert!(!cfg.cubin_path_explicit);

        let override_args = vec![
            "--profile".to_string(),
            "gb10".to_string(),
            "--no-nvfp4-lm-head".to_string(),
            "--kv-dtype".to_string(),
            "bf16".to_string(),
            "--cubin".to_string(),
            "/tmp/custom.cubin".to_string(),
        ];
        let overridden = super::protocol::parse_cli_with_env(&override_args, |_| None)
            .expect("parse overridden --profile gb10")
            .expect("not help");
        assert_eq!(overridden.kv_cache_dtype, Some(qwen4_core::KvCacheDType::BF16));
        assert!(!overridden.nvfp4_lm_head);
        assert!(overridden.cubin_path_explicit);
    }

    #[test]
    fn openai_chat_request_to_contract_value_matches_envelope_without_second_json_parse() {
        let raw = br#"{
            "model": "Qwen4-35B-A3B-NVFP4",
            "user": "user-42",
            "store": false,
            "prompt_cache_key": "k-1",
            "prompt_cache_retention": "in_memory",
            "metadata": {"tenant_id": "acme"},
            "messages": [
                {"role": "system", "content": "be helpful"},
                {"role": "user", "content": [
                    {"type": "text", "text": "describe"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
                ]}
            ]
        }"#;
        let req: super::protocol::OpenAiChatRequest = serde_json::from_slice(raw).unwrap();
        let view = req.to_contract_value();
        let headers = [("x-perence-tenant-id", "acme")];
        let from_req = crate::tool_routing::RequestEnvelope::parse_with_ext(
            headers,
            Some(&view),
            &crate::extension::DefaultRequestExtension,
        );
        let from_raw = super::protocol::parse_request_envelope_with_ext(
            headers,
            raw,
            &crate::extension::DefaultRequestExtension,
        );
        assert_eq!(from_req, from_raw);
    }

    #[test]
    fn cache_mem_vision_hash_index_caps_entries_and_evicts_expired_first() {
        use std::time::{Duration, Instant};

        let now = Instant::now();
        let mut idx = super::protocol::VisionHashIndex::with_capacity(2);
        assert!(idx.is_empty());
        // Insert an expired entry plus a live entry.
        let expired_sha = [0xEEu8; 32];
        idx.insert(
            Some("acme"),
            expired_sha,
            (1, 2, 2),
            Some("run-exp"),
            now.checked_sub(Duration::from_secs(1)).unwrap_or(now),
        );
        let live_sha = [0x11u8; 32];
        idx.insert(
            Some("acme"),
            live_sha,
            (1, 4, 4),
            Some("run-live"),
            now + Duration::from_secs(300),
        );
        assert_eq!(idx.len(), 2);
        // Inserting a 3rd entry must evict the expired entry first while preserving the live one.
        let live_sha2 = [0x22u8; 32];
        idx.insert(
            Some("acme"),
            live_sha2,
            (1, 4, 4),
            Some("run-live2"),
            now + Duration::from_secs(600),
        );
        assert_eq!(idx.len(), 2);
        assert_eq!(idx.lookup(Some("acme"), &live_sha, now), Some((1, 4, 4)));
        assert_eq!(idx.lookup(Some("acme"), &live_sha2, now), Some((1, 4, 4)));
        assert_eq!(idx.lookup(Some("acme"), &expired_sha, now), None);
    }

    #[test]
    fn tdd_priority_default_is_consistent_and_blind_cache_does_not_demote() {
        use std::time::{Duration, Instant};

        let fence = qwen4_cache::RunDeletionFence::new(Duration::from_secs(300));
        let now = Instant::now();
        let body = br#"{"messages": [{"role": "user", "content": "hi"}]}"#;

        // 1. Generic request with NO priority header must default to Interactive in BOTH queue
        //    admission (`admission.interactive`) and engine scheduling.
        let generic_headers: [(&str, &str); 0] = [];
        let env_generic = super::protocol::parse_request_envelope_with_ext(
            generic_headers,
            body,
            &crate::extension::DefaultRequestExtension,
        );
        let adm_generic = super::protocol::EngineAdmission::new_with_ext(
            env_generic,
            generic_headers,
            &crate::extension::DefaultRequestExtension,
            |t, r| fence.admit(t, r, now),
        );
        assert!(
            adm_generic.interactive,
            "generic request without x-perence-priority must default to interactive"
        );

        // 2. Adding blind cache key + tenant + run (without explicit background priority) must NOT
        //    silently demote the synthesized contract to Background.
        let blind_headers = [
            ("x-perence-cache-key", "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"),
            ("x-perence-tenant-id", "acme"),
            ("x-perence-run-id", "run-1"),
            ("x-perence-cache-ttl", "60"),
        ];
        let env_blind = super::protocol::parse_request_envelope_with_ext(
            blind_headers,
            body,
            &crate::extension::DefaultRequestExtension,
        );
        let adm_blind = super::protocol::EngineAdmission::new_with_ext(
            env_blind,
            blind_headers,
            &crate::extension::DefaultRequestExtension,
            |t, r| fence.admit(t, r, now),
        );
        assert!(adm_blind.interactive, "blind-cached request without priority header must stay interactive");
        assert_eq!(
            adm_blind.contract.as_ref().map(|c| c.priority),
            Some(crate::tool_routing::RequestPriority::Interactive),
            "synthesized blind-cache contract must not silently demote to Background"
        );

        // 3. Explicit background priority is respected consistently everywhere.
        let bg_headers = [
            ("x-perence-priority", "background"),
            ("x-perence-cache-key", "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"),
            ("x-perence-tenant-id", "acme"),
            ("x-perence-run-id", "run-2"),
        ];
        let env_bg = super::protocol::parse_request_envelope_with_ext(
            bg_headers,
            body,
            &crate::extension::DefaultRequestExtension,
        );
        let adm_bg = super::protocol::EngineAdmission::new_with_ext(
            env_bg,
            bg_headers,
            &crate::extension::DefaultRequestExtension,
            |t, r| fence.admit(t, r, now),
        );
        assert!(!adm_bg.interactive, "explicit background priority must route to background lane");
        assert_eq!(
            adm_bg.contract.as_ref().map(|c| c.priority),
            Some(crate::tool_routing::RequestPriority::Background),
        );
    }

    #[test]
    fn tdd_http_streaming_lifecycle_invariants() {
        let src = include_str!("live_server.rs");
        // 1. Chunked POST must consume trailing CRLF / trailers after `chunk_size == 0` so
        //    disconnect detection (`stream.peek`) and Keep-Alive never see leftover bytes.
        let cb_start = src.find("async fn read_chunked_body(").expect("read_chunked_body");
        let cb_end = cb_start + 2200.min(src.len() - cb_start);
        let cb_body = &src[cb_start..cb_end];
        assert!(
            !cb_body.contains("if chunk_size == 0 {\n                break;\n            }"),
            "read_chunked_body must consume trailing headers + final CRLF after chunk_size == 0"
        );
        // 2. HTTP request headers must be insertion-ordered, not randomized HashMap.
        let hdr_start = src.find("async fn read_http_request(").expect("read_http_request");
        let hdr_body = &src[hdr_start..hdr_start + 2000];
        assert!(
            !hdr_body.contains("let mut headers: HashMap<String, String>"),
            "HTTP request headers must use deterministic ordered storage, not HashMap"
        );
        // 3. SSE streaming must defer HTTP 200 OK until first Token/Done (never write headers before next_event).
        let sse_start = src.find("if stream_mode {").expect("stream_mode");
        let sse_head = &src[sse_start..sse_start + 800];
        assert!(
            !sse_head.contains("let headers = format_sse_response_headers();\n            stream.write_all"),
            "SSE streaming must defer HTTP 200 OK until first event so errors return HTTP 4xx/5xx"
        );
    }

    #[test]
    fn tdd_priority_channel_capacity_prevents_burst_head_of_line_blocking() {
        let src = include_str!("live_server.rs");
        let prod = &src[..src.find("\n#[cfg(test)]\nmod tests").unwrap_or(src.len())];
        assert!(
            !prod.contains("mpsc::channel::<GpuJob>(64)"),
            "GPU job ingress channel must not be capped at 64 (blocks interactive bursts before PriorityLanes)"
        );
        const {
            assert!(
                super::protocol::GPU_JOB_CHANNEL_CAPACITY >= 1024,
                "GPU job ingress channel capacity must accommodate high-concurrency bursts"
            );
        }
    }

    #[test]
    fn tdd_logit_bias_rejects_out_of_vocab_and_clamps_range() {
        let out_of_range: super::protocol::OpenAiChatRequest = serde_json::from_value(
            serde_json::json!({
                "messages": [{"role": "user", "content": "hi"}],
                "logit_bias": { "999999": 5.0 }
            }),
        )
        .unwrap();
        assert!(
            out_of_range.sampling_params_checked().is_err(),
            "token id >= VOCAB_SIZE must be rejected with 400"
        );

        let extreme: super::protocol::OpenAiChatRequest = serde_json::from_value(
            serde_json::json!({
                "messages": [{"role": "user", "content": "hi"}],
                "logit_bias": { "42": 500.0, "43": -500.0 }
            }),
        )
        .unwrap();
        let sp = extreme.sampling_params_checked().unwrap();
        assert_eq!(sp.logit_bias, vec![(42, 100.0), (43, -100.0)]);
    }

    #[test]
    fn tdd_stage2_generic_admission_stamps_live_fence_generation_after_unrelated_delete() {
        use std::time::{Duration, Instant};

        let now = Instant::now();
        let fence = qwen4_cache::RunDeletionFence::new(Duration::from_secs(60));
        // Delete an unrelated tenant/run, then expire and prune its tombstone so `fence.floor`
        // advances from 0 to 1.
        fence.delete("other-tenant", "other-run", now);
        let later = now + Duration::from_secs(61);
        assert_eq!(fence.prune_expired(later), 1);

        // Admit a plain generic OpenAI request (no tenant/run headers).
        let body = br#"{"messages":[{"role":"user","content":"hello"}]}"#;
        let headers: [(&str, &str); 0] = [];
        let env = super::protocol::parse_request_envelope_with_ext(
            headers,
            body,
            &crate::extension::DefaultRequestExtension,
        );
        let adm = super::protocol::EngineAdmission::new_with_ext(
            env,
            headers,
            &crate::extension::DefaultRequestExtension,
            |t, r| fence.admit(t, r, later),
        );
        assert!(
            fence.admits("__generic__", "__generic_turns__", adm.run_generation),
            "generic request must receive a live fence generation >= floor so L2 saves never hit SkippedDeletedRun (got {:?})",
            adm.run_generation
        );
    }

    #[test]
    fn v15_b7_tool_calls_clamp_default_thinking_budget_under_small_max_tokens() {
        use super::protocol::clamp_default_thinking_budget_for_structured_output;
        use crate::qwen4_chat::{ReasoningEffort, ThinkingBudget};

        let low = ReasoningEffort::Low.default_thinking_budget();
        // Tool calls under max_tokens=256 reserve >=62.5% (160 tok) for <tool_call> JSON.
        assert_eq!(
            clamp_default_thinking_budget_for_structured_output(low, 256, false, true, false),
            ThinkingBudget::from_hard_cap(96)
        );
        // Plain non-tool, non-JSON requests keep full effort default.
        assert_eq!(
            clamp_default_thinking_budget_for_structured_output(low, 256, false, false, false),
            low
        );
        // Explicit thinking_budget override is never clamped.
        let explicit = ThinkingBudget::from_hard_cap(200);
        assert_eq!(
            clamp_default_thinking_budget_for_structured_output(explicit, 256, false, true, true),
            explicit
        );
    }

    #[test]
    fn cli_usage_reports_current_blackwell_prefill_chunk_default() {
        let help = super::protocol::usage();
        let line = help
            .lines()
            .find(|l| l.contains("--max-prefill-chunk"))
            .expect("--max-prefill-chunk line in CLI usage");
        assert!(
            line.contains("2048"),
            "CLI --help for --max-prefill-chunk must document the 2048 Blackwell default, got: {line}"
        );
        assert!(
            !line.contains("256 on GB10"),
            "CLI --help must not retain stale '256 on GB10' default, got: {line}"
        );
    }

    #[tokio::test]
    async fn tdd_two_stage_readiness_wakes_waiters_and_tracks_decode_ready() {
        use super::protocol::{ReadinessGate, format_ping_response};

        let gate = std::sync::Arc::new(ReadinessGate::<String>::new());
        assert_eq!(gate.get_ready(), None);
        assert!(!gate.is_prefill_ready());
        assert!(!gate.is_decode_ready());
        assert!(format_ping_response(gate.is_prefill_ready()).starts_with("HTTP/1.1 204"));

        let waiter_gate = std::sync::Arc::clone(&gate);
        let waiter = tokio::spawn(async move { waiter_gate.wait_prefill_ready().await });

        tokio::task::yield_now().await;
        gate.set_prefill_ready("engine-ready".to_string());

        let got = waiter.await.expect("waiter task join");
        assert_eq!(got.as_deref(), Some("engine-ready"));
        assert_eq!(gate.get_ready().as_deref(), Some("engine-ready"));
        assert!(gate.is_prefill_ready());
        assert!(!gate.is_decode_ready());
        assert!(format_ping_response(gate.is_prefill_ready()).starts_with("HTTP/1.1 200"));

        gate.set_decode_ready();
        assert!(gate.is_decode_ready());

        // Closing a fresh gate wakes waiters with None.
        let closing_gate = std::sync::Arc::new(ReadinessGate::<String>::new());
        let w2_gate = std::sync::Arc::clone(&closing_gate);
        let w2 = tokio::spawn(async move { w2_gate.wait_prefill_ready().await });
        tokio::task::yield_now().await;
        closing_gate.close();
        assert_eq!(w2.await.expect("w2 join"), None);
    }

    #[test]
    fn tdd_readiness_gate_transitions_without_active_subscribers() {
        use super::protocol::ReadinessGate;

        let gate = ReadinessGate::<String>::new();
        assert_eq!(gate.get_ready(), None);
        gate.set_prefill_ready("engine-ready".to_string());
        assert_eq!(gate.get_ready().as_deref(), Some("engine-ready"));
        assert!(gate.is_prefill_ready());
        gate.close();
        assert_eq!(gate.get_ready(), None);
        assert!(!gate.is_prefill_ready());
    }

    #[test]
    fn tdd_ws_prefill_prefix_runs_inline_between_active_generate_ticks_without_starvation() {
        use super::protocol::{PriorityLanes, WsControlKind, is_ws_inline_control_kind};

        #[derive(Debug, PartialEq, Eq)]
        enum FakeJob {
            Generate(&'static str),
            PrefillPrefix(&'static str),
            Hibernate,
            DebugProfile,
        }

        let kind_of = |j: &FakeJob| match j {
            FakeJob::Generate(_) => None,
            FakeJob::PrefillPrefix(_) => Some(WsControlKind::PrefillPrefix),
            FakeJob::Hibernate => Some(WsControlKind::Hibernate),
            FakeJob::DebugProfile => Some(WsControlKind::DebugProfile),
        };
        let is_control = |j: &FakeJob| kind_of(j).is_some();
        let is_inline = |j: &FakeJob| kind_of(j).is_some_and(is_ws_inline_control_kind);
        let is_drain = |j: &FakeJob| matches!(kind_of(j), Some(WsControlKind::DebugProfile));
        let never_cancelled = |_: &FakeJob| false;

        let mut lanes = PriorityLanes::<FakeJob>::default();
        lanes.push(FakeJob::Generate("gen-1"), true);
        lanes.push(FakeJob::PrefillPrefix("ws-draft-1"), false);
        lanes.push(FakeJob::Generate("gen-2"), true);
        lanes.push(FakeJob::Hibernate, false);

        // Active Generate admissions are NEVER blocked by PrefillPrefix or Hibernate.
        assert_eq!(
            lanes.pop_batch_admission(never_cancelled, is_control, is_drain),
            Some(FakeJob::Generate("gen-1"))
        );
        // Between decode ticks, `pop_control_only` pops PrefillPrefix immediately (no starvation!).
        assert_eq!(
            lanes.pop_control_only(never_cancelled, is_inline),
            Some(FakeJob::PrefillPrefix("ws-draft-1"))
        );
        // Next Generate still admits cleanly, and Hibernate also runs inline when queued.
        assert_eq!(
            lanes.pop_batch_admission(never_cancelled, is_control, is_drain),
            Some(FakeJob::Generate("gen-2"))
        );
        assert_eq!(
            lanes.pop_control_only(never_cancelled, is_inline),
            Some(FakeJob::Hibernate)
        );
        // DebugProfile still drains batches as before.
        assert!(is_ws_inline_control_kind(WsControlKind::Prewarm));
        assert!(is_ws_inline_control_kind(WsControlKind::RecentTraces));
        assert!(is_ws_inline_control_kind(WsControlKind::PurgeDeviceCaches));
        lanes.push(FakeJob::DebugProfile, true);
        lanes.push(FakeJob::Generate("gen-3"), true);
        assert_eq!(
            lanes.pop_batch_admission(never_cancelled, is_control, is_drain),
            None
        );
    }

    #[test]
    fn tdd_codex_4_ws_commit_vision_splice_expands_image_pads_and_builds_3d_mrope() {
        use crate::qwen4_tokenizer::{IMAGE_PAD_ID, VISION_END_ID, VISION_START_ID};

        // Tiny valid 28x28 RGB PNG as a data URL.
        let img = image::RgbImage::from_pixel(28, 28, image::Rgb([12, 34, 56]));
        let mut png_bytes = Vec::new();
        image::DynamicImage::ImageRgb8(img)
            .write_to(&mut std::io::Cursor::new(&mut png_bytes), image::ImageFormat::Png)
            .expect("encode png");
        use base64::Engine as _;
        let url = format!(
            "data:image/png;base64,{}",
            base64::engine::general_purpose::STANDARD.encode(&png_bytes)
        );

        let raw_prompt = vec![10, 20, VISION_START_ID, IMAGE_PAD_ID, VISION_END_ID, 30, 40];
        let ext = crate::extension::DefaultRequestExtension;
        let policy = crate::qwen4_vision::VisionUrlPolicy::default();
        let inputs =
            super::protocol::resolve_image_urls_for_ws(std::iter::once(url.as_str()), &policy, &ext)
                .expect("resolve ws image");
        let claims = vec![None];
        let spliced = super::protocol::splice_ws_commit_images(
            raw_prompt,
            &inputs,
            &claims,
            1_048_576,
            4096,
        )
        .expect("splice ws commit images");

        assert_eq!(spliced.images.len(), 1);
        assert_eq!(spliced.image_hashes.len(), 1);
        assert_eq!(spliced.fresh_grids.len(), 1);
        let grid = spliced.images[0].grid_thw;
        let expected_pads = grid.0 * (grid.1 / 2) * (grid.2 / 2);
        let actual_pads = spliced
            .prompt_tokens
            .iter()
            .filter(|&&t| t == IMAGE_PAD_ID)
            .count();
        assert_eq!(actual_pads, expected_pads);
        assert_eq!(spliced.pos_t.len(), spliced.prompt_tokens.len());
        assert_eq!(spliced.pos_h.len(), spliced.prompt_tokens.len());
        assert_eq!(spliced.pos_w.len(), spliced.prompt_tokens.len());
    }
}
