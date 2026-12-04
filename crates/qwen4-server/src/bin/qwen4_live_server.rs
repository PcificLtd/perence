//! Production async Tokio HTTP/1.1 OpenAI-compatible serving binary for `Qwen4-35B-A3B-NVFP4`
//! powered by [`qwen4_server::gpu_engine::LiveQwen4Engine`] on NVIDIA GB10 (`sm_121`).

#[cfg(not(feature = "cuda"))]
fn main() {
    eprintln!(
        "qwen4_live_server requires CUDA support.\n\
         Build with: cargo build --release --features cuda --bin qwen4_live_server"
    );
    std::process::exit(1);
}

#[cfg(feature = "cuda")]
#[tokio::main]
async fn main() -> anyhow::Result<()> {
    live_server::run().await
}

#[cfg(any(feature = "cuda", test))]
mod protocol {
    use std::path::PathBuf;

    use serde::{Deserialize, Serialize};
    use serde_json::Value;

    use qwen4_server::qwen4_chat::{ChatMessage, ToolDefinition};
    use qwen4_server::qwen4_sampler::SamplingParams;

    #[derive(Debug, Clone)]
    pub struct ServerCli {
        pub bind_addr: String,
        pub served_model_name: String,
        pub checkpoint_dir: PathBuf,
        pub cache_image: Option<PathBuf>,
        pub cubin_path: PathBuf,
        pub precision: String,
        pub load_mode: String,
        pub enable_mtp: bool,
        pub mtp_steps: usize,
        pub enable_ssd_engram: bool,
        pub enable_vision: bool,
        pub max_seq_len: usize,
        pub max_image_pixels: u64,
    }

    impl Default for ServerCli {
        fn default() -> Self {
            Self {
                bind_addr: "0.0.0.0:8000".to_string(),
                served_model_name: "Qwen4-35B-A3B-NVFP4".to_string(),
                checkpoint_dir: PathBuf::from(
                    "/home/maximillan/models/qwen4-35b-a3b/RadixArk--Qwen4-35B-A3B-NVFP4",
                ),
                cache_image: None,
                cubin_path: default_cubin_path(),
                precision: "nvfp4-dense".to_string(),
                load_mode: "warm".to_string(),
                enable_mtp: false,
                mtp_steps: 0,
                enable_ssd_engram: true,
                enable_vision: true,
                max_seq_len: 65_536,
                max_image_pixels: 1_048_576,
            }
        }
    }

    fn default_cubin_path() -> PathBuf {
        let local = PathBuf::from("target/qwen4_sm121.cubin");
        if local.exists() {
            return local;
        }
        if let Ok(exe) = std::env::current_exe()
            && let Some(dir) = exe.parent()
        {
            let beside = dir.join("qwen4_sm121.cubin");
            if beside.exists() {
                return beside;
            }
        }
        local
    }

    pub fn usage() -> &'static str {
        "Usage: qwen4_live_server [OPTIONS]\n\
         \n\
         Options:\n\
           --host <IP>                  Bind host (default: 0.0.0.0)\n\
           --port <PORT>                Bind port (default: 8000)\n\
           --bind <HOST:PORT>           Bind socket address (overrides --host/--port)\n\
           --served-model-name <NAME>   Model ID exposed by /v1/models (default: Qwen4-35B-A3B-NVFP4)\n\
           --model-dir <PATH>           Checkpoint directory\n\
           --cache-image <PATH>         Pre-packed .q4bin image path (loads if present, saves if absent)\n\
           --cubin <PATH>               Path to qwen4_sm121.cubin\n\
           --precision <MODE>           nvfp4-dense | fp8-dense | stock (default: nvfp4-dense)\n\
           --load-mode <MODE>           warm | direct (default: warm)\n\
           --enable-mtp                 Enable shipped NVFP4 MTP speculative decoding (default steps=1)\n\
           --no-mtp                     Disable MTP speculative decoding\n\
           --mtp-steps <0|1|2|3>        MTP speculative draft steps (0 disables MTP)\n\
           --enable-ssd-engram          Enable Layer-1 SSD Engram (default)\n\
           --no-ssd-engram              Disable Layer-1 SSD Engram\n\
           --enable-vision              Enable Qwen3-VL vision encoder (default)\n\
           --no-vision                  Disable vision encoder\n\
           --max-seq-len <N>            Max KV cache sequence length (default: 65536)\n\
           --max-image-pixels <N>       Max pixels per image (default: 1048576)\n\
           -h, --help                   Show this help message"
    }

    pub fn parse_cli(args: &[String]) -> Result<Option<ServerCli>, String> {
        let mut cfg = ServerCli::default();
        let mut host = "0.0.0.0".to_string();
        let mut port: u16 = 8000;
        let mut explicit_bind: Option<String> = None;
        let mut mtp_steps_set = false;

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
                }
                "--precision" => {
                    cfg.precision = next_val(&mut i, "--precision")?;
                }
                "--load-mode" => {
                    cfg.load_mode = next_val(&mut i, "--load-mode")?;
                }
                "--enable-mtp" => {
                    cfg.enable_mtp = true;
                    if !mtp_steps_set {
                        cfg.mtp_steps = 1;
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
                    if steps > 3 {
                        return Err(format!("--mtp-steps must be 0..=3, got {steps}"));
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
                }
                "--max-image-pixels" => {
                    let v = next_val(&mut i, "--max-image-pixels")?;
                    cfg.max_image_pixels = v
                        .parse()
                        .map_err(|_| format!("invalid --max-image-pixels value: {v:?}"))?;
                }
                other => return Err(format!("unknown argument: {other}")),
            }
            i += 1;
        }

        cfg.bind_addr = explicit_bind.unwrap_or_else(|| format!("{host}:{port}"));
        Ok(Some(cfg))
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
        pub repetition_penalty: Option<f32>,
        #[serde(default)]
        pub max_tokens: Option<usize>,
        #[serde(default)]
        pub max_completion_tokens: Option<usize>,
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
    }

    impl OpenAiChatRequest {
        pub fn sampling_params(&self) -> SamplingParams {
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
                p.presence_penalty = pp;
            }
            if let Some(rp) = self.repetition_penalty {
                p.repetition_penalty = rp;
            }
            if let Some(s) = self.seed {
                p.seed = s as u64;
            }
            p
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

        pub fn tools_disabled_by_choice(&self) -> bool {
            self.tool_choice
                .as_ref()
                .and_then(Value::as_str)
                .is_some_and(|s| s.eq_ignore_ascii_case("none"))
        }
    }

    #[derive(Debug, Serialize)]
    pub struct UsagePayload {
        pub prompt_tokens: usize,
        pub completion_tokens: usize,
        pub total_tokens: usize,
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
    pub struct StreamToolCallDelta {
        pub index: usize,
        pub id: String,
        #[serde(rename = "type")]
        pub kind: &'static str,
        pub function: ToolCallFunctionPayload,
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
mod live_server {
    use std::collections::HashMap;
    use std::net::SocketAddr;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    use anyhow::{Context, Result, anyhow};
    use qwen4_server::gpu_engine::{GenerateInput, LiveEngineConfig, LiveQwen4Engine};
    use qwen4_server::qwen4_chat::{
        ChatEncodeOptions, Qwen4ChatEncoder, Qwen4ResponseStreamParser, ReasoningEffort,
        StreamParseOutput, ToolDefinition, compute_mrope_positions, expand_image_pad_tokens,
    };
    use qwen4_server::qwen4_tokenizer::{IMAGE_PAD_ID, Qwen4Tokenizer, StreamingUtf8Decoder};
    use qwen4_server::qwen4_vision::{load_image_from_url, preprocess_image_bytes};
    use serde::Serialize;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::{TcpListener, TcpStream};
    use tokio::sync::{mpsc, oneshot};
    use tracing::{error, info, warn};

    use crate::protocol::{
        AssistantMessagePayload, CompletionChoicePayload, CompletionResponsePayload,
        OpenAiChatRequest, StopSequenceFilter, StreamChoicePayload, StreamChunkPayload,
        StreamDeltaPayload, StreamToolCallDelta, ToolCallFunctionPayload, ToolCallPayload,
        UsagePayload, parse_cli, usage,
    };

    const MAX_HEADER_BYTES: usize = 64 * 1024;
    const MAX_BODY_BYTES: usize = 64 * 1024 * 1024; // 64 MiB for base64 screenshots
    const CORS_HEADERS: &str = "Access-Control-Allow-Origin: *\r\n\
                                Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
                                Access-Control-Allow-Headers: Content-Type, Authorization\r\n";

    enum StreamEvent {
        Delta(StreamParseOutput),
        Done {
            finish_reason: &'static str,
            prompt_tokens: usize,
            completion_tokens: usize,
            ttft_ms: f64,
            decode_tps: f64,
        },
        Error(String),
    }

    struct GpuJob {
        input: GenerateInput,
        thinking_prefilled_open: bool,
        tools: Vec<ToolDefinition>,
        stop_sequences: Vec<String>,
        event_tx: mpsc::UnboundedSender<StreamEvent>,
    }

    struct WorkerReady {
        tokenizer: Arc<Qwen4Tokenizer>,
        vision_enabled: bool,
        mtp_enabled: bool,
        mtp_steps: usize,
        ssd_engram_enabled: bool,
        max_seq_len: usize,
        max_image_pixels: u64,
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
        job_tx: mpsc::Sender<GpuJob>,
        next_req_id: AtomicU64,
    }

    #[derive(Serialize)]
    struct HealthPayload<'a> {
        status: &'static str,
        model: &'a str,
        vision: bool,
        mtp: bool,
        mtp_steps: usize,
        ssd_engram: bool,
        max_seq_len: usize,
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

    struct HttpRequest {
        method: String,
        path: String,
        body: Vec<u8>,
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

    pub async fn run() -> Result<()> {
        tracing_subscriber::fmt()
            .with_env_filter(
                tracing_subscriber::EnvFilter::try_from_default_env()
                    .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
            )
            .init();

        let raw_args: Vec<String> = std::env::args().skip(1).collect();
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
            precision: cli.precision.clone(),
            load_mode: cli.load_mode.clone(),
            enable_mtp: cli.enable_mtp,
            mtp_steps: cli.mtp_steps,
            enable_ssd_engram: cli.enable_ssd_engram,
            enable_vision: cli.enable_vision,
            max_seq_len: cli.max_seq_len,
            max_image_pixels: cli.max_image_pixels,
        };

        let (job_tx, job_rx) = mpsc::channel::<GpuJob>(64);
        let (ready_tx, ready_rx) = oneshot::channel::<Result<WorkerReady>>();

        let worker_handle = std::thread::Builder::new()
            .name("qwen4-gpu-worker".to_string())
            .spawn(move || run_gpu_worker(engine_cfg, ready_tx, job_rx))
            .context("spawn dedicated GPU worker thread")?;

        let ready = ready_rx
            .await
            .map_err(|_| anyhow!("GPU worker thread exited during startup"))??;

        let state = Arc::new(AppState {
            served_model_name: cli.served_model_name.clone(),
            tokenizer: ready.tokenizer,
            vision_enabled: ready.vision_enabled,
            mtp_enabled: ready.mtp_enabled,
            mtp_steps: ready.mtp_steps,
            ssd_engram_enabled: ready.ssd_engram_enabled,
            max_seq_len: ready.max_seq_len,
            max_image_pixels: ready.max_image_pixels,
            job_tx,
            next_req_id: AtomicU64::new(1),
        });

        let listener = TcpListener::bind(bind_addr)
            .await
            .with_context(|| format!("bind TCP listener on {bind_addr}"))?;
        let local_addr = listener.local_addr()?;

        info!(
            bind = %local_addr,
            model = %state.served_model_name,
            vision = state.vision_enabled,
            mtp = state.mtp_enabled,
            mtp_steps = state.mtp_steps,
            ssd_engram = state.ssd_engram_enabled,
            max_seq_len = state.max_seq_len,
            "qwen4_live_server listening"
        );

        let shutdown = tokio::signal::ctrl_c();
        tokio::pin!(shutdown);

        loop {
            tokio::select! {
                _ = &mut shutdown => {
                    info!("received shutdown signal, stopping server");
                    break;
                }
                accepted = listener.accept() => {
                    let (stream, _peer) = accepted?;
                    let state_ref = Arc::clone(&state);
                    tokio::spawn(async move {
                        if let Err(err) = handle_connection(stream, state_ref).await {
                            warn!(error = %err, "HTTP connection error");
                        }
                    });
                }
            }
        }

        drop(state);
        let _ = worker_handle.join();
        Ok(())
    }

    fn run_gpu_worker(
        cfg: LiveEngineConfig,
        ready_tx: oneshot::Sender<Result<WorkerReady>>,
        mut job_rx: mpsc::Receiver<GpuJob>,
    ) {
        let mut engine = match LiveQwen4Engine::load(cfg) {
            Ok(e) => e,
            Err(err) => {
                let _ = ready_tx.send(Err(err));
                return;
            }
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
        };
        if ready_tx.send(Ok(ready)).is_err() {
            return;
        }

        while let Some(job) = job_rx.blocking_recv() {
            let tok = Arc::clone(engine.tokenizer());
            let mut utf8_dec = StreamingUtf8Decoder::new(tok);
            let mut stop_filter = StopSequenceFilter::new(job.stop_sequences);
            let mut parser =
                Qwen4ResponseStreamParser::new(job.thinking_prefilled_open).with_tools(&job.tools);
            let mut saw_tool_calls = false;

            let gen_res = engine.generate_stream(&job.input, |tok_id| {
                if job.event_tx.is_closed() {
                    return false;
                }
                let text = utf8_dec.push_token(tok_id);
                if text.is_empty() {
                    return true;
                }
                let (safe_text, hit_stop) = stop_filter.push(&text);
                if !safe_text.is_empty() {
                    let parsed = parser.push_text(&safe_text);
                    if !parsed.tool_calls.is_empty() {
                        saw_tool_calls = true;
                    }
                    if !parsed.is_empty()
                        && job.event_tx.send(StreamEvent::Delta(parsed)).is_err()
                    {
                        return false;
                    }
                }
                !hit_stop
            });

            match gen_res {
                Ok(summary) => {
                    let utf8_tail = utf8_dec.finish();
                    let (safe_tail, _) = stop_filter.push(&utf8_tail);
                    let rem = stop_filter.finish();

                    let mut flush_text = String::new();
                    flush_text.push_str(&safe_tail);
                    flush_text.push_str(&rem);

                    if !flush_text.is_empty() {
                        let parsed = parser.push_text(&flush_text);
                        if !parsed.tool_calls.is_empty() {
                            saw_tool_calls = true;
                        }
                        if !parsed.is_empty() {
                            let _ = job.event_tx.send(StreamEvent::Delta(parsed));
                        }
                    }

                    let tail = parser.finish();
                    if !tail.tool_calls.is_empty() {
                        saw_tool_calls = true;
                    }
                    if !tail.is_empty() {
                        let _ = job.event_tx.send(StreamEvent::Delta(tail));
                    }

                    let finish_reason = if saw_tool_calls {
                        "tool_calls"
                    } else if stop_filter.matched() {
                        "stop"
                    } else {
                        summary.finish_reason
                    };

                    info!(
                        prompt_tokens = summary.prompt_tokens,
                        completion_tokens = summary.completion_tokens,
                        finish_reason,
                        ttft_ms = format_args!("{:.1}", summary.ttft_ms),
                        decode_tps = format_args!("{:.1}", summary.decode_tps),
                        mtp_drafts = summary.mtp_drafts,
                        mtp_accepted = summary.mtp_accepted,
                        "completed generation"
                    );

                    let _ = job.event_tx.send(StreamEvent::Done {
                        finish_reason,
                        prompt_tokens: summary.prompt_tokens,
                        completion_tokens: summary.completion_tokens,
                        ttft_ms: summary.ttft_ms,
                        decode_tps: summary.decode_tps,
                    });
                }
                Err(err) => {
                    error!(error = %err, "GPU generation failed");
                    let _ = job.event_tx.send(StreamEvent::Error(err.to_string()));
                }
            }
        }
    }

    async fn handle_connection(mut stream: TcpStream, state: Arc<AppState>) -> std::io::Result<()> {
        let req = match read_http_request(&mut stream).await {
            Ok(Some(r)) => r,
            Ok(None) => return Ok(()),
            Err(err) => {
                write_error_json(&mut stream, err.status, err.reason, &err.message).await?;
                return Ok(());
            }
        };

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
            ("GET", "/health") => {
                let body = serde_json::to_string(&HealthPayload {
                    status: "ok",
                    model: &state.served_model_name,
                    vision: state.vision_enabled,
                    mtp: state.mtp_enabled,
                    mtp_steps: state.mtp_steps,
                    ssd_engram: state.ssd_engram_enabled,
                    max_seq_len: state.max_seq_len,
                })
                .expect("serialize health payload");
                write_json_response(&mut stream, 200, "OK", &body).await?;
            }
            ("GET", "/v1/models") => {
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
                handle_chat_completions(&mut stream, &state, &req.body).await?;
            }
            _ => {
                write_error_json(&mut stream, 404, "Not Found", "route not found").await?;
            }
        }
        Ok(())
    }

    async fn handle_chat_completions(
        stream: &mut TcpStream,
        state: &Arc<AppState>,
        body: &[u8],
    ) -> std::io::Result<()> {
        let req: OpenAiChatRequest = match serde_json::from_slice(body) {
            Ok(r) => r,
            Err(err) => {
                write_error_json(stream, 400, "Bad Request", &format!("invalid JSON: {err}"))
                    .await?;
                return Ok(());
            }
        };

        if req.messages.is_empty() {
            write_error_json(stream, 400, "Bad Request", "messages must not be empty").await?;
            return Ok(());
        }

        let model_name = req
            .model
            .clone()
            .unwrap_or_else(|| state.served_model_name.clone());
        let sampling = req.sampling_params();
        let max_tokens = req.effective_max_tokens();
        let include_usage = req
            .stream_options
            .as_ref()
            .is_some_and(|o| o.include_usage);
        let stop_sequences = req
            .stop
            .clone()
            .map(|s| s.into_vec())
            .unwrap_or_default();
        let active_tools: Vec<ToolDefinition> = if req.tools_disabled_by_choice() {
            Vec::new()
        } else {
            req.tools.clone().unwrap_or_default()
        };
        let encode_opts = ChatEncodeOptions {
            add_generation_prompt: true,
            enable_thinking: req.effective_enable_thinking(),
            reasoning_effort: req.effective_reasoning_effort(),
            preserve_thinking: req.effective_preserve_thinking(),
        };

        // Run chat template encoding, tokenization, image decoding, and preprocessing off the
        // Tokio reactor and off the GPU worker thread so GPU compute never stalls on I/O or CPU.
        let tok_ref = Arc::clone(&state.tokenizer);
        let vision_enabled = state.vision_enabled;
        let max_image_pixels = state.max_image_pixels;
        let max_seq_len = state.max_seq_len;
        let messages_for_prep = req.messages.clone();
        let tools_for_prep = active_tools.clone();

        let prepared = tokio::task::spawn_blocking(move || -> Result<(GenerateInput, ReasoningEffort)> {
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

            let mut preprocessed_images = Vec::with_capacity(encoded.images.len());
            for img in &encoded.images {
                let bytes = load_image_from_url(&img.url)
                    .with_context(|| format!("failed to load image URL {:?}", img.url))?;
                let pre = preprocess_image_bytes(&bytes, max_image_pixels)
                    .context("failed to preprocess image for Qwen3-VL")?;
                preprocessed_images.push(pre);
            }

            let mut tokens = encoded.to_tokens(&tok_ref);
            let grids: Vec<(usize, usize, usize)> =
                preprocessed_images.iter().map(|im| im.grid_thw).collect();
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
            let (pos_t, pos_h, pos_w) =
                compute_mrope_positions(&tokens, &grids, IMAGE_PAD_ID, 2);

            Ok((
                GenerateInput {
                    prompt_tokens: tokens,
                    pos_t,
                    pos_h,
                    pos_w,
                    images: preprocessed_images,
                    sampling,
                    max_tokens,
                },
                encoded.effective_effort,
            ))
        })
        .await;

        let (gen_input, effective_effort) = match prepared {
            Ok(Ok(pair)) => pair,
            Ok(Err(err)) => {
                write_error_json(stream, 400, "Bad Request", &err.to_string()).await?;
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

        let (event_tx, mut event_rx) = mpsc::unbounded_channel();
        let job = GpuJob {
            input: gen_input,
            thinking_prefilled_open: effective_effort != ReasoningEffort::Off,
            tools: active_tools,
            stop_sequences,
            event_tx,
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

        let req_num = state.next_req_id.fetch_add(1, Ordering::Relaxed);
        let completion_id = format!("chatcmpl-{req_num}");
        let created = unix_timestamp();

        if req.stream {
            let headers = format!(
                "HTTP/1.1 200 OK\r\n\
                 Content-Type: text/event-stream; charset=utf-8\r\n\
                 Cache-Control: no-cache\r\n\
                 Transfer-Encoding: chunked\r\n\
                 {CORS_HEADERS}\
                 Connection: close\r\n\r\n"
            );
            stream.write_all(headers.as_bytes()).await?;
            stream.flush().await?;

            // Initial role chunk.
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
            write_sse_chunked(stream, &role_chunk).await?;

            let mut next_tool_idx = 0usize;
            while let Some(ev) = event_rx.recv().await {
                match ev {
                    StreamEvent::Delta(parsed) => {
                        if !parsed.reasoning_content.is_empty() || !parsed.content.is_empty() {
                            let chunk = StreamChunkPayload {
                                id: completion_id.clone(),
                                object: "chat.completion.chunk",
                                created,
                                model: model_name.clone(),
                                choices: vec![StreamChoicePayload {
                                    index: 0,
                                    delta: StreamDeltaPayload {
                                        role: None,
                                        reasoning_content: (!parsed.reasoning_content.is_empty())
                                            .then_some(parsed.reasoning_content),
                                        content: (!parsed.content.is_empty())
                                            .then_some(parsed.content),
                                        tool_calls: None,
                                    },
                                    finish_reason: None,
                                }],
                                usage: None,
                            };
                            write_sse_chunked(stream, &chunk).await?;
                        }
                        for tc in parsed.tool_calls {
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
                                            id: tc.id,
                                            kind: "function",
                                            function: ToolCallFunctionPayload {
                                                name: tc.name,
                                                arguments: tc.arguments_json,
                                            },
                                        }]),
                                    },
                                    finish_reason: None,
                                }],
                                usage: None,
                            };
                            next_tool_idx += 1;
                            write_sse_chunked(stream, &tc_chunk).await?;
                        }
                    }
                    StreamEvent::Done {
                        finish_reason,
                        prompt_tokens,
                        completion_tokens,
                        ttft_ms,
                        decode_tps,
                    } => {
                        info!(
                            id = %completion_id,
                            stream = true,
                            prompt_tokens,
                            completion_tokens,
                            finish_reason,
                            ttft_ms = format_args!("{ttft_ms:.1}"),
                            decode_tps = format_args!("{decode_tps:.1}"),
                            "served streaming chat completion"
                        );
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
                        write_sse_chunked(stream, &finish_chunk).await?;

                        if include_usage {
                            let usage_chunk = StreamChunkPayload {
                                id: completion_id.clone(),
                                object: "chat.completion.chunk",
                                created,
                                model: model_name.clone(),
                                choices: Vec::new(),
                                usage: Some(UsagePayload {
                                    prompt_tokens,
                                    completion_tokens,
                                    total_tokens: prompt_tokens + completion_tokens,
                                }),
                            };
                            write_sse_chunked(stream, &usage_chunk).await?;
                        }
                        write_http_chunk(stream, b"data: [DONE]\n\n").await?;
                        stream.write_all(b"0\r\n\r\n").await?;
                        stream.flush().await?;
                        return Ok(());
                    }
                    StreamEvent::Error(err_msg) => {
                        let err_sse = format!(
                            "data: {}\n\ndata: [DONE]\n\n",
                            serde_json::json!({ "error": { "message": err_msg } })
                        );
                        write_http_chunk(stream, err_sse.as_bytes()).await?;
                        stream.write_all(b"0\r\n\r\n").await?;
                        stream.flush().await?;
                        return Ok(());
                    }
                }
            }

            // Channel closed unexpectedly before Done.
            write_http_chunk(stream, b"data: [DONE]\n\n").await?;
            stream.write_all(b"0\r\n\r\n").await?;
            stream.flush().await?;
        } else {
            let mut reasoning = String::new();
            let mut content = String::new();
            let mut tool_calls: Vec<ToolCallPayload> = Vec::new();
            let mut finish_reason = "stop";
            let mut prompt_tokens = 0usize;
            let mut completion_tokens = 0usize;

            while let Some(ev) = event_rx.recv().await {
                match ev {
                    StreamEvent::Delta(parsed) => {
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
                    }
                    StreamEvent::Done {
                        finish_reason: fr,
                        prompt_tokens: pt,
                        completion_tokens: ct,
                        ttft_ms,
                        decode_tps,
                    } => {
                        info!(
                            id = %completion_id,
                            stream = false,
                            prompt_tokens = pt,
                            completion_tokens = ct,
                            finish_reason = fr,
                            ttft_ms = format_args!("{ttft_ms:.1}"),
                            decode_tps = format_args!("{decode_tps:.1}"),
                            "served chat completion"
                        );
                        finish_reason = fr;
                        prompt_tokens = pt;
                        completion_tokens = ct;
                        break;
                    }
                    StreamEvent::Error(err_msg) => {
                        write_error_json(stream, 500, "Internal Server Error", &err_msg).await?;
                        return Ok(());
                    }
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
                usage: UsagePayload {
                    prompt_tokens,
                    completion_tokens,
                    total_tokens: prompt_tokens + completion_tokens,
                },
            };
            let payload = serde_json::to_string(&resp).expect("serialize chat completion");
            write_json_response(stream, 200, "OK", &payload).await?;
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
        let prefix = format!("{:x}\r\n", data.len());
        stream.write_all(prefix.as_bytes()).await?;
        stream.write_all(data).await?;
        stream.write_all(b"\r\n").await?;
        stream.flush().await
    }

    async fn write_sse_chunked(
        stream: &mut TcpStream,
        chunk: &StreamChunkPayload,
    ) -> std::io::Result<()> {
        let json = serde_json::to_string(chunk).expect("serialize sse chunk");
        let mut frame = Vec::with_capacity(json.len() + 8);
        frame.extend_from_slice(b"data: ");
        frame.extend_from_slice(json.as_bytes());
        frame.extend_from_slice(b"\n\n");
        write_http_chunk(stream, &frame).await
    }

    async fn write_error_json(
        stream: &mut TcpStream,
        status: u16,
        reason: &str,
        message: &str,
    ) -> std::io::Result<()> {
        let body = serde_json::json!({
            "error": {
                "message": message,
                "type": "invalid_request_error",
            }
        })
        .to_string();
        write_json_response(stream, status, reason, &body).await
    }

    async fn write_json_response(
        stream: &mut TcpStream,
        status: u16,
        reason: &str,
        body: &str,
    ) -> std::io::Result<()> {
        let header = format!(
            "HTTP/1.1 {status} {reason}\r\n\
             Content-Type: application/json\r\n\
             Content-Length: {}\r\n\
             {CORS_HEADERS}\
             Connection: close\r\n\r\n",
            body.len()
        );
        stream.write_all(header.as_bytes()).await?;
        stream.write_all(body.as_bytes()).await?;
        stream.flush().await
    }

    async fn read_http_request(
        stream: &mut TcpStream,
    ) -> std::result::Result<Option<HttpRequest>, HttpParseError> {
        let mut buf = Vec::with_capacity(4096);
        let mut tmp = [0u8; 8192];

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

        let mut headers: HashMap<String, String> = HashMap::new();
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

        let body_start = header_end + 4;
        let body = if is_chunked {
            read_chunked_body(stream, buf[body_start..].to_vec()).await?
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
            body.truncate(content_length);
            body
        };

        Ok(Some(HttpRequest { method, path, body }))
    }

    async fn read_chunked_body(
        stream: &mut TcpStream,
        mut raw: Vec<u8>,
    ) -> std::result::Result<Vec<u8>, HttpParseError> {
        let mut decoded = Vec::new();
        let mut cursor = 0usize;
        let mut tmp = [0u8; 8192];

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
}

#[cfg(test)]
mod tests {
    use crate::protocol::{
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
        assert!(req.tools_disabled_by_choice());
        assert!(req.stream);
        assert!(req.stream_options.as_ref().is_some_and(|o| o.include_usage));
        assert_eq!(req.effective_max_tokens(), 256);
        assert_eq!(req.effective_enable_thinking(), Some(false));
        assert_eq!(req.effective_reasoning_effort().as_deref(), Some("off"));
        assert!(!req.effective_preserve_thinking());
        let sp = req.sampling_params();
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
                        id: "call_0".to_string(),
                        kind: "function",
                        function: ToolCallFunctionPayload {
                            name: "ping".to_string(),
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
}
