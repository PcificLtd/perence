use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use base64::Engine;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha1::{Digest, Sha1};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::mpsc as tokio_mpsc;
use tracing::{info, warn};

use crate::PRO6000_TOTAL_VRAM_BYTES;
use crate::cpu_ref::{MiniNemoChonkModel, MiniNemoChonkSpec};
use crate::cuda_backend::cuda_enabled;
use crate::live_gpu_ffi::{
    LiveBatchWorker, LiveGpuEngine, LiveJobEvent, LiveJobRequest, LiveSamplingParams,
    MistralStreamChunk, MistralV15OutputParser, PrefixCacheMode, StopStringFilter,
    Utf8StreamDecoder, VisionEncoderClient, VisionImageSpan, extract_openai_image_urls,
    extract_openai_text_content, render_multimodal_tokens_mistral_v15,
    render_openai_messages_mistral_v15, rolling_tenant_prefix_hashes_64_vision_with_end,
};
use crate::long_context_watchdog::{Pro6000ShmPublisher, ShmSnapshot};
use crate::model_config::{
    EOS_TOKEN_ID, INST_START_TOKEN_ID, KvCacheDType, MISTRAL_RECOMMENDED_MIN_P,
    MISTRAL_RECOMMENDED_TEMPERATURE, MISTRAL_RECOMMENDED_TOP_P, ReasoningEffort,
};
use crate::ncbin_loader::TekkenTokenizer;
use crate::prompt_cache::{PromptCacheConfig, PromptPrefixCache};
use crate::scheduler::{
    AdmissionRequest, LanePriority, Pro6000Scheduler, SchedulerConfig, WsPrefillSession,
};
use crate::vram_planner::{
    ContextPreset, Pro6000VramRequest, compute_pro6000_roofline, plan_pro6000_vram,
};
use crate::ws_wire::{
    OpenCodeWsMessage, OpenCodeWsPrefillHandler, WsClientCommand, WsOpcode, decode_client_frame,
    encode_server_frame, encode_server_text_frame, handle_ws_command,
};

const WS_GUID: &str = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";
const MAX_HTTP_BODY_BYTES: usize = 64 * 1024 * 1024;
const MAX_WS_MESSAGE_BYTES: usize = 64 * 1024 * 1024;
static REQ_SEQ: AtomicU64 = AtomicU64::new(1);

fn default_request_seed() -> u64 {
    let n = REQ_SEQ.fetch_add(1, Ordering::Relaxed);
    let ns = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos() as u64);
    (ns ^ n.wrapping_mul(0x9e37_79b9_7f4a_7c15)).wrapping_mul(0xbf58_476d_1ce4_e5b9)
}

fn next_id(prefix: &str) -> String {
    let n = REQ_SEQ.fetch_add(1, Ordering::Relaxed);
    let ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_millis());
    format!("{prefix}-pro6000-{ms}-{n}")
}

struct CancelGuard(Arc<AtomicBool>);
impl Drop for CancelGuard {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

enum LiveRecvOutcome {
    Event(Option<LiveJobEvent>),
    Disconnected,
}

async fn recv_live_event_or_disconnect(
    socket: &mut TcpStream,
    rx: &mut tokio_mpsc::UnboundedReceiver<LiveJobEvent>,
    watch_disconnect: &mut bool,
) -> LiveRecvOutcome {
    loop {
        if !*watch_disconnect {
            return LiveRecvOutcome::Event(rx.recv().await);
        }
        let mut peek_buf = [0u8; 1];
        tokio::select! {
            biased;
            ev = rx.recv() => return LiveRecvOutcome::Event(ev),
            res = socket.peek(&mut peek_buf) => match res {
                Ok(0) => return LiveRecvOutcome::Disconnected,
                Ok(_) => {
                    *watch_disconnect = false;
                    return LiveRecvOutcome::Event(rx.recv().await);
                }
                Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(_) => return LiveRecvOutcome::Disconnected,
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct ServerConfig {
    pub host: String,
    pub port: u16,
    pub model_alias: String,
    pub ncbin_path: Option<String>,
    pub tekken_path: Option<String>,
    pub shm_path: Option<String>,
    pub context_preset: ContextPreset,
    pub max_concurrent_slots: usize,
    pub enable_mtp: bool,
    pub kv_dtype: KvCacheDType,
    pub prefix_cache_mode: PrefixCacheMode,
}

impl ServerConfig {
    pub fn pro6000_default() -> Self {
        Self {
            host: "0.0.0.0".to_string(),
            port: 8000,
            model_alias: "NemoChonk-Nano-5-NVFP4".to_string(),
            ncbin_path: None,
            tekken_path: None,
            shm_path: Some("/dev/shm/perence_telemetry.shm".to_string()),
            context_preset: ContextPreset::Ctx1M,
            max_concurrent_slots: 64,
            enable_mtp: true,
            kv_dtype: KvCacheDType::Fp8E4M3,
            prefix_cache_mode: PrefixCacheMode::Gpu,
        }
    }

    pub fn tiny_test() -> Self {
        Self {
            host: "127.0.0.1".to_string(),
            port: 0,
            model_alias: "NemoChonk-Nano-5-NVFP4".to_string(),
            ncbin_path: None,
            tekken_path: None,
            shm_path: None,
            context_preset: ContextPreset::Ctx128K,
            max_concurrent_slots: 16,
            enable_mtp: true,
            kv_dtype: KvCacheDType::Fp8E4M3,
            prefix_cache_mode: PrefixCacheMode::Gpu,
        }
    }
}

#[derive(Debug, Deserialize)]
struct StreamOptions {
    #[serde(default)]
    include_usage: bool,
}

#[derive(Debug, Deserialize)]
struct ChatRequest {
    model: Option<String>,
    messages: Vec<Value>,
    tools: Option<Vec<Value>>,
    max_tokens: Option<usize>,
    max_completion_tokens: Option<usize>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    min_p: Option<f32>,
    seed: Option<u64>,
    reasoning_effort: Option<String>,
    stream: Option<bool>,
    stream_options: Option<StreamOptions>,
    stop: Option<Value>,
    response_format: Option<Value>,
}

#[derive(Debug, Deserialize)]
struct TextCompletionRequest {
    model: Option<String>,
    prompt: Value,
    max_tokens: Option<usize>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    min_p: Option<f32>,
    seed: Option<u64>,
    stream: Option<bool>,
    stop: Option<Value>,
    store: Option<bool>,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ResolvedSamplingConfig {
    pub temperature: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub seed: u64,
    pub reasoning_effort: ReasoningEffort,
}

impl ResolvedSamplingConfig {
    pub fn mistral_default() -> Self {
        Self {
            temperature: MISTRAL_RECOMMENDED_TEMPERATURE,
            top_p: MISTRAL_RECOMMENDED_TOP_P,
            min_p: MISTRAL_RECOMMENDED_MIN_P,
            seed: 42,
            reasoning_effort: ReasoningEffort::High,
        }
    }
}

#[derive(Debug, Serialize)]
struct HealthResponse<'a> {
    status: &'a str,
    model: &'a str,
    arch: &'a str,
    cuda_compiled: bool,
    live_gpu_loaded: bool,
    vision_loaded: bool,
    mtp_enabled: bool,
    max_context: usize,
    max_seq_len: usize,
    max_concurrent_slots: usize,
    prefix_cache_mode: &'a str,
}

struct ResponseHistoryStore {
    entries: std::collections::HashMap<(String, String), Vec<Value>>,
    order: std::collections::VecDeque<(String, String)>,
}

impl ResponseHistoryStore {
    fn new() -> Self {
        Self {
            entries: std::collections::HashMap::new(),
            order: std::collections::VecDeque::new(),
        }
    }

    fn get(&self, tenant_id: &str, response_id: &str) -> Option<Vec<Value>> {
        self.entries
            .get(&(tenant_id.to_string(), response_id.to_string()))
            .cloned()
    }

    fn insert(&mut self, tenant_id: &str, response_id: String, msgs: Vec<Value>) {
        let key = (tenant_id.to_string(), response_id);
        if !self.entries.contains_key(&key) {
            while self.order.len() >= 256 {
                if let Some(old) = self.order.pop_front() {
                    self.entries.remove(&old);
                }
            }
            self.order.push_back(key.clone());
        }
        self.entries.insert(key, msgs);
    }
}

struct LiveRuntime {
    worker: Arc<LiveBatchWorker>,
    tokenizer: Arc<TekkenTokenizer>,
    vision: Option<Arc<VisionEncoderClient>>,
    response_history: std::sync::Mutex<ResponseHistoryStore>,
}

fn validate_sampling_params(temperature: f32, top_p: f32, min_p: f32) -> Result<(), &'static str> {
    if !temperature.is_finite() || !(0.0..=5.0).contains(&temperature) {
        return Err("temperature must be a finite number in [0.0, 5.0]");
    }
    if !top_p.is_finite() || !(1e-4..=1.0).contains(&top_p) {
        return Err("top_p must be a finite number in (0.0, 1.0]");
    }
    if !min_p.is_finite() || !(0.0..=1.0).contains(&min_p) {
        return Err("min_p must be a finite number in [0.0, 1.0]");
    }
    Ok(())
}

#[derive(Debug, Clone, Default)]
struct ParsedHeaders {
    method: String,
    path: String,
    content_len: usize,
    ws_key: Option<String>,
    ws_protocol: Option<String>,
    is_chunked: bool,
    expect_continue: bool,
    tenant_id: String,
    zdr: bool,
}

pub fn compute_websocket_accept(sec_key: &str) -> String {
    let mut hasher = Sha1::new();
    hasher.update(sec_key.trim().as_bytes());
    hasher.update(WS_GUID.as_bytes());
    let digest = hasher.finalize();
    base64::engine::general_purpose::STANDARD.encode(digest)
}

fn json_http_response(status: &str, body: &str) -> String {
    format!(
        "HTTP/1.1 {status}\r\n\
         Content-Type: application/json\r\n\
         Access-Control-Allow-Origin: *\r\n\
         Access-Control-Allow-Headers: *\r\n\
         Access-Control-Allow-Methods: GET, POST, DELETE, OPTIONS\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\r\n{body}",
        body.len()
    )
}

fn parse_stop_strings(val: Option<&Value>) -> Vec<String> {
    match val {
        Some(Value::String(s)) if !s.is_empty() => vec![s.clone()],
        Some(Value::Array(arr)) => arr
            .iter()
            .filter_map(|v| v.as_str().filter(|s| !s.is_empty()).map(ToString::to_string))
            .collect(),
        _ => Vec::new(),
    }
}

fn inject_response_format_instruction(messages: &mut Vec<Value>, response_format: Option<&Value>) {
    let Some(rf) = response_format else {
        return;
    };
    let rf_type = rf.get("type").and_then(|t| t.as_str()).unwrap_or("");
    let instr = if rf_type == "json_schema" {
        let schema_val = rf
            .get("json_schema")
            .and_then(|js| js.get("schema"))
            .unwrap_or(rf);
        let schema_str = serde_json::to_string(schema_val).unwrap_or_default();
        format!(
            "Output ONLY one valid raw JSON object matching this JSON Schema. No thinking, no markdown code fences, no extra prose: {schema_str}"
        )
    } else if rf_type == "json_object" {
        "Output ONLY one valid raw JSON object. No thinking, no markdown code fences, no extra prose."
            .to_string()
    } else {
        return;
    };
    messages.push(json!({ "role": "user", "content": instr }));
}

fn lookup_and_cache_prompt_prefix(cache: &mut PromptPrefixCache, tokens: &[u32]) -> (usize, f64) {
    let outcome = cache.prefill_prefix_only(tokens);
    (outcome.reused_tokens, outcome.restore_ms)
}

fn parse_http_headers(raw_head: &str) -> ParsedHeaders {
    let mut out = ParsedHeaders::default();
    let mut lines = raw_head.lines();
    let req_line = lines.next().unwrap_or("");
    let mut parts = req_line.split_whitespace();
    out.method = parts.next().unwrap_or("").to_string();
    let full_path = parts.next().unwrap_or("/");
    out.path = full_path.split('?').next().unwrap_or("/").to_string();

    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            let kt = k.trim();
            let vt = v.trim();
            if kt.eq_ignore_ascii_case("Content-Length") {
                out.content_len = vt.parse().unwrap_or(0);
            } else if kt.eq_ignore_ascii_case("Sec-WebSocket-Key") {
                out.ws_key = Some(vt.to_string());
            } else if kt.eq_ignore_ascii_case("Sec-WebSocket-Protocol") {
                let first = vt.split(',').next().unwrap_or("").trim();
                if !first.is_empty() {
                    out.ws_protocol = Some(first.to_string());
                }
            } else if kt.eq_ignore_ascii_case("Transfer-Encoding")
                && vt.to_ascii_lowercase().contains("chunked")
            {
                out.is_chunked = true;
            } else if kt.eq_ignore_ascii_case("Expect")
                && vt.to_ascii_lowercase().contains("100-continue")
            {
                out.expect_continue = true;
            } else if kt.eq_ignore_ascii_case("x-perence-tenant-id") {
                out.tenant_id = vt.to_string();
            } else if kt.eq_ignore_ascii_case("x-perence-zdr") {
                out.zdr = vt.eq_ignore_ascii_case("true") || vt == "1";
            }
        }
    }
    out
}

fn try_decode_complete_chunked(raw: &[u8]) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    loop {
        let rel_end = raw[pos..].windows(2).position(|w| w == b"\r\n")?;
        let sz_str = std::str::from_utf8(&raw[pos..pos + rel_end]).ok()?;
        let sz = usize::from_str_radix(sz_str.split(';').next().unwrap_or("").trim(), 16).ok()?;
        pos += rel_end + 2;
        if sz == 0 {

            if raw[pos..].starts_with(b"\r\n")
                || raw[pos..].windows(4).any(|w| w == b"\r\n\r\n")
            {
                return Some(out);
            }
            return None;
        }
        if pos + sz + 2 > raw.len() {
            return None;
        }
        out.extend_from_slice(&raw[pos..pos + sz]);
        pos += sz + 2;
    }
}

enum HttpReadOutcome {
    Empty,
    TooLarge,
    Ok { head: ParsedHeaders, body: String },
}

async fn read_full_http_request(socket: &mut TcpStream) -> anyhow::Result<HttpReadOutcome> {
    let mut buf = Vec::with_capacity(8192);
    let mut tmp = [0u8; 16384];
    let mut header_end: Option<usize> = None;
    let mut parsed = ParsedHeaders::default();

    loop {
        let n = socket.read(&mut tmp).await?;
        if n == 0 {
            if buf.is_empty() {
                return Ok(HttpReadOutcome::Empty);
            }
            break;
        }
        buf.extend_from_slice(&tmp[..n]);
        if header_end.is_none()
            && let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n")
        {
            header_end = Some(pos + 4);
            let head_str = String::from_utf8_lossy(&buf[..pos]);
            parsed = parse_http_headers(&head_str);
            if parsed.content_len > MAX_HTTP_BODY_BYTES {
                return Ok(HttpReadOutcome::TooLarge);
            }
            if parsed.expect_continue {
                let _ = socket.write_all(b"HTTP/1.1 100 Continue\r\n\r\n").await;
            }
        }
        if let Some(h_end) = header_end {
            let body_bytes = &buf[h_end..];
            if body_bytes.len() > MAX_HTTP_BODY_BYTES {
                return Ok(HttpReadOutcome::TooLarge);
            }
            if parsed.is_chunked {
                if let Some(decoded) = try_decode_complete_chunked(body_bytes) {
                    if decoded.len() > MAX_HTTP_BODY_BYTES {
                        return Ok(HttpReadOutcome::TooLarge);
                    }
                    return Ok(HttpReadOutcome::Ok {
                        head: parsed,
                        body: String::from_utf8_lossy(&decoded).into_owned(),
                    });
                }
            } else if body_bytes.len() >= parsed.content_len {
                let slice = &body_bytes[..parsed.content_len];
                return Ok(HttpReadOutcome::Ok {
                    head: parsed,
                    body: String::from_utf8_lossy(slice).into_owned(),
                });
            }
        } else if buf.len() > 128 * 1024 {
            return Ok(HttpReadOutcome::TooLarge);
        }
    }

    if let Some(h_end) = header_end {
        let body = String::from_utf8_lossy(&buf[h_end..]).into_owned();
        Ok(HttpReadOutcome::Ok { head: parsed, body })
    } else {
        Ok(HttpReadOutcome::Empty)
    }
}

#[derive(Default)]
struct WsFrameAssembler {
    buf: Vec<u8>,
    frag_opcode: Option<WsOpcode>,
    frag_payload: Vec<u8>,
}

struct AssembledWsFrame {
    opcode: WsOpcode,
    payload: Vec<u8>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WsAssembleError {
    ProtocolError,
    MessageTooLarge,
}

impl WsFrameAssembler {
    fn push_bytes(&mut self, data: &[u8]) {
        self.buf.extend_from_slice(data);
    }

    fn next_frame(&mut self) -> Result<Option<AssembledWsFrame>, WsAssembleError> {
        loop {
            if self.buf.len() > MAX_WS_MESSAGE_BYTES + 16 {
                return Err(WsAssembleError::MessageTooLarge);
            }
            let (frame, consumed) = match decode_client_frame(&self.buf) {
                Ok(ok) => ok,
                Err(err) => {
                    let msg = err.to_string();
                    if msg.contains("incomplete") {
                        return Ok(None);
                    }
                    if msg.contains("exceeds maximum") {
                        return Err(WsAssembleError::MessageTooLarge);
                    }
                    return Err(WsAssembleError::ProtocolError);
                }
            };
            self.buf.drain(..consumed);
            match frame.opcode {
                WsOpcode::Ping | WsOpcode::Pong | WsOpcode::Close => {
                    return Ok(Some(AssembledWsFrame {
                        opcode: frame.opcode,
                        payload: frame.payload,
                    }));
                }
                WsOpcode::Text | WsOpcode::Binary => {
                    if frame.fin {
                        return Ok(Some(AssembledWsFrame {
                            opcode: frame.opcode,
                            payload: frame.payload,
                        }));
                    }
                    if self.frag_opcode.is_some() {
                        return Err(WsAssembleError::ProtocolError);
                    }
                    self.frag_opcode = Some(frame.opcode);
                    self.frag_payload = frame.payload;
                }
                WsOpcode::Continuation => {
                    if self.frag_opcode.is_none() {
                        return Err(WsAssembleError::ProtocolError);
                    }
                    if self.frag_payload.len().saturating_add(frame.payload.len()) > MAX_WS_MESSAGE_BYTES {
                        return Err(WsAssembleError::MessageTooLarge);
                    }
                    self.frag_payload.extend_from_slice(&frame.payload);
                    if frame.fin {
                        let op = self.frag_opcode.take().unwrap_or(WsOpcode::Text);
                        let payload = std::mem::take(&mut self.frag_payload);
                        return Ok(Some(AssembledWsFrame { opcode: op, payload }));
                    }
                }
            }
        }
    }
}

fn encode_ws_close_code(code: u16) -> Vec<u8> {
    encode_server_frame(WsOpcode::Close, &code.to_be_bytes())
}

pub async fn build_router_and_handle_http(
    cfg: &ServerConfig,
    raw_request: &str,
) -> anyhow::Result<String> {
    let scheduler = Arc::new(Mutex::new(Pro6000Scheduler::new(
        SchedulerConfig::default_pro6000(),
    )));
    let prompt_cache = Arc::new(Mutex::new(PromptPrefixCache::new(
        PromptCacheConfig::pro6000_default(),
    )));
    let ref_model = Arc::new(MiniNemoChonkModel::new_deterministic(
        MiniNemoChonkSpec::tiny_test(),
        42,
    ));
    let (head_raw, body) = raw_request
        .split_once("\r\n\r\n")
        .unwrap_or((raw_request, ""));
    let head = parse_http_headers(head_raw);
    handle_http_request(cfg, &scheduler, &prompt_cache, &ref_model, None, &head, body)
}

fn handle_http_request(
    cfg: &ServerConfig,
    scheduler: &Arc<Mutex<Pro6000Scheduler>>,
    prompt_cache: &Arc<Mutex<PromptPrefixCache>>,
    ref_model: &Arc<MiniNemoChonkModel>,
    live: Option<&Arc<LiveRuntime>>,
    head: &ParsedHeaders,
    body: &str,
) -> anyhow::Result<String> {
    match (head.method.as_str(), head.path.as_str()) {
        ("OPTIONS", _) => Ok(json_http_response("200 OK", "{}")),
        ("GET", "/ping") => Ok(json_http_response("200 OK", r#"{"status":"ok"}"#)),
        ("GET", "/health") => {
            let max_ctx = cfg.context_preset.tokens();
            let poisoned = live.is_some_and(|l| l.worker.engine().is_poisoned());
            let payload = serde_json::to_string(&HealthResponse {
                status: if poisoned { "error" } else { "ok" },
                model: &cfg.model_alias,
                arch: "sm_120a",
                cuda_compiled: cuda_enabled(),
                live_gpu_loaded: live.is_some() && !poisoned,
                vision_loaded: live.is_some_and(|l| l.vision.is_some()),
                mtp_enabled: cfg.enable_mtp,
                max_context: max_ctx,
                max_seq_len: max_ctx,
                max_concurrent_slots: cfg.max_concurrent_slots,
                prefix_cache_mode: cfg.prefix_cache_mode.as_str(),
            })?;
            let status = if poisoned {
                "503 Service Unavailable"
            } else {
                "200 OK"
            };
            Ok(json_http_response(status, &payload))
        }
        ("GET", "/v1/models") => {
            let payload = json!({
                "object": "list",
                "data": [
                    {
                        "id": cfg.model_alias,
                        "object": "model",
                        "owned_by": "perence",
                        "max_model_len": cfg.context_preset.tokens(),
                    }
                ]
            })
            .to_string();
            Ok(json_http_response("200 OK", &payload))
        }
        ("GET", "/metrics") => {
            let mut metrics = scheduler.lock().expect("scheduler lock").metrics();
            let live_scheduler_metrics = live.map(|l| l.worker.scheduler_snapshot());
            if let Some(ls) = live_scheduler_metrics {
                metrics.active_slots = ls.active_slots;
                metrics.waiting_interactive = ls.waiting_interactive;
                metrics.total_admitted = ls.total_admitted;
                metrics.total_completed = ls.total_completed;
                metrics.total_cancelled = ls.total_cancelled;
            }
            let vram = plan_pro6000_vram(Pro6000VramRequest {
                total_vram_bytes: PRO6000_TOTAL_VRAM_BYTES,
                model_weights_bytes: 54 * 1024 * 1024 * 1024,
                max_seq_len: cfg.context_preset.tokens(),
                max_concurrent_slots: cfg.max_concurrent_slots,
                kv_dtype: cfg.kv_dtype,
                enable_mtp: cfg.enable_mtp,
                enable_vision: true,
            })?;
            let roofline = compute_pro6000_roofline(0.80, 2.4);
            let gpu_stats = live.map(|l| l.worker.engine().stats());
            let payload = json!({
                "scheduler": metrics,
                "live_scheduler_metrics": live_scheduler_metrics,
                "vram_plan": vram,
                "roofline": roofline,
                "gpu_stats": gpu_stats,
                "prefix_cache_mode": cfg.prefix_cache_mode.as_str(),
                "cuda_compiled": cuda_enabled(),
            })
            .to_string();
            Ok(json_http_response("200 OK", &payload))
        }
        ("DELETE", p) if p.starts_with("/v1/cache/run/") => {
            if let Some(l) = live {
                l.worker.clear_prefix_cache();
            }
            {
                let mut pc = prompt_cache.lock().expect("prompt cache lock");
                *pc = PromptPrefixCache::new(PromptCacheConfig::pro6000_default());
            }
            let payload = json!({
                "status": "cleared",
                "run_id": p.trim_start_matches("/v1/cache/run/"),
                "tenant_id": head.tenant_id,
            })
            .to_string();
            Ok(json_http_response("200 OK", &payload))
        }
        ("GET", "/v1/responses" | "/v1/realtime" | "/v1/ws" | "/v1/ws/prefill" | "/v1/ws/session") => {
            if let Some(ref key) = head.ws_key {
                let accept = compute_websocket_accept(key);
                let proto_hdr = head
                    .ws_protocol
                    .as_deref()
                    .map(|p| format!("Sec-WebSocket-Protocol: {p}\r\n"))
                    .unwrap_or_default();
                Ok(format!(
                    "HTTP/1.1 101 Switching Protocols\r\n\
                     Upgrade: websocket\r\n\
                     Connection: Upgrade\r\n\
                     Sec-WebSocket-Accept: {accept}\r\n\
                     {proto_hdr}\r\n"
                ))
            } else {
                Ok(json_http_response(
                    "400 Bad Request",
                    r#"{"error":"missing Sec-WebSocket-Key"}"#,
                ))
            }
        }
        ("POST", "/v1/chat/completions") => {
            let t_req = Instant::now();
            let mut req: ChatRequest = serde_json::from_str(body)?;
            inject_response_format_instruction(&mut req.messages, req.response_format.as_ref());
            let sampling = ResolvedSamplingConfig {
                temperature: req.temperature.unwrap_or(MISTRAL_RECOMMENDED_TEMPERATURE),
                top_p: req.top_p.unwrap_or(MISTRAL_RECOMMENDED_TOP_P),
                min_p: req.min_p.unwrap_or(MISTRAL_RECOMMENDED_MIN_P),
                seed: req.seed.unwrap_or(42),
                reasoning_effort: req
                    .reasoning_effort
                    .as_deref()
                    .and_then(ReasoningEffort::parse)
                    .unwrap_or(ReasoningEffort::High),
            };
            let effort = sampling.reasoning_effort;
            let max_tokens = req
                .max_completion_tokens
                .or(req.max_tokens)
                .unwrap_or(2048)
                .clamp(1, 32_768);
            let allow_cache = !head.zdr;
            let prompt_tokens: Vec<u32> = req
                .messages
                .iter()
                .flat_map(|m| {
                    let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("user");
                    let content = m
                        .get("content")
                        .map(extract_openai_text_content)
                        .unwrap_or_default();
                    role.bytes()
                        .chain(std::iter::once(b':'))
                        .chain(content.bytes())
                        .map(|b| (b as u32) % 60 + 2)
                        .collect::<Vec<u32>>()
                })
                .collect();
            let prompt_tokens = if prompt_tokens.is_empty() {
                vec![1u32, 3, 4]
            } else {
                prompt_tokens
            };

            let (cached_tokens, restore_ms) = if allow_cache {
                let mut pc = prompt_cache.lock().expect("prompt cache lock");
                lookup_and_cache_prompt_prefix(&mut pc, &prompt_tokens)
            } else {
                (0, 0.0)
            };

            {
                let mut guard = scheduler.lock().expect("scheduler lock");
                if let Ok(req_id) = guard.admit(AdmissionRequest {
                    prompt_tokens: prompt_tokens.clone(),
                    max_new_tokens: max_tokens,
                    priority: LanePriority::Interactive,
                    reasoning_effort: effort,
                }) {
                    let _ = guard.plan_next_step();
                    guard.cancel(req_id);
                }
            }

            let generated = if cfg.enable_mtp {
                ref_model
                    .generate_greedy_with_mtp(&prompt_tokens, max_tokens.min(32), 3)
                    .0
            } else {
                ref_model.generate_greedy_plain(&prompt_tokens, max_tokens.min(32))
            };
            let ttft_ms = t_req.elapsed().as_secs_f64() * 1000.0;

            let model_name = req.model.unwrap_or_else(|| cfg.model_alias.clone());
            let content = format!(
                "[pro6000-sm120a effort={effort:?} temp={:.2} min_p={:.3} tokens={}]",
                sampling.temperature,
                sampling.min_p,
                generated.len()
            );
            let telemetry_hdrs = format!(
                "Access-Control-Allow-Origin: *\r\n\
                 Access-Control-Expose-Headers: x-perence-ttft-ms, x-perence-cached-tokens, x-perence-prefix-reused, x-perence-state-restore-ms\r\n\
                 x-perence-ttft-ms: {ttft_ms:.2}\r\n\
                 x-perence-cached-tokens: {cached_tokens}\r\n\
                 x-perence-prefix-reused: {cached_tokens}\r\n\
                 x-perence-state-restore-ms: {restore_ms:.2}\r\n"
            );

            if req.stream.unwrap_or(false) {
                let chunk = json!({
                    "id": "chatcmpl-pro6000",
                    "object": "chat.completion.chunk",
                    "model": model_name,
                    "choices": [{
                        "index": 0,
                        "delta": { "role": "assistant", "content": content },
                        "finish_reason": "stop"
                    }]
                })
                .to_string();
                let include_usage = req.stream_options.as_ref().is_some_and(|s| s.include_usage);
                let usage_line = if include_usage {
                    let u = json!({
                        "id": "chatcmpl-pro6000",
                        "object": "chat.completion.chunk",
                        "model": model_name,
                        "choices": [],
                        "usage": {
                            "prompt_tokens": prompt_tokens.len(),
                            "completion_tokens": generated.len(),
                            "total_tokens": prompt_tokens.len() + generated.len(),
                            "prompt_tokens_details": { "cached_tokens": cached_tokens },
                            "completion_tokens_details": { "reasoning_tokens": 0 }
                        }
                    })
                    .to_string();
                    format!("data: {u}\n\n")
                } else {
                    String::new()
                };
                let sse = format!("data: {chunk}\n\n{usage_line}data: [DONE]\n\n");
                return Ok(format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n{telemetry_hdrs}Content-Length: {}\r\nConnection: close\r\n\r\n{sse}",
                    sse.len()
                ));
            }

            let payload = json!({
                "id": "chatcmpl-pro6000",
                "object": "chat.completion",
                "model": model_name,
                "choices": [{
                    "index": 0,
                    "message": { "role": "assistant", "content": content },
                    "finish_reason": "stop"
                }],
                "usage": {
                    "prompt_tokens": prompt_tokens.len(),
                    "completion_tokens": generated.len(),
                    "total_tokens": prompt_tokens.len() + generated.len(),
                    "prompt_tokens_details": { "cached_tokens": cached_tokens },
                    "completion_tokens_details": { "reasoning_tokens": 0 }
                }
            })
            .to_string();
            Ok(format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n{telemetry_hdrs}Content-Length: {}\r\nConnection: close\r\n\r\n{payload}",
                payload.len()
            ))
        }
        ("POST", "/v1/completions") => {
            let req: TextCompletionRequest = serde_json::from_str(body)?;
            let prompt_txt = match &req.prompt {
                Value::String(s) => s.clone(),
                Value::Array(a) => a
                    .first()
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string(),
                _ => String::new(),
            };
            let max_tokens = req.max_tokens.unwrap_or(64).clamp(1, 32_768);
            let model_name = req.model.unwrap_or_else(|| cfg.model_alias.clone());
            let payload = json!({
                "id": next_id("cmpl"),
                "object": "text_completion",
                "model": model_name,
                "choices": [{
                    "index": 0,
                    "text": format!("[pro6000-sm120a prompt_len={} max={}]", prompt_txt.len(), max_tokens),
                    "finish_reason": "stop"
                }],
                "usage": {
                    "prompt_tokens": prompt_txt.len().max(1),
                    "completion_tokens": 1,
                    "total_tokens": prompt_txt.len().max(1) + 1
                }
            })
            .to_string();
            Ok(json_http_response("200 OK", &payload))
        }
        _ => Ok(json_http_response(
            "404 Not Found",
            r#"{"error":"not found"}"#,
        )),
    }
}

async fn write_sse_chunk(socket: &mut TcpStream, data: &str) -> anyhow::Result<()> {
    let payload = format!("data: {data}\n\n");
    let frame = format!("{:x}\r\n{payload}\r\n", payload.len());
    socket.write_all(frame.as_bytes()).await?;
    Ok(())
}

async fn handle_live_gpu_chat(
    socket: &mut TcpStream,
    cfg: &ServerConfig,
    live: &Arc<LiveRuntime>,
    head: &ParsedHeaders,
    body: &str,
) -> anyhow::Result<()> {
    let t_req = Instant::now();
    let mut req: ChatRequest = match serde_json::from_str(body) {
        Ok(r) => r,
        Err(err) => {
            let resp = json_http_response(
                "400 Bad Request",
                &json!({"error": err.to_string()}).to_string(),
            );
            socket.write_all(resp.as_bytes()).await?;
            return Ok(());
        }
    };

    inject_response_format_instruction(&mut req.messages, req.response_format.as_ref());

    let effort = req
        .reasoning_effort
        .as_deref()
        .and_then(ReasoningEffort::parse)
        .unwrap_or(ReasoningEffort::High);
    let sampling = LiveSamplingParams {
        temperature: req.temperature.unwrap_or(MISTRAL_RECOMMENDED_TEMPERATURE),
        top_p: req.top_p.unwrap_or(MISTRAL_RECOMMENDED_TOP_P),
        min_p: req.min_p.unwrap_or(MISTRAL_RECOMMENDED_MIN_P),
        seed: req.seed.unwrap_or_else(default_request_seed),
    };
    if let Err(msg) = validate_sampling_params(sampling.temperature, sampling.top_p, sampling.min_p) {
        let resp = json_http_response(
            "400 Bad Request",
            &json!({"error": {"message": msg, "type": "invalid_request_error"}}).to_string(),
        );
        socket.write_all(resp.as_bytes()).await?;
        return Ok(());
    }
    let max_tokens = req
        .max_completion_tokens
        .or(req.max_tokens)
        .unwrap_or(4096)
        .clamp(1, 32_768);
    let stop_strings = parse_stop_strings(req.stop.as_ref());
    let stream = req.stream.unwrap_or(false);
    let include_usage = req
        .stream_options
        .as_ref()
        .is_some_and(|so| so.include_usage);
    let allow_cache = !head.zdr;
    let model_name = req.model.unwrap_or_else(|| cfg.model_alias.clone());

    let image_urls = extract_openai_image_urls(&req.messages);
    let (prompt_tokens, img_positions, img_embeds_bf16, precomputed_hashes) =
        if !image_urls.is_empty()
            && let Some(ref vis) = live.vision
        {
            let vis_c = Arc::clone(vis);
            let urls_c = image_urls.clone();
            let enc_res = tokio::task::spawn_blocking(move || -> anyhow::Result<Vec<_>> {
                let mut out = Vec::with_capacity(urls_c.len());
                for u in &urls_c {
                    out.push(vis_c.encode_image_url(u)?);
                }
                Ok(out)
            })
            .await?;
            let encoded = match enc_res {
                Ok(v) => v,
                Err(err) => {
                    let resp = json_http_response(
                        "400 Bad Request",
                        &json!({"error": {"message": format!("vision encode failed: {err}"), "type": "invalid_request_error"}}).to_string(),
                    );
                    socket.write_all(resp.as_bytes()).await?;
                    return Ok(());
                }
            };
            let do_hash =
                allow_cache && live.worker.engine().prefix_cache_mode() != PrefixCacheMode::Off;
            let tenant_for_hash = head.tenant_id.clone();
            let spans: Vec<VisionImageSpan> = encoded.iter().map(|e| e.span).collect();
            let mut flat_embeds = Vec::new();
            for e in encoded {
                flat_embeds.extend_from_slice(&e.embeds_bf16_u16);
            }
            let tok_c = Arc::clone(&live.tokenizer);
            let msgs_c = req.messages.clone();
            let tools_c = req.tools.clone();
            let (toks, positions, flat_embeds, ph) = tokio::task::spawn_blocking(move || {
                let (toks, positions) = render_multimodal_tokens_mistral_v15(
                    &tok_c,
                    &msgs_c,
                    tools_c.as_deref(),
                    effort,
                    &spans,
                );
                let ph = do_hash.then(|| {
                    rolling_tenant_prefix_hashes_64_vision_with_end(
                        &tenant_for_hash,
                        &toks,
                        &positions,
                        &flat_embeds,
                    )
                });
                (toks, positions, flat_embeds, ph)
            })
            .await?;
            (toks, positions, flat_embeds, ph)
        } else {
            let do_hash =
                allow_cache && live.worker.engine().prefix_cache_mode() != PrefixCacheMode::Off;
            let tenant_for_hash = head.tenant_id.clone();
            let tok_c = Arc::clone(&live.tokenizer);
            let msgs_c = req.messages.clone();
            let tools_c = req.tools.clone();
            tokio::task::spawn_blocking(move || {
                let toks = render_openai_messages_mistral_v15(
                    &tok_c,
                    &msgs_c,
                    tools_c.as_deref(),
                    effort,
                    false,
                );
                let ph = do_hash.then(|| {
                    rolling_tenant_prefix_hashes_64_vision_with_end(
                        &tenant_for_hash,
                        &toks,
                        &[],
                        &[],
                    )
                });
                (toks, Vec::new(), Vec::new(), ph)
            })
            .await?
        };
    let prompt_len = prompt_tokens.len();

    let cancel = Arc::new(AtomicBool::new(false));
    let _cancel_guard = CancelGuard(Arc::clone(&cancel));
    let (tx, mut rx) = tokio_mpsc::unbounded_channel();
    live.worker.submit(LiveJobRequest {
        prompt_tokens,
        img_positions,
        img_embeds_bf16,
        tenant_id: head.tenant_id.clone(),
        allow_cache,
        precomputed_hashes,
        sampling,
        max_tokens,
        enable_mtp: cfg.enable_mtp,
        cancel: Arc::clone(&cancel),
        tx,
    })?;

    let mut watch_disconnect = true;
    let (cached_tokens, restore_ms) =
        match recv_live_event_or_disconnect(socket, &mut rx, &mut watch_disconnect).await {
            LiveRecvOutcome::Event(Some(LiveJobEvent::PrefillReady {
                cached_tokens,
                restore_ms,
            })) => (cached_tokens, restore_ms),
            LiveRecvOutcome::Event(Some(LiveJobEvent::Error(e))) => {
                let resp = json_http_response(
                    "500 Internal Server Error",
                    &json!({"error": e}).to_string(),
                );
                socket.write_all(resp.as_bytes()).await?;
                return Ok(());
            }
            _ => return Ok(()),
        };

    let ttft_ms = t_req.elapsed().as_secs_f64() * 1000.0;
    let telemetry_hdrs = format!(
        "Access-Control-Allow-Origin: *\r\n\
         Access-Control-Expose-Headers: x-perence-ttft-ms, x-perence-cached-tokens, x-perence-prefix-reused, x-perence-state-restore-ms\r\n\
         x-perence-ttft-ms: {ttft_ms:.2}\r\n\
         x-perence-cached-tokens: {cached_tokens}\r\n\
         x-perence-prefix-reused: {cached_tokens}\r\n\
         x-perence-state-restore-ms: {restore_ms:.2}\r\n"
    );
    let cmpl_id = next_id("chatcmpl");

    if stream {
        let hdr = format!(
            "HTTP/1.1 200 OK\r\n\
             Content-Type: text/event-stream\r\n\
             Cache-Control: no-cache\r\n\
             Transfer-Encoding: chunked\r\n\
             {telemetry_hdrs}\
             Connection: close\r\n\r\n"
        );
        socket.write_all(hdr.as_bytes()).await?;
        let role_chunk = json!({
            "id": cmpl_id,
            "object": "chat.completion.chunk",
            "model": model_name,
            "choices": [{ "index": 0, "delta": { "role": "assistant" }, "finish_reason": null }]
        })
        .to_string();
        write_sse_chunk(socket, &role_chunk).await?;
    }

    let mut parser = MistralV15OutputParser::new();
    let mut utf8_dec = Utf8StreamDecoder::default();
    let mut stop_filter = StopStringFilter::new(stop_strings);
    let mut completion_tokens = 0usize;
    let mut client_disconnected = false;
    let mut gpu_error: Option<String> = None;
    let mut streamed_tool_calls = false;

    loop {
        let ev = match recv_live_event_or_disconnect(socket, &mut rx, &mut watch_disconnect).await {
            LiveRecvOutcome::Event(Some(ev)) => ev,
            LiveRecvOutcome::Disconnected => {
                client_disconnected = true;
                break;
            }
            LiveRecvOutcome::Event(None) => break,
        };
        match ev {
            LiveJobEvent::Token(tok) => {
                completion_tokens += 1;
                if tok < 1000 {
                    let flushed = utf8_dec.flush_remaining();
                    if !flushed.is_empty() {
                        match parser.push_flushed_tail(&flushed) {
                            MistralStreamChunk::Reasoning(txt) if stream && !txt.is_empty() => {
                                let ch = json!({
                                    "id": cmpl_id,
                                    "object": "chat.completion.chunk",
                                    "model": model_name,
                                    "choices": [{ "index": 0, "delta": { "reasoning_content": txt }, "finish_reason": null }]
                                })
                                .to_string();
                                if write_sse_chunk(socket, &ch).await.is_err() {
                                    client_disconnected = true;
                                    break;
                                }
                            }
                            MistralStreamChunk::Content(txt) if !txt.is_empty() => {
                                let (safe_emit, _) = stop_filter.push(&txt);
                                if stream && !safe_emit.is_empty() {
                                    let ch = json!({
                                        "id": cmpl_id,
                                        "object": "chat.completion.chunk",
                                        "model": model_name,
                                        "choices": [{ "index": 0, "delta": { "content": safe_emit }, "finish_reason": null }]
                                    })
                                    .to_string();
                                    if write_sse_chunk(socket, &ch).await.is_err() {
                                        client_disconnected = true;
                                        break;
                                    }
                                }
                            }
                            MistralStreamChunk::ToolCallArgsDelta { index, delta } if stream && !delta.is_empty() => {
                                streamed_tool_calls = true;
                                let ch = json!({
                                    "id": cmpl_id,
                                    "object": "chat.completion.chunk",
                                    "model": model_name,
                                    "choices": [{
                                        "index": 0,
                                        "delta": { "tool_calls": [{ "index": index, "function": { "arguments": delta } }] },
                                        "finish_reason": null
                                    }]
                                })
                                .to_string();
                                if write_sse_chunk(socket, &ch).await.is_err() {
                                    client_disconnected = true;
                                    break;
                                }
                            }
                            _ => {}
                        }
                    }
                }
                let piece = if tok < 1000 {
                    String::new()
                } else {
                    utf8_dec.push_bytes(live.tokenizer.decode_token_bytes(tok))
                };
                let parsed_ev = parser.push_token(tok, &piece);
                match parsed_ev {
                    MistralStreamChunk::Reasoning(txt) => {
                        if stream && !txt.is_empty() {
                            let ch = json!({
                                "id": cmpl_id,
                                "object": "chat.completion.chunk",
                                "model": model_name,
                                "choices": [{ "index": 0, "delta": { "reasoning_content": txt }, "finish_reason": null }]
                            })
                            .to_string();
                            if write_sse_chunk(socket, &ch).await.is_err() {
                                client_disconnected = true;
                                break;
                            }
                        }
                    }
                    MistralStreamChunk::Content(txt) => {
                        let (safe_emit, hit_stop) = stop_filter.push(&txt);
                        if stream && !safe_emit.is_empty() {
                            let ch = json!({
                                "id": cmpl_id,
                                "object": "chat.completion.chunk",
                                "model": model_name,
                                "choices": [{ "index": 0, "delta": { "content": safe_emit }, "finish_reason": null }]
                            })
                            .to_string();
                            if write_sse_chunk(socket, &ch).await.is_err() {
                                client_disconnected = true;
                                break;
                            }
                        }
                        if hit_stop {
                            parser.mark_stopped();
                            cancel.store(true, Ordering::Relaxed);
                            break;
                        }
                    }
                    MistralStreamChunk::ToolCallStart { index, id, name } => {
                        if stream {
                            streamed_tool_calls = true;
                            let ch = json!({
                                "id": cmpl_id,
                                "object": "chat.completion.chunk",
                                "model": model_name,
                                "choices": [{
                                    "index": 0,
                                    "delta": {
                                        "tool_calls": [{
                                            "index": index,
                                            "id": id,
                                            "type": "function",
                                            "function": { "name": name, "arguments": "" }
                                        }]
                                    },
                                    "finish_reason": null
                                }]
                            })
                            .to_string();
                            if write_sse_chunk(socket, &ch).await.is_err() {
                                client_disconnected = true;
                                break;
                            }
                        }
                    }
                    MistralStreamChunk::ToolCallArgsDelta { index, delta } => {
                        if stream && !delta.is_empty() {
                            streamed_tool_calls = true;
                            let ch = json!({
                                "id": cmpl_id,
                                "object": "chat.completion.chunk",
                                "model": model_name,
                                "choices": [{
                                    "index": 0,
                                    "delta": {
                                        "tool_calls": [{
                                            "index": index,
                                            "function": { "arguments": delta }
                                        }]
                                    },
                                    "finish_reason": null
                                }]
                            })
                            .to_string();
                            if write_sse_chunk(socket, &ch).await.is_err() {
                                client_disconnected = true;
                                break;
                            }
                        }
                    }
                    MistralStreamChunk::Done => break,
                    MistralStreamChunk::None => {}
                }
            }
            LiveJobEvent::Stopped => {
                parser.mark_stopped();
                break;
            }
            LiveJobEvent::Done => break,
            LiveJobEvent::Error(err) => {
                warn!("live generation error: {err}");
                gpu_error = Some(err);
                break;
            }
            LiveJobEvent::PrefillReady { .. } => {}
        }
    }

    if client_disconnected {
        cancel.store(true, Ordering::Relaxed);
        return Ok(());
    }

    if let Some(err) = gpu_error {
        if stream {
            let err_chunk = json!({
                "error": { "message": err, "type": "server_error" }
            })
            .to_string();
            let _ = write_sse_chunk(socket, &err_chunk).await;
            let _ = write_sse_chunk(socket, "[DONE]").await;
            let _ = socket.write_all(b"0\r\n\r\n").await;
        } else {
            let resp = json_http_response(
                "500 Internal Server Error",
                &json!({"error": {"message": err, "type": "server_error"}}).to_string(),
            );
            socket.write_all(resp.as_bytes()).await?;
        }
        return Ok(());
    }

    let trailing_utf8 = utf8_dec.flush_remaining();
    if !trailing_utf8.is_empty()
        && let MistralStreamChunk::Content(txt) = parser.push_flushed_tail(&trailing_utf8)
    {
        let (safe_emit, _) = stop_filter.push(&txt);
        if stream && !safe_emit.is_empty() {
            let ch = json!({
                "id": cmpl_id,
                "object": "chat.completion.chunk",
                "model": model_name,
                "choices": [{ "index": 0, "delta": { "content": safe_emit }, "finish_reason": null }]
            })
            .to_string();
            let _ = write_sse_chunk(socket, &ch).await;
        }
    }
    let trailing = stop_filter.flush();
    if stream && !trailing.is_empty() {
        let ch = json!({
            "id": cmpl_id,
            "object": "chat.completion.chunk",
            "model": model_name,
            "choices": [{ "index": 0, "delta": { "content": trailing }, "finish_reason": null }]
        })
        .to_string();
        let _ = write_sse_chunk(socket, &ch).await;
    }

    let mut parsed = parser.finish();

    if stop_filter.is_triggered()
        && let Some(ref mut c) = parsed.content
    {
        for st in parse_stop_strings(req.stop.as_ref()) {
            if let Some(pos) = c.find(&st) {
                c.truncate(pos);
            }
        }
    }

    if stream {
        if !parsed.tool_calls.is_empty() && !streamed_tool_calls {
            let tc_deltas: Vec<Value> = parsed
                .tool_calls
                .iter()
                .enumerate()
                .map(|(i, tc)| {
                    json!({
                        "index": i,
                        "id": tc.id,
                        "type": tc.kind,
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        }
                    })
                })
                .collect();
            let tc_chunk = json!({
                "id": cmpl_id,
                "object": "chat.completion.chunk",
                "model": model_name,
                "choices": [{
                    "index": 0,
                    "delta": { "tool_calls": tc_deltas },
                    "finish_reason": null
                }]
            })
            .to_string();
            let _ = write_sse_chunk(socket, &tc_chunk).await;
        }
        let fin_chunk = json!({
            "id": cmpl_id,
            "object": "chat.completion.chunk",
            "model": model_name,
            "choices": [{ "index": 0, "delta": {}, "finish_reason": parsed.finish_reason }]
        })
        .to_string();
        let _ = write_sse_chunk(socket, &fin_chunk).await;
        if include_usage {
            let usage_chunk = json!({
                "id": cmpl_id,
                "object": "chat.completion.chunk",
                "model": model_name,
                "choices": [],
                "usage": {
                    "prompt_tokens": prompt_len,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_len + completion_tokens,
                    "prompt_tokens_details": { "cached_tokens": cached_tokens },
                    "completion_tokens_details": { "reasoning_tokens": parsed.reasoning_tokens }
                }
            })
            .to_string();
            let _ = write_sse_chunk(socket, &usage_chunk).await;
        }
        let _ = write_sse_chunk(socket, "[DONE]").await;
        let _ = socket.write_all(b"0\r\n\r\n").await;
        return Ok(());
    }

    let mut msg_obj = serde_json::Map::new();
    msg_obj.insert("role".to_string(), Value::String("assistant".to_string()));
    msg_obj.insert(
        "content".to_string(),
        parsed.content.map(Value::String).unwrap_or(Value::Null),
    );
    if let Some(rc) = parsed.reasoning_content {
        msg_obj.insert("reasoning_content".to_string(), Value::String(rc));
    }
    if !parsed.tool_calls.is_empty() {
        msg_obj.insert(
            "tool_calls".to_string(),
            serde_json::to_value(&parsed.tool_calls)?,
        );
    }

    let payload = json!({
        "id": cmpl_id,
        "object": "chat.completion",
        "model": model_name,
        "choices": [{
            "index": 0,
            "message": Value::Object(msg_obj),
            "finish_reason": parsed.finish_reason
        }],
        "usage": {
            "prompt_tokens": prompt_len,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_len + completion_tokens,
            "prompt_tokens_details": { "cached_tokens": cached_tokens },
            "completion_tokens_details": { "reasoning_tokens": parsed.reasoning_tokens }
        }
    })
    .to_string();
    let resp = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n{telemetry_hdrs}Content-Length: {}\r\nConnection: close\r\n\r\n{payload}",
        payload.len()
    );
    socket.write_all(resp.as_bytes()).await?;
    Ok(())
}

async fn handle_live_gpu_text_completion(
    socket: &mut TcpStream,
    cfg: &ServerConfig,
    live: &Arc<LiveRuntime>,
    head: &ParsedHeaders,
    body: &str,
) -> anyhow::Result<()> {
    let req: TextCompletionRequest = match serde_json::from_str(body) {
        Ok(r) => r,
        Err(err) => {
            let resp = json_http_response(
                "400 Bad Request",
                &json!({"error": err.to_string()}).to_string(),
            );
            socket.write_all(resp.as_bytes()).await?;
            return Ok(());
        }
    };
    let prompt_txt = match &req.prompt {
        Value::String(s) => s.clone(),
        Value::Array(a) => a
            .first()
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string(),
        _ => String::new(),
    };
    let tok_c = Arc::clone(&live.tokenizer);
    let allow_cache = !head.zdr && req.store.unwrap_or(true);
    let do_hash = allow_cache && live.worker.engine().prefix_cache_mode() != PrefixCacheMode::Off;
    let tenant_for_hash = head.tenant_id.clone();
    let pt = prompt_txt.clone();
    let (prompt_tokens, precomputed_hashes) = tokio::task::spawn_blocking(move || {
        let mut toks = tok_c.encode(&pt);
        if toks.is_empty() {
            toks.push(1);
        }
        let ph = do_hash.then(|| {
            rolling_tenant_prefix_hashes_64_vision_with_end(&tenant_for_hash, &toks, &[], &[])
        });
        (toks, ph)
    })
    .await?;
    let prompt_len = prompt_tokens.len();
    let max_tokens = req.max_tokens.unwrap_or(256).clamp(1, 32_768);
    let sampling = LiveSamplingParams {
        temperature: req.temperature.unwrap_or(MISTRAL_RECOMMENDED_TEMPERATURE),
        top_p: req.top_p.unwrap_or(MISTRAL_RECOMMENDED_TOP_P),
        min_p: req.min_p.unwrap_or(MISTRAL_RECOMMENDED_MIN_P),
        seed: req.seed.unwrap_or_else(default_request_seed),
    };
    let cancel = Arc::new(AtomicBool::new(false));
    let _guard = CancelGuard(Arc::clone(&cancel));
    let (tx, mut rx) = tokio_mpsc::unbounded_channel();
    live.worker.submit(LiveJobRequest {
        prompt_tokens,
        img_positions: Vec::new(),
        img_embeds_bf16: Vec::new(),
        tenant_id: head.tenant_id.clone(),
        allow_cache,
        precomputed_hashes,
        sampling,
        max_tokens,
        enable_mtp: cfg.enable_mtp,
        cancel: Arc::clone(&cancel),
        tx,
    })?;

    let model_name = req.model.unwrap_or_else(|| cfg.model_alias.clone());
    let cmpl_id = next_id("cmpl");
    let stream = req.stream.unwrap_or(false);
    let mut utf8_dec = Utf8StreamDecoder::default();
    let mut stop_filter = StopStringFilter::new(parse_stop_strings(req.stop.as_ref()));
    let mut out_text = String::new();
    let mut comp_toks = 0usize;
    let mut hit_eos = false;
    let mut gpu_error: Option<String> = None;

    if stream {
        let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
        socket.write_all(hdr.as_bytes()).await?;
    }
    let mut watch_disconnect = true;
    loop {
        let ev = match recv_live_event_or_disconnect(socket, &mut rx, &mut watch_disconnect).await {
            LiveRecvOutcome::Event(Some(ev)) => ev,
            LiveRecvOutcome::Disconnected => return Ok(()),
            LiveRecvOutcome::Event(None) => break,
        };
        match ev {
            LiveJobEvent::Token(tok) => {
                comp_toks += 1;
                if tok == EOS_TOKEN_ID {
                    hit_eos = true;
                    break;
                }
                if tok < 1000 {
                    continue;
                }
                let piece = utf8_dec.push_bytes(live.tokenizer.decode_token_bytes(tok));
                let (emit, hit_stop) = stop_filter.push(&piece);
                if !emit.is_empty() {
                    if stream {
                        let ch = json!({
                            "id": cmpl_id,
                            "object": "text_completion",
                            "model": model_name,
                            "choices": [{ "index": 0, "text": emit, "finish_reason": null }]
                        })
                        .to_string();
                        if write_sse_chunk(socket, &ch).await.is_err() {
                            return Ok(());
                        }
                    } else {
                        out_text.push_str(&emit);
                    }
                }
                if hit_stop {
                    hit_eos = true;
                    cancel.store(true, Ordering::Relaxed);
                    break;
                }
            }
            LiveJobEvent::Stopped => {
                hit_eos = true;
                break;
            }
            LiveJobEvent::Done => break,
            LiveJobEvent::Error(err) => {
                gpu_error = Some(err);
                break;
            }
            LiveJobEvent::PrefillReady { .. } => {}
        }
    }
    if let Some(err) = gpu_error {
        if stream {
            let ch = json!({"error": {"message": err, "type": "server_error"}}).to_string();
            let _ = write_sse_chunk(socket, &ch).await;
            let _ = write_sse_chunk(socket, "[DONE]").await;
            let _ = socket.write_all(b"0\r\n\r\n").await;
        } else {
            let resp = json_http_response(
                "500 Internal Server Error",
                &json!({"error": {"message": err, "type": "server_error"}}).to_string(),
            );
            socket.write_all(resp.as_bytes()).await?;
        }
        return Ok(());
    }
    let flushed_utf8 = utf8_dec.flush_remaining();
    let mut tail = String::new();
    if !flushed_utf8.is_empty() {
        let (em, _) = stop_filter.push(&flushed_utf8);
        tail.push_str(&em);
    }
    tail.push_str(&stop_filter.flush());
    if !tail.is_empty() {
        if stream {
            let ch = json!({
                "id": cmpl_id,
                "object": "text_completion",
                "model": model_name,
                "choices": [{ "index": 0, "text": tail, "finish_reason": null }]
            })
            .to_string();
            let _ = write_sse_chunk(socket, &ch).await;
        } else {
            out_text.push_str(&tail);
        }
    }
    let finish_reason = if hit_eos { "stop" } else { "length" };
    if stream {
        let fin = json!({
            "id": cmpl_id,
            "object": "text_completion",
            "model": model_name,
            "choices": [{ "index": 0, "text": "", "finish_reason": finish_reason }]
        })
        .to_string();
        let _ = write_sse_chunk(socket, &fin).await;
        let _ = write_sse_chunk(socket, "[DONE]").await;
        let _ = socket.write_all(b"0\r\n\r\n").await;
        return Ok(());
    }
    let payload = json!({
        "id": cmpl_id,
        "object": "text_completion",
        "model": model_name,
        "choices": [{ "index": 0, "text": out_text, "finish_reason": finish_reason }],
        "usage": {
            "prompt_tokens": prompt_len,
            "completion_tokens": comp_toks,
            "total_tokens": prompt_len + comp_toks
        }
    })
    .to_string();
    let resp = json_http_response("200 OK", &payload);
    socket.write_all(resp.as_bytes()).await?;
    Ok(())
}

fn convert_responses_content_to_chat(val: &Value) -> Value {
    match val {
        Value::String(s) => Value::String(s.clone()),
        Value::Array(parts) => {
            let mut out = Vec::with_capacity(parts.len());
            for p in parts {
                let kind = p.get("type").and_then(|v| v.as_str()).unwrap_or("");
                match kind {
                    "input_text" | "output_text" | "text" => {
                        if let Some(txt) = p.get("text").and_then(|v| v.as_str()) {
                            out.push(json!({ "type": "text", "text": txt }));
                        }
                    }
                    "input_image" | "image_url" => {
                        let url_opt = p
                            .get("image_url")
                            .and_then(|iu| iu.as_str().or_else(|| iu.get("url").and_then(|u| u.as_str())))
                            .or_else(|| p.get("url").and_then(|u| u.as_str()));
                        if let Some(url) = url_opt {
                            out.push(json!({ "type": "image_url", "image_url": { "url": url } }));
                        }
                    }
                    _ => {
                        if let Some(txt) = p.get("text").and_then(|v| v.as_str()) {
                            out.push(json!({ "type": "text", "text": txt }));
                        }
                    }
                }
            }
            Value::Array(out)
        }
        _ => Value::String(String::new()),
    }
}

fn responses_input_to_chat_messages(
    instructions: Option<&str>,
    input: Option<&Value>,
    prior_messages: Option<&[Value]>,
) -> Vec<Value> {
    let mut msgs = Vec::new();
    if let Some(prior) = prior_messages {
        msgs.extend_from_slice(prior);
        if let Some(ins) = instructions
            && !ins.is_empty()
        {
            if msgs
                .first()
                .and_then(|m| m.get("role"))
                .and_then(|r| r.as_str())
                == Some("system")
            {
                msgs[0] = json!({ "role": "system", "content": ins });
            } else {
                msgs.insert(0, json!({ "role": "system", "content": ins }));
            }
        }
    } else if let Some(ins) = instructions
        && !ins.is_empty()
    {
        msgs.push(json!({ "role": "system", "content": ins }));
    }
    let Some(inp) = input else {
        return msgs;
    };
    match inp {
        Value::String(s) => {
            msgs.push(json!({ "role": "user", "content": s }));
        }
        Value::Array(items) => {
            for item in items {
                let itype = item.get("type").and_then(|v| v.as_str()).unwrap_or("");
                match itype {
                    "reasoning" => {
                        let mut rbuf = String::new();
                        if let Some(summary) = item.get("summary").and_then(|v| v.as_array()) {
                            for part in summary {
                                if let Some(t) = part.get("text").and_then(|v| v.as_str()) {
                                    if !rbuf.is_empty() {
                                        rbuf.push('\n');
                                    }
                                    rbuf.push_str(t);
                                }
                            }
                        }
                        if rbuf.is_empty()
                            && let Some(content) = item.get("content").and_then(|v| v.as_array())
                        {
                            for part in content {
                                if let Some(t) = part.get("text").and_then(|v| v.as_str()) {
                                    if !rbuf.is_empty() {
                                        rbuf.push('\n');
                                    }
                                    rbuf.push_str(t);
                                }
                            }
                        }
                        if rbuf.is_empty()
                            && let Some(t) = item.get("text").and_then(|v| v.as_str())
                        {
                            rbuf.push_str(t);
                        }
                        if !rbuf.is_empty() {
                            msgs.push(json!({
                                "role": "assistant",
                                "reasoning_content": rbuf,
                                "content": ""
                            }));
                        }
                    }
                    "function_call" => {
                        let name = item.get("name").and_then(|v| v.as_str()).unwrap_or("");
                        let call_id = item
                            .get("call_id")
                            .or_else(|| item.get("id"))
                            .and_then(|v| v.as_str())
                            .unwrap_or("call_0");
                        let arguments = match item.get("arguments") {
                            Some(Value::String(s)) => s.clone(),
                            Some(other) => serde_json::to_string(other).unwrap_or_else(|_| "{}".to_string()),
                            None => "{}".to_string(),
                        };
                        let tc = json!({
                            "id": call_id,
                            "type": "function",
                            "function": { "name": name, "arguments": arguments }
                        });
                        if let Some(last) = msgs.last_mut()
                            && last.get("role").and_then(|v| v.as_str()) == Some("assistant")
                        {
                            if let Some(arr) = last.get_mut("tool_calls").and_then(|v| v.as_array_mut()) {
                                arr.push(tc);
                            } else if let Some(obj) = last.as_object_mut() {
                                obj.insert("tool_calls".to_string(), json!([tc]));
                            }
                        } else {
                            msgs.push(json!({
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [tc]
                            }));
                        }
                    }
                    "function_call_output" => {
                        let call_id = item.get("call_id").and_then(|v| v.as_str()).unwrap_or("");
                        let out_str = match item.get("output") {
                            Some(Value::String(s)) => s.clone(),
                            Some(Value::Array(parts)) => {
                                let mut buf = String::new();
                                for p in parts {
                                    if let Some(t) = p.get("text").and_then(|v| v.as_str()) {
                                        if !buf.is_empty() {
                                            buf.push('\n');
                                        }
                                        buf.push_str(t);
                                    }
                                }
                                if buf.is_empty() {
                                    serde_json::to_string(parts).unwrap_or_default()
                                } else {
                                    buf
                                }
                            }
                            Some(other) => serde_json::to_string(other).unwrap_or_default(),
                            None => String::new(),
                        };
                        msgs.push(json!({
                            "role": "tool",
                            "tool_call_id": call_id,
                            "content": out_str
                        }));
                    }
                    "item_reference" => {}
                    _ => {
                        if let Some(role) = item.get("role").and_then(|v| v.as_str()) {
                            let content = item
                                .get("content")
                                .map(convert_responses_content_to_chat)
                                .unwrap_or_else(|| Value::String(String::new()));
                            if role == "assistant"
                                && let Some(last) = msgs.last_mut()
                                && last.get("role").and_then(|v| v.as_str()) == Some("assistant")
                                && last.get("tool_calls").is_none()
                                && last.get("content").and_then(|v| v.as_str()).unwrap_or("").is_empty()
                                && let Some(obj) = last.as_object_mut()
                            {
                                obj.insert("content".to_string(), content);
                            } else {
                                msgs.push(json!({ "role": role, "content": content }));
                            }
                        }
                    }
                }
            }
        }
        _ => {}
    }
    msgs
}

fn push_responses_tool(t: &Value, prefix: Option<&str>, out: &mut Vec<Value>) {
    let kind = t.get("type").and_then(|v| v.as_str()).unwrap_or("");
    match kind {
        "namespace" => {
            let ns = t.get("name").and_then(|v| v.as_str());
            if let Some(children) = t.get("tools").and_then(|v| v.as_array()) {
                for ch in children {
                    push_responses_tool(ch, ns, out);
                }
            }
        }
        "function" => {
            if let Some(func) = t.get("function") {
                out.push(json!({ "type": "function", "function": func }));
            } else if let Some(name) = t.get("name").and_then(|v| v.as_str()) {
                let full_name = match prefix {
                    Some(p) if !p.is_empty() && !name.starts_with(p) => format!("{p}.{name}"),
                    _ => name.to_string(),
                };
                let mut f = serde_json::Map::new();
                f.insert("name".to_string(), Value::String(full_name));
                if let Some(d) = t.get("description") {
                    f.insert("description".to_string(), d.clone());
                }
                if let Some(p) = t.get("parameters") {
                    f.insert("parameters".to_string(), p.clone());
                }
                out.push(json!({ "type": "function", "function": Value::Object(f) }));
            }
        }
        "custom" => {
            if let Some(name) = t.get("name").and_then(|v| v.as_str()) {
                let mut f = serde_json::Map::new();
                f.insert("name".to_string(), Value::String(name.to_string()));
                if let Some(d) = t.get("description") {
                    f.insert("description".to_string(), d.clone());
                }
                f.insert(
                    "parameters".to_string(),
                    json!({
                        "type": "object",
                        "properties": { "input": { "type": "string" } },
                        "required": ["input"]
                    }),
                );
                out.push(json!({ "type": "function", "function": Value::Object(f) }));
            }
        }
        _ => {}
    }
}

fn responses_tools_to_chat_tools(tools: Option<&Value>) -> Option<Vec<Value>> {
    let arr = tools?.as_array()?;
    let mut out = Vec::new();
    for t in arr {
        push_responses_tool(t, None, &mut out);
    }
    if out.is_empty() { None } else { Some(out) }
}

fn parse_responses_effort(v: &Value) -> ReasoningEffort {
    v.get("reasoning")
        .and_then(|r| r.get("effort"))
        .and_then(|x| x.as_str())
        .or_else(|| v.get("reasoning_effort").and_then(|x| x.as_str()))
        .and_then(ReasoningEffort::parse)
        .unwrap_or(ReasoningEffort::High)
}

async fn emit_response_event(
    socket: &mut TcpStream,
    ws_mode: bool,
    event_type: &str,
    payload: &Value,
) -> anyhow::Result<()> {
    let s = payload.to_string();
    if ws_mode {
        socket.write_all(&encode_server_text_frame(&s)).await?;
    } else {
        let sse = format!("event: {event_type}\ndata: {s}\n\n");
        socket.write_all(sse.as_bytes()).await?;
    }
    Ok(())
}

struct ResponsesStreamOpts<'a> {
    tenant_id: &'a str,
    zdr: bool,
    ws_mode: bool,
    http_stream: bool,
    prior_messages: Option<&'a [Value]>,
}

async fn run_live_responses_stream(
    socket: &mut TcpStream,
    cfg: &ServerConfig,
    live: &Arc<LiveRuntime>,
    v: &Value,
    opts: ResponsesStreamOpts<'_>,
) -> anyhow::Result<(String, Vec<Value>)> {
    let tenant_id = opts.tenant_id;
    let zdr = opts.zdr;
    let ws_mode = opts.ws_mode;
    let http_stream = opts.http_stream;
    let prior_messages = opts.prior_messages;
    let resp_id = next_id("resp");
    let model_name = v
        .get("model")
        .and_then(|x| x.as_str())
        .unwrap_or(&cfg.model_alias)
        .to_string();
    let effort = parse_responses_effort(v);
    let max_tokens = v
        .get("max_output_tokens")
        .or_else(|| v.get("max_tokens"))
        .and_then(|x| x.as_u64())
        .map(|x| (x as usize).clamp(1, 32_768))
        .unwrap_or(4096);
    let temperature = v
        .get("temperature")
        .and_then(|x| x.as_f64())
        .map(|x| x as f32)
        .unwrap_or(MISTRAL_RECOMMENDED_TEMPERATURE);
    let top_p = v
        .get("top_p")
        .and_then(|x| x.as_f64())
        .map(|x| x as f32)
        .unwrap_or(MISTRAL_RECOMMENDED_TOP_P);
    let min_p = v
        .get("min_p")
        .and_then(|x| x.as_f64())
        .map(|x| x as f32)
        .unwrap_or(MISTRAL_RECOMMENDED_MIN_P);
    let seed = v
        .get("seed")
        .and_then(|x| x.as_u64())
        .unwrap_or_else(default_request_seed);
    let allow_cache = !zdr;
    if let Err(msg) = validate_sampling_params(temperature, top_p, min_p) {
        if ws_mode {
            let ev = json!({
                "type": "error",
                "error": { "message": msg, "type": "invalid_request_error" }
            });
            let _ = emit_response_event(socket, true, "error", &ev).await;
        } else {
            let resp = json_http_response(
                "400 Bad Request",
                &json!({ "error": { "message": msg, "type": "invalid_request_error" } }).to_string(),
            );
            let _ = socket.write_all(resp.as_bytes()).await;
        }
        return Ok((resp_id, Vec::new()));
    }
    let instructions = v.get("instructions").and_then(|x| x.as_str());
    let mut messages = responses_input_to_chat_messages(instructions, v.get("input"), prior_messages);
    let tools = responses_tools_to_chat_tools(v.get("tools"));

    let image_urls = extract_openai_image_urls(&messages);
    let (prompt_tokens, img_positions, img_embeds_bf16, precomputed_hashes) =
        if !image_urls.is_empty()
            && let Some(ref vis) = live.vision
        {
            let vis_c = Arc::clone(vis);
            let urls_c = image_urls.clone();
            let enc_res = tokio::task::spawn_blocking(move || -> anyhow::Result<Vec<_>> {
                let mut out = Vec::with_capacity(urls_c.len());
                for u in &urls_c {
                    out.push(vis_c.encode_image_url(u)?);
                }
                Ok(out)
            })
            .await?;
            let encoded = match enc_res {
                Ok(v) => v,
                Err(err) => {
                    let msg = format!("vision encode failed: {err}");
                    if ws_mode {
                        let ev = json!({
                            "type": "error",
                            "error": { "message": msg, "type": "invalid_request_error" }
                        });
                        let _ = emit_response_event(socket, true, "error", &ev).await;
                    } else {
                        let resp = json_http_response(
                            "400 Bad Request",
                            &json!({ "error": { "message": msg, "type": "invalid_request_error" } }).to_string(),
                        );
                        let _ = socket.write_all(resp.as_bytes()).await;
                    }
                    return Ok((resp_id, messages));
                }
            };
            let do_hash =
                allow_cache && live.worker.engine().prefix_cache_mode() != PrefixCacheMode::Off;
            let tenant_for_hash = tenant_id.to_string();
            let spans: Vec<VisionImageSpan> = encoded.iter().map(|e| e.span).collect();
            let mut flat_embeds = Vec::new();
            for e in encoded {
                flat_embeds.extend_from_slice(&e.embeds_bf16_u16);
            }
            let tok_c = Arc::clone(&live.tokenizer);
            let msgs_c = messages.clone();
            let tools_c = tools.clone();
            tokio::task::spawn_blocking(move || {
                let (toks, positions) = render_multimodal_tokens_mistral_v15(
                    &tok_c,
                    &msgs_c,
                    tools_c.as_deref(),
                    effort,
                    &spans,
                );
                let ph = do_hash.then(|| {
                    rolling_tenant_prefix_hashes_64_vision_with_end(
                        &tenant_for_hash,
                        &toks,
                        &positions,
                        &flat_embeds,
                    )
                });
                (toks, positions, flat_embeds, ph)
            })
            .await?
        } else {
            let do_hash =
                allow_cache && live.worker.engine().prefix_cache_mode() != PrefixCacheMode::Off;
            let tenant_for_hash = tenant_id.to_string();
            let tok_c = Arc::clone(&live.tokenizer);
            let msgs_c = messages.clone();
            let tools_c = tools.clone();
            tokio::task::spawn_blocking(move || {
                let toks = render_openai_messages_mistral_v15(
                    &tok_c,
                    &msgs_c,
                    tools_c.as_deref(),
                    effort,
                    false,
                );
                let ph = do_hash.then(|| {
                    rolling_tenant_prefix_hashes_64_vision_with_end(
                        &tenant_for_hash,
                        &toks,
                        &[],
                        &[],
                    )
                });
                (toks, Vec::new(), Vec::new(), ph)
            })
            .await?
        };
    let prompt_len = prompt_tokens.len();

    let cancel = Arc::new(AtomicBool::new(false));
    let _cancel_guard = CancelGuard(Arc::clone(&cancel));
    let (tx, mut rx) = tokio_mpsc::unbounded_channel();
    live.worker.submit(LiveJobRequest {
        prompt_tokens,
        img_positions,
        img_embeds_bf16,
        tenant_id: tenant_id.to_string(),
        allow_cache,
        precomputed_hashes,
        sampling: LiveSamplingParams {
            temperature,
            top_p,
            min_p,
            seed,
        },
        max_tokens,
        enable_mtp: cfg.enable_mtp,
        cancel: Arc::clone(&cancel),
        tx,
    })?;

    let mut watch_disconnect = !ws_mode;
    let cached_tokens =
        match recv_live_event_or_disconnect(socket, &mut rx, &mut watch_disconnect).await {
            LiveRecvOutcome::Event(Some(LiveJobEvent::PrefillReady { cached_tokens, .. })) => {
                cached_tokens
            }
            LiveRecvOutcome::Event(Some(LiveJobEvent::Error(err))) => {
                if ws_mode {
                    let ev = json!({
                        "type": "error",
                        "error": { "message": err, "type": "server_error" }
                    });
                    let _ = emit_response_event(socket, true, "error", &ev).await;
                } else {
                    let resp = json_http_response(
                        "500 Internal Server Error",
                        &json!({ "error": { "message": err } }).to_string(),
                    );
                    let _ = socket.write_all(resp.as_bytes()).await;
                }
                return Ok((resp_id, messages));
            }
            _ => return Ok((resp_id, messages)),
        };

    let streaming = ws_mode || http_stream;
    if !ws_mode && http_stream {
        let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n";
        socket.write_all(hdr.as_bytes()).await?;
    }

    let mut seq = 0u64;
    let mut next_seq = || {
        let s = seq;
        seq += 1;
        s
    };

    if streaming {
        let created = json!({
            "type": "response.created",
            "sequence_number": next_seq(),
            "response": {
                "id": resp_id,
                "object": "response",
                "status": "in_progress",
                "model": model_name,
                "output": []
            }
        });
        emit_response_event(socket, ws_mode, "response.created", &created).await?;
    }

    let mut parser = MistralV15OutputParser::new();
    let mut utf8_dec = Utf8StreamDecoder::default();
    let mut comp_toks = 0usize;
    let mut out_index = 0usize;
    let mut reasoning_item_id: Option<String> = None;
    let mut reasoning_out_idx = 0usize;
    let mut reasoning_buf = String::new();
    let mut msg_item_id: Option<String> = None;
    let mut msg_out_idx = 0usize;
    let mut content_buf = String::new();
    let mut streamed_tools: Vec<(String, usize, String, String, String)> = Vec::new();
    let mut active_tool_pos: Option<usize> = None;
    let mut stream_err: Option<String> = None;

    loop {
        let ev = match recv_live_event_or_disconnect(socket, &mut rx, &mut watch_disconnect).await {
            LiveRecvOutcome::Event(Some(ev)) => ev,
            LiveRecvOutcome::Disconnected => return Ok((resp_id, messages)),
            LiveRecvOutcome::Event(None) => break,
        };
        match ev {
            LiveJobEvent::Token(tok) => {
                comp_toks += 1;
                if tok < 1000 {
                    let flushed = utf8_dec.flush_remaining();
                    if !flushed.is_empty() {
                        match parser.push_flushed_tail(&flushed) {
                            MistralStreamChunk::Reasoning(txt) if !txt.is_empty() => {
                                reasoning_buf.push_str(&txt);
                                if streaming && let Some(ref rid) = reasoning_item_id {
                                    let delta = json!({
                                        "type": "response.reasoning_summary_text.delta",
                                        "sequence_number": next_seq(),
                                        "item_id": rid,
                                        "output_index": reasoning_out_idx,
                                        "summary_index": 0,
                                        "delta": txt
                                    });
                                    emit_response_event(socket, ws_mode, "response.reasoning_summary_text.delta", &delta).await?;
                                }
                            }
                            MistralStreamChunk::Content(txt) if !txt.is_empty() => {
                                content_buf.push_str(&txt);
                                if streaming && let Some(ref mid) = msg_item_id {
                                    let delta = json!({
                                        "type": "response.output_text.delta",
                                        "sequence_number": next_seq(),
                                        "item_id": mid,
                                        "output_index": msg_out_idx,
                                        "content_index": 0,
                                        "delta": txt
                                    });
                                    emit_response_event(socket, ws_mode, "response.output_text.delta", &delta).await?;
                                }
                            }
                            MistralStreamChunk::ToolCallArgsDelta { delta, .. }
                                if streaming && !delta.is_empty() =>
                            {
                                if let Some(pos) = active_tool_pos {
                                    streamed_tools[pos].4.push_str(&delta);
                                    let fc_id = &streamed_tools[pos].0;
                                    let fc_idx = streamed_tools[pos].1;
                                    let ev = json!({
                                        "type": "response.function_call_arguments.delta",
                                        "sequence_number": next_seq(),
                                        "item_id": fc_id,
                                        "output_index": fc_idx,
                                        "delta": delta
                                    });
                                    emit_response_event(socket, ws_mode, "response.function_call_arguments.delta", &ev).await?;
                                }
                            }
                            _ => {}
                        }
                    }
                }
                let piece = if tok < 1000 {
                    String::new()
                } else {
                    utf8_dec.push_bytes(live.tokenizer.decode_token_bytes(tok))
                };
                match parser.push_token(tok, &piece) {
                    MistralStreamChunk::Reasoning(txt) if !txt.is_empty() => {
                        reasoning_buf.push_str(&txt);
                        if streaming {
                            if reasoning_item_id.is_none() {
                                let rid = next_id("rs");
                                reasoning_out_idx = out_index;
                                out_index += 1;
                                let added = json!({
                                    "type": "response.output_item.added",
                                    "sequence_number": next_seq(),
                                    "output_index": reasoning_out_idx,
                                    "item": {
                                        "id": rid,
                                        "type": "reasoning",
                                        "status": "in_progress",
                                        "summary": []
                                    }
                                });
                                emit_response_event(socket, ws_mode, "response.output_item.added", &added).await?;
                                let padd = json!({
                                    "type": "response.reasoning_summary_part.added",
                                    "sequence_number": next_seq(),
                                    "item_id": rid,
                                    "output_index": reasoning_out_idx,
                                    "summary_index": 0,
                                    "part": { "type": "summary_text", "text": "" }
                                });
                                emit_response_event(socket, ws_mode, "response.reasoning_summary_part.added", &padd).await?;
                                reasoning_item_id = Some(rid);
                            }
                            if let Some(ref rid) = reasoning_item_id {
                                let delta = json!({
                                    "type": "response.reasoning_summary_text.delta",
                                    "sequence_number": next_seq(),
                                    "item_id": rid,
                                    "output_index": reasoning_out_idx,
                                    "summary_index": 0,
                                    "delta": txt
                                });
                                emit_response_event(socket, ws_mode, "response.reasoning_summary_text.delta", &delta).await?;
                            }
                        }
                    }
                    MistralStreamChunk::Content(txt) if !txt.is_empty() => {
                        if streaming && let Some(rid) = reasoning_item_id.take() {
                            let rdone = json!({
                                "type": "response.reasoning_summary_text.done",
                                "sequence_number": next_seq(),
                                "item_id": rid,
                                "output_index": reasoning_out_idx,
                                "summary_index": 0,
                                "text": reasoning_buf
                            });
                            emit_response_event(socket, ws_mode, "response.reasoning_summary_text.done", &rdone).await?;
                            let pdone = json!({
                                "type": "response.reasoning_summary_part.done",
                                "sequence_number": next_seq(),
                                "item_id": rid,
                                "output_index": reasoning_out_idx,
                                "summary_index": 0,
                                "part": { "type": "summary_text", "text": reasoning_buf }
                            });
                            emit_response_event(socket, ws_mode, "response.reasoning_summary_part.done", &pdone).await?;
                            let idone = json!({
                                "type": "response.output_item.done",
                                "sequence_number": next_seq(),
                                "output_index": reasoning_out_idx,
                                "item": {
                                    "id": rid,
                                    "type": "reasoning",
                                    "status": "completed",
                                    "summary": [{ "type": "summary_text", "text": reasoning_buf }]
                                }
                            });
                            emit_response_event(socket, ws_mode, "response.output_item.done", &idone).await?;
                        }
                        content_buf.push_str(&txt);
                        if streaming {
                            if msg_item_id.is_none() {
                                let mid = next_id("msg");
                                msg_out_idx = out_index;
                                out_index += 1;
                                let added = json!({
                                    "type": "response.output_item.added",
                                    "sequence_number": next_seq(),
                                    "output_index": msg_out_idx,
                                    "item": {
                                        "id": mid,
                                        "type": "message",
                                        "role": "assistant",
                                        "status": "in_progress",
                                        "content": []
                                    }
                                });
                                emit_response_event(socket, ws_mode, "response.output_item.added", &added).await?;
                                let padd = json!({
                                    "type": "response.content_part.added",
                                    "sequence_number": next_seq(),
                                    "item_id": mid,
                                    "output_index": msg_out_idx,
                                    "content_index": 0,
                                    "part": { "type": "output_text", "text": "", "annotations": [] }
                                });
                                emit_response_event(socket, ws_mode, "response.content_part.added", &padd).await?;
                                msg_item_id = Some(mid);
                            }
                            if let Some(ref mid) = msg_item_id {
                                let delta = json!({
                                    "type": "response.output_text.delta",
                                    "sequence_number": next_seq(),
                                    "item_id": mid,
                                    "output_index": msg_out_idx,
                                    "content_index": 0,
                                    "delta": txt
                                });
                                emit_response_event(socket, ws_mode, "response.output_text.delta", &delta).await?;
                            }
                        }
                    }
                    MistralStreamChunk::ToolCallStart { id, name, .. } => {
                        if streaming {
                            if let Some(rid) = reasoning_item_id.take() {
                                let rdone = json!({
                                    "type": "response.reasoning_summary_text.done",
                                    "sequence_number": next_seq(),
                                    "item_id": rid,
                                    "output_index": reasoning_out_idx,
                                    "summary_index": 0,
                                    "text": reasoning_buf
                                });
                                emit_response_event(socket, ws_mode, "response.reasoning_summary_text.done", &rdone).await?;
                                let pdone = json!({
                                    "type": "response.reasoning_summary_part.done",
                                    "sequence_number": next_seq(),
                                    "item_id": rid,
                                    "output_index": reasoning_out_idx,
                                    "summary_index": 0,
                                    "part": { "type": "summary_text", "text": reasoning_buf }
                                });
                                emit_response_event(socket, ws_mode, "response.reasoning_summary_part.done", &pdone).await?;
                                let idone = json!({
                                    "type": "response.output_item.done",
                                    "sequence_number": next_seq(),
                                    "item_id": rid,
                                    "output_index": reasoning_out_idx,
                                    "item": {
                                        "id": rid,
                                        "type": "reasoning",
                                        "status": "completed",
                                        "summary": [{ "type": "summary_text", "text": reasoning_buf }]
                                    }
                                });
                                emit_response_event(socket, ws_mode, "response.output_item.done", &idone).await?;
                            }
                            if let Some(mid) = msg_item_id.take() {
                                let tdone = json!({
                                    "type": "response.output_text.done",
                                    "sequence_number": next_seq(),
                                    "item_id": mid,
                                    "output_index": msg_out_idx,
                                    "content_index": 0,
                                    "text": content_buf
                                });
                                emit_response_event(socket, ws_mode, "response.output_text.done", &tdone).await?;
                                let pdone = json!({
                                    "type": "response.content_part.done",
                                    "sequence_number": next_seq(),
                                    "item_id": mid,
                                    "output_index": msg_out_idx,
                                    "content_index": 0,
                                    "part": { "type": "output_text", "text": content_buf, "annotations": [] }
                                });
                                emit_response_event(socket, ws_mode, "response.content_part.done", &pdone).await?;
                                let idone = json!({
                                    "type": "response.output_item.done",
                                    "sequence_number": next_seq(),
                                    "output_index": msg_out_idx,
                                    "item": {
                                        "id": mid,
                                        "type": "message",
                                        "role": "assistant",
                                        "status": "completed",
                                        "content": [{ "type": "output_text", "text": content_buf, "annotations": [] }]
                                    }
                                });
                                emit_response_event(socket, ws_mode, "response.output_item.done", &idone).await?;
                            }
                            if let Some(prev) = active_tool_pos.take() {
                                let (ref p_fc_id, p_idx, ref p_call_id, ref p_name, ref p_args) = streamed_tools[prev];
                                let adone = json!({
                                    "type": "response.function_call_arguments.done",
                                    "sequence_number": next_seq(),
                                    "item_id": p_fc_id,
                                    "output_index": p_idx,
                                    "arguments": p_args
                                });
                                emit_response_event(socket, ws_mode, "response.function_call_arguments.done", &adone).await?;
                                let idone = json!({
                                    "type": "response.output_item.done",
                                    "sequence_number": next_seq(),
                                    "output_index": p_idx,
                                    "item": {
                                        "id": p_fc_id,
                                        "type": "function_call",
                                        "call_id": p_call_id,
                                        "name": p_name,
                                        "arguments": p_args,
                                        "status": "completed"
                                    }
                                });
                                emit_response_event(socket, ws_mode, "response.output_item.done", &idone).await?;
                            }
                            let fc_id = next_id("fc");
                            let fc_idx = out_index;
                            out_index += 1;
                            let added = json!({
                                "type": "response.output_item.added",
                                "sequence_number": next_seq(),
                                "output_index": fc_idx,
                                "item": {
                                    "id": fc_id,
                                    "type": "function_call",
                                    "call_id": id,
                                    "name": name,
                                    "arguments": "",
                                    "status": "in_progress"
                                }
                            });
                            emit_response_event(socket, ws_mode, "response.output_item.added", &added).await?;
                            streamed_tools.push((fc_id, fc_idx, id, name, String::new()));
                            active_tool_pos = Some(streamed_tools.len() - 1);
                        }
                    }
                    MistralStreamChunk::ToolCallArgsDelta { delta, .. } => {
                        if streaming && let Some(pos) = active_tool_pos {
                            streamed_tools[pos].4.push_str(&delta);
                            let fc_id = &streamed_tools[pos].0;
                            let fc_idx = streamed_tools[pos].1;
                            let ev = json!({
                                "type": "response.function_call_arguments.delta",
                                "sequence_number": next_seq(),
                                "item_id": fc_id,
                                "output_index": fc_idx,
                                "delta": delta
                            });
                            emit_response_event(socket, ws_mode, "response.function_call_arguments.delta", &ev).await?;
                        }
                    }
                    MistralStreamChunk::Done => break,
                    _ => {}
                }
            }
            LiveJobEvent::Stopped => {
                parser.mark_stopped();
                break;
            }
            LiveJobEvent::Done => break,
            LiveJobEvent::Error(err) => {
                stream_err = Some(err);
                break;
            }
            LiveJobEvent::PrefillReady { .. } => {}
        }
    }

    let final_tail = utf8_dec.flush_remaining();
    if !final_tail.is_empty() {
        let _ = parser.push_flushed_tail(&final_tail);
    }

    if let Some(err) = stream_err {
        if streaming {
            let err_ev = json!({
                "type": "error",
                "sequence_number": next_seq(),
                "error": { "message": err, "type": "server_error" }
            });
            let _ = emit_response_event(socket, ws_mode, "error", &err_ev).await;
            let fail_ev = json!({
                "type": "response.failed",
                "sequence_number": next_seq(),
                "response": {
                    "id": resp_id,
                    "object": "response",
                    "status": "failed",
                    "model": model_name,
                    "error": { "message": err, "type": "server_error" }
                }
            });
            let _ = emit_response_event(socket, ws_mode, "response.failed", &fail_ev).await;
        } else {
            let resp = json_http_response(
                "500 Internal Server Error",
                &json!({ "error": { "message": err, "type": "server_error" } }).to_string(),
            );
            let _ = socket.write_all(resp.as_bytes()).await;
        }
        return Ok((resp_id, messages));
    }

    let parsed = parser.finish();
    let mut final_output: Vec<Value> = Vec::new();
    if let Some(ref rc) = parsed.reasoning_content {
        let rid = reasoning_item_id.take();
        let rid_str = rid.clone().unwrap_or_else(|| next_id("rs"));
        if streaming && rid.is_some() {
            let rdone = json!({
                "type": "response.reasoning_summary_text.done",
                "sequence_number": next_seq(),
                "item_id": rid_str,
                "output_index": reasoning_out_idx,
                "summary_index": 0,
                "text": rc
            });
            emit_response_event(socket, ws_mode, "response.reasoning_summary_text.done", &rdone).await?;
            let pdone = json!({
                "type": "response.reasoning_summary_part.done",
                "sequence_number": next_seq(),
                "item_id": rid_str,
                "output_index": reasoning_out_idx,
                "summary_index": 0,
                "part": { "type": "summary_text", "text": rc }
            });
            emit_response_event(socket, ws_mode, "response.reasoning_summary_part.done", &pdone).await?;
            let idone = json!({
                "type": "response.output_item.done",
                "sequence_number": next_seq(),
                "output_index": reasoning_out_idx,
                "item": {
                    "id": rid_str,
                    "type": "reasoning",
                    "status": "completed",
                    "summary": [{ "type": "summary_text", "text": rc }]
                }
            });
            emit_response_event(socket, ws_mode, "response.output_item.done", &idone).await?;
        }
        final_output.push(json!({
            "id": rid_str,
            "type": "reasoning",
            "status": "completed",
            "summary": [{ "type": "summary_text", "text": rc }]
        }));
    }

    if let Some(ref text) = parsed.content
        && (!text.is_empty() || parsed.tool_calls.is_empty())
    {
        let mid_open = msg_item_id.take();
        let mid = mid_open.clone().unwrap_or_else(|| next_id("msg"));
        if streaming && (mid_open.is_some() || content_buf.is_empty()) {
            if content_buf.is_empty() {
                msg_out_idx = out_index;
                out_index += 1;
                let added = json!({
                    "type": "response.output_item.added",
                    "sequence_number": next_seq(),
                    "output_index": msg_out_idx,
                    "item": {
                        "id": mid,
                        "type": "message",
                        "role": "assistant",
                        "status": "in_progress",
                        "content": []
                    }
                });
                emit_response_event(socket, ws_mode, "response.output_item.added", &added).await?;
                let padd = json!({
                    "type": "response.content_part.added",
                    "sequence_number": next_seq(),
                    "item_id": mid,
                    "output_index": msg_out_idx,
                    "content_index": 0,
                    "part": { "type": "output_text", "text": "", "annotations": [] }
                });
                emit_response_event(socket, ws_mode, "response.content_part.added", &padd).await?;
            }
            let tdone = json!({
                "type": "response.output_text.done",
                "sequence_number": next_seq(),
                "item_id": mid,
                "output_index": msg_out_idx,
                "content_index": 0,
                "text": text
            });
            emit_response_event(socket, ws_mode, "response.output_text.done", &tdone).await?;
            let pdone = json!({
                "type": "response.content_part.done",
                "sequence_number": next_seq(),
                "item_id": mid,
                "output_index": msg_out_idx,
                "content_index": 0,
                "part": { "type": "output_text", "text": text, "annotations": [] }
            });
            emit_response_event(socket, ws_mode, "response.content_part.done", &pdone).await?;
            let idone = json!({
                "type": "response.output_item.done",
                "sequence_number": next_seq(),
                "output_index": msg_out_idx,
                "item": {
                    "id": mid,
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{ "type": "output_text", "text": text, "annotations": [] }]
                }
            });
            emit_response_event(socket, ws_mode, "response.output_item.done", &idone).await?;
        }
        final_output.push(json!({
            "id": mid,
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": [{ "type": "output_text", "text": text, "annotations": [] }]
        }));
    }

    if streaming && let Some(pos) = active_tool_pos.take() {
        let (ref fc_id, fc_idx, ref call_id, ref name, ref args) = streamed_tools[pos];
        let final_args = if args.trim().is_empty() { "{}" } else { args.trim() };
        let adone = json!({
            "type": "response.function_call_arguments.done",
            "sequence_number": next_seq(),
            "item_id": fc_id,
            "output_index": fc_idx,
            "arguments": final_args
        });
        emit_response_event(socket, ws_mode, "response.function_call_arguments.done", &adone).await?;
        let idone = json!({
            "type": "response.output_item.done",
            "sequence_number": next_seq(),
            "output_index": fc_idx,
            "item": {
                "id": fc_id,
                "type": "function_call",
                "call_id": call_id,
                "name": name,
                "arguments": final_args,
                "status": "completed"
            }
        });
        emit_response_event(socket, ws_mode, "response.output_item.done", &idone).await?;
    }

    if !streamed_tools.is_empty() {
        for (fc_id, _, call_id, name, args) in &streamed_tools {
            let final_args = if args.trim().is_empty() { "{}" } else { args.trim() };
            final_output.push(json!({
                "id": fc_id,
                "type": "function_call",
                "call_id": call_id,
                "name": name,
                "arguments": final_args,
                "status": "completed"
            }));
        }
    } else {
        for tc in &parsed.tool_calls {
            let fc_id = next_id("fc");
            let fc_idx = out_index;
            out_index += 1;
            if streaming {
                let added = json!({
                    "type": "response.output_item.added",
                    "sequence_number": next_seq(),
                    "output_index": fc_idx,
                    "item": {
                        "id": fc_id,
                        "type": "function_call",
                        "call_id": tc.id,
                        "name": tc.function.name,
                        "arguments": "",
                        "status": "in_progress"
                    }
                });
                emit_response_event(socket, ws_mode, "response.output_item.added", &added).await?;
                let delta = json!({
                    "type": "response.function_call_arguments.delta",
                    "sequence_number": next_seq(),
                    "item_id": fc_id,
                    "output_index": fc_idx,
                    "delta": tc.function.arguments
                });
                emit_response_event(socket, ws_mode, "response.function_call_arguments.delta", &delta).await?;
                let adone = json!({
                    "type": "response.function_call_arguments.done",
                    "sequence_number": next_seq(),
                    "item_id": fc_id,
                    "output_index": fc_idx,
                    "arguments": tc.function.arguments
                });
                emit_response_event(socket, ws_mode, "response.function_call_arguments.done", &adone).await?;
                let idone = json!({
                    "type": "response.output_item.done",
                    "sequence_number": next_seq(),
                    "output_index": fc_idx,
                    "item": {
                        "id": fc_id,
                        "type": "function_call",
                        "call_id": tc.id,
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                        "status": "completed"
                    }
                });
                emit_response_event(socket, ws_mode, "response.output_item.done", &idone).await?;
            }
            final_output.push(json!({
                "id": fc_id,
                "type": "function_call",
                "call_id": tc.id,
                "name": tc.function.name,
                "arguments": tc.function.arguments,
                "status": "completed"
            }));
        }
    }

    let response_obj = json!({
        "id": resp_id,
        "object": "response",
        "status": "completed",
        "model": model_name,
        "output": final_output,
        "usage": {
            "input_tokens": prompt_len,
            "output_tokens": comp_toks,
            "total_tokens": prompt_len + comp_toks,
            "input_tokens_details": { "cached_tokens": cached_tokens },
            "output_tokens_details": { "reasoning_tokens": parsed.reasoning_tokens }
        }
    });

    if streaming {
        let done_ev = json!({
            "type": "response.completed",
            "sequence_number": next_seq(),
            "response": response_obj
        });
        emit_response_event(socket, ws_mode, "response.completed", &done_ev).await?;
    } else {
        let resp = json_http_response("200 OK", &response_obj.to_string());
        socket.write_all(resp.as_bytes()).await?;
    }

    let mut asst_msg = serde_json::Map::new();
    asst_msg.insert("role".to_string(), Value::String("assistant".to_string()));
    if let Some(rc) = parsed.reasoning_content {
        asst_msg.insert("reasoning_content".to_string(), Value::String(rc));
    }
    asst_msg.insert(
        "content".to_string(),
        Value::String(parsed.content.unwrap_or_default()),
    );
    if !parsed.tool_calls.is_empty() {
        let tcs: Vec<Value> = parsed
            .tool_calls
            .iter()
            .map(|tc| {
                json!({
                    "id": tc.id,
                    "type": "function",
                    "function": { "name": tc.function.name, "arguments": tc.function.arguments }
                })
            })
            .collect();
        asst_msg.insert("tool_calls".to_string(), Value::Array(tcs));
    }
    messages.push(Value::Object(asst_msg));
    Ok((resp_id, messages))
}

async fn handle_live_gpu_responses_http(
    socket: &mut TcpStream,
    cfg: &ServerConfig,
    live: &Arc<LiveRuntime>,
    head: &ParsedHeaders,
    body: &str,
) -> anyhow::Result<()> {
    let v: Value = match serde_json::from_str(body) {
        Ok(v) => v,
        Err(err) => {
            let resp = json_http_response(
                "400 Bad Request",
                &json!({ "error": { "message": format!("invalid json: {err}") } }).to_string(),
            );
            socket.write_all(resp.as_bytes()).await?;
            return Ok(());
        }
    };
    let http_stream = v.get("stream").and_then(|x| x.as_bool()).unwrap_or(false);
    let prior_owned = v
        .get("previous_response_id")
        .and_then(|x| x.as_str())
        .and_then(|pid| {
            live.response_history
                .lock()
                .ok()
                .and_then(|h| h.get(&head.tenant_id, pid))
        });
    let (rid, updated_msgs) = run_live_responses_stream(
        socket,
        cfg,
        live,
        &v,
        ResponsesStreamOpts {
            tenant_id: &head.tenant_id,
            zdr: head.zdr,
            ws_mode: false,
            http_stream,
            prior_messages: prior_owned.as_deref(),
        },
    )
    .await?;
    if !head.zdr
        && !updated_msgs.is_empty()
        && let Ok(mut h) = live.response_history.lock()
    {
        h.insert(&head.tenant_id, rid, updated_msgs);
    }
    Ok(())
}

async fn handle_responses_ws(
    socket: &mut TcpStream,
    cfg: &ServerConfig,
    live_runtime: Option<&Arc<LiveRuntime>>,
    tenant_id: &str,
    zdr: bool,
) -> anyhow::Result<()> {
    let mut assembler = WsFrameAssembler::default();
    let mut read_buf = vec![0u8; 64 * 1024];
    let mut history: std::collections::HashMap<String, Vec<Value>> =
        std::collections::HashMap::new();

    loop {
        let n = socket.read(&mut read_buf).await?;
        if n == 0 {
            break;
        }
        assembler.push_bytes(&read_buf[..n]);
        loop {
            let frame = match assembler.next_frame() {
                Ok(Some(f)) => f,
                Ok(None) => break,
                Err(WsAssembleError::MessageTooLarge) => {
                    let _ = socket.write_all(&encode_ws_close_code(1009)).await;
                    return Ok(());
                }
                Err(WsAssembleError::ProtocolError) => {
                    let _ = socket.write_all(&encode_ws_close_code(1002)).await;
                    return Ok(());
                }
            };
            match frame.opcode {
                WsOpcode::Close => {
                    let _ = socket
                        .write_all(&encode_server_frame(WsOpcode::Close, &[]))
                        .await;
                    return Ok(());
                }
                WsOpcode::Ping => {
                    let _ = socket
                        .write_all(&encode_server_frame(WsOpcode::Pong, &frame.payload))
                        .await;
                }
                WsOpcode::Text => {
                    let Ok(v) = serde_json::from_slice::<Value>(&frame.payload) else {
                        continue;
                    };
                    if v.get("type").and_then(|t| t.as_str()) != Some("response.create") {
                        continue;
                    }
                    let prior = v
                        .get("previous_response_id")
                        .and_then(|x| x.as_str())
                        .and_then(|pid| history.get(pid))
                        .map(|m| m.as_slice());
                    if let Some(live) = live_runtime {
                        let prior_shared = if prior.is_none() {
                            v.get("previous_response_id")
                                .and_then(|x| x.as_str())
                                .and_then(|pid| {
                                    live.response_history
                                        .lock()
                                        .ok()
                                        .and_then(|h| h.get(tenant_id, pid))
                                })
                        } else {
                            None
                        };
                        let (rid, updated_msgs) = run_live_responses_stream(
                            socket,
                            cfg,
                            live,
                            &v,
                            ResponsesStreamOpts {
                                tenant_id,
                                zdr,
                                ws_mode: true,
                                http_stream: true,
                                prior_messages: prior.or(prior_shared.as_deref()),
                            },
                        )
                        .await?;
                        if !zdr && !updated_msgs.is_empty() {
                            if let Ok(mut h) = live.response_history.lock() {
                                h.insert(tenant_id, rid.clone(), updated_msgs.clone());
                            }
                            history.insert(rid, updated_msgs);
                        }
                    } else {
                        let rid = next_id("resp");
                        let created = json!({
                            "type": "response.created",
                            "sequence_number": 0,
                            "response": { "id": rid, "object": "response", "status": "in_progress", "model": cfg.model_alias, "output": [] }
                        });
                        emit_response_event(socket, true, "response.created", &created).await?;
                        let done = json!({
                            "type": "response.completed",
                            "sequence_number": 1,
                            "response": { "id": rid, "object": "response", "status": "completed", "model": cfg.model_alias, "output": [] }
                        });
                        emit_response_event(socket, true, "response.completed", &done).await?;
                    }
                }
                _ => {}
            }
        }
    }
    Ok(())
}

async fn handle_realtime_ws(
    socket: &mut TcpStream,
    cfg: &ServerConfig,
    live_runtime: Option<&Arc<LiveRuntime>>,
    ref_model: &Arc<MiniNemoChonkModel>,
    tenant_id: &str,
    zdr: bool,
) -> anyhow::Result<()> {
    let created = json!({
        "type": "session.created",
        "session": {
            "id": next_id("sess"),
            "model": cfg.model_alias,
            "max_seq_len": cfg.context_preset.tokens(),
        },
        "capabilities": ["live_typing", "incremental_prefill", "cancel"]
    })
    .to_string();
    socket
        .write_all(&encode_server_text_frame(&created))
        .await?;

    let mut assembler = WsFrameAssembler::default();
    let mut read_buf = vec![0u8; 64 * 1024];

    let mut instructions = String::new();
    let mut staged_messages: Vec<Value> = Vec::new();
    let mut staged_tools: Option<Vec<Value>> = None;
    let mut staged_prefix_tokens: Option<Arc<[u32]>> = None;
    let mut effort = ReasoningEffort::High;
    let mut default_max_tokens = 2048usize;
    let mut default_temp = MISTRAL_RECOMMENDED_TEMPERATURE;
    let mut live_typing_enabled = true;
    let mut draft_text = String::new();
    let mut committed_text = String::new();
    let mut prefetched_tokens = 0usize;
    let (warm_ack_tx, mut warm_ack_rx) =
        tokio_mpsc::unbounded_channel::<crate::live_gpu_ffi::WarmPrefixAck>();

    loop {
        let n = tokio::select! {
            res = socket.read(&mut read_buf) => res?,
            Some(ack) = warm_ack_rx.recv() => {
                let frame = format_prefix_warmed_frame(&ack);
                socket.write_all(&encode_server_text_frame(&frame)).await?;
                continue;
            }
        };
        if n == 0 {
            break;
        }
        assembler.push_bytes(&read_buf[..n]);

        loop {
            let frame = match assembler.next_frame() {
                Ok(Some(f)) => f,
                Ok(None) => break,
                Err(WsAssembleError::MessageTooLarge) => {
                    let _ = socket.write_all(&encode_ws_close_code(1009)).await;
                    return Ok(());
                }
                Err(WsAssembleError::ProtocolError) => {
                    let _ = socket.write_all(&encode_ws_close_code(1002)).await;
                    return Ok(());
                }
            };
            match frame.opcode {
                WsOpcode::Close => {
                    let _ = socket.write_all(&encode_server_frame(WsOpcode::Close, &[])).await;
                    return Ok(());
                }
                WsOpcode::Ping => {
                    let _ = socket
                        .write_all(&encode_server_frame(WsOpcode::Pong, &frame.payload))
                        .await;
                }
                WsOpcode::Text => {
                    let Ok(v) = serde_json::from_slice::<Value>(&frame.payload) else {
                        continue;
                    };
                    let ev_type = v.get("type").and_then(|t| t.as_str()).unwrap_or("");
                    match ev_type {
                        "session.update" => {
                            if let Some(s) = v.get("session") {
                                if let Some(ins) = s.get("instructions").and_then(|x| x.as_str()) {
                                    instructions = ins.to_string();
                                }
                                if let Some(msgs) = s.get("messages").and_then(|x| x.as_array()) {
                                    staged_messages = msgs.clone();
                                }
                                if let Some(tools) = s.get("tools").and_then(|x| x.as_array()) {
                                    staged_tools = Some(tools.clone());
                                }
                                if let Some(eff) =
                                    s.get("reasoning_effort").and_then(|x| x.as_str())
                                    && let Some(e) = ReasoningEffort::parse(eff)
                                {
                                    effort = e;
                                }
                                if let Some(mt) = s.get("max_output_tokens").and_then(|x| x.as_u64())
                                {
                                    default_max_tokens = (mt as usize).clamp(1, 32_768);
                                }
                                if let Some(t) = s.get("temperature").and_then(|x| x.as_f64()) {
                                    default_temp = t as f32;
                                }
                                if let Some(lt) = s
                                    .get("live_typing")
                                    .and_then(|x| x.get("enabled"))
                                    .and_then(|x| x.as_bool())
                                {
                                    live_typing_enabled = lt;
                                }
                            }
                            let ack = json!({ "type": "session.updated" }).to_string();
                            socket.write_all(&encode_server_text_frame(&ack)).await?;
                            if !zdr
                                && (!instructions.is_empty()
                                    || !staged_messages.is_empty()
                                    || staged_tools.is_some())
                                && let Some(live) = live_runtime
                            {
                                let msgs = build_session_prefix_messages(
                                    &instructions,
                                    &staged_messages,
                                    "",
                                );
                                let tools_c = staged_tools.clone();
                                let tok_c = Arc::clone(&live.tokenizer);
                                let tenant_c = tenant_id.to_string();
                                let (toks, ph) = tokio::task::spawn_blocking(move || {
                                    let t = render_openai_messages_mistral_v15(
                                        &tok_c,
                                        &msgs,
                                        tools_c.as_deref(),
                                        effort,
                                        false,
                                    );
                                    let aligned = (t.len() / 64) * 64;
                                    let h = (aligned >= 64).then(|| {
                                        rolling_tenant_prefix_hashes_64_vision_with_end(
                                            &tenant_c,
                                            &t[..aligned],
                                            &[],
                                            &[],
                                        )
                                    });
                                    (t, h)
                                })
                                .await?;
                                staged_prefix_tokens = Some(Arc::from(toks.as_slice()));
                                let aligned = (toks.len() / 64) * 64;
                                if aligned > prefetched_tokens {
                                    prefetched_tokens = aligned;
                                }
                                let rx = live.worker.warm_prefix_with_hashes(
                                    tenant_id.to_string(),
                                    toks,
                                    ph,
                                );
                                spawn_ws_warm_ack(warm_ack_tx.clone(), rx);
                            }
                        }
                        "prefix.warm" | "cache.warm" => {
                            if let Some((msgs, tools, warm_eff)) =
                                parse_universal_warm_payload(&v, effort)
                            {
                                if v.get("messages").is_some()
                                    || v.get("system").is_some()
                                    || v.get("instructions").is_some()
                                {
                                    staged_messages = msgs.clone();
                                }
                                if tools.is_some() {
                                    staged_tools = tools.clone();
                                }
                                effort = warm_eff;
                                if !zdr
                                    && let Some(live) = live_runtime
                                {
                                    let has_prompt = v
                                        .get("prompt")
                                        .and_then(|x| x.as_str())
                                        .is_some_and(|p| !p.is_empty());
                                    let strip_end = v
                                        .get("strip_trailing_inst_end")
                                        .and_then(|x| x.as_bool())
                                        .unwrap_or(false);
                                    let tok_c = Arc::clone(&live.tokenizer);
                                    let tenant_c = tenant_id.to_string();
                                    let (toks, ph) = tokio::task::spawn_blocking(move || {
                                        let t = render_openai_messages_mistral_v15(
                                            &tok_c,
                                            &msgs,
                                            tools.as_deref(),
                                            warm_eff,
                                            strip_end,
                                        );
                                        let aligned = (t.len() / 64) * 64;
                                        let h = (aligned >= 64).then(|| {
                                            rolling_tenant_prefix_hashes_64_vision_with_end(
                                                &tenant_c,
                                                &t[..aligned],
                                                &[],
                                                &[],
                                            )
                                        });
                                        (t, h)
                                    })
                                    .await?;
                                    if !has_prompt && !strip_end {
                                        staged_prefix_tokens = Some(Arc::from(toks.as_slice()));
                                    }
                                    let acking = json!({
                                        "type": "prefix.warming",
                                        "prefix_tokens": toks.len()
                                    })
                                    .to_string();
                                    socket.write_all(&encode_server_text_frame(&acking)).await?;
                                    let rx = live.worker.warm_prefix_with_hashes(
                                        tenant_id.to_string(),
                                        toks,
                                        ph,
                                    );
                                    spawn_ws_warm_ack(warm_ack_tx.clone(), rx);
                                } else {
                                    let skipped = format_prefix_warmed_frame(
                                        &crate::live_gpu_ffi::WarmPrefixAck {
                                            status: if zdr {
                                                "skipped_zdr"
                                            } else {
                                                "skipped_no_gpu"
                                            },
                                            prefix_tokens: 0,
                                            aligned_tokens: 0,
                                            cached_tokens: 0,
                                            cache_hit: false,
                                            elapsed_ms: 0.0,
                                        },
                                    );
                                    socket.write_all(&encode_server_text_frame(&skipped)).await?;
                                }
                            }
                        }
                        "input_buffer.append" | "input_text_buffer.append" => {
                            if let Some(delta) = v.get("delta").and_then(|x| x.as_str()) {
                                draft_text.push_str(delta);
                                if live_typing_enabled
                                    && !zdr
                                    && let Some(live) = live_runtime
                                {
                                    let tok_c = Arc::clone(&live.tokenizer);
                                    let tenant_c = tenant_id.to_string();
                                    let prefix_opt = staged_prefix_tokens.clone();
                                    let draft_c = draft_text.clone();
                                    let ins_c = instructions.clone();
                                    let msgs_opt = if prefix_opt.is_none() {
                                        Some(build_session_prefix_messages(
                                            &ins_c,
                                            &staged_messages,
                                            &draft_c,
                                        ))
                                    } else {
                                        None
                                    };
                                    let tools_opt = if prefix_opt.is_none() {
                                        staged_tools.clone()
                                    } else {
                                        None
                                    };
                                    let (toks, ph) = tokio::task::spawn_blocking(move || {
                                        let t = if let Some(prefix) = prefix_opt {
                                            let mut v = Vec::with_capacity(prefix.len() + draft_c.len() / 2 + 4);
                                            v.extend_from_slice(&prefix);
                                            if !draft_c.is_empty() {
                                                v.push(INST_START_TOKEN_ID);
                                                v.extend_from_slice(&tok_c.encode(&draft_c));
                                            }
                                            v
                                        } else {
                                            render_openai_messages_mistral_v15(
                                                &tok_c,
                                                msgs_opt.as_deref().unwrap_or(&[]),
                                                tools_opt.as_deref(),
                                                effort,
                                                true,
                                            )
                                        };
                                        let aligned = (t.len() / 64) * 64;
                                        let h = (aligned >= 64).then(|| {
                                            rolling_tenant_prefix_hashes_64_vision_with_end(
                                                &tenant_c,
                                                &t[..aligned],
                                                &[],
                                                &[],
                                            )
                                        });
                                        (t, h)
                                    })
                                    .await?;
                                    let aligned = (toks.len() / 64) * 64;
                                    if aligned > prefetched_tokens {
                                        prefetched_tokens = aligned;
                                        let rx = live.worker.warm_prefix_with_hashes(
                                            tenant_id.to_string(),
                                            toks,
                                            ph,
                                        );
                                        spawn_ws_warm_ack(warm_ack_tx.clone(), rx);
                                    }
                                }
                            }
                            let ack = json!({ "type": "input_buffer.ack" }).to_string();
                            socket.write_all(&encode_server_text_frame(&ack)).await?;
                        }
                        "input_buffer.set" | "input_text_buffer.set" => {
                            if let Some(text) = v.get("text").and_then(|x| x.as_str()) {
                                draft_text = text.to_string();
                                if live_typing_enabled
                                    && !zdr
                                    && let Some(live) = live_runtime
                                {
                                    let tok_c = Arc::clone(&live.tokenizer);
                                    let tenant_c = tenant_id.to_string();
                                    let prefix_opt = staged_prefix_tokens.clone();
                                    let draft_c = draft_text.clone();
                                    let ins_c = instructions.clone();
                                    let msgs_opt = if prefix_opt.is_none() {
                                        Some(build_session_prefix_messages(
                                            &ins_c,
                                            &staged_messages,
                                            &draft_c,
                                        ))
                                    } else {
                                        None
                                    };
                                    let tools_opt = if prefix_opt.is_none() {
                                        staged_tools.clone()
                                    } else {
                                        None
                                    };
                                    let (toks, ph) = tokio::task::spawn_blocking(move || {
                                        let t = if let Some(prefix) = prefix_opt {
                                            let mut v = Vec::with_capacity(prefix.len() + draft_c.len() / 2 + 4);
                                            v.extend_from_slice(&prefix);
                                            if !draft_c.is_empty() {
                                                v.push(INST_START_TOKEN_ID);
                                                v.extend_from_slice(&tok_c.encode(&draft_c));
                                            }
                                            v
                                        } else {
                                            render_openai_messages_mistral_v15(
                                                &tok_c,
                                                msgs_opt.as_deref().unwrap_or(&[]),
                                                tools_opt.as_deref(),
                                                effort,
                                                true,
                                            )
                                        };
                                        let aligned = (t.len() / 64) * 64;
                                        let h = (aligned >= 64).then(|| {
                                            rolling_tenant_prefix_hashes_64_vision_with_end(
                                                &tenant_c,
                                                &t[..aligned],
                                                &[],
                                                &[],
                                            )
                                        });
                                        (t, h)
                                    })
                                    .await?;
                                    let aligned = (toks.len() / 64) * 64;
                                    if aligned >= 64 {
                                        prefetched_tokens = aligned;
                                        let rx = live.worker.warm_prefix_with_hashes(
                                            tenant_id.to_string(),
                                            toks,
                                            ph,
                                        );
                                        spawn_ws_warm_ack(warm_ack_tx.clone(), rx);
                                    }
                                }
                            }
                            let ack = json!({ "type": "input_buffer.ack" }).to_string();
                            socket.write_all(&encode_server_text_frame(&ack)).await?;
                        }
                        "input_buffer.clear" | "input_text_buffer.clear" => {
                            let discarded = prefetched_tokens;
                            draft_text.clear();
                            prefetched_tokens = 0;
                            let ack = json!({
                                "type": "input_buffer.cleared",
                                "discarded_prefill_tokens": discarded
                            })
                            .to_string();
                            socket.write_all(&encode_server_text_frame(&ack)).await?;
                        }
                        "input_buffer.commit" | "input_text_buffer.commit" => {
                            if let Some(text) = v.get("text").and_then(|x| x.as_str()) {
                                committed_text = text.to_string();
                            } else {
                                committed_text = std::mem::take(&mut draft_text);
                            }
                            draft_text.clear();
                            let wasted = 0usize;
                            prefetched_tokens = 0;
                            let ack = json!({
                                "type": "input_buffer.committed",
                                "wasted_prefill_tokens": wasted
                            })
                            .to_string();
                            socket.write_all(&encode_server_text_frame(&ack)).await?;
                        }
                        "response.create" => {
                            let resp_id = next_id("resp");
                            let resp_obj = v.get("response");
                            let max_tokens = resp_obj
                                .and_then(|r| r.get("max_output_tokens"))
                                .and_then(|x| x.as_u64())
                                .map(|x| (x as usize).clamp(1, 32_768))
                                .unwrap_or(default_max_tokens);
                            let temp = resp_obj
                                .and_then(|r| r.get("temperature"))
                                .and_then(|x| x.as_f64())
                                .map(|x| x as f32)
                                .unwrap_or(default_temp);

                            let created_ev = json!({
                                "type": "response.created",
                                "response": { "id": resp_id, "status": "in_progress" }
                            })
                            .to_string();
                            socket
                                .write_all(&encode_server_text_frame(&created_ev))
                                .await?;

                            let prompt_text = if !committed_text.is_empty() {
                                committed_text.clone()
                            } else {
                                draft_text.clone()
                            };

                            if let Some(live) = live_runtime {
                                let do_hash = !zdr
                                    && live.worker.engine().prefix_cache_mode()
                                        != PrefixCacheMode::Off;
                                let tenant_for_hash = tenant_id.to_string();
                                let msgs = build_session_prefix_messages(
                                    &instructions,
                                    &staged_messages,
                                    &prompt_text,
                                );
                                let tools_c = staged_tools.clone();
                                let tok_c = Arc::clone(&live.tokenizer);
                                let (prompt_tokens, precomputed_hashes) =
                                    tokio::task::spawn_blocking(move || {
                                        let toks = render_openai_messages_mistral_v15(
                                            &tok_c,
                                            &msgs,
                                            tools_c.as_deref(),
                                            effort,
                                            false,
                                        );
                                        let ph = do_hash.then(|| {
                                            rolling_tenant_prefix_hashes_64_vision_with_end(
                                                &tenant_for_hash,
                                                &toks,
                                                &[],
                                                &[],
                                            )
                                        });
                                        (toks, ph)
                                    })
                                    .await?;
                                let cancel = Arc::new(AtomicBool::new(false));
                                let _guard = CancelGuard(Arc::clone(&cancel));
                                let (tx, mut rx) = tokio_mpsc::unbounded_channel();
                                live.worker.submit(LiveJobRequest {
                                    prompt_tokens,
                                    img_positions: Vec::new(),
                                    img_embeds_bf16: Vec::new(),
                                    tenant_id: tenant_id.to_string(),
                                    allow_cache: !zdr,
                                    precomputed_hashes,
                                    sampling: LiveSamplingParams {
                                        temperature: temp,
                                        top_p: MISTRAL_RECOMMENDED_TOP_P,
                                        min_p: MISTRAL_RECOMMENDED_MIN_P,
                                        seed: default_request_seed(),
                                    },
                                    max_tokens,
                                    enable_mtp: cfg.enable_mtp,
                                    cancel: Arc::clone(&cancel),
                                    tx,
                                })?;

                                let mut parser = MistralV15OutputParser::new();
                                let mut utf8_dec = Utf8StreamDecoder::default();
                                let mut cancelled = false;
                                let mut failed_err: Option<String> = None;

                                loop {
                                    tokio::select! {
                                        biased;
                                        rd = socket.read(&mut read_buf) => {
                                            match rd {
                                                Ok(0) | Err(_) => {
                                                    cancel.store(true, Ordering::Relaxed);
                                                    return Ok(());
                                                }
                                                Ok(m) => {
                                                    assembler.push_bytes(&read_buf[..m]);
                                                    loop {
                                                        let f = match assembler.next_frame() {
                                                            Ok(Some(f)) => f,
                                                            Ok(None) => break,
                                                            Err(WsAssembleError::MessageTooLarge) => {
                                                                cancel.store(true, Ordering::Relaxed);
                                                                let _ = socket.write_all(&encode_ws_close_code(1009)).await;
                                                                return Ok(());
                                                            }
                                                            Err(WsAssembleError::ProtocolError) => {
                                                                cancel.store(true, Ordering::Relaxed);
                                                                let _ = socket.write_all(&encode_ws_close_code(1002)).await;
                                                                return Ok(());
                                                            }
                                                        };
                                                        if f.opcode == WsOpcode::Close {
                                                            cancel.store(true, Ordering::Relaxed);
                                                            return Ok(());
                                                        }
                                                        if f.opcode == WsOpcode::Text
                                                            && let Ok(cv) = serde_json::from_slice::<Value>(&f.payload)
                                                            && cv.get("type").and_then(|t| t.as_str()) == Some("response.cancel")
                                                        {
                                                            cancelled = true;
                                                            cancel.store(true, Ordering::Relaxed);
                                                            break;
                                                        }
                                                    }
                                                    if cancelled {
                                                        break;
                                                    }
                                                }
                                            }
                                        }
                                        ev = rx.recv() => {
                                            match ev {
                                                Some(LiveJobEvent::Token(tok)) => {
                                                    let piece = if tok < 1000 {
                                                        utf8_dec.flush_remaining()
                                                    } else {
                                                        utf8_dec.push_bytes(live.tokenizer.decode_token_bytes(tok))
                                                    };
                                                    match parser.push_token(tok, &piece) {
                                                        MistralStreamChunk::Reasoning(txt) if !txt.is_empty() => {
                                                            let ev = json!({
                                                                "type": "response.reasoning_text.delta",
                                                                "response_id": resp_id,
                                                                "delta": txt
                                                            }).to_string();
                                                            socket.write_all(&encode_server_text_frame(&ev)).await?;
                                                        }
                                                        MistralStreamChunk::Content(txt) if !txt.is_empty() => {
                                                            let ev = json!({
                                                                "type": "response.output_text.delta",
                                                                "response_id": resp_id,
                                                                "delta": txt
                                                            }).to_string();
                                                            socket.write_all(&encode_server_text_frame(&ev)).await?;
                                                        }
                                                        MistralStreamChunk::Done => break,
                                                        _ => {}
                                                    }
                                                }
                                                Some(LiveJobEvent::Done)
                                                | Some(LiveJobEvent::Stopped)
                                                | None => break,
                                                Some(LiveJobEvent::Error(err)) => {
                                                    failed_err = Some(err);
                                                    break;
                                                }
                                                Some(LiveJobEvent::PrefillReady { .. }) => {}
                                            }
                                        }
                                    }
                                }

                                if let Some(ref err) = failed_err {
                                    let err_ev = json!({
                                        "type": "error",
                                        "error": { "message": err, "type": "server_error" }
                                    })
                                    .to_string();
                                    let _ = socket.write_all(&encode_server_text_frame(&err_ev)).await;
                                }
                                let status = if failed_err.is_some() {
                                    "failed"
                                } else if cancelled {
                                    "cancelled"
                                } else {
                                    "completed"
                                };
                                let done_ev = json!({
                                    "type": "response.done",
                                    "response": { "id": resp_id, "status": status }
                                })
                                .to_string();
                                socket
                                    .write_all(&encode_server_text_frame(&done_ev))
                                    .await?;
                            } else {
                                let mut cancelled = false;
                                if let Ok(Ok(m)) =
                                    tokio::time::timeout(Duration::from_millis(25), socket.read(&mut read_buf))
                                        .await
                                    && m > 0
                                {
                                    assembler.push_bytes(&read_buf[..m]);
                                    while let Ok(Some(f)) = assembler.next_frame() {
                                        if f.opcode == WsOpcode::Text
                                            && let Ok(cv) = serde_json::from_slice::<Value>(&f.payload)
                                            && cv.get("type").and_then(|t| t.as_str()) == Some("response.cancel")
                                        {
                                            cancelled = true;
                                        }
                                    }
                                }
                                if !cancelled {
                                    let _ = ref_model.generate_greedy_plain(&[1, 3, 4], 4);
                                    let delta = json!({
                                        "type": "response.output_text.delta",
                                        "response_id": resp_id,
                                        "delta": format!("OK ({})", prompt_text.len())
                                    })
                                    .to_string();
                                    socket
                                        .write_all(&encode_server_text_frame(&delta))
                                        .await?;
                                }
                                let status = if cancelled { "cancelled" } else { "completed" };
                                let done_ev = json!({
                                    "type": "response.done",
                                    "response": { "id": resp_id, "status": status }
                                })
                                .to_string();
                                socket
                                    .write_all(&encode_server_text_frame(&done_ev))
                                    .await?;
                            }
                        }
                        "response.cancel" => {
                            let done_ev = json!({
                                "type": "response.done",
                                "response": { "status": "cancelled" }
                            })
                            .to_string();
                            socket
                                .write_all(&encode_server_text_frame(&done_ev))
                                .await?;
                        }
                        _ => {}
                    }
                }
                _ => {}
            }
        }
    }
    Ok(())
}

fn build_realtime_messages(instructions: &str, user_text: &str) -> Vec<Value> {
    let mut msgs = Vec::new();
    if !instructions.is_empty() {
        msgs.push(json!({ "role": "system", "content": instructions }));
    }
    msgs.push(json!({ "role": "user", "content": user_text }));
    msgs
}

fn build_session_prefix_messages(
    instructions: &str,
    staged_messages: &[Value],
    user_text: &str,
) -> Vec<Value> {
    if staged_messages.is_empty() {
        return build_realtime_messages(instructions, user_text);
    }
    let mut out = staged_messages.to_vec();
    if !instructions.is_empty()
        && !out
            .first()
            .and_then(|m| m.get("role"))
            .and_then(|r| r.as_str())
            .is_some_and(|r| r == "system")
    {
        out.insert(0, json!({ "role": "system", "content": instructions }));
    }
    if !user_text.is_empty() {
        out.push(json!({ "role": "user", "content": user_text }));
    }
    out
}

pub fn parse_universal_warm_payload(
    v: &Value,
    default_effort: ReasoningEffort,
) -> Option<(Vec<Value>, Option<Vec<Value>>, ReasoningEffort)> {
    let ev = v.get("type").and_then(|x| x.as_str()).unwrap_or("");
    if ev != "prefix.warm" && ev != "cache.warm" {
        return None;
    }
    let eff = v
        .get("reasoning_effort")
        .and_then(|x| x.as_str())
        .and_then(ReasoningEffort::parse)
        .unwrap_or(default_effort);
    let tools = v.get("tools").and_then(|x| x.as_array()).cloned();
    let mut msgs: Vec<Value> = v
        .get("messages")
        .and_then(|x| x.as_array())
        .cloned()
        .unwrap_or_default();
    if let Some(sys) = v
        .get("system")
        .or_else(|| v.get("instructions"))
        .and_then(|x| x.as_str())
        && !sys.is_empty()
    {
        msgs.insert(0, json!({ "role": "system", "content": sys }));
    }
    if let Some(prompt) = v.get("prompt").and_then(|x| x.as_str())
        && !prompt.is_empty()
    {
        msgs.push(json!({ "role": "user", "content": prompt }));
    }
    if msgs.is_empty() && tools.is_none() {
        return None;
    }
    Some((msgs, tools, eff))
}

pub fn format_prefix_warmed_frame(ack: &crate::live_gpu_ffi::WarmPrefixAck) -> String {
    json!({
        "type": "prefix.warmed",
        "status": ack.status,
        "prefix_tokens": ack.prefix_tokens,
        "aligned_tokens": ack.aligned_tokens,
        "cached_tokens": ack.cached_tokens,
        "cache_hit": ack.cache_hit,
        "elapsed_ms": ack.elapsed_ms,
    })
    .to_string()
}

fn spawn_ws_warm_ack(
    tx_out: tokio_mpsc::UnboundedSender<crate::live_gpu_ffi::WarmPrefixAck>,
    rx: tokio::sync::oneshot::Receiver<crate::live_gpu_ffi::WarmPrefixAck>,
) {
    tokio::spawn(async move {
        if let Ok(ack) = rx.await {
            let _ = tx_out.send(ack);
        }
    });
}

async fn handle_opencode_prefill_ws(
    socket: &mut TcpStream,
    cfg: &ServerConfig,
    live_runtime: Option<&Arc<LiveRuntime>>,
    tenant_id: &str,
    zdr: bool,
) -> anyhow::Result<()> {
    let mut oc_handler = OpenCodeWsPrefillHandler::new(
        cfg.model_alias.clone(),
        PromptCacheConfig::pro6000_default(),
    );
    let ready = encode_server_text_frame(&oc_handler.ready_banner());
    socket.write_all(&ready).await?;

    let mut assembler = WsFrameAssembler::default();
    let mut read_buf = vec![0u8; 64 * 1024];
    let mut session = WsPrefillSession::new();
    let mut staged_messages: Vec<Value> = Vec::new();
    let mut staged_tools: Option<Vec<Value>> = None;
    let mut staged_prefix_tokens: Option<Arc<[u32]>> = None;
    let mut staged_effort = ReasoningEffort::High;
    let (warm_ack_tx, mut warm_ack_rx) =
        tokio_mpsc::unbounded_channel::<crate::live_gpu_ffi::WarmPrefixAck>();

    loop {
        let m = tokio::select! {
            res = socket.read(&mut read_buf) => res?,
            Some(ack) = warm_ack_rx.recv() => {
                let frame = format_prefix_warmed_frame(&ack);
                socket.write_all(&encode_server_text_frame(&frame)).await?;
                continue;
            }
        };
        if m == 0 {
            break;
        }
        assembler.push_bytes(&read_buf[..m]);

        loop {
            let frame = match assembler.next_frame() {
                Ok(Some(f)) => f,
                Ok(None) => break,
                Err(WsAssembleError::MessageTooLarge) => {
                    let _ = socket.write_all(&encode_ws_close_code(1009)).await;
                    return Ok(());
                }
                Err(WsAssembleError::ProtocolError) => {
                    let _ = socket.write_all(&encode_ws_close_code(1002)).await;
                    return Ok(());
                }
            };
            match frame.opcode {
                WsOpcode::Close => {
                    let _ = socket.write_all(&encode_server_frame(WsOpcode::Close, &[])).await;
                    return Ok(());
                }
                WsOpcode::Ping => {
                    let _ = socket
                        .write_all(&encode_server_frame(WsOpcode::Pong, &frame.payload))
                        .await;
                }
                WsOpcode::Text => {
                    if let Ok(oc_msg) = serde_json::from_slice::<OpenCodeWsMessage>(&frame.payload)
                    {
                        if !zdr && let Some(live) = live_runtime {
                            let warm_job: Option<(Vec<u32>, Option<crate::live_gpu_ffi::PrecomputedPrefixHashes>)> =
                                match &oc_msg {
                                    OpenCodeWsMessage::System {
                                        messages,
                                        tools,
                                        reasoning_effort,
                                        ..
                                    } => {
                                        staged_messages = messages.clone();
                                        staged_tools = tools.clone();
                                        staged_effort = reasoning_effort
                                            .as_deref()
                                            .and_then(ReasoningEffort::parse)
                                            .unwrap_or(ReasoningEffort::High);
                                        let msgs_c = staged_messages.clone();
                                        let tools_c = staged_tools.clone();
                                        let eff_c = staged_effort;
                                        let tok_c = Arc::clone(&live.tokenizer);
                                        let tenant_c = tenant_id.to_string();
                                        let (toks, ph) = tokio::task::spawn_blocking(move || {
                                            let t = render_openai_messages_mistral_v15(
                                                &tok_c,
                                                &msgs_c,
                                                tools_c.as_deref(),
                                                eff_c,
                                                false,
                                            );
                                            let aligned = (t.len() / 64) * 64;
                                            let h = (aligned >= 64).then(|| {
                                                rolling_tenant_prefix_hashes_64_vision_with_end(
                                                    &tenant_c,
                                                    &t[..aligned],
                                                    &[],
                                                    &[],
                                                )
                                            });
                                            (t, h)
                                        })
                                        .await?;
                                        staged_prefix_tokens = Some(Arc::from(toks.as_slice()));
                                        Some((toks, ph))
                                    }
                                    OpenCodeWsMessage::Draft { text, .. } => {
                                        let tok_c = Arc::clone(&live.tokenizer);
                                        let tenant_c = tenant_id.to_string();
                                        let prefix_opt = staged_prefix_tokens.clone();
                                        let text_c = text.clone();
                                        let eff_c = staged_effort;
                                        let msgs_opt = if prefix_opt.is_none() {
                                            let mut full = staged_messages.clone();
                                            full.push(json!({"role": "user", "content": text_c}));
                                            Some(full)
                                        } else {
                                            None
                                        };
                                        let tools_opt = if prefix_opt.is_none() {
                                            staged_tools.clone()
                                        } else {
                                            None
                                        };
                                        let (toks, ph) = tokio::task::spawn_blocking(move || {
                                            let t = if let Some(prefix) = prefix_opt {
                                                let mut v = Vec::with_capacity(
                                                    prefix.len() + text_c.len() / 2 + 4,
                                                );
                                                v.extend_from_slice(&prefix);
                                                if !text_c.is_empty() {
                                                    v.push(INST_START_TOKEN_ID);
                                                    v.extend_from_slice(&tok_c.encode(&text_c));
                                                }
                                                v
                                            } else {
                                                render_openai_messages_mistral_v15(
                                                    &tok_c,
                                                    msgs_opt.as_deref().unwrap_or(&[]),
                                                    tools_opt.as_deref(),
                                                    eff_c,
                                                    true,
                                                )
                                            };
                                            let aligned = (t.len() / 64) * 64;
                                            let h = (aligned >= 64).then(|| {
                                                rolling_tenant_prefix_hashes_64_vision_with_end(
                                                    &tenant_c,
                                                    &t[..aligned],
                                                    &[],
                                                    &[],
                                                )
                                            });
                                            (t, h)
                                        })
                                        .await?;
                                        Some((toks, ph))
                                    }
                                    _ => None,
                                };
                            if let Some((toks, ph)) = warm_job {
                                let rx = live.worker.warm_prefix_with_hashes(
                                    tenant_id.to_string(),
                                    toks,
                                    ph,
                                );
                                spawn_ws_warm_ack(warm_ack_tx.clone(), rx);
                            }
                        }
                        let reply_json = oc_handler.handle_message(oc_msg);
                        if !reply_json.is_empty() {
                            let out = encode_server_text_frame(&reply_json);
                            let _ = socket.write_all(&out).await;
                        }
                    } else if let Ok(v) = serde_json::from_slice::<Value>(&frame.payload)
                        && let Some((msgs, tools, warm_eff)) =
                            parse_universal_warm_payload(&v, staged_effort)
                    {
                        if v.get("messages").is_some()
                            || v.get("system").is_some()
                            || v.get("instructions").is_some()
                        {
                            staged_messages = msgs.clone();
                        }
                        if tools.is_some() {
                            staged_tools = tools.clone();
                        }
                        staged_effort = warm_eff;
                        if !zdr
                            && let Some(live) = live_runtime
                        {
                            let has_prompt = v
                                .get("prompt")
                                .and_then(|x| x.as_str())
                                .is_some_and(|p| !p.is_empty());
                            let strip_end = v
                                .get("strip_trailing_inst_end")
                                .and_then(|x| x.as_bool())
                                .unwrap_or(false);
                            let tok_c = Arc::clone(&live.tokenizer);
                            let tenant_c = tenant_id.to_string();
                            let (toks, ph) = tokio::task::spawn_blocking(move || {
                                let t = render_openai_messages_mistral_v15(
                                    &tok_c,
                                    &msgs,
                                    tools.as_deref(),
                                    warm_eff,
                                    strip_end,
                                );
                                let aligned = (t.len() / 64) * 64;
                                let h = (aligned >= 64).then(|| {
                                    rolling_tenant_prefix_hashes_64_vision_with_end(
                                        &tenant_c,
                                        &t[..aligned],
                                        &[],
                                        &[],
                                    )
                                });
                                (t, h)
                            })
                            .await?;
                            if !has_prompt && !strip_end {
                                staged_prefix_tokens = Some(Arc::from(toks.as_slice()));
                            }
                            let acking = json!({
                                "type": "prefix.warming",
                                "prefix_tokens": toks.len()
                            })
                            .to_string();
                            let _ = socket.write_all(&encode_server_text_frame(&acking)).await;
                            let rx = live.worker.warm_prefix_with_hashes(
                                tenant_id.to_string(),
                                toks,
                                ph,
                            );
                            spawn_ws_warm_ack(warm_ack_tx.clone(), rx);
                        } else {
                            let skipped =
                                format_prefix_warmed_frame(&crate::live_gpu_ffi::WarmPrefixAck {
                                    status: if zdr {
                                        "skipped_zdr"
                                    } else {
                                        "skipped_no_gpu"
                                    },
                                    prefix_tokens: 0,
                                    aligned_tokens: 0,
                                    cached_tokens: 0,
                                    cache_hit: false,
                                    elapsed_ms: 0.0,
                                });
                            let _ = socket.write_all(&encode_server_text_frame(&skipped)).await;
                        }
                    } else if let Ok(cmd) =
                        serde_json::from_slice::<WsClientCommand>(&frame.payload)
                    {
                        let reply = handle_ws_command(&mut session, cmd);
                        let out = encode_server_text_frame(&reply);
                        let _ = socket.write_all(&out).await;
                    }
                }
                _ => {}
            }
        }
    }
    Ok(())
}

pub async fn run_server(cfg: ServerConfig) -> anyhow::Result<()> {
    let addr = format!("{}:{}", cfg.host, cfg.port);
    let listener = TcpListener::bind(&addr).await?;
    let scheduler = Arc::new(Mutex::new(Pro6000Scheduler::new(
        SchedulerConfig::default_pro6000(),
    )));
    let prompt_cache = Arc::new(Mutex::new(PromptPrefixCache::new(
        PromptCacheConfig::pro6000_default(),
    )));

    let live_runtime: Option<Arc<LiveRuntime>> =
        if let (Some(ncbin), Some(tekken)) = (&cfg.ncbin_path, &cfg.tekken_path) {
            let tekken_p = tekken.clone();
            let tok_handle = std::thread::spawn(move || TekkenTokenizer::from_file(&tekken_p));

            let nc_path = Path::new(ncbin).to_path_buf();
            let vision_weights = nc_path.with_file_name("vision_encoder.safetensors");
            let vision_worker =
                Path::new(env!("CARGO_MANIFEST_DIR")).join("scripts/vision_encoder_worker.py");
            let vis_handle = if vision_weights.exists() && vision_worker.exists() {
                Some(std::thread::spawn(move || {
                    VisionEncoderClient::spawn(&vision_worker, &vision_weights)
                }))
            } else {
                None
            };

            let eng_opt = if cuda_enabled() {
                let delta_sidecar = nc_path.with_file_name("lm_head_delta_l2.bin");
                let delta_opt = delta_sidecar.exists().then_some(delta_sidecar.as_path());
                let eng = Arc::new(LiveGpuEngine::open(
                    &nc_path,
                    delta_opt,
                    cfg.max_concurrent_slots,
                    cfg.context_preset.tokens(),
                    cfg.enable_mtp,
                )?);
                eng.set_prefix_cache_mode(cfg.prefix_cache_mode)?;
                let stats = eng.stats();
                info!(
                    boot_s = stats.boot_seconds,
                    weights_gib = stats.weights_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                    kv_pages = stats.total_kv_pages,
                    prefix_cache_mode = cfg.prefix_cache_mode.as_str(),
                    "live 53.85 GiB RTX PRO 6000 sm_120a GPU engine online"
                );
                Some(eng)
            } else {
                anyhow::bail!("--ncbin was provided but binary was compiled without --features cuda");
            };

            let tok = Arc::new(
                tok_handle
                    .join()
                    .map_err(|_| anyhow::anyhow!("tokenizer loader panicked"))??,
            );
            info!(vocab = tok.vocab_size(), "loaded native Tekken v15 tokenizer");

            let vision = match vis_handle {
                Some(h) => match h.join() {
                    Ok(Ok(v)) => {
                        info!("Pixtral 30-layer multimodal vision encoder online & warmed");
                        Some(Arc::new(v))
                    }
                    Ok(Err(err)) => {
                        warn!("vision encoder spawn failed: {err}");
                        None
                    }
                    Err(_) => {
                        warn!("vision encoder thread panicked");
                        None
                    }
                },
                None => None,
            };

            eng_opt.map(|eng| {
                let worker = Arc::new(LiveBatchWorker::spawn(eng));
                Arc::new(LiveRuntime {
                    worker,
                    tokenizer: tok,
                    vision,
                    response_history: std::sync::Mutex::new(ResponseHistoryStore::new()),
                })
            })
        } else {
            None
        };

    if let Some(ref shm_p) = cfg.shm_path
        && let Ok(pub_shm) = Pro6000ShmPublisher::create(Path::new(shm_p))
    {
        let pub_shm = Arc::new(pub_shm);
        let live_shm = live_runtime.clone();
        let max_ctx = cfg.context_preset.tokens();
        tokio::spawn(async move {
            let mut ticker = tokio::time::interval(Duration::from_millis(200));
            loop {
                ticker.tick().await;
                let (used_pages, total_pages, step_ms, tok_s, active_b, accept_hist) =
                    if let Some(ref l) = live_shm {
                        let st = l.worker.engine().stats();
                        let used = st.total_kv_pages.saturating_sub(st.free_kv_pages).max(0) as u32;
                        let tot = st.total_kv_pages.max(1) as u32;
                        let ms = st.last_decode_ms as f32;
                        let tps = if ms > 0.01 { 1000.0 / ms } else { 0.0 };
                        let ab = st
                            .max_slots
                            .saturating_sub(l.worker.engine().free_slots() as i32)
                            .max(0) as u32;
                        (used, tot, ms, tps, ab, st.mtp_accept_hist)
                    } else {
                        (0, (max_ctx / 64) as u32, 0.0, 0.0, 0, [0, 0, 0, 0])
                    };
                let _ = pub_shm.publish_snapshot(&ShmSnapshot {
                    active_batch: active_b,
                    decode_sms: 188,
                    prefill_sms: 0,
                    l2_pinned_bytes: 80 * 1024 * 1024,
                    l2_owner: "gdp_arena",
                    kv_used_pages: used_pages,
                    kv_total_pages: total_pages,
                    prefix_hit_pct: 0.0,
                    decode_step_ms: step_ms,
                    decode_tok_per_s: tok_s,
                    cuda_graph_hits: 0,
                    cuda_graph_breaks: 0,
                    mtp_accept_hist: accept_hist,
                });
            }
        });
    }

    let ref_model = Arc::new(MiniNemoChonkModel::new_deterministic(
        MiniNemoChonkSpec::tiny_test(),
        42,
    ));
    let cfg = Arc::new(cfg);

    info!(
        addr = %addr,
        model = %cfg.model_alias,
        cuda = cuda_enabled(),
        live_gpu = live_runtime.is_some(),
        vision = live_runtime.as_ref().is_some_and(|l| l.vision.is_some()),
        max_context = cfg.context_preset.tokens(),
        "nemochonk-pro6000 server listening"
    );

    loop {
        let (mut socket, _) = listener.accept().await?;
        let _ = socket.set_nodelay(true);
        let cfg = Arc::clone(&cfg);
        let scheduler = Arc::clone(&scheduler);
        let prompt_cache = Arc::clone(&prompt_cache);
        let ref_model = Arc::clone(&ref_model);
        let live_runtime = live_runtime.clone();
        tokio::spawn(async move {
            let (head, body) = match read_full_http_request(&mut socket).await {
                Ok(HttpReadOutcome::Ok { head, body }) => (head, body),
                Ok(HttpReadOutcome::TooLarge) => {
                    let resp = json_http_response(
                        "413 Payload Too Large",
                        r#"{"error":"request body exceeds 64 MiB limit"}"#,
                    );
                    let _ = socket.write_all(resp.as_bytes()).await;
                    return;
                }
                _ => return,
            };

            if head.method == "POST"
                && head.path == "/v1/chat/completions"
                && let Some(ref live) = live_runtime
            {
                if let Err(err) =
                    handle_live_gpu_chat(&mut socket, &cfg, live, &head, &body).await
                {
                    warn!("live chat error: {err}");
                }
                return;
            }

            if head.method == "POST"
                && head.path == "/v1/completions"
                && let Some(ref live) = live_runtime
            {
                if let Err(err) =
                    handle_live_gpu_text_completion(&mut socket, &cfg, live, &head, &body).await
                {
                    warn!("live completion error: {err}");
                }
                return;
            }

            if head.method == "POST"
                && head.path == "/v1/responses"
                && let Some(ref live) = live_runtime
            {
                if let Err(err) =
                    handle_live_gpu_responses_http(&mut socket, &cfg, live, &head, &body).await
                {
                    warn!("live responses http error: {err}");
                }
                return;
            }

            if let Ok(resp) = handle_http_request(
                &cfg,
                &scheduler,
                &prompt_cache,
                &ref_model,
                live_runtime.as_ref(),
                &head,
                &body,
            ) {
                let is_ws = resp.starts_with("HTTP/1.1 101");
                let _ = socket.write_all(resp.as_bytes()).await;
                if is_ws {
                    if head.path == "/v1/responses" {
                        let _ = handle_responses_ws(
                            &mut socket,
                            &cfg,
                            live_runtime.as_ref(),
                            &head.tenant_id,
                            head.zdr,
                        )
                        .await;
                    } else if head.path == "/v1/realtime" || head.path == "/v1/ws" {
                        let _ = handle_realtime_ws(
                            &mut socket,
                            &cfg,
                            live_runtime.as_ref(),
                            &ref_model,
                            &head.tenant_id,
                            head.zdr,
                        )
                        .await;
                    } else {
                        let _ = handle_opencode_prefill_ws(
                            &mut socket,
                            &cfg,
                            live_runtime.as_ref(),
                            &head.tenant_id,
                            head.zdr,
                        )
                        .await;
                    }
                }
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inject_response_format_appends_instead_of_prepending() {
        let mut msgs = vec![
            json!({ "role": "system", "content": "sys" }),
            json!({ "role": "user", "content": "hi" }),
        ];
        inject_response_format_instruction(&mut msgs, Some(&json!({ "type": "json_object" })));
        assert_eq!(msgs.len(), 3);
        assert_eq!(msgs[0]["role"], "system");
        assert_eq!(msgs[2]["role"], "user");
        assert!(
            msgs[2]["content"]
                .as_str()
                .unwrap()
                .contains("valid raw JSON object")
        );
    }

    #[tokio::test]
    async fn recv_live_event_detects_peer_disconnect_during_prefill() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let client = TcpStream::connect(addr).await.unwrap();
        let (mut server, _) = listener.accept().await.unwrap();
        let (_tx, mut rx) = tokio_mpsc::unbounded_channel();
        let mut watch_disconnect = true;

        drop(client);
        let outcome = tokio::time::timeout(
            Duration::from_secs(1),
            recv_live_event_or_disconnect(&mut server, &mut rx, &mut watch_disconnect),
        )
        .await
        .expect("disconnect detection must not hang waiting for PrefillReady");
        assert!(matches!(outcome, LiveRecvOutcome::Disconnected));
    }

    #[tokio::test]
    async fn recv_live_event_preserves_events_and_pipelined_bytes() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let mut client = TcpStream::connect(addr).await.unwrap();
        let (mut server, _) = listener.accept().await.unwrap();
        let (tx, mut rx) = tokio_mpsc::unbounded_channel();
        let mut watch_disconnect = true;

        tx.send(LiveJobEvent::PrefillReady {
            cached_tokens: 64,
            restore_ms: 1.5,
        })
        .unwrap();
        match recv_live_event_or_disconnect(&mut server, &mut rx, &mut watch_disconnect).await {
            LiveRecvOutcome::Event(Some(LiveJobEvent::PrefillReady {
                cached_tokens,
                restore_ms,
            })) => {
                assert_eq!(cached_tokens, 64);
                assert!((restore_ms - 1.5).abs() < 1e-6);
            }
            _ => panic!("expected PrefillReady event"),
        }
        assert!(watch_disconnect);

        client.write_all(b"X").await.unwrap();
        let tx_bg = tx.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(20)).await;
            let _ = tx_bg.send(LiveJobEvent::Done);
        });
        match recv_live_event_or_disconnect(&mut server, &mut rx, &mut watch_disconnect).await {
            LiveRecvOutcome::Event(Some(LiveJobEvent::Done)) => {}
            _ => panic!("expected Done event after pipelined byte"),
        }
        assert!(!watch_disconnect);
        let mut b = [0u8; 1];
        server.read_exact(&mut b).await.unwrap();
        assert_eq!(&b, b"X");
    }
}
