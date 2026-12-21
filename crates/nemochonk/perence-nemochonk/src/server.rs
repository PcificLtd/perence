use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use serde_json::{Value, json};
use sha1::{Digest, Sha1};
use tokio::io::{
    AsyncBufReadExt, AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt, BufReader,
};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{mpsc, oneshot};
use tracing::info;

use nemochonk_core::config::{
    EOS_TOKEN_ID, INST_END_TOKEN_ID, INST_START_TOKEN_ID, ReasoningEffort, THINK_END_TOKEN_ID,
    THINK_START_TOKEN_ID,
};

use crate::chat_template::{
    ChatMessage, MistralResponseParser, ResponseDeltaRef, extract_image_urls, render_chat_tokens,
    render_chat_tokens_with_images,
};
use crate::scheduler::{
    CancelHandle, GenEvent, GenerationRequest, SamplingParams, SchedulerHandle, WarmPrefillRequest,
    WarmPrefillResult, WarmStage,
};
use crate::tokenizer::TekkenTokenizer;
use crate::vision::{VisionEncoderClient, assemble_prompt_embeds};

const MAX_BODY_BYTES: usize = 64 * 1024 * 1024;
const INLINE_TOKENIZE_MAX_BYTES: usize = 8 * 1024;
const IDLE_DISCONNECT_POLL_MS: u64 = 250;
const UNWRITTEN_DISCONNECT_POLL_TOKENS: usize = 32;
const CHAT_SSE_SUFFIX: &[u8] = b",\"finish_reason\":null}]}\n\n";
const COMPLETION_SSE_SUFFIX: &[u8] = b",\"index\":0,\"finish_reason\":null}]}\n\n";
pub const WS_PREFILL_PROTOCOL_VERSION: &str = "perence-ws-prefill-v2";
static REQ_COUNTER: AtomicU64 = AtomicU64::new(0);
static WARM_CLIENT_COUNTER: AtomicU64 = AtomicU64::new(0);

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn new_id(prefix: &str) -> String {
    let n = REQ_COUNTER.fetch_add(1, Ordering::Relaxed);
    format!("{prefix}-{:x}-{n:x}", now_secs())
}

struct CancelGuard(CancelHandle);
impl Drop for CancelGuard {
    fn drop(&mut self) {
        self.0.cancel();
    }
}

struct HttpHead {
    method: String,
    path: String,
    content_len: usize,
    is_websocket_upgrade: bool,
    ws_key: String,
    ws_protocol: Option<String>,
}

async fn read_http_head(reader: &mut BufReader<TcpStream>) -> Result<Option<HttpHead>> {
    let mut line = String::with_capacity(256);
    if reader.read_line(&mut line).await? == 0 {
        return Ok(None);
    }
    let mut parts = line.split_whitespace();
    let Some(method_s) = parts.next() else {
        return Ok(None);
    };
    let Some(target_s) = parts.next() else {
        return Ok(None);
    };
    let method = method_s.to_string();
    let path = target_s.split('?').next().unwrap_or(target_s).to_string();

    let mut content_len = 0usize;
    let mut is_websocket_upgrade = false;
    let mut ws_key = String::new();
    let mut ws_protocol = None;

    loop {
        line.clear();
        let read = reader.read_line(&mut line).await?;
        if read == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            let key = k.trim();
            let val = v.trim();
            if key.eq_ignore_ascii_case("content-length") {
                content_len = val.parse().unwrap_or(0);
            } else if key.eq_ignore_ascii_case("upgrade") {
                is_websocket_upgrade = val.eq_ignore_ascii_case("websocket");
            } else if key.eq_ignore_ascii_case("sec-websocket-key") {
                ws_key.clear();
                ws_key.push_str(val);
            } else if key.eq_ignore_ascii_case("sec-websocket-protocol") {
                let first = val.split(',').next().unwrap_or("").trim();
                if !first.is_empty() {
                    ws_protocol = Some(first.to_string());
                }
            }
        }
    }

    Ok(Some(HttpHead {
        method,
        path,
        content_len,
        is_websocket_upgrade,
        ws_key,
        ws_protocol,
    }))
}

fn write_json_escaped(out: &mut Vec<u8>, s: &str) {
    let bytes = s.as_bytes();
    let mut start = 0usize;
    for (i, &b) in bytes.iter().enumerate() {
        let esc: &[u8] = match b {
            b'"' => b"\\\"",
            b'\\' => b"\\\\",
            0x08 => b"\\b",
            0x0C => b"\\f",
            b'\n' => b"\\n",
            b'\r' => b"\\r",
            b'\t' => b"\\t",
            0x00..=0x1F => {
                if start < i {
                    out.extend_from_slice(&bytes[start..i]);
                }
                const HEX: &[u8; 16] = b"0123456789abcdef";
                out.extend_from_slice(&[
                    b'\\',
                    b'u',
                    b'0',
                    b'0',
                    HEX[(b >> 4) as usize],
                    HEX[(b & 0x0F) as usize],
                ]);
                start = i + 1;
                continue;
            }
            _ => continue,
        };
        if start < i {
            out.extend_from_slice(&bytes[start..i]);
        }
        out.extend_from_slice(esc);
        start = i + 1;
    }
    if start < bytes.len() {
        out.extend_from_slice(&bytes[start..]);
    }
}

fn build_chat_sse_prefix(out: &mut Vec<u8>, req_id: &str, created: u64, model: &str) {
    out.clear();
    out.extend_from_slice(b"data: {\"id\":\"");
    write_json_escaped(out, req_id);
    out.extend_from_slice(b"\",\"object\":\"chat.completion.chunk\",\"created\":");
    push_u64(out, created);
    out.extend_from_slice(b",\"model\":\"");
    write_json_escaped(out, model);
    out.extend_from_slice(b"\",\"choices\":[{\"index\":0,\"delta\":");
}

fn append_chat_sse_delta(out: &mut Vec<u8>, prefix: &[u8], delta: &ResponseDeltaRef<'_>) {
    out.extend_from_slice(prefix);
    match *delta {
        ResponseDeltaRef::Content(s) => {
            out.extend_from_slice(b"{\"content\":\"");
            write_json_escaped(out, s);
            out.extend_from_slice(b"\"}");
        }
        ResponseDeltaRef::Reasoning(s) => {
            out.extend_from_slice(b"{\"reasoning_content\":\"");
            write_json_escaped(out, s);
            out.extend_from_slice(b"\"}");
        }
        ResponseDeltaRef::ToolCall {
            index,
            name,
            arguments,
        } => {
            out.extend_from_slice(b"{\"tool_calls\":[{\"index\":");
            push_u64(out, index as u64);
            out.extend_from_slice(b",\"id\":\"");
            push_call_id(out, index);
            out.extend_from_slice(b"\",\"type\":\"function\",\"function\":{\"name\":\"");
            write_json_escaped(out, name);
            out.extend_from_slice(b"\",\"arguments\":\"");
            write_json_escaped(out, arguments);
            out.extend_from_slice(b"\"}}]}");
        }
    }
    out.extend_from_slice(CHAT_SSE_SUFFIX);
}

fn append_chat_sse_done(
    out: &mut Vec<u8>,
    prefix: &[u8],
    prompt_tokens: usize,
    cached_tokens: usize,
    completion_tokens: usize,
    finish_reason: &str,
) {
    out.extend_from_slice(prefix);
    out.extend_from_slice(b"{},\"finish_reason\":\"");
    write_json_escaped(out, finish_reason);
    out.extend_from_slice(b"\"}],\"usage\":{\"prompt_tokens\":");
    push_u64(out, prompt_tokens as u64);
    out.extend_from_slice(b",\"completion_tokens\":");
    push_u64(out, completion_tokens as u64);
    out.extend_from_slice(b",\"total_tokens\":");
    push_u64(out, (prompt_tokens + completion_tokens) as u64);
    out.extend_from_slice(b",\"prompt_tokens_details\":{\"cached_tokens\":");
    push_u64(out, cached_tokens as u64);
    out.extend_from_slice(b"}}}\n\ndata: [DONE]\n\n");
}

fn build_completion_sse_prefix(out: &mut Vec<u8>, req_id: &str, created: u64, model: &str) {
    out.clear();
    out.extend_from_slice(b"data: {\"id\":\"");
    write_json_escaped(out, req_id);
    out.extend_from_slice(b"\",\"object\":\"text_completion\",\"created\":");
    push_u64(out, created);
    out.extend_from_slice(b",\"model\":\"");
    write_json_escaped(out, model);
    out.extend_from_slice(b"\",\"choices\":[{\"text\":\"");
}

fn append_completion_sse_text(
    out: &mut Vec<u8>,
    prefix: &[u8],
    text: &str,
    done: Option<(usize, usize, usize, &str)>,
) {
    out.extend_from_slice(prefix);
    write_json_escaped(out, text);
    out.push(b'"');
    if let Some((prompt_tokens, cached_tokens, completion_tokens, finish_reason)) = done {
        out.extend_from_slice(b",\"index\":0,\"finish_reason\":\"");
        write_json_escaped(out, finish_reason);
        out.extend_from_slice(b"\"}],\"usage\":{\"prompt_tokens\":");
        push_u64(out, prompt_tokens as u64);
        out.extend_from_slice(b",\"completion_tokens\":");
        push_u64(out, completion_tokens as u64);
        out.extend_from_slice(b",\"total_tokens\":");
        push_u64(out, (prompt_tokens + completion_tokens) as u64);
        out.extend_from_slice(b",\"prompt_tokens_details\":{\"cached_tokens\":");
        push_u64(out, cached_tokens as u64);
        out.extend_from_slice(b"}}}\n\ndata: [DONE]\n\n");
    } else {
        out.extend_from_slice(COMPLETION_SSE_SUFFIX);
    }
}

fn push_u64(out: &mut Vec<u8>, mut v: u64) {
    let mut tmp = [0u8; 20];
    let mut i = tmp.len();
    loop {
        i -= 1;
        tmp[i] = b'0' + (v % 10) as u8;
        v /= 10;
        if v == 0 {
            break;
        }
    }
    out.extend_from_slice(&tmp[i..]);
}

fn push_call_id(out: &mut Vec<u8>, index: usize) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let v = index as u32;
    out.extend_from_slice(b"call_");
    for shift in (0..8).rev() {
        out.push(HEX[((v >> (shift * 4)) & 0x0F) as usize]);
    }
}

fn append_ws_delta_frame(
    frame_buf: &mut Vec<u8>,
    json_buf: &mut Vec<u8>,
    d: ResponseDeltaRef<'_>,
) {
    json_buf.clear();
    match d {
        ResponseDeltaRef::Content(s) => {
            json_buf.extend_from_slice(b"{\"type\":\"response.text.delta\",\"delta\":\"");
            write_json_escaped(json_buf, s);
            json_buf.extend_from_slice(b"\"}");
        }
        ResponseDeltaRef::Reasoning(s) => {
            json_buf.extend_from_slice(b"{\"type\":\"response.reasoning.delta\",\"delta\":\"");
            write_json_escaped(json_buf, s);
            json_buf.extend_from_slice(b"\"}");
        }
        ResponseDeltaRef::ToolCall {
            index,
            name,
            arguments,
        } => {
            json_buf.extend_from_slice(b"{\"type\":\"response.tool_call\",\"id\":\"");
            push_call_id(json_buf, index);
            json_buf.extend_from_slice(b"\",\"name\":\"");
            write_json_escaped(json_buf, name);
            json_buf.extend_from_slice(b"\",\"arguments\":\"");
            write_json_escaped(json_buf, arguments);
            json_buf.extend_from_slice(b"\"}");
        }
    }
    append_ws_frame(frame_buf, 0x1, json_buf);
}

fn append_ws_done_json(
    out: &mut Vec<u8>,
    prompt_tokens: usize,
    cached_tokens: usize,
    completion_tokens: usize,
    finish_reason: &str,
) {
    out.clear();
    out.extend_from_slice(b"{\"type\":\"response.done\",\"finish_reason\":\"");
    write_json_escaped(out, finish_reason);
    out.extend_from_slice(b"\",\"usage\":{\"prompt_tokens\":");
    push_u64(out, prompt_tokens as u64);
    out.extend_from_slice(b",\"completion_tokens\":");
    push_u64(out, completion_tokens as u64);
    out.extend_from_slice(b",\"prompt_tokens_details\":{\"cached_tokens\":");
    push_u64(out, cached_tokens as u64);
    out.extend_from_slice(b"}}}");
}

fn encode_ws_frame(out: &mut Vec<u8>, opcode: u8, data: &[u8]) {
    out.clear();
    append_ws_frame(out, opcode, data);
}

fn append_ws_frame(out: &mut Vec<u8>, opcode: u8, data: &[u8]) {
    out.reserve(10 + data.len());
    out.push(0x80 | (opcode & 0x0F));
    if data.len() < 126 {
        out.push(data.len() as u8);
    } else if data.len() <= 65_535 {
        out.push(126);
        out.extend_from_slice(&(data.len() as u16).to_be_bytes());
    } else {
        out.push(127);
        out.extend_from_slice(&(data.len() as u64).to_be_bytes());
    }
    out.extend_from_slice(data);
}

async fn is_client_disconnected(stream: &TcpStream) -> bool {
    let mut peek_buf = [0u8; 1];
    matches!(
        tokio::time::timeout(Duration::from_millis(1), stream.peek(&mut peek_buf)).await,
        Ok(Ok(0)) | Ok(Err(_))
    )
}

async fn recv_next_event(
    rx: &mut mpsc::UnboundedReceiver<GenEvent>,
    stream: &TcpStream,
    poll_idle_disconnect: bool,
) -> Option<GenEvent> {
    if !poll_idle_disconnect {
        return rx.recv().await;
    }
    loop {
        match tokio::time::timeout(Duration::from_millis(IDLE_DISCONNECT_POLL_MS), rx.recv()).await {
            Ok(ev) => return ev,
            Err(_) => {
                if is_client_disconnected(stream).await {
                    return None;
                }
            }
        }
    }
}

#[derive(Clone)]
pub struct NemoChonkServer {
    pub served_model_name: String,
    pub tokenizer: Arc<TekkenTokenizer>,
    pub scheduler: SchedulerHandle,
    pub vision: Option<Arc<VisionEncoderClient>>,
}

pub async fn bind_and_serve(addr: SocketAddr, state: NemoChonkServer) -> Result<()> {
    let listener = TcpListener::bind(addr)
        .await
        .with_context(|| format!("bind {addr}"))?;
    info!(%addr, model = %state.served_model_name, "perence-nemochonk HTTP/SSE/WebSocket server listening");
    loop {
        let (stream, _) = listener.accept().await?;
        let _ = stream.set_nodelay(true);
        let st = state.clone();
        tokio::spawn(async move {
            let _ = handle_connection(stream, st).await;
        });
    }
}

async fn handle_connection(stream: TcpStream, state: NemoChonkServer) -> Result<()> {
    let mut reader = BufReader::new(stream);
    let Some(head) = read_http_head(&mut reader).await? else {
        return Ok(());
    };

    if head.path == "/v1/realtime" && head.is_websocket_upgrade {
        let stream = reader.into_inner();
        return handle_websocket(stream, head.ws_key, head.ws_protocol, state).await;
    }
    if matches!(head.path.as_str(), "/v1/ws/prefill" | "/v1/ws" | "/v1/ws/session")
        && head.is_websocket_upgrade
    {
        let stream = reader.into_inner();
        return handle_ws_prefill(stream, head.ws_key, head.ws_protocol, state).await;
    }

    if head.content_len > MAX_BODY_BYTES {
        let mut s = reader.into_inner();
        write_json(&mut s, 413, &json!({"error": "body too large"})).await?;
        return Ok(());
    }
    let mut body = vec![0u8; head.content_len];
    if head.content_len > 0 {
        reader.read_exact(&mut body).await?;
    }
    let mut stream = reader.into_inner();

    match (head.method.as_str(), head.path.as_str()) {
        ("GET", "/health") => {
            let prof = state.scheduler.profile_snapshot();
            write_json(
                &mut stream,
                200,
                &json!({
                    "status": "ok",
                    "model": state.served_model_name,
                    "arch": "sm_121a",
                    "mtp_enabled": prof.mtp_enabled,
                    "green_ctx_enabled": prof.green_ctx_enabled,
                    "vision_enabled": state.vision.is_some(),
                }),
            )
            .await?;
        }
        ("GET", "/debug/profile") => {
            let prof = state.scheduler.profile_snapshot();
            write_json(&mut stream, 200, &serde_json::to_value(&prof)?).await?;
        }
        ("GET", "/v1/models") => {
            write_json(
                &mut stream,
                200,
                &json!({
                    "object": "list",
                    "data": [{
                        "id": state.served_model_name,
                        "object": "model",
                        "created": now_secs(),
                        "owned_by": "perence"
                    }]
                }),
            )
            .await?;
        }
        ("POST", "/v1/chat/completions") => {
            handle_chat_completions(&mut stream, &body, &state).await?;
        }
        ("POST", "/v1/completions") => {
            handle_text_completions(&mut stream, &body, &state).await?;
        }
        _ => {
            write_json(&mut stream, 404, &json!({"error": "not found"})).await?;
        }
    }
    Ok(())
}

fn append_telemetry_headers(
    out: &mut Vec<u8>,
    ttft_ms: f64,
    cached_tokens: usize,
    state_restore_ms: f64,
) {
    use std::io::Write as _;
    out.extend_from_slice(
        b"Access-Control-Expose-Headers: x-perence-ttft-ms, x-perence-cached-tokens, x-perence-prefix-reused, x-perence-state-restore-ms\r\n\
          x-perence-ttft-ms: ",
    );
    let _ = write!(out, "{ttft_ms:.2}");
    out.extend_from_slice(b"\r\nx-perence-cached-tokens: ");
    push_u64(out, cached_tokens as u64);
    out.extend_from_slice(b"\r\nx-perence-prefix-reused: ");
    push_u64(out, cached_tokens as u64);
    out.extend_from_slice(b"\r\nx-perence-state-restore-ms: ");
    let _ = write!(out, "{state_restore_ms:.2}");
    out.extend_from_slice(b"\r\n");
}

fn telemetry_headers_block(ttft_ms: f64, cached_tokens: usize, state_restore_ms: f64) -> String {
    let mut buf = Vec::with_capacity(224);
    append_telemetry_headers(&mut buf, ttft_ms, cached_tokens, state_restore_ms);
    String::from_utf8(buf).expect("telemetry headers are ASCII")
}

pub fn append_sse_head_with_telemetry(
    out: &mut Vec<u8>,
    ttft_ms: f64,
    cached_tokens: usize,
    state_restore_ms: f64,
) {
    out.extend_from_slice(
        b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n",
    );
    append_telemetry_headers(out, ttft_ms, cached_tokens, state_restore_ms);
    out.extend_from_slice(b"\r\n");
}

async fn write_json(stream: &mut TcpStream, status: u16, val: &Value) -> Result<()> {
    write_json_with_headers(stream, status, val, "").await
}

async fn write_json_with_telemetry(
    stream: &mut TcpStream,
    status: u16,
    val: &Value,
    ttft_ms: f64,
    cached_tokens: usize,
    state_restore_ms: f64,
) -> Result<()> {
    let headers = telemetry_headers_block(ttft_ms, cached_tokens, state_restore_ms);
    write_json_with_headers(stream, status, val, &headers).await
}

async fn write_json_with_headers(
    stream: &mut TcpStream,
    status: u16,
    val: &Value,
    extra_headers: &str,
) -> Result<()> {
    let body = serde_json::to_vec(val)?;
    let reason = match status {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        413 => "Payload Too Large",
        _ => "Internal Server Error",
    };
    let mut out = Vec::with_capacity(128 + extra_headers.len() + body.len());
    out.extend_from_slice(b"HTTP/1.1 ");
    push_u64(&mut out, u64::from(status));
    out.push(b' ');
    out.extend_from_slice(reason.as_bytes());
    out.extend_from_slice(b"\r\nContent-Type: application/json\r\nContent-Length: ");
    push_u64(&mut out, body.len() as u64);
    out.extend_from_slice(b"\r\n");
    out.extend_from_slice(extra_headers.as_bytes());
    out.extend_from_slice(b"Connection: close\r\n\r\n");
    out.extend_from_slice(&body);
    stream.write_all(&out).await?;
    stream.flush().await?;
    Ok(())
}

fn resolve_chat_effort(
    reasoning_effort: Option<&str>,
    enable_thinking: Option<bool>,
) -> ReasoningEffort {
    if let Some(e) = reasoning_effort.and_then(ReasoningEffort::parse) {
        return e;
    }
    if enable_thinking == Some(false) {
        return ReasoningEffort::None;
    }
    ReasoningEffort::Low
}

fn parse_sampling(v: &Value) -> SamplingParams {
    let temperature = v.get("temperature").and_then(|x| x.as_f64()).unwrap_or(1.0) as f32;
    let top_p = v.get("top_p").and_then(|x| x.as_f64()).unwrap_or(1.0) as f32;
    let min_p = v.get("min_p").and_then(|x| x.as_f64()).unwrap_or(0.005) as f32;
    let max_tokens = v
        .get("max_completion_tokens")
        .or_else(|| v.get("max_tokens"))
        .and_then(|x| x.as_u64())
        .unwrap_or(512) as usize;
    let seed = v.get("seed").and_then(|x| x.as_u64()).unwrap_or(42);
    SamplingParams {
        temperature,
        top_p,
        min_p,
        max_tokens: max_tokens.max(1),
        seed,
        stop_token_ids: vec![EOS_TOKEN_ID],
    }
}

pub fn inject_response_format_instruction(messages: &mut Vec<ChatMessage>, rf: &Value) -> bool {
    let rf_type = rf.get("type").and_then(|t| t.as_str()).unwrap_or("");
    let instr = if rf_type == "json_schema" {
        let schema_val = rf
            .get("json_schema")
            .and_then(|js| js.get("schema"))
            .unwrap_or(rf);
        let schema_str = serde_json::to_string(schema_val).unwrap_or_default();
        format!(
            "You MUST respond with ONLY a single raw JSON object strictly matching this JSON Schema (no markdown code fences, no explanation): {schema_str}"
        )
    } else if rf_type == "json_object" {
        "You MUST respond with ONLY a single valid raw JSON object (no markdown code fences, no extra text)."
            .to_string()
    } else {
        return false;
    };
    messages.push(ChatMessage {
        role: "user".into(),
        content: Some(Value::String(instr)),
        tool_calls: None,
        tool_call_id: None,
        name: None,
    });
    true
}

async fn handle_chat_completions(
    stream: &mut TcpStream,
    body: &[u8],
    state: &NemoChonkServer,
) -> Result<()> {
    let req_t0 = Instant::now();
    let mut v: Value = match serde_json::from_slice(body) {
        Ok(x) => x,
        Err(e) => {
            write_json(stream, 400, &json!({"error": format!("bad json: {e}")})).await?;
            return Ok(());
        }
    };
    let msgs_val = match v.get_mut("messages").map(Value::take) {
        Some(m) => m,
        None => {
            write_json(stream, 400, &json!({"error": "missing messages"})).await?;
            return Ok(());
        }
    };
    let mut messages: Vec<ChatMessage> = serde_json::from_value(msgs_val)?;
    let expects_json = v
        .get("response_format")
        .is_some_and(|rf| inject_response_format_instruction(&mut messages, rf));
    let tools_vec: Option<Vec<Value>> = v
        .get_mut("tools")
        .and_then(|t| t.as_array_mut().map(std::mem::take));
    let effort = resolve_chat_effort(
        v.get("reasoning_effort").and_then(|e| e.as_str()),
        v.get("enable_thinking").and_then(|x| x.as_bool()),
    );
    let is_stream = v.get("stream").and_then(|x| x.as_bool()).unwrap_or(false);
    let _include_usage = v
        .get("stream_options")
        .and_then(|o| o.get("include_usage"))
        .and_then(|x| x.as_bool())
        .unwrap_or(true);

    let image_urls = extract_image_urls(&messages);
    let (prompt_tokens, image_embeds) = if !image_urls.is_empty() {
        let Some(ref vis) = state.vision else {
            write_json(
                stream,
                400,
                &json!({"error": "vision encoder is not enabled on this server"}),
            )
            .await?;
            return Ok(());
        };
        let vis_arc = Arc::clone(vis);
        let tok_arc = Arc::clone(&state.tokenizer);
        let encoded_res = tokio::task::spawn_blocking(move || {
            let encoded = vis_arc.encode_all(&image_urls)?;
            let spans: Vec<nemochonk_core::VisionImageSpan> =
                encoded.iter().map(|e| e.span).collect();
            let (tokens, img_positions) = render_chat_tokens_with_images(
                &tok_arc,
                &messages,
                tools_vec.as_deref(),
                effort,
                &spans,
            );
            let embeds = assemble_prompt_embeds(&encoded, &img_positions)?;
            Ok::<_, anyhow::Error>((tokens, embeds))
        })
        .await
        .context("vision encode task panicked")?;
        match encoded_res {
            Ok((tokens, embeds)) => (tokens, Some(Arc::new(embeds))),
            Err(e) => {
                write_json(
                    stream,
                    400,
                    &json!({"error": format!("vision encode failed: {e}")}),
                )
                .await?;
                return Ok(());
            }
        }
    } else if body.len() <= INLINE_TOKENIZE_MAX_BYTES {
        (
            render_chat_tokens(&state.tokenizer, &messages, tools_vec.as_deref(), effort),
            None,
        )
    } else {
        let tok_arc = Arc::clone(&state.tokenizer);
        let tokens = tokio::task::spawn_blocking(move || {
            render_chat_tokens(&tok_arc, &messages, tools_vec.as_deref(), effort)
        })
        .await
        .context("tokenization task panicked")?;
        (tokens, None)
    };
    let sampling = parse_sampling(&v);
    let cancel = CancelHandle::new();
    let _guard = CancelGuard(cancel.clone());
    let (tx, mut rx) = mpsc::unbounded_channel();
    state.scheduler.submit(GenerationRequest {
        prompt_tokens,
        image_embeds,
        sampling,
        cancel,
        tx,
    })?;

    let req_id = new_id("chatcmpl");
    let created = now_secs();
    let model = v
        .get("model")
        .and_then(|m| m.as_str())
        .unwrap_or(&state.served_model_name);
    let mut parser = MistralResponseParser::default();

    if is_stream {
        let mut sse_prefix = Vec::with_capacity(160);
        build_chat_sse_prefix(&mut sse_prefix, &req_id, created, model);
        let mut write_buf = Vec::with_capacity(2048);
        let mut saw_first_token = false;
        let mut tokens_since_write = 0usize;
        let mut head_sent = false;
        let mut started_cached: Option<usize> = None;
        let mut started_restore_ms = 0.0f64;
        let mut first_token_at: Option<Instant> = None;

        while let Some(ev) = recv_next_event(
            &mut rx,
            stream,
            !saw_first_token || tokens_since_write >= UNWRITTEN_DISCONNECT_POLL_TOKENS,
        )
        .await
        {
            write_buf.clear();
            let mut finished = false;
            let mut pending = Some(ev);
            while let Some(cur) = pending.take().or_else(|| rx.try_recv().ok()) {
                match cur {
                    GenEvent::Started {
                        cached_tokens,
                        state_restore_ms,
                    } => {
                        started_cached = Some(cached_tokens);
                        started_restore_ms = state_restore_ms;
                    }
                    GenEvent::Token { id } => {
                        if first_token_at.is_none() {
                            first_token_at = Some(Instant::now());
                        }
                        if !head_sent {
                            let ttft_ms =
                                first_token_at.unwrap_or_else(Instant::now).duration_since(req_t0).as_secs_f64()
                                    * 1000.0;
                            append_sse_head_with_telemetry(
                                &mut write_buf,
                                ttft_ms,
                                started_cached.unwrap_or(0),
                                started_restore_ms,
                            );
                            head_sent = true;
                        }
                        saw_first_token = true;
                        let before = write_buf.len();
                        parser.push_token_with(&state.tokenizer, id, |d| {
                            append_chat_sse_delta(&mut write_buf, &sse_prefix, &d);
                        });
                        if write_buf.len() > before {
                            tokens_since_write = 0;
                        } else {
                            tokens_since_write += 1;
                        }
                    }
                    GenEvent::Done {
                        prompt_tokens,
                        cached_tokens,
                        completion_tokens,
                        finish_reason,
                        state_restore_ms,
                    } => {
                        if !head_sent {
                            let ttft_ms = first_token_at
                                .unwrap_or_else(Instant::now)
                                .duration_since(req_t0)
                                .as_secs_f64()
                                * 1000.0;
                            let cached = started_cached.unwrap_or(cached_tokens);
                            let restore = if started_restore_ms > 0.0 {
                                started_restore_ms
                            } else {
                                state_restore_ms
                            };
                            append_sse_head_with_telemetry(&mut write_buf, ttft_ms, cached, restore);
                            head_sent = true;
                        }
                        parser.finish_with(|d| {
                            append_chat_sse_delta(&mut write_buf, &sse_prefix, &d);
                        });
                        append_chat_sse_done(
                            &mut write_buf,
                            &sse_prefix,
                            prompt_tokens,
                            cached_tokens,
                            completion_tokens,
                            &finish_reason,
                        );
                        finished = true;
                        break;
                    }
                    GenEvent::Error(err) => {
                        if !head_sent {
                            let ttft_ms = first_token_at
                                .unwrap_or_else(Instant::now)
                                .duration_since(req_t0)
                                .as_secs_f64()
                                * 1000.0;
                            append_sse_head_with_telemetry(
                                &mut write_buf,
                                ttft_ms,
                                started_cached.unwrap_or(0),
                                started_restore_ms,
                            );
                            head_sent = true;
                        }
                        write_buf.extend_from_slice(b"data: {\"error\":\"");
                        write_json_escaped(&mut write_buf, &err);
                        write_buf.extend_from_slice(b"\"}\n\ndata: [DONE]\n\n");
                        finished = true;
                        break;
                    }
                }
            }
            if !write_buf.is_empty() && stream.write_all(&write_buf).await.is_err() {
                return Ok(());
            }
            if finished {
                let _ = stream.flush().await;
                break;
            }
        }
        return Ok(());
    }

    let mut reasoning = String::new();
    let mut content = String::new();
    let mut tool_calls = Vec::new();
    let mut p_toks = 0usize;
    let mut cached_toks = 0usize;
    let mut c_toks = 0usize;
    let mut finish_reason = "stop".to_string();
    let mut first_token_at: Option<Instant> = None;
    let mut state_restore_ms = 0.0f64;

    while let Some(ev) = rx.recv().await {
        match ev {
            GenEvent::Started {
                cached_tokens,
                state_restore_ms: restore_ms,
            } => {
                cached_toks = cached_tokens;
                state_restore_ms = restore_ms;
            }
            GenEvent::Token { id } => {
                if first_token_at.is_none() {
                    first_token_at = Some(Instant::now());
                }
                parser.push_token_with(&state.tokenizer, id, |d| {
                    collect_delta_ref(d, &mut reasoning, &mut content, &mut tool_calls);
                });
            }
            GenEvent::Done {
                prompt_tokens,
                cached_tokens,
                completion_tokens,
                finish_reason: fr,
                state_restore_ms: restore_ms,
            } => {
                parser.finish_with(|d| {
                    collect_delta_ref(d, &mut reasoning, &mut content, &mut tool_calls);
                });
                p_toks = prompt_tokens;
                if cached_tokens > 0 || cached_toks == 0 {
                    cached_toks = cached_tokens;
                }
                if restore_ms > 0.0 {
                    state_restore_ms = restore_ms;
                }
                c_toks = completion_tokens;
                finish_reason = fr;
                break;
            }
            GenEvent::Error(e) => {
                write_json(stream, 500, &json!({"error": e})).await?;
                return Ok(());
            }
        }
    }

    if expects_json {
        let trimmed = content.trim();
        let unwrapped = trimmed
            .strip_prefix("```json")
            .or_else(|| trimmed.strip_prefix("```"))
            .and_then(|s| s.strip_suffix("```"))
            .map(str::trim);
        if let Some(clean) = unwrapped {
            content = clean.to_string();
        }
    }
    let mut msg = json!({
        "role": "assistant",
        "content": content,
    });
    if !reasoning.is_empty() {
        msg["reasoning_content"] = json!(reasoning);
    }
    if !tool_calls.is_empty() {
        msg["tool_calls"] = Value::Array(tool_calls);
        finish_reason = "tool_calls".to_string();
    }
    let ttft_ms = match first_token_at {
        Some(t) => t.duration_since(req_t0).as_secs_f64() * 1000.0,
        None => req_t0.elapsed().as_secs_f64() * 1000.0,
    };
    write_json_with_telemetry(
        stream,
        200,
        &json!({
            "id": req_id,
            "object": "chat.completion",
            "created": created,
            "model": model,
            "choices": [{
                "index": 0,
                "message": msg,
                "finish_reason": finish_reason,
            }],
            "usage": {
                "prompt_tokens": p_toks,
                "completion_tokens": c_toks,
                "total_tokens": p_toks + c_toks,
                "prompt_tokens_details": {"cached_tokens": cached_toks},
            }
        }),
        ttft_ms,
        cached_toks,
        state_restore_ms,
    )
    .await
}

async fn handle_text_completions(
    stream: &mut TcpStream,
    body: &[u8],
    state: &NemoChonkServer,
) -> Result<()> {
    let req_t0 = Instant::now();
    let v: Value = serde_json::from_slice(body)?;
    let prompt_str = v.get("prompt").and_then(|p| p.as_str()).unwrap_or("");
    let is_stream = v.get("stream").and_then(|x| x.as_bool()).unwrap_or(false);
    let mut prompt_tokens = Vec::with_capacity(prompt_str.len() / 3 + 5);
    prompt_tokens.push(nemochonk_core::config::BOS_TOKEN_ID);
    state
        .tokenizer
        .encode_ordinary_into(prompt_str, &mut prompt_tokens);
    let sampling = parse_sampling(&v);
    let cancel = CancelHandle::new();
    let _guard = CancelGuard(cancel.clone());
    let (tx, mut rx) = mpsc::unbounded_channel();
    state.scheduler.submit(GenerationRequest {
        prompt_tokens,
        image_embeds: None,
        sampling,
        cancel,
        tx,
    })?;

    let req_id = new_id("cmpl");
    let created = now_secs();
    let model = v
        .get("model")
        .and_then(|m| m.as_str())
        .unwrap_or(&state.served_model_name);

    if is_stream {
        let mut prefix = Vec::with_capacity(160);
        build_completion_sse_prefix(&mut prefix, &req_id, created, model);
        let mut write_buf = Vec::with_capacity(2048);
        let mut utf8 = crate::tokenizer::StreamingUtf8Decoder::default();
        let mut raw = Vec::with_capacity(64);
        let mut txt = String::with_capacity(64);
        let mut saw_first_token = false;
        let mut head_sent = false;
        let mut started_cached: Option<usize> = None;
        let mut started_restore_ms = 0.0f64;
        let mut first_token_at: Option<Instant> = None;

        while let Some(ev) = recv_next_event(&mut rx, stream, !saw_first_token).await {
            write_buf.clear();
            let mut finished = false;
            let mut pending = Some(ev);
            while let Some(cur) = pending.take().or_else(|| rx.try_recv().ok()) {
                match cur {
                    GenEvent::Started {
                        cached_tokens,
                        state_restore_ms,
                    } => {
                        started_cached = Some(cached_tokens);
                        started_restore_ms = state_restore_ms;
                    }
                    GenEvent::Token { id } => {
                        if first_token_at.is_none() {
                            first_token_at = Some(Instant::now());
                        }
                        if !head_sent {
                            let ttft_ms = first_token_at
                                .unwrap_or_else(Instant::now)
                                .duration_since(req_t0)
                                .as_secs_f64()
                                * 1000.0;
                            append_sse_head_with_telemetry(
                                &mut write_buf,
                                ttft_ms,
                                started_cached.unwrap_or(0),
                                started_restore_ms,
                            );
                            head_sent = true;
                        }
                        saw_first_token = true;
                        raw.clear();
                        txt.clear();
                        state.tokenizer.push_token_bytes(id, true, &mut raw);
                        utf8.push_into(&raw, &mut txt);
                        if !txt.is_empty() {
                            append_completion_sse_text(&mut write_buf, &prefix, &txt, None);
                        }
                    }
                    GenEvent::Done {
                        prompt_tokens,
                        cached_tokens,
                        completion_tokens,
                        finish_reason,
                        state_restore_ms,
                    } => {
                        if !head_sent {
                            let ttft_ms = first_token_at
                                .unwrap_or_else(Instant::now)
                                .duration_since(req_t0)
                                .as_secs_f64()
                                * 1000.0;
                            let cached = started_cached.unwrap_or(cached_tokens);
                            let restore = if started_restore_ms > 0.0 {
                                started_restore_ms
                            } else {
                                state_restore_ms
                            };
                            append_sse_head_with_telemetry(&mut write_buf, ttft_ms, cached, restore);
                            head_sent = true;
                        }
                        txt.clear();
                        utf8.flush_into(&mut txt);
                        append_completion_sse_text(
                            &mut write_buf,
                            &prefix,
                            &txt,
                            Some((prompt_tokens, cached_tokens, completion_tokens, &finish_reason)),
                        );
                        finished = true;
                        break;
                    }
                    GenEvent::Error(e) => {
                        if !head_sent {
                            let ttft_ms = first_token_at
                                .unwrap_or_else(Instant::now)
                                .duration_since(req_t0)
                                .as_secs_f64()
                                * 1000.0;
                            append_sse_head_with_telemetry(
                                &mut write_buf,
                                ttft_ms,
                                started_cached.unwrap_or(0),
                                started_restore_ms,
                            );
                            head_sent = true;
                        }
                        write_buf.extend_from_slice(b"data: {\"error\":\"");
                        write_json_escaped(&mut write_buf, &e);
                        write_buf.extend_from_slice(b"\"}\n\ndata: [DONE]\n\n");
                        finished = true;
                        break;
                    }
                }
            }
            if !write_buf.is_empty() && stream.write_all(&write_buf).await.is_err() {
                return Ok(());
            }
            if finished {
                let _ = stream.flush().await;
                break;
            }
        }
        return Ok(());
    }

    let mut ids = Vec::new();
    let mut p_toks = 0;
    let mut cached_toks = 0usize;
    let mut restore_ms = 0.0f64;
    let mut first_token_at: Option<Instant> = None;
    let mut c_toks = 0;
    let mut fr = "stop".to_string();
    while let Some(ev) = rx.recv().await {
        match ev {
            GenEvent::Started {
                cached_tokens,
                state_restore_ms,
            } => {
                cached_toks = cached_tokens;
                restore_ms = state_restore_ms;
            }
            GenEvent::Token { id } => {
                if first_token_at.is_none() {
                    first_token_at = Some(Instant::now());
                }
                ids.push(id);
            }
            GenEvent::Done {
                prompt_tokens,
                cached_tokens,
                completion_tokens,
                finish_reason,
                state_restore_ms,
            } => {
                p_toks = prompt_tokens;
                if cached_tokens > 0 || cached_toks == 0 {
                    cached_toks = cached_tokens;
                }
                if state_restore_ms > 0.0 {
                    restore_ms = state_restore_ms;
                }
                c_toks = completion_tokens;
                fr = finish_reason;
                break;
            }
            GenEvent::Error(e) => {
                write_json(stream, 500, &json!({"error": e})).await?;
                return Ok(());
            }
        }
    }
    let ttft_ms = match first_token_at {
        Some(t) => t.duration_since(req_t0).as_secs_f64() * 1000.0,
        None => req_t0.elapsed().as_secs_f64() * 1000.0,
    };
    let text = state.tokenizer.decode(&ids, true);
    write_json_with_telemetry(
        stream,
        200,
        &json!({
            "id": req_id, "object": "text_completion", "created": created, "model": model,
            "choices": [{"text": text, "index": 0, "finish_reason": fr}],
            "usage": {"prompt_tokens": p_toks, "completion_tokens": c_toks, "total_tokens": p_toks + c_toks,
                      "prompt_tokens_details": {"cached_tokens": cached_toks}}
        }),
        ttft_ms,
        cached_toks,
        restore_ms,
    )
    .await
}

fn collect_delta_ref(
    d: ResponseDeltaRef<'_>,
    reasoning: &mut String,
    content: &mut String,
    tool_calls: &mut Vec<Value>,
) {
    match d {
        ResponseDeltaRef::Content(s) => content.push_str(s),
        ResponseDeltaRef::Reasoning(s) => reasoning.push_str(s),
        ResponseDeltaRef::ToolCall {
            index,
            name,
            arguments,
        } => tool_calls.push(json!({
            "id": format!("call_{index:08x}"),
            "type": "function",
            "function": {"name": name, "arguments": arguments}
        })),
    }
}

async fn accept_websocket(
    stream: &mut TcpStream,
    ws_key: &str,
    subproto: Option<String>,
) -> Result<()> {
    let mut sha = Sha1::new();
    sha.update(ws_key.as_bytes());
    sha.update(b"258EAFA5-E914-47DA-95CA-C5AB0DC85B11");
    let accept = STANDARD.encode(sha.finalize());

    let mut resp = format!(
        "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: {accept}\r\n"
    );
    if let Some(p) = subproto
        && !p.is_empty()
    {
        resp.push_str(&format!("Sec-WebSocket-Protocol: {p}\r\n"));
    }
    resp.push_str("\r\n");
    stream.write_all(resp.as_bytes()).await?;
    stream.flush().await?;
    Ok(())
}

async fn handle_websocket(
    mut stream: TcpStream,
    ws_key: String,
    subproto: Option<String>,
    state: NemoChonkServer,
) -> Result<()> {
    accept_websocket(&mut stream, &ws_key, subproto).await?;

    let mut frame_buf = Vec::with_capacity(2048);
    let mut json_buf = Vec::with_capacity(512);
    ws_send_text(
        &mut stream,
        &mut frame_buf,
        &json!({"type": "session.created", "model": state.served_model_name}).to_string(),
    )
    .await?;

    let mut staged_text = String::new();
    while let Some((opcode, payload)) = ws_read_frame(&mut stream).await? {
        match opcode {
            0x8 => {
                encode_ws_frame(&mut frame_buf, 0x8, &[]);
                let _ = stream.write_all(&frame_buf).await;
                break;
            }
            0x9 => {
                encode_ws_frame(&mut frame_buf, 0xA, &payload);
                let _ = stream.write_all(&frame_buf).await;
            }
            0x1 => {
                let Ok(mut v) = serde_json::from_slice::<Value>(&payload) else {
                    continue;
                };
                let ev_type = v.get("type").and_then(|t| t.as_str()).unwrap_or("");
                match ev_type {
                    "input_text.append" | "prefill.append" => {
                        if let Some(delta) = v.get("delta").or_else(|| v.get("text")).and_then(|t| t.as_str()) {
                            staged_text.push_str(delta);
                        }
                        json_buf.clear();
                        json_buf.extend_from_slice(b"{\"type\":\"input_text.ack\",\"bytes\":");
                        push_u64(&mut json_buf, staged_text.len() as u64);
                        json_buf.push(b'}');
                        encode_ws_frame(&mut frame_buf, 0x1, &json_buf);
                        stream.write_all(&frame_buf).await?;
                    }
                    "response.create" | "chat.completions" => {
                        let messages: Vec<ChatMessage> = if let Some(ms) = v.get_mut("messages").map(Value::take) {
                            serde_json::from_value(ms).unwrap_or_default()
                        } else {
                            let text = v
                                .get("prompt")
                                .or_else(|| v.get("text"))
                                .and_then(|t| t.as_str())
                                .map(str::to_string)
                                .unwrap_or_else(|| std::mem::take(&mut staged_text));
                            vec![ChatMessage {
                                role: "user".into(),
                                content: Some(Value::String(text)),
                                tool_calls: None,
                                tool_call_id: None,
                                name: None,
                            }]
                        };
                        let effort = v
                            .get("reasoning_effort")
                            .and_then(|e| e.as_str())
                            .and_then(ReasoningEffort::parse)
                            .unwrap_or(ReasoningEffort::Low);
                        let prompt_tokens = if payload.len() <= INLINE_TOKENIZE_MAX_BYTES {
                            render_chat_tokens(&state.tokenizer, &messages, None, effort)
                        } else {
                            let tok_arc = Arc::clone(&state.tokenizer);
                            tokio::task::spawn_blocking(move || {
                                render_chat_tokens(&tok_arc, &messages, None, effort)
                            })
                            .await
                            .context("ws tokenization task panicked")?
                        };
                        let sampling = parse_sampling(&v);
                        let cancel = CancelHandle::new();
                        let _guard = CancelGuard(cancel.clone());
                        let (tx, mut rx) = mpsc::unbounded_channel();
                        state.scheduler.submit(GenerationRequest {
                            prompt_tokens,
                            image_embeds: None,
                            sampling,
                            cancel,
                            tx,
                        })?;
                        let mut parser = MistralResponseParser::default();
                        while let Some(ev) = rx.recv().await {
                            frame_buf.clear();
                            let mut finished = false;
                            let mut pending = Some(ev);
                            while let Some(cur) = pending.take().or_else(|| rx.try_recv().ok()) {
                                match cur {
                                    GenEvent::Started { .. } => {}
                                    GenEvent::Token { id } => {
                                        parser.push_token_with(&state.tokenizer, id, |d| {
                                            append_ws_delta_frame(&mut frame_buf, &mut json_buf, d);
                                        });
                                    }
                                    GenEvent::Done {
                                        prompt_tokens,
                                        cached_tokens,
                                        completion_tokens,
                                        finish_reason,
                                        ..
                                    } => {
                                        parser.finish_with(|d| {
                                            append_ws_delta_frame(&mut frame_buf, &mut json_buf, d);
                                        });
                                        append_ws_done_json(
                                            &mut json_buf,
                                            prompt_tokens,
                                            cached_tokens,
                                            completion_tokens,
                                            &finish_reason,
                                        );
                                        append_ws_frame(&mut frame_buf, 0x1, &json_buf);
                                        finished = true;
                                        break;
                                    }
                                    GenEvent::Error(e) => {
                                        json_buf.clear();
                                        json_buf.extend_from_slice(
                                            b"{\"type\":\"error\",\"message\":\"",
                                        );
                                        write_json_escaped(&mut json_buf, &e);
                                        json_buf.extend_from_slice(b"\"}");
                                        append_ws_frame(&mut frame_buf, 0x1, &json_buf);
                                        finished = true;
                                        break;
                                    }
                                }
                            }
                            if !frame_buf.is_empty() {
                                stream.write_all(&frame_buf).await?;
                            }
                            if finished {
                                break;
                            }
                        }
                    }
                    _ => {
                        ws_send_text(
                            &mut stream,
                            &mut frame_buf,
                            &json!({"type": "ack", "received": ev_type}).to_string(),
                        )
                        .await?;
                    }
                }
            }
            _ => {}
        }
    }
    Ok(())
}

async fn ws_read_frame<R: AsyncRead + Unpin>(stream: &mut R) -> Result<Option<(u8, Vec<u8>)>> {
    let mut h = [0u8; 2];
    if stream.read_exact(&mut h).await.is_err() {
        return Ok(None);
    }
    let opcode = h[0] & 0x0F;
    let masked = (h[1] & 0x80) != 0;
    let mut len = (h[1] & 0x7F) as usize;
    if len == 126 {
        let mut ext = [0u8; 2];
        stream.read_exact(&mut ext).await?;
        len = u16::from_be_bytes(ext) as usize;
    } else if len == 127 {
        let mut ext = [0u8; 8];
        stream.read_exact(&mut ext).await?;
        len = u64::from_be_bytes(ext) as usize;
    }
    let mut mask = [0u8; 4];
    if masked {
        stream.read_exact(&mut mask).await?;
    }
    let mut payload = vec![0u8; len];
    if len > 0 {
        stream.read_exact(&mut payload).await?;
        if masked {
            for (i, b) in payload.iter_mut().enumerate() {
                *b ^= mask[i & 3];
            }
        }
    }
    Ok(Some((opcode, payload)))
}

async fn ws_send_text<W: AsyncWrite + Unpin>(
    stream: &mut W,
    frame_buf: &mut Vec<u8>,
    text: &str,
) -> Result<()> {
    encode_ws_frame(frame_buf, 0x1, text.as_bytes());
    stream.write_all(frame_buf).await?;
    stream.flush().await?;
    Ok(())
}

async fn ws_send_json<W: AsyncWrite + Unpin>(
    stream: &mut W,
    frame_buf: &mut Vec<u8>,
    val: &Value,
) -> Result<()> {
    let text = serde_json::to_string(val)?;
    ws_send_text(stream, frame_buf, &text).await
}

pub fn stable_draft_prefix(raw: &str, finalize: bool) -> &str {
    if finalize {
        return raw;
    }
    let Some((last_ws_idx, _)) = raw.char_indices().rev().find(|(_, c)| c.is_whitespace()) else {
        return "";
    };
    raw[..last_ws_idx].trim_end_matches(char::is_whitespace)
}

fn prefill_ack_value(r: &WarmPrefillResult) -> Value {
    let mut obj = json!({
        "type": "prefill_ack",
        "stage": r.stage.as_str(),
        "session_id": r.session_id,
        "total_tokens": r.total_tokens,
        "reused_tokens": r.reused_tokens,
        "prefilled_tokens": r.prefilled_tokens,
        "prefill_ms": r.prefill_ms,
        "restore_ms": r.restore_ms,
        "cached_snapshot": r.cached_snapshot,
        "used_live_vram": r.used_live_vram,
    });
    if let Some(seq) = r.seq {
        obj["seq"] = json!(seq);
    }
    if r.fallback {
        obj["fallback"] = json!(true);
    }
    obj
}

pub fn base_has_trailing_empty_think(
    base_messages: &[ChatMessage],
    effort: ReasoningEffort,
) -> bool {
    effort == ReasoningEffort::None
        && base_messages
            .last()
            .is_some_and(|m| matches!(m.role.as_str(), "user" | "tool"))
}

pub fn append_draft_user_tokens(
    tok: &TekkenTokenizer,
    base_tokens: &[u32],
    has_trailing_empty_think: bool,
    effort: ReasoningEffort,
    stable_text: &str,
) -> Vec<u32> {
    let prefix_len = if has_trailing_empty_think
        && base_tokens.ends_with(&[THINK_START_TOKEN_ID, THINK_END_TOKEN_ID])
    {
        base_tokens.len() - 2
    } else {
        base_tokens.len()
    };
    let mut out = Vec::with_capacity(prefix_len + stable_text.len() / 3 + 8);
    out.extend_from_slice(&base_tokens[..prefix_len]);
    out.push(INST_START_TOKEN_ID);
    tok.encode_ordinary_into(stable_text, &mut out);
    out.push(INST_END_TOKEN_ID);
    if effort == ReasoningEffort::None {
        out.push(THINK_START_TOKEN_ID);
        out.push(THINK_END_TOKEN_ID);
    }
    out
}

#[derive(Default)]
struct WsPrefillConnState {
    session_id: Option<String>,
    base_messages: Vec<ChatMessage>,
    tools: Option<Vec<Value>>,
    effort: Option<ReasoningEffort>,
    base_tokens: Vec<u32>,
    base_has_trailing_empty_think: bool,
    draft_text: String,
    last_target_tokens: Vec<u32>,
}

impl WsPrefillConnState {
    fn reset_draft(&mut self) {
        self.draft_text.clear();
        self.last_target_tokens = self.base_tokens.clone();
    }
}

async fn render_ws_tokens(
    tok: Arc<TekkenTokenizer>,
    messages: Vec<ChatMessage>,
    tools: Option<Vec<Value>>,
    effort: ReasoningEffort,
    inline: bool,
) -> Result<Vec<u32>, String> {
    if inline {
        Ok(render_chat_tokens(
            &tok,
            &messages,
            tools.as_deref(),
            effort,
        ))
    } else {
        tokio::task::spawn_blocking(move || {
            render_chat_tokens(&tok, &messages, tools.as_deref(), effort)
        })
        .await
        .map_err(|e| format!("tokenization task panicked: {e}"))
    }
}

struct WarmJobSpec {
    stage: WarmStage,
    session_id: Option<String>,
    seq: Option<u64>,
    tokens: Vec<u32>,
}

fn submit_warm_job(
    scheduler: &SchedulerHandle,
    client_id: u64,
    spec: WarmJobSpec,
    warm_res_tx: &mpsc::UnboundedSender<WarmPrefillResult>,
    forwarders: &mut tokio::task::JoinSet<()>,
) -> Result<()> {
    let (ack_tx, ack_rx) = oneshot::channel();
    scheduler.submit_warm(WarmPrefillRequest {
        client_id,
        stage: spec.stage,
        session_id: spec.session_id,
        seq: spec.seq,
        tokens: spec.tokens,
        ack: ack_tx,
    })?;
    let tx = warm_res_tx.clone();
    forwarders.spawn(async move {
        if let Ok(res) = ack_rx.await {
            let _ = tx.send(res);
        }
    });
    Ok(())
}

async fn handle_ws_prefill(
    mut stream: TcpStream,
    ws_key: String,
    subproto: Option<String>,
    state: NemoChonkServer,
) -> Result<()> {
    accept_websocket(&mut stream, &ws_key, subproto).await?;
    let (mut rd, mut wr) = tokio::io::split(stream);
    let client_id = WARM_CLIENT_COUNTER.fetch_add(1, Ordering::Relaxed).wrapping_add(1);

    let (frame_tx, mut frame_rx) = mpsc::unbounded_channel::<Option<(u8, Vec<u8>)>>();
    let reader = tokio::spawn(async move {
        loop {
            match ws_read_frame(&mut rd).await {
                Ok(Some((op, payload))) => {
                    let is_close = op == 0x8;
                    if frame_tx.send(Some((op, payload))).is_err() || is_close {
                        break;
                    }
                }
                _ => {
                    let _ = frame_tx.send(None);
                    break;
                }
            }
        }
    });

    let (warm_res_tx, mut warm_res_rx) = mpsc::unbounded_channel::<WarmPrefillResult>();
    let mut forwarders: tokio::task::JoinSet<()> = tokio::task::JoinSet::new();
    let mut frame_buf = Vec::with_capacity(2048);
    let mut conn = WsPrefillConnState {
        effort: Some(ReasoningEffort::Low),
        ..Default::default()
    };

    let run_res: Result<()> = async {
        let ready = json!({
            "type": "ready",
            "model": state.served_model_name,
            "max_seq_len": state.scheduler.max_seq_len,
            "protocol": WS_PREFILL_PROTOCOL_VERSION,
        });
        ws_send_json(&mut wr, &mut frame_buf, &ready).await?;

        loop {
            tokio::select! {
                frame = frame_rx.recv() => {
                    let Some(frame) = frame else { break; };
                    let Some((op, payload)) = frame else { break; };
                    match op {
                        0x8 => {
                            encode_ws_frame(&mut frame_buf, 0x8, &[]);
                            let _ = wr.write_all(&frame_buf).await;
                            break;
                        }
                        0x9 => {
                            encode_ws_frame(&mut frame_buf, 0xA, &payload);
                            let _ = wr.write_all(&frame_buf).await;
                        }
                        0x1 | 0x2 => {
                            let Ok(v) = serde_json::from_slice::<Value>(&payload) else {
                                continue;
                            };
                            let msg_type = v.get("type").and_then(Value::as_str).unwrap_or("");
                            match msg_type {
                                "ping" => {
                                    ws_send_json(&mut wr, &mut frame_buf, &json!({"type": "pong"})).await?;
                                }
                                "reset" => {
                                    if let Some(sid) = v.get("session_id").and_then(Value::as_str) {
                                        conn.session_id = Some(sid.to_string());
                                    }
                                    conn.reset_draft();
                                    let _ = state.scheduler.reset_warm(client_id);
                                    ws_send_json(
                                        &mut wr,
                                        &mut frame_buf,
                                        &json!({"type": "reset_ack", "session_id": conn.session_id}),
                                    )
                                    .await?;
                                }
                                "system" => {
                                    if let Some(sid) = v.get("session_id").and_then(Value::as_str) {
                                        conn.session_id = Some(sid.to_string());
                                    }
                                    let mut messages: Vec<ChatMessage> = v
                                        .get("messages")
                                        .and_then(|m| serde_json::from_value(m.clone()).ok())
                                        .unwrap_or_default();
                                    if messages.is_empty()
                                        && let Some(content) =
                                            v.get("content").and_then(Value::as_str)
                                    {
                                        messages.push(ChatMessage {
                                            role: "system".into(),
                                            content: Some(Value::String(content.to_string())),
                                            tool_calls: None,
                                            tool_call_id: None,
                                            name: None,
                                        });
                                    }
                                    if messages.is_empty() {
                                        ws_send_json(
                                            &mut wr,
                                            &mut frame_buf,
                                            &json!({"type": "error", "message": "system requires messages or content"}),
                                        )
                                        .await?;
                                        continue;
                                    }
                                    let tools: Option<Vec<Value>> = v
                                        .get("tools")
                                        .and_then(Value::as_array)
                                        .cloned()
                                        .filter(|a| !a.is_empty());
                                    let effort = resolve_chat_effort(
                                        v.get("reasoning_effort").and_then(Value::as_str),
                                        v.get("enable_thinking").and_then(Value::as_bool),
                                    );
                                    let tokens = match render_ws_tokens(
                                        Arc::clone(&state.tokenizer),
                                        messages.clone(),
                                        tools.clone(),
                                        effort,
                                        payload.len() <= INLINE_TOKENIZE_MAX_BYTES,
                                    )
                                    .await
                                    {
                                        Ok(t) => t,
                                        Err(e) => {
                                            ws_send_json(
                                                &mut wr,
                                                &mut frame_buf,
                                                &json!({"type": "error", "message": e}),
                                            )
                                            .await?;
                                            continue;
                                        }
                                    };
                                    conn.base_has_trailing_empty_think =
                                        base_has_trailing_empty_think(&messages, effort);
                                    conn.base_messages = messages;
                                    conn.tools = tools;
                                    conn.effort = Some(effort);
                                    conn.base_tokens = tokens.clone();
                                    conn.last_target_tokens = tokens.clone();
                                    conn.draft_text.clear();
                                    let cap = state.scheduler.warm_max_tokens();
                                    let warm_tokens =
                                        tokens[..tokens.len().min(cap)].to_vec();
                                    if let Err(e) = submit_warm_job(
                                        &state.scheduler,
                                        client_id,
                                        WarmJobSpec {
                                            stage: WarmStage::System,
                                            session_id: conn.session_id.clone(),
                                            seq: None,
                                            tokens: warm_tokens,
                                        },
                                        &warm_res_tx,
                                        &mut forwarders,
                                    ) {
                                        ws_send_json(
                                            &mut wr,
                                            &mut frame_buf,
                                            &json!({"type": "error", "message": e.to_string()}),
                                        )
                                        .await?;
                                    }
                                }
                                "draft" => {
                                    if let Some(sid) = v.get("session_id").and_then(Value::as_str) {
                                        conn.session_id = Some(sid.to_string());
                                    }
                                    if let Some(text) = v.get("text").and_then(Value::as_str) {
                                        conn.draft_text = text.to_string();
                                    }
                                    if let Some(append) = v.get("append").and_then(Value::as_str) {
                                        conn.draft_text.push_str(append);
                                    }
                                    let finalize = v
                                        .get("finalize")
                                        .and_then(Value::as_bool)
                                        .unwrap_or(false);
                                    let seq = v.get("seq").and_then(Value::as_u64);
                                    let min_delta = v
                                        .get("min_delta_tokens")
                                        .and_then(Value::as_u64)
                                        .unwrap_or(4) as usize;
                                    let min_delta = min_delta.max(1);
                                    let stable = stable_draft_prefix(&conn.draft_text, finalize).to_string();
                                    if stable.is_empty() {
                                        let total = conn.last_target_tokens.len();
                                        let ack = WarmPrefillResult {
                                            stage: WarmStage::Draft,
                                            session_id: conn.session_id.clone(),
                                            seq,
                                            total_tokens: total,
                                            reused_tokens: total,
                                            prefilled_tokens: 0,
                                            prefill_ms: 0.0,
                                            restore_ms: 0.0,
                                            cached_snapshot: false,
                                            used_live_vram: false,
                                            fallback: false,
                                        };
                                        ws_send_json(&mut wr, &mut frame_buf, &prefill_ack_value(&ack))
                                            .await?;
                                        continue;
                                    }
                                    let effort = conn.effort.unwrap_or(ReasoningEffort::Low);
                                    let tokens = if !conn.base_tokens.is_empty() {
                                        if stable.len() <= INLINE_TOKENIZE_MAX_BYTES {
                                            append_draft_user_tokens(
                                                &state.tokenizer,
                                                &conn.base_tokens,
                                                conn.base_has_trailing_empty_think,
                                                effort,
                                                &stable,
                                            )
                                        } else {
                                            let tok_arc = Arc::clone(&state.tokenizer);
                                            let base_toks = conn.base_tokens.clone();
                                            let has_tail = conn.base_has_trailing_empty_think;
                                            match tokio::task::spawn_blocking(move || {
                                                append_draft_user_tokens(
                                                    &tok_arc, &base_toks, has_tail, effort, &stable,
                                                )
                                            })
                                            .await
                                            {
                                                Ok(t) => t,
                                                Err(e) => {
                                                    ws_send_json(
                                                        &mut wr,
                                                        &mut frame_buf,
                                                        &json!({"type": "error", "message": format!("tokenization task panicked: {e}")}),
                                                    )
                                                    .await?;
                                                    continue;
                                                }
                                            }
                                        }
                                    } else {
                                        let mut msgs = conn.base_messages.clone();
                                        msgs.push(ChatMessage {
                                            role: "user".into(),
                                            content: Some(Value::String(stable)),
                                            tool_calls: None,
                                            tool_call_id: None,
                                            name: None,
                                        });
                                        match render_ws_tokens(
                                            Arc::clone(&state.tokenizer),
                                            msgs,
                                            conn.tools.clone(),
                                            effort,
                                            payload.len() <= INLINE_TOKENIZE_MAX_BYTES,
                                        )
                                        .await
                                        {
                                            Ok(t) => t,
                                            Err(e) => {
                                                ws_send_json(
                                                    &mut wr,
                                                    &mut frame_buf,
                                                    &json!({"type": "error", "message": e}),
                                                )
                                                .await?;
                                                continue;
                                            }
                                        }
                                    };
                                    let last_len = conn.last_target_tokens.len();
                                    let lcp =
                                        crate::scheduler::longest_common_prefix(&conn.last_target_tokens, &tokens);
                                    let reuse_ok = lcp == last_len;
                                    if reuse_ok && tokens.len() <= last_len && lcp == tokens.len() {
                                        conn.last_target_tokens.truncate(tokens.len());
                                        let ack = WarmPrefillResult {
                                            stage: WarmStage::Draft,
                                            session_id: conn.session_id.clone(),
                                            seq,
                                            total_tokens: tokens.len(),
                                            reused_tokens: tokens.len(),
                                            prefilled_tokens: 0,
                                            prefill_ms: 0.0,
                                            restore_ms: 0.0,
                                            cached_snapshot: false,
                                            used_live_vram: false,
                                            fallback: false,
                                        };
                                        ws_send_json(&mut wr, &mut frame_buf, &prefill_ack_value(&ack))
                                            .await?;
                                        continue;
                                    }
                                    if reuse_ok
                                        && tokens.len() > last_len
                                        && tokens.len() - last_len < min_delta
                                    {
                                        let ack = WarmPrefillResult {
                                            stage: WarmStage::Draft,
                                            session_id: conn.session_id.clone(),
                                            seq,
                                            total_tokens: tokens.len(),
                                            reused_tokens: last_len,
                                            prefilled_tokens: 0,
                                            prefill_ms: 0.0,
                                            restore_ms: 0.0,
                                            cached_snapshot: false,
                                            used_live_vram: false,
                                            fallback: false,
                                        };
                                        ws_send_json(&mut wr, &mut frame_buf, &prefill_ack_value(&ack))
                                            .await?;
                                        continue;
                                    }
                                    let cap = state.scheduler.warm_max_tokens();
                                    let warm_tokens = tokens[..tokens.len().min(cap)].to_vec();
                                    conn.last_target_tokens = tokens;
                                    if let Err(e) = submit_warm_job(
                                        &state.scheduler,
                                        client_id,
                                        WarmJobSpec {
                                            stage: WarmStage::Draft,
                                            session_id: conn.session_id.clone(),
                                            seq,
                                            tokens: warm_tokens,
                                        },
                                        &warm_res_tx,
                                        &mut forwarders,
                                    ) {
                                        ws_send_json(
                                            &mut wr,
                                            &mut frame_buf,
                                            &json!({"type": "error", "message": e.to_string()}),
                                        )
                                        .await?;
                                    }
                                }
                                other => {
                                    ws_send_json(
                                        &mut wr,
                                        &mut frame_buf,
                                        &json!({"type": "error", "message": format!("unsupported message type '{other}'")}),
                                    )
                                    .await?;
                                }
                            }
                        }
                        _ => {}
                    }
                }
                warm_res = warm_res_rx.recv() => {
                    if let Some(r) = warm_res {
                        ws_send_json(&mut wr, &mut frame_buf, &prefill_ack_value(&r)).await?;
                    }
                }
            }
        }
        Ok(())
    }
    .await;

    forwarders.abort_all();
    reader.abort();
    let _ = state.scheduler.release_warm(client_id);
    run_res
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_sampling_defaults_to_mistral_official_and_allows_overrides() {
        let def = parse_sampling(&json!({}));
        assert!((def.temperature - 1.0).abs() < 1e-6);
        assert!((def.top_p - 1.0).abs() < 1e-6);
        assert!((def.min_p - 0.005).abs() < 1e-6);

        let custom = parse_sampling(&json!({"temperature": 0.0, "top_p": 0.9, "min_p": 0.02, "max_tokens": 64}));
        assert!((custom.temperature - 0.0).abs() < 1e-6);
        assert!((custom.top_p - 0.9).abs() < 1e-6);
        assert!((custom.min_p - 0.02).abs() < 1e-6);
        assert_eq!(custom.max_tokens, 64);
    }

    #[test]
    fn response_format_appends_trailing_user_suffix_preserving_prefix_cache() {
        let tok = crate::tokenizer::TekkenTokenizer::synthetic_for_test();
        let base_msgs = vec![
            ChatMessage {
                role: "system".into(),
                content: Some(Value::String("You are a coding assistant.".into())),
                tool_calls: None,
                tool_call_id: None,
                name: None,
            },
            ChatMessage {
                role: "user".into(),
                content: Some(Value::String("Inspect main.rs".into())),
                tool_calls: None,
                tool_call_id: None,
                name: None,
            },
        ];
        let base_tokens = render_chat_tokens(&tok, &base_msgs, None, ReasoningEffort::Low);

        let mut msgs_rf = base_msgs.clone();
        assert!(inject_response_format_instruction(
            &mut msgs_rf,
            &json!({"type": "json_object"})
        ));
        assert_eq!(msgs_rf[0].role, "system");
        assert_eq!(msgs_rf[0].content, base_msgs[0].content);
        assert_eq!(msgs_rf.len(), 3);
        assert_eq!(msgs_rf[2].role, "user");

        let rf_tokens = render_chat_tokens(&tok, &msgs_rf, None, ReasoningEffort::Low);
        assert!(
            rf_tokens.starts_with(&base_tokens),
            "prefix tokens must stay identical when response_format is injected"
        );

        let rf_none = render_chat_tokens(&tok, &msgs_rf, None, ReasoningEffort::None);
        let decoded_none = tok.decode(&rf_none, false);
        assert!(decoded_none.ends_with("[THINK][/THINK]"));
    }

    #[test]
    fn write_json_escaped_matches_serde_json_on_all_escapes_and_utf8() {
        let mut sample = String::from("hello \"world\" \\ / \n \r \t \x08 \x0c rockets 🚀 日本語");
        for b in 0u8..0x20u8 {
            sample.push(b as char);
        }
        let mut buf = Vec::new();
        buf.push(b'"');
        write_json_escaped(&mut buf, &sample);
        buf.push(b'"');
        let got = String::from_utf8(buf).unwrap();
        let expected = serde_json::to_string(&sample).unwrap();
        assert_eq!(got, expected);
    }

    #[test]
    fn sse_chat_and_completion_formatters_emit_valid_openai_json() {
        let mut prefix = Vec::new();
        build_chat_sse_prefix(&mut prefix, "chatcmpl-1", 12345, "model-\"x\"");
        let mut buf = Vec::new();
        append_chat_sse_delta(
            &mut buf,
            &prefix,
            &crate::chat_template::ResponseDeltaRef::Content("hi\n\"there\""),
        );
        append_chat_sse_delta(
            &mut buf,
            &prefix,
            &crate::chat_template::ResponseDeltaRef::Reasoning("think"),
        );
        append_chat_sse_delta(
            &mut buf,
            &prefix,
            &crate::chat_template::ResponseDeltaRef::ToolCall {
                index: 2,
                name: "get_weather",
                arguments: "{\"city\":\"SF\"}",
            },
        );
        let text = String::from_utf8(buf).unwrap();
        let lines: Vec<&str> = text
            .split("\n\n")
            .filter(|s| !s.is_empty())
            .collect();
        assert_eq!(lines.len(), 3);
        let v0: Value = serde_json::from_str(lines[0].strip_prefix("data: ").unwrap()).unwrap();
        assert_eq!(v0["id"], "chatcmpl-1");
        assert_eq!(v0["model"], "model-\"x\"");
        assert_eq!(v0["choices"][0]["delta"]["content"], "hi\n\"there\"");
        let v1: Value = serde_json::from_str(lines[1].strip_prefix("data: ").unwrap()).unwrap();
        assert_eq!(v1["choices"][0]["delta"]["reasoning_content"], "think");
        let v2: Value = serde_json::from_str(lines[2].strip_prefix("data: ").unwrap()).unwrap();
        assert_eq!(v2["choices"][0]["delta"]["tool_calls"][0]["index"], 2);
        assert_eq!(
            v2["choices"][0]["delta"]["tool_calls"][0]["id"],
            "call_00000002"
        );
        assert_eq!(
            v2["choices"][0]["delta"]["tool_calls"][0]["function"]["name"],
            "get_weather"
        );

        let mut c_prefix = Vec::new();
        build_completion_sse_prefix(&mut c_prefix, "cmpl-9", 999, "m");
        let mut c_buf = Vec::new();
        append_completion_sse_text(&mut c_buf, &c_prefix, "ok\t1", None);
        let cv: Value = serde_json::from_str(
            std::str::from_utf8(&c_buf)
                .unwrap()
                .strip_prefix("data: ")
                .unwrap()
                .trim_end(),
        )
        .unwrap();
        assert_eq!(cv["object"], "text_completion");
        assert_eq!(cv["choices"][0]["text"], "ok\t1");
        assert!(cv["choices"][0]["finish_reason"].is_null());

        let mut done_chat = Vec::new();
        append_chat_sse_done(&mut done_chat, &prefix, 10, 4, 5, "stop");
        let done_chat_str = std::str::from_utf8(&done_chat).unwrap();
        let done_chat_json = done_chat_str
            .strip_prefix("data: ")
            .unwrap()
            .strip_suffix("\n\ndata: [DONE]\n\n")
            .unwrap();
        let dcv: Value = serde_json::from_str(done_chat_json).unwrap();
        assert_eq!(dcv["choices"][0]["finish_reason"], "stop");
        assert_eq!(dcv["usage"]["total_tokens"], 15);
        assert_eq!(dcv["usage"]["prompt_tokens_details"]["cached_tokens"], 4);

        let mut done_cmpl = Vec::new();
        append_completion_sse_text(&mut done_cmpl, &c_prefix, "end", Some((8, 2, 3, "length")));
        let done_cmpl_str = std::str::from_utf8(&done_cmpl).unwrap();
        let done_cmpl_json = done_cmpl_str
            .strip_prefix("data: ")
            .unwrap()
            .strip_suffix("\n\ndata: [DONE]\n\n")
            .unwrap();
        let dcm: Value = serde_json::from_str(done_cmpl_json).unwrap();
        assert_eq!(dcm["choices"][0]["text"], "end");
        assert_eq!(dcm["choices"][0]["finish_reason"], "length");
        assert_eq!(dcm["usage"]["total_tokens"], 11);

        let mut ws_done = Vec::new();
        append_ws_done_json(&mut ws_done, 12, 6, 7, "stop");
        let wdv: Value = serde_json::from_slice(&ws_done).unwrap();
        assert_eq!(wdv["type"], "response.done");
        assert_eq!(wdv["usage"]["prompt_tokens"], 12);
        assert_eq!(wdv["usage"]["completion_tokens"], 7);
        assert_eq!(wdv["usage"]["prompt_tokens_details"]["cached_tokens"], 6);
    }

    #[test]
    fn ws_frame_encoder_packs_header_and_payload_in_single_buffer() {
        let mut buf = Vec::new();
        encode_ws_frame(&mut buf, 0x1, b"abc");
        assert_eq!(buf, vec![0x81, 3, b'a', b'b', b'c']);

        let med = vec![b'x'; 200];
        encode_ws_frame(&mut buf, 0x1, &med);
        assert_eq!(buf[0], 0x81);
        assert_eq!(buf[1], 126);
        assert_eq!(u16::from_be_bytes([buf[2], buf[3]]), 200);
        assert_eq!(buf.len(), 4 + 200);
    }

    #[tokio::test]
    async fn e2e_mock_sse_chat_and_completion_roundtrip() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        drop(listener);
        let state = NemoChonkServer {
            served_model_name: "mock-nc".to_string(),
            tokenizer: Arc::new(TekkenTokenizer::synthetic_for_test()),
            scheduler: SchedulerHandle::spawn_mock(),
            vision: None,
        };
        let srv = tokio::spawn(bind_and_serve(addr, state));
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;

        let mut sock = TcpStream::connect(addr).await.unwrap();
        let req_body = r#"{"model":"mock-nc","messages":[{"role":"user","content":"hi"}],"max_tokens":5,"stream":true}"#;
        let http_req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{req_body}",
            req_body.len()
        );
        sock.write_all(http_req.as_bytes()).await.unwrap();
        let mut resp = Vec::new();
        sock.read_to_end(&mut resp).await.unwrap();
        let resp_str = String::from_utf8(resp).unwrap();
        assert!(resp_str.starts_with("HTTP/1.1 200 OK\r\n"));
        assert!(resp_str.contains("data: [DONE]\n\n"));
        assert!(resp_str.contains("\"completion_tokens\":5"));
        let data_chunks: Vec<Value> = resp_str
            .split("\n\n")
            .filter_map(|p| p.strip_prefix("data: "))
            .filter(|d| *d != "[DONE]")
            .map(|d| serde_json::from_str(d).unwrap())
            .collect();
        assert!(data_chunks.len() >= 2);
        srv.abort();
    }

    #[test]
    fn append_draft_user_tokens_matches_full_render_across_efforts_and_histories() {
        let tok = TekkenTokenizer::synthetic_for_test();
        let tools = vec![json!({
            "type": "function",
            "function": {"name": "read_file", "description": "Read file", "parameters": {"type": "object"}}
        })];
        let histories: Vec<Vec<ChatMessage>> = vec![
            vec![ChatMessage {
                role: "system".into(),
                content: Some(Value::String("You are a sharp coding assistant.".into())),
                tool_calls: None,
                tool_call_id: None,
                name: None,
            }],
            vec![
                ChatMessage {
                    role: "system".into(),
                    content: Some(Value::String("System.".into())),
                    tool_calls: None,
                    tool_call_id: None,
                    name: None,
                },
                ChatMessage {
                    role: "user".into(),
                    content: Some(Value::String("first question".into())),
                    tool_calls: None,
                    tool_call_id: None,
                    name: None,
                },
            ],
            vec![
                ChatMessage {
                    role: "system".into(),
                    content: Some(Value::String("System.".into())),
                    tool_calls: None,
                    tool_call_id: None,
                    name: None,
                },
                ChatMessage {
                    role: "user".into(),
                    content: Some(Value::String("q".into())),
                    tool_calls: None,
                    tool_call_id: None,
                    name: None,
                },
                ChatMessage {
                    role: "assistant".into(),
                    content: Some(Value::String("a".into())),
                    tool_calls: None,
                    tool_call_id: None,
                    name: None,
                },
                ChatMessage {
                    role: "tool".into(),
                    content: Some(Value::String("ok".into())),
                    tool_calls: None,
                    tool_call_id: Some("call_1".into()),
                    name: Some("read_file".into()),
                },
            ],
        ];
        for effort in [
            ReasoningEffort::None,
            ReasoningEffort::Low,
            ReasoningEffort::High,
            ReasoningEffort::Max,
        ] {
            for base_msgs in &histories {
                for ts in [None, Some(tools.as_slice())] {
                    let base_tokens = render_chat_tokens(&tok, base_msgs, ts, effort);
                    let has_tail = base_has_trailing_empty_think(base_msgs, effort);
                    let draft = "line 1\n\"quoted\" 🚀";
                    let got =
                        append_draft_user_tokens(&tok, &base_tokens, has_tail, effort, draft);
                    let mut full_msgs = base_msgs.clone();
                    full_msgs.push(ChatMessage {
                        role: "user".into(),
                        content: Some(Value::String(draft.to_string())),
                        tool_calls: None,
                        tool_call_id: None,
                        name: None,
                    });
                    let expected = render_chat_tokens(&tok, &full_msgs, ts, effort);
                    assert_eq!(got, expected, "effort={effort:?} has_tail={has_tail}");
                }
            }
        }
    }

    #[test]
    fn append_sse_head_with_telemetry_matches_header_format() {
        let mut buf = Vec::new();
        append_sse_head_with_telemetry(&mut buf, 12.345, 256, 1.2);
        let got = String::from_utf8(buf).unwrap();
        let expected = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n{}\r\n",
            telemetry_headers_block(12.345, 256, 1.2)
        );
        assert_eq!(got, expected);
    }
}
