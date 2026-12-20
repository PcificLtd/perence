use std::collections::HashMap;
use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use serde_json::{Value, json};
use sha1::{Digest, Sha1};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::mpsc;
use tracing::info;

use nemochonk_core::config::{EOS_TOKEN_ID, ReasoningEffort};

use crate::chat_template::{ChatMessage, MistralResponseParser, ResponseDelta, render_chat_tokens};
use crate::scheduler::{CancelHandle, GenEvent, GenerationRequest, SamplingParams, SchedulerHandle};
use crate::tokenizer::TekkenTokenizer;

const MAX_BODY_BYTES: usize = 64 * 1024 * 1024;
static REQ_COUNTER: AtomicU64 = AtomicU64::new(0);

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

#[derive(Clone)]
pub struct NemoChonkServer {
    pub served_model_name: String,
    pub tokenizer: Arc<TekkenTokenizer>,
    pub scheduler: SchedulerHandle,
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
    let mut req_line = String::new();
    let n = reader.read_line(&mut req_line).await?;
    if n == 0 {
        return Ok(());
    }
    let parts: Vec<&str> = req_line.split_whitespace().collect();
    if parts.len() < 2 {
        return Ok(());
    }
    let method = parts[0].to_string();
    let path = parts[1].split('?').next().unwrap_or(parts[1]).to_string();

    let mut headers = HashMap::new();
    loop {
        let mut line = String::new();
        let read = reader.read_line(&mut line).await?;
        if read == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        }
    }

    if path == "/v1/realtime"
        && headers
            .get("upgrade")
            .is_some_and(|v| v.eq_ignore_ascii_case("websocket"))
    {
        let key = headers.get("sec-websocket-key").cloned().unwrap_or_default();
        let proto = headers
            .get("sec-websocket-protocol")
            .map(|p| p.split(',').next().unwrap_or("").trim().to_string());
        let stream = reader.into_inner();
        return handle_websocket(stream, key, proto, state).await;
    }

    let content_len: usize = headers
        .get("content-length")
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    if content_len > MAX_BODY_BYTES {
        let mut s = reader.into_inner();
        write_json(&mut s, 413, &json!({"error": "body too large"})).await?;
        return Ok(());
    }
    let mut body = vec![0u8; content_len];
    if content_len > 0 {
        reader.read_exact(&mut body).await?;
    }
    let mut stream = reader.into_inner();

    match (method.as_str(), path.as_str()) {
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

async fn write_json(stream: &mut TcpStream, status: u16, val: &Value) -> Result<()> {
    let body = serde_json::to_vec(val)?;
    let reason = match status {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        413 => "Payload Too Large",
        _ => "Internal Server Error",
    };
    let head = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(head.as_bytes()).await?;
    stream.write_all(&body).await?;
    stream.flush().await?;
    Ok(())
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
    let v: Value = match serde_json::from_slice(body) {
        Ok(x) => x,
        Err(e) => {
            write_json(stream, 400, &json!({"error": format!("bad json: {e}")})).await?;
            return Ok(());
        }
    };
    let msgs_val = match v.get("messages") {
        Some(m) => m.clone(),
        None => {
            write_json(stream, 400, &json!({"error": "missing messages"})).await?;
            return Ok(());
        }
    };
    let mut messages: Vec<ChatMessage> = serde_json::from_value(msgs_val)?;
    let expects_json = v
        .get("response_format")
        .is_some_and(|rf| inject_response_format_instruction(&mut messages, rf));
    let tools_vec: Option<Vec<Value>> = v.get("tools").and_then(|t| t.as_array()).cloned();
    let effort = v
        .get("reasoning_effort")
        .and_then(|e| e.as_str())
        .and_then(ReasoningEffort::parse)
        .unwrap_or(ReasoningEffort::Low);
    let is_stream = v.get("stream").and_then(|x| x.as_bool()).unwrap_or(false);
    let _include_usage = v
        .get("stream_options")
        .and_then(|o| o.get("include_usage"))
        .and_then(|x| x.as_bool())
        .unwrap_or(true);

    let tok_arc = Arc::clone(&state.tokenizer);
    let prompt_tokens = tokio::task::spawn_blocking(move || {
        render_chat_tokens(&tok_arc, &messages, tools_vec.as_deref(), effort)
    })
    .await
    .context("tokenization task panicked")?;
    let sampling = parse_sampling(&v);
    let cancel = CancelHandle::new();
    let _guard = CancelGuard(cancel.clone());
    let (tx, mut rx) = mpsc::unbounded_channel();
    state.scheduler.submit(GenerationRequest {
        prompt_tokens,
        sampling,
        cancel,
        tx,
    })?;

    let req_id = new_id("chatcmpl");
    let created = now_secs();
    let model = v
        .get("model")
        .and_then(|m| m.as_str())
        .unwrap_or(&state.served_model_name)
        .to_string();
    let mut parser = MistralResponseParser::default();

    if is_stream {
        let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
        stream.write_all(head.as_bytes()).await?;
        let mut peek_buf = [0u8; 1];

        loop {
            let ev = tokio::select! {
                ev = rx.recv() => ev,
                rd = stream.peek(&mut peek_buf) => {
                    match rd {
                        Ok(0) | Err(_) => return Ok(()),
                        Ok(_) => rx.recv().await,
                    }
                }
            };
            let Some(ev) = ev else { break };
            match ev {
                GenEvent::Token { id } => {
                    for delta in parser.push_token(&state.tokenizer, id) {
                        let d_obj = delta_to_json(&delta);
                        let chunk = json!({
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model,
                            "choices": [{"index": 0, "delta": d_obj, "finish_reason": Value::Null}]
                        });
                        let line = format!("data: {}\n\n", serde_json::to_string(&chunk)?);
                        if stream.write_all(line.as_bytes()).await.is_err() {
                            return Ok(());
                        }
                    }
                }
                GenEvent::Done {
                    prompt_tokens,
                    cached_tokens,
                    completion_tokens,
                    finish_reason,
                } => {
                    for delta in parser.finish() {
                        let d_obj = delta_to_json(&delta);
                        let chunk = json!({
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model,
                            "choices": [{"index": 0, "delta": d_obj, "finish_reason": Value::Null}]
                        });
                        let line = format!("data: {}\n\n", serde_json::to_string(&chunk)?);
                        let _ = stream.write_all(line.as_bytes()).await;
                    }
                    let mut final_chunk = json!({
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}]
                    });
                    final_chunk["usage"] = json!({
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "total_tokens": prompt_tokens + completion_tokens,
                        "prompt_tokens_details": {"cached_tokens": cached_tokens},
                    });
                    let line = format!("data: {}\n\ndata: [DONE]\n\n", serde_json::to_string(&final_chunk)?);
                    let _ = stream.write_all(line.as_bytes()).await;
                    let _ = stream.flush().await;
                    break;
                }
                GenEvent::Error(err) => {
                    let line = format!("data: {}\n\ndata: [DONE]\n\n", json!({"error": err}));
                    let _ = stream.write_all(line.as_bytes()).await;
                    break;
                }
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

    while let Some(ev) = rx.recv().await {
        match ev {
            GenEvent::Token { id } => {
                for d in parser.push_token(&state.tokenizer, id) {
                    collect_delta(d, &mut reasoning, &mut content, &mut tool_calls);
                }
            }
            GenEvent::Done {
                prompt_tokens,
                cached_tokens,
                completion_tokens,
                finish_reason: fr,
            } => {
                for d in parser.finish() {
                    collect_delta(d, &mut reasoning, &mut content, &mut tool_calls);
                }
                p_toks = prompt_tokens;
                cached_toks = cached_tokens;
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
    write_json(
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
    )
    .await
}

async fn handle_text_completions(
    stream: &mut TcpStream,
    body: &[u8],
    state: &NemoChonkServer,
) -> Result<()> {
    let v: Value = serde_json::from_slice(body)?;
    let prompt_str = v.get("prompt").and_then(|p| p.as_str()).unwrap_or("");
    let is_stream = v.get("stream").and_then(|x| x.as_bool()).unwrap_or(false);
    let mut prompt_tokens = vec![nemochonk_core::config::BOS_TOKEN_ID];
    prompt_tokens.extend(state.tokenizer.encode_ordinary(prompt_str));
    let sampling = parse_sampling(&v);
    let cancel = CancelHandle::new();
    let _guard = CancelGuard(cancel.clone());
    let (tx, mut rx) = mpsc::unbounded_channel();
    state.scheduler.submit(GenerationRequest {
        prompt_tokens,
        sampling,
        cancel,
        tx,
    })?;

    let req_id = new_id("cmpl");
    let created = now_secs();
    let model = v
        .get("model")
        .and_then(|m| m.as_str())
        .unwrap_or(&state.served_model_name)
        .to_string();

    if is_stream {
        let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
        stream.write_all(head.as_bytes()).await?;
        let mut utf8 = crate::tokenizer::StreamingUtf8Decoder::default();
        let mut raw = Vec::new();
        while let Some(ev) = rx.recv().await {
            match ev {
                GenEvent::Token { id } => {
                    raw.clear();
                    state.tokenizer.push_token_bytes(id, true, &mut raw);
                    let txt = utf8.push(&raw);
                    if !txt.is_empty() {
                        let c = json!({
                            "id": req_id, "object": "text_completion", "created": created, "model": model,
                            "choices": [{"text": txt, "index": 0, "finish_reason": Value::Null}]
                        });
                        if stream.write_all(format!("data: {c}\n\n").as_bytes()).await.is_err() {
                            return Ok(());
                        }
                    }
                }
                GenEvent::Done { prompt_tokens, cached_tokens, completion_tokens, finish_reason } => {
                    let c = json!({
                        "id": req_id, "object": "text_completion", "created": created, "model": model,
                        "choices": [{"text": utf8.flush(), "index": 0, "finish_reason": finish_reason}],
                        "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens, "total_tokens": prompt_tokens + completion_tokens, "prompt_tokens_details": {"cached_tokens": cached_tokens}}
                    });
                    let _ = stream.write_all(format!("data: {c}\n\ndata: [DONE]\n\n").as_bytes()).await;
                    let _ = stream.flush().await;
                    break;
                }
                GenEvent::Error(e) => {
                    let _ = stream.write_all(format!("data: {}\n\ndata: [DONE]\n\n", json!({"error": e})).as_bytes()).await;
                    break;
                }
            }
        }
        return Ok(());
    }

    let mut ids = Vec::new();
    let mut p_toks = 0;
    let mut c_toks = 0;
    let mut fr = "stop".to_string();
    while let Some(ev) = rx.recv().await {
        match ev {
            GenEvent::Token { id } => ids.push(id),
            GenEvent::Done { prompt_tokens, cached_tokens: _, completion_tokens, finish_reason } => {
                p_toks = prompt_tokens;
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
    let text = state.tokenizer.decode(&ids, true);
    write_json(
        stream,
        200,
        &json!({
            "id": req_id, "object": "text_completion", "created": created, "model": model,
            "choices": [{"text": text, "index": 0, "finish_reason": fr}],
            "usage": {"prompt_tokens": p_toks, "completion_tokens": c_toks, "total_tokens": p_toks + c_toks}
        }),
    )
    .await
}

fn delta_to_json(d: &ResponseDelta) -> Value {
    match d {
        ResponseDelta::Content(s) => json!({"content": s}),
        ResponseDelta::Reasoning(s) => json!({"reasoning_content": s}),
        ResponseDelta::ToolCall {
            index,
            id,
            name,
            arguments,
        } => json!({
            "tool_calls": [{
                "index": index,
                "id": id,
                "type": "function",
                "function": {"name": name, "arguments": arguments}
            }]
        }),
    }
}

fn collect_delta(
    d: ResponseDelta,
    reasoning: &mut String,
    content: &mut String,
    tool_calls: &mut Vec<Value>,
) {
    match d {
        ResponseDelta::Content(s) => content.push_str(&s),
        ResponseDelta::Reasoning(s) => reasoning.push_str(&s),
        ResponseDelta::ToolCall {
            index: _,
            id,
            name,
            arguments,
        } => tool_calls.push(json!({
            "id": id,
            "type": "function",
            "function": {"name": name, "arguments": arguments}
        })),
    }
}

async fn handle_websocket(
    mut stream: TcpStream,
    ws_key: String,
    subproto: Option<String>,
    state: NemoChonkServer,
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

    ws_send_text(
        &mut stream,
        &json!({"type": "session.created", "model": state.served_model_name}).to_string(),
    )
    .await?;

    let mut staged_text = String::new();
    while let Some((opcode, payload)) = ws_read_frame(&mut stream).await? {
        match opcode {
            0x8 => {
                let _ = ws_send_frame(&mut stream, 0x8, &[]).await;
                break;
            }
            0x9 => {
                let _ = ws_send_frame(&mut stream, 0xA, &payload).await;
            }
            0x1 => {
                let Ok(v) = serde_json::from_slice::<Value>(&payload) else {
                    continue;
                };
                let ev_type = v.get("type").and_then(|t| t.as_str()).unwrap_or("");
                match ev_type {
                    "input_text.append" | "prefill.append" => {
                        if let Some(delta) = v.get("delta").or_else(|| v.get("text")).and_then(|t| t.as_str()) {
                            staged_text.push_str(delta);
                        }
                        ws_send_text(&mut stream, &json!({"type": "input_text.ack", "bytes": staged_text.len()}).to_string()).await?;
                    }
                    "response.create" | "chat.completions" => {
                        let messages: Vec<ChatMessage> = if let Some(ms) = v.get("messages") {
                            serde_json::from_value(ms.clone()).unwrap_or_default()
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
                        let prompt_tokens = render_chat_tokens(&state.tokenizer, &messages, None, effort);
                        let sampling = parse_sampling(&v);
                        let cancel = CancelHandle::new();
                        let _guard = CancelGuard(cancel.clone());
                        let (tx, mut rx) = mpsc::unbounded_channel();
                        state.scheduler.submit(GenerationRequest {
                            prompt_tokens,
                            sampling,
                            cancel,
                            tx,
                        })?;
                        let mut parser = MistralResponseParser::default();
                        while let Some(ev) = rx.recv().await {
                            match ev {
                                GenEvent::Token { id } => {
                                    for d in parser.push_token(&state.tokenizer, id) {
                                        let msg = match d {
                                            ResponseDelta::Content(s) => json!({"type": "response.text.delta", "delta": s}),
                                            ResponseDelta::Reasoning(s) => json!({"type": "response.reasoning.delta", "delta": s}),
                                            ResponseDelta::ToolCall { name, arguments, id, .. } => {
                                                json!({"type": "response.tool_call", "id": id, "name": name, "arguments": arguments})
                                            }
                                        };
                                        ws_send_text(&mut stream, &msg.to_string()).await?;
                                    }
                                }
                                GenEvent::Done {
                                    prompt_tokens,
                                    cached_tokens,
                                    completion_tokens,
                                    finish_reason,
                                } => {
                                    ws_send_text(
                                        &mut stream,
                                        &json!({
                                            "type": "response.done",
                                            "finish_reason": finish_reason,
                                            "usage": {
                                                "prompt_tokens": prompt_tokens,
                                                "completion_tokens": completion_tokens,
                                                "prompt_tokens_details": {"cached_tokens": cached_tokens},
                                            }
                                        })
                                        .to_string(),
                                    )
                                    .await?;
                                    break;
                                }
                                GenEvent::Error(e) => {
                                    ws_send_text(&mut stream, &json!({"type": "error", "message": e}).to_string()).await?;
                                    break;
                                }
                            }
                        }
                    }
                    _ => {
                        ws_send_text(&mut stream, &json!({"type": "ack", "received": ev_type}).to_string()).await?;
                    }
                }
            }
            _ => {}
        }
    }
    Ok(())
}

async fn ws_read_frame(stream: &mut TcpStream) -> Result<Option<(u8, Vec<u8>)>> {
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

async fn ws_send_text(stream: &mut TcpStream, text: &str) -> Result<()> {
    ws_send_frame(stream, 0x1, text.as_bytes()).await
}

async fn ws_send_frame(stream: &mut TcpStream, opcode: u8, data: &[u8]) -> Result<()> {
    let mut hdr = Vec::with_capacity(10);
    hdr.push(0x80 | (opcode & 0x0F));
    if data.len() < 126 {
        hdr.push(data.len() as u8);
    } else if data.len() <= 65535 {
        hdr.push(126);
        hdr.extend_from_slice(&(data.len() as u16).to_be_bytes());
    } else {
        hdr.push(127);
        hdr.extend_from_slice(&(data.len() as u64).to_be_bytes());
    }
    stream.write_all(&hdr).await?;
    stream.write_all(data).await?;
    stream.flush().await?;
    Ok(())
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
}
