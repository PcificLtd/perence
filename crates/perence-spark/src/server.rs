use std::collections::HashMap;
use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::{TcpListener, TcpStream};

use crate::chat_template::{ChatTemplateConfig, ParserEvent, ReasoningEffort, render_with_config};
use crate::scheduler::{
    CancelHandle, FinalOutput, GenEvent, GenerationRequest, SamplingParams, SchedulerHandle,
    reasoning_token_budget,
};
use crate::telemetry::{ServerInfo, Telemetry};

const MAX_BODY_BYTES: usize = 64 * 1024 * 1024;
const MAX_HEADER_BYTES: usize = 64 * 1024;

static REQUEST_COUNTER: AtomicU64 = AtomicU64::new(0);

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn new_id(prefix: &str) -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    let n = REQUEST_COUNTER.fetch_add(1, Ordering::Relaxed);
    format!("{prefix}-{:x}{n:x}", nanos & 0xFFFF_FFFF)
}

struct CancelGuard(CancelHandle);

impl Drop for CancelGuard {
    fn drop(&mut self) {
        self.0.cancel();
    }
}

#[derive(Debug)]
struct HttpError {
    status: u16,
    message: String,
}

impl HttpError {
    fn bad_request(message: impl Into<String>) -> Self {
        Self {
            status: 400,
            message: message.into(),
        }
    }

    fn internal(message: impl Into<String>) -> Self {
        Self {
            status: 500,
            message: message.into(),
        }
    }

    fn to_json(&self) -> Value {
        json!({
            "error": {
                "message": self.message,
                "type": if self.status >= 500 { "server_error" } else { "invalid_request_error" },
                "code": self.status,
            }
        })
    }
}

impl From<anyhow::Error> for HttpError {
    fn from(err: anyhow::Error) -> Self {
        Self::internal(format!("{err:#}"))
    }
}

pub struct SparkServer {
    pub scheduler: SchedulerHandle,
    pub telemetry: Arc<Telemetry>,
    pub info: ServerInfo,
    pub power_mode: String,
}

impl SparkServer {
    pub fn new(
        scheduler: SchedulerHandle,
        telemetry: Arc<Telemetry>,
        info: ServerInfo,
        power_mode: String,
    ) -> Self {
        Self {
            scheduler,
            telemetry,
            info,
            power_mode,
        }
    }
}

pub async fn serve_on(listener: TcpListener, server: Arc<SparkServer>) -> std::io::Result<()> {
    loop {
        let (stream, _peer) = listener.accept().await?;
        let server = Arc::clone(&server);
        tokio::spawn(async move {
            let _ = handle_connection(stream, server).await;
        });
    }
}

pub async fn bind_and_serve(bind: SocketAddr, server: Arc<SparkServer>) -> Result<()> {
    let listener = TcpListener::bind(bind)
        .await
        .with_context(|| format!("failed to bind {bind}"))?;
    serve_on(listener, server)
        .await
        .context("HTTP serve loop failed")?;
    Ok(())
}

struct HttpRequest {
    method: String,
    path: String,
    query: HashMap<String, String>,
    headers: HashMap<String, String>,
    body: Vec<u8>,
}

impl HttpRequest {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers.get(name).map(String::as_str)
    }

    fn wants_close(&self) -> bool {
        self.header("connection")
            .is_some_and(|v| v.to_ascii_lowercase().contains("close"))
    }
}

async fn handle_connection(stream: TcpStream, server: Arc<SparkServer>) -> std::io::Result<()> {
    let _ = stream.set_nodelay(true);
    let mut reader = BufReader::new(stream);
    loop {
        let request = match read_request(&mut reader).await {
            Ok(Some(req)) => req,
            Ok(None) => return Ok(()),
            Err(_) => return Ok(()),
        };
        let keep_alive = handle_one_request(&mut reader, &request, &server).await;
        if !keep_alive || request.wants_close() {
            return Ok(());
        }
    }
}

async fn read_request(reader: &mut BufReader<TcpStream>) -> Result<Option<HttpRequest>> {
    let mut request_line = String::new();
    let mut total = 0usize;
    loop {
        request_line.clear();
        let n = reader.read_line(&mut request_line).await?;
        if n == 0 {
            return Ok(None);
        }
        total += n;
        if total > MAX_HEADER_BYTES {
            anyhow::bail!("header block too large");
        }
        if request_line.trim().is_empty() {
            continue;
        }
        break;
    }
    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let target = parts.next().unwrap_or("/").to_string();
    let (path, query) = match target.split_once('?') {
        Some((p, q)) => (
            p.to_string(),
            q.split('&')
                .filter_map(|pair| pair.split_once('='))
                .map(|(k, v)| (k.to_string(), percent_decode(v)))
                .collect(),
        ),
        None => (target, HashMap::new()),
    };
    let mut headers: HashMap<String, String> = HashMap::new();
    loop {
        let mut line = String::new();
        let n = reader.read_line(&mut line).await?;
        if n == 0 {
            return Ok(None);
        }
        total += n;
        if total > MAX_HEADER_BYTES {
            anyhow::bail!("header block too large");
        }
        let trimmed = line.trim_end();
        if trimmed.is_empty() {
            break;
        }
        if let Some((name, value)) = trimmed.split_once(':') {
            headers.insert(name.trim().to_ascii_lowercase(), value.trim().to_string());
        }
    }
    let body = if headers
        .get("transfer-encoding")
        .is_some_and(|v| v.to_ascii_lowercase().contains("chunked"))
    {
        read_chunked_body(reader).await?
    } else if let Some(len) = headers
        .get("content-length")
        .and_then(|v| v.parse::<usize>().ok())
    {
        if len > MAX_BODY_BYTES {
            anyhow::bail!("request body too large");
        }
        let mut buf = vec![0u8; len];
        reader.read_exact(&mut buf).await?;
        buf
    } else {
        Vec::new()
    };
    Ok(Some(HttpRequest {
        method,
        path,
        query,
        headers,
        body,
    }))
}

async fn read_chunked_body(reader: &mut BufReader<TcpStream>) -> Result<Vec<u8>> {
    let mut body = Vec::new();
    loop {
        let mut size_line = String::new();
        if reader.read_line(&mut size_line).await? == 0 {
            break;
        }
        let size_str = size_line.trim().split(';').next().unwrap_or("0");
        let size = usize::from_str_radix(size_str, 16).unwrap_or(0);
        if size == 0 {
            loop {
                let mut trailer = String::new();
                let n = reader.read_line(&mut trailer).await?;
                if n == 0 || trailer.trim().is_empty() {
                    break;
                }
            }
            break;
        }
        if body.len() + size > MAX_BODY_BYTES {
            anyhow::bail!("request body too large");
        }
        let start = body.len();
        body.resize(start + size, 0);
        reader.read_exact(&mut body[start..]).await?;
        let mut crlf = [0u8; 2];
        let _ = reader.read_exact(&mut crlf).await;
    }
    Ok(body)
}

fn percent_decode(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            let hex = std::str::from_utf8(&bytes[i + 1..i + 3]).unwrap_or("");
            if let Ok(v) = u8::from_str_radix(hex, 16) {
                out.push(v);
                i += 3;
                continue;
            }
        }
        out.push(if bytes[i] == b'+' { b' ' } else { bytes[i] });
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn status_text(status: u16) -> &'static str {
    match status {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        405 => "Method Not Allowed",
        413 => "Payload Too Large",
        426 => "Upgrade Required",
        500 => "Internal Server Error",
        503 => "Service Unavailable",
        _ => "OK",
    }
}

async fn write_response(
    stream: &mut TcpStream,
    status: u16,
    content_type: &str,
    body: &[u8],
    keep_alive: bool,
) -> bool {
    let head = format!(
        "HTTP/1.1 {status} {}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: {}\r\n\r\n",
        status_text(status),
        body.len(),
        if keep_alive { "keep-alive" } else { "close" }
    );
    stream.write_all(head.as_bytes()).await.is_ok() && stream.write_all(body).await.is_ok()
}

async fn write_json(stream: &mut TcpStream, status: u16, value: &Value, keep_alive: bool) -> bool {
    let body = serde_json::to_vec(value).unwrap_or_default();
    write_response(stream, status, "application/json", &body, keep_alive).await
}

async fn write_error(stream: &mut TcpStream, err: &HttpError, keep_alive: bool) -> bool {
    write_json(stream, err.status, &err.to_json(), keep_alive).await
}

async fn handle_one_request(
    reader: &mut BufReader<TcpStream>,
    request: &HttpRequest,
    server: &SparkServer,
) -> bool {
    let stream = reader.get_mut();
    let keep_alive = !request.wants_close();
    match (request.method.as_str(), request.path.as_str()) {
        ("GET", "/health") => {
            write_json(
                stream,
                200,
                &server.telemetry.health_json(&server.info),
                keep_alive,
            )
            .await
        }
        ("GET", "/v1/models") => {
            let body = json!({
                "object": "list",
                "data": [{
                    "id": server.info.model,
                    "object": "model",
                    "created": now_secs(),
                    "owned_by": "perence",
                }],
            });
            write_json(stream, 200, &body, keep_alive).await
        }
        ("GET", "/debug/kernel-coverage") => {
            write_json(stream, 200, &server.telemetry.coverage_json(), keep_alive).await
        }
        ("POST", "/debug/kernel-coverage/reset") => {
            server.telemetry.reset_coverage();
            write_json(
                stream,
                200,
                &json!({"status": "ok", "reset": true}),
                keep_alive,
            )
            .await
        }
        ("GET", "/debug/profile") => {
            let counters_only = request
                .query
                .get("counters")
                .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
            write_json(
                stream,
                200,
                &server.telemetry.profile_json(counters_only),
                keep_alive,
            )
            .await
        }
        ("GET", "/debug/ecu") => {
            write_json(
                stream,
                200,
                &server.telemetry.ecu_json(&server.power_mode),
                keep_alive,
            )
            .await
        }
        ("POST", "/v1/chat/completions") => handle_chat_completions(stream, request, server).await,
        ("POST", "/v1/completions") => handle_completions(stream, request, server).await,
        ("GET", "/v1/realtime") => handle_realtime(reader, request, server).await,
        (_, path)
            if matches!(
                path,
                "/health"
                    | "/v1/models"
                    | "/v1/chat/completions"
                    | "/v1/completions"
                    | "/v1/realtime"
                    | "/debug/kernel-coverage"
                    | "/debug/kernel-coverage/reset"
                    | "/debug/profile"
                    | "/debug/ecu"
            ) =>
        {
            let err = HttpError {
                status: 405,
                message: format!("method {} not allowed on {path}", request.method),
            };
            write_error(stream, &err, keep_alive).await
        }
        _ => {
            let err = HttpError {
                status: 404,
                message: format!("unknown path {}", request.path),
            };
            write_error(stream, &err, keep_alive).await
        }
    }
}

fn parse_json_body(request: &HttpRequest) -> std::result::Result<Value, HttpError> {
    if request.body.is_empty() {
        return Err(HttpError::bad_request("empty JSON body"));
    }
    serde_json::from_slice(&request.body)
        .map_err(|e| HttpError::bad_request(format!("invalid JSON body: {e}")))
}

fn sampling_from_body(body: &Value) -> SamplingParams {
    let temperature = body
        .get("temperature")
        .and_then(Value::as_f64)
        .unwrap_or(1.0);
    let top_p = body.get("top_p").and_then(Value::as_f64).unwrap_or(1.0);
    let top_k = body
        .get("top_k")
        .and_then(Value::as_u64)
        .map(|v| v as usize)
        .unwrap_or(0);
    let seed = body.get("seed").and_then(Value::as_i64);
    let max_tokens = body
        .get("max_completion_tokens")
        .or_else(|| body.get("max_tokens"))
        .and_then(Value::as_u64)
        .map(|v| (v as usize).max(1))
        .unwrap_or(512);
    SamplingParams {
        temperature,
        top_p,
        top_k,
        seed,
        max_tokens,
    }
}

fn stop_from_body(body: &Value) -> Vec<String> {
    match body.get("stop") {
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(items)) => items
            .iter()
            .filter_map(Value::as_str)
            .map(ToString::to_string)
            .collect(),
        _ => Vec::new(),
    }
}

fn response_format_schema(body: &Value) -> Option<Value> {
    let format = body.get("response_format")?;
    match format.get("type").and_then(Value::as_str) {
        Some("json_schema") => format
            .get("json_schema")
            .and_then(|js| js.get("schema"))
            .cloned(),
        Some("json_object") => Some(json!({
            "type": "object",
            "additionalProperties": true,
        })),
        _ => None,
    }
}

fn canonicalize_messages(messages: &[Value]) -> Vec<Value> {
    messages
        .iter()
        .map(|message| {
            let mut message = message.clone();
            let tool_calls = message.get_mut("tool_calls").and_then(Value::as_array_mut);
            if let Some(calls) = tool_calls {
                for call in calls {
                    let function = call.get_mut("function");
                    if let Some(function) = function
                        && let Some(args) = function.get_mut("arguments")
                        && let Value::String(text) = args.clone()
                        && let Ok(parsed) = serde_json::from_str::<Value>(&text)
                    {
                        *args = parsed;
                    }
                }
            }
            message
        })
        .collect()
}

fn image_urls_from_messages(messages: &[Value]) -> Vec<String> {
    let mut urls = Vec::new();
    for message in messages {
        let Some(parts) = message.get("content").and_then(Value::as_array) else {
            continue;
        };
        for part in parts {
            let part_type = part.get("type").and_then(Value::as_str).unwrap_or("");
            if !matches!(part_type, "image_url" | "image" | "input_image") {
                continue;
            }
            let url = part
                .get("image_url")
                .and_then(|v| v.get("url"))
                .and_then(Value::as_str)
                .or_else(|| part.get("image_url").and_then(Value::as_str))
                .or_else(|| part.get("url").and_then(Value::as_str))
                .or_else(|| part.get("image").and_then(Value::as_str));
            if let Some(url) = url {
                urls.push(url.to_string());
            }
        }
    }
    urls
}

struct Prepared {
    req: GenerationRequest,
}

async fn prepare_chat(server: &SparkServer, body: &Value) -> Result<Prepared, HttpError> {
    let messages_value = body
        .get("messages")
        .ok_or_else(|| HttpError::bad_request("messages is required"))?;
    let messages_array = messages_value
        .as_array()
        .ok_or_else(|| HttpError::bad_request("messages must be an array"))?;
    let messages = canonicalize_messages(messages_array);

    let effort_value_ref = body.get("reasoning_effort");
    let effort_number = match effort_value_ref {
        Some(v) => ReasoningEffort::from_value(v)
            .map_err(|e| HttpError::bad_request(format!("{e:#}")))?
            .unwrap_or_else(|| ChatTemplateConfig::default().default_effort.value()),
        None => ChatTemplateConfig::default().default_effort.value(),
    };

    let tool_choice_none = body
        .get("tool_choice")
        .and_then(Value::as_str)
        .is_some_and(|c| c == "none");
    let mut tools = if tool_choice_none {
        None
    } else {
        body.get("tools").cloned()
    };
    if let Some(choice) = body.get("tool_choice")
        && let Some(name) = choice
            .get("function")
            .and_then(|f| f.get("name"))
            .and_then(Value::as_str)
        && let Some(arr) = tools.as_ref().and_then(Value::as_array)
    {
        let filtered: Vec<Value> = arr
            .iter()
            .filter(|tool| {
                tool.get("function")
                    .and_then(|f| f.get("name"))
                    .and_then(Value::as_str)
                    .or_else(|| tool.get("name").and_then(Value::as_str))
                    == Some(name)
            })
            .cloned()
            .collect();
        tools = Some(Value::Array(filtered));
    }

    let rendered = render_with_config(
        &Value::Array(messages.clone()),
        tools.as_ref(),
        effort_value_ref,
        &ChatTemplateConfig::default(),
    )
    .map_err(|e| HttpError::bad_request(format!("{e:#}")))?;

    let mut images = Vec::new();
    for url in image_urls_from_messages(&messages) {
        if !url.starts_with("data:") {
            return Err(HttpError::bad_request(
                "image_url must be a data: URL on this server",
            ));
        }
        let image = server
            .scheduler
            .preprocess_image_url(&url)
            .await
            .map_err(|e| HttpError::bad_request(format!("image preprocessing failed: {e:#}")))?;
        images.push(image);
        if images.len() >= 8 {
            break;
        }
    }

    let prompt_tokens = server.scheduler.tokenize_rendered(&rendered).await;
    let prompt_tokens = expand_image_placeholders(prompt_tokens, &images);
    let max_seq_len = server.scheduler.config().max_seq_len;
    Ok(Prepared {
        req: GenerationRequest {
            id: new_id("chatcmpl"),
            prompt_tokens,
            sampling: sampling_from_body(body),
            stop: stop_from_body(body),
            reasoning_token_budget: Some(reasoning_token_budget(effort_number, max_seq_len)),
            response_format_schema: response_format_schema(body),
            tools,
            images,
        },
    })
}

fn expand_image_placeholders(
    prompt_tokens: Vec<u32>,
    images: &[crate::vision_preprocess::ProcessedImage],
) -> Vec<u32> {
    if images.is_empty() {
        return prompt_tokens;
    }
    let placeholder = crate::vision_preprocess::IMAGE_PLACEHOLDER_TOKEN_ID;
    let mut out = Vec::with_capacity(prompt_tokens.len());
    let mut image_iter = images.iter();
    for tok in prompt_tokens {
        if tok == placeholder
            && let Some(image) = image_iter.next()
        {
            out.extend(image.placeholder_token_ids.iter().copied());
        } else {
            out.push(tok);
        }
    }
    out
}

async fn prepare_completion(server: &SparkServer, body: &Value) -> Result<Prepared, HttpError> {
    let prompt_text = match body.get("prompt") {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(items)) => items
            .first()
            .and_then(Value::as_str)
            .map(ToString::to_string)
            .ok_or_else(|| HttpError::bad_request("prompt array must contain strings"))?,
        _ => return Err(HttpError::bad_request("prompt is required")),
    };
    let prompt_tokens = server.scheduler.tokenize_rendered(&prompt_text).await;
    Ok(Prepared {
        req: GenerationRequest {
            id: new_id("cmpl"),
            prompt_tokens,
            sampling: sampling_from_body(body),
            stop: stop_from_body(body),
            reasoning_token_budget: None,
            response_format_schema: response_format_schema(body),
            tools: None,
            images: Vec::new(),
        },
    })
}

fn usage_json(finished: &FinalOutput) -> Value {
    json!({
        "prompt_tokens": finished.prompt_tokens,
        "completion_tokens": finished.completion_tokens,
        "total_tokens": finished.prompt_tokens + finished.completion_tokens,
        "prompt_tokens_details": {
            "cached_tokens": finished.cached_tokens,
        },
    })
}

fn tool_calls_json(calls: &[crate::chat_template::ParsedToolCall]) -> Value {
    Value::Array(
        calls
            .iter()
            .map(|call| {
                json!({
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.name,
                        "arguments": call.arguments_json,
                    },
                })
            })
            .collect(),
    )
}

fn chat_completion_json(model: &str, id: &str, created: u64, finished: &FinalOutput) -> Value {
    let mut message = json!({"role": "assistant"});
    if let Some(obj) = message.as_object_mut() {
        if finished.content.is_empty() && !finished.tool_calls.is_empty() {
            obj.insert("content".to_string(), Value::Null);
        } else {
            obj.insert(
                "content".to_string(),
                Value::String(finished.content.clone()),
            );
        }
        if !finished.reasoning_content.is_empty() {
            obj.insert(
                "reasoning_content".to_string(),
                Value::String(finished.reasoning_content.clone()),
            );
        }
        if !finished.tool_calls.is_empty() {
            obj.insert(
                "tool_calls".to_string(),
                tool_calls_json(&finished.tool_calls),
            );
        }
    }
    json!({
        "id": id,
        "object": "chat.completion",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "message": message,
            "finish_reason": finished.finish_reason,
        }],
        "usage": usage_json(finished),
    })
}

fn completion_json(model: &str, id: &str, created: u64, finished: &FinalOutput) -> Value {
    let text = if !finished.content.is_empty() {
        finished.content.clone()
    } else {
        finished.reasoning_content.clone()
    };
    json!({
        "id": id,
        "object": "text_completion",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "text": text,
            "finish_reason": finished.finish_reason,
        }],
        "usage": usage_json(finished),
    })
}

async fn collect_generation(
    server: &SparkServer,
    prepared: Prepared,
) -> Result<FinalOutput, HttpError> {
    let outcome = server.scheduler.submit(prepared.req);
    let _guard = CancelGuard(outcome.cancel);
    let mut rx = outcome.events;
    while let Some(event) = rx.recv().await {
        match event {
            GenEvent::Finished(out) => return Ok(*out),
            GenEvent::Error(e) => {
                return Err(HttpError::internal(format!("generation failed: {e}")));
            }
            GenEvent::Parser(_) => {}
        }
    }
    Err(HttpError::internal("generation channel closed"))
}

fn chat_delta_for_event(event: &ParserEvent) -> Option<Value> {
    match event {
        ParserEvent::ReasoningDelta(text) => Some(json!({"reasoning_content": text.clone()})),
        ParserEvent::ContentDelta(text) | ParserEvent::ToolErrorDelta(text) => {
            Some(json!({"content": text.clone()}))
        }
        ParserEvent::ToolCallStart { index, id, name } => Some(json!({
            "tool_calls": [{
                "index": index,
                "id": id,
                "type": "function",
                "function": {"name": name, "arguments": ""},
            }],
        })),
        ParserEvent::ToolCallArgsDelta { index, arguments } => Some(json!({
            "tool_calls": [{
                "index": index,
                "function": {"arguments": arguments.clone()},
            }],
        })),
        ParserEvent::ToolCallEnd { index } => Some(json!({
            "tool_calls": [{"index": index, "function": {"arguments": ""}}],
        })),
        ParserEvent::InvalidToolCall { raw, .. } => Some(json!({"content": raw.clone()})),
        ParserEvent::Finished { .. } => None,
    }
}

fn completion_text_for_event(event: &ParserEvent) -> Option<String> {
    match event {
        ParserEvent::ReasoningDelta(text)
        | ParserEvent::ContentDelta(text)
        | ParserEvent::ToolErrorDelta(text) => Some(text.clone()),
        ParserEvent::InvalidToolCall { raw, .. } => Some(raw.clone()),
        _ => None,
    }
}

async fn write_sse(stream: &mut TcpStream, payload: &Value) -> bool {
    let line = format!(
        "data: {}\n\n",
        serde_json::to_string(payload).unwrap_or_default()
    );
    stream.write_all(line.as_bytes()).await.is_ok()
}

#[allow(clippy::too_many_arguments)]
async fn stream_generation(
    stream: &mut TcpStream,
    server: &SparkServer,
    prepared: Prepared,
    chat: bool,
    include_usage: bool,
    model: &str,
) -> bool {
    let id = prepared.req.id.clone();
    let created = now_secs();
    let head = concat!(
        "HTTP/1.1 200 OK\r\n",
        "Content-Type: text/event-stream\r\n",
        "Cache-Control: no-cache\r\n",
        "Connection: close\r\n\r\n"
    );
    if stream.write_all(head.as_bytes()).await.is_err() {
        return false;
    }
    let outcome = server.scheduler.submit(prepared.req);
    let _guard = CancelGuard(outcome.cancel.clone());
    let mut rx = outcome.events;

    if chat {
        let first = json!({
            "id": id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{
                "index": 0,
                "delta": {"role": "assistant", "content": ""},
                "finish_reason": null,
            }],
        });
        if !write_sse(stream, &first).await {
            outcome.cancel.cancel();
            return false;
        }
    }

    let mut peek_buf = [0u8; 1];
    loop {
        tokio::select! {
            maybe_event = rx.recv() => {
                let Some(event) = maybe_event else {
                    return false;
                };
                match event {
                    GenEvent::Parser(parser_event) => {
                        let payload = if chat {
                            chat_delta_for_event(&parser_event).map(|delta| json!({
                                "id": id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model,
                                "choices": [{
                                    "index": 0,
                                    "delta": delta,
                                    "finish_reason": null,
                                }],
                            }))
                        } else {
                            completion_text_for_event(&parser_event).map(|text| json!({
                                "id": id,
                                "object": "text_completion",
                                "created": created,
                                "model": model,
                                "choices": [{
                                    "index": 0,
                                    "text": text,
                                    "finish_reason": null,
                                }],
                            }))
                        };
                        if let Some(payload) = payload
                            && !write_sse(stream, &payload).await
                        {
                            outcome.cancel.cancel();
                            return false;
                        }
                    }
                    GenEvent::Finished(finished) => {
                        let final_payload = if chat {
                            json!({
                                "id": id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model,
                                "choices": [{
                                    "index": 0,
                                    "delta": {},
                                    "finish_reason": finished.finish_reason,
                                }],
                            })
                        } else {
                            json!({
                                "id": id,
                                "object": "text_completion",
                                "created": created,
                                "model": model,
                                "choices": [{
                                    "index": 0,
                                    "text": "",
                                    "finish_reason": finished.finish_reason,
                                }],
                            })
                        };
                        if !write_sse(stream, &final_payload).await {
                            return false;
                        }
                        if include_usage {
                            let usage_payload = if chat {
                                json!({
                                    "id": id,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": model,
                                    "choices": [],
                                    "usage": usage_json(&finished),
                                })
                            } else {
                                json!({
                                    "id": id,
                                    "object": "text_completion",
                                    "created": created,
                                    "model": model,
                                    "choices": [],
                                    "usage": usage_json(&finished),
                                })
                            };
                            if !write_sse(stream, &usage_payload).await {
                                return false;
                            }
                        }
                        let _ = stream
                            .write_all(b"data: [DONE]\n\n")
                            .await;
                        return false;
                    }
                    GenEvent::Error(message) => {
                        let payload = json!({
                            "error": {"message": message, "type": "server_error", "code": 500},
                        });
                        let _ = write_sse(stream, &payload).await;
                        let _ = stream.write_all(b"data: [DONE]\n\n").await;
                        return false;
                    }
                }
            }
            peeked = stream.peek(&mut peek_buf) => {
                match peeked {
                    Ok(0) => {
                        outcome.cancel.cancel();
                        return false;
                    }
                    Ok(_) => {
                        tokio::time::sleep(Duration::from_millis(10)).await;
                    }
                    Err(_) => {
                        outcome.cancel.cancel();
                        return false;
                    }
                }
            }
        }
    }
}

async fn handle_chat_completions(
    stream: &mut TcpStream,
    request: &HttpRequest,
    server: &SparkServer,
) -> bool {
    let body = match parse_json_body(request) {
        Ok(v) => v,
        Err(e) => return write_error(stream, &e, true).await,
    };
    let prepared = match prepare_chat(server, &body).await {
        Ok(p) => p,
        Err(e) => return write_error(stream, &e, true).await,
    };
    let stream_requested = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
    if stream_requested {
        let include_usage = body
            .get("stream_options")
            .and_then(|o| o.get("include_usage"))
            .and_then(Value::as_bool)
            .unwrap_or(false);
        return stream_generation(
            stream,
            server,
            prepared,
            true,
            include_usage,
            &server.info.model.clone(),
        )
        .await;
    }
    match collect_generation(server, prepared).await {
        Ok(finished) => {
            let value = chat_completion_json(
                &server.info.model,
                &new_id("chatcmpl"),
                now_secs(),
                &finished,
            );
            write_json(stream, 200, &value, true).await
        }
        Err(e) => write_error(stream, &e, true).await,
    }
}

async fn handle_completions(
    stream: &mut TcpStream,
    request: &HttpRequest,
    server: &SparkServer,
) -> bool {
    let body = match parse_json_body(request) {
        Ok(v) => v,
        Err(e) => return write_error(stream, &e, true).await,
    };
    let prepared = match prepare_completion(server, &body).await {
        Ok(p) => p,
        Err(e) => return write_error(stream, &e, true).await,
    };
    let stream_requested = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
    if stream_requested {
        let include_usage = body
            .get("stream_options")
            .and_then(|o| o.get("include_usage"))
            .and_then(Value::as_bool)
            .unwrap_or(false);
        return stream_generation(
            stream,
            server,
            prepared,
            false,
            include_usage,
            &server.info.model.clone(),
        )
        .await;
    }
    match collect_generation(server, prepared).await {
        Ok(finished) => {
            let value = completion_json(&server.info.model, &new_id("cmpl"), now_secs(), &finished);
            write_json(stream, 200, &value, true).await
        }
        Err(e) => write_error(stream, &e, true).await,
    }
}

fn sha1(data: &[u8]) -> [u8; 20] {
    let mut h: [u32; 5] = [
        0x6745_2301,
        0xEFCD_AB89,
        0x98BA_DCFE,
        0x1032_5476,
        0xC3D2_E1F0,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut msg = data.to_vec();
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());
    for chunk in msg.chunks_exact(64) {
        let mut w = [0u32; 80];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[i * 4],
                chunk[i * 4 + 1],
                chunk[i * 4 + 2],
                chunk[i * 4 + 3],
            ]);
        }
        for i in 16..80 {
            w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
        }
        let (mut a, mut b, mut c, mut d, mut e) = (h[0], h[1], h[2], h[3], h[4]);
        for (i, &word) in w.iter().enumerate() {
            let (f, k) = match i {
                0..=19 => ((b & c) | ((!b) & d), 0x5A82_7999u32),
                20..=39 => (b ^ c ^ d, 0x6ED9_EBA1),
                40..=59 => ((b & c) | (b & d) | (c & d), 0x8F1B_BCDC),
                _ => (b ^ c ^ d, 0xCA62_C1D6),
            };
            let tmp = a
                .rotate_left(5)
                .wrapping_add(f)
                .wrapping_add(e)
                .wrapping_add(k)
                .wrapping_add(word);
            e = d;
            d = c;
            c = b.rotate_left(30);
            b = a;
            a = tmp;
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
    }
    let mut out = [0u8; 20];
    for (i, word) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

fn websocket_accept_key(client_key: &str) -> String {
    let mut material = client_key.to_string();
    material.push_str("258EAFA5-E914-47DA-95CA-C5AB0DC85B11");
    STANDARD.encode(sha1(material.as_bytes()))
}

struct WsFrame {
    opcode: u8,
    payload: Vec<u8>,
}

async fn read_ws_frame(reader: &mut BufReader<TcpStream>) -> Option<WsFrame> {
    let mut head = [0u8; 2];
    reader.read_exact(&mut head).await.ok()?;
    let opcode = head[0] & 0x0F;
    let masked = head[1] & 0x80 != 0;
    let mut len = (head[1] & 0x7F) as u64;
    if len == 126 {
        let mut ext = [0u8; 2];
        reader.read_exact(&mut ext).await.ok()?;
        len = u16::from_be_bytes(ext) as u64;
    } else if len == 127 {
        let mut ext = [0u8; 8];
        reader.read_exact(&mut ext).await.ok()?;
        len = u64::from_be_bytes(ext);
    }
    let mut mask_key = [0u8; 4];
    if masked {
        reader.read_exact(&mut mask_key).await.ok()?;
    }
    if len > 16 * 1024 * 1024 {
        return None;
    }
    let mut payload = vec![0u8; len as usize];
    reader.read_exact(&mut payload).await.ok()?;
    if masked {
        for (i, byte) in payload.iter_mut().enumerate() {
            *byte ^= mask_key[i % 4];
        }
    }
    Some(WsFrame { opcode, payload })
}

async fn write_ws_frame(stream: &mut TcpStream, opcode: u8, payload: &[u8]) -> bool {
    let mut frame = Vec::with_capacity(payload.len() + 10);
    frame.push(0x80 | opcode);
    let len = payload.len();
    if len < 126 {
        frame.push(len as u8);
    } else if len <= u16::MAX as usize {
        frame.push(126);
        frame.extend_from_slice(&(len as u16).to_be_bytes());
    } else {
        frame.push(127);
        frame.extend_from_slice(&(len as u64).to_be_bytes());
    }
    frame.extend_from_slice(payload);
    stream.write_all(&frame).await.is_ok()
}

async fn handle_realtime(
    reader: &mut BufReader<TcpStream>,
    request: &HttpRequest,
    server: &SparkServer,
) -> bool {
    let stream = reader.get_mut();
    let upgrade = request
        .header("upgrade")
        .is_some_and(|v| v.to_ascii_lowercase().contains("websocket"));
    let key = request.header("sec-websocket-key").unwrap_or("");
    if !upgrade || key.is_empty() {
        let err = HttpError {
            status: 426,
            message: "WebSocket upgrade required".to_string(),
        };
        return write_error(stream, &err, false).await;
    }
    let accept = websocket_accept_key(key);
    let offered = request.header("sec-websocket-protocol").unwrap_or("");
    let protocol_line = if offered.contains("perence.realtime.v1") {
        "Sec-WebSocket-Protocol: perence.realtime.v1\r\n"
    } else {
        ""
    };
    let head = format!(
        "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: {accept}\r\n{protocol_line}\r\n"
    );
    if stream.write_all(head.as_bytes()).await.is_err() {
        return false;
    }
    loop {
        let Some(frame) = read_ws_frame(reader).await else {
            return false;
        };
        match frame.opcode {
            8 => {
                let _ = write_ws_frame(reader.get_mut(), 8, &frame.payload).await;
                return false;
            }
            9 => {
                if !write_ws_frame(reader.get_mut(), 9 + 1, &frame.payload).await {
                    return false;
                }
            }
            1 => {
                let text = String::from_utf8_lossy(&frame.payload).into_owned();
                let parsed: Option<Value> = serde_json::from_str(&text).ok();
                let reply = match parsed {
                    Some(value) if value.get("messages").is_some() => {
                        match prepare_chat(server, &value).await {
                            Ok(prepared) => match collect_generation(server, prepared).await {
                                Ok(finished) => chat_completion_json(
                                    &server.info.model,
                                    &new_id("chatcmpl"),
                                    now_secs(),
                                    &finished,
                                ),
                                Err(e) => e.to_json(),
                            },
                            Err(e) => e.to_json(),
                        }
                    }
                    Some(value) => json!({"type": "echo", "data": value}),
                    None => json!({"type": "echo", "data": text}),
                };
                let payload = serde_json::to_vec(&reply).unwrap_or_default();
                if !write_ws_frame(reader.get_mut(), 1, &payload).await {
                    return false;
                }
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scheduler::tests::{test_config, test_tokenizer};
    use crate::scheduler::{EngineBackend, MockEngine, SchedulerConfig};
    use std::time::Duration;

    struct TestRig {
        addr: SocketAddr,
        telemetry: Arc<Telemetry>,
    }

    async fn start_rig(backend: Box<dyn EngineBackend>, config: SchedulerConfig) -> TestRig {
        let tokenizer = test_tokenizer();
        let telemetry = Arc::new(Telemetry::new());
        let scheduler = SchedulerHandle::spawn(
            config,
            backend,
            Arc::clone(&tokenizer),
            Arc::clone(&telemetry),
        );
        let server = Arc::new(SparkServer::new(
            scheduler,
            Arc::clone(&telemetry),
            ServerInfo {
                model: "Inkling-2-Mini".to_string(),
                max_seq_len: 4096,
                max_concurrent_slots: 8,
                kv_dtype: "fp8".to_string(),
                quant_mode: "strict".to_string(),
                drafter: "none".to_string(),
            },
            "auto".to_string(),
        ));
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(serve_on(listener, server));
        TestRig { addr, telemetry }
    }

    async fn start_default_rig() -> TestRig {
        let tokenizer = test_tokenizer();
        start_rig(
            Box::new(MockEngine::new(tokenizer)),
            test_config(2048, false),
        )
        .await
    }

    async fn http_json(
        addr: SocketAddr,
        method: &str,
        path: &str,
        body: Option<&Value>,
    ) -> (u16, Value) {
        let mut stream = TcpStream::connect(addr).await.unwrap();
        let payload = body
            .map(|v| serde_json::to_vec(v).unwrap())
            .unwrap_or_default();
        let request = format!(
            "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            payload.len()
        );
        stream.write_all(request.as_bytes()).await.unwrap();
        stream.write_all(&payload).await.unwrap();
        let mut raw = Vec::new();
        let _ = tokio::time::timeout(Duration::from_secs(15), stream.read_to_end(&mut raw)).await;
        let text = String::from_utf8_lossy(&raw).into_owned();
        let status: u16 = text
            .split_whitespace()
            .nth(1)
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        let body_text = text.split("\r\n\r\n").nth(1).unwrap_or("");
        let value: Value = serde_json::from_str(body_text).unwrap_or(Value::Null);
        (status, value)
    }

    async fn http_sse(addr: SocketAddr, path: &str, body: &Value) -> String {
        let mut stream = TcpStream::connect(addr).await.unwrap();
        let payload = serde_json::to_vec(body).unwrap();
        let request = format!(
            "POST {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            payload.len()
        );
        stream.write_all(request.as_bytes()).await.unwrap();
        stream.write_all(&payload).await.unwrap();
        let mut buf = String::new();
        let mut chunk = [0u8; 8192];
        let deadline = tokio::time::Instant::now() + Duration::from_secs(15);
        while tokio::time::Instant::now() < deadline {
            match tokio::time::timeout(Duration::from_secs(2), stream.read(&mut chunk)).await {
                Ok(Ok(0)) => break,
                Ok(Ok(n)) => {
                    buf.push_str(&String::from_utf8_lossy(&chunk[..n]));
                    if buf.contains("[DONE]") {
                        break;
                    }
                }
                _ => break,
            }
        }
        buf
    }

    fn sse_payloads(text: &str) -> Vec<Value> {
        text.lines()
            .filter_map(|line| line.strip_prefix("data: "))
            .filter(|payload| *payload != "[DONE]")
            .filter_map(|payload| serde_json::from_str(payload).ok())
            .collect()
    }

    #[tokio::test]
    async fn health_models_and_debug_endpoints() {
        let rig = start_default_rig().await;
        let (status, health) = http_json(rig.addr, "GET", "/health", None).await;
        assert_eq!(status, 200);
        assert_eq!(health["status"], "ok");
        assert_eq!(health["sm_arch"], "sm_121a");
        assert_eq!(health["sm_count"], 48);
        assert_eq!(health["unified_memory"], true);
        assert_eq!(health["cuda_malloc_managed_calls"], 0);
        assert_eq!(health["green_context_pairs"], json!(["32/16", "40/8"]));

        let (status, models) = http_json(rig.addr, "GET", "/v1/models", None).await;
        assert_eq!(status, 200);
        assert_eq!(models["data"][0]["id"], "Inkling-2-Mini");

        let (status, coverage) = http_json(rig.addr, "GET", "/debug/kernel-coverage", None).await;
        assert_eq!(status, 200);
        assert!(coverage["kernels"].is_array());
        assert_eq!(coverage["health"]["cuda_malloc_managed_calls"], 0);

        let (status, profile) = http_json(rig.addr, "GET", "/debug/profile?counters=1", None).await;
        assert_eq!(status, 200);
        for key in [
            "hardware",
            "last_request",
            "dflash2_shortlist_rounds_total",
            "grammar_mask_wait_us_total",
            "concurrent_spec",
        ] {
            assert!(profile.get(key).is_some(), "missing {key}");
        }

        let (status, ecu) = http_json(rig.addr, "GET", "/debug/ecu", None).await;
        assert_eq!(status, 200);
        assert_eq!(ecu["sm_arch"], "sm_121a");

        let (status, _) = http_json(
            rig.addr,
            "POST",
            "/debug/kernel-coverage/reset",
            Some(&json!({})),
        )
        .await;
        assert_eq!(status, 200);

        let (status, _) = http_json(rig.addr, "GET", "/nope", None).await;
        assert_eq!(status, 404);
    }

    #[tokio::test]
    async fn chat_nonstreaming_plain_reply_with_reasoning() {
        let rig = start_default_rig().await;
        let body = json!({
            "model": "Inkling-2-Mini",
            "messages": [{"role": "user", "content": "Say hello"}],
            "temperature": 0.0,
            "max_tokens": 256,
            "reasoning_effort": "low",
        });
        let (status, value) =
            http_json(rig.addr, "POST", "/v1/chat/completions", Some(&body)).await;
        assert_eq!(status, 200, "{value}");
        let choice = &value["choices"][0];
        assert_eq!(choice["finish_reason"], "stop");
        let message = &choice["message"];
        assert!(
            message["content"]
                .as_str()
                .unwrap_or("")
                .contains("Hello from"),
            "{message}"
        );
        assert!(
            message["reasoning_content"]
                .as_str()
                .unwrap_or("")
                .contains("think"),
            "{message}"
        );
        assert!(value["usage"]["prompt_tokens"].as_u64().unwrap_or(0) > 0);
        assert!(value["usage"]["prompt_tokens_details"]["cached_tokens"].is_number());
    }

    #[tokio::test]
    async fn chat_streaming_sse_emits_reasoning_content_usage_and_done() {
        let rig = start_default_rig().await;
        let body = json!({
            "model": "Inkling-2-Mini",
            "messages": [{"role": "user", "content": "Say hello"}],
            "temperature": 0.0,
            "max_tokens": 256,
            "stream": true,
            "stream_options": {"include_usage": true},
        });
        let text = http_sse(rig.addr, "/v1/chat/completions", &body).await;
        assert!(text.contains("[DONE]"), "{text}");
        assert!(text.contains("reasoning_content"), "{text}");
        let payloads = sse_payloads(&text);
        let joined_content: String = payloads
            .iter()
            .filter_map(|p| p["choices"][0]["delta"]["content"].as_str())
            .collect();
        let joined_reasoning: String = payloads
            .iter()
            .filter_map(|p| p["choices"][0]["delta"]["reasoning_content"].as_str())
            .collect();
        assert!(joined_content.contains("Hello from"), "{joined_content}");
        assert!(joined_reasoning.contains("think"), "{joined_reasoning}");
        assert!(!payloads.is_empty());
        assert_eq!(payloads[0]["choices"][0]["delta"]["role"], "assistant");
        let usage = payloads
            .iter()
            .find(|p| p.get("usage").is_some_and(|u| !u.is_null()))
            .expect("usage chunk");
        assert!(usage["usage"]["prompt_tokens"].as_u64().unwrap_or(0) > 0);
        let last_choice = payloads
            .iter()
            .rev()
            .find(|p| p["choices"][0]["finish_reason"].is_string());
        assert_eq!(
            last_choice.expect("finish chunk")["choices"][0]["finish_reason"],
            "stop"
        );
    }

    #[test]
    fn chat_delta_reasoning_first_token_emits_before_end_message() {
        let mut parser = crate::chat_template::InklingResponseParser::default();
        let events = parser.push_token("<|content_thinking|>The");
        let deltas: Vec<Value> = events.iter().filter_map(chat_delta_for_event).collect();
        assert_eq!(deltas, vec![json!({"reasoning_content": "The"})]);
        assert!(!parser.is_finished());
        let end_events = parser.push_token("<|end_message|>");
        let end_deltas: Vec<Value> =
            end_events.iter().filter_map(chat_delta_for_event).collect();
        assert!(end_deltas.is_empty());
        assert_eq!(parser.response().reasoning_content, "The");
    }

    #[tokio::test]
    async fn chat_strict_json_schema_is_valid_and_masked() {
        let rig = start_default_rig().await;
        let body = json!({
            "model": "Inkling-2-Mini",
            "messages": [{"role": "user", "content": "Return a detailed JSON health report for the auth service."}],
            "temperature": 0.2,
            "max_tokens": 512,
            "reasoning_effort": "none",
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "service_report",
                    "strict": true,
                    "schema": {
                        "type": "object",
                        "properties": {
                            "service": {"type": "string"},
                            "status": {"type": "string", "enum": ["healthy", "degraded"]},
                            "latency_ms": {"type": "number"},
                            "checks": {"type": "array", "items": {"type": "string"}},
                        },
                        "required": ["service", "status", "latency_ms", "checks"],
                        "additionalProperties": false,
                    },
                },
            },
        });
        let (status, value) =
            http_json(rig.addr, "POST", "/v1/chat/completions", Some(&body)).await;
        assert_eq!(status, 200, "{value}");
        let content = value["choices"][0]["message"]["content"].as_str().unwrap();
        let parsed: Value = serde_json::from_str(content).expect("valid JSON content");
        let keys: std::collections::HashSet<&str> = parsed
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect();
        assert_eq!(
            keys,
            ["service", "status", "latency_ms", "checks"]
                .into_iter()
                .collect()
        );
        assert_eq!(parsed["status"], "healthy");
        let (_, profile) = http_json(rig.addr, "GET", "/debug/profile?counters=1", None).await;
        assert!(
            profile["grammar_mask_steps_total"].as_u64().unwrap_or(0) > 0,
            "grammar masking must run: {profile}"
        );
    }

    #[tokio::test]
    async fn chat_tool_calls_are_structurally_valid() {
        let rig = start_default_rig().await;
        let body = json!({
            "model": "Inkling-2-Mini",
            "messages": [{"role": "user", "content": "Call get_cluster_metrics for region eu-west over the last 15 minutes."}],
            "temperature": 0.0,
            "max_tokens": 256,
            "reasoning_effort": "none",
            "tools": [{
                "type": "function",
                "function": {
                    "name": "get_cluster_metrics",
                    "description": "Fetch live GPU cluster metrics for a region.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "region": {"type": "string"},
                            "window_minutes": {"type": "integer"},
                        },
                        "required": ["region", "window_minutes"],
                        "additionalProperties": false,
                    },
                },
            }],
        });
        let (status, value) =
            http_json(rig.addr, "POST", "/v1/chat/completions", Some(&body)).await;
        assert_eq!(status, 200, "{value}");
        let choice = &value["choices"][0];
        assert_eq!(choice["finish_reason"], "tool_calls", "{value}");
        let calls = choice["message"]["tool_calls"]
            .as_array()
            .expect("tool calls");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0]["function"]["name"], "get_cluster_metrics");
        let args: Value =
            serde_json::from_str(calls[0]["function"]["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(args["region"], "eu-west");
        assert_eq!(args["window_minutes"], 15);
    }

    #[tokio::test]
    async fn completions_nonstreaming_and_streaming() {
        let rig = start_default_rig().await;
        let body = json!({
            "model": "Inkling-2-Mini",
            "prompt": "Say hello",
            "temperature": 0.0,
            "max_tokens": 256,
        });
        let (status, value) = http_json(rig.addr, "POST", "/v1/completions", Some(&body)).await;
        assert_eq!(status, 200, "{value}");
        assert_eq!(value["object"], "text_completion");
        assert!(
            value["choices"][0]["text"]
                .as_str()
                .unwrap_or("")
                .contains("Hello from"),
            "{value}"
        );

        let mut streaming = body.clone();
        streaming["stream"] = json!(true);
        let text = http_sse(rig.addr, "/v1/completions", &streaming).await;
        assert!(text.contains("[DONE]"), "{text}");
        let joined_text: String = sse_payloads(&text)
            .iter()
            .filter_map(|p| p["choices"][0]["text"].as_str())
            .collect();
        assert!(joined_text.contains("Hello from"), "{joined_text}");
    }

    #[test]
    fn expand_image_placeholders_one_placeholder_per_tile() {
        use crate::vision_preprocess::{IMAGE_PLACEHOLDER_TOKEN_ID as P, VisionConfig, preprocess_rgba};
        let one = preprocess_rgba(40, 40, &vec![128u8; 40 * 40 * 4], &VisionConfig::default()).unwrap();
        let four = preprocess_rgba(80, 80, &vec![128u8; 80 * 80 * 4], &VisionConfig::default()).unwrap();
        assert_eq!(one.placeholder_token_ids, vec![P]);
        assert_eq!(four.placeholder_token_ids, vec![P; 4]);
        let out = expand_image_placeholders(vec![10, P, 20, P, 30], &[one, four]);
        assert_eq!(out, vec![10, P, 20, P, P, P, P, 30]);
        assert_eq!(expand_image_placeholders(vec![10, P, 20], &[]), vec![10, P, 20]);
    }

    #[tokio::test]
    async fn chat_with_data_url_image_preprocesses_on_ecore_pool() {
        use base64::Engine as _;
        let rig = start_default_rig().await;
        let mut rgba = vec![0u8; 40 * 40 * 4];
        for px in rgba.chunks_exact_mut(4) {
            px[0] = 200;
            px[3] = 255;
        }
        let img = image::RgbaImage::from_raw(40, 40, rgba).unwrap();
        let mut png_bytes = Vec::new();
        image::DynamicImage::ImageRgba8(img)
            .write_to(
                &mut std::io::Cursor::new(&mut png_bytes),
                image::ImageFormat::Png,
            )
            .unwrap();
        let url = format!("data:image/png;base64,{}", STANDARD.encode(&png_bytes));
        let body = json!({
            "model": "Inkling-2-Mini",
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "describe this image"},
                    {"type": "image_url", "image_url": {"url": url}},
                ],
            }],
            "temperature": 0.0,
            "max_tokens": 256,
        });
        let (status, value) =
            http_json(rig.addr, "POST", "/v1/chat/completions", Some(&body)).await;
        assert_eq!(status, 200, "{value}");
        assert!(
            value["choices"][0]["message"]["content"]
                .as_str()
                .unwrap_or("")
                .contains("Hello from"),
            "{value}"
        );
    }

    fn masked_frame(opcode: u8, payload: &[u8]) -> Vec<u8> {
        let mask = [0x11u8, 0x22, 0x33, 0x44];
        let mut frame = vec![0x80 | opcode];
        if payload.len() < 126 {
            frame.push(0x80 | payload.len() as u8);
        } else {
            frame.push(0x80 | 126);
            frame.extend_from_slice(&(payload.len() as u16).to_be_bytes());
        }
        frame.extend_from_slice(&mask);
        for (i, byte) in payload.iter().enumerate() {
            frame.push(byte ^ mask[i % 4]);
        }
        frame
    }

    async fn read_server_frame(stream: &mut TcpStream) -> (u8, Vec<u8>) {
        let mut head = [0u8; 2];
        stream.read_exact(&mut head).await.unwrap();
        let opcode = head[0] & 0x0F;
        let mut len = (head[1] & 0x7F) as u64;
        if len == 126 {
            let mut ext = [0u8; 2];
            stream.read_exact(&mut ext).await.unwrap();
            len = u16::from_be_bytes(ext) as u64;
        } else if len == 127 {
            let mut ext = [0u8; 8];
            stream.read_exact(&mut ext).await.unwrap();
            len = u64::from_be_bytes(ext);
        }
        let mut payload = vec![0u8; len as usize];
        stream.read_exact(&mut payload).await.unwrap();
        (opcode, payload)
    }

    #[tokio::test]
    async fn websocket_handshake_ping_and_chat() {
        let rig = start_default_rig().await;
        let mut stream = TcpStream::connect(rig.addr).await.unwrap();
        let request = "GET /v1/realtime HTTP/1.1\r\nHost: 127.0.0.1\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\nSec-WebSocket-Protocol: perence.realtime.v1\r\n\r\n";
        stream.write_all(request.as_bytes()).await.unwrap();
        let mut head = String::new();
        let mut byte = [0u8; 1];
        loop {
            stream.read_exact(&mut byte).await.unwrap();
            head.push(byte[0] as char);
            if head.ends_with("\r\n\r\n") {
                break;
            }
        }
        assert!(head.starts_with("HTTP/1.1 101"), "{head}");
        assert!(
            head.contains("Sec-WebSocket-Protocol: perence.realtime.v1"),
            "{head}"
        );
        assert!(
            head.contains("s3pPLMBiTxaQ9kYGzzhZRbK+xOo="),
            "unexpected accept key: {head}"
        );

        stream.write_all(&masked_frame(9, b"hi")).await.unwrap();
        let (opcode, payload) = read_server_frame(&mut stream).await;
        assert_eq!(opcode, 10, "expected pong");
        assert_eq!(payload, b"hi");

        let chat = json!({
            "model": "Inkling-2-Mini",
            "messages": [{"role": "user", "content": "Say hello"}],
            "temperature": 0.0,
            "max_tokens": 128,
        });
        stream
            .write_all(&masked_frame(
                1,
                serde_json::to_string(&chat).unwrap().as_bytes(),
            ))
            .await
            .unwrap();
        let (opcode, payload) =
            tokio::time::timeout(Duration::from_secs(10), read_server_frame(&mut stream))
                .await
                .expect("ws chat reply timeout");
        assert_eq!(opcode, 1, "expected text frame");
        let value: Value = serde_json::from_slice(&payload).unwrap();
        assert!(
            value["choices"][0]["message"]["content"]
                .as_str()
                .unwrap_or("")
                .contains("Hello from"),
            "{value}"
        );

        stream.write_all(&masked_frame(8, &[])).await.unwrap();
        let (opcode, _) = read_server_frame(&mut stream).await;
        assert_eq!(opcode, 8, "expected close echo");
    }

    #[tokio::test]
    async fn sha1_and_websocket_accept_match_rfc6455_vector() {
        let digest = sha1(b"abc");
        let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(hex, "a9993e364706816aba3e25717850c26c9cd0d89d");
        assert_eq!(
            websocket_accept_key("dGhlIHNhbXBsZSBub25jZQ=="),
            "s3pPLMBiTxaQ9kYGzzhZRbK+xOo="
        );
    }

    #[tokio::test]
    async fn client_disconnect_cancels_streaming_generation() {
        let tokenizer = test_tokenizer();
        let long_script = format!(
            "<|message_model|><|content_text|>{}<|content_model_end_sampling|>",
            "x".repeat(600)
        );
        let rig = start_rig(
            Box::new(
                MockEngine::scripted(Arc::clone(&tokenizer), vec![long_script])
                    .with_step_delay(Duration::from_millis(30)),
            ),
            test_config(2048, false),
        )
        .await;

        let mut stream = TcpStream::connect(rig.addr).await.unwrap();
        let body = json!({
            "model": "Inkling-2-Mini",
            "messages": [{"role": "user", "content": "Say hello"}],
            "temperature": 0.0,
            "max_tokens": 4096,
            "stream": true,
        });
        let payload = serde_json::to_vec(&body).unwrap();
        let request = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
            payload.len()
        );
        stream.write_all(request.as_bytes()).await.unwrap();
        stream.write_all(&payload).await.unwrap();

        let mut buf = String::new();
        let mut chunk = [0u8; 4096];
        let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
        while tokio::time::Instant::now() < deadline && !buf.contains("\"content\":\"x") {
            let n = tokio::time::timeout(Duration::from_secs(3), stream.read(&mut chunk))
                .await
                .expect("first delta timeout")
                .unwrap();
            if n == 0 {
                break;
            }
            buf.push_str(&String::from_utf8_lossy(&chunk[..n]));
        }
        assert!(buf.contains("\"content\""), "no content delta read: {buf}");
        drop(stream);

        let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
        let mut cancelled = false;
        while tokio::time::Instant::now() < deadline {
            let (_, profile) = http_json(rig.addr, "GET", "/debug/profile?counters=1", None).await;
            if profile["cancelled_requests"].as_u64().unwrap_or(0) >= 1
                && profile["active_batch"].as_u64().unwrap_or(1) == 0
            {
                cancelled = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        assert!(cancelled, "cancellation was not observed by the scheduler");
        assert_eq!(rig.telemetry.active_batch(), 0);
    }
}
