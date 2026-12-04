use std::collections::HashMap;
use std::future::Future;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tracing::warn;

use crate::backend::FinishReason;
use crate::router::Router;

const OPEN_THINK_TAG: &str = "<think>";
const CLOSE_THINK_TAG: &str = "</think>";
const MAX_HEADER_BYTES: usize = 64 * 1024;
const MAX_BODY_BYTES: usize = 16 * 1024 * 1024;

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ParsedDelta {
    pub reasoning_content: String,
    pub content: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ParserState {
    DetectingStart,
    InReasoning,
    InContent,
}

/// Streaming parser for Qwen4 `<think>...</think>` blocks that safely handles tags split across chunk boundaries.
#[derive(Debug)]
pub struct ReasoningStreamParser {
    state: ParserState,
    buf: String,
}

impl Default for ReasoningStreamParser {
    fn default() -> Self {
        Self::new()
    }
}

impl ReasoningStreamParser {
    pub fn new() -> Self {
        Self {
            state: ParserState::DetectingStart,
            buf: String::new(),
        }
    }

    pub fn push_chunk(&mut self, chunk: &str) -> ParsedDelta {
        let mut delta = ParsedDelta::default();
        self.buf.push_str(chunk);

        loop {
            match self.state {
                ParserState::DetectingStart => {
                    let trimmed = self.buf.trim_start_matches(|c: char| c.is_ascii_whitespace());
                    if trimmed.is_empty() {
                        break;
                    }
                    if let Some(after_tag) = trimmed.strip_prefix(OPEN_THINK_TAG) {
                        let remaining = after_tag.to_string();
                        self.buf = remaining;
                        self.state = ParserState::InReasoning;
                        continue;
                    }
                    if OPEN_THINK_TAG.starts_with(trimmed) {
                        break;
                    }
                    delta.content.push_str(&self.buf);
                    self.buf.clear();
                    self.state = ParserState::InContent;
                    break;
                }
                ParserState::InReasoning => {
                    if let Some(close_idx) = self.buf.find(CLOSE_THINK_TAG) {
                        delta.reasoning_content.push_str(&self.buf[..close_idx]);
                        self.buf.drain(..close_idx + CLOSE_THINK_TAG.len());
                        self.state = ParserState::InContent;
                        continue;
                    }
                    let hold = longest_suffix_matching_prefix(&self.buf, CLOSE_THINK_TAG);
                    let emit_len = self.buf.len() - hold;
                    if emit_len > 0 {
                        delta.reasoning_content.push_str(&self.buf[..emit_len]);
                        self.buf.drain(..emit_len);
                    }
                    break;
                }
                ParserState::InContent => {
                    if !self.buf.is_empty() {
                        delta.content.push_str(&self.buf);
                        self.buf.clear();
                    }
                    break;
                }
            }
        }

        delta
    }

    pub fn finish(&mut self) -> ParsedDelta {
        let mut delta = ParsedDelta::default();
        if !self.buf.is_empty() {
            match self.state {
                ParserState::InReasoning => delta.reasoning_content.push_str(&self.buf),
                ParserState::DetectingStart | ParserState::InContent => {
                    delta.content.push_str(&self.buf);
                }
            }
            self.buf.clear();
        }
        delta
    }
}

fn longest_suffix_matching_prefix(haystack: &str, needle: &str) -> usize {
    let max_check = needle.len().saturating_sub(1).min(haystack.len());
    for len in (1..=max_check).rev() {
        let start = haystack.len() - len;
        if haystack.is_char_boundary(start) && needle.starts_with(&haystack[start..]) {
            return len;
        }
    }
    0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatCompletionRequest {
    pub model: Option<String>,
    pub messages: Vec<ChatMessage>,
    #[serde(default)]
    pub stream: bool,
    pub max_tokens: Option<usize>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AssistantMessage {
    pub role: String,
    pub content: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatChoice {
    pub index: usize,
    pub message: AssistantMessage,
    pub finish_reason: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Usage {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub total_tokens: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatCompletionResponse {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub model: String,
    pub choices: Vec<ChatChoice>,
    pub usage: Usage,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ChatDelta {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatChunkChoice {
    pub index: usize,
    pub delta: ChatDelta,
    pub finish_reason: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatCompletionChunk {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub model: String,
    pub choices: Vec<ChatChunkChoice>,
}

#[derive(Debug, Serialize)]
struct ModelsResponse {
    object: &'static str,
    data: Vec<ModelObject>,
}

#[derive(Debug, Serialize)]
struct ModelObject {
    id: String,
    object: &'static str,
    created: u64,
    owned_by: &'static str,
}

#[derive(Debug, Serialize)]
struct HealthResponse {
    status: &'static str,
    role: String,
    active_requests: usize,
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
    fn bad_request(message: impl Into<String>) -> Self {
        Self {
            status: 400,
            reason: "Bad Request",
            message: message.into(),
        }
    }

    fn payload_too_large(message: impl Into<String>) -> Self {
        Self {
            status: 413,
            reason: "Payload Too Large",
            message: message.into(),
        }
    }
}

pub struct OpenAiServer {
    listener: TcpListener,
    local_addr: SocketAddr,
    router: Arc<Router>,
}

impl OpenAiServer {
    pub async fn bind(addr: SocketAddr, router: Arc<Router>) -> std::io::Result<Self> {
        let listener = TcpListener::bind(addr).await?;
        let local_addr = listener.local_addr()?;
        Ok(Self {
            listener,
            local_addr,
            router,
        })
    }

    pub fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    pub async fn serve_until<F>(self, shutdown: F) -> std::io::Result<()>
    where
        F: Future<Output = ()> + Send,
    {
        tokio::pin!(shutdown);
        loop {
            tokio::select! {
                _ = &mut shutdown => {
                    return Ok(());
                }
                accept_res = self.listener.accept() => {
                    let (stream, _peer) = accept_res?;
                    let router = Arc::clone(&self.router);
                    tokio::spawn(async move {
                        if let Err(err) = handle_connection(stream, router).await {
                            warn!(error = %err, "HTTP connection error");
                        }
                    });
                }
            }
        }
    }
}

async fn handle_connection(mut stream: TcpStream, router: Arc<Router>) -> std::io::Result<()> {
    let req = match read_http_request(&mut stream).await {
        Ok(Some(req)) => req,
        Ok(None) => return Ok(()),
        Err(err) => {
            write_json_response(
                &mut stream,
                err.status,
                err.reason,
                &serde_json::json!({ "error": { "message": err.message } }).to_string(),
            )
            .await?;
            return Ok(());
        }
    };

    let path = req.path.split('?').next().unwrap_or(&req.path);
    match (req.method.as_str(), path) {
        ("GET", "/health") => {
            let snap = router.metrics_snapshot();
            let body = serde_json::to_string(&HealthResponse {
                status: "ok",
                role: format!("{:?}", router.role()).to_ascii_lowercase(),
                active_requests: snap.active_requests,
            })
            .expect("serialize health");
            write_json_response(&mut stream, 200, "OK", &body).await?;
        }
        ("GET", "/v1/models") => {
            let body = serde_json::to_string(&ModelsResponse {
                object: "list",
                data: vec![ModelObject {
                    id: router.model_id().to_string(),
                    object: "model",
                    created: unix_timestamp(),
                    owned_by: "spark-qwen4-1p1d",
                }],
            })
            .expect("serialize models");
            write_json_response(&mut stream, 200, "OK", &body).await?;
        }
        ("GET", "/metrics") => {
            let text = router.metrics_snapshot().to_prometheus_text();
            write_text_response(
                &mut stream,
                200,
                "OK",
                "text/plain; version=0.0.4; charset=utf-8",
                &text,
            )
            .await?;
        }
        ("POST", "/v1/chat/completions") => {
            handle_chat_completions(&mut stream, &router, &req.body).await?;
        }
        _ => {
            write_json_response(
                &mut stream,
                404,
                "Not Found",
                &serde_json::json!({ "error": { "message": "not found" } }).to_string(),
            )
            .await?;
        }
    }

    Ok(())
}

async fn handle_chat_completions(
    stream: &mut TcpStream,
    router: &Router,
    body: &[u8],
) -> std::io::Result<()> {
    let req: ChatCompletionRequest = match serde_json::from_slice(body) {
        Ok(req) => req,
        Err(err) => {
            write_json_response(
                stream,
                400,
                "Bad Request",
                &serde_json::json!({ "error": { "message": format!("invalid JSON: {err}") } })
                    .to_string(),
            )
            .await?;
            return Ok(());
        }
    };

    if req.messages.is_empty() {
        write_json_response(
            stream,
            400,
            "Bad Request",
            &serde_json::json!({ "error": { "message": "messages must not be empty" } })
                .to_string(),
        )
        .await?;
        return Ok(());
    }

    let prompt = format_qwen4_chat_prompt(&req.messages);
    let max_tokens = req.max_tokens.unwrap_or(512);
    let model_name = req
        .model
        .unwrap_or_else(|| router.model_id().to_string());

    let mut routed = match router.submit_chat_stream(prompt, max_tokens).await {
        Ok(r) => r,
        Err(err) => {
            write_json_response(
                stream,
                500,
                "Internal Server Error",
                &serde_json::json!({ "error": { "message": err.to_string() } }).to_string(),
            )
            .await?;
            return Ok(());
        }
    };

    let completion_id = format!("chatcmpl-{}", routed.request_id);
    let created = unix_timestamp();
    let mut parser = ReasoningStreamParser::new();

    if req.stream {
        let headers = "HTTP/1.1 200 OK\r\n\
                       Content-Type: text/event-stream\r\n\
                       Cache-Control: no-cache\r\n\
                       Connection: close\r\n\r\n";
        stream.write_all(headers.as_bytes()).await?;

        let init_chunk = ChatCompletionChunk {
            id: completion_id.clone(),
            object: "chat.completion.chunk".to_string(),
            created,
            model: model_name.clone(),
            choices: vec![ChatChunkChoice {
                index: 0,
                delta: ChatDelta {
                    role: Some("assistant".to_string()),
                    reasoning_content: None,
                    content: None,
                },
                finish_reason: None,
            }],
        };
        write_sse_chunk(stream, &init_chunk).await?;

        let mut final_reason = FinishReason::Stop;
        let mut stream_err: Option<String> = None;
        while let Some(item) = routed.rx.recv().await {
            let tok = match item {
                Ok(t) => t,
                Err(err) => {
                    stream_err = Some(err.to_string());
                    break;
                }
            };
            if let Some(reason) = tok.finish_reason {
                final_reason = reason;
            }
            let parsed = parser.push_chunk(&tok.text);
            if !parsed.reasoning_content.is_empty() || !parsed.content.is_empty() {
                let chunk = ChatCompletionChunk {
                    id: completion_id.clone(),
                    object: "chat.completion.chunk".to_string(),
                    created,
                    model: model_name.clone(),
                    choices: vec![ChatChunkChoice {
                        index: 0,
                        delta: ChatDelta {
                            role: None,
                            reasoning_content: (!parsed.reasoning_content.is_empty())
                                .then_some(parsed.reasoning_content),
                            content: (!parsed.content.is_empty()).then_some(parsed.content),
                        },
                        finish_reason: None,
                    }],
                };
                write_sse_chunk(stream, &chunk).await?;
            }
        }

        if let Some(err_msg) = stream_err {
            let err_json = serde_json::json!({ "error": { "message": err_msg } }).to_string();
            stream.write_all(b"data: ").await?;
            stream.write_all(err_json.as_bytes()).await?;
            stream.write_all(b"\n\ndata: [DONE]\n\n").await?;
            stream.flush().await?;
            return Ok(());
        }

        let tail = parser.finish();
        if !tail.reasoning_content.is_empty() || !tail.content.is_empty() {
            let chunk = ChatCompletionChunk {
                id: completion_id.clone(),
                object: "chat.completion.chunk".to_string(),
                created,
                model: model_name.clone(),
                choices: vec![ChatChunkChoice {
                    index: 0,
                    delta: ChatDelta {
                        role: None,
                        reasoning_content: (!tail.reasoning_content.is_empty())
                            .then_some(tail.reasoning_content),
                        content: (!tail.content.is_empty()).then_some(tail.content),
                    },
                    finish_reason: None,
                }],
            };
            write_sse_chunk(stream, &chunk).await?;
        }

        let stop_chunk = ChatCompletionChunk {
            id: completion_id,
            object: "chat.completion.chunk".to_string(),
            created,
            model: model_name,
            choices: vec![ChatChunkChoice {
                index: 0,
                delta: ChatDelta::default(),
                finish_reason: Some(finish_reason_str(final_reason).to_string()),
            }],
        };
        write_sse_chunk(stream, &stop_chunk).await?;
        stream.write_all(b"data: [DONE]\n\n").await?;
        stream.flush().await?;
    } else {
        let mut reasoning = String::new();
        let mut content = String::new();
        let mut completion_tokens = 0usize;
        let mut final_reason = FinishReason::Stop;

        while let Some(item) = routed.rx.recv().await {
            let tok = match item {
                Ok(t) => t,
                Err(err) => {
                    write_json_response(
                        stream,
                        500,
                        "Internal Server Error",
                        &serde_json::json!({ "error": { "message": err.to_string() } }).to_string(),
                    )
                    .await?;
                    return Ok(());
                }
            };
            completion_tokens += 1;
            if let Some(reason) = tok.finish_reason {
                final_reason = reason;
            }
            let parsed = parser.push_chunk(&tok.text);
            reasoning.push_str(&parsed.reasoning_content);
            content.push_str(&parsed.content);
        }

        let tail = parser.finish();
        reasoning.push_str(&tail.reasoning_content);
        content.push_str(&tail.content);

        let response = ChatCompletionResponse {
            id: completion_id,
            object: "chat.completion".to_string(),
            created,
            model: model_name,
            choices: vec![ChatChoice {
                index: 0,
                message: AssistantMessage {
                    role: "assistant".to_string(),
                    content,
                    reasoning_content: (!reasoning.is_empty()).then_some(reasoning),
                },
                finish_reason: finish_reason_str(final_reason).to_string(),
            }],
            usage: Usage {
                prompt_tokens: routed.prompt_tokens,
                completion_tokens,
                total_tokens: routed.prompt_tokens + completion_tokens,
            },
        };
        let payload = serde_json::to_string(&response).expect("serialize completion");
        write_json_response(stream, 200, "OK", &payload).await?;
    }

    Ok(())
}

fn format_qwen4_chat_prompt(messages: &[ChatMessage]) -> String {
    let mut prompt = String::new();
    for msg in messages {
        prompt.push_str("<|im_start|>");
        prompt.push_str(&msg.role);
        prompt.push('\n');
        prompt.push_str(&msg.content);
        prompt.push_str("<|im_end|>\n");
    }
    prompt.push_str("<|im_start|>assistant\n");
    prompt
}

fn finish_reason_str(reason: FinishReason) -> &'static str {
    match reason {
        FinishReason::Stop => "stop",
        FinishReason::Length => "length",
    }
}

fn unix_timestamp() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

async fn write_sse_chunk(
    stream: &mut TcpStream,
    chunk: &ChatCompletionChunk,
) -> std::io::Result<()> {
    let json = serde_json::to_string(chunk).expect("serialize sse chunk");
    stream.write_all(b"data: ").await?;
    stream.write_all(json.as_bytes()).await?;
    stream.write_all(b"\n\n").await?;
    stream.flush().await
}

async fn write_json_response(
    stream: &mut TcpStream,
    status_code: u16,
    reason: &str,
    body: &str,
) -> std::io::Result<()> {
    write_text_response(stream, status_code, reason, "application/json", body).await
}

async fn write_text_response(
    stream: &mut TcpStream,
    status_code: u16,
    reason: &str,
    content_type: &str,
    body: &str,
) -> std::io::Result<()> {
    let header = format!(
        "HTTP/1.1 {status_code} {reason}\r\n\
         Content-Type: {content_type}\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(header.as_bytes()).await?;
    stream.write_all(body.as_bytes()).await?;
    stream.flush().await
}

async fn read_http_request(stream: &mut TcpStream) -> Result<Option<HttpRequest>, HttpParseError> {
    let mut buf = Vec::with_capacity(4096);
    let mut tmp = [0u8; 4096];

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

    let header_bytes = &buf[..header_end];
    let header_str = std::str::from_utf8(header_bytes)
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
            .map_err(|e| HttpParseError::bad_request(format!("write 100-continue error: {e}")))?;
        stream
            .flush()
            .await
            .map_err(|e| HttpParseError::bad_request(format!("flush 100-continue error: {e}")))?;
    }

    let is_chunked = headers
        .get("transfer-encoding")
        .is_some_and(|v| {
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
            return Err(HttpParseError::payload_too_large("request body too large"));
        }

        let mut body = buf[body_start..].to_vec();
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
) -> Result<Vec<u8>, HttpParseError> {
    let mut decoded = Vec::new();
    let mut cursor = 0usize;
    let mut tmp = [0u8; 4096];

    loop {
        // Read until we have the chunk-size line ending in \r\n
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
                .map_err(|e| HttpParseError::bad_request(format!("read chunk header error: {e}")))?;
            if n == 0 {
                return Err(HttpParseError::bad_request(
                    "unexpected EOF in chunked body",
                ));
            }
            raw.extend_from_slice(&tmp[..n]);
        };

        let size_line = std::str::from_utf8(&raw[cursor..line_end])
            .map_err(|_| HttpParseError::bad_request("non-UTF8 chunk size line"))?;
        let hex_part = size_line.split(';').next().unwrap_or("").trim();
        let chunk_size = usize::from_str_radix(hex_part, 16).map_err(|_| {
            HttpParseError::bad_request(format!("invalid chunk size `{hex_part}`"))
        })?;
        cursor = line_end + 2;

        if chunk_size == 0 {
            // Drain trailing CRLF (or optional trailer headers ending in \r\n\r\n)
            loop {
                if raw.len() >= cursor + 2 && &raw[cursor..cursor + 2] == b"\r\n" {
                    return Ok(decoded);
                }
                if find_header_end(&raw[cursor..]).is_some() {
                    return Ok(decoded);
                }
                let n = stream
                    .read(&mut tmp)
                    .await
                    .map_err(|e| HttpParseError::bad_request(format!("read trailer error: {e}")))?;
                if n == 0 {
                    return Ok(decoded);
                }
                raw.extend_from_slice(&tmp[..n]);
            }
        }

        if decoded.len().saturating_add(chunk_size) > MAX_BODY_BYTES {
            return Err(HttpParseError::payload_too_large("chunked body too large"));
        }

        let needed = cursor
            .checked_add(chunk_size)
            .and_then(|v| v.checked_add(2))
            .ok_or_else(|| HttpParseError::payload_too_large("chunk size overflow"))?;
        while raw.len() < needed {
            let n = stream
                .read(&mut tmp)
                .await
                .map_err(|e| HttpParseError::bad_request(format!("read chunk data error: {e}")))?;
            if n == 0 {
                return Err(HttpParseError::bad_request(
                    "unexpected EOF while reading chunk data",
                ));
            }
            raw.extend_from_slice(&tmp[..n]);
        }

        if &raw[cursor + chunk_size..cursor + chunk_size + 2] != b"\r\n" {
            return Err(HttpParseError::bad_request(
                "missing CRLF after chunk payload",
            ));
        }
        decoded.extend_from_slice(&raw[cursor..cursor + chunk_size]);
        cursor += chunk_size + 2;

        // Compact already-consumed prefix so large chunked streams stay bounded in memory
        if cursor >= 65536 {
            raw.drain(..cursor);
            cursor = 0;
        }
    }
}

fn find_crlf(buf: &[u8]) -> Option<usize> {
    buf.windows(2).position(|w| w == b"\r\n")
}

fn find_header_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::MockBackend;
    use crate::scheduler::SchedulerConfig;
    use qwen4_core::EngineRole;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpStream;
    use tokio::sync::oneshot;

    async fn http_exchange(addr: SocketAddr, raw_request: &str) -> String {
        let mut stream = TcpStream::connect(addr).await.unwrap();
        stream.write_all(raw_request.as_bytes()).await.unwrap();
        stream.shutdown().await.unwrap();
        let mut response = Vec::new();
        stream.read_to_end(&mut response).await.unwrap();
        String::from_utf8(response).unwrap()
    }

    #[test]
    fn reasoning_parser_splits_think_tags_across_arbitrary_chunk_boundaries() {
        let mut parser = ReasoningStreamParser::new();
        let chunks = [
            "<",
            "th",
            "in",
            "k>",
            "Checking ",
            "x < y ",
            "and </t",
            "emp> ok",
            "</th",
            "ink>",
            "Final ",
            "answer!",
        ];

        let mut reasoning = String::new();
        let mut content = String::new();
        for c in chunks {
            let delta = parser.push_chunk(c);
            reasoning.push_str(&delta.reasoning_content);
            content.push_str(&delta.content);
        }
        let tail = parser.finish();
        reasoning.push_str(&tail.reasoning_content);
        content.push_str(&tail.content);

        assert_eq!(reasoning, "Checking x < y and </temp> ok");
        assert_eq!(content, "Final answer!");
    }

    #[test]
    fn reasoning_parser_handles_plain_content_and_unclosed_think_gracefully() {
        // Plain content with no <think> tag, including leading '<' false alarm.
        let mut plain = ReasoningStreamParser::new();
        let mut r = String::new();
        let mut c = String::new();
        for chunk in ["<div", ">hi</div>"] {
            let d = plain.push_chunk(chunk);
            r.push_str(&d.reasoning_content);
            c.push_str(&d.content);
        }
        let d = plain.finish();
        r.push_str(&d.reasoning_content);
        c.push_str(&d.content);
        assert!(r.is_empty());
        assert_eq!(c, "<div>hi</div>");

        // Unclosed <think> truncated mid-tag at max_tokens still flushes buffered reasoning text.
        let mut unclosed = ReasoningStreamParser::new();
        let mut r2 = String::new();
        let mut c2 = String::new();
        for chunk in ["<think>still thinking", "</th"] {
            let d = unclosed.push_chunk(chunk);
            r2.push_str(&d.reasoning_content);
            c2.push_str(&d.content);
        }
        let d = unclosed.finish();
        r2.push_str(&d.reasoning_content);
        c2.push_str(&d.content);
        assert_eq!(r2, "still thinking</th");
        assert!(c2.is_empty());
    }

    #[tokio::test]
    async fn live_tcp_server_serves_health_models_chat_sse_and_metrics() {
        let backend = Arc::new(MockBackend::default_qwen4());
        let router = Arc::new(Router::new(
            backend,
            EngineRole::Hybrid,
            SchedulerConfig::default(),
            None,
        ));
        let server = OpenAiServer::bind("127.0.0.1:0".parse().unwrap(), router)
            .await
            .unwrap();
        let addr = server.local_addr();
        let (tx, rx) = oneshot::channel::<()>();
        let handle = tokio::spawn(async move {
            server
                .serve_until(async move {
                    let _ = rx.await;
                })
                .await
        });

        // 1. GET /health
        let health_raw = http_exchange(
            addr,
            "GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        )
        .await;
        assert!(health_raw.starts_with("HTTP/1.1 200 OK\r\n"));
        let health_body = health_raw.split("\r\n\r\n").nth(1).unwrap();
        let health_json: serde_json::Value = serde_json::from_str(health_body).unwrap();
        assert_eq!(health_json["status"], "ok");

        // 2. GET /v1/models
        let models_raw = http_exchange(
            addr,
            "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        )
        .await;
        assert!(models_raw.starts_with("HTTP/1.1 200 OK\r\n"));
        let models_body = models_raw.split("\r\n\r\n").nth(1).unwrap();
        let models_json: serde_json::Value = serde_json::from_str(models_body).unwrap();
        assert_eq!(models_json["object"], "list");
        assert_eq!(models_json["data"][0]["id"], "RadixArk/Qwen4-35B-A3B-NVFP4");

        // 3. POST /v1/chat/completions (non-streaming)
        let req_body = serde_json::json!({
            "model": "RadixArk/Qwen4-35B-A3B-NVFP4",
            "messages": [{"role": "user", "content": "Say hello"}],
            "stream": false,
            "max_tokens": 32
        })
        .to_string();
        let non_stream_req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            req_body.len(),
            req_body
        );
        let non_stream_raw = http_exchange(addr, &non_stream_req).await;
        assert!(non_stream_raw.starts_with("HTTP/1.1 200 OK\r\n"));
        let non_stream_body = non_stream_raw.split("\r\n\r\n").nth(1).unwrap();
        let completion: ChatCompletionResponse = serde_json::from_str(non_stream_body).unwrap();
        assert_eq!(completion.object, "chat.completion");
        assert_eq!(
            completion.choices[0].message.reasoning_content.as_deref(),
            Some("Planning 1P1D response.")
        );
        assert_eq!(
            completion.choices[0].message.content,
            "Hello from Spark Qwen4!"
        );

        // 4. POST /v1/chat/completions (streaming SSE)
        let sse_body = serde_json::json!({
            "model": "RadixArk/Qwen4-35B-A3B-NVFP4",
            "messages": [{"role": "user", "content": "Stream hello"}],
            "stream": true,
            "max_tokens": 32
        })
        .to_string();
        let sse_req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            sse_body.len(),
            sse_body
        );
        let sse_raw = http_exchange(addr, &sse_req).await;
        assert!(sse_raw.starts_with("HTTP/1.1 200 OK\r\n"));
        assert!(sse_raw.to_ascii_lowercase().contains("text/event-stream"));
        let sse_payload = sse_raw.split("\r\n\r\n").nth(1).unwrap();
        assert!(sse_payload.contains("data: [DONE]\n\n"));

        let mut streamed_reasoning = String::new();
        let mut streamed_content = String::new();
        let mut chunk_count = 0usize;
        for frame in sse_payload.split("\n\n") {
            let Some(data) = frame.strip_prefix("data: ") else {
                continue;
            };
            if data == "[DONE]" {
                continue;
            }
            let chunk: ChatCompletionChunk = serde_json::from_str(data).unwrap();
            assert_eq!(chunk.object, "chat.completion.chunk");
            if let Some(r) = &chunk.choices[0].delta.reasoning_content {
                streamed_reasoning.push_str(r);
            }
            if let Some(c) = &chunk.choices[0].delta.content {
                streamed_content.push_str(c);
            }
            chunk_count += 1;
        }
        assert!(chunk_count >= 2);
        assert_eq!(streamed_reasoning, "Planning 1P1D response.");
        assert_eq!(streamed_content, "Hello from Spark Qwen4!");

        // 5. GET /metrics
        let metrics_raw = http_exchange(
            addr,
            "GET /metrics HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        )
        .await;
        assert!(metrics_raw.starts_with("HTTP/1.1 200 OK\r\n"));
        let metrics_body = metrics_raw.split("\r\n\r\n").nth(1).unwrap();
        assert!(metrics_body.contains("qwen4_ttft_ms_count 2"));
        assert!(metrics_body.contains("qwen4_itl_ms_count "));
        assert!(metrics_body.contains("qwen4_active_requests 0"));
        assert!(metrics_body.contains("qwen4_prefix_cache_hit_rate "));

        // 6. Verify 400 on malformed JSON and 404 on unknown routes.
        let bad_req = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 4\r\nConnection: close\r\n\r\n{bad";
        let bad_raw = http_exchange(addr, bad_req).await;
        assert!(bad_raw.starts_with("HTTP/1.1 400 Bad Request\r\n"));

        let missing_raw = http_exchange(
            addr,
            "GET /does-not-exist HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        )
        .await;
        assert!(missing_raw.starts_with("HTTP/1.1 404 Not Found\r\n"));

        let _ = tx.send(());
        handle.await.unwrap().unwrap();
    }

    #[tokio::test]
    async fn http_server_handles_chunked_encoding_partial_tcp_reads_and_concurrent_requests() {
        let backend = Arc::new(MockBackend::default_qwen4());
        let router = Arc::new(Router::new(
            backend,
            EngineRole::Hybrid,
            SchedulerConfig::default(),
            None,
        ));
        let server = OpenAiServer::bind("127.0.0.1:0".parse().unwrap(), router)
            .await
            .unwrap();
        let addr = server.local_addr();
        let (tx, rx) = oneshot::channel::<()>();
        let handle = tokio::spawn(async move {
            server
                .serve_until(async {
                    let _ = rx.await;
                })
                .await
        });

        // 1. Transfer-Encoding: chunked body split across two chunks and sent in tiny TCP fragments
        let json_body = serde_json::json!({
            "model": "RadixArk/Qwen4-35B-A3B-NVFP4",
            "stream": false,
            "messages": [{"role": "user", "content": "Chunked body test"}]
        })
        .to_string();
        let (part1, part2) = json_body.split_at(json_body.len() / 2);
        let chunked_req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\n\
             Host: localhost\r\n\
             Transfer-Encoding: chunked\r\n\
             Content-Type: application/json\r\n\r\n\
             {:x}\r\n{}\r\n{:x}\r\n{}\r\n0\r\n\r\n",
            part1.len(),
            part1,
            part2.len(),
            part2
        );
        {
            let mut stream = TcpStream::connect(addr).await.unwrap();
            for frag in chunked_req.as_bytes().chunks(5) {
                stream.write_all(frag).await.unwrap();
                tokio::task::yield_now().await;
            }
            stream.shutdown().await.unwrap();
            let mut resp_bytes = Vec::new();
            stream.read_to_end(&mut resp_bytes).await.unwrap();
            let resp = String::from_utf8(resp_bytes).unwrap();
            assert!(
                resp.starts_with("HTTP/1.1 200 OK\r\n"),
                "expected 200 OK for chunked request, got: {resp}"
            );
            let body = resp.split("\r\n\r\n").nth(1).unwrap();
            let parsed: ChatCompletionResponse = serde_json::from_str(body).unwrap();
            assert_eq!(parsed.choices[0].message.content, "Hello from Spark Qwen4!");
        }

        // 2. Case-insensitive Content-Length + conflicting duplicate Content-Length -> 400
        let dup_cl = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\ncontent-length: 2\r\nContent-Length: 5\r\n\r\n{}";
        let dup_resp = http_exchange(addr, dup_cl).await;
        assert!(
            dup_resp.starts_with("HTTP/1.1 400 Bad Request\r\n"),
            "conflicting duplicate Content-Length must return 400, got: {dup_resp}"
        );

        // 3. Oversized Content-Length -> 413 Payload Too Large
        let huge_cl = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n",
            MAX_BODY_BYTES + 1
        );
        let huge_resp = http_exchange(addr, &huge_cl).await;
        assert!(
            huge_resp.starts_with("HTTP/1.1 413 Payload Too Large\r\n"),
            "oversized Content-Length must return 413, got: {huge_resp}"
        );

        // 4. Concurrent isolated requests
        let mut tasks = Vec::new();
        for i in 0..4usize {
            let body = serde_json::json!({
                "stream": false,
                "messages": [{"role": "user", "content": format!("concurrent req {i}")}]
            })
            .to_string();
            let raw = format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\ncontent-length: {}\r\n\r\n{}",
                body.len(),
                body
            );
            tasks.push(tokio::spawn(async move { http_exchange(addr, &raw).await }));
        }
        for t in tasks {
            let resp = t.await.unwrap();
            assert!(resp.starts_with("HTTP/1.1 200 OK\r\n"));
        }

        let _ = tx.send(());
        handle.await.unwrap().unwrap();
    }
}
