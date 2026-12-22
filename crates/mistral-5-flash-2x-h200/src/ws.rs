use std::collections::{HashSet, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, ensure};
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use serde_json::{Value, json};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::net::tcp::{OwnedReadHalf, OwnedWriteHalf};
use tokio::sync::{OwnedSemaphorePermit, Semaphore, mpsc};
use zeroize::{Zeroize, Zeroizing};

use crate::contracts::{CacheTier, RequestSpec, RunIdentity, TokenEvent, push_sensitive};
use crate::engine::{CacheDirectives, CancellationToken, PrewarmReport, QueueFull, SharedEngine};
use crate::server::{
    AuthConfig, HttpRequest, ScrubJson, apply_request_policy,
    chat_request_from_owned_json_with_tokenizer, delete_run, json_bytes, request_run_identity,
    write_json,
};
use crate::tokenizer::Tokenizer;

const WEBSOCKET_GUID: &str = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";
const MAX_FRAME_BYTES: usize = 64 * 1024 * 1024;
const WS_GLOBAL_FRAME_BUDGET_KIB: usize = 256 * 1024;
const PING_IDLE_INTERVAL: Duration = Duration::from_secs(30);
const PONG_IDLE_TIMEOUT: Duration = Duration::from_secs(60);
const FRAME_SEND_TIMEOUT: Duration = Duration::from_secs(5);
static NEXT_REQUEST_ID: AtomicU64 = AtomicU64::new(1);

fn frame_budget() -> Arc<Semaphore> {
    static BUDGET: OnceLock<Arc<Semaphore>> = OnceLock::new();
    Arc::clone(BUDGET.get_or_init(|| Arc::new(Semaphore::new(WS_GLOBAL_FRAME_BUDGET_KIB))))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WsDialect {
    Native,
    Realtime,
}

#[derive(Debug)]
struct ProtocolViolation {
    code: u16,
    message: String,
}

impl std::fmt::Display for ProtocolViolation {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl std::error::Error for ProtocolViolation {}

fn violation(code: u16, message: impl Into<String>) -> anyhow::Error {
    ProtocolViolation {
        code,
        message: message.into(),
    }
    .into()
}

fn close_frame(violation: &ProtocolViolation) -> Frame {
    let mut reason = String::new();
    for character in violation.message.chars() {
        if reason.len() + character.len_utf8() > 123 {
            break;
        }
        reason.push(character);
    }
    let mut payload = Vec::with_capacity(2 + reason.len());
    payload.extend_from_slice(&violation.code.to_be_bytes());
    payload.extend_from_slice(reason.as_bytes());
    Frame::new(Opcode::Close, payload)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Opcode {
    Continuation,
    Text,
    Binary,
    Close,
    Ping,
    Pong,
}

impl Opcode {
    fn from_u8(value: u8) -> Result<Self> {
        match value {
            0 => Ok(Self::Continuation),
            1 => Ok(Self::Text),
            2 => Ok(Self::Binary),
            8 => Ok(Self::Close),
            9 => Ok(Self::Ping),
            10 => Ok(Self::Pong),
            _ => Err(violation(
                1002,
                format!("unsupported WebSocket opcode {value}"),
            )),
        }
    }

    const fn as_u8(self) -> u8 {
        match self {
            Self::Continuation => 0,
            Self::Text => 1,
            Self::Binary => 2,
            Self::Close => 8,
            Self::Ping => 9,
            Self::Pong => 10,
        }
    }

    const fn control(self) -> bool {
        matches!(self, Self::Close | Self::Ping | Self::Pong)
    }
}

#[derive(Debug, Clone)]
struct Frame {
    fin: bool,
    opcode: Opcode,
    payload: Zeroizing<Vec<u8>>,
}

impl Frame {
    fn new(opcode: Opcode, payload: impl Into<Zeroizing<Vec<u8>>>) -> Self {
        Self {
            fin: true,
            opcode,
            payload: payload.into(),
        }
    }
}

struct IncomingMessage {
    opcode: Opcode,
    payload: Zeroizing<Vec<u8>>,
    permit: OwnedSemaphorePermit,
}

impl IncomingMessage {
    fn append(&mut self, bytes: &[u8]) -> Result<()> {
        let len = self.payload.len().saturating_add(bytes.len());
        if len > MAX_FRAME_BYTES {
            return Err(violation(1009, "WebSocket message too large"));
        }
        if self.payload.capacity() < len {
            let capacity = len
                .max(self.payload.capacity() * 2)
                .clamp(1024, MAX_FRAME_BYTES);
            let permit = Arc::clone(self.permit.semaphore())
                .try_acquire_many_owned(capacity.div_ceil(1024) as u32)
                .map_err(|_| violation(1013, "server WebSocket memory budget unavailable"))?;
            let mut combined = Zeroizing::new(Vec::with_capacity(capacity));
            combined.extend_from_slice(&self.payload);
            self.payload = combined;
            self.permit = permit;
        }
        self.payload.extend_from_slice(bytes);
        Ok(())
    }
}

struct ActiveGeneration {
    request_id: String,
    cancellation: CancellationToken,
    events: mpsc::Receiver<Zeroizing<TokenEvent>>,
    no_store: bool,
    accumulated_text: Zeroizing<String>,
}

impl Drop for ActiveGeneration {
    fn drop(&mut self) {
        self.cancellation.cancel();
        self.request_id.zeroize();
    }
}

struct SessionContext<'a> {
    headers: &'a [(String, String)],
    engine: &'a SharedEngine,
    sender: &'a mpsc::Sender<Frame>,
    default_cache_tier: CacheTier,
    tokenizer: &'a Arc<Tokenizer>,
    dialect: WsDialect,
}

struct RealtimeState {
    session_id: String,
    instructions: Zeroizing<String>,
    input_buffer: Zeroizing<String>,
    model: String,
    voice: String,
    temperature: Option<f64>,
    max_output_tokens: Option<u64>,
}

impl RealtimeState {
    fn new() -> Self {
        Self {
            session_id: format!("sess-{}", NEXT_REQUEST_ID.fetch_add(1, Ordering::Relaxed)),
            instructions: Zeroizing::new(String::new()),
            input_buffer: Zeroizing::new(String::new()),
            model: crate::model_config::MODEL_ID.into(),
            voice: "default".into(),
            temperature: None,
            max_output_tokens: None,
        }
    }

    fn set_messages(&mut self, response_cfg: &mut ScrubJson) {
        let Some(object) = response_cfg.as_object_mut() else {
            return;
        };
        let mut messages = Vec::new();
        let instructions = object
            .get("instructions")
            .and_then(Value::as_str)
            .unwrap_or(self.instructions.as_str());
        if !instructions.is_empty() {
            messages.push(json!({"role": "system", "content": instructions}));
        }
        if let Some(input) = object.get("input").and_then(Value::as_str) {
            messages.push(json!({"role": "user", "content": input}));
        } else if !self.input_buffer.is_empty() {
            messages.push(json!({"role": "user", "content": self.input_buffer.as_str()}));
            self.input_buffer.zeroize();
            self.input_buffer.clear();
        } else if let Some(msg_arr) = object.get_mut("messages").and_then(Value::as_array_mut) {
            messages.append(msg_arr);
        } else {
            messages.push(json!({"role": "user", "content": ""}));
        }
        let previous = object.entry("messages").or_insert(Value::Null);
        crate::contracts::scrub_json(previous);
        *previous = Value::Array(messages);
    }

    fn session_json(&self) -> Value {
        json!({
            "id": self.session_id,
            "object": "realtime.session",
            "model": self.model,
            "instructions": self.instructions.as_str(),
            "voice": self.voice,
            "temperature": self.temperature,
            "max_output_tokens": self.max_output_tokens,
            "max_response_output_tokens": self.max_output_tokens
        })
    }
}

struct ActivePrewarm {
    request_id: Zeroizing<String>,
    cancellation: CancellationToken,
    events: mpsc::Receiver<Result<PrewarmReport>>,
    no_store: bool,
}

impl Drop for ActivePrewarm {
    fn drop(&mut self) {
        self.cancellation.cancel();
    }
}

fn ensure_available_id(
    id: &str,
    live: &VecDeque<ActiveGeneration>,
    warm: &Option<ActivePrewarm>,
) -> Result<()> {
    ensure!(
        live.iter().all(|active| active.request_id != id)
            && warm
                .as_ref()
                .is_none_or(|active| active.request_id.as_str() != id),
        "duplicate active request_id"
    );
    Ok(())
}

fn cancel_prewarm(warm: &mut Option<ActivePrewarm>, id: Option<&str>) -> bool {
    warm.take_if(|active| id.is_none_or(|id| active.request_id.as_str() == id))
        .is_some()
}

pub fn websocket_accept(key: &str) -> Result<String> {
    let key = key.trim();
    let decoded = STANDARD.decode(key).context("invalid Sec-WebSocket-Key")?;
    ensure!(
        decoded.len() == 16,
        "Sec-WebSocket-Key must decode to 16 bytes"
    );
    let mut input = key.as_bytes().to_vec();
    input.extend_from_slice(WEBSOCKET_GUID.as_bytes());
    Ok(STANDARD.encode(sha1(&input)))
}

pub fn build_upgrade_response(
    method: &str,
    version: &str,
    headers: &[(String, String)],
) -> Result<String> {
    let header = |name: &str| {
        headers
            .iter()
            .find(|(key, _)| key.eq_ignore_ascii_case(name))
            .map(|(_, value)| value.as_str())
    };
    ensure!(method == "GET", "WebSocket upgrade requires GET");
    ensure!(version == "HTTP/1.1", "WebSocket upgrade requires HTTP/1.1");
    ensure!(
        header("host").is_some_and(|value| !value.trim().is_empty()),
        "missing Host header"
    );
    ensure!(
        header("upgrade").is_some_and(|value| value.trim().eq_ignore_ascii_case("websocket")),
        "missing Upgrade: websocket"
    );
    ensure!(
        header("connection").is_some_and(|value| {
            value
                .split(',')
                .any(|token| token.trim().eq_ignore_ascii_case("upgrade"))
        }),
        "missing Connection: Upgrade"
    );
    ensure!(
        header("sec-websocket-version") == Some("13"),
        "unsupported WebSocket version"
    );
    let key =
        header("sec-websocket-key").ok_or_else(|| anyhow::anyhow!("missing WebSocket key"))?;
    CacheDirectives::parse(headers, None)?;
    let accept = websocket_accept(key)?;
    Ok(format!(
        "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: {accept}\r\n\r\n"
    ))
}

struct SessionCtx {
    engine: SharedEngine,
    default_cache_tier: CacheTier,
    tokenizer: Arc<Tokenizer>,
    dialect: WsDialect,
}

pub async fn handle_connection(
    stream: TcpStream,
    request: HttpRequest,
    engine: SharedEngine,
    queue: usize,
    default_cache_tier: CacheTier,
    auth: AuthConfig,
    tokenizer: Arc<Tokenizer>,
) -> Result<()> {
    handle_connection_inner(
        stream,
        request,
        queue,
        auth,
        SessionCtx {
            engine,
            default_cache_tier,
            tokenizer,
            dialect: WsDialect::Native,
        },
    )
    .await
}

pub async fn handle_realtime_connection(
    stream: TcpStream,
    request: HttpRequest,
    engine: SharedEngine,
    queue: usize,
    default_cache_tier: CacheTier,
    auth: AuthConfig,
    tokenizer: Arc<Tokenizer>,
) -> Result<()> {
    handle_connection_inner(
        stream,
        request,
        queue,
        auth,
        SessionCtx {
            engine,
            default_cache_tier,
            tokenizer,
            dialect: WsDialect::Realtime,
        },
    )
    .await
}

async fn handle_connection_inner(
    mut stream: TcpStream,
    mut request: HttpRequest,
    queue: usize,
    auth: AuthConfig,
    ctx: SessionCtx,
) -> Result<()> {
    stream.set_nodelay(true)?;
    let identity = match auth.authenticate(&request.headers) {
        Ok(identity) => identity,
        Err(error) => {
            return write_json(&mut stream, 401, &json!({"error": error.to_string()})).await;
        }
    };
    if let Err(error) = identity.apply(&mut request.headers) {
        return write_json(&mut stream, 403, &json!({"error": error.to_string()})).await;
    }
    let response = match build_upgrade_response(&request.method, &request.version, &request.headers)
    {
        Ok(response) => response,
        Err(error) => {
            return write_json(&mut stream, 400, &json!({"error": error.to_string()})).await;
        }
    };
    stream.write_all(response.as_bytes()).await?;
    stream.flush().await?;
    let (reader, writer) = stream.into_split();
    let (sender, receiver) = mpsc::channel(queue.max(1));
    let mut writer_task = tokio::spawn(write_frames(writer, receiver));
    let result = run_session(reader, sender, request, ctx).await;
    if tokio::time::timeout(Duration::from_secs(1), &mut writer_task)
        .await
        .is_err()
    {
        writer_task.abort();
        let _ = writer_task.await;
    }
    result
}

async fn write_frames(
    mut writer: OwnedWriteHalf,
    mut receiver: mpsc::Receiver<Frame>,
) -> Result<()> {
    while let Some(frame) = receiver.recv().await {
        write_frame(&mut writer, &frame).await?;
    }
    Ok(())
}

async fn run_session(
    reader: OwnedReadHalf,
    sender: mpsc::Sender<Frame>,
    request: HttpRequest,
    ctx: SessionCtx,
) -> Result<()> {
    match session_loop(reader, &sender, request, ctx).await {
        Ok(frame) => {
            tokio::time::timeout(Duration::from_secs(1), sender.send(frame))
                .await
                .context("timed out sending WebSocket Close")?
                .map_err(|_| anyhow::anyhow!("WebSocket writer closed"))?;
            Ok(())
        }
        Err(error) => match error.downcast_ref::<ProtocolViolation>() {
            Some(protocol) => {
                let _ = tokio::time::timeout(
                    Duration::from_secs(1),
                    sender.send(close_frame(protocol)),
                )
                .await;
                Ok(())
            }
            None => Err(error),
        },
    }
}

async fn session_loop(
    reader: OwnedReadHalf,
    sender: &mpsc::Sender<Frame>,
    request: HttpRequest,
    ctx: SessionCtx,
) -> Result<Frame> {
    let mut touched = HashSet::new();
    let engine = ctx.engine.clone();
    let result = session_loop_inner(reader, sender, request, ctx, &mut touched).await;
    let mut failures = Vec::new();
    for identity in touched {
        let engine = engine.clone();
        match tokio::task::spawn_blocking(move || engine.complete_disconnect(identity)).await {
            Ok(Ok(_)) => {}
            Ok(Err(error)) => failures.push(format!("{error:#}")),
            Err(error) => failures.push(format!("disconnect cleanup task failed: {error}")),
        }
    }
    match (result, failures.is_empty()) {
        (Ok(frame), true) => Ok(frame),
        (Ok(_), false) => Err(anyhow::anyhow!(failures.join("; "))),
        (Err(error), true) => Err(error),
        (Err(error), false) => Err(anyhow::anyhow!(
            "{error:#}; disconnect cleanup failed: {}",
            failures.join("; ")
        )),
    }
}

async fn session_loop_inner(
    mut reader: OwnedReadHalf,
    sender: &mpsc::Sender<Frame>,
    request: HttpRequest,
    ctx: SessionCtx,
    touched: &mut HashSet<Option<RunIdentity>>,
) -> Result<Frame> {
    let SessionCtx {
        engine,
        default_cache_tier,
        tokenizer,
        dialect,
    } = ctx;
    let mut active_gens = VecDeque::new();
    let mut fragmented = None::<IncomingMessage>;
    let mut prewarm = None::<ActivePrewarm>;
    let mut realtime = RealtimeState::new();
    let mut last_activity = Instant::now();
    let mut ping_sent = false;
    let mut ping_timer = tokio::time::interval(Duration::from_secs(5));
    ping_timer.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

    if dialect == WsDialect::Realtime {
        send_json_async(
            sender,
            json!({
                "type": "session.created",
                "session": realtime.session_json()
            }),
        )
        .await?;
    }

    let context = SessionContext {
        headers: &request.headers,
        engine: &engine,
        sender,
        default_cache_tier,
        tokenizer: &tokenizer,
        dialect,
    };
    loop {
        let incoming = read_frame(&mut reader);
        tokio::pin!(incoming);
        let (frame, permit) = loop {
            tokio::select! {
                _ = sender.closed() => return Err(anyhow::anyhow!("closed WebSocket client")),
                frame = &mut incoming => break frame?,
                result = when_writable(sender, async { prewarm.as_mut().unwrap().events.recv().await }), if prewarm.is_some() => {
                    let active = prewarm.take().expect("active prewarm");
                    if let Some(result) = result? {
                        let mut value = match result {
                            Ok(report) => json!({
                                "type": "warm",
                                "request_id": active.request_id.as_str(),
                                "matched_tokens": report.matched_tokens,
                                "prefilled_tokens": report.prefilled_tokens
                            }),
                            Err(error) => json!({
                                "type": "error",
                                "request_id": active.request_id.as_str(),
                                "message": error.to_string(),
                                "retryable": false
                            }),
                        };
                        if active.no_store {
                            value["cache_control"] = Value::String("no-store".into());
                        }
                        send_json_async(sender, value).await?;
                    }
                }
                next = when_writable(sender, next_active_event(&mut active_gens)), if !active_gens.is_empty() => {
                    if let Some((mut active, Some(event))) = next? {
                        let done = terminal_event(&event);
                        if dialect == WsDialect::Realtime
                            && let TokenEvent::Token { text, .. } = &*event
                        {
                            push_sensitive(&mut active.accumulated_text, text);
                        }
                        emit_generation_event(
                            sender, dialect, &active.request_id, &active.cancellation,
                            active.no_store, event, &active.accumulated_text,
                        ).await?;
                        if !done {
                            active_gens.push_back(active);
                        }
                    }
                }
                _ = ping_timer.tick() => {
                    let idle = last_activity.elapsed();
                    if idle >= PONG_IDLE_TIMEOUT {
                        return Ok(Frame::new(Opcode::Close, 1001u16.to_be_bytes().to_vec()));
                    }
                    if idle >= PING_IDLE_INTERVAL && !ping_sent {
                        ping_sent = true;
                        send_frame_async(sender, Frame::new(Opcode::Ping, Vec::new())).await?;
                    }
                }
            }
        };
        last_activity = Instant::now();
        ping_sent = false;
        if frame.opcode.control() {
            match frame.opcode {
                Opcode::Close => {
                    validate_close(&frame.payload)?;
                    return Ok(Frame::new(Opcode::Close, frame.payload));
                }
                Opcode::Ping => {
                    send_frame_async(sender, Frame::new(Opcode::Pong, frame.payload)).await?;
                }
                Opcode::Pong => {}
                _ => unreachable!(),
            }
            continue;
        }
        let message = if frame.opcode == Opcode::Continuation {
            let Some(mut message) = fragmented.take() else {
                return Err(violation(1002, "unexpected WebSocket continuation"));
            };
            message.append(&frame.payload)?;
            drop(frame.payload);
            drop(permit);
            message
        } else {
            if fragmented.is_some() {
                return Err(violation(1002, "nested WebSocket fragments"));
            }
            IncomingMessage {
                opcode: frame.opcode,
                payload: frame.payload,
                permit,
            }
        };
        if !frame.fin {
            fragmented = Some(message);
            continue;
        }
        if message.opcode != Opcode::Text {
            return Err(violation(1002, "WebSocket JSON must use text frames"));
        }
        if std::str::from_utf8(&message.payload).is_err() {
            return Err(violation(1007, "WebSocket text frame is not valid UTF-8"));
        }
        let value = ScrubJson::parse(&message.payload)
            .map_err(|_| violation(1002, "invalid WebSocket JSON"))?;
        drop(message);
        let handled = handle_client_json(
            value,
            &context,
            &mut active_gens,
            &mut prewarm,
            &mut realtime,
            touched,
        )
        .await;
        match handled {
            Ok(Some(frame)) => return Ok(frame),
            Ok(None) => {}
            Err(error) => {
                send_json_async(
                    sender,
                    json!({
                        "type": "error",
                        "message": error.to_string(),
                        "retryable": error.is::<QueueFull>()
                    }),
                )
                .await?;
            }
        }
    }
}

fn terminal_event(event: &TokenEvent) -> bool {
    matches!(event, TokenEvent::Done { .. } | TokenEvent::Error { .. })
}

async fn when_writable<T>(
    sender: &mpsc::Sender<Frame>,
    receive: impl Future<Output = T>,
) -> Result<T> {
    if sender.capacity() == 0 || sender.is_closed() {
        drop(
            sender
                .reserve()
                .await
                .map_err(|_| anyhow::anyhow!("closed WebSocket client"))?,
        );
    }
    Ok(receive.await)
}

async fn next_active_event(
    active_gens: &mut VecDeque<ActiveGeneration>,
) -> Option<(ActiveGeneration, Option<Zeroizing<TokenEvent>>)> {
    loop {
        let (active, event) = std::future::poll_fn(|cx| {
            for (index, active) in active_gens.iter_mut().enumerate() {
                if let std::task::Poll::Ready(event) = active.events.poll_recv(cx) {
                    let active = active_gens.remove(index).expect("polled generation exists");
                    return std::task::Poll::Ready(Some((active, event)));
                }
            }
            if active_gens.is_empty() {
                std::task::Poll::Ready(None)
            } else {
                std::task::Poll::Pending
            }
        })
        .await?;
        if !active.cancellation.is_cancelled() || event.as_deref().is_none_or(terminal_event) {
            return Some((active, event));
        }
        active_gens.push_back(active);
    }
}

async fn emit_generation_event(
    sender: &mpsc::Sender<Frame>,
    dialect: WsDialect,
    request_id: &str,
    cancellation: &CancellationToken,
    no_store: bool,
    event: Zeroizing<TokenEvent>,
    accumulated_text: &str,
) -> Result<()> {
    if dialect == WsDialect::Realtime {
        let payload = match &*event {
            TokenEvent::Token { text, .. } => json!({
                "type": "response.output_text.delta",
                "response_id": request_id,
                "delta": text
            }),
            TokenEvent::ReasoningToken { text, .. } => json!({
                "type": "response.reasoning_text.delta",
                "response_id": request_id,
                "delta": text
            }),
            TokenEvent::ToolCallDelta {
                call_id,
                arguments_delta,
            } => json!({
                "type": "response.function_call_arguments.delta",
                "response_id": request_id,
                "call_id": call_id,
                "delta": arguments_delta
            }),
            TokenEvent::Done {
                finish_reason,
                usage,
                cached_tokens,
                ..
            } => json!({
                "type": "response.done",
                "response": {
                    "id": request_id,
                    "status": if cancellation.is_cancelled() { "cancelled" } else { "completed" },
                    "finish_reason": finish_reason,
                    "output": [{
                        "type": "message",
                        "role": "assistant",
                        "content": [{
                            "type": "text",
                            "text": accumulated_text
                        }]
                    }],
                    "usage": {
                        "input_tokens": usage.prompt_tokens,
                        "input_tokens_details": {"cached_tokens": cached_tokens},
                        "output_tokens": usage.completion_tokens,
                        "output_tokens_details": {"reasoning_tokens": usage.reasoning_tokens},
                        "total_tokens": usage.total_tokens
                    }
                }
            }),
            TokenEvent::Error { message, retryable } => json!({
                "type": "error",
                "response_id": request_id,
                "message": message,
                "retryable": retryable
            }),
        };
        return send_json_async(sender, payload).await;
    }
    let done = terminal_event(&event);
    let mut value = serde_json::to_value(&*event)?;
    value["request_id"] = Value::String(request_id.to_string());
    if no_store {
        value["cache_control"] = Value::String("no-store".into());
    }
    if done {
        value["cancelled"] = Value::Bool(cancellation.is_cancelled());
    }
    send_json_async(sender, value).await
}

async fn finalize_request(
    request_id: &str,
    body: Value,
    headers: &[(String, String)],
    default_cache_tier: CacheTier,
    tokenizer: &Arc<Tokenizer>,
) -> Result<(RequestSpec, bool)> {
    let body = ScrubJson::new(apply_request_policy(body, headers, default_cache_tier)?);
    let (tier, no_store) = crate::engine::parse_cache_mode(headers, Some(&body))?;
    let private = tier != CacheTier::Standard || no_store;
    let permit = tokenizer.request_permit(&body, private).await?;
    let tokenizer = Arc::clone(tokenizer);
    let request_id = Zeroizing::new(request_id.to_owned());
    let request = HttpRequest {
        method: String::new(),
        path: String::new(),
        version: String::new(),
        headers: headers.to_vec(),
        body: Vec::new(),
    };
    let mut prepared = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        chat_request_from_owned_json_with_tokenizer(
            &request_id,
            body.into_inner(),
            &request.headers,
            &tokenizer,
        )
        .map(Zeroizing::new)
    })
    .await??;
    let no_store = prepared.run_identity.no_store;
    let request = std::mem::replace(&mut *prepared, RequestSpec::new("", Vec::new()));
    Ok((request, no_store))
}

fn cancellation_id(value: &Value, dialect: WsDialect) -> Result<Option<&str>> {
    let id = match dialect {
        WsDialect::Native => value.get("request_id"),
        WsDialect::Realtime => value.get("response_id").or_else(|| value.get("request_id")),
    };
    id.map(|id| {
        id.as_str()
            .context("cancellation identifier must be a string")
    })
    .transpose()
}

async fn handle_client_json(
    mut value: ScrubJson,
    context: &SessionContext<'_>,
    active_gens: &mut VecDeque<ActiveGeneration>,
    prewarm: &mut Option<ActivePrewarm>,
    realtime: &mut RealtimeState,
    touched: &mut HashSet<Option<RunIdentity>>,
) -> Result<Option<Frame>> {
    let SessionContext {
        headers,
        engine,
        sender,
        default_cache_tier,
        tokenizer,
        dialect,
    } = context;
    let default_cache_tier = *default_cache_tier;
    let kind = value
        .get("type")
        .and_then(Value::as_str)
        .unwrap_or("commit")
        .to_string();
    match kind.as_str() {
        "session.update" => {
            if let Some(session) = value.get("session").and_then(Value::as_object) {
                if let Some(instructions) = session.get("instructions").and_then(Value::as_str) {
                    realtime.instructions.zeroize();
                    realtime.instructions = Zeroizing::new(instructions.to_string());
                }
                if let Some(voice) = session.get("voice").and_then(Value::as_str) {
                    realtime.voice = voice.to_string();
                }
                if let Some(model) = session.get("model").and_then(Value::as_str) {
                    realtime.model = model.to_string();
                }
                if let Some(temp) = session.get("temperature").and_then(Value::as_f64) {
                    realtime.temperature = Some(temp);
                }
                if let Some(max_tok) = session
                    .get("max_output_tokens")
                    .or_else(|| session.get("max_response_output_tokens"))
                    .and_then(Value::as_u64)
                {
                    realtime.max_output_tokens = Some(max_tok);
                }
            }
            send_json_async(
                sender,
                json!({
                    "type": "session.updated",
                    "session": realtime.session_json()
                }),
            )
            .await?;
        }
        "input_buffer.append" | "input_text_buffer.append" | "input_audio_buffer.append" => {
            if let Some(text) = value
                .get("text")
                .or_else(|| value.get("delta"))
                .and_then(Value::as_str)
            {
                push_sensitive(&mut realtime.input_buffer, text);
            }
        }
        "input_buffer.set" | "input_text_buffer.set" => {
            realtime.input_buffer.zeroize();
            realtime.input_buffer.clear();
            if let Some(text) = value
                .get("text")
                .or_else(|| value.get("delta"))
                .and_then(Value::as_str)
            {
                push_sensitive(&mut realtime.input_buffer, text);
            }
            send_json_async(sender, json!({"type": "input_buffer.ack"})).await?;
        }
        "input_buffer.clear" | "input_text_buffer.clear" | "input_audio_buffer.clear" => {
            realtime.input_buffer.zeroize();
            realtime.input_buffer.clear();
            send_json_async(sender, json!({"type": "input_buffer.cleared"})).await?;
        }
        "input_buffer.commit" | "input_text_buffer.commit" | "input_audio_buffer.commit" => {
            if let Some(text) = value.get("text").and_then(Value::as_str) {
                realtime.input_buffer.zeroize();
                realtime.input_buffer.clear();
                push_sensitive(&mut realtime.input_buffer, text);
            }
            send_json_async(sender, json!({"type": "input_buffer.committed"})).await?;
        }
        "response.create" => {
            let response_cfg = value
                .as_object_mut()
                .and_then(|obj| obj.remove("response"))
                .unwrap_or_else(|| json!({}));
            let response_cfg = ScrubJson::new(response_cfg);
            let request_id = response_cfg
                .get("id")
                .or_else(|| value.get("response_id"))
                .and_then(Value::as_str)
                .map(str::to_string)
                .unwrap_or_else(next_request_id);
            ensure_available_id(&request_id, active_gens, prewarm)?;
            let mut body = response_cfg;
            realtime.set_messages(&mut body);
            if let Some(object) = body.as_object_mut() {
                if let Some(temp) = realtime.temperature {
                    object.entry("temperature").or_insert(json!(temp));
                }
                if let Some(max_tok) = realtime.max_output_tokens {
                    object.entry("max_tokens").or_insert(json!(max_tok));
                }
                if let Some(max_out) = object.get("max_output_tokens").cloned() {
                    object.entry("max_tokens").or_insert(max_out);
                }
                copy_identity_fields(&value, object)?;
            }
            let (request, no_store) = finalize_request(
                &request_id,
                body.into_inner(),
                headers,
                default_cache_tier,
                tokenizer,
            )
            .await?;
            let identity =
                (request.cache_tier != CacheTier::TrueZdr).then(|| request.run_identity.clone());
            let cancellation = CancellationToken::new();
            let events = engine.submit_transport(Zeroizing::new(request), cancellation.clone())?;
            touched.insert(identity);
            active_gens.push_back(ActiveGeneration {
                request_id: request_id.clone(),
                cancellation,
                events,
                no_store,
                accumulated_text: Zeroizing::new(String::new()),
            });
            send_json_async(
                sender,
                json!({
                    "type": "response.created",
                    "response": {
                        "id": request_id,
                        "status": "in_progress"
                    }
                }),
            )
            .await?;
        }
        "response.cancel" => {
            let target = cancellation_id(&value, WsDialect::Realtime)?;
            let cancelled_id = match target {
                Some(id) => active_gens.iter().find(|g| g.request_id == id).map(|g| {
                    g.cancellation.cancel();
                    id.to_string()
                }),
                None => active_gens.front().map(|g| {
                    g.cancellation.cancel();
                    g.request_id.clone()
                }),
            };
            if let Some(id) = cancelled_id {
                send_json_async(
                    sender,
                    json!({"type": "response.cancelled", "response_id": id}),
                )
                .await?;
            } else {
                send_json_async(
                    sender,
                    json!({
                        "type": "error",
                        "message": "unknown active response",
                        "retryable": false
                    }),
                )
                .await?;
            }
        }
        "draft" | "prefill" => {
            ensure!(prewarm.is_none(), "a prewarm is already active");
            let text = value
                .as_object_mut()
                .and_then(|obj| obj.remove("text"))
                .unwrap_or(Value::Null);
            let text = ScrubJson::new(text);
            let request_id = value
                .get("request_id")
                .and_then(Value::as_str)
                .map(str::to_string)
                .unwrap_or_else(next_request_id);
            ensure_available_id(&request_id, active_gens, prewarm)?;
            let mut body = std::mem::replace(&mut *value, Value::Null);
            if let Some(object) = body.as_object_mut() {
                object.remove("type");
                object.remove("request_id");
                object.insert(
                    "messages".into(),
                    json!([{"role": "user", "content": text.as_str().unwrap_or_default()}]),
                );
                object.entry("max_tokens").or_insert(json!(1));
            }
            let (request, no_store) =
                finalize_request(&request_id, body, headers, default_cache_tier, tokenizer).await?;
            let identity =
                (request.cache_tier != CacheTier::TrueZdr).then(|| request.run_identity.clone());
            let cancellation = CancellationToken::new();
            let events = engine.prewarm_with_cancel(request, cancellation.clone())?;
            touched.insert(identity);
            *prewarm = Some(ActivePrewarm {
                request_id: Zeroizing::new(request_id),
                cancellation,
                events,
                no_store,
            });
        }
        "commit" => {
            let request_id = value
                .get("request_id")
                .and_then(Value::as_str)
                .map(str::to_string)
                .unwrap_or_else(next_request_id);
            ensure_available_id(&request_id, active_gens, prewarm)?;
            let body =
                if let Some(inner) = value.as_object_mut().and_then(|obj| obj.remove("request")) {
                    let mut inner = ScrubJson::new(inner);
                    if let Some(object) = inner.as_object_mut() {
                        copy_identity_fields(&value, object)?;
                    }
                    inner.into_inner()
                } else {
                    let mut body = std::mem::replace(&mut *value, Value::Null);
                    if let Some(object) = body.as_object_mut() {
                        object.remove("type");
                        object.remove("request_id");
                    }
                    body
                };
            let (request, no_store) =
                finalize_request(&request_id, body, headers, default_cache_tier, tokenizer).await?;
            let identity =
                (request.cache_tier != CacheTier::TrueZdr).then(|| request.run_identity.clone());
            let cancellation = CancellationToken::new();
            let events = engine.submit_transport(Zeroizing::new(request), cancellation.clone())?;
            touched.insert(identity);
            active_gens.push_back(ActiveGeneration {
                request_id: request_id.clone(),
                cancellation,
                events,
                no_store,
                accumulated_text: Zeroizing::new(String::new()),
            });
            let mut started = if *dialect == WsDialect::Realtime {
                json!({
                    "type": "response.created",
                    "response": {"id": request_id, "status": "in_progress"}
                })
            } else {
                json!({"type": "started", "request_id": request_id})
            };
            if no_store {
                started["cache_control"] = Value::String("no-store".into());
            }
            send_json_async(sender, started).await?;
        }
        "cancel" => {
            let request_id = cancellation_id(&value, WsDialect::Native)?;
            if let Some(active) = active_gens
                .iter()
                .find(|g| Some(g.request_id.as_str()) == request_id)
            {
                active.cancellation.cancel();
                send_json_async(
                    sender,
                    json!({"type": "cancelled", "request_id": request_id}),
                )
                .await?;
            } else if cancel_prewarm(prewarm, request_id) {
                let mut ack = json!({"type": "cancelled"});
                if let Some(id) = request_id {
                    ack["request_id"] = Value::String(id.into());
                }
                send_json_async(sender, ack).await?;
            } else {
                send_json_async(
                    sender,
                    json!({
                        "type": "error",
                        "request_id": request_id.unwrap_or(""),
                        "message": "unknown active request",
                        "retryable": false
                    }),
                )
                .await?;
            }
        }
        "delete" | "delete_run" => {
            ensure!(
                active_gens.is_empty(),
                "cannot delete during an active generation"
            );
            ensure!(prewarm.is_none(), "cannot delete during prewarm");
            let body = ScrubJson::new(
                value
                    .as_object_mut()
                    .and_then(|obj| obj.remove("request"))
                    .unwrap_or_else(|| std::mem::replace(&mut *value, Value::Null)),
            );
            let run_id = body
                .get("run_id")
                .and_then(Value::as_str)
                .context("delete requires run_id")?;
            let mut http = HttpRequest {
                method: "DELETE".into(),
                path: format!("/v1/cache/runs/{}", percent_encode(run_id)),
                version: "HTTP/1.1".into(),
                headers: headers.to_vec(),
                body: serde_json::to_vec(&*body)?,
            };
            let identity = request_run_identity(&http)?;
            touched.insert(Some(identity));
            let del_engine = (*engine).clone();
            let response = tokio::task::spawn_blocking(move || delete_run(&del_engine, &mut http))
                .await
                .map_err(|error| anyhow::anyhow!("delete task failed: {error}"))??;
            let mut event = json!({"type": "deleted"});
            if let Value::Object(fields) = response {
                for (key, value) in fields {
                    event[key] = value;
                }
            }
            send_json_async(sender, event).await?;
        }
        "close" => {
            return Ok(Some(Frame::new(Opcode::Close, Vec::new())));
        }
        _ => {
            send_json_async(
                sender,
                json!({
                    "type": "error",
                    "message": "unknown WebSocket message type",
                    "retryable": false
                }),
            )
            .await?;
        }
    }
    Ok(None)
}

fn copy_identity_fields(source: &Value, target: &mut serde_json::Map<String, Value>) -> Result<()> {
    let mut policy = CacheDirectives::parse(&[], Some(source))?;
    policy.merge_fields(target)?;
    policy.apply(target, None);
    for key in [
        "tenant_id",
        "run_id",
        "conversation_id",
        "deletion_generation_ticket",
        "expected_run_sequence",
        "priority",
    ] {
        if !target.contains_key(key)
            && let Some(policy) = source.get(key)
        {
            target.insert(key.into(), policy.clone());
        }
    }
    Ok(())
}

fn next_request_id() -> String {
    format!("ws-{}", NEXT_REQUEST_ID.fetch_add(1, Ordering::Relaxed))
}

async fn send_json_async(sender: &mpsc::Sender<Frame>, value: Value) -> Result<()> {
    let value = ScrubJson::new(value);
    let frame = Frame::new(Opcode::Text, json_bytes(&value)?);
    drop(value);
    send_frame_async(sender, frame).await
}

async fn send_frame_async(sender: &mpsc::Sender<Frame>, frame: Frame) -> Result<()> {
    tokio::time::timeout(FRAME_SEND_TIMEOUT, sender.send(frame))
        .await
        .map_err(|_| anyhow::anyhow!("timed out sending WebSocket frame"))?
        .map_err(|_| anyhow::anyhow!("closed WebSocket client"))
}

fn percent_encode(value: &str) -> String {
    let mut encoded = String::with_capacity(value.len());
    for byte in value.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'~') {
            encoded.push(byte as char);
        } else {
            encoded.push('%');
            encoded.push(
                char::from_digit(u32::from(byte >> 4), 16)
                    .unwrap_or('0')
                    .to_ascii_uppercase(),
            );
            encoded.push(
                char::from_digit(u32::from(byte & 0x0f), 16)
                    .unwrap_or('0')
                    .to_ascii_uppercase(),
            );
        }
    }
    encoded
}

async fn read_frame<R>(reader: &mut R) -> Result<(Frame, OwnedSemaphorePermit)>
where
    R: AsyncRead + Unpin,
{
    let mut header = [0u8; 2];
    reader.read_exact(&mut header).await?;
    if header[0] & 0x70 != 0 {
        return Err(violation(1002, "WebSocket RSV bits must be zero"));
    }
    let fin = header[0] & 0x80 != 0;
    let opcode = Opcode::from_u8(header[0] & 0x0f)?;
    let masked = header[1] & 0x80 != 0;
    if !masked {
        return Err(violation(1002, "client WebSocket frames must be masked"));
    }
    let mut length = usize::from(header[1] & 0x7f);
    if length == 126 {
        let extended = usize::from(reader.read_u16().await?);
        if extended < 126 {
            return Err(violation(1002, "nonminimal WebSocket payload length"));
        }
        length = extended;
    } else if length == 127 {
        let extended = reader.read_u64().await?;
        if extended & (1u64 << 63) != 0 {
            return Err(violation(1002, "invalid WebSocket payload length"));
        }
        if extended > MAX_FRAME_BYTES as u64 {
            return Err(violation(1009, "WebSocket frame too large"));
        }
        if extended < 65_536 {
            return Err(violation(1002, "nonminimal WebSocket payload length"));
        }
        length = extended as usize;
    }
    if length > MAX_FRAME_BYTES {
        return Err(violation(1009, "WebSocket frame too large"));
    }
    if opcode.control() && (!fin || length > 125) {
        return Err(violation(1002, "invalid WebSocket control frame"));
    }
    let units = length.div_ceil(1024).max(1) as u32;
    let unavailable = || violation(1013, "server WebSocket memory budget unavailable");
    let permit = if opcode.control() || opcode == Opcode::Continuation {
        frame_budget()
            .try_acquire_many_owned(units)
            .map_err(|_| unavailable())?
    } else {
        frame_budget()
            .acquire_many_owned(units)
            .await
            .map_err(|_| unavailable())?
    };
    let mut mask = [0u8; 4];
    reader.read_exact(&mut mask).await?;
    let mut payload = Zeroizing::new(vec![0u8; length]);
    reader.read_exact(&mut payload).await?;
    for (index, byte) in payload.iter_mut().enumerate() {
        *byte ^= mask[index % 4];
    }
    Ok((
        Frame {
            fin,
            opcode,
            payload,
        },
        permit,
    ))
}

fn validate_close(payload: &[u8]) -> Result<()> {
    if payload.is_empty() {
        return Ok(());
    }
    if payload.len() == 1 {
        return Err(violation(1002, "WebSocket Close frame missing status code"));
    }
    let code = u16::from_be_bytes([payload[0], payload[1]]);
    if !valid_close_code(code) {
        return Err(violation(1002, "invalid WebSocket Close status code"));
    }
    if std::str::from_utf8(&payload[2..]).is_err() {
        return Err(violation(1007, "WebSocket Close reason is not valid UTF-8"));
    }
    Ok(())
}

const fn valid_close_code(code: u16) -> bool {
    matches!(code, 1000..=1003 | 1007..=1014 | 3000..=4999)
}

async fn write_frame<W>(writer: &mut W, frame: &Frame) -> Result<()>
where
    W: AsyncWrite + Unpin,
{
    let mut packet = Zeroizing::new(Vec::with_capacity(10 + frame.payload.len()));
    packet.push(0x80 | frame.opcode.as_u8());
    if frame.payload.len() < 126 {
        packet.push(frame.payload.len() as u8);
    } else if frame.payload.len() <= u16::MAX as usize {
        packet.push(126);
        packet.extend_from_slice(&(frame.payload.len() as u16).to_be_bytes());
    } else {
        packet.push(127);
        packet.extend_from_slice(&(frame.payload.len() as u64).to_be_bytes());
    }
    packet.extend_from_slice(&frame.payload);
    writer.write_all(&packet).await?;
    writer.flush().await?;
    Ok(())
}

fn sha1(input: &[u8]) -> [u8; 20] {
    let bit_length = (input.len() as u64).wrapping_mul(8);
    let mut bytes = input.to_vec();
    bytes.push(0x80);
    while bytes.len() % 64 != 56 {
        bytes.push(0);
    }
    bytes.extend_from_slice(&bit_length.to_be_bytes());
    let mut state = [
        0x6745_2301u32,
        0xefcd_ab89,
        0x98ba_dcfe,
        0x1032_5476,
        0xc3d2_e1f0,
    ];
    for chunk in bytes.as_chunks::<64>().0 {
        let mut words = [0u32; 80];
        for (index, word) in words.iter_mut().take(16).enumerate() {
            *word = u32::from_be_bytes(
                chunk[index * 4..index * 4 + 4]
                    .try_into()
                    .expect("four-byte word"),
            );
        }
        for index in 16..80 {
            words[index] =
                (words[index - 3] ^ words[index - 8] ^ words[index - 14] ^ words[index - 16])
                    .rotate_left(1);
        }
        let [mut a, mut b, mut c, mut d, mut e] = state;
        for (index, word) in words.iter().enumerate() {
            let (function, constant) = match index {
                0..=19 => ((b & c) | ((!b) & d), 0x5a82_7999),
                20..=39 => (b ^ c ^ d, 0x6ed9_eba1),
                40..=59 => ((b & c) | (b & d) | (c & d), 0x8f1b_bcdc),
                _ => (b ^ c ^ d, 0xca62_c1d6),
            };
            let next = a
                .rotate_left(5)
                .wrapping_add(function)
                .wrapping_add(e)
                .wrapping_add(constant)
                .wrapping_add(*word);
            e = d;
            d = c;
            c = b.rotate_left(30);
            b = a;
            a = next;
        }
        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
    }
    let mut output = [0u8; 20];
    for (index, word) in state.iter().enumerate() {
        output[index * 4..index * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    output
}
