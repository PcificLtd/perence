use crate::fixtures::{
    guard_response_schema, system_prompt_for, tool_definitions_for, FixtureBank, FlowKind,
};
use crate::persona::{build_ask_followup, build_seller_reply, generate_typing_plan, TypingStep};
use crate::timeline::{CancelSpec, ReasoningEffort, ScheduledSession, SessionTimeline};
use crate::tools::{ToolCallLogEntry, ToolServer, ToolServerConfig};
use anyhow::{anyhow, bail, Context, Result};
use bytes::Bytes;
use futures_util::{SinkExt, StreamExt};
use http_body_util::{BodyExt, Full};
use hyper::client::conn::http1;
use hyper::{Method, Request, Uri};
use hyper_util::rt::TokioIo;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::net::TcpStream;
use tokio::sync::Semaphore;
use tokio::time::timeout;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::tungstenite::{Error as WsError, Message};
use tokio_tungstenite::{MaybeTlsStream, WebSocketStream};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TransportMode {
    Auto,
    WsOnly,
    HttpOnly,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunnerConfig {
    pub base_url: String,
    pub model: String,
    pub transport: TransportMode,
    pub time_scale: f64,
    pub request_timeout_secs: u64,
    pub post_cancel_observe_ms: u64,
    pub web_search_sleep_scale: f64,
}

impl RunnerConfig {
    pub fn new(base_url: String, model: String) -> Self {
        Self {
            base_url,
            model,
            transport: TransportMode::Auto,
            time_scale: 1.0,
            request_timeout_secs: 180,
            post_cancel_observe_ms: 150,
            web_search_sleep_scale: 1.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RequestStatus {
    Completed,
    Cancelled,
    HttpError,
    Timeout,
    TransportError,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ObservedToolCall {
    pub tool_name: String,
    pub arguments: Value,
    pub schema_valid: bool,
    pub validation_errors: Vec<String>,
    pub simulated_latency_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum ScenarioEvent {
    RunStarted {
        seed: u64,
        repeat_index: usize,
        profile_name: String,
        is_headline: bool,
        reasoning_effort: ReasoningEffort,
        transport_mode: TransportMode,
        started_unix_ms: u64,
    },
    SessionStarted {
        session_id: String,
        flow: FlowKind,
        case_id: String,
        scheduled_ms: u64,
        actual_ms: u64,
    },
    TypingProgress {
        session_id: String,
        turn_index: usize,
        transport: String,
        step_count: usize,
        backspace_count: usize,
        pause_count: usize,
        typing_duration_ms: u64,
        ts_ms: u64,
    },
    RequestSent {
        request_id: String,
        session_id: String,
        turn_index: usize,
        flow: FlowKind,
        case_id: String,
        transport: String,
        reasoning_effort: ReasoningEffort,
        prompt_chars: usize,
        image_count: usize,
        queue_wait_ms: f64,
        ts_ms: u64,
    },
    CancelRequested {
        request_id: String,
        session_id: String,
        ts_ms: u64,
    },
    CancelCompleted {
        request_id: String,
        session_id: String,
        ts_ms: u64,
        stop_latency_ms: f64,
        leaked_tokens_after_cancel: usize,
    },
    RequestCompleted {
        request_id: String,
        session_id: String,
        turn_index: usize,
        flow: FlowKind,
        case_id: String,
        transport: String,
        status: RequestStatus,
        ts_ms: u64,
        queue_wait_ms: f64,
        ttft_ms: Option<f64>,
        ttft_after_thinking_ms: Option<f64>,
        e2e_ms: f64,
        output_tokens: usize,
        thinking_tokens: usize,
        itl_ms_samples: Vec<f64>,
        visible_text: String,
        tool_calls: Vec<ObservedToolCall>,
        error_message: Option<String>,
    },
    SessionCompleted {
        session_id: String,
        flow: FlowKind,
        case_id: String,
        status: RequestStatus,
        ts_ms: u64,
        turns_completed: usize,
        corrupted_by_other_cancel: bool,
    },
    RunCompleted {
        repeat_index: usize,
        ts_ms: u64,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunOutput {
    pub repeat_index: usize,
    pub transport_used: String,
    pub events: Vec<ScenarioEvent>,
    pub tool_call_log: Vec<ToolCallLogEntry>,
}

struct TurnMetrics {
    status: RequestStatus,
    ttft_ms: Option<f64>,
    ttft_after_thinking_ms: Option<f64>,
    e2e_ms: f64,
    output_tokens: usize,
    thinking_tokens: usize,
    itl_ms_samples: Vec<f64>,
    visible_text: String,
    raw_tool_calls: Vec<(String, String, Value)>, // (call_id, name, parsed_args)
    error_message: Option<String>,
}

struct SessionRunCtx {
    config: RunnerConfig,
    bank: Arc<FixtureBank>,
    tools: Arc<ToolServer>,
    events: Arc<Mutex<Vec<ScenarioEvent>>>,
    run_start: Instant,
    reasoning_effort: ReasoningEffort,
    seed: u64,
    use_ws_path: Option<String>,
    concurrency_sem: Arc<Semaphore>,
    cancel_occurred: Arc<AtomicUsize>,
}

impl SessionRunCtx {
    fn now_ms(&self) -> u64 {
        self.run_start.elapsed().as_millis() as u64
    }

    fn push_event(&self, ev: ScenarioEvent) {
        self.events.lock().expect("event log lock").push(ev);
    }

    async fn scaled_sleep(&self, ms: u64) {
        let scaled = ((ms as f64) * self.config.time_scale.max(0.0)).round() as u64;
        if scaled > 0 {
            tokio::time::sleep(Duration::from_millis(scaled)).await;
        }
    }
}

fn duration_to_ms(d: Duration) -> f64 {
    (d.as_nanos() as f64) / 1_000_000.0
}

fn parse_host_port(base_url: &str) -> Result<(String, u16, String)> {
    let uri: Uri = base_url
        .parse()
        .with_context(|| format!("invalid URL '{base_url}'"))?;
    let host = uri
        .host()
        .ok_or_else(|| anyhow!("URL missing host: {base_url}"))?
        .to_string();
    let default_port = if uri.scheme_str() == Some("https") {
        443
    } else {
        80
    };
    let port = uri.port_u16().unwrap_or(default_port);
    let authority = format!("{host}:{port}");
    Ok((host, port, authority))
}

fn ws_url_for(base_url: &str, path: &str, model: &str) -> String {
    let ws_base = if let Some(rest) = base_url.strip_prefix("https://") {
        format!("wss://{rest}")
    } else if let Some(rest) = base_url.strip_prefix("http://") {
        format!("ws://{rest}")
    } else {
        base_url.to_string()
    };
    format!("{}{}?model={}", ws_base.trim_end_matches('/'), path, model)
}

async fn probe_ws_endpoint(base_url: &str, model: &str) -> Result<Option<String>> {
    for path in ["/v1/realtime", "/v1/ws"] {
        let url = ws_url_for(base_url, path, model);
        let req = url
            .as_str()
            .into_client_request()
            .with_context(|| format!("invalid WS URL '{url}'"))?;
        match timeout(Duration::from_secs(3), tokio_tungstenite::connect_async(req)).await {
            Ok(Ok((mut ws, _))) => {
                let _ = ws.close(None).await;
                return Ok(Some(path.to_string()));
            }
            Ok(Err(WsError::Http(resp))) => {
                let code = resp.status().as_u16();
                if matches!(code, 404 | 405 | 426 | 501) {
                    continue;
                }
                bail!("WebSocket probe returned non-fallback HTTP {code} on {path}");
            }
            Ok(Err(e)) => {
                bail!("WebSocket transport error on {path}: {e}");
            }
            Err(_) => {
                bail!("WebSocket probe timed out on {path}");
            }
        }
    }
    Ok(None)
}

struct ThinkState {
    in_think: bool,
    pending: String,
}

impl ThinkState {
    fn new() -> Self {
        Self {
            in_think: false,
            pending: String::new(),
        }
    }

    /// Splits inline `<think>...</think>` out of `delta` returning `(thinking_piece, visible_piece)`.
    fn push(&mut self, delta: &str) -> (String, String) {
        self.pending.push_str(delta);
        let mut think_out = String::new();
        let mut vis_out = String::new();

        loop {
            if self.in_think {
                if let Some(pos) = self.pending.find("</think>") {
                    think_out.push_str(&self.pending[..pos]);
                    self.pending.drain(..pos + "</think>".len());
                    self.in_think = false;
                } else {
                    // Keep last 8 bytes in case `</think>` spans chunks.
                    let keep = 8usize;
                    if self.pending.len() > keep {
                        let split = self.pending.floor_char_boundary(self.pending.len() - keep);
                        think_out.push_str(&self.pending[..split]);
                        self.pending.drain(..split);
                    }
                    break;
                }
            } else if let Some(pos) = self.pending.find("<think>") {
                vis_out.push_str(&self.pending[..pos]);
                self.pending.drain(..pos + "<think>".len());
                self.in_think = true;
            } else {
                let keep = 7usize;
                if self.pending.len() > keep {
                    let split = self.pending.floor_char_boundary(self.pending.len() - keep);
                    vis_out.push_str(&self.pending[..split]);
                    self.pending.drain(..split);
                }
                break;
            }
        }

        (think_out, vis_out)
    }

    fn flush(&mut self) -> (String, String) {
        let rem = std::mem::take(&mut self.pending);
        if self.in_think {
            (rem, String::new())
        } else {
            (String::new(), rem)
        }
    }
}

struct PartialToolAccum {
    id: String,
    name: String,
    args_buf: String,
}

struct HttpCallSpec<'a> {
    base_url: &'a str,
    model: &'a str,
    reasoning_effort: ReasoningEffort,
    messages: &'a [Value],
    tools: &'a [Value],
    guard_schema: Option<Value>,
    cancel_spec: Option<&'a CancelSpec>,
    timeout_secs: u64,
    request_id: &'a str,
    session_id: &'a str,
}

async fn execute_http_turn(ctx: &SessionRunCtx, spec: HttpCallSpec<'_>) -> TurnMetrics {
    let t_start = Instant::now();
    let (_host, _port, authority) = match parse_host_port(spec.base_url) {
        Ok(x) => x,
        Err(e) => {
            return TurnMetrics {
                status: RequestStatus::TransportError,
                ttft_ms: None,
                ttft_after_thinking_ms: None,
                e2e_ms: 0.0,
                output_tokens: 0,
                thinking_tokens: 0,
                itl_ms_samples: Vec::new(),
                visible_text: String::new(),
                raw_tool_calls: Vec::new(),
                error_message: Some(e.to_string()),
            };
        }
    };

    let mut body = json!({
        "model": spec.model,
        "messages": spec.messages,
        "reasoning_effort": spec.reasoning_effort.as_str(),
        "max_completion_tokens": 768,
        "temperature": 0.2,
        "stream": true,
        "stream_options": { "include_usage": true }
    });
    if !spec.tools.is_empty() {
        body["tools"] = Value::Array(spec.tools.to_vec());
    }
    if let Some(schema) = spec.guard_schema {
        body["response_format"] = json!({
            "type": "json_schema",
            "json_schema": {
                "name": "guard_verdict",
                "strict": true,
                "schema": schema
            }
        });
    }

    let deadline = t_start + Duration::from_secs(spec.timeout_secs);
    let stream = match timeout(Duration::from_secs(10), TcpStream::connect(&authority)).await {
        Ok(Ok(s)) => s,
        Ok(Err(e)) => {
            return TurnMetrics {
                status: RequestStatus::TransportError,
                ttft_ms: None,
                ttft_after_thinking_ms: None,
                e2e_ms: duration_to_ms(t_start.elapsed()),
                output_tokens: 0,
                thinking_tokens: 0,
                itl_ms_samples: Vec::new(),
                visible_text: String::new(),
                raw_tool_calls: Vec::new(),
                error_message: Some(format!("TCP connect failed: {e}")),
            };
        }
        Err(_) => {
            return TurnMetrics {
                status: RequestStatus::Timeout,
                ttft_ms: None,
                ttft_after_thinking_ms: None,
                e2e_ms: duration_to_ms(t_start.elapsed()),
                output_tokens: 0,
                thinking_tokens: 0,
                itl_ms_samples: Vec::new(),
                visible_text: String::new(),
                raw_tool_calls: Vec::new(),
                error_message: Some("TCP connect timeout".to_string()),
            };
        }
    };
    let _ = stream.set_nodelay(true);
    let io = TokioIo::new(stream);
    let (mut sender, conn) = match http1::handshake(io).await {
        Ok(c) => c,
        Err(e) => {
            return TurnMetrics {
                status: RequestStatus::TransportError,
                ttft_ms: None,
                ttft_after_thinking_ms: None,
                e2e_ms: duration_to_ms(t_start.elapsed()),
                output_tokens: 0,
                thinking_tokens: 0,
                itl_ms_samples: Vec::new(),
                visible_text: String::new(),
                raw_tool_calls: Vec::new(),
                error_message: Some(format!("HTTP handshake failed: {e}")),
            };
        }
    };
    tokio::spawn(async move {
        let _ = conn.await;
    });

    let req = Request::builder()
        .method(Method::POST)
        .uri("/v1/chat/completions")
        .header("host", &authority)
        .header("content-type", "application/json")
        .body(Full::new(Bytes::from(body.to_string())))
        .expect("valid HTTP request");

    let rem = deadline.saturating_duration_since(Instant::now());
    let resp = match timeout(rem, sender.send_request(req)).await {
        Ok(Ok(r)) => r,
        Ok(Err(e)) => {
            return TurnMetrics {
                status: RequestStatus::TransportError,
                ttft_ms: None,
                ttft_after_thinking_ms: None,
                e2e_ms: duration_to_ms(t_start.elapsed()),
                output_tokens: 0,
                thinking_tokens: 0,
                itl_ms_samples: Vec::new(),
                visible_text: String::new(),
                raw_tool_calls: Vec::new(),
                error_message: Some(format!("HTTP send failed: {e}")),
            };
        }
        Err(_) => {
            return TurnMetrics {
                status: RequestStatus::Timeout,
                ttft_ms: None,
                ttft_after_thinking_ms: None,
                e2e_ms: duration_to_ms(t_start.elapsed()),
                output_tokens: 0,
                thinking_tokens: 0,
                itl_ms_samples: Vec::new(),
                visible_text: String::new(),
                raw_tool_calls: Vec::new(),
                error_message: Some("HTTP response header timeout".to_string()),
            };
        }
    };

    if !resp.status().is_success() {
        let status_code = resp.status().as_u16();
        let err_bytes = resp
            .into_body()
            .collect()
            .await
            .map(|c| c.to_bytes())
            .unwrap_or_default();
        let err_str = String::from_utf8_lossy(&err_bytes);
        return TurnMetrics {
            status: RequestStatus::HttpError,
            ttft_ms: None,
            ttft_after_thinking_ms: None,
            e2e_ms: duration_to_ms(t_start.elapsed()),
            output_tokens: 0,
            thinking_tokens: 0,
            itl_ms_samples: Vec::new(),
            visible_text: String::new(),
            raw_tool_calls: Vec::new(),
            error_message: Some(format!("HTTP {status_code}: {err_str}")),
        };
    }

    let mut body_stream = resp.into_body();
    let mut line_buf = String::new();
    let mut think_state = ThinkState::new();
    let mut visible_text = String::new();
    let mut tool_accums: BTreeMap<usize, PartialToolAccum> = BTreeMap::new();
    let mut ttft_ms: Option<f64> = None;
    let mut ttft_after_thinking_ms: Option<f64> = None;
    let mut last_tok_instant: Option<Instant> = None;
    let mut itl_ms_samples = Vec::new();
    let mut thinking_tokens = 0usize;
    let mut output_tokens = 0usize;
    let mut usage_completion_tokens: Option<usize> = None;
    let mut status = RequestStatus::Completed;
    let mut error_message: Option<String> = None;

    let cancel_after_ms_at = match spec.cancel_spec {
        Some(CancelSpec::AfterMs { ms }) => Some(t_start + Duration::from_millis(*ms)),
        _ => None,
    };

    'outer: loop {
        if let Some(c_at) = cancel_after_ms_at
            && Instant::now() >= c_at
        {
            let c_req_t = Instant::now();
            ctx.cancel_occurred.fetch_add(1, Ordering::Relaxed);
            ctx.push_event(ScenarioEvent::CancelRequested {
                request_id: spec.request_id.to_string(),
                session_id: spec.session_id.to_string(),
                ts_ms: ctx.now_ms(),
            });
            drop(body_stream);
            let stop_ms = duration_to_ms(c_req_t.elapsed());
            ctx.push_event(ScenarioEvent::CancelCompleted {
                request_id: spec.request_id.to_string(),
                session_id: spec.session_id.to_string(),
                ts_ms: ctx.now_ms(),
                stop_latency_ms: stop_ms,
                leaked_tokens_after_cancel: 0,
            });
            status = RequestStatus::Cancelled;
            break;
        }

        let rem = deadline.saturating_duration_since(Instant::now());
        if rem.is_zero() {
            status = RequestStatus::Timeout;
            error_message = Some("SSE stream deadline exceeded".to_string());
            break;
        }

        let frame = match timeout(rem, body_stream.frame()).await {
            Ok(Some(Ok(f))) => f,
            Ok(Some(Err(e))) => {
                status = RequestStatus::TransportError;
                error_message = Some(format!("SSE read error: {e}"));
                break;
            }
            Ok(None) => break,
            Err(_) => {
                status = RequestStatus::Timeout;
                error_message = Some("SSE chunk timeout".to_string());
                break;
            }
        };

        let Ok(data) = frame.into_data() else {
            continue;
        };
        line_buf.push_str(&String::from_utf8_lossy(&data));

        while let Some(nl) = line_buf.find('\n') {
            let line = line_buf[..nl].trim().to_string();
            line_buf.drain(..=nl);

            if line.is_empty() || line.starts_with(':') {
                continue;
            }
            let Some(payload) = line.strip_prefix("data:") else {
                continue;
            };
            let payload = payload.trim();
            if payload == "[DONE]" {
                break 'outer;
            }
            let Ok(v) = serde_json::from_str::<Value>(payload) else {
                continue;
            };
            if let Some(u) = v
                .get("usage")
                .and_then(|u| u.get("completion_tokens"))
                .and_then(|n| n.as_u64())
            {
                usage_completion_tokens = Some(u as usize);
            }

            let Some(delta) = v
                .get("choices")
                .and_then(|c| c.as_array())
                .and_then(|a| a.first())
                .and_then(|c| c.get("delta"))
            else {
                continue;
            };

            let now = Instant::now();
            let mut got_any_tok = false;
            let mut got_answer_tok = false;

            if let Some(rc) = delta
                .get("reasoning_content")
                .or_else(|| delta.get("reasoning"))
                .and_then(|s| s.as_str())
                && !rc.is_empty()
            {
                thinking_tokens += 1;
                got_any_tok = true;
            }

            if let Some(c) = delta.get("content").and_then(|s| s.as_str())
                && !c.is_empty()
            {
                let (t_part, v_part) = think_state.push(c);
                if !t_part.is_empty() {
                    thinking_tokens += 1;
                    got_any_tok = true;
                }
                if !v_part.is_empty() {
                    visible_text.push_str(&v_part);
                    output_tokens += 1;
                    got_any_tok = true;
                    got_answer_tok = true;
                }
            }

            if let Some(tcs) = delta.get("tool_calls").and_then(|a| a.as_array()) {
                for tc in tcs {
                    let idx = tc.get("index").and_then(|i| i.as_u64()).unwrap_or(0) as usize;
                    let entry = tool_accums.entry(idx).or_insert_with(|| PartialToolAccum {
                        id: format!("call_{idx}"),
                        name: String::new(),
                        args_buf: String::new(),
                    });
                    if let Some(id) = tc.get("id").and_then(|s| s.as_str())
                        && !id.is_empty()
                    {
                        entry.id = id.to_string();
                    }
                    if let Some(func) = tc.get("function") {
                        if let Some(name) = func.get("name").and_then(|s| s.as_str())
                            && !name.is_empty()
                        {
                            entry.name.push_str(name);
                        }
                        if let Some(args) = func.get("arguments").and_then(|s| s.as_str())
                            && !args.is_empty()
                        {
                            entry.args_buf.push_str(args);
                            output_tokens += 1;
                            got_any_tok = true;
                            got_answer_tok = true;
                        }
                    }
                }
            }

            if got_any_tok {
                if ttft_ms.is_none() {
                    ttft_ms = Some(duration_to_ms(now.duration_since(t_start)));
                }
                if let Some(prev) = last_tok_instant {
                    itl_ms_samples.push(duration_to_ms(now.duration_since(prev)));
                }
                last_tok_instant = Some(now);
            }
            if got_answer_tok && ttft_after_thinking_ms.is_none() {
                ttft_after_thinking_ms = Some(duration_to_ms(now.duration_since(t_start)));
            }

            if let Some(CancelSpec::MidGeneration { after_tokens }) = spec.cancel_spec
                && (thinking_tokens + output_tokens) >= *after_tokens
            {
                let c_req_t = Instant::now();
                ctx.cancel_occurred.fetch_add(1, Ordering::Relaxed);
                ctx.push_event(ScenarioEvent::CancelRequested {
                    request_id: spec.request_id.to_string(),
                    session_id: spec.session_id.to_string(),
                    ts_ms: ctx.now_ms(),
                });
                drop(body_stream);
                let stop_ms = duration_to_ms(c_req_t.elapsed());
                ctx.push_event(ScenarioEvent::CancelCompleted {
                    request_id: spec.request_id.to_string(),
                    session_id: spec.session_id.to_string(),
                    ts_ms: ctx.now_ms(),
                    stop_latency_ms: stop_ms,
                    leaked_tokens_after_cancel: 0,
                });
                status = RequestStatus::Cancelled;
                break 'outer;
            }
        }
    }

    let (_, rem_vis) = think_state.flush();
    visible_text.push_str(&rem_vis);

    let raw_tool_calls: Vec<(String, String, Value)> = tool_accums
        .into_values()
        .filter(|a| !a.name.is_empty())
        .map(|a| {
            let parsed = serde_json::from_str::<Value>(&a.args_buf).unwrap_or(Value::Null);
            (a.id, a.name, parsed)
        })
        .collect();

    let final_output_tokens = usage_completion_tokens
        .map(|u| u.saturating_sub(thinking_tokens).max(output_tokens))
        .unwrap_or(output_tokens);

    TurnMetrics {
        status,
        ttft_ms,
        ttft_after_thinking_ms,
        e2e_ms: duration_to_ms(t_start.elapsed()),
        output_tokens: final_output_tokens,
        thinking_tokens,
        itl_ms_samples,
        visible_text,
        raw_tool_calls,
        error_message,
    }
}

struct WsSessionClient {
    ws: WebSocketStream<MaybeTlsStream<TcpStream>>,
    next_evt: u64,
    revision: u64,
}

impl WsSessionClient {
    async fn connect(base_url: &str, ws_path: &str, model: &str) -> Result<Self> {
        let url = ws_url_for(base_url, ws_path, model);
        let req = url.as_str().into_client_request()?;
        let (mut ws, _) = timeout(Duration::from_secs(5), tokio_tungstenite::connect_async(req))
            .await
            .context("WS connect timeout")??;
        // Consume initial session.created if present.
        let _ = timeout(Duration::from_millis(500), ws.next()).await;
        Ok(Self {
            ws,
            next_evt: 1,
            revision: 0,
        })
    }

    fn next_id(&mut self) -> String {
        let id = self.next_evt;
        self.next_evt += 1;
        format!("ev_{id:05}")
    }

    async fn send_json(&mut self, val: Value) -> Result<()> {
        self.ws.send(Message::Text(val.to_string().into())).await?;
        Ok(())
    }

    async fn configure_session(
        &mut self,
        model: &str,
        instructions: &str,
        reasoning_effort: ReasoningEffort,
        guard_schema: Option<Value>,
    ) -> Result<()> {
        let mut session_obj = json!({
            "model": model,
            "instructions": instructions,
            "reasoning_effort": reasoning_effort.as_str(),
            "max_output_tokens": 768,
            "temperature": 0.2,
            "live_typing": { "enabled": true }
        });
        if let Some(schema) = guard_schema {
            session_obj["response_format"] = json!({
                "type": "json_schema",
                "json_schema": {
                    "name": "guard_verdict",
                    "strict": true,
                    "schema": schema
                }
            });
        }
        let eid = self.next_id();
        self.send_json(json!({
            "event_id": eid,
            "type": "session.update",
            "session": session_obj
        }))
        .await
    }

    async fn stream_typing_and_commit(
        &mut self,
        ctx: &SessionRunCtx,
        steps: &[TypingStep],
        final_text: &str,
    ) -> Result<(usize, usize, u64)> {
        let t0 = Instant::now();
        let mut cur_buf = String::new();
        let mut backspaces = 0usize;
        let mut pauses = 0usize;

        for step in steps {
            match step {
                TypingStep::TypeText { text, delay_ms } => {
                    ctx.scaled_sleep(*delay_ms).await;
                    cur_buf.push_str(text);
                    self.revision += 1;
                    let eid = self.next_id();
                    self.send_json(json!({
                        "event_id": eid,
                        "type": "input_buffer.append",
                        "revision": self.revision,
                        "delta": text
                    }))
                    .await?;
                }
                TypingStep::Pause { duration_ms } => {
                    pauses += 1;
                    ctx.scaled_sleep(*duration_ms).await;
                }
                TypingStep::Backspace { count, delay_ms } => {
                    backspaces += *count;
                    ctx.scaled_sleep(*delay_ms).await;
                    for _ in 0..*count {
                        cur_buf.pop();
                    }
                    self.revision += 1;
                    let eid = self.next_id();
                    self.send_json(json!({
                        "event_id": eid,
                        "type": "input_buffer.set",
                        "revision": self.revision,
                        "text": cur_buf
                    }))
                    .await?;
                }
            }
        }

        self.revision += 1;
        let eid = self.next_id();
        self.send_json(json!({
            "event_id": eid,
            "type": "input_buffer.commit",
            "revision": self.revision,
            "text": final_text
        }))
        .await?;

        Ok((backspaces, pauses, t0.elapsed().as_millis() as u64))
    }

    async fn send_tool_result(&mut self, call_id: &str, tool_name: &str, result: &Value) -> Result<()> {
        let eid = self.next_id();
        self.send_json(json!({
            "event_id": eid,
            "type": "conversation.item.create",
            "item": {
                "role": "tool",
                "tool_call_id": call_id,
                "name": tool_name,
                "content": result.to_string()
            }
        }))
        .await
    }

    async fn create_and_read_response(
        &mut self,
        ctx: &SessionRunCtx,
        request_id: &str,
        session_id: &str,
        cancel_spec: Option<&CancelSpec>,
        timeout_secs: u64,
    ) -> TurnMetrics {
        let t_start = Instant::now();
        let eid = self.next_id();
        if let Err(e) = self
            .send_json(json!({
                "event_id": eid,
                "type": "response.create",
                "response": { "max_output_tokens": 768, "temperature": 0.2 }
            }))
            .await
        {
            return TurnMetrics {
                status: RequestStatus::TransportError,
                ttft_ms: None,
                ttft_after_thinking_ms: None,
                e2e_ms: duration_to_ms(t_start.elapsed()),
                output_tokens: 0,
                thinking_tokens: 0,
                itl_ms_samples: Vec::new(),
                visible_text: String::new(),
                raw_tool_calls: Vec::new(),
                error_message: Some(e.to_string()),
            };
        }

        let deadline = t_start + Duration::from_secs(timeout_secs);
        let mut active_response_id: Option<String> = None;
        let mut visible_text = String::new();
        let mut tool_calls: Vec<(String, String, Value)> = Vec::new();
        let mut ttft_ms: Option<f64> = None;
        let mut ttft_after_thinking_ms: Option<f64> = None;
        let mut last_tok_instant: Option<Instant> = None;
        let mut itl_ms_samples = Vec::new();
        let mut thinking_tokens = 0usize;
        let mut output_tokens = 0usize;
        let status;
        let mut cancel_sent_at: Option<Instant> = None;
        let mut cancel_stop_ms: Option<f64> = None;
        let mut leaked_tokens_after_cancel = 0usize;
        let mut error_message: Option<String> = None;

        loop {
            let rem = deadline.saturating_duration_since(Instant::now());
            if rem.is_zero() {
                status = RequestStatus::Timeout;
                error_message = Some("WS response deadline exceeded".to_string());
                break;
            }
            let next_msg = match timeout(rem, self.ws.next()).await {
                Ok(Some(Ok(m))) => m,
                Ok(Some(Err(e))) => {
                    status = RequestStatus::TransportError;
                    error_message = Some(format!("WS read error: {e}"));
                    break;
                }
                Ok(None) => {
                    status = RequestStatus::TransportError;
                    error_message = Some("WS closed unexpectedly".to_string());
                    break;
                }
                Err(_) => {
                    status = RequestStatus::Timeout;
                    error_message = Some("WS read timeout".to_string());
                    break;
                }
            };

            let Message::Text(txt) = next_msg else {
                if matches!(next_msg, Message::Close(_)) {
                    status = RequestStatus::TransportError;
                    error_message = Some("WS received Close frame".to_string());
                    break;
                }
                continue;
            };
            let Ok(v) = serde_json::from_str::<Value>(&txt) else {
                continue;
            };
            let ev_type = v.get("type").and_then(|t| t.as_str()).unwrap_or("");
            let now = Instant::now();

            match ev_type {
                "response.created" => {
                    active_response_id = v
                        .get("response")
                        .and_then(|r| r.get("id"))
                        .and_then(|s| s.as_str())
                        .or_else(|| v.get("response_id").and_then(|s| s.as_str()))
                        .map(String::from);
                }
                "response.reasoning_text.delta" => {
                    if v.get("delta").and_then(|s| s.as_str()).is_some_and(|s| !s.is_empty()) {
                        thinking_tokens += 1;
                        if ttft_ms.is_none() {
                            ttft_ms = Some(duration_to_ms(now.duration_since(t_start)));
                        }
                        if let Some(prev) = last_tok_instant {
                            itl_ms_samples.push(duration_to_ms(now.duration_since(prev)));
                        }
                        last_tok_instant = Some(now);
                    }
                }
                "response.output_text.delta" => {
                    if let Some(d) = v.get("delta").and_then(|s| s.as_str())
                        && !d.is_empty()
                    {
                        visible_text.push_str(d);
                        output_tokens += 1;
                        if ttft_ms.is_none() {
                            ttft_ms = Some(duration_to_ms(now.duration_since(t_start)));
                        }
                        if ttft_after_thinking_ms.is_none() {
                            ttft_after_thinking_ms =
                                Some(duration_to_ms(now.duration_since(t_start)));
                        }
                        if let Some(prev) = last_tok_instant {
                            itl_ms_samples.push(duration_to_ms(now.duration_since(prev)));
                        }
                        last_tok_instant = Some(now);
                    }
                }
                "response.function_call_arguments.delta" => {
                    output_tokens += 1;
                    if ttft_ms.is_none() {
                        ttft_ms = Some(duration_to_ms(now.duration_since(t_start)));
                    }
                    if ttft_after_thinking_ms.is_none() {
                        ttft_after_thinking_ms =
                            Some(duration_to_ms(now.duration_since(t_start)));
                    }
                    if let Some(prev) = last_tok_instant {
                        itl_ms_samples.push(duration_to_ms(now.duration_since(prev)));
                    }
                    last_tok_instant = Some(now);
                }
                "response.function_call_arguments.done" => {
                    let cid = v
                        .get("call_id")
                        .and_then(|s| s.as_str())
                        .unwrap_or("ws_call")
                        .to_string();
                    let name = v
                        .get("name")
                        .and_then(|s| s.as_str())
                        .unwrap_or("")
                        .to_string();
                    let args_str = v.get("arguments").and_then(|s| s.as_str()).unwrap_or("{}");
                    let parsed = serde_json::from_str::<Value>(args_str).unwrap_or(Value::Null);
                    if !name.is_empty() {
                        tool_calls.push((cid, name, parsed));
                    }
                }
                "response.done" | "response.cancelled" => {
                    let st = v
                        .get("response")
                        .and_then(|r| r.get("status"))
                        .and_then(|s| s.as_str())
                        .unwrap_or(if ev_type == "response.cancelled" {
                            "cancelled"
                        } else {
                            "completed"
                        });
                    status = match st {
                        "completed" => RequestStatus::Completed,
                        "cancelled" => RequestStatus::Cancelled,
                        _ => RequestStatus::HttpError,
                    };
                    if let Some(c_t) = cancel_sent_at {
                        cancel_stop_ms = Some(duration_to_ms(now.duration_since(c_t)));
                    }
                    break;
                }
                "error" => {
                    status = RequestStatus::HttpError;
                    error_message = Some(txt.to_string());
                    break;
                }
                _ => {}
            }

            if cancel_sent_at.is_none()
                && let Some(spec) = cancel_spec
            {
                let should_cancel = match spec {
                    CancelSpec::MidGeneration { after_tokens } => {
                        (thinking_tokens + output_tokens) >= *after_tokens
                    }
                    CancelSpec::AfterMs { ms } => {
                        now.duration_since(t_start).as_millis() as u64 >= *ms
                    }
                };
                if should_cancel {
                    ctx.cancel_occurred.fetch_add(1, Ordering::Relaxed);
                    ctx.push_event(ScenarioEvent::CancelRequested {
                        request_id: request_id.to_string(),
                        session_id: session_id.to_string(),
                        ts_ms: ctx.now_ms(),
                    });
                    let mut cmsg = json!({
                        "event_id": self.next_id(),
                        "type": "response.cancel"
                    });
                    if let Some(ref rid) = active_response_id {
                        cmsg["response_id"] = json!(rid);
                    }
                    let _ = self.send_json(cmsg).await;
                    cancel_sent_at = Some(Instant::now());
                }
            }
        }

        // Observe post-cancel window to detect any tokens leaked after cancel acknowledgement!
        if cancel_sent_at.is_some() {
            let observe_deadline =
                Instant::now() + Duration::from_millis(ctx.config.post_cancel_observe_ms);
            while Instant::now() < observe_deadline {
                let rem = observe_deadline.saturating_duration_since(Instant::now());
                match timeout(rem, self.ws.next()).await {
                    Ok(Some(Ok(Message::Text(txt)))) => {
                        if let Ok(v) = serde_json::from_str::<Value>(&txt) {
                            let ty = v.get("type").and_then(|s| s.as_str()).unwrap_or("");
                            if matches!(
                                ty,
                                "response.output_text.delta"
                                    | "response.reasoning_text.delta"
                                    | "response.function_call_arguments.delta"
                            ) {
                                leaked_tokens_after_cancel += 1;
                            }
                        }
                    }
                    _ => break,
                }
            }
            ctx.push_event(ScenarioEvent::CancelCompleted {
                request_id: request_id.to_string(),
                session_id: session_id.to_string(),
                ts_ms: ctx.now_ms(),
                stop_latency_ms: cancel_stop_ms.unwrap_or(0.0),
                leaked_tokens_after_cancel,
            });
        }

        TurnMetrics {
            status,
            ttft_ms,
            ttft_after_thinking_ms,
            e2e_ms: duration_to_ms(t_start.elapsed()),
            output_tokens,
            thinking_tokens,
            itl_ms_samples,
            visible_text,
            raw_tool_calls: tool_calls,
            error_message,
        }
    }
}

fn build_user_content(bank: &FixtureBank, text: &str, photos: &[String]) -> Value {
    if photos.is_empty() {
        return json!(text);
    }
    let mut parts = vec![json!({ "type": "text", "text": text })];
    for photo in photos {
        if let Ok(b64) = bank.load_photo_base64(photo) {
            parts.push(json!({
                "type": "image_url",
                "image_url": { "url": format!("data:image/png;base64,{b64}") }
            }));
        }
    }
    Value::Array(parts)
}

async fn simulate_http_typing(
    ctx: &SessionRunCtx,
    session_id: &str,
    turn_index: usize,
    text: &str,
) {
    let steps = generate_typing_plan(ctx.seed, session_id, turn_index, text);
    let t0 = Instant::now();
    let mut backspaces = 0usize;
    let mut pauses = 0usize;
    for s in &steps {
        match s {
            TypingStep::TypeText { delay_ms, .. } => ctx.scaled_sleep(*delay_ms).await,
            TypingStep::Pause { duration_ms } => {
                pauses += 1;
                ctx.scaled_sleep(*duration_ms).await;
            }
            TypingStep::Backspace { count, delay_ms } => {
                backspaces += *count;
                ctx.scaled_sleep(*delay_ms).await;
            }
        }
    }
    ctx.push_event(ScenarioEvent::TypingProgress {
        session_id: session_id.to_string(),
        turn_index,
        transport: "http_sse".to_string(),
        step_count: steps.len(),
        backspace_count: backspaces,
        pause_count: pauses,
        typing_duration_ms: t0.elapsed().as_millis() as u64,
        ts_ms: ctx.now_ms(),
    });
}

async fn run_single_session(ctx: Arc<SessionRunCtx>, sched: ScheduledSession) {
    ctx.scaled_sleep(sched.start_offset_ms).await;

    let ready_at = Instant::now();
    let _permit = ctx
        .concurrency_sem
        .acquire()
        .await
        .expect("concurrency semaphore open");
    let initial_queue_wait_ms = duration_to_ms(ready_at.elapsed());

    ctx.push_event(ScenarioEvent::SessionStarted {
        session_id: sched.session_id.clone(),
        flow: sched.flow,
        case_id: sched.case_id.clone(),
        scheduled_ms: sched.start_offset_ms,
        actual_ms: ctx.now_ms(),
    });

    let sys_prompt = system_prompt_for(sched.flow);
    let tool_defs = tool_definitions_for(sched.flow);
    let guard_schema = if sched.flow == FlowKind::Guard {
        Some(guard_response_schema())
    } else {
        None
    };

    let mut ws_client: Option<WsSessionClient> = if let Some(ref ws_path) = ctx.use_ws_path {
        match WsSessionClient::connect(&ctx.config.base_url, ws_path, &ctx.config.model).await {
            Ok(mut c) => {
                if c.configure_session(
                    &ctx.config.model,
                    sys_prompt,
                    ctx.reasoning_effort,
                    guard_schema.clone(),
                )
                .await
                .is_ok()
                {
                    Some(c)
                } else {
                    None
                }
            }
            Err(_) => None,
        }
    } else {
        None
    };

    let transport_label = if ws_client.is_some() {
        "ws_realtime"
    } else {
        "http_sse"
    };

    // Build initial user prompt & photos for the flow.
    let (initial_text, initial_photos): (String, Vec<String>) = match sched.flow {
        FlowKind::Studio => {
            let c = ctx
                .bank
                .find_studio_case(&sched.case_id)
                .expect("valid studio case_id");
            (
                format!("[Listing ID: {}] {}", c.listing_id, c.initial_prompt),
                c.photos.clone(),
            )
        }
        FlowKind::Guard => {
            let c = ctx
                .bank
                .find_guard_case(&sched.case_id)
                .expect("valid guard case_id");
            (
                format!(
                    "Review listing {} for safety compliance.\nTitle: {}\nPrice (cents): {}\nDescription: {}",
                    c.listing_id, c.title, c.price_cents, c.description
                ),
                c.photos.clone(),
            )
        }
        FlowKind::Ask => {
            let c = ctx
                .bank
                .find_ask_case(&sched.case_id)
                .expect("valid ask case_id");
            (c.initial_question.clone(), Vec::new())
        }
    };

    let mut messages = vec![json!({ "role": "system", "content": sys_prompt })];
    let mut turns_completed = 0usize;
    let mut final_status = RequestStatus::Completed;
    let mut next_user_turn: Option<(String, Vec<String>, bool)> =
        Some((initial_text, initial_photos, true));
    let mut user_turn_count = 0usize;
    let mut request_seq = 0usize;
    let mut seller_replied = false;
    let mut ask_followed_up = false;

    const MAX_REQUESTS_PER_SESSION: usize = 6;

    while request_seq < MAX_REQUESTS_PER_SESSION {
        let queue_wait_ms = if request_seq == 0 {
            initial_queue_wait_ms
        } else {
            0.0
        };
        let mut prompt_chars = 0usize;
        let mut image_count = 0usize;

        if let Some((user_text, photos, do_typing)) = next_user_turn.take() {
            prompt_chars = user_text.len();
            image_count = photos.len();
            if do_typing {
                if let Some(ref mut ws) = ws_client {
                    let steps = generate_typing_plan(
                        ctx.seed,
                        &sched.session_id,
                        user_turn_count,
                        &user_text,
                    );
                    if let Ok((backspaces, pauses, dur_ms)) =
                        ws.stream_typing_and_commit(&ctx, &steps, &user_text).await
                    {
                        ctx.push_event(ScenarioEvent::TypingProgress {
                            session_id: sched.session_id.clone(),
                            turn_index: user_turn_count,
                            transport: "ws_realtime".to_string(),
                            step_count: steps.len(),
                            backspace_count: backspaces,
                            pause_count: pauses,
                            typing_duration_ms: dur_ms,
                            ts_ms: ctx.now_ms(),
                        });
                    }
                } else {
                    simulate_http_typing(&ctx, &sched.session_id, user_turn_count, &user_text)
                        .await;
                }
            } else if let Some(ref mut ws) = ws_client {
                let _ = ws.stream_typing_and_commit(&ctx, &[], &user_text).await;
            }

            let content = build_user_content(&ctx.bank, &user_text, &photos);
            messages.push(json!({ "role": "user", "content": content }));
            user_turn_count += 1;
        }

        let request_id = format!("{}-req-{request_seq:02}", sched.session_id);
        let active_cancel = if request_seq == 0 {
            sched.cancel_spec.as_ref()
        } else {
            None
        };

        ctx.push_event(ScenarioEvent::RequestSent {
            request_id: request_id.clone(),
            session_id: sched.session_id.clone(),
            turn_index: request_seq,
            flow: sched.flow,
            case_id: sched.case_id.clone(),
            transport: transport_label.to_string(),
            reasoning_effort: ctx.reasoning_effort,
            prompt_chars,
            image_count,
            queue_wait_ms,
            ts_ms: ctx.now_ms(),
        });

        let metrics = if let Some(ref mut ws) = ws_client {
            ws.create_and_read_response(
                &ctx,
                &request_id,
                &sched.session_id,
                active_cancel,
                ctx.config.request_timeout_secs,
            )
            .await
        } else {
            execute_http_turn(
                &ctx,
                HttpCallSpec {
                    base_url: &ctx.config.base_url,
                    model: &ctx.config.model,
                    reasoning_effort: ctx.reasoning_effort,
                    messages: &messages,
                    tools: &tool_defs,
                    guard_schema: guard_schema.clone(),
                    cancel_spec: active_cancel,
                    timeout_secs: ctx.config.request_timeout_secs,
                    request_id: &request_id,
                    session_id: &sched.session_id,
                },
            )
            .await
        };

        // Execute any requested tool calls through the deterministic fake tool server.
        let mut observed_tools = Vec::new();
        let mut tool_results_to_append: Vec<(String, String, Value)> = Vec::new();
        for (call_id, tool_name, args) in &metrics.raw_tool_calls {
            let outcome = ctx
                .tools
                .execute(&sched.session_id, request_seq, tool_name, args.clone())
                .await;
            observed_tools.push(ObservedToolCall {
                tool_name: tool_name.clone(),
                arguments: args.clone(),
                schema_valid: outcome.schema_valid,
                validation_errors: outcome.validation_errors,
                simulated_latency_ms: outcome.simulated_latency_ms,
            });
            tool_results_to_append.push((call_id.clone(), tool_name.clone(), outcome.result));
        }

        ctx.push_event(ScenarioEvent::RequestCompleted {
            request_id: request_id.clone(),
            session_id: sched.session_id.clone(),
            turn_index: request_seq,
            flow: sched.flow,
            case_id: sched.case_id.clone(),
            transport: transport_label.to_string(),
            status: metrics.status,
            ts_ms: ctx.now_ms(),
            queue_wait_ms,
            ttft_ms: metrics.ttft_ms,
            ttft_after_thinking_ms: metrics.ttft_after_thinking_ms,
            e2e_ms: metrics.e2e_ms,
            output_tokens: metrics.output_tokens,
            thinking_tokens: metrics.thinking_tokens,
            itl_ms_samples: metrics.itl_ms_samples,
            visible_text: metrics.visible_text.clone(),
            tool_calls: observed_tools,
            error_message: metrics.error_message.clone(),
        });

        request_seq += 1;
        final_status = metrics.status;

        if metrics.status != RequestStatus::Completed {
            break;
        }
        turns_completed += 1;

        // If the assistant invoked tools, append assistant tool_calls + tool results and continue.
        if !tool_results_to_append.is_empty() {
            let tc_json: Vec<Value> = metrics
                .raw_tool_calls
                .iter()
                .map(|(cid, name, args)| {
                    json!({
                        "id": cid,
                        "type": "function",
                        "function": { "name": name, "arguments": args.to_string() }
                    })
                })
                .collect();
            messages.push(json!({
                "role": "assistant",
                "content": if metrics.visible_text.is_empty() { Value::Null } else { json!(metrics.visible_text) },
                "tool_calls": tc_json
            }));
            for (cid, name, res) in tool_results_to_append {
                messages.push(json!({
                    "role": "tool",
                    "tool_call_id": cid,
                    "name": name,
                    "content": res.to_string()
                }));
                if let Some(ref mut ws) = ws_client {
                    let _ = ws.send_tool_result(&cid, &name, &res).await;
                }
            }
            continue;
        }

        // Record assistant text turn.
        messages.push(json!({
            "role": "assistant",
            "content": metrics.visible_text
        }));

        // Decide whether the simulated person sends a follow-up turn.
        match sched.flow {
            FlowKind::Studio => {
                if !seller_replied
                    && let Some(case) = ctx.bank.find_studio_case(&sched.case_id)
                    && let Some(reply) =
                        build_seller_reply(ctx.seed, &sched.session_id, case, &metrics.visible_text)
                {
                    seller_replied = true;
                    ctx.scaled_sleep(reply.think_delay_ms).await;
                    next_user_turn = Some((reply.reply_text, Vec::new(), true));
                    continue;
                }
                break;
            }
            FlowKind::Guard => break,
            FlowKind::Ask => {
                if !ask_followed_up
                    && let Some(case) = ctx.bank.find_ask_case(&sched.case_id)
                {
                    ask_followed_up = true;
                    let fu = build_ask_followup(ctx.seed, &sched.session_id, case);
                    ctx.scaled_sleep(fu.think_delay_ms).await;
                    next_user_turn = Some((fu.message, fu.photos, true));
                    continue;
                }
                break;
            }
        }
    }

    let corrupted_by_other_cancel = sched.cancel_spec.is_none()
        && final_status != RequestStatus::Completed
        && ctx.cancel_occurred.load(Ordering::Relaxed) > 0;

    ctx.push_event(ScenarioEvent::SessionCompleted {
        session_id: sched.session_id,
        flow: sched.flow,
        case_id: sched.case_id,
        status: final_status,
        ts_ms: ctx.now_ms(),
        turns_completed,
        corrupted_by_other_cancel,
    });
}

pub async fn run_timeline(
    timeline: &SessionTimeline,
    bank: &FixtureBank,
    config: &RunnerConfig,
    repeat_index: usize,
) -> Result<RunOutput> {
    let use_ws_path = match config.transport {
        TransportMode::HttpOnly => None,
        TransportMode::WsOnly => match probe_ws_endpoint(&config.base_url, &config.model).await? {
            Some(p) => Some(p),
            None => bail!(
                "TransportMode::WsOnly requested, but endpoint {} returned 404/405/426/501 on /v1/realtime and /v1/ws",
                config.base_url
            ),
        },
        TransportMode::Auto => probe_ws_endpoint(&config.base_url, &config.model).await?,
    };

    let transport_used = match (config.transport, &use_ws_path) {
        (_, Some(_)) => "ws_realtime".to_string(),
        (TransportMode::Auto, None) => "http_sse_fallback".to_string(),
        (TransportMode::HttpOnly, None) => "http_sse".to_string(),
        (TransportMode::WsOnly, None) => unreachable!(),
    };

    let run_start = Instant::now();
    let started_unix_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64;

    let mut tool_cfg = ToolServerConfig::for_seed(timeline.seed);
    tool_cfg.sleep_scale = config.web_search_sleep_scale;
    let tools = Arc::new(ToolServer::new(tool_cfg));

    let events = Arc::new(Mutex::new(vec![ScenarioEvent::RunStarted {
        seed: timeline.seed,
        repeat_index,
        profile_name: timeline.profile_name.clone(),
        is_headline: timeline.is_headline,
        reasoning_effort: timeline.reasoning_effort,
        transport_mode: config.transport,
        started_unix_ms,
    }]));

    let ctx = Arc::new(SessionRunCtx {
        config: config.clone(),
        bank: Arc::new(bank.clone()),
        tools: Arc::clone(&tools),
        events: Arc::clone(&events),
        run_start,
        reasoning_effort: timeline.reasoning_effort,
        seed: timeline.seed,
        use_ws_path,
        concurrency_sem: Arc::new(Semaphore::new(timeline.peak_concurrency_cap.max(1))),
        cancel_occurred: Arc::new(AtomicUsize::new(0)),
    });

    let mut handles = Vec::with_capacity(timeline.sessions.len());
    for sched in timeline.sessions.clone() {
        let c = Arc::clone(&ctx);
        handles.push(tokio::spawn(async move {
            run_single_session(c, sched).await;
        }));
    }

    for h in handles {
        let _ = h.await;
    }

    ctx.push_event(ScenarioEvent::RunCompleted {
        repeat_index,
        ts_ms: ctx.now_ms(),
    });

    let final_events = events.lock().expect("event log lock").clone();
    let tool_call_log = tools.call_log();

    Ok(RunOutput {
        repeat_index,
        transport_used,
        events: final_events,
        tool_call_log,
    })
}
