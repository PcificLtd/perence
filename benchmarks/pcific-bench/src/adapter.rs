use crate::config::{timeout_seconds_for, Lane};
use crate::metrics::{
    compute_stream_metrics, request_slo_pass, ChunkTiming, RequestOutcome, RequestRecord,
};
use crate::validators::{
    audit_token_counts, validate_expected, CumulativeTokenCounter, InlineThinkSplitter,
    ObservedToolCall, TokenizerMode,
};
use crate::workloads::WorkloadItem;

use anyhow::{anyhow, bail, Context, Result};
use bytes::Bytes;
use futures_util::{SinkExt, StreamExt};
use http_body_util::{BodyExt, Full};
use hyper::client::conn::http1;
use hyper::{Method, Request, Uri};
use hyper_util::rt::TokioIo;
use serde::{Deserialize, Serialize};
use socket2::SockRef;
use std::collections::BTreeMap;
use std::time::{Duration, Instant};
use tokio::net::TcpStream;
use tokio::time::timeout;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::tungstenite::Error as WsError;
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::{MaybeTlsStream, WebSocketStream};

#[derive(Debug, Clone, Default)]
pub struct SendOptions<'a> {
    pub custom_messages: Option<Vec<serde_json::Value>>,
    pub t_scheduled_ns: u64,
    pub cancel: CancelMode,
    pub perence_headers: Option<&'a PerenceHeaders>,
    pub zdr_store_false: bool,
    pub turn_index: usize,
    pub session_id: Option<String>,
    pub skip_validation: bool,
}

struct SseTimingAnchor {
    t_scheduled_ns: u64,
    t_dispatch_ns: u64,
    t_tcp_connected_ns: u64,
    t_request_sent_ns: u64,
    deadline: Instant,
    after_ms_cancel_at: Option<Instant>,
    skip_validation: bool,
}

#[derive(Debug, Clone, Copy, Default)]
pub enum CancelMode {
    #[default]
    None,
    AfterMs { ms: u64, min_prompt_tokens: usize },
    AfterTokens { tokens: usize, tcp_rst: bool },
}

#[derive(Debug, Clone, Default)]
pub struct PerenceHeaders {
    pub tenant_id: Option<String>,
    pub run_id: Option<String>,
    pub zdr: bool,
    pub priority: Option<String>,
    pub cache_key: Option<String>,
    pub cache_turn: Option<u32>,
    pub final_turn: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HealthInfo {
    pub healthy: bool,
    pub model: Option<String>,
    pub max_seq_len: Option<usize>,
    pub max_concurrent_slots: Option<usize>,
}

/// Builds the frozen per-category OpenAI chat completions body sent byte-identically to every engine.
/// Always pins `reasoning_effort` explicitly to `"low"` or `"medium"` (never omitted, never `"high"`).
pub fn build_chat_request_body(
    model: &str,
    item: &WorkloadItem,
    lane: Lane,
    zdr_store_false: bool,
) -> serde_json::Value {
    let mut user_content = serde_json::json!(item.user_prompt);
    if let Some(ref png_b64) = item.image_png_base64 {
        user_content = serde_json::json!([
            { "type": "text", "text": item.user_prompt },
            { "type": "image_url", "image_url": { "url": format!("data:image/png;base64,{png_b64}") } }
        ]);
    }

    let messages = vec![
        serde_json::json!({ "role": "system", "content": item.system_prompt }),
        serde_json::json!({ "role": "user", "content": user_content }),
    ];

    build_chat_request_body_with_messages(model, item, messages, lane, zdr_store_false)
}

pub fn build_chat_request_body_with_messages(
    model: &str,
    item: &WorkloadItem,
    messages: Vec<serde_json::Value>,
    _lane: Lane,
    zdr_store_false: bool,
) -> serde_json::Value {
    let mut body = serde_json::json!({
        "model": model,
        "messages": messages,
        "reasoning_effort": item.template.reasoning_effort.as_str(),
        "max_completion_tokens": item.template.max_completion_tokens,
        "temperature": item.template.temperature,
        "top_p": item.template.top_p,
        "seed": (item.seed ^ item.item_id) & 0x7FFF_FFFF,
        "stream": true,
        "stream_options": { "include_usage": true }
    });

    if let Some(ref schema) = item.json_schema {
        body["response_format"] = serde_json::json!({
            "type": "json_schema",
            "json_schema": {
                "name": "pcific_extraction",
                "strict": true,
                "schema": schema
            }
        });
    }
    if !item.tools.is_empty() {
        body["tools"] = serde_json::Value::Array(item.tools.clone());
    }
    if zdr_store_false {
        body["store"] = serde_json::json!(false);
    }

    body
}

#[derive(Debug, Clone)]
pub struct OpenAiHttpAdapter {
    pub base_url: String,
    pub model: String,
    pub lane: Lane,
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

fn configure_tcp_nodelay(stream: &TcpStream) {
    let _ = stream.set_nodelay(true);
}

fn set_abrupt_tcp_rst(stream: &TcpStream) {
    let sock_ref = SockRef::from(stream);
    let _ = sock_ref.set_linger(Some(Duration::ZERO));
}

impl OpenAiHttpAdapter {
    pub fn new(base_url: String, model: String, lane: Lane) -> Self {
        Self {
            base_url,
            model,
            lane,
        }
    }

    pub async fn probe_health(&self) -> Result<HealthInfo> {
        let (_host, _port, authority) = parse_host_port(&self.base_url)?;
        for path in ["/health", "/ping", "/v1/models"] {
            let Ok(stream) = timeout(Duration::from_secs(3), TcpStream::connect(&authority)).await
            else {
                continue;
            };
            let Ok(stream) = stream else {
                continue;
            };
            configure_tcp_nodelay(&stream);
            let io = TokioIo::new(stream);
            let Ok((mut sender, conn)) = http1::handshake(io).await else {
                continue;
            };
            tokio::spawn(async move {
                let _ = conn.await;
            });
            let req = Request::builder()
                .method(Method::GET)
                .uri(path)
                .header("host", &authority)
                .body(Full::new(Bytes::new()))?;
            if let Ok(Ok(resp)) = timeout(Duration::from_secs(3), sender.send_request(req)).await
                && resp.status().is_success()
            {
                let bytes = resp.into_body().collect().await?.to_bytes();
                if let Ok(v) = serde_json::from_slice::<serde_json::Value>(&bytes) {
                    return Ok(HealthInfo {
                        healthy: true,
                        model: v.get("model").and_then(|x| x.as_str()).map(String::from),
                        max_seq_len: v
                            .get("max_seq_len")
                            .and_then(|x| x.as_u64())
                            .map(|x| x as usize),
                        max_concurrent_slots: v
                            .get("max_concurrent_slots")
                            .and_then(|x| x.as_u64())
                            .map(|x| x as usize),
                    });
                }
                return Ok(HealthInfo {
                    healthy: true,
                    model: None,
                    max_seq_len: None,
                    max_concurrent_slots: None,
                });
            }
        }
        Ok(HealthInfo {
            healthy: false,
            model: None,
            max_seq_len: None,
            max_concurrent_slots: None,
        })
    }

    pub async fn delete_cache_run(&self, tenant_id: &str, run_id: &str) -> Result<u16> {
        let (_host, _port, authority) = parse_host_port(&self.base_url)?;
        let stream = TcpStream::connect(&authority).await?;
        configure_tcp_nodelay(&stream);
        let io = TokioIo::new(stream);
        let (mut sender, conn) = http1::handshake(io).await?;
        tokio::spawn(async move {
            let _ = conn.await;
        });
        let req = Request::builder()
            .method(Method::DELETE)
            .uri(format!("/v1/cache/run/{run_id}"))
            .header("host", &authority)
            .header("x-perence-tenant-id", tenant_id)
            .body(Full::new(Bytes::new()))?;
        let resp = sender.send_request(req).await?;
        Ok(resp.status().as_u16())
    }

    pub async fn send_item(
        &self,
        item: &WorkloadItem,
        run_start: Instant,
        t_scheduled_ns: u64,
        cancel: CancelMode,
        perence_headers: Option<&PerenceHeaders>,
    ) -> Result<RequestRecord> {
        let opts = SendOptions {
            t_scheduled_ns,
            cancel,
            perence_headers,
            ..SendOptions::default()
        };
        let (rec, _visible, _tools) = self
            .send_item_returning_details(item, run_start, opts)
            .await?;
        Ok(rec)
    }

    pub async fn send_item_returning_text(
        &self,
        item: &WorkloadItem,
        run_start: Instant,
        opts: SendOptions<'_>,
    ) -> Result<(RequestRecord, String)> {
        let (rec, visible, _tools) = self
            .send_item_returning_details(item, run_start, opts)
            .await?;
        Ok((rec, visible))
    }

    pub async fn send_item_returning_details(
        &self,
        item: &WorkloadItem,
        run_start: Instant,
        opts: SendOptions<'_>,
    ) -> Result<(RequestRecord, String, Vec<ObservedToolCall>)> {
        let SendOptions {
            custom_messages,
            t_scheduled_ns,
            cancel,
            perence_headers,
            zdr_store_false,
            turn_index,
            session_id,
            skip_validation,
        } = opts;
        let t_dispatch_ns = run_start.elapsed().as_nanos() as u64;
        let effective_scheduled_ns = if t_scheduled_ns == 0 {
            t_dispatch_ns
        } else {
            t_scheduled_ns
        };
        let (_host, _port, authority) = parse_host_port(&self.base_url)?;
        let req_timeout_s = timeout_seconds_for(&item.template, item.calibrated_prompt_tokens);
        // Single shared deadline covering connect + headers + entire body read
        let deadline = Instant::now() + Duration::from_secs_f64(req_timeout_s);

        let rem = deadline.saturating_duration_since(Instant::now());
        let stream = match timeout(rem, TcpStream::connect(&authority)).await {
            Ok(Ok(s)) => s,
            Ok(Err(_)) => {
                let t_done = run_start.elapsed().as_nanos() as u64;
                return Ok((
                    make_error_record(
                        item,
                        session_id,
                        turn_index,
                        (effective_scheduled_ns, t_dispatch_ns, t_done),
                        RequestOutcome::TcpError,
                        vec!["TCP connect failed".into()],
                    ),
                    String::new(),
                    Vec::new(),
                ));
            }
            Err(_) => {
                let t_done = run_start.elapsed().as_nanos() as u64;
                return Ok((
                    make_error_record(
                        item,
                        session_id,
                        turn_index,
                        (effective_scheduled_ns, t_dispatch_ns, t_done),
                        RequestOutcome::Timeout,
                        vec!["TCP connect timed out".into()],
                    ),
                    String::new(),
                    Vec::new(),
                ));
            }
        };
        configure_tcp_nodelay(&stream);
        let t_tcp_connected_ns = run_start.elapsed().as_nanos() as u64;

        let body_val = match custom_messages {
            Some(msgs) => build_chat_request_body_with_messages(
                &self.model,
                item,
                msgs,
                self.lane,
                zdr_store_false,
            ),
            None => build_chat_request_body(&self.model, item, self.lane, zdr_store_false),
        };
        let body_bytes = Bytes::from(serde_json::to_vec(&body_val)?);

        // Configure SO_LINGER(1, 0) ahead of time if this fault test requires abrupt TCP RST on drop
        let rst_on_cancel = matches!(cancel, CancelMode::AfterTokens { tcp_rst: true, .. });
        if rst_on_cancel {
            set_abrupt_tcp_rst(&stream);
        }

        let io = TokioIo::new(stream);
        let (mut sender, conn) = http1::handshake(io).await?;
        let conn_task = tokio::spawn(async move {
            let _ = conn.await;
        });

        let mut builder = Request::builder()
            .method(Method::POST)
            .uri("/v1/chat/completions")
            .header("host", &authority)
            .header("content-type", "application/json")
            .header("accept", "text/event-stream");

        // Strict lane separation: NEVER send x-perence-* headers in default-neutral lane
        if self.lane == Lane::PerenceTuned
            && let Some(ph) = perence_headers
        {
            if let Some(ref tid) = ph.tenant_id {
                builder = builder.header("x-perence-tenant-id", tid);
            }
            if let Some(ref rid) = ph.run_id {
                builder = builder.header("x-perence-run-id", rid);
            }
            if ph.zdr {
                builder = builder.header("x-perence-zdr", "true");
            }
            if let Some(ref prio) = ph.priority {
                builder = builder.header("x-perence-priority", prio);
            }
            if let Some(ref ck) = ph.cache_key {
                builder = builder.header("x-perence-cache-key", ck);
            }
            if let Some(ct) = ph.cache_turn {
                builder = builder.header("x-perence-cache-turn", ct.to_string());
            }
            if ph.final_turn {
                builder = builder.header("x-perence-final-turn", "true");
            }
        }

        let req = builder.body(Full::new(body_bytes))?;
        let t_request_sent_ns = run_start.elapsed().as_nanos() as u64;
        let after_ms_cancel_at = match cancel {
            CancelMode::AfterMs {
                ms,
                min_prompt_tokens,
            } if item.calibrated_prompt_tokens >= min_prompt_tokens => {
                Some(Instant::now() + Duration::from_millis(ms))
            }
            _ => None,
        };

        let anchor = SseTimingAnchor {
            t_scheduled_ns: effective_scheduled_ns,
            t_dispatch_ns,
            t_tcp_connected_ns,
            t_request_sent_ns,
            deadline,
            after_ms_cancel_at,
            skip_validation,
        };

        let header_limit = match after_ms_cancel_at {
            Some(c_at) if c_at < deadline => c_at,
            _ => deadline,
        };
        let header_wait = header_limit.saturating_duration_since(Instant::now());

        let resp_res = match timeout(header_wait, sender.send_request(req)).await {
            Ok(r) => r,
            Err(_) => {
                conn_task.abort();
                let t_done_ns = run_start.elapsed().as_nanos() as u64;
                if after_ms_cancel_at.is_some_and(|c_at| Instant::now() >= c_at && c_at < deadline)
                {
                    let mut rec = make_error_record(
                        item,
                        session_id,
                        turn_index,
                        (effective_scheduled_ns, t_dispatch_ns, t_done_ns),
                        RequestOutcome::ClientCancelled,
                        Vec::new(),
                    );
                    rec.t_tcp_connected_ns = t_tcp_connected_ns;
                    rec.t_request_sent_ns = t_request_sent_ns;
                    rec.cancel_phase = Some("mid_prefill_headers".to_string());
                    return Ok((rec, String::new(), Vec::new()));
                }
                return Ok((
                    make_error_record(
                        item,
                        session_id,
                        turn_index,
                        (effective_scheduled_ns, t_dispatch_ns, t_done_ns),
                        RequestOutcome::Timeout,
                        vec!["request headers timed out".into()],
                    ),
                    String::new(),
                    Vec::new(),
                ));
            }
        };

        self.consume_sse_response(
            resp_res,
            item,
            (session_id, turn_index),
            (run_start, anchor),
            cancel,
            conn_task,
        )
        .await
    }

    async fn consume_sse_response(
        &self,
        resp_res: std::result::Result<hyper::Response<hyper::body::Incoming>, hyper::Error>,
        item: &WorkloadItem,
        session_turn: (Option<String>, usize),
        timing: (Instant, SseTimingAnchor),
        cancel: CancelMode,
        conn_task: tokio::task::JoinHandle<()>,
    ) -> Result<(RequestRecord, String, Vec<ObservedToolCall>)> {
        let (session_id, turn_index) = session_turn;
        let (run_start, anchor) = timing;
        let SseTimingAnchor {
            t_scheduled_ns,
            t_dispatch_ns,
            t_tcp_connected_ns,
            t_request_sent_ns,
            deadline,
            after_ms_cancel_at,
            skip_validation,
        } = anchor;

        let resp = match resp_res {
            Ok(r) => r,
            Err(e) => {
                let t_done = run_start.elapsed().as_nanos() as u64;
                return Ok((
                    make_error_record(
                        item,
                        session_id,
                        turn_index,
                        (t_scheduled_ns, t_dispatch_ns, t_done),
                        RequestOutcome::TcpError,
                        vec![format!("HTTP send error: {e}")],
                    ),
                    String::new(),
                    Vec::new(),
                ));
            }
        };

        let t_headers_recv_ns = run_start.elapsed().as_nanos() as u64;
        let status = resp.status().as_u16();
        if status >= 400 {
            let outcome = if status < 500 {
                RequestOutcome::Http4xx
            } else {
                RequestOutcome::Http5xx
            };
            let t_done = run_start.elapsed().as_nanos() as u64;
            let mut rec = make_error_record(
                item,
                session_id,
                turn_index,
                (t_scheduled_ns, t_dispatch_ns, t_done),
                outcome,
                vec![format!("HTTP status {status}")],
            );
            rec.t_tcp_connected_ns = t_tcp_connected_ns;
            rec.t_request_sent_ns = t_request_sent_ns;
            rec.t_headers_recv_ns = t_headers_recv_ns;
            return Ok((rec, String::new(), Vec::new()));
        }

        let mut body = resp.into_body();
        // Buffer raw bytes so split multi-byte UTF-8 sequences never corrupt across TCP frames
        let mut raw_buf: Vec<u8> = Vec::new();
        let mut event_data_lines: Vec<String> = Vec::new();
        let mut acc = SseAccumulator::new();
        let mut timed_out = false;

        loop {
            let now = Instant::now();
            if let Some(c_at) = after_ms_cancel_at
                && now >= c_at
            {
                acc.cancelled_phase = Some(
                    if acc.t_first_content_ns.is_none() && acc.t_first_think_ns.is_none() {
                        "mid_prefill_stream".to_string()
                    } else {
                        "mid_decode_timer".to_string()
                    },
                );
                break;
            }
            if now >= deadline {
                timed_out = true;
                break;
            }

            let step_limit = match after_ms_cancel_at {
                Some(c_at) if c_at < deadline => c_at,
                _ => deadline,
            };
            let wait_dur = step_limit.saturating_duration_since(now);

            let frame_opt = match timeout(wait_dur, body.frame()).await {
                Ok(v) => v,
                Err(_) => {
                    if after_ms_cancel_at
                        .is_some_and(|c_at| Instant::now() >= c_at && c_at < deadline)
                    {
                        acc.cancelled_phase = Some(
                            if acc.t_first_content_ns.is_none() && acc.t_first_think_ns.is_none() {
                                "mid_prefill_stream".to_string()
                            } else {
                                "mid_decode_timer".to_string()
                            },
                        );
                    } else {
                        timed_out = true;
                    }
                    break;
                }
            };

            let Some(frame_res) = frame_opt else {
                break;
            };
            let Ok(frame) = frame_res else {
                break;
            };
            let Some(data) = frame.data_ref() else {
                continue;
            };
            let now_ns = run_start.elapsed().as_nanos() as u64;
            raw_buf.extend_from_slice(data);

            // Process complete `\n`-terminated lines as UTF-8, preserving incomplete multi-byte tails
            let mut stop_early = false;
            while let Some(nl_pos) = raw_buf.iter().position(|&b| b == b'\n') {
                let mut line_bytes = raw_buf.drain(..=nl_pos).collect::<Vec<u8>>();
                line_bytes.pop(); // remove '\n'
                if line_bytes.last() == Some(&b'\r') {
                    line_bytes.pop();
                }
                let line = String::from_utf8_lossy(&line_bytes);
                if line.is_empty() {
                    if !event_data_lines.is_empty() {
                        let joined = event_data_lines.join("\n");
                        event_data_lines.clear();
                        if acc.process_event(&joined, now_ns, cancel) {
                            stop_early = true;
                            break;
                        }
                    }
                } else if let Some(rest) = line.strip_prefix("data:") {
                    let trimmed_leading = rest.strip_prefix(' ').unwrap_or(rest);
                    event_data_lines.push(trimmed_leading.to_string());
                }
            }

            if stop_early || acc.saw_done || acc.cancelled_phase.is_some() {
                break;
            }
        }

        // Flush any trailing SSE event without a final blank line
        if !acc.saw_done && acc.cancelled_phase.is_none() && !event_data_lines.is_empty() {
            let now_ns = run_start.elapsed().as_nanos() as u64;
            let joined = event_data_lines.join("\n");
            let _ = acc.process_event(&joined, now_ns, cancel);
        }

        if let Some(phase) = acc.cancelled_phase {
            drop(body);
            conn_task.abort();
            let t_done_ns = run_start.elapsed().as_nanos() as u64;
            let mut rec = make_error_record(
                item,
                session_id,
                turn_index,
                (t_scheduled_ns, t_dispatch_ns, t_done_ns),
                RequestOutcome::ClientCancelled,
                Vec::new(),
            );
            rec.t_tcp_connected_ns = t_tcp_connected_ns;
            rec.t_request_sent_ns = t_request_sent_ns;
            rec.t_headers_recv_ns = t_headers_recv_ns;
            rec.t_first_sse_ns = acc.t_first_sse_ns;
            rec.t_first_think_ns = acc.t_first_think_ns;
            rec.t_first_content_ns = acc.t_first_content_ns;
            rec.reasoning_tokens_client = acc.think_counter.total_tokens();
            rec.content_tokens_client = acc.content_counter.total_tokens();
            rec.cancel_phase = Some(phase);
            return Ok((rec, acc.visible_text, Vec::new()));
        }

        let (rem_r, rem_c) = acc.splitter.flush();
        if !rem_r.is_empty() {
            let _ = acc.think_counter.push_delta(&rem_r);
        }
        if !rem_c.is_empty() {
            acc.visible_text.push_str(&rem_c);
            let _ = acc.content_counter.push_delta(&rem_c);
        }

        let t_done_ns = run_start.elapsed().as_nanos() as u64;
        let observed_tools: Vec<ObservedToolCall> = acc.tool_acc.into_values().collect();
        let reasoning_tokens_client = acc.think_counter.total_tokens();
        let content_tokens_client = acc.content_counter.total_tokens();
        let total_client_tokens = reasoning_tokens_client + content_tokens_client;

        let mut validation_errors = Vec::new();
        let outcome = if timed_out {
            validation_errors.push("stream read timed out".into());
            RequestOutcome::Timeout
        } else if let Some(err) = acc.sse_error_msg {
            validation_errors.push(format!("SSE error event: {err}"));
            RequestOutcome::SseErrorEvent
        } else if !acc.saw_done || acc.finish_reason.is_none() {
            validation_errors.push("stream ended before [DONE] or finish_reason".into());
            RequestOutcome::PartialStream
        } else if acc.finish_reason.as_deref() == Some("length") {
            validation_errors.push("truncated with finish_reason='length'".into());
            RequestOutcome::TruncatedLength
        } else if acc.visible_text.trim().is_empty() && observed_tools.is_empty() {
            validation_errors.push("empty visible output and no tool calls".into());
            RequestOutcome::EmptyOutput
        } else if skip_validation {
            RequestOutcome::OkValid
        } else {
            let vr = validate_expected(
                &item.expected,
                &acc.visible_text,
                &item.tools,
                &observed_tools,
            );
            if vr.passed {
                RequestOutcome::OkValid
            } else {
                validation_errors = vr.errors;
                RequestOutcome::OkValidationFailed
            }
        };

        let ttft_content_ms = acc
            .t_first_content_ns
            .map(|t| (t.saturating_sub(t_request_sent_ns) as f64) / 1_000_000.0);
        let ttft_content_e2e_ms = acc
            .t_first_content_ns
            .map(|t| (t.saturating_sub(t_scheduled_ns) as f64) / 1_000_000.0);
        let ttft_think_ms = acc
            .t_first_think_ns
            .map(|t| (t.saturating_sub(t_request_sent_ns) as f64) / 1_000_000.0);

        let t_first_any_ns = match (acc.t_first_think_ns, acc.t_first_content_ns) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        };

        // P2-10: Use server `usage.completion_tokens` when provided (>= 2) for TPOT denominator,
        // falling back to client count, and audit token discrepancy via `audit_token_counts`.
        let tpot_denom_tokens = acc
            .completion_tokens_server
            .filter(|&n| n >= 2)
            .unwrap_or(total_client_tokens);
        let token_audit = acc
            .completion_tokens_server
            .map(|srv| audit_token_counts(total_client_tokens, srv, TokenizerMode::ProxyOnly));

        let tpot_ms = if tpot_denom_tokens >= 2 {
            t_first_any_ns.map(|t0| {
                ((t_done_ns.saturating_sub(t0) as f64) / 1_000_000.0)
                    / ((tpot_denom_tokens - 1) as f64)
            })
        } else {
            None
        };
        let tpot_content_ms = if content_tokens_client >= 2 {
            acc.t_first_content_ns.map(|t0| {
                ((t_done_ns.saturating_sub(t0) as f64) / 1_000_000.0)
                    / ((content_tokens_client - 1) as f64)
            })
        } else {
            None
        };

        let stream_summary = compute_stream_metrics(
            &acc.chunks,
            t_first_any_ns.unwrap_or(t_done_ns),
            acc.t_first_content_ns.unwrap_or(t_done_ns),
            t_done_ns,
        );

        let prompt_len = acc
            .prompt_tokens_server
            .unwrap_or(item.calibrated_prompt_tokens);
        let slo_pass_interactive =
            request_slo_pass(outcome, prompt_len, ttft_content_ms, tpot_ms, 450.0, 40.0);
        let slo_pass_standard =
            request_slo_pass(outcome, prompt_len, ttft_content_ms, tpot_ms, 1000.0, 100.0);
        let slo_pass_relaxed =
            request_slo_pass(outcome, prompt_len, ttft_content_ms, tpot_ms, 2000.0, 200.0);

        let rec = RequestRecord {
            scenario: item.scenario.clone(),
            category: item.category,
            item_id: item.item_id,
            session_id,
            turn_index,
            reasoning_effort_sent: item.template.reasoning_effort,
            t_scheduled_ns,
            t_dispatch_ns,
            t_tcp_connected_ns,
            t_request_sent_ns,
            t_headers_recv_ns,
            t_first_sse_ns: acc.t_first_sse_ns,
            t_first_think_ns: acc.t_first_think_ns,
            t_first_content_ns: acc.t_first_content_ns,
            t_done_ns,
            prompt_tokens_calibrated: item.calibrated_prompt_tokens,
            prompt_tokens_server: acc.prompt_tokens_server,
            reasoning_tokens_client,
            reasoning_tokens_server: acc.reasoning_tokens_server,
            content_tokens_client,
            completion_tokens_server: acc.completion_tokens_server,
            cached_tokens_server: acc.cached_tokens_server,
            finish_reason: acc.finish_reason,
            outcome,
            validation_errors,
            ttft_content_ms,
            ttft_content_e2e_ms,
            ttft_think_ms,
            tpot_ms,
            tpot_content_ms,
            burst_ratio: stream_summary.burst_ratio,
            stall_count: stream_summary.stall_count,
            tool_call_gap_count: stream_summary.tool_call_gap_count,
            longest_stall_ms: stream_summary.longest_stall_ms,
            pct_content_windows_ge_10tps: stream_summary.pct_content_windows_ge_10tps,
            pct_all_windows_ge_10tps: stream_summary.pct_all_windows_ge_10tps,
            min_1s_tok_s: stream_summary.min_1s_tok_s,
            slo_pass_interactive,
            slo_pass_standard,
            slo_pass_relaxed,
            cancel_phase: None,
            server_reported_wasted_prefill_tokens: None,
            token_audit_rel_diff: token_audit.as_ref().map(|a| a.rel_diff),
            token_audit_mismatch: token_audit.as_ref().is_some_and(|a| a.mismatch),
        };

        Ok((rec, acc.visible_text, observed_tools))
    }
}

struct SseAccumulator {
    splitter: InlineThinkSplitter,
    think_counter: CumulativeTokenCounter,
    content_counter: CumulativeTokenCounter,
    reasoning_text: String,
    visible_text: String,
    tool_acc: BTreeMap<usize, ObservedToolCall>,
    chunks: Vec<ChunkTiming>,
    t_first_sse_ns: Option<u64>,
    t_first_think_ns: Option<u64>,
    t_first_content_ns: Option<u64>,
    saw_done: bool,
    sse_error_msg: Option<String>,
    finish_reason: Option<String>,
    prompt_tokens_server: Option<usize>,
    completion_tokens_server: Option<usize>,
    reasoning_tokens_server: Option<usize>,
    cached_tokens_server: Option<usize>,
    cancelled_phase: Option<String>,
}

impl SseAccumulator {
    fn new() -> Self {
        Self {
            splitter: InlineThinkSplitter::new(),
            think_counter: CumulativeTokenCounter::new(TokenizerMode::ProxyOnly),
            content_counter: CumulativeTokenCounter::new(TokenizerMode::ProxyOnly),
            reasoning_text: String::new(),
            visible_text: String::new(),
            tool_acc: BTreeMap::new(),
            chunks: Vec::new(),
            t_first_sse_ns: None,
            t_first_think_ns: None,
            t_first_content_ns: None,
            saw_done: false,
            sse_error_msg: None,
            finish_reason: None,
            prompt_tokens_server: None,
            completion_tokens_server: None,
            reasoning_tokens_server: None,
            cached_tokens_server: None,
            cancelled_phase: None,
        }
    }

    fn process_event(&mut self, payload: &str, now_ns: u64, cancel: CancelMode) -> bool {
        let payload = payload.trim();
        if payload.is_empty() {
            return false;
        }
        if self.t_first_sse_ns.is_none() {
            self.t_first_sse_ns = Some(now_ns);
        }
        if payload == "[DONE]" {
            self.saw_done = true;
            return true;
        }

        let Ok(val) = serde_json::from_str::<serde_json::Value>(payload) else {
            return false;
        };

        // Only treat non-null `error` field as an SSE error event (ignore `"error": null`)
        if let Some(err_obj) = val.get("error").filter(|e| !e.is_null()) {
            self.sse_error_msg = Some(err_obj.to_string());
            return false;
        }

        if let Some(usage) = val.get("usage").filter(|u| u.is_object()) {
            self.prompt_tokens_server = usage
                .get("prompt_tokens")
                .and_then(|v| v.as_u64())
                .map(|x| x as usize);
            self.completion_tokens_server = usage
                .get("completion_tokens")
                .and_then(|v| v.as_u64())
                .map(|x| x as usize);
            self.cached_tokens_server = usage
                .get("prompt_tokens_details")
                .and_then(|d| d.get("cached_tokens"))
                .and_then(|v| v.as_u64())
                .map(|x| x as usize);
            self.reasoning_tokens_server = usage
                .get("completion_tokens_details")
                .and_then(|d| d.get("reasoning_tokens"))
                .and_then(|v| v.as_u64())
                .map(|x| x as usize);
        }

        if let Some(choice) = val
            .get("choices")
            .and_then(|c| c.as_array())
            .and_then(|a| a.first())
        {
            if let Some(fr) = choice.get("finish_reason").and_then(|v| v.as_str()) {
                self.finish_reason = Some(fr.to_string());
            }
            if let Some(delta) = choice.get("delta") {
                if let Some(rc) = delta.get("reasoning_content").and_then(|v| v.as_str())
                    && !rc.is_empty()
                {
                    self.reasoning_text.push_str(rc);
                    if self.t_first_think_ns.is_none() && rc.chars().any(|c| !c.is_whitespace()) {
                        self.t_first_think_ns = Some(now_ns);
                    }
                    let inc = self.think_counter.push_delta(rc);
                    if inc > 0 {
                        self.chunks.push(ChunkTiming {
                            arrival_ns: now_ns,
                            tokens: inc,
                            is_content: false,
                            is_tool_call: false,
                        });
                    }
                }

                if let Some(ct) = delta.get("content").and_then(|v| v.as_str())
                    && !ct.is_empty()
                {
                    let ev = self.splitter.push_streaming(ct);
                    if ev.orphan_close_triggered && !self.visible_text.is_empty() {
                        self.reasoning_text.push_str(&self.visible_text);
                        self.visible_text.clear();
                        if self.t_first_think_ns.is_none() {
                            self.t_first_think_ns = self.t_first_content_ns.or(Some(now_ns));
                        }
                        self.t_first_content_ns = None;
                        for ch in &mut self.chunks {
                            if !ch.is_tool_call {
                                ch.is_content = false;
                            }
                        }
                        self.think_counter.reset_from_text(&self.reasoning_text);
                        self.content_counter.reset_from_text("");
                    }
                    if !ev.reasoning.is_empty() {
                        self.reasoning_text.push_str(&ev.reasoning);
                        if self.t_first_think_ns.is_none()
                            && ev.reasoning.chars().any(|c| !c.is_whitespace())
                        {
                            self.t_first_think_ns = Some(now_ns);
                        }
                        let inc = self.think_counter.push_delta(&ev.reasoning);
                        if inc > 0 {
                            self.chunks.push(ChunkTiming {
                                arrival_ns: now_ns,
                                tokens: inc,
                                is_content: false,
                                is_tool_call: false,
                            });
                        }
                    }
                    if !ev.content.is_empty() {
                        self.visible_text.push_str(&ev.content);
                        if self.t_first_content_ns.is_none()
                            && ev.content.chars().any(|c| !c.is_whitespace())
                        {
                            self.t_first_content_ns = Some(now_ns);
                        }
                        let inc = self.content_counter.push_delta(&ev.content);
                        if inc > 0 {
                            self.chunks.push(ChunkTiming {
                                arrival_ns: now_ns,
                                tokens: inc,
                                is_content: true,
                                is_tool_call: false,
                            });
                        }
                    }
                }

                if let Some(tcs) = delta.get("tool_calls").and_then(|v| v.as_array()) {
                    for tc in tcs {
                        let idx = tc.get("index").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                        let entry = self
                            .tool_acc
                            .entry(idx)
                            .or_insert_with(|| ObservedToolCall {
                                id: String::new(),
                                name: String::new(),
                                arguments_raw: String::new(),
                            });
                        if let Some(id) = tc.get("id").and_then(|v| v.as_str()) {
                            entry.id = id.to_string();
                        }
                        if let Some(fn_obj) = tc.get("function") {
                            if let Some(name) = fn_obj.get("name").and_then(|v| v.as_str()) {
                                entry.name.push_str(name);
                            }
                            if let Some(args) = fn_obj.get("arguments").and_then(|v| v.as_str()) {
                                entry.arguments_raw.push_str(args);
                                let inc = self.content_counter.push_delta(args);
                                if self.t_first_content_ns.is_none() {
                                    self.t_first_content_ns = Some(now_ns);
                                }
                                self.chunks.push(ChunkTiming {
                                    arrival_ns: now_ns,
                                    tokens: inc.max(1),
                                    is_content: true,
                                    is_tool_call: true,
                                });
                            }
                        }
                    }
                }
            }
        }

        if let CancelMode::AfterTokens { tokens, tcp_rst } = cancel {
            let seen_toks = self.think_counter.total_tokens() + self.content_counter.total_tokens();
            if seen_toks >= tokens {
                self.cancelled_phase = Some(if tcp_rst {
                    "mid_decode_tcp_rst".to_string()
                } else {
                    "mid_decode_clean".to_string()
                });
                return true;
            }
        }
        false
    }
}

fn make_error_record(
    item: &WorkloadItem,
    session_id: Option<String>,
    turn_index: usize,
    times_ns: (u64, u64, u64),
    outcome: RequestOutcome,
    validation_errors: Vec<String>,
) -> RequestRecord {
    let (t_scheduled_ns, t_dispatch_ns, t_done_ns) = times_ns;
    RequestRecord {
        scenario: item.scenario.clone(),
        category: item.category,
        item_id: item.item_id,
        session_id,
        turn_index,
        reasoning_effort_sent: item.template.reasoning_effort,
        t_scheduled_ns,
        t_dispatch_ns,
        t_tcp_connected_ns: t_done_ns,
        t_request_sent_ns: t_done_ns,
        t_headers_recv_ns: t_done_ns,
        t_first_sse_ns: None,
        t_first_think_ns: None,
        t_first_content_ns: None,
        t_done_ns,
        prompt_tokens_calibrated: item.calibrated_prompt_tokens,
        prompt_tokens_server: None,
        reasoning_tokens_client: 0,
        reasoning_tokens_server: None,
        content_tokens_client: 0,
        completion_tokens_server: None,
        cached_tokens_server: None,
        finish_reason: None,
        outcome,
        validation_errors,
        ttft_content_ms: None,
        ttft_content_e2e_ms: None,
        ttft_think_ms: None,
        tpot_ms: None,
        tpot_content_ms: None,
        burst_ratio: 0.0,
        stall_count: 0,
        tool_call_gap_count: 0,
        longest_stall_ms: 0.0,
        pct_content_windows_ge_10tps: 0.0,
        pct_all_windows_ge_10tps: 0.0,
        min_1s_tok_s: 0.0,
        slo_pass_interactive: false,
        slo_pass_standard: false,
        slo_pass_relaxed: false,
        cancel_phase: None,
        server_reported_wasted_prefill_tokens: None,
        token_audit_rel_diff: None,
        token_audit_mismatch: false,
    }
}

/// Configurable OpenAI Realtime-style dialect table supporting `input_buffer.*` and `input_text_buffer.*`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RealtimeDialect {
    pub buffer_append: String,
    pub buffer_append_alias: String,
    pub buffer_set: String,
    pub buffer_clear: String,
    pub buffer_commit: String,
}

impl Default for RealtimeDialect {
    fn default() -> Self {
        Self {
            buffer_append: "input_buffer.append".into(),
            buffer_append_alias: "input_text_buffer.append".into(),
            buffer_set: "input_buffer.set".into(),
            buffer_clear: "input_buffer.clear".into(),
            buffer_commit: "input_buffer.commit".into(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum RealtimeConnectOutcome {
    Connected {
        path: String,
        capabilities: Vec<String>,
    },
    FallbackHttpSse {
        reason: String,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RealtimeTurnOutcome {
    pub status: String,
    pub visible_text: String,
    pub reasoning_text: String,
    pub ttft_from_commit_ms: Option<f64>,
    pub server_reported_wasted_prefill_tokens: Option<usize>,
    pub server_reported_discarded_tokens: Option<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum DeterminismCheck {
    Deterministic,
    Nondeterministic { first_diff_tok: usize },
}

pub fn check_self_determinism(run1_text: &str, run2_text: &str) -> DeterminismCheck {
    let t1: Vec<&str> = run1_text.split_whitespace().collect();
    let t2: Vec<&str> = run2_text.split_whitespace().collect();
    for (idx, (a, b)) in t1.iter().zip(t2.iter()).enumerate() {
        if a != b {
            return DeterminismCheck::Nondeterministic {
                first_diff_tok: idx,
            };
        }
    }
    if t1.len() != t2.len() {
        return DeterminismCheck::Nondeterministic {
            first_diff_tok: t1.len().min(t2.len()),
        };
    }
    DeterminismCheck::Deterministic
}

pub struct RealtimeTextAdapter {
    pub base_url: String,
    pub model: String,
    pub ws_path: Option<String>,
    pub ws_subprotocol: Option<String>,
    pub dialect: RealtimeDialect,
    ws: Option<WebSocketStream<MaybeTlsStream<TcpStream>>>,
    next_event_id: u64,
    pub capabilities: Vec<String>,
    pub read_timeout: Duration,
}

impl RealtimeTextAdapter {
    pub fn new(
        base_url: String,
        model: String,
        ws_path: Option<String>,
        ws_subprotocol: Option<String>,
        dialect: RealtimeDialect,
    ) -> Self {
        Self {
            base_url,
            model,
            ws_path,
            ws_subprotocol,
            dialect,
            ws: None,
            next_event_id: 1,
            capabilities: Vec::new(),
            read_timeout: Duration::from_secs(10),
        }
    }

    fn next_evt_id(&mut self) -> String {
        let id = self.next_event_id;
        self.next_event_id += 1;
        format!("cli_{id:06}")
    }

    /// Probes `/v1/realtime` then `/v1/ws` (or `--ws-path`).
    /// Falls back cleanly to HTTP/SSE STRICTLY on HTTP 404/405/426/501.
    /// Returns `Err` on HTTP 500, connection refused, or network timeout (never silently hides failures!).
    pub async fn connect_or_fallback(&mut self) -> Result<RealtimeConnectOutcome> {
        let ws_base = if let Some(rest) = self.base_url.strip_prefix("https://") {
            format!("wss://{rest}")
        } else if let Some(rest) = self.base_url.strip_prefix("http://") {
            format!("ws://{rest}")
        } else {
            self.base_url.clone()
        };
        let ws_base = ws_base.trim_end_matches('/');

        let paths: Vec<String> = match &self.ws_path {
            Some(p) => vec![p.clone()],
            None => vec!["/v1/realtime".to_string(), "/v1/ws".to_string()],
        };

        let mut fallback_reasons = Vec::new();
        for path in paths {
            let full_url = format!("{ws_base}{path}?model={}", self.model);
            let mut req = full_url
                .as_str()
                .into_client_request()
                .with_context(|| format!("invalid WS URL '{full_url}'"))?;
            if let Some(ref subproto) = self.ws_subprotocol
                && let Ok(val) = subproto.parse()
            {
                req.headers_mut().insert("Sec-WebSocket-Protocol", val);
            }

            match timeout(Duration::from_secs(3), tokio_tungstenite::connect_async(req)).await {
                Ok(Ok((mut stream, _resp))) => {
                    let mut caps = Vec::new();
                    if let Ok(Some(Ok(Message::Text(txt)))) =
                        timeout(Duration::from_secs(2), stream.next()).await
                        && let Ok(v) = serde_json::from_str::<serde_json::Value>(&txt)
                        && v.get("type").and_then(|t| t.as_str()) == Some("session.created")
                        && let Some(arr) = v.get("capabilities").and_then(|c| c.as_array())
                    {
                        caps = arr
                            .iter()
                            .filter_map(|x| x.as_str().map(String::from))
                            .collect();
                    }
                    self.capabilities = caps.clone();
                    self.ws = Some(stream);
                    return Ok(RealtimeConnectOutcome::Connected {
                        path,
                        capabilities: caps,
                    });
                }
                Ok(Err(WsError::Http(resp))) => {
                    let code = resp.status().as_u16();
                    if matches!(code, 404 | 405 | 426 | 501) {
                        fallback_reasons.push(format!("{path}: HTTP {code}"));
                        continue;
                    }
                    bail!("WebSocket handshake failed with non-fallback HTTP {code} on {path}");
                }
                Ok(Err(e)) => {
                    bail!("WebSocket transport error on {path}: {e}");
                }
                Err(_) => {
                    bail!("WebSocket connect timed out on {path}");
                }
            }
        }

        Ok(RealtimeConnectOutcome::FallbackHttpSse {
            reason: fallback_reasons.join("; "),
        })
    }

    async fn send_json(&mut self, val: serde_json::Value) -> Result<()> {
        let ws = self
            .ws
            .as_mut()
            .ok_or_else(|| anyhow!("WebSocket not connected"))?;
        ws.send(Message::Text(val.to_string().into())).await?;
        Ok(())
    }

    pub async fn run_live_typing_turn(
        &mut self,
        item: &WorkloadItem,
        run_start: Instant,
        with_edit: bool,
        with_abandon_first: bool,
    ) -> Result<RealtimeTurnOutcome> {
        let ev_id = self.next_evt_id();
        self.send_json(serde_json::json!({
            "event_id": ev_id,
            "type": "session.update",
            "session": {
                "model": self.model,
                "instructions": item.system_prompt,
                "reasoning_effort": item.template.reasoning_effort.as_str(),
                "max_output_tokens": item.template.max_completion_tokens,
                "temperature": item.template.temperature,
                "live_typing": { "enabled": true }
            }
        }))
        .await?;

        let mut discarded_tokens: Option<usize> = None;

        if with_abandon_first {
            let e1 = self.next_evt_id();
            self.send_json(serde_json::json!({
                "event_id": e1,
                "type": self.dialect.buffer_append,
                "revision": 1,
                "delta": "Abandoned preliminary draft text for supply audit."
            }))
            .await?;
            let e2 = self.next_evt_id();
            self.send_json(serde_json::json!({
                "event_id": e2,
                "type": self.dialect.buffer_clear
            }))
            .await?;
        }

        let midpoint = item.user_prompt.len() / 2;
        let split_at = (0..=midpoint)
            .rev()
            .find(|&i| item.user_prompt.is_char_boundary(i))
            .unwrap_or(0);
        let first_half = &item.user_prompt[..split_at];

        let e_app = self.next_evt_id();
        self.send_json(serde_json::json!({
            "event_id": e_app,
            "type": self.dialect.buffer_append,
            "revision": 2,
            "delta": first_half
        }))
        .await?;

        if with_edit {
            let e_set = self.next_evt_id();
            self.send_json(serde_json::json!({
                "event_id": e_set,
                "type": self.dialect.buffer_set,
                "revision": 3,
                "text": item.user_prompt
            }))
            .await?;
        } else {
            let e_app2 = self.next_evt_id();
            self.send_json(serde_json::json!({
                "event_id": e_app2,
                "type": self.dialect.buffer_append,
                "revision": 3,
                "delta": &item.user_prompt[split_at..]
            }))
            .await?;
        }

        let e_commit = self.next_evt_id();
        self.send_json(serde_json::json!({
            "event_id": e_commit,
            "type": self.dialect.buffer_commit,
            "revision": 4,
            "text": item.user_prompt
        }))
        .await?;
        let t_commit_ns = run_start.elapsed().as_nanos() as u64;

        let e_resp = self.next_evt_id();
        self.send_json(serde_json::json!({
            "event_id": e_resp,
            "type": "response.create",
            "response": {
                "max_output_tokens": item.template.max_completion_tokens,
                "temperature": item.template.temperature
            }
        }))
        .await?;
        let t_anchor_ns = t_commit_ns.max(run_start.elapsed().as_nanos() as u64);

        self.read_realtime_response(run_start, t_anchor_ns, &mut discarded_tokens, false)
            .await
    }

    /// Real mid-stream cancellation: sends `response.create` FIRST, waits for `response.created`
    /// (capturing active `response_id`), then sends `response.cancel { response_id }` mid-stream
    /// and waits for `response.done { response: { status: "cancelled" } }`.
    pub async fn run_cancelled_turn(
        &mut self,
        item: &WorkloadItem,
        run_start: Instant,
    ) -> Result<RealtimeTurnOutcome> {
        let e_resp = self.next_evt_id();
        self.send_json(serde_json::json!({
            "event_id": e_resp,
            "type": "response.create",
            "response": {
                "max_output_tokens": item.template.max_completion_tokens,
                "temperature": item.template.temperature
            }
        }))
        .await?;
        let t_anchor_ns = run_start.elapsed().as_nanos() as u64;
        let mut discarded = None;
        self.read_realtime_response(run_start, t_anchor_ns, &mut discarded, true)
            .await
    }

    async fn read_realtime_response(
        &mut self,
        run_start: Instant,
        t_anchor_ns: u64,
        discarded_tokens: &mut Option<usize>,
        cancel_after_created: bool,
    ) -> Result<RealtimeTurnOutcome> {
        let mut visible_text = String::new();
        let mut reasoning_text = String::new();
        let mut t_first_content_ns: Option<u64> = None;
        let mut wasted_prefill: Option<usize> = None;
        let final_status: String;
        let mut cancel_sent = false;

        loop {
            let next_msg = {
                let ws = self
                    .ws
                    .as_mut()
                    .ok_or_else(|| anyhow!("WebSocket not connected"))?;
                timeout(self.read_timeout, ws.next()).await
            };

            let msg = match next_msg {
                Ok(Some(Ok(m))) => m,
                Ok(Some(Err(_))) | Ok(None) => {
                    final_status = "disconnected".to_string();
                    break;
                }
                Err(_) => {
                    final_status = "timeout".to_string();
                    break;
                }
            };

            let Message::Text(txt) = msg else {
                if matches!(msg, Message::Close(_)) {
                    final_status = "disconnected".to_string();
                    break;
                }
                continue;
            };
            let Ok(v) = serde_json::from_str::<serde_json::Value>(&txt) else {
                continue;
            };
            let ev_type = v.get("type").and_then(|t| t.as_str()).unwrap_or("");
            let now_ns = run_start.elapsed().as_nanos() as u64;

            match ev_type {
                "input_buffer.cleared" | "input_text_buffer.cleared" => {
                    *discarded_tokens = v
                        .get("discarded_prefill_tokens")
                        .and_then(|x| x.as_u64())
                        .map(|x| x as usize);
                }
                "input_buffer.committed" | "input_text_buffer.committed" => {
                    wasted_prefill = v
                        .get("wasted_prefill_tokens")
                        .and_then(|x| x.as_u64())
                        .map(|x| x as usize);
                }
                "response.created" => {
                    if cancel_after_created && !cancel_sent {
                        let active_id = v
                            .get("response")
                            .and_then(|r| r.get("id"))
                            .and_then(|s| s.as_str())
                            .or_else(|| v.get("response_id").and_then(|s| s.as_str()))
                            .map(String::from);
                        let e_cancel = self.next_evt_id();
                        let mut cancel_msg = serde_json::json!({
                            "event_id": e_cancel,
                            "type": "response.cancel"
                        });
                        if let Some(rid) = active_id {
                            cancel_msg["response_id"] = serde_json::json!(rid);
                        }
                        self.send_json(cancel_msg).await?;
                        cancel_sent = true;
                    }
                }
                "response.reasoning_text.delta" => {
                    if let Some(d) = v.get("delta").and_then(|x| x.as_str()) {
                        reasoning_text.push_str(d);
                    }
                }
                "response.output_text.delta" => {
                    if let Some(d) = v.get("delta").and_then(|x| x.as_str()) {
                        if t_first_content_ns.is_none() && d.chars().any(|c| !c.is_whitespace()) {
                            t_first_content_ns = Some(now_ns);
                        }
                        visible_text.push_str(d);
                    }
                }
                "response.output_item.added"
                | "response.output_item.done"
                | "response.content_part.added"
                | "response.content_part.done"
                | "session.updated"
                | "input_buffer.ack"
                | "response.output_text.done"
                | "response.reasoning_text.done"
                | "response.function_call_arguments.delta"
                | "response.function_call_arguments.done" => {}
                "response.done" => {
                    // Missing response.status MUST produce "failed", never silently "completed"
                    final_status = v
                        .get("response")
                        .and_then(|r| r.get("status"))
                        .and_then(|s| s.as_str())
                        .or_else(|| v.get("status").and_then(|s| s.as_str()))
                        .unwrap_or("failed")
                        .to_string();
                    break;
                }
                "response.cancelled" => {
                    final_status = "cancelled".to_string();
                    break;
                }
                "error" => {
                    final_status = "failed".to_string();
                    break;
                }
                _ => {}
            }
        }

        // P2-1: Force ttft_from_commit_ms = None whenever a WS turn fails/times out/disconnects
        let ttft_from_commit_ms = if final_status == "completed" {
            t_first_content_ns.map(|t| (t.saturating_sub(t_anchor_ns) as f64) / 1_000_000.0)
        } else {
            None
        };

        Ok(RealtimeTurnOutcome {
            status: final_status,
            visible_text,
            reasoning_text,
            ttft_from_commit_ms,
            server_reported_wasted_prefill_tokens: wasted_prefill,
            server_reported_discarded_tokens: *discarded_tokens,
        })
    }

    /// Runs a standard non-speculative WS turn (full prompt appended at commit time) for W1/W2/W5-OFF.
    pub async fn run_standard_turn(
        &mut self,
        item: &WorkloadItem,
        run_start: Instant,
    ) -> Result<RealtimeTurnOutcome> {
        let ev_id = self.next_evt_id();
        self.send_json(serde_json::json!({
            "event_id": ev_id,
            "type": "session.update",
            "session": {
                "model": self.model,
                "instructions": item.system_prompt,
                "reasoning_effort": item.template.reasoning_effort.as_str(),
                "max_output_tokens": item.template.max_completion_tokens,
                "temperature": item.template.temperature,
                "live_typing": { "enabled": false }
            }
        }))
        .await?;
        let e_commit = self.next_evt_id();
        self.send_json(serde_json::json!({
            "event_id": e_commit,
            "type": self.dialect.buffer_commit,
            "revision": 1,
            "text": item.user_prompt
        }))
        .await?;
        let t_commit_ns = run_start.elapsed().as_nanos() as u64;
        let e_resp = self.next_evt_id();
        self.send_json(serde_json::json!({
            "event_id": e_resp,
            "type": "response.create",
            "response": {
                "max_output_tokens": item.template.max_completion_tokens,
                "temperature": item.template.temperature
            }
        }))
        .await?;
        let t_anchor_ns = t_commit_ns.max(run_start.elapsed().as_nanos() as u64);
        let mut discarded = None;
        self.read_realtime_response(run_start, t_anchor_ns, &mut discarded, false)
            .await
    }
}
