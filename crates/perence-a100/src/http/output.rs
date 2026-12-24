use std::{
    collections::HashSet,
    convert::Infallible,
    sync::{
        Arc, OnceLock,
        atomic::{AtomicU64, Ordering},
    },
    time::{Instant, SystemTime, UNIX_EPOCH},
};

use axum::{
    Json,
    body::{Body, Bytes},
    http::{StatusCode, header},
    response::{IntoResponse, Response},
};
use futures_util::stream;
use qwen4_server::{
    live_server::protocol::{
        StreamDeltaPayload, StreamToolCallDelta, StreamToolCallFunctionDelta, TokenStreamConsumer,
    },
    qwen4_chat::StreamParseOutput,
    qwen4_tokenizer::Qwen4Tokenizer,
};
use serde_json::{Value, json};

use super::{Event, Inbox, Job};

static NEXT_ID: AtomicU64 = AtomicU64::new(1);

pub(super) fn next_id() -> u64 {
    NEXT_ID.fetch_add(1, Ordering::Relaxed)
}

pub(super) struct Generation {
    pub rx: Inbox,
    model: &'static str,
    pub id: String,
    pub stream: bool,
    pub cached: usize,
    consumer: TokenStreamConsumer<Arc<Qwen4Tokenizer>>,
    created: u64,
    submitted: Instant,
    first: Option<Instant>,
    prompt: usize,
    tokens: usize,
    reasoning: usize,
    thinking: bool,
    open: Option<i32>,
    close: Option<i32>,
    stats: Option<(usize, usize, usize)>,
    include_usage: bool,
    seen_tools: HashSet<String>,
    next_tool: usize,
    finished: bool,
}

#[derive(Default)]
pub(super) struct Message {
    pub reasoning: String,
    pub content: String,
    pub calls: Vec<Value>,
}

impl Message {
    pub fn push(&mut self, parsed: StreamParseOutput) {
        self.reasoning.push_str(&parsed.reasoning_content);
        self.content.push_str(&parsed.content);
        for call in parsed.tool_calls {
            self.calls.push(json!({"type":"function","id":call.id,"function":{"name":call.name,"arguments":call.arguments_json}}));
        }
    }

    pub fn into_json(self) -> Value {
        let mut msg = json!({"role":"assistant","content":self.content});
        if !self.reasoning.is_empty() {
            msg["reasoning_content"] = Value::String(self.reasoning);
        }
        if !self.calls.is_empty() {
            if msg["content"] == "" {
                msg["content"] = Value::Null;
            }
            msg["tool_calls"] = Value::Array(self.calls);
        }
        msg
    }
}

pub(super) struct Step {
    pub parsed: StreamParseOutput,
    pub finish: Option<&'static str>,
}

impl Generation {
    pub fn new(
        job: &Job,
        rx: Inbox,
        consumer: TokenStreamConsumer<Arc<Qwen4Tokenizer>>,
        stream: bool,
        include_usage: bool,
        tok: &Qwen4Tokenizer,
        model: &'static str,
    ) -> Self {
        Self {
            model,
            rx,
            stream,
            include_usage,
            consumer,
            prompt: job.tokens.len(),
            cached: 0,
            tokens: 0,
            reasoning: 0,
            thinking: job.thinking_open,
            open: tok.think_open_id(),
            close: tok.think_close_id(),
            stats: None,
            id: format!("chatcmpl-{}", next_id()),
            submitted: Instant::now(),
            first: None,
            created: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs(),
            seen_tools: HashSet::new(),
            next_tool: 0,
            finished: false,
        }
    }

    pub fn usage(&self) -> Value {
        let mut details = json!({"reasoning_tokens":self.reasoning});
        if let Some((drafted, checked, accepted)) = self.stats {
            details["checked_prediction_tokens"] = json!(checked);
            details["accepted_prediction_tokens"] = json!(accepted);
            details["rejected_prediction_tokens"] = json!(drafted.saturating_sub(accepted));
        }
        let ttft = self
            .first
            .map(|t| t.duration_since(self.submitted).as_secs_f64() * 1000.);
        let decode_tps = self
            .first
            .map(|t| self.tokens.saturating_sub(1) as f64 / t.elapsed().as_secs_f64().max(1e-9));
        json!({"ttft_ms":ttft,"decode_tps":decode_tps,"prompt_tokens":self.prompt,"completion_tokens":self.tokens,"total_tokens":self.prompt+self.tokens,
            "prompt_tokens_details":{"cached_tokens":self.cached},"completion_tokens_details":details})
    }

    pub fn parse(&mut self, event: Option<Event>) -> Result<Step, String> {
        let mut parsed = StreamParseOutput::default();
        let stop = match event {
            None => return Err("inference worker disconnected before completion".into()),
            Some(Event::Error(msg)) => return Err(msg),
            Some(Event::Cached(n)) => {
                self.cached = n;
                None
            }
            Some(Event::Stats {
                drafted,
                checked,
                accepted,
            }) => {
                self.stats = Some((drafted, checked, accepted));
                None
            }
            Some(Event::Token(id)) => {
                self.first.get_or_insert_with(Instant::now);
                self.tokens += 1;
                if self.close == Some(id) {
                    self.thinking = false;
                } else if self.open == Some(id) {
                    self.thinking = true;
                } else if self.thinking {
                    self.reasoning += 1;
                }
                let (delta, stop) = self.consumer.push_token(id);
                parsed = delta;
                stop.then_some("stop")
            }
            Some(Event::Done {
                reason,
                cached_tokens,
            }) => {
                self.cached = cached_tokens;
                Some(match reason.as_str() {
                    "length" => "length",
                    "stop" => "stop",
                    "tool_calls" => "tool_calls",
                    "cancelled" => "cancelled",
                    other => return Err(format!("generation ended with {other}")),
                })
            }
        };
        let finish = stop.map(|reason| {
            self.rx.close();
            self.finished = true;
            let (tail, reason) = self.consumer.finish(reason);
            parsed.content.push_str(&tail.content);
            parsed.reasoning_content.push_str(&tail.reasoning_content);
            parsed.tool_call_deltas.extend(tail.tool_call_deltas);
            parsed.tool_calls.extend(tail.tool_calls);
            parsed.tool_call_errors.extend(tail.tool_call_errors);
            reason
        });
        if let Some(error) = parsed.tool_call_errors.first() {
            return Err(format!("invalid model tool call: {error}"));
        }
        if let Some(reason) = finish {
            static RECORD: OnceLock<bool> = OnceLock::new();
            if *RECORD.get_or_init(|| std::env::var_os("PERENCE_LOG_USAGE").is_some()) {
                let ns = SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_nanos();
                eprintln!(
                    "{}",
                    json!({"unix_ns":ns,"finish_reason":reason,"usage":self.usage()})
                );
            }
        }
        Ok(Step { parsed, finish })
    }

    pub async fn next(&mut self) -> Result<Step, String> {
        let event = self.rx.recv().await;
        self.parse(event)
    }

    pub async fn complete(mut self) -> Result<Response, String> {
        let mut msg = Message::default();
        let reason = loop {
            let step = self.next().await?;
            msg.push(step.parsed);
            if let Some(reason) = step.finish {
                break reason;
            }
        };
        let body = json!({"id":self.id,"object":"chat.completion","created":self.created,"model":self.model,
            "choices":[{"index":0,"message":msg.into_json(),"finish_reason":reason}],"usage":self.usage()});
        let mut response = Json(body).into_response();
        response
            .headers_mut()
            .insert("x-perence-cached-tokens", self.cached.into());
        Ok(response)
    }

    fn push_chunk(&self, out: &mut String, delta: StreamDeltaPayload, finish: Option<&str>) {
        let chunk = json!({"id":self.id,"object":"chat.completion.chunk","created":self.created,"model":self.model,
            "choices":[{"index":0,"delta":delta,"finish_reason":finish}]});
        frame(out, chunk);
    }

    fn serialize(&mut self, out: &mut String, step: Step) {
        let d = step.parsed;
        if !d.content.is_empty() || !d.reasoning_content.is_empty() {
            self.push_chunk(
                out,
                StreamDeltaPayload {
                    content: (!d.content.is_empty()).then_some(d.content),
                    reasoning_content: (!d.reasoning_content.is_empty())
                        .then_some(d.reasoning_content),
                    ..Default::default()
                },
                None,
            );
        }
        let mut tools = Vec::new();
        for t in d.tool_call_deltas {
            if let Some(id) = &t.id {
                self.seen_tools.insert(id.clone());
            }
            self.next_tool = self.next_tool.max(t.index + 1);
            tools.push(StreamToolCallDelta {
                index: t.index,
                kind: t.id.as_ref().map(|_| "function"),
                id: t.id,
                function: StreamToolCallFunctionDelta {
                    name: t.name,
                    arguments: t.arguments_delta,
                },
            });
        }
        for t in d.tool_calls {
            if self.seen_tools.remove(&t.id) {
                continue;
            }
            tools.push(StreamToolCallDelta {
                index: self.next_tool,
                kind: Some("function"),
                id: Some(t.id),
                function: StreamToolCallFunctionDelta {
                    name: Some(t.name),
                    arguments: t.arguments_json,
                },
            });
            self.next_tool += 1;
        }
        if !tools.is_empty() {
            self.push_chunk(
                out,
                StreamDeltaPayload {
                    tool_calls: Some(tools),
                    ..Default::default()
                },
                None,
            );
        }
        if step.finish.is_some() {
            self.push_chunk(out, StreamDeltaPayload::default(), step.finish);
            if self.include_usage {
                frame(
                    out,
                    json!({"id":self.id,"object":"chat.completion.chunk","created":self.created,"model":self.model,
                    "choices":[],"usage":self.usage()}),
                );
            }
            out.push_str("data: [DONE]\n\n");
        }
    }

    pub async fn sse(mut self) -> Result<Response, String> {
        let first = self.next().await?;
        let cached = self.cached;
        let mut intro = String::new();
        self.push_chunk(
            &mut intro,
            StreamDeltaPayload {
                role: Some("assistant"),
                ..Default::default()
            },
            None,
        );
        self.serialize(&mut intro, first);
        let stream = stream::unfold((self, intro), |(mut gen_state, mut buf)| async move {
            while buf.is_empty() || (gen_state.first.is_none() && !gen_state.finished) {
                if gen_state.finished {
                    return None;
                }
                match gen_state.next().await {
                    Ok(step) => gen_state.serialize(&mut buf, step),
                    Err(message) => {
                        gen_state.finished = true;
                        gen_state.rx.close();
                        frame(
                            &mut buf,
                            json!({"error":{"message":message,"type":"server_error"}}),
                        );
                        buf.push_str("data: [DONE]\n\n");
                    }
                }
            }
            Some((
                Ok::<Bytes, Infallible>(Bytes::from(buf)),
                (gen_state, String::new()),
            ))
        });
        let mut response = (
            StatusCode::OK,
            [
                (header::CONTENT_TYPE, "text/event-stream"),
                (header::CACHE_CONTROL, "no-cache, no-store"),
            ],
            Body::from_stream(stream),
        )
            .into_response();
        response
            .headers_mut()
            .insert("x-perence-cached-tokens", cached.into());
        Ok(response)
    }
}

fn frame(out: &mut String, chunk: Value) {
    out.push_str("data: ");
    out.push_str(&chunk.to_string());
    out.push_str("\n\n");
}
