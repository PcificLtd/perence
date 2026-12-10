// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Pcific Marketplaces Ltd

//! WebSocket incremental prefix prefill protocol (`/v1/ws/prefill`).
//!
//! Allows clients (such as OpenCode) to open a persistent WebSocket session before a request is
//! submitted:
//! 1. Send `{"type": "system", ...}` to prefill and cache the system prompt, tools, and prior
//!    conversation turns in GPU VRAM and the prefix cache.
//! 2. Stream `{"type": "draft", "text": "..."}` frames as the user types; the server holds back
//!    unstable trailing partial words so BPE tokenization remains an exact prefix of the final
//!    `/v1/chat/completions` request, and incrementally prefills only the newly committed tokens
//!    into hot GPU VRAM (`live_single_prefix`).

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use futures_util::{FutureExt, SinkExt, StreamExt};
use serde::{Deserialize, Serialize};
use tokio::io::{AsyncRead, AsyncWrite};
use tokio::sync::mpsc;
use tokio_tungstenite::WebSocketStream;
use tokio_tungstenite::tungstenite::Message as WsMessage;
use tokio_tungstenite::tungstenite::handshake::derive_accept_key;
use tokio_tungstenite::tungstenite::protocol::Role;

use crate::gpu_engine::PrefixPrefillStats;
use crate::qwen4_chat::{
    ChatEncodeOptions, ChatMessage, IM_END, IM_START, Qwen4ChatEncoder, ReasoningEffort,
    THINK_CLOSE, THINK_OPEN, ToolChoice, ToolDefinition,
};
use crate::qwen4_tokenizer::Qwen4Tokenizer;

pub const WS_PREFILL_PROTOCOL_VERSION: &str = "perence-ws-prefill-v2";
/// Default draft prefill threshold aligned to 1 exact FP8 KV page (`16` tokens).
pub const DEFAULT_MIN_DRAFT_DELTA_TOKENS: usize = qwen4_core::DEFAULT_PAGE_SIZE;
pub const DEFAULT_WS_CACHE_TTL_SECS: u64 = 600;

/// Client-to-server WebSocket JSON frame for `/v1/ws/prefill`, `/v1/ws`, and `/v1/ws/session`.
#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum WsPrefillClientMsg {
    /// Declare and prefill the system prompt (and optional prior history + tools).
    System {
        #[serde(default)]
        session_id: Option<String>,
        #[serde(default)]
        content: Option<String>,
        #[serde(default)]
        messages: Vec<ChatMessage>,
        #[serde(default)]
        tools: Option<Vec<ToolDefinition>>,
        #[serde(default)]
        reasoning_effort: Option<String>,
        #[serde(default)]
        enable_thinking: Option<bool>,
        #[serde(default)]
        preserve_thinking: Option<bool>,
        #[serde(default)]
        tool_choice: Option<serde_json::Value>,
        #[serde(default)]
        tenant_id: Option<String>,
        #[serde(default)]
        run_id: Option<String>,
        #[serde(default)]
        contract: Option<String>,
        #[serde(default)]
        cache_key: Option<String>,
        #[serde(default)]
        no_store: Option<bool>,
        #[serde(default)]
        cache_ttl_secs: Option<u64>,
    },
    /// Pre-encode and cache an attached image (e.g. a listing photo) while the user types.
    Image {
        #[serde(default)]
        session_id: Option<String>,
        #[serde(default)]
        url: Option<String>,
        #[serde(default)]
        sha256: Option<String>,
    },
    /// Incrementally prefill the user's in-progress draft text on top of the active base prefix.
    Draft {
        #[serde(default)]
        session_id: Option<String>,
        #[serde(default)]
        seq: Option<u64>,
        #[serde(default)]
        text: Option<String>,
        #[serde(default)]
        append: Option<String>,
        #[serde(default)]
        finalize: bool,
        #[serde(default)]
        min_delta_tokens: Option<usize>,
    },
    /// User pressed Enter: promote the prefilled state straight into decode and stream tokens
    /// back over this same WebSocket connection.
    Commit {
        #[serde(default)]
        session_id: Option<String>,
        #[serde(default)]
        text: Option<String>,
        #[serde(default)]
        append: Option<String>,
        #[serde(default)]
        max_tokens: Option<usize>,
        #[serde(default)]
        temperature: Option<f32>,
        #[serde(default)]
        top_p: Option<f32>,
        #[serde(default)]
        top_k: Option<i32>,
        #[serde(default)]
        min_p: Option<f32>,
        #[serde(default)]
        repetition_penalty: Option<f32>,
        #[serde(default)]
        presence_penalty: Option<f32>,
        #[serde(default)]
        seed: Option<u64>,
        #[serde(default)]
        stop: Option<Vec<String>>,
        #[serde(default)]
        response_format: Option<serde_json::Value>,
        #[serde(default)]
        thinking_budget: Option<String>,
        #[serde(default)]
        enable_thinking: Option<bool>,
        #[serde(default)]
        reasoning_effort: Option<String>,
        #[serde(default)]
        preserve_thinking: Option<bool>,
        #[serde(default)]
        interactive: Option<bool>,
    },
    /// Cancel an in-flight `commit` generation without closing the WebSocket.
    Cancel {
        #[serde(default)]
        session_id: Option<String>,
    },
    /// Clear the in-progress draft buffer while keeping cached system/history prefixes intact.
    Reset {
        #[serde(default)]
        session_id: Option<String>,
    },
    /// Keep-alive ping.
    Ping,
}

/// Server-to-client WebSocket JSON frame for `/v1/ws/prefill`, `/v1/ws`, and `/v1/ws/session`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum WsPrefillServerMsg {
    SessionState {
        state: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        detail: Option<String>,
    },
    Ready {
        model: String,
        max_seq_len: usize,
        protocol: String,
    },
    PrefillAck {
        stage: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        session_id: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        seq: Option<u64>,
        total_tokens: usize,
        reused_tokens: usize,
        prefilled_tokens: usize,
        cached_snapshot: bool,
        used_live_vram: bool,
        prefill_ms: f64,
        restore_ms: f64,
        #[serde(skip_serializing_if = "Option::is_none")]
        cache_tier: Option<String>,
    },
    ImageAck {
        #[serde(skip_serializing_if = "Option::is_none")]
        session_id: Option<String>,
        sha256: String,
        cached: bool,
        encode_ms: f64,
    },
    Token {
        #[serde(skip_serializing_if = "Option::is_none")]
        session_id: Option<String>,
        delta: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        reasoning_delta: Option<String>,
    },
    Done {
        #[serde(skip_serializing_if = "Option::is_none")]
        session_id: Option<String>,
        finish_reason: String,
        prompt_tokens: usize,
        completion_tokens: usize,
        reused_tokens: usize,
        ttft_ms: f64,
        total_ms: f64,
        #[serde(skip_serializing_if = "Option::is_none")]
        tool_calls: Option<serde_json::Value>,
    },
    Cancelled {
        #[serde(skip_serializing_if = "Option::is_none")]
        session_id: Option<String>,
    },
    Skipped {
        stage: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        session_id: Option<String>,
        reason: String,
        stable_tokens: usize,
        already_prefilled_tokens: usize,
    },
    ResetAck {
        #[serde(skip_serializing_if = "Option::is_none")]
        session_id: Option<String>,
    },
    Pong,
    Error {
        message: String,
    },
}

/// Result of planning a `draft` update against the session's active base prefix and last prefill.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DraftPlan {
    Prefill {
        tokens: Vec<i32>,
        newly_added_tokens: usize,
    },
    Skip {
        reason: &'static str,
        stable_tokens: usize,
        already_prefilled_tokens: usize,
    },
}

/// Returns the BPE-safe committed prefix of an in-progress user draft.
///
/// In byte-level BPE (Qwen2/Qwen3/Qwen4), spaces attach to the start of the following word.
/// Holding back the trailing partial word AND any whitespace immediately preceding it guarantees
/// that tokenizing the returned slice produces an exact token-for-token prefix of the completed
/// sentence once the user finishes typing.
pub fn stable_draft_prefix(raw: &str, finalize: bool) -> &str {
    if finalize {
        return raw;
    }
    let Some((last_ws_idx, _)) = raw.char_indices().rev().find(|(_, c)| c.is_whitespace()) else {
        return "";
    };
    raw[..last_ws_idx].trim_end_matches(char::is_whitespace)
}

/// Validates RFC 6455 WebSocket upgrade headers and builds the `HTTP/1.1 101 Switching Protocols`
/// handshake response string.
pub fn build_ws_upgrade_response(headers: &[(String, String)]) -> Result<String, &'static str> {
    let mut has_upgrade_ws = false;
    let mut has_conn_upgrade = false;
    let mut ws_key: Option<&str> = None;

    for (name, value) in headers {
        if name.eq_ignore_ascii_case("upgrade") && value.trim().eq_ignore_ascii_case("websocket") {
            has_upgrade_ws = true;
        } else if name.eq_ignore_ascii_case("connection")
            && value
                .split(',')
                .any(|tok| tok.trim().eq_ignore_ascii_case("upgrade"))
        {
            has_conn_upgrade = true;
        } else if name.eq_ignore_ascii_case("sec-websocket-key") {
            let trimmed = value.trim();
            if !trimmed.is_empty() {
                ws_key = Some(trimmed);
            }
        }
    }

    if !has_upgrade_ws {
        return Err("missing or invalid Upgrade: websocket header");
    }
    if !has_conn_upgrade {
        return Err("missing Connection: Upgrade header");
    }
    let key = ws_key.ok_or("missing Sec-WebSocket-Key header")?;
    let accept = derive_accept_key(key.as_bytes());
    Ok(format!(
        "HTTP/1.1 101 Switching Protocols\r\n\
         Upgrade: websocket\r\n\
         Connection: Upgrade\r\n\
         Sec-WebSocket-Accept: {accept}\r\n\r\n"
    ))
}

fn parse_tool_choice_value(v: &serde_json::Value) -> Result<ToolChoice, String> {
    if let Some(s) = v.as_str() {
        return match s {
            "auto" => Ok(ToolChoice::Auto),
            "none" => Ok(ToolChoice::None),
            "required" => Ok(ToolChoice::Required),
            other => Err(format!("unsupported tool_choice string: {other:?}")),
        };
    }
    if let Some(name) = v
        .get("function")
        .and_then(|f| f.get("name"))
        .and_then(|n| n.as_str())
    {
        return Ok(ToolChoice::Function(name.to_string()));
    }
    Err(format!("unsupported tool_choice value: {v}"))
}

/// Per-connection session state tracking the rendered system/history base tokens, incremental
/// draft tokenization cache, and privacy/contract metadata.
#[derive(Debug)]
pub struct WsPrefillSessionState {
    pub session_id: Option<String>,
    pub tenant_id: Option<String>,
    pub run_id: Option<String>,
    pub contract: Option<String>,
    pub cache_key: Option<String>,
    pub no_store: bool,
    pub cache_ttl_secs: u64,
    pub tools: Option<Vec<ToolDefinition>>,
    pub effective_effort: ReasoningEffort,
    pub base_tokens: Vec<i32>,
    pub user_header_tokens: Vec<i32>,
    pub draft_text: String,
    pub last_stable_text: String,
    pub last_stable_tokens: Vec<i32>,
    pub last_prefilled_tokens: Vec<i32>,
    pub image_urls: Vec<String>,
}

impl Default for WsPrefillSessionState {
    fn default() -> Self {
        Self::new()
    }
}

impl WsPrefillSessionState {
    pub fn new() -> Self {
        Self {
            session_id: None,
            tenant_id: None,
            run_id: None,
            contract: None,
            cache_key: None,
            no_store: false,
            cache_ttl_secs: DEFAULT_WS_CACHE_TTL_SECS,
            tools: None,
            effective_effort: ReasoningEffort::High,
            base_tokens: Vec::new(),
            user_header_tokens: Vec::new(),
            draft_text: String::new(),
            last_stable_text: String::new(),
            last_stable_tokens: Vec::new(),
            last_prefilled_tokens: Vec::new(),
            image_urls: Vec::new(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn apply_system(
        &mut self,
        session_id: Option<String>,
        content: Option<String>,
        mut messages: Vec<ChatMessage>,
        tools: Option<Vec<ToolDefinition>>,
        reasoning_effort: Option<String>,
        enable_thinking: Option<bool>,
        preserve_thinking: Option<bool>,
        tool_choice: Option<serde_json::Value>,
        tenant_id: Option<String>,
        cache_ttl_secs: Option<u64>,
        tok: &Qwen4Tokenizer,
    ) -> Result<Vec<i32>, String> {
        self.apply_system_with_meta(
            session_id,
            content,
            {
                let mut m = Vec::new();
                std::mem::swap(&mut m, &mut messages);
                m
            },
            tools,
            reasoning_effort,
            enable_thinking,
            preserve_thinking,
            tool_choice,
            tenant_id,
            None,
            None,
            None,
            None,
            cache_ttl_secs,
            tok,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn apply_system_with_meta(
        &mut self,
        session_id: Option<String>,
        content: Option<String>,
        mut messages: Vec<ChatMessage>,
        tools: Option<Vec<ToolDefinition>>,
        reasoning_effort: Option<String>,
        enable_thinking: Option<bool>,
        preserve_thinking: Option<bool>,
        tool_choice: Option<serde_json::Value>,
        tenant_id: Option<String>,
        run_id: Option<String>,
        contract: Option<String>,
        cache_key: Option<String>,
        no_store: Option<bool>,
        cache_ttl_secs: Option<u64>,
        tok: &Qwen4Tokenizer,
    ) -> Result<Vec<i32>, String> {
        if messages.is_empty() {
            if let Some(sys) = content {
                messages.push(ChatMessage::system(sys));
            } else {
                return Err("system message requires either non-empty `content` or `messages`".into());
            }
        }
        let parsed_tool_choice = match tool_choice.as_ref() {
            Some(v) => parse_tool_choice_value(v)?,
            None => ToolChoice::Auto,
        };
        let opts = ChatEncodeOptions {
            add_generation_prompt: false,
            enable_thinking,
            reasoning_effort,
            preserve_thinking: preserve_thinking.unwrap_or(true),
            tool_choice: parsed_tool_choice,
        };
        let tools_opt = tools.as_deref().filter(|t| !t.is_empty());
        let encoded = Qwen4ChatEncoder::encode_segments(&messages, tools_opt, &opts)?;
        let tokens = encoded.to_tokens(tok);
        if tokens.is_empty() {
            return Err("rendered system prefix produced zero tokens".into());
        }
        if session_id.is_some() {
            self.session_id = session_id;
        }
        if tenant_id.is_some() {
            self.tenant_id = tenant_id;
        }
        if run_id.is_some() {
            self.run_id = run_id;
        }
        if contract.is_some() {
            self.contract = contract;
        }
        if cache_key.is_some() {
            self.cache_key = cache_key;
        }
        if let Some(ns) = no_store {
            self.no_store = ns;
        }
        if let Some(ttl) = cache_ttl_secs.filter(|&t| t > 0) {
            self.cache_ttl_secs = ttl;
        }
        self.tools = tools.filter(|t| !t.is_empty());
        self.effective_effort = encoded.effective_effort;
        self.base_tokens = tokens.clone();
        self.user_header_tokens = tok.tokenize_segment(&format!("{IM_START}user\n"), true);
        self.draft_text.clear();
        self.last_stable_text.clear();
        self.last_stable_tokens.clear();
        self.image_urls.clear();
        Ok(tokens)
    }

    pub fn update_draft_text(&mut self, text: Option<String>, append: Option<String>) {
        if let Some(full_text) = text {
            self.draft_text = full_text;
        }
        if let Some(delta) = append {
            self.draft_text.push_str(&delta);
        }
    }

    /// Incrementally tokenizes `stable` from the last cached whitespace-separated boundary so
    /// forward typing does `O(delta)` tokenization work instead of re-encoding the entire draft
    /// from byte 0. Falls back to full tokenization whenever an edit attaches punctuation directly
    /// onto the previous word or mutates earlier text.
    fn tokenize_stable_incremental(&mut self, stable: &str, tok: &Qwen4Tokenizer) -> Vec<i32> {
        if stable == self.last_stable_text && !self.last_stable_tokens.is_empty() {
            return self.last_stable_tokens.clone();
        }
        let can_extend = !self.last_stable_text.is_empty()
            && !self.last_stable_tokens.is_empty()
            && stable.starts_with(&self.last_stable_text)
            && !self
                .last_stable_text
                .chars()
                .last()
                .is_some_and(char::is_whitespace)
            && stable[self.last_stable_text.len()..]
                .chars()
                .next()
                .is_some_and(char::is_whitespace);

        let tokens = if can_extend {
            let delta = &stable[self.last_stable_text.len()..];
            let mut full = self.last_stable_tokens.clone();
            full.extend(tok.tokenize_segment(delta, false));
            full
        } else {
            let mut full =
                Vec::with_capacity(self.base_tokens.len() + self.user_header_tokens.len() + stable.len() / 2 + 8);
            full.extend_from_slice(&self.base_tokens);
            full.extend_from_slice(&self.user_header_tokens);
            full.extend(tok.tokenize_segment(stable, false));
            full
        };
        self.last_stable_text.clear();
        self.last_stable_text.push_str(stable);
        self.last_stable_tokens = tokens.clone();
        tokens
    }

    pub fn plan_draft(
        &mut self,
        text: Option<String>,
        append: Option<String>,
        finalize: bool,
        min_delta_tokens: Option<usize>,
        tok: &Qwen4Tokenizer,
    ) -> Result<DraftPlan, String> {
        self.update_draft_text(text, append);
        self.plan_current_draft(finalize, min_delta_tokens, tok)
    }

    pub fn plan_current_draft(
        &mut self,
        finalize: bool,
        min_delta_tokens: Option<usize>,
        tok: &Qwen4Tokenizer,
    ) -> Result<DraftPlan, String> {
        if self.base_tokens.is_empty() {
            return Err("cannot prefill draft before a `system` message sets the base prefix".into());
        }

        let stable_owned = stable_draft_prefix(&self.draft_text, finalize).to_string();
        if stable_owned.is_empty() {
            return Ok(DraftPlan::Skip {
                reason: "no_stable_boundary",
                stable_tokens: self.base_tokens.len(),
                already_prefilled_tokens: self.last_prefilled_tokens.len(),
            });
        }

        let full = self.tokenize_stable_incremental(&stable_owned, tok);

        if full == self.last_prefilled_tokens {
            return Ok(DraftPlan::Skip {
                reason: "unchanged",
                stable_tokens: full.len(),
                already_prefilled_tokens: self.last_prefilled_tokens.len(),
            });
        }

        let min_delta = min_delta_tokens.unwrap_or(DEFAULT_MIN_DRAFT_DELTA_TOKENS).max(1);
        if !finalize && full.starts_with(&self.last_prefilled_tokens) {
            let added = full.len() - self.last_prefilled_tokens.len();
            if added < min_delta {
                return Ok(DraftPlan::Skip {
                    reason: "delta_below_threshold",
                    stable_tokens: full.len(),
                    already_prefilled_tokens: self.last_prefilled_tokens.len(),
                });
            }
            return Ok(DraftPlan::Prefill {
                tokens: full,
                newly_added_tokens: added,
            });
        }

        // Diverged (user backspaced/edited) or finalized: prefill from the deepest cached checkpoint.
        let common = full
            .iter()
            .zip(&self.last_prefilled_tokens)
            .take_while(|(a, b)| a == b)
            .count();
        let newly_added_tokens = full.len().saturating_sub(common);
        Ok(DraftPlan::Prefill {
            tokens: full,
            newly_added_tokens,
        })
    }

    /// Builds the exact final prompt token sequence for `commit` (matching
    /// `Qwen4ChatEncoder::encode_segments(..., add_generation_prompt: true)` token for token).
    pub fn plan_commit(
        &mut self,
        text: Option<String>,
        append: Option<String>,
        enable_thinking: Option<bool>,
        reasoning_effort: Option<String>,
        _preserve_thinking: Option<bool>,
        tok: &Qwen4Tokenizer,
    ) -> Result<Vec<i32>, String> {
        if self.base_tokens.is_empty() {
            return Err("cannot commit before a `system` message sets the base prefix".into());
        }
        self.update_draft_text(text, append);
        let final_text = self.draft_text.clone();
        let mut full = self.tokenize_stable_incremental(&final_text, tok);
        full.extend(tok.tokenize_segment(&format!("{IM_END}\n"), true));
        full.extend(tok.tokenize_segment(&format!("{IM_START}assistant\n"), true));
        full.extend(tok.tokenize_segment(THINK_OPEN, true));

        let effort = if reasoning_effort.is_some() || enable_thinking.is_some() {
            ReasoningEffort::parse_openai(enable_thinking, reasoning_effort.as_deref())?
        } else {
            self.effective_effort
        };
        if effort == ReasoningEffort::Off {
            full.extend(tok.tokenize_segment(THINK_CLOSE, true));
        }
        Ok(full)
    }

    pub fn mark_prefilled(&mut self, tokens: Vec<i32>) {
        self.last_prefilled_tokens = tokens;
    }

    pub fn reset_draft(&mut self) {
        self.draft_text.clear();
        self.last_stable_text.clear();
        self.last_stable_tokens.clear();
        self.last_prefilled_tokens = self.base_tokens.clone();
        self.image_urls.clear();
    }
}

/// Engine metadata handed to [`serve_ws_session_stream`] once `prefill_ready` fires.
#[derive(Clone)]
pub struct WsReadyInfo {
    pub tokenizer: Arc<Qwen4Tokenizer>,
    pub model_name: String,
    pub max_seq_len: usize,
    pub vision_enabled: bool,
}

/// Request handed to the GPU prefill dispatcher.
#[derive(Debug, Clone)]
pub struct WsPrefillDispatch {
    pub session_id: Option<String>,
    pub tokens: Vec<i32>,
    pub tenant_id: Option<String>,
    pub run_id: Option<String>,
    pub contract: Option<String>,
    pub cache_key: Option<String>,
    pub no_store: bool,
    pub ttl_secs: u64,
    pub cache_snapshot: bool,
}

/// Request handed to the ViT prewarm dispatcher when a photo arrives during typing.
#[derive(Debug, Clone)]
pub struct WsImageDispatch {
    pub session_id: Option<String>,
    pub url: Option<String>,
    pub sha256: Option<String>,
    pub tenant_id: Option<String>,
    pub run_id: Option<String>,
    pub cache_key: Option<String>,
    pub no_store: bool,
    pub ttl_secs: u64,
}

/// Result returned after pre-encoding or confirming an attached image.
#[derive(Debug, Clone)]
pub struct WsImageAckStats {
    pub sha256: String,
    pub cached: bool,
    pub encode_ms: f64,
}

/// Request handed to the GPU generation dispatcher on `commit` (Enter).
#[derive(Debug, Clone)]
pub struct WsCommitDispatch {
    pub session_id: Option<String>,
    pub prompt_tokens: Vec<i32>,
    pub image_urls: Vec<String>,
    pub tenant_id: Option<String>,
    pub run_id: Option<String>,
    pub contract: Option<String>,
    pub cache_key: Option<String>,
    pub no_store: bool,
    pub ttl_secs: u64,
    pub tools: Option<Vec<ToolDefinition>>,
    pub max_tokens: Option<usize>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<i32>,
    pub min_p: Option<f32>,
    pub repetition_penalty: Option<f32>,
    pub presence_penalty: Option<f32>,
    pub seed: Option<u64>,
    pub stop: Vec<String>,
    pub response_format: Option<serde_json::Value>,
    pub thinking_budget: Option<String>,
    pub enable_thinking: Option<bool>,
    pub reasoning_effort: Option<String>,
    pub preserve_thinking: Option<bool>,
    pub interactive: bool,
    pub stop_flag: Arc<AtomicBool>,
}

/// Streamed events emitted by a `commit` generation back onto the same WebSocket.
#[derive(Debug, Clone)]
pub enum WsCommitEvent {
    Token {
        delta: String,
        reasoning_delta: Option<String>,
    },
    Done {
        finish_reason: String,
        prompt_tokens: usize,
        completion_tokens: usize,
        reused_tokens: usize,
        ttft_ms: f64,
        total_ms: f64,
        tool_calls: Option<serde_json::Value>,
    },
    Error(String),
}

/// Backend hooks for full-lifecycle WebSocket sessions (`/v1/ws`, `/v1/ws/prefill`, `/v1/ws/session`).
pub trait WsSessionBackend: Send + Sync {
    fn prefill(
        &self,
        req: WsPrefillDispatch,
    ) -> Pin<Box<dyn Future<Output = Result<PrefixPrefillStats, String>> + Send + '_>>;

    fn prewarm_image(
        &self,
        req: WsImageDispatch,
    ) -> Pin<Box<dyn Future<Output = Result<WsImageAckStats, String>> + Send + '_>>;

    fn commit(
        &self,
        req: WsCommitDispatch,
    ) -> Pin<Box<dyn Future<Output = Result<mpsc::UnboundedReceiver<WsCommitEvent>, String>> + Send + '_>>;
}

async fn send_ws_json<S>(ws: &mut WebSocketStream<S>, msg: &WsPrefillServerMsg) -> bool
where
    S: AsyncRead + AsyncWrite + Unpin,
{
    let text = serde_json::to_string(msg).expect("serialize WsPrefillServerMsg");
    ws.send(WsMessage::Text(text.into())).await.is_ok()
}

struct PendingSystemFrame {
    session_id: Option<String>,
    content: Option<String>,
    messages: Vec<ChatMessage>,
    tools: Option<Vec<ToolDefinition>>,
    reasoning_effort: Option<String>,
    enable_thinking: Option<bool>,
    preserve_thinking: Option<bool>,
    tool_choice: Option<serde_json::Value>,
    tenant_id: Option<String>,
    run_id: Option<String>,
    contract: Option<String>,
    cache_key: Option<String>,
    no_store: Option<bool>,
    cache_ttl_secs: Option<u64>,
}

struct PendingImageFrame {
    session_id: Option<String>,
    url: Option<String>,
    sha256: Option<String>,
}

#[derive(Debug, Clone)]
struct PendingDraftMeta {
    seq: Option<u64>,
    finalize: bool,
    min_delta_tokens: Option<usize>,
}

struct PendingCommitFrame {
    session_id: Option<String>,
    text: Option<String>,
    append: Option<String>,
    max_tokens: Option<usize>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<i32>,
    min_p: Option<f32>,
    repetition_penalty: Option<f32>,
    presence_penalty: Option<f32>,
    seed: Option<u64>,
    stop: Vec<String>,
    response_format: Option<serde_json::Value>,
    thinking_budget: Option<String>,
    enable_thinking: Option<bool>,
    reasoning_effort: Option<String>,
    preserve_thinking: Option<bool>,
    interactive: bool,
}

struct InflightPrefillDone {
    stage: &'static str,
    seq: Option<u64>,
    tokens: Vec<i32>,
    result: Result<PrefixPrefillStats, String>,
}

type InflightPrefillFut = Pin<Box<dyn Future<Output = InflightPrefillDone> + Send>>;

enum WsReadOutcome {
    Parsed(Box<WsPrefillClientMsg>),
    Continue,
    Close,
}

async fn decode_ws_frame<S>(
    ws: &mut WebSocketStream<S>,
    frame: Option<Result<WsMessage, tokio_tungstenite::tungstenite::Error>>,
) -> WsReadOutcome
where
    S: AsyncRead + AsyncWrite + Unpin,
{
    let Some(frame) = frame else {
        return WsReadOutcome::Close;
    };
    let raw_text = match frame {
        Ok(WsMessage::Text(txt)) => txt.to_string(),
        Ok(WsMessage::Ping(payload)) => {
            if ws.send(WsMessage::Pong(payload)).await.is_err() {
                return WsReadOutcome::Close;
            }
            return WsReadOutcome::Continue;
        }
        Ok(WsMessage::Pong(_)) | Ok(WsMessage::Frame(_)) => return WsReadOutcome::Continue,
        Ok(WsMessage::Close(_)) | Err(_) => return WsReadOutcome::Close,
        Ok(WsMessage::Binary(_)) => {
            if !send_ws_json(
                ws,
                &WsPrefillServerMsg::Error {
                    message: "binary frames are not supported; send JSON text frames".into(),
                },
            )
            .await
            {
                return WsReadOutcome::Close;
            }
            return WsReadOutcome::Continue;
        }
    };

    match serde_json::from_str::<WsPrefillClientMsg>(&raw_text) {
        Ok(msg) => WsReadOutcome::Parsed(Box::new(msg)),
        Err(err) => {
            if !send_ws_json(
                ws,
                &WsPrefillServerMsg::Error {
                    message: format!("invalid JSON frame: {err}"),
                },
            )
            .await
            {
                return WsReadOutcome::Close;
            }
            WsReadOutcome::Continue
        }
    }
}

/// Runs a full-lifecycle WebSocket session over an already-upgraded stream.
///
/// - If `wait_ready` is still booting, immediately announces `session_state: "waking"` (never
///   HTTP `503`), answers `ping` frames, and buffers `system`, `image`, latest-wins `draft`, and
///   `commit` frames until `prefill_ready` fires.
/// - Once ready, continuously reads frames in `tokio::select!` even while a GPU prefill or token
///   stream is running, collapsing rapid `draft` updates latest-wins and honoring `cancel`
///   immediately.
pub async fn serve_ws_session_stream<S, ReadyFut>(stream: S, wait_ready: ReadyFut)
where
    S: AsyncRead + AsyncWrite + Unpin,
    ReadyFut: Future<Output = Option<(WsReadyInfo, Arc<dyn WsSessionBackend>)>>,
{
    let mut ws = WebSocketStream::from_raw_socket(stream, Role::Server, None).await;
    let mut session = WsPrefillSessionState::new();
    let mut pending_system: Option<PendingSystemFrame> = None;
    let mut pending_images: Vec<PendingImageFrame> = Vec::new();
    let mut pending_draft: Option<PendingDraftMeta> = None;
    let mut pending_commit: Option<PendingCommitFrame> = None;

    tokio::pin!(wait_ready);
    let ready_pair = if let Some(immediate) = wait_ready.as_mut().now_or_never() {
        immediate
    } else {
        if !send_ws_json(
            &mut ws,
            &WsPrefillServerMsg::SessionState {
                state: "waking".to_string(),
                detail: None,
            },
        )
        .await
        {
            return;
        }
        loop {
            tokio::select! {
                ready = &mut wait_ready => break ready,
                frame = ws.next() => {
                    match decode_ws_frame(&mut ws, frame).await {
                        WsReadOutcome::Close => return,
                        WsReadOutcome::Continue => {}
                        WsReadOutcome::Parsed(msg) => {
                            if !enqueue_msg_into_buffers(
                                &mut ws,
                                &mut session,
                                *msg,
                                &mut pending_system,
                                &mut pending_images,
                                &mut pending_draft,
                                &mut pending_commit,
                                None,
                            ).await {
                                return;
                            }
                        }
                    }
                }
            }
        }
    };

    let Some((info, backend)) = ready_pair else {
        let _ = send_ws_json(
            &mut ws,
            &WsPrefillServerMsg::Error {
                message: "GPU worker stopped before becoming ready".to_string(),
            },
        )
        .await;
        return;
    };

    let ready_msg = WsPrefillServerMsg::Ready {
        model: info.model_name.clone(),
        max_seq_len: info.max_seq_len,
        protocol: WS_PREFILL_PROTOCOL_VERSION.to_string(),
    };
    if !send_ws_json(&mut ws, &ready_msg).await {
        return;
    }

    let mut inflight_prefill: Option<InflightPrefillFut> = None;
    let mut active_commit: Option<(Arc<AtomicBool>, mpsc::UnboundedReceiver<WsCommitEvent>)> = None;

    loop {
        // Drive pending buffered work whenever the GPU lane for this socket is idle.
        while inflight_prefill.is_none() && active_commit.is_none() {
            if let Some(sys) = pending_system.take() {
                // Preserve any draft text that arrived AFTER `system` while booting or waiting for
                // an earlier in-flight prefill (`enqueue_msg_into_buffers` already cleared stale
                // pre-system draft text when this `system` frame arrived).
                let post_system_draft = if pending_draft.is_some() || pending_commit.is_some() {
                    std::mem::take(&mut session.draft_text)
                } else {
                    String::new()
                };
                let tokens = match session.apply_system_with_meta(
                    sys.session_id,
                    sys.content,
                    sys.messages,
                    sys.tools,
                    sys.reasoning_effort,
                    sys.enable_thinking,
                    sys.preserve_thinking,
                    sys.tool_choice,
                    sys.tenant_id,
                    sys.run_id,
                    sys.contract,
                    sys.cache_key,
                    sys.no_store,
                    sys.cache_ttl_secs,
                    &info.tokenizer,
                ) {
                    Ok(t) => {
                        session.draft_text = post_system_draft;
                        t
                    }
                    Err(message) => {
                        if !send_ws_json(&mut ws, &WsPrefillServerMsg::Error { message }).await {
                            return;
                        }
                        continue;
                    }
                };
                if tokens.len() >= info.max_seq_len {
                    let msg = format!(
                        "system prefix length {} reaches or exceeds max_seq_len {}",
                        tokens.len(),
                        info.max_seq_len
                    );
                    if !send_ws_json(&mut ws, &WsPrefillServerMsg::Error { message: msg }).await {
                        return;
                    }
                    continue;
                }
                let req = WsPrefillDispatch {
                    session_id: session.session_id.clone(),
                    tokens: tokens.clone(),
                    tenant_id: session.tenant_id.clone(),
                    run_id: session.run_id.clone(),
                    contract: session.contract.clone(),
                    cache_key: session.cache_key.clone(),
                    no_store: session.no_store,
                    ttl_secs: session.cache_ttl_secs,
                    cache_snapshot: !session.no_store,
                };
                let b = Arc::clone(&backend);
                inflight_prefill = Some(Box::pin(async move {
                    let result = b.prefill(req).await;
                    InflightPrefillDone {
                        stage: "system",
                        seq: None,
                        tokens,
                        result,
                    }
                }));
                break;
            }

            if !pending_images.is_empty() {
                let img = pending_images.remove(0);
                if img.session_id.is_some() {
                    session.session_id = img.session_id.clone();
                }
                if let Some(url) = img.url.as_ref() {
                    session.image_urls.push(url.clone());
                }
                let req = WsImageDispatch {
                    session_id: session.session_id.clone(),
                    url: img.url,
                    sha256: img.sha256,
                    tenant_id: session.tenant_id.clone(),
                    run_id: session.run_id.clone(),
                    cache_key: session.cache_key.clone(),
                    no_store: session.no_store,
                    ttl_secs: session.cache_ttl_secs,
                };
                match backend.prewarm_image(req).await {
                    Ok(stats) => {
                        let ack = WsPrefillServerMsg::ImageAck {
                            session_id: session.session_id.clone(),
                            sha256: stats.sha256,
                            cached: stats.cached,
                            encode_ms: stats.encode_ms,
                        };
                        if !send_ws_json(&mut ws, &ack).await {
                            return;
                        }
                    }
                    Err(message) => {
                        if !send_ws_json(&mut ws, &WsPrefillServerMsg::Error { message }).await {
                            return;
                        }
                    }
                }
                continue;
            }

            if let Some(draft_meta) = pending_draft.take() {
                let plan = match session.plan_current_draft(
                    draft_meta.finalize,
                    draft_meta.min_delta_tokens,
                    &info.tokenizer,
                ) {
                    Ok(p) => p,
                    Err(message) => {
                        if !send_ws_json(&mut ws, &WsPrefillServerMsg::Error { message }).await {
                            return;
                        }
                        continue;
                    }
                };
                match plan {
                    DraftPlan::Skip {
                        reason,
                        stable_tokens,
                        already_prefilled_tokens,
                    } => {
                        let msg = WsPrefillServerMsg::Skipped {
                            stage: "draft".to_string(),
                            session_id: session.session_id.clone(),
                            reason: reason.to_string(),
                            stable_tokens,
                            already_prefilled_tokens,
                        };
                        if !send_ws_json(&mut ws, &msg).await {
                            return;
                        }
                    }
                    DraftPlan::Prefill { tokens, .. } => {
                        if tokens.len() >= info.max_seq_len {
                            let msg = format!(
                                "draft prefix length {} reaches or exceeds max_seq_len {}",
                                tokens.len(),
                                info.max_seq_len
                            );
                            if !send_ws_json(&mut ws, &WsPrefillServerMsg::Error { message: msg })
                                .await
                            {
                                return;
                            }
                            continue;
                        }
                        let req = WsPrefillDispatch {
                            session_id: session.session_id.clone(),
                            tokens: tokens.clone(),
                            tenant_id: session.tenant_id.clone(),
                            run_id: session.run_id.clone(),
                            contract: session.contract.clone(),
                            cache_key: session.cache_key.clone(),
                            no_store: session.no_store,
                            ttl_secs: session.cache_ttl_secs,
                            cache_snapshot: false,
                        };
                        let seq = draft_meta.seq;
                        let b = Arc::clone(&backend);
                        inflight_prefill = Some(Box::pin(async move {
                            let result = b.prefill(req).await;
                            InflightPrefillDone {
                                stage: "draft",
                                seq,
                                tokens,
                                result,
                            }
                        }));
                        break;
                    }
                }
                continue;
            }

            if let Some(commit) = pending_commit.take() {
                if commit.session_id.is_some() {
                    session.session_id = commit.session_id;
                }
                let prompt_tokens = match session.plan_commit(
                    commit.text,
                    commit.append,
                    commit.enable_thinking,
                    commit.reasoning_effort.clone(),
                    commit.preserve_thinking,
                    &info.tokenizer,
                ) {
                    Ok(t) => t,
                    Err(message) => {
                        if !send_ws_json(&mut ws, &WsPrefillServerMsg::Error { message }).await {
                            return;
                        }
                        continue;
                    }
                };
                if prompt_tokens.len() >= info.max_seq_len {
                    let msg = format!(
                        "commit prompt length {} reaches or exceeds max_seq_len {}",
                        prompt_tokens.len(),
                        info.max_seq_len
                    );
                    if !send_ws_json(&mut ws, &WsPrefillServerMsg::Error { message: msg }).await {
                        return;
                    }
                    continue;
                }
                let stop_flag = Arc::new(AtomicBool::new(false));
                let dispatch = WsCommitDispatch {
                    session_id: session.session_id.clone(),
                    prompt_tokens,
                    image_urls: session.image_urls.clone(),
                    tenant_id: session.tenant_id.clone(),
                    run_id: session.run_id.clone(),
                    contract: session.contract.clone(),
                    cache_key: session.cache_key.clone(),
                    no_store: session.no_store,
                    ttl_secs: session.cache_ttl_secs,
                    tools: session.tools.clone(),
                    max_tokens: commit.max_tokens,
                    temperature: commit.temperature,
                    top_p: commit.top_p,
                    top_k: commit.top_k,
                    min_p: commit.min_p,
                    repetition_penalty: commit.repetition_penalty,
                    presence_penalty: commit.presence_penalty,
                    seed: commit.seed,
                    stop: commit.stop,
                    response_format: commit.response_format,
                    thinking_budget: commit.thinking_budget,
                    enable_thinking: commit.enable_thinking,
                    reasoning_effort: commit.reasoning_effort,
                    preserve_thinking: commit.preserve_thinking,
                    interactive: commit.interactive,
                    stop_flag: Arc::clone(&stop_flag),
                };
                match backend.commit(dispatch).await {
                    Ok(rx) => {
                        active_commit = Some((stop_flag, rx));
                        break;
                    }
                    Err(message) => {
                        if !send_ws_json(&mut ws, &WsPrefillServerMsg::Error { message }).await {
                            return;
                        }
                    }
                }
                continue;
            }

            break;
        }

        tokio::select! {
            done = async { inflight_prefill.as_mut().expect("guarded").await }, if inflight_prefill.is_some() => {
                inflight_prefill = None;
                match done.result {
                    Ok(stats) => {
                        session.mark_prefilled(done.tokens);
                        let ack = WsPrefillServerMsg::PrefillAck {
                            stage: done.stage.to_string(),
                            session_id: session.session_id.clone(),
                            seq: done.seq,
                            total_tokens: stats.total_tokens,
                            reused_tokens: stats.reused_tokens,
                            prefilled_tokens: stats.prefilled_tokens,
                            cached_snapshot: stats.cached_snapshot,
                            used_live_vram: stats.used_live_vram,
                            prefill_ms: stats.prefill_ms,
                            restore_ms: stats.restore_ms,
                            cache_tier: stats.cache_tier,
                        };
                        if !send_ws_json(&mut ws, &ack).await {
                            break;
                        }
                    }
                    Err(message) => {
                        if !send_ws_json(&mut ws, &WsPrefillServerMsg::Error { message }).await {
                            break;
                        }
                    }
                }
            }
            ev = async { active_commit.as_mut().expect("guarded").1.recv().await }, if active_commit.is_some() => {
                match ev {
                    Some(WsCommitEvent::Token { delta, reasoning_delta }) => {
                        let msg = WsPrefillServerMsg::Token {
                            session_id: session.session_id.clone(),
                            delta,
                            reasoning_delta,
                        };
                        if !send_ws_json(&mut ws, &msg).await {
                            if let Some((flag, _)) = active_commit.take() {
                                flag.store(true, Ordering::Relaxed);
                            }
                            break;
                        }
                    }
                    Some(WsCommitEvent::Done {
                        finish_reason,
                        prompt_tokens,
                        completion_tokens,
                        reused_tokens,
                        ttft_ms,
                        total_ms,
                        tool_calls,
                    }) => {
                        active_commit = None;
                        let msg = WsPrefillServerMsg::Done {
                            session_id: session.session_id.clone(),
                            finish_reason,
                            prompt_tokens,
                            completion_tokens,
                            reused_tokens,
                            ttft_ms,
                            total_ms,
                            tool_calls,
                        };
                        if !send_ws_json(&mut ws, &msg).await {
                            break;
                        }
                    }
                    Some(WsCommitEvent::Error(message)) => {
                        active_commit = None;
                        if !send_ws_json(&mut ws, &WsPrefillServerMsg::Error { message }).await {
                            break;
                        }
                    }
                    None => {
                        active_commit = None;
                    }
                }
            }
            frame = ws.next() => {
                match decode_ws_frame(&mut ws, frame).await {
                    WsReadOutcome::Close => {
                        if let Some((flag, _)) = active_commit.take() {
                            flag.store(true, Ordering::Relaxed);
                        }
                        break;
                    }
                    WsReadOutcome::Continue => {}
                    WsReadOutcome::Parsed(msg) => {
                        if !enqueue_msg_into_buffers(
                            &mut ws,
                            &mut session,
                            *msg,
                            &mut pending_system,
                            &mut pending_images,
                            &mut pending_draft,
                            &mut pending_commit,
                            Some(&mut active_commit),
                        ).await {
                            break;
                        }
                    }
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn enqueue_msg_into_buffers<S>(
    ws: &mut WebSocketStream<S>,
    session: &mut WsPrefillSessionState,
    msg: WsPrefillClientMsg,
    pending_system: &mut Option<PendingSystemFrame>,
    pending_images: &mut Vec<PendingImageFrame>,
    pending_draft: &mut Option<PendingDraftMeta>,
    pending_commit: &mut Option<PendingCommitFrame>,
    active_commit: Option<&mut Option<(Arc<AtomicBool>, mpsc::UnboundedReceiver<WsCommitEvent>)>>,
) -> bool
where
    S: AsyncRead + AsyncWrite + Unpin,
{
    match msg {
        WsPrefillClientMsg::Ping => send_ws_json(ws, &WsPrefillServerMsg::Pong).await,
        WsPrefillClientMsg::Cancel { session_id } => {
            if session_id.is_some() {
                session.session_id = session_id;
            }
            *pending_commit = None;
            if let Some(slot) = active_commit
                && let Some((flag, _)) = slot.take()
            {
                flag.store(true, Ordering::Relaxed);
            }
            send_ws_json(
                ws,
                &WsPrefillServerMsg::Cancelled {
                    session_id: session.session_id.clone(),
                },
            )
            .await
        }
        WsPrefillClientMsg::Reset { session_id } => {
            if session_id.is_some() {
                session.session_id = session_id;
            }
            *pending_draft = None;
            *pending_commit = None;
            pending_images.clear();
            session.reset_draft();
            send_ws_json(
                ws,
                &WsPrefillServerMsg::ResetAck {
                    session_id: session.session_id.clone(),
                },
            )
            .await
        }
        WsPrefillClientMsg::System {
            session_id,
            content,
            messages,
            tools,
            reasoning_effort,
            enable_thinking,
            preserve_thinking,
            tool_choice,
            tenant_id,
            run_id,
            contract,
            cache_key,
            no_store,
            cache_ttl_secs,
        } => {
            if session_id.is_some() {
                session.session_id = session_id.clone();
            }
            *pending_system = Some(PendingSystemFrame {
                session_id,
                content,
                messages,
                tools,
                reasoning_effort,
                enable_thinking,
                preserve_thinking,
                tool_choice,
                tenant_id,
                run_id,
                contract,
                cache_key,
                no_store,
                cache_ttl_secs,
            });
            *pending_draft = None;
            *pending_commit = None;
            pending_images.clear();
            session.draft_text.clear();
            true
        }
        WsPrefillClientMsg::Image {
            session_id,
            url,
            sha256,
        } => {
            if session_id.is_some() {
                session.session_id = session_id.clone();
            }
            pending_images.push(PendingImageFrame {
                session_id,
                url,
                sha256,
            });
            true
        }
        WsPrefillClientMsg::Draft {
            session_id,
            seq,
            text,
            append,
            finalize,
            min_delta_tokens,
        } => {
            if session_id.is_some() {
                session.session_id = session_id;
            }
            session.update_draft_text(text, append);
            let prev_finalize = pending_draft.as_ref().is_some_and(|d| d.finalize);
            *pending_draft = Some(PendingDraftMeta {
                seq,
                finalize: finalize || prev_finalize,
                min_delta_tokens,
            });
            true
        }
        WsPrefillClientMsg::Commit {
            session_id,
            text,
            append,
            max_tokens,
            temperature,
            top_p,
            top_k,
            min_p,
            repetition_penalty,
            presence_penalty,
            seed,
            stop,
            response_format,
            thinking_budget,
            enable_thinking,
            reasoning_effort,
            preserve_thinking,
            interactive,
        } => {
            if session_id.is_some() {
                session.session_id = session_id.clone();
            }
            // Commit supersedes any pending draft update.
            *pending_draft = None;
            *pending_commit = Some(PendingCommitFrame {
                session_id,
                text,
                append,
                max_tokens,
                temperature,
                top_p,
                top_k,
                min_p,
                repetition_penalty,
                presence_penalty,
                seed,
                stop: stop.unwrap_or_default(),
                response_format,
                thinking_budget,
                enable_thinking,
                reasoning_effort,
                preserve_thinking,
                interactive: interactive.unwrap_or(true),
            });
            true
        }
    }
}

/// Runs the legacy `/v1/ws/prefill` WebSocket session over an already-upgraded stream.
///
/// The `dispatch_prefill` callback runs the prefill on the GPU worker (or a mock in tests).
pub async fn serve_ws_prefill_stream<S, F, Fut>(
    stream: S,
    tokenizer: Arc<Qwen4Tokenizer>,
    model_name: String,
    max_seq_len: usize,
    dispatch_prefill: F,
) where
    S: AsyncRead + AsyncWrite + Unpin,
    F: FnMut(WsPrefillDispatch) -> Fut + Send + 'static,
    Fut: Future<Output = Result<PrefixPrefillStats, String>> + Send + 'static,
{
    struct ClosureBackend<F> {
        f: tokio::sync::Mutex<F>,
    }

    impl<F, Fut> WsSessionBackend for ClosureBackend<F>
    where
        F: FnMut(WsPrefillDispatch) -> Fut + Send + 'static,
        Fut: Future<Output = Result<PrefixPrefillStats, String>> + Send + 'static,
    {
        fn prefill(
            &self,
            req: WsPrefillDispatch,
        ) -> Pin<Box<dyn Future<Output = Result<PrefixPrefillStats, String>> + Send + '_>> {
            Box::pin(async move {
                let fut = {
                    let mut guard = self.f.lock().await;
                    (guard)(req)
                };
                fut.await
            })
        }

        fn prewarm_image(
            &self,
            _req: WsImageDispatch,
        ) -> Pin<Box<dyn Future<Output = Result<WsImageAckStats, String>> + Send + '_>> {
            Box::pin(async move {
                Err("image prewarm is not configured on this prefill-only stream".to_string())
            })
        }

        fn commit(
            &self,
            _req: WsCommitDispatch,
        ) -> Pin<
            Box<
                dyn Future<Output = Result<mpsc::UnboundedReceiver<WsCommitEvent>, String>>
                    + Send
                    + '_,
            >,
        > {
            Box::pin(async move {
                Err("commit generation is not configured on this prefill-only stream".to_string())
            })
        }
    }

    let info = WsReadyInfo {
        tokenizer,
        model_name,
        max_seq_len,
        vision_enabled: false,
    };
    let backend: Arc<dyn WsSessionBackend> = Arc::new(ClosureBackend {
        f: tokio::sync::Mutex::new(dispatch_prefill),
    });
    serve_ws_session_stream(stream, async move { Some((info, backend)) }).await;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen4_chat::{ChatEncodeOptions, Qwen4ChatEncoder, ToolChoice};

    fn test_tokenizer() -> Qwen4Tokenizer {
        use std::collections::HashMap;
        let mut mergeable: HashMap<Vec<u8>, i32> = HashMap::new();
        let mut next_id = 0i32;
        for b in 0u8..=255u8 {
            mergeable.insert(vec![b], next_id);
            next_id += 1;
        }
        let words = [
            "You", " are", " a", " helpful", " coding", " agent",
            "Explain", " how", " the", " radix", " prefix", " cache", " works", " in", " Perence",
            " hello", " world", "server", " ser", "ver", "Reasoning", " effort", " is", " set", " to", " high",
            "tool", " function", "system", "user", "assistant",
        ];
        for w in words {
            let bytes = w.as_bytes().to_vec();
            if let std::collections::hash_map::Entry::Vacant(e) = mergeable.entry(bytes) {
                e.insert(next_id);
                next_id += 1;
            }
        }
        let mut specials: HashMap<i32, String> = HashMap::new();
        for (idx, s) in [
            "<|endoftext|>",
            "<|im_start|>",
            "<|im_end|>",
            "<think>",
            "</think>",
            "<tool_call>",
            "</tool_call>",
        ]
        .iter()
        .enumerate()
        {
            specials.insert(248_044 + idx as i32, (*s).to_string());
        }
        Qwen4Tokenizer::from_in_memory(mergeable, specials).expect("build test tokenizer")
    }

    #[test]
    fn tdd_stable_draft_prefix_holds_back_partial_word_and_trailing_space() {
        assert_eq!(stable_draft_prefix("", false), "");
        assert_eq!(stable_draft_prefix("Explain", false), "");
        assert_eq!(stable_draft_prefix("Explain ", false), "Explain");
        assert_eq!(stable_draft_prefix("Explain how", false), "Explain");
        assert_eq!(stable_draft_prefix("Explain how ", false), "Explain how");
        assert_eq!(
            stable_draft_prefix("Explain how the rad", false),
            "Explain how the"
        );
        assert_eq!(
            stable_draft_prefix("Explain how the radix   ", false),
            "Explain how the radix"
        );
        assert_eq!(
            stable_draft_prefix("Line one\nLi", false),
            "Line one"
        );
        assert_eq!(
            stable_draft_prefix("Line one\nLine tw", false),
            "Line one\nLine"
        );
        assert_eq!(
            stable_draft_prefix("Explain how the rad", true),
            "Explain how the rad"
        );
    }

    #[test]
    fn tdd_ws_system_and_draft_tokens_are_exact_prefix_of_live_chat_completion() {
        let tok = test_tokenizer();
        let mut session = WsPrefillSessionState::new();

        let tools = vec![ToolDefinition::function(
            "read",
            Some("Read a file".to_string()),
            Some(serde_json::json!({
                "type": "object",
                "properties": { "path": { "type": "string" } },
                "required": ["path"]
            })),
        )];

        let sys_tokens = session
            .apply_system(
                Some("ses_1".to_string()),
                Some("You are a helpful coding agent.".to_string()),
                Vec::new(),
                Some(tools.clone()),
                Some("high".to_string()),
                None,
                Some(true),
                None,
                None,
                Some(600),
                &tok,
            )
            .expect("apply_system");
        session.mark_prefilled(sys_tokens.clone());

        // Simulate user typing gradually, then submitting the final prompt via /v1/chat/completions.
        let plan1 = session
            .plan_draft(
                Some("Explain how the radix ".to_string()),
                None,
                false,
                Some(1),
                &tok,
            )
            .expect("draft 1");
        let draft1_tokens = match plan1 {
            DraftPlan::Prefill { tokens, .. } => tokens,
            other => panic!("expected Prefill, got {other:?}"),
        };
        assert!(draft1_tokens.starts_with(&sys_tokens));
        session.mark_prefilled(draft1_tokens.clone());

        let plan2 = session
            .plan_draft(
                Some("Explain how the radix prefix cache works in Per".to_string()),
                None,
                false,
                Some(1),
                &tok,
            )
            .expect("draft 2");
        let draft2_tokens = match plan2 {
            DraftPlan::Prefill { tokens, .. } => tokens,
            other => panic!("expected Prefill, got {other:?}"),
        };
        assert!(
            draft2_tokens.starts_with(&draft1_tokens),
            "later draft must extend earlier draft token-for-token"
        );
        session.mark_prefilled(draft2_tokens.clone());

        // Now user finishes typing "Perence." and hits Enter -> live /v1/chat/completions.
        let final_user = "Explain how the radix prefix cache works in Perence.";
        let live_opts = ChatEncodeOptions {
            add_generation_prompt: true,
            enable_thinking: None,
            reasoning_effort: Some("high".to_string()),
            preserve_thinking: true,
            tool_choice: ToolChoice::Auto,
        };
        let live_tokens = Qwen4ChatEncoder::encode_segments(
            &[
                ChatMessage::system("You are a helpful coding agent."),
                ChatMessage::user(final_user),
            ],
            Some(&tools),
            &live_opts,
        )
        .expect("live encode")
        .to_tokens(&tok);

        assert!(
            live_tokens.starts_with(&sys_tokens),
            "system prefill tokens must be an exact prefix of live chat tokens"
        );
        assert!(
            live_tokens.starts_with(&draft1_tokens),
            "draft 1 tokens must be an exact prefix of live chat tokens"
        );
        assert!(
            live_tokens.starts_with(&draft2_tokens),
            "draft 2 tokens must be an exact prefix of live chat tokens"
        );
        assert!(
            draft2_tokens.len() < live_tokens.len(),
            "draft prefix must be strictly shorter than final prompt so tok0 logits still run"
        );
    }

    #[test]
    fn tdd_draft_throttling_and_backspace_recovery() {
        let tok = test_tokenizer();
        let mut session = WsPrefillSessionState::new();
        let sys_tokens = session
            .apply_system(
                None,
                Some("You are a helpful coding agent.".to_string()),
                Vec::new(),
                None,
                Some("high".to_string()),
                None,
                None,
                None,
                None,
                None,
                &tok,
            )
            .expect("apply_system");
        session.mark_prefilled(sys_tokens.clone());

        let p0 = session
            .plan_draft(Some("Exp".to_string()), None, false, Some(4), &tok)
            .expect("p0");
        assert!(matches!(p0, DraftPlan::Skip { reason: "no_stable_boundary", .. }));

        let p1 = session
            .plan_draft(
                Some("Explain how the radix prefix cache ".to_string()),
                None,
                false,
                Some(4),
                &tok,
            )
            .expect("p1");
        let t1 = match p1 {
            DraftPlan::Prefill { tokens, .. } => tokens,
            other => panic!("expected Prefill, got {other:?}"),
        };
        session.mark_prefilled(t1.clone());

        let p2 = session
            .plan_draft(
                Some("Explain how the radix prefix cache wor".to_string()),
                None,
                false,
                Some(4),
                &tok,
            )
            .expect("p2");
        assert!(matches!(p2, DraftPlan::Skip { reason: "unchanged", .. }));

        let p3 = session
            .plan_draft(
                Some("Explain how the hello world ".to_string()),
                None,
                false,
                Some(4),
                &tok,
            )
            .expect("p3");
        let t3 = match p3 {
            DraftPlan::Prefill { tokens, .. } => tokens,
            other => panic!("expected Prefill after edit, got {other:?}"),
        };
        assert!(t3.starts_with(&sys_tokens));
        assert_ne!(t3, t1);
    }

    #[test]
    fn tdd_rfc6455_ws_upgrade_validation_and_accept_key() {
        let headers = vec![
            ("Host".to_string(), "127.0.0.1:8896".to_string()),
            ("Upgrade".to_string(), "websocket".to_string()),
            ("Connection".to_string(), "keep-alive, Upgrade".to_string()),
            (
                "Sec-WebSocket-Key".to_string(),
                "dGhlIHNhbXBsZSBub25jZQ==".to_string(),
            ),
            ("Sec-WebSocket-Version".to_string(), "13".to_string()),
        ];
        let resp = build_ws_upgrade_response(&headers).expect("valid ws upgrade");
        assert!(resp.starts_with("HTTP/1.1 101 Switching Protocols\r\n"));
        assert!(resp.contains("Sec-WebSocket-Accept: s3pPLMBiTxaQ9kYGzzhZRbK+xOo=\r\n"));

        let missing_key = vec![
            ("Upgrade".to_string(), "websocket".to_string()),
            ("Connection".to_string(), "Upgrade".to_string()),
        ];
        assert!(build_ws_upgrade_response(&missing_key).is_err());
    }

    #[test]
    fn tdd_500k_context_reserve_and_inclusive_radix_lookup() {
        const {
            assert!(
                crate::gpu_engine::CONCURRENT_POOL_TABLE_RESERVE_SEQ_LEN >= 500_000,
                "concurrent pool table reserve must cover >= 500,000 token context windows"
            );
        }
        let mut cache = crate::gpu_engine::UnifiedPrefixRadixCache::<usize>::new(16, 64, 16);
        let now = std::time::Instant::now();
        let tokens: Vec<i32> = (1..=32).collect();
        let pages: Vec<u32> = vec![0, 1];
        cache.insert((None, None), &tokens, pages, 99usize, now, 600);
        assert!(cache.lookup_longest(None, &tokens, now).is_none());
        let hit = cache
            .lookup_longest_inclusive(None, &tokens, now)
            .expect("exact prefix hit for prefill-only");
        assert_eq!(hit.matched_tokens, 32);
        assert_eq!(*hit.ssm_slot_data, 99usize);
    }

    #[tokio::test]
    async fn tdd_ws_prefill_stream_end_to_end_system_and_incremental_drafts() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let tok = Arc::new(test_tokenizer());
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("local_addr");

        let server_tok = Arc::clone(&tok);
        let server_task = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.expect("accept");
            // Read raw HTTP upgrade request and reply with `build_ws_upgrade_response`.
            let mut raw = Vec::new();
            let mut buf = [0u8; 4096];
            loop {
                let n = sock.read(&mut buf).await.expect("read");
                raw.extend_from_slice(&buf[..n]);
                if raw.windows(4).any(|w| w == b"\r\n\r\n") {
                    break;
                }
            }
            let text = String::from_utf8_lossy(&raw);
            let headers: Vec<(String, String)> = text
                .lines()
                .skip(1)
                .filter_map(|line| {
                    let (k, v) = line.split_once(':')?;
                    Some((k.trim().to_string(), v.trim().to_string()))
                })
                .collect();
            let resp = build_ws_upgrade_response(&headers).expect("upgrade resp");
            sock.write_all(resp.as_bytes()).await.expect("write 101");
            sock.flush().await.expect("flush 101");

            let live_vram = Arc::new(tokio::sync::Mutex::new(Vec::<i32>::new()));
            serve_ws_prefill_stream(
                sock,
                server_tok,
                "qwen4-35b-a3b".to_string(),
                500_000,
                move |req| {
                    let live = Arc::clone(&live_vram);
                    async move {
                        let mut guard = live.lock().await;
                        let used_live_vram = !guard.is_empty() && req.tokens.starts_with(&guard);
                        let reused = if used_live_vram { guard.len() } else { 0 };
                        let prefilled = req.tokens.len().saturating_sub(reused);
                        *guard = req.tokens.clone();
                        Ok(PrefixPrefillStats {
                            total_tokens: req.tokens.len(),
                            reused_tokens: reused,
                            prefilled_tokens: prefilled,
                            cached_snapshot: req.cache_snapshot,
                            used_live_vram,
                            prefill_ms: 1.5,
                            restore_ms: 0.0,
                            cache_tier: Some("live_vram".to_string()),
                        })
                    }
                },
            )
            .await;
        });

        let url = format!("ws://{addr}/v1/ws/prefill");
        let (mut client, _) = tokio_tungstenite::connect_async(&url)
            .await
            .expect("ws connect");

        // 1. Expect Ready banner with 500k context window.
        let first = client.next().await.expect("ready").expect("ok");
        let ready: WsPrefillServerMsg =
            serde_json::from_str(first.to_text().expect("text")).expect("parse ready");
        assert_eq!(
            ready,
            WsPrefillServerMsg::Ready {
                model: "qwen4-35b-a3b".to_string(),
                max_seq_len: 500_000,
                protocol: WS_PREFILL_PROTOCOL_VERSION.to_string(),
            }
        );

        // 2. Send system prompt -> cached_snapshot = true, full prefill.
        client
            .send(WsMessage::Text(
                serde_json::json!({
                    "type": "system",
                    "session_id": "ses_ws_test",
                    "content": "You are a helpful coding agent.",
                    "reasoning_effort": "high"
                })
                .to_string()
                .into(),
            ))
            .await
            .expect("send system");
        let sys_ack_raw = client.next().await.expect("sys ack").expect("ok");
        let sys_ack: WsPrefillServerMsg =
            serde_json::from_str(sys_ack_raw.to_text().expect("text")).expect("parse sys ack");
        let sys_total = match sys_ack {
            WsPrefillServerMsg::PrefillAck {
                stage,
                total_tokens,
                reused_tokens,
                prefilled_tokens,
                cached_snapshot,
                ..
            } => {
                assert_eq!(stage, "system");
                assert_eq!(reused_tokens, 0);
                assert_eq!(prefilled_tokens, total_tokens);
                assert!(cached_snapshot);
                total_tokens
            }
            other => panic!("expected system PrefillAck, got {other:?}"),
        };

        // 3. Send incremental draft -> reuses 100% of system tokens from hot VRAM!
        client
            .send(WsMessage::Text(
                serde_json::json!({
                    "type": "draft",
                    "text": "Explain how the radix prefix cache ",
                    "min_delta_tokens": 1
                })
                .to_string()
                .into(),
            ))
            .await
            .expect("send draft 1");
        let d1_raw = client.next().await.expect("draft 1 ack").expect("ok");
        let d1_ack: WsPrefillServerMsg =
            serde_json::from_str(d1_raw.to_text().expect("text")).expect("parse d1");
        let d1_total = match d1_ack {
            WsPrefillServerMsg::PrefillAck {
                stage,
                total_tokens,
                reused_tokens,
                prefilled_tokens,
                used_live_vram,
                ..
            } => {
                assert_eq!(stage, "draft");
                assert!(used_live_vram);
                assert_eq!(reused_tokens, sys_total);
                assert!(prefilled_tokens > 0);
                assert_eq!(total_tokens, reused_tokens + prefilled_tokens);
                total_tokens
            }
            other => panic!("expected draft 1 PrefillAck, got {other:?}"),
        };

        // 4. Send more typed words -> reuses system + draft 1 from hot VRAM!
        client
            .send(WsMessage::Text(
                serde_json::json!({
                    "type": "draft",
                    "text": "Explain how the radix prefix cache works in Perence ",
                    "min_delta_tokens": 1
                })
                .to_string()
                .into(),
            ))
            .await
            .expect("send draft 2");
        let d2_raw = client.next().await.expect("draft 2 ack").expect("ok");
        let d2_ack: WsPrefillServerMsg =
            serde_json::from_str(d2_raw.to_text().expect("text")).expect("parse d2");
        match d2_ack {
            WsPrefillServerMsg::PrefillAck {
                stage,
                reused_tokens,
                prefilled_tokens,
                used_live_vram,
                ..
            } => {
                assert_eq!(stage, "draft");
                assert!(used_live_vram);
                assert_eq!(reused_tokens, d1_total);
                assert!(prefilled_tokens > 0);
            }
            other => panic!("expected draft 2 PrefillAck, got {other:?}"),
        }

        // 5. Ping -> Pong, Reset -> ResetAck, Close cleanly.
        client
            .send(WsMessage::Text(r#"{"type":"ping"}"#.to_string().into()))
            .await
            .expect("send ping");
        let pong_raw = client.next().await.expect("pong").expect("ok");
        assert_eq!(
            serde_json::from_str::<WsPrefillServerMsg>(pong_raw.to_text().expect("text"))
                .expect("parse pong"),
            WsPrefillServerMsg::Pong
        );

        let _ = client.close(None).await;
        server_task.await.expect("server task clean exit");
    }

    #[test]
    fn tdd_ws_incremental_tokenization_matches_full_reencode_across_spaces_and_punctuation() {
        let tok = test_tokenizer();
        let mut session = WsPrefillSessionState::new();
        let sys = session
            .apply_system(
                Some("ses_inc".to_string()),
                Some("You are a helpful coding agent.".to_string()),
                Vec::new(),
                None,
                Some("high".to_string()),
                None,
                Some(true),
                None,
                None,
                Some(600),
                &tok,
            )
            .expect("apply_system");
        session.mark_prefilled(sys);

        let steps = [
            "Explain how ",
            "Explain how the radix ",
            "Explain how the radix prefix cache works ",
            "Explain how the radix prefix cache works! ",
            "Explain how the radix prefix cache works! in Perence ",
            "Explain how the hello world ",
        ];
        for step in steps {
            let plan = session
                .plan_draft(Some(step.to_string()), None, false, Some(1), &tok)
                .expect("plan_draft");
            let tokens = match plan {
                DraftPlan::Prefill { tokens, .. } => tokens,
                other => panic!("expected Prefill for {step:?}, got {other:?}"),
            };
            let stable = stable_draft_prefix(step, false);
            let mut expected = session.base_tokens.clone();
            expected.extend(tok.tokenize_segment(&format!("{IM_START}user\n"), true));
            expected.extend(tok.tokenize_segment(stable, false));
            assert_eq!(tokens, expected, "incremental tokens must match full encode for {step:?}");
            session.mark_prefilled(tokens);
        }

        // Verify `plan_commit` produces exact token-for-token parity with `Qwen4ChatEncoder`
        // (`add_generation_prompt: true`).
        let final_text = "Explain how the hello world works in Perence.";
        let commit_tokens = session
            .plan_commit(Some(final_text.to_string()), None, None, None, None, &tok)
            .expect("plan_commit");
        let live_opts = ChatEncodeOptions {
            add_generation_prompt: true,
            enable_thinking: None,
            reasoning_effort: Some("high".to_string()),
            preserve_thinking: true,
            tool_choice: ToolChoice::Auto,
        };
        let expected_live = Qwen4ChatEncoder::encode_segments(
            &[
                ChatMessage::system("You are a helpful coding agent."),
                ChatMessage::user(final_text),
            ],
            None,
            &live_opts,
        )
        .expect("live encode")
        .to_tokens(&tok);
        assert_eq!(commit_tokens, expected_live);
    }

    #[tokio::test]
    async fn tdd_ws_boot_buffering_coalesces_drafts_and_streams_commit_on_same_socket() {
        use std::sync::atomic::AtomicUsize;
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;
        use tokio::sync::{mpsc, oneshot};

        struct MockBackend {
            prefill_calls: Arc<tokio::sync::Mutex<Vec<WsPrefillDispatch>>>,
            image_calls: Arc<AtomicUsize>,
            commit_tokens_seen: Arc<tokio::sync::Mutex<Option<Vec<i32>>>>,
        }

        impl WsSessionBackend for MockBackend {
            fn prefill(
                &self,
                req: WsPrefillDispatch,
            ) -> std::pin::Pin<
                Box<dyn Future<Output = Result<PrefixPrefillStats, String>> + Send + '_>,
            > {
                Box::pin(async move {
                    let len = req.tokens.len();
                    let snap = req.cache_snapshot;
                    self.prefill_calls.lock().await.push(req);
                    Ok(PrefixPrefillStats {
                        total_tokens: len,
                        reused_tokens: 0,
                        prefilled_tokens: len,
                        cached_snapshot: snap,
                        used_live_vram: false,
                        prefill_ms: 1.0,
                        restore_ms: 0.0,
                        cache_tier: Some("l1_tool_bank".to_string()),
                    })
                })
            }

            fn prewarm_image(
                &self,
                req: WsImageDispatch,
            ) -> std::pin::Pin<
                Box<dyn Future<Output = Result<WsImageAckStats, String>> + Send + '_>,
            > {
                Box::pin(async move {
                    self.image_calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    Ok(WsImageAckStats {
                        sha256: req.sha256.unwrap_or_else(|| "deadbeef".to_string()),
                        cached: false,
                        encode_ms: 4.2,
                    })
                })
            }

            fn commit(
                &self,
                req: WsCommitDispatch,
            ) -> std::pin::Pin<
                Box<
                    dyn Future<
                            Output = Result<mpsc::UnboundedReceiver<WsCommitEvent>, String>,
                        > + Send
                        + '_,
                >,
            > {
                Box::pin(async move {
                    let prompt_len = req.prompt_tokens.len();
                    *self.commit_tokens_seen.lock().await = Some(req.prompt_tokens);
                    let (tx, rx) = mpsc::unbounded_channel();
                    let _ = tx.send(WsCommitEvent::Token {
                        delta: "Hello".to_string(),
                        reasoning_delta: None,
                    });
                    let _ = tx.send(WsCommitEvent::Token {
                        delta: " world".to_string(),
                        reasoning_delta: None,
                    });
                    let _ = tx.send(WsCommitEvent::Done {
                        finish_reason: "stop".to_string(),
                        prompt_tokens: prompt_len,
                        completion_tokens: 2,
                        reused_tokens: prompt_len.saturating_sub(4),
                        ttft_ms: 12.5,
                        total_ms: 18.0,
                        tool_calls: None,
                    });
                    Ok(rx)
                })
            }
        }

        let tok = Arc::new(test_tokenizer());
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("local_addr");
        let (ready_tx, ready_rx) = oneshot::channel::<Option<(WsReadyInfo, Arc<dyn WsSessionBackend>)>>();

        let prefill_calls = Arc::new(tokio::sync::Mutex::new(Vec::new()));
        let image_calls = Arc::new(AtomicUsize::new(0));
        let commit_tokens_seen = Arc::new(tokio::sync::Mutex::new(None));

        let server_task = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.expect("accept");
            let mut raw = Vec::new();
            let mut buf = [0u8; 4096];
            loop {
                let n = sock.read(&mut buf).await.expect("read");
                raw.extend_from_slice(&buf[..n]);
                if raw.windows(4).any(|w| w == b"\r\n\r\n") {
                    break;
                }
            }
            let text = String::from_utf8_lossy(&raw);
            let headers: Vec<(String, String)> = text
                .lines()
                .skip(1)
                .filter_map(|line| {
                    let (k, v) = line.split_once(':')?;
                    Some((k.trim().to_string(), v.trim().to_string()))
                })
                .collect();
            let resp = build_ws_upgrade_response(&headers).expect("upgrade resp");
            sock.write_all(resp.as_bytes()).await.expect("write 101");
            sock.flush().await.expect("flush 101");

            serve_ws_session_stream(sock, async move { ready_rx.await.ok().flatten() }).await;
        });

        let url = format!("ws://{addr}/v1/ws/session");
        let (mut client, _) = tokio_tungstenite::connect_async(&url)
            .await
            .expect("ws connect during boot");

        // 1. Server immediately accepts and announces waking state (never 503).
        let msg0: WsPrefillServerMsg = serde_json::from_str(
            client.next().await.expect("waking").expect("ok").to_text().expect("txt"),
        )
        .expect("parse waking");
        assert!(matches!(msg0, WsPrefillServerMsg::SessionState { ref state, .. } if state == "waking"));

        // 2. While still waking, ping responds immediately, and system + image + 3 rapid drafts buffer.
        client
            .send(WsMessage::Text(r#"{"type":"ping"}"#.to_string().into()))
            .await
            .unwrap();
        let pong: WsPrefillServerMsg = serde_json::from_str(
            client.next().await.expect("pong").expect("ok").to_text().expect("txt"),
        )
        .unwrap();
        assert_eq!(pong, WsPrefillServerMsg::Pong);

        for frame in [
            serde_json::json!({
                "type": "system",
                "session_id": "ses_boot",
                "content": "You are a helpful coding agent.",
                "contract": "pcific-listing:1.0.0",
                "tenant_id": "pcific"
            }),
            serde_json::json!({
                "type": "image",
                "session_id": "ses_boot",
                "sha256": "abc123"
            }),
            serde_json::json!({
                "type": "draft",
                "seq": 1,
                "text": "Explain ",
                "min_delta_tokens": 1
            }),
            serde_json::json!({
                "type": "draft",
                "seq": 2,
                "text": "Explain how ",
                "min_delta_tokens": 1
            }),
            serde_json::json!({
                "type": "draft",
                "seq": 3,
                "text": "Explain how the radix prefix cache ",
                "min_delta_tokens": 1
            }),
        ] {
            client
                .send(WsMessage::Text(frame.to_string().into()))
                .await
                .unwrap();
        }
        tokio::time::sleep(std::time::Duration::from_millis(25)).await;

        // 3. Engine reaches prefill_ready!
        let backend: Arc<dyn WsSessionBackend> = Arc::new(MockBackend {
            prefill_calls: Arc::clone(&prefill_calls),
            image_calls: Arc::clone(&image_calls),
            commit_tokens_seen: Arc::clone(&commit_tokens_seen),
        });
        ready_tx
            .send(Some((
                WsReadyInfo {
                    tokenizer: Arc::clone(&tok),
                    model_name: "qwen4-35b-a3b".to_string(),
                    max_seq_len: 131_072,
                    vision_enabled: true,
                },
                backend,
            )))
            .ok();

        // Expect Ready -> system PrefillAck -> ImageAck -> ONLY latest draft (seq=3) PrefillAck.
        let mut received = Vec::new();
        for _ in 0..4 {
            let raw = client.next().await.expect("frame").expect("ok");
            let parsed: WsPrefillServerMsg = serde_json::from_str(raw.to_text().unwrap()).unwrap();
            received.push(parsed);
        }
        assert!(matches!(received[0], WsPrefillServerMsg::Ready { .. }));
        assert!(matches!(
            received[1],
            WsPrefillServerMsg::PrefillAck { ref stage, ref cache_tier, .. }
            if stage == "system" && cache_tier.as_deref() == Some("l1_tool_bank")
        ));
        assert!(matches!(
            received[2],
            WsPrefillServerMsg::ImageAck { ref sha256, .. } if sha256 == "abc123"
        ));
        assert!(matches!(
            received[3],
            WsPrefillServerMsg::PrefillAck { ref stage, seq: Some(3), .. } if stage == "draft"
        ));

        // Coalescing verified: only 2 prefills ran (system + seq=3), NOT 4!
        assert_eq!(prefill_calls.lock().await.len(), 2);
        assert_eq!(image_calls.load(std::sync::atomic::Ordering::SeqCst), 1);

        // 4. Send commit on the SAME WebSocket and receive streamed tokens + Done!
        client
            .send(WsMessage::Text(
                serde_json::json!({
                    "type": "commit",
                    "text": "Explain how the radix prefix cache works in Perence.",
                    "max_tokens": 32
                })
                .to_string()
                .into(),
            ))
            .await
            .unwrap();

        let tok1: WsPrefillServerMsg =
            serde_json::from_str(client.next().await.unwrap().unwrap().to_text().unwrap()).unwrap();
        let tok2: WsPrefillServerMsg =
            serde_json::from_str(client.next().await.unwrap().unwrap().to_text().unwrap()).unwrap();
        let done: WsPrefillServerMsg =
            serde_json::from_str(client.next().await.unwrap().unwrap().to_text().unwrap()).unwrap();
        assert!(matches!(tok1, WsPrefillServerMsg::Token { ref delta, .. } if delta == "Hello"));
        assert!(matches!(tok2, WsPrefillServerMsg::Token { ref delta, .. } if delta == " world"));
        assert!(matches!(
            done,
            WsPrefillServerMsg::Done { completion_tokens: 2, ref finish_reason, .. }
            if finish_reason == "stop"
        ));
        assert!(commit_tokens_seen.lock().await.is_some());

        let _ = client.close(None).await;
        server_task.await.expect("server exit");
    }

    #[tokio::test]
    async fn tdd_ws_latest_wins_coalescing_during_inflight_prefill_and_cancel() {
        use std::sync::atomic::{AtomicBool, Ordering};
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;
        use tokio::sync::{Notify, mpsc};

        struct SlowMockBackend {
            gate: Arc<Notify>,
            draft_dispatches: Arc<tokio::sync::Mutex<Vec<usize>>>,
            cancel_observed: Arc<AtomicBool>,
        }

        impl WsSessionBackend for SlowMockBackend {
            fn prefill(
                &self,
                req: WsPrefillDispatch,
            ) -> std::pin::Pin<
                Box<dyn Future<Output = Result<PrefixPrefillStats, String>> + Send + '_>,
            > {
                Box::pin(async move {
                    let len = req.tokens.len();
                    if !req.cache_snapshot {
                        let mut calls = self.draft_dispatches.lock().await;
                        let is_first = calls.is_empty();
                        calls.push(len);
                        drop(calls);
                        if is_first {
                            self.gate.notified().await;
                        }
                    }
                    Ok(PrefixPrefillStats {
                        total_tokens: len,
                        reused_tokens: 0,
                        prefilled_tokens: len,
                        cached_snapshot: req.cache_snapshot,
                        used_live_vram: true,
                        prefill_ms: 1.0,
                        restore_ms: 0.0,
                        cache_tier: Some("live_vram".to_string()),
                    })
                })
            }

            fn prewarm_image(
                &self,
                _req: WsImageDispatch,
            ) -> std::pin::Pin<
                Box<dyn Future<Output = Result<WsImageAckStats, String>> + Send + '_>,
            > {
                Box::pin(async move { Err("unused".to_string()) })
            }

            fn commit(
                &self,
                req: WsCommitDispatch,
            ) -> std::pin::Pin<
                Box<
                    dyn Future<
                            Output = Result<mpsc::UnboundedReceiver<WsCommitEvent>, String>,
                        > + Send
                        + '_,
                >,
            > {
                Box::pin(async move {
                    let (tx, rx) = mpsc::unbounded_channel();
                    let stop_flag = req.stop_flag;
                    let cancel_observed = Arc::clone(&self.cancel_observed);
                    tokio::spawn(async move {
                        let _ = tx.send(WsCommitEvent::Token {
                            delta: "Start".to_string(),
                            reasoning_delta: None,
                        });
                        for _ in 0..100 {
                            if stop_flag.load(Ordering::Relaxed) {
                                cancel_observed.store(true, Ordering::SeqCst);
                                break;
                            }
                            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
                        }
                    });
                    Ok(rx)
                })
            }
        }

        let tok = Arc::new(test_tokenizer());
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("local_addr");
        let gate = Arc::new(Notify::new());
        let draft_dispatches = Arc::new(tokio::sync::Mutex::new(Vec::new()));
        let cancel_observed = Arc::new(AtomicBool::new(false));

        let backend: Arc<dyn WsSessionBackend> = Arc::new(SlowMockBackend {
            gate: Arc::clone(&gate),
            draft_dispatches: Arc::clone(&draft_dispatches),
            cancel_observed: Arc::clone(&cancel_observed),
        });
        let info = WsReadyInfo {
            tokenizer: Arc::clone(&tok),
            model_name: "qwen4-35b-a3b".to_string(),
            max_seq_len: 131_072,
            vision_enabled: false,
        };

        let server_task = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.expect("accept");
            let mut raw = Vec::new();
            let mut buf = [0u8; 4096];
            loop {
                let n = sock.read(&mut buf).await.expect("read");
                raw.extend_from_slice(&buf[..n]);
                if raw.windows(4).any(|w| w == b"\r\n\r\n") {
                    break;
                }
            }
            let text = String::from_utf8_lossy(&raw);
            let headers: Vec<(String, String)> = text
                .lines()
                .skip(1)
                .filter_map(|line| {
                    let (k, v) = line.split_once(':')?;
                    Some((k.trim().to_string(), v.trim().to_string()))
                })
                .collect();
            let resp = build_ws_upgrade_response(&headers).expect("upgrade resp");
            sock.write_all(resp.as_bytes()).await.expect("write 101");
            sock.flush().await.expect("flush 101");

            serve_ws_session_stream(sock, async move { Some((info, backend)) }).await;
        });

        let url = format!("ws://{addr}/v1/ws/session");
        let (mut client, _) = tokio_tungstenite::connect_async(&url).await.unwrap();
        let _ready = client.next().await.unwrap().unwrap();

        // System first.
        client
            .send(WsMessage::Text(
                serde_json::json!({
                    "type": "system",
                    "session_id": "ses_coal",
                    "content": "You are a helpful coding agent."
                })
                .to_string()
                .into(),
            ))
            .await
            .unwrap();
        let _sys_ack = client.next().await.unwrap().unwrap();

        // Send draft 1 (blocks on gate), then rapid drafts 2, 3, 4 while draft 1 is in flight.
        for (seq, text) in [
            (1u64, "Explain "),
            (2, "Explain how "),
            (3, "Explain how the "),
            (4, "Explain how the radix prefix cache "),
        ] {
            client
                .send(WsMessage::Text(
                    serde_json::json!({
                        "type": "draft",
                        "seq": seq,
                        "text": text,
                        "min_delta_tokens": 1
                    })
                    .to_string()
                    .into(),
                ))
                .await
                .unwrap();
            if seq == 1 {
                tokio::time::sleep(std::time::Duration::from_millis(20)).await;
            }
        }
        tokio::time::sleep(std::time::Duration::from_millis(25)).await;
        gate.notify_one();

        let ack1: WsPrefillServerMsg =
            serde_json::from_str(client.next().await.unwrap().unwrap().to_text().unwrap()).unwrap();
        let ack2: WsPrefillServerMsg =
            serde_json::from_str(client.next().await.unwrap().unwrap().to_text().unwrap()).unwrap();
        assert!(matches!(ack1, WsPrefillServerMsg::PrefillAck { seq: Some(1), .. }));
        assert!(matches!(ack2, WsPrefillServerMsg::PrefillAck { seq: Some(4), .. }));
        // Only draft 1 and coalesced draft 4 ran (drafts 2 & 3 were dropped!).
        assert_eq!(draft_dispatches.lock().await.len(), 2);

        // Commit then immediately cancel mid-stream.
        client
            .send(WsMessage::Text(
                serde_json::json!({
                    "type": "commit",
                    "text": "Explain how the radix prefix cache works."
                })
                .to_string()
                .into(),
            ))
            .await
            .unwrap();
        let tok_msg: WsPrefillServerMsg =
            serde_json::from_str(client.next().await.unwrap().unwrap().to_text().unwrap()).unwrap();
        assert!(matches!(tok_msg, WsPrefillServerMsg::Token { .. }));

        client
            .send(WsMessage::Text(r#"{"type":"cancel"}"#.to_string().into()))
            .await
            .unwrap();
        let cancel_msg: WsPrefillServerMsg =
            serde_json::from_str(client.next().await.unwrap().unwrap().to_text().unwrap()).unwrap();
        assert!(matches!(cancel_msg, WsPrefillServerMsg::Cancelled { .. }));
        tokio::time::sleep(std::time::Duration::from_millis(25)).await;
        assert!(cancel_observed.load(Ordering::SeqCst));

        // Socket stays alive after cancel!
        client
            .send(WsMessage::Text(r#"{"type":"ping"}"#.to_string().into()))
            .await
            .unwrap();
        let pong: WsPrefillServerMsg =
            serde_json::from_str(client.next().await.unwrap().unwrap().to_text().unwrap()).unwrap();
        assert_eq!(pong, WsPrefillServerMsg::Pong);

        let _ = client.close(None).await;
        server_task.await.expect("server exit");
    }
}
