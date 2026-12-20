use std::collections::HashMap;

use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::model_config::{
    BOS_TOKEN_ID, INST_END_TOKEN_ID, INST_START_TOKEN_ID, MODEL_SETTINGS_END_ID,
    MODEL_SETTINGS_START_ID, ReasoningEffort, SYSTEM_PROMPT_END_ID, SYSTEM_PROMPT_START_ID,
};
use crate::prompt_cache::{PromptCacheConfig, PromptPrefixCache};
use crate::scheduler::WsPrefillSession;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WsOpcode {
    Continuation,
    Text,
    Binary,
    Close,
    Ping,
    Pong,
}

impl WsOpcode {
    fn from_u8(code: u8) -> Result<Self> {
        match code & 0x0F {
            0x0 => Ok(Self::Continuation),
            0x1 => Ok(Self::Text),
            0x2 => Ok(Self::Binary),
            0x8 => Ok(Self::Close),
            0x9 => Ok(Self::Ping),
            0xA => Ok(Self::Pong),
            other => bail!("unsupported WebSocket opcode 0x{other:x}"),
        }
    }

    const fn as_u8(self) -> u8 {
        match self {
            Self::Continuation => 0x0,
            Self::Text => 0x1,
            Self::Binary => 0x2,
            Self::Close => 0x8,
            Self::Ping => 0x9,
            Self::Pong => 0xA,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WsFrame {
    pub fin: bool,
    pub opcode: WsOpcode,
    pub payload: Vec<u8>,
}

pub const MAX_WS_FRAME_BYTES: usize = 16 * 1024 * 1024;

pub fn decode_client_frame(buf: &[u8]) -> Result<(WsFrame, usize)> {
    if buf.len() < 2 {
        bail!("incomplete WebSocket frame header");
    }
    if (buf[0] & 0x70) != 0 {
        bail!("protocol error: non-zero RSV bits in WebSocket frame");
    }
    let fin = (buf[0] & 0x80) != 0;
    let opcode = WsOpcode::from_u8(buf[0] & 0x0F)?;
    let masked = (buf[1] & 0x80) != 0;
    let len_code = (buf[1] & 0x7F) as usize;

    let (payload_len, mut pos) = match len_code {
        0..=125 => (len_code, 2usize),
        126 => {
            if buf.len() < 4 {
                bail!("incomplete 16-bit WebSocket length");
            }
            let n = u16::from_be_bytes([buf[2], buf[3]]) as usize;
            (n, 4usize)
        }
        127 => {
            if buf.len() < 10 {
                bail!("incomplete 64-bit WebSocket length");
            }
            let raw_n = u64::from_be_bytes(buf[2..10].try_into().unwrap());
            if raw_n > MAX_WS_FRAME_BYTES as u64 {
                bail!("frame too large: {raw_n} exceeds {MAX_WS_FRAME_BYTES}");
            }
            (raw_n as usize, 10usize)
        }
        _ => unreachable!(),
    };

    if payload_len > MAX_WS_FRAME_BYTES {
        bail!("frame too large: {payload_len} exceeds {MAX_WS_FRAME_BYTES}");
    }

    let mask_key = if masked {
        if buf.len() < pos + 4 {
            bail!("incomplete WebSocket mask key");
        }
        let k = [buf[pos], buf[pos + 1], buf[pos + 2], buf[pos + 3]];
        pos += 4;
        Some(k)
    } else {
        None
    };

    let total_len = pos
        .checked_add(payload_len)
        .ok_or_else(|| anyhow::anyhow!("frame too large: length overflow"))?;
    if buf.len() < total_len {
        bail!("incomplete WebSocket payload");
    }

    let mut payload = buf[pos..total_len].to_vec();
    if let Some(mask) = mask_key {
        for (i, b) in payload.iter_mut().enumerate() {
            *b ^= mask[i & 3];
        }
    }

    Ok((
        WsFrame {
            fin,
            opcode,
            payload,
        },
        total_len,
    ))
}

pub fn encode_server_frame(opcode: WsOpcode, payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(payload.len() + 10);
    out.push(0x80 | opcode.as_u8());
    let len = payload.len();
    if len <= 125 {
        out.push(len as u8);
    } else if len <= u16::MAX as usize {
        out.push(126);
        out.extend_from_slice(&(len as u16).to_be_bytes());
    } else {
        out.push(127);
        out.extend_from_slice(&(len as u64).to_be_bytes());
    }
    out.extend_from_slice(payload);
    out
}

pub fn encode_server_text_frame(text: &str) -> Vec<u8> {
    encode_server_frame(WsOpcode::Text, text.as_bytes())
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum WsClientCommand {
    Prefill { tokens: Vec<u32> },
    Commit { max_tokens: usize },
    Cancel,
}

pub fn handle_ws_command(session: &mut WsPrefillSession, cmd: WsClientCommand) -> String {
    match cmd {
        WsClientCommand::Prefill { tokens } => {
            let delta = session.update_tokens(&tokens);
            serde_json::json!({
                "type": "prefill_ack",
                "reused_prefix_tokens": delta.reused_prefix_tokens,
                "rollback_tokens": delta.rollback_tokens,
                "prefilled_tokens": delta.new_tokens_to_prefill.len(),
                "committed_len": session.committed_len(),
            })
            .to_string()
        }
        WsClientCommand::Commit { max_tokens } => serde_json::json!({
            "type": "commit_ack",
            "committed_prompt_tokens": session.committed_len(),
            "max_tokens": max_tokens,
        })
        .to_string(),
        WsClientCommand::Cancel => {
            let dropped = session.committed_len();
            *session = WsPrefillSession::new();
            serde_json::json!({
                "type": "cancel_ack",
                "dropped_tokens": dropped,
            })
            .to_string()
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum OpenCodeWsMessage {
    System {
        session_id: Option<String>,
        #[serde(default)]
        messages: Vec<Value>,
        #[serde(default)]
        tools: Option<Vec<Value>>,
        #[serde(default)]
        reasoning_effort: Option<String>,
    },
    Draft {
        session_id: Option<String>,
        text: String,
        #[serde(default)]
        min_delta_tokens: Option<usize>,
    },
    Reset {
        session_id: Option<String>,
    },
    Ping,
}

#[derive(Debug, Clone)]
struct StagedOpenCodeSession {
    messages: Vec<Value>,
    tools: Option<Vec<Value>>,
    reasoning_effort: ReasoningEffort,
    last_aligned_tokens: usize,
}

fn encode_text_tokens(text: &str) -> Vec<u32> {
    text.as_bytes().iter().map(|&b| 1000 + b as u32).collect()
}

fn render_opencode_prefix_tokens(
    messages: &[Value],
    tools: Option<&[Value]>,
    effort: ReasoningEffort,
    strip_trailing_inst_end: bool,
) -> Vec<u32> {
    let mut ids = Vec::with_capacity(256);
    ids.push(BOS_TOKEN_ID);

    let mut sys_joined = String::new();
    let mut start_idx = 0usize;
    while start_idx < messages.len() {
        let role = messages[start_idx]
            .get("role")
            .and_then(|r| r.as_str())
            .unwrap_or("");
        if role != "system" && role != "developer" {
            break;
        }
        if let Some(c) = messages[start_idx].get("content").and_then(|v| v.as_str()) {
            if !sys_joined.is_empty() {
                sys_joined.push_str("\n\n");
            }
            sys_joined.push_str(c);
        }
        start_idx += 1;
    }
    if !sys_joined.is_empty() {
        ids.push(SYSTEM_PROMPT_START_ID);
        ids.extend(encode_text_tokens(&sys_joined));
        ids.push(SYSTEM_PROMPT_END_ID);
    }

    if let Some(ts) = tools
        && !ts.is_empty()
        && let Ok(raw) = serde_json::to_string(ts)
    {
        ids.extend(encode_text_tokens(&raw));
    }

    for m in &messages[start_idx..] {
        let role = m.get("role").and_then(|r| r.as_str()).unwrap_or("user");
        let content = m.get("content").and_then(|c| c.as_str()).unwrap_or("");
        if role == "user" {
            ids.push(INST_START_TOKEN_ID);
            ids.extend(encode_text_tokens(content));
            ids.push(INST_END_TOKEN_ID);
        } else {
            ids.extend(encode_text_tokens(content));
        }
    }

    if strip_trailing_inst_end && ids.last() == Some(&INST_END_TOKEN_ID) {
        ids.pop();
    }
    if !strip_trailing_inst_end {
        let eff_str = effort.as_model_setting().unwrap_or("low");
        ids.push(MODEL_SETTINGS_START_ID);
        ids.extend(encode_text_tokens(&format!(
            "{{\"reasoning_effort\": \"{eff_str}\"}}"
        )));
        ids.push(MODEL_SETTINGS_END_ID);
    }
    ids
}

#[derive(Debug)]
pub struct OpenCodeWsPrefillHandler {
    model_name: String,
    cache: PromptPrefixCache,
    sessions: HashMap<String, StagedOpenCodeSession>,
}

impl OpenCodeWsPrefillHandler {
    pub fn new(model_name: impl Into<String>, cache_cfg: PromptCacheConfig) -> Self {
        Self {
            model_name: model_name.into(),
            cache: PromptPrefixCache::new(cache_cfg),
            sessions: HashMap::new(),
        }
    }

    pub fn ready_banner(&self) -> String {
        serde_json::json!({
            "type": "ready",
            "model": self.model_name,
            "max_seq_len": 1_048_576,
            "protocol": "perence-ws-prefill-v1",
        })
        .to_string()
    }

    pub fn cache(&self) -> &PromptPrefixCache {
        &self.cache
    }

    pub fn handle_message(&mut self, msg: OpenCodeWsMessage) -> String {
        match msg {
            OpenCodeWsMessage::System {
                session_id,
                messages,
                tools,
                reasoning_effort,
            } => {
                let sid = session_id.unwrap_or_else(|| "__default__".to_string());
                let effort = reasoning_effort
                    .as_deref()
                    .and_then(ReasoningEffort::parse)
                    .unwrap_or(ReasoningEffort::High);
                let tokens =
                    render_opencode_prefix_tokens(&messages, tools.as_deref(), effort, false);
                let res = self.cache.prefill_prefix_only(&tokens);
                self.sessions.insert(
                    sid.clone(),
                    StagedOpenCodeSession {
                        messages,
                        tools,
                        reasoning_effort: effort,
                        last_aligned_tokens: res.aligned_tokens,
                    },
                );
                serde_json::json!({
                    "type": "prefill_ack",
                    "stage": "system",
                    "session_id": sid,
                    "total_tokens": res.total_tokens,
                    "reused_tokens": res.reused_tokens,
                    "prefilled_tokens": res.prefilled_tokens,
                    "used_live_vram": res.used_live_vram,
                    "cached_snapshot": res.cached_snapshot,
                    "prefill_ms": res.prefill_ms,
                    "restore_ms": res.restore_ms,
                })
                .to_string()
            }
            OpenCodeWsMessage::Draft {
                session_id,
                text,
                min_delta_tokens,
            } => {
                let sid = session_id.unwrap_or_else(|| "__default__".to_string());
                let min_delta = min_delta_tokens.unwrap_or(4);
                let staged = self
                    .sessions
                    .get(&sid)
                    .cloned()
                    .unwrap_or(StagedOpenCodeSession {
                        messages: Vec::new(),
                        tools: None,
                        reasoning_effort: ReasoningEffort::High,
                        last_aligned_tokens: 0,
                    });
                let mut combined = staged.messages.clone();
                combined.push(serde_json::json!({"role": "user", "content": text}));

                let tokens = render_opencode_prefix_tokens(
                    &combined,
                    staged.tools.as_deref(),
                    staged.reasoning_effort,
                    true,
                );
                let aligned = (tokens.len() / 64) * 64;
                if aligned < 64
                    || (staged.last_aligned_tokens > 0
                        && aligned.saturating_sub(staged.last_aligned_tokens) < min_delta)
                {
                    return serde_json::json!({
                        "type": "prefill_ack",
                        "stage": "draft",
                        "session_id": sid,
                        "total_tokens": tokens.len(),
                        "reused_tokens": staged.last_aligned_tokens.min(aligned),
                        "prefilled_tokens": 0,
                        "used_live_vram": staged.last_aligned_tokens > 0,
                        "cached_snapshot": staged.last_aligned_tokens > 0,
                        "prefill_ms": 0.0,
                        "restore_ms": 0.0,
                    })
                    .to_string();
                }
                let res = self.cache.prefill_prefix_only(&tokens);
                if let Some(entry) = self.sessions.get_mut(&sid) {
                    entry.last_aligned_tokens = res.aligned_tokens;
                }
                serde_json::json!({
                    "type": "prefill_ack",
                    "stage": "draft",
                    "session_id": sid,
                    "total_tokens": res.total_tokens,
                    "reused_tokens": res.reused_tokens,
                    "prefilled_tokens": res.prefilled_tokens,
                    "used_live_vram": res.used_live_vram,
                    "cached_snapshot": res.cached_snapshot,
                    "prefill_ms": res.prefill_ms,
                    "restore_ms": res.restore_ms,
                })
                .to_string()
            }
            OpenCodeWsMessage::Reset { session_id } => {
                let sid = session_id.unwrap_or_else(|| "__default__".to_string());
                self.sessions.remove(&sid);
                serde_json::json!({
                    "type": "reset_ack",
                    "session_id": sid,
                })
                .to_string()
            }
            OpenCodeWsMessage::Ping => serde_json::json!({"type": "pong"}).to_string(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn model_settings_emitted_as_suffix_to_preserve_prefix_cache() {
        let messages = vec![
            json!({ "role": "system", "content": "You are helpful." }),
            json!({ "role": "user", "content": "Explain prefix caching." }),
        ];
        let low = render_opencode_prefix_tokens(&messages, None, ReasoningEffort::Low, false);
        let high = render_opencode_prefix_tokens(&messages, None, ReasoningEffort::High, false);
        let low_idx = low
            .iter()
            .position(|&t| t == MODEL_SETTINGS_START_ID)
            .expect("MODEL_SETTINGS_START_ID present");
        let high_idx = high
            .iter()
            .position(|&t| t == MODEL_SETTINGS_START_ID)
            .expect("MODEL_SETTINGS_START_ID present");
        assert_eq!(low_idx, high_idx);
        assert_eq!(&low[..low_idx], &high[..high_idx]);
        assert_eq!(low.last(), Some(&MODEL_SETTINGS_END_ID));
        assert_eq!(high.last(), Some(&MODEL_SETTINGS_END_ID));

        let warm = render_opencode_prefix_tokens(&messages, None, ReasoningEffort::High, true);
        assert!(
            !warm.contains(&MODEL_SETTINGS_START_ID),
            "warm prefix tokens (strip_trailing_inst_end=true) must omit MODEL_SETTINGS"
        );
    }
}
