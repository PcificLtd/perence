use serde::{Deserialize, Serialize};
use serde_json::Value;

use nemochonk_core::config::{
    ARGS_TOKEN_ID, AVAILABLE_TOOLS_END_ID, AVAILABLE_TOOLS_START_ID, BOS_TOKEN_ID, EOS_TOKEN_ID,
    INST_END_TOKEN_ID, INST_START_TOKEN_ID, MODEL_SETTINGS_END_ID, MODEL_SETTINGS_START_ID,
    ReasoningEffort, SYSTEM_PROMPT_END_ID, SYSTEM_PROMPT_START_ID, THINK_END_TOKEN_ID,
    THINK_START_TOKEN_ID, TOOL_CALLS_TOKEN_ID, TOOL_RESULTS_END_ID, TOOL_RESULTS_START_ID,
};

use crate::tokenizer::{StreamingUtf8Decoder, TekkenTokenizer};

#[derive(Debug, Clone, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default)]
    pub content: Option<Value>,
    #[serde(default)]
    pub tool_calls: Option<Vec<ChatToolCall>>,
    #[serde(default)]
    pub tool_call_id: Option<String>,
    #[serde(default)]
    pub name: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatToolCall {
    #[serde(default)]
    pub id: String,
    #[serde(default = "default_tool_type")]
    pub r#type: String,
    pub function: ChatToolFunction,
}

fn default_tool_type() -> String {
    "function".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatToolFunction {
    pub name: String,
    pub arguments: String,
}

fn extract_text_content(val: &Option<Value>) -> String {
    match val {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(parts)) => {
            let mut out = String::new();
            for p in parts {
                if p.get("type").and_then(|v| v.as_str()) == Some("text")
                    && let Some(t) = p.get("text").and_then(|v| v.as_str())
                {
                    out.push_str(t);
                }
            }
            out
        }
        Some(other) => other.to_string(),
    }
}

pub fn render_chat_tokens(
    tok: &TekkenTokenizer,
    messages: &[ChatMessage],
    tools: Option<&[Value]>,
    reasoning_effort: ReasoningEffort,
) -> Vec<u32> {
    let mut ids = Vec::with_capacity(256);
    ids.push(BOS_TOKEN_ID);

    let mut sys_parts = Vec::new();
    let mut start_idx = 0usize;
    while start_idx < messages.len()
        && matches!(messages[start_idx].role.as_str(), "system" | "developer")
    {
        let txt = extract_text_content(&messages[start_idx].content);
        if !txt.is_empty() {
            sys_parts.push(txt);
        }
        start_idx += 1;
    }
    if !sys_parts.is_empty() {
        ids.push(SYSTEM_PROMPT_START_ID);
        ids.extend(tok.encode_ordinary(&sys_parts.join("\n\n")));
        ids.push(SYSTEM_PROMPT_END_ID);
    }

    if let Some(ts) = tools
        && !ts.is_empty()
        && let Ok(json_str) = serde_json::to_string(ts)
    {
        ids.push(AVAILABLE_TOOLS_START_ID);
        ids.extend(tok.encode_ordinary(&json_str));
        ids.push(AVAILABLE_TOOLS_END_ID);
    }

    let eff_str = reasoning_effort.as_model_setting().unwrap_or("low");
    ids.push(MODEL_SETTINGS_START_ID);
    let settings_json = format!("{{\"reasoning_effort\": \"{eff_str}\"}}");
    ids.extend(tok.encode_ordinary(&settings_json));
    ids.push(MODEL_SETTINGS_END_ID);

    for msg in &messages[start_idx..] {
        match msg.role.as_str() {
            "user" => {
                ids.push(INST_START_TOKEN_ID);
                let txt = extract_text_content(&msg.content);
                ids.extend(tok.encode_ordinary(&txt));
                ids.push(INST_END_TOKEN_ID);
            }
            "assistant" => {
                let txt = extract_text_content(&msg.content);
                if !txt.is_empty() {
                    ids.extend(tok.encode_ordinary(&txt));
                }
                if let Some(ref calls) = msg.tool_calls {
                    for tc in calls {
                        ids.push(TOOL_CALLS_TOKEN_ID);
                        ids.extend(tok.encode_ordinary(&tc.function.name));
                        ids.push(ARGS_TOKEN_ID);
                        ids.extend(tok.encode_ordinary(&tc.function.arguments));
                    }
                }
                ids.push(EOS_TOKEN_ID);
            }
            "tool" => {
                ids.push(TOOL_RESULTS_START_ID);
                let txt = extract_text_content(&msg.content);
                ids.extend(tok.encode_ordinary(&txt));
                ids.push(TOOL_RESULTS_END_ID);
            }
            _ => {
                let txt = extract_text_content(&msg.content);
                if !txt.is_empty() {
                    ids.push(INST_START_TOKEN_ID);
                    ids.extend(tok.encode_ordinary(&txt));
                    ids.push(INST_END_TOKEN_ID);
                }
            }
        }
    }

    if reasoning_effort == ReasoningEffort::None
        && messages
            .last()
            .is_some_and(|m| matches!(m.role.as_str(), "user" | "tool"))
    {
        ids.push(THINK_START_TOKEN_ID);
        ids.push(THINK_END_TOKEN_ID);
    }

    ids
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ResponseDelta {
    Reasoning(String),
    Content(String),
    ToolCall {
        index: usize,
        id: String,
        name: String,
        arguments: String,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ParseState {
    Normal,
    InThink,
    InToolName,
    InToolArgs,
}

pub struct MistralResponseParser {
    state: ParseState,
    utf8: StreamingUtf8Decoder,
    cur_tool_name: String,
    cur_tool_args: String,
    tool_count: usize,
    raw_bytes: Vec<u8>,
}

impl Default for MistralResponseParser {
    fn default() -> Self {
        Self {
            state: ParseState::Normal,
            utf8: StreamingUtf8Decoder::default(),
            cur_tool_name: String::new(),
            cur_tool_args: String::new(),
            tool_count: 0,
            raw_bytes: Vec::with_capacity(64),
        }
    }
}

impl MistralResponseParser {
    pub fn push_token(&mut self, tok: &TekkenTokenizer, id: u32) -> Vec<ResponseDelta> {
        let mut events = Vec::new();
        match id {
            THINK_START_TOKEN_ID => {
                self.flush_text_into(&mut events);
                self.state = ParseState::InThink;
                return events;
            }
            THINK_END_TOKEN_ID => {
                self.flush_text_into(&mut events);
                self.state = ParseState::Normal;
                return events;
            }
            TOOL_CALLS_TOKEN_ID => {
                self.flush_text_into(&mut events);
                self.emit_pending_tool(&mut events);
                self.state = ParseState::InToolName;
                return events;
            }
            ARGS_TOKEN_ID => {
                if self.state == ParseState::InToolName {
                    self.cur_tool_name.push_str(&self.utf8.flush());
                    self.state = ParseState::InToolArgs;
                }
                return events;
            }
            EOS_TOKEN_ID => {
                self.flush_text_into(&mut events);
                self.emit_pending_tool(&mut events);
                return events;
            }
            _ => {}
        }

        self.raw_bytes.clear();
        tok.push_token_bytes(id, true, &mut self.raw_bytes);
        if self.raw_bytes.is_empty() {
            return events;
        }
        let chunk = self.utf8.push(&self.raw_bytes);
        if chunk.is_empty() {
            return events;
        }
        match self.state {
            ParseState::Normal => events.push(ResponseDelta::Content(chunk)),
            ParseState::InThink => events.push(ResponseDelta::Reasoning(chunk)),
            ParseState::InToolName => self.cur_tool_name.push_str(&chunk),
            ParseState::InToolArgs => self.cur_tool_args.push_str(&chunk),
        }
        events
    }

    pub fn finish(&mut self) -> Vec<ResponseDelta> {
        let mut events = Vec::new();
        self.flush_text_into(&mut events);
        self.emit_pending_tool(&mut events);
        events
    }

    fn flush_text_into(&mut self, events: &mut Vec<ResponseDelta>) {
        let tail = self.utf8.flush();
        if tail.is_empty() {
            return;
        }
        match self.state {
            ParseState::Normal => events.push(ResponseDelta::Content(tail)),
            ParseState::InThink => events.push(ResponseDelta::Reasoning(tail)),
            ParseState::InToolName => self.cur_tool_name.push_str(&tail),
            ParseState::InToolArgs => self.cur_tool_args.push_str(&tail),
        }
    }

    fn emit_pending_tool(&mut self, events: &mut Vec<ResponseDelta>) {
        if matches!(self.state, ParseState::InToolName | ParseState::InToolArgs)
            && !self.cur_tool_name.is_empty()
        {
            let idx = self.tool_count;
            self.tool_count += 1;
            events.push(ResponseDelta::ToolCall {
                index: idx,
                id: format!("call_{idx:08x}"),
                name: std::mem::take(&mut self.cur_tool_name).trim().to_string(),
                arguments: std::mem::take(&mut self.cur_tool_args).trim().to_string(),
            });
            self.state = ParseState::Normal;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renders_v15_model_settings_and_turns() {
        let tok = TekkenTokenizer::synthetic_for_test();
        let msgs = vec![
            ChatMessage {
                role: "system".into(),
                content: Some(Value::String("Sys".into())),
                tool_calls: None,
                tool_call_id: None,
                name: None,
            },
            ChatMessage {
                role: "user".into(),
                content: Some(Value::String("Hi".into())),
                tool_calls: None,
                tool_call_id: None,
                name: None,
            },
        ];
        let ids = render_chat_tokens(&tok, &msgs, None, ReasoningEffort::Low);
        let decoded = tok.decode(&ids, false);
        assert_eq!(
            decoded,
            "<s>[SYSTEM_PROMPT]Sys[/SYSTEM_PROMPT][MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST]Hi[/INST]"
        );

        let ids_none = render_chat_tokens(&tok, &msgs, None, ReasoningEffort::None);
        let decoded_none = tok.decode(&ids_none, false);
        assert_eq!(
            decoded_none,
            "<s>[SYSTEM_PROMPT]Sys[/SYSTEM_PROMPT][MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST]Hi[/INST][THINK][/THINK]"
        );
    }

    #[test]
    fn response_parser_splits_think_content_and_tool_calls() {
        let tok = TekkenTokenizer::synthetic_for_test();
        let mut p = MistralResponseParser::default();
        let mut seq = vec![THINK_START_TOKEN_ID];
        seq.extend(tok.encode_ordinary("2+2=4"));
        seq.push(THINK_END_TOKEN_ID);
        seq.extend(tok.encode_ordinary("The answer is 4."));
        seq.push(TOOL_CALLS_TOKEN_ID);
        seq.extend(tok.encode_ordinary("get_weather"));
        seq.push(ARGS_TOKEN_ID);
        seq.extend(tok.encode_ordinary("{\"city\":\"Paris\"}"));
        seq.push(EOS_TOKEN_ID);

        let mut reasoning = String::new();
        let mut content = String::new();
        let mut tools = Vec::new();
        for id in seq {
            for ev in p.push_token(&tok, id) {
                match ev {
                    ResponseDelta::Reasoning(s) => reasoning.push_str(&s),
                    ResponseDelta::Content(s) => content.push_str(&s),
                    ResponseDelta::ToolCall { name, arguments, .. } => {
                        tools.push((name, arguments));
                    }
                }
            }
        }
        assert_eq!(reasoning, "2+2=4");
        assert_eq!(content, "The answer is 4.");
        assert_eq!(
            tools,
            vec![("get_weather".to_string(), "{\"city\":\"Paris\"}".to_string())]
        );
    }
}
