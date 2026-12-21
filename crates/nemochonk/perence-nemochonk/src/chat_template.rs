use std::borrow::Cow;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use nemochonk_core::config::{
    ARGS_TOKEN_ID, AVAILABLE_TOOLS_END_ID, AVAILABLE_TOOLS_START_ID, BOS_TOKEN_ID, EOS_TOKEN_ID,
    IMG_BREAK_TOKEN_ID, IMG_END_TOKEN_ID, IMG_TOKEN_ID, INST_END_TOKEN_ID, INST_START_TOKEN_ID,
    MODEL_SETTINGS_END_ID, MODEL_SETTINGS_START_ID, ReasoningEffort, SYSTEM_PROMPT_END_ID,
    SYSTEM_PROMPT_START_ID, THINK_END_TOKEN_ID, THINK_START_TOKEN_ID, TOOL_CALLS_TOKEN_ID,
    TOOL_RESULTS_END_ID, TOOL_RESULTS_START_ID, VisionImageSpan,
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

fn extract_text_content(val: &Option<Value>) -> Cow<'_, str> {
    match val {
        None | Some(Value::Null) => Cow::Borrowed(""),
        Some(Value::String(s)) => Cow::Borrowed(s.as_str()),
        Some(Value::Array(parts)) => {
            let mut single: Option<&str> = None;
            let mut out = String::new();
            let mut multi = false;
            for p in parts {
                if p.get("type").and_then(|v| v.as_str()) == Some("text")
                    && let Some(t) = p.get("text").and_then(|v| v.as_str())
                {
                    if multi {
                        out.push_str(t);
                    } else if let Some(prev) = single {
                        out.reserve(prev.len() + t.len());
                        out.push_str(prev);
                        out.push_str(t);
                        multi = true;
                    } else {
                        single = Some(t);
                    }
                }
            }
            if multi {
                Cow::Owned(out)
            } else {
                Cow::Borrowed(single.unwrap_or(""))
            }
        }
        Some(other) => Cow::Owned(other.to_string()),
    }
}

fn image_url_of_part(part: &Value) -> Option<&str> {
    if part.get("type").and_then(|v| v.as_str()) != Some("image_url") {
        return None;
    }
    let val = part.get("image_url")?;
    if let Some(s) = val.as_str() {
        return Some(s);
    }
    val.get("url").and_then(|v| v.as_str())
}

pub fn extract_image_urls(messages: &[ChatMessage]) -> Vec<String> {
    let mut start_idx = 0usize;
    while start_idx < messages.len()
        && matches!(messages[start_idx].role.as_str(), "system" | "developer")
    {
        start_idx += 1;
    }
    let mut urls = Vec::new();
    for msg in &messages[start_idx..] {
        if msg.role != "user" {
            continue;
        }
        if let Some(Value::Array(parts)) = &msg.content {
            for p in parts {
                if let Some(u) = image_url_of_part(p) {
                    urls.push(u.to_string());
                }
            }
        }
    }
    urls
}

pub fn render_chat_tokens(
    tok: &TekkenTokenizer,
    messages: &[ChatMessage],
    tools: Option<&[Value]>,
    reasoning_effort: ReasoningEffort,
) -> Vec<u32> {
    render_chat_tokens_with_images(tok, messages, tools, reasoning_effort, &[]).0
}

pub fn render_chat_tokens_with_images(
    tok: &TekkenTokenizer,
    messages: &[ChatMessage],
    tools: Option<&[Value]>,
    reasoning_effort: ReasoningEffort,
    image_spans: &[VisionImageSpan],
) -> (Vec<u32>, Vec<usize>) {
    let mut ids = Vec::with_capacity(256);
    let mut img_positions = Vec::new();
    let mut span_idx = 0usize;
    ids.push(BOS_TOKEN_ID);

    let mut sys_parts: Vec<Cow<'_, str>> = Vec::new();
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
        if sys_parts.len() == 1 {
            tok.encode_ordinary_into(&sys_parts[0], &mut ids);
        } else {
            let total_len: usize =
                sys_parts.iter().map(|s| s.len()).sum::<usize>() + (sys_parts.len() - 1) * 2;
            let mut joined = String::with_capacity(total_len);
            for (i, part) in sys_parts.iter().enumerate() {
                if i > 0 {
                    joined.push_str("\n\n");
                }
                joined.push_str(part);
            }
            tok.encode_ordinary_into(&joined, &mut ids);
        }
        ids.push(SYSTEM_PROMPT_END_ID);
    }

    if let Some(ts) = tools
        && !ts.is_empty()
        && let Ok(json_str) = serde_json::to_string(ts)
    {
        ids.push(AVAILABLE_TOOLS_START_ID);
        tok.encode_ordinary_into(&json_str, &mut ids);
        ids.push(AVAILABLE_TOOLS_END_ID);
    }

    let eff_str = reasoning_effort.as_model_setting().unwrap_or("low");
    ids.push(MODEL_SETTINGS_START_ID);
    let settings_cow: Cow<'static, str> = match eff_str {
        "low" => Cow::Borrowed("{\"reasoning_effort\": \"low\"}"),
        "high" => Cow::Borrowed("{\"reasoning_effort\": \"high\"}"),
        "max" => Cow::Borrowed("{\"reasoning_effort\": \"max\"}"),
        other => Cow::Owned(format!("{{\"reasoning_effort\": \"{other}\"}}")),
    };
    tok.encode_ordinary_into(&settings_cow, &mut ids);
    ids.push(MODEL_SETTINGS_END_ID);

    for msg in &messages[start_idx..] {
        match msg.role.as_str() {
            "user" => {
                ids.push(INST_START_TOKEN_ID);
                if let Some(Value::Array(parts)) = &msg.content
                    && !image_spans.is_empty()
                {
                    for p in parts {
                        if image_url_of_part(p).is_some() && span_idx < image_spans.len() {
                            let sp = image_spans[span_idx];
                            span_idx += 1;
                            for r in 0..sp.merged_h {
                                for _ in 0..sp.merged_w {
                                    img_positions.push(ids.len());
                                    ids.push(IMG_TOKEN_ID);
                                }
                                if r + 1 < sp.merged_h {
                                    ids.push(IMG_BREAK_TOKEN_ID);
                                } else {
                                    ids.push(IMG_END_TOKEN_ID);
                                }
                            }
                        } else if p.get("type").and_then(|v| v.as_str()) == Some("text")
                            && let Some(t) = p.get("text").and_then(|v| v.as_str())
                        {
                            tok.encode_ordinary_into(t, &mut ids);
                        }
                    }
                } else {
                    let txt = extract_text_content(&msg.content);
                    tok.encode_ordinary_into(&txt, &mut ids);
                }
                ids.push(INST_END_TOKEN_ID);
            }
            "assistant" => {
                let txt = extract_text_content(&msg.content);
                if !txt.is_empty() {
                    tok.encode_ordinary_into(&txt, &mut ids);
                }
                if let Some(ref calls) = msg.tool_calls {
                    for tc in calls {
                        ids.push(TOOL_CALLS_TOKEN_ID);
                        tok.encode_ordinary_into(&tc.function.name, &mut ids);
                        ids.push(ARGS_TOKEN_ID);
                        tok.encode_ordinary_into(&tc.function.arguments, &mut ids);
                    }
                }
                ids.push(EOS_TOKEN_ID);
            }
            "tool" => {
                ids.push(TOOL_RESULTS_START_ID);
                let txt = extract_text_content(&msg.content);
                tok.encode_ordinary_into(&txt, &mut ids);
                ids.push(TOOL_RESULTS_END_ID);
            }
            _ => {
                let txt = extract_text_content(&msg.content);
                if !txt.is_empty() {
                    ids.push(INST_START_TOKEN_ID);
                    tok.encode_ordinary_into(&txt, &mut ids);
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

    (ids, img_positions)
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
pub enum ResponseDeltaRef<'a> {
    Reasoning(&'a str),
    Content(&'a str),
    ToolCall {
        index: usize,
        name: &'a str,
        arguments: &'a str,
    },
}

impl ResponseDeltaRef<'_> {
    pub fn into_owned(self) -> ResponseDelta {
        match self {
            Self::Reasoning(s) => ResponseDelta::Reasoning(s.to_string()),
            Self::Content(s) => ResponseDelta::Content(s.to_string()),
            Self::ToolCall {
                index,
                name,
                arguments,
            } => ResponseDelta::ToolCall {
                index,
                id: format!("call_{index:08x}"),
                name: name.to_string(),
                arguments: arguments.to_string(),
            },
        }
    }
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
    scratch: String,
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
            scratch: String::with_capacity(64),
        }
    }
}

impl MistralResponseParser {
    pub fn push_token(&mut self, tok: &TekkenTokenizer, id: u32) -> Vec<ResponseDelta> {
        let mut events = Vec::new();
        self.push_token_with(tok, id, |d| events.push(d.into_owned()));
        events
    }

    pub fn push_token_with(
        &mut self,
        tok: &TekkenTokenizer,
        id: u32,
        mut emit: impl FnMut(ResponseDeltaRef<'_>),
    ) {
        match id {
            THINK_START_TOKEN_ID => {
                self.flush_text_with(&mut emit);
                self.state = ParseState::InThink;
                return;
            }
            THINK_END_TOKEN_ID => {
                self.flush_text_with(&mut emit);
                self.state = ParseState::Normal;
                return;
            }
            TOOL_CALLS_TOKEN_ID => {
                self.flush_text_with(&mut emit);
                self.emit_pending_tool_with(&mut emit);
                self.state = ParseState::InToolName;
                return;
            }
            ARGS_TOKEN_ID => {
                if self.state == ParseState::InToolName {
                    self.utf8.flush_into(&mut self.cur_tool_name);
                    self.state = ParseState::InToolArgs;
                }
                return;
            }
            EOS_TOKEN_ID => {
                self.flush_text_with(&mut emit);
                self.emit_pending_tool_with(&mut emit);
                return;
            }
            _ => {}
        }

        self.raw_bytes.clear();
        tok.push_token_bytes(id, true, &mut self.raw_bytes);
        if self.raw_bytes.is_empty() {
            return;
        }
        match self.state {
            ParseState::Normal => {
                self.scratch.clear();
                self.utf8.push_into(&self.raw_bytes, &mut self.scratch);
                if !self.scratch.is_empty() {
                    emit(ResponseDeltaRef::Content(&self.scratch));
                }
            }
            ParseState::InThink => {
                self.scratch.clear();
                self.utf8.push_into(&self.raw_bytes, &mut self.scratch);
                if !self.scratch.is_empty() {
                    emit(ResponseDeltaRef::Reasoning(&self.scratch));
                }
            }
            ParseState::InToolName => {
                self.utf8.push_into(&self.raw_bytes, &mut self.cur_tool_name);
            }
            ParseState::InToolArgs => {
                self.utf8.push_into(&self.raw_bytes, &mut self.cur_tool_args);
            }
        }
    }

    pub fn finish(&mut self) -> Vec<ResponseDelta> {
        let mut events = Vec::new();
        self.finish_with(|d| events.push(d.into_owned()));
        events
    }

    pub fn finish_with(&mut self, mut emit: impl FnMut(ResponseDeltaRef<'_>)) {
        self.flush_text_with(&mut emit);
        self.emit_pending_tool_with(&mut emit);
    }

    fn flush_text_with(&mut self, emit: &mut impl FnMut(ResponseDeltaRef<'_>)) {
        match self.state {
            ParseState::Normal => {
                self.scratch.clear();
                self.utf8.flush_into(&mut self.scratch);
                if !self.scratch.is_empty() {
                    emit(ResponseDeltaRef::Content(&self.scratch));
                }
            }
            ParseState::InThink => {
                self.scratch.clear();
                self.utf8.flush_into(&mut self.scratch);
                if !self.scratch.is_empty() {
                    emit(ResponseDeltaRef::Reasoning(&self.scratch));
                }
            }
            ParseState::InToolName => {
                self.utf8.flush_into(&mut self.cur_tool_name);
            }
            ParseState::InToolArgs => {
                self.utf8.flush_into(&mut self.cur_tool_args);
            }
        }
    }

    fn emit_pending_tool_with(&mut self, emit: &mut impl FnMut(ResponseDeltaRef<'_>)) {
        if matches!(self.state, ParseState::InToolName | ParseState::InToolArgs)
            && !self.cur_tool_name.is_empty()
        {
            let idx = self.tool_count;
            self.tool_count += 1;
            emit(ResponseDeltaRef::ToolCall {
                index: idx,
                name: self.cur_tool_name.trim(),
                arguments: self.cur_tool_args.trim(),
            });
            self.cur_tool_name.clear();
            self.cur_tool_args.clear();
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

    #[test]
    fn extract_text_content_borrows_without_cloning() {
        let s = Some(Value::String("hello world".into()));
        assert!(matches!(extract_text_content(&s), Cow::Borrowed("hello world")));

        let single_arr = Some(serde_json::json!([{"type": "text", "text": "only part"}]));
        assert!(matches!(
            extract_text_content(&single_arr),
            Cow::Borrowed("only part")
        ));

        let multi_arr = Some(serde_json::json!([
            {"type": "text", "text": "a"},
            {"type": "image_url", "image_url": {"url": "x"}},
            {"type": "text", "text": "b"}
        ]));
        assert_eq!(extract_text_content(&multi_arr), "ab");
    }

    #[test]
    fn render_chat_tokens_handles_multi_system_and_efforts() {
        let tok = TekkenTokenizer::synthetic_for_test();
        let msgs = vec![
            ChatMessage {
                role: "system".into(),
                content: Some(Value::String("S1".into())),
                tool_calls: None,
                tool_call_id: None,
                name: None,
            },
            ChatMessage {
                role: "system".into(),
                content: Some(Value::String("S2".into())),
                tool_calls: None,
                tool_call_id: None,
                name: None,
            },
            ChatMessage {
                role: "user".into(),
                content: Some(Value::String("Q".into())),
                tool_calls: None,
                tool_call_id: None,
                name: None,
            },
        ];
        let ids_high = render_chat_tokens(&tok, &msgs, None, ReasoningEffort::High);
        assert_eq!(
            tok.decode(&ids_high, false),
            "<s>[SYSTEM_PROMPT]S1\n\nS2[/SYSTEM_PROMPT][MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]Q[/INST]"
        );
        let ids_max = render_chat_tokens(&tok, &msgs, None, ReasoningEffort::Max);
        assert_eq!(
            tok.decode(&ids_max, false),
            "<s>[SYSTEM_PROMPT]S1\n\nS2[/SYSTEM_PROMPT][MODEL_SETTINGS]{\"reasoning_effort\": \"max\"}[/MODEL_SETTINGS][INST]Q[/INST]"
        );
    }

    #[test]
    fn push_token_with_matches_push_token_with_split_utf8_and_multiple_tools() {
        let tok = TekkenTokenizer::synthetic_for_test();
        let mut seq = vec![THINK_START_TOKEN_ID];
        seq.extend(tok.encode_ordinary("hm 🚀"));
        seq.push(THINK_END_TOKEN_ID);
        seq.extend(tok.encode_ordinary("ok 🚀"));
        seq.push(TOOL_CALLS_TOKEN_ID);
        seq.extend(tok.encode_ordinary("fn_a"));
        seq.push(ARGS_TOKEN_ID);
        seq.extend(tok.encode_ordinary("{\"x\":1}"));
        seq.push(TOOL_CALLS_TOKEN_ID);
        seq.extend(tok.encode_ordinary("fn_b"));
        seq.push(ARGS_TOKEN_ID);
        seq.extend(tok.encode_ordinary("{\"y\":2}"));
        seq.push(EOS_TOKEN_ID);

        let mut p1 = MistralResponseParser::default();
        let mut p2 = MistralResponseParser::default();
        let mut out1 = Vec::new();
        let mut out2 = Vec::new();
        for id in seq {
            out1.extend(p1.push_token(&tok, id));
            p2.push_token_with(&tok, id, |d| out2.push(d.into_owned()));
        }
        out1.extend(p1.finish());
        p2.finish_with(|d| out2.push(d.into_owned()));
        assert_eq!(out1, out2);
    }

    #[test]
    fn extract_image_urls_and_render_with_images_emit_pixtral_grid() {
        let tok = TekkenTokenizer::synthetic_for_test();
        let msgs = vec![ChatMessage {
            role: "user".into(),
            content: Some(serde_json::json!([
                {"type": "text", "text": "Hi "},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}},
                {"type": "image_url", "image_url": "data:image/png;base64,BBB"},
                {"type": "text", "text": "?"}
            ])),
            tool_calls: None,
            tool_call_id: None,
            name: None,
        }];
        let urls = extract_image_urls(&msgs);
        assert_eq!(
            urls,
            vec!["data:image/png;base64,AAA", "data:image/png;base64,BBB"]
        );
        let spans = [
            VisionImageSpan { merged_h: 2, merged_w: 3 },
            VisionImageSpan { merged_h: 1, merged_w: 2 },
        ];
        let (ids, positions) =
            render_chat_tokens_with_images(&tok, &msgs, None, ReasoningEffort::None, &spans);
        assert_eq!(positions.len(), 2 * 3 + 2);
        for &p in &positions {
            assert_eq!(ids[p], IMG_TOKEN_ID);
        }
        let img1_start = positions[0];
        assert_eq!(
            &ids[img1_start..img1_start + 10],
            &[
                IMG_TOKEN_ID,
                IMG_TOKEN_ID,
                IMG_TOKEN_ID,
                IMG_BREAK_TOKEN_ID,
                IMG_TOKEN_ID,
                IMG_TOKEN_ID,
                IMG_TOKEN_ID,
                IMG_END_TOKEN_ID,
                IMG_TOKEN_ID,
                IMG_TOKEN_ID,
            ]
        );
        assert_eq!(ids[img1_start + 10], IMG_END_TOKEN_ID);
    }
}
