use anyhow::{Context, Result, bail};
use serde_json::{Map, Value};

pub const MSG_MODEL: &str = "<|message_model|>";
pub const CONTENT_TEXT: &str = "<|content_text|>";
pub const CONTENT_THINKING: &str = "<|content_thinking|>";
pub const CONTENT_INVOKE_TOOL_JSON: &str = "<|content_invoke_tool_json|>";
pub const CONTENT_INVOKE_TOOL_TEXT: &str = "<|content_invoke_tool_text|>";
pub const CONTENT_TOOL_ERROR: &str = "<|content_tool_error|>";
pub const END_MESSAGE: &str = "<|end_message|>";
pub const CONTENT_MODEL_END_SAMPLING: &str = "<|content_model_end_sampling|>";

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ReasoningEffort {
    None,
    Minimal,
    Low,
    Medium,
    High,
    XHigh,
    Max,
    Custom(f64),
}

impl ReasoningEffort {
    pub fn value(self) -> f64 {
        match self {
            Self::None => 0.0,
            Self::Minimal => 0.1,
            Self::Low => 0.2,
            Self::Medium => 0.7,
            Self::High => 0.9,
            Self::XHigh | Self::Max => 0.99,
            Self::Custom(v) => v,
        }
    }

    pub fn from_name(name: &str) -> Result<Self> {
        match name.trim() {
            "none" => Ok(Self::None),
            "minimal" => Ok(Self::Minimal),
            "low" => Ok(Self::Low),
            "medium" => Ok(Self::Medium),
            "high" => Ok(Self::High),
            "xhigh" => Ok(Self::XHigh),
            "max" => Ok(Self::Max),
            _ => bail!("Unknown reasoning_effort: {name}"),
        }
    }

    pub fn from_value(value: &Value) -> Result<Option<f64>> {
        match value {
            Value::Null => Ok(None),
            Value::String(s) => Ok(Some(Self::from_name(s)?.value())),
            Value::Number(n) => {
                let v = n
                    .as_f64()
                    .context("reasoning_effort number is not finite")?;
                check_effort_range(v)?;
                Ok(Some(v))
            }
            Value::Bool(b) => {
                let v = if *b { 1.0 } else { 0.0 };
                check_effort_range(v)?;
                Ok(Some(v))
            }
            _ => bail!("reasoning_effort must be a string or a number in [0.0, 0.99]"),
        }
    }
}

fn check_effort_range(v: f64) -> Result<()> {
    if !(0.0..=0.99).contains(&v) {
        bail!("reasoning_effort must be in [0.0, 0.99]");
    }
    Ok(())
}

fn format_effort_number(num: f64) -> String {
    if num == 0.0 {
        return "0".to_string();
    }
    match serde_json::Number::from_f64(num) {
        Some(n) => n.to_string(),
        None => num.to_string(),
    }
}

#[derive(Debug, Clone, Copy)]
pub struct ChatTemplateConfig {
    pub default_effort: ReasoningEffort,
}

impl Default for ChatTemplateConfig {
    fn default() -> Self {
        Self {
            default_effort: ReasoningEffort::Low,
        }
    }
}

impl ChatTemplateConfig {
    pub fn jinja_exact() -> Self {
        Self {
            default_effort: ReasoningEffort::High,
        }
    }
}

fn is_truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().is_some_and(|f| f != 0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

fn nonempty_string(value: Option<&Value>) -> Option<&str> {
    value.and_then(Value::as_str).filter(|s| !s.is_empty())
}

fn json_dump_sorted_compact(value: &Value) -> String {
    match value {
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            let mut out = String::from("{");
            for (i, key) in keys.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str(&json_dump_compact(&Value::String((*key).clone())));
                out.push(':');
                out.push_str(&json_dump_sorted_compact(&map[*key]));
            }
            out.push('}');
            out
        }
        Value::Array(items) => {
            let mut out = String::from("[");
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str(&json_dump_sorted_compact(item));
            }
            out.push(']');
            out
        }
        other => json_dump_compact(other),
    }
}

fn json_dump_compact(value: &Value) -> String {
    serde_json::to_string(value).unwrap_or_else(|_| "null".to_string())
}

fn effort_number(effort: Option<&Value>, config: &ChatTemplateConfig) -> Result<f64> {
    let num = match effort {
        None => config.default_effort.value(),
        Some(v) => ReasoningEffort::from_value(v)?.unwrap_or_else(|| config.default_effort.value()),
    };
    check_effort_range(num)?;
    Ok(num)
}

fn render_effort_block(effort: Option<&Value>, config: &ChatTemplateConfig) -> Result<String> {
    let num = effort_number(effort, config)?;
    Ok(format!(
        "<|message_system|><|content_text|>Thinking effort level: {}<|end_message|>",
        format_effort_number(num)
    ))
}

fn render_tools_block(tools: &Value) -> Result<String> {
    let arr = tools.as_array().context("tools must be a JSON array")?;
    if arr.is_empty() {
        return Ok(String::new());
    }
    let mut specs: Vec<Value> = Vec::with_capacity(arr.len());
    for tool in arr {
        let tool_obj = tool
            .as_object()
            .context("each tool must be a JSON object")?;
        let fn_obj: Map<String, Value> = match tool_obj.get("function") {
            Some(v) => v.as_object().cloned().unwrap_or_default(),
            None => tool_obj.clone(),
        };
        let description = match fn_obj.get("description") {
            Some(v) if is_truthy(v) => v.clone(),
            _ => Value::String(String::new()),
        };
        let name = fn_obj
            .get("name")
            .cloned()
            .context("tool function name is required")?;
        let parameters = match fn_obj.get("parameters") {
            Some(v) if is_truthy(v) => v.clone(),
            _ => Value::Object(Map::new()),
        };
        let tool_type = match tool_obj.get("type") {
            Some(v) if is_truthy(v) => v.clone(),
            _ => Value::String("function".to_string()),
        };
        let mut spec = Map::new();
        spec.insert("description".to_string(), description);
        spec.insert("name".to_string(), name);
        spec.insert("parameters".to_string(), parameters);
        spec.insert("type".to_string(), tool_type);
        specs.push(Value::Object(spec));
    }
    Ok(format!(
        "<|message_system|>tool_declare<|content_xml|>{}<|end_message|>",
        json_dump_sorted_compact(&Value::Array(specs))
    ))
}

pub fn render_with_config(
    messages: &Value,
    tools: Option<&Value>,
    reasoning_effort: Option<&Value>,
    config: &ChatTemplateConfig,
) -> Result<String> {
    let message_list = messages
        .as_array()
        .context("messages must be a JSON array")?;
    let mut out = String::new();
    if let Some(tools_value) = tools
        && is_truthy(tools_value)
    {
        out.push_str(&render_tools_block(tools_value)?);
    }

    let mut effort_emitted = false;
    for message in message_list {
        let obj = message
            .as_object()
            .context("each message must be a JSON object")?;
        let role = obj.get("role").and_then(Value::as_str).unwrap_or("");
        let role_token = match role {
            "user" => "<|message_user|>",
            "assistant" => "<|message_model|>",
            "system" => "<|message_system|>",
            "tool" => "<|message_tool|>",
            _ => bail!("Unknown message role: {role}"),
        };
        if !effort_emitted && role != "system" {
            out.push_str(&render_effort_block(reasoning_effort, config)?);
            effort_emitted = true;
        }

        let mut header = role_token.to_string();
        if role == "tool" {
            if let Some(name) = nonempty_string(obj.get("name")) {
                header.push_str(name);
            } else if let Some(tool_call_id) = nonempty_string(obj.get("tool_call_id")) {
                for prev in message_list {
                    let Some(prev_obj) = prev.as_object() else {
                        continue;
                    };
                    if prev_obj.get("role").and_then(Value::as_str) != Some("assistant") {
                        continue;
                    }
                    let Some(tool_calls) = prev_obj.get("tool_calls").filter(|v| is_truthy(v))
                    else {
                        continue;
                    };
                    let Some(tool_call_list) = tool_calls.as_array() else {
                        continue;
                    };
                    for tc in tool_call_list {
                        let Some(tc_obj) = tc.as_object() else {
                            continue;
                        };
                        if nonempty_string(tc_obj.get("id")) == Some(tool_call_id)
                            && let Some(fn_name) = tc_obj
                                .get("function")
                                .and_then(Value::as_object)
                                .and_then(|f| f.get("name"))
                                .and_then(Value::as_str)
                        {
                            header.push_str(fn_name);
                        }
                    }
                }
            }
        } else if role == "assistant"
            && let Some(name) = nonempty_string(obj.get("name"))
        {
            header.push_str(name);
        }
        let rtok = header;

        if role == "assistant"
            && let Some(reasoning) = obj.get("reasoning_content").filter(|v| is_truthy(v))
        {
            let reasoning_text = reasoning.as_str().unwrap_or("");
            out.push_str(&rtok);
            out.push_str("<|content_thinking|>");
            out.push_str(reasoning_text);
            out.push_str("<|end_message|>");
        }

        match obj.get("content") {
            Some(Value::String(s)) => {
                let suppress = role == "assistant"
                    && (is_truthy(obj.get("tool_calls").unwrap_or(&Value::Null))
                        || is_truthy(obj.get("reasoning_content").unwrap_or(&Value::Null)));
                if !s.is_empty() || !suppress {
                    out.push_str(&rtok);
                    out.push_str("<|content_text|>");
                    out.push_str(s);
                    out.push_str("<|end_message|>");
                }
            }
            Some(content) if is_truthy(content) => {
                let parts = content
                    .as_array()
                    .context("message content parts must be a JSON array")?;
                for part in parts {
                    match part {
                        Value::String(s) => {
                            out.push_str(&rtok);
                            out.push_str("<|content_text|>");
                            out.push_str(s);
                            out.push_str("<|end_message|>");
                        }
                        _ => {
                            let part_type = part.get("type").and_then(Value::as_str);
                            match part_type {
                                None | Some("text") | Some("input_text") => {
                                    let text =
                                        part.get("text").and_then(Value::as_str).unwrap_or("");
                                    out.push_str(&rtok);
                                    out.push_str("<|content_text|>");
                                    out.push_str(text);
                                    out.push_str("<|end_message|>");
                                }
                                Some("image") | Some("input_image") | Some("image_url") => {
                                    if role != "user" && role != "tool" {
                                        bail!(
                                            "Image content is only supported for user and tool messages"
                                        );
                                    }
                                    out.push_str(&rtok);
                                    out.push_str(
                                        "<|content_image|><|unused_200054|><|end_message|>",
                                    );
                                }
                                Some("audio") | Some("input_audio") | Some("audio_url") => {
                                    bail!("Inkling 2 does not accept audio input");
                                }
                                Some(other) => {
                                    bail!("Unsupported content part type: {other}");
                                }
                            }
                        }
                    }
                }
            }
            _ => {}
        }

        if role == "assistant"
            && let Some(tool_calls) = obj.get("tool_calls").filter(|v| is_truthy(v))
        {
            let tool_call_list = tool_calls
                .as_array()
                .context("tool_calls must be a JSON array")?;
            for tc in tool_call_list {
                let fn_obj = tc
                    .get("function")
                    .and_then(Value::as_object)
                    .context("tool call function name must be a string")?;
                let fn_name = fn_obj
                    .get("name")
                    .and_then(Value::as_str)
                    .context("tool call function name must be a string")?;
                if let Some(assistant_name) = nonempty_string(obj.get("name"))
                    && assistant_name != fn_name
                {
                    bail!("assistant name {assistant_name} does not match its tool call {fn_name}");
                }
                let args_value = match fn_obj.get("arguments") {
                    Some(v) if is_truthy(v) => v.clone(),
                    _ => Value::Object(Map::new()),
                };
                if args_value.is_string() {
                    bail!(
                        "tool call arguments must be a parsed object, not a JSON string; canonicalize upstream"
                    );
                }
                let args_obj = args_value
                    .as_object()
                    .context("tool call arguments must be an object")?;
                let mut keys: Vec<&String> = args_obj.keys().collect();
                keys.sort();
                out.push_str("<|message_model|>");
                out.push_str(fn_name);
                out.push_str("<|content_invoke_tool_json|>");
                out.push_str("{\"name\":");
                out.push_str(&json_dump_compact(&Value::String(fn_name.to_string())));
                out.push_str(",\"args\":{");
                for (i, key) in keys.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    out.push_str(&json_dump_compact(&Value::String((*key).clone())));
                    out.push(':');
                    out.push_str(&json_dump_compact(&args_obj[*key]));
                }
                out.push_str("}}<|end_message|>");
            }
        }

        if role == "assistant" {
            out.push_str(CONTENT_MODEL_END_SAMPLING);
        }
    }

    if !effort_emitted {
        out.push_str(&render_effort_block(reasoning_effort, config)?);
    }
    Ok(out)
}

pub fn render(
    messages: &Value,
    tools: Option<&Value>,
    reasoning_effort: Option<ReasoningEffort>,
) -> Result<String> {
    let effort_value = reasoning_effort.map(|e| serde_json::json!(e.value()));
    render_with_config(
        messages,
        tools,
        effort_value.as_ref(),
        &ChatTemplateConfig::default(),
    )
}

pub fn render_jinja_exact(
    messages: &Value,
    tools: Option<&Value>,
    reasoning_effort: Option<&Value>,
) -> Result<String> {
    render_with_config(
        messages,
        tools,
        reasoning_effort,
        &ChatTemplateConfig::jinja_exact(),
    )
}

#[derive(Debug, Clone, PartialEq)]
pub enum ContentPart {
    Text(String),
    ImageUrl(String),
}

impl ContentPart {
    pub fn to_value(&self) -> Value {
        match self {
            Self::Text(text) => serde_json::json!({"type": "text", "text": text}),
            Self::ImageUrl(url) => {
                serde_json::json!({"type": "image_url", "image_url": {"url": url}})
            }
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq)]
pub enum ChatContent {
    #[default]
    Absent,
    Text(String),
    Parts(Vec<ContentPart>),
}

#[derive(Debug, Clone, PartialEq)]
pub struct ChatToolCall {
    pub id: String,
    pub name: String,
    pub arguments: Value,
}

impl ChatToolCall {
    pub fn new(id: impl Into<String>, name: impl Into<String>, arguments: Value) -> Self {
        Self {
            id: id.into(),
            name: name.into(),
            arguments,
        }
    }

    pub fn to_value(&self) -> Value {
        serde_json::json!({
            "id": self.id,
            "type": "function",
            "function": {"name": self.name, "arguments": self.arguments},
        })
    }
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct ChatMessage {
    pub role: String,
    pub content: ChatContent,
    pub name: Option<String>,
    pub reasoning_content: Option<String>,
    pub tool_calls: Vec<ChatToolCall>,
    pub tool_call_id: Option<String>,
}

impl ChatMessage {
    pub fn text(role: impl Into<String>, text: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: ChatContent::Text(text.into()),
            ..Self::default()
        }
    }

    pub fn parts(role: impl Into<String>, parts: Vec<ContentPart>) -> Self {
        Self {
            role: role.into(),
            content: ChatContent::Parts(parts),
            ..Self::default()
        }
    }

    pub fn with_tool_call_id(mut self, id: impl Into<String>) -> Self {
        self.tool_call_id = Some(id.into());
        self
    }

    pub fn to_value(&self) -> Value {
        let mut obj = Map::new();
        obj.insert("role".to_string(), Value::String(self.role.clone()));
        match &self.content {
            ChatContent::Absent => {}
            ChatContent::Text(text) => {
                obj.insert("content".to_string(), Value::String(text.clone()));
            }
            ChatContent::Parts(parts) => {
                obj.insert(
                    "content".to_string(),
                    Value::Array(parts.iter().map(ContentPart::to_value).collect()),
                );
            }
        }
        if let Some(name) = &self.name {
            obj.insert("name".to_string(), Value::String(name.clone()));
        }
        if let Some(reasoning) = &self.reasoning_content {
            obj.insert(
                "reasoning_content".to_string(),
                Value::String(reasoning.clone()),
            );
        }
        if !self.tool_calls.is_empty() {
            obj.insert(
                "tool_calls".to_string(),
                Value::Array(self.tool_calls.iter().map(ChatToolCall::to_value).collect()),
            );
        }
        if let Some(id) = &self.tool_call_id {
            obj.insert("tool_call_id".to_string(), Value::String(id.clone()));
        }
        Value::Object(obj)
    }
}

pub fn tool_declaration(
    name: impl Into<String>,
    description: impl Into<String>,
    parameters: Value,
) -> Value {
    serde_json::json!({
        "type": "function",
        "function": {
            "name": name.into(),
            "description": description.into(),
            "parameters": parameters,
        },
    })
}

pub fn render_typed(
    messages: &[ChatMessage],
    tools: Option<&Value>,
    reasoning_effort: Option<ReasoningEffort>,
    config: &ChatTemplateConfig,
) -> Result<String> {
    let values: Vec<Value> = messages.iter().map(ChatMessage::to_value).collect();
    let effort_value = reasoning_effort.map(|e| serde_json::json!(e.value()));
    render_with_config(&Value::Array(values), tools, effort_value.as_ref(), config)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ToolArgsStreaming {
    #[default]
    HoldUntilValid,
    StreamRawSpan,
}

#[derive(Debug, Clone)]
pub struct ResponseParserConfig {
    pub tool_args_streaming: ToolArgsStreaming,
    pub reasoning_token_budget: Option<usize>,
    pub tool_call_id_prefix: String,
}

impl Default for ResponseParserConfig {
    fn default() -> Self {
        Self {
            tool_args_streaming: ToolArgsStreaming::HoldUntilValid,
            reasoning_token_budget: None,
            tool_call_id_prefix: "call_".to_string(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinishReason {
    EndSampling,
    Eof,
}

#[derive(Debug, Clone, PartialEq)]
pub enum ParserEvent {
    ReasoningDelta(String),
    ContentDelta(String),
    ToolErrorDelta(String),
    ToolCallStart {
        index: usize,
        id: String,
        name: String,
    },
    ToolCallArgsDelta {
        index: usize,
        arguments: String,
    },
    ToolCallEnd {
        index: usize,
    },
    InvalidToolCall {
        raw: String,
        error: String,
    },
    Finished {
        reason: FinishReason,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub struct ParsedToolCall {
    pub id: String,
    pub name: String,
    pub arguments: Value,
    pub arguments_json: String,
    pub raw: String,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct ParsedResponse {
    pub reasoning_content: String,
    pub content: String,
    pub tool_calls: Vec<ParsedToolCall>,
    pub tool_error: String,
    pub tool_text: String,
    pub errors: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Marker {
    MsgModel,
    Text,
    Thinking,
    InvokeJson,
    InvokeText,
    ToolError,
    EndMessage,
    EndSampling,
}

const MARKER_STRINGS: [(Marker, &str); 8] = [
    (Marker::MsgModel, MSG_MODEL),
    (Marker::Text, CONTENT_TEXT),
    (Marker::Thinking, CONTENT_THINKING),
    (Marker::InvokeJson, CONTENT_INVOKE_TOOL_JSON),
    (Marker::InvokeText, CONTENT_INVOKE_TOOL_TEXT),
    (Marker::ToolError, CONTENT_TOOL_ERROR),
    (Marker::EndMessage, END_MESSAGE),
    (Marker::EndSampling, CONTENT_MODEL_END_SAMPLING),
];

fn find_earliest_marker(buffer: &str) -> Option<(usize, Marker, usize)> {
    let mut best: Option<(usize, Marker, usize)> = None;
    for &(marker, text) in &MARKER_STRINGS {
        if let Some(idx) = buffer.find(text)
            && best.is_none_or(|(b, _, _)| idx < b)
        {
            best = Some((idx, marker, text.len()));
        }
    }
    best
}

fn held_suffix_len(buffer: &str) -> usize {
    let max_hold = MARKER_STRINGS
        .iter()
        .map(|&(_, t)| t.len().saturating_sub(1))
        .max()
        .unwrap_or(0)
        .min(buffer.len());
    for k in (1..=max_hold).rev() {
        let start = buffer.len() - k;
        if !buffer.is_char_boundary(start) {
            continue;
        }
        let suffix = &buffer[start..];
        if MARKER_STRINGS
            .iter()
            .any(|&(_, t)| t.len() > suffix.len() && t.starts_with(suffix))
        {
            return k;
        }
    }
    0
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum State {
    Header,
    Reasoning,
    Content,
    ToolJson,
    ToolText,
    ToolError,
}

fn scan_json_value_end(raw: &str, start: usize) -> usize {
    let bytes = raw.as_bytes();
    if start >= bytes.len() {
        return raw.len();
    }
    match bytes[start] {
        b'"' => {
            let mut i = start + 1;
            let mut escape = false;
            while i < bytes.len() {
                let b = bytes[i];
                if escape {
                    escape = false;
                } else if b == b'\\' {
                    escape = true;
                } else if b == b'"' {
                    return i + 1;
                }
                i += 1;
            }
            raw.len()
        }
        b'{' | b'[' => {
            let mut depth = 0usize;
            let mut in_string = false;
            let mut escape = false;
            let mut i = start;
            while i < bytes.len() {
                let b = bytes[i];
                if escape {
                    escape = false;
                } else if in_string {
                    if b == b'\\' {
                        escape = true;
                    } else if b == b'"' {
                        in_string = false;
                    }
                } else if b == b'"' {
                    in_string = true;
                } else if b == b'{' || b == b'[' {
                    depth += 1;
                } else if b == b'}' || b == b']' {
                    depth -= 1;
                    if depth == 0 {
                        return i + 1;
                    }
                }
                i += 1;
            }
            raw.len()
        }
        _ => {
            let mut i = start;
            while i < bytes.len()
                && !matches!(bytes[i], b',' | b'}' | b']' | b' ' | b'\t' | b'\n' | b'\r')
            {
                i += 1;
            }
            i
        }
    }
}

fn top_level_value_span(raw: &str, key: &str) -> Option<String> {
    let bytes = raw.as_bytes();
    let mut depth = 0i32;
    let mut in_string = false;
    let mut escape = false;
    let mut string_start = 0usize;
    let mut last_string: Option<String> = None;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if escape {
            escape = false;
            i += 1;
            continue;
        }
        if in_string {
            if b == b'\\' {
                escape = true;
            } else if b == b'"' {
                in_string = false;
                if depth == 1 {
                    last_string = Some(raw[string_start + 1..i].to_string());
                }
            }
            i += 1;
            continue;
        }
        match b {
            b'"' => {
                in_string = true;
                string_start = i;
            }
            b':' if depth == 1 && last_string.as_deref() == Some(key) => {
                let mut value_start = i + 1;
                while value_start < bytes.len()
                    && matches!(bytes[value_start], b' ' | b'\t' | b'\n' | b'\r')
                {
                    value_start += 1;
                }
                if value_start >= bytes.len() {
                    return None;
                }
                let end = scan_json_value_end(raw, value_start);
                return Some(raw[value_start..end].to_string());
            }
            b'{' | b'[' => depth += 1,
            b'}' | b']' => depth -= 1,
            _ => {}
        }
        i += 1;
    }
    None
}

fn partial_string_value(raw: &str, key: &str) -> Option<String> {
    let span = top_level_value_span(raw, key)?;
    let span = span.trim();
    if !span.starts_with('"') {
        return None;
    }
    serde_json::from_str::<String>(span).ok()
}

#[derive(Debug)]
pub struct InklingResponseParser {
    config: ResponseParserConfig,
    state: State,
    buffer: String,
    header: String,
    seen_any_marker: bool,
    finished: bool,
    counted_this_push: bool,
    reasoning_tokens: usize,
    reasoning_budget_exceeded: bool,
    tool_counter: usize,
    current_tool_index: usize,
    current_tool_id: Option<String>,
    current_tool_name: Option<String>,
    tool_start_emitted: bool,
    emitted_span_len: usize,
    tool_raw: String,
    response: ParsedResponse,
}

impl Default for InklingResponseParser {
    fn default() -> Self {
        Self::new(ResponseParserConfig::default())
    }
}

impl InklingResponseParser {
    pub fn new(config: ResponseParserConfig) -> Self {
        Self {
            config,
            state: State::Header,
            buffer: String::new(),
            header: String::new(),
            seen_any_marker: false,
            finished: false,
            counted_this_push: false,
            reasoning_tokens: 0,
            reasoning_budget_exceeded: false,
            tool_counter: 0,
            current_tool_index: 0,
            current_tool_id: None,
            current_tool_name: None,
            tool_start_emitted: false,
            emitted_span_len: 0,
            tool_raw: String::new(),
            response: ParsedResponse::default(),
        }
    }

    pub fn parse_text(text: &str, config: &ResponseParserConfig) -> ParsedResponse {
        let mut parser = Self::new(config.clone());
        parser.push(text);
        parser.finish();
        parser.response().clone()
    }

    pub fn response(&self) -> &ParsedResponse {
        &self.response
    }

    pub fn is_finished(&self) -> bool {
        self.finished
    }

    pub fn reasoning_token_count(&self) -> usize {
        self.reasoning_tokens
    }

    pub fn reasoning_budget_exceeded(&self) -> bool {
        self.reasoning_budget_exceeded
    }

    pub fn should_force_end_message(&self) -> bool {
        self.reasoning_budget_exceeded && !self.finished
    }

    pub fn push_token(&mut self, token_text: &str) -> Vec<ParserEvent> {
        self.push_chunk(token_text)
    }

    pub fn push(&mut self, chunk: &str) -> Vec<ParserEvent> {
        self.push_chunk(chunk)
    }

    fn push_chunk(&mut self, chunk: &str) -> Vec<ParserEvent> {
        if self.finished {
            return Vec::new();
        }
        self.counted_this_push = false;
        self.buffer.push_str(chunk);
        let mut events = Vec::new();
        self.process(&mut events, false);
        events
    }

    pub fn finish(&mut self) -> Vec<ParserEvent> {
        if self.finished {
            return Vec::new();
        }
        self.counted_this_push = true;
        let mut events = Vec::new();
        self.process(&mut events, true);
        if !self.finished {
            match self.state {
                State::ToolJson => self.finalize_tool(&mut events),
                State::Header if !self.header.is_empty() && !self.seen_any_marker => {
                    let text = std::mem::take(&mut self.header);
                    self.response.content.push_str(&text);
                    events.push(ParserEvent::ContentDelta(text));
                }
                _ => {}
            }
            self.finished = true;
            events.push(ParserEvent::Finished {
                reason: FinishReason::Eof,
            });
        }
        events
    }

    fn process(&mut self, events: &mut Vec<ParserEvent>, final_: bool) {
        loop {
            if self.finished {
                self.buffer.clear();
                break;
            }
            match find_earliest_marker(&self.buffer) {
                Some((idx, marker, mlen)) => {
                    let preceding = self.buffer[..idx].to_string();
                    self.buffer.drain(..idx + mlen);
                    if !preceding.is_empty() {
                        self.handle_body(&preceding, events);
                    }
                    self.handle_marker(marker, events);
                }
                None => {
                    if final_ {
                        let rest = std::mem::take(&mut self.buffer);
                        if !rest.is_empty() {
                            self.handle_body(&rest, events);
                        }
                    } else {
                        let safe = self.buffer.len() - held_suffix_len(&self.buffer);
                        if safe > 0 {
                            let text = self.buffer[..safe].to_string();
                            self.buffer.drain(..safe);
                            self.handle_body(&text, events);
                        }
                    }
                    break;
                }
            }
        }
    }

    fn count_reasoning(&mut self) {
        if !self.counted_this_push {
            self.counted_this_push = true;
            self.reasoning_tokens += 1;
            if let Some(budget) = self.config.reasoning_token_budget
                && self.reasoning_tokens > budget
            {
                self.reasoning_budget_exceeded = true;
            }
        }
    }

    fn handle_body(&mut self, text: &str, events: &mut Vec<ParserEvent>) {
        match self.state {
            State::Header => self.header.push_str(text),
            State::Reasoning => {
                self.count_reasoning();
                self.response.reasoning_content.push_str(text);
                events.push(ParserEvent::ReasoningDelta(text.to_string()));
            }
            State::Content => {
                self.response.content.push_str(text);
                events.push(ParserEvent::ContentDelta(text.to_string()));
            }
            State::ToolJson => {
                self.tool_raw.push_str(text);
                if self.config.tool_args_streaming == ToolArgsStreaming::StreamRawSpan {
                    self.emit_span_events(events);
                }
            }
            State::ToolText => {
                self.response.tool_text.push_str(text);
                self.response.content.push_str(text);
                events.push(ParserEvent::ContentDelta(text.to_string()));
            }
            State::ToolError => {
                self.response.tool_error.push_str(text);
                events.push(ParserEvent::ToolErrorDelta(text.to_string()));
            }
        }
    }

    fn flush_header_as_content(&mut self, events: &mut Vec<ParserEvent>) {
        if !self.header.is_empty() {
            let text = std::mem::take(&mut self.header);
            self.response.content.push_str(&text);
            events.push(ParserEvent::ContentDelta(text));
        }
    }

    fn handle_marker(&mut self, marker: Marker, events: &mut Vec<ParserEvent>) {
        let had_seen_marker = self.seen_any_marker;
        self.seen_any_marker = true;
        match marker {
            Marker::EndSampling => {
                match self.state {
                    State::ToolJson => self.finalize_tool(events),
                    State::Header => {
                        if !had_seen_marker {
                            self.flush_header_as_content(events);
                        }
                        self.header.clear();
                    }
                    _ => {}
                }
                self.finished = true;
                self.buffer.clear();
                events.push(ParserEvent::Finished {
                    reason: FinishReason::EndSampling,
                });
            }
            Marker::EndMessage => match self.state {
                State::ToolJson => {
                    self.finalize_tool(events);
                    self.state = State::Content;
                }
                State::Header => {
                    self.flush_header_as_content(events);
                    self.state = State::Content;
                }
                _ => self.state = State::Content,
            },
            Marker::MsgModel => {
                if self.state == State::ToolJson {
                    self.finalize_tool(events);
                }
                self.state = State::Header;
                self.header.clear();
            }
            Marker::Text => {
                if self.state == State::ToolJson {
                    self.finalize_tool(events);
                }
                self.state = State::Content;
                self.header.clear();
            }
            Marker::Thinking => {
                if self.state == State::ToolJson {
                    self.finalize_tool(events);
                }
                self.state = State::Reasoning;
                self.header.clear();
            }
            Marker::InvokeJson => {
                if self.state == State::ToolJson {
                    self.finalize_tool(events);
                }
                self.state = State::ToolJson;
                self.tool_raw.clear();
                let header_name = self.header.trim();
                self.current_tool_name = if header_name.is_empty() {
                    None
                } else {
                    Some(header_name.to_string())
                };
                self.current_tool_index = self.tool_counter;
                self.current_tool_id = Some(format!(
                    "{}{}",
                    self.config.tool_call_id_prefix, self.tool_counter
                ));
                self.tool_counter += 1;
                self.tool_start_emitted = false;
                self.emitted_span_len = 0;
                self.header.clear();
                if self.config.tool_args_streaming == ToolArgsStreaming::StreamRawSpan
                    && let Some(name) = self.current_tool_name.clone()
                {
                    self.emit_tool_start(&name, events);
                }
            }
            Marker::InvokeText => {
                if self.state == State::ToolJson {
                    self.finalize_tool(events);
                }
                self.state = State::ToolText;
                self.header.clear();
            }
            Marker::ToolError => {
                if self.state == State::ToolJson {
                    self.finalize_tool(events);
                }
                self.state = State::ToolError;
                self.header.clear();
            }
        }
    }

    fn emit_tool_start(&mut self, name: &str, events: &mut Vec<ParserEvent>) {
        let id = self.current_tool_id.clone().unwrap_or_default();
        events.push(ParserEvent::ToolCallStart {
            index: self.current_tool_index,
            id,
            name: name.to_string(),
        });
        self.current_tool_name = Some(name.to_string());
        self.tool_start_emitted = true;
    }

    fn emit_span_events(&mut self, events: &mut Vec<ParserEvent>) {
        if !self.tool_start_emitted {
            let known = self
                .current_tool_name
                .clone()
                .or_else(|| partial_string_value(&self.tool_raw, "name"));
            if let Some(name) = known {
                self.emit_tool_start(&name, events);
            }
        }
        if self.tool_start_emitted
            && let Some(span) = top_level_value_span(&self.tool_raw, "args")
            && span.starts_with('{')
            && span.len() > self.emitted_span_len
            && let Some(delta) = span.get(self.emitted_span_len..)
            && !delta.is_empty()
        {
            events.push(ParserEvent::ToolCallArgsDelta {
                index: self.current_tool_index,
                arguments: delta.to_string(),
            });
            self.emitted_span_len = span.len();
        }
    }

    fn tool_error(&mut self, raw: &str, error: String, events: &mut Vec<ParserEvent>) {
        self.response.errors.push(format!("{error}: {raw}"));
        events.push(ParserEvent::InvalidToolCall {
            raw: raw.to_string(),
            error,
        });
    }

    fn finalize_tool(&mut self, events: &mut Vec<ParserEvent>) {
        let raw = std::mem::take(&mut self.tool_raw);
        let trimmed = raw.trim();
        let id = self.current_tool_id.take().unwrap_or_else(|| {
            format!(
                "{}{}",
                self.config.tool_call_id_prefix, self.current_tool_index
            )
        });
        let header_name = self.current_tool_name.take();
        let index = self.current_tool_index;
        let was_start_emitted = self.tool_start_emitted;
        let emitted = self.emitted_span_len;
        self.tool_start_emitted = false;
        self.emitted_span_len = 0;

        let parsed: std::result::Result<Map<String, Value>, String> =
            match serde_json::from_str::<Value>(trimmed) {
                Ok(Value::Object(map)) => Ok(map),
                Ok(_) => Err("tool call payload must be a JSON object".to_string()),
                Err(e) => Err(format!("invalid tool call JSON: {e}")),
            };
        let obj = match parsed {
            Ok(map) => map,
            Err(error) => {
                self.tool_error(&raw, error, events);
                return;
            }
        };
        let name = obj
            .get("name")
            .and_then(Value::as_str)
            .map(ToString::to_string)
            .or(header_name);
        let Some(name) = name else {
            self.tool_error(&raw, "tool call missing name".to_string(), events);
            return;
        };
        let args = obj
            .get("args")
            .or_else(|| obj.get("arguments"))
            .or_else(|| obj.get("parameters"))
            .cloned()
            .unwrap_or_else(|| Value::Object(Map::new()));
        if !args.is_object() {
            self.tool_error(
                &raw,
                "tool call args must be a JSON object".to_string(),
                events,
            );
            return;
        }
        let arguments_json = json_dump_compact(&args);
        match self.config.tool_args_streaming {
            ToolArgsStreaming::HoldUntilValid => {
                events.push(ParserEvent::ToolCallStart {
                    index,
                    id: id.clone(),
                    name: name.clone(),
                });
                events.push(ParserEvent::ToolCallArgsDelta {
                    index,
                    arguments: arguments_json.clone(),
                });
                events.push(ParserEvent::ToolCallEnd { index });
            }
            ToolArgsStreaming::StreamRawSpan => {
                if !was_start_emitted {
                    events.push(ParserEvent::ToolCallStart {
                        index,
                        id: id.clone(),
                        name: name.clone(),
                    });
                }
                let mut remainder = String::new();
                if let Some(span) = top_level_value_span(&raw, "args")
                    && span.len() > emitted
                {
                    remainder = span.get(emitted..).unwrap_or("").to_string();
                }
                if remainder.is_empty() && emitted == 0 {
                    remainder = arguments_json.clone();
                }
                if !remainder.is_empty() {
                    events.push(ParserEvent::ToolCallArgsDelta {
                        index,
                        arguments: remainder,
                    });
                }
                events.push(ParserEvent::ToolCallEnd { index });
            }
        }
        self.response.tool_calls.push(ParsedToolCall {
            id,
            name,
            arguments: args,
            arguments_json,
            raw,
        });
    }
}

pub fn count_reasoning_tokens_in_ids(ids: &[u32], thinking_id: u32, end_ids: &[u32]) -> usize {
    let mut in_reasoning = false;
    let mut count = 0usize;
    for &id in ids {
        if id == thinking_id {
            in_reasoning = true;
            continue;
        }
        if end_ids.contains(&id) {
            in_reasoning = false;
            continue;
        }
        if in_reasoning {
            count += 1;
        }
    }
    count
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct StreamToolCallDelta {
    pub index: usize,
    pub id: Option<String>,
    pub name: Option<String>,
    pub arguments: Option<String>,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct StreamDelta {
    pub reasoning_content: Option<String>,
    pub content: Option<String>,
    pub tool_calls: Vec<StreamToolCallDelta>,
}

impl StreamDelta {
    pub fn to_json(&self) -> Value {
        let mut obj = Map::new();
        if let Some(reasoning) = &self.reasoning_content {
            obj.insert(
                "reasoning_content".to_string(),
                Value::String(reasoning.clone()),
            );
        }
        if let Some(content) = &self.content {
            obj.insert("content".to_string(), Value::String(content.clone()));
        }
        if !self.tool_calls.is_empty() {
            let calls: Vec<Value> = self
                .tool_calls
                .iter()
                .map(|call| {
                    let mut call_obj = Map::new();
                    call_obj.insert("index".to_string(), serde_json::json!(call.index));
                    if let Some(id) = &call.id {
                        call_obj.insert("type".to_string(), Value::String("function".to_string()));
                        call_obj.insert("id".to_string(), Value::String(id.clone()));
                    }
                    let mut function = Map::new();
                    if let Some(name) = &call.name {
                        function.insert("name".to_string(), Value::String(name.clone()));
                    }
                    if let Some(arguments) = &call.arguments {
                        function.insert("arguments".to_string(), Value::String(arguments.clone()));
                    }
                    if !function.is_empty() {
                        call_obj.insert("function".to_string(), Value::Object(function));
                    }
                    Value::Object(call_obj)
                })
                .collect();
            obj.insert("tool_calls".to_string(), Value::Array(calls));
        }
        Value::Object(obj)
    }
}

pub fn event_to_stream_delta(event: &ParserEvent) -> Option<StreamDelta> {
    match event {
        ParserEvent::ReasoningDelta(text) => Some(StreamDelta {
            reasoning_content: Some(text.clone()),
            ..StreamDelta::default()
        }),
        ParserEvent::ContentDelta(text) | ParserEvent::ToolErrorDelta(text) => Some(StreamDelta {
            content: Some(text.clone()),
            ..StreamDelta::default()
        }),
        ParserEvent::ToolCallStart { index, id, name } => Some(StreamDelta {
            tool_calls: vec![StreamToolCallDelta {
                index: *index,
                id: Some(id.clone()),
                name: Some(name.clone()),
                arguments: None,
            }],
            ..StreamDelta::default()
        }),
        ParserEvent::ToolCallArgsDelta { index, arguments } => Some(StreamDelta {
            tool_calls: vec![StreamToolCallDelta {
                index: *index,
                id: None,
                name: None,
                arguments: Some(arguments.clone()),
            }],
            ..StreamDelta::default()
        }),
        ParserEvent::ToolCallEnd { .. }
        | ParserEvent::InvalidToolCall { .. }
        | ParserEvent::Finished { .. } => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn msgs(value: Value) -> Value {
        value
    }

    #[test]
    fn effort_mapping_names_numeric_and_invalid() {
        let config = ChatTemplateConfig::jinja_exact();
        for (given, rendered) in [
            ("none", "0"),
            ("minimal", "0.1"),
            ("low", "0.2"),
            ("medium", "0.7"),
            ("high", "0.9"),
            ("xhigh", "0.99"),
            ("max", "0.99"),
            (" low ", "0.2"),
        ] {
            let out = render_with_config(
                &msgs(serde_json::json!([{"role": "user", "content": "Hi"}])),
                None,
                Some(&serde_json::json!(given)),
                &config,
            )
            .unwrap();
            assert!(
                out.contains(&format!("Thinking effort level: {rendered}<|end_message|>")),
                "{given}: {out}"
            );
        }
        for (given, rendered) in [(0.0, "0"), (0.5, "0.5"), (0.07, "0.07"), (0.99, "0.99")] {
            let out = render_with_config(
                &msgs(serde_json::json!([{"role": "user", "content": "Hi"}])),
                None,
                Some(&serde_json::json!(given)),
                &config,
            )
            .unwrap();
            assert!(
                out.contains(&format!("Thinking effort level: {rendered}<")),
                "{out}"
            );
        }
        let hi = render_with_config(
            &msgs(serde_json::json!([{"role": "user", "content": "Hi"}])),
            None,
            Some(&serde_json::json!(0.3333333333333333_f64)),
            &config,
        )
        .unwrap();
        assert!(
            hi.contains("Thinking effort level: 0.3333333333333333<"),
            "{hi}"
        );
        for bad in [
            serde_json::json!("bogus"),
            serde_json::json!("Low"),
            serde_json::json!(1.0),
            serde_json::json!(-0.1),
        ] {
            assert!(
                render_with_config(
                    &msgs(serde_json::json!([{"role": "user", "content": "Hi"}])),
                    None,
                    Some(&bad),
                    &config,
                )
                .is_err(),
                "{bad} must be rejected"
            );
        }
    }

    #[test]
    fn serving_default_is_low_jinja_default_is_point_nine() {
        let messages = serde_json::json!([{"role": "user", "content": "Hello"}]);
        let serving = render(&messages, None, None).unwrap();
        assert_eq!(
            serving,
            "<|message_system|><|content_text|>Thinking effort level: 0.2<|end_message|><|message_user|><|content_text|>Hello<|end_message|>"
        );
        let jinja = render_jinja_exact(&messages, None, None).unwrap();
        assert_eq!(
            jinja,
            "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|><|message_user|><|content_text|>Hello<|end_message|>"
        );
    }

    #[test]
    fn effort_position_system_first_and_system_only() {
        let out = render_jinja_exact(
            &serde_json::json!([
                {"role": "system", "content": "You are helpful."},
                {"role": "user", "content": "Hi"},
            ]),
            None,
            None,
        )
        .unwrap();
        assert_eq!(
            out,
            "<|message_system|><|content_text|>You are helpful.<|end_message|><|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|><|message_user|><|content_text|>Hi<|end_message|>"
        );
        let system_only = render_jinja_exact(
            &serde_json::json!([{"role": "system", "content": "only system"}]),
            None,
            None,
        )
        .unwrap();
        assert_eq!(
            system_only,
            "<|message_system|><|content_text|>only system<|end_message|><|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>"
        );
    }

    #[test]
    fn tools_declaration_exact_sorted_compact() {
        let tools = serde_json::json!([{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }]);
        let out = render_jinja_exact(
            &serde_json::json!([{"role": "user", "content": "Weather?"}]),
            Some(&tools),
            None,
        )
        .unwrap();
        assert_eq!(
            out,
            "<|message_system|>tool_declare<|content_xml|>[{\"description\":\"Get weather\",\"name\":\"get_weather\",\"parameters\":{\"properties\":{\"city\":{\"type\":\"string\"}},\"required\":[\"city\"],\"type\":\"object\"},\"type\":\"function\"}]<|end_message|><|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|><|message_user|><|content_text|>Weather?<|end_message|>"
        );
        let bare = serde_json::json!([{"name": "bare"}]);
        let out = render_with_config(
            &serde_json::json!([{"role": "user", "content": "x"}]),
            Some(&bare),
            Some(&serde_json::json!("none")),
            &ChatTemplateConfig::jinja_exact(),
        )
        .unwrap();
        assert!(out.starts_with(
            "<|message_system|>tool_declare<|content_xml|>[{\"description\":\"\",\"name\":\"bare\",\"parameters\":{},\"type\":\"function\"}]<|end_message|>"
        ));
    }

    #[test]
    fn tool_flow_history_exact() {
        let messages = serde_json::json!([
            {"role": "user", "content": "Weather in SF?"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": {"city": "SF"}},
                }],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "sunny 70F"},
            {"role": "assistant", "content": "It is sunny."},
        ]);
        let out = render_jinja_exact(&messages, None, Some(&serde_json::json!("low"))).unwrap();
        assert_eq!(
            out,
            "<|message_system|><|content_text|>Thinking effort level: 0.2<|end_message|><|message_user|><|content_text|>Weather in SF?<|end_message|><|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"SF\"}}<|end_message|><|content_model_end_sampling|><|message_tool|>get_weather<|content_text|>sunny 70F<|end_message|><|message_model|><|content_text|>It is sunny.<|end_message|><|content_model_end_sampling|>"
        );
    }

    #[test]
    fn assistant_reasoning_content_and_multipart_exact() {
        let reasoning = render_jinja_exact(
            &serde_json::json!([{
                "role": "assistant",
                "content": "Hey",
                "reasoning_content": "thinking...",
            }]),
            None,
            None,
        )
        .unwrap();
        assert_eq!(
            reasoning,
            "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|><|message_model|><|content_thinking|>thinking...<|end_message|><|message_model|><|content_text|>Hey<|end_message|><|content_model_end_sampling|>"
        );

        let multimodal = render_jinja_exact(
            &serde_json::json!([{
                "role": "user",
                "content": [
                    {"type": "text", "text": "Describe this"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}},
                ],
            }]),
            None,
            None,
        )
        .unwrap();
        assert_eq!(
            multimodal,
            "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|><|message_user|><|content_text|>Describe this<|end_message|><|message_user|><|content_image|><|unused_200054|><|end_message|>"
        );

        let parts = render_jinja_exact(
            &serde_json::json!([{
                "role": "user",
                "content": ["part1", {"type": "text", "text": "part2"}, {"text": "part3"}],
            }]),
            None,
            Some(&serde_json::json!("none")),
        )
        .unwrap();
        assert_eq!(
            parts,
            "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>part1<|end_message|><|message_user|><|content_text|>part2<|end_message|><|message_user|><|content_text|>part3<|end_message|>"
        );
    }

    #[test]
    fn tool_call_args_rendering_rules() {
        let out = render_jinja_exact(
            &serde_json::json!([{
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": "c",
                    "type": "function",
                    "function": {
                        "name": "f",
                        "arguments": {
                            "z": {"a": 2, "b": 1},
                            "a": [3, 2],
                            "f": 2.0,
                            "s": "caf\u{e9} <tag>",
                        },
                    },
                }],
            }]),
            None,
            None,
        )
        .unwrap();
        assert!(out.contains(
            "{\"name\":\"f\",\"args\":{\"a\":[3,2],\"f\":2.0,\"s\":\"caf\u{e9} <tag>\",\"z\":{\"a\":2,\"b\":1}}}"
        ), "{out}");

        let empty = render_jinja_exact(
            &serde_json::json!([{
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": "c", "type": "function",
                    "function": {"name": "f", "arguments": ""},
                }],
            }]),
            None,
            None,
        )
        .unwrap();
        assert!(empty.contains("\"args\":{}"), "{empty}");

        let bad_string = serde_json::json!([{
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": "c", "type": "function",
                "function": {"name": "f", "arguments": "{\"x\":1}"},
            }],
        }]);
        let err = render_jinja_exact(&bad_string, None, None)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("must be a parsed object, not a JSON string"),
            "{err}"
        );

        let bad_list = serde_json::json!([{
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": "c", "type": "function",
                "function": {"name": "f", "arguments": [1, 2]},
            }],
        }]);
        let err = render_jinja_exact(&bad_list, None, None)
            .unwrap_err()
            .to_string();
        assert!(err.contains("must be an object"), "{err}");

        let mismatch = serde_json::json!([{
            "role": "assistant", "name": "bob", "content": "",
            "tool_calls": [{
                "id": "c", "type": "function",
                "function": {"name": "f", "arguments": {}},
            }],
        }]);
        let err = render_jinja_exact(&mismatch, None, None)
            .unwrap_err()
            .to_string();
        assert!(err.contains("does not match its tool call"), "{err}");
    }

    #[test]
    fn content_and_role_edge_cases() {
        assert!(
            render_jinja_exact(
                &serde_json::json!([{"role": "alien", "content": "x"}]),
                None,
                None,
            )
            .is_err()
        );
        let assistant_image = serde_json::json!([{
            "role": "assistant",
            "content": [{"type": "image_url", "image_url": {"url": "data:x"}}],
        }]);
        assert!(render_jinja_exact(&assistant_image, None, None).is_err());
        let audio = serde_json::json!([{
            "role": "user",
            "content": [{"type": "audio", "audio": {"data": "x"}}],
        }]);
        let err = render_jinja_exact(&audio, None, None)
            .unwrap_err()
            .to_string();
        assert!(err.contains("does not accept audio"), "{err}");
        let empty_user = render_jinja_exact(
            &serde_json::json!([{"role": "user", "content": ""}]),
            None,
            Some(&serde_json::json!("none")),
        )
        .unwrap();
        assert!(empty_user.ends_with("<|message_user|><|content_text|><|end_message|>"));
        let empty_asst = render_jinja_exact(
            &serde_json::json!([{"role": "assistant", "content": ""}]),
            None,
            Some(&serde_json::json!("none")),
        )
        .unwrap();
        assert!(empty_asst.ends_with(
            "<|message_model|><|content_text|><|end_message|><|content_model_end_sampling|>"
        ));
        let named_tool = render_jinja_exact(
            &serde_json::json!([{
                "role": "tool", "name": "cam", "tool_call_id": "nope", "content": "look",
            }]),
            None,
            Some(&serde_json::json!("none")),
        )
        .unwrap();
        assert!(named_tool.contains("<|message_tool|>cam<|content_text|>look<|end_message|>"));
    }

    #[test]
    fn typed_api_matches_value_rendering() {
        let messages = vec![
            ChatMessage::text("user", "Weather in SF?"),
            ChatMessage {
                role: "assistant".to_string(),
                content: ChatContent::Text(String::new()),
                tool_calls: vec![ChatToolCall::new(
                    "call_1",
                    "get_weather",
                    serde_json::json!({"city": "SF"}),
                )],
                ..ChatMessage::default()
            },
            ChatMessage::text("tool", "sunny 70F").with_tool_call_id("call_1"),
            ChatMessage::text("assistant", "It is sunny."),
        ];
        let tools = serde_json::json!([tool_declaration(
            "get_weather",
            "Get weather",
            serde_json::json!({"type": "object"}),
        )]);
        let typed = render_typed(
            &messages,
            Some(&tools),
            Some(ReasoningEffort::Low),
            &ChatTemplateConfig::default(),
        )
        .unwrap();
        let values: Vec<Value> = messages.iter().map(ChatMessage::to_value).collect();
        let via_value = render_with_config(
            &Value::Array(values),
            Some(&tools),
            Some(&serde_json::json!(0.2)),
            &ChatTemplateConfig::default(),
        )
        .unwrap();
        assert_eq!(typed, via_value);
        assert!(
            typed.contains("<|message_tool|>get_weather<|content_text|>sunny 70F<|end_message|>")
        );
    }

    const GENERATED: &str = "<|message_model|><|content_thinking|>Let me think...<|end_message|><|message_model|><|content_text|>The answer is 42.<|content_model_end_sampling|>trailing-garbage<|content_text|>ignored";

    #[test]
    fn parser_batch_thinking_text_and_eos_stop() {
        let parsed = InklingResponseParser::parse_text(GENERATED, &ResponseParserConfig::default());
        assert_eq!(parsed.reasoning_content, "Let me think...");
        assert_eq!(parsed.content, "The answer is 42.");
        assert!(parsed.tool_calls.is_empty());
        assert!(parsed.errors.is_empty());
    }

    #[test]
    fn parser_batch_tool_call_validation_and_eos_inside_tool() {
        let text = "<|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"SF\",\"units\":\"c\"}}<|end_message|><|content_model_end_sampling|>";
        let parsed = InklingResponseParser::parse_text(text, &ResponseParserConfig::default());
        assert_eq!(parsed.tool_calls.len(), 1);
        let call = &parsed.tool_calls[0];
        assert_eq!(call.id, "call_0");
        assert_eq!(call.name, "get_weather");
        assert_eq!(
            call.arguments,
            serde_json::json!({"city": "SF", "units": "c"})
        );
        assert_eq!(call.arguments_json, "{\"city\":\"SF\",\"units\":\"c\"}");

        let truncated_end = "<|message_model|>f<|content_invoke_tool_json|>{\"name\":\"f\",\"args\":{}}<|content_model_end_sampling|>";
        let parsed =
            InklingResponseParser::parse_text(truncated_end, &ResponseParserConfig::default());
        assert_eq!(parsed.tool_calls.len(), 1);
        assert_eq!(parsed.tool_calls[0].name, "f");
    }

    #[test]
    fn parser_streaming_splits_inside_markers() {
        let mut parser = InklingResponseParser::default();
        let mut events = Vec::new();
        for chunk in [
            "<|message_model|><|content_thi",
            "nking|>Let me ",
            "think...<|end_me",
            "ssage|><|message_model|><|content_text|>Ans",
            "wer<|content_model_end_samp",
            "ling|>",
        ] {
            events.extend(parser.push(chunk));
        }
        let reasoning: String = events
            .iter()
            .filter_map(|e| match e {
                ParserEvent::ReasoningDelta(s) => Some(s.as_str()),
                _ => None,
            })
            .collect();
        let content: String = events
            .iter()
            .filter_map(|e| match e {
                ParserEvent::ContentDelta(s) => Some(s.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(reasoning, "Let me think...");
        assert_eq!(content, "Answer");
        assert!(events.iter().any(|e| matches!(
            e,
            ParserEvent::Finished {
                reason: FinishReason::EndSampling
            }
        )));
        assert!(parser.is_finished());
        assert!(parser.push("<|content_text|>late").is_empty());
    }

    #[test]
    fn parser_emits_first_reasoning_token_immediately() {
        let mut parser = InklingResponseParser::default();
        assert!(parser.push_token("<|message_model|>").is_empty());
        assert!(parser.push_token("<|content_thinking|>").is_empty());
        let first = parser.push_token("The");
        assert_eq!(
            first,
            vec![ParserEvent::ReasoningDelta("The".to_string())],
            "first reasoning token must emit immediately, not at block end"
        );
        assert!(!parser.is_finished());
        assert_eq!(parser.response().reasoning_content, "The");
        let mut combined = InklingResponseParser::default();
        let events = combined.push("<|content_thinking|>The");
        assert_eq!(
            events,
            vec![ParserEvent::ReasoningDelta("The".to_string())]
        );
        let rest = parser.push_token(" answer<|end_message|>");
        assert_eq!(
            rest,
            vec![ParserEvent::ReasoningDelta(" answer".to_string())]
        );
        assert_eq!(parser.response().reasoning_content, "The answer");
    }

    #[test]
    fn parser_hold_mode_emits_tool_only_when_valid_complete() {
        let mut parser = InklingResponseParser::default();
        let first = parser.push("<|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"SF\"");
        assert!(
            first
                .iter()
                .all(|e| !matches!(e, ParserEvent::ToolCallStart { .. }))
        );
        let second = parser.push("}}<|end_message|>");
        let starts: Vec<_> = second
            .iter()
            .filter(|e| matches!(e, ParserEvent::ToolCallStart { .. }))
            .collect();
        assert_eq!(starts.len(), 1);
        let args: String = second
            .iter()
            .filter_map(|e| match e {
                ParserEvent::ToolCallArgsDelta { arguments, .. } => Some(arguments.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(args, "{\"city\":\"SF\"}");
    }

    #[test]
    fn parser_span_mode_streams_verbatim_args() {
        let config = ResponseParserConfig {
            tool_args_streaming: ToolArgsStreaming::StreamRawSpan,
            ..ResponseParserConfig::default()
        };
        let mut parser = InklingResponseParser::new(config.clone());
        let mut all = Vec::new();
        all.extend(parser.push("<|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"S"));
        assert!(all.iter().any(
            |e| matches!(e, ParserEvent::ToolCallStart { name, .. } if name == "get_weather")
        ));
        all.extend(parser.push("F\"}}<|end_message|>"));
        let streamed_args: String = all
            .iter()
            .filter_map(|e| match e {
                ParserEvent::ToolCallArgsDelta { arguments, .. } => Some(arguments.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(streamed_args, "{\"city\":\"SF\"}");
        let parsed = InklingResponseParser::parse_text(
            "<|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"SF\"}}<|end_message|>",
            &config,
        );
        assert_eq!(parsed.tool_calls[0].arguments_json, "{\"city\":\"SF\"}");
    }

    #[test]
    fn parser_invalid_tool_json_and_tool_error_and_tool_text() {
        let bad = "<|message_model|>f<|content_invoke_tool_json|>{\"name\":\"f\",\"args\": }<|end_message|>";
        let mut parser = InklingResponseParser::default();
        let events = parser.push(bad);
        assert!(
            events
                .iter()
                .any(|e| matches!(e, ParserEvent::InvalidToolCall { .. }))
        );
        assert!(parser.response().tool_calls.is_empty());
        assert_eq!(parser.response().errors.len(), 1);

        let mixed = "<|message_model|><|content_tool_error|>tool exploded<|end_message|><|message_model|>f<|content_invoke_tool_text|>plain text args<|end_message|><|content_model_end_sampling|>";
        let parsed = InklingResponseParser::parse_text(mixed, &ResponseParserConfig::default());
        assert_eq!(parsed.tool_error, "tool exploded");
        assert_eq!(parsed.tool_text, "plain text args");
        assert_eq!(parsed.content, "plain text args");
    }

    #[test]
    fn parser_reasoning_budget_and_plain_eof() {
        let config = ResponseParserConfig {
            reasoning_token_budget: Some(2),
            ..ResponseParserConfig::default()
        };
        let mut parser = InklingResponseParser::new(config);
        parser.push_token("<|message_model|>");
        parser.push_token("<|content_thinking|>");
        parser.push_token("one");
        assert!(!parser.reasoning_budget_exceeded());
        parser.push_token(" two");
        assert!(!parser.reasoning_budget_exceeded());
        parser.push_token(" three");
        assert!(parser.reasoning_budget_exceeded());
        assert!(parser.should_force_end_message());
        assert_eq!(parser.reasoning_token_count(), 3);
        let events = parser.push_token("<|end_message|>");
        assert!(events.is_empty() || parser.reasoning_token_count() == 3);

        let parsed =
            InklingResponseParser::parse_text("plain completion", &ResponseParserConfig::default());
        assert_eq!(parsed.content, "plain completion");

        let ids = [
            CONTENT_THINKING_ID_FOR_TEST,
            10,
            11,
            END_MESSAGE_ID_FOR_TEST,
            12,
        ];
        assert_eq!(
            count_reasoning_tokens_in_ids(
                &ids,
                CONTENT_THINKING_ID_FOR_TEST,
                &[END_MESSAGE_ID_FOR_TEST, 200006]
            ),
            2
        );
    }

    const CONTENT_THINKING_ID_FOR_TEST: u32 = 200_008;
    const END_MESSAGE_ID_FOR_TEST: u32 = 200_010;

    #[test]
    fn stream_delta_conversion() {
        let reasoning =
            event_to_stream_delta(&ParserEvent::ReasoningDelta("hmm".to_string())).unwrap();
        assert_eq!(
            reasoning.to_json(),
            serde_json::json!({"reasoning_content": "hmm"})
        );
        let start = event_to_stream_delta(&ParserEvent::ToolCallStart {
            index: 0,
            id: "call_0".to_string(),
            name: "get_weather".to_string(),
        })
        .unwrap();
        assert_eq!(
            start.to_json(),
            serde_json::json!({
                "tool_calls": [{
                    "index": 0,
                    "type": "function",
                    "id": "call_0",
                    "function": {"name": "get_weather"},
                }],
            })
        );
        let args = event_to_stream_delta(&ParserEvent::ToolCallArgsDelta {
            index: 0,
            arguments: "{\"city\":\"SF\"}".to_string(),
        })
        .unwrap();
        assert_eq!(
            args.to_json(),
            serde_json::json!({"tool_calls": [{"index": 0, "function": {"arguments": "{\"city\":\"SF\"}"}}]})
        );
        assert!(
            event_to_stream_delta(&ParserEvent::Finished {
                reason: FinishReason::Eof
            })
            .is_none()
        );
    }
}
