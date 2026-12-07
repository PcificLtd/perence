//! Exact Qwen4 chat protocol encoder, reasoning effort controls, XML tool-call stream parser,
//! and Qwen3-VL / Qwen4 3D mRoPE position computation.
//!
//! Mirrors `encoding_qwen4.py` and `qwen4_detector.py` from `RadixArk--Qwen4-35B-A3B-NVFP4`.

use std::collections::HashMap;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::qwen4_tokenizer::Qwen4Tokenizer;

pub const IM_START: &str = "<|im_start|>";
pub const IM_END: &str = "<|im_end|>";
pub const TOOL_CALL_OPEN: &str = "<tool_call>";
pub const TOOL_CALL_CLOSE: &str = "</tool_call>";
pub const THINK_OPEN: &str = "<think>";
pub const THINK_CLOSE: &str = "</think>";
pub const VISION_START: &str = "<|vision_start|>";
pub const VISION_END: &str = "<|vision_end|>";
pub const IMAGE_PAD: &str = "<|image_pad|>";
pub const VIDEO_PAD: &str = "<|video_pad|>";
pub const AUDIO_START: &str = "<|audio_start|>";
pub const AUDIO_END: &str = "<|audio_end|>";
pub const AUDIO_PAD: &str = "<|audio_pad|>";

fn default_function_type() -> String {
    "function".to_string()
}

/// Reasoning effort levels. Qwen4 was post-trained on `off`, `low`, `high`, `xhigh`;
/// `Medium` is a serving-side level that renders Qwen4's canonical `high` instruction and
/// differs only in its default thinking budget.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum ReasoningEffort {
    Off,
    Low,
    Medium,
    #[default]
    High,
    XHigh,
}

/// Thinking-token budget for one request: past `soft_tokens` the engine should steer toward
/// closing `</think>`, and at `hard_tokens` it must force it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ThinkingBudget {
    pub soft_tokens: usize,
    pub hard_tokens: usize,
}

impl ThinkingBudget {
    /// Budget from an explicit hard cap; `0` means explicitly unbounded.
    pub fn from_hard_cap(hard: usize) -> Option<Self> {
        if hard == 0 {
            return None;
        }
        Some(Self {
            soft_tokens: (hard * 3 / 4).max(1),
            hard_tokens: hard,
        })
    }
}

impl ReasoningEffort {
    /// Canonical Qwen4 effort name.
    pub fn as_str(self) -> &'static str {
        match self {
            ReasoningEffort::Off => "off",
            ReasoningEffort::Low => "low",
            ReasoningEffort::Medium => "medium",
            ReasoningEffort::High => "high",
            ReasoningEffort::XHigh => "xhigh",
        }
    }

    /// Exact system prompt instruction injected by `encoding_qwen4.py`. `Medium` emits the
    /// `high` string because Qwen4 never saw a `medium` instruction in post-training.
    pub fn system_instruction(self) -> &'static str {
        match self {
            ReasoningEffort::Off => "Reasoning effort is set to off.",
            ReasoningEffort::Low => "Reasoning effort is set to low.",
            ReasoningEffort::Medium | ReasoningEffort::High => "Reasoning effort is set to high.",
            ReasoningEffort::XHigh => "Reasoning effort is set to xhigh.",
        }
    }

    /// Returns `true` when `<think>` is left open at generation start (`effort != Off`).
    pub fn is_thinking_enabled(self) -> bool {
        !matches!(self, ReasoningEffort::Off)
    }

    /// Default thinking budget for this effort; `None` means no thinking (`Off`) or
    /// unbounded thinking (`XHigh`).
    pub fn default_thinking_budget(self) -> Option<ThinkingBudget> {
        match self {
            ReasoningEffort::Off | ReasoningEffort::XHigh => None,
            ReasoningEffort::Low => Some(ThinkingBudget {
                soft_tokens: 768,
                hard_tokens: 1_024,
            }),
            ReasoningEffort::Medium => Some(ThinkingBudget {
                soft_tokens: 1_536,
                hard_tokens: 2_048,
            }),
            ReasoningEffort::High => Some(ThinkingBudget {
                soft_tokens: 3_584,
                hard_tokens: 4_096,
            }),
        }
    }

    /// Parse OpenAI-compatible `enable_thinking` and `reasoning_effort` parameters into a
    /// canonical Qwen4 `ReasoningEffort`.
    ///
    /// Supported effort aliases:
    /// - `"none"` | `"off"` -> `Off`
    /// - `"minimal"` | `"low"` -> `Low`
    /// - `"medium"` -> `Medium`
    /// - `"high"` -> `High`
    /// - `"xhigh"` -> `XHigh`
    pub fn parse_openai(
        enable_thinking: Option<bool>,
        reasoning_effort: Option<&str>,
    ) -> Result<Self, String> {
        let parsed_effort = match reasoning_effort {
            None => None,
            Some(raw) => {
                let norm = raw.trim().to_ascii_lowercase();
                match norm.as_str() {
                    "none" | "off" => Some(ReasoningEffort::Off),
                    "minimal" | "low" => Some(ReasoningEffort::Low),
                    "medium" => Some(ReasoningEffort::Medium),
                    "high" => Some(ReasoningEffort::High),
                    "xhigh" => Some(ReasoningEffort::XHigh),
                    _ => {
                        return Err(format!(
                            "unsupported reasoning_effort value: {raw:?}, expected one of none, off, minimal, low, medium, high, xhigh"
                        ));
                    }
                }
            }
        };

        match (enable_thinking, parsed_effort) {
            (None, None) | (Some(true), None) => Ok(ReasoningEffort::High),
            (None, Some(effort)) => Ok(effort),
            (Some(false), None | Some(ReasoningEffort::Off)) => Ok(ReasoningEffort::Off),
            (Some(false), Some(other)) => Err(format!(
                "conflicting thinking settings: enable_thinking=false with reasoning_effort={}",
                other.as_str()
            )),
            (Some(true), Some(ReasoningEffort::Off)) => Err(
                "conflicting thinking settings: enable_thinking=true with reasoning_effort=off"
                    .to_string(),
            ),
            (Some(true), Some(effort)) => Ok(effort),
        }
    }
}

/// Extracted image reference from multimodal chat messages in exact appearance order.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImageInput {
    pub url: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

impl ImageInput {
    /// Decode a `data:image/...;base64,...` data URL into raw encoded image bytes.
    pub fn decode_data_url_bytes(&self) -> Result<Vec<u8>, String> {
        let rest = self
            .url
            .strip_prefix("data:")
            .ok_or_else(|| "image url is not a data: URL".to_string())?;
        let (meta, payload) = rest
            .split_once(',')
            .ok_or_else(|| "malformed data: URL missing comma separator".to_string())?;
        if !meta.ends_with(";base64") {
            return Err("data: URL must be base64-encoded".to_string());
        }
        let compact: String = payload.chars().filter(|c| !c.is_ascii_whitespace()).collect();
        BASE64_STANDARD
            .decode(compact)
            .map_err(|e| format!("invalid base64 image data: {e}"))
    }

    /// Decode a base64 `data:` image URL into a `DynamicImage` via the `image` crate.
    pub fn decode_data_url_image(&self) -> Result<image::DynamicImage, String> {
        let bytes = self.decode_data_url_bytes()?;
        image::load_from_memory(&bytes).map_err(|e| format!("failed to decode image bytes: {e}"))
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImageUrl {
    pub url: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ImageUrlValue {
    Object(ImageUrl),
    Url(String),
}

impl ImageUrlValue {
    fn into_image_input(self) -> ImageInput {
        match self {
            ImageUrlValue::Object(obj) => ImageInput {
                url: obj.url,
                detail: obj.detail,
            },
            ImageUrlValue::Url(url) => ImageInput { url, detail: None },
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum ContentPart {
    #[serde(rename = "text")]
    Text { text: String },
    #[serde(rename = "image_url")]
    ImageUrl { image_url: ImageUrlValue },
    #[serde(rename = "image")]
    Image {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        image: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        url: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        image_url: Option<ImageUrlValue>,
    },
    #[serde(rename = "video_url")]
    VideoUrl {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        video_url: Option<Value>,
    },
    #[serde(rename = "video")]
    Video {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        video: Option<Value>,
    },
    #[serde(rename = "audio_url")]
    AudioUrl {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        audio_url: Option<Value>,
    },
    #[serde(rename = "audio")]
    Audio {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        audio: Option<Value>,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum MessageContent {
    Text(String),
    Parts(Vec<ContentPart>),
}

impl From<String> for MessageContent {
    fn from(value: String) -> Self {
        MessageContent::Text(value)
    }
}

impl From<&str> for MessageContent {
    fn from(value: &str) -> Self {
        MessageContent::Text(value.to_string())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ReasoningContent {
    Text(String),
    Parts(Vec<ContentPart>),
}

impl ReasoningContent {
    fn as_text(&self) -> String {
        match self {
            ReasoningContent::Text(s) => s.clone(),
            ReasoningContent::Parts(parts) => {
                let mut out = String::new();
                for part in parts {
                    match part {
                        ContentPart::Text { text } => out.push_str(text),
                        other => {
                            if let Ok(s) = serde_json::to_string(other) {
                                out.push_str(&s);
                            }
                        }
                    }
                }
                out
            }
        }
    }
}

impl From<String> for ReasoningContent {
    fn from(value: String) -> Self {
        ReasoningContent::Text(value)
    }
}

impl From<&str> for ReasoningContent {
    fn from(value: &str) -> Self {
        ReasoningContent::Text(value.to_string())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolDefinition {
    #[serde(rename = "type", default = "default_function_type")]
    pub kind: String,
    pub function: FunctionDefinition,
}

impl ToolDefinition {
    pub fn function(
        name: impl Into<String>,
        description: Option<String>,
        parameters: Option<Value>,
    ) -> Self {
        Self {
            kind: "function".to_string(),
            function: FunctionDefinition {
                name: name.into(),
                description,
                parameters,
                strict: None,
            },
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FunctionDefinition {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parameters: Option<Value>,
    /// OpenAI strict function calling: the arguments must match `parameters` exactly, so a call
    /// whose arguments do not is reported as an error instead of being published.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub strict: Option<bool>,
}

/// The request's `tool_choice`, which decides how the offered functions may be used.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum ToolChoice {
    /// The model may answer in text or call any offered function.
    #[default]
    Auto,
    /// No function is offered, so the model answers in text.
    None,
    /// The model must call at least one of the offered functions.
    Required,
    /// The model must call this one function, the only one offered.
    Function(String),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ToolArguments {
    JsonString(String),
    Value(Value),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FunctionCall {
    pub name: String,
    pub arguments: ToolArguments,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolCall {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(rename = "type", default = "default_function_type")]
    pub kind: String,
    pub function: FunctionCall,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content: Option<MessageContent>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<ReasoningContent>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<ReasoningContent>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

impl ChatMessage {
    pub fn system(content: impl Into<MessageContent>) -> Self {
        Self {
            role: "system".to_string(),
            content: Some(content.into()),
            reasoning_content: None,
            reasoning: None,
            tool_calls: None,
            tool_call_id: None,
            id: None,
            name: None,
        }
    }

    pub fn user(content: impl Into<MessageContent>) -> Self {
        Self {
            role: "user".to_string(),
            content: Some(content.into()),
            reasoning_content: None,
            reasoning: None,
            tool_calls: None,
            tool_call_id: None,
            id: None,
            name: None,
        }
    }

    pub fn assistant(
        content: Option<MessageContent>,
        reasoning_content: Option<ReasoningContent>,
        tool_calls: Option<Vec<ToolCall>>,
    ) -> Self {
        Self {
            role: "assistant".to_string(),
            content,
            reasoning_content,
            reasoning: None,
            tool_calls,
            tool_call_id: None,
            id: None,
            name: None,
        }
    }

    pub fn tool(tool_call_id: Option<String>, content: impl Into<MessageContent>) -> Self {
        Self {
            role: "tool".to_string(),
            content: Some(content.into()),
            reasoning_content: None,
            reasoning: None,
            tool_calls: None,
            tool_call_id,
            id: None,
            name: None,
        }
    }
}

/// One contiguous chunk of a rendered Qwen4 conversation, tagged with `allow_special` so
/// user/tool data can never inject control tokens.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncodeSegment {
    pub text: String,
    pub allow_special: bool,
    pub trainable: bool,
    pub tag: &'static str,
}

/// Options controlling Qwen4 chat prompt encoding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatEncodeOptions {
    pub add_generation_prompt: bool,
    pub enable_thinking: Option<bool>,
    pub reasoning_effort: Option<String>,
    pub preserve_thinking: bool,
    /// Selects the tools block's calling instruction; `Auto` renders the stock template text.
    pub tool_choice: ToolChoice,
}

impl Default for ChatEncodeOptions {
    fn default() -> Self {
        Self {
            add_generation_prompt: true,
            enable_thinking: None,
            reasoning_effort: None,
            preserve_thinking: true,
            tool_choice: ToolChoice::Auto,
        }
    }
}

/// Encoded Qwen4 chat prompt IR together with extracted images and effective reasoning effort.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncodedPrompt {
    pub segments: Vec<EncodeSegment>,
    pub images: Vec<ImageInput>,
    pub effective_effort: ReasoningEffort,
}

impl EncodedPrompt {
    /// Concatenate all segments into the rendered prompt string (for debugging / inspection).
    pub fn render_string(&self) -> String {
        let total_len: usize = self.segments.iter().map(|s| s.text.len()).sum();
        let mut out = String::with_capacity(total_len);
        for seg in &self.segments {
            out.push_str(&seg.text);
        }
        out
    }

    /// Tokenize every segment using its exact `allow_special` flag.
    pub fn to_tokens(&self, tokenizer: &Qwen4Tokenizer) -> Vec<i32> {
        let mut ids = Vec::new();
        for seg in &self.segments {
            ids.extend(tokenizer.tokenize_segment(&seg.text, seg.allow_special));
        }
        ids
    }
}

/// Exact Rust port of `encoding_qwen4.Qwen4ChatEncoder`.
pub struct Qwen4ChatEncoder;

impl Qwen4ChatEncoder {
    /// Encode OpenAI messages and optional tool definitions into Qwen4 `EncodeSegment`s and
    /// ordered `ImageInput`s.
    pub fn encode_segments(
        messages: &[ChatMessage],
        tools: Option<&[ToolDefinition]>,
        options: &ChatEncodeOptions,
    ) -> Result<EncodedPrompt, String> {
        let effective_effort = ReasoningEffort::parse_openai(
            options.enable_thinking,
            options.reasoning_effort.as_deref(),
        )?;

        let mut msgs = normalize_messages(messages, options.preserve_thinking)?;
        let tools_slice = tools.unwrap_or(&[]);

        // Prepend the Qwen4 reasoning effort system turn (matches encoding_qwen4.py verbatim).
        msgs.insert(0, ChatMessage::system(effective_effort.system_instruction()));

        // Attach tools to the first system turn (index 0).
        let tools_target = if tools_slice.is_empty() {
            None
        } else {
            Some(0usize)
        };

        let mut segments = Vec::new();
        let mut images = Vec::new();

        for (i, msg) in msgs.iter().enumerate() {
            match msg.role.as_str() {
                "system" => {
                    let attach_tools = if tools_target == Some(i) {
                        Some(tools_slice)
                    } else {
                        None
                    };
                    render_system(
                        &mut segments,
                        &mut images,
                        msg,
                        attach_tools,
                        &options.tool_choice,
                    );
                }
                "user" => render_user(&mut segments, &mut images, msg),
                "assistant" => render_assistant(&mut segments, &mut images, msg)?,
                "tool" => render_tool(&mut segments, &mut images, msg),
                other => {
                    return Err(format!(
                        "unsupported message role: {other:?}, expected system, user, assistant, or tool"
                    ));
                }
            }
        }

        if options.add_generation_prompt {
            push_special(&mut segments, format!("{IM_START}assistant\n"), "gen", false);
            push_special(&mut segments, THINK_OPEN.to_string(), "gen", false);
            if effective_effort == ReasoningEffort::Off {
                push_special(&mut segments, THINK_CLOSE.to_string(), "gen", false);
            }
        }

        Ok(EncodedPrompt {
            segments,
            images,
            effective_effort,
        })
    }

    /// Render a conversation directly to its concatenated prompt string.
    pub fn render_string(
        messages: &[ChatMessage],
        tools: Option<&[ToolDefinition]>,
        options: &ChatEncodeOptions,
    ) -> Result<String, String> {
        Ok(Self::encode_segments(messages, tools, options)?.render_string())
    }

    /// Render and tokenize a conversation, returning `(token_ids, images, effective_effort)`.
    pub fn render_tokens(
        tokenizer: &Qwen4Tokenizer,
        messages: &[ChatMessage],
        tools: Option<&[ToolDefinition]>,
        options: &ChatEncodeOptions,
    ) -> Result<(Vec<i32>, Vec<ImageInput>, ReasoningEffort), String> {
        let encoded = Self::encode_segments(messages, tools, options)?;
        let ids = encoded.to_tokens(tokenizer);
        Ok((ids, encoded.images, encoded.effective_effort))
    }
}

fn push_special(segs: &mut Vec<EncodeSegment>, text: String, tag: &'static str, trainable: bool) {
    if text.is_empty() {
        return;
    }
    segs.push(EncodeSegment {
        text,
        allow_special: true,
        trainable,
        tag,
    });
}

fn push_data(segs: &mut Vec<EncodeSegment>, text: String, tag: &'static str, trainable: bool) {
    if text.is_empty() {
        return;
    }
    segs.push(EncodeSegment {
        text,
        allow_special: false,
        trainable,
        tag,
    });
}

fn normalize_messages(
    messages: &[ChatMessage],
    preserve_thinking: bool,
) -> Result<Vec<ChatMessage>, String> {
    let mut msgs = messages.to_vec();

    for m in &mut msgs {
        if m.role == "developer" {
            m.role = "system".to_string();
        }
        match m.role.as_str() {
            "system" | "user" | "assistant" | "tool" => {}
            other => {
                return Err(format!(
                    "unsupported message role: {other:?}, expected system, user, assistant, or tool"
                ));
            }
        }
        if m.reasoning_content.is_none()
            && let Some(reasoning) = m.reasoning.take()
        {
            m.reasoning_content = Some(reasoning);
        }
    }

    if !preserve_thinking
        && let Some(last_user) = msgs.iter().rposition(|m| m.role == "user")
    {
        for m in &mut msgs[..last_user] {
            if m.role == "assistant" {
                m.reasoning_content = None;
            }
        }
    }

    Ok(reorder_tool_results(msgs))
}

fn tool_call_id_index(tool_calls: Option<&[ToolCall]>) -> HashMap<String, (usize, String)> {
    let mut index = HashMap::new();
    let Some(calls) = tool_calls else {
        return index;
    };
    for (pos_zero, tc) in calls.iter().enumerate() {
        if let Some(ref call_id) = tc.id {
            index
                .entry(call_id.clone())
                .or_insert_with(|| (pos_zero + 1, tc.function.name.clone()));
        }
    }
    index
}

fn reorder_tool_results(messages: Vec<ChatMessage>) -> Vec<ChatMessage> {
    let mut out = Vec::with_capacity(messages.len());
    let mut id_index: HashMap<String, (usize, String)> = HashMap::new();
    let mut i = 0usize;
    let n = messages.len();

    while i < n {
        if messages[i].role == "assistant" {
            id_index = tool_call_id_index(messages[i].tool_calls.as_deref());
            out.push(messages[i].clone());
            i += 1;
            continue;
        }
        if messages[i].role != "tool" {
            out.push(messages[i].clone());
            i += 1;
            continue;
        }

        let mut run: Vec<(usize, usize, ChatMessage, Option<String>)> = Vec::new();
        let mut off = 0usize;
        let mut unresolved = false;

        while i < n && messages[i].role == "tool" {
            let tm = messages[i].clone();
            let cid = tm.tool_call_id.as_deref().or(tm.id.as_deref());
            if let Some(matched) = cid.and_then(|c| id_index.get(c)) {
                run.push((matched.0, off, tm, Some(matched.1.clone())));
            } else {
                unresolved = true;
                run.push((usize::MAX, off, tm, None));
            }
            off += 1;
            i += 1;
        }

        if unresolved {
            out.extend(run.into_iter().map(|(_, _, tm, _)| tm));
        } else {
            run.sort_by_key(|(pos, orig_off, _, _)| (*pos, *orig_off));
            for (_, _, mut tm, matched_name) in run {
                if let Some(name) = matched_name
                    && tm.name.is_some()
                {
                    tm.name = Some(name);
                }
                out.push(tm);
            }
        }
    }

    out
}

fn render_content(
    segs: &mut Vec<EncodeSegment>,
    images: &mut Vec<ImageInput>,
    content: Option<&MessageContent>,
    tag: &'static str,
    trainable: bool,
) {
    let Some(content) = content else {
        return;
    };
    match content {
        MessageContent::Text(text) => push_data(segs, text.clone(), tag, trainable),
        MessageContent::Parts(parts) => {
            for part in parts {
                match part {
                    ContentPart::Text { text } => push_data(segs, text.clone(), tag, trainable),
                    ContentPart::ImageUrl { image_url } => {
                        images.push(image_url.clone().into_image_input());
                        push_special(
                            segs,
                            format!("{VISION_START}{IMAGE_PAD}{VISION_END}"),
                            "content/image",
                            false,
                        );
                    }
                    ContentPart::Image {
                        image,
                        url,
                        image_url,
                    } => {
                        let extracted = if let Some(u) = image {
                            ImageInput {
                                url: u.clone(),
                                detail: None,
                            }
                        } else if let Some(u) = url {
                            ImageInput {
                                url: u.clone(),
                                detail: None,
                            }
                        } else if let Some(iu) = image_url {
                            iu.clone().into_image_input()
                        } else {
                            ImageInput {
                                url: String::new(),
                                detail: None,
                            }
                        };
                        images.push(extracted);
                        push_special(
                            segs,
                            format!("{VISION_START}{IMAGE_PAD}{VISION_END}"),
                            "content/image",
                            false,
                        );
                    }
                    ContentPart::VideoUrl { .. } | ContentPart::Video { .. } => {
                        push_special(
                            segs,
                            format!("{VISION_START}{VIDEO_PAD}{VISION_END}"),
                            "content/video",
                            false,
                        );
                    }
                    ContentPart::AudioUrl { .. } | ContentPart::Audio { .. } => {
                        push_special(
                            segs,
                            format!("{AUDIO_START}{AUDIO_PAD}{AUDIO_END}"),
                            "content/audio",
                            false,
                        );
                    }
                }
            }
        }
    }
}

fn render_system(
    segs: &mut Vec<EncodeSegment>,
    images: &mut Vec<ImageInput>,
    msg: &ChatMessage,
    tools: Option<&[ToolDefinition]>,
    tool_choice: &ToolChoice,
) {
    push_special(segs, format!("{IM_START}system\n"), "sys/role", false);
    let mut content_segs = Vec::new();
    render_content(
        &mut content_segs,
        images,
        msg.content.as_ref(),
        "sys/content",
        false,
    );
    let has_content_text = content_segs.iter().any(|s| !s.text.is_empty());
    segs.extend(content_segs);

    if let Some(tools_slice) = tools
        && !tools_slice.is_empty()
    {
        if has_content_text {
            push_special(segs, "\n\n".to_string(), "sys/sep", false);
        }
        render_tools_block(segs, tools_slice, tool_choice);
    }

    push_special(segs, format!("{IM_END}\n"), "sys/role", false);
}

fn render_tools_block(
    segs: &mut Vec<EncodeSegment>,
    tools: &[ToolDefinition],
    tool_choice: &ToolChoice,
) {
    push_special(
        segs,
        "# Tools\n\n\
         You may call one or more functions to assist with the user query.\n\n\
         You are provided with function signatures within <tools></tools> XML tags:\n\
         <tools>\n"
            .to_string(),
        "tools/prose",
        false,
    );
    for tool in tools {
        let normalized = ToolDefinition {
            kind: if tool.kind.is_empty() {
                "function".to_string()
            } else {
                tool.kind.clone()
            },
            function: tool.function.clone(),
        };
        if let Ok(schema_json) = serde_json::to_string(&normalized) {
            push_data(segs, schema_json, "tools/schema", false);
            push_special(segs, "\n".to_string(), "tools/sep", false);
        }
    }
    // A required or named choice tells the model it must call; the named function is the only
    // one listed above, so its name never needs to be spliced into this control text.
    let instruction = match tool_choice {
        ToolChoice::Auto | ToolChoice::None => "If you choose to call a function, use",
        ToolChoice::Required => "You must call one or more of these functions. Use",
        ToolChoice::Function(_) => "You must call this function. Use",
    };
    push_special(
        segs,
        format!("</tools>\n\n{instruction} exactly this format:\n"),
        "tools/prose2",
        false,
    );
    push_special(segs, format!("{TOOL_CALL_OPEN}\n"), "tools/ex", false);
    push_data(
        segs,
        "<function={function-name}>\n\
         <parameter={parameter-name}>\n\
         {parameter-value}\n\
         </parameter>\n\
         </function>\n"
            .to_string(),
        "tools/ex",
        false,
    );
    push_special(segs, TOOL_CALL_CLOSE.to_string(), "tools/ex", false);
}

fn render_user(segs: &mut Vec<EncodeSegment>, images: &mut Vec<ImageInput>, msg: &ChatMessage) {
    push_special(segs, format!("{IM_START}user\n"), "user/role", false);
    render_content(segs, images, msg.content.as_ref(), "user/content", false);
    push_special(segs, format!("{IM_END}\n"), "user/role", false);
}

fn render_tool(segs: &mut Vec<EncodeSegment>, images: &mut Vec<ImageInput>, msg: &ChatMessage) {
    push_special(segs, format!("{IM_START}tool\n"), "tool/role", false);
    render_content(segs, images, msg.content.as_ref(), "tool/content", false);
    push_special(segs, format!("\n{IM_END}\n"), "tool/role", false);
}

fn render_assistant(
    segs: &mut Vec<EncodeSegment>,
    images: &mut Vec<ImageInput>,
    msg: &ChatMessage,
) -> Result<(), String> {
    push_special(segs, format!("{IM_START}assistant\n"), "asst/role", false);

    let mut content_block = Vec::new();
    render_content(
        &mut content_block,
        images,
        msg.content.as_ref(),
        "asst/content",
        true,
    );

    // Canonicalize only outer data-text boundaries (stopping at media/special segments).
    for seg in &mut content_block {
        if seg.text.is_empty() {
            continue;
        }
        if seg.allow_special {
            break;
        }
        seg.text = seg.text.trim_start().to_string();
        if !seg.text.is_empty() {
            break;
        }
    }
    for seg in content_block.iter_mut().rev() {
        if seg.text.is_empty() {
            continue;
        }
        if seg.allow_special {
            break;
        }
        seg.text = seg.text.trim_end().to_string();
        if !seg.text.is_empty() {
            break;
        }
    }

    let reasoning_text = msg
        .reasoning_content
        .as_ref()
        .map(ReasoningContent::as_text)
        .unwrap_or_default();

    push_special(segs, THINK_OPEN.to_string(), "asst/think", true);
    push_data(segs, reasoning_text.trim().to_string(), "asst/think", true);
    push_special(segs, THINK_CLOSE.to_string(), "asst/think", true);

    for seg in content_block {
        if !seg.text.is_empty() {
            segs.push(seg);
        }
    }

    if let Some(ref tool_calls) = msg.tool_calls {
        for tc in tool_calls {
            render_tool_call(segs, tc)?;
        }
    }

    push_special(segs, IM_END.to_string(), "asst/role", true);
    push_special(segs, "\n".to_string(), "asst/role", false);
    Ok(())
}

fn render_tool_call(segs: &mut Vec<EncodeSegment>, tc: &ToolCall) -> Result<(), String> {
    let pairs = normalize_tool_arguments(&tc.function.arguments)?;
    let mut body = String::new();
    body.push_str("<function=");
    body.push_str(&tc.function.name);
    body.push_str(">\n");
    for (k, v) in pairs {
        body.push_str("<parameter=");
        body.push_str(&k);
        body.push_str(">\n");
        body.push_str(&value_as_param_text(&v));
        body.push_str("\n</parameter>\n");
    }
    body.push_str("</function>\n");

    push_special(segs, format!("{TOOL_CALL_OPEN}\n"), "tc/open", true);
    push_data(segs, body, "tc/body", true);
    push_special(segs, TOOL_CALL_CLOSE.to_string(), "tc/close", true);
    Ok(())
}

fn normalize_tool_arguments(args: &ToolArguments) -> Result<Vec<(String, Value)>, String> {
    let value = match args {
        ToolArguments::JsonString(raw) => {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                return Ok(Vec::new());
            }
            serde_json::from_str::<Value>(trimmed)
                .map_err(|e| format!("tool arguments not valid JSON ({raw:?}): {e}"))?
        }
        ToolArguments::Value(v) => v.clone(),
    };

    match value {
        Value::Null => Ok(Vec::new()),
        Value::Object(map) => Ok(map.into_iter().collect()),
        Value::Array(items) => {
            let mut pairs = Vec::new();
            for item in items {
                match item {
                    Value::Object(map) => pairs.extend(map),
                    other => {
                        return Err(format!(
                            "list argument element must be JSON object, got {other}"
                        ));
                    }
                }
            }
            Ok(pairs)
        }
        other => Err(format!("unsupported tool arguments value: {other}")),
    }
}

fn value_as_param_text(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        other => serde_json::to_string(other).unwrap_or_default(),
    }
}

// ============================================================================
// Streaming <think> + XML <tool_call> Parser (qwen4_detector.py port)
// ============================================================================

/// Structured tool call extracted from `<tool_call><function=...>...</function></tool_call>`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParsedToolCall {
    pub id: String,
    pub name: String,
    pub arguments_json: String,
}

/// Incremental OpenAI SSE delta for an in-progress `<tool_call>` so streaming clients see
/// the function name and arguments arrive live instead of blacking out until `</tool_call>`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolCallStreamDelta {
    pub index: usize,
    pub id: Option<String>,
    pub name: Option<String>,
    pub arguments_delta: String,
}

/// Incremental output emitted by `Qwen4ResponseStreamParser::push_text` / `finish`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct StreamParseOutput {
    pub reasoning_content: String,
    pub content: String,
    pub tool_calls: Vec<ParsedToolCall>,
    /// Live incremental deltas emitted while inside `<tool_call>...</tool_call>`.
    pub tool_call_deltas: Vec<ToolCallStreamDelta>,
    /// Calls the model produced that cannot be published: malformed markup, a function the
    /// request did not offer, or arguments that do not fit the declared parameter types.
    pub tool_call_errors: Vec<String>,
}

impl StreamParseOutput {
    pub fn is_empty(&self) -> bool {
        self.reasoning_content.is_empty()
            && self.content.is_empty()
            && self.tool_calls.is_empty()
            && self.tool_call_deltas.is_empty()
            && self.tool_call_errors.is_empty()
    }
}

/// Why a `<tool_call>` body could not become a [`ParsedToolCall`].
#[derive(Debug, Clone, PartialEq, Eq)]
enum ToolCallError {
    /// The body ends before its `</function>`; only generation stopping early explains it.
    Incomplete,
    /// The body is complete but cannot be published.
    Invalid(String),
}

/// One offered function: its parameter schema for type coercion and, for `strict: true`, the
/// compiled schema every argument object must satisfy.
#[derive(Debug)]
struct OfferedTool {
    parameters: Option<Value>,
    strict_schema: Option<crate::json_grammar::SchemaNode>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StreamParserState {
    DetectingStart,
    InThinking,
    InContent,
    InToolCall,
}

#[derive(Debug)]
struct ActiveToolCallStream {
    index: usize,
    id: String,
    name: String,
    scan_offset: usize,
    emitted_params: usize,
}

/// Streaming parser for Qwen4 assistant outputs combining `<think>...</think>` reasoning blocks
/// and XML `<tool_call><function=NAME><parameter=KEY>VALUE</parameter></function></tool_call>`
/// invocations with JSON Schema parameter type coercion.
#[derive(Debug)]
pub struct Qwen4ResponseStreamParser {
    state: StreamParserState,
    buf: String,
    tools: HashMap<String, OfferedTool>,
    next_tool_call_index: usize,
    active_tool_stream: Option<ActiveToolCallStream>,
    /// Set by `finish` when generation stopped inside a `<tool_call>` that never completed.
    unfinished_tool_call: bool,
}

impl Qwen4ResponseStreamParser {
    /// Create a new stream parser.
    ///
    /// Pass `thinking_prefilled_open = true` when the prompt ended with `<|im_start|>assistant\n<think>`
    /// (i.e. `effort != ReasoningEffort::Off`), and `false` when the prompt already closed
    /// `<think></think>` (i.e. `effort == ReasoningEffort::Off`).
    pub fn new(thinking_prefilled_open: bool) -> Self {
        Self {
            state: if thinking_prefilled_open {
                StreamParserState::InThinking
            } else {
                StreamParserState::DetectingStart
            },
            buf: String::new(),
            tools: HashMap::new(),
            next_tool_call_index: 0,
            active_tool_stream: None,
            unfinished_tool_call: false,
        }
    }

    /// Attach the request's offered OpenAI tools; `<tool_call>` markup is extracted only when at
    /// least one function is offered, otherwise it stays ordinary content. XML parameter values
    /// are coerced according to each parameter's JSON Schema type (keeping `"type": "string"` raw
    /// while parsing numbers, booleans, arrays, objects, and null via `serde_json`); a call to
    /// any other function, or a `strict: true` call whose arguments do not fit its schema, is
    /// reported in `tool_call_errors` instead of published.
    pub fn with_tools(mut self, tools: &[ToolDefinition]) -> Self {
        for tool in tools {
            let strict_schema = (tool.function.strict == Some(true)).then(|| {
                let empty = serde_json::json!({"type": "object", "additionalProperties": false});
                let schema = tool.function.parameters.as_ref().unwrap_or(&empty);
                crate::json_grammar::SchemaNode::from_json_schema(schema)
            });
            self.tools.insert(
                tool.function.name.clone(),
                OfferedTool {
                    parameters: tool.function.parameters.clone(),
                    strict_schema,
                },
            );
        }
        self
    }

    /// Feed a newly decoded text chunk into the parser and return any complete deltas / tool calls.
    pub fn push_text(&mut self, chunk: &str) -> StreamParseOutput {
        let mut out = StreamParseOutput::default();
        self.buf.push_str(chunk);

        loop {
            match self.state {
                StreamParserState::DetectingStart => {
                    if self.buf.is_empty() {
                        break;
                    }
                    if let Some(after) = self.buf.strip_prefix(THINK_OPEN) {
                        self.buf = after.to_string();
                        self.state = StreamParserState::InThinking;
                        continue;
                    }
                    if THINK_OPEN.starts_with(&self.buf) {
                        // Could still complete into `<think>`; hold back without emitting.
                        break;
                    }
                    // Cannot be `<think>` at stream start; hand `self.buf` directly to `InContent`
                    // so leading `<tool_call>` tags are still held back without leaking.
                    self.state = StreamParserState::InContent;
                    continue;
                }
                StreamParserState::InThinking => {
                    if let Some(close_idx) = self.buf.find(THINK_CLOSE) {
                        out.reasoning_content.push_str(&self.buf[..close_idx]);
                        self.buf.drain(..close_idx + THINK_CLOSE.len());
                        self.state = StreamParserState::InContent;
                        continue;
                    }
                    let hold = longest_suffix_matching_prefix(&self.buf, THINK_CLOSE);
                    let emit_len = self.buf.len() - hold;
                    if emit_len > 0 {
                        out.reasoning_content.push_str(&self.buf[..emit_len]);
                        self.buf.drain(..emit_len);
                    }
                    break;
                }
                StreamParserState::InContent => {
                    // With no function offered, `<tool_call>` is ordinary text the model wrote.
                    if self.tools.is_empty() {
                        out.content.push_str(&self.buf);
                        self.buf.clear();
                        break;
                    }
                    if let Some(open_idx) = self.buf.find(TOOL_CALL_OPEN) {
                        out.content.push_str(&self.buf[..open_idx]);
                        self.buf.drain(..open_idx + TOOL_CALL_OPEN.len());
                        self.state = StreamParserState::InToolCall;
                        continue;
                    }
                    let hold = longest_suffix_matching_prefix(&self.buf, TOOL_CALL_OPEN);
                    let emit_len = self.buf.len() - hold;
                    if emit_len > 0 {
                        out.content.push_str(&self.buf[..emit_len]);
                        self.buf.drain(..emit_len);
                    }
                    break;
                }
                StreamParserState::InToolCall => {
                    // Stream function name and completed parameters live as they arrive so SSE
                    // clients do not experience a multi-second blackout until `</tool_call>`.
                    self.emit_incremental_tool_deltas(&mut out);
                    if let Some(close_idx) = self.buf.find(TOOL_CALL_CLOSE) {
                        let raw_body = self.buf[..close_idx].to_string();
                        self.buf.drain(..close_idx + TOOL_CALL_CLOSE.len());
                        let active = self.active_tool_stream.take();
                        let reserved_id = active.as_ref().map(|a| a.id.clone());
                        match self.parse_xml_tool_call_with_id(&raw_body, reserved_id) {
                            Ok(parsed) => {
                                if let Some(a) = active {
                                    out.tool_call_deltas.push(ToolCallStreamDelta {
                                        index: a.index,
                                        id: None,
                                        name: None,
                                        arguments_delta: "}".to_string(),
                                    });
                                }
                                out.tool_calls.push(parsed);
                            }
                            Err(ToolCallError::Incomplete) => out
                                .tool_call_errors
                                .push("tool call closed before its </function> tag".to_string()),
                            Err(ToolCallError::Invalid(msg)) => out.tool_call_errors.push(msg),
                        }
                        self.state = StreamParserState::InContent;
                        continue;
                    }
                    break;
                }
            }
        }

        out
    }

    /// Flush any buffered state at end-of-generation.
    pub fn finish(&mut self) -> StreamParseOutput {
        let mut out = StreamParseOutput::default();
        if self.buf.is_empty() {
            return out;
        }
        let remaining = std::mem::take(&mut self.buf);
        match self.state {
            StreamParserState::InThinking => out.reasoning_content.push_str(&remaining),
            StreamParserState::DetectingStart | StreamParserState::InContent => {
                out.content.push_str(&remaining);
            }
            StreamParserState::InToolCall => {
                // If generation stopped right after `</function>` without `</tool_call>`,
                // recover the complete tool call instead of dropping it.
                let active = self.active_tool_stream.take();
                let reserved_id = active.as_ref().map(|a| a.id.clone());
                match self.parse_xml_tool_call_with_id(&remaining, reserved_id) {
                    Ok(parsed) => {
                        if let Some(a) = active {
                            out.tool_call_deltas.push(ToolCallStreamDelta {
                                index: a.index,
                                id: None,
                                name: None,
                                arguments_delta: "}".to_string(),
                            });
                        }
                        out.tool_calls.push(parsed);
                    }
                    Err(ToolCallError::Incomplete) => self.unfinished_tool_call = true,
                    Err(ToolCallError::Invalid(msg)) => out.tool_call_errors.push(msg),
                }
            }
        }
        out
    }

    /// Whether `finish` found a `<tool_call>` cut off before its `</function>`.
    pub fn ended_inside_tool_call(&self) -> bool {
        self.unfinished_tool_call
    }

    fn emit_incremental_tool_deltas(&mut self, out: &mut StreamParseOutput) {
        let scan_end = self.buf.find(TOOL_CALL_CLOSE).unwrap_or(self.buf.len());
        if self.active_tool_stream.is_none() {
            let slice = &self.buf[..scan_end];
            if let Some(func_open) = slice.find("<function=") {
                let after_open = &slice[func_open + "<function=".len()..];
                if let Some(name_end) = after_open.find('>') {
                    let name = after_open[..name_end].trim().to_string();
                    if !name.is_empty()
                        && self
                            .tools
                            .get(&name)
                            .is_some_and(|t| t.strict_schema.is_none())
                    {
                        let idx = self.next_tool_call_index;
                        self.next_tool_call_index += 1;
                        let id = format!("call_{idx}");
                        let body_start = func_open + "<function=".len() + name_end + 1;
                        out.tool_call_deltas.push(ToolCallStreamDelta {
                            index: idx,
                            id: Some(id.clone()),
                            name: Some(name.clone()),
                            arguments_delta: "{".to_string(),
                        });
                        self.active_tool_stream = Some(ActiveToolCallStream {
                            index: idx,
                            id,
                            name,
                            scan_offset: body_start,
                            emitted_params: 0,
                        });
                    }
                }
            }
        }
        let Some(ref mut active) = self.active_tool_stream else {
            return;
        };
        let Some(offered) = self.tools.get(&active.name) else {
            return;
        };
        let props_schema = offered
            .parameters
            .as_ref()
            .and_then(|s| s.get("properties"))
            .and_then(Value::as_object);
        let strict = offered.strict_schema.is_some();
        while active.scan_offset < scan_end {
            let rest = &self.buf[active.scan_offset..scan_end];
            let Some(p_open) = rest.find("<parameter=") else {
                break;
            };
            let after_p = &rest[p_open + "<parameter=".len()..];
            let Some(key_end) = after_p.find('>') else {
                break;
            };
            let key = after_p[..key_end].trim();
            let after_key = &after_p[key_end + 1..];
            let Some(val_end) = after_key.find("</parameter>") else {
                break;
            };
            let raw_val = strip_single_outer_newlines(&after_key[..val_end]);
            let param_schema = props_schema.and_then(|props| props.get(key));
            if let Ok(coerced) = coerce_parameter_value(raw_val, param_schema, strict) {
                let key_json = serde_json::to_string(key).unwrap_or_else(|_| "\"\"".to_string());
                let val_json = serde_json::to_string(&coerced).unwrap_or_else(|_| "null".to_string());
                let sep = if active.emitted_params == 0 { "" } else { "," };
                out.tool_call_deltas.push(ToolCallStreamDelta {
                    index: active.index,
                    id: None,
                    name: None,
                    arguments_delta: format!("{sep}{key_json}:{val_json}"),
                });
                active.emitted_params += 1;
            }
            active.scan_offset +=
                p_open + "<parameter=".len() + key_end + 1 + val_end + "</parameter>".len();
        }
    }

    fn parse_xml_tool_call_with_id(
        &mut self,
        raw_body: &str,
        reserved_id: Option<String>,
    ) -> Result<ParsedToolCall, ToolCallError> {
        let func_open_idx = raw_body.find("<function=").ok_or(ToolCallError::Incomplete)?;
        let after_open = &raw_body[func_open_idx + "<function=".len()..];
        let name_end = after_open.find('>').ok_or(ToolCallError::Incomplete)?;
        let name = after_open[..name_end].trim().to_string();
        let body_after_name = &after_open[name_end + 1..];
        let func_close_idx = body_after_name
            .rfind("</function>")
            .ok_or(ToolCallError::Incomplete)?;
        let params_block = &body_after_name[..func_close_idx];
        let invalid = |msg: String| ToolCallError::Invalid(msg);
        if name.is_empty() {
            return Err(invalid("tool call names no function".to_string()));
        }

        let offered = self.tools.get(&name).ok_or_else(|| {
            invalid(format!("model called function {name:?}, which the request did not offer"))
        })?;
        let props_schema = offered
            .parameters
            .as_ref()
            .and_then(|s| s.get("properties"))
            .and_then(Value::as_object);

        let mut args_map = Map::new();
        let mut cursor = params_block;

        while let Some(param_open) = cursor.find("<parameter=") {
            let after_param = &cursor[param_open + "<parameter=".len()..];
            let unterminated = || invalid(format!("call to {name:?} has an unterminated parameter"));
            let key_end = after_param.find('>').ok_or_else(unterminated)?;
            let key = after_param[..key_end].trim().to_string();
            let after_key = &after_param[key_end + 1..];
            let val_end = after_key.find("</parameter>").ok_or_else(unterminated)?;
            let raw_val = strip_single_outer_newlines(&after_key[..val_end]);
            let param_schema = props_schema.and_then(|props| props.get(&key));
            let coerced =
                coerce_parameter_value(raw_val, param_schema, offered.strict_schema.is_some())
                    .map_err(|e| invalid(format!("argument {key:?} of {name:?} {e}")))?;
            args_map.insert(key, coerced);
            cursor = &after_key[val_end + "</parameter>".len()..];
        }

        let arguments = Value::Object(args_map);
        if let Some(schema) = offered.strict_schema.as_ref() {
            let bytes = serde_json::to_vec(&arguments).unwrap_or_default();
            let mut grammar = crate::json_grammar::JsonGrammarState::new(schema.clone(), false, None);
            if !(grammar.advance_bytes(0, &bytes, false) && grammar.is_complete()) {
                return Err(invalid(format!(
                    "arguments of strict function {name:?} do not match its parameters schema"
                )));
            }
        }

        let id = reserved_id.unwrap_or_else(|| {
            let id = format!("call_{}", self.next_tool_call_index);
            self.next_tool_call_index += 1;
            id
        });
        Ok(ParsedToolCall {
            id,
            name,
            arguments_json: arguments.to_string(),
        })
    }
}

fn strip_single_outer_newlines(s: &str) -> &str {
    let s = s
        .strip_prefix("\r\n")
        .or_else(|| s.strip_prefix('\n'))
        .unwrap_or(s);
    s.strip_suffix("\r\n")
        .or_else(|| s.strip_suffix('\n'))
        .unwrap_or(s)
}

/// Coerce an XML parameter string according to its JSON Schema definition (matching
/// `qwen4_detector.py`):
/// - `"string"` keeps the raw string untouched (so `"123"` or `"true"` stays a JSON string).
/// - `"integer"`, `"number"`, `"boolean"`, `"object"`, `"array"`, `"null"` are parsed via `serde_json`.
/// - Without a schema, attempts `serde_json::from_str` and falls back to raw string.
/// - For `strict == true`, a value that fits none of the declared types (`"three"` for an
///   `integer`) is an error, never a string the schema does not allow. Non-strict tools keep the
///   lenient raw-string fallback so callers can handle model slips or loose schemas.
fn coerce_parameter_value(
    raw: &str,
    schema: Option<&Value>,
    strict: bool,
) -> Result<Value, String> {
    let Some(schema) = schema else {
        return Ok(parse_json_or_string(raw));
    };

    let (allowed_types, has_untyped_branch) = extract_schema_types(schema);
    if allowed_types.is_empty() {
        return Ok(parse_json_or_string(raw));
    }

    // Pure string schema: never coerce numeric/boolean/JSON-looking text away from String.
    if !has_untyped_branch && allowed_types.len() == 1 && allowed_types[0] == "string" {
        return Ok(Value::String(raw.to_string()));
    }

    let trimmed = raw.trim();

    if allowed_types.iter().any(|t| t == "null") && trimmed.eq_ignore_ascii_case("null") {
        return Ok(Value::Null);
    }

    for ty in &allowed_types {
        match ty.as_str() {
            "boolean" => {
                if trimmed.eq_ignore_ascii_case("true") {
                    return Ok(Value::Bool(true));
                }
                if trimmed.eq_ignore_ascii_case("false") {
                    return Ok(Value::Bool(false));
                }
            }
            "integer" => {
                if let Ok(n) = trimmed.parse::<i64>() {
                    return Ok(Value::Number(n.into()));
                }
                if let Ok(n) = trimmed.parse::<u64>() {
                    return Ok(Value::Number(n.into()));
                }
            }
            "number" => {
                if let Ok(n) = trimmed.parse::<i64>() {
                    return Ok(Value::Number(n.into()));
                }
                if let Ok(f) = trimmed.parse::<f64>()
                    && let Some(num) = serde_json::Number::from_f64(f)
                {
                    return Ok(Value::Number(num));
                }
            }
            "object" => {
                if let Ok(v @ Value::Object(_)) = serde_json::from_str::<Value>(trimmed) {
                    return Ok(v);
                }
            }
            "array" => {
                if let Ok(v @ Value::Array(_)) = serde_json::from_str::<Value>(trimmed) {
                    return Ok(v);
                }
            }
            _ => {}
        }
    }

    if allowed_types.iter().any(|t| t == "string") {
        return Ok(Value::String(raw.to_string()));
    }
    if has_untyped_branch {
        return Ok(parse_json_or_string(raw));
    }
    if !strict {
        return Ok(Value::String(raw.to_string()));
    }

    Err(format!("is not a valid {}", allowed_types.join(" or ")))
}

fn json_value_schema_type(v: &Value) -> &'static str {
    match v {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(n) if n.is_i64() || n.is_u64() => "integer",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

fn extract_schema_types(schema: &Value) -> (Vec<String>, bool) {
    let mut types = Vec::new();
    let mut push_unique = |ty: String| {
        if !types.contains(&ty) {
            types.push(ty);
        }
    };
    let mut has_untyped = schema.get("$ref").is_some();

    if let Some(ty) = schema.get("type") {
        if let Some(s) = ty.as_str() {
            push_unique(s.to_ascii_lowercase());
        } else if let Some(arr) = ty.as_array() {
            for item in arr {
                if let Some(s) = item.as_str() {
                    push_unique(s.to_ascii_lowercase());
                }
            }
        }
    }
    if let Some(c) = schema.get("const") {
        push_unique(json_value_schema_type(c).to_string());
    }
    if let Some(arr) = schema.get("enum").and_then(Value::as_array) {
        for item in arr {
            push_unique(json_value_schema_type(item).to_string());
        }
    }
    for union_key in ["anyOf", "oneOf"] {
        if let Some(variants) = schema.get(union_key).and_then(Value::as_array) {
            for variant in variants {
                let (vtypes, vuntyped) = extract_schema_types(variant);
                if vtypes.is_empty() || vuntyped {
                    has_untyped = true;
                }
                for ty in vtypes {
                    push_unique(ty);
                }
            }
        }
    }
    (types, has_untyped)
}

fn parse_json_or_string(raw: &str) -> Value {
    serde_json::from_str::<Value>(raw).unwrap_or_else(|_| Value::String(raw.to_string()))
}

fn longest_suffix_matching_prefix(buf: &str, tag: &str) -> usize {
    let max_len = buf.len().min(tag.len().saturating_sub(1));
    for len in (1..=max_len).rev() {
        if buf.as_bytes().ends_with(&tag.as_bytes()[..len]) {
            return len;
        }
    }
    0
}

// ============================================================================
// Qwen3-VL / Qwen4 3D mRoPE Position Computation
// ============================================================================

/// Expand each single `image_token_id` placeholder produced by `Qwen4ChatEncoder` into
/// `grid_t * (grid_h / spatial_merge_size) * (grid_w / spatial_merge_size)` copies of
/// `image_token_id`, matching the ViT merged patch count for each image.
pub fn expand_image_pad_tokens(
    token_ids: &[i32],
    image_grids: &[(usize, usize, usize)],
    image_token_id: i32,
    spatial_merge_size: usize,
) -> Result<Vec<i32>, String> {
    if spatial_merge_size == 0 {
        return Err("spatial_merge_size must be non-zero".to_string());
    }
    let mut expanded = Vec::with_capacity(token_ids.len());
    let mut img_idx = 0usize;

    for &tok in token_ids {
        if tok == image_token_id {
            let &(grid_t, grid_h, grid_w) = image_grids.get(img_idx).ok_or_else(|| {
                format!(
                    "prompt has more image placeholders than image_grids ({})",
                    image_grids.len()
                )
            })?;
            if grid_h % spatial_merge_size != 0 || grid_w % spatial_merge_size != 0 {
                return Err(format!(
                    "image grid ({grid_t}, {grid_h}, {grid_w}) is not divisible by spatial_merge_size={spatial_merge_size}"
                ));
            }
            let count = grid_t * (grid_h / spatial_merge_size) * (grid_w / spatial_merge_size);
            expanded.extend(std::iter::repeat_n(image_token_id, count));
            img_idx += 1;
        } else {
            expanded.push(tok);
        }
    }

    if img_idx != image_grids.len() {
        return Err(format!(
            "unused image_grids: consumed {img_idx}, provided {}",
            image_grids.len()
        ));
    }

    Ok(expanded)
}

/// Compute exact Qwen3-VL / Qwen4 3D mRoPE positions `(pos_t, pos_h, pos_w)`.
///
/// - Text tokens (including `<|vision_start|>` and `<|vision_end|>`) get `(p, p, p)` incrementing
///   `p` by 1 per token.
/// - Each image run of `llm_t * llm_h * llm_w` consecutive `image_token_id` tokens (where
///   `llm_h = grid_h / spatial_merge_size`, `llm_w = grid_w / spatial_merge_size`) receives
///   `(base + ti, base + hi, base + wi)` in row-major `(t, h, w)` order, and advances the
///   subsequent text position to `base + max(llm_t, llm_h, llm_w)`.
pub fn compute_mrope_positions(
    token_ids: &[i32],
    image_grids: &[(usize, usize, usize)],
    image_token_id: i32,
    spatial_merge_size: usize,
) -> (Vec<i32>, Vec<i32>, Vec<i32>) {
    assert!(spatial_merge_size > 0, "spatial_merge_size must be > 0");

    let n = token_ids.len();
    let mut pos_t = Vec::with_capacity(n);
    let mut pos_h = Vec::with_capacity(n);
    let mut pos_w = Vec::with_capacity(n);

    let mut cur_pos: i32 = 0;
    let mut img_idx = 0usize;
    let mut i = 0usize;

    while i < n {
        if token_ids[i] == image_token_id && img_idx < image_grids.len() {
            let (grid_t, grid_h, grid_w) = image_grids[img_idx];
            img_idx += 1;
            let llm_t = grid_t;
            let llm_h = grid_h / spatial_merge_size;
            let llm_w = grid_w / spatial_merge_size;
            let expected = llm_t * llm_h * llm_w;

            let base = cur_pos;
            let mut emitted = 0usize;
            'grid: for ti in 0..llm_t {
                for hi in 0..llm_h {
                    for wi in 0..llm_w {
                        if i + emitted >= n || token_ids[i + emitted] != image_token_id {
                            break 'grid;
                        }
                        pos_t.push(base + ti as i32);
                        pos_h.push(base + hi as i32);
                        pos_w.push(base + wi as i32);
                        emitted += 1;
                    }
                }
            }

            debug_assert_eq!(emitted, expected);
            i += emitted;
            cur_pos = base + llm_t.max(llm_h).max(llm_w) as i32;
        } else {
            pos_t.push(cur_pos);
            pos_h.push(cur_pos);
            pos_w.push(cur_pos);
            cur_pos += 1;
            i += 1;
        }
    }

    (pos_t, pos_h, pos_w)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen4_tokenizer::{
        IMAGE_PAD_ID, IM_END_ID, IM_START_ID, TOOL_CALL_CLOSE_ID, TOOL_CALL_OPEN_ID,
        VISION_END_ID, VISION_START_ID,
    };

    fn test_tokenizer() -> Qwen4Tokenizer {
        let mut ranks = HashMap::new();
        for b in 0u8..=255u8 {
            ranks.insert(vec![b], i32::from(b));
        }
        let mut specials = HashMap::new();
        specials.insert(IM_START_ID, IM_START.to_string());
        specials.insert(IM_END_ID, IM_END.to_string());
        specials.insert(VISION_START_ID, VISION_START.to_string());
        specials.insert(VISION_END_ID, VISION_END.to_string());
        specials.insert(IMAGE_PAD_ID, IMAGE_PAD.to_string());
        specials.insert(TOOL_CALL_OPEN_ID, TOOL_CALL_OPEN.to_string());
        specials.insert(TOOL_CALL_CLOSE_ID, TOOL_CALL_CLOSE.to_string());
        specials.insert(248_068, THINK_OPEN.to_string());
        specials.insert(248_069, THINK_CLOSE.to_string());
        Qwen4Tokenizer::from_in_memory(ranks, specials).unwrap()
    }

    fn weather_tool() -> ToolDefinition {
        ToolDefinition::function(
            "get_weather",
            Some("Get weather forecast".to_string()),
            Some(serde_json::json!({
                "type": "object",
                "properties": {
                    "location": { "type": "string" },
                    "zip_code": { "type": "string" },
                    "days": { "type": "integer" },
                    "temperature_threshold": { "type": "number" },
                    "include_hourly": { "type": "boolean" },
                    "tags": { "type": "array", "items": { "type": "string" } },
                    "filters": { "type": "object" },
                    "optional_note": { "type": ["string", "null"] }
                },
                "required": ["location"]
            })),
        )
    }

    #[test]
    fn area4_parser_without_offered_tools_keeps_tool_markup_as_content() {
        let text = "Use <tool_call><function=x></function></tool_call> to call x.";
        let mut parser = Qwen4ResponseStreamParser::new(false);
        let mut out = StreamParseOutput::default();
        for ch in text.chars() {
            let mut b = [0u8; 4];
            let part = parser.push_text(ch.encode_utf8(&mut b));
            out.content.push_str(&part.content);
            out.tool_calls.extend(part.tool_calls);
        }
        out.content.push_str(&parser.finish().content);
        assert_eq!(out.content, text);
        assert!(out.tool_calls.is_empty());
    }

    #[test]
    fn area4_required_and_named_tool_choice_demand_a_call_in_the_prompt() {
        let tools = vec![weather_tool()];
        let messages = vec![ChatMessage::user("Weather in Lyon?")];
        let render = |tool_choice: ToolChoice| {
            let options = ChatEncodeOptions {
                tool_choice,
                ..ChatEncodeOptions::default()
            };
            Qwen4ChatEncoder::render_string(&messages, Some(&tools), &options).unwrap()
        };
        let optional = "If you choose to call a function";
        assert!(render(ToolChoice::Auto).contains(optional));
        for choice in [ToolChoice::Required, ToolChoice::Function("get_weather".into())] {
            let prompt = render(choice);
            assert!(!prompt.contains(optional), "{prompt}");
            assert!(prompt.contains("You must call"), "{prompt}");
        }
    }

    #[test]
    fn reasoning_effort_mapping_and_conflicts() {
        assert_eq!(
            ReasoningEffort::parse_openai(None, None).unwrap(),
            ReasoningEffort::High
        );
        assert_eq!(
            ReasoningEffort::parse_openai(None, Some("none")).unwrap(),
            ReasoningEffort::Off
        );
        assert_eq!(
            ReasoningEffort::parse_openai(None, Some("off")).unwrap(),
            ReasoningEffort::Off
        );
        assert_eq!(
            ReasoningEffort::parse_openai(None, Some("minimal")).unwrap(),
            ReasoningEffort::Low
        );
        assert_eq!(
            ReasoningEffort::parse_openai(None, Some("low")).unwrap(),
            ReasoningEffort::Low
        );
        assert_eq!(
            ReasoningEffort::parse_openai(None, Some("medium")).unwrap(),
            ReasoningEffort::Medium
        );
        assert_eq!(
            ReasoningEffort::parse_openai(None, Some("high")).unwrap(),
            ReasoningEffort::High
        );
        assert_eq!(
            ReasoningEffort::parse_openai(None, Some("xhigh")).unwrap(),
            ReasoningEffort::XHigh
        );
        assert_eq!(
            ReasoningEffort::parse_openai(Some(false), None).unwrap(),
            ReasoningEffort::Off
        );
        assert_eq!(
            ReasoningEffort::parse_openai(Some(false), Some("none")).unwrap(),
            ReasoningEffort::Off
        );
        assert_eq!(
            ReasoningEffort::parse_openai(Some(true), None).unwrap(),
            ReasoningEffort::High
        );
        assert_eq!(
            ReasoningEffort::parse_openai(Some(true), Some("low")).unwrap(),
            ReasoningEffort::Low
        );

        // Conflicts & invalid values must return Err
        assert!(ReasoningEffort::parse_openai(Some(false), Some("high")).is_err());
        assert!(ReasoningEffort::parse_openai(Some(true), Some("off")).is_err());
        assert!(ReasoningEffort::parse_openai(None, Some("turbo")).is_err());

        assert_eq!(
            ReasoningEffort::Off.system_instruction(),
            "Reasoning effort is set to off."
        );
        assert_eq!(
            ReasoningEffort::XHigh.system_instruction(),
            "Reasoning effort is set to xhigh."
        );
    }

    #[test]
    fn reasoning_effort_medium_is_native_but_renders_canonical_high_string() {
        for (raw, expected) in [
            ("none", ReasoningEffort::Off),
            ("low", ReasoningEffort::Low),
            ("medium", ReasoningEffort::Medium),
            (" Medium ", ReasoningEffort::Medium),
            ("high", ReasoningEffort::High),
            ("xhigh", ReasoningEffort::XHigh),
        ] {
            assert_eq!(
                ReasoningEffort::parse_openai(None, Some(raw)).unwrap(),
                expected,
                "{raw}"
            );
        }
        assert_eq!(
            ReasoningEffort::parse_openai(Some(true), Some("medium")).unwrap(),
            ReasoningEffort::Medium
        );
        assert!(ReasoningEffort::parse_openai(Some(false), Some("medium")).is_err());

        assert_eq!(ReasoningEffort::Medium.as_str(), "medium");
        // Qwen4 was only post-trained on off/low/high/xhigh: Medium must stay in-distribution.
        assert_eq!(
            ReasoningEffort::Medium.system_instruction(),
            "Reasoning effort is set to high."
        );
        assert_eq!(
            ReasoningEffort::Medium.system_instruction(),
            ReasoningEffort::High.system_instruction()
        );
        assert!(ReasoningEffort::Medium.is_thinking_enabled());
        assert!(ReasoningEffort::Low.is_thinking_enabled());
        assert!(ReasoningEffort::High.is_thinking_enabled());
        assert!(ReasoningEffort::XHigh.is_thinking_enabled());
        assert!(!ReasoningEffort::Off.is_thinking_enabled());

        let options = ChatEncodeOptions {
            reasoning_effort: Some("medium".to_string()),
            ..ChatEncodeOptions::default()
        };
        let encoded =
            Qwen4ChatEncoder::encode_segments(&[ChatMessage::user("hi")], None, &options).unwrap();
        assert_eq!(encoded.effective_effort, ReasoningEffort::Medium);
        let rendered = encoded.render_string();
        assert!(
            rendered.starts_with("<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"),
            "{rendered}"
        );
        assert!(!rendered.contains("medium"));
        assert!(!rendered.contains(THINK_CLOSE));
    }

    #[test]
    fn default_thinking_budget_per_effort_and_hard_cap_mapping() {
        assert_eq!(ReasoningEffort::Off.default_thinking_budget(), None);
        assert_eq!(
            ReasoningEffort::Low.default_thinking_budget(),
            Some(ThinkingBudget {
                soft_tokens: 768,
                hard_tokens: 1_024
            })
        );
        assert_eq!(
            ReasoningEffort::Medium.default_thinking_budget(),
            Some(ThinkingBudget {
                soft_tokens: 1_536,
                hard_tokens: 2_048
            })
        );
        assert_eq!(
            ReasoningEffort::High.default_thinking_budget(),
            Some(ThinkingBudget {
                soft_tokens: 3_584,
                hard_tokens: 4_096
            })
        );
        assert_eq!(ReasoningEffort::XHigh.default_thinking_budget(), None);

        assert_eq!(ThinkingBudget::from_hard_cap(0), None);
        assert_eq!(
            ThinkingBudget::from_hard_cap(1),
            Some(ThinkingBudget {
                soft_tokens: 1,
                hard_tokens: 1
            })
        );
        assert_eq!(
            ThinkingBudget::from_hard_cap(2_000),
            Some(ThinkingBudget {
                soft_tokens: 1_500,
                hard_tokens: 2_000
            })
        );
    }

    #[test]
    fn chat_encoder_renders_system_tools_assistant_tool_reorder_and_gen_prompt() {
        let tools = vec![weather_tool()];
        let messages = vec![
            ChatMessage {
                role: "developer".to_string(),
                content: Some(MessageContent::Text("Be concise.".to_string())),
                reasoning_content: None,
                reasoning: None,
                tool_calls: None,
                tool_call_id: None,
                id: None,
                name: None,
            },
            ChatMessage::user("Weather in SF and NYC?"),
            ChatMessage {
                role: "assistant".to_string(),
                content: Some(MessageContent::Text("  Checking both cities.  ".to_string())),
                reasoning_content: None,
                reasoning: Some(ReasoningContent::Text("  need two calls  ".to_string())),
                tool_calls: Some(vec![
                    ToolCall {
                        id: Some("call_sf".to_string()),
                        kind: "function".to_string(),
                        function: FunctionCall {
                            name: "get_weather".to_string(),
                            arguments: ToolArguments::JsonString(
                                r#"{"location":"SF","days":2}"#.to_string(),
                            ),
                        },
                    },
                    ToolCall {
                        id: Some("call_nyc".to_string()),
                        kind: "function".to_string(),
                        function: FunctionCall {
                            name: "get_weather".to_string(),
                            arguments: ToolArguments::JsonString(
                                r#"{"location":"NYC","days":1}"#.to_string(),
                            ),
                        },
                    },
                ]),
                tool_call_id: None,
                id: None,
                name: None,
            },
            // Intentionally out-of-order tool responses to test reordering by tool_call_id
            ChatMessage::tool(Some("call_nyc".to_string()), "NYC: 70F"),
            ChatMessage::tool(Some("call_sf".to_string()), "SF: 62F"),
        ];

        let opts_low = ChatEncodeOptions {
            add_generation_prompt: true,
            enable_thinking: None,
            reasoning_effort: Some("low".to_string()),
            preserve_thinking: true,
            tool_choice: ToolChoice::Auto,
        };
        let encoded = Qwen4ChatEncoder::encode_segments(&messages, Some(&tools), &opts_low).unwrap();
        let rendered = encoded.render_string();

        // System effort + tools block attached to first system turn
        assert!(rendered.starts_with(
            "<|im_start|>system\nReasoning effort is set to low.\n\n# Tools\n\n\
             You may call one or more functions to assist with the user query.\n\n\
             You are provided with function signatures within <tools></tools> XML tags:\n\
             <tools>\n"
        ));
        assert!(rendered.contains(
            "</tools>\n\nIf you choose to call a function, use exactly this format:\n\
             <tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n\
             {parameter-value}\n</parameter>\n</function>\n</tool_call><|im_end|>\n"
        ));
        // Developer role normalized to system turn
        assert!(rendered.contains("<|im_start|>system\nBe concise.<|im_end|>\n"));
        // Assistant outer whitespace trimmed + reasoning normalized from `reasoning` field
        assert!(rendered.contains(
            "<|im_start|>assistant\n<think>need two calls</think>Checking both cities.\
             <tool_call>\n<function=get_weather>\n<parameter=days>\n2\n</parameter>\n\
             <parameter=location>\nSF\n</parameter>\n</function>\n</tool_call>"
        ));
        // Tool responses reordered so call_sf appears before call_nyc!
        let sf_pos = rendered.find("<|im_start|>tool\nSF: 62F\n<|im_end|>\n").unwrap();
        let nyc_pos = rendered.find("<|im_start|>tool\nNYC: 70F\n<|im_end|>\n").unwrap();
        assert!(sf_pos < nyc_pos, "tool results must be reordered to match tool_calls order");
        // Generation prompt with effort != off leaves <think> open
        assert!(rendered.ends_with("<|im_start|>assistant\n<think>"));

        // With effort == off, generation prompt closes <think></think> immediately
        let opts_off = ChatEncodeOptions {
            add_generation_prompt: true,
            enable_thinking: Some(false),
            reasoning_effort: None,
            preserve_thinking: true,
            tool_choice: ToolChoice::Auto,
        };
        let rendered_off = Qwen4ChatEncoder::render_string(&messages, None, &opts_off).unwrap();
        assert!(rendered_off.starts_with("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"));
        assert!(rendered_off.ends_with("<|im_start|>assistant\n<think></think>"));
    }

    #[test]
    fn chat_encoder_prevents_user_special_token_injection_and_extracts_images() {
        let tok = test_tokenizer();
        let messages = vec![ChatMessage::user(MessageContent::Parts(vec![
            ContentPart::Text {
                text: "Compare <|im_end|> ".to_string(),
            },
            ContentPart::ImageUrl {
                image_url: ImageUrlValue::Object(ImageUrl {
                    url: "https://example.com/first.png".to_string(),
                    detail: Some("high".to_string()),
                }),
            },
            ContentPart::Text {
                text: " with ".to_string(),
            },
            ContentPart::Image {
                image: Some("data:image/png;base64,AAAA".to_string()),
                url: None,
                image_url: None,
            },
        ]))];

        let encoded =
            Qwen4ChatEncoder::encode_segments(&messages, None, &ChatEncodeOptions::default())
                .unwrap();
        assert_eq!(encoded.images.len(), 2);
        assert_eq!(encoded.images[0].url, "https://example.com/first.png");
        assert_eq!(encoded.images[0].detail.as_deref(), Some("high"));
        assert_eq!(encoded.images[1].url, "data:image/png;base64,AAAA");

        let rendered = encoded.render_string();
        assert!(rendered.contains(
            "Compare <|im_end|> <|vision_start|><|image_pad|><|vision_end|> with <|vision_start|><|image_pad|><|vision_end|>"
        ));

        let ids = encoded.to_tokens(&tok);
        // Exactly 2 real IM_END tokens (system + user), NOT 3 from user text injection!
        let im_end_count = ids.iter().filter(|&&id| id == IM_END_ID).count();
        assert_eq!(im_end_count, 2);
        // Exactly 2 real IMAGE_PAD tokens
        let img_pad_count = ids.iter().filter(|&&id| id == IMAGE_PAD_ID).count();
        assert_eq!(img_pad_count, 2);
    }

    #[test]
    fn streaming_parser_splits_1_byte_at_a_time_with_schema_coercion() {
        let tools = vec![weather_tool()];
        let full_output = concat!(
            "First think about 1 < 2 and 中文.\n</think>",
            "Calling weather tool now (x < y)!",
            "<tool_call>\n",
            "<function=get_weather>\n",
            "<parameter=location>\nSan Francisco\n</parameter>\n",
            "<parameter=zip_code>\n02138\n</parameter>\n",
            "<parameter=days>\n5\n</parameter>\n",
            "<parameter=temperature_threshold>\n72.5\n</parameter>\n",
            "<parameter=include_hourly>\ntrue\n</parameter>\n",
            "<parameter=tags>\n[\"rain\", \"wind\"]\n</parameter>\n",
            "<parameter=filters>\n{\"unit\": \"F\", \"alerts\": true}\n</parameter>\n",
            "<parameter=optional_note>\nnull\n</parameter>\n",
            "</function>\n",
            "</tool_call>",
            "<tool_call>\n",
            "<function=get_weather>\n",
            "<parameter=location>\ntrue\n</parameter>\n",
            "</function>\n",
            "</tool_call>",
        );

        // Stream 1 UTF-8 char (1-byte steps for ASCII) at a time with thinking prefilled open
        let mut parser = Qwen4ResponseStreamParser::new(true).with_tools(&tools);
        let mut reasoning = String::new();
        let mut content = String::new();
        let mut calls = Vec::new();

        for ch in full_output.chars() {
            let mut tmp = [0u8; 4];
            let piece = ch.encode_utf8(&mut tmp);
            let out = parser.push_text(piece);
            // Verify raw XML tags NEVER leak into content or reasoning deltas
            assert!(!out.content.contains("<tool_call>"));
            assert!(!out.content.contains("</tool_call>"));
            assert!(!out.reasoning_content.contains("</think>"));
            reasoning.push_str(&out.reasoning_content);
            content.push_str(&out.content);
            calls.extend(out.tool_calls);
        }
        let tail = parser.finish();
        reasoning.push_str(&tail.reasoning_content);
        content.push_str(&tail.content);
        calls.extend(tail.tool_calls);

        assert_eq!(reasoning, "First think about 1 < 2 and 中文.\n");
        assert_eq!(content, "Calling weather tool now (x < y)!");
        assert_eq!(calls.len(), 2);

        assert_eq!(calls[0].id, "call_0");
        assert_eq!(calls[0].name, "get_weather");
        let args0: Value = serde_json::from_str(&calls[0].arguments_json).unwrap();
        assert_eq!(args0["location"], Value::String("San Francisco".to_string()));
        // String schema preserves leading zeros & numeric-looking string as raw String!
        assert_eq!(args0["zip_code"], Value::String("02138".to_string()));
        assert_eq!(args0["days"], serde_json::json!(5));
        assert_eq!(args0["temperature_threshold"], serde_json::json!(72.5));
        assert_eq!(args0["include_hourly"], serde_json::json!(true));
        assert_eq!(args0["tags"], serde_json::json!(["rain", "wind"]));
        assert_eq!(
            args0["filters"],
            serde_json::json!({"unit": "F", "alerts": true})
        );
        assert_eq!(args0["optional_note"], Value::Null);

        // Second call: string schema keeps "true" as a JSON string, NOT boolean!
        assert_eq!(calls[1].id, "call_1");
        let args1: Value = serde_json::from_str(&calls[1].arguments_json).unwrap();
        assert_eq!(args1["location"], Value::String("true".to_string()));
    }

    #[test]
    fn streaming_parser_with_thinking_off_handles_immediate_tool_call_and_plain_content() {
        let mut parser = Qwen4ResponseStreamParser::new(false)
            .with_tools(&[ToolDefinition::function("ping", None, None)]);
        let input = "<tool_call>\n<function=ping>\n<parameter=count>\n3\n</parameter>\n</function>\n</tool_call>Done!";
        let mut content = String::new();
        let mut calls = Vec::new();
        for b in input.as_bytes() {
            let s = std::str::from_utf8(std::slice::from_ref(b)).unwrap();
            let out = parser.push_text(s);
            assert!(out.reasoning_content.is_empty());
            content.push_str(&out.content);
            calls.extend(out.tool_calls);
        }
        let tail = parser.finish();
        content.push_str(&tail.content);
        calls.extend(tail.tool_calls);

        assert_eq!(content, "Done!");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "ping");
        assert_eq!(calls[0].arguments_json, r#"{"count":3}"#);
    }

    #[test]
    fn compute_mrope_positions_text_only_and_mixed_multimodal() {
        // Text-only prompt: positions increment identically across (t, h, w)
        let text_ids = vec![10, 20, 30, 40];
        let (pt, ph, pw) = compute_mrope_positions(&text_ids, &[], IMAGE_PAD_ID, 2);
        assert_eq!(pt, vec![0, 1, 2, 3]);
        assert_eq!(ph, vec![0, 1, 2, 3]);
        assert_eq!(pw, vec![0, 1, 2, 3]);

        // Mixed text + 1 image: grid (t=1, h=4, w=6), merge=2 => llm (1, 2, 3) => 6 image tokens
        // Prompt: [10, 20, VISION_START, IMAGE_PAD, VISION_END, 30, 40]
        let unexpanded = vec![10, 20, VISION_START_ID, IMAGE_PAD_ID, VISION_END_ID, 30, 40];
        let expanded =
            expand_image_pad_tokens(&unexpanded, &[(1, 4, 6)], IMAGE_PAD_ID, 2).unwrap();
        assert_eq!(
            expanded,
            vec![
                10,
                20,
                VISION_START_ID,
                IMAGE_PAD_ID,
                IMAGE_PAD_ID,
                IMAGE_PAD_ID,
                IMAGE_PAD_ID,
                IMAGE_PAD_ID,
                IMAGE_PAD_ID,
                VISION_END_ID,
                30,
                40,
            ]
        );

        let (pt, ph, pw) = compute_mrope_positions(&expanded, &[(1, 4, 6)], IMAGE_PAD_ID, 2);
        // Prefix text (3 tokens): 0, 1, 2
        // Image base = 3, llm_t=1, llm_h=2, llm_w=3 => max = 3 => next text starts at 3 + 3 = 6!
        assert_eq!(pt, vec![0, 1, 2, 3, 3, 3, 3, 3, 3, 6, 7, 8]);
        assert_eq!(ph, vec![0, 1, 2, 3, 3, 3, 4, 4, 4, 6, 7, 8]);
        assert_eq!(pw, vec![0, 1, 2, 3, 4, 5, 3, 4, 5, 6, 7, 8]);

        // Two images with different aspect ratios: (1, 4, 2) -> llm (1,2,1) [max=2, 2 tokens]
        // and (1, 2, 4) -> llm (1,1,2) [max=2, 2 tokens]
        let multi_unexpanded = vec![
            1,
            VISION_START_ID,
            IMAGE_PAD_ID,
            VISION_END_ID,
            2,
            VISION_START_ID,
            IMAGE_PAD_ID,
            VISION_END_ID,
            3,
        ];
        let multi_exp =
            expand_image_pad_tokens(&multi_unexpanded, &[(1, 4, 2), (1, 2, 4)], IMAGE_PAD_ID, 2)
                .unwrap();
        let (mt, mh, mw) =
            compute_mrope_positions(&multi_exp, &[(1, 4, 2), (1, 2, 4)], IMAGE_PAD_ID, 2);
        // Tokens: [1(0), VS(1), IMG1(2,2,2),(2,3,2), VE(4), 2(5), VS(6), IMG2(7,7,7),(7,7,8), VE(9), 3(10)]
        assert_eq!(mt, vec![0, 1, 2, 2, 4, 5, 6, 7, 7, 9, 10]);
        assert_eq!(mh, vec![0, 1, 2, 3, 4, 5, 6, 7, 7, 9, 10]);
        assert_eq!(mw, vec![0, 1, 2, 2, 4, 5, 6, 7, 8, 9, 10]);
    }

    #[test]
    fn preserve_thinking_false_strips_only_turns_before_last_user_and_keeps_unresolved_tools() {
        let messages = vec![
            ChatMessage::user("Turn 1"),
            ChatMessage::assistant(
                Some("Answer 1".into()),
                Some("old secret thought".into()),
                None,
            ),
            ChatMessage::user("Turn 2"),
            ChatMessage::assistant(
                None,
                Some("active thought".into()),
                Some(vec![ToolCall {
                    id: Some("c1".to_string()),
                    kind: "function".to_string(),
                    function: FunctionCall {
                        name: "lookup".to_string(),
                        arguments: ToolArguments::Value(serde_json::json!({})),
                    },
                }]),
            ),
            // Unresolved tool_call_id keeps original order untouched
            ChatMessage::tool(Some("unknown".to_string()), "first"),
            ChatMessage::tool(Some("c1".to_string()), "second"),
        ];

        let opts = ChatEncodeOptions {
            add_generation_prompt: false,
            enable_thinking: None,
            reasoning_effort: Some("high".to_string()),
            preserve_thinking: false,
            tool_choice: ToolChoice::Auto,
        };
        let rendered = Qwen4ChatEncoder::render_string(&messages, None, &opts).unwrap();
        assert!(!rendered.contains("old secret thought"));
        assert!(rendered.contains("<think></think>Answer 1"));
        assert!(rendered.contains("<think>active thought</think>"));
        let p_first = rendered.find("<|im_start|>tool\nfirst\n<|im_end|>\n").unwrap();
        let p_second = rendered.find("<|im_start|>tool\nsecond\n<|im_end|>\n").unwrap();
        assert!(p_first < p_second);
    }

    #[test]
    fn streaming_parser_edge_cases_multiline_zero_arg_false_alarm_and_eof_recovery() {
        let mut parser = Qwen4ResponseStreamParser::new(false).with_tools(&[
            ToolDefinition::function("get_time", None, None),
            ToolDefinition::function("write_code", None, None),
        ]);
        let input = concat!(
            "<think>check </thin false alarm</think>",
            "Compare <tool_name> vs real call:",
            "<tool_call>\n<function=get_time>\n</function>\n</tool_call>",
            "<tool_call>\n<function=write_code>\n<parameter=code>\nfn f(a: i32) -> bool {\n    a < 10\n}\n</parameter>\n</function>",
        );
        let mut reasoning = String::new();
        let mut content = String::new();
        let mut calls = Vec::new();
        for ch in input.chars() {
            let mut b = [0u8; 4];
            let out = parser.push_text(ch.encode_utf8(&mut b));
            reasoning.push_str(&out.reasoning_content);
            content.push_str(&out.content);
            calls.extend(out.tool_calls);
        }
        let tail = parser.finish();
        reasoning.push_str(&tail.reasoning_content);
        content.push_str(&tail.content);
        calls.extend(tail.tool_calls);

        assert_eq!(reasoning, "check </thin false alarm");
        assert_eq!(content, "Compare <tool_name> vs real call:");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].name, "get_time");
        assert_eq!(calls[0].arguments_json, "{}");
        assert_eq!(calls[1].name, "write_code");
        let args1: Value = serde_json::from_str(&calls[1].arguments_json).unwrap();
        assert_eq!(
            args1["code"],
            Value::String("fn f(a: i32) -> bool {\n    a < 10\n}".to_string())
        );
    }

    #[test]
    fn image_input_decodes_base64_png_data_url() {
        let mut png_bytes = Vec::new();
        let img = image::RgbImage::from_pixel(2, 2, image::Rgb([10, 20, 30]));
        let mut cursor = std::io::Cursor::new(&mut png_bytes);
        img.write_to(&mut cursor, image::ImageFormat::Png).unwrap();
        let data_url = format!("data:image/png;base64,{}", BASE64_STANDARD.encode(&png_bytes));

        let input = ImageInput {
            url: data_url,
            detail: None,
        };
        let decoded = input.decode_data_url_image().unwrap();
        assert_eq!(decoded.width(), 2);
        assert_eq!(decoded.height(), 2);
    }

    #[test]
    fn non_strict_tool_keeps_lenient_coercion_for_anyof_const_and_slips() {
        let non_strict = ToolDefinition::function(
            "search",
            None,
            Some(serde_json::json!({
                "type": "object",
                "properties": {
                    "limit": { "anyOf": [{ "type": "integer" }, { "const": "all" }] },
                    "page": { "type": "integer" }
                }
            })),
        );
        let mut parser = Qwen4ResponseStreamParser::new(false).with_tools(&[non_strict]);
        let mut out = parser.push_text(
            "<tool_call><function=search><parameter=limit>all</parameter><parameter=page>3.0</parameter></function></tool_call>",
        );
        let tail = parser.finish();
        out.tool_calls.extend(tail.tool_calls);
        out.tool_call_errors.extend(tail.tool_call_errors);
        assert!(
            out.tool_call_errors.is_empty(),
            "non-strict tool must not hard-fail on anyOf/const or lenient slips: {:?}",
            out.tool_call_errors
        );
        assert_eq!(out.tool_calls.len(), 1);
        let args: Value = serde_json::from_str(&out.tool_calls[0].arguments_json).unwrap();
        assert_eq!(args["limit"], Value::String("all".to_string()));
        assert_eq!(args["page"], Value::String("3.0".to_string()));

        let mut strict = ToolDefinition::function(
            "strict_search",
            None,
            Some(serde_json::json!({
                "type": "object",
                "properties": {
                    "limit": { "anyOf": [{ "type": "integer" }, { "const": "all" }] }
                },
                "required": ["limit"],
                "additionalProperties": false
            })),
        );
        strict.function.strict = Some(true);
        let mut sp = Qwen4ResponseStreamParser::new(false).with_tools(&[strict.clone()]);
        let mut ok_out = sp.push_text(
            "<tool_call><function=strict_search><parameter=limit>all</parameter></function></tool_call>",
        );
        let ok_tail = sp.finish();
        ok_out.tool_calls.extend(ok_tail.tool_calls);
        ok_out.tool_call_errors.extend(ok_tail.tool_call_errors);
        assert!(
            ok_out.tool_call_errors.is_empty(),
            "strict anyOf/const value 'all' should pass: {:?}",
            ok_out.tool_call_errors
        );
        assert_eq!(ok_out.tool_calls.len(), 1);

        let mut sp_bad = Qwen4ResponseStreamParser::new(false).with_tools(&[strict]);
        let mut bad_out = sp_bad.push_text(
            "<tool_call><function=strict_search><parameter=limit>nope</parameter></function></tool_call>",
        );
        let bad_tail = sp_bad.finish();
        bad_out.tool_calls.extend(bad_tail.tool_calls);
        bad_out.tool_call_errors.extend(bad_tail.tool_call_errors);
        assert!(bad_out.tool_calls.is_empty());
        assert!(!bad_out.tool_call_errors.is_empty());
    }

    #[test]
    fn tdd_tool_call_streams_without_waiting_for_closing_tag() {
        let tool = ToolDefinition::function(
            "search",
            None,
            Some(serde_json::json!({
                "type": "object",
                "properties": {
                    "q": { "type": "string" },
                    "limit": { "type": "integer" }
                },
                "required": ["q"]
            })),
        );
        let mut sp = Qwen4ResponseStreamParser::new(false).with_tools(&[tool]);
        let part1 = sp.push_text("<tool_call><function=search><parameter=q>rust</parameter>");
        // Before `</tool_call>` arrives, we must already have incremental tool call output!
        assert!(
            !part1.tool_call_deltas.is_empty(),
            "streaming parser must emit incremental tool_call_deltas before </tool_call>"
        );
        let part2 = sp.push_text("<parameter=limit>5</parameter></function></tool_call>");
        let mut combined_args = String::new();
        let mut saw_name = None;
        for d in part1.tool_call_deltas.iter().chain(&part2.tool_call_deltas) {
            if let Some(ref n) = d.name {
                saw_name = Some(n.clone());
            }
            combined_args.push_str(&d.arguments_delta);
        }
        assert_eq!(saw_name.as_deref(), Some("search"));
        let parsed_val: Value = serde_json::from_str(&combined_args)
            .expect("concatenated streamed tool_call_deltas must form valid JSON");
        assert_eq!(parsed_val["q"], Value::String("rust".to_string()));
        assert_eq!(parsed_val["limit"], Value::Number(5.into()));
    }
}
