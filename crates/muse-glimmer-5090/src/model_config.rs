use serde::{Deserialize, Serialize};
use serde_json::Value;

pub const MODEL_ID: &str = "Muse-Glimmer-1.5-30B-NVFP4";
pub const NUM_HIDDEN_LAYERS: usize = 52;
pub const NUM_SWA_LAYERS: usize = 39;
pub const NUM_GLOBAL_NOPE_LAYERS: usize = 13;
pub const HIDDEN_SIZE: usize = 6_656;
pub const INTERMEDIATE_SIZE: usize = 19_968;
pub const NUM_ATTENTION_HEADS: usize = 32;
pub const NUM_KEY_VALUE_HEADS: usize = 2;
pub const HEAD_DIM: usize = 128;
pub const Q_DIM: usize = NUM_ATTENTION_HEADS * HEAD_DIM;
pub const KV_DIM: usize = NUM_KEY_VALUE_HEADS * HEAD_DIM;
pub const QKVG_DIM: usize = Q_DIM + 2 * KV_DIM + Q_DIM;
pub const SWA_WINDOW: usize = 2_048;
pub const VOCAB_SIZE: usize = 202_048;
pub const MAX_POSITION_EMBEDDINGS: usize = 1_048_576;
pub const ROPE_THETA: f64 = 500_000.0;
pub const RMS_NORM_EPS: f64 = 1e-5;
pub const POST_NORM_EPS: f64 = 1e-8;
pub const QK_SCALE_FACTOR: f64 = 3.87;
pub const OUTPUT_MULTIPLIER: f64 = 0.196_116_135_138_184_04;
pub const FINAL_LOGIT_SOFTCAPPING: f64 = 20.0;

pub const BOS_TOKEN_ID: u32 = 200_000;
pub const EOS_TOKEN_ID: u32 = 200_001;
pub const EOM_TOKEN_ID: u32 = 200_007;
pub const EOT_TOKEN_ID: u32 = 200_008;
pub const PAD_TOKEN_ID: u32 = 200_018;
pub const START_TOKEN_ID: u32 = 200_022;
pub const MESSAGE_TOKEN_ID: u32 = 200_023;
pub const VIDEO_TOKEN_ID: u32 = 200_091;
pub const IMAGE_TOKEN_ID: u32 = 200_092;

pub const DEFAULT_TEMPERATURE: f32 = 1.0;
pub const DEFAULT_TOP_P: f32 = 0.95;
pub const DEFAULT_TOP_K: usize = 64;
pub const DEFAULT_MIN_P: f32 = 0.0;
pub const DEFAULT_REPETITION_PENALTY: f32 = 1.0;
pub const DEFAULT_REASONING_EFFORT: ReasoningEffort = ReasoningEffort::XHigh;

pub const DFLASH2_NUM_LAYERS: usize = 5;
pub const DFLASH2_HIDDEN_SIZE: usize = 6_656;
pub const DFLASH2_INTERMEDIATE_SIZE: usize = 19_968;
pub const DFLASH2_Q_HEADS: usize = 32;
pub const DFLASH2_KV_HEADS: usize = 8;
pub const DFLASH2_HEAD_DIM: usize = 128;
pub const DFLASH2_SWA_WINDOW: usize = 2_048;
pub const DFLASH2_BLOCK_SIZE: usize = 16;
pub const DFLASH2_MASK_TOKEN_ID: u32 = 201_818;
pub const DFLASH2_TARGET_LAYER_IDS: [usize; 5] = [1, 13, 25, 37, 49];
pub const DFLASH2_CONV_KERNEL_SIZE: usize = 2;
pub const DFLASH2_CONV_GROUP_SIZE: usize = 16;
pub const DFLASH2_SELECTOR_RANK: usize = 256;
pub const DFLASH2_SELECTOR_TOP_K: usize = 16;

pub const VISION_NUM_LAYERS: usize = 50;
pub const VISION_HIDDEN_SIZE: usize = 1_536;
pub const VISION_INTERMEDIATE_SIZE: usize = 8_960;
pub const VISION_NUM_HEADS: usize = 16;
pub const VISION_PATCH_SIZE: usize = 14;
pub const VISION_PATCH_TEMPORAL: usize = 2;
pub const VISION_MERGE_SIZE: usize = 2;
pub const VISION_MAX_IMAGE_TOKENS: usize = 4_096;
pub const VISION_MAX_VIDEO_FRAME_TOKENS: usize = 256;
pub const VISION_VIDEO_COMPRESSION_RATIO: usize = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum KvCacheDType {
    Fp8E4M3,
    Bf16,
}

impl KvCacheDType {
    #[inline]
    pub const fn bytes_per_elem(self) -> usize {
        match self {
            Self::Fp8E4M3 => 1,
            Self::Bf16 => 2,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ReasoningEffort {
    Low,
    Medium,
    High,
    XHigh,
}

impl ReasoningEffort {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "low" => Some(Self::Low),
            "medium" => Some(Self::Medium),
            "high" => Some(Self::High),
            "xhigh" => Some(Self::XHigh),
            _ => None,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::XHigh => "xhigh",
        }
    }

    pub const fn token_budget(self) -> usize {
        match self {
            Self::Low => 8,
            Self::Medium => 32,
            Self::High => 256,
            Self::XHigh => 512,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MuseGlimmerConfig {
    pub num_hidden_layers: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub sliding_window: usize,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub rope_theta: f64,
    pub rms_norm_eps: f64,
    pub post_norm_eps: f64,
    pub qk_scale_factor: f64,
    pub output_multiplier: f64,
    pub final_logit_softcapping: f64,
    pub tie_word_embeddings: bool,
    pub layer_is_global: Vec<bool>,
}

impl MuseGlimmerConfig {
    pub fn muse_glimmer_1_5_30b() -> Self {
        let layer_is_global = (0..NUM_HIDDEN_LAYERS).map(|l| l % 4 == 3).collect();
        Self {
            num_hidden_layers: NUM_HIDDEN_LAYERS,
            hidden_size: HIDDEN_SIZE,
            intermediate_size: INTERMEDIATE_SIZE,
            num_attention_heads: NUM_ATTENTION_HEADS,
            num_key_value_heads: NUM_KEY_VALUE_HEADS,
            head_dim: HEAD_DIM,
            sliding_window: SWA_WINDOW,
            vocab_size: VOCAB_SIZE,
            max_position_embeddings: MAX_POSITION_EMBEDDINGS,
            rope_theta: ROPE_THETA,
            rms_norm_eps: RMS_NORM_EPS,
            post_norm_eps: POST_NORM_EPS,
            qk_scale_factor: QK_SCALE_FACTOR,
            output_multiplier: OUTPUT_MULTIPLIER,
            final_logit_softcapping: FINAL_LOGIT_SOFTCAPPING,
            tie_word_embeddings: false,
            layer_is_global,
        }
    }

    #[inline]
    pub fn is_global_layer(&self, layer_idx: usize) -> bool {
        self.layer_is_global.get(layer_idx).copied().unwrap_or(false)
    }

    #[inline]
    pub fn num_global_nope_layers(&self) -> usize {
        self.layer_is_global.iter().filter(|&&g| g).count()
    }

    #[inline]
    pub fn num_swa_layers(&self) -> usize {
        self.layer_is_global.len() - self.num_global_nope_layers()
    }

    #[inline]
    pub fn layer_rope_theta(&self, layer_idx: usize) -> f64 {
        if self.is_global_layer(layer_idx) {
            0.0
        } else {
            self.rope_theta
        }
    }

    pub fn target_block_nvfp4_bytes(&self) -> usize {
        let attn = self.hidden_size * (self.num_attention_heads * self.head_dim) * 3
            + self.hidden_size * (self.num_key_value_heads * self.head_dim) * 2;
        let mlp = 3 * self.hidden_size * self.intermediate_size;
        let params = attn + mlp;
        (params * 9) / 16
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParsedToolCall {
    pub name: String,
    pub arguments: Value,
}

fn escape_user_text(s: &str) -> String {
    s.replace("<|", "< |")
        .replace("<image>", "< image>")
        .replace("<video>", "< video>")
}

fn render_content_parts(content: &Value) -> String {
    if let Some(s) = content.as_str() {
        return escape_user_text(s);
    }
    let Some(arr) = content.as_array() else {
        return String::new();
    };
    let mut out = String::new();
    for part in arr {
        let ty = part.get("type").and_then(|v| v.as_str()).unwrap_or("");
        match ty {
            "image" | "input_image" | "image_url" => out.push_str("<|patch|>"),
            "video" | "input_video" | "video_url" => out.push_str("<|video|>"),
            "text" | "input_text" | "output_text" => {
                if let Some(t) = part.get("text").and_then(|v| v.as_str()) {
                    out.push_str(&escape_user_text(t));
                }
            }
            _ => {}
        }
    }
    out
}

fn xml_unescape(s: &str) -> String {
    s.replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&amp;", "&")
}

fn esc_header(s: &str) -> String {
    escape_user_text(s).replace(['\r', '\n'], " ")
}

fn esc_attr(s: &str) -> String {
    esc_header(s)
        .replace('&', "&amp;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

fn render_tool_defs(tools: &[Value]) -> String {
    let mut out = String::with_capacity(1024);
    out.push_str("In this environment you have access to a set of tools you can use to answer the user's question.\n\n");
    out.push_str("You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n");
    out.push_str("<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n</atem:invoke>\n</atem:function_calls>\n\n");
    out.push_str("String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n");
    out.push_str("Here are the functions available in JSONSchema format:\n");
    let mut meta = String::new();
    let mut fns = String::new();
    let mut loose = false;
    let push_fn_line = |fns: &mut String, name: &str, f: &Value, deferred: bool| {
        let desc = f.get("description").and_then(|v| v.as_str()).unwrap_or("");
        let p_opt = f.get("parameters");
        if deferred {
            let d = format!("{desc} [deferred: use tool_search to load full schema]");
            fns.push_str(&format!(
                "\n{{\"name\": {}, \"description\": {}, \"defer_loading\": true}}",
                escape_user_text(&serde_json::to_string(name).unwrap_or_default()),
                escape_user_text(&serde_json::to_string(&d).unwrap_or_default())
            ));
        } else {
            let p_str = match p_opt {
                Some(Value::Object(map)) if map.is_empty() => {
                    "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}"
                        .to_string()
                }
                Some(Value::Object(map)) if !map.contains_key("additionalProperties") => {
                    let mut m = map.clone();
                    m.insert("additionalProperties".to_string(), Value::Bool(false));
                    Value::Object(m).to_string()
                }
                Some(other) => other.to_string(),
                None => {
                    "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}"
                        .to_string()
                }
            };
            fns.push_str(&format!(
                "\n{{\"name\": {}, \"description\": {}, \"parameters\": {}}}",
                escape_user_text(&serde_json::to_string(name).unwrap_or_default()),
                escape_user_text(&serde_json::to_string(desc).unwrap_or_default()),
                escape_user_text(&p_str)
            ));
        }
    };
    for t in tools {
        if t.get("type").and_then(|v| v.as_str()) == Some("namespace") {
            let ns_def = t.get("defer_loading").and_then(|v| v.as_bool()).unwrap_or(false);
            let ns_name = t.get("name").and_then(|v| v.as_str()).unwrap_or("");
            let ns_desc_raw = t.get("description").and_then(|v| v.as_str()).unwrap_or("");
            let ns_desc = if ns_def {
                if ns_desc_raw.is_empty() {
                    "[deferred: use tool_search to discover functions]".to_string()
                } else {
                    format!("{ns_desc_raw} [deferred: use tool_search to discover functions]")
                }
            } else {
                ns_desc_raw.to_string()
            };
            meta.push_str(&format!(
                "\n{{\"name\": {}, \"description\": {}{}}}",
                escape_user_text(&serde_json::to_string(ns_name).unwrap_or_default()),
                escape_user_text(&serde_json::to_string(&ns_desc).unwrap_or_default()),
                if ns_def { ", \"has_deferred_functions\": true" } else { "" }
            ));
            if let Some(members) = t.get("tools").and_then(|v| v.as_array()) {
                let any_t = members
                    .iter()
                    .any(|m| m.get("function").unwrap_or(m).get("defer_loading").and_then(|v| v.as_bool()) != Some(false));
                let any_f = members
                    .iter()
                    .any(|m| m.get("function").unwrap_or(m).get("defer_loading").and_then(|v| v.as_bool()) == Some(false));
                for m in members {
                    let mf = m.get("function").unwrap_or(m);
                    let m_def = mf.get("defer_loading").and_then(|v| v.as_bool());
                    let eager = any_t && any_f && m_def == Some(false);
                    if !ns_def || eager {
                        let mname = mf.get("name").and_then(|v| v.as_str()).unwrap_or("");
                        push_fn_line(
                            &mut fns,
                            &format!("{ns_name}.{mname}"),
                            mf,
                            if ns_def { !eager } else { m_def.unwrap_or(false) },
                        );
                    }
                }
            }
        } else {
            let f = t.get("function").unwrap_or(t);
            if !loose {
                meta.push_str("\n{\"name\": \"\", \"description\": \"\"}");
                loose = true;
            }
            let fname = f.get("name").and_then(|v| v.as_str()).unwrap_or("");
            let def = f.get("defer_loading").and_then(|v| v.as_bool()).unwrap_or(false);
            push_fn_line(&mut fns, fname, f, def);
        }
    }
    out.push_str("// Tool metadata");
    out.push_str(&meta);
    out.push_str("\n// Function schemas");
    out.push_str(&fns);
    out.push_str("\n\nHere are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n");
    out.push_str("(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n");
    out.push_str("to=example_tool_name_1.example_function_name_1\n\n<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n</atem:invoke>\n</atem:function_calls>\n\n");
    out.push_str("to=example_tool_name_2.example_function_name_2\n\n<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\"multiple\" lines\n</atem:parameter>\n<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n</atem:invoke>\n</atem:function_calls>\n\n");
    out.push_str("Tool Use Constraints:\nYou can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.");
    out
}

fn render_valid_recipients(tools: Option<&[Value]>) -> String {
    let mut recipients = vec!["\"self\"".to_string(), "\"commentary\"".to_string()];
    let mut out = String::from("Use the appropriate recipient for each message:\n\n- \"self\": private reasoning and tool planning.\n- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n");
    if let Some(ts) = tools
        && !ts.is_empty()
    {
        let mut first: Option<String> = None;
        let mut extra = Vec::new();
        for t in ts {
            if t.get("type").and_then(|v| v.as_str()) == Some("namespace") {
                if let Some(n) = t.get("name").and_then(|v| v.as_str()) {
                    extra.push(format!("{n}.*"));
                }
            } else if first.is_none() {
                let f = t.get("function").unwrap_or(t);
                if let Some(n) = f.get("name").and_then(|v| v.as_str()) {
                    first = Some(n.to_string());
                    extra.push(format!("[func_name] (e.g., {n})"));
                }
            }
        }
        extra.sort();
        extra.dedup();
        for name in extra {
            recipients.push(format!("\"{}\"", esc_header(&name)));
        }
        out.push_str("- \"tool\" or \"[tool name]\": the name of the tool to call.\n");
    }
    recipients.push("\"user\"".to_string());
    out.push_str("- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n# Valid recipients: ");
    out.push_str(&recipients.join(", "));
    out.push('.');
    out
}

pub fn render_chat_prompt(
    messages: &[Value],
    tools: Option<&[Value]>,
    effort: ReasoningEffort,
    add_generation_prompt: bool,
) -> String {
    let mut instructions: Option<String> = None;
    let mut rest = messages;
    if let Some(first) = messages.first()
        && matches!(
            first.get("role").and_then(|v| v.as_str()),
            Some("system") | Some("developer")
        )
    {
        let raw = first
            .get("content")
            .map(render_content_parts)
            .unwrap_or_default()
            .replace("Reasoning effort", "Reasoning strength")
            .replace("Reasoning Effort", "Reasoning Strength")
            .replace("reasoning effort", "reasoning strength")
            .replace("REASONING EFFORT", "REASONING STRENGTH");
        if !raw.is_empty() {
            instructions = Some(raw);
        }
        rest = &messages[1..];
    }

    let mut sys_parts = vec![
        "You are an open source large language model trained by Meta Superintelligence Labs".to_string(),
        "Knowledge cutoff: 2026-02-28.".to_string(),
    ];
    if let Some(ref ins) = instructions {
        sys_parts.push(ins.clone());
    }
    if let Some(tool_list) = tools
        && !tool_list.is_empty()
    {
        sys_parts.push(render_tool_defs(tool_list));
    }
    let has_strength = instructions
        .as_deref()
        .is_some_and(|s| s.to_ascii_lowercase().contains("reasoning strength:"));
    if !has_strength {
        sys_parts.push(format!("Reasoning strength: {}.", effort.token_budget()));
    }
    sys_parts.push(render_valid_recipients(tools));

    let mut out = String::with_capacity(2048);
    out.push_str("<|begin_of_text|><|start|>system<|message|>");
    out.push_str(&sys_parts.join("\n\n"));
    out.push_str("<|eot|>");

    for (idx, m) in rest.iter().enumerate() {
        let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("");
        let next_same = rest
            .get(idx + 1)
            .and_then(|n| n.get("role").and_then(|v| v.as_str()))
            == Some(role);
        let end_tok = if next_same { "<|eom|>" } else { "<|eot|>" };
        match role {
            "system" | "developer" => {
                out.push_str(&format!("<|start|>{role}<|message|>"));
                if let Some(c) = m.get("content") {
                    out.push_str(&render_content_parts(c));
                }
                out.push_str("<|eot|>");
            }
            "user" => {
                out.push_str("<|start|>user<|message|>");
                if let Some(c) = m.get("content") {
                    out.push_str(&render_content_parts(c));
                }
                out.push_str("<|eot|>");
            }
            "tool" => {
                let mut tname = m
                    .get("name")
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string());
                if tname.is_none()
                    && let Some(tcid) = m.get("tool_call_id").and_then(|v| v.as_str())
                {
                    for prev in messages {
                        if let Some(tcs) = prev.get("tool_calls").and_then(|v| v.as_array()) {
                            for tc in tcs {
                                if tc.get("id").and_then(|v| v.as_str()) == Some(tcid)
                                    && let Some(fn_name) = tc
                                        .get("function")
                                        .and_then(|f| f.get("name"))
                                        .and_then(|v| v.as_str())
                                {
                                    tname = Some(fn_name.to_string());
                                }
                            }
                        }
                    }
                    if tname.is_none() {
                        tname = Some(tcid.to_string());
                    }
                }
                let tn = tname.unwrap_or_else(|| "tool".to_string());
                out.push_str(&format!(
                    "<|start|>tool {}<|message|><tool_output name=\"{}\">\n",
                    esc_header(&tn),
                    esc_attr(&tn)
                ));
                if let Some(c) = m.get("content") {
                    out.push_str(&render_content_parts(c));
                }
                out.push_str("\n</tool_output><|eot|>");
            }
            "assistant" => {
                let r_opt = m
                    .get("reasoning_content")
                    .or_else(|| m.get("reasoning"))
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty());
                if let Some(r) = r_opt {
                    out.push_str("<|start|>assistant to=self<|message|>");
                    out.push_str(&escape_user_text(r));
                    out.push_str("<|eom|>");
                }
                let body = m.get("content").map(render_content_parts).unwrap_or_default();
                if let Some(tcs) = m.get("tool_calls").and_then(|v| v.as_array())
                    && !tcs.is_empty()
                {
                    if !body.is_empty() {
                        out.push_str("<|start|>assistant to=commentary<|message|>");
                        out.push_str(&body);
                        out.push_str("<|eom|>");
                    }
                    for (i, tc) in tcs.iter().enumerate() {
                        let f = tc.get("function").unwrap_or(tc);
                        let name = f.get("name").and_then(|v| v.as_str()).unwrap_or("tool");
                        let args_val = f.get("arguments").cloned().unwrap_or(Value::Null);
                        let args_obj = if let Some(s) = args_val.as_str() {
                            serde_json::from_str::<Value>(s).unwrap_or(Value::Null)
                        } else {
                            args_val
                        };
                        out.push_str(&format!(
                            "<|start|>assistant to={}<|message|><atem:function_calls>\n<atem:invoke name=\"{}\">\n",
                            esc_header(name),
                            esc_attr(name)
                        ));
                        if let Some(map) = args_obj.as_object() {
                            for (k, v) in map {
                                let vs = match v {
                                    Value::Bool(b) => if *b { "true".to_string() } else { "false".to_string() },
                                    Value::Null => "null".to_string(),
                                    Value::String(s) => escape_user_text(s),
                                    other => escape_user_text(&other.to_string()),
                                };
                                out.push_str(&format!(
                                    "<atem:parameter name=\"{}\">{vs}</atem:parameter>\n",
                                    esc_attr(k)
                                ));
                            }
                        }
                        out.push_str("</atem:invoke>\n</atem:function_calls>");
                        if i + 1 == tcs.len() {
                            out.push_str(end_tok);
                        } else {
                            out.push_str("<|eom|>");
                        }
                    }
                } else if !body.is_empty() || r_opt.is_none() {
                    let recipient = m.get("recipient").and_then(|v| v.as_str()).unwrap_or("user");
                    let end_turn = if recipient == "user" {
                        true
                    } else if matches!(recipient, "self" | "commentary") {
                        false
                    } else {
                        m.get("end_turn").and_then(|v| v.as_bool()).unwrap_or(false)
                    };
                    out.push_str(&format!(
                        "<|start|>assistant to={}<|message|>{body}{}",
                        esc_header(recipient),
                        if end_turn { "<|eot|>" } else { "<|eom|>" }
                    ));
                }
            }
            _ => {}
        }
    }
    if add_generation_prompt {
        out.push_str("<|start|>assistant");
    }
    out
}

pub fn parse_atem_tool_calls(text: &str) -> Vec<ParsedToolCall> {
    let mut out = Vec::new();
    let mut rest = text;
    while let Some(inv_start) = rest.find("<atem:invoke name=\"") {
        let after_name = &rest[inv_start + 19..];
        let Some(name_end) = after_name.find('"') else {
            break;
        };
        let name = xml_unescape(&after_name[..name_end]);
        let body_start = match after_name[name_end..].find('>') {
            Some(off) => name_end + off + 1,
            None => break,
        };
        let body_rest = &after_name[body_start..];
        let Some(inv_end) = body_rest.find("</atem:invoke>") else {
            break;
        };
        let inv_body = &body_rest[..inv_end];
        let mut args = serde_json::Map::new();
        let mut p_rest = inv_body;
        while let Some(p_start) = p_rest.find("<atem:parameter name=\"") {
            let p_after = &p_rest[p_start + 22..];
            let Some(pk_end) = p_after.find('"') else {
                break;
            };
            let key = xml_unescape(&p_after[..pk_end]);
            let pv_start = match p_after[pk_end..].find('>') {
                Some(off) => pk_end + off + 1,
                None => break,
            };
            let pv_rest = &p_after[pv_start..];
            let Some(pv_end) = pv_rest.find("</atem:parameter>") else {
                break;
            };
            let raw_val = xml_unescape(&pv_rest[..pv_end]);
            let parsed_val = match raw_val.trim() {
                "true" => Value::Bool(true),
                "false" => Value::Bool(false),
                "null" => Value::Null,
                other => serde_json::from_str::<Value>(other).unwrap_or(Value::String(raw_val)),
            };
            args.insert(key, parsed_val);
            p_rest = &pv_rest[pv_end + 17..];
        }
        out.push(ParsedToolCall {
            name,
            arguments: Value::Object(args),
        });
        rest = &body_rest[inv_end + 14..];
    }
    out
}

pub fn split_muse_stream_output(raw: &str) -> (String, String, Vec<ParsedToolCall>) {
    let mut reasoning = String::new();
    let mut visible = String::new();
    let mut tools = Vec::new();
    for seg in raw.split("<|start|>assistant") {
        let seg = seg.trim_start();
        if seg.is_empty() {
            continue;
        }
        let seg = seg
            .trim_end_matches("<|eot|>")
            .trim_end_matches("<|eom|>")
            .trim_end_matches("<|end_of_text|>");
        if let Some((header, body)) = seg.split_once("<|message|>") {
            let h = header.trim();
            if h == "to=self" {
                if !reasoning.is_empty() {
                    reasoning.push('\n');
                }
                reasoning.push_str(body);
            } else if h == "to=user" || h == "to=commentary" || h.is_empty() {
                visible.push_str(body);
            } else if h.starts_with("to=") {
                let mut calls = parse_atem_tool_calls(body);
                if calls.is_empty() && body.contains("<atem:function_calls>") {
                    tools.push(ParsedToolCall {
                        name: h.trim_start_matches("to=").to_string(),
                        arguments: Value::Object(Default::default()),
                    });
                } else {
                    tools.append(&mut calls);
                }
            }
        } else {
            visible.push_str(seg);
        }
    }
    (reasoning, visible, tools)
}

pub fn append_response_format_instruction(msgs: &mut Vec<Value>, response_format: Option<&Value>) {
    let Some(rf) = response_format.and_then(Value::as_object) else {
        return;
    };
    let ty = rf.get("type").and_then(Value::as_str).unwrap_or("");
    let directive = match ty {
        "json_schema" => {
            let schema = rf
                .get("json_schema")
                .and_then(Value::as_object)
                .and_then(|j| j.get("schema"))
                .or_else(|| rf.get("schema"));
            let Some(schema_val) = schema else {
                return;
            };
            let schema_str = serde_json::to_string(schema_val).unwrap_or_default();
            format!(
                "\n\nReturn ONLY a single valid JSON object conforming strictly to this JSON Schema. Do not wrap it in markdown code fences or prose.\n{schema_str}"
            )
        }
        "json_object" => "\n\nReturn ONLY a single valid JSON object. Do not wrap it in markdown code fences or prose.".to_string(),
        _ => return,
    };
    if let Some(last_user) = msgs
        .iter_mut()
        .rev()
        .find(|m| m.get("role").and_then(Value::as_str) == Some("user"))
    {
        match last_user.get_mut("content") {
            Some(Value::String(s)) => s.push_str(&directive),
            Some(Value::Array(parts)) => {
                if let Some(text_part) = parts
                    .iter_mut()
                    .rev()
                    .find(|p| p.get("type").and_then(Value::as_str) == Some("text"))
                    && let Some(Value::String(s)) = text_part.get_mut("text")
                {
                    s.push_str(&directive);
                } else {
                    parts.push(serde_json::json!({"type": "text", "text": directive}));
                }
            }
            _ => {
                last_user["content"] = Value::String(directive);
            }
        }
    } else {
        msgs.push(serde_json::json!({"role": "user", "content": directive.trim_start()}));
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StreamDelta {
    Reasoning(String),
    Visible(String),
    ToolCall(ParsedToolCall),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SplitMode {
    Header,
    Reasoning,
    Visible,
    Tool,
}

pub struct MuseStreamSplitter {
    mode: SplitMode,
    buf: String,
    tool_recipient: String,
    tool_buf: String,
}

impl Default for MuseStreamSplitter {
    fn default() -> Self {
        Self::new()
    }
}

impl MuseStreamSplitter {
    pub fn new() -> Self {
        Self {
            mode: SplitMode::Header,
            buf: String::with_capacity(64),
            tool_recipient: String::new(),
            tool_buf: String::new(),
        }
    }

    fn push_delta(&mut self, out: &mut Vec<StreamDelta>, mode: SplitMode, s: &str) {
        if s.is_empty() {
            return;
        }
        match mode {
            SplitMode::Reasoning => {
                if let Some(StreamDelta::Reasoning(prev)) = out.last_mut() {
                    prev.push_str(s);
                } else {
                    out.push(StreamDelta::Reasoning(s.to_string()));
                }
            }
            SplitMode::Visible => {
                if let Some(StreamDelta::Visible(prev)) = out.last_mut() {
                    prev.push_str(s);
                } else {
                    out.push(StreamDelta::Visible(s.to_string()));
                }
            }
            SplitMode::Tool => self.tool_buf.push_str(s),
            SplitMode::Header => {}
        }
    }

    fn flush_tool_buf(&mut self, out: &mut Vec<StreamDelta>) {
        if self.tool_buf.is_empty() {
            self.tool_recipient.clear();
            return;
        }
        let body = std::mem::take(&mut self.tool_buf);
        let rec = std::mem::take(&mut self.tool_recipient);
        let calls = parse_atem_tool_calls(&body);
        if calls.is_empty() && body.contains("<atem:function_calls>") && !rec.is_empty() {
            out.push(StreamDelta::ToolCall(ParsedToolCall {
                name: rec,
                arguments: Value::Object(Default::default()),
            }));
        } else {
            for tc in calls {
                out.push(StreamDelta::ToolCall(tc));
            }
        }
    }

    fn flush_safe(&mut self, out: &mut Vec<StreamDelta>, eof: bool) {
        const ENDS: [&str; 4] = ["<|eom|>", "<|eot|>", "<|end_of_text|>", "<|start|>assistant"];
        loop {
            if self.buf.is_empty() {
                if eof && self.mode == SplitMode::Tool {
                    self.flush_tool_buf(out);
                }
                break;
            }
            if self.mode == SplitMode::Header {
                let trimmed_len = self.buf.len() - self.buf.trim_start().len();
                if trimmed_len > 0 {
                    self.buf.drain(..trimmed_len);
                    continue;
                }
                if self.buf.starts_with("<|start|>assistant") {
                    self.buf.drain(..18);
                    continue;
                }
                if self.buf.starts_with("<|eom|>") {
                    self.buf.drain(..7);
                    continue;
                }
                if self.buf.starts_with("<|eot|>") {
                    self.buf.drain(..7);
                    continue;
                }
                if self.buf.starts_with("<|end_of_text|>") {
                    self.buf.drain(..15);
                    continue;
                }
                if !eof {
                    let wait_start = ["<|start|>assistant", "<|eom|>", "<|eot|>", "<|end_of_text|>"]
                        .iter()
                        .any(|tok| tok.starts_with(self.buf.as_str()));
                    if wait_start {
                        break;
                    }
                }
                if let Some(pos) = self.buf.find("<|message|>") {
                    let h = self.buf[..pos].trim();
                    self.mode = if h == "to=self" {
                        SplitMode::Reasoning
                    } else if h == "to=user" || h == "to=commentary" || h.is_empty() {
                        SplitMode::Visible
                    } else if h.starts_with("to=") {
                        self.tool_recipient = h.trim_start_matches("to=").to_string();
                        self.tool_buf.clear();
                        SplitMode::Tool
                    } else {
                        SplitMode::Visible
                    };
                    self.buf.drain(..pos + 11);
                    continue;
                }
                if !eof && (self.buf.starts_with("to=") || self.buf.starts_with('<') || "to=".starts_with(self.buf.as_str())) && self.buf.len() < 96 {
                    break;
                }
                self.mode = SplitMode::Visible;
                let s = std::mem::take(&mut self.buf);
                self.push_delta(out, SplitMode::Visible, &s);
                break;
            }
            let mut next_end: Option<(usize, usize)> = None;
            for tok in ENDS {
                if let Some(p) = self.buf.find(tok)
                    && next_end.is_none_or(|(bp, _)| p < bp)
                {
                    next_end = Some((p, tok.len()));
                }
            }
            if let Some((pos, len)) = next_end {
                let mode = self.mode;
                if pos > 0 {
                    let emit = self.buf[..pos].to_string();
                    self.push_delta(out, mode, &emit);
                }
                if mode == SplitMode::Tool {
                    self.flush_tool_buf(out);
                }
                self.buf.drain(..pos + len);
                self.mode = SplitMode::Header;
                continue;
            }
            if eof {
                let mode = self.mode;
                let s = std::mem::take(&mut self.buf);
                self.push_delta(out, mode, &s);
                if mode == SplitMode::Tool {
                    self.flush_tool_buf(out);
                }
                break;
            }
            let mut hold = 0usize;
            if let Some(lt) = self.buf.rfind('<') {
                let tail = &self.buf[lt..];
                if ENDS.iter().any(|tok| tok.starts_with(tail)) {
                    hold = tail.len();
                }
            }
            let emit_len = self.buf.len() - hold;
            if emit_len > 0 {
                let mode = self.mode;
                let emit = self.buf[..emit_len].to_string();
                self.push_delta(out, mode, &emit);
                self.buf.drain(..emit_len);
            }
            break;
        }
    }

    pub fn push(&mut self, chunk: &str) -> Vec<StreamDelta> {
        self.buf.push_str(chunk);
        let mut out = Vec::new();
        self.flush_safe(&mut out, false);
        out
    }

    pub fn finish(&mut self) -> Vec<StreamDelta> {
        let mut out = Vec::new();
        self.flush_safe(&mut out, true);
        out
    }
}
